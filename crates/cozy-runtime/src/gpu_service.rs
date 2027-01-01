//! Option B permanent 1-worker-per-GPU pool supervised by `Engine::NodeScheduler` (`cl-1443`,
//! `cl-1444`). Every healthy GPU (`0..N-1`) hosts one permanent `gpu-worker` OS process sealed
//! to its NVML UUID; multi-GPU Ulysses gangs rendezvous over lazy per-gang NCCL communicators.
//! Isolated custom-GPU-kernel `.wasm` workers execute under exclusive 1-GPU + `HostRamBudget`
//! leases from `NodeScheduler`. Engine owns acceptance,
//! staging, custody, and run settlement.
pub(crate) use executor_api::is_frame_cuda_poisoned as is_reply_cuda_poisoned;
use executor_api::{
    CUDA_CONTEXT_POISONED_CODE, GiveBackRam, JobId, PhysicalGpuId, is_sticky_cuda_fault,
};
use platform::contain::{host_memory, host_pressure::HostMode};
use platform::process::{Birth, Exact};
use crate::{
    catalog::HeldGeneration,
    device_executor::{
        self, channel_lost, Answer, Binding, Cancellation, Command, Construction,
        DeviceExecutor, ExecutorConfig, Frame, Invoke, Load,
        InputFile, InputMetadata, PrepareRequest, Request, Services, Start,
    },
    execution::{Engine, Stoppable},
    journal::{
        AssetBinding, Execution, Failure, Outcome, Preparation, State,
    },
    launch_identity::Seal,
    memory::{self, MemoryLog, Tenant},
    scheduler::{
        leases::{WorkerLeaseOwner, WorkerLeaseTable},
        shell::{
            GangExecOutcome, GangGrant, GangInvokePayload, JobAction, JobMeta, NodeScheduler, Resume,
            SchedulerReleaseOutcome, SpawnedWorker, WorkerSpawner,
        },
        types::{FreeMemory, GpuDeviceInfo, GpuStatusOverlay, JobSpec, PairwiseTopology, Priority, Tick},
    },
    sealed_vault::{RootKey, RunKey},
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io,
    path::{Path, PathBuf},
    sync::{
        atomic::Ordering,
        Arc, Mutex, Weak,
    },
    time::Instant,
};
use crate::storage::Store;

mod load_ahead;
mod stage_next;
mod residency;
pub(crate) use load_ahead::Predicted;
use residency::{ConstructionLaneKey, ResidentLevel};

/// `binding`'s snapshot when it is a view this process keeps (`storage::view`), as the executor
/// opens it: its bytes, which no store holds.
fn view(binding: &Binding) -> Option<executor_api::View> {
    use base64::{engine::general_purpose::STANDARD, Engine as _};
    crate::storage::view(&binding.snapshot).map(|view| executor_api::View {
        header: STANDARD.encode(&view.header),
        own: view.own.iter().map(|o| STANDARD.encode(o)).collect(),
        base: view.recipe.base.clone(),
    })
}

/// A slot's model as the run's preparation resolved it (`published`).
#[derive(Clone, Debug)]
pub(crate) struct ModelGrant {
    pub package: String,
    pub slot: String,
    pub model: String,
    pub release: String,
    pub lane: String,
    pub manifest: String,
    /// Exact resolved commit tree (`sha256:<hex>`), when known, so commit side-file tables are
    /// bound to the exact commit rather than guessed from refs (`tfs-313` / TV-2).
    pub tree: Option<String>,
    pub components: Vec<String>,
    /// The LoRAs its model carries, when `manifest` is their adapter view.
    pub adapted: Option<Adapted>,
}

/// A slot's adapter view as the run's record names it: the base model and each LoRA on it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Adapted {
    /// The base model the view adapts (org/name).
    pub model: String,
    pub adapters: Vec<Applied>,
}

/// One LoRA as the run named it, its strength, the base components it adapts, and how many of its
/// layers do.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Applied {
    pub model: String,
    pub strength: f64,
    pub components: Vec<String>,
    #[serde(default)]
    pub layers: usize,
}

/// How the machine shares its host and GPUs.
#[derive(Clone, Debug, Default, Deserialize)]
pub(crate) struct HostOptions {
    /// `shared` (the default): a guest that gives memory back whenever anything on the host
    /// stalls on it; `dedicated` (a rented pod's image or grant): only when this cgroup does.
    #[serde(default)]
    pub mode: HostMode,
}

/// Root-sealed configuration, never peer-controlled paths or environment logic switches.
#[derive(Clone, Debug, Deserialize)]
pub(crate) struct GpuConfig {
    /// The GPU envelope, `"0"` or `"0,1,..."`: a degree-K plan occupies K contiguous devices.
    pub devices: String,
    /// The receipt's inventory (NVML): each GPU's UUID, model, compute capability and memory,
    /// matched to envelope entries by index or UUID for measurement and the lane rule
    /// (`precision`).
    #[serde(default)]
    pub inventory: Vec<crate::machine::receipt::Gpu>,
    /// Why a GPU of this computer is not in it: each run on it is told.
    #[serde(default)]
    pub problems: Vec<String>,
    /// Development only: each GPU behaves as a card of this many bytes (Start's
    /// `gpu_memory_limit`, and `memory::Gpu::free`).
    #[serde(default)]
    pub gpu_memory_limit: Option<u64>,
    /// Explicitly configured locations; the executor seal is imposed on top of them.
    #[serde(default)]
    pub environment: BTreeMap<String, String>,
    /// Verified provisioned sidecar directory passed to Strassen executors on argv (`cl-1379`).
    #[serde(default)]
    pub sidecar_dir: Option<PathBuf>,
    #[serde(default)]
    pub host: HostOptions,
    /// Top-level `dev = true`: unhides dev-only options.
    #[serde(default)]
    pub dev: bool,
    /// Tests only: recorded GPU readings every call reads in place of its GPUs' own (`machine.gpu_samples`, cl-913).
    #[serde(default)]
    pub gpu_samples: Option<PathBuf>,
    /// Why no GPU here can be used (cl-977: the engine before this one can't exit, and a fresh process can't open them): each
    /// is out of service from the start, and runs waiting on one fail for their clients to place them again.
    #[serde(default)]
    pub broken: Option<String>,
    /// True in remote/rental zero-trace mode: disables disk `stage-memo`, routes executor logs &
    /// `TMPDIR`/`TEMP`/`TMP` into `ephemeral_root`, and deletes executor logs immediately on exit.
    #[serde(default)]
    pub zero_trace: bool,
    /// In zero-trace mode, the folder of `tmp/`, and of the executors' roots and logs where there is no `memory_root`.
    #[serde(default)]
    pub ephemeral_root: Option<PathBuf>,
    /// The folder in memory (`Engine::memory_root`) of encrypted projects' files and of all executors' roots and logs.
    #[serde(default)]
    pub memory_root: Option<PathBuf>,
    /// The folder of the card's compiled programs and the executors' home, where it isn't the pool's own.
    #[serde(default)]
    pub programs_root: Option<PathBuf>,
    /// True when `--gpu-arbiter-socket` coordinates shared GPU access on this host: skips direct
    /// NVML probing and startup foreign-VRAM quarantine, sizes quantization VRAM from the
    /// arbiter's stable share rather than raw unshared `cuMemGetInfo()`, boots GPUs unleased
    /// without spawning workers until `ExternalLeaseGranted`, and retires workers before
    /// releasing each lease.
    #[serde(default)]
    pub arbiter_managed: bool,
}
impl GpuConfig {
    /// Where the card's compiled programs and the executors' home lie, `root` being the pool's folder.
    fn programs_root<'a>(&'a self, root: &'a Path) -> &'a Path {
        self.programs_root.as_deref().unwrap_or(root)
    }

    /// The config, refused when its GPU scope repeats a device.
    pub(crate) fn checked(self) -> io::Result<Self> {
        let envelope = self.envelope();
        let unique: std::collections::BTreeSet<_> = envelope.iter().collect();
        if unique.len() != envelope.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "GPU scope names one device or a list of distinct devices",
            ));
        }
        Ok(self)
    }
    /// The configured devices in order (`CUDA_VISIBLE_DEVICES` entries); none on a CPU machine.
    pub(crate) fn envelope(&self) -> Vec<String> {
        self.devices
            .split(',')
            .map(|d| d.trim().to_string())
            .filter(|d| !d.is_empty())
            .collect()
    }
}

/// One declared model slot of a plan and its bound checkpoint.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct PlanSlot {
    pub binding: Binding,
    /// The Hub lane its checkpoint was resolved in (`run watch`); empty for one held here.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub lane: String,
    /// Its header's precision lane (`int8`, `bf16`, …; `run watch` beside its path).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub precision: String,
    /// Native selected encoded source bytes; not a GPU-fit or full-memory charge.
    pub selected_encoded_bytes: u64,
    /// Built when the function first uses it (`on_demand`), its bytes fetched then: never ahead
    /// of a call, which may never use it (cl-804); a warm set's `downloaded` holds them.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub on_demand: bool,
    /// Its LoRAs, when its checkpoint is their adapter view (`run watch`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapted: Option<Adapted>,
    /// What composes its adapter view again, when its checkpoint is one (`adapter::ensure`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub view: Option<crate::adapter::Recipe>,
}

/// One `Weights[M]` argument: the checkpoint a call reads raw (never constructed), and the
/// Hub checkpoint it was resolved as (none for one this machine holds).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub(crate) struct PlanSource {
    pub parameter: String,
    pub manifest: String,
    pub length: u64,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub release: String,
    #[serde(default)]
    pub lane: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub precision: String,
    /// The components its function reads of it, as a quote counts them (`api::interface::Slot::fetched_components`); none: all.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub components: Vec<String>,
    /// How strongly a LoRA is applied, where the request says it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strength: Option<f64>,
}

/// A prepared call: its entrypoint, its construction (the package's generation, App, constructed
/// models and degree) and the checkpoints it reads raw. Not who submitted or which entrypoint:
/// every call of the same environment, App and degree is served by its executors, one per GPU
/// lane (several deviceless), a request at a time each, which hold each construction they served.
/// What an actor may run is its own journal rows.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Plan {
    /// The preparation: the construction, entrypoint and sources.
    pub id: String,
    /// What it builds, not which entrypoint names it, so entrypoints building the same models share
    /// them: Runtime's Load/Invoke key. A name of this start's (`name_here`), so never journaled.
    #[serde(skip)]
    pub construction: String,
    /// Its executors' key: unified by canonical native Strassen binary + degree for built-in
    /// `gpu-worker` packages (so every built-in model family shares ONE process & CUDA context
    /// per GPU lane), or by environment's App and degree (`environment`) for isolated executors
    /// (sandboxed `.wasm` plugins). Never journaled either.
    #[serde(skip)]
    pub executor: String,
    /// Canonical native Strassen binary path when this plan targets the unified `gpu-worker`
    /// pool (`#4301`). `None` for sandboxed `.wasm` plugins.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub executor_binary: Option<String>,
    pub installation: String,
    pub generation: String,
    pub entrypoint: String,
    /// Every constructed model slot the entrypoint declares, in declaration order.
    pub slots: Vec<PlanSlot>,
    #[serde(default)]
    pub sources: Vec<PlanSource>,
    /// The on-demand slots it binds no checkpoint, by parameter, each with what a call reading
    /// one fails with: a code, and one line naming the slot, its model and why (xs-186).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub unbound: BTreeMap<String, (String, String)>,
    /// GPUs it runs on (a group's are the first `degree` envelope devices); 0: deviceless.
    pub degree: u32,
}
impl Plan {
    /// A call that constructs nothing: deviceless, or one GPU (`degree`).
    pub(crate) fn weightless(generation: &str, application: &str, entrypoint: &str, degree: u32) -> Self {
        let digest = |semantic: serde_json::Value| tensorfs::sha256::hex_digest(&crate::boundary_json::exact(&semantic));
        let built = format!("plan-{}", digest(serde_json::json!({"generation": generation,
            "application": application, "slots": [], "degree": degree})));
        let construction = format!("plan-{}", name_here(&built));
        Self {
            id: format!("plan-{}", digest(serde_json::json!({"construction": built, "entrypoint": entrypoint}))),
            executor: construction.clone(),
            executor_binary: None,
            construction,
            installation: String::new(),
            generation: generation.into(),
            entrypoint: entrypoint.into(),
            slots: vec![],
            sources: vec![],
            unbound: BTreeMap::new(),
            degree,
        }
    }
    /// `message` with each of its LoRAs by the name the run gave it: a worker knows them by checkpoint.
    pub(crate) fn named(&self, message: &str) -> String {
        let loras = self.slots.iter().filter_map(|slot| slot.view.as_ref().zip(slot.adapted.as_ref()));
        loras
            .flat_map(|(view, adapted)| view.selections.iter().zip(&adapted.adapters))
            .fold(message.to_owned(), |message, (chosen, lora)| message.replace(&chosen.checkpoint, &lora.model))
    }
    /// The plan a journaled preparation binds.
    pub(crate) fn of(preparation: &Preparation) -> io::Result<Self> {
        let mut plan: Plan =
            executor_api::read_json(&preparation.document).map_err(io::Error::other)?;
        if plan.id != preparation.id || plan.installation != preparation.installation {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "The saved model setup on this machine is inconsistent with its journal record. Retry the run to rebuild it.",
            ));
        }
        let construction_degree = if plan.executor_binary.is_some() { 1 } else { plan.degree };
        plan.construction = construction(&plan.generation, &plan.slots, construction_degree)?;
        plan.executor = match (plan.slots.first(), plan.executor_binary.as_deref()) {
            (None, _) => plan.construction.clone(),
            (Some(_), Some(binary)) => unified_strassen_environment(binary, plan.degree)?,
            (Some(slot), None) => environment(&plan.generation, &slot.binding.application, plan.degree)?,
        };
        Ok(plan)
    }
    /// Normalize an older journaled plan (without `executor_binary`) onto the unified Strassen
    /// executor pool when `native` is `NativeExecutor::Strassen(_)`. Sandboxed `.wasm` plugins
    /// keep their isolated per-app key.
    pub(crate) fn bind_native_executor(
        &mut self,
        native: Option<&crate::native_executor::NativeExecutor>,
    ) -> io::Result<()> {
        if self.slots.is_empty() && self.degree == 0 {
            return Ok(());
        }
        if let Some(binary) = canonical_strassen_binary(native) {
            self.executor_binary = Some(binary.clone());
            self.executor = unified_strassen_environment(&binary, self.degree)?;
            if self.construction.starts_with("gpu-") && !self.slots.is_empty() {
                self.construction = construction(&self.generation, &self.slots, 1)?;
            }
        }
        Ok(())
    }
    /// What its models may be called where they're loaded: a call goes without the on-demand ones it doesn't need, and its construction
    /// has the name of the plan without them. The first ten of those count, as each doubles the names.
    fn names(&self) -> BTreeSet<String> {
        let degree = if self.executor_binary.is_some() { 1 } else { self.degree };
        let on_demand: Vec<usize> = self.slots.iter().enumerate().filter(|(_, slot)| slot.on_demand).map(|(at, _)| at).take(10).collect();
        let names = (0u32..1 << on_demand.len()).filter_map(|with| {
            let there = |at: usize| on_demand.iter().position(|slot| *slot == at).is_none_or(|bit| with >> bit & 1 == 1);
            let slots: Vec<_> = self.slots.iter().enumerate().filter(|(at, _)| there(*at)).map(|(_, slot)| slot.clone()).collect();
            construction(&self.generation, &slots, degree).ok()
        });
        names.chain([self.construction.clone()]).collect()
    }
    /// The same plan on `degree` GPUs: the machine picks a root's width as it starts (cl-816).
    /// For unified Option B Strassen plans (`executor_binary.is_some()`), every permanent worker
    /// loads the identical single-GPU construction (`Load.devices = "0"`) while `OpGraph` hashes
    /// `(rank, world_size)`, so `construction` stays invariant across `1 <-> 2 <-> 4` resizes (`cr-497`).
    pub(crate) fn at(mut self, degree: u32) -> io::Result<Self> {
        if degree == self.degree || self.degree == 0 || degree == 0 {
            return Ok(self);
        }
        let Some(application) = self.slots.first().map(|slot| slot.binding.application.clone()) else { return Ok(self) };
        self.degree = degree;
        let construction_degree = if self.executor_binary.is_some() { 1 } else { degree };
        self.construction = construction(&self.generation, &self.slots, construction_degree)?;
        self.executor = match self.executor_binary.as_deref() {
            Some(binary) => unified_strassen_environment(binary, degree)?,
            None => environment(&self.generation, &application, degree)?,
        };
        Ok(self)
    }
    fn strengths(&self) -> BTreeMap<String, f64> {
        self.sources.iter().filter_map(|source| Some((source.parameter.clone(), source.strength?))).collect()
    }
    /// The request's weight precision (`PrepareRequest::bits`): the lane width of the first slot
    /// built up front, not always the one `--lane` names. The Runtime reads it nowhere.
    pub(crate) fn bits(&self) -> u32 {
        self.slots.iter().find(|slot| !slot.on_demand).map_or(0, |slot| crate::precision::bits(&slot.precision))
    }
    pub(crate) fn selections(&self) -> Vec<SelectedManifest> {
        merged(&self.slots)
    }
    /// Each model it runs as the machine resolved it, constructed or raw (`run watch`).
    pub(crate) fn models(&self) -> Vec<serde_json::Value> {
        let row = |slot: &str, model: (&str, &str), lane: (&str, &str), manifest: &str| {
            let mut row = serde_json::json!({"slot": slot, "repository": model.0, "release": model.1, "lane": lane.0, "manifest": manifest});
            if !lane.1.is_empty() {
                row["precision"] = lane.1.into();
            }
            row
        };
        let constructed = self.slots.iter().map(|s| {
            let model = s.binding.model.rsplit_once('@').unwrap_or_default();
            let mut row = row(&s.binding.model_parameter_name, model, (&s.lane, &s.precision), &s.binding.snapshot);
            if let Some(adapted) = &s.adapted {
                row["repository"] = adapted.model.clone().into();
                row["adapters"] = serde_json::json!(adapted.adapters);
            }
            row
        });
        let raw = self.sources.iter().map(|s| row(&s.parameter, (&s.model, &s.release), (&s.lane, &s.precision), &s.manifest));
        constructed.chain(raw).collect()
    }
    /// The checkpoint slot `path` (`<function>.models.<parameter>`) of this plan's function reads, and the components read of it: a
    /// constructed slot's or raw weights'. None: another function's slot, or one it binds nothing (xs-186).
    pub(crate) fn selected(&self, path: &str) -> Option<(String, Vec<String>)> {
        let constructed = self.slots.iter().find(|slot| slot.binding.model_binding_path == path);
        let raw = || self.sources.iter().find(|source| format!("{}.models.{}", self.entrypoint, source.parameter) == path);
        match constructed {
            Some(slot) => Some((slot.binding.snapshot.clone(), slot.binding.components.clone())),
            None => raw().map(|source| (source.manifest.clone(), source.components.clone())),
        }
    }
    /// What slot `path` reads: its checkpoint and components (`selected`), then each LoRA its request stacks on it, whole (its adapter
    /// view's, cl-1281): a slot's LoRAs are needed as its model is.
    pub(crate) fn reads(&self, path: &str) -> Option<crate::access::Selected> {
        let mut reads = vec![self.selected(path)?];
        let view = self.slots.iter().find(|slot| slot.binding.model_binding_path == path).and_then(|slot| slot.view.as_ref());
        reads.extend(view.into_iter().flat_map(|view| &view.selections).map(|lora| (lora.checkpoint.clone(), vec![])));
        Some(reads)
    }
    /// What a call of it loads (`access::Needs`, cl-1102): what it wants of its slots by its rules (`needs::wants`, cl-1103: every
    /// slot but an on-demand one and those the request's rules say it reads are needed, its raw weights too; its other on-demand
    /// slots are extras, which a stage may read), as its checkpoints. A slot of a function it calls is that one's plan's
    /// (`Runs::needs`).
    pub(crate) fn needs(&self, wants: &needs::Wants) -> crate::access::Needs {
        let own = format!("{}.models.", self.entrypoint);
        let unresolved = wants.needed.iter().filter(|slot| slot.starts_with(&own) && self.selected(slot).is_none()).count();
        if unresolved > 0 {
            tracing::warn!("plan {}: no checkpoint here for {unresolved} models that its request needs", self.construction);
        }
        crate::access::Needs::of(needs::resolved(wants, |slot| self.reads(slot)))
    }
    /// All its calls may read, on-demand slots too: what a `downloaded` warm set member holds,
    /// asked for by name, so its first call waits on no download (cl-790).
    pub(crate) fn read(&self) -> Vec<(String, Vec<String>)> {
        merged(&self.slots).into_iter().map(|s| (s.manifest, s.components)).collect()
    }
}

/// A LoRA's strength as asked for: the card computes with an `f32`.
fn lora_strength(given: &str) -> io::Result<f64> {
    let strength: Option<f64> = given.parse().ok().filter(|&s: &f64| (s as f32).is_finite() && (s == 0.0 || s as f32 != 0.0));
    strength.ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, format!("A LoRA can't be applied at strength {given}. Choose another one.")))
}

/// The precision lane the header of checkpoint `manifest` holds (`int8`, `bf16`, …); empty when
/// it holds none of the table's or is not here. Read off disk: planning opens no checkpoint (cl-1202).
fn precision(store: &Store, manifest: &str) -> String {
    crate::storage::structure(store, manifest).map(|(_, header)| crate::precision::Profile::of(&header).family).unwrap_or_default()
}

/// `components` of the checkpoint `manifest`: their GPU-resident encoded bytes (excluding
/// CPU-resident PLE / Engram embedding tables such as `per_layer_token_embd.*` that stay in host
/// RAM / mmap rather than GPU VRAM), and its header's length. Read off disk (cl-1202).
fn selected_bytes(store: &Store, manifest: &str, components: &[String]) -> io::Result<(u64, u64)> {
    let (object, header) = crate::storage::structure(store, manifest)?;
    let mut encoded = 0;
    for name in components {
        let component = header.component(name).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("Model checkpoint is missing required component '{name}'."),
            )
        })?;
        encoded += component
            .tensors
            .iter()
            .filter(|t| !crate::precision::is_cpu_resident_tensor(&t.key))
            .flat_map(|t| t.locations().into_iter().map(|(_, at)| at.length))
            .sum::<u64>();
    }
    Ok((encoded, object.length))
}

/// Dedicated CUDA/Metal context base VRAM overhead budgeted for a process-isolated
/// custom-GPU-kernel `.wasm` child worker (`cozy __cozy_wasm_gpu_worker`, ~250–450 MiB observed;
/// budgeted conservatively at 400 MiB, `#4591`). Pure-Strassen `.wasm` packages run in-process
/// over Strassen's shared CUDA/Metal context with 0 extra VRAM overhead.
pub(crate) const ISOLATED_WASM_GPU_WORKER_CONTEXT_BYTES: u64 = 400 * 1024 * 1024;

/// Static admission floor cap (4 GiB) for VMM-streaming Strassen jobs (`build_job_spec`):
/// Strassen streams any checkpoint under a 6 GiB VRAM cap, so exclusive admission demands at most
/// this working floor while isolated custom-GPU workers demand their real weights + runtime
/// footprint (bounded by usable GPU capacity) (`P1-10`, `B5`).
const STRASSEN_STREAMING_ADMISSION_CAP_BYTES: u64 = 4 << 30;
const STRASSEN_ACTIVATION_OVERHEAD_FLOOR_BYTES: u64 = 512 << 20;
const STRASSEN_ACTIVATION_OVERHEAD_CAP_BYTES: u64 = 4 << 30;

/// Tighter effective VRAM ceiling combining optional configured `gpu_memory_limit` and optional
/// external arbiter lease `vram_cap_bytes`.
fn effective_gpu_limit(configured: Option<u64>, external_cap: Option<u64>) -> Option<u64> {
    match (
        configured.filter(|&l| l > 0),
        external_cap.filter(|&c| c > 0),
    ) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

/// Stable quantization VRAM ceiling for an arbiter-managed GPU (`--gpu-arbiter-socket`).
/// - When `Welcome.vram_share_bytes` is advertised, uses that stable per-GPU share (clamped by
///   `device_total` and configured `gpu_memory_limit`).
/// - When connected to an arbiter that omits `vram_share_bytes`, falls back to `device_total`
///   (clamped by `gpu_memory_limit`) rather than guessing a fraction that would silently downgrade
///   full-card assignments.
/// - Never substitutes a prior job's transient `active_external_lease().vram_cap_bytes`.
fn arbiter_quant_vram_cap(
    device_total: u64,
    gpu_memory_limit: Option<u64>,
    vram_share_bytes: Option<u64>,
) -> u64 {
    let configured = gpu_memory_limit.filter(|&l| l > 0);
    let base = match vram_share_bytes.filter(|&s| s > 0) {
        Some(share) if device_total > 0 => share.min(device_total),
        Some(share) => share,
        None if device_total > 0 => device_total,
        None => configured.unwrap_or(STRASSEN_STREAMING_ADMISSION_CAP_BYTES),
    };
    match configured {
        Some(limit) => base.min(limit),
        None => base,
    }
}

/// Uncapped per-rank VRAM demand for Tier-1 co-residency and Tier-2 preemption/borrowing (`B5`):
/// encoded GPU weights plus activation/workspace overhead for Strassen/`.wasm`.
///
/// `min_activation_vram_bytes` optionally raises the activation floor above
/// [`STRASSEN_ACTIVATION_OVERHEAD_FLOOR_BYTES`] when a package declares a higher working-set floor
/// via [`api::EntrypointCapabilities::min_activation_vram_mib`].
pub(super) fn plan_concurrent_vram_bytes(
    plan: &Plan,
    native: Option<&crate::native_executor::NativeExecutor>,
    min_activation_vram_bytes: u64,
) -> u64 {
    let base = plan_gpu_bytes_for_executor(plan, native);
    if base == 0 { return 0; }
    let floor = STRASSEN_ACTIVATION_OVERHEAD_FLOOR_BYTES.max(min_activation_vram_bytes);
    let activation = (plan_gpu_bytes(plan) / 8).clamp(floor, STRASSEN_ACTIVATION_OVERHEAD_CAP_BYTES.max(floor));
    base.saturating_add(activation)
}

/// Resolves declarative [`api::EntrypointCapabilities`] for `(held, package, entrypoint)`,
/// merging any built-in `min_activation_vram_mib` floor so already-cached manifests also honor
/// updated activation headroom.
pub(super) fn entrypoint_capabilities_for_plan(
    held: &HeldGeneration,
    package: Option<&str>,
    entrypoint: &str,
) -> api::EntrypointCapabilities {
    let builtin = package
        .and_then(|pkg| api::builtins::entrypoint_capabilities(pkg, entrypoint))
        .or_else(|| {
            api::builtins::find_by_application(&held.record.application)
                .map(|b| b.entrypoint_capabilities(entrypoint))
        });
    let from_interface = api::interface::entrypoint(&held.record.interface, entrypoint)
        .and_then(api::interface::function_capabilities);
    match (from_interface, builtin) {
        (Some(mut caps), Some(b)) => {
            caps.min_activation_vram_mib =
                caps.min_activation_vram_mib.max(b.min_activation_vram_mib);
            caps
        }
        (Some(caps), None) => caps,
        (None, Some(b)) => b,
        (None, None) => api::EntrypointCapabilities::default(),
    }
}

pub(super) fn min_activation_vram_bytes_for(caps: api::EntrypointCapabilities) -> u64 {
    u64::from(caps.min_activation_vram_mib) << 20
}

/// Incoming VRAM demand for idle-eviction checks (`EvictTarget::FitIncoming`): GPU-resident
/// weights plus any package-declared `min_activation_vram_mib` floor (0 for weightless plans).
fn plan_incoming_vram_bytes(held: &HeldGeneration, plan: &Plan) -> u64 {
    let base = plan_gpu_bytes_for_executor(plan, held.record.native_executor.as_ref());
    if base == 0 {
        return 0;
    }
    let min_activation = min_activation_vram_bytes_for(entrypoint_capabilities_for_plan(
        held,
        None,
        &plan.entrypoint,
    ));
    base.saturating_add(min_activation)
}

/// Total GPU-resident encoded + activation VRAM across all bound slots in `plan` (eager slots
/// plus bound `on_demand` pipeline components such as text encoders, upsamplers, or refiners).
/// Used when sizing external GPU arbiter leases without altering non-arbiter
/// [`plan_concurrent_vram_bytes`] / [`plan_gpu_bytes`].
fn plan_all_slots_vram_bytes(
    plan: &Plan,
    native: Option<&crate::native_executor::NativeExecutor>,
    min_activation_vram_bytes: u64,
) -> u64 {
    let all_bytes: u64 = plan
        .slots
        .iter()
        .map(|s| s.selected_encoded_bytes)
        .fold(0u64, u64::saturating_add);
    if all_bytes == 0 {
        return 0;
    }
    let with_ctx = if native.is_some_and(crate::native_executor::NativeExecutor::uses_custom_gpu_kernels) {
        all_bytes.saturating_add(ISOLATED_WASM_GPU_WORKER_CONTEXT_BYTES)
    } else {
        all_bytes
    };
    let floor = STRASSEN_ACTIVATION_OVERHEAD_FLOOR_BYTES.max(min_activation_vram_bytes);
    let activation = (all_bytes / 8).clamp(floor, STRASSEN_ACTIVATION_OVERHEAD_CAP_BYTES.max(floor));
    with_ctx.saturating_add(activation)
}

/// Total GPU-resident encoded bytes for a plan's eager slots (or all slots when none are eager).
fn plan_gpu_bytes(plan: &Plan) -> u64 {
    let eager: u64 = plan
        .slots
        .iter()
        .filter(|s| !s.on_demand)
        .map(|s| s.selected_encoded_bytes)
        .sum();
    if eager > 0 {
        eager
    } else {
        plan.slots.iter().map(|s| s.selected_encoded_bytes).sum()
    }
}

/// Total GPU VRAM footprint budgeted by Engine when preparing a call for `plan` on `native`:
/// adds [`ISOLATED_WASM_GPU_WORKER_CONTEXT_BYTES`] (~400 MiB) on top of model weights ONLY for
/// process-isolated custom-GPU-kernel `.wasm` workers (`uses_custom_gpu_kernels: true`), leaving
/// pure-Strassen `.wasm` packages at 0 extra VRAM overhead (`#4591`).
fn plan_gpu_bytes_for_executor(
    plan: &Plan,
    native: Option<&crate::native_executor::NativeExecutor>,
) -> u64 {
    let base = plan_gpu_bytes(plan);
    if native.is_some_and(crate::native_executor::NativeExecutor::uses_custom_gpu_kernels) {
        base.saturating_add(ISOLATED_WASM_GPU_WORKER_CONTEXT_BYTES)
    } else {
        base
    }
}

/// A checkpoint a plan reads, and the components of it its slots read.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct SelectedManifest {
    pub manifest: String,
    pub components: Vec<String>,
}

/// `slots`' checkpoints, one row per manifest with every component a slot of it reads.
fn merged<'a>(slots: impl IntoIterator<Item = &'a PlanSlot>) -> Vec<SelectedManifest> {
    let mut rows: Vec<SelectedManifest> = vec![];
    for slot in slots {
        match rows.iter_mut().find(|r| r.manifest == slot.binding.snapshot) {
            Some(row) => {
                for c in &slot.binding.components {
                    if !row.components.contains(c) {
                        row.components.push(c.clone());
                    }
                }
            }
            None => rows.push(SelectedManifest {
                manifest: slot.binding.snapshot.clone(),
                components: slot.binding.components.clone(),
            }),
        }
    }
    rows
}

/// The components a slot's function reads (`components=`), else every one its class's methods use; none: all of its checkpoint.
fn declared_components(model: &serde_json::Value) -> Vec<String> {
    let names = |value: &serde_json::Value| -> Vec<String> {
        value.as_array().into_iter().flatten().filter_map(|name| name.as_str().map(str::to_owned)).collect()
    };
    match model.get("components").filter(|declared| declared.is_array()) {
        Some(declared) => names(declared),
        None => {
            let used = model.get("component_use").and_then(serde_json::Value::as_object);
            let used: std::collections::BTreeSet<String> = used.into_iter().flatten().flat_map(|(_, components)| names(components)).collect();
            used.into_iter().collect()
        }
    }
}

/// The parts of `grant`'s model its slot reads: those the run `asked` for (`model:part`), else those the package declares, else all.
/// A text encoder's slot also takes a model that is only a `model`, as a single file (a GGUF) is imported.
/// A model's own VAE may be whole (`vae`) where the package declares half of it, as the lanes of one model differ in that (cr-695).
fn slot_parts(slot: &serde_json::Value, asked: &[String], grant: &ModelGrant) -> io::Result<Vec<String>> {
    let held = &grant.components;
    let mut wanted = if asked.is_empty() { declared_components(slot) } else { asked.to_vec() };
    // Not for a slot that reads only a VAE: any model's would do for it, and fail once it's downloaded.
    if asked.is_empty() && wanted.len() > 1 && held.iter().any(|part| part == "vae") {
        for half in wanted.iter_mut().filter(|part| matches!(part.as_str(), "vae_decoder" | "vae_encoder") && !held.contains(part)) {
            *half = "vae".to_owned();
        }
    }
    let missing: Vec<&str> = wanted.iter().filter(|part| !held.contains(part)).map(String::as_str).collect();
    if missing.is_empty() && !held.is_empty() {
        return Ok(held.iter().filter(|part| wanted.is_empty() || wanted.contains(part)).cloned().collect());
    }
    if asked.is_empty() && wanted == ["text_encoder"] && held.as_slice() == ["model"] {
        return Ok(held.clone());
    }
    let named = if grant.model.is_empty() { &grant.manifest } else { &grant.model };
    let release = if grant.release.is_empty() { String::new() } else { format!("@{}", grant.release) };
    let instead = match held.first().filter(|_| wanted.len() == 1 && !grant.model.is_empty()) {
        Some(part) => format!(". To use another of its parts, name it, as in {named}{release}:{part}"),
        None => String::new(),
    };
    Err(io::Error::new(io::ErrorKind::PermissionDenied, format!(
        "{} uses {} that its model {named} does not hold (it holds {}){instead}",
        grant.slot,
        if missing.is_empty() { "components".to_owned() } else { missing.join(", ") },
        if held.is_empty() { "none".to_owned() } else { held.join(", ") },
    )))
}

/// A model row of an interface entry that is constructed: not a `Weights[M]` argument.
pub(crate) fn constructed(model: &serde_json::Value) -> bool {
    model.get("weights").and_then(serde_json::Value::as_bool) != Some(true)
}

/// The widest group every constructed slot supports within `available` GPUs and, when one is
/// asked for, `wanted`. Static JSON `sequence_parallel.degrees` claims are no longer trusted;
/// constructed models stay single-GPU (`1`) until runtime-advertised `Hello::parallel_capabilities`
/// wires real in-process multi-rank execution.
pub(crate) fn group_degree(models: &[serde_json::Value], wanted: u32, available: usize) -> u32 {
    group_degrees(models, wanted, available).last().copied().unwrap_or(1)
}

/// Every group `group_degree` chooses among, smallest first: one at least.
pub(crate) fn group_degrees(_models: &[serde_json::Value], _wanted: u32, _available: usize) -> Vec<u32> {
    vec![1]
}

/// How far a function is prepared on this machine: a warm set member's `level`, and what
/// Status says a member or an installation `holds`. Each level includes the ones before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Level {
    Installed,
    Downloaded,
    /// A process with its imports done: no device, no VRAM.
    Imported,
    /// An executor with the model constructed, its weights in host RAM (the page cache).
    Host,
    /// Its weights on the GPU.
    Gpu,
}
impl Level {
    pub(crate) const ALL: [Level; 5] = [
        Level::Installed,
        Level::Downloaded,
        Level::Imported,
        Level::Host,
        Level::Gpu,
    ];
    pub(crate) fn name(self) -> &'static str {
        match self {
            Level::Installed => "installed",
            Level::Downloaded => "downloaded",
            Level::Imported => "imported",
            Level::Host => "host",
            Level::Gpu => "gpu",
        }
    }
    pub(crate) fn named(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|level| level.name() == name)
    }
}

/// A warm set member as the journal keeps it: enough to bring it back after a restart, and
/// to show it in Status as its caller sent it.
#[derive(Serialize, Deserialize)]
pub(crate) struct KeptMember {
    pub installation: String,
    pub level: String,
    /// Its function's bound preparation; empty when it binds no model on a GPU.
    pub preparation: String,
    /// The `WarmItem` the caller sent, base64.
    pub item: String,
}

/// Why nothing is loaded that nobody waits for.
const AWAY: &str = "its weights are in the folder of shared models (machine.base_store), which isn't there now";
/// Why a member stays at `installed`: nothing of it loads on a GPU.
const UNBOUND: &str = "its function binds no model on a GPU, or its weights are gone or from before their conversion";
/// What a member holds on a machine with no GPU: its code (a function that binds a model is
/// refused there).
pub(crate) fn without_gpus(asked: Level) -> (Level, &'static str) {
    (Level::Installed, if asked > Level::Installed { UNBOUND } else { "" })
}

/// A caller's warm set.
struct WarmSet {
    /// The vault scope it is of: a locked project's goes (`Pool::forget_warm_sets`).
    scope: Option<String>,
    /// Sent since the machine started, not restored (`Pool::restore_members`).
    sent: bool,
    members: Vec<Arc<Member>>,
}

/// One member of a caller's warm set, as the pool keeps it.
pub(crate) struct Member {
    pub held: HeldGeneration,
    /// The models its function binds. None: it binds none on a GPU, or the store let them go.
    pub plan: Option<Plan>,
    /// The level the controller asked for.
    pub level: Level,
    /// Why it holds less than `level`, from the last pass over the set.
    held_back: Mutex<&'static str>,
    /// One explicitly requested program variant, outside model construction identity.
    payload: Option<api::machine::Json>,
    /// Point-in-time outcome, attempted once per explicit warm declaration. Keeper passes
    /// never recapture a declined variant; another explicit warm declaration can retry.
    prepared: Mutex<Option<bool>>,
    /// Its weights' fetches for as long as it is in the set: started under the warm run's
    /// access, anonymous after it.
    fetch: Option<Arc<crate::access::Fetch>>,
}
impl Member {
    pub(crate) fn new(held: HeldGeneration, plan: Option<Plan>, level: Level, fetch: Option<Arc<crate::access::Fetch>>, payload: Option<api::machine::Json>) -> Arc<Self> {
        Arc::new(Self {
            held,
            plan,
            level,
            held_back: Mutex::new(""),
            payload,
            prepared: Mutex::new(None),
            fetch,
        })
    }
}

/// Lightweight retained executor for deviceless CPU calls (`degree == 0`), isolated `.wasm` GPU
/// workers, and unit-test fallback when no embedded `gpu-worker` binary is booted.
struct StandaloneWorker {
    env: String,
    generation: String,
    start: usize,
    degree: u32,
    lease_incarnation: u64,
    started_context: Option<Start>,
    touched_projects: BTreeSet<String>,
    loaded: BTreeMap<String, Level>,
    loaded_apps: BTreeMap<String, App>,
    loaded_manifests: BTreeMap<String, Vec<String>>,
    executor: DeviceExecutor,
    used: Instant,
    serving: u64,
    kernels_absent: String,
}

#[derive(Clone, Copy, Debug, Default)]
struct ResidentAccounting { pid: Option<u32>, last_used_seq: u64, vram_bytes: u64, session: u64 }

/// Idle models that leave together, as they share a session: when one of them was last used, their names and what they hold.
type Leaves = (u64, Vec<String>, u64);

/// `models` by the session they share. Each session holds what it holds once.
fn by_session<'a>(models: impl Iterator<Item = (&'a str, ResidentAccounting)>) -> Vec<Leaves> {
    let mut alone: Vec<Leaves> = vec![];
    let mut sessions: BTreeMap<u64, Leaves> = BTreeMap::new();
    for (name, held) in models {
        if held.session == 0 {
            alone.push((held.last_used_seq, vec![name.to_owned()], held.vram_bytes));
            continue;
        }
        let (used, names, bytes) = sessions.entry(held.session).or_default();
        (*used, *bytes) = ((*used).max(held.last_used_seq), (*bytes).max(held.vram_bytes));
        names.push(name.to_owned());
    }
    alone.extend(sessions.into_values());
    alone
}

#[derive(Clone, Copy, Debug)]
enum EvictTarget { All, FitIncoming(u64), Shortfall(u64) }

/// Each live executor's loaded constructions, the models (headers) each reads, and those its calls
/// run on now: what its holds in the store are for (`tfs-303`).
#[derive(Default)]
struct ExecutorModels {
    /// Out-of-band `Command::Release` line when the worker accepts construction releases.
    line: Option<device_executor::Line>,
    constructions: BTreeMap<String, Vec<String>>,
    /// When a call last used each (`Pool::uses`).
    used: BTreeMap<String, u64>,
    /// Active store leases echoed in `Hello::active_leases` on worker connect/reconnect.
    hello_leases: Vec<String>,
    /// Each construction a call of its runs on, and how many.
    live: BTreeMap<String, usize>,
}

/// Executor `pid`'s entry in `Pool::models`, `Pool::tenants`, `Pool::levels`, and
/// `Pool::resident_accounting`, purged cleanly when its process exits so lease-scoped worker
/// retirement never leaks pidfds or leaves stale warm-residency cache entries.
struct ModelsEntry {
    models: Weak<Mutex<BTreeMap<u32, ExecutorModels>>>,
    tenants: Weak<memory::Registry>,
    levels: Weak<Mutex<BTreeMap<ConstructionLaneKey, ResidentLevel>>>,
    resident_accounting: Weak<Mutex<BTreeMap<ConstructionLaneKey, ResidentAccounting>>>,
    pid: u32,
    birth: Birth,
    owner: WorkerLeaseOwner,
    leases: Arc<WorkerLeaseTable>,
}
impl Drop for ModelsEntry {
    fn drop(&mut self) {
        if let Some(models) = self.models.upgrade() {
            models
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&self.pid);
        }
        if let Some(tenants) = self.tenants.upgrade() {
            let mut guard = tenants.lock().unwrap_or_else(|e| e.into_inner());
            if guard
                .get(&self.pid)
                .is_some_and(|t| *t.exact.birth() == self.birth)
            {
                guard.remove(&self.pid);
            }
        }
        let mut removed_level_keys = Vec::new();
        if let Some(levels) = self.levels.upgrade() {
            let mut guard = levels.lock().unwrap_or_else(|e| e.into_inner());
            guard.retain(|key, entry| {
                if entry.owner == self.birth {
                    removed_level_keys.push(key.clone());
                    false
                } else {
                    true
                }
            });
        }
        if let Some(acct) = self.resident_accounting.upgrade() {
            let mut guard = acct.lock().unwrap_or_else(|e| e.into_inner());
            guard.retain(|key, entry| {
                if entry.pid == Some(self.pid) {
                    return false;
                }
                if entry.pid.is_none() && removed_level_keys.contains(key) {
                    return false;
                }
                true
            });
        }
        self.leases.release_owner(&self.owner);
    }
}

/// Construction `construction` of executor `pid` runs a call while it lives.
struct Live(Weak<Mutex<BTreeMap<u32, ExecutorModels>>>, u32, String);
impl Drop for Live {
    fn drop(&mut self) {
        let Some(models) = self.0.upgrade() else { return };
        let mut models = models.lock().unwrap();
        let Some(entry) = models.get_mut(&self.1) else { return };
        if let Some(count) = entry.live.get_mut(&self.2) {
            *count -= 1;
            if *count == 0 {
                entry.live.remove(&self.2);
                drop(models);
                crate::reclaim::ask_reclaimable();
            }
        }
    }
}

/// Scoped refcount guard marking GPUs with an active permanent-worker (`gpu-worker`) execution
/// so Tier-1 co-resident or Tier-2 borrowed standalone grants never issue `Command::Release`.
struct PermanentGpuGuard {
    active: Arc<Mutex<BTreeMap<PhysicalGpuId, usize>>>,
    gpus: Vec<PhysicalGpuId>,
}
impl Drop for PermanentGpuGuard {
    fn drop(&mut self) {
        let mut map = self.active.lock().unwrap_or_else(|e| e.into_inner());
        for gpu in &self.gpus {
            if let Some(count) = map.get_mut(gpu) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    map.remove(gpu);
                    crate::reclaim::ask_reclaimable();
                }
            }
        }
    }
}

/// An executor's models as the disk sees them (`Pool::executor_models`): the headers its calls run on, and each idle
/// construction's.
pub(crate) struct LoadedModels {
    pub live: std::collections::BTreeSet<String>,
    pub idle: BTreeMap<String, std::collections::BTreeSet<String>>,
    /// The order in which its constructions were last used, over all executors: the least is the longest ago.
    pub used: BTreeMap<String, u64>,
}

/// Quiescent GPU work has handed these host bytes to the managed worker. No executor or
/// GPU lease is retained here; the generation outlives any worker teardown.
struct Postprocess {
    spool: PathBuf,
    reply: Frame,
    _generation: Arc<File>,
}
/// What a run takes from its project's folder (from the machine's, for a run of none) before it starts (`Engine::dispatch_managed`):
/// until it has computed, nothing is asked there again.
struct RunFiles {
    /// Empty if its call needs none. It goes with the last who has it, also if the run began again without these files.
    spool: Arc<crate::execution::Spool>,
    scratch: Option<PathBuf>,
    /// Its project's own store.
    store: Option<PathBuf>,
    memo: Option<Arc<crate::memo::Memo>>,
    inputs: Staged,
    /// What its sender installed, which it may call.
    installed: Vec<crate::journal::Installation>,
    /// Free on the disk that its outputs go to.
    free: u64,
}
impl Postprocess {
    fn finish(self, engine: &Arc<Engine>, id: &str) -> io::Result<()> {
        if engine.get(id)?.cancel_actor.is_some() {
            engine.finish(id, Outcome::Canceled)?;
            return Ok(());
        }
        let note = |state: &str, ok: Option<bool>| {
            let text = serde_json::json!({"phase": "output_encoding", "state": state, "ok": ok}).to_string();
            if let Err(error) = engine.append_log(id, "info", &text) { tracing::warn!("run {id}: {error}"); }
        };
        note("begin", None);
        // Its outputs encoded, then saved: the end of a run says what it does too (cl-921).
        say(engine, id, "encoding the outputs");
        let blob_scope = engine.blob_scope_for_run(id)?;
        let blob_auth = device_executor::BlobAuth {
            store: engine.blobs(),
            scope: &blob_scope,
            owner: id,
        };
        let encoded = device_executor::postprocess_inline(&self.spool, &self.reply, Some(&blob_auth));
        note("end", Some(encoded.is_ok()));
        let outcome = if engine.get(id)?.cancel_actor.is_some() {
            Outcome::Canceled
        } else {
            let result = encoded.and_then(|(value, bindings, inline_blobs)| {
                say(engine, id, "saving the outputs");
                let adjusted = device_executor::adjustments(id, &self.reply);
                engine.managed_result_record_inline(
                    id,
                    &self.spool,
                    value,
                    output_bindings(bindings),
                    &inline_blobs,
                    adjusted,
                )
            });
            match result {
                Ok(result) => Outcome::Completed(result),
                Err(error) => Outcome::Failed(Failure::custody(&error.to_string())),
            }
        };
        // Journal publication is after custody, and atomically respects a cancellation that
        // arrived after the last check.
        engine.finish(id, outcome)?;
        Ok(())
    }
}

/// Shared state passed to [`PoolWorkerSpawner`] so permanent 1-GPU workers booted by
/// `NodeScheduler` share incarnation persistence, sidecar healing, tenant tracking, and
/// capability caching directly with [`Pool`].
struct SpawnerCtx {
    root: PathBuf,
    incarnation: String,
    config: GpuConfig,
    store: Arc<Store>,
    /// Envelope entry per ordinal `0..N` (paired with canonical [`PhysicalGpuId`]).
    device_entries: Vec<(String, PhysicalGpuId)>,
    worker_incarnations: Arc<Mutex<BTreeMap<String, u64>>>,
    sidecar_healer: Arc<Mutex<Option<Arc<crate::machine::local_sidecars::SidecarHealer>>>>,
    strassen_capabilities: Arc<Mutex<BTreeMap<(PathBuf, bool), CachedStrassenCapabilities>>>,
    models: Arc<Mutex<BTreeMap<u32, ExecutorModels>>>,
    levels: Arc<Mutex<BTreeMap<ConstructionLaneKey, ResidentLevel>>>,
    resident_accounting: Arc<Mutex<BTreeMap<ConstructionLaneKey, ResidentAccounting>>>,
    tenants: memory::Tenants,
    serving: Arc<Serving>,
    worker_leases: Arc<WorkerLeaseTable>,
    memo: Option<Arc<crate::memo::Memo>>,
    launcher: Arc<crate::child_launcher::ChildLauncher>,
}

impl SpawnerCtx {
    /// With the folder of the kernels and the one of NVIDIA's package.
    fn executor_environment_with_sidecars(&self) -> io::Result<(BTreeMap<String, String>, Option<PathBuf>, Option<PathBuf>)> {
        let mut environment = self.config.environment.clone();
        let mut sidecar_dir = self.config.sidecar_dir.clone();
        let mut cuda_runtime = None;
        let healer = self.sidecar_healer.lock().unwrap().clone();
        if let Some(healer) = healer {
            match healer.ensure_ready().map_err(io::Error::other)? {
                Some(provisioned) => {
                    crate::machine::local_sidecars::apply_executor_env_refresh(
                        &mut environment,
                        &provisioned,
                    );
                    sidecar_dir = Some(provisioned.lib_dir);
                    cuda_runtime = provisioned.cuda_runtime;
                }
                None => {
                    sidecar_dir = None;
                }
            }
        }
        Ok((environment, sidecar_dir, cuda_runtime))
    }

    fn ephemeral_tmp(&self) -> io::Result<Option<PathBuf>> {
        let Some(ephemeral) = &self.config.ephemeral_root else {
            return Ok(None);
        };
        let tmp = ephemeral.join("tmp");
        fs::create_dir_all(&tmp)?;
        platform::durable::set_mode(&tmp, 0o700)?;
        Ok(Some(tmp))
    }

    fn endpoint(&self) -> io::Result<(PathBuf, PathBuf, File)> {
        let base = match self.config.memory_root.as_ref().or(self.config.ephemeral_root.as_ref()) {
            Some(root) => root.join("executors"),
            None => self.root.clone(),
        };
        fs::create_dir_all(&base)?;
        let root = base.join(crate::uuid::simple());
        fs::create_dir(&root)?;
        let directory = platform::durable::open_dir(&root)?;
        #[cfg(target_os = "linux")]
        let socket = PathBuf::from(format!(
            "/proc/{}/fd/{}/executor",
            std::process::id(),
            std::os::fd::AsRawFd::as_raw_fd(&directory)
        ));
        #[cfg(not(target_os = "linux"))]
        let socket = crate::device_executor::socket_path(&root, "executor")?;
        Ok((root, socket, directory))
    }

    fn allocate_incarnation_keys(&self, keys: &[String], min_incarnation: u64) -> io::Result<u64> {
        let mut counters = self.worker_incarnations.lock().unwrap();
        let current = keys
            .iter()
            .filter_map(|k| counters.get(k).copied())
            .max()
            .unwrap_or(0);
        let next = current.saturating_add(1).max(min_incarnation).max(1);
        let mut updated = counters.clone();
        for key in keys {
            updated.insert(key.clone(), next);
        }
        if !self.config.zero_trace {
            save_worker_incarnations(&self.root, &updated)?;
        }
        *counters = updated;
        Ok(next)
    }

    fn record_hello(&self, native: &crate::native_executor::NativeExecutor, hello: &executor_api::Hello) {
        let (path, multi_call) = match native {
            crate::native_executor::NativeExecutor::Strassen(path) => (path.as_path(), false),
            crate::native_executor::NativeExecutor::StrassenMultiCall(path) => (path.as_path(), true),
            _ => return,
        };
        let canonical = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let stamp = binary_file_stamp(&canonical);
        let schema_hash = hello.sidecar_schema_hash.as_deref().filter(|s| !s.is_empty()).map(str::to_owned);
        let sidecar_sha256 = hello.sidecar_sha256.as_deref().filter(|s| !s.is_empty()).map(str::to_owned);
        let mut cache = self.strassen_capabilities.lock().unwrap();
        cache.insert(
            (canonical, multi_call),
            CachedStrassenCapabilities {
                stamp,
                option_b_worker: hello.option_b_worker > 0,
                parallel_capabilities: hello.parallel_capabilities.clone(),
                sidecar_schema_hash: schema_hash,
                sidecar_sha256,
                probe_failed: false,
            },
        );
    }
}

struct PoolWorkerSpawner {
    ctx: Arc<SpawnerCtx>,
}

impl WorkerSpawner for PoolWorkerSpawner {
    fn has_runtime(&self) -> bool {
        self.ctx.config.broken.is_none()
            && crate::native_executor::NativeDiscovery::from_env()
                .runtime_bin
                .ok()
                .flatten()
                .is_some()
    }

    fn next_incarnation(&self, gpu: &PhysicalGpuId, min_incarnation: u64) -> io::Result<u64> {
        let mut keys = vec![gpu.as_str().to_owned()];
        if let Some((entry, _)) = self.ctx.device_entries.iter().find(|(_, id)| id == gpu) {
            if entry != gpu.as_str() {
                keys.push(entry.clone());
            }
        }
        self.ctx.allocate_incarnation_keys(&keys, min_incarnation)
    }

    fn spawn_worker(
        &self,
        gpu: &PhysicalGpuId,
        ordinal: u32,
        incarnation: u64,
        multi_gpu: bool,
    ) -> io::Result<Option<SpawnedWorker>> {
        if self.ctx.config.broken.is_some() {
            return Ok(None);
        }
        let native = match crate::native_executor::NativeDiscovery::from_env().runtime_bin {
            Ok(Some(resolved)) => resolved.into_strassen_executor(),
            _ => return Ok(None),
        };
        let (root, socket, directory) = self.ctx.endpoint()?;
        let mut seal = Seal::prepare(
            self.ctx.config.programs_root(&self.ctx.root),
            &self.ctx.incarnation,
            "node-worker",
            gpu.as_str(),
        )?;
        seal.multi_gpu = multi_gpu;
        seal.tensorfs_home = Some(self.ctx.store.root().to_path_buf());
        seal.ephemeral_tmp = self.ctx.ephemeral_tmp()?;
        let (environment, sidecar_dir, cuda_runtime) = self.ctx.executor_environment_with_sidecars()?;
        let config = ExecutorConfig {
            native: native.clone(),
            root: root.clone(),
            socket,
            environment,
            seal,
            generation_hold: None,
            cgroup_namespace: Some(platform::contain::namespace(
                self.ctx.root.parent().unwrap_or(&self.ctx.root),
            )),
            ephemeral_logs: self.ctx.config.zero_trace,
            sidecar_dir,
            cuda_runtime,
        };
        let mut executor = DeviceExecutor::spawn_owned_with_incarnation(
            config,
            Some(incarnation),
            &self.ctx.launcher,
            |_, _| Ok(()),
        )?;
        self.ctx.record_hello(&native, &executor.hello);
        executor.retain_until_exit(directory);
        executor.keep_memo(self.ctx.memo.clone());
        let line = (executor.hello.releases > 0).then(|| executor.line());
        self.ctx.models.lock().unwrap().insert(
            executor.birth.pid,
            ExecutorModels {
                line,
                hello_leases: executor.hello.active_leases.clone(),
                ..Default::default()
            },
        );
        executor.retain_until_exit(ModelsEntry {
            models: Arc::downgrade(&self.ctx.models),
            tenants: Arc::downgrade(&self.ctx.tenants),
            levels: Arc::downgrade(&self.ctx.levels),
            resident_accounting: Arc::downgrade(&self.ctx.resident_accounting),
            pid: executor.birth.pid,
            birth: executor.birth.clone(),
            owner: WorkerLeaseOwner::Permanent {
                gpu: gpu.clone(),
                incarnation,
            },
            leases: Arc::clone(&self.ctx.worker_leases),
        });
        if let Ok(Some(exact)) = Exact::open(&executor.birth) {
            self.ctx.tenants.lock().unwrap().insert(
                executor.birth.pid,
                Tenant {
                    plan: format!("node-worker-{ordinal}"),
                    start: ordinal as usize,
                    width: 1,
                    exact,
                },
            );
        }
        let serving_id = self.ctx.serving.next.fetch_add(1, Ordering::Relaxed);
        self.ctx
            .serving
            .held
            .lock()
            .unwrap()
            .insert(serving_id, Vec::new());
        executor.retain_until_exit(ServingHold {
            serving: self.ctx.serving.clone(),
            id: serving_id,
        });
        let read_stream = executor.clone_read_stream()?;
        let writer = executor.writer_arc();
        let exact = executor.clone_exact().ok();
        let pid = Some(executor.birth.pid);
        let birth = Some(executor.birth.clone());
        let root_path = executor.root_path().to_path_buf();
        let hello = executor.hello.clone();
        Ok(Some(SpawnedWorker::new(
            hello,
            read_stream,
            writer,
            pid,
            birth,
            root_path,
            Some(executor),
            exact,
        )))
    }

    fn on_worker_hello(&self, _gpu: &PhysicalGpuId, hello: &executor_api::Hello) {
        if let Ok(Some(resolved)) = crate::native_executor::NativeDiscovery::from_env().runtime_bin {
            self.ctx.record_hello(&resolved.into_strassen_executor(), hello);
        }
    }
}

/// Run `id`'s stage while Engine starts its executor, loads its models, and encodes and saves its outputs (cl-921): each phase in
/// words, where the Runtime says none of its own.
fn say(engine: &Engine, id: &str, stage: &str) {
    // At the count it reached: a count never goes back, and a stage said at less is no news.
    let units = engine.get(id).map_or(0, |record| record.completed_units);
    let _ = engine.observe_progress(id, units, serde_json::json!({"stage": stage, "step_ms": 0.0}).to_string());
}

/// Extract a concise, human-readable model slug from a binding's `model` or `package` field
/// (e.g. `"qwen/qwen-4-35b-a3b@0.1.0"` -> `"qwen-4-35b-a3b"`, `"minimax/minimax-h3-image"` ->
/// `"minimax-h3-image"`). Skips empty values and ephemeral adapter view hashes (`view-<hex>`).
fn short_model_name(raw: &str) -> Option<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let without_ver = trimmed.split('@').next().unwrap_or(trimmed).trim();
    let without_scheme = without_ver.strip_prefix("hf://").unwrap_or(without_ver);
    let short = without_scheme.rsplit('/').next().unwrap_or(without_scheme).trim();
    if short.is_empty() || (short.starts_with("view-") && short.len() > 16) {
        return None;
    }
    Some(short)
}

/// Describe the model load ahead of `Command::Load` with concrete context (model name(s),
/// total encoded size when known, and target GPU lane) so the UI always names which model is
/// being loaded instead of generic `"loading the models"` / `"loading 1 model"` (Owner decision
/// 2026-12-18, cl-1410). Matches `stages.json` non-byte-counted entries.
fn loading_models_stage(slots: &[PlanSlot], start: usize, degree: u32) -> String {
    let eager: Vec<&PlanSlot> = slots.iter().filter(|s| !s.on_demand).collect();
    let active: Vec<&PlanSlot> = if eager.is_empty() {
        slots.iter().collect()
    } else {
        eager
    };
    let count = active.len();
    if count == 0 {
        return "loading the models".into();
    }
    let total_bytes: u64 = active.iter().map(|s| s.selected_encoded_bytes).sum();
    let size = if total_bytes >= 1_000_000_000 {
        format!(" ({:.1}GB)", total_bytes as f64 / 1e9)
    } else if total_bytes >= 1_000_000 {
        format!(" ({:.0}MB)", total_bytes as f64 / 1e6)
    } else {
        String::new()
    };
    let target = match degree {
        0 => String::new(),
        1 => format!(" on GPU {start}"),
        n => format!(" on {n} GPUs"),
    };
    let mut names: Vec<&str> = Vec::new();
    for slot in &active {
        if let Some(name) = short_model_name(&slot.binding.model)
            .or_else(|| short_model_name(&slot.binding.package))
        {
            if !names.iter().any(|existing| existing.eq_ignore_ascii_case(name)) {
                names.push(name);
            }
        }
    }
    let what = match names.as_slice() {
        [] => {
            let noun = if count == 1 { "model" } else { "models" };
            format!("{count} {noun}")
        }
        [only] => (*only).to_string(),
        [first, second] => format!("{first}, {second}"),
        [first, rest @ ..] => {
            let noun = if rest.len() == 1 { "model" } else { "models" };
            format!("{first} + {} {noun}", rest.len())
        }
    };
    format!("loading {what}{size}{target}")
}

/// What is constructed, not which entrypoint names it, so entrypoints whose slots build the same
/// models share one construction.
fn built(generation: &str, slots: &[PlanSlot], degree: u32) -> io::Result<String> {
    let application = slots.first().map_or("", |slot| slot.binding.application.as_str());
    let built: Vec<PlanSlot> = slots.iter().cloned()
        .map(|mut slot| { slot.binding.model_binding_path.clear(); slot }).collect();
    Ok(format!("gpu-{}", canonical_digest(serde_json::json!({"generation": generation,
        "application": application, "slots": built, "degree": degree}))?))
}
fn construction(generation: &str, slots: &[PlanSlot], degree: u32) -> io::Result<String> {
    Ok(format!("gpu-{}", name_here(&built(generation, slots, degree)?)))
}

/// What `digest` is called here: by the workers, the scheduler, its journal and the logs alike. Each start has names of its own.
fn name_here(digest: &str) -> String {
    use aws_lc_rs::hmac;
    static KEY: std::sync::LazyLock<hmac::Key> = std::sync::LazyLock::new(|| {
        hmac::Key::generate(hmac::HMAC_SHA256, &aws_lc_rs::rand::SystemRandom::new()).expect("random bytes")
    });
    tensorfs::sha256::hex(hmac::sign(&KEY, digest.as_bytes()).as_ref())
}

/// At the first start with names of its own: what earlier ones wrote with other names goes.
fn forget_old_names(root: &Path, logs: &Path) -> io::Result<()> {
    let named = root.join("names-of-its-own");
    if named.exists() { return Ok(()) }
    let journal = |end: &str| root.join(format!("{}{end}", crate::scheduler::SCHEDULER_WAL_FILE));
    for old in [journal(""), journal("-wal"), journal("-shm"), logs.join("memory.log"), logs.join("memory.log.1")] {
        match fs::remove_file(old) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
            _ => {}
        }
    }
    fs::write(named, "")
}

/// Executors' key: the package environment's App and degree. Every construction of it on a lane
/// loads into one process, whose Runtime decides where their weights live (xs-113).
fn environment(generation: &str, application: &str, degree: u32) -> io::Result<String> {
    Ok(format!("env-{}", name_here(&canonical_digest(serde_json::json!({"generation": generation,
        "application": application, "degree": degree}))?)))
}

/// Canonical Strassen binary identifier for unified per-GPU-lane `gpu-worker` pooling (`#4301`)
/// and node-daemon map keying, keeping standalone `gpu-worker` and unified `cozy __gpu_worker`
/// distinct even if both ever pointed to the same path (`#4429`).
fn strassen_daemon_key(binary: &Path, multi_call: bool) -> String {
    let canonical = fs::canonicalize(binary).unwrap_or_else(|_| binary.to_path_buf());
    let mut key = canonical.to_string_lossy().into_owned();
    if multi_call {
        key.push_str(":multi_call");
    }
    key
}

/// Canonical Strassen binary identifier for unified per-GPU-lane `gpu-worker` pooling (`#4301`).
/// Returns `None` for sandboxed `.wasm` plugins.
fn canonical_strassen_binary(native: Option<&crate::native_executor::NativeExecutor>) -> Option<String> {
    match native {
        Some(crate::native_executor::NativeExecutor::Strassen(path)) => {
            Some(strassen_daemon_key(path, false))
        }
        Some(crate::native_executor::NativeExecutor::StrassenMultiCall(path)) => {
            Some(strassen_daemon_key(path, true))
        }
        _ => None,
    }
}

/// Canonical Strassen binary identifier for attaching to the shared multi-lane `gpu-worker`
/// node daemon (`#4346`, `#4591`).
///
/// Owner decision (2026-12-15):
/// Unified executor key for native Strassen (`gpu-worker`) on a GPU lane (`#4301`): keyed by
/// canonical Strassen binary + degree (NOT per model package/generation), eliminating duplicate
/// ~500 MiB CUDA contexts and unifying the in-process host-RAM LRU & chunk-SHA dedup pools.
fn unified_strassen_environment(binary: &str, degree: u32) -> io::Result<String> {
    Ok(format!(
        "env-strassen-{}",
        canonical_digest(serde_json::json!({
            "runtime": "gpu-worker",
            "binary": binary,
            "degree": degree,
        }))?
    ))
}

fn canonical_digest(value: serde_json::Value) -> io::Result<String> {
    let canonical = serde_json_canonicalizer::to_vec(&value).map_err(io::Error::other)?;
    Ok(tensorfs::sha256::hex_digest(&canonical))
}

fn prepare_request(record: &Execution, plan: &Plan, project_scope: Option<String>) -> PrepareRequest {
    PrepareRequest {
        request_id: String::new(),
        construction: plan.construction.clone(),
        entrypoint: plan.entrypoint.clone(),
        payload: executor_api::Json(record.invocation.input.clone()),
        attention_kernel: record.invocation.attention_kernel.clone(),
        bits: plan.bits(),
        input_metadata: record.invocation.inputs.iter().map(|i| (i.input_id.clone(), InputMetadata {
            input_id: i.input_id.clone(), media_type: i.media_type.clone(), digest: i.digest.clone(),
            length: i.length, order: i.order.into(),
        })).collect(),
        project_scope,
    }
}

/// An App of an environment: `(generation, application)`. Executors are keyed by it.
type App = (String, String);

/// What a GPU that drives a display keeps free at the driver beside a run, past what varena
/// samples (the display's standing use, the run's context): as much again as the display's
/// programs use now (a browser, a second monitor), and [`DISPLAY_MARGIN`] for the driver's own
/// allocations (the 10-13 freeze logged NV_ERR_NO_MEMORY on shadow fault buffers), never under
/// [`DISPLAY_FLOOR`]. An executor's own outside bytes grew about 50 MiB past a fresh process's
/// 464 MiB on a 4090 (runs 40835-40850); varena keeps its 128 MiB slack on top.
pub(crate) const DISPLAY_MARGIN: u64 = 256 << 20;
pub(crate) const DISPLAY_FLOOR: u64 = 384 << 20;

/// The manifests live executors read. A download's GC must not evict them: an evicted file a
/// session still reads frees no disk and breaks the session's next load.
#[derive(Default)]
struct Serving {
    next: std::sync::atomic::AtomicU64,
    held: Mutex<BTreeMap<u64, Vec<String>>>,
}
/// One executor's entry in `Serving`, removed when its process has exited.
struct ServingHold {
    serving: Arc<Serving>,
    id: u64,
}
impl Drop for ServingHold {
    fn drop(&mut self) {
        self.serving.held.lock().unwrap().remove(&self.id);
    }
}

pub(crate) struct Pool {
    root: PathBuf,
    serving: Arc<Serving>,
    /// Scopes JIT caches to this machine run; earlier runs' scopes are removed at start.
    incarnation: String,
    config: GpuConfig,
    store: Arc<Store>,
    /// Single-authority bounded per-worker-incarnation TensorFS lease registry (`C2`).
    worker_leases: Arc<WorkerLeaseTable>,
    /// This machine's memory log, in its store's `logs`.
    notes: MemoryLog,
    /// Single node-wide host-RAM budget ledger shared across GPU workers.
    host_budget: Arc<crate::scheduler::HostRamBudget>,
    /// What the folder in memory that encrypted projects' files are kept in had room for as the engine started.
    files_room: u64,
    /// The runs that keep files in it (`FilesHold`).
    files_held: Mutex<BTreeSet<RunKey>>,
    /// Monotonic per-GPU worker incarnation counters (`worker-incarnations.json`).
    worker_incarnations: Arc<Mutex<BTreeMap<String, u64>>>,
    /// Authoritative single-threaded Option B `Engine::NodeScheduler` reactor (`cl-1443`, `cl-1444`).
    scheduler: Arc<NodeScheduler>,
    /// Per-GPU refcount of active permanent-worker (`gpu-worker`) calls; prevents standalone
    /// grants from issuing `Command::Release` to a Tier-1 co-resident or Tier-2 suspended worker.
    active_permanent_gpus: Arc<Mutex<BTreeMap<PhysicalGpuId, usize>>>,
    /// Canonical per-ordinal physical GPU identifiers matching `devices` (`0..N-1`).
    gpu_ids: Vec<PhysicalGpuId>,
    /// Idle deviceless CPU executors, least recently used first.
    deviceless: Mutex<Vec<StandaloneWorker>>,
    /// Set once the pool stops: returning standalone workers are terminated instead of cached.
    stopped: std::sync::atomic::AtomicBool,
    /// Every live executor's constructions and what its calls run on (`tfs-303`), by PID.
    models: Arc<Mutex<BTreeMap<u32, ExecutorModels>>>,
    /// How often a call used any of them.
    uses: std::sync::atomic::AtomicU64,
    /// Every live GPU executor process, with exact exit ownership.
    tenants: memory::Tenants,
    /// Each caller's warm set, in the order it sent it.
    members: Mutex<BTreeMap<String, WarmSet>>,
    /// One pass over the warm sets at a time.
    keeping: Mutex<()>,
    /// Each construction a live GPU worker holds, by [`ConstructionLaneKey`].
    levels: Arc<Mutex<BTreeMap<ConstructionLaneKey, ResidentLevel>>>,
    /// Per-(ordinal, construction) LRU order & estimated VRAM bytes for surgical eviction (`#5158`).
    resident_accounting: Arc<Mutex<BTreeMap<ConstructionLaneKey, ResidentAccounting>>>,
    resident_use_seq: std::sync::atomic::AtomicU64,
    /// Each envelope GPU and its measurement book, in envelope order.
    devices: Vec<Device>,
    /// Every pair of its GPUs reaches the other over NVLink (NVML).
    nvlinked: bool,
    /// Rich pairwise GPU interconnect topology probed once at startup via NVML.
    interconnect: api::machine::InterconnectClass,
    /// Woken by memory events and `NodeScheduler` snapshot changes.
    engine: std::sync::OnceLock<Weak<Engine>>,
    /// The machine's downloader, which knows the folder of shared models.
    machine: std::sync::OnceLock<Arc<crate::origin::Machine>>,
    /// The host rule's watcher, while the pool lives.
    host: Option<Arc<memory::Host>>,
    /// Held while the pool lives: the thread blocked on measurement events ends with it.
    events: Option<memory::Reacting>,
    /// Idle standalone/deviceless executors watched for exit once the pool is built.
    exits: std::sync::OnceLock<Exits>,
    /// Disk stall watcher handle: stopped and joined on pool shutdown/drop.
    disk_watch: Mutex<Option<crate::disk::DiskWatch>>,
    /// Memoized Model methods' results, shared by every run on this machine.
    memo: Option<Arc<crate::memo::Memo>>,
    private_memos: Mutex<BTreeMap<(String, u64), Arc<crate::memo::Memo>>>,
    /// The calls running on its GPUs, by request: the host rule reads them.
    running: memory::Running,
    /// Driver faults that failed no run, by GPU: the next run ending there carries them.
    unreported: Mutex<Vec<(usize, String)>>,
    /// GPUs out of service, by killed executor stuck in the kernel (`cl-935`).
    lost: Mutex<BTreeMap<u32, Lost>>,
    /// GPUs put out of service by hardware-fatal NVML faults (`cl-1415` / RB-2).
    hardware_faults: Mutex<BTreeMap<usize, String>>,
    /// GPUs out of service, by envelope index: foreign processes holding memory at startup (`cl-935`).
    foreign: Mutex<BTreeMap<usize, Foreign>>,
    /// Stop signal and join handle for the `gpu-foreign` watcher thread.
    foreign_watch: Mutex<Option<ForeignWatch>>,
    /// The host's ledger, supervised: an executor's exit is told to it, as to each GPU's.
    #[cfg(target_os = "linux")]
    host_ledger: std::sync::OnceLock<Arc<varena::ledger::Table>>,
    /// Shutdown flag and join handles for `gpu-ledger-N` and `host-ledger` supervisor threads.
    #[cfg(target_os = "linux")]
    ledger_stop: Arc<std::sync::atomic::AtomicBool>,
    #[cfg(target_os = "linux")]
    ledger_threads: Mutex<Vec<std::thread::JoinHandle<()>>>,
    /// Predicted requests whose weights it puts on a GPU while idle (`cl-1123`).
    ahead: load_ahead::Ahead,
    stage_next: stage_next::StageNext,
    /// Optional single-flight on-demand sidecar self-healer checked before spawning native workers.
    sidecar_healer: Arc<Mutex<Option<Arc<crate::machine::local_sidecars::SidecarHealer>>>>,
    /// Stamp-keyed cache of the active on-disk GPU kernel sidecar's real SHA-256 & ABI schema hash.
    active_sidecar_cache: Arc<crate::machine::local_sidecars::ActiveSidecarCache>,
    /// Cached Option B per-GPU worker `Hello` capabilities keyed by `(canonical_binary, multi_call)`.
    strassen_capabilities: Arc<Mutex<BTreeMap<(PathBuf, bool), CachedStrassenCapabilities>>>,
    /// Serializes cold one-shot `Hello` capability probes without blocking non-probing readers.
    strassen_probe_lock: Mutex<()>,
    /// Shared spawner context used by both `NodeScheduler`'s permanent workers and standalone workers.
    spawner_ctx: Arc<SpawnerCtx>,
    /// In-process cache of compiled weightless `cozy:package@0.3.0` `.wasm` packages keyed by SHA-256.
    wasm_packages: Arc<crate::wasm_exec::CompiledPackageCache>,
    // Drop worker custody before ending the actual spawning thread.
    launcher: Arc<crate::child_launcher::ChildLauncher>,
}

#[derive(Clone, Debug)]
struct CachedStrassenCapabilities {
    stamp: Option<(u64, Option<std::time::SystemTime>)>,
    option_b_worker: bool,
    parallel_capabilities: Vec<executor_api::ParallelCapability>,
    sidecar_schema_hash: Option<String>,
    sidecar_sha256: Option<String>,
    probe_failed: bool,
}

fn binary_file_stamp(path: &Path) -> Option<(u64, Option<std::time::SystemTime>)> {
    let meta = fs::metadata(path).ok()?;
    Some((meta.len(), meta.modified().ok()))
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.scheduler.stop();
        self.stop_watchers();
    }
}
/// A killed executor process stuck in the kernel and the GPUs whose memory it holds (cl-935): they
/// are out of service until it exits.
#[derive(Clone, Debug)]
pub(crate) struct Lost {
    pub stuck: platform::contain::Stuck,
    /// Each GPU by its index (`nvidia-smi`'s), with the bytes the driver showed held there.
    pub gpus: Vec<(u32, u64)>,
}

/// A GPU in use at this machine run's start by processes it doesn't own (cl-935).
#[derive(Clone, Debug)]
pub(crate) struct Foreign {
    at: std::time::Instant,
    /// Its bytes in use then, and the driver's pids for them (a container's are the host's).
    bytes: u64,
    pids: Vec<u32>,
    /// Those of them this machine ended: its own earlier executors.
    ended: Vec<u32>,
}

/// What a GPU uses with nothing on it (the driver's own reserve) stays under this.
const IDLE_USE: u64 = 1 << 30;
/// Ordered ancestor run keys for `record` (closest parent -> outermost GPU ancestor / root) so
/// children spawned across intermediate deviceless CPU workflows still link to their parked GPU
/// ancestor in `NodeScheduler` (`GEMINI-NEXT-11` §4 #5 Hang 1).
fn ancestor_run_keys(engine: &Engine, record: &Execution) -> Vec<RunKey> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    let mut cur = record.invocation.parent.clone();
    for _ in 0..16 {
        if cur.is_empty() || !seen.insert(cur.clone()) {
            break;
        }
        out.push(engine.run_key(&cur));
        match engine.get(&cur) {
            Ok(anc) => cur = anc.invocation.parent,
            Err(_) => break,
        }
    }
    if !record.invocation.family.is_empty() && seen.insert(record.invocation.family.clone()) {
        out.push(engine.run_key(&record.invocation.family));
    }
    out
}

/// Conservative disk-to-VRAM cold-load throughput (1.2 GiB/s) used to estimate `JobSpec::cold_load_ms`.
const SOONEST_COLD_LOAD_BYTES_PER_SEC: u64 = 1_288_490_189;

fn estimate_load_ms(model_bytes: u64, bytes_per_sec: u64) -> u64 {
    if model_bytes == 0 || bytes_per_sec == 0 {
        return 0;
    }
    ((u128::from(model_bytes) * 1000) / u128::from(bytes_per_sec)).min(u128::from(u64::MAX)) as u64
}

/// Whether `pid`, as this machine sees it, is a Cozy executor of an earlier run of THIS machine:
/// a native `gpu-worker` worker that doesn't descend from this run AND belongs to this machine's
/// containment namespace or root directory (`cl-1416` / RB-9), so starting one Cozy engine never
/// SIGKILLs another same-UID Cozy engine's live executors.
fn earlier_executor(pid: u32, roots: &[&Path], namespace: &str) -> bool {
    let cmdline = fs::read(format!("/proc/{pid}/cmdline")).unwrap_or_default();
    let args: Vec<&[u8]> = cmdline.split(|b| *b == 0).filter(|a| !a.is_empty()).collect();
    let has_connect = args.iter().any(|arg| *arg == b"--connect");
    let exe_name = args
        .first()
        .and_then(|a| a.rsplit(|b| *b == b'/').next())
        .unwrap_or(&[]);
    let executor = args
        .iter()
        .any(|arg| *arg == b"__gpu_worker" || *arg == b"__cozy_wasm_gpu_worker")
        || (has_connect && exe_name == b"gpu-worker");
    if !executor {
        return false;
    }
    let (own, mut at) = (std::process::id(), pid);
    for _ in 0..64 {
        if at == own {
            return false;
        }
        let stat = fs::read_to_string(format!("/proc/{at}/stat")).unwrap_or_default();
        match stat.rsplit_once(") ").and_then(|(_, rest)| rest.split_whitespace().nth(1)?.parse::<u32>().ok()) {
            Some(parent) if parent > 1 => at = parent,
            _ => break,
        }
    }
    if platform::contain::pid_in_namespace(pid, namespace) {
        return true;
    }
    // Fallback when cgroup/environ is unavailable: match `--root <dir>` or `--home <dir>` against
    // this machine's own executor root / ephemeral root.
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if *arg == b"--root" || *arg == b"--home" {
            if let Some(val) = iter.next() {
                if let Ok(path_str) = std::str::from_utf8(val) {
                    let arg_path = Path::new(path_str);
                    if roots.iter().any(|root| arg_path.starts_with(root)) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Life handle for the `gpu-foreign` watcher thread.
struct ForeignWatch {
    signal: Arc<platform::signal::Signal>,
    stop: Arc<std::sync::atomic::AtomicBool>,
    thread: std::thread::JoinHandle<()>,
}

/// While the pool lives, its idle executors are watched for their exit: one killed or crashed
/// while idle leaves the pool and is reaped at once, never left a zombie until the next call.
/// Stopped or dropped with the pool, its thread ends and is joined.
struct Exits {
    changed: Arc<platform::signal::Signal>,
    stop: Arc<std::sync::atomic::AtomicBool>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}
impl Exits {
    fn watch(pool: Weak<Pool>) -> io::Result<Exits> {
        let changed = Arc::new(platform::signal::Signal::new().map_err(io::Error::other)?);
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (woken, stopped) = (changed.clone(), stop.clone());
        let thread = std::thread::Builder::new().name("executor-exits".into()).spawn(move || loop {
            if stopped.load(Ordering::Acquire) {
                return;
            }
            let Some(handles) = pool.upgrade().map(|pool| pool.idle_handles()) else { return };
            let waitables: Vec<_> = std::iter::once(woken.waitable()).chain(handles.iter().map(waitable)).collect();
            let ready = match platform::signal::wait_any(&waitables) {
                Ok(ready) => ready,
                Err(error) => return tracing::warn!("executor exits: {error}"),
            };
            woken.clear();
            if stopped.load(Ordering::Acquire) {
                return;
            }
            if ready.iter().any(|ready| ready.index > 0) {
                let Some(pool) = pool.upgrade() else { return };
                pool.reap();
            }
        })?;
        Ok(Exits { changed, stop, thread: Mutex::new(Some(thread)) })
    }
    /// The idle executors changed: watch the new set.
    fn changed(&self) {
        self.changed.set();
    }
    fn stop(&self) {
        self.stop.store(true, Ordering::Release);
        self.changed.set();
        if let Some(handle) = self.thread.lock().unwrap_or_else(|e| e.into_inner()).take() {
            if handle.thread().id() != std::thread::current().id() {
                let _ = handle.join();
            }
        }
    }
}
impl Drop for Exits {
    fn drop(&mut self) {
        self.stop();
    }
}
#[cfg(unix)]
fn waitable(file: &std::fs::File) -> platform::signal::Waitable<'_> {
    std::os::fd::AsFd::as_fd(file)
}
#[cfg(windows)]
fn waitable(file: &std::fs::File) -> platform::signal::Waitable<'_> {
    std::os::windows::io::AsHandle::as_handle(file)
}
#[cfg(unix)]
fn exit_waitable(exact: &Exact) -> platform::signal::Waitable<'_> {
    std::os::fd::AsFd::as_fd(exact)
}
#[cfg(windows)]
fn exit_waitable(exact: &Exact) -> platform::signal::Waitable<'_> {
    std::os::windows::io::AsHandle::as_handle(exact)
}

struct Device {
    entry: String,
    /// Its readings; None where the inventory does not name this GPU.
    memory: Option<Arc<memory::Gpu>>,
    /// What its executors hold and ask for. They and it meet here without any wire.
    #[cfg(target_os = "linux")]
    ledger: Option<Arc<varena::ledger::Table>>,
    /// Open while it drove a display at the pool's start: its use is read for each request.
    display: Option<platform::gpu::Device>,
}

pub(crate) struct WakeOnExit(pub(crate) Weak<Engine>);
impl Drop for WakeOnExit {
    fn drop(&mut self) {
        if let Some(engine) = self.0.upgrade() {
            engine.notify_activity();
        }
    }
}

/// Whether an accepted call waits in the queue for a GPU: any, or of `root` or an older root
/// (across all unlocked scopes).
fn gpu_request_queued(engine: &Engine, root: Option<&RootKey>) -> bool {
    for scope in engine.dispatch_scopes() {
        let matched = crate::sealed_vault::within_scope_opt(scope.as_deref(), || {
            engine.ready().is_ok_and(|ready| {
                ready.iter().any(|record| {
                    if record.invocation.degree == 0 {
                        return false;
                    }
                    match root {
                        None => true,
                        Some(rk) if rk.scope == scope => record.root_seq() <= rk.seq,
                        Some(_) => true,
                    }
                })
            })
        });
        if matched {
            return true;
        }
    }
    false
}

/// Apply the same per-device rule when recording a run, looking up timings
/// and publishing the cap to Calcifer. An unknown capacity cannot establish
/// that a configured limit is redundant.
pub(crate) fn effective_memory_limit(limit: Option<u64>, capacity: u64) -> Option<u64> {
    limit.filter(|&bytes| bytes > 0 && (capacity == 0 || bytes < capacity))
}

/// What each step of the scheduler wakes: a look at the host's RAM (a run that ended leaves a worker that may hold some),
/// and the engine.
fn woken(host: Option<Arc<memory::Host>>, engine: Weak<Engine>) -> Arc<dyn Fn() + Send + Sync> {
    Arc::new(move || {
        if let Some(host) = &host {
            host.nudge();
        }
        if let Some(engine) = engine.upgrade() {
            engine.notify_activity();
        }
    })
}

impl Pool {
    /// The `PATH` its model processes start with.
    pub(crate) fn process_path(&self) -> Option<Vec<PathBuf>> {
        self.config.environment.get("PATH").map(|path| std::env::split_paths(path).collect())
    }

    pub(crate) fn new(root: &Path, config: GpuConfig, store: Arc<Store>) -> io::Result<Arc<Self>> {
        Self::new_with_spawner(root, config, store, None)
    }

    fn new_with_spawner(
        root: &Path,
        config: GpuConfig,
        store: Arc<Store>,
        spawner_override: Option<Arc<dyn WorkerSpawner>>,
    ) -> io::Result<Arc<Self>> {
        Self::with_ram(root, config, store, spawner_override, crate::scheduler::HostRamBudget::default_node_host_budget_bytes())
    }

    /// `ram`: the bytes of the computer's RAM its workers and the files kept there share.
    fn with_ram(
        root: &Path,
        config: GpuConfig,
        store: Arc<Store>,
        spawner_override: Option<Arc<dyn WorkerSpawner>>,
        ram: u64,
    ) -> io::Result<Arc<Self>> {
        fs::create_dir_all(root)?;
        let logs = store.root().join("logs");
        if let Err(error) = forget_old_names(root, &logs) {
            tracing::warn!("files with an earlier start's names stay until the next start: {}", crate::private_io::kind(&error));
        }
        let notes = MemoryLog::at(logs);
        platform::process::raise_fd_limit();
        let envelope = config.envelope();
        let incarnation = crate::uuid::simple();
        crate::launch_identity::remove_stale_jit(root, &incarnation);
        remove_old_executor_roots(root);
        let tenants = memory::Tenants::default();
        let devices: Vec<Device> = envelope
            .iter()
            .map(|entry| {
                #[cfg(target_os = "linux")]
                let open = || {
                    memory::row(entry, &config.inventory)
                        .and_then(|row| varena::ledger::parse_uuid(&row.device_uuid))
                        .and_then(|uuid| {
                            varena::ledger::Table::open(&uuid)
                                .map_err(|error| tracing::warn!("GPU {entry} has no ledger: {error}"))
                                .ok()
                        })
                };
                Device {
                    entry: entry.clone(),
                    memory: memory::Gpu::create(
                        entry,
                        &config.inventory,
                        config.gpu_memory_limit,
                        config.arbiter_managed,
                    )
                    .map(Arc::new),
                    #[cfg(target_os = "linux")]
                    ledger: open().map(Arc::new),
                    display: (!config.arbiter_managed)
                        .then(|| {
                            memory::row(entry, &config.inventory)
                                .and_then(|row| platform::gpu::Device::open(&row.device_uuid).ok())
                                .filter(|device| device.display_active().unwrap_or(false))
                                .inspect(|_| {
                                    tracing::info!(
                                        "GPU {entry} drives a display: each run keeps free what it uses plus {} MiB",
                                        DISPLAY_MARGIN >> 20
                                    )
                                })
                        })
                        .flatten(),
                }
            })
            .collect();
        let running = memory::Running::default();
        let host = memory::Host::watch(config.host.mode, running.clone(), tenants.clone(), &notes);
        let launcher = Arc::new(crate::child_launcher::ChildLauncher::new()?);
        let memo = if config.zero_trace {
            None
        } else {
            Some(Arc::new(crate::memo::Memo::open(root.join("stage-memo"))?))
        };
        let mut initial_worker_incarnations = load_worker_incarnations(root, config.zero_trace)?;
        if !config.zero_trace {
            for dev in &devices {
                if let Some(uuid) = memory::row(&dev.entry, &config.inventory)
                    .map(|r| r.device_uuid.as_str())
                    .filter(|u| !u.is_empty())
                {
                    let entry_val = initial_worker_incarnations.get(&dev.entry).copied().unwrap_or(0);
                    let uuid_val = initial_worker_incarnations.get(uuid).copied().unwrap_or(0);
                    let max_val = entry_val.max(uuid_val);
                    if max_val > 0 {
                        initial_worker_incarnations.insert(dev.entry.clone(), max_val);
                        initial_worker_incarnations.insert(uuid.to_owned(), max_val);
                    }
                }
            }
        }
        let probed_interconnect = if config.arbiter_managed {
            api::machine::InterconnectClass::PcieFast
        } else {
            match platform::gpu::probe_interconnect(
                &envelope.iter().map(String::as_str).collect::<Vec<_>>(),
            ) {
                platform::gpu::InterconnectClass::NvSwitchFull => {
                    api::machine::InterconnectClass::NvSwitchFull
                }
                platform::gpu::InterconnectClass::NvLinkIslands { island_size } => {
                    api::machine::InterconnectClass::NvLinkIslands { island_size }
                }
                platform::gpu::InterconnectClass::PcieFast => {
                    api::machine::InterconnectClass::PcieFast
                }
                platform::gpu::InterconnectClass::PcieSlow => {
                    api::machine::InterconnectClass::PcieSlow
                }
            }
        };
        let host_budget = Arc::new(crate::scheduler::HostRamBudget::new(ram));
        let mut gpu_ids = Vec::with_capacity(devices.len());
        let mut gpu_infos = Vec::with_capacity(devices.len());
        let mut device_entries = Vec::with_capacity(devices.len());
        for (ordinal, dev) in devices.iter().enumerate() {
            let row = memory::row(&dev.entry, &config.inventory);
            let uuid = row
                .map(|r| r.device_uuid.clone())
                .filter(|u| !u.is_empty())
                .unwrap_or_else(|| dev.entry.clone());
            let total_vram = row.map_or(0, |r| r.memory_bytes);
            let effective_vram = match config.gpu_memory_limit.filter(|&l| l > 0) {
                Some(cap) if total_vram > 0 => total_vram.min(cap),
                Some(cap) => cap,
                None => total_vram,
            };
            let gpu_id = PhysicalGpuId::new(uuid);
            gpu_ids.push(gpu_id.clone());
            device_entries.push((dev.entry.clone(), gpu_id.clone()));
            gpu_infos.push(GpuDeviceInfo {
                gpu: gpu_id,
                ordinal: ordinal as u32,
                total_vram_bytes: effective_vram,
            });
        }
        let scheduler_topology = if gpu_infos.len() <= 1 {
            PairwiseTopology::SingleGpu
        } else {
            match probed_interconnect {
                api::machine::InterconnectClass::NvSwitchFull => PairwiseTopology::NvSwitchFull,
                api::machine::InterconnectClass::NvLinkIslands { island_size } => {
                    let size = (island_size as usize).max(1);
                    PairwiseTopology::NvLinkIslands {
                        islands: gpu_ids.chunks(size).map(<[PhysicalGpuId]>::to_vec).collect(),
                    }
                }
                api::machine::InterconnectClass::PcieFast
                | api::machine::InterconnectClass::PcieSlow => PairwiseTopology::PcieOnly,
            }
        };

        let serving = Arc::new(Serving::default());
        let worker_incarnations = Arc::new(Mutex::new(initial_worker_incarnations));
        let sidecar_healer = Arc::new(Mutex::new(None));
        let strassen_capabilities = Arc::new(Mutex::new(BTreeMap::new()));
        let active_sidecar_cache =
            Arc::new(crate::machine::local_sidecars::ActiveSidecarCache::default());
        let models = Arc::new(Mutex::new(BTreeMap::new()));
        let levels = Arc::new(Mutex::new(BTreeMap::new()));
        let resident_accounting = Arc::new(Mutex::new(BTreeMap::new()));
        let worker_leases = Arc::new(WorkerLeaseTable::default());

        let spawner_ctx = Arc::new(SpawnerCtx {
            root: root.to_path_buf(),
            incarnation: incarnation.clone(),
            config: config.clone(),
            store: Arc::clone(&store),
            device_entries,
            worker_incarnations: Arc::clone(&worker_incarnations),
            sidecar_healer: Arc::clone(&sidecar_healer),
            strassen_capabilities: Arc::clone(&strassen_capabilities),
            models: Arc::clone(&models),
            levels: Arc::clone(&levels),
            resident_accounting: Arc::clone(&resident_accounting),
            tenants: tenants.clone(),
            serving: Arc::clone(&serving),
            worker_leases: Arc::clone(&worker_leases),
            memo: memo.clone(),
            launcher: Arc::clone(&launcher),
        });
        let spawner: Arc<dyn WorkerSpawner> = spawner_override.unwrap_or_else(|| {
            Arc::new(PoolWorkerSpawner {
                ctx: Arc::clone(&spawner_ctx),
            })
        });
        let wal_path = (!config.zero_trace).then(|| root.join(crate::scheduler::SCHEDULER_WAL_FILE));
        let scheduler = NodeScheduler::boot_with_leases(
            gpu_infos,
            scheduler_topology,
            Arc::clone(&host_budget),
            spawner,
            wal_path,
            config.zero_trace,
            Arc::clone(&worker_leases),
            config.arbiter_managed,
        )?;
        let files_room = config.memory_root.as_deref().and_then(|root| crate::reclaim::measure(root).ok()).map_or(0, |memory| memory.available);
        scheduler.files_room(files_room);

        let pool = Arc::new_cyclic(|pool: &Weak<Self>| {
            let events = host.clone().and_then(|host| {
                let (pool, watched) = (pool.clone(), Arc::clone(&host));
                let short = move || {
                    if let Some(pool) = pool.upgrade() {
                        pool.host_short(&watched);
                    }
                };
                memory::react(host, short).map_err(|error| tracing::warn!("memory: no memory observation events: {error}")).ok()
            });
            Self {
                exits: std::sync::OnceLock::new(),
                machine: std::sync::OnceLock::new(),
                disk_watch: Mutex::new(None),
                launcher,
                root: root.to_path_buf(),
                serving,
                host_budget,
                files_room,
                files_held: Mutex::default(),
                worker_incarnations,
                scheduler,
                active_permanent_gpus: Arc::new(Mutex::new(BTreeMap::new())),
                gpu_ids,
                nvlinked: matches!(
                    probed_interconnect,
                    api::machine::InterconnectClass::NvSwitchFull
                ) && envelope.len() > 1,
                interconnect: probed_interconnect,
                devices,
                engine: Default::default(),
                host,
                events,
                incarnation,
                config,
                store,
                worker_leases,
                notes,
                deviceless: Mutex::new(Vec::new()),
                stopped: Default::default(),
                models,
                uses: Default::default(),
                tenants,
                members: Mutex::new(BTreeMap::new()),
                keeping: Mutex::new(()),
                levels,
                resident_accounting,
                resident_use_seq: std::sync::atomic::AtomicU64::new(0),
                memo,
                private_memos: Mutex::default(),
                running,
                unreported: Mutex::default(),
                lost: Mutex::default(),
                hardware_faults: Mutex::default(),
                foreign: Mutex::default(),
                foreign_watch: Mutex::default(),
                #[cfg(target_os = "linux")]
                host_ledger: Default::default(),
                #[cfg(target_os = "linux")]
                ledger_stop: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                #[cfg(target_os = "linux")]
                ledger_threads: Mutex::default(),
                ahead: Default::default(),
                stage_next: Default::default(),
                sidecar_healer,
                active_sidecar_cache,
                strassen_capabilities,
                strassen_probe_lock: Mutex::new(()),
                spawner_ctx,
                wasm_packages: Arc::new(crate::wasm_exec::CompiledPackageCache::default()),
            }
        });
        match Exits::watch(Arc::downgrade(&pool)) {
            Ok(exits) => drop(pool.exits.set(exits)),
            Err(error) => tracing::warn!("executor exits are not watched: {error}"),
        }
        #[cfg(target_os = "linux")]
        pool.supervise_ledgers();
        if pool.config.broken.is_some() {
            pool.refresh_out();
        }
        Ok(pool)
    }

    #[cfg(target_os = "linux")]
    fn supervise_ledgers(self: &Arc<Self>) {
        let mut threads = self.ledger_threads.lock().unwrap();
        for (index, table) in self
            .devices
            .iter()
            .enumerate()
            .filter_map(|(index, d)| Some((index, d.ledger.clone()?)))
        {
            let pool = Arc::downgrade(self);
            let stop = self.ledger_stop.clone();
            let watching = std::thread::Builder::new()
                .name(format!("gpu-ledger-{index}"))
                .spawn(move || {
                    table.supervise_until(&stop, |_| pool.upgrade().map(|_| false))
                });
            match watching {
                Ok(handle) => threads.push(handle),
                Err(error) => tracing::warn!("GPU {index}'s idle executors end only with the machine: {error}"),
            }
        }
        match varena::ledger::Table::open_host() {
            Ok(table) => {
                let table = self.host_ledger.get_or_init(|| Arc::new(table)).clone();
                let pool = Arc::downgrade(self);
                let stop = self.ledger_stop.clone();
                let watching = std::thread::Builder::new()
                    .name("host-ledger".into())
                    .spawn(move || {
                        table.supervise_until(&stop, |_| {
                            pool.upgrade().map(|pool| pool.give_host_ram(false).is_some())
                        })
                    });
                match watching {
                    Ok(handle) => threads.push(handle),
                    Err(error) => tracing::warn!("idle executors end for host memory only by the host rule: {error}"),
                }
            }
            Err(error) => tracing::warn!("no host ledger: idle executors end for host memory only by the host rule: {error}"),
        }
    }

    /// Current driver-attributed process usage. Engine owns no GPU allocations.
    pub(crate) fn memory(&self) -> BTreeMap<String, api::machine::GpuMemory> {
        self.devices
            .iter()
            .filter_map(|device| {
                let gpu = device.memory.as_ref()?;
                Some((gpu.uuid.clone(), gpu.status(&self.tenants)?))
            })
            .collect()
    }

    /// The host is short of RAM: one idle holder of it goes, if enough is missing, or else the running ones give some back. A shortage that nobody
    /// can relieve is logged once.
    fn host_short(&self, host: &memory::Host) {
        if host.is_over() {
            self.scheduler.ram_is_back();
        }
        let Some(look) = host.found() else { return };
        let (missing, needed) = (look.room().unsigned_abs(), look.needed());
        let little = !look.is_worth_a_model();
        let mut gone = self.give_host_ram(little);
        if gone.is_some() {
            host.went();
        } else {
            let asked = self.scheduler.give_back_host_ram(GiveBackRam { bytes: missing, needed });
            if !asked && little {
                return;
            }
            let in_vain = host.asked_in_vain();
            // Ended by the kernel, it could take Engine with it.
            if in_vain && look.has_come_to_the_last() {
                gone = self.scheduler.stop_for_host_ram(look.can_wait()).map(|what| (what, vec![]));
            }
            if gone.is_some() {
                host.stopped();
            } else if asked && !in_vain || !host.tell() {
                return;
            }
        }
        let (ended, models) = gone.unwrap_or_default();
        tracing::info!(missing_mib = missing >> 20, ?look, ended, ?models, "the host is short of RAM");
        self.notes.note(serde_json::json!({"event": "host_short", "missing": missing, "look": look, "ended": ended, "models": models}));
    }

    /// Gets RAM back for the computer: ends an idle worker without a GPU, else has the GPU idle the longest let go of the
    /// models that hold any, as its worker reports them. One only in a card's own memory stays (cr-514). None when nobody
    /// idle holds any, or `only_for_runs` and no GPU runs anything.
    fn give_host_ram(&self, only_for_runs: bool) -> Option<(&'static str, Vec<String>)> {
        if (!only_for_runs || self.scheduler.gpu_occupancy().iter().any(|gpu| gpu.busy)) && self.end_idle_deviceless(|_| true) {
            return Some(("deviceless", vec![]));
        }
        self.scheduler.release_host_ram(only_for_runs).map(|(_, models)| ("gpu", models))
    }

    /// The most a run's files may ever take in memory here. At most half of the computer's RAM budget: a job's own share is at most
    /// the other half (`plan_strassen_host_ram_bytes`).
    pub(crate) fn files_room(&self) -> u64 {
        self.files_room.min(self.host_budget.total_budget_bytes() / 2)
    }

    pub(crate) fn fits_in_memory(&self, bytes: u64) -> Result<(), String> {
        let room = self.files_room();
        if room > 0 && bytes <= room { return Ok(()) }
        Err(format!(
            "An encrypted project's files are only ever kept in memory here. This machine has room for {} of them, and this run needs up to {}: run it on one with more memory.",
            crate::reclaim::size(room), crate::reclaim::size(bytes)
        ))
    }

    /// The runs that keep files in memory now.
    pub(crate) fn files_held(&self) -> Vec<RunKey> {
        self.files_held.lock().unwrap_or_else(|e| e.into_inner()).iter().cloned().collect()
    }

    /// Counts the files of `run`, which has no GPU, in the computer's RAM. None: they don't fit now.
    pub(crate) fn hold_files(self: &Arc<Self>, engine: &Arc<Engine>, run: RunKey, bytes: u64) -> Option<FilesHold> {
        let job = self.host_budget.alloc_job_id();
        (bytes == 0 || self.scheduler.hold_files(job, bytes)).then(|| FilesHold::new(self, engine, run, job, bytes).started())
    }

    fn end_idle_deviceless(&self, which: impl Fn(&StandaloneWorker) -> bool) -> bool {
        let victim = {
            let mut idle = self.deviceless.lock().unwrap();
            idle.iter().position(&which).map(|at| idle.remove(at))
        };
        let Some(worker) = victim else {
            return false;
        };
        self.terminate_standalone(worker);
        true
    }

    pub(super) fn note_resident_vram(&self, ordinal: usize, pid: Option<u32>, construction: &str, vram_bytes: u64) {
        if construction.is_empty() { return; }
        let seq = self.resident_use_seq.fetch_add(1, Ordering::Relaxed).saturating_add(1);
        let mut map = self.resident_accounting.lock().unwrap();
        map.entry(ConstructionLaneKey::new(construction, ordinal))
            .and_modify(|e| { e.last_used_seq = seq; if pid.is_some() { e.pid = pid; } if vram_bytes > 0 { e.vram_bytes = vram_bytes; } })
            .or_insert(ResidentAccounting { pid, last_used_seq: seq, vram_bytes, session: 0 });
    }
    pub(super) fn ensure_resident_vram(&self, ordinal: usize, pid: Option<u32>, construction: &str, vram_bytes: u64) {
        if construction.is_empty() { return; }
        let mut map = self.resident_accounting.lock().unwrap();
        map.entry(ConstructionLaneKey::new(construction, ordinal))
            .and_modify(|e| { if e.pid.is_none() && pid.is_some() { e.pid = pid; } if e.vram_bytes == 0 && vram_bytes > 0 { e.vram_bytes = vram_bytes; } })
            .or_insert(ResidentAccounting { pid, last_used_seq: 0, vram_bytes, session: 0 });
    }
    /// The session that a model's worker says it runs in ([`executor_api::ResidentModel::session`]).
    pub(super) fn resident_session_is(&self, ordinal: usize, construction: &str, session: u64) {
        if let Some(held) = self.resident_accounting.lock().unwrap().get_mut(&ConstructionLaneKey::new(construction, ordinal)) {
            held.session = session;
        }
    }
    /// What a model holds, as its worker says: less than it did once it gave room to another (cr-745).
    pub(super) fn resident_vram_is(&self, ordinal: usize, construction: &str, vram_bytes: u64) {
        if let Some(held) = self.resident_accounting.lock().unwrap().get_mut(&ConstructionLaneKey::new(construction, ordinal)) {
            held.vram_bytes = vram_bytes;
        }
    }
    /// Whether both are names of one session there, as a model's with and without a LoRA. Then neither can make way for the other.
    fn share_a_session(&self, ordinal: usize, one: &str, other: &str) -> bool {
        let held = self.resident_accounting.lock().unwrap();
        let session = |name: &str| held.get(&ConstructionLaneKey::new(name, ordinal)).map_or(0, |held| held.session);
        one == other || session(one) != 0 && session(one) == session(other)
    }
    pub(super) fn remove_resident_vram_on(&self, ordinal: usize, pid: Option<u32>, construction: &str) {
        let key = ConstructionLaneKey::new(construction, ordinal);
        let mut map = self.resident_accounting.lock().unwrap();
        if map.get(&key).is_some_and(|e| pid.is_none() || e.pid.is_none() || e.pid == pid) { map.remove(&key); }
    }
    fn remove_resident_vram_for_pid(&self, pid: u32, which: &[String]) {
        self.resident_accounting.lock().unwrap().retain(|k, e| !(e.pid == Some(pid) && which.iter().any(|c| c == &k.construction)));
    }
    /// Timings are machine-wide. Keep them separate whenever the configured
    /// cap constrains any GPU, even if another card is smaller than the cap.
    pub(crate) fn memory_limit_bytes(&self) -> u64 {
        self.config.inventory.iter()
            .find_map(|g| effective_memory_limit(self.config.gpu_memory_limit, g.memory_bytes))
            .unwrap_or(0)
    }

    fn tracked_resident_bytes_on(&self, ordinal: usize, pid: Option<u32>) -> u64 {
        let held = self.resident_accounting.lock().unwrap();
        let here = held.iter().filter(|(k, e)| k.start == ordinal && pid.is_none_or(|p| e.pid.is_none_or(|ep| ep == p)));
        by_session(here.map(|(k, e)| (k.construction.as_str(), *e))).into_iter().map(|(_, _, bytes)| bytes).fold(0u64, u64::saturating_add)
    }
    /// Shortfall bytes to fit `needed_bytes` alongside current warm residents (`Some(0)` if both
    /// fit, `None` when no free-VRAM telemetry is observed -> fail closed on selected GPU, `#5158`).
    fn vram_shortfall_on_gpu(
        &self,
        gpu: &PhysicalGpuId,
        ordinal: usize,
        pid: Option<u32>,
        needed_bytes: u64,
        external_vram_cap: Option<u64>,
        overlays: &BTreeMap<PhysicalGpuId, GpuStatusOverlay>,
    ) -> Option<u64> {
        if needed_bytes == 0 { return Some(0); }
        let raw_free = overlays.get(gpu).filter(|ov| ov.telemetry_reported).map(|ov| ov.nvml_free_bytes)
            .or_else(|| self.devices.get(ordinal).and_then(|d| d.memory.as_ref()).and_then(|m| m.free()))?;
        let active_cap = external_vram_cap
            .filter(|&c| c > 0)
            .or_else(|| {
                self.scheduler
                    .active_external_lease()
                    .map(|l| l.vram_cap_for_gpu(ordinal as u32))
            });
        let (eff_free, eff_need) = match effective_gpu_limit(self.config.gpu_memory_limit, active_cap) {
            Some(cap) => {
                let tracked = self.tracked_resident_bytes_on(ordinal, pid);
                let used = tracked.max(
                    overlays.get(gpu).map_or(0, |ov| ov.varena_reclaimable_bytes.saturating_add(ov.varena_pinned_bytes)),
                );
                (raw_free.min(cap.saturating_sub(used)), needed_bytes.min(cap))
            }
            None => (raw_free, needed_bytes),
        };
        Some(eff_need.saturating_sub(eff_free))
    }

    /// Compute admission shortfall and effective external VRAM cap for a standalone child on a GPU
    /// that may have a parked permanent parent holding live VRAM.
    ///
    /// When a permanent parent is active/parked on `gpu`:
    /// - Validates `child_required_vram` (the child's real minimum floor, not the full lease
    ///   ceiling `C`) against live free VRAM and remaining lease headroom `C - parent_used`.
    /// - Caps the child's `external_vram_cap_bytes` to the tighter effective limit minus
    ///   `parent_used` (`.max(1)`) so `parent + child` stay within both the granted arbiter lease
    ///   cap and any configured `gpu_memory_limit`.
    fn standalone_parent_parked_vram_check(
        &self,
        gpu: &PhysicalGpuId,
        ordinal: usize,
        child_required_vram: u64,
        external_vram_cap: Option<u64>,
        overlays: &BTreeMap<PhysicalGpuId, GpuStatusOverlay>,
    ) -> (Option<u64>, Option<u64>) {
        if !self.is_permanent_gpu_active(gpu) {
            return (Some(0), external_vram_cap);
        }
        let shortfall = self.vram_shortfall_on_gpu(
            gpu,
            ordinal,
            None,
            child_required_vram,
            external_vram_cap,
            overlays,
        );
        let child_cap = external_vram_cap
            .filter(|&c| c > 0)
            .and_then(|c| effective_gpu_limit(self.config.gpu_memory_limit, Some(c)))
            .map(|effective_cap| {
                let tracked = self.tracked_resident_bytes_on(ordinal, None);
                let parent_used = tracked.max(
                    overlays.get(gpu).map_or(0, |ov| {
                        ov.varena_reclaimable_bytes
                            .saturating_add(ov.varena_pinned_bytes)
                    }),
                );
                effective_cap.saturating_sub(parent_used).max(1)
            });
        (shortfall, child_cap)
    }
    fn is_construction_resident_on_gpu(
        &self, gpu: &PhysicalGpuId, inc: u64, pid: Option<u32>, ordinal: usize, construction: &str,
        overlays: &BTreeMap<PhysicalGpuId, GpuStatusOverlay>,
    ) -> bool {
        overlays.get(gpu).is_some_and(|ov| ov.warm_models.iter().any(|m| m == construction))
            || self.worker_leases.has_resident(&WorkerLeaseOwner::Permanent { gpu: gpu.clone(), incarnation: inc }, construction)
            || pid.is_some_and(|p| self.models.lock().unwrap().get(&p).is_some_and(|e| e.constructions.contains_key(construction)))
            || self.levels.lock().unwrap().contains_key(&ConstructionLaneKey::new(construction, ordinal))
    }

    fn refresh_nvml_free_after_standalone_evict(&self, ordinal: usize) {
        let Some(fresh_free) = self
            .devices
            .get(ordinal)
            .and_then(|d| d.memory.as_ref())
            .and_then(|m| m.driver_free())
        else {
            return;
        };
        let Some(occ) = self.scheduler.gpu_occupancy().into_iter().find(|o| {
            o.ordinal as usize == ordinal && !o.out_of_service && o.worker_incarnation > 0
        }) else {
            return;
        };
        self.scheduler
            .update_nvml_free(occ.gpu, occ.worker_incarnation, fresh_free);
    }
    fn mark_permanent_gpus_active(&self, gpus: &[PhysicalGpuId]) -> PermanentGpuGuard {
        let mut active = self.active_permanent_gpus.lock().unwrap_or_else(|e| e.into_inner());
        for gpu in gpus { *active.entry(gpu.clone()).or_insert(0) += 1; }
        crate::reclaim::ask_reclaimable();
        PermanentGpuGuard { active: Arc::clone(&self.active_permanent_gpus), gpus: gpus.to_vec() }
    }

    fn is_permanent_gpu_active(&self, gpu: &PhysicalGpuId) -> bool {
        self.active_permanent_gpus.lock().unwrap_or_else(|e| e.into_inner()).get(gpu).is_some_and(|&c| c > 0)
    }

    fn resident_constructions_for_permanent_rank(
        &self, gpu: &PhysicalGpuId, inc: u64, pid: Option<u32>, ordinal: usize, keep: Option<&str>,
    ) -> Vec<String> {
        let owner = WorkerLeaseOwner::Permanent { gpu: gpu.clone(), incarnation: inc };
        let mut names: BTreeSet<String> = self.worker_leases.resident_constructions(&owner).into_iter().collect();
        if let Some(pid) = pid {
            if let Some(entry) = self.models.lock().unwrap().get(&pid) {
                names.extend(entry.constructions.keys().filter(|c| !entry.live.contains_key(*c)).cloned());
            }
        }
        if let Some(ov) = self.scheduler.gpu_status_overlays().get(gpu) {
            names.extend(ov.warm_models.iter().cloned());
        }
        for (key, entry) in self.levels.lock().unwrap().iter() {
            if key.start == ordinal && pid.is_none_or(|p| entry.owner.pid == p)
            {
                names.insert(key.construction.clone());
            }
        }
        names.retain(|c| !c.is_empty() && keep != Some(c.as_str()));
        names.into_iter().collect()
    }

    /// Surgically releases only enough LRU idle resident constructions on a permanent GPU worker
    /// to satisfy `target`, honoring `release_constructions` confirmation so unconfirmed or failed
    /// unloads keep resident accounting & VRAM bytes charged (`#5158`, `P1-11`, perf §5).
    fn evict_idle_permanent_worker_on_gpu(
        &self, gpu: &PhysicalGpuId, inc: u64, pid: Option<u32>, ordinal: usize, keep: Option<&str>, target: EvictTarget,
    ) -> (usize, u64) {
        if self.is_permanent_gpu_active(gpu) { return (0, 0); }
        let overlays = self.scheduler.gpu_status_overlays();
        let mut shortfall = match target {
            EvictTarget::All => None,
            EvictTarget::Shortfall(0) => return (0, 0),
            EvictTarget::Shortfall(s) => {
                if keep.is_some_and(|k| self.is_construction_resident_on_gpu(gpu, inc, pid, ordinal, k, &overlays)) { return (0, 0); }
                Some(s)
            }
            EvictTarget::FitIncoming(need) => {
                if keep.is_some_and(|k| self.is_construction_resident_on_gpu(gpu, inc, pid, ordinal, k, &overlays)) { return (0, 0); }
                match self.vram_shortfall_on_gpu(gpu, ordinal, pid, need, None, &overlays) { Some(0) => return (0, 0), other => other }
            }
        };
        let constructions = self.resident_constructions_for_permanent_rank(gpu, inc, pid, ordinal, keep);
        let Some(pid) = pid.filter(|_| !constructions.is_empty()) else { return (0, 0); };
        let running: Vec<String> = self.models.lock().unwrap().get(&pid).map(|entry| entry.live.keys().cloned().collect()).unwrap_or_default();
        let mut cands = {
            let acct = self.resident_accounting.lock().unwrap();
            let of = |name: &str| acct.get(&ConstructionLaneKey::new(name, ordinal)).copied().unwrap_or_default();
            // What shares a session with one that stays gives nothing.
            let stay: BTreeSet<u64> = running.iter().map(String::as_str).chain(keep).map(|name| of(name).session).filter(|&session| session != 0).collect();
            by_session(constructions.iter().map(|name| (name.as_str(), of(name))).filter(|(_, held)| !stay.contains(&held.session)))
        };
        cands.sort();
        let (mut confirmed, mut reclaimed) = (Vec::new(), 0u64);
        for (_, names, est) in cands {
            if !self.release_constructions(pid, &names, "its GPU memory is needed") {
                tracing::warn!(gpu = %gpu, ordinal, pid, constructions = ?names, "idle permanent construction release unconfirmed; keeping accounting charged");
                continue;
            }
            confirmed.extend(names);
            reclaimed = reclaimed.saturating_add(est);
            if let Some(rem) = shortfall.as_mut().filter(|_| est > 0) { *rem = rem.saturating_sub(est); if *rem == 0 { break; } }
        }
        if confirmed.is_empty() { return (0, 0); }
        self.levels.lock().unwrap().retain(|k, _| !(k.start == ordinal && confirmed.iter().any(|c| c == &k.construction)));
        { let mut acct = self.resident_accounting.lock().unwrap(); for n in &confirmed { acct.remove(&ConstructionLaneKey::new(n, ordinal)); } }
        if inc > 0 {
            let remaining_warm: Vec<String> = self.scheduler.gpu_status_overlays().get(gpu)
                .map(|ov| ov.warm_models.iter().filter(|m| !confirmed.iter().any(|c| c == *m)).cloned().collect())
                .unwrap_or_default();
            self.scheduler.update_warm_models(gpu.clone(), inc, remaining_warm);
        }
        tracing::info!(gpu = %gpu, ordinal, released = ?confirmed, reclaimed_bytes = reclaimed, "released confirmed idle permanent worker constructions on GPU");
        self.notes.note(serde_json::json!({ "event": "evict_idle_permanent", "gpu": gpu.as_str(), "ordinal": ordinal, "released": confirmed, "reclaimed_bytes": reclaimed }));
        (confirmed.len(), reclaimed)
    }

    fn evict_idle_for_grant(
        &self, grant: &GangGrant, keep_construction: Option<&str>, target: EvictTarget,
    ) -> usize {
        let ranks = grant.rank_identities();
        let occ = ranks.is_empty().then(|| self.scheduler.gpu_occupancy());
        let specs: Vec<_> = if !ranks.is_empty() {
            ranks.into_iter().enumerate().map(|(i, (g, inc, pid))| (g, inc, pid, grant.ordered_physical_ranks.get(i).copied().unwrap_or_else(|| grant.primary_ordinal()) as usize)).collect()
        } else {
            grant.gang_gpus.iter().enumerate().map(|(i, g)| {
                let ord = grant.ordered_physical_ranks.get(i).copied().unwrap_or_else(|| grant.primary_ordinal()) as usize;
                let (inc, pid) = occ.as_deref().unwrap_or(&[]).iter().find(|o| o.gpu == *g && o.worker_incarnation > 0).map_or((0, None), |o| (o.worker_incarnation, o.worker_pid));
                (g.clone(), inc, pid, ord)
            }).collect()
        };
        // Compute shortfall ONCE per GPU from a single overlay snapshot so refreshed NVML free /
        // decremented resident accounting never double-counts reclaimed bytes.
        let overlays = self.scheduler.gpu_status_overlays();
        let mut rel_perm = 0usize;
        for (gpu, inc, pid, ord) in specs {
            let gt = match target {
                EvictTarget::All => EvictTarget::All,
                EvictTarget::Shortfall(0) => continue,
                EvictTarget::Shortfall(s) => EvictTarget::Shortfall(s),
                EvictTarget::FitIncoming(need) => match self.vram_shortfall_on_gpu(&gpu, ord, pid, need, grant.external_vram_cap_for_gpu(&gpu), &overlays) {
                    Some(0) => continue, Some(s) => EvictTarget::Shortfall(s), None => EvictTarget::All,
                },
            };
            if inc > 0 || pid.is_some() {
                rel_perm += self.evict_idle_permanent_worker_on_gpu(&gpu, inc, pid, ord, keep_construction, gt).0;
            }
        }
        rel_perm
    }

    #[cfg(all(test, unix))]
    fn evict_idle_permanent_for_grant(&self, grant: &GangGrant, keep: Option<&str>) -> usize {
        self.evict_idle_for_grant(grant, keep, EvictTarget::All)
    }

    fn terminate_standalone(&self, worker: StandaloneWorker) {
        let birth = worker.executor.birth.clone();
        let (start, degree) = (worker.start, worker.degree);
        if let Err(error) = worker.executor.terminate() {
            tracing::warn!("ending standalone worker of {}: {error}", worker.env);
            if degree > 0 {
                self.scheduler.record_unproven_worker_exit(birth.clone());
            }
        }
        self.levels
            .lock()
            .unwrap()
            .retain(|_, entry| entry.owner != birth);
        self.resident_accounting
            .lock()
            .unwrap()
            .retain(|_, entry| entry.pid != Some(birth.pid));
        self.tenants.lock().unwrap().remove(&birth.pid);
        if degree > 0 && !self.stopped.load(Ordering::Acquire) {
            for ordinal in start..start.saturating_add(degree as usize) {
                self.refresh_nvml_free_after_standalone_evict(ordinal);
            }
        }
        self.ledgers_exited();
        self.idle_changed();
    }
    pub(crate) fn memo(&self) -> Option<&crate::memo::Memo> {
        self.memo.as_deref()
    }

    /// The kernel store; live executors and kernel boots hold their namespace's lock.
    pub(crate) fn kernel_caches(&self) -> crate::reclaim::KernelCaches {
        crate::reclaim::KernelCaches {
            root: self.config.programs_root(&self.root).join("kernels"),
        }
    }
    /// GPUs this machine may group.
    pub(crate) fn width(&self) -> usize {
        self.devices.len()
    }
    /// Its card (the first GPU's name) and whether its GPUs share NVLink: what a width's speed is
    /// known for (`estimate::KNOWN`).
    pub(crate) fn hardware_class(&self) -> (String, bool) {
        let card = self.devices.first().and_then(|d| self.inventory(&d.entry)).map(|g| g.device_name.clone());
        (card.unwrap_or_default(), self.nvlinked)
    }
    /// Single node-wide host-RAM budget ledger shared across GPU lanes.
    pub(crate) fn host_budget(&self) -> &Arc<crate::scheduler::HostRamBudget> {
        &self.host_budget
    }
    /// Deterministically replay the active boot of `Engine::NodeScheduler`'s WAL (`cl-1443`).
    pub(crate) fn scheduler_replay(&self, from_seq: Option<u64>) -> io::Result<crate::scheduler::ReplayReport> {
        self.scheduler.replay(from_seq)
    }
    /// Probed pairwise GPU interconnect topology (probed once at startup via NVML).
    pub(crate) fn interconnect(&self) -> api::machine::InterconnectClass {
        self.interconnect
    }
    /// The first `degree` GPUs as the lane rule reads them; one the inventory does not name
    /// runs no native format.
    pub(crate) fn gpus(&self, degree: u32) -> crate::precision::Gpus {
        let ccs: Vec<&str> = self.devices.iter().take(degree as usize)
            .map(|d| self.inventory(&d.entry).map_or("", |g| g.compute_cap.as_str())).collect();
        crate::precision::Gpus::of(&ccs)
    }
    /// Why a GPU of this computer is not used: each run on it is told.
    pub(crate) fn problems(&self) -> Vec<String> {
        self.config.problems.clone()
    }
    /// The first `degree` GPUs' capability, as a lane resolves for them. Memory is no part of it:
    /// at an 8- or 16-bit floor the 8-bit lane always serves (Paul 11-06, xs-154 Q1).
    pub(crate) fn hardware(&self, degree: u32) -> tensorfs::fetch::Hardware {
        let gpus = self.devices.iter().take(degree as usize).filter_map(|d| self.inventory(&d.entry))
            .map(|g| g.compute_cap.clone()).filter(|cc| !cc.is_empty()).collect();
        tensorfs::fetch::Hardware { gpus, ..Default::default() }
    }
    /// True when an external GPU lease arbiter (`--gpu-arbiter-socket`) manages GPU sharing.
    pub(crate) fn has_arbiter(&self) -> bool {
        self.config.arbiter_managed || self.scheduler.has_arbiter()
    }

    /// The first `degree` GPUs' least bytes no other program holds. What our own worker holds (its models, their conversations)
    /// counts as free, idle or not: a model never makes itself not fit. Only a 4-bit floor's lane resolves by it.
    ///
    /// When `--gpu-arbiter-socket` is active, uses the stable per-GPU share advertised in
    /// `Welcome.vram_share_bytes` (or physical device total when omitted, clamped by
    /// `gpu_memory_limit`) minus `CUDA` consistently, rather than raw unshared `cuMemGetInfo()` or
    /// a prior job's transient `vram_cap_bytes`.
    pub(crate) fn free_vram(&self, degree: u32) -> Option<u64> {
        self.free_vram_with(degree, |memory| memory.fresh_free())
    }

    fn free_vram_with(
        &self,
        degree: u32,
        read_free: impl Fn(&memory::Gpu) -> Option<u64>,
    ) -> Option<u64> {
        /// What CUDA and its libraries take beside any model (0.4 to 0.5 GB on an RTX 4090): not free, before a worker has it too.
        const CUDA: u64 = 512 << 20;
        if self.has_arbiter() {
            let vram_share = self.scheduler.arbiter_vram_share_bytes();
            return self
                .devices
                .iter()
                .take(degree as usize)
                .filter_map(|device| {
                    let row = self.inventory(&device.entry)?;
                    let cap = arbiter_quant_vram_cap(
                        row.memory_bytes,
                        self.config.gpu_memory_limit,
                        vram_share,
                    );
                    // `vram_share_bytes` / `device_total` is a gross VRAM budget including CUDA
                    // context overhead; always subtract `CUDA` consistently whether or not a
                    // worker has reported yet to prevent mid-session quantization flaps.
                    Some(cap.saturating_sub(CUDA))
                })
                .min()
                .map(|free| free.max(1));
        }
        let overlays = self.scheduler.gpu_status_overlays();
        self.devices
            .iter()
            .take(degree as usize)
            .filter_map(|device| {
                let memory = device.memory.as_ref()?;
                let free = read_free(memory)?;
                let Some(worker) = overlays.get(&PhysicalGpuId(memory.uuid.clone())).filter(|worker| worker.worker_reported && worker.telemetry_reported) else {
                    return Some(free.saturating_sub(CUDA));
                };
                let ours = worker.varena_reclaimable_bytes.saturating_add(worker.varena_pinned_bytes);
                // What a run took since its worker last reported looks like another program's, and what it let go is both free and
                // in that report: until it reports again, that report stands.
                Some(if worker.busy { free.max(memory.present(worker.nvml_free_bytes).saturating_add(ours)) } else { free.saturating_add(ours) })
            })
            .min()
            // To a Hub, 0 is a size not given, which serves the largest lane.
            .map(|free| free.max(1))
    }
    fn inventory(&self, entry: &str) -> Option<&crate::machine::receipt::Gpu> {
        self.config.inventory.iter().find(|g| g.device_index.to_string() == entry || g.device_uuid == entry)
    }

    /// The `degree` GPUs from envelope index `start`: a group's are the first ones; none for a
    /// deviceless call.
    fn lane(&self, start: usize, degree: u32) -> io::Result<&[Device]> {
        if degree == 0 {
            return Ok(&[]);
        }
        self.devices.get(start..start + degree as usize).ok_or_else(|| {
            let why = format!("gpu_count_unavailable: {degree} GPUs asked of a machine with {}", self.devices.len());
            io::Error::new(io::ErrorKind::Unsupported, why)
        })
    }
    /// Processes with rows in the ledgers exited: each ledger reaps their rows, and what they held is the driver's again.
    pub(crate) fn ledgers_exited(&self) {
        #[cfg(target_os = "linux")]
        for ledger in self.devices.iter().filter_map(|device| device.ledger.as_ref()).chain(self.host_ledger.get()) {
            ledger.exited();
        }
    }
    /// Wake the engine on memory events and on `NodeScheduler` snapshot transitions.
    pub(crate) fn wake_on_freed(&self, engine: &Arc<Engine>) {
        let _ = self.engine.set(Arc::downgrade(engine));
        self.scheduler.set_wake_callback(woken(self.host.clone(), Arc::downgrade(engine)));
    }

    /// Runs are placed by each GPU's latest reading, and one waiting for memory another program holds starts once that program
    /// gives it back (cl-1473).
    pub(crate) fn watch_free_memory(self: &Arc<Self>) {
        if self.has_arbiter() {
            return;
        }
        let pool = Arc::downgrade(self);
        let tell = move || {
            let Some(pool) = pool.upgrade() else { return };
            let workers: BTreeMap<_, _> = pool.scheduler.gpu_occupancy().into_iter().filter_map(|on| Some((on.gpu, on.worker_pid?))).collect();
            let read = |gpu: &PhysicalGpuId| {
                let (asked, read) = platform::gpu::reading_asked(gpu.as_str())?;
                let ours = read.processes.as_ref().and_then(|processes| processes.get(workers.get(gpu)?).copied());
                Some((gpu.clone(), FreeMemory::of(asked, &read, ours, pool.config.gpu_memory_limit)))
            };
            pool.scheduler.free_memory_read(pool.gpu_ids.iter().filter_map(read).collect());
        };
        platform::gpu::after_each_sample(tell.clone());
        // The first pass may be over.
        tell();
    }

    /// Whether `waiting` gets a GPU of `running` before that ends.
    pub(crate) fn pauses(&self, waiting: Option<JobId>, running: Option<JobId>) -> bool {
        waiting.zip(running).is_some_and(|(waiting, running)| self.scheduler.pauses(waiting, running))
    }

    /// Why `job` isn't started, when only too little free memory keeps it off an idle GPU.
    pub(crate) fn short_of_memory(&self, job: JobId) -> Option<String> {
        let (gpu, has, asks) = self.scheduler.short_of_memory(job)?;
        let tenth = |bytes: u64| bytes as f64 / (1u64 << 30) as f64 * 10.0;
        let processes = platform::gpu::cached_reading(gpu.as_str()).and_then(|reading| reading.processes).unwrap_or_default();
        let holder = {
            let ours = self.tenants.lock().unwrap_or_else(|e| e.into_inner());
            // With none of ours among them, they aren't this container's pids.
            let known = processes.keys().any(|pid| ours.contains_key(pid));
            processes.into_iter().filter(|(pid, _)| known && !ours.contains_key(pid)).max_by_key(|(_, bytes)| *bytes)
        };
        let holder = holder.map_or_else(String::new, |(pid, bytes)| {
            let name = fs::read_to_string(format!("/proc/{pid}/comm")).unwrap_or_default();
            format!("; {} (pid {pid}) holds {:.1} GiB", Some(name.trim()).filter(|name| !name.is_empty()).unwrap_or("a program"), tenth(bytes) / 10.0)
        });
        Some(format!("waiting for GPU memory: {:.1} GiB free, needs {:.1} GiB{holder}", tenth(has).floor() / 10.0, tenth(asks).ceil() / 10.0))
    }

    /// A stalled disk is named on the log of every run in progress (`disk`).
    pub(crate) fn watch_disks(self: &Arc<Self>) {
        let pool = Arc::downgrade(self);
        let watching = crate::disk::watch(self.running.clone(), move |stalls| {
            let Some(pool) = pool.upgrade() else { return false };
            stalls.iter().for_each(|stall| pool.disk_stalled(stall));
            true
        });
        match watching {
            Ok(watch) => {
                let mut slot = self.disk_watch.lock().unwrap();
                if self.stopped.load(Ordering::Acquire) {
                    watch.stop();
                } else {
                    *slot = Some(watch);
                }
            }
            Err(error) => tracing::warn!("disk stalls go unnamed: {error}"),
        }
    }

    fn disk_stalled(&self, stall: &crate::disk::Stall) {
        let runs: Vec<RunKey> = self
            .running
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .keys()
            .cloned()
            .collect();
        let run_names: Vec<String> = runs.iter().map(ToString::to_string).collect();
        tracing::warn!("{}", stall.warning());
        self.notes.note(serde_json::json!({"event": "disk_stalled", "device": stall.device,
            "seconds": stall.seconds, "in_flight": stall.in_flight, "runs": run_names}));
        let Some(engine) = self.engine.get().and_then(Weak::upgrade) else { return };
        let mut roots: std::collections::BTreeSet<RunKey> = std::collections::BTreeSet::new();
        for key in &runs {
            if let Ok(run) = engine.get_in_scope(key) {
                let root = if run.invocation.root.is_empty() { run.id } else { run.invocation.root };
                roots.insert(RunKey::new(key.scope.clone(), root));
            }
        }
        for root in roots {
            let res = crate::sealed_vault::within_scope_opt(root.scope.as_deref(), || {
                engine.append_log(&root.id, "warning", &stall.warning())
            });
            if let Err(error) = res {
                if crate::sealed_vault::downcast_locked(&error).is_none() {
                    tracing::warn!("disk stall unnamed on {root}: {error}");
                }
            }
        }
    }

    /// A driver fault on one of its GPUs fails every run with an executor there at once.
    pub(crate) fn watch_faults(self: &Arc<Self>) {
        if self.has_arbiter() {
            return;
        }
        let pool = Arc::downgrade(self);
        platform::gpu::watch_faults(Arc::new(move |fault| {
            if let Some(pool) = pool.upgrade() {
                pool.faulted(&fault);
            }
        }));
    }

    /// A killed executor found stuck in the kernel takes the GPUs whose memory it holds out of
    /// service until it exits (cl-935), and a run that waits for its exit ends (`Engine::write_ends`).
    pub(crate) fn watch_stuck(self: &Arc<Self>) {
        let pool = Arc::downgrade(self);
        let lose = move |stuck: &platform::contain::Stuck| {
            let (pool, stuck, pid) = (pool.clone(), stuck.clone(), stuck.pid);
            let lose = std::thread::Builder::new().name(format!("lost-{pid}")).spawn(move || {
                if let Some(pool) = pool.upgrade() {
                    if let Some(engine) = pool.engine.get().and_then(Weak::upgrade) { engine.notify_activity(); }
                    pool.lose(stuck);
                }
            });
            if let Err(error) = lose {
                tracing::warn!("pid {pid} is stuck in the kernel; its GPUs stay in service: {error}");
            }
        };
        // Those found before the pool was (this machine's start swept an earlier run's scopes).
        platform::contain::stuck().iter().for_each(&lose);
        platform::contain::on_stuck(lose);
    }

    /// The GPUs `stuck` holds memory on go out of service: those the driver charges it on, else
    /// (a container, whose pids aren't the driver's) its executor's lane. Back once it exits, which may be never: the pool, whose
    /// store a stop waits for, isn't held until then.
    fn lose(self: Arc<Self>, stuck: platform::contain::Stuck) {
        let pid = stuck.pid;
        let tenant = self.tenants.lock().unwrap().get(&pid).map(|t| (t.start..t.start + t.width.max(1), t.exact.try_clone()));
        let readings: Vec<Option<platform::gpu::Reading>> = self.devices.iter()
            .map(|d| {
                if self.has_arbiter() {
                    None
                } else if platform::gpu::is_monitored(&d.entry) {
                    platform::gpu::cached_reading(&d.entry)
                } else {
                    platform::gpu::Device::open(&d.entry).and_then(|gpu| gpu.read()).ok()
                }
            })
            .collect();
        let charged: Vec<Option<u64>> = readings.iter()
            .map(|r| r.as_ref().and_then(|r| r.processes.as_ref()).and_then(|p| p.get(&pid).copied())).collect();
        let accounted = charged.iter().any(Option::is_some);
        let held: Vec<(usize, u64)> = (0..self.devices.len()).filter_map(|i| match charged[i] {
            Some(bytes) => Some((i, bytes)),
            None if !accounted && tenant.as_ref().is_some_and(|(lane, _)| lane.contains(&i)) =>
                Some((i, readings[i].as_ref().map_or(0, |r| r.total.saturating_sub(r.free)))),
            None => None,
        }).collect();
        if held.is_empty() {
            return tracing::warn!("pid {pid} ({}) is stuck in the kernel; no GPU here shows it holding memory", stuck.command);
        }
        let index = |i: usize| self.inventory(&self.devices[i].entry).map_or(i as u32, |g| g.device_index);
        let gpus: Vec<(u32, u64)> = held.iter().map(|(i, bytes)| (index(*i), *bytes)).collect();
        let shown: Vec<String> = gpus.iter().map(|(gpu, bytes)| format!("GPU {gpu} ({:.1} GiB)", *bytes as f64 / (1u64 << 30) as f64)).collect();
        tracing::warn!("{} out of service: pid {pid} ({}) holds that memory, killed and stuck in the kernel; \
            back once it exits", shown.join(", "), stuck.command);
        self.notes.note(serde_json::json!({"event": "gpu_lost", "pid": pid, "wchan": stuck.wchan, "gpus": gpus}));
        self.lost.lock().unwrap().insert(pid, Lost { stuck, gpus });
        self.scheduler.record_stuck_gpu_pid(pid);
        self.refresh_out();
        let exact = match tenant.and_then(|(_, exact)| exact.ok()) {
            Some(exact) => Some(exact),
            None => Birth::of(pid).ok().and_then(|birth| Exact::open(&birth).ok().flatten()),
        };
        let pool = Arc::downgrade(&self);
        drop(self);
        match exact {
            Some(exact) if exact.wait().is_ok() => (),
            // Unwatchable: looked for once a second.
            _ => while platform::contain::stuck().iter().any(|s| s.pid == pid) {
                std::thread::sleep(std::time::Duration::from_secs(1));
            },
        }
        if let Some(pool) = pool.upgrade() {
            pool.found(pid);
        }
    }

    /// `pid` exited: the GPUs no other stuck process holds are back in service.
    fn found(&self, pid: u32) {
        let mut lost = self.lost.lock().unwrap();
        let Some(gone) = lost.remove(&pid) else { return };
        drop(lost);
        let back: Vec<u32> = gone.gpus.iter().map(|(gpu, _)| *gpu).collect();
        tracing::info!("pid {pid} exited: GPU {back:?} no longer held by it");
        self.notes.note(serde_json::json!({"event": "gpu_back", "pid": pid, "gpus": back}));
        self.scheduler.clear_stuck_gpu_pid(pid);
        self.refresh_out();
        self.scheduler.notify_stuck_worker_exited();
    }

    /// The GPU's index as `nvidia-smi` numbers it.
    fn index(&self, device: usize) -> u32 {
        self.inventory(&self.devices[device].entry).map_or(device as u32, |g| g.device_index)
    }

    /// Machine GPU indices (`nvidia-smi` numbering) currently held by root request `seq`
    /// (empty while queued or on CPU).
    pub(crate) fn gpus_held(&self, seq: u64) -> Vec<u32> {
        let root = RootKey::new(crate::sealed_vault::current_scope(), seq);
        self.scheduler
            .gpu_occupancy()
            .into_iter()
            .filter(|o| o.busy && o.root_key.as_ref() == Some(&root))
            .filter(|o| (o.ordinal as usize) < self.devices.len())
            .map(|o| self.index(o.ordinal as usize))
            .collect()
    }

    /// The runs on this machine's GPUs, each with its job. Empty while a GPU is free.
    pub(crate) fn gpu_holders(&self) -> Vec<(RunKey, Option<JobId>)> {
        let mut held: Vec<(RunKey, Option<JobId>)> = vec![];
        for gpu in self.scheduler.gpu_occupancy().into_iter().filter(|gpu| !gpu.out_of_service) {
            if !gpu.busy {
                return vec![];
            }
            if let Some(run) = gpu.run_key.filter(|run| !held.iter().any(|(known, _)| known == run)) {
                held.push((run, gpu.job_id));
            }
        }
        held
    }

    /// Records the granted GPU lane (`state: "grant"`, machine GPU indices, and real width) on the
    /// root run's log and journal width so Calcifer exposes real placement width while executing.
    fn record_gpu_grant(&self, engine: &Engine, id: &str, grant: &GangGrant) {
        self.record_gpu_grant_ordinals(engine, id, &grant.ordered_physical_ranks, grant.width());
    }

    pub(crate) fn record_gpu_grant_ordinals(&self, engine: &Engine, id: &str, ordinals: &[u32], width: u32) {
        let gpus: Vec<u32> = ordinals.iter()
            .filter(|&&ord| (ord as usize) < self.devices.len())
            .map(|&ord| self.index(ord as usize))
            .collect();
        let root = engine.get(id).ok()
            .and_then(|rec| (!rec.invocation.root.is_empty()).then_some(rec.invocation.root))
            .unwrap_or_else(|| id.to_owned());
        let _ = engine.set_width(&root, width);
        if root != id { let _ = engine.set_width(id, width); }
        let _ = engine.append_gpu(&root, &serde_json::json!({ "gpu": { "state": "grant", "gpus": gpus, "width": width } }));
    }

    /// Pool-local out-of-service faults (`broken`, hardware Xids, kernel-stuck processes, foreign
    /// memory holders) used by [`Self::refresh_out`].
    fn out_of_service(&self) -> BTreeMap<usize, (String, bool)> {
        let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
        let mut out = BTreeMap::new();
        if let Some(why) = &self.config.broken {
            out.extend((0..self.devices.len()).map(|d| (d, (why.clone(), true))));
        }
        for (d, why) in self.hardware_faults.lock().unwrap().iter() {
            out.insert(*d, (why.clone(), true));
        }
        for lost in self.lost.lock().unwrap().values() {
            for (gpu, bytes) in &lost.gpus {
                if let Some(d) = (0..self.devices.len()).find(|d| self.index(*d) == *gpu) {
                    out.insert(d, (format!("pid {} ({}) holds {:.1} GiB of it, killed and stuck in the kernel; back once it exits",
                        lost.stuck.pid, lost.stuck.command, gib(*bytes)), true));
                }
            }
        }
        for (d, foreign) in self.foreign.lock().unwrap().iter() {
            let pids: Vec<String> = foreign.pids.iter().map(u32::to_string).collect();
            let why = match foreign.ended.as_slice() {
                [] => format!("{:.1} GiB of it was in use when this machine started, by processes it doesn't run (driver pids {}); \
                    back once that memory is released", gib(foreign.bytes), pids.join(", ")),
                ended => format!("an earlier run's executor (pid {}) held {:.1} GiB of it when this machine started, and was ended; \
                    back once that memory is released", ended.iter().map(u32::to_string).collect::<Vec<_>>().join(", "), gib(foreign.bytes)),
            };
            out.entry(*d).or_insert((why, foreign.at.elapsed() >= platform::contain::STALL));
        }
        out
    }

    /// All out-of-service faults including `NodeScheduler` worker spawn failures (`P1-7`).
    fn effective_out_of_service(&self) -> BTreeMap<usize, (String, bool)> {
        let mut out = self.out_of_service();
        for occ in self.scheduler.gpu_occupancy() {
            if let (d, Some(reason)) = (occ.ordinal as usize, occ.spawn_fault_reason) {
                if d < self.devices.len() { out.entry(d).or_insert((reason, true)); }
            }
        }
        out
    }

    /// Push out-of-service / recovered transitions into `NodeScheduler` and wake dispatch.
    fn refresh_out(&self) {
        let out = self.out_of_service();
        for (idx, gpu) in self.gpu_ids.iter().enumerate() {
            if let Some((why, _)) = out.get(&idx) {
                self.scheduler.gpu_fault(gpu.clone(), why.clone());
            } else {
                self.scheduler.gpu_recovered(gpu.clone());
            }
        }
        if let Some(engine) = self.engine.get().and_then(Weak::upgrade) {
            engine.notify_activity();
        }
    }

    /// Why each GPU out of service is, by UUID (`machine show`).
    pub(crate) fn out_reasons(&self) -> BTreeMap<String, String> {
        self.effective_out_of_service().into_iter()
            .filter_map(|(d, (why, _))| Some((self.inventory(&self.devices[d].entry)?.device_uuid.clone(), why)))
            .collect()
    }

    /// Scan startup GPU memory usage for standalone (non-arbiter) pools: sweeps any stale
    /// `earlier_executor` PIDs belonging to this machine and, on dedicated hosts, quarantines GPUs
    /// held by foreign processes.
    fn record_foreign_at_start(
        &self,
        read_device: impl Fn(&str) -> Option<platform::gpu::Reading>,
    ) -> Option<Vec<(usize, Exact)>> {
        let dedicated = matches!(self.config.host.mode, HostMode::Dedicated);
        let mut found = BTreeMap::new();
        // The executors it ended, by GPU: their exits are what it waits for.
        let mut holders: Vec<(usize, Exact)> = vec![];
        for (d, device) in self.devices.iter().enumerate() {
            let Some(reading) = read_device(&device.entry) else { continue };
            let used = reading.total.saturating_sub(reading.free);
            if used <= IDLE_USE || reading.display {
                continue;
            }
            let pids: Vec<u32> = reading.processes.as_ref().map(|p| p.keys().copied().collect()).unwrap_or_default();
            let namespace = platform::contain::namespace(self.root.parent().unwrap_or(&self.root));
            let mut own_roots: Vec<&Path> = vec![self.root.as_path()];
            if let Some(parent) = self.root.parent() {
                own_roots.push(parent);
            }
            own_roots.extend(self.config.ephemeral_root.as_deref());
            own_roots.extend(self.config.memory_root.as_deref());
            let mut ended = vec![];
            for pid in pids
                .iter()
                .copied()
                .filter(|pid| earlier_executor(*pid, &own_roots, &namespace))
            {
                let exact = Birth::of(pid).ok().and_then(|birth| Exact::open(&birth).ok().flatten());
                if let Some(exact) = exact.filter(|exact| exact.kill().is_ok()) {
                    ended.push(pid);
                    holders.push((d, exact));
                }
            }
            if ended.is_empty() && !dedicated {
                continue;
            }
            found.insert(d, Foreign { at: std::time::Instant::now(), bytes: used, pids, ended });
        }
        if found.is_empty() {
            return None;
        }
        *self.foreign.lock().unwrap() = found;
        for (d, (why, _)) in self.out_of_service() {
            tracing::warn!("GPU {} out of service: {why}", self.index(d));
        }
        self.notes.note(serde_json::json!({"event": "gpu_foreign", "gpus": self.out_reasons()}));
        self.refresh_out();
        Some(holders)
    }

    /// Reconcile quarantined GPUs in `self.foreign` against current device memory readings.
    /// Returns `(returned_to_service, any_newly_stalled, remaining_quarantined)`.
    fn reconcile_foreign_gpus(
        &self,
        readings: &[(usize, Option<u64>)],
        told: &mut std::collections::BTreeSet<usize>,
    ) -> (Vec<usize>, bool, usize) {
        let mut back = Vec::new();
        let mut foreign = self.foreign.lock().unwrap();
        for &(d, used) in readings {
            match used {
                Some(u) if u <= IDLE_USE => {
                    if foreign.remove(&d).is_some() {
                        back.push(d);
                    }
                }
                Some(u) => {
                    // When we ended an earlier executor of ours and GPU used bytes are still
                    // falling, the driver is actively releasing memory — reset the stillness clock
                    // rather than failing waiting runs at 60 s from boot.
                    if let Some(entry) = foreign.get_mut(&d) {
                        if !entry.ended.is_empty() && u < entry.bytes {
                            entry.bytes = u;
                            entry.at = std::time::Instant::now();
                        }
                    }
                }
                None => {}
            }
        }
        // From now runs waiting on it fail (`unservable`), for their clients to place them again: dispatch looks once.
        let settled = foreign.iter().any(|(d, f)| {
            let ended_stuck = !f.ended.is_empty() && {
                let ended_births: Vec<Birth> = f.ended.iter().filter_map(|pid| Birth::of(*pid).ok()).collect();
                !ended_births.is_empty() && platform::contain::all_stuck(&ended_births)
            };
            (ended_stuck || f.at.elapsed() >= platform::contain::STALL) && told.insert(*d)
        });
        let left = foreign.len();
        drop(foreign);
        for d in &back {
            tracing::info!(target: crate::config::MACHINE, "GPU {}: the memory held at start is back; in service", self.index(*d));
        }
        if !back.is_empty() || settled {
            self.refresh_out();
        }
        (back, settled, left)
    }

    /// At its start, before any executor of this run: a GPU whose memory is in use is held by
    /// processes this machine doesn't run (cl-935: across heine's Engine restart an earlier
    /// executor kept 20 GB of GPU 0, and the next run there failed out of memory). Each earlier
    /// executor of its own it can see is ended; the GPU is out of service until its memory is back.
    /// A dedicated machine counts any such use, seen or not (a container's driver pids aren't its
    /// own); a shared one only its own executors', as other programs' memory is theirs. When
    /// `--gpu-arbiter-socket` is active, direct NVML probing is skipped so the engine main
    /// process holds zero `/dev/nvidia*` fds while unleased (shared GPU VRAM accounting is owned
    /// by the external arbiter).
    pub(crate) fn foreign_at_start(self: &Arc<Self>) {
        if self.has_arbiter() {
            return;
        }
        let Some(mut holders) = self.record_foreign_at_start(|entry| {
            platform::gpu::Device::open(entry)
                .and_then(|gpu| gpu.read())
                .ok()
        }) else {
            return;
        };
        let pool = Arc::downgrade(self);
        let mut told = std::collections::BTreeSet::new();
        let stop_signal = match platform::signal::Signal::new() {
            Ok(signal) => Arc::new(signal),
            Err(error) => {
                tracing::warn!("GPUs held at start stay out of service until the machine restarts: {error}");
                return;
            }
        };
        let stop_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (woken, stopped) = (stop_signal.clone(), stop_flag.clone());
        let watching = std::thread::Builder::new().name("gpu-foreign".into()).spawn(move || loop {
            if stopped.load(Ordering::Acquire) {
                return;
            }
            // Its ended executors' exits wake it, and a hold's stall once. It samples each 2 s only
            // a GPU it holds none of: memory others hold (a container's pids aren't its own) or not back yet.
            holders.retain(|(_, exact)| !exact.ended());
            let (sample, stall) = {
                let Some(pool) = pool.upgrade() else { return };
                let foreign = pool.foreign.lock().unwrap();
                let sample = foreign.iter().any(|(d, f)| f.pids.len() > f.ended.len() || !holders.iter().any(|(held, _)| held == d));
                let stall = foreign.iter().filter(|(d, _)| !told.contains(*d))
                    .map(|(_, f)| (f.at + platform::contain::STALL).saturating_duration_since(std::time::Instant::now())).min();
                (sample, stall)
            };
            let timeout = [sample.then_some(std::time::Duration::from_secs(2)), stall].into_iter().flatten().min();
            let waitables: Vec<_> = std::iter::once(woken.waitable())
                .chain(holders.iter().map(|(_, exact)| exit_waitable(exact)))
                .collect();
            let ready = match platform::signal::wait_any_for(&waitables, timeout) {
                Ok(ready) => ready,
                Err(error) => return tracing::warn!("GPUs held at start: {error}"),
            };
            if stopped.load(Ordering::Acquire) || ready.iter().any(|ready| ready.index == 0) {
                return;
            }
            holders.retain(|(_, exact)| !exact.ended());
            let Some(pool) = pool.upgrade() else { return };
            let held: Vec<usize> = pool.foreign.lock().unwrap().keys().copied().collect();
            // Read off the lock: a wedged driver blocks a read.
            let readings: Vec<(usize, Option<u64>)> = held.iter().copied().map(|d| {
                let used = platform::gpu::Device::open(&pool.devices[d].entry)
                    .and_then(|gpu| gpu.read())
                    .ok()
                    .map(|r| r.total.saturating_sub(r.free));
                (d, used)
            }).collect();
            let (_, _, left) = pool.reconcile_foreign_gpus(&readings, &mut told);
            if left == 0 {
                return;
            }
        });
        match watching {
            Ok(handle) => {
                let mut slot = self.foreign_watch.lock().unwrap();
                if self.stopped.load(Ordering::Acquire) {
                    stop_flag.store(true, Ordering::Release);
                    stop_signal.set();
                    if handle.thread().id() != std::thread::current().id() {
                        let _ = handle.join();
                    }
                } else {
                    *slot = Some(ForeignWatch { signal: stop_signal, stop: stop_flag, thread: handle });
                }
            }
            Err(error) => tracing::warn!("GPUs held at start stay out of service until the machine restarts: {error}"),
        }
    }

    /// The killed executors stuck in the kernel and the GPUs they hold, by pid (cl-935).
    pub(crate) fn lost(&self) -> BTreeMap<u32, Lost> {
        self.lost.lock().unwrap().clone()
    }

    /// Number of healthy in-service GPUs available for Option B scheduling.
    pub(crate) fn serving_width(&self) -> usize {
        let out = self.effective_out_of_service();
        (0..self.devices.len()).filter(|d| !out.contains_key(d)).count()
    }

    /// Why an explicit GPU count (`wanted > 0`) cannot be served on this machine when no GPU is
    /// transiently out of service: refuses cleanly instead of silently downgrading or queuing
    /// forever, while letting unsettled out-of-service faults wait for recovery or settle to
    /// `gpu_lost` via [`Self::unservable`].
    pub(crate) fn insufficient_gpus(&self, wanted: u32) -> Option<String> {
        check_insufficient_gpus(
            wanted,
            self.serving_width(),
            self.devices.len(),
            !self.effective_out_of_service().is_empty(),
        )
    }

    /// Why `width` GPUs can't be served now due to settled out-of-service faults.
    pub(crate) fn unservable(&self, lane: Option<std::ops::Range<usize>>, width: usize) -> Option<String> {
        let out = self.effective_out_of_service();
        let settled: Vec<usize> = out.iter().filter(|(_, (_, settled))| *settled).map(|(d, _)| *d).collect();
        if settled.is_empty() {
            return None;
        }
        let blocked = match lane {
            Some(lane) => lane.clone().any(|d| settled.contains(&d)),
            None => {
                let healthy = (0..self.devices.len()).filter(|d| !settled.contains(d)).count();
                width > healthy
            }
        };
        blocked.then(|| {
            let why: Vec<String> = settled.iter().map(|d| format!("GPU {}: {}", self.index(*d), out[d].0)).collect();
            let gpus = if width == 1 { "a working GPU".to_owned() } else { format!("{width} working GPUs") };
            format!("This machine doesn't have {gpus} for this run ({}).", why.join("; "))
        })
    }

    /// Immediately `SIGKILL` every active GPU worker without blocking on `wait`/`reap`, and fail
    /// all in-flight GPU runs (`cl-1435`).
    pub(crate) fn kill_all_gpu_processes_nonblocking(&self, reason: &str) -> usize {
        let mut killed = self.scheduler.kill_all_workers_nonblocking();
        let tenant_handles: Vec<(u32, Exact)> = {
            let tenants = self.tenants.lock().unwrap_or_else(|e| e.into_inner());
            tenants
                .iter()
                .filter_map(|(&pid, tenant)| Some((pid, tenant.exact.try_clone().ok()?)))
                .collect()
        };
        for (pid, exact) in tenant_handles {
            match exact.kill() {
                Ok(()) => killed += 1,
                Err(err) => {
                    tracing::warn!(pid, "failed to SIGKILL GPU tenant during driver wedge: {err}");
                }
            }
        }
        let active_runs: BTreeSet<RunKey> = self
            .scheduler
            .gpu_occupancy()
            .into_iter()
            .filter_map(|o| o.busy.then_some(o.run_key).flatten())
            .collect();
        if let Some(engine) = self.engine.get().and_then(Weak::upgrade) {
            for key in active_runs {
                engine.fault_key(&key, Failure::machine("gpu_driver_wedged", reason.to_owned()));
            }
        }
        killed
    }

    fn faulted(&self, fault: &platform::gpu::Fault) {
        let uuid = |entry: &str| memory::row(entry, &self.config.inventory).map(|row| row.device_uuid.clone());
        let Some(device) = self.devices.iter().position(|d| {
            d.entry == fault.index.to_string() || d.entry == fault.uuid || uuid(&d.entry).as_deref() == Some(&fault.uuid)
        }) else {
            return;
        };
        if !fault.fails_work() {
            self.unreported.lock().unwrap().push((device, fault.to_string()));
            return tracing::info!("{fault}");
        }
        if fault.is_context_local() {
            tracing::warn!(
                device,
                "{fault}: context-local Xid observed; relying on per-process CUDA fault attribution instead of failing co-resident runs"
            );
            self.unreported.lock().unwrap().push((device, fault.to_string()));
            return;
        }
        if fault.is_hardware_fatal() {
            let reason = fault.to_string();
            tracing::error!(device, "{reason}: marking GPU out of service and ending idle workers");
            self.hardware_faults
                .lock()
                .unwrap()
                .insert(device, reason.clone());
            self.notes.note(serde_json::json!({
                "event": "gpu_hardware_fault",
                "device": device,
                "gpu_index": fault.index,
                "xid": fault.xid,
                "reason": reason,
            }));
            self.refresh_out();
        }
        let runs: BTreeSet<RunKey> = self
            .scheduler
            .gpu_occupancy()
            .into_iter()
            .filter(|o| o.busy && o.ordinal as usize == device)
            .filter_map(|o| o.run_key)
            .collect();
        tracing::warn!("{fault}: failing {} run(s) on it", runs.len());
        if runs.is_empty() {
            self.unreported.lock().unwrap().push((device, format!("{fault}, between runs")));
        }
        let Some(engine) = self.engine.get().and_then(Weak::upgrade) else { return };
        for key in runs {
            engine.fault_key(&key, Failure::machine("gpu_fault", fault.to_string()));
        }
    }

    /// Replace `actor`'s warm set; `keep` then brings its members up. A member dropped from
    /// it becomes an ordinary tenant: it stays as it is until its memory is needed.
    pub(crate) fn set_members(&self, actor: &str, members: Vec<Arc<Member>>) {
        let mut sets = self.members.lock().unwrap();
        match members.is_empty() {
            true => drop(sets.remove(actor)),
            false => drop(sets.insert(actor.into(), WarmSet { scope: crate::sealed_vault::current_scope(), sent: true, members })),
        }
    }
    /// `actor`'s warm set as the current scope kept it. Another scope's stays if it was sent since the start or is a project's. Whether
    /// this one is in place.
    pub(crate) fn restore_members(&self, actor: &str, members: Vec<Arc<Member>>) -> bool {
        let scope = crate::sealed_vault::current_scope();
        let mut sets = self.members.lock().unwrap();
        let stays = |set: &WarmSet| set.scope != scope && (set.sent || set.scope.as_deref().is_some_and(crate::sealed_vault::is_project));
        if members.is_empty() || sets.get(actor).is_some_and(stays) {
            return members.is_empty();
        }
        sets.insert(actor.into(), WarmSet { scope, sent: false, members });
        true
    }
    /// `actor`'s warm set without the members of removed `generations`.
    pub(crate) fn drop_members(&self, actor: &str, generations: &std::collections::BTreeSet<String>) {
        let mut sets = self.members.lock().unwrap();
        let Some(WarmSet { members, .. }) = sets.get_mut(actor) else { return };
        members.retain(|member| !generations.contains(&member.held.record.identity));
        if members.is_empty() {
            sets.remove(actor);
        }
    }
    /// A removed generation leaves memory now: each idle executor of it ends while its lane's
    /// call slots are free, then its import-only parent once childless, then the GPU weights no
    /// installed generation read. One in a call ends with the call's tenancy, as any idle
    /// executor does.
    pub(crate) fn end_generation(&self, identity: &str) {
        self.end_idle_of(|generation| generation == identity);
    }
    pub(crate) fn release_idle(&self) {
        let kept: Vec<Arc<Member>> = self.members.lock().unwrap().values().flat_map(|set| &set.members).filter(|member| member.level >= Level::Host).cloned().collect();
        let keep = kept.iter().filter_map(|member| member.plan.as_ref()).flat_map(Plan::names).collect();
        self.let_go_of_idle("the machine is idle", &keep);
    }

    /// Connect this pool's [`NodeScheduler`] to an external `cozy-arbiter/1` GPU lease arbiter
    /// (`--gpu-arbiter-socket`, `cr-721`).
    pub(crate) fn attach_arbiter(
        &self,
        config: crate::arbiter_client::ArbiterClientConfig,
        on_park_now: Option<Arc<dyn Fn(&str) -> bool + Send + Sync>>,
        unused_for: Option<Arc<dyn Fn() -> Option<std::time::Duration> + Send + Sync>>,
    ) -> io::Result<Arc<crate::arbiter_client::ArbiterClient>> {
        self.scheduler
            .attach_arbiter(config, on_park_now, unused_for)
    }
    /// A warm set keeps something in memory here (a member at `imported` or above that binds a
    /// model), so this computer's machine stays up for it instead of exiting idle.
    pub(crate) fn keeps_warm(&self) -> bool {
        self.members.lock().unwrap().values().flat_map(|set| &set.members).any(|member| member.level >= Level::Imported && member.plan.is_some())
    }
    /// The limit of each GPU of `lane` that drove a display at the pool's start, in its order:
    /// its total less what the display keeps free ([`DISPLAY_MARGIN`]); empty when none does (a
    /// pod, which reads nothing). Read at Start and again for each request.
    fn display_limit(&self, lane: &str) -> Vec<u64> {
        let limits: Vec<u64> = lane.split(',').map(|entry| {
            let entry = entry.trim();
            let Some(device) = self.devices.iter().find(|d| d.entry == entry).and_then(|d| d.display.as_ref()) else { return 0 };
            let Some(gpu) = memory::row(entry, &self.config.inventory) else { return 0 };
            let Ok(Some(used)) = device.display_use() else { return 0 };
            let reserve = (used + DISPLAY_MARGIN).max(DISPLAY_FLOOR);
            let limit = gpu.memory_bytes.saturating_sub(reserve);
            tracing::debug!("GPU {entry} drives a display using {} MiB: a run uses at most {} of its {} MiB", used >> 20, limit >> 20, gpu.memory_bytes >> 20);
            limit
        }).collect();
        if limits.iter().all(|&bytes| bytes == 0) { vec![] } else { limits }
    }
    /// Every idle executor of the generations `which` names ends.
    fn end_idle_of(&self, which: impl Fn(&str) -> bool) {
        self.end_idle_executors(|worker| {
            which(&worker.generation)
                || worker
                    .loaded_apps
                    .values()
                    .any(|(generation, _)| which(generation))
        });
    }
    /// Each idle deviceless executor's processes, least recently used first.
    pub(crate) fn idle_executors(&self) -> Vec<(Vec<u32>, Instant)> {
        let each = |w: &StandaloneWorker| {
            let mut pids = vec![w.executor.birth.pid];
            for birth in executor_births(&w.executor.birth) {
                if !pids.contains(&birth.pid) {
                    pids.push(birth.pid);
                }
            }
            (pids, w.used)
        };
        let mut idle: Vec<(Vec<u32>, Instant)> =
            self.deviceless.lock().unwrap().iter().map(each).collect();
        idle.sort_by_key(|(_, used)| *used);
        idle
    }
    /// Each executor that lets an idle construction go (`release`), with the models its calls run on and each idle
    /// construction's, by their headers' digests (`tfs-303`).
    pub(crate) fn executor_models(&self) -> BTreeMap<u32, LoadedModels> {
        let header = |manifest: &String| match crate::storage::view(manifest) {
            Some(view) => view.recipe.base.trim_start_matches("sha256:").to_owned(),
            None => manifest.trim_start_matches("sha256:").to_owned(),
        };
        let models = self.models.lock().unwrap();
        (models.iter())
            .filter(|(_, entry)| entry.line.is_some())
            .map(|(pid, entry)| {
                let (live, idle): (Vec<_>, Vec<_>) = entry.constructions.iter().partition(|(c, _)| entry.live.contains_key(*c));
                let live = live.into_iter().flat_map(|(_, manifests)| manifests.iter().map(header)).collect();
                let idle = idle.into_iter().map(|(c, manifests)| (c.clone(), manifests.iter().map(header).collect())).collect();
                (*pid, LoadedModels { live, idle, used: entry.used.clone() })
            })
            .filter(|(_, busy)| !busy.idle.is_empty())
            .collect()
    }
    /// Those of `executor_models` whose executors run nothing now. One in a call lets go of the models beside it only after that call, so
    /// until then they are no room for a download.
    pub(crate) fn idle_models(&self) -> BTreeMap<u32, LoadedModels> {
        let running: BTreeSet<u32> = (self.scheduler.gpu_occupancy().into_iter())
            .filter(|on| self.is_permanent_gpu_active(&on.gpu))
            .filter_map(|on| on.worker_pid)
            .chain(self.models.lock().unwrap().iter().filter(|(_, entry)| !entry.live.is_empty()).map(|(pid, _)| *pid))
            .collect();
        let mut models = self.executor_models();
        models.retain(|pid, _| !running.contains(pid));
        models
    }
    pub(crate) fn set_store_writer(&self, writer: crate::storage::SharedStoreWriter) {
        self.worker_leases.set_store_writer(writer);
    }

    pub(crate) fn set_machine(&self, machine: Arc<crate::origin::Machine>) {
        let _ = self.machine.set(machine);
    }

    /// Whether what `plan` reads can be read now: not while it's linked from a folder of shared models that isn't there or doesn't answer.
    /// Asked before a load that nobody waits for, which would hold a GPU meanwhile.
    fn can_be_read(&self, plan: &Plan) -> bool {
        self.machine.get().is_none_or(|machine| plan.read().iter().all(|(header, components)| machine.reaches(header, components)))
    }

    /// What of `selected` is read into RAM ahead, in order: nothing that's linked from a folder known not to answer, whose readers would hang
    /// and keep every other model's from beginning.
    fn to_stage(&self, selected: &[(String, Vec<String>)]) -> Vec<crate::stage::Chunk> {
        let mut chunks = crate::stage::ordered(&self.store, selected);
        if self.machine.get().and_then(|machine| machine.shared()).is_some_and(|folder| !folder.answering()) {
            chunks.retain(|chunk| !self.store.is_link(&chunk.object.sha256));
        }
        chunks
    }

    fn sync_permanent_rank_models(
        &self,
        ranks: &[(PhysicalGpuId, u64, Option<u32>)],
        ordinals: &[u32],
        construction: &str,
        manifests: &[String],
        vram_bytes: u64,
        weightless_ok: bool,
    ) {
        let mut models = self.models.lock().unwrap();
        let mut resident_ordinals = Vec::new();
        for (idx, (gpu, inc, pid)) in ranks.iter().enumerate() {
            let Some(pid) = *pid else { continue };
            let owner = WorkerLeaseOwner::Permanent { gpu: gpu.clone(), incarnation: *inc };
            if self.worker_leases.has_resident(&owner, construction) || weightless_ok {
                if let Some(entry) = models.get_mut(&pid) {
                    entry.constructions.insert(construction.to_owned(), manifests.to_vec());
                    entry.used.insert(construction.to_owned(), self.uses.fetch_add(1, Ordering::Relaxed));
                }
                if let Some(&ord) = ordinals.get(idx) {
                    resident_ordinals.push((ord as usize, pid));
                }
            }
        }
        drop(models);
        if vram_bytes > 0 {
            for (ord, pid) in resident_ordinals {
                self.note_resident_vram(ord, Some(pid), construction, vram_bytes);
            }
        }
    }

    fn release_evicted_standalone_leases(
        &self,
        owner: &WorkerLeaseOwner,
        pid: u32,
        before: BTreeSet<String>,
        after: &BTreeMap<String, Level>,
    ) {
        for dropped in before.into_iter().filter(|c| !after.contains_key(c)) {
            self.worker_leases.release_construction_now(owner, &dropped);
            if let Some(entry) = self.models.lock().unwrap().get_mut(&pid) {
                entry.constructions.remove(&dropped);
            }
        }
    }

    pub(crate) fn active_worker_leases(&self) -> BTreeSet<String> {
        let mut out = self.worker_leases.active_lease_ids();
        for e in self.models.lock().unwrap().values() {
            out.extend(e.hello_leases.iter().cloned());
        }
        for w in self.deviceless.lock().unwrap().iter() {
            out.extend(w.executor.hello.active_leases.iter().cloned());
        }
        out
    }

    /// Tells executor `pid` its idle constructions `which` go, their models' holds with them (`tfs-303`).
    /// Returns `true` ONLY when release was confirmed (managed permanent workers must acknowledge
    /// via FIFO `Hello` barrier; unconfirmed/failed releases keep accounting & bytes charged).
    pub(crate) fn release_constructions(&self, pid: u32, which: &[String], why: &'static str) -> bool {
        if self.models.lock().unwrap().get(&pid).is_some_and(|e| which.iter().any(|c| e.live.contains_key(c))) {
            return false;
        }
        let standalone = match self.scheduler.release_constructions_outcome(pid, which, why) {
            SchedulerReleaseOutcome::Confirmed => false,
            SchedulerReleaseOutcome::Unconfirmed => return false,
            SchedulerReleaseOutcome::NotManaged => true,
        };
        let ok = {
            let mut models = self.models.lock().unwrap();
            match models.get_mut(&pid) {
                None => !standalone,
                Some(entry) if which.iter().any(|c| entry.live.contains_key(c)) => return false,
                Some(entry) => {
                    let sent = !standalone || entry.line.as_ref().is_some_and(|l| l.send(&Command::Release(executor_api::Release { constructions: which.to_vec() })));
                    if sent { for c in which { entry.constructions.remove(c); } }
                    sent
                }
            }
        };
        if !ok { return false; }
        if standalone { let _ = self.worker_leases.release_standalone_pid_constructions(pid, which); }
        self.levels.lock().unwrap().retain(|k, e| !(e.owner.pid == pid && which.iter().any(|c| c == &k.construction)));
        self.remove_resident_vram_for_pid(pid, which);
        true
    }

    fn live(&self, pid: u32, construction: &str) -> Live {
        let first = self.models.lock().unwrap().get_mut(&pid).is_some_and(|entry| {
            entry.used.insert(construction.to_owned(), self.uses.fetch_add(1, Ordering::Relaxed));
            let count = entry.live.entry(construction.to_owned()).or_default();
            *count += 1;
            *count == 1
        });
        if first {
            crate::reclaim::ask_reclaimable();
        }
        Live(Arc::downgrade(&self.models), pid, construction.to_owned())
    }

    fn idle_changed(&self) {
        self.exits.get().into_iter().for_each(Exits::changed);
        crate::reclaim::ask_reclaimable();
    }

    /// Ends the idle deviceless executor of process `pid` and observes its exit.
    pub(crate) fn end_idle_executor(&self, pid: u32) -> bool {
        let worker = {
            let mut idle = self.deviceless.lock().unwrap();
            idle.iter()
                .position(|w| w.executor.birth.pid == pid)
                .map(|idx| idle.remove(idx))
        };
        let Some(worker) = worker else {
            return false;
        };
        let births = executor_births(&worker.executor.birth);
        self.terminate_standalone(worker);
        for birth in &births {
            let Ok(Some(process)) = platform::process::Exact::open(birth) else { continue };
            let mut watcher = platform::liveness::PidWatcher::new(birth.pid, Instant::now());
            while !process.wait_for(std::time::Duration::from_millis(100)).unwrap_or(true) {
                if platform::contain::all_stuck(std::slice::from_ref(birth)) {
                    tracing::warn!("pid {} is stuck in the kernel after its executor ended: what it holds stays", birth.pid);
                    break;
                }
                let report = watcher.check(Instant::now(), 0);
                if report.is_stalled() {
                    if report.evidence == Some(platform::liveness::Evidence::Exited) {
                        break;
                    }
                    tracing::warn!("pid {} stalled while exiting ({}): what it holds stays", birth.pid, report.summary());
                    break;
                }
            }
        }
        true
    }

    /// Every idle deviceless executor `which` names ends.
    fn end_idle_executors(&self, which: impl Fn(&StandaloneWorker) -> bool) {
        while self.end_idle_deviceless(&which) {}
    }

    pub(crate) fn keep(self: &Arc<Self>, engine: &Arc<Engine>, actor: &str) {
        self.keep_with(engine, actor, None);
    }

    pub(crate) fn keep_preparing(self: &Arc<Self>, engine: &Arc<Engine>, actor: &str, preparation: &Stoppable) {
        self.keep_with(engine, actor, Some(preparation));
    }

    fn keep_with(self: &Arc<Self>, engine: &Arc<Engine>, actor: &str, preparation: Option<&Stoppable>) {
        let _pass = self.keeping.lock().unwrap();
        for member in self.warm_set(actor) {
            // The set is another one now, or its project is locked.
            if !self.warm_set(actor).iter().any(|now| Arc::ptr_eq(now, &member)) {
                continue;
            }
            if preparation.is_some_and(|preparation| preparation.stop.is_cancelled()) {
                if member.payload.is_some() { *member.prepared.lock().unwrap() = Some(false); }
                *member.held_back.lock().unwrap() = "its warm preparation was canceled";
                continue;
            }
            if let (Some(plan), Some(fetch), true) = (&member.plan, &member.fetch, member.level >= Level::Downloaded) {
                if let Err(error) = fetch.keep(&plan.read()) {
                    tracing::warn!("warm set: downloading {}: {error}", plan.construction);
                }
            }
            let held_back = match (&member.plan, member.level) {
                (_, Level::Installed) => "",
                (None, _) => UNBOUND,
                (Some(plan), Level::Downloaded) if !self.downloaded(plan) => "its weights are downloading",
                (_, Level::Downloaded) => "",
                (_, Level::Imported) => "",
                (Some(plan), Level::Host | Level::Gpu) => self.load_member(engine, &member, plan, preparation),
            };
            *member.held_back.lock().unwrap() = held_back;
        }
    }

    pub(crate) fn keep_all(self: &Arc<Self>, engine: &Arc<Engine>) {
        let actors: Vec<String> = self.members.lock().unwrap().keys().cloned().collect();
        if actors.is_empty() {
            return;
        }
        let (pool, engine) = (self.clone(), engine.clone());
        let started = std::thread::Builder::new()
            .name("warm-set".into())
            .spawn(move || actors.iter().for_each(|actor| pool.keep(&engine, actor)));
        if let Err(error) = started {
            tracing::warn!("warm set: {error}");
        }
    }

    /// Bring a warm-set member to `Level::Host | Level::Gpu` by submitting a `Priority::Batch`
    /// job to `NodeScheduler` when a GPU is idle and no foreground request is queued.
    fn load_member(
        self: &Arc<Self>,
        engine: &Arc<Engine>,
        member: &Member,
        plan: &Plan,
        preparation: Option<&Stoppable>,
    ) -> &'static str {
        let (held, level) = (&member.held, member.level);
        if member.payload.is_some() {
            if let Some(ready) = *member.prepared.lock().unwrap() {
                return if !ready {
                    "its program was held back; explicitly warm again to retry"
                } else if self.level_of(plan).is_some_and(|holds| holds >= level) {
                    ""
                } else {
                    "its prepared program may have retired; explicitly warm again to prepare"
                };
            }
        } else if self.level_of(plan).is_some_and(|holds| holds >= level) {
            return "";
        }
        if !self.scheduler.gpu_occupancy().iter().any(|o| !o.out_of_service && !o.busy) {
            return "a request holds the GPU; it loads when that ends";
        }
        if gpu_request_queued(engine, None) {
            return "a request is queued; it loads after";
        }
        if member.payload.is_some() {
            *member.prepared.lock().unwrap() = Some(false);
            return "its executor does not prepare programs from a warm payload";
        }
        if !self.can_be_read(plan) {
            return AWAY;
        }
        let job_id = self.host_budget.alloc_job_id();
        let (tx, rx) = std::sync::mpsc::channel();
        let min_activation = min_activation_vram_bytes_for(entrypoint_capabilities_for_plan(
            held,
            None,
            &plan.entrypoint,
        ));
        let per_rank_vram_bytes = self.plan_per_rank_vram_bytes(plan, held.record.native_executor.as_ref(), min_activation);
        let spec = JobSpec {
            id: job_id,
            priority: Priority::Batch,
            model_key: plan.construction.clone(),
            allowed_widths: vec![1],
            is_gang_capable: false,
            per_rank_vram_bytes,
            needs_vram_bytes: Some(per_rank_vram_bytes),
            concurrent_vram_bytes: plan_concurrent_vram_bytes(plan, held.record.native_executor.as_ref(), min_activation),
            per_rank_host_ram_bytes: self
                .plan_strassen_host_ram_bytes(plan)
                .min(self.host_budget.total_budget_bytes()),
            per_rank_host_ram_credit_bytes: self
                .plan_strassen_host_ram_credit_bytes(plan)
                .min(self.host_budget.total_budget_bytes()),
            ..JobSpec::default()
        };
        let halt = preparation.map(|prep| {
            let sched = Arc::clone(&self.scheduler);
            prep.during(move || {
                sched.cancel_job(job_id, "warm preparation canceled");
                Ok(())
            })
        });
        self.scheduler.submit_job(
            spec,
            JobMeta::default(),
            JobAction::OnDispatch(Box::new(move |res| {
                let _ = tx.send(res);
            })),
        );
        let grant = match rx.recv() {
            Ok(Ok(grant)) => grant,
            Ok(Err(_)) | Err(_) => {
                drop(halt);
                return if preparation.is_some_and(|p| p.stop.is_cancelled()) {
                    "its warm preparation was canceled"
                } else {
                    "a request holds the GPU; it loads when that ends"
                };
            }
        };
        let res = self.prewarm_on_gpu(engine, held, plan.clone(), grant, &[]);
        drop(halt);
        if preparation.is_some_and(|p| p.stop.is_cancelled()) {
            return "its warm preparation was canceled";
        }
        match res {
            Ok(()) => "",
            Err(error) => {
                tracing::warn!("warm set: loading {}: {error}", plan.construction);
                "its load failed (the machine's log says why)"
            }
        }
    }

    pub(crate) fn members(&self, actor: &str) -> Vec<(Level, &'static str)> {
        let holds = |member: &Arc<Member>| {
            let (holds, held_back) = (self.holding(member), *member.held_back.lock().unwrap());
            match (holds < member.level, holds, held_back) {
                (false, ..) => (holds, ""),
                (true, _, "") => (holds, "it isn't loaded now; its next run loads it"),
                (true, ..) => (holds, held_back),
            }
        };
        self.warm_set(actor).iter().map(holds).collect()
    }
    pub(crate) fn prepared_members(&self, actor: &str) -> Vec<Option<bool>> {
        self.warm_set(actor).iter().map(|member| *member.prepared.lock().unwrap()).collect()
    }
    fn warm_set(&self, actor: &str) -> Vec<Arc<Member>> {
        let sets = self.members.lock().unwrap();
        sets.get(actor).map(|set| set.members.clone()).unwrap_or_default()
    }
    fn holding(&self, member: &Member) -> Level {
        let executor = member.plan.as_ref().and_then(|plan| self.level_of(plan));
        let executor = if member.payload.is_some() && *member.prepared.lock().unwrap() != Some(true) {
            executor.map(|level| level.min(Level::Host))
        } else { executor };
        match (executor, &member.plan) {
            (Some(level), _) => level,
            (None, Some(plan)) if self.downloaded(plan) => Level::Downloaded,
            _ => Level::Installed,
        }
    }

    /// Whether the store holds the structure of every model `plan` binds, and none is from before its conversion.
    pub(crate) fn holds(&self, plan: &Plan) -> bool {
        let read = |id: &str| crate::storage::structure(&self.store, id);
        plan.selections().iter().all(|selected| read(&selected.manifest).is_ok_and(|(_, read)| !crate::published::old(&read)))
    }
    /// Every model `plan` binds, open: the store keeps each until these close (tfs-302). An error when one's structure is gone.
    pub(crate) fn hold(&self, plan: &Plan) -> io::Result<Vec<tensorfs::store::Checkpoint>> {
        plan.selections().iter().map(|selected| crate::storage::checkpoint(&self.store, &selected.manifest)).collect()
    }
    /// Acquire [`tensorfs::store::retention::Hold`]s pinning every checkpoint `plan` binds.
    pub(crate) fn hold_plan(&self, plan: &Plan) -> io::Result<Vec<Arc<tensorfs::store::retention::Hold>>> {
        plan.selections()
            .iter()
            .map(|selected| crate::storage::hold_checkpoint(&self.store, &selected.manifest))
            .collect()
    }
    /// Every object its calls may read is here, on-demand slots' too: `downloaded`.
    pub(crate) fn downloaded(&self, plan: &Plan) -> bool {
        plan.read().iter().all(|(manifest, components)| crate::access::whole(&self.store, manifest, components))
    }
    /// `downloaded` for `preparation`, as Status reads it (cl-1202): from the store's files, composing no adapter view. One this
    /// process doesn't keep is judged by what composes it, its base and its LoRAs.
    pub(crate) fn downloaded_now(&self, preparation: &Preparation) -> bool {
        let Ok(plan) = Plan::of(preparation) else { return false };
        let whole = |id: &str, components: &[String]| crate::access::whole(&self.store, id, components);
        plan.slots.iter().all(|slot| match (&slot.view, crate::storage::view(&slot.binding.snapshot)) {
            (Some(recipe), None) => whole(recipe.base.as_str(), slot.binding.components.as_slice())
                && recipe.selections.iter().all(|chosen| match chosen.source_component.is_empty() {
                    true => whole(chosen.checkpoint.as_str(), &[]),
                    false => whole(chosen.checkpoint.as_str(), std::slice::from_ref(&chosen.source_component)),
                }),
            _ => whole(slot.binding.snapshot.as_str(), slot.binding.components.as_slice()),
        })
    }
    /// The highest level each App of each generation holds now (keyed `(generation,
    /// application)`): from live executors. A callee's executors in a caller's environment
    /// are its own, never the caller's.
    pub(crate) fn levels(&self) -> BTreeMap<App, Level> {
        let mut highest: BTreeMap<App, Level> = BTreeMap::new();
        for entry in self.levels.lock().unwrap().values() {
            if entry.app.0.is_empty() && entry.app.1.is_empty() {
                continue;
            }
            let held = highest.entry(entry.app.clone()).or_insert(entry.level);
            *held = (*held).max(entry.level);
        }
        highest
    }
    /// Every idle deviceless executor's exit handle, for [`Exits`].
    fn idle_handles(&self) -> Vec<std::fs::File> {
        self.deviceless
            .lock()
            .unwrap()
            .iter()
            .filter_map(|w| w.executor.observer_pidfd().ok())
            .collect()
    }

    /// Idle deviceless executors that exited leave the pool and are reaped.
    fn reap(&self) {
        let ended = |w: &StandaloneWorker| w.executor.birth.ended().unwrap_or(false);
        drop(
            self.deviceless
                .lock()
                .unwrap()
                .extract_if(.., |w| ended(w))
                .collect::<Vec<_>>(),
        );
        let gone_tenants: Vec<u32> = self
            .tenants
            .lock()
            .unwrap()
            .iter()
            .filter(|(_, t)| t.exact.ended())
            .map(|(&pid, _)| pid)
            .collect();
        if !gone_tenants.is_empty() {
            let mut tenants = self.tenants.lock().unwrap();
            for pid in gone_tenants {
                tenants.remove(&pid);
            }
            drop(tenants);
            self.ledgers_exited();
        }
    }
    /// A call's degree as its declaration, this machine, and `generation`'s executor set it:
    /// 0 for `accelerator=False` or a machine with no GPU, else its constructed slots' group,
    /// or the GPUs a call that constructs nothing asks for (one by default), up to what the
    /// machine and executor support. Legacy single-GPU-process native Strassen (`gpu-worker`)
    /// binaries cap their scheduled degree to `1`; multi-lane `gpu-worker` daemons advertising
    /// `Hello::multi_lane > 0` unlock multi-GPU Ulysses degrees (`2/4/7/8`) on Run #1 via lazy
    /// `Hello` probing.
    pub(crate) fn degree_for(
        &self,
        entry: &serde_json::Value,
        generation: Option<&crate::catalog::Generation>,
        wanted: u32,
    ) -> u32 {
        self.degree_for_with_probe(entry, generation, wanted, true)
    }

    /// Read-only/non-blocking variant of [`Self::degree_for`] that uses only cached multi-lane
    /// daemon state and never spawns a subprocess (safe under `Service::stopped` and read-only
    /// status/queue polls).
    pub(crate) fn degree_for_cached(
        &self,
        entry: &serde_json::Value,
        generation: Option<&crate::catalog::Generation>,
        wanted: u32,
    ) -> u32 {
        self.degree_for_with_probe(entry, generation, wanted, false)
    }

    /// Whether `entry` (or its package's built-in catalog spec) declares multi-GPU parallel
    /// execution (`parallel_degrees` containing any degree `> 1`, directly or via composed
    /// `calls`), eligible to trigger a cold-pool `Hello` capability probe before any lane has been
    /// opened (`cl-1499`). Warm workers always consult cached `Hello::parallel_capabilities`.
    fn entry_declares_parallel(entry: Option<&serde_json::Value>, package: &str) -> bool {
        let arr_has_parallel = |val: &serde_json::Value| {
            val.get("parallel_degrees")
                .and_then(serde_json::Value::as_array)
                .is_some_and(|arr| arr.iter().any(|d| d.as_u64().is_some_and(|n| n > 1)))
        };
        if let Some(e) = entry {
            if arr_has_parallel(e) {
                return true;
            }
            if let Some(calls) = e.get("calls").and_then(serde_json::Value::as_array) {
                for call in calls {
                    if let Some(callee_pkg) =
                        call.get("package").and_then(serde_json::Value::as_str)
                    {
                        if api::builtins::find(callee_pkg)
                            .is_some_and(|b| b.spec.parallel_degrees.iter().any(|&d| d > 1))
                        {
                            return true;
                        }
                    }
                }
            }
        }
        api::builtins::find(package)
            .is_some_and(|b| b.spec.parallel_degrees.iter().any(|&d| d > 1))
    }

    /// Record truthful Option B capabilities observed on a live Strassen worker `Hello` reply.
    pub(crate) fn record_strassen_hello(
        &self,
        native: &crate::native_executor::NativeExecutor,
        hello: &executor_api::Hello,
    ) {
        let (binary, multi_call) = match native {
            crate::native_executor::NativeExecutor::Strassen(path) => (path.as_path(), false),
            crate::native_executor::NativeExecutor::StrassenMultiCall(path) => {
                (path.as_path(), true)
            }
            _ => return,
        };
        let canonical = fs::canonicalize(binary).unwrap_or_else(|_| binary.to_path_buf());
        let stamp = binary_file_stamp(&canonical);
        self.strassen_capabilities.lock().unwrap().insert(
            (canonical, multi_call),
            CachedStrassenCapabilities {
                stamp,
                option_b_worker: hello.option_b_worker > 0,
                parallel_capabilities: hello.parallel_capabilities.clone(),
                sidecar_schema_hash: hello
                    .sidecar_schema_hash
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned),
                sidecar_sha256: hello
                    .sidecar_sha256
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned),
                probe_failed: false,
            },
        );
    }

    /// Most recently observed `(sidecar_sha256, sidecar_schema_hash)` from a live Strassen `Hello`.
    pub(crate) fn observed_sidecar_identity(&self) -> (Option<String>, Option<String>) {
        let non_empty = |v: &Option<String>| {
            v.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned)
        };
        let caps = self.strassen_capabilities.lock().unwrap();
        let sha = caps.values().filter(|c| !c.probe_failed).find_map(|c| non_empty(&c.sidecar_sha256));
        let schema = caps.values().filter(|c| !c.probe_failed).find_map(|c| non_empty(&c.sidecar_schema_hash));
        (sha, schema)
    }

    /// Inspect the active on-disk GPU kernel sidecar for this pool's GPU inventory (stamp-cached).
    pub(crate) fn on_disk_sidecar_identity(
        &self,
    ) -> Option<crate::machine::local_sidecars::ActiveSidecarIdentity> {
        let dir = self
            .sidecar_healer
            .lock()
            .unwrap()
            .as_ref()
            .and_then(|h| h.cached_lib_dir())
            .or_else(|| self.config.sidecar_dir.clone())?;
        self.active_sidecar_cache.inspect(&dir, &self.config.inventory, platform::release::TARGET)
    }

    /// Runtime-verified `(sidecar_sha256, sidecar_schema_hash)` for `/v1/status`: prefers live
    /// worker `Hello`, falling back to the actual on-disk resolved GPU sidecar while idle.
    /// NEVER fabricates the compile-time `SIDECAR_SCHEMA_HASH` constant (`cl-1446`).
    pub(crate) fn sidecar_identity(&self) -> (Option<String>, Option<String>) {
        let (obs_sha, obs_schema) = self.observed_sidecar_identity();
        if obs_sha.is_some() && obs_schema.is_some() {
            return (obs_sha, obs_schema);
        }
        let on_disk = self.on_disk_sidecar_identity();
        (
            obs_sha.or_else(|| on_disk.as_ref().map(|id| id.sha256.clone())),
            obs_schema.or_else(|| on_disk.and_then(|id| id.schema_hash)),
        )
    }

    /// Query cached Option B `Hello` capabilities for `(binary, multi_call)`, optionally running
    /// a zero-CUDA one-shot `Hello` probe when `allow_probe` is true and no entry matching the
    /// binary's current file stamp exists.
    fn probe_strassen_capabilities(
        &self,
        binary: &Path,
        multi_call: bool,
        allow_probe: bool,
    ) -> Option<CachedStrassenCapabilities> {
        if self.devices.len() <= 1 || self.stopped.load(Ordering::Acquire) {
            return None;
        }
        let canonical_path = fs::canonicalize(binary).unwrap_or_else(|_| binary.to_path_buf());
        let key = (canonical_path.clone(), multi_call);
        let stamp = binary_file_stamp(&canonical_path);
        if let Some(cached) = self.strassen_capabilities.lock().unwrap().get(&key).cloned() {
            if cached.stamp == stamp {
                return (!cached.probe_failed).then_some(cached);
            }
            if !allow_probe {
                return (!cached.probe_failed).then_some(cached);
            }
        }
        if !allow_probe || !canonical_path.is_file() {
            return None;
        }
        let _probe_guard = self.strassen_probe_lock.lock().unwrap();
        if self.stopped.load(Ordering::Acquire) {
            return None;
        }
        if let Some(cached) = self.strassen_capabilities.lock().unwrap().get(&key).cloned() {
            if cached.stamp == stamp {
                return (!cached.probe_failed).then_some(cached);
            }
        }
        let probed = (|| -> io::Result<executor_api::Hello> {
            let (root, socket, directory) = self.endpoint_in(None)?;
            struct ProbeCleanup {
                dir: Option<File>,
                root: PathBuf,
            }
            impl Drop for ProbeCleanup {
                fn drop(&mut self) {
                    drop(self.dir.take());
                    let _ = fs::remove_dir_all(&self.root);
                }
            }
            let _cleanup = ProbeCleanup {
                dir: Some(directory),
                root: root.clone(),
            };
            let mut seal =
                Seal::prepare(self.config.programs_root(&self.root), &self.incarnation, "option-b-probe", "")?;
            seal.group = false;
            seal.tensorfs_home = Some(self.store.root().to_path_buf());
            seal.ephemeral_tmp = self.ephemeral_tmp()?;
            let (environment, sidecar_dir, cuda_runtime) = self.executor_environment_with_sidecars()?;
            let native = if multi_call {
                crate::native_executor::NativeExecutor::StrassenMultiCall(canonical_path.clone())
            } else {
                crate::native_executor::NativeExecutor::Strassen(canonical_path.clone())
            };
            let config = ExecutorConfig {
                native,
                root,
                socket,
                environment,
                seal,
                generation_hold: None,
                cgroup_namespace: Some(platform::contain::namespace(
                    self.root.parent().unwrap_or(&self.root),
                )),
                ephemeral_logs: self.config.zero_trace,
                sidecar_dir,
                cuda_runtime,
            };
            let executor = DeviceExecutor::spawn_owned(config, &self.launcher, |_, _| Ok(()))?;
            let hello = executor.hello.clone();
            let _ = executor.terminate();
            Ok(hello)
        })();
        match probed {
            Ok(hello) => {
                let cached = CachedStrassenCapabilities {
                    stamp,
                    option_b_worker: hello.option_b_worker > 0,
                    parallel_capabilities: hello.parallel_capabilities,
                    sidecar_schema_hash: hello
                        .sidecar_schema_hash
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned),
                    sidecar_sha256: hello
                        .sidecar_sha256
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned),
                    probe_failed: false,
                };
                self.strassen_capabilities
                    .lock()
                    .unwrap()
                    .insert(key, cached.clone());
                Some(cached)
            }
            Err(err) => {
                tracing::debug!(
                    binary = %canonical_path.display(),
                    multi_call,
                    error = %err,
                    "Option B gpu-worker Hello capability probe failed; capping to degree=1"
                );
                self.strassen_capabilities.lock().unwrap().insert(
                    key,
                    CachedStrassenCapabilities {
                        stamp,
                        option_b_worker: false,
                        parallel_capabilities: Vec::new(),
                        sidecar_schema_hash: None,
                        sidecar_sha256: None,
                        probe_failed: true,
                    },
                );
                None
            }
        }
    }

    fn strassen_supports_option_b(
        &self,
        binary: &Path,
        multi_call: bool,
        allow_probe: bool,
    ) -> bool {
        self.probe_strassen_capabilities(binary, multi_call, allow_probe)
            .is_some_and(|caps| caps.option_b_worker)
    }

    /// Look up truthful multi-GPU degrees for `(package, entrypoint)` solely from the runtime's
    /// Option B `Hello::parallel_capabilities` (`cl-1444`: arbitrary per-gang NCCL communicators
    /// across `N` permanent per-GPU pure-executor workers). Fails closed (`None`) whenever the
    /// binary is not an Option B worker or has not advertised multi-GPU support for `(package, entrypoint)`.
    fn runtime_parallel_degrees(
        &self,
        native_executor: Option<&crate::native_executor::NativeExecutor>,
        package: &str,
        entrypoint: &str,
        entry: Option<&serde_json::Value>,
        allow_probe: bool,
    ) -> Option<Vec<u32>> {
        if self.devices.len() <= 1 || self.stopped.load(Ordering::Acquire) {
            return None;
        }
        let leaf = package.rsplit('/').next().unwrap_or(package);
        let canonical_family = api::builtins::find(package)
            .map(|b| b.spec.family_name())
            .unwrap_or(leaf);
        let (binary, multi_call) = match native_executor {
            Some(crate::native_executor::NativeExecutor::Strassen(path)) => (path.as_path(), false),
            Some(crate::native_executor::NativeExecutor::StrassenMultiCall(path)) => {
                (path.as_path(), true)
            }
            Some(crate::native_executor::NativeExecutor::StrassenWasm {
                binary,
                multi_call,
                uses_custom_gpu_kernels: false,
                ..
            }) => (binary.as_path(), *multi_call),
            _ => return None,
        };
        let effective_probe = allow_probe && Self::entry_declares_parallel(entry, package);
        let caps = self.probe_strassen_capabilities(binary, multi_call, effective_probe)?;
        if !caps.option_b_worker || caps.parallel_capabilities.is_empty() {
            return None;
        }
        let cap = caps.parallel_capabilities.iter().find(|cap| {
            (cap.family == canonical_family || cap.family == leaf)
                && (cap.entrypoints.is_empty()
                    || cap.entrypoints.iter().any(|ep| ep == entrypoint))
        })?;
        let avail = self.devices.len() as u32;
        let mut degrees = api::estimate::sanitize_ulysses_degrees(&cap.supported_degrees, avail);
        if !degrees.contains(&1) {
            degrees.push(1);
            degrees.sort_unstable();
        }
        if degrees.iter().any(|&d| d > 1) {
            Some(degrees)
        } else {
            None
        }
    }

    fn degree_for_with_probe(
        &self,
        entry: &serde_json::Value,
        generation: Option<&crate::catalog::Generation>,
        wanted: u32,
        allow_probe: bool,
    ) -> u32 {
        // Weightless `.wasm` packages (no constructed model slots, not custom GPU kernels,
        // accelerator != Some(true)) execute in-process inside Engine with zero GPU lease (`cl-1497`).
        if let Some(generation_rec) = generation {
            if generation_rec
                .native_executor
                .as_ref()
                .is_some_and(|n| n.is_wasm() && !n.uses_custom_gpu_kernels())
                && entry.get("accelerator").and_then(serde_json::Value::as_bool) != Some(true)
                && !api::interface::models(entry).iter().any(constructed)
            {
                return 0;
            }
        }
        if entry.get("accelerator").and_then(serde_json::Value::as_bool) != Some(false) {
            if let Some(generation_rec) = generation {
                if let Some(ep_name) = entry.get("name").and_then(serde_json::Value::as_str) {
                    if let Some(degrees) = self.runtime_parallel_degrees(
                        generation_rec.native_executor.as_ref(),
                        &generation_rec.package,
                        ep_name,
                        Some(entry),
                        allow_probe,
                    ) {
                        if wanted > 0 {
                            return degrees
                                .iter()
                                .copied()
                                .filter(|&d| d <= wanted)
                                .max()
                                .unwrap_or(1);
                        }
                        return degrees.last().copied().unwrap_or(1);
                    }
                }
            }
        }
        let max_degree = self.degree_capped_quiet(entry, wanted, true);
        let multi_gpu = max_degree > 1
            && generation.is_none_or(|g| self.supports_multi_gpu_for_with_probe(g, allow_probe));
        self.degree_capped(entry, wanted, multi_gpu)
    }

    /// True when `generation` can schedule multi-GPU groups (`degree > 1`) on this pool: this
    /// pool has negotiated `Hello::multi_lane > 0` with a node-wide `gpu-worker` daemon for
    /// `generation`'s Strassen binary.
    pub(crate) fn supports_multi_gpu_for(&self, generation: &crate::catalog::Generation) -> bool {
        self.supports_multi_gpu_for_with_probe(generation, true)
    }

    /// Read-only/non-blocking variant of [`Self::supports_multi_gpu_for`] that checks only cached
    /// multi-lane capability and never spawns a subprocess.
    pub(crate) fn supports_multi_gpu_cached(&self, generation: &crate::catalog::Generation) -> bool {
        self.supports_multi_gpu_for_with_probe(generation, false)
    }

    fn supports_multi_gpu_for_with_probe(
        &self,
        generation: &crate::catalog::Generation,
        allow_probe: bool,
    ) -> bool {
        self.supports_multi_gpu_for_native_with_probe(generation.native_executor.as_ref(), allow_probe)
    }

    /// Like [`Self::supports_multi_gpu_for`], taking the resolved native executor directly
    /// (used during plan preparation before a generation record is loaded).
    pub(crate) fn supports_multi_gpu_for_native(
        &self,
        native: Option<&crate::native_executor::NativeExecutor>,
    ) -> bool {
        self.supports_multi_gpu_for_native_with_probe(native, true)
    }

    fn supports_multi_gpu_for_native_with_probe(
        &self,
        native: Option<&crate::native_executor::NativeExecutor>,
        allow_probe: bool,
    ) -> bool {
        if self.devices.len() <= 1 || self.stopped.load(Ordering::Acquire) {
            return false;
        }
        match native {
            None => true,
            Some(crate::native_executor::NativeExecutor::Strassen(bin)) => {
                self.strassen_supports_option_b(bin, false, allow_probe)
            }
            Some(crate::native_executor::NativeExecutor::StrassenMultiCall(bin)) => {
                self.strassen_supports_option_b(bin, true, allow_probe)
            }
            Some(crate::native_executor::NativeExecutor::StrassenWasm {
                binary,
                multi_call,
                uses_custom_gpu_kernels: false,
                ..
            }) => self.strassen_supports_option_b(binary, *multi_call, allow_probe),
            Some(_) => false,
        }
    }

    /// Compute a call's degree with an explicit `multi_gpu_group` capability flag.
    pub(crate) fn degree_capped(
        &self,
        entry: &serde_json::Value,
        wanted: u32,
        multi_gpu_group: bool,
    ) -> u32 {
        self.degree_capped_inner(entry, wanted, multi_gpu_group, true)
    }

    /// Quiet variant of [`Self::degree_capped`] used for speculative multi-GPU eligibility checks
    /// so we never emit duplicate or conflicting warnings before the final degree is resolved.
    pub(crate) fn degree_capped_quiet(
        &self,
        entry: &serde_json::Value,
        wanted: u32,
        multi_gpu_group: bool,
    ) -> u32 {
        self.degree_capped_inner(entry, wanted, multi_gpu_group, false)
    }

    fn degree_capped_inner(
        &self,
        entry: &serde_json::Value,
        wanted: u32,
        multi_gpu_group: bool,
        warn: bool,
    ) -> u32 {
        let available = if multi_gpu_group {
            self.devices.len()
        } else {
            self.devices.len().min(1)
        };
        let models = entry.get("models").and_then(serde_json::Value::as_array).cloned().unwrap_or_default();
        let constructed: Vec<_> = models.into_iter().filter(constructed).collect();
        match entry.get("accelerator").and_then(serde_json::Value::as_bool) {
            Some(false) => 0,
            _ if available == 0 => 0,
            // It constructs nothing: the GPUs it asks for, held by its one process, up to what there are.
            _ if constructed.is_empty() => {
                if warn && wanted as usize > available {
                    tracing::warn!("{wanted} GPUs asked of a machine/executor supporting {available}: it runs on {available}");
                }
                wanted.clamp(1, available as u32)
            }
            _ => group_degree(&constructed, wanted, available),
        }
    }

    /// The widths a root of `entry` takes here, smallest first (`Invocation::widths`): its
    /// constructed slots' groups; a deviceless root's, the groups of the calls it makes. A count
    /// asked for is the one width, as near it as it goes. None: it holds no GPU.
    pub(crate) fn widths(&self, entry: &serde_json::Value, generation: &crate::catalog::Generation, wanted: u32) -> Vec<u32> {
        self.widths_with_probe(entry, generation, wanted, true)
    }

    /// Read-only/non-blocking variant of [`Self::widths`] that never spawns a subprocess
    /// (used by status/watch/keepalive/queue-estimation polls and while holding `Service::stopped`).
    pub(crate) fn widths_cached(&self, entry: &serde_json::Value, generation: &crate::catalog::Generation, wanted: u32) -> Vec<u32> {
        self.widths_with_probe(entry, generation, wanted, false)
    }

    fn widths_with_probe(
        &self,
        entry: &serde_json::Value,
        generation: &crate::catalog::Generation,
        wanted: u32,
        allow_probe: bool,
    ) -> Vec<u32> {
        let ep_name = entry
            .get("name")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default();
        let is_accelerator_false =
            entry.get("accelerator").and_then(serde_json::Value::as_bool) == Some(false);
        let has_calls = entry
            .get("calls")
            .and_then(serde_json::Value::as_array)
            .is_some_and(|calls| !calls.is_empty());

        // Truthful code-derived capabilities from `Hello::parallel_capabilities`:
        // direct GPU entrypoints OR orchestrator roots (`accelerator: false` with `calls`)
        // whose child entrypoints are wired for multi-GPU Ulysses execution.
        if self.devices.len() > 1 && (!is_accelerator_false || has_calls) {
            let mut runtime_degrees = self.runtime_parallel_degrees(
                generation.native_executor.as_ref(),
                &generation.package,
                ep_name,
                Some(entry),
                allow_probe,
            );
            if runtime_degrees.is_none() && has_calls {
                if let Some(calls) = entry.get("calls").and_then(serde_json::Value::as_array) {
                    for call in calls {
                        if let Some(fn_name) =
                            call.get("function").and_then(serde_json::Value::as_str)
                        {
                            let call_pkg = call
                                .get("package")
                                .and_then(serde_json::Value::as_str)
                                .filter(|p| !p.is_empty())
                                .unwrap_or(&generation.package);
                            if let Some(found) = self.runtime_parallel_degrees(
                                generation.native_executor.as_ref(),
                                call_pkg,
                                fn_name,
                                Some(entry),
                                allow_probe,
                            ) {
                                runtime_degrees = Some(found);
                                break;
                            }
                        }
                    }
                }
            }
            if let Some(degrees) = runtime_degrees {
                if wanted > 0 {
                    let picked = degrees
                        .iter()
                        .copied()
                        .filter(|&d| d <= wanted)
                        .max()
                        .unwrap_or(1);
                    return vec![picked];
                }
                return degrees;
            }
        }

        let models: Vec<_> = (entry.get("models").and_then(serde_json::Value::as_array).into_iter().flatten())
            .filter(|model| constructed(model)).cloned().collect();
        let max_degree = self.degree_capped_quiet(entry, wanted, true);
        let could_use_multi_gpu = self.devices.len() > 1
            && (max_degree > 1
                || (max_degree == 0
                    && has_calls
                    && (wanted > 1
                        || (wanted == 0
                            && generation
                                .groups_for_available(self.devices.len())
                                .iter()
                                .any(|&d| d > 1)))));
        let multi_gpu =
            could_use_multi_gpu && self.supports_multi_gpu_for_with_probe(generation, allow_probe);
        let available = if multi_gpu {
            self.devices.len()
        } else {
            self.devices.len().min(1)
        };
        let degree = self.degree_capped(entry, wanted, multi_gpu);
        match degree {
            0 if available == 0 => vec![],
            0 if wanted > 0 => vec![wanted.min(available as u32)],
            0 => generation.groups_for_available(available),
            degree if models.is_empty() || wanted > 0 => vec![degree],
            _ => group_degrees(&models, 0, available),
        }
    }

    /// Derive each model slot's binding from the installed SDK's real static interface and
    /// the model the run's preparation resolved for it (`grants`, one per slot, `published`):
    /// a constructed slot becomes the plan's construction, a `Weights[M]` one its source.
    /// `unbound` are the on-demand slots that did not bind, by parameter; one whose model it
    /// can't load joins them (xs-186). `degree` 0 takes the widest group every constructed slot
    /// declares on this machine. No model code executes during description/preparation.
    pub(crate) fn prepare_root(
        &self,
        installed: &crate::journal::Installation,
        entrypoint: &str,
        choices: &[crate::stored::ModelChoice],
        grants: &[ModelGrant],
        mut unbound: BTreeMap<String, (String, String)>,
        degree: u32,
        multi_gpu_group: bool,
        native_executor: Option<&crate::native_executor::NativeExecutor>,
    ) -> io::Result<Plan> {
        let invalid = |detail: &str| io::Error::new(io::ErrorKind::InvalidData, detail.to_string());
        let interface: serde_json::Value =
            serde_json::from_slice(&installed.interface).map_err(io::Error::other)?;
        let entry = api::interface::entrypoint(&interface, entrypoint)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("The package does not define an entrypoint named '{entrypoint}'."),
                )
            })?;
        let application = api::interface::application(&interface)
            .ok_or_else(|| invalid("The package metadata does not name an application."))?;
        let checked = api::interface::normalized_function(entry).map_err(|why| invalid(&why))?;
        let models = api::interface::models(&checked).to_vec();
        let prefix = format!("{entrypoint}.models.");
        let slot_of = |model: &serde_json::Value| -> io::Result<(
            String,
            String,
            Option<String>,
            Option<String>,
            Option<String>,
        )> {
            let path = model
                .get("path")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| invalid("The package metadata is missing a model slot path."))?;
            let parameter = path
                .strip_prefix(&prefix)
                .filter(|v| !v.is_empty() && !v.contains('.'))
                .ok_or_else(|| {
                    invalid(&format!(
                        "Model slot path '{path}' is not valid for entrypoint '{entrypoint}'."
                    ))
                })?;
            let source_path = model
                .get("source_path")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned);
            let canonical_path = model
                .get("canonical_path")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned);
            let canonical_param = model
                .get("canonical_param")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned);
            Ok((
                path.to_string(),
                parameter.to_string(),
                source_path,
                canonical_path,
                canonical_param,
            ))
        };
        let slots = models.iter().map(slot_of).collect::<io::Result<Vec<_>>>()?;
        for choice in choices {
            if !slots.iter().any(|(path, parameter, source_path, canonical_path, canonical_param)| {
                choice.parameter == *path
                    || choice.parameter == *parameter
                    || source_path.as_deref().is_some_and(|sp| choice.parameter == sp)
                    || canonical_path.as_deref().is_some_and(|cp| choice.parameter == cp)
                    || canonical_param.as_deref().is_some_and(|cp| choice.parameter == cp)
            }) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "Unknown model slot '{}': this entrypoint does not declare that model.",
                        choice.parameter
                    ),
                ));
            }
        }
        let runtime_degrees = if multi_gpu_group
            && entry.get("accelerator").and_then(serde_json::Value::as_bool) != Some(false)
        {
            self.runtime_parallel_degrees(
                native_executor,
                &installed.package,
                entrypoint,
                Some(entry),
                true,
            )
        } else {
            None
        };
        let degree = if let Some(degrees) = runtime_degrees {
            if degree > 0 {
                degrees
                    .iter()
                    .copied()
                    .filter(|&d| d <= degree)
                    .max()
                    .unwrap_or(1)
            } else {
                degrees.last().copied().unwrap_or(1)
            }
        } else {
            self.degree_capped(entry, degree, multi_gpu_group)
        };
        let models = crate::published::bound_slots(&models, &crate::published::left_unneeded(&unbound));
        let slots = models.iter().map(slot_of).collect::<io::Result<Vec<_>>>()?;
        let (mut planned, mut sources) = (vec![], vec![]);
        for (model, (path, parameter, source_path, canonical_path, canonical_param)) in
            models.iter().zip(&slots)
        {
            if unbound.contains_key(parameter) {
                continue;
            }
            let has_model_override = |c: &&crate::stored::ModelChoice| {
                !c.model.is_empty() || c.manifest.is_some() || !c.source.is_empty()
            };
            let chosen = choices
                .iter()
                .find(|c| {
                    (c.parameter == *path
                        || c.parameter == *parameter
                        || source_path.as_deref().is_some_and(|sp| c.parameter == sp))
                        && has_model_override(c)
                })
                .or_else(|| {
                    (canonical_path.is_some() || canonical_param.is_some()).then(|| {
                        choices.iter().find(|c| {
                            (canonical_path.as_deref().is_some_and(|cp| c.parameter == cp)
                                || canonical_param.as_deref().is_some_and(|cp| c.parameter == cp))
                                && has_model_override(c)
                        })
                    })?
                });
            let grant = grants
                .iter()
                .find(|grant| grant.package == installed.package && grant.slot == *path)
                .ok_or_else(|| invalid(&format!("No model checkpoint was resolved for slot '{path}'.")))?;
            if !constructed(model) {
                let length = crate::storage::held(&self.store, &grant.manifest)
                    .map_err(|_| {
                        invalid(&format!(
                            "The model checkpoint for '{path}' is not downloaded on this machine yet."
                        ))
                    })?
                    .length;
                if chosen.and_then(|c| c.manifest.as_ref()).is_some_and(|r| r.length != 0 && r.length != length) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "The cached model checkpoint size does not match the requested manifest. Retry the run to re-verify it.",
                    ));
                }
                sources.push(PlanSource {
                    parameter: parameter.clone(),
                    manifest: grant.manifest.clone(),
                    length,
                    model: grant.model.clone(),
                    release: grant.release.clone(),
                    lane: grant.lane.clone(),
                    precision: precision(&self.store, &grant.manifest),
                    components: chosen
                        .filter(|c| !c.components.is_empty())
                        .map(|c| c.components.clone())
                        .unwrap_or_else(|| declared_components(model))
                        .into_iter()
                        .filter(|c| grant.components.contains(c))
                        .collect(),
                    strength: chosen.and_then(|c| c.strength.as_deref()).filter(|given| !given.is_empty()).map(lora_strength).transpose()?,
                });
                continue;
            }
            let on_demand = model.get("on_demand").and_then(serde_json::Value::as_bool) == Some(true);
            let bind = || -> io::Result<PlanSlot> {
                let asked = chosen.map(|c| c.components.as_slice()).unwrap_or_default();
                let components = slot_parts(model, asked, grant)?;
                let (selected_encoded_bytes, length) = selected_bytes(&self.store, &grant.manifest, &components)?;
                if chosen
                    .and_then(|c| c.manifest.as_ref())
                    .is_some_and(|r| r.length != 0 && r.length != length)
                {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "The cached model checkpoint size does not match the requested manifest. Retry the run to re-verify it.",
                    ));
                }
                let binding = Binding {
                    application: application.into(),
                    model_binding_path: path.clone(),
                    model_parameter_name: parameter.clone(),
                    components,
                    snapshot: grant.manifest.clone(),
                    tree: grant.tree.clone(),
                    package: installed.package.clone(),
                    model: format!("{}@{}", grant.model, grant.release),
                    ..Default::default()
                };
                Ok(PlanSlot {
                    binding,
                    lane: grant.lane.clone(),
                    precision: precision(&self.store, &grant.manifest),
                    selected_encoded_bytes,
                    on_demand,
                    adapted: grant.adapted.clone(),
                    view: crate::storage::view(&grant.manifest).map(|view| view.recipe.clone()),
                })
            };
            match bind() {
                Ok(slot) => planned.push(slot),
                // An on-demand slot its model can't fill fails a call only when its function reads it.
                Err(e) if on_demand => {
                    let named = if grant.model.is_empty() { grant.manifest.clone() } else { format!("{}@{}", grant.model, grant.release) };
                    unbound.insert(parameter.clone(), ("model_preparation_failed".into(), format!("{parameter}: {named}: {e}")));
                }
                Err(e) => return Err(e),
            }
        }
        let executor_binary = canonical_strassen_binary(native_executor);
        let construction_degree = if executor_binary.is_some() { 1 } else { degree };
        let construction = construction(&installed.generation, &planned, construction_degree)?;
        let built = built(&installed.generation, &planned, construction_degree)?;
        let mut identity = serde_json::json!({"construction": built, "entrypoint": entrypoint, "slots": planned, "sources": sources});
        if !unbound.is_empty() {
            identity["unbound"] = serde_json::json!(unbound);
        }
        let id = format!("plan-{}", canonical_digest(identity)?);
        let executor = match (planned.is_empty(), executor_binary.as_deref()) {
            (true, _) => construction.clone(),
            (false, Some(binary)) => unified_strassen_environment(binary, degree)?,
            (false, None) => environment(&installed.generation, application, degree)?,
        };
        Ok(Plan {
            id,
            construction,
            executor,
            executor_binary,
            installation: installed.alias.clone(),
            generation: installed.generation.clone(),
            entrypoint: entrypoint.into(),
            slots: planned,
            sources,
            unbound,
            degree,
        })
    }
    /// `preparation`'s plan, each adapter view it reads kept in memory (composed again if lost).
    pub(crate) fn plan(&self, preparation: &Preparation) -> io::Result<Plan> {
        let plan = Plan::of(preparation)?;
        for slot in &plan.slots {
            if let Some(recipe) = &slot.view {
                crate::adapter::ensure(&self.store, &slot.binding.snapshot, recipe)?;
            }
        }
        Ok(plan)
    }
    /// Authoritative `Engine::NodeScheduler` reactor handle (`cl-1443`, `cl-1444`).
    pub(crate) fn scheduler(&self) -> &Arc<NodeScheduler> {
        &self.scheduler
    }

    /// Lock-free per-GPU live residency & preemption overlays exported by `NodeScheduler`.
    pub(crate) fn gpu_status_overlays(&self) -> BTreeMap<PhysicalGpuId, GpuStatusOverlay> {
        self.scheduler.gpu_status_overlays()
    }

    /// Canonical physical GPU identifiers ordered by envelope ordinal `0..N`.
    pub(crate) fn gpu_physical_ids(&self) -> &[PhysicalGpuId] {
        &self.gpu_ids
    }

    /// Physical per-GPU occupancy and out-of-service snapshot in envelope index order `0..N`
    /// for width estimation (`estimate::widths`).
    pub(crate) fn physical_device_occupancy(
        &self,
    ) -> (Vec<(bool, bool, Option<RootKey>)>, Vec<(RunKey, std::ops::Range<usize>)>) {
        let occ = self.scheduler.gpu_occupancy();
        let states = occ
            .iter()
            .map(|o| (o.out_of_service, o.busy, o.root_key.clone()))
            .collect();
        let mut by_run: BTreeMap<RunKey, (usize, usize)> = BTreeMap::new();
        for o in &occ {
            if o.busy {
                if let Some(ref rk) = o.run_key {
                    let ord = o.ordinal as usize;
                    by_run
                        .entry(rk.clone())
                        .and_modify(|(lo, hi)| {
                            *lo = (*lo).min(ord);
                            *hi = (*hi).max(ord + 1);
                        })
                        .or_insert((ord, ord + 1));
                }
            }
        }
        let active_lanes = by_run.into_iter().map(|(k, (lo, hi))| (k, lo..hi)).collect();
        (states, active_lanes)
    }

    /// Under Option B `NodeScheduler`, deviceless roots do not pre-reserve static GPU lanes.
    pub(crate) fn open(&self, _root: &RootKey) -> bool {
        false
    }

    /// Release a single-GPU parent's active scheduler lane while it awaits child run(s),
    /// returning its GPU to `Healthy` in `Engine::NodeScheduler` so child work can execute
    /// immediately without deadlocking single-GPU machines (`cr-434` Item 5).
    pub(crate) fn release(&self, run_key: &RunKey, grant_token: &str) -> Result<(), String> {
        self.scheduler
            .release_parent_gpu_for_child_wait(run_key.clone(), grant_token.to_owned())
    }

    /// Reacquire a single-GPU parent's scheduler lane after its awaited child run(s) complete,
    /// propagating poisoned/lost GPU faults loudly (`cr-434` Item 5).
    pub(crate) fn reacquire(&self, run_key: &RunKey, grant_token: &str) -> Result<(), String> {
        self.scheduler
            .reacquire_parent_gpu_after_child_wait(run_key.clone(), grant_token.to_owned())
    }

    /// Whether [`Self::release`] truly suspends an active `degree == 1` parent's scheduler lane
    /// and re-acquires it cleanly on resume (`cr-434` Item 5).
    #[inline]
    pub(crate) fn supports_gpu_parent_suspension(&self) -> bool {
        true
    }

    /// Background page-cache staging for the next queued GPU root once the active GPU call has stepped (`stage_queued_next`).
    pub(crate) fn lookahead(
        self: &Arc<Self>,
        engine: &Arc<Engine>,
        next: Option<(&RunKey, &Execution, &Plan)>,
    ) {
        let next = next.filter(|(key, record, plan)| {
            plan.degree == 1
                && record.invocation.parent.is_empty()
                && engine
                    .get_in_scope(key)
                    .is_ok_and(|now| now.state == State::Queued && now.cancel_actor.is_none())
        });
        self.stage_queued_next(engine, next);
    }

    /// Static per-rank VRAM demand (bytes) submitted in [`JobSpec::per_rank_vram_bytes`].
    /// Bounded by 75% of the `plan.degree`-th largest effective GPU VRAM (and 4 GiB for Strassen
    /// streaming) so 6 GiB caps remain admissible on single-GPU boxes while mixed-VRAM nodes
    /// (e.g. 8 + 48 GiB) do NOT clamp an isolated 1-GPU worker to the 8 GiB card (`B5`).
    pub(super) fn plan_per_rank_vram_bytes(
        &self,
        plan: &Plan,
        native: Option<&crate::native_executor::NativeExecutor>,
        min_activation_vram_bytes: u64,
    ) -> u64 {
        let mut effs: Vec<u64> = self.devices.iter().filter_map(|dev| {
            let total = memory::row(&dev.entry, &self.config.inventory).map_or(0, |r| r.memory_bytes);
            let eff = match self.config.gpu_memory_limit.filter(|&l| l > 0) {
                Some(cap) if total > 0 => total.min(cap),
                Some(cap) => cap,
                None => total,
            };
            (eff > 0).then_some(eff)
        }).collect();
        effs.sort_unstable_by(|a, b| b.cmp(a));
        let ref_vram = effs.get((plan.degree.max(1) as usize).saturating_sub(1)).or_else(|| effs.last()).copied().unwrap_or(0);
        let raw = plan_concurrent_vram_bytes(plan, native, min_activation_vram_bytes);
        if ref_vram == 0 || raw == 0 { return 0; }
        let usable_cap = (ref_vram.saturating_mul(3) / 4).max(1);
        let independent =
            native.is_some_and(crate::native_executor::NativeExecutor::uses_custom_gpu_kernels);
        if independent {
            raw.min(usable_cap)
        } else {
            plan_gpu_bytes_for_executor(plan, native)
                .saturating_add(min_activation_vram_bytes)
                .min(STRASSEN_STREAMING_ADMISSION_CAP_BYTES.max(min_activation_vram_bytes))
                .min(usable_cap)
        }
    }

    /// What run `id` of `construction` waits for after its worker, on the GPUs at `ordinals`, had too little memory for it; `beside` is what
    /// its next worker takes for itself. None: it ends. The scheduler ends one that no GPU here can have that much free for.
    #[allow(clippy::too_many_arguments)]
    fn waits_for_vram(&self, engine: &Engine, id: &str, construction: &str, usual: u64, ordinals: &[u32], beside: u64, reply: &Frame) -> io::Result<Option<u64>> {
        const MORE: u64 = 64 << 20;
        if !reply.ok || !reply.quiescent || !reply.poisoned.is_empty() { return Ok(None) }
        let last = engine.get(id)?.needs_vram.unwrap_or(0);
        let gpus = || {
            let mut overlays = self.scheduler.gpu_status_overlays();
            ordinals.iter().filter_map(|&ordinal| overlays.remove(self.gpu_ids.get(ordinal as usize)?)).collect::<Vec<_>>()
        };
        Ok(match reply.needs_free_bytes {
            // Each refusal asks for more than the last. Where the driver doesn't say what other programs hold, nobody knows whether
            // more than a run usually asks can come back.
            Some(needs) => Some(needs.saturating_add(beside).max(last.saturating_add(MORE)))
                .filter(|&needs| needs <= usual || gpus().iter().all(|gpu| gpu.others_told)),
            // It ran on less than a run usually asks, and that was too little: once more, with that. Or idle models were beside it, which may
            // have given less than they could: they leave whole before the next try (cr-745).
            None if last < usual
                && reply.short.map_or_else(
                    || reply.outcome.as_ref().is_some_and(|outcome| outcome.code == "device_out_of_memory"),
                    |short| short.spared_by_gpu_memory(),
                ) =>
            {
                // A permanent worker says what it has right before it answers, and that goes to the scheduler by another way.
                self.scheduler.caught_up();
                let gpus = gpus();
                // Also one that has given all its weights: it holds more than those (cr-777). Not the run's own model under another name.
                let occupied = self.scheduler.gpu_occupancy();
                let others = occupied.iter().any(|on| {
                    let ordinal = ordinals.iter().map(|&ordinal| ordinal as usize).find(|&ordinal| self.gpu_ids.get(ordinal) == Some(&on.gpu));
                    ordinal.is_some_and(|ordinal| {
                        let beside = self.resident_constructions_for_permanent_rank(&on.gpu, on.worker_incarnation, on.worker_pid, ordinal, Some(construction));
                        beside.iter().any(|model| !self.share_a_session(ordinal, model, construction))
                    })
                });
                let has = gpus.iter().filter(|gpu| gpu.telemetry_reported).map(|gpu| gpu.nvml_free_bytes.saturating_add(gpu.varena_reclaimable_bytes)).min();
                (others || has.is_some_and(|has| has < usual)).then_some(usual)
            }
            None => None,
        })
    }

    /// Resolve a stable non-default [`executor_api::ScopeId`] from vault scope, private project,
    /// and actor (`A21`), propagated identically via `JobSpec::scope_id` -> `Core` -> `Invoke`.
    fn job_scope_id(&self, engine: &Engine, record: &Execution) -> executor_api::ScopeId {
        let vault = engine.current_vault_scope().filter(|s| !s.is_empty());
        let project = record.invocation.local_private.as_ref().map(|s| s.project_id.as_str()).filter(|s| !s.is_empty()).map(str::to_owned)
            .or_else(|| engine.private_storage(&record.id).ok().flatten().map(|s| s.project_id).filter(|s| !s.is_empty()))
            .or_else(|| record.invocation.project_scope.clone().filter(|s| !s.is_empty()));
        let actor = record.submission.as_ref().map(|s| s.actor.as_str()).filter(|s| !s.is_empty());
        let key = match (vault.as_deref(), project.as_deref(), actor) {
            (None, None, None) => None,
            (v, p, a) => Some(format!("v={}\0p={}\0a={}", v.unwrap_or(""), p.unwrap_or(""), a.unwrap_or(""))),
        };
        self.host_budget.scope_id_for(key.as_deref())
    }

    /// The GPU of `record`'s project stays free for its next ask, as long as what this gives is held (`path::HOLD`). None: `record` isn't
    /// interactive, and would be shut out itself.
    pub(crate) fn keep_gpu(&self, engine: &Engine, record: &Execution) -> Option<crate::scheduler::shell::Hold> {
        (record.invocation.priority() == Priority::Interactive).then(|| self.scheduler.hold(self.host_budget.alloc_job_id().0, self.job_scope_id(engine, record)))
    }

    /// Build a [`JobSpec`] describing `record`/`plan` for submission into `NodeScheduler`.
    pub(crate) fn build_job_spec(
        &self,
        engine: &Engine,
        record: &Execution,
        held: &HeldGeneration,
        plan: &Plan,
    ) -> JobSpec {
        let native = held.record.native_executor.as_ref();
        let is_wasm = native.is_some_and(crate::native_executor::NativeExecutor::is_wasm);
        let uses_custom_gpu = native
            .is_some_and(crate::native_executor::NativeExecutor::uses_custom_gpu_kernels);
        let multi_ok = !uses_custom_gpu && self.supports_multi_gpu_cached(&held.record);
        let hw = self.devices.len().max(1) as u32;
        let mut allowed_widths: Vec<u32> = if record.invocation.gpus > 0 {
            vec![record.invocation.gpus.min(if multi_ok { hw } else { 1 })]
        } else if !record.invocation.widths.is_empty() {
            record
                .invocation
                .widths
                .iter()
                .copied()
                .filter(|&w| w > 0 && w <= hw && (multi_ok || w == 1))
                .collect()
        } else {
            vec![plan.degree.max(1).min(if multi_ok { hw } else { 1 })]
        };
        if allowed_widths.is_empty() {
            allowed_widths.push(1);
        }
        allowed_widths.sort_unstable();
        allowed_widths.dedup();
        let explicit_width = record.invocation.gpus > 0;
        let is_gang_capable = allowed_widths.iter().any(|&w| w > 1);
        let max_w = u64::from(allowed_widths.iter().copied().max().unwrap_or(1).max(1));
        let limit = self.host_budget.total_budget_bytes();
        let (per_rank_host_ram_bytes, per_rank_host_ram_credit_bytes) = if limit == 0 {
            (0, 0)
        } else {
            let credit = self
                .plan_strassen_host_ram_credit_bytes(plan)
                .min(limit / max_w);
            let committed = self.plan_strassen_host_ram_bytes(plan).min(credit);
            (committed, credit)
        };
        let ep_caps = entrypoint_capabilities_for_plan(
            held,
            Some(&record.invocation.package),
            &record.invocation.entrypoint,
        );
        let concurrency = if uses_custom_gpu
            || is_wasm
            || api::builtins::find(&record.invocation.package)
                .is_some_and(|bp| bp.servable().is_err())
        {
            api::ConcurrencyMode::Exclusive
        } else {
            ep_caps.concurrency
        };
        let estimated_one_gpu_ms = crate::estimate::whole_ms(engine, record, self.memory_limit_bytes())
            .ok()
            .flatten()
            .filter(|ms| ms.is_finite() && *ms > 0.0)
            .map(|ms| ms as u64);
        let function = format!("{}#{}", record.invocation.package, record.invocation.entrypoint);
        let mut effective_size = record
            .size
            .clone()
            .filter(|s| !s.values.is_empty())
            .unwrap_or_else(|| api::machine::JobSize::of(&record.invocation.input));
        if effective_size.refs.is_none() {
            effective_size.refs = record.size.as_ref().and_then(|s| s.refs);
        }
        let workload_tokens = api::estimate::estimate_workload_tokens(&function, &effective_size);
        let yieldable = !uses_custom_gpu && !is_wasm && ep_caps.step_yieldable;
        let total_steps = record
            .invocation
            .input
            .get("steps")
            .and_then(|v| v.as_u64().or_else(|| v.as_f64().filter(|f| f.is_finite() && *f >= 1.0).map(|f| f.round() as u64)))
            .or_else(|| {
                effective_size
                    .values
                    .get("steps")
                    .copied()
                    .filter(|f| f.is_finite() && *f >= 1.0)
                    .map(|f| f.round() as u64)
            })
            .filter(|&s| s > 0);
        let min_activation = min_activation_vram_bytes_for(ep_caps);
        let per_rank_vram_bytes = self.plan_per_rank_vram_bytes(plan, native, min_activation);
        let concurrent_vram_bytes = plan_concurrent_vram_bytes(plan, native, min_activation);
        let bound_slots_vram_bytes = plan_all_slots_vram_bytes(plan, native, min_activation);
        let scope_id = self.job_scope_id(engine, record);
        JobSpec {
            id: self.host_budget.alloc_job_id(),
            scope_id,
            priority: record.invocation.priority(),
            model_key: plan.construction.clone(),
            allowed_widths,
            is_gang_capable,
            per_rank_vram_bytes,
            needs_vram_bytes: record.needs_vram,
            concurrent_vram_bytes,
            bound_slots_vram_bytes,
            per_rank_host_ram_bytes,
            per_rank_host_ram_credit_bytes,
            estimated_one_gpu_ms,
            workload_tokens,
            cold_load_ms: estimate_load_ms(plan_gpu_bytes(plan), SOONEST_COLD_LOAD_BYTES_PER_SEC),
            enqueued_at: Tick(0),
            explicit_width,
            concurrency,
            yieldable,
            total_steps,
            ..JobSpec::default()
        }
    }

    /// When `width` GPUs cannot be served specifically because permanent worker initialization
    /// exited deterministically (e.g. static package/registry startup panic), return
    /// `(human_message, retained_stderr_tail)` so callers fail immediately with
    /// `"worker_init_failed"` instead of misclassifying as lost GPU hardware (`gpu_lost`) and
    /// retrying 3× (`cr-454`).
    pub(crate) fn worker_init_failure(&self, width: usize) -> Option<(String, String)> {
        let occ = self.scheduler.gpu_occupancy();
        let mut healthy = 0usize;
        let mut init_errors: Vec<(String, Option<String>)> = Vec::new();
        let hw_out = self.out_of_service();
        for o in &occ {
            let d = o.ordinal as usize;
            if o.spawn_init_error && !hw_out.contains_key(&d) {
                let reason = o
                    .spawn_fault_reason
                    .clone()
                    .unwrap_or_else(|| "worker initialization failed".to_owned());
                init_errors.push((format!("GPU {}: {reason}", self.index(d)), o.spawn_stderr_tail.clone()));
            } else if !o.out_of_service && !hw_out.contains_key(&d) {
                healthy += 1;
            }
        }
        if init_errors.is_empty() || width <= healthy {
            return None;
        }
        let why = init_errors
            .iter()
            .map(|(m, _)| m.as_str())
            .collect::<Vec<_>>()
            .join("; ");
        let stderr_tail = init_errors
            .into_iter()
            .filter_map(|(_, tail)| tail)
            .filter(|t| !t.trim().is_empty())
            .collect::<Vec<_>>()
            .join("\n---\n");
        Some((format!("Model worker failed to initialize ({why})."), stderr_tail))
    }

    /// Check whether `width` GPUs are servable; retry transient spawn failures once after backoff (`P1-7`).
    fn unservable_after_demand_recovery(&self, width: usize) -> Option<String> {
        let why = self.unservable(None, width)?;
        if self.scheduler.gpu_occupancy().iter().any(|o| o.spawn_retryable) && self.scheduler.try_respawn_failed_workers() {
            return self.unservable(None, width);
        }
        Some(why)
    }

    /// Submit a ready GPU run (`plan.degree > 0`) to `Engine::NodeScheduler`. Returns
    /// `Ok(Some(job_id))` when queued in `NodeScheduler`, or `Ok(None)` if immediately refused
    /// (`gpu_lost` / `insufficient_gpus`).
    pub(crate) fn submit_gpu_run(
        self: &Arc<Self>,
        engine: &Arc<Engine>,
        record: &Execution,
        held: HeldGeneration,
        mut plan: Plan,
        spec: JobSpec,
        calls: Option<Arc<crate::calls::Calls>>,
    ) -> io::Result<Option<Submitted>> {
        plan.bind_native_executor(held.record.native_executor.as_ref())?;
        if record.invocation.parent.is_empty() && record.invocation.gpus > 0 {
            if let Some((why, stderr_tail)) = self.worker_init_failure(record.invocation.gpus as usize) {
                keep_lifecycle_triage(engine, &record.id, 0, "worker_init_failed", &why, &stderr_tail, &why);
                engine.refuse(&record.id, "worker_init_failed", why)?;
                return Ok(None);
            }
            if let Some(why) = self.unservable_after_demand_recovery(record.invocation.gpus as usize) {
                engine.refuse(&record.id, "gpu_lost", why)?;
                return Ok(None);
            }
            if let Some(why) = self.insufficient_gpus(record.invocation.gpus) {
                engine.refuse(&record.id, ::api::estimate::INSUFFICIENT_GPUS, why)?;
                return Ok(None);
            }
        }
        let min_width = spec.allowed_widths.iter().copied().min().unwrap_or(1) as usize;
        if let Some((why, stderr_tail)) = self.worker_init_failure(min_width) {
            keep_lifecycle_triage(engine, &record.id, 0, "worker_init_failed", &why, &stderr_tail, &why);
            engine.refuse(&record.id, "worker_init_failed", why)?;
            return Ok(None);
        }
        if let Some(why) = self.unservable_after_demand_recovery(min_width) {
            engine.refuse(&record.id, "gpu_lost", why)?;
            return Ok(None);
        }
        // Foreground admission yields mismatched background preloads (`#5158`).
        if spec.priority != Priority::Batch {
            self.yield_to(std::slice::from_ref(&plan.construction));
        }
        let scope = engine.current_vault_scope();
        let run_id = record.id.clone();
        let run_key = RunKey::new(scope.clone(), &run_id);
        let root_key = RootKey::new(scope.clone(), record.root_seq());
        // What it holds of files stays its first job's.
        let retry_spec = JobSpec { files_bytes: 0, ..spec.clone() };
        let files = FilesHold::new(self, engine, run_key.clone(), spec.id, spec.files_bytes);
        let own_worker = held.record.native_executor.as_ref().is_some_and(crate::native_executor::NativeExecutor::uses_custom_gpu_kernels);
        let takes = self.takes(record, &held, &plan, own_worker);
        let root = record.invocation.parent.is_empty();
        let pool = Arc::clone(self);
        let engine_cb = Arc::clone(engine);
        let queued = Arc::new(Queued(Arc::clone(engine)));
        let submitted = Submitted { job: spec.id, queued: Arc::downgrade(&queued) };
        let calls_cb = calls.clone();
        let meta = JobMeta {
            root_key: Some(root_key),
            run_key: Some(run_key),
            parent_run_key: (!record.invocation.parent.is_empty()).then(|| engine.run_key(&record.invocation.parent)),
            ancestor_run_keys: ancestor_run_keys(engine, record),
            uses_standalone_worker: own_worker,
        };
        self.scheduler.submit_job(
            spec,
            meta,
            JobAction::OnDispatch(Box::new(move |grant_res| { let _queued = queued; match grant_res {
                Ok(grant) => {
                    let files = files.started();
                    let width = grant.width();
                    let pool_run = Arc::clone(&pool);
                    let calls_run = calls_cb.clone();
                    let runs = calls_cb.as_ref().and_then(|calls| calls.runs());
                    let run_id_claim = run_id.clone();
                    let mut grant_slot = Some(grant);
                    let claimed = crate::sealed_vault::within_optional_scope(scope.clone(), || {
                        let g = grant_slot.take().unwrap();
                        let res = engine_cb.dispatch_managed(&run_id_claim, width, takes, move |engine, id, files_taken| {
                            let (_files, _runs) = (files, runs); // as in `dispatch_cpu`
                            let plan = match plan.degree != width {
                                true => plan.at(width)?,
                                false => plan,
                            };
                            let result = files_taken.and_then(|files| {
                                let _spool = files.spool.clone();
                                let post = pool_run.execute_gpu_grant(&engine, &id, held, plan, retry_spec, g, calls_run.as_ref(), files)?;
                                post.map_or(Ok(()), |post| post.finish(&engine, &id))
                            });
                            let settled = result.as_ref().map_or_else(|error| settle(&pool_run, &engine, &id, error), |()| Ok(()));
                            if let Some(calls) = &calls_run {
                                calls.ended(&id);
                            }
                            pool_run.keep_all(&engine);
                            settled.and(result)
                        });
                        res
                    });
                    // Without a claim (the run was canceled, or it couldn't be written) its GPUs go free: the grant was dropped, or ends here.
                    if let Some(g) = grant_slot {
                        g.finish(false, "claim declined");
                    }
                    if let Err(error) = claimed {
                        // One the journal couldn't take now is sent again once it can (`Submitted::left`). One it won't take fails the run.
                        if !crate::journal::unwritten(&error) && crate::sealed_vault::downcast_locked(&error).is_none() {
                            let _ = crate::sealed_vault::within_optional_scope(scope, || {
                                let failed = engine_cb.refuse(&run_id, "scheduler_failed", format!("Couldn't record that this run started: {error}"));
                                if let Some(calls) = &calls_cb { calls.ended(&run_id); }
                                failed
                            });
                        }
                    }
                }
                // Its machine stops: it stays in line, and the next start prepares it again.
                Err(_) if root && pool.stopping() => {}
                Err(reason) => {
                    let _ = crate::sealed_vault::within_optional_scope(scope, || {
                        if engine_cb
                            .get(&run_id)
                            .is_ok_and(|rec| !rec.state.terminal() && rec.cancel_actor.is_none())
                        {
                            let code = if reason.contains("worker initialization failed") {
                                let stderr_tail = pool
                                    .worker_init_failure(1)
                                    .map(|(_, t)| t)
                                    .unwrap_or_default();
                                keep_lifecycle_triage(
                                    &engine_cb,
                                    &run_id,
                                    0,
                                    "worker_init_failed",
                                    &reason,
                                    &stderr_tail,
                                    &reason,
                                );
                                "worker_init_failed"
                            } else if reason.contains("no live GPU") {
                                "gpu_lost"
                            } else if reason == api::output_capacity::NO_ROOM {
                                "machine_memory_small"
                            } else if reason.contains("insufficient host RAM") {
                                "host_out_of_memory"
                            } else if reason.contains("insufficient GPU memory") {
                                "device_out_of_memory"
                            } else {
                                "scheduler_failed"
                            };
                            let _ = engine_cb.refuse(&run_id, code, reason);
                        }
                        if let Some(calls) = &calls_cb {
                            calls.ended(&run_id);
                        }
                    });
                }
            } })),
        );
        Ok(Some(submitted))
    }

    /// Access Engine's in-process compiled `.wasm` package cache.
    pub(crate) fn wasm_packages(&self) -> &Arc<crate::wasm_exec::CompiledPackageCache> {
        &self.wasm_packages
    }

    /// Dispatch a deviceless CPU run (`plan.degree == 0`).
    ///
    /// Weightless `.wasm` packages (`is_wasm() && !uses_custom_gpu_kernels() && plan.slots.is_empty()`)
    /// execute directly in-process inside Engine with zero GPU lease and zero worker spawn (`cl-1497`).
    pub(crate) fn dispatch_cpu(
        self: &Arc<Self>,
        engine: &Arc<Engine>,
        record: &Execution,
        held: HeldGeneration,
        mut plan: Plan,
        calls: Option<Arc<crate::calls::Calls>>,
        files: FilesHold,
    ) -> io::Result<bool> {
        // A run that goes on past the machine's stop holds what writes its outcome (`Engine::ended`), and any its files' memory
        // until its folder is gone.
        let runs = calls.as_ref().and_then(|calls| calls.runs());
        if plan.slots.is_empty() {
            if let Some((wasm_path, wasm_sha256)) = held
                .record
                .native_executor
                .as_ref()
                .filter(|n| n.is_wasm() && !n.uses_custom_gpu_kernels())
                .and_then(|n| n.wasm_module())
            {
                let wasm_path = wasm_path.to_path_buf();
                let wasm_sha256 = wasm_sha256.to_owned();
                let pool = Arc::clone(self);
                let (packages, module, sha256) = (Arc::clone(self.wasm_packages()), wasm_path.clone(), wasm_sha256.clone());
                let takes = move |engine: &Arc<Engine>, id: &str| {
                    // A project's own module is in its folder: kept compiled from here on. One that can't be is said as it runs.
                    let _ = packages.get_or_compile(&module, &sha256, Default::default());
                    engine.staging(id).map(crate::execution::Spool)
                };
                return engine.dispatch_managed(&record.id, 0, takes, move |engine, id, spool| {
                    let (_files, _runs) = (files, runs);
                    let result = spool.and_then(|spool| {
                        crate::wasm_exec::execute_in_process(&pool, &engine, &id, held, &wasm_path, &wasm_sha256, calls.as_ref(), spool)
                    });
                    if let Err(error) = &result {
                        settle(&pool, &engine, &id, error)?;
                    }
                    if let Some(calls) = &calls {
                        calls.ended(&id);
                    }
                    result
                });
            }
        }
        plan.bind_native_executor(held.record.native_executor.as_ref())?;
        let pool = Arc::clone(self);
        engine.dispatch_managed(&record.id, 0, self.takes(record, &held, &plan, true), move |engine, id, files_taken| {
            let (_files, _runs) = (files, runs);
            let result = files_taken.and_then(|files| {
                let _spool = files.spool.clone();
                let result = pool.execute_standalone_worker(&engine, &id, held, plan, None, calls.as_ref(), files);
                engine.drop_scratch(&id);
                result?.map_or(Ok(()), |post| post.finish(&engine, &id))
            });
            let settled = result.as_ref().map_or_else(|error| settle(&pool, &engine, &id, error), |()| Ok(()));
            if let Some(calls) = &calls {
                calls.ended(&id);
            }
            settled.and(result)
        })
    }

    /// Takes a run's files, for a worker of its own (`memo`) or a permanent one.
    fn takes(
        self: &Arc<Self>, record: &Execution, held: &HeldGeneration, plan: &Plan, memo: bool,
    ) -> impl FnOnce(&Arc<Engine>, &str) -> io::Result<RunFiles> + Send + 'static {
        let inline = !record.invocation.parent.is_empty() && held.record.app(&record.invocation.module).is_some_and(|(_, _, document)| {
            let entry = api::interface::entrypoint(document, &plan.entrypoint).cloned().unwrap_or_default();
            api::interface::weights_outputs(&entry).all(|(_, max_bytes)| max_bytes.is_none()) && !entrypoint_declares_binary_output(&entry)
        });
        let pool = Arc::downgrade(self);
        let actor = record.submission.as_ref().map(|sent| sent.actor.clone()).unwrap_or_default();
        move |engine, id| {
            // However long it waited for its place: a host may begin to swap at any time.
            if engine.files_may_leave() {
                return Err(io::Error::other(api::output_capacity::SWAPS));
            }
            let take = || {
                let inputs = engine.get(id)?.invocation.inputs;
                let inline = inline && inputs.is_empty() && engine.is_ephemeral_child(id);
                let spool = Arc::new(crate::execution::Spool(if inline { PathBuf::new() } else { engine.staging(id)? }));
                let store = engine.store_for(id)?;
                let private = engine.private_storage(id)?;
                Ok::<_, io::Error>(RunFiles {
                    scratch: (!inline).then(|| engine.scratch(id)).transpose()?,
                    memo: match (private.as_ref().filter(|_| memo), pool.upgrade()) {
                        (Some(scope), Some(pool)) => Some(pool.memo_for_private(scope)?),
                        _ => None,
                    },
                    installed: crate::private_io::within(private.clone(), || engine.installations(&actor))?,
                    store: private.map(|_| store.root().to_path_buf()),
                    inputs: stage_inputs(engine, id, &spool.0, &inputs)?,
                    free: crate::reclaim::measure(if inline { engine.run_data_root() } else { &spool.0 }).map_or(0, |disk| disk.free()),
                    spool,
                })
            };
            take().map_err(|error| io::Error::other(Refused { code: "run_files_unavailable".into(), detail: format!("Couldn't get this run's files ready: {error}") }))
        }
    }

    /// Execute an admitted GPU run under its `NodeScheduler` [`GangGrant`], routing permanent
    /// Option B Strassen jobs through the permanent 1-GPU worker pool and isolated `.wasm` GPU
    /// workers through exclusive-lease 1-GPU execution.
    fn execute_gpu_grant(
        self: &Arc<Self>,
        engine: &Arc<Engine>,
        id: &str,
        held: HeldGeneration,
        plan: Plan,
        spec: JobSpec,
        grant: GangGrant,
        calls: Option<&Arc<crate::calls::Calls>>,
        files: RunFiles,
    ) -> io::Result<Option<Postprocess>> {
        let native = held.record.native_executor.as_ref();
        let uses_custom_gpu =
            native.is_some_and(crate::native_executor::NativeExecutor::uses_custom_gpu_kernels);
        let run_key = engine.run_key(id);
        let loads = !plan.slots.is_empty();
        let result = if !uses_custom_gpu && grant.has_permanent_workers() {
            self.execute_permanent_gang(engine, id, held, plan, spec, grant, calls, &files)
        } else {
            self.execute_standalone_worker(engine, id, held, plan, Some(grant), calls, files)
        };
        let stepped = self.unstepped(&run_key);
        engine.drop_scratch(id);
        if let Some(short) = result.as_ref().err().and_then(|err| err.get_ref()?.downcast_ref::<ShortOfVram>()) {
            let _ = engine.append_log(id, "info", &format!("back in line until a GPU has more memory free: {short}"));
            engine.wait_for_vram(id, short.needs)?;
            return Ok(None);
        }
        // Its machine's stop ended it before it computed anything: the next start runs it.
        if result.is_err() && self.stopping() && !stepped && began_nothing(engine, id, loads)? && engine.prepare_again(id)? {
            return Ok(None);
        }
        if let Err(ref err) = result {
            let msg = err.to_string();
            if crate::machine::local_sidecars::is_sidecar_error(&msg) {
                self.maybe_heal_sidecars_after_error(&msg);
            }
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_permanent_gang(
        self: &Arc<Self>, engine: &Arc<Engine>, id: &str, held: HeldGeneration, plan: Plan,
        spec: JobSpec, mut grant: GangGrant, calls: Option<&Arc<crate::calls::Calls>>, files: &RunFiles,
    ) -> io::Result<Option<Postprocess>> {
        let active_job_id = Arc::new(std::sync::atomic::AtomicU64::new(grant.job_id.0));
        let mut pre_invoke_retries = 0u8;
        let mut registered_birth: Option<Birth> = None;
        // Of all its parts, if it's paused in between.
        let mut times = crate::stage_times::StageTimes::default();
        loop {
            match self.execute_permanent_gang_once(
                engine, id, &held, &plan, grant, calls, files, &active_job_id,
                pre_invoke_retries, &mut registered_birth, &mut times,
            ) {
                Ok(PermanentGangStep::Done(out)) => return Ok(out),
                Ok(PermanentGangStep::Paused(resume_rx)) => {
                    let mut resumed = resume_rx.recv();
                    if matches!(resumed, Ok(Resume::Waits)) {
                        let _ = engine.observe_pause(id, true);
                        resumed = resume_rx.recv();
                        let _ = engine.observe_pause(id, false);
                    }
                    match resumed {
                        Ok(Resume::Goes(Ok(next_grant))) => {
                            grant = next_grant;
                            continue;
                        }
                        Ok(Resume::Goes(Err(reason))) => {
                            if engine.get(id).is_ok_and(|r| r.cancel_actor.is_some()) {
                                engine.finish(id, Outcome::Canceled)?;
                                return Ok(None);
                            }
                            return Err(io::Error::other(format!("paused run could not resume: {reason}")));
                        }
                        Ok(Resume::Waits) | Err(_) => {
                            return Err(io::Error::other("scheduler stopped while paused run waited to resume"));
                        }
                    }
                }
                Err(err) => {
                    let dropped = err.get_ref().and_then(|i| i.downcast_ref::<RetryPreInvoke>()).map(|r| r.width);
                    let Some(width) = dropped.filter(|_| registered_birth.is_some() && pre_invoke_retries == 0) else { return Err(err) };
                    pre_invoke_retries += 1;
                    let mut retry_spec = JobSpec { allowed_widths: vec![width], ..spec.clone() };
                    if engine.get(id).is_ok_and(|r| r.cancel_actor.is_some() || r.pending_completion.is_some()) { return Err(err); }
                    tracing::warn!(run_id = id, "reused permanent worker dropped before invoke; resubmitting once onto fresh incarnation ({err})");
                    if !engine.redeliver(id)? { return Ok(None); }
                    registered_birth = None;
                    (retry_spec.id, retry_spec.enqueued_at) = (self.host_budget.alloc_job_id(), crate::scheduler::Tick(0));
                    active_job_id.store(retry_spec.id.0, Ordering::Release);
                    let (record, scope) = (engine.get(id)?, engine.current_vault_scope());
                    let meta = JobMeta {
                        root_key: Some(RootKey::new(scope.clone(), record.root_seq())),
                        run_key: Some(RunKey::new(scope, id)),
                        parent_run_key: (!record.invocation.parent.is_empty()).then(|| engine.run_key(&record.invocation.parent)),
                        ancestor_run_keys: ancestor_run_keys(engine, &record),
                        uses_standalone_worker: false,
                    };
                    let (tx, rx) = std::sync::mpsc::channel();
                    self.scheduler.submit_job(retry_spec, meta, JobAction::OnDispatch(Box::new(move |r| { let _ = tx.send(r); })));
                    if engine.get(id).is_ok_and(|r| r.cancel_actor.is_some()) {
                        self.scheduler.cancel_job(JobId(active_job_id.load(Ordering::Acquire)), "canceled");
                    }
                    match rx.recv() {
                        Ok(Ok(fresh)) => grant = fresh,
                        Ok(Err(reason)) => return Err(io::Error::other(format!("{err}; requeued retry failed: {reason}"))),
                        Err(_) => return Err(io::Error::other(format!("{err}; scheduler stopped while waiting for retry grant"))),
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_permanent_gang_once(
        self: &Arc<Self>, engine: &Arc<Engine>, id: &str, held: &HeldGeneration, base_plan: &Plan,
        grant: GangGrant, calls: Option<&Arc<crate::calls::Calls>>, files: &RunFiles,
        active_job_id: &Arc<std::sync::atomic::AtomicU64>, attempt: u8, registered_birth: &mut Option<Birth>,
        times: &mut crate::stage_times::StageTimes,
    ) -> io::Result<PermanentGangStep> {
        let has_gpu = crate::private_journal::HasGpu::now();
        let job_id = grant.job_id;
        active_job_id.store(job_id.0, Ordering::Release);
        let width = grant.width();
        let is_resumed = grant.is_resumed() || registered_birth.is_some();
        let resized_plan = if width != base_plan.degree {
            base_plan.clone().at(width)?
        } else {
            base_plan.clone()
        };
        let plan = &resized_plan;
        let start_ord = grant.primary_ordinal() as usize;
        let ordinals = grant.ordered_physical_ranks.clone();
        let primary_pid = grant.primary_pid().unwrap_or_else(std::process::id);
        let primary_root = grant
            .primary_root_path()
            .cloned()
            .unwrap_or_else(|| self.root.clone());
        let hello = grant.primary_hello().cloned().unwrap_or_default();
        let birth = Birth::of(primary_pid).or_else(|_| Birth::own())?;
        if registered_birth.is_none() {
            let sched = Arc::clone(&self.scheduler);
            let calls_weak = calls.map(Arc::downgrade);
            let req_id_cancel = id.to_owned();
            let cancel_job_id = Arc::clone(active_job_id);
            let halt = Arc::new(move || {
                sched.cancel_job(JobId(cancel_job_id.load(Ordering::Acquire)), "canceled");
                if let Some(calls) = calls_weak.as_ref().and_then(Weak::upgrade) {
                    calls.stop_children(&req_id_cancel);
                }
                Ok(())
            });
            engine.register_managed(id, birth.clone(), halt)?;
            let facts = crate::journal::ExecutorFacts::observed(
                primary_pid,
                hello.runtime_version.clone(),
                hello.tensorfs_version.clone(),
            )
            .with_memory_limit(self.memory_limit_bytes());
            if !engine.authorize_managed(id, Some(facts))? {
                grant.finish(false, "canceled before running");
                drop(has_gpu);
                engine.returned_managed(id, &birth)?;
                engine.finish(id, Outcome::Canceled)?;
                return Ok(PermanentGangStep::Done(None));
            }
            *registered_birth = Some(birth.clone());
        } else if engine.get(id)?.cancel_actor.is_some() {
            grant.finish(false, "canceled while resuming");
            drop(has_gpu);
            engine.finish(id, Outcome::Canceled)?;
            return Ok(PermanentGangStep::Done(None));
        }
        self.record_gpu_grant(engine, id, &grant);

        // On one GPU its worker has idle models give the run what it lacks and no more (`varena`'s `reclaim`, cr-745). They leave whole
        // only once that wasn't enough for it, on several GPUs, whose workers don't agree on what gives, or if the computer has no RAM
        // left for the run's weights: what idle models keep there would slow down each of its steps.
        let incoming = plan_gpu_bytes_for_executor(plan, held.record.native_executor.as_ref());
        let target = if engine.get(id)?.needs_vram.is_some() {
            EvictTarget::All
        } else if width > 1 || varena::live_host_shortage(incoming) > 0 {
            EvictTarget::FitIncoming(plan_incoming_vram_bytes(held, plan))
        } else {
            EvictTarget::Shortfall(0)
        };
        let released_permanent = self.evict_idle_for_grant(&grant, Some(&plan.construction), target);
        if released_permanent > 0 {
            let _ = engine.append_log(id, "info", &format!(
                "preempted idle GPU preload before execution (released_permanent={released_permanent})"
            ));
        }

        let gpus: Vec<&Device> = ordinals
            .iter()
            .filter_map(|&ord| self.devices.get(ord as usize))
            .collect();
        let lane_str: String = gpus
            .iter()
            .map(|d| d.entry.as_str())
            .collect::<Vec<_>>()
            .join(",");
        let record = engine.get(id)?;
        let actor = record
            .submission
            .as_ref()
            .map(|s| s.actor.clone())
            .unwrap_or_default();
        let interface_path = held.interface_file()?;
        let wasm = held
            .record
            .native_executor
            .as_ref()
            .and_then(|n| n.wasm_module());
        // Pass only the node-wide configured `--gpu-memory-limit` on `start_template` /
        // `invoke_template`: `run_single_rank` merges each rank's own per-GPU external lease cap
        // (`DispatchedRank::external_vram_cap_bytes`), so a heterogeneous multi-GPU lease (e.g.
        // after `ExpandAvailable`) never smears the tightest GPU's cap onto wider sibling GPUs.
        let node_gpu_limit = self.config.gpu_memory_limit.filter(|&l| l > 0);
        let start_template = Start {
            devices: "0".into(),
            application: held.record.application.clone(),
            package_interface: interface_path.clone(),
            call_interfaces: crate::calls::call_interfaces_for(held, Some(plan.entrypoint.as_str()), &files.installed),
            constructions: constructions(plan),
            memo: self.memo.as_ref().map(|_| executor_api::MemoSettings {
                process_bytes: -1,
                entry_bytes: crate::memo::ENTRY_BYTES,
            }),
            gpu_memory_limit: node_gpu_limit,
            external_vram_cap_bytes: None,
            shared: self.config.host.mode == HostMode::Shared,
            display_limit: self.display_limit(&lane_str),
            wasm_module: wasm.map(|(p, _)| p.to_path_buf()),
            wasm_sha256: wasm.map(|(_, s)| s.to_owned()),
        };

        let store_root = self.store.root().to_string_lossy().into_owned();
        let load_sel: Vec<_> = plan
            .selections()
            .into_iter()
            .map(|s| (s.manifest, s.components))
            .collect();
        let load_lease_digests: BTreeSet<String> =
            crate::storage::lease_digests_for(&self.store, &load_sel)
                .into_iter()
                .collect();
        let load_models: Vec<Binding> = if plan.slots.is_empty() {
            vec![Binding {
                application: held.record.application.clone(),
                package_interface: interface_path.to_string_lossy().into_owned(),
                ..Binding::default()
            }]
        } else {
            plan.slots
                .iter()
                .map(|slot| {
                    let mut b = slot.binding.clone();
                    b.package_interface = interface_path.to_string_lossy().into_owned();
                    b.store = store_root.clone();
                    b.view = view(&b);
                    b
                })
                .collect()
        };
        let load_template = Load {
            tensorfs: calls.and_then(|c| c.tensorfs(id)),
            actor: actor.clone(),
            construction: plan.construction.clone(),
            devices: "0".into(),
            models: load_models,
            attention_pin: record.invocation.attention_kernel.clone(),
            store_leases: Vec::new(),
        };

        let project_scope = engine
            .private_storage(id)?
            .map(|s| s.project_id)
            .or_else(|| engine.current_vault_scope().filter(|s| !s.is_empty()))
            .or_else(|| record.invocation.project_scope.clone().filter(|s| !s.is_empty()));
        let prepare = prepare_request(&record, plan, project_scope.clone());
        let document = held
            .record
            .app(&record.invocation.module)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "installed output App is absent"))?
            .2;
        let entry = api::interface::entrypoint(document, &plan.entrypoint)
            .cloned()
            .unwrap_or_default();
        let weights: BTreeMap<String, u64> = api::interface::weights_outputs(&entry)
            .filter_map(|(output, max_bytes)| Some((output.to_owned(), max_bytes?)))
            .collect();
        let spool = files.spool.0.clone();
        let operation = crate::call_memo::operation(
            &held.record,
            &record.invocation.module,
            api::interface::invocable(&entry),
        )
        .map(|(op, _)| op)
        .unwrap_or_default();
        let source_sel: Vec<_> = plan
            .sources
            .iter()
            .map(|s| (s.manifest.clone(), s.components.clone()))
            .collect();
        let invoke_extra_digests: BTreeSet<String> =
            crate::storage::lease_digests_for(&self.store, &source_sel)
                .into_iter()
                .filter(|d| !load_lease_digests.contains(d))
                .collect();

        let invoke_template = Invoke {
            tensorfs: calls.and_then(|c| c.tensorfs(id)),
            destination: String::new(),
            actor,
            operation,
            family: record.family().unwrap_or_default().into(),
            max_output_bytes: api::output_capacity::for_callable(
                document,
                &plan.entrypoint,
                files.free,
            )?,
            request_id: String::new(),
            construction: plan.construction.clone(),
            entrypoint: plan.entrypoint.clone(),
            spool: spool.clone(),
            deadline_s: None,
            attention_kernel: record.invocation.attention_kernel.clone(),
            attention_capture: record.invocation.attention_capture.clone(),
            bits: plan.bits(),
            inputs: files.inputs.inputs.clone(),
            trees: files.inputs.trees.clone(),
            sources: plan
                .sources
                .iter()
                .map(|s| (s.parameter.clone(), s.manifest.clone()))
                .collect(),
            strengths: plan.strengths(),
            unbound: plan.unbound.clone(),
            weights,
            display_limit: self.display_limit(&lane_str),
            scratch: files.scratch.clone(),
            store: files.store.clone(),
            target_devices: vec![0],
            project_scope,
            attempt_id: Some(executor_api::AttemptId(u64::from(record.attempt.max(1)))),
            scope_id: Some(self.job_scope_id(engine, &record)),
            worker_incarnation: hello.worker_incarnation,
            gpus: ordinals.clone(),
            group_generation: 0,
            vram_budget: node_gpu_limit,
            host_ram_credit_bytes: Some(grant.host_ram_credit_bytes),
            nccl_bootstrap: None,
            store_leases: Vec::new(),
            resume_checkpoint: false,
        };

        let samples = self.config.gpu_samples.as_deref().and_then(crate::slowed::samples);
        let replayed = samples.is_some();
        let vault_scope = engine.current_vault_scope();
        let private = crate::private_io::current();
        let hot: platform::gpu::Slowed = {
            let (engine, id, vs, pr) = (engine.clone(), id.to_owned(), vault_scope.clone(), private.clone());
            Box::new(move |used: &platform::gpu::Used| {
                crate::sealed_vault::within_optional_scope(vs.clone(), || {
                    crate::private_io::within(pr.clone(), || {
                        crate::slowed::ran(&engine, &id, std::slice::from_ref(used), replayed, false);
                    });
                });
            })
        };
        let driver = match samples {
            Some(samples) => platform::gpu::Peak::replay(samples, Some(hot)),
            None if self.has_arbiter() => None,
            None => platform::gpu::Peak::watch(
                gpus.iter().map(|d| d.entry.clone()).collect(),
                Some(hot),
            ),
        };
        let run_key = engine.run_key(id);
        let _call = self.running.start(run_key.clone(), (!gpus.is_empty()).then_some(primary_pid));
        if !plan.slots.is_empty() {
            say(engine, id, &loading_models_stage(&plan.slots, start_ord, width));
        }
        self.invoked(run_key.clone());
        let manifests: Vec<String> = plan.selections().into_iter().map(|s| s.manifest).collect();
        if !plan.slots.is_empty() {
            self.record_active_gpu_level(
                start_ord,
                width as usize,
                &plan.construction,
                (plan.generation.clone(), held.record.application.clone()),
                birth.clone(),
                manifests.clone(),
            );
            let plan_vram = plan_gpu_bytes(&plan);
            for &ord in &ordinals {
                self.note_resident_vram(ord as usize, Some(primary_pid), &plan.construction, plan_vram);
            }
        }

        // Build progress, request, and `cl-1435` liveness callbacks for permanent workers.
        let caller = calls.map(|c| Arc::new(c.caller(&record, held, document, &spool, &files.installed)));
        let mut beginning = crate::calls::Seen::beginning(engine, id);
        beginning.times = std::mem::take(times);
        let seen = Arc::new(Mutex::new(beginning));
        let on_progress: crate::scheduler::shell::ProgressFn = {
            let engine = Arc::clone(engine);
            let pool = Arc::clone(self);
            let id = id.to_owned();
            let vs = vault_scope.clone();
            let pr = private.clone();
            let host = self.host.clone();
            let caller = caller.clone();
            let seen = Arc::clone(&seen);
            Arc::new(move |_rank, frame| {
                crate::sealed_vault::within_optional_scope(vs.clone(), || {
                    crate::private_io::within(pr.clone(), || {
                        // A hundred a second, and none says anything of the host's memory.
                        if let (device_executor::Kind::Text, Some(text)) = (frame.kind, &frame.text) {
                            engine.observe_text(&id, text);
                            return;
                        }
                        if let Some(h) = &host {
                            h.nudge();
                        }
                        if let (device_executor::Kind::Preview, Some(preview)) =
                            (frame.kind, &frame.preview)
                        {
                            let _ = engine.observe_preview(&id, preview);
                            return;
                        }
                        let mut s = seen.lock().unwrap_or_else(|e| e.into_inner());
                        crate::calls::observe(&engine, &pool, &id, &mut s, frame, caller.as_deref());
                    });
                });
            })
        };
        let on_request: crate::scheduler::shell::RequestFn = {
            let engine = Arc::clone(engine);
            let id = id.to_owned();
            let vs = vault_scope.clone();
            let pr = private.clone();
            let generation = held.record.clone();
            let spool = spool.clone();
            let calls = calls.cloned();
            let caller = caller.clone();
            Arc::new(move |_rank, frame, descriptor, push| {
                drop(descriptor);
                crate::sealed_vault::within_optional_scope(vs.clone(), || {
                    crate::private_io::within(pr.clone(), || {
                        if let Some(Request::Publish(publish)) = &frame.request {
                            return Ok(device_executor::SeamReply::Immediate(
                                crate::products::publish(
                                    &engine,
                                    &generation,
                                    &id,
                                    &spool,
                                    frame.seq,
                                    publish,
                                ),
                                device_executor::SeamAttachments::none(),
                            ));
                        }
                        if let Some(Request::CheckpointItem(item)) = &frame.request {
                            let publish = |tree: &str| match &calls {
                                Some(calls) => calls.publish(&id, tree, &item.output),
                                None => Ok(None),
                            };
                            return Ok(device_executor::SeamReply::Immediate(
                                crate::products::checkpoint(
                                    &engine,
                                    &generation,
                                    &id,
                                    frame.seq,
                                    item,
                                    &publish,
                                ),
                                device_executor::SeamAttachments::none(),
                            ));
                        }
                        if let Some(Request::ModelNeed(need)) = &frame.request {
                            let ans = match &calls {
                                Some(calls) => calls.model_need_for(&id, frame.seq, need),
                                None => Answer::unavailable(frame.seq),
                            };
                            return Ok(device_executor::SeamReply::Immediate(
                                ans,
                                device_executor::SeamAttachments::none(),
                            ));
                        }
                        match caller.as_deref() {
                            Some(c) => c.seam_async(frame, push),
                            None => Ok(device_executor::SeamReply::Immediate(
                                Answer::unavailable(frame.seq),
                                device_executor::SeamAttachments::none(),
                            )),
                        }
                    })
                })
            })
        };
        let on_liveness: crate::scheduler::shell::LivenessFn = {
            let (engine, id, vs, pr) = (Arc::clone(engine), id.to_owned(), vault_scope.clone(), private.clone());
            let reported = std::sync::atomic::AtomicBool::new(false);
            Arc::new(move |report| {
                crate::sealed_vault::within_optional_scope(vs.clone(), || crate::private_io::within(pr.clone(), || {
                    engine.set_liveness(&id, Some(report.clone()));
                    if report.busy_without_progress && !reported.swap(true, Ordering::AcqRel) {
                        let detail = format!("busy_without_progress: {} (will auto-kill after {}s with no progress)", report.summary(), platform::liveness::DEFAULT_BUSY_WITHOUT_PROGRESS_KILL_AFTER.as_secs());
                        if let Err(e) = engine.append_log(&id, "warn", &detail) { tracing::warn!("run {id}: liveness log: {e}"); }
                    } else if !report.busy_without_progress { reported.store(false, Ordering::Release); }
                }));
            })
        };

        let rank_identities = grant.rank_identities();
        let weightless_load = load_lease_digests.is_empty();
        let primary_stderr_from = (!primary_root.as_os_str().is_empty())
            .then(|| fs::metadata(primary_root.join("stderr.log")).map_or(0, |m| m.len()))
            .unwrap_or(0);
        let payload = GangInvokePayload {
            construction: plan.construction.clone(),
            start_template,
            load_template: Some(load_template),
            load_lease_digests,
            invoke_extra_digests,
            prepare,
            invoke_template,
            slab_lease: None,
            load_only: false,
            tenants: self.tenants.clone(),
            on_progress: Some(on_progress),
            on_request: Some(on_request),
            on_liveness: Some(on_liveness),
            liveness_override: None,
        };
        // Drop `_permanent_gpu_guard` and sync resident accounting inside `before_release`
        // STRICTLY BEFORE `JobPaused` or `JobFinished` notifies the reactor, so an immediately
        // dispatched `Interactive` job never sees `is_permanent_gpu_active(gpu) == true` and skips eviction!
        let mut permanent_gpu_guard = Some(self.mark_permanent_gpus_active(&grant.gang_gpus));
        let exec_outcome = grant.execute_gang_with_release_hook(payload, |failed_or_canceled, ok| {
            drop(permanent_gpu_guard.take());
            self.sync_permanent_rank_models(
                &rank_identities,
                &ordinals,
                &plan.construction,
                &manifests,
                if failed_or_canceled { 0 } else { plan_gpu_bytes(plan) },
                weightless_load && ok,
            );
            if failed_or_canceled {
                for &ord in &ordinals {
                    self.remove_resident_vram_on(ord as usize, None, &plan.construction);
                }
            }
        });
        drop(permanent_gpu_guard.take());
        drop(has_gpu);
        engine.set_liveness(id, None);
        let reply = match exec_outcome {
            Ok(GangExecOutcome::Paused { next_step, total_steps, resume_rx }) => {
                drop(driver);
                let mut seen = seen.lock().unwrap_or_else(|e| e.into_inner());
                seen.times.pause(crate::machine::lifecycle::now_ms() as u64);
                *times = std::mem::take(&mut seen.times);
                let (level, why) = match self.host.as_ref().is_some_and(|host| host.has_stopped()) {
                    true => ("warning", "other programs need this computer's RAM, and it goes on from there once some is free"),
                    false => ("info", self.scheduler.waits_for_lease().unwrap_or("waiting for scheduler resume")),
                };
                let _ = engine.append_log(id, level, &format!("paused at step {next_step}/{total_steps}; {why}"));
                return Ok(PermanentGangStep::Paused(resume_rx));
            }
            Ok(GangExecOutcome::Settled(frame, stderr_end)) => Ok((frame, stderr_end)),
            Err(err) => Err(err),
        };
        let reply_settled_failed_or_canceled = reply.as_ref().is_ok_and(|(f, _)| {
            !f.poisoned.is_empty()
                || f.outcome.as_ref().is_some_and(|o| matches!(o.terminal.as_str(), "failed" | "canceled"))
        });
        // P1-1: NEVER call `returned_managed` before checking `reply` (avoids `result_custody_failed`).
        let (mut reply, primary_stderr_end) = match reply {
            Ok(pair) => pair,
            Err(err) => {
                let mapped_werr = if let Some(werr) = err.get_ref().and_then(|i| i.downcast_ref::<crate::scheduler::shell::WorkerCallError>()) {
                    let (mapped, code, stderr_tail) = map_permanent_worker_error(werr);
                    if attempt == 0 && !is_resumed && werr.is_retryable_pre_invoke_drop() {
                        return Err(io::Error::other(RetryPreInvoke { detail: mapped.to_string(), width }));
                    }
                    let fault = mapped.to_string();
                    keep_lifecycle_triage(engine, id, werr.pid.unwrap_or(primary_pid), code, &fault, &stderr_tail, &fault);
                    Some((mapped, fault))
                } else {
                    None
                };
                let (mapped, fault) = mapped_werr.unwrap_or_else(|| { let fault = err.to_string(); (err, fault) });
                if rank_identities.first().is_some_and(|(gpu, inc, _)| self.scheduler.is_worker_alive(gpu, *inc)) {
                    let outcome = if engine.get(id).is_ok_and(|r| r.cancel_actor.is_some()) { Outcome::Canceled }
                        else if let Some(failure) = stalled_failure(&mapped) { Outcome::Failed(failure) }
                        else if let Some(r) = refused(&mapped) { Outcome::Failed(Failure::executor("failed", "runtime", &r.code, &r.detail)) }
                        else { Outcome::Failed(Failure::abandoned(&fault)) };
                    engine.finish(id, outcome)?;
                    return Ok(PermanentGangStep::Done(None));
                }
                return Err(mapped);
            }
        };
        // Of several GPUs, the number that a person knows it by.
        if let (Some(short), Some(outcome)) = (&mut reply.short, &mut reply.outcome) {
            short.gpu = short.gpu.map(|ordinal| self.index(ordinal as usize));
            outcome.message = short.in_words();
        }
        let stderr_tail = || {
            if primary_root.as_os_str().is_empty() {
                return String::new();
            }
            crate::process::tail_range(
                &primary_root.join("stderr.log"),
                primary_stderr_from,
                primary_stderr_end,
                crate::triage::MAX_STDERR,
            )
        };
        if reply.reply == "prepare_request" && !reply.ok {
            if reply.terminal == "canceled" && engine.get(id)?.cancel_actor.is_some() {
                engine.finish(id, Outcome::Canceled)?;
                return Ok(PermanentGangStep::Done(None));
            }
            let terminal = if reply.terminal.is_empty() {
                "refused"
            } else {
                &reply.terminal
            };
            keep_outcome_triage(
                engine, id, primary_pid,
                &device_executor::Outcome {
                    terminal: terminal.into(), origin: reply.origin.clone(),
                    code: reply.code.clone(), message: reply.detail.clone(), traceback: reply.traceback.clone(),
                    paused_checkpoint: None,
                },
                &stderr_tail(), "",
            );
            engine.finish(
                id,
                Outcome::Failed(Failure::executor(
                    terminal,
                    &reply.origin,
                    &reply.code,
                    &reply.detail,
                )),
            )?;
            if crate::machine::local_sidecars::is_sidecar_error(&reply.detail) {
                self.maybe_heal_sidecars_after_error(&reply.detail);
            }
            return Ok(PermanentGangStep::Done(None));
        }

        if let Some(snapshot) = reply.resident_models.as_deref() {
            let gpu_id = self
                .gpu_ids
                .get(start_ord)
                .cloned()
                .unwrap_or_else(|| PhysicalGpuId::new(start_ord.to_string()));
            let fallback_app = (plan.generation.clone(), held.record.application.clone());
            let mut loaded = BTreeMap::from([(plan.construction.clone(), Level::Gpu)]);
            let mut apps = BTreeMap::new();
            apps.insert(plan.construction.clone(), fallback_app.clone());
            let mut m = BTreeMap::new();
            m.insert(plan.construction.clone(), manifests);
            self.reconcile_resident_models(
                start_ord,
                &gpu_id,
                hello.worker_incarnation,
                &birth,
                &fallback_app,
                &mut loaded,
                &apps,
                &m,
                snapshot,
            );
            if ordinals.len() > 1 && !snapshot.iter().any(|r| {
                r.construction == plan.construction
                    && matches!(r.tier, executor_api::ResidencyTier::Gpu | executor_api::ResidencyTier::Ram)
            }) {
                for &ord in &ordinals { self.remove_resident_vram_on(ord as usize, None, &plan.construction); }
            }
        } else if reply_settled_failed_or_canceled {
            let key = ConstructionLaneKey::new(&plan.construction, start_ord);
            {
                let mut levels = self.levels.lock().unwrap();
                if levels.get(&key).is_some_and(|e| e.owner == birth) { levels.remove(&key); }
            }
            for (gpu, inc, _) in &rank_identities {
                if *inc > 0 {
                    let rem = self.scheduler.gpu_status_overlays().get(gpu)
                        .map(|ov| ov.warm_models.iter().filter(|m| m.as_str() != plan.construction.as_str()).cloned().collect())
                        .unwrap_or_default();
                    self.scheduler.update_warm_models(gpu.clone(), *inc, rem);
                }
            }
        }
        let min_activation = min_activation_vram_bytes_for(entrypoint_capabilities_for_plan(
            held,
            None,
            &plan.entrypoint,
        ));
        let usual = self.plan_per_rank_vram_bytes(plan, held.record.native_executor.as_ref(), min_activation);
        if let Some(needs) = self.waits_for_vram(engine, id, &plan.construction, usual, &ordinals, 0, &reply)? {
            return Err(io::Error::other(ShortOfVram::of(needs, reply)));
        }
        let used = driver.map(platform::gpu::Peak::end).unwrap_or_default();
        record_measurements(engine, id, plan, &reply, &used, &mut seen.lock().unwrap_or_else(|e| e.into_inner()));
        crate::slowed::ran(engine, id, &used, replayed, true);
        if reply.attention_applied {
            let _ = engine.apply_attention(id);
        }
        let cuda_poisoned = is_reply_cuda_poisoned(&reply);
        let lost_state = !reply.quiescent || !reply.poisoned.is_empty() || cuda_poisoned;
        if !reply.ok || lost_state {
            let mut reason = unsettled(&reply);
            if cuda_poisoned && reason.code != CUDA_CONTEXT_POISONED_CODE {
                reason.code = CUDA_CONTEXT_POISONED_CODE.into();
            }
            keep_lifecycle_triage(
                engine,
                id,
                primary_pid,
                &reason.code,
                &reason.detail,
                &stderr_tail(),
                &reason.detail,
            );
            return Err(io::Error::other(reason));
        }
        let outcome = reply
            .outcome
            .as_ref()
            .ok_or_else(|| io::Error::other("device outcome absent"))?;
        match outcome.terminal.as_str() {
            "succeeded" => {
                // Worker succeeded quiescently: detach run ownership only now, right before CPU postprocess.
                engine.returned_managed(id, registered_birth.as_ref().unwrap_or(&birth))?;
                let mut post = Postprocess {
                    spool,
                    reply,
                    _generation: held.retention(),
                };
                self.report_faults(start_ord..start_ord + width as usize, &mut post);
                Ok(PermanentGangStep::Done(Some(post)))
            }
            "canceled" if engine.get(id)?.cancel_actor.is_some() => {
                engine.finish(id, Outcome::Canceled)?;
                Ok(PermanentGangStep::Done(None))
            }
            _ => {
                keep_outcome_triage(engine, id, primary_pid, outcome, &stderr_tail(), "");
                let msg = outcome.message.clone();
                let failure = filled_memory(engine, &outcome.message)
                    .unwrap_or_else(|| Failure::executor(&outcome.terminal, &outcome.origin, &outcome.code, &plan.named(&outcome.message)));
                engine.finish(id, Outcome::Failed(failure))?;
                if crate::machine::local_sidecars::is_sidecar_error(&msg) {
                    self.maybe_heal_sidecars_after_error(&msg);
                }
                Ok(PermanentGangStep::Done(None))
            }
        }
    }

    /// Execute a deviceless CPU call (`grant == None`), isolated `.wasm` GPU worker, or unit-test
    /// fallback under an exclusive 1-GPU [`GangGrant`].
    fn execute_standalone_worker(
        &self,
        engine: &Arc<Engine>,
        id: &str,
        held: HeldGeneration,
        plan: Plan,
        grant: Option<GangGrant>,
        calls: Option<&Arc<crate::calls::Calls>>,
        files: RunFiles,
    ) -> io::Result<Option<Postprocess>> {
        let start = grant.as_ref().map_or(0, |g| g.primary_ordinal() as usize);
        let host_credit = grant.as_ref().map_or(0, |g| g.host_ram_credit_bytes);
        let degree = if grant.is_some() { 1 } else { 0 };
        let uses_custom_gpu = held
            .record
            .native_executor
            .as_ref()
            .is_some_and(crate::native_executor::NativeExecutor::uses_custom_gpu_kernels);
        let mut standalone_external_vram_cap = grant.as_ref().and_then(|g| {
            g.gang_gpus
                .first()
                .and_then(|gpu| g.external_vram_cap_for_gpu(gpu))
                .or(g.external_vram_cap_bytes)
        });
        if let Some(ref g) = grant {
            // Inform `NodeScheduler` that this GPU grant is executing inside a standalone worker
            // process so live `ShrinkVram` never falsely confirms `VramShrunk` from an idle
            // permanent worker while this standalone process holds VRAM.
            g.mark_standalone_worker_active();
            // Surgically reclaim idle resident VRAM on the granted GPU before launching the
            // standalone worker, leaving warm models resident when both fit unless a prior attempt
            // reported insufficient VRAM.
            let incoming_bytes = plan_incoming_vram_bytes(&held, &plan);
            let needs_vram = engine.get(id)?.needs_vram;
            let lacked = needs_vram.is_some();
            let target = if lacked { EvictTarget::All } else { EvictTarget::FitIncoming(incoming_bytes) };
            let released_perm = self.evict_idle_for_grant(g, None, target);
            if released_perm > 0 {
                let _ = engine.append_log(id, "info", &format!(
                    "evicted idle GPU resident state before standalone execution (released_permanent={released_perm})"
                ));
            }
            // If a permanent worker is parked on this GPU (so `evict_idle_for_grant` cannot evict
            // its live state/resident weights), verify live free VRAM and remaining external lease
            // headroom `C - parent_used` fit the child's required floor before spawning a
            // standalone worker, and cap the child to remaining headroom so `parent + child <= C`.
            if let Some(gpu) = g.gang_gpus.first() {
                if self.is_permanent_gpu_active(gpu) {
                    let required_vram = if uses_custom_gpu {
                        incoming_bytes
                    } else if standalone_external_vram_cap.is_some() {
                        // Under an external arbiter lease, `g.vram_budget_bytes` holds the lease
                        // ceiling `C`, not the child's minimum floor; use the child's real
                        // per-rank floor so a parked parent holding `U` bytes admits any child
                        // needing `need <= C - U`.
                        let child_min_activation = min_activation_vram_bytes_for(
                            entrypoint_capabilities_for_plan(&held, None, &plan.entrypoint),
                        );
                        let child_floor = self.plan_per_rank_vram_bytes(
                            &plan,
                            held.record.native_executor.as_ref(),
                            child_min_activation,
                        );
                        needs_vram
                            .unwrap_or(child_floor)
                            .max(incoming_bytes.min(STRASSEN_STREAMING_ADMISSION_CAP_BYTES))
                    } else {
                        g.vram_budget_bytes
                            .max(incoming_bytes.min(STRASSEN_STREAMING_ADMISSION_CAP_BYTES))
                    };
                    let overlays = self.scheduler.gpu_status_overlays();
                    let (shortfall, child_cap) = self.standalone_parent_parked_vram_check(
                        gpu,
                        start,
                        required_vram,
                        standalone_external_vram_cap,
                        &overlays,
                    );
                    standalone_external_vram_cap = child_cap;
                    if shortfall.is_some_and(|s| s > 0) {
                        let free_str = overlays
                            .get(gpu)
                            .filter(|ov| ov.telemetry_reported)
                            .map(|ov| ov.nvml_free_bytes)
                            .or_else(|| {
                                self.devices
                                    .get(start)
                                    .and_then(|d| d.memory.as_ref())
                                    .and_then(|m| m.free())
                            })
                            .unwrap_or(0);
                        let detail = format!(
                            "GPU {gpu} has a parked parent holding live VRAM ({free_str} B free < {required_vram} B required; shortfall={} B)",
                            shortfall.unwrap_or(0)
                        );
                        return Err(io::Error::other(Refused {
                            code: "insufficient_vram_while_parent_parked".into(),
                            detail,
                        }));
                    }
                }
            }
        }
        let request = grant.as_ref().map_or_else(|| self.host_budget.alloc_job_id(), |g| g.job_id).to_string();
        let cancellation = Mutex::new(None::<Cancellation>);
        let stops = |cancel: Cancellation| {
            cancel.serve(&request);
            *cancellation.lock().unwrap() = Some(cancel.clone());
            let (id, request, calls) = (id.to_owned(), request.clone(), calls.map(Arc::downgrade));
            Arc::new(move || {
                let canceled = cancel.cancel(&request);
                if let Some(calls) = calls.as_ref().and_then(Weak::upgrade) {
                    calls.stop_children(&id);
                }
                canceled
            })
        };

        let retained = if degree == 0 {
            let mut idle = self.deviceless.lock().unwrap();
            idle.retain(|w| !w.executor.birth.ended().unwrap_or(true));
            let pos = idle
                .iter()
                .rposition(|w| w.env == plan.executor && w.loaded.contains_key(&plan.construction))
                .or_else(|| idle.iter().rposition(|w| w.env == plan.executor));
            pos.map(|idx| idle.remove(idx))
        } else {
            None
        };
        if retained.is_some() {
            self.idle_changed();
        }
        let mut worker = match retained {
            Some(w) => {
                engine.register_managed(id, w.executor.birth.clone(), stops(w.executor.cancellation()))?;
                w
            }
            None => self.spawn_standalone_worker(engine, &held, &plan, start, degree, |birth, cancel| {
                engine.register_managed(id, birth.clone(), stops(cancel.clone()))
            })?,
        };
        let private = engine.private_storage(id)?;
        if let Some(ref scope) = private {
            worker.touched_projects.insert(scope.project_id.clone());
        }
        if let Some(memo) = files.memo.clone() {
            worker.executor.keep_memo(Some(memo));
        }
        let facts = crate::journal::ExecutorFacts::observed(
            worker.executor.birth.pid,
            worker.executor.hello.runtime_version.clone(),
            worker.executor.hello.tensorfs_version.clone(),
        )
        .with_memory_limit(self.memory_limit_bytes());
        if !engine.authorize_managed(id, Some(facts))? {
            if let Some(cancel) = cancellation.lock().unwrap().as_ref() {
                cancel.disable();
            }
            let birth = worker.executor.birth.clone();
            self.return_or_end_standalone(worker, true);
            if let Some(g) = grant {
                g.finish(false, "canceled before running");
            }
            engine.returned_managed(id, &birth)?;
            engine.finish(id, Outcome::Canceled)?;
            return Ok(None);
        }
        if let Some(ref g) = grant {
            self.record_gpu_grant(engine, id, g);
        }

        let res = self.run_standalone_call(
            engine,
            id,
            &request,
            &held,
            &plan,
            &mut worker,
            start,
            degree,
            host_credit,
            standalone_external_vram_cap,
            uses_custom_gpu,
            Some(files),
            calls,
        );
        if let Some(cancel) = cancellation.lock().unwrap().as_ref() {
            cancel.disable();
        }
        let birth = worker.executor.birth.clone();
        let can_keep = res.is_ok()
            && !uses_custom_gpu
            && degree == 0
            && worker.executor.is_alive()
            && !self.stopped.load(Ordering::Acquire);
        match res {
            Ok(mut post) => {
                self.return_or_end_standalone(worker, !can_keep);
                if let Some(g) = grant {
                    g.finish(true, "");
                }
                engine.returned_managed(id, &birth)?;
                if let (Some(p), true) = (&mut post, degree > 0) {
                    self.report_faults(start..start + 1, p);
                }
                Ok(post)
            }
            Err(short) if short.get_ref().is_some_and(|inner| inner.is::<ShortOfVram>()) => {
                self.return_or_end_standalone(worker, true);
                if let Some(g) = grant {
                    g.finish(true, "");
                }
                Err(short)
            }
            Err(error) => {
                let (error, _) = ended_with(engine, id, error, worker.executor, None);
                self.levels
                    .lock()
                    .unwrap()
                    .retain(|_, entry| entry.owner != birth);
                self.tenants.lock().unwrap().remove(&birth.pid);
                if degree > 0 && !self.stopped.load(Ordering::Acquire) {
                    for ordinal in start..start.saturating_add(degree as usize) {
                        self.refresh_nvml_free_after_standalone_evict(ordinal);
                    }
                }
                if let Some(g) = grant {
                    g.finish(false, error.to_string());
                }
                Err(error)
            }
        }
    }

    fn return_or_end_standalone(&self, mut worker: StandaloneWorker, force_end: bool) {
        worker.executor.keep_memo(self.memo.clone());
        let killed = force_end || !worker.executor.idle() || self.stopped.load(Ordering::Acquire);
        if killed {
            self.terminate_standalone(worker);
            return;
        }
        worker.executor.begin_request();
        worker.used = Instant::now();
        if worker.degree == 0 {
            self.deviceless.lock().unwrap().push(worker);
        } else {
            self.terminate_standalone(worker);
            return;
        }
        self.idle_changed();
    }

    fn spawn_standalone_worker(
        &self,
        engine: &Arc<Engine>,
        held: &HeldGeneration,
        plan: &Plan,
        start: usize,
        degree: u32,
        on_birth: impl Fn(&Birth, &Cancellation) -> io::Result<()>,
    ) -> io::Result<StandaloneWorker> {
        let (root, socket, directory) = self.spawner_ctx.endpoint()?;
        let device_str = if degree == 0 {
            String::new()
        } else {
            self.gpu_ids
                .get(start)
                .map(|g| g.as_str().to_owned())
                .or_else(|| self.devices.get(start).map(|d| d.entry.clone()))
                .ok_or_else(|| io::Error::new(io::ErrorKind::Unsupported, "GPU ordinal out of range"))?
        };
        let mut seal = Seal::prepare(self.config.programs_root(&self.root), &self.incarnation, &held.record.identity, &device_str)?;
        seal.multi_gpu = self.devices.len() > 1 && degree > 0;
        seal.tensorfs_home = Some(self.store.root().to_path_buf());
        seal.ephemeral_tmp = self.spawner_ctx.ephemeral_tmp()?;
        let (environment, sidecar_dir, cuda_runtime) = self.executor_environment_with_sidecars()?;
        let native = held.record.native_executor.clone().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "This cached package installation uses the retired Python runtime and can no longer run.",
            )
        })?;
        let assigned_incarnation = Some(self.next_worker_incarnation(start, degree)?);
        let config = ExecutorConfig {
            native: native.clone(),
            root,
            socket,
            environment,
            seal,
            generation_hold: Some(held.retention()),
            cgroup_namespace: Some(platform::contain::namespace(
                self.root.parent().unwrap_or(&self.root),
            )),
            ephemeral_logs: self.config.zero_trace,
            sidecar_dir,
            cuda_runtime,
        };
        let mut executor = DeviceExecutor::spawn_owned_with_incarnation(
            config,
            assigned_incarnation,
            &self.launcher,
            &on_birth,
        )?;
        self.record_strassen_hello(&native, &executor.hello);
        executor.retain_until_exit(directory);
        executor.retain_until_exit(WakeOnExit(Arc::downgrade(engine)));
        executor.keep_memo(self.memo.clone());
        let line = (executor.hello.releases > 0).then(|| executor.line());
        self.models.lock().unwrap().insert(
            executor.birth.pid,
            ExecutorModels {
                line,
                hello_leases: executor.hello.active_leases.clone(),
                ..Default::default()
            },
        );
        let lease_incarnation = self.worker_leases.next_standalone_incarnation();
        executor.retain_until_exit(ModelsEntry {
            models: Arc::downgrade(&self.models),
            tenants: Arc::downgrade(&self.tenants),
            levels: Arc::downgrade(&self.levels),
            resident_accounting: Arc::downgrade(&self.resident_accounting),
            pid: executor.birth.pid,
            birth: executor.birth.clone(),
            owner: WorkerLeaseOwner::Standalone {
                pid: executor.birth.pid,
                incarnation: lease_incarnation,
            },
            leases: Arc::clone(&self.worker_leases),
        });
        if degree > 0 {
            if let Ok(Some(exact)) = Exact::open(&executor.birth) {
                self.tenants.lock().unwrap().insert(
                    executor.birth.pid,
                    Tenant {
                        plan: plan.executor.clone(),
                        start,
                        width: 1,
                        exact,
                    },
                );
            }
        }
        let serving_id = self.serving.next.fetch_add(1, Ordering::Relaxed);
        self.serving.held.lock().unwrap().insert(
            serving_id,
            plan.selections().into_iter().map(|s| s.manifest).collect(),
        );
        executor.retain_until_exit(ServingHold {
            serving: Arc::clone(&self.serving),
            id: serving_id,
        });
        Ok(StandaloneWorker {
            env: plan.executor.clone(),
            generation: plan.generation.clone(),
            start,
            degree,
            lease_incarnation,
            started_context: None,
            touched_projects: BTreeSet::new(),
            loaded: BTreeMap::new(),
            loaded_apps: BTreeMap::new(),
            loaded_manifests: BTreeMap::new(),
            executor,
            used: Instant::now(),
            serving: serving_id,
            kernels_absent: String::new(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_standalone_call(
        &self,
        engine: &Arc<Engine>,
        id: &str,
        request: &str,
        held: &HeldGeneration,
        plan: &Plan,
        worker: &mut StandaloneWorker,
        start: usize,
        degree: u32,
        host_credit: u64,
        external_vram_cap: Option<u64>,
        uses_custom_gpu: bool,
        files: Option<RunFiles>,
        calls: Option<&Arc<crate::calls::Calls>>,
    ) -> io::Result<Option<Postprocess>> {
        let effective_gpu_limit = effective_gpu_limit(
            self.config.gpu_memory_limit,
            external_vram_cap,
        );
        let load_only = files.is_none();
        worker.executor.begin_request();
        let _live = self.live(worker.executor.birth.pid, &plan.construction);
        // What it let go of since its last call (`release_constructions`) is loaded again.
        if let Some(entry) = self.models.lock().unwrap().get(&worker.executor.birth.pid) {
            worker.loaded.retain(|construction, _| entry.constructions.contains_key(construction));
        }
        let gpus = if degree > 0 {
            self.lane(start, 1)?
        } else {
            &[]
        };
        let lane_str = gpus
            .iter()
            .map(|d| d.entry.as_str())
            .collect::<Vec<_>>()
            .join(",");
        let mut callbacks = Callbacks {
            engine,
            pool: self,
            id,
            seen: crate::calls::Seen::beginning(engine, id),
            generation: &held.record,
            spool: None,
            caller: None,
            calls,
            host: self.host.as_deref(),
            reported_busy_without_progress: false,
        };
        let interface_path = held.interface_file()?;
        let wasm = held
            .record
            .native_executor
            .as_ref()
            .and_then(|n| n.wasm_module());
        // What's only loaded ahead took no files.
        let installed = files.as_ref().map(|files| files.installed.as_slice()).unwrap_or_default();
        let desired_start = Start {
            devices: if degree > 0 { "0".into() } else { String::new() },
            application: held.record.application.clone(),
            package_interface: interface_path.clone(),
            call_interfaces: crate::calls::call_interfaces_for(held, Some(plan.entrypoint.as_str()), installed),
            constructions: constructions(plan),
            memo: worker.executor.memo_settings(),
            gpu_memory_limit: effective_gpu_limit,
            external_vram_cap_bytes: external_vram_cap.filter(|&c| c > 0),
            shared: self.config.host.mode == HostMode::Shared,
            display_limit: self.display_limit(&lane_str),
            wasm_module: wasm.map(|(p, _)| p.to_path_buf()),
            wasm_sha256: wasm.map(|(_, s)| s.to_owned()),
        };
        if worker.started_context.as_ref() != Some(&desired_start) {
            if !load_only {
                say(engine, id, "starting the executor");
            }
            let start_res = worker
                .executor
                .command(&Command::Start(desired_start.clone()), &mut callbacks)
                .and_then(command_ok);
            // `gpu_worker::ExecutorSession::on_start` unconditionally clears `wasm_constructions`
            // (even on later Start errors or actor/package switches) while keeping native constructions.
            if wasm.is_some()
                || worker
                    .started_context
                    .as_ref()
                    .is_some_and(|prev| prev.wasm_module.is_some())
            {
                worker.loaded.clear();
                worker.loaded_apps.clear();
                worker.loaded_manifests.clear();
            }
            match start_res {
                Ok(started) => {
                    worker.kernels_absent = started.kernels_absent;
                    if degree > 0 {
                        crate::slowed::started(&worker.kernels_absent);
                    }
                    worker.started_context = Some(desired_start);
                }
                Err(err) => {
                    worker.started_context = None;
                    return Err(err);
                }
            }
        }
        let construction = plan.construction.clone();
        let standalone_owner = WorkerLeaseOwner::Standalone {
            pid: worker.executor.birth.pid,
            incarnation: worker.lease_incarnation,
        };
        let load_sel: Vec<_> = plan
            .selections()
            .into_iter()
            .map(|s| (s.manifest, s.components))
            .collect();
        let load_digests: BTreeSet<String> =
            crate::storage::lease_digests_for(&self.store, &load_sel)
                .into_iter()
                .collect();
        let resident_lease_id = if !worker.loaded.contains_key(&construction) {
            worker.executor.retain_until_exit(held.retention());
            let manifests: Vec<String> = plan.selections().into_iter().map(|s| s.manifest).collect();
            if let Some(held_m) = self.serving.held.lock().unwrap().get_mut(&worker.serving) {
                for m in &manifests {
                    if !held_m.contains(m) {
                        held_m.push(m.clone());
                    }
                }
            }
            if !load_only && !plan.slots.is_empty() {
                say(engine, id, &loading_models_stage(&plan.slots, start, degree));
            }
            let actor = engine
                .get(id)
                .ok()
                .and_then(|r| r.submission)
                .map(|s| s.actor)
                .unwrap_or_default();
            let lease_attempt = self.worker_leases.prepare_load_lease(
                &standalone_owner,
                Some(worker.executor.birth.pid),
                &construction,
                &load_digests,
            )?;
            let store = self.store.root().to_string_lossy().into_owned();
            let models: Vec<Binding> = if plan.slots.is_empty() {
                vec![Binding {
                    application: held.record.application.clone(),
                    package_interface: interface_path.to_string_lossy().into_owned(),
                    ..Binding::default()
                }]
            } else {
                plan.slots
                    .iter()
                    .map(|slot| {
                        let mut b = slot.binding.clone();
                        b.package_interface = interface_path.to_string_lossy().into_owned();
                        b.store = store.clone();
                        b.view = view(&b);
                        b
                    })
                    .collect()
            };
            let load = Command::Load(Box::new(Load {
                tensorfs: calls.and_then(|c| c.tensorfs(id)),
                actor,
                construction: construction.clone(),
                devices: if degree > 0 { "0".into() } else { String::new() },
                models,
                attention_pin: if load_only {
                    String::new()
                } else {
                    engine.get(id)?.invocation.attention_kernel
                },
                store_leases: lease_attempt.lease_ids(),
            }));
            let loaded_reply = command_ok(worker.executor.command(&load, &mut callbacks)?)?;
            let committed_lease = lease_attempt.commit();
            worker.loaded.insert(construction.clone(), Level::Host);
            worker
                .loaded_apps
                .insert(construction.clone(), (plan.generation.clone(), held.record.application.clone()));
            worker
                .loaded_manifests
                .insert(construction.clone(), manifests.clone());
            if let Some(entry) = self.models.lock().unwrap().get_mut(&worker.executor.birth.pid) {
                entry.constructions.insert(construction.clone(), manifests);
            }
            if let Some(snapshot) = loaded_reply.resident_models.as_deref() {
                if degree > 0 {
                    let before_loaded: BTreeSet<String> = worker.loaded.keys().cloned().collect();
                    let gpu_id = self
                        .gpu_ids
                        .get(start)
                        .cloned()
                        .unwrap_or_else(|| PhysicalGpuId::new(start.to_string()));
                    let fallback_app = (plan.generation.clone(), held.record.application.clone());
                    self.reconcile_resident_models(
                        start,
                        &gpu_id,
                        worker.executor.hello.worker_incarnation,
                        &worker.executor.birth,
                        &fallback_app,
                        &mut worker.loaded,
                        &worker.loaded_apps,
                        &worker.loaded_manifests,
                        snapshot,
                    );
                    self.release_evicted_standalone_leases(
                        &standalone_owner,
                        worker.executor.birth.pid,
                        before_loaded,
                        &worker.loaded,
                    );
                }
            }
            committed_lease
        } else {
            self.worker_leases.ensure_warm_lease(
                &standalone_owner,
                Some(worker.executor.birth.pid),
                &construction,
                &load_digests,
            )?
        };
        if load_only {
            return Ok(None);
        }
        let record = engine.get(id)?;
        let project_scope = engine
            .private_storage(id)?
            .map(|s| s.project_id)
            .or_else(|| engine.current_vault_scope().filter(|s| !s.is_empty()))
            .or_else(|| record.invocation.project_scope.clone().filter(|s| !s.is_empty()));
        let prepared = worker.executor.command(
            &Command::PrepareRequest(PrepareRequest { request_id: request.into(), ..prepare_request(&record, plan, project_scope.clone()) }),
            &mut callbacks,
        )?;
        if !prepared.ok {
            if prepared.terminal == "canceled" && engine.get(id)?.cancel_actor.is_some() {
                engine.finish(id, Outcome::Canceled)?;
                return Ok(None);
            }
            let terminal = if prepared.terminal.is_empty() {
                "refused"
            } else {
                &prepared.terminal
            };
            keep_triage(
                engine,
                id,
                &worker.executor,
                &device_executor::Outcome {
                    terminal: terminal.into(),
                    origin: prepared.origin.clone(),
                    code: prepared.code.clone(),
                    message: prepared.detail.clone(),
                    traceback: prepared.traceback.clone(),
                    paused_checkpoint: None,
                },
                "",
            );
            engine.finish(
                id,
                Outcome::Failed(Failure::executor(
                    terminal,
                    &prepared.origin,
                    &prepared.code,
                    &prepared.detail,
                )),
            )?;
            return Ok(None);
        }
        command_ok(prepared)?;
        let run_key = engine.run_key(id);
        let _call = self.running.start(run_key.clone(), (!gpus.is_empty()).then_some(worker.executor.birth.pid));
        let document = held
            .record
            .app(&record.invocation.module)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "installed output App is absent"))?
            .2;
        let entry = api::interface::entrypoint(document, &plan.entrypoint)
            .cloned()
            .unwrap_or_default();
        let weights: BTreeMap<String, u64> = api::interface::weights_outputs(&entry)
            .filter_map(|(output, max_bytes)| Some((output.to_owned(), max_bytes?)))
            .collect();
        let RunFiles { spool, scratch, store, inputs, installed, free, .. } = files.ok_or_else(|| io::Error::other("a call without its files"))?;
        let spool = spool.0.clone();
        if let Some(scratch) = &scratch { worker.executor.scratch_call(scratch); }
        callbacks.spool = (!spool.as_os_str().is_empty()).then(|| spool.clone());
        let caller = calls.map(|c| c.caller(&record, held, document, &spool, &installed));
        callbacks.caller = caller.as_ref();
        let operation = crate::call_memo::operation(
            &held.record,
            &record.invocation.module,
            api::interface::invocable(&entry),
        )
        .map(|(op, _)| op)
        .unwrap_or_default();
        if degree > 0 && !worker.kernels_absent.is_empty() {
            crate::slowed::without_kernels(engine, id, &worker.kernels_absent);
        }
        let stoppable = worker.executor.stoppable(request);
        engine.watch_previews(id, worker.executor.previews(request));
        if degree > 0 {
            self.invoked(run_key.clone());
        }
        let source_sel: Vec<_> = plan
            .sources
            .iter()
            .map(|s| (s.manifest.clone(), s.components.clone()))
            .collect();
        let source_digests: BTreeSet<String> =
            crate::storage::lease_digests_for(&self.store, &source_sel)
                .into_iter()
                .collect();
        let extra_digests = self.worker_leases.uncovered_digests(
            &standalone_owner,
            &construction,
            &source_digests,
        );
        let invoke_lease_guard = self.worker_leases.acquire_scoped_lease(
            &standalone_owner,
            Some(worker.executor.birth.pid),
            &format!("invoke-{request}"),
            &extra_digests,
        )?;
        let mut invoke_store_leases = Vec::new();
        if let Some(lease_id) = resident_lease_id {
            invoke_store_leases.push(lease_id);
        }
        invoke_store_leases.extend(invoke_lease_guard.lease_ids());
        let invoke_cmd = Command::Invoke(Box::new(Invoke {
            tensorfs: calls.and_then(|c| c.tensorfs(id)),
            destination: String::new(),
            actor: record
                .submission
                .as_ref()
                .map(|s| s.actor.clone())
                .unwrap_or_default(),
            operation,
            family: record.family().unwrap_or_default().into(),
            max_output_bytes: api::output_capacity::for_callable(
                document,
                &plan.entrypoint,
                free,
            )?,
            request_id: request.into(),
            construction: construction.clone(),
            entrypoint: plan.entrypoint.clone(),
            spool: spool.clone(),
            deadline_s: None,
            attention_kernel: record.invocation.attention_kernel.clone(),
            attention_capture: record.invocation.attention_capture.clone(),
            bits: plan.bits(),
            inputs: inputs.inputs,
            trees: inputs.trees,
            sources: plan
                .sources
                .iter()
                .map(|s| (s.parameter.clone(), s.manifest.clone()))
                .collect(),
            strengths: plan.strengths(),
            unbound: plan.unbound.clone(),
            weights,
            display_limit: self.display_limit(&lane_str),
            scratch,
            store,
            target_devices: if degree > 0 { vec![0] } else { Vec::new() },
            project_scope,
            attempt_id: Some(executor_api::AttemptId(u64::from(record.attempt.max(1)))),
            scope_id: Some(self.job_scope_id(engine, &record)),
            worker_incarnation: worker.executor.hello.worker_incarnation,
            gpus: if degree > 0 { vec![start as u32] } else { Vec::new() },
            group_generation: 0,
            vram_budget: effective_gpu_limit,
            host_ram_credit_bytes: Some(host_credit),
            nccl_bootstrap: None,
            store_leases: invoke_store_leases,
            resume_checkpoint: false,
        }));
        worker.executor.set_immediate_kill_on_cancel(uses_custom_gpu);
        let gpu_entries: Vec<String> = gpus.iter().map(|d| d.entry.clone()).collect();
        let samples = self.config.gpu_samples.as_deref().and_then(crate::slowed::samples);
        let replayed = samples.is_some();
        let driver = match samples {
            Some(samples) => platform::gpu::Peak::replay(samples, None),
            None if self.has_arbiter() => None,
            None => platform::gpu::Peak::watch(gpu_entries.clone(), None),
        };
        let observed_gpus: &[String] = if self.has_arbiter() { &[] } else { &gpu_entries };
        let reply = worker
            .executor
            .command_observed(&invoke_cmd, &mut callbacks, observed_gpus);
        drop(invoke_lease_guard);
        worker.executor.set_immediate_kill_on_cancel(false);
        engine.set_liveness(id, None);
        drop(stoppable);
        engine.watch_previews(id, None);
        let mut reply = reply?;
        if let Some(short) = &mut reply.short {
            let gpu = self.gpu_ids.get(start).filter(|_| degree > 0);
            short.tell_share(host_credit, self.host_budget.total_budget_bytes());
            short.tell_others(gpu.and_then(|gpu| self.tenants.others_hold(gpu.as_str())));
            crate::private_io::out_of_memory(request, gpu, short);
            if let Some(outcome) = &mut reply.outcome {
                outcome.message = short.in_words();
            }
        }
        if let Some(snapshot) = reply.resident_models.as_deref() {
            if degree > 0 {
                let before_loaded: BTreeSet<String> = worker.loaded.keys().cloned().collect();
                let gpu_id = self
                    .gpu_ids
                    .get(start)
                    .cloned()
                    .unwrap_or_else(|| PhysicalGpuId::new(start.to_string()));
                let fallback_app = (plan.generation.clone(), held.record.application.clone());
                self.reconcile_resident_models(
                    start,
                    &gpu_id,
                    worker.executor.hello.worker_incarnation,
                    &worker.executor.birth,
                    &fallback_app,
                    &mut worker.loaded,
                    &worker.loaded_apps,
                    &worker.loaded_manifests,
                    snapshot,
                );
                self.release_evicted_standalone_leases(
                    &standalone_owner,
                    worker.executor.birth.pid,
                    before_loaded,
                    &worker.loaded,
                );
            }
        }
        let min_activation = min_activation_vram_bytes_for(entrypoint_capabilities_for_plan(
            held,
            None,
            &plan.entrypoint,
        ));
        let usual = self.plan_per_rank_vram_bytes(plan, held.record.native_executor.as_ref(), min_activation);
        let ordinals: Vec<u32> = (0..degree.min(1)).map(|_| start as u32).collect();
        if let Some(needs) = self.waits_for_vram(engine, id, &plan.construction, usual, &ordinals, ISOLATED_WASM_GPU_WORKER_CONTEXT_BYTES, &reply)? {
            return Err(io::Error::other(ShortOfVram::of(needs, reply)));
        }
        let used = driver.map(platform::gpu::Peak::end).unwrap_or_default();
        record_measurements(engine, id, plan, &reply, &used, &mut callbacks.seen);
        crate::slowed::ran(engine, id, &used, replayed, true);
        if reply.attention_applied {
            let _ = engine.apply_attention(id);
        }
        let cuda_poisoned = is_reply_cuda_poisoned(&reply);
        let lost_state = !reply.quiescent || !reply.poisoned.is_empty() || cuda_poisoned;
        if !reply.ok || lost_state {
            let mut reason = unsettled(&reply);
            if cuda_poisoned && reason.code != CUDA_CONTEXT_POISONED_CODE {
                reason.code = CUDA_CONTEXT_POISONED_CODE.into();
            }
            if lost_state {
                let _ = worker.executor.kill();
            }
            return Err(io::Error::other(reason));
        }
        let outcome = reply
            .outcome
            .as_ref()
            .ok_or_else(|| io::Error::other("device outcome absent"))?;
        match outcome.terminal.as_str() {
            "succeeded" => Ok(Some(Postprocess {
                spool,
                reply,
                _generation: held.retention(),
            })),
            "canceled" if engine.get(id)?.cancel_actor.is_some() => {
                engine.finish(id, Outcome::Canceled)?;
                Ok(None)
            }
            _ => {
                keep_triage(engine, id, &worker.executor, outcome, "");
                let failure = filled_memory(engine, &outcome.message)
                    .unwrap_or_else(|| Failure::executor(&outcome.terminal, &outcome.origin, &outcome.code, &plan.named(&outcome.message)));
                engine.finish(id, Outcome::Failed(failure))?;
                Ok(None)
            }
        }
    }

    /// Prewarm a model construction onto a GPU granted by `NodeScheduler` (`load_ahead` and warm sets).
    pub(super) fn prewarm_on_gpu(
        &self,
        engine: &Arc<Engine>,
        held: &HeldGeneration,
        mut plan: Plan,
        grant: GangGrant,
        _build: &[String],
    ) -> io::Result<()> {
        plan.bind_native_executor(held.record.native_executor.as_ref())?;
        if grant.yield_flag.load(Ordering::Acquire) {
            grant.finish(false, "yielded");
            return Err(io::Error::new(io::ErrorKind::Interrupted, "prewarm yielded"));
        }
        if grant.has_permanent_workers() {
            let interface_path = held.interface_file()?;
            let store_root = self.store.root().to_string_lossy().into_owned();
            let rank_identities = grant.rank_identities();
            let manifests: Vec<String> = plan.selections().into_iter().map(|s| s.manifest).collect();
            let load_sel: Vec<_> = plan
                .selections()
                .into_iter()
                .map(|s| (s.manifest, s.components))
                .collect();
            let load_lease_digests: BTreeSet<String> =
                crate::storage::lease_digests_for(&self.store, &load_sel)
                    .into_iter()
                    .collect();
            let weightless_load = load_lease_digests.is_empty();
            let models: Vec<Binding> = plan
                .slots
                .iter()
                .map(|slot| {
                    let mut b = slot.binding.clone();
                    b.package_interface = interface_path.to_string_lossy().into_owned();
                    b.store = store_root.clone();
                    b.view = view(&b);
                    b
                })
                .collect();
            // Pass only the node-wide configured limit on templates; `run_single_rank` applies
            // each rank's own per-GPU external lease cap.
            let node_gpu_limit = self.config.gpu_memory_limit.filter(|&l| l > 0);
            let payload = GangInvokePayload {
                construction: plan.construction.clone(),
                start_template: Start {
                    devices: "0".into(),
                    application: held.record.application.clone(),
                    package_interface: interface_path.clone(),
                    call_interfaces: crate::calls::call_interfaces(held),
                    constructions: constructions(&plan),
                    memo: self.memo.as_ref().map(|_| executor_api::MemoSettings {
                        process_bytes: -1,
                        entry_bytes: crate::memo::ENTRY_BYTES,
                    }),
                    gpu_memory_limit: node_gpu_limit,
                    shared: self.config.host.mode == HostMode::Shared,
                    ..Start::default()
                },
                load_template: Some(Load {
                    tensorfs: None,
                    actor: String::new(),
                    construction: plan.construction.clone(),
                    devices: "0".into(),
                    models,
                    attention_pin: String::new(),
                    store_leases: Vec::new(),
                }),
                load_lease_digests,
                invoke_extra_digests: BTreeSet::new(),
                prepare: PrepareRequest {
                    request_id: String::new(),
                    construction: plan.construction.clone(),
                    entrypoint: plan.entrypoint.clone(),
                    payload: executor_api::Json(serde_json::json!({})),
                    attention_kernel: String::new(),
                    bits: 0,
                    input_metadata: BTreeMap::new(),
                    project_scope: None,
                },
                invoke_template: Invoke {
                    tensorfs: None,
                    destination: String::new(),
                    actor: String::new(),
                    operation: String::new(),
                    family: String::new(),
                    max_output_bytes: 0,
                    request_id: String::new(),
                    construction: plan.construction.clone(),
                    entrypoint: plan.entrypoint.clone(),
                    spool: self.root.clone(),
                    deadline_s: None,
                    attention_kernel: String::new(),
                    attention_capture: String::new(),
                    bits: 0,
                    inputs: BTreeMap::new(),
                    trees: BTreeMap::new(),
                    sources: BTreeMap::new(),
                    strengths: BTreeMap::new(),
                    unbound: BTreeMap::new(),
                    weights: BTreeMap::new(),
                    display_limit: Vec::new(),
                    scratch: None,
                    store: None,
                    target_devices: vec![0],
                    project_scope: None,
                    attempt_id: None,
                    scope_id: None,
                    worker_incarnation: 0,
                    gpus: Vec::new(),
                    group_generation: 0,
                    vram_budget: node_gpu_limit,
                    host_ram_credit_bytes: None,
                    nccl_bootstrap: None,
                    store_leases: Vec::new(),
                    resume_checkpoint: false,
                },
                slab_lease: None,
                load_only: true,
                tenants: self.tenants.clone(),
                on_progress: None,
                on_request: None,
                on_liveness: None,
                liveness_override: None,
            };
            let yield_flag = Arc::clone(&grant.yield_flag);
            let ordinals = grant.ordered_physical_ranks.clone();
            let _permanent_gpu_guard = self.mark_permanent_gpus_active(&grant.gang_gpus);
            let reply = grant.execute_gang(payload);
            drop(_permanent_gpu_guard);
            self.sync_permanent_rank_models(
                &rank_identities,
                &ordinals,
                &plan.construction,
                &manifests,
                plan_gpu_bytes(&plan),
                weightless_load && reply.as_ref().is_ok_and(|f| f.ok),
            );
            if yield_flag.load(Ordering::Acquire) {
                for (idx, (gpu, inc, pid)) in rank_identities.iter().enumerate() {
                    let ord = ordinals.get(idx).copied().unwrap_or(0) as usize;
                    let _ = self.evict_idle_permanent_worker_on_gpu(gpu, *inc, *pid, ord, None, EvictTarget::All);
                }
                return Err(io::Error::new(io::ErrorKind::Interrupted, "prewarm yielded"));
            }
            let reply = reply?;
            if !reply.ok {
                return Err(io::Error::other(format!("prewarm failed: {}", reply.detail)));
            }
            return Ok(());
        }
        let start = grant.primary_ordinal() as usize;
        let host_credit = grant.host_ram_credit_bytes;
        let incoming_bytes = plan_incoming_vram_bytes(held, &plan);
        let _ = self.evict_idle_for_grant(&grant, None, EvictTarget::FitIncoming(incoming_bytes));
        let mut worker =
            self.spawn_standalone_worker(engine, held, &plan, start, 1, |_, _| Ok(()))?;
        let res = self.run_standalone_call(
            engine,
            "",
            "",
            held,
            &plan,
            &mut worker,
            start,
            1,
            host_credit,
            grant.external_vram_cap_bytes,
            false,
            None,
            None,
        );
        match res {
            Ok(_) if grant.yield_flag.load(Ordering::Acquire) => {
                self.terminate_standalone(worker);
                grant.finish(false, "yielded");
                Err(io::Error::new(io::ErrorKind::Interrupted, "prewarm yielded"))
            }
            Ok(_) => {
                self.return_or_end_standalone(worker, true);
                grant.finish(true, "");
                Ok(())
            }
            Err(err) => {
                self.terminate_standalone(worker);
                grant.finish(false, err.to_string());
                Err(err)
            }
        }
    }

    /// Background prefetch hint from a running parent (`model_prefetch`), scheduled via
    /// `NodeScheduler` at `Priority::Batch`.
    pub(crate) fn prefetch(
        self: &Arc<Self>,
        engine: &Arc<Engine>,
        held: HeldGeneration,
        plan: Plan,
        (root, _family): (RootKey, Option<RunKey>),
        owner: String,
        fetch: Arc<crate::access::Fetch>,
    ) {
        if plan.degree == 0 || self.level(&plan.construction) == Some(Level::Gpu) {
            return;
        }
        let (pool, engine) = (Arc::clone(self), Arc::clone(engine));
        let active_scope = root.scope.clone();
        let _ = std::thread::Builder::new()
            .name("prefetch".into())
            .spawn(move || {
                crate::sealed_vault::within_optional_scope(active_scope, || {
                    let active = || {
                        engine.get(&owner).is_ok_and(|record| {
                            !record.state.terminal() && record.cancel_actor.is_none()
                        })
                    };
                    if !active() {
                        return;
                    }
                    let _ = fetch.keep(&plan.read());
                    if !pool.can_be_read(&plan) {
                        return;
                    }
                    if !active() || gpu_request_queued(&engine, Some(&root)) {
                        return;
                    }
                    let job_id = pool.host_budget.alloc_job_id();
                    let (tx, rx) = std::sync::mpsc::channel();
                    let min_activation = min_activation_vram_bytes_for(
                        entrypoint_capabilities_for_plan(&held, None, &plan.entrypoint),
                    );
                    let per_rank_vram_bytes = pool.plan_per_rank_vram_bytes(
                        &plan,
                        held.record.native_executor.as_ref(),
                        min_activation,
                    );
                    let spec = JobSpec {
                        id: job_id,
                        priority: Priority::Batch,
                        model_key: plan.construction.clone(),
                        allowed_widths: vec![1],
                        is_gang_capable: false,
                        per_rank_vram_bytes,
                        needs_vram_bytes: Some(per_rank_vram_bytes),
                        concurrent_vram_bytes: plan_concurrent_vram_bytes(
                            &plan,
                            held.record.native_executor.as_ref(),
                            min_activation,
                        ),
                        per_rank_host_ram_bytes: pool
                            .plan_strassen_host_ram_bytes(&plan)
                            .min(pool.host_budget.total_budget_bytes()),
                        per_rank_host_ram_credit_bytes: pool
                            .plan_strassen_host_ram_credit_bytes(&plan)
                            .min(pool.host_budget.total_budget_bytes()),
                        ..JobSpec::default()
                    };
                    pool.scheduler.submit_job(
                        spec,
                        JobMeta {
                            root_key: Some(root),
                            ..Default::default()
                        },
                        JobAction::OnDispatch(Box::new(move |res| {
                            let _ = tx.send(res);
                        })),
                    );
                    if let Ok(Ok(grant)) = rx.recv() {
                        if !active() {
                            grant.finish(false, "owner ended");
                            return;
                        }
                        let _ = pool.prewarm_on_gpu(&engine, &held, plan, grant, &[]);
                    }
                });
            });
    }

    #[cfg(test)]
    pub(crate) fn watchers_joined(&self) -> bool {
        let scheduler = self.scheduler.is_joined();
        let disk = self.disk_watch.lock().unwrap_or_else(|e| e.into_inner()).is_none();
        let host = self.host.as_ref().is_none_or(|h| h.is_joined());
        let events = self.events.as_ref().is_none_or(|e| e.is_joined());
        let exits = self
            .exits
            .get()
            .is_none_or(|e| e.thread.lock().unwrap_or_else(|e| e.into_inner()).is_none());
        let foreign = self
            .foreign_watch
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_none();
        #[cfg(target_os = "linux")]
        let ledgers = self
            .ledger_threads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty();
        #[cfg(not(target_os = "linux"))]
        let ledgers = true;
        scheduler && disk && host && events && exits && foreign && ledgers
    }

    /// Stops and joins every pool-owned background watcher thread. Idempotent.
    fn stop_watchers(&self) {
        if let Some(watch) = self.disk_watch.lock().unwrap_or_else(|e| e.into_inner()).take() {
            watch.stop();
        }
        if let Some(host) = &self.host {
            host.stop();
        }
        if let Some(events) = &self.events {
            events.stop();
        }
        if let Some(exits) = self.exits.get() {
            exits.stop();
        }
        #[cfg(target_os = "linux")]
        {
            self.ledger_stop.store(true, Ordering::Release);
            for ledger in self
                .devices
                .iter()
                .filter_map(|device| device.ledger.as_ref())
                .chain(self.host_ledger.get())
            {
                ledger.wake_supervisor();
            }
            let handles = std::mem::take(
                &mut *self.ledger_threads.lock().unwrap_or_else(|e| e.into_inner()),
            );
            for handle in handles {
                if handle.thread().id() != std::thread::current().id() {
                    let _ = handle.join();
                }
            }
        }
        if let Some(ForeignWatch {
            signal,
            stop,
            thread,
        }) = self
            .foreign_watch
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            stop.store(true, Ordering::Release);
            signal.set();
            if thread.thread().id() != std::thread::current().id() {
                let _ = thread.join();
            }
        }
    }

    /// Refresh live NVML free-VRAM telemetry and wake `NodeScheduler` for every idle GPU after
    /// `evict_idle()` completes (updating ONLY `nvml_free` and clearing stale reclaimable/warm
    /// residency on confirmed evictions without overwriting newer worker residency reports).
    fn refresh_idle_gpus_after_evict(&self, confirmed_gpus: &BTreeMap<PhysicalGpuId, Vec<String>>, keep: &BTreeSet<String>) {
        let on = self.scheduler.gpu_status_overlays();
        for o in self.scheduler.gpu_occupancy() {
            if o.out_of_service || o.busy || o.worker_incarnation == 0 {
                continue;
            }
            let ord = o.ordinal as usize;
            let released = confirmed_gpus.get(&o.gpu);
            let kept = released.and_then(|_| on.get(&o.gpu)).is_some_and(|on| on.warm_models.iter().any(|name| keep.contains(name)));
            if let (Some(released), true) = (released, kept) {
                let stay = on[&o.gpu].warm_models.iter().filter(|name| !released.contains(name)).cloned().collect();
                self.scheduler.update_warm_models(o.gpu.clone(), o.worker_incarnation, stay);
            }
            let was_confirmed = released.is_some() && !kept;
            let fresh_free = self
                .devices
                .get(ord)
                .and_then(|d| d.memory.as_ref())
                .and_then(|m| m.driver_free());
            if fresh_free.is_some() || was_confirmed {
                self.scheduler.refresh_idle_nvml_free(
                    o.gpu,
                    o.worker_incarnation,
                    fresh_free,
                    was_confirmed,
                );
            }
        }
    }

    /// Halts speculative load-ahead, releases idle constructions on permanent GPU workers, and
    /// terminates idle deviceless workers without disturbing active foreground runs.
    pub(crate) fn evict_idle(&self) -> io::Result<api::machine::Evicted> {
        self.halt_all_ahead();
        let evicted_executors = self.let_go_of_idle("asked to evict what is idle", &BTreeSet::new());
        let active_runs: BTreeSet<RunKey> = self
            .scheduler
            .gpu_occupancy()
            .into_iter()
            .filter_map(|o| o.busy.then_some(o.run_key).flatten())
            .collect();
        Ok(api::machine::Evicted {
            evicted_executors,
            evicted_daemons: 0,
            active_runs: active_runs.len() as u32,
        })
    }

    /// The idle workers let go of their models but those in `keep`, and the idle processes without a GPU that hold none of
    /// those end. How many did.
    fn let_go_of_idle(&self, why: &'static str, keep: &BTreeSet<String>) -> u32 {
        let confirmed_gpus = self.scheduler.evict_idle_workers_confirmed(why, keep);
        let mut evicted_executors = confirmed_gpus.len() as u32;
        for o in self.scheduler.gpu_occupancy().into_iter().filter(|o| !o.out_of_service) {
            let Some(released) = confirmed_gpus.get(&o.gpu) else {
                continue;
            };
            if !o.busy {
                if let Some(pid) = o.worker_pid {
                    if let Some(entry) = self.models.lock().unwrap().get_mut(&pid) {
                        entry.constructions.retain(|name, _| keep.contains(name));
                    }
                }
                let stays = |key: &ConstructionLaneKey| key.start != o.ordinal as usize || keep.contains(&key.construction);
                self.levels.lock().unwrap().retain(|key, _| stays(key));
                self.resident_accounting.lock().unwrap().retain(|key, _| stays(key));
            } else {
                // `Command::Release`'s `ResidencyReport` may have already woken `NodeScheduler`
                // and dispatched a queued run onto this GPU before `evict_idle_workers_confirmed`
                // returned; clear only confirmed-released constructions not actively `live`.
                let live_set: BTreeSet<String> = o
                    .worker_pid
                    .and_then(|pid| {
                        self.models
                            .lock()
                            .unwrap()
                            .get(&pid)
                            .map(|entry| entry.live.keys().cloned().collect())
                    })
                    .unwrap_or_default();
                let to_remove: Vec<&String> =
                    released.iter().filter(|c| !live_set.contains(*c)).collect();
                if let Some(pid) = o.worker_pid {
                    if let Some(entry) = self.models.lock().unwrap().get_mut(&pid) {
                        for c in &to_remove {
                            entry.constructions.remove(c.as_str());
                        }
                    }
                }
                self.levels.lock().unwrap().retain(|key, _| {
                    !(key.start == o.ordinal as usize
                        && to_remove.iter().any(|c| *c == &key.construction))
                });
                self.resident_accounting.lock().unwrap().retain(|key, _| {
                    !(key.start == o.ordinal as usize
                        && to_remove.iter().any(|c| *c == &key.construction))
                });
            }
        }
        while self.end_idle_deviceless(|worker| !worker.loaded.keys().any(|name| keep.contains(name))) {
            evicted_executors = evicted_executors.saturating_add(1);
        }
        self.refresh_idle_gpus_after_evict(&confirmed_gpus, keep);
        evicted_executors
    }

    /// Retires idle permanent native workers (respawning them cleanly at incremented incarnations
    /// for live Strassen/sidecar hot-swap) and terminates idle deviceless workers.
    pub(crate) fn retire_native_executors(&self) -> io::Result<()> {
        self.strassen_capabilities.lock().unwrap().clear();
        self.active_sidecar_cache.clear();
        self.scheduler.retire_idle_workers();
        let victims: Vec<StandaloneWorker> =
            self.deviceless.lock().unwrap().drain(..).collect();
        for worker in victims {
            self.terminate_standalone(worker);
        }
        Ok(())
    }

    pub(crate) fn stopping(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }

    pub(crate) fn stop(&self) -> io::Result<()> {
        self.stopped.store(true, Ordering::Release);
        self.wasm_packages.cancel_all();
        self.halt_all_ahead();
        self.scheduler.stop();
        let mut first_error = None;
        let deviceless = std::mem::take(&mut *self.deviceless.lock().unwrap());
        for worker in deviceless {
            if let Err(error) = worker.executor.terminate() {
                if first_error.is_none() {
                    first_error = Some(error);
                }
            }
        }
        self.strassen_capabilities.lock().unwrap().clear();
        self.active_sidecar_cache.clear();
        self.worker_leases.release_all();
        self.worker_leases.clear_store_writer();
        self.stop_watchers();
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    pub(crate) fn set_sidecar_healer(
        &self,
        healer: Arc<crate::machine::local_sidecars::SidecarHealer>,
    ) {
        *self.sidecar_healer.lock().unwrap() = Some(healer);
    }

    fn endpoint_in(&self, _area: Option<&Path>) -> io::Result<(PathBuf, PathBuf, File)> {
        self.spawner_ctx.endpoint()
    }

    fn ephemeral_tmp(&self) -> io::Result<Option<PathBuf>> {
        self.spawner_ctx.ephemeral_tmp()
    }

    fn executor_environment_with_sidecars(&self) -> io::Result<(BTreeMap<String, String>, Option<PathBuf>, Option<PathBuf>)> {
        self.spawner_ctx.executor_environment_with_sidecars()
    }

    fn maybe_heal_sidecars_after_error(&self, message: &str) {
        if !crate::machine::local_sidecars::is_sidecar_error(message) {
            return;
        }
        let healer = self.sidecar_healer.lock().unwrap().clone();
        if let Some(healer) = healer {
            if healer.heal_after_error(message) {
                let _ = self.retire_native_executors();
            }
        }
    }

    pub(crate) fn memo_for_private(
        &self,
        scope: &api::machine::LocalPrivateStorage,
    ) -> io::Result<Arc<crate::memo::Memo>> {
        let key = (scope.project_id.clone(), scope.generation);
        let mut memos = self.private_memos.lock().unwrap();
        if let Some(memo) = memos.get(&key) {
            return Ok(memo.clone());
        }
        let memo = Arc::new(crate::memo::Memo::open(
            crate::private_io::root(scope)?.join("stage-memo"),
        )?);
        memos.insert(key, memo.clone());
        Ok(memo)
    }

    pub(crate) fn close_private_namespace(
        &self,
        scope: &api::machine::LocalPrivateStorage,
    ) -> io::Result<()> {
        self.close_project_namespace(&scope.project_id)
    }

    /// Project `id` is locked: a warm set of it goes; whether there was one. Its models stay loaded until their memory is needed.
    pub(crate) fn forget_warm_sets(&self, id: &str) -> bool {
        let mut sets = self.members.lock().unwrap();
        let before = sets.len();
        sets.retain(|_, set| set.scope.as_deref() != Some(id));
        sets.len() < before
    }

    /// Sends `Command::ForgetProject` to every live permanent worker and retires deviceless
    /// workers that touched `id` (`cl-1416` / RB-3).
    pub(crate) fn close_project_namespace(&self, id: &str) -> io::Result<()> {
        self.scheduler.forget_project(id);
        let cpu: Vec<_> = self
            .deviceless
            .lock()
            .unwrap()
            .extract_if(.., |w| w.touched_projects.contains(id) || w.executor.touches_project(id))
            .collect();
        for worker in cpu {
            self.terminate_standalone(worker);
        }
        self.reap();
        self.private_memos
            .lock()
            .unwrap()
            .retain(|(project, _), _| project != id);
        Ok(())
    }

    fn report_faults(&self, lane: std::ops::Range<usize>, post: &mut Postprocess) {
        let mut unreported = self.unreported.lock().unwrap();
        let said: Vec<serde_json::Value> = unreported
            .extract_if(.., |(device, _)| lane.contains(device))
            .map(|(_, fault)| {
                executor_api::Adjustment {
                    field: "gpu".into(),
                    kind: executor_api::AdjustmentKind::Warn,
                    requested: String::new(),
                    applied: String::new(),
                    reason: fault,
                    source: "driver".into(),
                }
                .into()
            })
            .collect();
        match &mut post.reply.adjustments {
            serde_json::Value::Array(rows) => rows.extend(said),
            other if !said.is_empty() => *other = serde_json::Value::Array(said),
            _ => {}
        }
    }

    fn next_worker_incarnation(&self, start: usize, degree: u32) -> io::Result<u64> {
        let keys: Vec<String> = if degree == 0 {
            vec![String::new()]
        } else {
            let mut ks = Vec::new();
            for d in self.lane(start, degree)? {
                ks.push(d.entry.clone());
                if let Some(uuid) = memory::row(&d.entry, &self.config.inventory)
                    .map(|r| r.device_uuid.as_str())
                    .filter(|u| !u.is_empty() && *u != d.entry.as_str())
                {
                    ks.push(uuid.to_owned());
                }
            }
            ks
        };
        self.spawner_ctx.allocate_incarnation_keys(&keys, 1)
    }
}

fn executor_births(leader: &Birth) -> Vec<Birth> {
    let mut processes = platform::process::group_members(leader);
    processes.push(leader.clone());
    processes
}

/// An error ends its executor; exact exit is observed before settlement.
/// Returns `(error, quiesce_timed_out)` so `run_on` can escalate poisoned-daemon retirement when
/// a `lane_attached` handle refuses to quiesce within grace.
fn ended_with(
    engine: &Engine,
    id: &str,
    error: io::Error,
    executor: DeviceExecutor,
    daemon_fault: Option<&str>,
) -> (io::Error, bool) {
    let pid = executor.birth.pid;
    let (error, stderr_tail, quiesce_timed_out) = ending(error, executor, daemon_fault);
    // The executor died mid-command (a signal, a GPU fault ending it): its reason names the signal,
    // and its stderr says why.
    let fault = error.to_string();
    let code = match error
        .get_ref()
        .and_then(|inner| inner.downcast_ref::<device_executor::ExecutorStalled>())
    {
        Some(stalled)
            if stalled.report.evidence
                == Some(platform::liveness::Evidence::BusyWithoutProgress) =>
        {
            "busy_without_progress_timeout"
        }
        Some(_) => "run_stalled",
        None => "executor_ended",
    };
    keep_lifecycle_triage(engine, id, pid, code, &fault, &stderr_tail, &fault);
    (error, quiesce_timed_out)
}

/// The executor ended, with the error that ends it and the stderr of the request it served.
/// Also returns whether `executor.terminate()` timed out awaiting lane quiescence.
fn ending(
    error: io::Error,
    executor: DeviceExecutor,
    daemon_fault: Option<&str>,
) -> (io::Error, String, bool) {
    let stderr = executor.stderr_tail();
    let mut quiesce_timed_out = false;
    let error = match executor.terminate() {
        Ok(ended) => with_end(error, &ended, &stderr, daemon_fault),
        // The run's own reason keeps its type: a refusal stays the run's refusal (cl-935: 46907's
        // `model_asset_missing` became `executor_invalidated`).
        Err(unproven) => {
            quiesce_timed_out = unproven.kind() == io::ErrorKind::TimedOut;
            match refused(&error) {
                Some(refusal) => io::Error::other(Refused {
                    code: refusal.code.clone(),
                    detail: format!("{}; executor exit unproven: {unproven}", refusal.detail),
                }),
                None => io::Error::other(format!("{error}; executor exit unproven: {unproven}")),
            }
        }
    };
    (error, stderr, quiesce_timed_out)
}

/// The exit of an executor that ended on its own mid-command joins the reason: its signal or
/// exit code is then the only cause there is (plus any recorded sibling-lane/daemon fault cause
/// when a shared node daemon crashed or was retired; `cl-1415` / RB-1).
fn with_end(
    error: io::Error,
    ended: &device_executor::Ended,
    stderr: &str,
    daemon_fault: Option<&str>,
) -> io::Error {
    if !channel_lost(&error) {
        return error;
    }
    #[cfg(unix)]
    let signal = std::os::unix::process::ExitStatusExt::signal(&ended.status);
    #[cfg(not(unix))]
    let signal: Option<i32> = None;
    #[cfg(unix)]
    let oom = ended.oom_killed && signal == Some(libc::SIGKILL);
    #[cfg(not(unix))]
    let oom = false;
    let crash = signal.and_then(|signal| crashed(signal, stderr));
    let why = match (oom, &crash, daemon_fault) {
        (true, _, _) => host_out_of_memory(),
        (false, Some(crash), Some(cause)) => format!("{crash} (shared daemon fault: {cause})"),
        (false, Some(crash), None) => crash.clone(),
        (false, None, Some(cause)) => format!(
            "The shared GPU worker running this ended ({}) after a daemon/sibling fault: {cause}.",
            ended.status
        ),
        (false, None, None) => format!("The process running this ended unexpectedly ({}).", ended.status),
    };
    match refused(&error) {
        Some(_) => error,
        None if undelivered(&error) => io::Error::other(Undelivered(why)),
        None if oom => io::Error::other(Refused { code: "host_out_of_memory".into(), detail: why }),
        None if crash.is_some() => io::Error::other(Refused { code: "executor_crashed".into(), detail: why }),
        None => io::Error::other(why),
    }
}

/// A fatal signal's reason, `executor crashed: SIGSEGV in <frame>` (cr-275): the signal is the exit
/// status's, the frame the Runtime's crash record's (its last `executor crashed:` line on stderr)
/// when that names the same signal. None for any other signal.
#[cfg(unix)]
fn crashed(signal: i32, stderr: &str) -> Option<String> {
    let name = match signal {
        libc::SIGSEGV => "SIGSEGV",
        libc::SIGBUS => "SIGBUS",
        libc::SIGABRT => "SIGABRT",
        libc::SIGFPE => "SIGFPE",
        libc::SIGILL => "SIGILL",
        _ => return None,
    };
    let frame = stderr.lines().rev().find_map(|line| line.strip_prefix("executor crashed: ")?.strip_prefix(name)?.strip_prefix(" in "));
    Some(match frame {
        Some(frame) => format!("The process running this crashed ({name} in {}).", crate::triage::ends(frame.trim(), 240)),
        None => format!("The process running this crashed ({name})."),
    })
}
#[cfg(not(unix))]
fn crashed(_: i32, _: &str) -> Option<String> {
    None
}

/// Why the kernel killed an executor for host memory, in this machine's numbers.
fn host_out_of_memory() -> String {
    let size = crate::reclaim::size;
    match platform::contain::budget() {
        Some(budget) => format!(
            "This computer ran out of memory for this run, so the system stopped it at this machine's {} limit, which keeps {} \
             for the computer's other programs.",
            size(budget.max), size(budget.reserve)
        ),
        None => format!(
            "This machine ran out of memory for this run, so the system stopped it at {}.",
            size(u64::try_from(host_memory::read().bound).unwrap_or(0))
        ),
    }
}

/// Why an invoke ends its executor: the call's outcome, else the executor's own refusal (an
/// older Runtime answers `ok: false` when the attempt raised outside its handler), never "".
fn unsettled(reply: &Frame) -> Refused {
    let (code, detail) = match &reply.outcome {
        // A successful outcome's `ok` names no fault: what ended the executor comes below.
        Some(o) if !o.code.is_empty() && o.code != "ok" => (o.code.as_str(), o.message.as_str()),
        _ if !reply.ok && !reply.code.is_empty() => (reply.code.as_str(), reply.detail.as_str()),
        _ if !reply.poisoned.is_empty() => ("executor_poisoned", reply.poisoned.as_str()),
        _ => ("executor_poisoned", "The process running this stopped without saying why."),
    };
    Refused { code: code.into(), detail: detail.into() }
}

fn stalled_failure(error: &io::Error) -> Option<Failure> {
    let stalled = error
        .get_ref()
        .and_then(|inner| inner.downcast_ref::<device_executor::ExecutorStalled>())?;
    let code = if stalled.report.evidence
        == Some(platform::liveness::Evidence::BusyWithoutProgress)
    {
        "busy_without_progress_timeout"
    } else {
        "run_stalled"
    };
    Some(Failure::machine(code, stalled.to_string()))
}

/// Whether run `id`, which took no step and whose executor is gone, was still starting or, for one that `loads` models, loading
/// them: it called nothing and published nothing.
fn began_nothing(engine: &Engine, id: &str, loads: bool) -> io::Result<bool> {
    let record = engine.get(id)?;
    let loading = || Ok::<_, io::Error>(loads && record.process.is_some() && engine.children(id)?.is_empty() && engine.history(id, 0)?[0].is_empty());
    let gone = record.process.as_ref().map_or(Ok(true), Birth::ended)?;
    Ok(gone && (record.state == State::Starting || loading()?))
}

/// Why a run ends whose folder in memory filled up, that found no room there again after a pause, or whose files wouldn't stay there, by
/// what was `said`.
fn filled_memory(engine: &Engine, said: &str) -> Option<Failure> {
    if said.contains(api::output_capacity::SWAPS) {
        return Some(Failure::machine("machine_swaps", api::output_capacity::SWAPS));
    }
    let no_room = api::output_capacity::NO_ROOM;
    (said.contains(no_room) || engine.files_in_memory() && said.contains("No space left on device"))
        .then(|| Failure::machine("machine_memory_small", no_room))
}

/// Every error ends the run once its executor is gone: FAILED with the reason, or CANCELED
/// when a cancel was journaled. Nothing returns to the queue to fail again.
fn settle(pool: &Pool, engine: &Arc<Engine>, id: &str, error: &io::Error) -> io::Result<()> {
    let record = engine.get(id)?;
    if record.state.terminal() {
        return Ok(());
    }
    if let Some(pending) = record.held_outcome() {
        let all_exited = pending
            .processes
            .iter()
            .try_fold(true, |acc, b| Ok::<bool, io::Error>(acc && b.ended()?))?;
        if all_exited {
            engine.finish(id, pending.outcome)?;
        } else {
            for birth in pending.processes {
                engine.watch_process(birth)?;
            }
        }
        return Ok(()); // Keep the known outcome through every post-response cleanup error.
    }
    let ended = record
        .process
        .as_ref()
        .map(Birth::ended)
        .transpose()?
        .unwrap_or(true);
    if let Some(ended) = error
        .get_ref()
        .and_then(|inner| inner.downcast_ref::<device_executor::EndedBeforeStart>())
    {
        let pid = record.process.as_ref().map_or(0, |birth| birth.pid);
        let fault = format!("Model worker exited during startup ({})", ended.status);
        keep_lifecycle_triage(engine, id, pid, "executor_ended", &ended.to_string(), &ended.stderr_tail, &fault);
    }
    let outcome = if record.cancel_actor.is_some() {
        // A canceled call may already have returned its executor for CPU output work.
        let detail = if record.state == State::Running && record.process.is_none() {
            format!("canceled during CPU output handling after executor return: {error}")
        } else { format!("canceled; its executor ended: {error}") };
        if let Err(log) = engine.append_log(id, "warn", &detail) { tracing::warn!("run {id}: {log}"); }
        Outcome::Canceled
    } else if let Some(failure) = stalled_failure(error) {
        Outcome::Failed(failure)
    } else if let Some(failure) = filled_memory(engine, &error.to_string()).filter(|_| record.state == State::Starting || record.process.is_some()) {
        Outcome::Failed(failure)
    } else if let Some(refusal) = refused(error) {
        // The executor's own reason, typed: a group's first fault names its GPU. An import's
        // traceback is the run's detail, not its one line.
        let (said, traceback) = import_lines(refusal);
        if !traceback.is_empty() {
            keep_import_triage(engine, id, &refusal.code, said, traceback);
        }
        Outcome::Failed(Failure::executor("failed", "runtime", &refusal.code, said))
    } else if record.state == State::Starting {
        Outcome::Failed(
            Failure::abandoned(&format!("The model worker failed to start: {error}")),
        )
    } else if record.process.is_none() {
        Outcome::Failed(Failure::custody(&format!("Failed while saving the run's outputs: {error}")))
    } else {
        Outcome::Failed(Failure::abandoned(&error.to_string()))
    };
    // An executor killed and stuck in the kernel runs nothing again: the run ends now, and the
    // machine shows the process. One whose exit is otherwise unproven holds the outcome until it.
    match record.process {
        Some(birth)
            if birth.pid != std::process::id()
                && !ended
                && !pool.scheduler.is_live_worker_birth(&birth)
                && !platform::contain::all_stuck(std::slice::from_ref(&birth)) =>
        {
            engine.defer_completion(id, outcome, vec![birth])
        }
        _ => engine.finish(id, outcome).map(drop),
    }
}

/// A run given to the node scheduler (`Pool::submit_gpu_run`).
#[derive(Clone)]
pub(crate) struct Submitted {
    pub(crate) job: JobId,
    queued: Weak<Queued>,
}
impl Submitted {
    /// Whether it left the scheduler's queue: claimed, failed, or granted when its claim couldn't be written.
    pub(crate) fn left(&self) -> bool {
        self.queued.strong_count() == 0
    }
}
/// A run's files in memory, counted in the computer's RAM until its folder is gone: a job's by the scheduler, from its start.
pub(crate) struct FilesHold {
    pool: Arc<Pool>,
    engine: Arc<Engine>,
    run: RunKey,
    job: JobId,
    bytes: u64,
    ram: Option<crate::scheduler::host_budget::HostRamGrant>,
}
impl FilesHold {
    fn new(pool: &Arc<Pool>, engine: &Arc<Engine>, run: RunKey, job: JobId, bytes: u64) -> Self {
        Self { pool: Arc::clone(pool), engine: Arc::clone(engine), run, job, bytes, ram: None }
    }
    fn started(mut self) -> Self {
        if self.bytes > 0 {
            self.ram = self.pool.host_budget.try_grant_exact(self.bytes, false); // the shared weights' share is less by them
            self.pool.files_held.lock().unwrap_or_else(|e| e.into_inner()).insert(self.run.clone());
        }
        self
    }
}
impl Drop for FilesHold {
    fn drop(&mut self) {
        if self.bytes == 0 { return }
        self.ram.take();
        self.pool.scheduler.files_gone(self.job);
        self.pool.files_held.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.run);
        self.engine.notify_activity();
    }
}
/// Held by a submitted run's dispatch callback; as that ends, the dispatch loop looks at the run again.
struct Queued(Arc<Engine>);
impl Drop for Queued {
    fn drop(&mut self) {
        self.0.notify_activity();
    }
}

enum PermanentGangStep {
    Done(Option<Postprocess>),
    Paused(std::sync::mpsc::Receiver<Resume>),
}

#[derive(Debug)]
struct RetryPreInvoke { detail: String, width: u32 }
impl std::fmt::Display for RetryPreInvoke {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(&self.detail) }
}
impl std::error::Error for RetryPreInvoke {}

/// A worker had too little GPU memory for a run: the run waits until a GPU has `needs` bytes for it.
#[derive(Debug)]
struct ShortOfVram { needs: u64, detail: String }
impl ShortOfVram {
    fn of(needs: u64, refused: Frame) -> Self {
        Self { needs, detail: refused.outcome.map(|outcome| outcome.message).unwrap_or_default() }
    }
}
impl std::fmt::Display for ShortOfVram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(&self.detail) }
}
impl std::error::Error for ShortOfVram {}

fn map_permanent_worker_error(werr: &crate::scheduler::shell::WorkerCallError) -> (io::Error, &'static str, String) {
    let stderr_tail = werr.stderr_tail.clone();
    if let Some(s) = &werr.stalled {
        let code = if s.report.evidence == Some(platform::liveness::Evidence::BusyWithoutProgress) { "busy_without_progress_timeout" } else { "run_stalled" };
        return (io::Error::new(io::ErrorKind::TimedOut, device_executor::ExecutorStalled { pid: s.pid, report: s.report.clone() }), code, stderr_tail);
    }
    if let Some(code) = &werr.refusal_code {
        return (io::Error::other(Refused { code: code.clone(), detail: werr.message.clone() }), "executor_refused", stderr_tail);
    }
    if let (true, Some(ended)) = (werr.channel_lost, &werr.ended) {
        let mapped = with_end(io::Error::new(io::ErrorKind::UnexpectedEof, werr.message.clone()), ended, &stderr_tail, None);
        return (mapped, "executor_ended", stderr_tail);
    }
    (io::Error::other(werr.to_string()), "executor_ended", stderr_tail)
}

/// Persisted per-lane monotonic worker incarnation counters (skipped in `zero_trace` mode).
const WORKER_INCARNATIONS_FILE: &str = "worker-incarnations.json";

fn load_worker_incarnations(root: &Path, zero_trace: bool) -> io::Result<BTreeMap<String, u64>> {
    if zero_trace {
        return Ok(BTreeMap::new());
    }
    let path = root.join(WORKER_INCARNATIONS_FILE);
    match fs::read(&path) {
        Ok(bytes) => serde_json::from_slice(&bytes).map_err(|err| {
            tracing::error!(
                path = %path.display(),
                error = %err,
                "worker-incarnations.json is corrupt; refusing to silently reset monotonic worker incarnations"
            );
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("corrupt worker incarnation state at {}: {err}", path.display()),
            )
        }),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(BTreeMap::new()),
        Err(err) => {
            tracing::error!(
                path = %path.display(),
                error = %err,
                "failed to read worker-incarnations.json; refusing to silently reset monotonic worker incarnations"
            );
            Err(io::Error::new(
                err.kind(),
                format!("failed to read worker incarnation state at {}: {err}", path.display()),
            ))
        }
    }
}

fn save_worker_incarnations(root: &Path, counters: &BTreeMap<String, u64>) -> io::Result<()> {
    use std::io::Write as _;
    static TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let bytes = serde_json::to_vec(counters).map_err(|err| {
        tracing::error!(error = %err, "failed to serialize worker-incarnations.json");
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("failed to serialize worker incarnation state: {err}"),
        )
    })?;
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = root.join(format!(
        "{WORKER_INCARNATIONS_FILE}.tmp.{}.{seq}",
        std::process::id()
    ));
    let target = root.join(WORKER_INCARNATIONS_FILE);
    let write_res = (|| -> io::Result<()> {
        let mut file = fs::File::create(&tmp)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, &target)?;
        if let Ok(dir) = fs::File::open(root) {
            let _ = dir.sync_all();
        }
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp);
        tracing::error!(
            path = %target.display(),
            error = %err,
            "failed to persist worker-incarnations.json"
        );
        return Err(io::Error::new(
            err.kind(),
            format!(
                "failed to persist worker incarnation state at {}: {err}",
                target.display()
            ),
        ));
    }
    Ok(())
}

/// Executor log roots are kept until disk pressure requires reclaiming them (design/liveness.md §5, cl-1376):
/// never deleted solely because 24 h passed while plenty of disk is free.
pub(crate) fn remove_old_executor_roots(root: &Path) {
    let pressure = crate::reclaim::Disk::measure(root)
        .ok()
        .and_then(|disk| disk.short())
        .is_some();
    if !pressure {
        return;
    }
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    let mut roots: Vec<(std::time::SystemTime, PathBuf)> = entries
        .flatten()
        .filter(|entry| {
            let name = entry.file_name();
            name.len() == 32
                && name
                    .to_string_lossy()
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit())
        })
        .map(|entry| {
            let modified = entry
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(std::time::UNIX_EPOCH);
            (modified, entry.path())
        })
        .collect();
    // Least recently used first under disk pressure.
    roots.sort_by_key(|(modified, _)| *modified);
    for (_, path) in roots {
        if crate::reclaim::Disk::measure(root)
            .ok()
            .and_then(|disk| disk.short())
            .is_none()
        {
            break;
        }
        if let Err(error) = fs::remove_dir_all(&path) {
            tracing::warn!("old executor root {}: {error}", path.display());
        }
    }
}

/// A call's inputs in its spool: file inputs by field path as read-only copies, and input
/// trees by reference (`Tree` fields) as read-only directories with their manifest digest.
pub(crate) struct Staged {
    pub inputs: BTreeMap<String, InputFile>,
    pub trees: BTreeMap<String, (PathBuf, String)>,
}

pub(crate) fn stage_inputs(
    engine: &Engine,
    id: &str,
    spool: &Path,
    inputs: &[crate::journal::InputFile],
) -> io::Result<Staged> {
    let mut staged = Staged {
        inputs: BTreeMap::new(),
        trees: BTreeMap::new(),
    };
    if inputs.is_empty() {
        return Ok(staged);
    }
    let directory = spool.join("inputs");
    fs::create_dir(&directory)?;
    for (position, input) in inputs.iter().enumerate() {
        let field: String = input
            .input_id
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                    c
                } else {
                    '_'
                }
            })
            .take(96)
            .collect();
        let local = directory.join(format!("{position:03}-{field}"));
        if input.media_type == api::tree::MEDIA {
            let manifest = held_bytes(engine, id, &input.digest, input.length)?;
            materialize_tree(engine, id, &manifest, &local)?;
            // A payload names a tree by its field's ref or by its manifest digest.
            staged.trees.insert(input.digest.clone(), (local.clone(), input.digest.clone()));
            staged.trees.insert(input.input_id.clone(), (local, input.digest.clone()));
            continue;
        }
        copy_held(engine, id, &input.digest, input.length, &local)?;
        staged.inputs.insert(
            input.input_id.clone(),
            InputFile {
                local,
                media_type: input.media_type.clone(),
                digest: input.digest.clone(),
                length: input.length,
                order: input.order.into(),
                ..Default::default()
            },
        );
    }
    Ok(staged)
}

/// One held object copied read-only to `local`, exactly `length` bytes.
fn copy_held(
    engine: &Engine,
    id: &str,
    digest: &str,
    length: u64,
    local: &Path,
) -> io::Result<()> {
    let object = tensorfs::format::ObjectRef { sha256: digest.trim_start_matches("sha256:").into(), length };
    let mut source = engine.open_run_part(Some(id), &object)?;
    let mut copy = platform::durable::Mode::mode(
        fs::OpenOptions::new().write(true).create_new(true),
        0o444,
    )
    .open(local)?;
    // A scratch copy the attempt reads: its spool goes with the attempt, so it is never synced.
    if std::io::copy(&mut source, &mut copy)? != length {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "an input's held bytes changed length",
        ));
    }
    Ok(())
}

fn held_bytes(engine: &Engine, id: &str, digest: &str, length: u64) -> io::Result<Vec<u8>> {
    let object = tensorfs::format::ObjectRef { sha256: digest.trim_start_matches("sha256:").into(), length };
    engine.read_run_object(Some(id), &object)
}

/// A tree manifest's files under `root`: each a relative path below it, each a held object.
fn materialize_tree(
    engine: &Engine,
    id: &str,
    manifest: &[u8],
    root: &Path,
) -> io::Result<()> {
    let invalid = |why: &str| io::Error::new(io::ErrorKind::InvalidData, format!("tree manifest: {why}"));
    let document = crate::trees::parse(manifest).map_err(|e| invalid(&e.to_string()))?;
    fs::create_dir(root)?;
    for (path, object) in &document {
        let (sha, length) = (&object.sha256, object.length);
        let relative = Path::new(path);
        let target = root.join(relative);
        if let Some(parent) = target.parent() {
            platform::durable::create_dir_below(root, parent)?;
        }
        copy_held(engine, id, &format!("sha256:{sha}"), length, &target)?;
    }
    Ok(())
}

/// The failed attempt's triage bundle, kept before the run settles: the executor's own terminal
/// and traceback, and its stderr tail.
/// A refusal's line and, for a package that did not import (`import_failed`, `missing_dependency`:
/// what it raised, a blank line, its traceback), its traceback.
fn import_lines(refusal: &Refused) -> (&str, &str) {
    match refusal.code.as_str() {
        "import_failed" | "missing_dependency" => {
            let (said, traceback) = refusal.detail.split_once("\n\n").unwrap_or((&refusal.detail, ""));
            // The exception's name and its code again: the reason names its code.
            let said = said.strip_prefix("DiscoveryError: ").unwrap_or(said);
            (said.strip_prefix(refusal.code.as_str()).and_then(|rest| rest.strip_prefix(": ")).unwrap_or(said), traceback)
        }
        _ => (&refusal.detail, ""),
    }
}

/// An import failure's bundle: its traceback, which travels as the run's detail.
fn keep_import_triage(engine: &Engine, id: &str, code: &str, reason: &str, traceback: &str) {
    let Ok(record) = engine.get(id) else {
        return;
    };
    let request = record.submission.as_ref().map_or_else(|| id.to_string(), |s| s.request_id.clone());
    engine.record_triage(id, &crate::triage::Facts {
        request_id: &request,
        attempt: record.attempt,
        terminal: "failed",
        origin: "runtime",
        code,
        message: reason,
        traceback,
        executor_pid: record.process.as_ref().map_or(0, |birth| birth.pid),
        stderr_tail: "",
        fault: "",
    });
}

/// A lifecycle failure's bundle, when the executor wrote no terminal of its own: the reason
/// and the end of its stderr. A canceled run keeps none.
fn keep_lifecycle_triage(engine: &Engine, id: &str, pid: u32, code: &str, reason: &str, stderr_tail: &str, fault: &str) {
    let Ok(record) = engine.get(id) else {
        return;
    };
    if record.cancel_actor.is_some() || engine.triage(id).ok().flatten().is_some() {
        return;
    }
    let request = record
        .submission
        .as_ref()
        .map_or_else(|| id.to_string(), |s| s.request_id.clone());
    engine.record_triage(
        id,
        &crate::triage::Facts {
            request_id: &request,
            attempt: record.attempt,
            terminal: "failed",
            origin: "machine",
            code,
            message: reason,
            traceback: "",
            executor_pid: pid,
            stderr_tail,
            fault,
        },
    );
}

pub(crate) fn keep_triage(engine: &Engine, id: &str, executor: &DeviceExecutor, outcome: &device_executor::Outcome, fault: &str) {
    keep_outcome_triage(engine, id, executor.birth.pid, outcome, &executor.stderr_tail(), fault);
}

fn keep_outcome_triage(engine: &Engine, id: &str, pid: u32, outcome: &device_executor::Outcome, stderr_tail: &str, fault: &str) {
    let record = engine.get(id).ok();
    let request = record
        .as_ref()
        .and_then(|record| record.submission.as_ref())
        .map_or_else(|| id.to_string(), |s| s.request_id.clone());
    engine.record_triage(
        id,
        &crate::triage::Facts {
            request_id: &request,
            attempt: record.map_or(0, |record| record.attempt),
            terminal: &outcome.terminal,
            origin: &outcome.origin,
            code: &outcome.code,
            message: &outcome.message,
            traceback: &outcome.traceback,
            executor_pid: pid,
            stderr_tail,
            fault,
        },
    );
}

pub(crate) fn output_bindings(bindings: Vec<device_executor::AssetBinding>) -> Vec<AssetBinding> {
    bindings
        .into_iter()
        .map(|binding| AssetBinding {
            relative_path: binding.name,
            asset_ref: binding.asset_ref,
            media_type: binding.media_type,
            length: binding.length,
        })
        .collect()
}

/// An executor's refusal of a lifecycle command (start, load), in its own words.
#[derive(Debug)]
struct Refused {
    code: String,
    detail: String,
}

impl std::fmt::Display for Refused {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}: {}", self.code, self.detail)
    }
}
impl std::error::Error for Refused {}
/// The request never reached a handler; see `call`.
#[derive(Debug)]
struct Undelivered(String);
impl std::fmt::Display for Undelivered {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}
impl std::error::Error for Undelivered {}
fn undelivered(error: &io::Error) -> bool {
    error.get_ref().is_some_and(|inner| inner.is::<Undelivered>())
}

fn refused(error: &io::Error) -> Option<&Refused> {
    error.get_ref()?.downcast_ref::<Refused>()
}

/// What the call's executor measured, kept as the run's (`run watch`): its stage and step
/// tracks, its ranks' execution records, its kernel observations (the attention and GEMM
/// kernels that served, Sol's dense and sparse calls), its residency (graph counters) and the
/// models it ran, as resolved.
pub(crate) fn record_measurements(engine: &Engine, id: &str, plan: &Plan, reply: &Frame, driver: &[platform::gpu::Used], seen: &mut crate::calls::Seen) {
    let run = engine.get(id).ok();
    // What the machine had of its weights and what it fetched for it (`journal::Account`, cl-1102).
    let weights = run.as_ref().and_then(|run| run.needs);
    // Its size by its function's own variables (cl-1286): what `cozy package benchmarks` makes its row's request of.
    let size = run.as_ref().and_then(|run| run.size.clone());
    let memory_limit_bytes = run
        .as_ref()
        .and_then(|run| run.executor.as_ref())
        .map_or(0, |executor| executor.memory_limit_bytes);
    let software = run.and_then(|run| run.executor.map(|executor| executor.software(run.attempt)));
    let mut measurements = measured(plan, reply, software, call_memory(reply, driver));
    if let Some(times) = seen.times.ended(crate::machine::lifecycle::now_ms() as u64) {
        measurements["attribution"] = times;
    }
    if let Some(weights) = weights {
        measurements["weights"] = serde_json::json!(weights);
    }
    if let Some(size) = size {
        measurements["size"] = serde_json::json!(size);
    }
    if memory_limit_bytes > 0 {
        measurements["memory_limit_bytes"] = serde_json::json!(memory_limit_bytes);
    }
    let recorded = serde_json::to_vec(&measurements)
        .map_err(io::Error::other)
        .and_then(|bytes| engine.record_measurements(id, bytes));
    if let Err(error) = recorded {
        tracing::warn!("run {id}: measurements not kept: {error}");
    }
}

/// True when an entrypoint declares binary/media/tree outputs or mid-run publishing (`cl-1495`),
/// requiring a spool directory for outputs that may exceed the `< 4 MiB` inline fast path.
fn entrypoint_declares_binary_output(entry: &serde_json::Value) -> bool {
    fn type_is_binary(ty: &serde_json::Value) -> bool {
        match ty {
            serde_json::Value::String(s) => {
                matches!(s.as_str(), "file" | "tree" | "image" | "video" | "audio" | "bytes" | "weights")
            }
            serde_json::Value::Object(obj) => {
                obj.contains_key("media")
                    || obj.contains_key("asset")
                    || obj.get("list").is_some_and(type_is_binary)
                    || obj.get("optional").is_some_and(type_is_binary)
                    || obj
                        .get("fields")
                        .and_then(serde_json::Value::as_array)
                        .is_some_and(|fs| fs.iter().any(|f| type_is_binary(&f["type"])))
            }
            _ => false,
        }
    }
    if api::interface::publishes(entry) {
        return true;
    }
    let Some(fields) = api::interface::result(entry).and_then(|r| r["fields"].as_array()) else {
        return false;
    };
    fields.iter().any(|field| type_is_binary(&field["type"]))
}

/// The call's memory: its executor's high-water marks over the call, and `driver`, each GPU's bytes in use as
/// NVML read them from the call's start to its reply (the release gate's peak VRAM). None when nothing was measured.
fn call_memory(reply: &Frame, driver: &[platform::gpu::Used]) -> Option<serde_json::Value> {
    if reply.metrics.is_none() && driver.is_empty() {
        return None;
    }
    let metrics = reply.metrics.clone().unwrap_or_default();
    let known = |v: Option<i64>| v.and_then(|v| u64::try_from(v).ok()).map(serde_json::Value::from);
    let fields = [("peak_allocated_bytes", known(metrics.peak_vram_bytes)),
        ("peak_reserved_bytes", known(metrics.peak_reserved_bytes)),
        ("driver", (!driver.is_empty()).then(|| serde_json::json!(driver)))];
    Some(fields.into_iter().filter_map(|(key, value)| Some((key.to_string(), value?))).collect())
}

/// The run's measurements: the kernels it served (`attention.`, `gemm.`, `kernel.`) and the work
/// that blocked its request path (`request_path.`), which a release gate reads.
fn measured<S: Serialize, M: Serialize>(plan: &Plan, reply: &Frame, software: S, memory: M) -> serde_json::Value {
    let kept = |name: &str| ["attention.", "gemm.", "kernel.", "request_path."].iter().any(|prefix| name.starts_with(prefix));
    let kernels: Vec<&serde_json::Value> = (reply.observations.as_array().into_iter().flatten())
        .filter(|row| row["name"].as_str().is_some_and(kept))
        .collect();
    let mut out = serde_json::json!({"software": software, "execution": reply.execution,
        "observations": kernels, "memory": memory, "residency": reply.residency, "models": plan.models()});
    if let Some(planned) = reply.metrics.as_ref().map(|m| &m.planned_kernel_counts).filter(|m| !m.is_empty()) {
        out["planned_kernel_counts"] = serde_json::json!(planned);
    }
    out
}

pub(crate) fn command_ok(frame: Frame) -> io::Result<Frame> {
    if frame.ok {
        Ok(frame)
    } else {
        Err(io::Error::other(Refused {
            code: frame.code,
            detail: frame.detail,
        }))
    }
}
/// Each constructed slot's checkpoint and components: what a Start schedules first.
fn constructions(plan: &Plan) -> Vec<Construction> {
    let slot = |slot: &PlanSlot| Construction {
        path: slot.binding.model_binding_path.clone(),
        manifest: slot.binding.snapshot.clone(),
        components: slot.binding.components.clone(),
    };
    plan.slots.iter().map(slot).collect()
}

struct Callbacks<'a> {
    engine: &'a Arc<Engine>,
    pool: &'a Pool,
    id: &'a str,
    seen: crate::calls::Seen,
    /// The environment the executor runs: its App's declarations name the products it publishes.
    generation: &'a crate::catalog::Generation,
    /// The invoking request's spool, where its published assets' bytes are.
    spool: Option<PathBuf>,
    /// The invoking request as a caller: its child-call frames.
    caller: Option<&'a crate::calls::Caller>,
    /// The machine's calls: a weights output goes to its run's destination through them.
    calls: Option<&'a Arc<crate::calls::Calls>>,
    /// The host watcher: each frame nudges it to look (the only wakeup where the kernel gives
    /// none, cgroup v1 with PSI denied).
    host: Option<&'a memory::Host>,
    /// Tracks whether `busy_without_progress` was already logged for this invoke (Q19).
    reported_busy_without_progress: bool,
}
impl Services for Callbacks<'_> {
    fn liveness(&mut self, report: &platform::liveness::Report) {
        self.engine.set_liveness(self.id, Some(report.clone()));
        if report.busy_without_progress && !self.reported_busy_without_progress {
            self.reported_busy_without_progress = true;
            let detail = format!(
                "busy_without_progress: {} (will auto-kill after {}s with no progress)",
                report.summary(),
                platform::liveness::DEFAULT_BUSY_WITHOUT_PROGRESS_KILL_AFTER.as_secs()
            );
            if let Err(error) = self.engine.append_log(self.id, "warn", &detail) {
                tracing::warn!("run {}: liveness log: {error}", self.id);
            }
        } else if !report.busy_without_progress {
            self.reported_busy_without_progress = false;
        }
    }
    fn progress(&mut self, frame: &Frame) {
        if let (device_executor::Kind::Text, Some(text)) = (frame.kind, &frame.text) {
            self.engine.observe_text(self.id, text);
            return;
        }
        if let Some(host) = self.host {
            host.nudge();
        }
        if let (device_executor::Kind::Preview, Some(preview)) = (frame.kind, &frame.preview) {
            if let Err(error) = self.engine.observe_preview(self.id, preview) {
                tracing::warn!("run {}: its preview: {error}", self.id);
            }
            return;
        }
        crate::calls::observe(self.engine, self.pool, self.id, &mut self.seen, frame, self.caller);
    }
    fn request(
        &mut self,
        frame: &Frame,
        descriptor: Option<File>,
    ) -> io::Result<(Answer, Option<File>)> {
        match self.request_async(frame, descriptor, None)? {
            device_executor::SeamReply::Immediate(ans, attachments) => Ok((ans, attachments.fd)),
            device_executor::SeamReply::Deferred => Ok((Answer::ok(frame.seq), None)),
        }
    }
    fn request_async(
        &mut self,
        frame: &Frame,
        descriptor: Option<File>,
        push: Option<&device_executor::AnswerPush>,
    ) -> io::Result<device_executor::SeamReply> {
        if let Some(Request::Publish(publish)) = &frame.request {
            drop(descriptor);
            let answer = match &self.spool {
                Some(spool) => crate::products::publish(self.engine, self.generation, self.id, spool, frame.seq, publish),
                None => Answer::unavailable(frame.seq),
            };
            return Ok(device_executor::SeamReply::Immediate(
                answer,
                device_executor::SeamAttachments::none(),
            ));
        }
        if let Some(Request::CheckpointItem(item)) = &frame.request {
            drop(descriptor);
            let publish = |tree: &str| match self.calls {
                Some(calls) => calls.publish(self.id, tree, &item.output),
                None => Ok(None),
            };
            return Ok(device_executor::SeamReply::Immediate(
                crate::products::checkpoint(self.engine, self.generation, self.id, frame.seq, item, &publish),
                device_executor::SeamAttachments::none(),
            ));
        }
        if let Some(Request::ModelNeed(need)) = &frame.request {
            drop(descriptor);
            let answer = match self.calls {
                Some(calls) => calls.model_need_for(self.id, frame.seq, need),
                None => Answer::unavailable(frame.seq),
            };
            return Ok(device_executor::SeamReply::Immediate(
                answer,
                device_executor::SeamAttachments::none(),
            ));
        }
        drop(descriptor);
        match self.caller {
            Some(caller) => caller.seam_async(frame, push),
            None => Ok(device_executor::SeamReply::Immediate(
                Answer::unavailable(frame.seq),
                device_executor::SeamAttachments::none(),
            )),
        }
    }
}

#[cfg(test)]
mod pool_tests {
    use super::*;

    #[test]
    fn unified_strassen_executor_key_shares_one_process_across_apps_while_isolating_non_strassen() {
        let dir = tempfile::tempdir().unwrap();
        let strassen_bin = dir.path().join("gpu-worker");
        fs::write(&strassen_bin, b"bin").unwrap();

        let make_plan = |generation: &str, app: &str| Plan {
            id: format!("plan-{app}"),
            construction: format!("gpu-{app}"),
            executor: environment(generation, app, 1).unwrap(),
            executor_binary: None,
            installation: app.into(),
            generation: generation.into(),
            entrypoint: "generate".into(),
            slots: vec![PlanSlot {
                binding: Binding {
                    application: app.into(),
                    snapshot: format!("sha256:{app}"),
                    ..Binding::default()
                },
                lane: "bf16".into(),
                precision: "bf16".into(),
                selected_encoded_bytes: 1024,
                on_demand: false,
                adapted: None,
                view: None,
            }],
            sources: vec![],
            unbound: BTreeMap::new(),
            degree: 1,
        };

        let mut fibo = make_plan("gen-fibo2", "fibo-2");
        let mut flux = make_plan("gen-flux2", "flux-2");
        let mut birefnet = make_plan("gen-birefnet", "birefnet");
        let mut wasm_a = make_plan("gen-wasm-a", "plugin-alpha");
        let mut wasm_b = make_plan("gen-wasm-b", "plugin-beta");

        let strassen_exec = crate::native_executor::NativeExecutor::Strassen(strassen_bin.clone());
        let wasm_exec_a = crate::native_executor::NativeExecutor::StrassenWasm {
            binary: strassen_bin.clone(),
            multi_call: false,
            wasm_module: dir.path().join("alpha.wasm"),
            wasm_sha256: "aaaa".into(),
            uses_custom_gpu_kernels: false,
        };
        let wasm_exec_b = crate::native_executor::NativeExecutor::StrassenWasm {
            binary: strassen_bin.clone(),
            multi_call: false,
            wasm_module: dir.path().join("beta.wasm"),
            wasm_sha256: "bbbb".into(),
            uses_custom_gpu_kernels: false,
        };
        let multi_call_exec =
            crate::native_executor::NativeExecutor::StrassenMultiCall(strassen_bin);
        let mut flux_unified = make_plan("gen-flux2-unified", "flux-2");
        flux_unified
            .bind_native_executor(Some(&multi_call_exec))
            .unwrap();

        fibo.bind_native_executor(Some(&strassen_exec)).unwrap();
        flux.bind_native_executor(Some(&strassen_exec)).unwrap();
        birefnet.bind_native_executor(Some(&strassen_exec)).unwrap();
        wasm_a.bind_native_executor(Some(&wasm_exec_a)).unwrap();
        wasm_b.bind_native_executor(Some(&wasm_exec_b)).unwrap();

        // All built-in Strassen model families share ONE unified executor pool key per lane!
        assert_eq!(fibo.executor, flux.executor);
        assert_eq!(fibo.executor, birefnet.executor);
        assert!(fibo.executor.starts_with("env-strassen-"));
        // Unified multi-call `cozy __gpu_worker` uses a distinct `:multi_call` key from standalone.
        assert!(
            flux_unified
                .executor_binary
                .as_deref()
                .is_some_and(|k| k.ends_with(":multi_call"))
        );
        assert_ne!(flux_unified.executor_binary, fibo.executor_binary);
        assert_ne!(flux_unified.executor, fibo.executor);
        assert!(flux_unified.executor.starts_with("env-strassen-"));
        // Distinct constructions remain distinct!
        assert_ne!(fibo.construction, flux.construction);

        // Sandboxed `.wasm` plugins stay isolated per app!
        assert_ne!(wasm_a.executor, wasm_b.executor);
        assert_ne!(wasm_a.executor, fibo.executor);
        assert!(wasm_a.executor_binary.is_none());

        // Round-trip through `Plan::of` preserves the unified Strassen key!
        let prep = Preparation {
            actor: "actor".into(),
            id: fibo.id.clone(),
            installation: fibo.installation.clone(),
            document: serde_json::to_vec(&fibo).unwrap(),
        };
        let restored = Plan::of(&prep).unwrap();
        assert_eq!(restored.executor, fibo.executor);
        // The journal has none of this start's names. They're made again as it's read.
        let journaled = Preparation { actor: "actor".into(), id: wasm_a.id.clone(), installation: wasm_a.installation.clone(), document: serde_json::to_vec(&wasm_a).unwrap() };
        let read = Plan::of(&journaled).unwrap();
        assert_eq!((&read.construction, &read.executor), (&construction(&wasm_a.generation, &wasm_a.slots, 1).unwrap(), &wasm_a.executor));
        let document = String::from_utf8(journaled.document).unwrap();
        assert!(!document.contains(&read.construction) && !document.contains(&read.executor));
        assert_eq!(restored.executor_binary, fibo.executor_binary);
    }
}

fn check_insufficient_gpus(
    wanted: u32,
    serving: usize,
    total_devices: usize,
    has_out_of_service: bool,
) -> Option<String> {
    if wanted == 0 || (wanted as usize) <= serving {
        return None;
    }
    if has_out_of_service && (wanted as usize) <= total_devices {
        return None;
    }
    let effective = if has_out_of_service { total_devices } else { serving };
    let have = match effective {
        0 => "no GPUs in service".to_owned(),
        1 => "1 GPU in service".to_owned(),
        n => format!("{n} GPUs in service"),
    };
    let need = if wanted == 1 { "1 GPU".to_owned() } else { format!("{wanted} GPUs") };
    Some(format!(
        "This machine has {have}, and this run asked for {need}. Lower --gpus or run on a machine with more GPUs."
    ))
}

#[cfg(test)]
pub(crate) mod test_helpers {
    use super::*;
    use std::io::Write as _;
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;

    const MOCK_RUNTIME_ENTRYPOINT_TEST: &str =
        "gpu_service::test_helpers::mock_gpu_worker_entrypoint";
    const MOCK_RUNTIME_CONFIG_ARG: &str = "--cozy-mock-runtime-config";

    #[derive(Clone, Debug, Serialize, Deserialize)]
    struct MockRuntimeConfig {
        multi_lane: u32,
        parallel_capabilities: Vec<executor_api::ParallelCapability>,
        argv_log: Option<PathBuf>,
        require_worker_incarnation: bool,
        emit_stderr_marker: bool,
    }

    fn absolutize(path: &Path) -> PathBuf {
        if path.is_absolute() {
            path.to_path_buf()
        } else {
            std::env::current_dir().map_or_else(|_| path.to_path_buf(), |cwd| cwd.join(path))
        }
    }

    fn shell_single_quote(s: &str) -> String {
        format!("'{}'", s.replace('\'', r"'\''"))
    }

    fn write_mock_gpu_worker_launcher(
        dir: &Path,
        name: &str,
        config: &MockRuntimeConfig,
    ) -> PathBuf {
        let path = dir.join(name);
        let config_path = dir.join(format!(".{name}.mock-runtime.json"));
        let config_bytes = serde_json::to_vec(config).expect("serialize mock gpu-worker config");
        fs::write(&config_path, &config_bytes).expect("write mock gpu-worker config");
        let config_path_abs =
            fs::canonicalize(&config_path).unwrap_or_else(|_| absolutize(&config_path));
        let config_digest = tensorfs::sha256::hex_digest(&config_bytes);
        let exe = std::env::current_exe().expect("current_exe for mock gpu-worker");
        let exe = fs::canonicalize(&exe).unwrap_or(exe);
        let script = format!(
            "#!/bin/sh\n# config: {config_digest}\nexec {} --exact --nocapture --test-threads=1 -- {MOCK_RUNTIME_ENTRYPOINT_TEST} {MOCK_RUNTIME_CONFIG_ARG} {} \"$@\"\n",
            shell_single_quote(&exe.to_string_lossy()),
            shell_single_quote(&config_path_abs.to_string_lossy()),
        );
        fs::write(&path, script).expect("write mock gpu-worker launcher");
        #[cfg(unix)]
        {
            let mut perms = fs::metadata(&path).unwrap().permissions();
            perms.set_mode(0o755);
            fs::set_permissions(&path, perms).expect("chmod +x mock gpu-worker launcher");
        }
        path
    }

    pub(crate) fn write_mock_gpu_worker(dir: &Path, name: &str, multi_lane: u32) -> PathBuf {
        write_mock_gpu_worker_with_caps(dir, name, multi_lane, "[]")
    }

    pub(crate) fn write_mock_gpu_worker_with_caps(
        dir: &Path,
        name: &str,
        multi_lane: u32,
        parallel_caps_json: &str,
    ) -> PathBuf {
        let parallel_capabilities: Vec<executor_api::ParallelCapability> =
            serde_json::from_str(parallel_caps_json).expect("parse mock parallel_capabilities");
        write_mock_gpu_worker_launcher(
            dir,
            name,
            &MockRuntimeConfig {
                multi_lane,
                parallel_capabilities,
                argv_log: None,
                require_worker_incarnation: false,
                emit_stderr_marker: true,
            },
        )
    }

    pub(super) fn write_mock_gpu_worker_recording_argv(
        dir: &Path,
        name: &str,
        argv_log_path: &Path,
    ) -> PathBuf {
        write_mock_gpu_worker_launcher(
            dir,
            name,
            &MockRuntimeConfig {
                multi_lane: 1,
                parallel_capabilities: Vec::new(),
                argv_log: Some(absolutize(argv_log_path)),
                require_worker_incarnation: true,
                emit_stderr_marker: false,
            },
        )
    }

    fn serve_mock_runtime_conn(
        stream: &mut platform::ipc::LocalStream,
        config: &MockRuntimeConfig,
        worker_incarnation: u64,
    ) {
        use executor_api::{Frame, Hello, SEALED_ENV_NAMES, read_frame, write_frame};

        while let Ok(Some(raw)) = read_frame(&mut *stream) {
            let Ok(cmd) = serde_json::from_slice::<serde_json::Value>(&raw) else {
                break;
            };
            let name = cmd
                .get("cmd")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default();
            let reply = match name {
                "hello" => {
                    let pid = std::process::id();
                    #[cfg(unix)]
                    let ppid = std::os::unix::process::parent_id();
                    #[cfg(not(unix))]
                    let ppid = platform::process::parent_of(pid).unwrap_or(0);
                    #[cfg(unix)]
                    let pgid =
                        u32::try_from(rustix::process::getpgrp().as_raw_pid()).unwrap_or(pid);
                    #[cfg(not(unix))]
                    let pgid = pid;
                    let sealed: BTreeMap<String, String> = SEALED_ENV_NAMES
                        .iter()
                        .map(|&key| (key.to_owned(), std::env::var(key).unwrap_or_default()))
                        .collect();
                    Some(Frame {
                        reply: "hello".into(),
                        ok: true,
                        hello: Hello {
                            pid,
                            ppid,
                            pgid,
                            runtime_version: "gpu-worker/0.29.0-test".into(),
                            tensorfs_version: "0.28.0".into(),
                            sealed,
                            previews: 1,
                            releases: 1,
                            option_b_worker: config.multi_lane,
                            parallel_capabilities: config.parallel_capabilities.clone(),
                            worker_incarnation,
                            ..Hello::default()
                        },
                        ..Frame::default()
                    })
                }
                "start" => Some(Frame {
                    reply: "start".into(),
                    ok: true,
                    quiescent: true,
                    ..Frame::default()
                }),
                "load" | "map" => Some(Frame {
                    reply: name.to_owned(),
                    ok: true,
                    quiescent: true,
                    resident_models: Some(Vec::new()),
                    ..Frame::default()
                }),
                "cancel" | "release" | "preview" => None,
                other => Some(Frame {
                    reply: other.to_owned(),
                    ok: false,
                    code: "unsupported".into(),
                    detail: other.to_owned(),
                    ..Frame::default()
                }),
            };
            if let Some(frame) = reply {
                if write_frame(&mut *stream, &frame).is_err() {
                    break;
                }
            }
        }
    }

    fn run_mock_gpu_worker(config_path: &Path, forwarded_args: &[String]) -> Result<(), String> {
        let config_bytes = fs::read(config_path).map_err(|err| {
            format!("mock gpu-worker failed to read config {}: {err}", config_path.display())
        })?;
        let config: MockRuntimeConfig = serde_json::from_slice(&config_bytes).map_err(|err| {
            format!("mock gpu-worker failed to parse config {}: {err}", config_path.display())
        })?;
        if config.emit_stderr_marker {
            let _ = writeln!(io::stderr(), "mock-node-daemon-stderr-marker");
            let _ = io::stderr().flush();
        }
        if let Some(argv_log) = &config.argv_log {
            let mut fh = fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(argv_log)
                .map_err(|err| {
                    format!("mock gpu-worker failed to open argv log {}: {err}", argv_log.display())
                })?;
            let line = serde_json::to_string(forwarded_args)
                .map_err(|err| format!("mock gpu-worker failed to serialize argv: {err}"))?;
            writeln!(fh, "{line}").and_then(|()| fh.flush()).map_err(|err| {
                format!("mock gpu-worker failed to write argv log {}: {err}", argv_log.display())
            })?;
        }

        let mut endpoint: Option<&str> = None;
        let mut worker_inc: u64 = 0;
        for (i, arg) in forwarded_args.iter().enumerate() {
            if (arg == "--connect" || arg == "--socket") && i + 1 < forwarded_args.len() {
                endpoint = Some(forwarded_args[i + 1].as_str());
            } else if arg == "--worker-incarnation" && i + 1 < forwarded_args.len() {
                worker_inc = forwarded_args[i + 1].parse::<u64>().map_err(|_| {
                    format!("missing endpoint or invalid --worker-incarnation: {forwarded_args:?}")
                })?;
            }
        }

        let endpoint = endpoint.ok_or_else(|| {
            format!("missing endpoint or invalid --worker-incarnation: {forwarded_args:?}")
        })?;
        if config.require_worker_incarnation && worker_inc < 1 {
            return Err(format!(
                "missing endpoint or invalid --worker-incarnation: {forwarded_args:?}"
            ));
        }

        let mut stream = platform::ipc::LocalStream::connect(Path::new(endpoint))
            .map_err(|err| format!("mock gpu-worker connect({endpoint}) failed: {err}"))?;
        serve_mock_runtime_conn(&mut stream, &config, worker_inc);
        Ok(())
    }

    #[test]
    fn mock_gpu_worker_entrypoint() {
        let args: Vec<std::ffi::OsString> = std::env::args_os().collect();
        let Some(pos) = args
            .iter()
            .position(|a| a.as_os_str() == std::ffi::OsStr::new(MOCK_RUNTIME_CONFIG_ARG))
        else {
            return;
        };
        let Some(config_path) = args.get(pos + 1).map(PathBuf::from) else {
            let _ = writeln!(io::stderr(), "missing config path after {MOCK_RUNTIME_CONFIG_ARG}");
            std::process::exit(2);
        };
        let forwarded_args: Vec<String> = args[pos + 2..]
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        match run_mock_gpu_worker(&config_path, &forwarded_args) {
            Ok(()) => std::process::exit(0),
            Err(err) => {
                let _ = writeln!(io::stderr(), "{err}");
                std::process::exit(2);
            }
        }
    }
}

#[cfg(test)]
mod option_b_pool_tests {
    use super::*;
    use super::test_helpers::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn a_failure_names_a_lora_as_the_run_did() {
        let mut plan = Plan::weightless("generation", "application", "generate", 1);
        plan.slots = vec![PlanSlot {
            binding: Binding::default(),
            lane: String::new(),
            precision: String::new(),
            selected_encoded_bytes: 0,
            on_demand: false,
            adapted: Some(Adapted {
                model: "org/base".into(),
                adapters: vec![Applied { model: "org/lora@1.0".into(), strength: 1.0, components: vec![], layers: 1 }],
            }),
            view: Some(crate::adapter::Recipe {
                base: "sha256:aa".into(),
                selections: vec![crate::adapter::Chosen {
                    checkpoint: "sha256:bb".into(),
                    component: String::new(),
                    source_component: String::new(),
                    strength: 1.0,
                    runs: vec![],
                }],
            }),
        }];
        assert_eq!(plan.named("merging LoRA sha256:bb into dit:x failed"), "merging LoRA org/lora@1.0 into dit:x failed");
    }

    #[test]
    fn loading_models_stage_reports_count_size_and_gpu_lane() {
        let slot = |bytes: u64, on_demand: bool| PlanSlot {
            binding: Binding::default(),
            lane: String::new(),
            precision: String::new(),
            selected_encoded_bytes: bytes,
            on_demand,
            adapted: None,
            view: None,
        };
        assert_eq!(loading_models_stage(&[], 0, 1), "loading the models");
        assert_eq!(
            loading_models_stage(&[slot(12_400_000_000, false)], 0, 1),
            "loading 1 model (12.4GB) on GPU 0"
        );
        assert_eq!(
            loading_models_stage(
                &[slot(16_000_000_000, false), slot(8_500_000_000, false), slot(4_000_000_000, true)],
                1,
                1
            ),
            "loading 2 models (24.5GB) on GPU 1"
        );
        assert_eq!(
            loading_models_stage(&[slot(10_000_000_000, false), slot(14_500_000_000, false)], 0, 2),
            "loading 2 models (24.5GB) on 2 GPUs"
        );
        assert_eq!(
            loading_models_stage(&[slot(450_000_000, false)], 0, 0),
            "loading 1 model (450MB)"
        );
        assert_eq!(
            loading_models_stage(&[slot(0, false), slot(0, false)], 0, 1),
            "loading 2 models on GPU 0"
        );
        // When all slots are on-demand, count all declared slots instead of falling back to 0.
        assert_eq!(
            loading_models_stage(&[slot(2_500_000_000, true)], 0, 1),
            "loading 1 model (2.5GB) on GPU 0"
        );

        let named_slot = |model: &str, package: &str, bytes: u64, on_demand: bool| PlanSlot {
            binding: Binding {
                model: model.into(),
                package: package.into(),
                ..Binding::default()
            },
            lane: String::new(),
            precision: String::new(),
            selected_encoded_bytes: bytes,
            on_demand,
            adapted: None,
            view: None,
        };
        assert_eq!(
            loading_models_stage(
                &[named_slot("minimax/minimax-h3-image@0.2.0", "_/minimax-h3-image", 24_500_000_000, false)],
                0,
                1
            ),
            "loading minimax-h3-image (24.5GB) on GPU 0"
        );
        // Duplicate slots sharing one checkpoint model deduplicate to a single model name.
        assert_eq!(
            loading_models_stage(
                &[
                    named_slot("minimax/minimax-h3-image@0.2.0", "", 18_000_000_000, false),
                    named_slot("minimax/minimax-h3-image@0.2.0", "", 6_500_000_000, false),
                ],
                0,
                1
            ),
            "loading minimax-h3-image (24.5GB) on GPU 0"
        );
        assert_eq!(
            loading_models_stage(
                &[
                    named_slot("minimax/minimax-h3-image@0.2.0", "", 16_000_000_000, false),
                    named_slot("qwen/qwen3-vl-8b@0.1.0", "", 8_500_000_000, false),
                ],
                1,
                1
            ),
            "loading minimax-h3-image, qwen3-vl-8b (24.5GB) on GPU 1"
        );
        assert_eq!(
            loading_models_stage(
                &[
                    named_slot("qwen/qwen-4-35b-a3b@0.1.0", "", 10_000_000_000, false),
                    named_slot("bfl/flux-2@0.1.0", "", 8_000_000_000, false),
                    named_slot("ideogram/ideogram-4-6@0.1.0", "", 6_500_000_000, false),
                ],
                0,
                2
            ),
            "loading qwen-4-35b-a3b + 2 models (24.5GB) on 2 GPUs"
        );
        // Ephemeral adapter view hashes fall back to the binding's package name.
        assert_eq!(
            loading_models_stage(
                &[named_slot(
                    "view-dcd539990130c96efbc3ad6ec93f849460aa4739@0.1.2",
                    "_/ideogram-4-6",
                    12_400_000_000,
                    false
                )],
                0,
                1
            ),
            "loading ideogram-4-6 (12.4GB) on GPU 0"
        );
        assert_eq!(
            loading_models_stage(
                &[named_slot("qwen/qwen-4-35b-a3b@0.1.0", "", 450_000_000, false)],
                0,
                0
            ),
            "loading qwen-4-35b-a3b (450MB)"
        );
    }

    #[test]
    fn selected_bytes_excludes_cpu_resident_ple_tensors() {
        use tensorfs::format::{Body, Component, Dtype, Header, Location, Tensor};

        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::shared(dir.path()).expect("open store");
        let chunk = store.put_bytes(&vec![0u8; 16384]).expect("put chunk");
        let header = Header::new(
            vec![chunk],
            None,
            vec![Component {
                name: "model".into(),
                tensors: vec![
                    Tensor {
                        key: "blk.0.attn_q.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![1024],
                        body: Body::Data(Location { chunk: 0, offset: 0, length: 2048 }),
                    },
                    Tensor {
                        key: "per_layer_token_embd.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![4096],
                        body: Body::Data(Location { chunk: 0, offset: 4096, length: 8192 }),
                    },
                    Tensor {
                        key: "per_layer_token_embd.scale".into(),
                        dtype: Dtype::F32,
                        shape: vec![1],
                        body: Body::Data(Location { chunk: 0, offset: 12288, length: 4 }),
                    },
                ],
                ..Component::default()
            }],
            Default::default(),
        )
        .expect("header");
        let manifest = store
            .put_bytes(&header.to_cbor().expect("cbor"))
            .expect("put header")
            .id();

        let (gpu_encoded, _) =
            selected_bytes(&store, &manifest, &["model".to_owned()]).expect("selected_bytes");
        assert_eq!(
            gpu_encoded, 2048,
            "selected_bytes must exclude CPU-resident PLE tensors from GPU weight estimate"
        );
    }

    fn make_strassen_plan(held: &HeldGeneration, binary: &Path, degree: u32) -> Plan {
        let mut plan = Plan {
            id: format!("plan-deg-{degree}"),
            construction: format!("gpu-h3-deg-{degree}"),
            executor: String::new(),
            executor_binary: None,
            installation: "h3".into(),
            generation: held.record.identity.clone(),
            entrypoint: "upscale".into(),
            slots: vec![PlanSlot {
                binding: Binding {
                    application: held.record.application.clone(),
                    snapshot: "sha256:h3-slot".into(),
                    ..Binding::default()
                },
                lane: "bf16".into(),
                precision: "bf16".into(),
                selected_encoded_bytes: 1024,
                on_demand: false,
                adapted: None,
                view: None,
            }],
            sources: vec![],
            unbound: BTreeMap::new(),
            degree,
        };
        plan.bind_native_executor(Some(&crate::native_executor::NativeExecutor::Strassen(
            binary.to_path_buf(),
        )))
        .unwrap();
        plan
    }

    #[test]
    fn sticky_cuda_fault_classifier_and_reply_detection() {
        for msg in [
            "cuStreamSynchronize failed: CUDA_ERROR_ILLEGAL_ADDRESS (CUresult 700) — GPU illegal memory access",
            "cuLaunchKernel failed: CUDA_ERROR_ILLEGAL_INSTRUCTION (CUresult 715)",
            "cuCtxSynchronize failed: CUDA_ERROR_MISALIGNED_ADDRESS (CUresult 716)",
            "cuLaunchKernel failed: CUDA_ERROR_INVALID_ADDRESS_SPACE (CUresult 717)",
            "cuLaunchKernel failed: CUDA_ERROR_HARDWARE_STACK_ERROR (CUresult 714)",
            "cuStreamSynchronize failed: CUDA_ERROR_LAUNCH_TIMEOUT (CUresult 702)",
            "cuLaunchKernel failed: CUDA_ERROR_LAUNCH_FAILED (CUresult 719)",
            "cuMemcpyDtoH failed: CUDA_ERROR_ECC_UNCORRECTABLE (CUresult 214)",
            "cuCtxSetCurrent failed: CUDA_ERROR_CONTEXT_IS_DESTROYED (CUresult 709)",
            "cudaErrorContextIsDestroyed: context invalidated",
            "cuStreamSynchronize failed: CUDA_ERROR_UNKNOWN (CUresult 999)",
            "GPU hit ECC uncorrectable error",
            "CUDA error: an illegal memory access was encountered",
            "NVRM: Xid (PCI:0000:01:00): 31, pid=9876",
            "GPU Xid 79: fallen off the bus",
            "cuda_context_poisoned",
        ] {
            assert!(is_sticky_cuda_fault(msg), "expected sticky fault for: {msg}");
        }

        for msg in [
            "",
            "cuMemAlloc_v2 failed: CUDA_ERROR_OUT_OF_MEMORY (CUresult 2) — GPU ran out of VRAM",
            "CUDA_ERROR_INVALID_VALUE (CUresult 1)",
            "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES (CUresult 701)",
            "CUresult 7000 is not sticky",
            "prompt mentions iron oxide and hydrogen peroxide",
            "rendered 700x700 image with seed=999",
            "HTTP 214 Transformation Applied",
            "request xid=42 failed validation",
            "transaction xid 7 aborted",
        ] {
            assert!(
                !is_sticky_cuda_fault(msg),
                "non-sticky/innocent string must NOT match: {msg}"
            );
        }

        // Reply frame checks:
        let poisoned_code_reply = Frame {
            reply: "invoke".into(),
            ok: true,
            quiescent: true,
            outcome: Some(executor_api::Outcome {
                terminal: "failed".into(),
                origin: "runtime".into(),
                code: CUDA_CONTEXT_POISONED_CODE.into(),
                message: "verbatim fault".into(),
                traceback: String::new(),
                paused_checkpoint: None,
            }),
            ..Frame::default()
        };
        assert!(is_reply_cuda_poisoned(&poisoned_code_reply));

        let raw_illegal_reply = Frame {
            reply: "invoke".into(),
            ok: true,
            quiescent: true,
            outcome: Some(executor_api::Outcome {
                terminal: "failed".into(),
                origin: "runtime".into(),
                code: "execution_failed".into(),
                message: "flux-2 execution failed: CUDA_ERROR_ILLEGAL_ADDRESS (CUresult 700)".into(),
                traceback: String::new(),
                paused_checkpoint: None,
            }),
            ..Frame::default()
        };
        assert!(is_reply_cuda_poisoned(&raw_illegal_reply));

        let oom_reply = Frame {
            reply: "invoke".into(),
            ok: true,
            quiescent: true,
            outcome: Some(executor_api::Outcome {
                terminal: "failed".into(),
                origin: "runtime".into(),
                code: "device_out_of_memory".into(),
                message: "cuMemAlloc_v2 failed: CUDA_ERROR_OUT_OF_MEMORY (CUresult 2)".into(),
                traceback: String::new(),
                paused_checkpoint: None,
            }),
            ..Frame::default()
        };
        assert!(!is_reply_cuda_poisoned(&oom_reply));

        let sidecar_te_reply = Frame {
            reply: "invoke".into(),
            ok: true,
            quiescent: true,
            outcome: Some(executor_api::Outcome {
                terminal: "failed".into(),
                origin: "runtime".into(),
                code: "text_encoder_failed".into(),
                message: "text encoder failed: CUDA_ERROR_ILLEGAL_ADDRESS (CUresult 700)".into(),
                traceback: String::new(),
                paused_checkpoint: None,
            }),
            ..Frame::default()
        };
        assert!(!is_reply_cuda_poisoned(&sidecar_te_reply));

        // Multi-tenant DoS guard: `invalid_input` / `invalid_request` echoing sticky CUDA text
        // MUST NOT poison the daemon!
        let invalid_input_reply = Frame {
            reply: "invoke".into(),
            ok: true,
            quiescent: true,
            outcome: Some(executor_api::Outcome {
                terminal: "refused".into(),
                origin: "request".into(),
                code: "invalid_input".into(),
                message: "bad prompt: CUDA_ERROR_ILLEGAL_ADDRESS (CUresult 700)".into(),
                traceback: String::new(),
                paused_checkpoint: None,
            }),
            ..Frame::default()
        };
        assert!(!is_reply_cuda_poisoned(&invalid_input_reply));
    }


    #[test]
    fn check_insufficient_gpus_refuses_explicit_count_above_serving_width() {
        assert_eq!(check_insufficient_gpus(0, 0, 0, false), None);
        assert_eq!(check_insufficient_gpus(0, 1, 1, false), None);
        assert_eq!(check_insufficient_gpus(1, 1, 1, false), None);
        assert_eq!(check_insufficient_gpus(2, 2, 2, false), None);
        assert_eq!(check_insufficient_gpus(2, 8, 8, false), None);

        let one_gpu_msg = check_insufficient_gpus(2, 1, 1, false).expect("2 > 1 must refuse");
        assert!(one_gpu_msg.contains("1 GPU in service"));
        assert!(one_gpu_msg.contains("2 GPUs"));

        let cpu_msg = check_insufficient_gpus(1, 0, 0, false).expect("1 > 0 must refuse");
        assert!(cpu_msg.contains("no GPUs in service"));
        assert!(cpu_msg.contains("1 GPU"));

        // Transient unsettled out-of-service GPU fault on a 2-GPU host must NOT be misclassified
        // as permanent `insufficient_gpus` for `--gpus 2`; it waits to recover or settle to `gpu_lost`.
        assert_eq!(check_insufficient_gpus(2, 1, 2, true), None);
        // Asking for more GPUs than hardware devices (4 > 2) still refuses cleanly even with a fault.
        let over_hw = check_insufficient_gpus(4, 1, 2, true).expect("4 > 2 devices must refuse");
        assert!(over_hw.contains("2 GPUs in service"));
        assert!(over_hw.contains("4 GPUs"));
    }

    #[test]
    fn wasm_custom_gpu_kernel_routing_and_vram_accounting() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cozy_bin = dir.path().join("cozy");
        fs::write(&cozy_bin, b"#!/bin/sh\n").expect("write cozy");

        let pure_wasm = crate::native_executor::NativeExecutor::StrassenWasm {
            binary: cozy_bin.clone(),
            multi_call: true,
            wasm_module: dir.path().join("pure.wasm"),
            wasm_sha256: "a".repeat(64),
            uses_custom_gpu_kernels: false,
        };
        let custom_gpu_wasm = crate::native_executor::NativeExecutor::StrassenWasm {
            binary: cozy_bin.clone(),
            multi_call: true,
            wasm_module: dir.path().join("custom.wasm"),
            wasm_sha256: "b".repeat(64),
            uses_custom_gpu_kernels: true,
        };
        // VRAM budget accounting: pure-Strassen `.wasm` adds 0 extra VRAM; isolated
        // custom-GPU-kernel worker accounts for +400 MiB base CUDA/Metal context overhead.
        let plan = Plan {
            id: "plan-wasm-test".into(),
            construction: "c-wasm".into(),
            executor: "env-wasm".into(),
            executor_binary: None,
            installation: "inst-wasm".into(),
            generation: "gen-wasm".into(),
            entrypoint: "run".into(),
            slots: vec![PlanSlot {
                binding: Binding {
                    application: "acme:pkg".into(),
                    package_interface: String::new(),
                    model_binding_path: "run.models.m".into(),
                    model_parameter_name: "m".into(),
                    components: vec!["transformer".into()],
                    store: String::new(),
                    snapshot: "sha256:1111".into(),
                    tree: None,
                    package: "acme/pkg".into(),
                    model: "acme/model@1.0".into(),
                    view: None,
                    homes: BTreeMap::new(),
                },
                lane: "bf16".into(),
                precision: "bf16".into(),
                selected_encoded_bytes: 2 * 1024 * 1024 * 1024,
                on_demand: false,
                adapted: None,
                view: None,
            }],
            sources: vec![],
            unbound: BTreeMap::new(),
            degree: 1,
        };
        let model_bytes = plan_gpu_bytes(&plan);
        assert_eq!(model_bytes, 2 * 1024 * 1024 * 1024);
        assert_eq!(
            plan_gpu_bytes_for_executor(&plan, Some(&pure_wasm)),
            model_bytes,
            "pure-Strassen .wasm must incur 0 extra VRAM overhead"
        );
        assert_eq!(
            plan_gpu_bytes_for_executor(&plan, Some(&custom_gpu_wasm)),
            model_bytes + ISOLATED_WASM_GPU_WORKER_CONTEXT_BYTES,
            "isolated custom-GPU-kernel worker must account for +400 MiB context overhead"
        );
    }

    /// A stop waits for whoever has the store, and a process stuck in the kernel may never exit.
    #[test]
    fn a_stuck_process_keeps_its_gpu_and_not_the_store() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::storage::open(&dir.path().join("store")).unwrap();
        let mut cfg: GpuConfig = serde_json::from_value(serde_json::json!({ "devices": "0" })).unwrap();
        cfg.inventory = vec![crate::machine::receipt::Gpu { device_index: 0, device_name: "Mock GPU 0".into(), device_uuid: "GPU-stuck-0".into(), driver_version: "570.0".into(), memory_bytes: 24 << 30, pci_bus_id: "0000:01:00.0".into(), compute_cap: "8.9".into(), memory_class: "discrete".into() }];
        let pool = Pool::new(&dir.path().join("pool"), cfg, store.clone()).unwrap();
        let mut process = std::process::Command::new("sleep").arg("60").spawn().unwrap();
        let pid = process.id();
        let exact = Exact::open(&Birth::of(pid).unwrap()).unwrap().unwrap();
        pool.tenants.lock().unwrap().insert(pid, Tenant { plan: "p".into(), start: 0, width: 1, exact });
        let stuck = platform::contain::Stuck { pid, command: "sleep".into(), wchan: String::new(), since_unix_ms: 0, resident_bytes: 0 };
        let waiting = std::thread::spawn({ let pool = pool.clone(); move || pool.lose(stuck) });
        while pool.lost().is_empty() && !waiting.is_finished() {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(pool.lost().contains_key(&pid));
        pool.stop().unwrap();
        let release = store.owner_release();
        drop((pool, store));
        let until = Instant::now() + std::time::Duration::from_secs(10);
        while !release.is_released() && Instant::now() < until {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let (released, still_stuck) = (release.is_released(), !waiting.is_finished());
        process.kill().unwrap();
        process.wait().unwrap();
        waiting.join().unwrap();
        assert!(released && still_stuck, "released: {released}, still stuck: {still_stuck}");
    }

    #[test]
    fn a_disk_stall_reaches_the_same_run_id_in_each_scope() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Arc::new(Store::shared(dir.path().join("store")).expect("store"));
        let mut cfg: GpuConfig =
            serde_json::from_value(serde_json::json!({ "devices": "0" })).expect("gpu config");
        cfg.inventory = vec![crate::machine::receipt::Gpu {
            device_index: 0,
            device_name: "Mock GPU".into(),
            device_uuid: "GPU-disk-0".into(),
            driver_version: "570.0".into(),
            memory_bytes: 24 << 30,
            pci_bus_id: "0000:01:00.0".into(),
            compute_cap: "8.9".into(),
            memory_class: "discrete".into(),
        }];
        let pool = Pool::new(&dir.path().join("pool"), cfg, store.clone()).expect("pool");
        let engine = Engine::open_with_options(
            &dir.path().join("exec"),
            store,
            false,
            api::config::EncryptObjects::Ephemeral,
            false,
            crate::sealed_vault::no_swap,
        )
        .expect("engine");
        pool.wake_on_freed(&engine);
        let vault = engine.sealed_vault().expect("sealed vault");
        vault.unlock_scope("project:disk-a", [0x41; 32], "actor-a").unwrap();
        vault.unlock_scope("project:disk-b", [0x42; 32], "actor-b").unwrap();

        let accept_in = |scope: &str, actor: &str, req_id: &str| {
            crate::sealed_vault::within_scope(scope.into(), || {
                let accepting = crate::journal::Accepting {
                    id: req_id,
                    digest: &format!("sha256:{req_id}"),
                    invocation: crate::journal::Invocation {
                        package: "org/a".into(),
                        entrypoint: "generate".into(),
                        ..Default::default()
                    },
                    objects: &[],
                    spec: b"{}",
                };
                engine
                    .accept_runs(actor, vec![accepting], false)
                    .unwrap()
                    .into_iter()
                    .next()
                    .unwrap()
                    .unwrap()
                    .0
            })
        };

        let rec_a = accept_in("project:disk-a", "actor-a", "req-disk-a");
        let rec_b = accept_in("project:disk-b", "actor-b", "req-disk-b");
        assert_eq!(rec_a.id, rec_b.id, "both scopes start AUTOINCREMENT at 1");

        let key_a = RunKey::new(Some("project:disk-a".into()), &rec_a.id);
        let key_b = RunKey::new(Some("project:disk-b".into()), &rec_b.id);
        let call_a = pool.running.start(key_a, None);
        let call_b = pool.running.start(key_b.clone(), None);

        assert_eq!(pool.running.lock().unwrap().len(), 2);

        // Trigger a disk stall with no ambient vault scope: BOTH scopes' run "1" must receive it.
        pool.disk_stalled(&crate::disk::Stall {
            device: "nvme0n1".into(),
            seconds: 12.5,
            in_flight: 8,
        });
        for (scope, id) in [("project:disk-a", &rec_a.id), ("project:disk-b", &rec_b.id)] {
            let logs = crate::sealed_vault::within_scope(scope.into(), || {
                engine.logs(id).unwrap()
            });
            assert!(
                logs.iter().any(|entry| String::from_utf8_lossy(&entry.product).contains("nvme0n1")),
                "scope {scope} run {id} must receive disk stall warning, got {logs:?}"
            );
        }

        // One's end leaves the other running.
        drop(call_a);
        assert_eq!(pool.running.lock().unwrap().keys().collect::<Vec<_>>(), [&key_b]);
        drop(call_b);
        assert!(pool.running.lock().unwrap().is_empty());

        pool.stop().expect("stop pool");
    }

    #[test]
    fn option_b_hello_probe_unlocks_advertised_ulysses_degrees_and_caps_unadvertised() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Arc::new(Store::shared(dir.path().join("store")).expect("store"));
        let cfg_2gpu: GpuConfig =
            serde_json::from_value(serde_json::json!({ "devices": "0,1" })).expect("2-gpu config");
        let pool = Pool::new(&dir.path().join("pool"), cfg_2gpu, store).expect("pool");

        let ulysses_bin = write_mock_gpu_worker_with_caps(
            dir.path(),
            "mock-option-b-ulysses",
            1,
            r#"[{"family": "minimax-h3", "entrypoints": ["generate", "fl2va_segment", "ref2va_segment", "regenerate_shot"], "supported_degrees": [1, 2, 4, 7, 8]}]"#,
        );
        let no_nccl_bin = write_mock_gpu_worker_with_caps(dir.path(), "mock-option-b-no-nccl", 1, "[]");
        let legacy_bin = write_mock_gpu_worker_with_caps(
            dir.path(),
            "mock-legacy-no-option-b",
            0,
            r#"[{"family": "minimax-h3", "entrypoints": ["generate"], "supported_degrees": [1, 2, 4]}]"#,
        );

        let h3_builtin =
            api::builtins::find_by_application("h3:app").expect("minimax-h3 builtin");
        let gens_dir = dir.path().join("gens");

        let publish_h3 = |id: &str, bin: &PathBuf| {
            crate::published::publish_native_generation(
                &gens_dir,
                id,
                "_/minimax-h3",
                "0.17.0",
                &h3_builtin.interface_value(),
                "sha256:h3",
                &crate::native_executor::NativeExecutor::Strassen(bin.clone()),
            )
            .expect("publish h3");
        };
        publish_h3("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", &ulysses_bin);
        publish_h3("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", &no_nccl_bin);
        publish_h3("cccccccccccccccccccccccccccccccc", &legacy_bin);

        let catalog = crate::catalog::Catalog::new(&gens_dir).expect("catalog");
        let held_ulysses = catalog.resolve("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa").unwrap();
        let held_no_nccl = catalog.resolve("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb").unwrap();
        let held_legacy = catalog.resolve("cccccccccccccccccccccccccccccccc").unwrap();

        let generate_entry =
            api::interface::entrypoint(&held_ulysses.record.interface, "generate").unwrap();
        let upscale_entry =
            api::interface::entrypoint(&held_ulysses.record.interface, "upscale").unwrap();

        // 1. Real Option B binary advertising `parallel_capabilities` unlocks `[1, 2]` on 2-GPU host.
        assert!(pool.supports_multi_gpu_for(&held_ulysses.record));
        assert_eq!(pool.widths(generate_entry, &held_ulysses.record, 0), vec![1, 2]);
        assert_eq!(pool.degree_for(generate_entry, Some(&held_ulysses.record), 0), 2);
        assert_eq!(pool.widths(upscale_entry, &held_ulysses.record, 0), vec![1, 2]);
        // Cached (non-probing) read after warm probe preserves `[1, 2]` without respawning.
        assert_eq!(pool.widths_cached(generate_entry, &held_ulysses.record, 0), vec![1, 2]);

        // 2. Option B binary with empty `parallel_capabilities` (non-CUDA / no-NCCL) stays single-GPU `[1]`.
        assert!(pool.supports_multi_gpu_for(&held_no_nccl.record));
        assert_eq!(pool.widths(generate_entry, &held_no_nccl.record, 0), vec![1]);
        assert_eq!(pool.degree_for(generate_entry, Some(&held_no_nccl.record), 0), 1);

        // 3. Legacy binary (`option_b_worker == 0`) fails closed to `false` and `[1]`.
        assert!(!pool.supports_multi_gpu_for(&held_legacy.record));
        assert_eq!(pool.widths(generate_entry, &held_legacy.record, 0), vec![1]);
        assert_eq!(pool.degree_for(generate_entry, Some(&held_legacy.record), 0), 1);

        pool.stop().expect("stop pool");
    }

    #[test]
    fn option_b_hello_probe_unlocks_minimax_h3_upscale_width_and_degree_cold() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Arc::new(Store::shared(dir.path().join("store")).expect("store"));
        let cfg_2gpu: GpuConfig =
            serde_json::from_value(serde_json::json!({ "devices": "0,1" })).expect("2-gpu config");
        let pool = Pool::new(&dir.path().join("pool"), cfg_2gpu, store).expect("pool");

        let ulysses_bin = write_mock_gpu_worker_with_caps(
            dir.path(),
            "mock-option-b-h3-upscale",
            1,
            r#"[{"family": "minimax-h3", "entrypoints": ["generate", "fl2va_segment", "ref2va_segment", "edit", "retake", "upscale", "regenerate_shot", "orbit"], "supported_degrees": [1, 2, 4]}]"#,
        );
        let h3_builtin =
            api::builtins::find_by_application("h3:app").expect("minimax-h3 builtin");
        let gens_dir = dir.path().join("gens");
        crate::published::publish_native_generation(
            &gens_dir,
            "dddddddddddddddddddddddddddddddd",
            "_/minimax-h3",
            "0.17.0",
            &h3_builtin.interface_value(),
            "sha256:h3-upscale",
            &crate::native_executor::NativeExecutor::Strassen(ulysses_bin),
        )
        .expect("publish h3");

        let catalog = crate::catalog::Catalog::new(&gens_dir).expect("catalog");
        let held = catalog.resolve("dddddddddddddddddddddddddddddddd").unwrap();
        let upscale_entry =
            api::interface::entrypoint(&held.record.interface, "upscale").unwrap();

        // Cold-pool `degree_for` and `widths` must both resolve `upscale` directly to 2 GPUs
        // (matching `gpu-worker`'s `#[entrypoint(ranks = [...])]` `Hello::parallel_capabilities`).
        assert_eq!(pool.degree_for(upscale_entry, Some(&held.record), 0), 2);
        assert_eq!(pool.widths(upscale_entry, &held.record, 0), vec![1, 2]);
        assert_eq!(pool.widths_cached(upscale_entry, &held.record, 0), vec![1, 2]);

        pool.stop().expect("stop pool");
    }

    #[test]
    fn worker_spawn_and_respawn_increment_worker_incarnation_argv_and_scheduler() {
        let dir = tempfile::tempdir().expect("tempdir");
        let argv_log = dir.path().join("worker-argv.jsonl");
        let runtime_bin =
            write_mock_gpu_worker_recording_argv(dir.path(), "mock-cozy-inc", &argv_log);
        let store = Arc::new(Store::shared(dir.path().join("store")).expect("store"));
        let pool_root = dir.path().join("pool");
        let make_cfg = || {
            let mut cfg: GpuConfig =
                serde_json::from_value(serde_json::json!({ "devices": "0,1" }))
                    .expect("2-gpu config");
            cfg.inventory = vec![
                crate::machine::receipt::Gpu {
                    device_index: 0,
                    device_name: "Mock GPU 0".into(),
                    device_uuid: "GPU-inc-0".into(),
                    driver_version: "570.0".into(),
                    memory_bytes: 24 << 30,
                    pci_bus_id: "0000:01:00.0".into(),
                    compute_cap: "8.9".into(),
                    memory_class: "discrete".into(),
                },
                crate::machine::receipt::Gpu {
                    device_index: 1,
                    device_name: "Mock GPU 1".into(),
                    device_uuid: "GPU-inc-1".into(),
                    driver_version: "570.0".into(),
                    memory_bytes: 24 << 30,
                    pci_bus_id: "0000:02:00.0".into(),
                    compute_cap: "8.9".into(),
                    memory_class: "discrete".into(),
                },
            ];
            cfg
        };
        let pool = Pool::new(&pool_root, make_cfg(), store.clone()).expect("pool");
        let engine = Engine::open(&dir.path().join("exec"), store.clone()).expect("engine");

        let gens_dir = dir.path().join("gens");
        let h3_builtin =
            api::builtins::find_by_application("h3:app").expect("minimax-h3 builtin");
        let gen_id = "dddddddddddddddddddddddddddddddd";
        crate::published::publish_native_generation(
            &gens_dir,
            gen_id,
            "_/minimax-h3",
            "0.29.0",
            &h3_builtin.interface_value(),
            "sha256:h3-inc",
            &crate::native_executor::NativeExecutor::StrassenMultiCall(runtime_bin.clone()),
        )
        .expect("publish multi-call strassen generation");
        let catalog = crate::catalog::Catalog::new(&gens_dir).unwrap();
        let held = catalog.resolve(gen_id).expect("resolve generation");
        let plan = make_strassen_plan(&held, &runtime_bin, 1);

        let parse_inc_arg = |argv: &[String]| -> u64 {
            let pos = argv
                .iter()
                .position(|a| a == "--worker-incarnation")
                .expect("--worker-incarnation must be present in worker argv");
            argv[pos + 1]
                .parse::<u64>()
                .expect("numeric --worker-incarnation")
        };

        // Spawn & respawn 3 times on GPU lane 0: must pass --worker-incarnation 1 -> 2 -> 3
        // alongside `__gpu_worker`.
        for expected in 1u64..=3 {
            let session = pool
                .spawn_standalone_worker(&engine, &held, &plan, 0, 1, |_, _| Ok(()))
                .expect("spawn strassen worker on lane 0");
            assert_eq!(session.executor.hello.worker_incarnation, expected);
                        session.executor.terminate().expect("terminate lane 0 worker");
        }

        // GPU lane 1 maintains its own independent monotonic incarnation counter (1 -> 2).
        for expected in 1u64..=2 {
            let session = pool
                .spawn_standalone_worker(&engine, &held, &plan, 1, 1, |_, _| Ok(()))
                .expect("spawn strassen worker on lane 1");
            assert_eq!(session.executor.hello.worker_incarnation, expected);
                        session.executor.terminate().expect("terminate lane 1 worker");
        }

        pool.stop().expect("stop pool 1");

        // Reopen Pool against the same pool root: next spawn on lane 0 must get 4
        // (strictly > 3, never resetting to 1 across Engine restarts).
        let reopened = Pool::new(&pool_root, make_cfg(), store).expect("reopen pool");
        let after_restart = reopened
            .spawn_standalone_worker(&engine, &held, &plan, 0, 1, |_, _| Ok(()))
            .expect("spawn after Engine restart");
        assert_eq!(after_restart.executor.hello.worker_incarnation, 4);
                after_restart
            .executor
            .terminate()
            .expect("terminate restarted worker");
        reopened.stop().expect("stop reopened pool");

        let logged: Vec<Vec<String>> = fs::read_to_string(&argv_log)
            .expect("read argv log")
            .lines()
            .map(|line| serde_json::from_str(line).expect("parse argv json"))
            .collect();
        assert_eq!(logged.len(), 6);
        for argv in &logged {
            assert_eq!(
                argv.first().map(String::as_str),
                Some(crate::native_executor::RUNTIME_SUBCOMMAND),
                "multi-call Strassen worker must launch __gpu_worker"
            );
        }
        let observed: Vec<u64> = logged.iter().map(|argv| parse_inc_arg(argv)).collect();
        assert_eq!(
            observed,
            vec![1, 2, 3, 1, 2, 4],
            "expected monotonic --worker-incarnation sequence [lane0: 1,2,3 | lane1: 1,2 | restart lane0: 4]"
        );
    }

    #[test]
    fn worker_incarnations_fail_closed_on_corrupt_json_and_surface_write_errors() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();

        // 1. Clean directory (NotFound) starts empty without error.
        assert!(
            load_worker_incarnations(root, false)
                .expect("missing file is clean first boot")
                .is_empty()
        );

        // 2. Corrupt JSON fails closed with InvalidData instead of silently resetting to 0.
        let file_path = root.join(WORKER_INCARNATIONS_FILE);
        fs::write(&file_path, b"{corrupt json").expect("write corrupt file");
        let corrupt_err = load_worker_incarnations(root, false)
            .expect_err("corrupt worker-incarnations.json must fail closed");
        assert_eq!(corrupt_err.kind(), io::ErrorKind::InvalidData);

        // Pool::new must also fail closed when worker-incarnations.json is corrupt.
        let store = Arc::new(Store::shared(dir.path().join("store")).expect("store"));
        let cfg: GpuConfig =
            serde_json::from_value(serde_json::json!({ "devices": "0,1" })).expect("cfg");
        let open_err = Pool::new(root, cfg.clone(), store.clone())
            .err()
            .expect("Pool::new must reject corrupt worker-incarnations.json");
        assert_eq!(open_err.kind(), io::ErrorKind::InvalidData);

        // 3. zero_trace mode ignores disk state and never writes worker-incarnations.json.
        let zt_dir = tempfile::tempdir().expect("zt tempdir");
        fs::write(zt_dir.path().join(WORKER_INCARNATIONS_FILE), b"{corrupt").unwrap();
        assert!(
            load_worker_incarnations(zt_dir.path(), true)
                .expect("zero_trace ignores disk")
                .is_empty()
        );
        let zt_clean = tempfile::tempdir().expect("zt clean tempdir");
        let mut zt_cfg = cfg.clone();
        zt_cfg.zero_trace = true;
        let zt_pool = Pool::new(zt_clean.path(), zt_cfg, store.clone()).expect("zt pool");
        assert_eq!(zt_pool.next_worker_incarnation(0, 1).expect("zt inc 1"), 1);
        assert_eq!(zt_pool.next_worker_incarnation(0, 1).expect("zt inc 2"), 2);
        assert!(
            !zt_clean.path().join(WORKER_INCARNATIONS_FILE).exists(),
            "zero_trace mode must never write worker-incarnations.json to disk"
        );
        zt_pool.stop().expect("stop zt pool");

        // 4. Write/rename failure surfaces loudly and does NOT advance in-memory counter!
        let bad_dir = tempfile::tempdir().expect("bad tempdir");
        let pool = Pool::new(bad_dir.path(), cfg.clone(), store.clone()).expect("pool");
        assert_eq!(pool.next_worker_incarnation(0, 1).expect("inc 1"), 1);
        assert!(bad_dir.path().join(WORKER_INCARNATIONS_FILE).exists());
        // Replace target file with a non-empty directory so atomic rename fails loudly on every OS.
        fs::remove_file(bad_dir.path().join(WORKER_INCARNATIONS_FILE)).unwrap();
        fs::create_dir(bad_dir.path().join(WORKER_INCARNATIONS_FILE)).unwrap();
        fs::write(
            bad_dir.path().join(WORKER_INCARNATIONS_FILE).join("blocker"),
            b"x",
        )
        .unwrap();
        let save_err = pool
            .next_worker_incarnation(0, 1)
            .expect_err("rename failure must surface as Err instead of being discarded");
        assert_ne!(save_err.kind(), io::ErrorKind::NotFound);
        // In-memory counter must remain at 1 (not mutated to 2 on failed persist), and no temp files left behind.
        assert_eq!(
            pool.worker_incarnations.lock().unwrap().get("0").copied(),
            Some(1),
            "failed persistence must not advance in-memory incarnation counter"
        );
        let leftover_tmps: Vec<_> = fs::read_dir(bad_dir.path())
            .unwrap()
            .flatten()
            .filter(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with(&format!("{WORKER_INCARNATIONS_FILE}.tmp."))
            })
            .collect();
        assert!(
            leftover_tmps.is_empty(),
            "failed save_worker_incarnations must clean up temp file"
        );
        pool.stop().expect("stop bad pool");

        // 5. Legacy UUID-keyed counter migrates forward monotonically on reopen.
        let mig_dir = tempfile::tempdir().expect("mig tempdir");
        let legacy = BTreeMap::from([("GPU-uuid-legacy-0".to_owned(), 7u64)]);
        save_worker_incarnations(mig_dir.path(), &legacy).expect("write legacy uuid counters");
        let mut mig_cfg = cfg;
        mig_cfg.inventory = vec![crate::machine::receipt::Gpu {
            device_index: 0,
            device_name: "Mock GPU 0".into(),
            device_uuid: "GPU-uuid-legacy-0".into(),
            driver_version: "570.0".into(),
            memory_bytes: 24 << 30,
            pci_bus_id: "0000:01:00.0".into(),
            compute_cap: "8.9".into(),
            memory_class: "discrete".into(),
        }];
        let mig_pool = Pool::new(mig_dir.path(), mig_cfg, store).expect("migrated pool");
        assert_eq!(
            mig_pool.next_worker_incarnation(0, 1).expect("migrated inc"),
            8,
            "UUID-keyed prior counter 7 must migrate monotonically to 8"
        );
        mig_pool.stop().expect("stop migrated pool");
    }

    #[test]
    fn b1_b4a_production_build_job_spec_preemption_safety_host_ram_and_explicit_width() {
        use crate::scheduler::{Core, types::{Command, Event}};
        const GIB: u64 = 1 << 30;
        let dir = tempfile::tempdir().expect("tempdir");
        let store = crate::storage::open(&dir.path().join("store")).expect("store");
        let mut cfg: GpuConfig = serde_json::from_value(serde_json::json!({ "devices": "0,1,2,3" })).unwrap();
        cfg.inventory = (0..4).map(|i| crate::machine::receipt::Gpu {
            device_index: i, device_name: format!("GPU {i}"), device_uuid: format!("GPU-prod-{i}"),
            driver_version: "570.0".into(), memory_bytes: 48 * GIB, pci_bus_id: format!("0000:0{i}:00.0"),
            compute_cap: "8.9".into(), memory_class: "discrete".into(),
        }).collect();
        let pool = Pool::new(&dir.path().join("pool"), cfg, store.clone()).expect("pool");
        pool.host_budget.set_budget_bytes(128 * GIB);
        let engine = Engine::open(&dir.path().join("exec"), store).expect("engine");

        let bin = dir.path().join("dummy-bin");
        fs::write(&bin, b"stub").unwrap();
        #[cfg(unix)]
        fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).unwrap();
        let canon = fs::canonicalize(&bin).unwrap();
        pool.strassen_capabilities.lock().unwrap().insert(
            (canon, true),
            CachedStrassenCapabilities { stamp: binary_file_stamp(&bin), option_b_worker: true, parallel_capabilities: vec![], sidecar_schema_hash: None, sidecar_sha256: None, probe_failed: false },
        );

        let gens_dir = dir.path().join("gens");
        let h3 = api::builtins::find_by_application("h3:app").expect("h3 builtin");
        crate::published::publish_native_generation(&gens_dir, "11111111111111111111111111111111", "_/minimax-h3", "0.29.0", &h3.interface_value(), "sha256:h3", &crate::native_executor::NativeExecutor::StrassenMultiCall(bin.clone())).unwrap();
        let catalog = crate::catalog::Catalog::new(&gens_dir).unwrap();
        let held_h3 = catalog.resolve("11111111111111111111111111111111").unwrap();

        let accept = |id: &str, gpus: u32, prio: api::machine::Priority| {
            engine.accept_runs("u", vec![crate::journal::Accepting {
                id, digest: &format!("sha256:{id}"),
                invocation: crate::journal::Invocation { package: "_/minimax-h3".into(), entrypoint: "generate".into(), gpus, priority: prio, ..Default::default() },
                objects: &[], spec: b"{}",
            }], false).unwrap().into_iter().next().unwrap().unwrap().0
        };
        let make_plan = |held: &HeldGeneration, degree: u32, weight_bytes: u64, exec: &crate::native_executor::NativeExecutor| {
            let mut p = Plan {
                id: format!("p-{degree}-{weight_bytes}"), construction: format!("c-{degree}-{weight_bytes}"),
                executor: String::new(), executor_binary: None, installation: "m".into(), generation: held.record.identity.clone(),
                entrypoint: "generate".into(),
                slots: vec![PlanSlot { binding: Binding { application: held.record.application.clone(), ..Binding::default() }, lane: "bf16".into(), precision: "bf16".into(), selected_encoded_bytes: weight_bytes, on_demand: false, adapted: None, view: None }],
                sources: vec![], unbound: BTreeMap::new(), degree,
            };
            p.bind_native_executor(Some(exec)).unwrap();
            p
        };

        let gang_spec = pool.build_job_spec(&engine, &accept("r-gang4", 4, api::machine::Priority::Normal), &held_h3, &make_plan(&held_h3, 4, 24 * GIB, held_h3.record.native_executor.as_ref().unwrap()));
        assert_eq!((gang_spec.allowed_widths.as_slice(), gang_spec.explicit_width, gang_spec.per_rank_host_ram_bytes, gang_spec.per_rank_host_ram_credit_bytes), (&[4][..], true, 2 * GIB, 32 * GIB));
        let same_int = pool.build_job_spec(&engine, &accept("r-strassen-int", 1, api::machine::Priority::Interactive), &held_h3, &make_plan(&held_h3, 1, 8 * GIB, held_h3.record.native_executor.as_ref().unwrap()));
        let normal_w1 = pool.build_job_spec(&engine, &accept("r-normal", 1, api::machine::Priority::Normal), &held_h3, &make_plan(&held_h3, 1, 8 * GIB, held_h3.record.native_executor.as_ref().unwrap()));

        // Drive all specs built by production `build_job_spec` through `Core`:
        // 1) Owner decision (2026-12-23, cr-497): a 4-GPU Normal gang yields cleanly for Interactive
        //    (`Command::YieldWorkerJob` on rank 0), while same-tier Normal queues FIFO without churn!
        let mut core = Core::new();
        let gids: Vec<_> = (0..4).map(|i| PhysicalGpuId::new(format!("GPU-prod-{i}"))).collect();
        let _ = core.apply(Tick(0), Event::BootTopology { gpus: (0..4).map(|i| GpuDeviceInfo { gpu: gids[i as usize].clone(), ordinal: i, total_vram_bytes: 48 * GIB }).collect(), topology: PairwiseTopology::NvSwitchFull, host_budget_limit_bytes: 128 * GIB, external_lease_required: false });
        for g in &gids { let _ = core.apply(Tick(1), Event::WorkerRegistered { gpu: g.clone(), worker_incarnation: 1, step_yield: true, nccl_version: 23203 }); }

        let m = core.apply(Tick(10), Event::SubmitJob(gang_spec.clone()));
        let (cid, cgen) = match &m[0] { Command::MintNcclUniqueId { comm_id, comm_generation, .. } => (*comm_id, *comm_generation), o => panic!("{o:?}") };
        let _ = core.apply(Tick(11), Event::NcclUniqueIdMinted { comm_id: cid, comm_generation: cgen, gang_gpus: gids.clone(), unique_id_b64: "U".into(), worker_incarnation: 1 });
        for g in &gids { let _ = core.apply(Tick(12), Event::NcclCommReady { comm_id: cid, comm_generation: cgen, gang_gpus: gids.clone(), gpu: g.clone(), worker_incarnation: 1, comm_vram_bytes: 64 << 20 }); }
        let _ = core.apply(Tick(13), Event::JobProgress { job_id: gang_spec.id, gpu: gids[0].clone(), phase: executor_api::StagePhase::Denoise, step_ms: Some(500), remaining_ms: Some(10_000) });

        for g in &gids { assert_eq!(core.gpu_status_overlays()[g].tier2_yield_eta_ms, Some(500)); }
        // Same-tier Normal queues FIFO behind running 4-GPU Normal without peer shrink churn.
        assert!(core.apply(Tick(14), Event::SubmitJob(normal_w1.clone())).is_empty());
        // Interactive triggers unified YieldWorkerJob on rank 0 of the 4-GPU Normal gang!
        let yield_cmds = core.apply(Tick(15), Event::SubmitJob(same_int.clone()));
        assert!(yield_cmds.iter().any(|c| matches!(c, Command::YieldWorkerJob { job_id, gpu, .. } if *job_id == gang_spec.id && *gpu == gids[0])));
        // When the 4-GPU gang finishes/exits, queued Interactive dispatches cleanly.
        let after_gang = core.apply(Tick(18), Event::JobFinished { job_id: gang_spec.id, ok: true, detail: String::new() });
        assert!(after_gang.iter().any(|x| matches!(x, Command::DispatchGangRank { job_id, .. } if *job_id == same_int.id)));
        let _ = core.apply(Tick(20), Event::JobFinished { job_id: same_int.id, ok: true, detail: String::new() });
        let idle_norm = pool.build_job_spec(&engine, &accept("r-normal-idle", 1, api::machine::Priority::Normal), &held_h3, &make_plan(&held_h3, 1, 8 * GIB, held_h3.record.native_executor.as_ref().unwrap()));
        let idle_cmds = core.apply(Tick(22), Event::SubmitJob(idle_norm.clone()));
        assert!(idle_cmds.iter().any(|x| matches!(x, Command::DispatchGangRank { job_id, .. } if *job_id == idle_norm.id)) && !idle_cmds.iter().any(|x| matches!(x, Command::YieldWorkerJob { .. })));

        // 2) Single-GPU node with production `build_job_spec` (`cr-497`): same-tier Normal queues
        //    FIFO while Interactive yields the running Normal job cleanly on the same worker!
        let mut s_core = Core::new();
        let g0 = gids[0].clone();
        let _ = s_core.apply(Tick(0), Event::BootTopology { gpus: vec![GpuDeviceInfo { gpu: g0.clone(), ordinal: 0, total_vram_bytes: 48 * GIB }], topology: PairwiseTopology::SingleGpu, host_budget_limit_bytes: 128 * GIB, external_lease_required: false });
        let _ = s_core.apply(Tick(1), Event::WorkerRegistered { gpu: g0.clone(), worker_incarnation: 1, step_yield: true, nccl_version: 23203 });
        let mut single_victim = pool.build_job_spec(&engine, &accept("r-single-bg", 1, api::machine::Priority::Normal), &held_h3, &make_plan(&held_h3, 1, 24 * GIB, held_h3.record.native_executor.as_ref().unwrap()));
        single_victim.per_rank_host_ram_bytes = 64 * GIB;
        single_victim.per_rank_host_ram_credit_bytes = 128 * GIB;
        let _ = s_core.apply(Tick(10), Event::SubmitJob(single_victim.clone()));
        let _ = s_core.apply(Tick(11), Event::JobProgress { job_id: single_victim.id, gpu: g0.clone(), phase: executor_api::StagePhase::Denoise, step_ms: Some(500), remaining_ms: Some(10_000) });
        assert_eq!(s_core.gpu_status_overlays()[&g0].tier2_yield_eta_ms, Some(500));
        // (a) Ordinary same-tier Normal job queues FIFO without preempting.
        assert!(s_core.apply(Tick(12), Event::SubmitJob(normal_w1)).is_empty());
        // (b) Interactive Strassen job triggers YieldWorkerJob on the same permanent worker!
        let single_yield = s_core.apply(Tick(13), Event::SubmitJob(same_int));
        assert!(single_yield.iter().any(|c| matches!(c, Command::YieldWorkerJob { job_id, gpu, .. } if *job_id == single_victim.id && *gpu == g0)));

        // B4a: explicit forced width 2 built by production `build_job_spec` carries `explicit_width = true`.
        let forced2 = pool.build_job_spec(&engine, &accept("r-forced2", 2, api::machine::Priority::Normal), &held_h3, &make_plan(&held_h3, 2, 8 * GIB, held_h3.record.native_executor.as_ref().unwrap()));
        assert_eq!((forced2.allowed_widths.as_slice(), forced2.explicit_width, forced2.yieldable), (&[2][..], true, true));

        // cr-497 review #3: unified Strassen `Plan::at(width)` keeps `plan.construction` invariant across 1 <-> 2 <-> 4!
        let mut unified_plan = make_plan(&held_h3, 4, 24 * GIB, held_h3.record.native_executor.as_ref().unwrap());
        unified_plan.construction = construction(&unified_plan.generation, &unified_plan.slots, 1).unwrap();
        let at1 = unified_plan.clone().at(1).unwrap();
        let at2 = unified_plan.clone().at(2).unwrap();
        let at4 = at1.clone().at(4).unwrap();
        assert_eq!(at1.construction, at2.construction, "1-GPU and 2-GPU unified Strassen plans must share construction hash");
        assert_eq!(at2.construction, at4.construction, "2-GPU and 4-GPU unified Strassen plans must share construction hash");

        // cr-497 + #5621 + cl-1499: declarative per-entrypoint `step_yieldable` capability + `total_steps`.
        let step_yieldable_for = |pkg: &str, ep: &str| {
            api::builtins::entrypoint_capabilities(pkg, ep).is_some_and(|c| c.step_yieldable)
        };
        assert!(step_yieldable_for("_/minimax-h3", "generate"));
        assert!(step_yieldable_for("minimax-h3", "edit"));
        assert!(step_yieldable_for("_/orbit", "orbit"));
        assert!(step_yieldable_for("_/flux.3-klein", "generate"));
        assert!(step_yieldable_for("flux-3-klein", "image"));
        assert!(step_yieldable_for("_/qwen-image-2", "generate"));
        assert!(step_yieldable_for("_/qwen-image-2", "generate_turbo"));
        assert!(step_yieldable_for("qwen-image2", "image"));
        assert!(step_yieldable_for("_/qwen-image-2", "upscale"));
        assert!(step_yieldable_for("_/minimax-h3-image", "generate"));
        assert!(step_yieldable_for("_/p-h3-image", "generate"));
        assert!(step_yieldable_for("ph3-image", "upscale"));
        assert!(!step_yieldable_for("_/minimax-h3", "upscale"));
        assert!(!step_yieldable_for("_/minimax-h3", "regenerate_shot"));
        assert!(!step_yieldable_for("_/qwen-image-2", "quantize"));
        assert!(!step_yieldable_for("_/minimax-h3-image", "quantize"));
        assert!(!step_yieldable_for("_/p-h3-image", "quantize"));
        assert!(!step_yieldable_for("_/birefnet", "remove_background"));
        assert!(!step_yieldable_for("_/qwen4", "ask"));
        assert!(api::builtins::entrypoint_capabilities("_/qwen4", "ask").unwrap().is_multiplexed());
        assert!(!api::builtins::entrypoint_capabilities("_/minimax-h3", "generate").unwrap().is_multiplexed());
        let step_rec = engine.accept_runs("u", vec![crate::journal::Accepting {
            id: "r-steps", digest: "sha256:r-steps",
            invocation: crate::journal::Invocation { package: "_/minimax-h3".into(), entrypoint: "generate".into(), gpus: 1, input: serde_json::json!({"steps": 24}), ..Default::default() },
            objects: &[], spec: b"{}",
        }], false).unwrap().into_iter().next().unwrap().unwrap().0;
        let step_spec = pool.build_job_spec(&engine, &step_rec, &held_h3, &at1);
        assert_eq!((step_spec.yieldable, step_spec.total_steps), (true, Some(24)));
        let up_rec = engine.accept_runs("u", vec![crate::journal::Accepting {
            id: "r-upscale", digest: "sha256:r-upscale",
            invocation: crate::journal::Invocation { package: "_/minimax-h3".into(), entrypoint: "upscale".into(), gpus: 1, ..Default::default() },
            objects: &[], spec: b"{}",
        }], false).unwrap().into_iter().next().unwrap().unwrap().0;
        assert!(!pool.build_job_spec(&engine, &up_rec, &held_h3, &at1).yieldable);

        // Pure-Strassen `.wasm` packages (`uses_custom_gpu_kernels: false`) MUST fail closed to
        // `Exclusive` and `yieldable == false` even when their manifest declares `multiplexed` +
        // `step_yieldable` (worker `on_invoke_wasm` does not support multiplexing or step yield).
        let wasm_file = dir.path().join("demo.wasm");
        fs::write(&wasm_file, b"\0asm\x01\0\0\0").unwrap();
        let wasm_exec = crate::native_executor::NativeExecutor::StrassenWasm {
            binary: bin.clone(),
            multi_call: true,
            wasm_module: wasm_file,
            wasm_sha256: "d".repeat(64),
            uses_custom_gpu_kernels: false,
        };
        let wasm_iface = serde_json::json!({
            "format": "cozy.package/1",
            "package": "thirdparty/wasm-demo",
            "module": {
                "path": "demo.wasm",
                "sha256": "d".repeat(64)
            },
            "functions": [{
                "name": "generate",
                "capabilities": {
                    "concurrency": "multiplexed",
                    "step_yieldable": true
                }
            }]
        });
        crate::published::publish_native_generation(
            &gens_dir,
            "22222222222222222222222222222222",
            "thirdparty/wasm-demo",
            "0.1.0",
            &wasm_iface,
            "sha256:wasm-demo-release",
            &wasm_exec,
        )
        .unwrap();
        let wasm_catalog = crate::catalog::Catalog::new(&gens_dir).unwrap();
        let held_wasm = wasm_catalog.resolve("22222222222222222222222222222222").unwrap();
        let wasm_rec = engine.accept_runs("u", vec![crate::journal::Accepting {
            id: "r-wasm-demo", digest: "sha256:r-wasm-demo",
            invocation: crate::journal::Invocation { package: "thirdparty/wasm-demo".into(), entrypoint: "generate".into(), gpus: 1, ..Default::default() },
            objects: &[], spec: b"{}",
        }], false).unwrap().into_iter().next().unwrap().unwrap().0;
        let wasm_plan = make_plan(&held_wasm, 1, 4 * GIB, held_wasm.record.native_executor.as_ref().unwrap());
        let wasm_spec = pool.build_job_spec(&engine, &wasm_rec, &held_wasm, &wasm_plan);
        assert_eq!(wasm_spec.concurrency, api::ConcurrencyMode::Exclusive);
        assert!(!wasm_spec.yieldable);
        pool.stop().expect("stop pool");
    }

    #[cfg(unix)]
    #[test]
    fn p0_permanent_worker_load_drop_retry_crash_triage_and_unservable_spawn_fault() {
        use crate::scheduler::shell::{SpawnedWorker, WorkerExitEvidence, WorkerSpawner};
        use std::{collections::VecDeque, os::unix::process::ExitStatusExt, sync::atomic::AtomicU64};

        struct CrashSpawner { inc: AtomicU64, fail_spawns: Mutex<VecDeque<String>>, crash_load: Arc<Mutex<BTreeSet<(u64, String)>>>, asked: Arc<Mutex<Vec<String>>>, root: PathBuf }
        impl WorkerSpawner for CrashSpawner {
            fn next_incarnation(&self, _: &PhysicalGpuId, min: u64) -> io::Result<u64> { Ok(self.inc.fetch_add(1, Ordering::AcqRel).saturating_add(1).max(min)) }
            fn spawn_worker(&self, gpu: &PhysicalGpuId, _: u32, inc: u64, _: bool) -> io::Result<Option<SpawnedWorker>> {
                if let Some(msg) = self.fail_spawns.lock().unwrap().pop_front() { return Err(io::Error::other(msg)); }
                let (engine_stream, mut peer_read) = platform::ipc::pair()?;
                let (writer, mut peer_write) = (Arc::new(Mutex::new(engine_stream.try_clone()?)), peer_read.try_clone()?);
                let worker_root = self.root.join(format!("w-{inc}"));
                fs::create_dir_all(&worker_root)?;
                let mock_exit = Arc::new(Mutex::new(None::<WorkerExitEvidence>));
                let (mock_thr, stderr_path) = (Arc::clone(&mock_exit), worker_root.join("stderr.log"));
                let (crash_load, asked) = (Arc::clone(&self.crash_load), Arc::clone(&self.asked));
                std::thread::spawn(move || {
                    let mut reader = crate::seam::FrameReader::default();
                    let mut send = |f: &executor_api::Frame| serde_json::to_vec(f).ok().is_some_and(|b| crate::seam::write_body(&mut peer_write, &b).is_ok());
                    let mut last = String::new();
                    while let Ok(Some(raw)) = reader.read_body(&mut peer_read) {
                        let Ok(cmd) = executor_api::Command::decode(&raw) else { continue };
                        match cmd {
                            executor_api::Command::Start(_) => { let _ = send(&executor_api::Frame { reply: "start".into(), ok: true, quiescent: true, ..Default::default() }); }
                            executor_api::Command::Load(l) if crash_load.lock().unwrap().contains(&(inc, l.construction.clone())) => {
                                let msg = "executor crashed: SIGSEGV in h3_load_weights\n";
                                let _ = fs::write(&stderr_path, msg);
                                *mock_thr.lock().unwrap() = Some(WorkerExitEvidence {
                                    ended: Some(crate::process::Reaped { status: std::process::ExitStatus::from_raw(libc::SIGSEGV), stragglers: 0, oom_killed: false }),
                                    stderr_tail: msg.trim().to_owned(), exit_unproven: None, reason: "worker SIGSEGV during load".into(),
                                });
                                let _ = peer_write.shutdown(std::net::Shutdown::Both);
                                break;
                            }
                            executor_api::Command::Load(l) => { last = l.construction; let _ = send(&executor_api::Frame { reply: "load".into(), ok: true, quiescent: true, ..Default::default() }); }
                            executor_api::Command::PrepareRequest(p) => { asked.lock().unwrap().push(p.request_id.clone()); let _ = send(&executor_api::Frame { reply: "prepare_request".into(), request_id: p.request_id, ok: true, quiescent: true, ..Default::default() }); }
                            executor_api::Command::Invoke(inv) => {
                                asked.lock().unwrap().push(inv.request_id.clone());
                                if last == "c-keeps" { continue }
                                let given = inv.inputs.len() == 1 && inv.inputs.values().all(|input| fs::read(&input.local).is_ok_and(|bytes| bytes == b"a clip"));
                                let body = br#"{"outputs":{}}"#;
                                let _ = fs::write(inv.spool.join(device_executor::RESULT_DOCUMENT), body);
                                let _ = send(&executor_api::Frame {
                                    reply: "invoke".into(), request_id: inv.request_id, ok: true, quiescent: true,
                                    outcome: Some(executor_api::Outcome { terminal: if given { "succeeded" } else { "failed" }.into(), origin: String::new(), code: String::new(), message: String::new(), traceback: String::new(), paused_checkpoint: None }),
                                    result_ref: Some(executor_api::ResultRef { digest: format!("sha256:{}", tensorfs::sha256::hex_digest(body)), length: body.len() as u64, inline_json: None }),
                                    ..Default::default()
                                });
                            }
                            _ => {}
                        }
                    }
                });
                let mut sw = SpawnedWorker::new(executor_api::Hello { option_b_worker: 1, gpu_uuid: gpu.0.clone(), worker_incarnation: inc, ..Default::default() }, engine_stream, writer, None, None, worker_root, None, None);
                sw.mock_exit_evidence = Some(mock_exit);
                Ok(Some(sw))
            }
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let store = crate::storage::open(&dir.path().join("store")).expect("store");
        let mut cfg: GpuConfig = serde_json::from_value(serde_json::json!({ "devices": "0" })).unwrap();
        cfg.inventory = vec![crate::machine::receipt::Gpu {
            device_index: 0, device_name: "Mock GPU 0".into(), device_uuid: "GPU-p0-0".into(),
            driver_version: "570.0".into(), memory_bytes: 32 << 30, pci_bus_id: "0000:01:00.0".into(), compute_cap: "8.9".into(), memory_class: "discrete".into(),
        }];
        let spawner = Arc::new(CrashSpawner {
            inc: AtomicU64::new(0),
            fail_spawns: Mutex::new(VecDeque::from(["ETXTBSY: text file busy".to_owned(), "ETXTBSY: text file busy".to_owned()])),
            crash_load: Arc::new(Mutex::new(BTreeSet::new())),
            asked: Default::default(),
            root: dir.path().join("workers"),
        });
        let pool = Pool::new_with_spawner(&dir.path().join("pool"), cfg, store.clone(), Some(Arc::clone(&spawner) as Arc<dyn WorkerSpawner>)).expect("pool");
        let clip = store.put_bytes(b"a clip").unwrap();
        let clip = crate::journal::InputFile { input_id: "clip".into(), digest: format!("sha256:{}", clip.sha256), length: clip.length, media_type: "video/mp4".into(), order: 0 };
        let engine = Engine::open(&dir.path().join("exec"), store).expect("engine");
        let bin = dir.path().join("stub-runtime");
        fs::write(&bin, b"stub").unwrap();
        fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).unwrap();
        let gens_dir = dir.path().join("gens");
        let iface = serde_json::json!({"format": "cozy.package.interface/1", "application": "demo:app", "entrypoints": [{"name": "generate", "models": []}]});
        crate::published::publish_native_generation(&gens_dir, "33333333333333333333333333333333", "_/demo", "0.30.0", &iface, "sha256:demo", &crate::native_executor::NativeExecutor::StrassenMultiCall(bin)).unwrap();
        let catalog = crate::catalog::Catalog::new(&gens_dir).unwrap();
        let held = catalog.resolve("33333333333333333333333333333333").unwrap();
        let wait_pred = |mut pred: Box<dyn FnMut() -> bool>| {
            let deadline = Instant::now() + std::time::Duration::from_secs(4);
            while Instant::now() < deadline && !pred() { std::thread::sleep(std::time::Duration::from_millis(10)); }
            assert!(pred());
        };
        let submit = |id: &str, construction: &str| {
            let rec = engine.accept_runs("u", vec![crate::journal::Accepting {
                id, digest: &format!("sha256:{id}"),
                invocation: crate::journal::Invocation { package: "_/demo".into(), entrypoint: "generate".into(), gpus: 1, inputs: vec![clip.clone()], ..Default::default() },
                objects: &[], spec: b"{}",
            }], false).unwrap().into_iter().next().unwrap().unwrap().0;
            let exec_id = rec.id.clone();
            let mut plan = Plan { id: format!("p-{construction}"), construction: construction.into(), executor: String::new(), executor_binary: None, installation: "m".into(), generation: held.record.identity.clone(), entrypoint: "generate".into(), slots: vec![], sources: vec![], unbound: BTreeMap::new(), degree: 1 };
            plan.bind_native_executor(held.record.native_executor.as_ref()).unwrap();
            let rec = engine.bind_prepared(&exec_id, rec.invocation.clone(), &plan.id, Default::default(), None).unwrap();
            let spec = pool.build_job_spec(&engine, &rec, &held, &plan);
            pool.submit_gpu_run(&engine, &rec, catalog.resolve("33333333333333333333333333333333").unwrap(), plan, spec, None).unwrap();
            let deadline = Instant::now() + std::time::Duration::from_secs(5);
            while Instant::now() < deadline {
                let r = engine.get(&exec_id).unwrap();
                if r.state.terminal() { return r; }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            engine.get(&exec_id).unwrap()
        };

        // 1. P1-7: spawn failure surfaces in `Pool::unservable()` and fails submitted run with `gpu_lost` (never hangs!).
        wait_pred(Box::new(|| pool.unservable(None, 1).as_deref().is_some_and(|w| w.contains("ETXTBSY"))));
        let refused_run = submit("run-spawn-fail", "c-a");
        assert_eq!(refused_run.state, State::Failed);
        let refused_json: serde_json::Value = serde_json::from_str(refused_run.failure.as_deref().expect("failure")).unwrap();
        assert_eq!(refused_json["code"].as_str(), Some("gpu_lost"));
        assert!(refused_json["message"].as_str().is_some_and(|m| m.contains("ETXTBSY")));

        // Recover transient fault -> next incarnation registers cleanly (`unservable` becomes None).
        // Clear any leftover fault injection (fast machines stay inside the 250ms backoff window during
        // `submit("run-spawn-fail")` and consume 1 ETXTBSY; slower machines consume 2).
        spawner.fail_spawns.lock().unwrap().clear();
        pool.scheduler().gpu_recovered(PhysicalGpuId::new("GPU-p0-0"));
        wait_pred(Box::new(|| pool.scheduler().gpu_occupancy().first().is_some_and(|o| !o.out_of_service && o.worker_incarnation >= 2)));
        assert!(pool.unservable(None, 1).is_none());
        let live_inc = pool.scheduler().gpu_occupancy()[0].worker_incarnation;
        {
            let mut rules = spawner.crash_load.lock().unwrap();
            rules.insert((live_inc, "c-crash-fresh".to_owned()));
            rules.insert((live_inc + 1, "c-h3".to_owned()));
        }

        // 2. P1-1 fresh worker crash during Load: captures SIGSEGV + stderr tail -> `executor_crashed` (NEVER `result_custody_failed`!).
        let r_crash = submit("run-fresh-crash", "c-crash-fresh");
        assert_eq!(r_crash.state, State::Failed);
        let f_json: serde_json::Value = serde_json::from_str(r_crash.failure.as_deref().expect("failure")).unwrap();
        assert_eq!(f_json["code"].as_str(), Some("executor_crashed"), "must NEVER mislabel as result_custody_failed: {f_json}");
        assert!(f_json["message"].as_str().is_some_and(|m| m.contains("SIGSEGV in h3_load_weights")), "missing stderr frame: {f_json}");
        let (_, triage_bytes) = engine.triage(&r_crash.id).unwrap().expect("triage bundle");
        assert!(String::from_utf8_lossy(&triage_bytes).contains("SIGSEGV in h3_load_weights"));

        // 3. P1-1 reused worker Load EOF: next incarnation warms on c-qwen, then c-h3 drops EOF with SIGSEGV -> retries ONCE onto live_inc + 2 and SUCCEEDS!
        wait_pred(Box::new(|| pool.scheduler().gpu_occupancy().first().is_some_and(|o| !o.out_of_service && o.worker_incarnation == live_inc + 1)));
        assert_eq!(submit("run-warm-4", "c-qwen").state, State::Completed);
        let r_retry_ok = submit("run-retry-h3", "c-h3");
        assert_eq!(r_retry_ok.state, State::Completed, "reused worker Load EOF must retry once on fresh incarnation: {:?}", r_retry_ok.failure);
        assert_eq!(pool.scheduler().gpu_occupancy()[0].worker_incarnation, live_inc + 2);
        // The retry is a job of its own, prepared and invoked by its own id. It has the input that the run took before its first worker.
        let asked = spawner.asked.lock().unwrap();
        let [warmed, warm, prepared, invoked] = asked.last_chunk().unwrap();
        assert!(warmed == warm && prepared == invoked && warm != prepared, "{asked:?}");
        let before = asked.len();
        drop(asked);

        // 4. var-028: a run whose worker is ended for want of RAM says so, with the code by which Calcifer sends it again.
        let r_ram = std::thread::scope(|scope| {
            scope.spawn(|| {
                wait_pred(Box::new(|| spawner.asked.lock().unwrap().len() == before + 2));
                assert_eq!(pool.scheduler().stop_for_host_ram(false), Some("running"));
            });
            submit("run-ram", "c-keeps")
        });
        let ram_json: serde_json::Value = serde_json::from_str(r_ram.failure.as_deref().expect("failure")).unwrap();
        assert_eq!((ram_json["code"].as_str(), ram_json["message"].as_str()), (Some("ram_taken"), Some("Other programs needed this computer's RAM, so this was stopped.")));
        pool.stop().expect("stop pool");
    }

    #[cfg(unix)]
    #[test]
    fn b2_two_projects_same_permanent_worker_isolate_failure_detail_and_triage_stderr() {
        use crate::scheduler::shell::{SpawnedWorker, WorkerCallError, WorkerRpcPhase, WorkerSpawner};
        use std::{io::Write as _, os::unix::process::ExitStatusExt, sync::atomic::AtomicU64};

        const ALPHA_CANARY: &str = "PROJECT_ALPHA_SECRET_CANARY_LINE_12345";
        const BETA_STDERR: &str = "PROJECT_BETA_OWN_STDERR_LINE_67890";

        struct TwoProjectSpawner { inc: AtomicU64, root: PathBuf }
        impl WorkerSpawner for TwoProjectSpawner {
            fn next_incarnation(&self, _: &PhysicalGpuId, min: u64) -> io::Result<u64> { Ok(self.inc.fetch_add(1, Ordering::AcqRel).saturating_add(1).max(min)) }
            fn spawn_worker(&self, gpu: &PhysicalGpuId, _: u32, inc: u64, _: bool) -> io::Result<Option<SpawnedWorker>> {
                let (engine_stream, mut peer_read) = platform::ipc::pair()?;
                let (writer, mut peer_write) = (Arc::new(Mutex::new(engine_stream.try_clone()?)), peer_read.try_clone()?);
                let worker_root = self.root.join(format!("w-{inc}"));
                fs::create_dir_all(&worker_root)?;
                let (stderr_path, gpu_str) = (worker_root.join("stderr.log"), gpu.0.clone());
                fs::write(&stderr_path, b"")?;
                std::thread::spawn(move || {
                    let mut reader = crate::seam::FrameReader::default();
                    let mut send = |f: &executor_api::Frame| serde_json::to_vec(f).ok().is_some_and(|b| crate::seam::write_body(&mut peer_write, &b).is_ok());
                    let append = |line: &str| { if let Ok(mut f) = fs::OpenOptions::new().create(true).append(true).open(&stderr_path) { let _ = writeln!(f, "{line}"); } };
                    while let Ok(Some(raw)) = reader.read_body(&mut peer_read) {
                        let Ok(cmd) = executor_api::Command::decode(&raw) else { continue };
                        match cmd {
                            executor_api::Command::Hello => { let _ = send(&executor_api::Frame { reply: "hello".into(), ok: true, quiescent: true, hello: executor_api::Hello { option_b_worker: 1, gpu_uuid: gpu_str.clone(), worker_incarnation: inc, ..Default::default() }, ..Default::default() }); }
                            executor_api::Command::Start(_) => { let _ = send(&executor_api::Frame { reply: "start".into(), ok: true, quiescent: true, ..Default::default() }); }
                            executor_api::Command::Load(_) => { let _ = send(&executor_api::Frame { reply: "load".into(), ok: true, quiescent: true, ..Default::default() }); }
                            executor_api::Command::PrepareRequest(p) if p.construction == "c-klein-noisy-prep" => {
                                append(BETA_STDERR);
                                let _ = send(&executor_api::Frame { reply: "prepare_request".into(), request_id: p.request_id, ok: false, quiescent: true, terminal: "refused".into(), origin: "runtime".into(), code: "prepare_refused".into(), detail: "klein prepare refused".into(), ..Default::default() });
                            }
                            executor_api::Command::PrepareRequest(p) => { let _ = send(&executor_api::Frame { reply: "prepare_request".into(), request_id: p.request_id, ok: true, quiescent: true, ..Default::default() }); }
                            executor_api::Command::Invoke(inv) if inv.construction == "c-qwen-alpha" => {
                                append(ALPHA_CANARY);
                                let body = br#"{"outputs":{}}"#;
                                let _ = fs::write(inv.spool.join(device_executor::RESULT_DOCUMENT), body);
                                let _ = send(&executor_api::Frame { reply: "invoke".into(), request_id: inv.request_id, ok: true, quiescent: true, outcome: Some(executor_api::Outcome { terminal: "succeeded".into(), origin: String::new(), code: String::new(), message: String::new(), traceback: String::new(), paused_checkpoint: None }), result_ref: Some(executor_api::ResultRef { digest: format!("sha256:{}", tensorfs::sha256::hex_digest(body)), length: body.len() as u64, inline_json: None }), ..Default::default() });
                            }
                            executor_api::Command::Invoke(inv) if inv.construction == "c-klein-silent-refusal" => {
                                let _ = send(&executor_api::Frame { reply: "invoke".into(), request_id: inv.request_id, ok: true, quiescent: true, outcome: Some(executor_api::Outcome { terminal: "refused".into(), origin: "runtime".into(), code: "unresolved_plan_unknowns".into(), message: "klein admission refused: 2 unknowns".into(), traceback: String::new(), paused_checkpoint: None }), ..Default::default() });
                            }
                            _ => {}
                        }
                    }
                });
                Ok(Some(SpawnedWorker::new(executor_api::Hello { option_b_worker: 1, gpu_uuid: gpu.0.clone(), worker_incarnation: inc, ..Default::default() }, engine_stream, writer, None, None, worker_root, None, None)))
            }
        }

        let (dir, iface) = (tempfile::tempdir().unwrap(), serde_json::json!({"format": "cozy.package.interface/1", "application": "demo:app", "entrypoints": [{"name": "generate", "models": []}]}));
        let store = crate::storage::open(&dir.path().join("store")).unwrap();
        let mut cfg: GpuConfig = serde_json::from_value(serde_json::json!({ "devices": "0" })).unwrap();
        cfg.inventory = vec![crate::machine::receipt::Gpu { device_index: 0, device_name: "Mock GPU 0".into(), device_uuid: "GPU-b2-0".into(), driver_version: "570.0".into(), memory_bytes: 32 << 30, pci_bus_id: "0000:01:00.0".into(), compute_cap: "8.9".into(), memory_class: "discrete".into() }];
        let pool = Pool::new_with_spawner(&dir.path().join("pool"), cfg, store.clone(), Some(Arc::new(TwoProjectSpawner { inc: AtomicU64::new(0), root: dir.path().join("workers") }) as Arc<dyn WorkerSpawner>)).unwrap();
        let (engine, bin, gens_dir) = (Engine::open(&dir.path().join("exec"), store).unwrap(), dir.path().join("stub-runtime"), dir.path().join("gens"));
        fs::write(&bin, b"stub").unwrap();
        fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).unwrap();
        crate::published::publish_native_generation(&gens_dir, "44444444444444444444444444444444", "_/demo", "0.30.0", &iface, "sha256:demo", &crate::native_executor::NativeExecutor::StrassenMultiCall(bin)).unwrap();
        let (catalog, deadline) = (crate::catalog::Catalog::new(&gens_dir).unwrap(), Instant::now() + std::time::Duration::from_secs(4));
        let held = catalog.resolve("44444444444444444444444444444444").unwrap();
        while Instant::now() < deadline && !pool.scheduler().gpu_occupancy().first().is_some_and(|o| !o.out_of_service) { std::thread::sleep(std::time::Duration::from_millis(10)); }
        let submit = |actor: &str, id: &str, construction: &str| {
            let rec = engine.accept_runs(actor, vec![crate::journal::Accepting { id, digest: &format!("sha256:{id}"), invocation: crate::journal::Invocation { package: "_/demo".into(), entrypoint: "generate".into(), gpus: 1, ..Default::default() }, objects: &[], spec: b"{}" }], false).unwrap().into_iter().next().unwrap().unwrap().0;
            let mut plan = Plan { id: format!("p-{construction}"), construction: construction.into(), executor: String::new(), executor_binary: None, installation: "m".into(), generation: held.record.identity.clone(), entrypoint: "generate".into(), slots: vec![], sources: vec![], unbound: BTreeMap::new(), degree: 1 };
            plan.bind_native_executor(held.record.native_executor.as_ref()).unwrap();
            let rec = engine.bind_prepared(&rec.id, rec.invocation.clone(), &plan.id, Default::default(), None).unwrap();
            let spec = pool.build_job_spec(&engine, &rec, &held, &plan);
            pool.submit_gpu_run(&engine, &rec, catalog.resolve("44444444444444444444444444444444").unwrap(), plan, spec, None).unwrap();
            let dl = Instant::now() + std::time::Duration::from_secs(5);
            while Instant::now() < dl {
                let r = engine.get(&rec.id).unwrap();
                if r.state.terminal() { return r; }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            engine.get(&rec.id).unwrap()
        };

        assert_eq!(submit("project-alpha", "run-alpha", "c-qwen-alpha").state, State::Completed);
        assert_eq!(pool.scheduler().gpu_occupancy()[0].worker_incarnation, 1);

        // Project B silent refusal on same inc 1: zero canary in failure, triage, or Reason.detail.
        let r_b1 = submit("project-beta", "run-beta-silent", "c-klein-silent-refusal");
        let f_b1_raw = r_b1.failure.as_deref().expect("b1 failure");
        let f_b1: serde_json::Value = serde_json::from_str(f_b1_raw).unwrap();
        assert_eq!((r_b1.state, f_b1["code"].as_str(), f_b1["message"].as_str()), (State::Failed, Some("unresolved_plan_unknowns"), Some("klein admission refused: 2 unknowns")));
        assert!(!f_b1_raw.contains(ALPHA_CANARY) && pool.scheduler().gpu_occupancy()[0].worker_incarnation == 1);
        let (_, tr_b1) = engine.triage(&r_b1.id).unwrap().expect("triage b1");
        assert_eq!(serde_json::from_slice::<serde_json::Value>(&tr_b1).unwrap()["executor"]["stderr_tail"].as_str(), Some(""));
        assert_eq!(crate::triage::detail(&tr_b1), None);

        // Project B noisy prepare_request refusal on same inc 1: operator triage slices to B only; user detail omits stderr.
        let r_b2 = submit("project-beta", "run-beta-noisy", "c-klein-noisy-prep");
        let f_b2_raw = r_b2.failure.as_deref().expect("b2 failure");
        let f_b2: serde_json::Value = serde_json::from_str(f_b2_raw).unwrap();
        assert_eq!((r_b2.state, f_b2["code"].as_str(), f_b2["message"].as_str()), (State::Failed, Some("prepare_refused"), Some("klein prepare refused")));
        assert!(!f_b2_raw.contains(ALPHA_CANARY) && !f_b2_raw.contains(BETA_STDERR));
        let (_, tr_b2) = engine.triage(&r_b2.id).unwrap().expect("triage b2");
        assert_eq!(serde_json::from_slice::<serde_json::Value>(&tr_b2).unwrap()["executor"]["stderr_tail"].as_str(), Some(BETA_STDERR));
        assert_eq!(crate::triage::detail(&tr_b2), None);

        // map_permanent_worker_error keeps raw stderr strictly in the operator triage return value.
        let werr = WorkerCallError {
            pid: Some(99), phase: WorkerRpcPhase::Invoke, reused_worker: true, channel_lost: true, refusal_code: None,
            ended: Some(crate::process::Reaped { status: std::process::ExitStatus::from_raw(1 << 8), stragglers: 0, oom_killed: false }),
            stderr_tail: format!("{ALPHA_CANARY}\n{BETA_STDERR}"), exit_unproven: None, stalled: None,
            message: "rank 0 worker closed during `invoke`".into(),
        };
        let (mapped, _, op_stderr) = map_permanent_worker_error(&werr);
        assert!(!mapped.to_string().contains(ALPHA_CANARY) && !mapped.to_string().contains(BETA_STDERR) && op_stderr.contains(BETA_STDERR));
        pool.stop().expect("stop pool");
    }

    #[cfg(unix)]
    #[test]
    fn p1_11_standalone_grant_releases_idle_permanent_worker_and_prewarm_zero_lease_leaks() {
        use crate::scheduler::leases::test_helpers::{lease_counts, open_active_writer};
        use crate::scheduler::shell::{SpawnedWorker, WorkerSpawner};
        use std::sync::atomic::AtomicU64;

        struct EvictTestSpawner { inc: AtomicU64, fail_load: Arc<Mutex<BTreeSet<String>>>, released: Arc<Mutex<Vec<Vec<String>>>>, asked: Arc<Mutex<Vec<GiveBackRam>>>, computer: Arc<Mutex<memory::Look>>, root: PathBuf }
        fn report(gpu: &str, inc: u64, resident_models: Vec<executor_api::ResidentModel>) -> executor_api::Frame {
            let residency = executor_api::GpuResidency { gpu: PhysicalGpuId::new(gpu), worker_incarnation: inc, nvml_free_bytes: 32 << 30, resident_models, ..Default::default() };
            executor_api::Frame { event: Some(executor_api::Event::ResidencyReport), gpu_residency: vec![residency], ..Default::default() }
        }
        impl WorkerSpawner for EvictTestSpawner {
            fn next_incarnation(&self, _: &PhysicalGpuId, min: u64) -> io::Result<u64> { Ok(self.inc.fetch_add(1, Ordering::AcqRel).saturating_add(1).max(min)) }
            fn spawn_worker(&self, gpu: &PhysicalGpuId, _: u32, inc: u64, _: bool) -> io::Result<Option<SpawnedWorker>> {
                let (worker_pid, (engine_stream, mut peer_read)) = (41_000u32 + inc as u32, platform::ipc::pair()?);
                let (writer, mut peer_write) = (Arc::new(Mutex::new(engine_stream.try_clone()?)), peer_read.try_clone()?);
                let worker_root = self.root.join(format!("w-{inc}"));
                fs::create_dir_all(&worker_root)?;
                let (fail_set, released, asked, computer, gpu_str) = (Arc::clone(&self.fail_load), Arc::clone(&self.released), Arc::clone(&self.asked), Arc::clone(&self.computer), gpu.0.clone());
                std::thread::spawn(move || {
                    let (mut reader, mut active_leases) = (crate::seam::FrameReader::default(), BTreeMap::<String, Vec<String>>::new());
                    let mut send = |f: &executor_api::Frame| serde_json::to_vec(f).ok().is_some_and(|b| crate::seam::write_body(&mut peer_write, &b).is_ok());
                    while let Ok(Some(raw)) = reader.read_body(&mut peer_read) {
                        let Ok(cmd) = executor_api::Command::decode(&raw) else { continue };
                        match cmd {
                            executor_api::Command::Start(_) => { let _ = send(&executor_api::Frame { reply: "start".into(), ok: true, quiescent: true, ..Default::default() }); }
                            executor_api::Command::Load(l) if fail_set.lock().unwrap().contains(&l.construction) => {
                                let _ = send(&executor_api::Frame { reply: "load".into(), ok: false, quiescent: true, code: "load_failed".into(), detail: "injected prewarm failure".into(), ..Default::default() });
                            }
                            executor_api::Command::Load(l) => {
                                active_leases.insert(l.construction, l.store_leases);
                                let _ = send(&executor_api::Frame { reply: "load".into(), ok: true, quiescent: true, ..Default::default() });
                            }
                            executor_api::Command::Release(rel) => {
                                for c in &rel.constructions { active_leases.remove(c); }
                                computer.lock().unwrap().outside += 16 << 30;
                                released.lock().unwrap().push(rel.constructions);
                            }
                            // As one that is loading, or waits for its video to be written: nothing comes back.
                            executor_api::Command::GiveBackRam(ram) => asked.lock().unwrap().push(ram),
                            executor_api::Command::Hello => {
                                let leases: Vec<String> = active_leases.values().flatten().cloned().collect();
                                let _ = send(&executor_api::Frame {
                                    reply: "hello".into(), ok: true, quiescent: true,
                                    hello: executor_api::Hello { option_b_worker: 1, gpu_uuid: gpu_str.clone(), worker_incarnation: inc, active_leases: leases, ..Default::default() },
                                    ..Default::default()
                                });
                            }
                            executor_api::Command::PrepareRequest(p) => { let _ = send(&executor_api::Frame { reply: "prepare_request".into(), request_id: p.request_id, ok: true, quiescent: true, ..Default::default() }); }
                            executor_api::Command::Invoke(inv) => {
                                let body = br#"{"outputs":{}}"#;
                                let _ = fs::write(inv.spool.join(device_executor::RESULT_DOCUMENT), body);
                                let _ = send(&report(&gpu_str, inc, vec![executor_api::ResidentModel { construction: inv.construction, holds_ram: true, ..Default::default() }]));
                                let _ = send(&executor_api::Frame {
                                    reply: "invoke".into(), request_id: inv.request_id, ok: true, quiescent: true,
                                    outcome: Some(executor_api::Outcome { terminal: "succeeded".into(), origin: String::new(), code: String::new(), message: String::new(), traceback: String::new(), paused_checkpoint: None }),
                                    result_ref: Some(executor_api::ResultRef { digest: format!("sha256:{}", tensorfs::sha256::hex_digest(body)), length: body.len() as u64, inline_json: None }),
                                    ..Default::default()
                                });
                            }
                            _ => {}
                        }
                    }
                });
                Ok(Some(SpawnedWorker::new(
                    executor_api::Hello { option_b_worker: 1, gpu_uuid: gpu.0.clone(), worker_incarnation: inc, ..Default::default() },
                    engine_stream, writer, Some(worker_pid), None, worker_root, None, None,
                )))
            }
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let writer = open_active_writer(&dir.path().join("store"));
        let handle = writer.lock().unwrap().handle();
        let blob_a = handle.put_bytes(&vec![0xAAu8; 4096]).expect("put a");
        let blob_b = handle.put_bytes(&vec![0xBBu8; 8192]).expect("put b");
        let store = Arc::new(writer.lock().unwrap().store().clone());
        let mut cfg: GpuConfig = serde_json::from_value(serde_json::json!({ "devices": "0" })).unwrap();
        cfg.inventory = vec![crate::machine::receipt::Gpu {
            device_index: 0, device_name: "Mock GPU 0".into(), device_uuid: "GPU-evict-0".into(),
            driver_version: "570.0".into(), memory_bytes: 32 << 30, pci_bus_id: "0000:01:00.0".into(), compute_cap: "8.9".into(), memory_class: "discrete".into(),
        }];
        let released = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
        let (computer, asked) = (Arc::new(Mutex::new(memory::Look::default())), Arc::new(Mutex::new(Vec::new())));
        let spawner = Arc::new(EvictTestSpawner { asked: Arc::clone(&asked), inc: AtomicU64::new(0), fail_load: Arc::new(Mutex::new(BTreeSet::from(["c-prewarm-fail".to_owned()]))), released: Arc::clone(&released), computer: Arc::clone(&computer), root: dir.path().join("workers") });
        let pool = Pool::new_with_spawner(&dir.path().join("pool"), cfg, store.clone(), Some(spawner)).expect("pool");
        pool.set_store_writer(Arc::clone(&writer));
        let engine = Engine::open(&dir.path().join("exec"), store).expect("engine");

        let (strassen_bin, custom_bin) = (dir.path().join("stub-runtime"), dir.path().join("nonexec-worker"));
        fs::write(&strassen_bin, b"stub").unwrap();
        fs::set_permissions(&strassen_bin, fs::Permissions::from_mode(0o755)).unwrap();
        fs::write(&custom_bin, b"not-an-executable-elf").unwrap();
        fs::set_permissions(&custom_bin, fs::Permissions::from_mode(0o755)).unwrap();
        fs::write(dir.path().join("custom.wasm"), b"\0asm").unwrap();

        let gens_dir = dir.path().join("gens");
        let iface = serde_json::json!({"format": "cozy.package.interface/1", "application": "demo:app", "entrypoints": [{"name": "generate", "models": []}]});
        crate::published::publish_native_generation(&gens_dir, "44444444444444444444444444444444", "_/demo", "0.30.0", &iface, "sha256:demo", &crate::native_executor::NativeExecutor::StrassenMultiCall(strassen_bin)).unwrap();
        let custom_gpu = crate::native_executor::NativeExecutor::StrassenWasm {
            binary: custom_bin,
            multi_call: false,
            wasm_module: dir.path().join("custom.wasm"),
            wasm_sha256: "c".repeat(64),
            uses_custom_gpu_kernels: true,
        };
        crate::published::publish_native_generation(&gens_dir, "55555555555555555555555555555555", "_/custom-kernels", "0.30.0", &iface, "sha256:custom", &custom_gpu).unwrap();
        let catalog = crate::catalog::Catalog::new(&gens_dir).unwrap();
        let (held_strassen, held_custom) = (catalog.resolve("44444444444444444444444444444444").unwrap(), catalog.resolve("55555555555555555555555555555555").unwrap());

        let wait_pred = |mut pred: Box<dyn FnMut() -> bool>| {
            let deadline = Instant::now() + std::time::Duration::from_secs(4);
            while Instant::now() < deadline && !pred() { std::thread::sleep(std::time::Duration::from_millis(10)); }
            assert!(pred());
        };
        let make_plan = |held: &HeldGeneration, construction: &str, sha: &str, bytes: u64| {
            let mut p = Plan {
                id: format!("p-{construction}"), construction: construction.into(), executor: String::new(), executor_binary: None,
                installation: "m".into(), generation: held.record.identity.clone(), entrypoint: "generate".into(),
                slots: vec![PlanSlot { binding: Binding { application: held.record.application.clone(), snapshot: sha.to_owned(), ..Binding::default() }, lane: "bf16".into(), precision: "bf16".into(), selected_encoded_bytes: bytes, on_demand: false, adapted: None, view: None }],
                sources: vec![], unbound: BTreeMap::new(), degree: 1,
            };
            p.bind_native_executor(held.record.native_executor.as_ref()).unwrap();
            p
        };
        let acquire_grant = |priority: Priority, construction: &str| {
            let (tx, rx) = std::sync::mpsc::channel();
            pool.scheduler().submit_job(
                JobSpec { id: pool.host_budget.alloc_job_id(), priority, model_key: construction.into(), allowed_widths: vec![1], ..JobSpec::default() },
                JobMeta::default(), JobAction::OnDispatch(Box::new(move |r| { let _ = tx.send(r); })),
            );
            rx.recv().unwrap().unwrap()
        };
        let wait_idle = || wait_pred(Box::new(|| pool.scheduler().gpu_occupancy().first().is_some_and(|o| !o.out_of_service && !o.busy && o.worker_pid.is_some())));
        wait_idle();

        // 1. Prewarm failure releases lease immediately -> 0 leases leaked.
        assert!(pool.prewarm_on_gpu(&engine, &held_strassen, make_plan(&held_strassen, "c-prewarm-fail", &blob_a.sha256, 4096), acquire_grant(Priority::Batch, "c-prewarm-fail"), &[]).is_err());
        assert_eq!(lease_counts(&writer), (0, 0));
        assert!(pool.active_worker_leases().is_empty());

        // 2. Prewarm success binds 1 bounded lease; evict_idle() returns lease count to 0.
        wait_idle();
        pool.prewarm_on_gpu(&engine, &held_strassen, make_plan(&held_strassen, "c-prewarm-dit", &blob_a.sha256, 4096), acquire_grant(Priority::Batch, "c-prewarm-dit"), &[]).expect("prewarm ok");
        assert_eq!(lease_counts(&writer), (1, 4096));
        wait_idle();
        pool.evict_idle().expect("evict_idle");
        assert_eq!(lease_counts(&writer), (0, 0));
        assert!(released.lock().unwrap().iter().any(|v| v.iter().any(|c| c == "c-prewarm-dit")));

        // 3. P1-11: isolated custom-GPU grant releases idle permanent worker's warm DiT BEFORE spawn,
        //    while active-permanent-GPU guard protects Tier-1/Tier-2 active permanent workers.
        pool.prewarm_on_gpu(&engine, &held_strassen, make_plan(&held_strassen, "c-resident-dit", &blob_a.sha256, 4096), acquire_grant(Priority::Batch, "c-resident-dit"), &[]).expect("prewarm resident");
        assert_eq!(lease_counts(&writer), (1, 4096));
        wait_idle();
        released.lock().unwrap().clear();

        let g_guard = acquire_grant(Priority::Interactive, "c-custom-guard");
        let active_guard = pool.mark_permanent_gpus_active(&g_guard.gang_gpus);
        assert_eq!(pool.evict_idle_permanent_for_grant(&g_guard, None), 0);
        assert!(released.lock().unwrap().is_empty() && lease_counts(&writer) == (1, 4096));
        // What it holds beside a call it lets go of only after that, so no download may count on it before.
        let worker = pool.scheduler().gpu_occupancy()[0].worker_pid.unwrap();
        let held = ExecutorModels { line: Some(device_executor::Line::closed()), constructions: BTreeMap::from([("c-resident-dit".into(), vec![blob_a.sha256.clone()])]), ..Default::default() };
        let was = pool.models.lock().unwrap().insert(worker, held);
        assert!(pool.executor_models().contains_key(&worker) && !pool.idle_models().contains_key(&worker));
        drop(active_guard);
        assert!(pool.idle_models().contains_key(&worker));
        match was { Some(was) => pool.models.lock().unwrap().insert(worker, was), None => pool.models.lock().unwrap().remove(&worker) };
        g_guard.finish(true, "");
        wait_idle();

        let rec_custom = engine.accept_runs("u", vec![crate::journal::Accepting {
            id: "run-standalone-custom", digest: "sha256:run-standalone-custom",
            invocation: crate::journal::Invocation { package: "_/custom-kernels".into(), entrypoint: "generate".into(), gpus: 1, priority: api::machine::Priority::Interactive, ..Default::default() },
            objects: &[], spec: b"{}",
        }], false).unwrap().into_iter().next().unwrap().unwrap().0;
        let files = pool.takes(&rec_custom, &held_custom, &make_plan(&held_custom, "c-custom-run", &blob_b.sha256, 8192), true)(&engine, &rec_custom.id).unwrap();
        assert!(pool.execute_standalone_worker(&engine, &rec_custom.id, catalog.resolve("55555555555555555555555555555555").unwrap(), make_plan(&held_custom, "c-custom-run", &blob_b.sha256, 8192), Some(acquire_grant(Priority::Interactive, "c-custom-run")), None, files).is_err());
        wait_pred(Box::new(|| lease_counts(&writer) == (0, 0)));
        assert!(released.lock().unwrap().iter().any(|v| v.iter().any(|c| c == "c-resident-dit")));

        // 4. A foreground run that its worker had too little memory for has an unrelated idle preload leave first.
        wait_idle();
        let mut preload = make_plan(&held_strassen, "", &blob_a.sha256, 4096);
        let lora = Applied { model: "org/lora".into(), strength: 0.8, components: vec!["transformer".into()], layers: 1 };
        preload.slots[0].adapted = Some(Adapted { model: "org/base".into(), adapters: vec![lora] });
        preload.construction = construction(&preload.generation, &preload.slots, 1).unwrap();
        let (preloaded, digest) = (preload.construction.clone(), built(&preload.generation, &preload.slots, 1).unwrap());
        pool.prewarm_on_gpu(&engine, &held_strassen, preload, acquire_grant(Priority::Batch, &preloaded), &[]).expect("prewarm bg");
        assert_eq!(lease_counts(&writer), (1, 4096));
        wait_idle();
        released.lock().unwrap().clear();

        let rec_fg = engine.accept_runs("u", vec![crate::journal::Accepting {
            id: "run-fg-qwen", digest: "sha256:run-fg-qwen",
            invocation: crate::journal::Invocation { package: "_/demo".into(), entrypoint: "generate".into(), gpus: 1, ..Default::default() },
            objects: &[], spec: b"{}",
        }], false).unwrap().into_iter().next().unwrap().unwrap().0;
        let fg_plan = make_plan(&held_strassen, "c-fg-qwen", &blob_b.sha256, 8192);
        engine.bind_prepared(&rec_fg.id, rec_fg.invocation.clone(), &fg_plan.id, Default::default(), None).unwrap();
        engine.with_journal(|journal| journal.claim(&rec_fg.id, 1)).unwrap();
        engine.wait_for_vram(&rec_fg.id, 8192).unwrap();
        let rec_fg = engine.get(&rec_fg.id).unwrap();
        let fg_spec = pool.build_job_spec(&engine, &rec_fg, &held_strassen, &fg_plan);
        pool.submit_gpu_run(&engine, &rec_fg, catalog.resolve("44444444444444444444444444444444").unwrap(), fg_plan, fg_spec, None).unwrap();
        wait_pred(Box::new(|| engine.get(&rec_fg.id).unwrap().state == State::Completed));
        assert!(released.lock().unwrap().iter().any(|v| v.iter().any(|c| c == &preloaded)));
        // cl-1735: the scheduler's journal and memory.log call it by the same name.
        let holds = |text: &str| crate::execution::tests::scan_dir_for_canaries(dir.path(), &[text.as_bytes()]).0;
        for file in [crate::scheduler::SCHEDULER_WAL_FILE, "memory.log"] {
            assert!(holds(&preloaded).iter().any(|at| at.to_string_lossy().contains(file)), "{file}");
        }
        assert_eq!(holds(digest.trim_start_matches("gpu-")), Vec::<PathBuf>::new());
        wait_pred(Box::new(|| lease_counts(&writer) == (1, 8192)));
        wait_idle();

        // 5. cr-514: another program takes this computer's RAM, and the loaded model holds some. In use it's asked to give some
        // back. If nothing comes for a whole look, nobody can help: logged once, however often it looks. The run's end is a
        // look too. It may still count as a call then, and for the little that's missing its model stays. For much it goes.
        released.lock().unwrap().clear();
        *computer.lock().unwrap() = memory::Look { available: 20 << 30, outside: 13 << 30, reserve: 14 << 30, ..Default::default() };
        let seen = Arc::clone(&computer);
        let host = memory::Host::watch_with(HostMode::Shared, &pool.notes, move || *seen.lock().unwrap()).expect("watch");
        let (short, watched) = (Arc::clone(&pool), Arc::clone(&host));
        let events = memory::react(Arc::clone(&host), move || short.host_short(&watched)).expect("react");
        pool.scheduler().set_wake_callback(woken(Some(Arc::clone(&host)), Arc::downgrade(&engine)));
        let shortages = || {
            let log = fs::read_to_string(dir.path().join("store/logs/memory.log")).expect("memory log");
            let notes = log.lines().filter_map(|line| serde_json::from_str::<serde_json::Value>(line.split_once(' ')?.1).ok());
            notes.filter(|note| note["event"] == "host_short").map(|note| (note["missing"].as_u64().unwrap(), note["models"].to_string())).collect::<Vec<_>>()
        };
        let running = acquire_grant(Priority::Interactive, "c-fg-qwen");
        let look_often = || for _ in 0..5 {
            host.nudge();
            std::thread::sleep(std::time::Duration::from_millis(20));
        };
        look_often();
        wait_pred(Box::new(|| asked.lock().unwrap().contains(&GiveBackRam { bytes: 1 << 30, needed: 0 })));
        assert_eq!(shortages(), []);
        computer.lock().unwrap().outside = 2 << 30;
        wait_pred(Box::new(|| { host.nudge(); shortages() == [(12 << 30, "[]".to_owned())] }));
        assert_eq!(asked.lock().unwrap().last(), Some(&GiveBackRam { bytes: 12 << 30, needed: 3 << 29 }));
        assert_eq!((released.lock().unwrap().clone(), lease_counts(&writer)), (vec![], (1, 8192)), "a model was let go during its run");
        *computer.lock().unwrap() = memory::Look { available: 20 << 30, outside: (14 << 30) - (39 << 20), reserve: 14 << 30, calls: 1, ..Default::default() };
        // The look before found much missing. It has been dealt with once this one is.
        wait_pred(Box::new(|| { host.nudge(); asked.lock().unwrap().last() == Some(&GiveBackRam { bytes: 39 << 20, needed: 0 }) }));
        running.finish(true, "");
        wait_idle();
        look_often();
        assert_eq!((released.lock().unwrap().clone(), lease_counts(&writer)), (vec![], (1, 8192)), "the model that has just answered was let go");
        computer.lock().unwrap().outside = 2 << 30;
        wait_pred(Box::new(|| { host.nudge(); shortages() == [(12 << 30, "[]".to_owned()), (12 << 30, r#"["c-fg-qwen"]"#.to_owned())] }));
        // The next one too, and others come to the last of the RAM: its worker ends, and the scheduler starts another.
        let worker = || pool.scheduler().gpu_occupancy()[0].worker_incarnation;
        let (first, last) = (worker(), acquire_grant(Priority::Interactive, "c-last"));
        computer.lock().unwrap().outside = 512 << 20;
        wait_pred(Box::new(|| { host.nudge(); worker() > first }));
        last.finish(false, "its worker ended");
        // Nothing starts before there is some again.
        let ((tx, next), id) = (std::sync::mpsc::channel(), pool.host_budget.alloc_job_id());
        pool.scheduler().submit_job(
            JobSpec { id, model_key: "c-next".into(), allowed_widths: vec![1], ..JobSpec::default() },
            JobMeta::default(), JobAction::OnDispatch(Box::new(move |r| { let _ = tx.send(r); })),
        );
        wait_pred(Box::new(|| pool.scheduler().waits_for_ram(id)));
        assert!(next.try_recv().is_err());
        computer.lock().unwrap().outside = 20 << 30;
        next.recv().unwrap().unwrap().finish(true, "");
        drop(events);
        host.stop();
        assert_eq!((released.lock().unwrap().clone(), lease_counts(&writer)), (vec![vec!["c-fg-qwen".to_owned()]], (0, 0)));
        pool.evict_idle().expect("final evict");
        assert_eq!(lease_counts(&writer), (0, 0));
        pool.stop().expect("stop pool");
    }

    #[test]
    fn p1_10_build_job_spec_advertises_nonzero_vram_demand() {
        const GIB: u64 = 1 << 30;
        let dir = tempfile::tempdir().expect("tempdir");
        let store = crate::storage::open(&dir.path().join("store")).expect("store");
        let mut cfg48: GpuConfig = serde_json::from_value(serde_json::json!({ "devices": "0" })).unwrap();
        cfg48.inventory = vec![crate::machine::receipt::Gpu {
            device_index: 0, device_name: "GPU 0".into(), device_uuid: "GPU-vram-0".into(),
            driver_version: "570.0".into(), memory_bytes: 48 * GIB, pci_bus_id: "0000:01:00.0".into(), compute_cap: "8.9".into(), memory_class: "discrete".into(),
        }];
        let pool48 = Pool::new(&dir.path().join("pool48"), cfg48.clone(), store.clone()).expect("pool48");
        pool48.host_budget.set_budget_bytes(128 * GIB);
        let mut cfg6 = cfg48;
        cfg6.gpu_memory_limit = Some(6 * GIB);
        let pool6 = Pool::new(&dir.path().join("pool6"), cfg6, store.clone()).expect("pool6");
        pool6.host_budget.set_budget_bytes(128 * GIB);
        let engine = Engine::open(&dir.path().join("exec"), store).expect("engine");

        let bin = dir.path().join("dummy-bin");
        fs::write(&bin, b"stub").unwrap();
        #[cfg(unix)]
        fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).unwrap();
        let gens_dir = dir.path().join("gens");
        let h3 = api::builtins::find_by_application("h3:app").expect("h3 builtin");
        crate::published::publish_native_generation(&gens_dir, "66666666666666666666666666666666", "_/minimax-h3", "0.30.0", &h3.interface_value(), "sha256:h3", &crate::native_executor::NativeExecutor::StrassenMultiCall(bin.clone())).unwrap();
        let catalog = crate::catalog::Catalog::new(&gens_dir).unwrap();
        let held_h3 = catalog.resolve("66666666666666666666666666666666").unwrap();
        let accept = |id: &str, prio: api::machine::Priority| {
            engine.accept_runs("u", vec![crate::journal::Accepting {
                id, digest: &format!("sha256:{id}"),
                invocation: crate::journal::Invocation { package: "_/minimax-h3".into(), entrypoint: "generate".into(), gpus: 1, priority: prio, ..Default::default() },
                objects: &[], spec: b"{}",
            }], false).unwrap().into_iter().next().unwrap().unwrap().0
        };
        let mk_plan = |held: &HeldGeneration, bytes: u64| {
            let mut p = Plan {
                id: format!("p-{bytes}"), construction: format!("c-{bytes}"), executor: String::new(), executor_binary: None,
                installation: "m".into(), generation: held.record.identity.clone(), entrypoint: "generate".into(),
                slots: vec![PlanSlot { binding: Binding { application: held.record.application.clone(), ..Binding::default() }, lane: "bf16".into(), precision: "bf16".into(), selected_encoded_bytes: bytes, on_demand: false, adapted: None, view: None }],
                sources: vec![], unbound: BTreeMap::new(), degree: 1,
            };
            p.bind_native_executor(held.record.native_executor.as_ref()).unwrap();
            p
        };

        // Strassen streaming admission is capped at 4 GiB per rank; uncapped demand adds activation overhead (`B5`).
        let h3_spec = pool48.build_job_spec(&engine, &accept("r-h3", api::machine::Priority::Normal), &held_h3, &mk_plan(&held_h3, 24 * GIB));
        assert_eq!((h3_spec.per_rank_vram_bytes, h3_spec.concurrent_vram_bytes), (4 * GIB, 27 * GIB));
        let h3_cap6 = pool6.build_job_spec(&engine, &accept("r-h3-6g", api::machine::Priority::Normal), &held_h3, &mk_plan(&held_h3, 24 * GIB));
        assert_eq!(h3_cap6.per_rank_vram_bytes, 4 * GIB);

        // `_/birefnet` declares a 784 MiB activation floor so fp16 weights (~419 MiB) budget ~1,203 MiB
        // in both `per_rank_vram_bytes` and `concurrent_vram_bytes` (above the ~1,040 MiB real
        // Blackwell peak) without changing other models.
        const MIB: u64 = 1 << 20;
        let biref = api::builtins::find_by_application("birefnet:app").expect("birefnet builtin");
        crate::published::publish_native_generation(&gens_dir, "77777777777777777777777777777777", "_/birefnet", "0.30.0", &biref.interface_value(), "sha256:birefnet", &crate::native_executor::NativeExecutor::StrassenMultiCall(bin.clone())).unwrap();
        // Also verify a stale cached `_/birefnet` manifest lacking `min_activation_vram_mib` still
        // inherits the built-in 784 MiB floor via `entrypoint_capabilities_for_plan`.
        let mut stale_biref_iface = biref.interface_value();
        if let Some(funcs) = stale_biref_iface.get_mut("functions").and_then(serde_json::Value::as_array_mut) {
            for func in funcs {
                if let Some(caps) = func.get_mut("capabilities").and_then(serde_json::Value::as_object_mut) {
                    caps.remove("min_activation_vram_mib");
                }
            }
        }
        assert!(
            api::interface::entrypoint(&stale_biref_iface, "remove_background")
                .and_then(api::interface::function_capabilities)
                .is_some_and(|c| c.min_activation_vram_mib == 0),
            "stale fixture must omit min_activation_vram_mib"
        );
        crate::published::publish_native_generation(&gens_dir, "88888888888888888888888888888888", "_/birefnet", "0.30.0", &stale_biref_iface, "sha256:birefnet-stale", &crate::native_executor::NativeExecutor::StrassenMultiCall(bin)).unwrap();
        let catalog_biref = crate::catalog::Catalog::new(&gens_dir).unwrap();
        let held_biref = catalog_biref.resolve("77777777777777777777777777777777").unwrap();
        let held_biref_stale = catalog_biref.resolve("88888888888888888888888888888888").unwrap();
        let biref_rec = engine.accept_runs("u", vec![crate::journal::Accepting {
            id: "r-biref", digest: "sha256:r-biref",
            invocation: crate::journal::Invocation { package: "_/birefnet".into(), entrypoint: "remove_background".into(), gpus: 1, priority: api::machine::Priority::Normal, ..Default::default() },
            objects: &[], spec: b"{}",
        }], false).unwrap().into_iter().next().unwrap().unwrap().0;
        let mut biref_plan = mk_plan(&held_biref, 419 * MIB);
        biref_plan.entrypoint = "remove_background".into();
        let biref_spec = pool48.build_job_spec(&engine, &biref_rec, &held_biref, &biref_plan);
        assert_eq!(biref_spec.per_rank_vram_bytes, (419 + 784) * MIB);
        assert_eq!(biref_spec.concurrent_vram_bytes, (419 + 784) * MIB);
        assert_eq!(plan_incoming_vram_bytes(&held_biref, &biref_plan), (419 + 784) * MIB);

        let mut stale_plan = mk_plan(&held_biref_stale, 419 * MIB);
        stale_plan.entrypoint = "remove_background".into();
        let stale_spec = pool48.build_job_spec(&engine, &biref_rec, &held_biref_stale, &stale_plan);
        assert_eq!(stale_spec.per_rank_vram_bytes, (419 + 784) * MIB);
        assert_eq!(stale_spec.concurrent_vram_bytes, (419 + 784) * MIB);
        assert_eq!(plan_incoming_vram_bytes(&held_biref_stale, &stale_plan), (419 + 784) * MIB);

        // Other small models without a custom activation floor remain unchanged (419 MiB per-rank, +512 MiB concurrent).
        let small_h3_plan = mk_plan(&held_h3, 419 * MIB);
        let small_h3_spec = pool48.build_job_spec(&engine, &accept("r-h3-small", api::machine::Priority::Normal), &held_h3, &small_h3_plan);
        assert_eq!(small_h3_spec.per_rank_vram_bytes, 419 * MIB);
        assert_eq!(small_h3_spec.concurrent_vram_bytes, (419 + 512) * MIB);
        assert_eq!(plan_incoming_vram_bytes(&held_h3, &small_h3_plan), 419 * MIB);

        pool48.stop().expect("stop pool48");
        pool6.stop().expect("stop pool6");
    }

    #[cfg(unix)]
    #[derive(Default)]
    struct MockObsSpawner {
        inc: std::sync::atomic::AtomicU64, root: PathBuf,
        loads: Arc<Mutex<Vec<(PhysicalGpuId, String)>>>,
        released: Arc<Mutex<Vec<(PhysicalGpuId, Vec<String>)>>>,
        scopes: Arc<Mutex<Vec<Option<executor_api::ScopeId>>>>,
        ignore_release: Arc<Mutex<BTreeSet<PhysicalGpuId>>>,
        nvml_free: Arc<Mutex<BTreeMap<PhysicalGpuId, u64>>>,
        births: Arc<Mutex<BTreeMap<PhysicalGpuId, Birth>>>,
        /// The next invokes it refuses for want of memory: what is free then, and what it says the run needs.
        short: Arc<Mutex<Vec<(u64, u64)>>>,
        /// What the next run's answer says broke the GPU's context, and the worker isn't used again.
        fault: Arc<Mutex<Option<String>>>,
        /// What the models it has loaded keep of the computer's RAM.
        cached: Arc<Mutex<u64>>,
        /// The projects it was told to forget.
        forgot: Arc<Mutex<Vec<String>>>,
        /// What the next run shows before its answer, 20 ms after each other.
        shows: Arc<Mutex<Vec<executor_api::Frame>>>,
        /// The next run it's to compute pauses after four of eight steps, as soon as it's told.
        pauses: Arc<Mutex<Option<std::sync::mpsc::Receiver<()>>>>,
        /// Blocks `spawn_worker` before returning `Hello` so tests can cancel while a worker starts.
        spawn_gate: Arc<Mutex<Option<std::sync::mpsc::Receiver<()>>>>,
        /// Signals when `Command::Load` begins and blocks its reply until released.
        load_started: Arc<Mutex<Option<std::sync::mpsc::Sender<()>>>>,
        load_gate: Arc<Mutex<Option<std::sync::mpsc::Receiver<()>>>>,
        /// When set, the next `Invoke` signals `invoking`, waits for out-of-band `Command::Cancel`,
        /// signals `cancel_seen`, waits on `cancel_finish` (simulating finishing the active step),
        /// and replies `terminal: "canceled"`.
        cancel_seen: Arc<Mutex<Option<std::sync::mpsc::Sender<()>>>>,
        cancel_finish: Arc<Mutex<Option<std::sync::mpsc::Receiver<()>>>>,
        invoking: Arc<Mutex<Option<std::sync::mpsc::Sender<()>>>>,
        /// Out-of-band `Command::Cancel` request ids observed by the worker's reader thread.
        cancels: Arc<Mutex<Vec<String>>>,
    }
    #[cfg(unix)]
    impl crate::scheduler::shell::WorkerSpawner for MockObsSpawner {
        fn next_incarnation(&self, _: &PhysicalGpuId, min: u64) -> io::Result<u64> { Ok(self.inc.fetch_add(1, Ordering::AcqRel).saturating_add(1).max(min)) }
        fn spawn_worker(&self, gpu: &PhysicalGpuId, ord: u32, inc: u64, _: bool) -> io::Result<Option<crate::scheduler::shell::SpawnedWorker>> {
            const GIB: u64 = 1 << 30;
            if let Some(gate) = self.spawn_gate.lock().unwrap().take() {
                let _ = gate.recv();
            }
            let birth = self.births.lock().unwrap().get(gpu).cloned();
            let (pid, (engine_stream, mut peer_read)) = (birth.as_ref().map_or(42_000u32 + inc as u32, |b| b.pid), platform::ipc::pair()?);
            let (writer, mut peer_write) = (Arc::new(Mutex::new(engine_stream.try_clone()?)), peer_read.try_clone()?);
            let (pauses, states) = (Arc::clone(&self.pauses), peer_read.try_clone()?);
            let worker_root = self.root.join(format!("w-{inc}"));
            fs::create_dir_all(&worker_root)?;
            let (births, fault, cached, forgot, shows) = (Arc::clone(&self.births), Arc::clone(&self.fault), Arc::clone(&self.cached), Arc::clone(&self.forgot), Arc::clone(&self.shows));
            let (loads, released, scopes, ignore, free_map, short, g) = (Arc::clone(&self.loads), Arc::clone(&self.released), Arc::clone(&self.scopes), Arc::clone(&self.ignore_release), Arc::clone(&self.nvml_free), Arc::clone(&self.short), gpu.clone());
            let (load_started, load_gate, cancel_seen, cancel_finish, invoking, cancels) = (
                Arc::clone(&self.load_started), Arc::clone(&self.load_gate),
                Arc::clone(&self.cancel_seen), Arc::clone(&self.cancel_finish), Arc::clone(&self.invoking), Arc::clone(&self.cancels),
            );
            let cancel_state = Arc::new((Mutex::new((BTreeMap::<String, bool>::new(), false)), std::sync::Condvar::new()));
            let cancel_state_rx = Arc::clone(&cancel_state);
            let (cmd_tx, cmd_rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let mut reader = crate::seam::FrameReader::default();
                while let Ok(Some(raw)) = reader.read_body(&mut peer_read) {
                    let Ok(cmd) = executor_api::Command::decode(&raw) else { continue };
                    if matches!(&cmd, executor_api::Command::Invoke(inv) if inv.resume_checkpoint) {
                        let _ = platform::shm::recv_slab_fd(&peer_read);
                    }
                    match cmd {
                        // Mirror `gpu-worker`'s `mark_cancelled` (`cl-1385`): only mark ids already registered by `PrepareRequest`/`Invoke`.
                        executor_api::Command::Cancel(cancel) => {
                            cancels.lock().unwrap().push(cancel.request_id.clone());
                            let (lock, cv) = &*cancel_state_rx;
                            let mut st = lock.lock().unwrap();
                            if let Some(flag) = st.0.get_mut(&cancel.request_id) {
                                *flag = true;
                                cv.notify_all();
                            }
                        }
                        cmd => {
                            match &cmd {
                                executor_api::Command::PrepareRequest(p) => {
                                    cancel_state_rx.0.lock().unwrap().0.entry(p.request_id.clone()).or_insert(false);
                                }
                                executor_api::Command::Invoke(inv) => {
                                    cancel_state_rx.0.lock().unwrap().0.entry(inv.request_id.clone()).or_insert(false);
                                }
                                _ => {}
                            }
                            if cmd_tx.send(cmd).is_err() {
                                break;
                            }
                        }
                    }
                }
                let (lock, cv) = &*cancel_state_rx;
                lock.lock().unwrap().1 = true;
                cv.notify_all();
            });
            std::thread::spawn(move || {
                let mut active = BTreeMap::<String, Vec<String>>::new();
                let mut send = |f: &executor_api::Frame| serde_json::to_vec(f).ok().is_some_and(|b| crate::seam::write_body(&mut peer_write, &b).is_ok());
                let snap = |a: &BTreeMap<String, Vec<String>>| a.keys().map(|c| executor_api::ResidentModel { construction: c.clone(), gpu: ord, tier: executor_api::ResidencyTier::Gpu, holds_ram: *cached.lock().unwrap() > 0, ..Default::default() }).collect::<Vec<_>>();
                while let Ok(cmd) = cmd_rx.recv() {
                    match cmd {
                        executor_api::Command::Start(_) => { let _ = send(&executor_api::Frame { reply: "start".into(), ok: true, quiescent: true, ..Default::default() }); }
                        executor_api::Command::Load(l) => {
                            if let Some(tx) = load_started.lock().unwrap().take() {
                                let _ = tx.send(());
                            }
                            if let Some(rx) = load_gate.lock().unwrap().take() {
                                let _ = rx.recv();
                            }
                            loads.lock().unwrap().push((g.clone(), l.construction.clone()));
                            active.insert(l.construction, l.store_leases);
                            let _ = send(&executor_api::Frame { reply: "load".into(), ok: true, quiescent: true, resident_models: Some(snap(&active)), ..Default::default() });
                        }
                        executor_api::Command::Release(rel) => {
                            released.lock().unwrap().push((g.clone(), rel.constructions.clone()));
                            if !ignore.lock().unwrap().contains(&g) { for c in &rel.constructions { active.remove(c); } }
                            if *cached.lock().unwrap() > 0 {
                                let _ = send(&executor_api::Frame { event: Some(executor_api::Event::ResidencyReport), gpu_residency: vec![executor_api::GpuResidency { gpu: g.clone(), local_ordinal: ord, worker_incarnation: inc, nvml_free_bytes: 12 * GIB, host_ram_used_bytes: if active.is_empty() { 0 } else { *cached.lock().unwrap() }, resident_models: snap(&active), ..Default::default() }], ..Default::default() });
                            }
                        }
                        executor_api::Command::ForgetProject(gone) => forgot.lock().unwrap().push(gone.project),
                        executor_api::Command::Hello => {
                            let leases: Vec<String> = active.values().flatten().cloned().collect();
                            let _ = send(&executor_api::Frame { reply: "hello".into(), ok: true, quiescent: true, resident_models: Some(snap(&active)), hello: executor_api::Hello { option_b_worker: 1, gpu_uuid: g.0.clone(), worker_incarnation: inc, active_leases: leases, ..Default::default() }, ..Default::default() });
                        }
                        executor_api::Command::PrepareRequest(p) => { let _ = send(&executor_api::Frame { reply: "prepare_request".into(), request_id: p.request_id, ok: true, quiescent: true, ..Default::default() }); }
                        executor_api::Command::Invoke(inv) => {
                            scopes.lock().unwrap().push(inv.scope_id);
                            let res = snap(&active);
                            if let Some(finish_rx) = cancel_finish.lock().unwrap().take() {
                                if let Some(tx) = invoking.lock().unwrap().take() {
                                    let _ = tx.send(());
                                }
                                let (lock, cv) = &*cancel_state;
                                let mut st = lock.lock().unwrap();
                                while !st.1 && !st.0.get(&inv.request_id).copied().unwrap_or(false) {
                                    st = cv.wait(st).unwrap();
                                }
                                let closed = st.1;
                                st.0.remove(&inv.request_id);
                                drop(st);
                                if closed {
                                    break;
                                }
                                if let Some(tx) = cancel_seen.lock().unwrap().take() {
                                    let _ = tx.send(());
                                }
                                let _ = finish_rx.recv();
                                let outcome = executor_api::Outcome { terminal: "canceled".into(), origin: "request".into(), code: "canceled".into(), message: "canceled cleanly".into(), traceback: String::new(), paused_checkpoint: None };
                                let _ = send(&executor_api::Frame { reply: "invoke".into(), request_id: inv.request_id, ok: true, quiescent: true, resident_models: Some(res), outcome: Some(outcome), ..Default::default() });
                                continue;
                            }
                            let pause = pauses.lock().unwrap().take();
                            if let Some(told) = pause {
                                let _ = told.recv();
                                cancel_state.0.lock().unwrap().0.remove(&inv.request_id);
                                let outcome = executor_api::Outcome { terminal: "paused".into(), origin: String::new(), code: String::new(), message: String::new(), traceback: String::new(), paused_checkpoint: Some(executor_api::PausedCheckpoint { next_step: 4, total_steps: 8 }) };
                                let _ = send(&executor_api::Frame { reply: "invoke".into(), request_id: inv.request_id, ok: true, quiescent: true, resident_models: Some(res), outcome: Some(outcome), ..Default::default() });
                                let state = platform::shm::SharedSlab::create("state-of-a-render", 8).unwrap();
                                platform::shm::send_slab_fd(&states, &state.seal().unwrap()).unwrap();
                                continue;
                            }
                            let refused = short.lock().unwrap().pop();
                            if let Some((free, needs)) = refused {
                                cancel_state.0.lock().unwrap().0.remove(&inv.request_id);
                                let _ = send(&executor_api::Frame { event: Some(executor_api::Event::ResidencyReport), gpu_residency: vec![executor_api::GpuResidency { gpu: g.clone(), local_ordinal: ord, worker_incarnation: inc, nvml_free_bytes: free, ..Default::default() }], ..Default::default() });
                                let outcome = executor_api::Outcome { terminal: "refused".into(), origin: "runtime".into(), code: "device_out_of_memory".into(), message: "too little memory".into(), traceback: String::new(), paused_checkpoint: None };
                                let _ = send(&executor_api::Frame { reply: "invoke".into(), request_id: inv.request_id, ok: true, quiescent: true, resident_models: Some(res), needs_free_bytes: Some(needs), outcome: Some(outcome), ..Default::default() });
                                continue;
                            }
                            let free = free_map.lock().unwrap().get(&g).copied().unwrap_or(12 * GIB);
                            let _ = send(&executor_api::Frame { event: Some(executor_api::Event::ResidencyReport), gpu_residency: vec![executor_api::GpuResidency { gpu: g.clone(), local_ordinal: ord, worker_incarnation: inc, nvml_free_bytes: free, varena_reclaimable_bytes: 5 * GIB, host_ram_used_bytes: *cached.lock().unwrap(), resident_models: res.clone(), ..Default::default() }], ..Default::default() });
                            if let Some(why) = fault.lock().unwrap().take() {
                                cancel_state.0.lock().unwrap().0.remove(&inv.request_id);
                                births.lock().unwrap().remove(&g);
                                let _ = send(&executor_api::Frame {
                                    reply: "invoke".into(), request_id: inv.request_id, ok: false, quiescent: false, poisoned: why.clone(),
                                    outcome: Some(executor_api::Outcome { terminal: "failed".into(), origin: "runtime".into(), code: CUDA_CONTEXT_POISONED_CODE.into(), message: why, traceback: String::new(), paused_checkpoint: None }), ..Default::default()
                                });
                                continue;
                            }
                            for shown in std::mem::take(&mut *shows.lock().unwrap()) {
                                let _ = send(&executor_api::Frame { event: Some(executor_api::Event::Progress), kind: executor_api::Kind::Progress, request_id: inv.request_id.clone(), ..shown });
                                std::thread::sleep(std::time::Duration::from_millis(20));
                            }
                            let body = br#"{"outputs":{}}"#;
                            // As the real one does (`finalize_spool_result`): it writes into the run's folder itself, and says what the system told it.
                            let wrote = if inv.spool.as_os_str().is_empty() { Ok(()) } else { fs::write(inv.spool.join(device_executor::RESULT_DOCUMENT), body) };
                            cancel_state.0.lock().unwrap().0.remove(&inv.request_id);
                            if let Err(error) = wrote {
                                let outcome = executor_api::Outcome { terminal: "failed".into(), origin: "runtime".into(), code: "output_write_failed".into(), message: error.to_string(), traceback: String::new(), paused_checkpoint: None };
                                let _ = send(&executor_api::Frame { reply: "invoke".into(), request_id: inv.request_id, ok: true, quiescent: true, resident_models: Some(res), outcome: Some(outcome), ..Default::default() });
                                continue;
                            }
                            let _ = send(&executor_api::Frame {
                                reply: "invoke".into(), request_id: inv.request_id, ok: true, quiescent: true, resident_models: Some(res),
                                outcome: Some(executor_api::Outcome { terminal: "succeeded".into(), origin: String::new(), code: String::new(), message: String::new(), traceback: String::new(), paused_checkpoint: None }),
                                result_ref: Some(executor_api::ResultRef::from_canonical_bytes(format!("sha256:{}", tensorfs::sha256::hex_digest(body)), body)), ..Default::default()
                            });
                        }
                        _ => {}
                    }
                }
            });
            Ok(Some(crate::scheduler::shell::SpawnedWorker::new(executor_api::Hello { option_b_worker: 1, gpu_uuid: gpu.0.clone(), worker_incarnation: inc, ..Default::default() }, engine_stream, writer, Some(pid), birth, worker_root, None, None)))
        }
    }

    #[cfg(unix)]
    use api::machine::{LOCAL_PRIVATE_MARKER, LocalPrivateMarker, LocalPrivateStorage};

    /// A service with one GPU, whose worker answers whatever it's asked once `answers` is free, and whose journal gives up on a lock at once.
    /// It has no `Runs`, so a run it's to start keeps no spec: with one it would go back to preparing (`Journal::prepare_again`).
    #[cfg(unix)]
    struct OneGpu {
        dir: tempfile::TempDir,
        service: Arc<crate::service::Service>,
        answers: Arc<Mutex<BTreeMap<PhysicalGpuId, u64>>>,
        short: Arc<Mutex<Vec<(u64, u64)>>>,
        fault: Arc<Mutex<Option<String>>>,
        forgot: Arc<Mutex<Vec<String>>>,
        shows: Arc<Mutex<Vec<executor_api::Frame>>>,
        pauses: Arc<Mutex<Option<std::sync::mpsc::Receiver<()>>>>,
        load_started: Arc<Mutex<Option<std::sync::mpsc::Sender<()>>>>,
        load_gate: Arc<Mutex<Option<std::sync::mpsc::Receiver<()>>>>,
        cancel_seen: Arc<Mutex<Option<std::sync::mpsc::Sender<()>>>>,
        cancel_finish: Arc<Mutex<Option<std::sync::mpsc::Receiver<()>>>>,
        invoking: Arc<Mutex<Option<std::sync::mpsc::Sender<()>>>>,
        cancels: Arc<Mutex<Vec<String>>>,
        loads: Arc<Mutex<Vec<(PhysicalGpuId, String)>>>,
        cached: Arc<Mutex<u64>>,
        released: Arc<Mutex<Vec<(PhysicalGpuId, Vec<String>)>>>,
        /// One for each run its worker was asked to compute.
        scopes: Arc<Mutex<Vec<Option<executor_api::ScopeId>>>>,
        worker: std::process::Child,
    }
    #[cfg(unix)]
    impl OneGpu {
        const GENERATION: &str = "44444444444444444444444444444444";
        /// Its RAM budget, whatever the computer has that the tests run on.
        const RAM: u64 = 24 << 30;
        fn new() -> Self { Self::with(std::process::Command::new("sleep").arg("600")) }
        /// `worker` stands in for the worker's process, which takes no part in what it answers.
        fn with(worker: &mut std::process::Command) -> Self { Self::open(worker, None, crate::sealed_vault::no_swap, None) }
        /// A service whose GPU worker is still starting (`spawn_worker` blocked on `spawn_gate`).
        fn starting(spawn_gate: std::sync::mpsc::Receiver<()>) -> Self {
            Self::open(std::process::Command::new("sleep").arg("600"), None, crate::sealed_vault::no_swap, Some(spawn_gate))
        }
        /// A rental with an encrypted project open, and functions whose files take a share of its RAM budget (percent).
        /// A run of one without a GPU starts until it's stopped.
        #[cfg(target_os = "linux")]
        fn rental(takes: &[(&str, u64)]) -> Self { Self::rental_by(takes, crate::sealed_vault::no_swap) }
        /// Such a rental whose memory can go where `swap` says.
        #[cfg(target_os = "linux")]
        fn rental_by(takes: &[(&str, u64)], swap: fn() -> api::machine::Swap) -> Self {
            let functions = takes.iter().map(|&(name, percent)| {
                let bytes = Self::ram(percent) / 2;
                let files = bytes.div_ceil(api::output_capacity::DEFAULT_BYTES);
                let file = |n| serde_json::json!({"name": format!("file{n}"), "type": {"asset": "file"}, "asset_bound": {"max_bytes": bytes / files}});
                serde_json::json!({"name": name, "models": [], "result": {"fields": (0..files).map(file).collect::<Vec<_>>()}})
            });
            let machine = Self::open(std::process::Command::new("sleep").arg("600"), Some(functions.collect()), swap, None);
            machine.service.pool().unwrap().scheduler().files_room(u64::MAX);
            machine
        }
        #[cfg(target_os = "linux")]
        fn rental_with_calls(takes: &[(&str, u64)]) -> (Self, Arc<crate::calls::Calls>) {
            let machine = Self::rental(takes);
            let origin = crate::origin::Machine::new(crate::storage::open(&machine.dir.path().join("models")).unwrap(), None).unwrap();
            let calls = crate::calls::Calls::configure(&machine.service, origin, None).unwrap();
            (machine, calls)
        }
        #[cfg(target_os = "linux")]
        fn ram(percent: u64) -> u64 { Self::RAM / 100 * percent }
        const PROJECT: &str = "project:alpha";
        #[cfg(target_os = "linux")]
        fn in_project<R>(&self, f: impl FnOnce() -> R) -> R { crate::sealed_vault::within_scope(Self::PROJECT.into(), f) }
        /// A run of `function`, or a call of it by `caller`, on `gpus`.
        #[cfg(target_os = "linux")]
        fn takes(&self, id: &str, function: &str, gpus: u32, caller: Option<&str>) -> String {
            let engine = &self.service.engine;
            let invocation = crate::journal::Invocation { package: "_/demo".into(), module: "demo:app".into(), entrypoint: function.into(), generation: Self::GENERATION.into(), gpus, degree: gpus, parent: caller.unwrap_or_default().into(), ..Default::default() };
            let digest = format!("sha256:{}", tensorfs::sha256::hex_digest(id.as_bytes()));
            let run = match caller {
                Some(caller) => engine.accept_child("u", id, &digest, invocation, &engine.get(caller).unwrap(), Some(crate::journal::PREPARING)).unwrap().0,
                None => engine.accept_runs("u", vec![crate::journal::Accepting { id, digest: &digest, invocation, objects: &[], spec: &[] }], false).unwrap().remove(0).unwrap().0,
            };
            engine.bind_prepared(&run.id, run.invocation, "", Default::default(), None).unwrap().id
        }
        fn open(
            worker: &mut std::process::Command,
            rental: Option<Vec<serde_json::Value>>,
            swap: fn() -> api::machine::Swap,
            spawn_gate: Option<std::sync::mpsc::Receiver<()>>,
        ) -> Self {
            let dir = tempfile::tempdir().unwrap();
            let store = crate::storage::open(&dir.path().join("store")).unwrap();
            let gpu = PhysicalGpuId::new("GPU-one");
            let mut cfg: GpuConfig = serde_json::from_value(serde_json::json!({"devices": "0"})).unwrap();
            cfg.inventory = vec![crate::machine::receipt::Gpu { device_index: 0, device_name: "G0".into(), device_uuid: gpu.0.clone(), driver_version: "570.0".into(), memory_bytes: 16 << 30, pci_bus_id: "0000:01:00.0".into(), compute_cap: "8.9".into(), memory_class: "discrete".into() }];
            let worker = worker.spawn().unwrap();
            let birth = Birth::of(worker.id()).unwrap();
            let wait_for_worker = spawn_gate.is_none();
            let spawner = Arc::new(MockObsSpawner {
                root: dir.path().join("w"),
                births: Arc::new(Mutex::new(BTreeMap::from([(gpu, birth)]))),
                spawn_gate: Arc::new(Mutex::new(spawn_gate)),
                ..Default::default()
            });
            let (scopes, pauses) = (spawner.scopes.clone(), spawner.pauses.clone());
            let (load_started, load_gate, cancel_seen, cancel_finish, invoking, cancels) = (
                spawner.load_started.clone(), spawner.load_gate.clone(),
                spawner.cancel_seen.clone(), spawner.cancel_finish.clone(), spawner.invoking.clone(), spawner.cancels.clone(),
            );
            let (answers, short, fault, forgot, shows, loads, cached, released) = (spawner.nvml_free.clone(), spawner.short.clone(), spawner.fault.clone(), spawner.forgot.clone(), spawner.shows.clone(), spawner.loads.clone(), spawner.cached.clone(), spawner.released.clone());
            let bin = dir.path().join("stub-runtime");
            fs::write(&bin, if rental.is_some() { "#!/bin/sh\n[ \"$2\" != --connect ] || exec sleep 600\nexit 1\n" } else { "stub" }).unwrap();
            fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).unwrap();
            let zero_trace = rental.is_some();
            let functions = rental.unwrap_or_else(|| vec![serde_json::json!({"name": "generate", "models": []})]);
            let iface = serde_json::json!({"format": "cozy.package.interface/1", "application": "demo:app", "entrypoints": functions});
            crate::published::publish_native_generation(&dir.path().join("gens"), Self::GENERATION, "_/demo", "0.30.0", &iface, "sha256:demo", &crate::native_executor::NativeExecutor::StrassenMultiCall(bin)).unwrap();
            let encrypt = if zero_trace { api::config::EncryptObjects::Ephemeral } else { api::config::EncryptObjects::Off };
            let service = crate::service::Service::open_with_options(&dir.path().join("exec"), &dir.path().join("gens"), 4, store.clone(), zero_trace, encrypt, false, swap, false).unwrap();
            if zero_trace {
                service.engine.sealed_vault().unwrap().unlock_scope(Self::PROJECT, [0x77; 32], "u").unwrap();
                (cfg.zero_trace, cfg.ephemeral_root, cfg.memory_root) = (true, Some(service.engine.run_data_root().to_path_buf()), service.engine.memory_root().map(Path::to_path_buf));
            } else {
                service.engine.with_journal(|j| j.give_up_after(std::time::Duration::from_millis(20))).unwrap();
            }
            let pool = Pool::with_ram(&dir.path().join("pool"), cfg, store, Some(spawner as Arc<dyn crate::scheduler::shell::WorkerSpawner>), Self::RAM).unwrap();
            if wait_for_worker {
                // Its worker's start wakes nobody who waits for something else.
                let until = Instant::now() + std::time::Duration::from_secs(10);
                while pool.scheduler().gpu_occupancy().first().is_none_or(|on| on.out_of_service || on.worker_pid.is_none()) {
                    assert!(Instant::now() < until, "the worker never came up");
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                pool.scheduler().short_of_ram();
            }
            service.configure_pool(pool).unwrap();
            Self { dir, service, answers, short, fault, forgot, pauses, load_started, load_gate, cancel_seen, cancel_finish, invoking, cancels, shows, loads, cached, released, scopes, worker }
        }
        fn asks(&self, id: &str, generation: &str) -> String { self.asks_at(id, generation, Default::default()) }
        fn asks_at(&self, id: &str, generation: &str, priority: api::machine::Priority) -> String {
            let invocation = crate::journal::Invocation { package: "_/demo".into(), module: "demo:app".into(), entrypoint: "generate".into(), generation: generation.into(), gpus: 1, degree: 1, priority, ..Default::default() };
            let engine = &self.service.engine;
            let run = engine.accept_runs("u", vec![crate::journal::Accepting { id, digest: &format!("sha256:{}", tensorfs::sha256::hex_digest(id.as_bytes())), invocation, objects: &[], spec: &[] }], false).unwrap().into_iter().next().unwrap().unwrap().0;
            engine.bind_prepared(&run.id, run.invocation, "", Default::default(), None).unwrap().id
        }
        /// The monitor read the GPU: what is free there, and what other programs hold if the driver tells.
        fn reads(&self, free: u64, others: Option<u64>) {
            self.service.pool().unwrap().scheduler().free_memory_read(vec![(PhysicalGpuId::new("GPU-one"), FreeMemory { asked: Instant::now(), free, used: others.unwrap_or(0), others })]);
        }
        fn waits(&self, id: &str, why: &str) {
            let until = Instant::now() + std::time::Duration::from_secs(10);
            while self.service.engine.get(id).unwrap().waiting.as_deref() != Some(why) {
                let now = self.service.engine.get(id).unwrap();
                assert!(Instant::now() < until, "{:?} {:?} {:?}", now.state, now.waiting, now.failure);
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        }
        /// A plain project, open on this machine.
        fn project(&self, name: &str) -> LocalPrivateStorage {
            let view = self.dir.path().join(name);
            fs::create_dir(&view).unwrap();
            let storage = LocalPrivateStorage { project_id: crate::uuid::simple().to_string(), generation: 1, view_root: platform::durable::canonical(&view).unwrap(), ordinary: false };
            let marker = LocalPrivateMarker { format_version: 1, storage: storage.clone(), token: "a".repeat(64) };
            fs::write(view.join(LOCAL_PRIVATE_MARKER), serde_json::to_vec(&marker).unwrap()).unwrap();
            assert!(crate::private_io::admit(&self.service.engine, &storage, &marker.token, "u").unwrap());
            storage
        }
        /// A run of a project. Its record takes several pages, so writing its end needs new ones.
        fn asks_in(&self, storage: &LocalPrivateStorage, id: &str) -> io::Result<String> {
            self.asks_with(storage, id, 1)
        }
        fn asks_with(&self, storage: &LocalPrivateStorage, id: &str, gpus: u32) -> io::Result<String> {
            let invocation = crate::journal::Invocation { package: "_/demo".into(), module: "demo:app".into(), entrypoint: "generate".into(), generation: Self::GENERATION.into(), gpus, degree: gpus, local_private: Some(storage.clone()), lane: "l".repeat(60_000), ..Default::default() };
            let engine = &self.service.engine;
            let run = engine.accept_runs("u", vec![crate::journal::Accepting { id, digest: &format!("sha256:{id}"), invocation, objects: &[], spec: &[] }], false)?.remove(0)?.0;
            Ok(engine.bind_prepared(&run.id, run.invocation, "", Default::default(), None)?.id)
        }
        /// Another program's connection to the journal.
        fn journal(&self) -> rusqlite::Connection {
            rusqlite::Connection::open_with_flags(self.dir.path().join("exec/execution/executions.sqlite3"), rusqlite::OpenFlags::SQLITE_OPEN_READ_WRITE).unwrap()
        }
        fn invokes(&self, count: usize) {
            let until = Instant::now() + std::time::Duration::from_secs(10);
            while self.scopes.lock().unwrap().len() < count {
                assert!(Instant::now() < until, "worker did not reach invoke #{count}");
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
        fn comes_to(&self, id: &str, state: State) {
            let until = Instant::now() + std::time::Duration::from_secs(10);
            while self.service.engine.get(id).unwrap().state != state {
                let run = self.service.engine.get(id).unwrap();
                assert!(Instant::now() < until, "run {id} is still {:?}, not {state:?}: {:?} {:?}", run.state, run.waiting_reason, run.failure);
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        }
    }
    #[cfg(unix)]
    impl OneGpu {
        /// Run `id` breaks the GPU, its worker's process stays a moment longer, and the run ends as `state` once it's gone.
        fn ends_with_its_worker(&mut self, id: &str, state: State) {
            let engine = self.service.engine.clone();
            let until = Instant::now() + std::time::Duration::from_secs(10);
            while engine.owns_key(&engine.run_key(id)) || engine.get(id).unwrap().pending_completion.is_none() {
                assert!(Instant::now() < until, "run {id} doesn't wait for its worker: {:?}", engine.get(id).unwrap().state);
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            std::thread::sleep(std::time::Duration::from_millis(200));
            assert_eq!(engine.get(id).unwrap().state, State::Running);
            let passes = engine.activity_epoch();
            std::thread::sleep(std::time::Duration::from_millis(200));
            let passes = engine.activity_epoch() - passes;
            assert!(passes < 5, "dispatch was woken {passes} times in 200 ms while a worker exits");
            self.worker.kill().unwrap();
            self.worker.wait().unwrap();
            self.comes_to(id, state);
        }
    }
    #[cfg(unix)]
    impl Drop for OneGpu {
        fn drop(&mut self) {
            let _ = self.service.force_stop();
            let _ = self.worker.kill();
            let _ = self.worker.wait();
        }
    }

    /// cl-1562: a run that was sent before an update came, and can start only while it installs, stays in line until it has ended.
    #[cfg(unix)]
    #[test]
    fn a_run_sent_before_an_update_starts_after_it() {
        const GIB: u64 = 1 << 30;
        let machine = OneGpu::new();
        let engine = &machine.service.engine;
        let lifecycle = crate::machine::lifecycle::Lifecycle::open(machine.dir.path().join("idle.json"), true, true, 900_000, false).unwrap();
        let (holding, activity) = (lifecycle.clone(), Arc::downgrade(engine));
        machine.service.hold_while(move || holding.holding());
        lifecycle.on_change(move || activity.upgrade().iter().for_each(|engine| engine.notify_activity()));
        machine.reads(12 * GIB, Some(0));
        machine.short.lock().unwrap().push((GIB, 5 * GIB));
        let run = machine.asks("short", OneGpu::GENERATION);
        machine.waits(&run, "waiting for GPU memory: 1.0 GiB free, needs 5.0 GiB");
        let attempts = engine.get(&run).unwrap().attempt;
        let update = lifecycle.hold().unwrap();
        assert!(engine.started_for_drain().is_empty(), "the update has nothing to wait for");
        machine.reads(6 * GIB, Some(9 * GIB));
        // The scheduler gives it the GPU, and it leaves the scheduler's queue.
        let (key, until) = (engine.run_key(&run), Instant::now() + std::time::Duration::from_secs(10));
        while machine.service.job(&key).is_some() {
            assert!(Instant::now() < until, "it's still in the scheduler's queue");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let held = engine.get(&run).unwrap();
        assert_eq!((held.state, held.attempt), (State::Queued, attempts));
        machine.waits(&run, "waiting for this machine to finish updating");
        drop(update);
        machine.comes_to(&run, State::Completed);
    }

    /// cl-1585: an encrypted project's files count in the computer's RAM, with a GPU or without. Of two runs that each fit and both
    /// don't, one waits for the other's end.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_run_whose_files_do_not_fit_beside_anothers_waits_for_its_end() {
        const WAITS: &str = "waiting for memory for its files";
        let machine = OneGpu::rental(&[("most", 60)]);
        machine.in_project(|| {
            let answers = machine.answers.lock().unwrap();
            let first = machine.takes("first", "most", 1, None);
            machine.comes_to(&first, State::Running);
            let second = machine.takes("second", "most", 0, None);
            machine.waits(&second, WAITS);
            drop(answers);
            machine.comes_to(&first, State::Completed);
            machine.comes_to(&second, State::Starting);
            let third = machine.takes("third", "most", 1, None);
            machine.waits(&third, WAITS);
            machine.service.engine.cancel(&second, "u").unwrap();
            machine.comes_to(&third, State::Completed);
        });
        let pool = machine.service.pool().unwrap();
        assert!(pool.fits_in_memory(1).is_ok() && pool.fits_in_memory(u64::MAX).unwrap_err().contains("more memory"));
        // What every executor shares: its folder with its logs is in memory, its place for temporary files isn't.
        let memory = machine.service.engine.memory_root().unwrap();
        assert!(pool.spawner_ctx.endpoint().unwrap().0.starts_with(memory) && !pool.spawner_ctx.ephemeral_tmp().unwrap().unwrap().starts_with(memory));
    }

    /// On a machine that keeps projects: while nobody has one open, what's in line there waits and the dispatcher rests. Once somebody has it
    /// open again it goes.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_line_waits_quietly_until_its_project_is_opened_again() {
        let machine = OneGpu::rental(&[("none", 0)]);
        let engine = &machine.service.engine;
        let vault = engine.sealed_vault().unwrap().clone();
        vault.keep();
        let opens = || vault.unlock_scope(OneGpu::PROJECT, [0x77; 32], "u").unwrap();
        let connected = vault.connect("u");
        opens();
        drop(connected);
        machine.in_project(|| {
            let runs = [0, 1].map(|gpus| machine.takes(&format!("run-{gpus}"), "none", gpus, None));
            for run in &runs { machine.waits(run, "waiting for its project to be opened"); }
            let before = engine.activity_epoch();
            std::thread::sleep(std::time::Duration::from_millis(500));
            assert!(engine.activity_epoch() - before < 5, "{} rounds for nothing", engine.activity_epoch() - before);

            let _connected = vault.connect("u");
            opens();
            machine.comes_to(&runs[0], State::Starting);
            machine.comes_to(&runs[1], State::Completed);

            // Its person follows a run already as their new Status stream begins, which takes away what was open.
            let _following = vault.enter(OneGpu::PROJECT, "u").unwrap();
            let _again = vault.connect("u");
            assert!(vault.enter(OneGpu::PROJECT, "u").is_none());
            let later = machine.takes("later", "none", 1, None);
            machine.comes_to(&later, State::Completed);
        });
    }

    /// cl-1585: a host may begin to swap at any time. From then on no run of an encrypted project starts there, on a GPU or without, though it
    /// was in line before, and each says why; the one that runs goes on.
    #[cfg(target_os = "linux")]
    #[test]
    fn once_memory_can_go_to_a_disk_no_encrypted_projects_run_starts() {
        use std::sync::atomic::AtomicBool;
        static SWAPS: AtomicBool = AtomicBool::new(false);
        let machine = OneGpu::rental_by(&[("most", 60), ("none", 0)], || if SWAPS.load(Ordering::Acquire) { api::machine::Swap::Disk } else { api::machine::Swap::Off });
        let engine = &machine.service.engine;
        machine.in_project(|| {
            let answers = machine.answers.lock().unwrap();
            let first = machine.takes("first", "most", 1, None);
            machine.comes_to(&first, State::Running);
            let waits = machine.takes("waits", "most", 0, None);
            machine.waits(&waits, "waiting for memory for its files");
            let behind = machine.takes("behind", "none", 1, None);
            let until = Instant::now() + std::time::Duration::from_secs(10);
            while engine.get(&behind).unwrap().waiting.is_none() {
                assert!(Instant::now() < until, "it isn't in the GPU's line");
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            SWAPS.store(true, Ordering::Release);
            drop(answers);
            machine.comes_to(&first, State::Completed);
            for run in [waits, behind, machine.takes("later", "none", 1, None)] {
                machine.comes_to(&run, State::Failed);
                let failure = engine.get(&run).unwrap().failure.unwrap();
                assert!(failure.contains("machine_swaps") && failure.contains(api::output_capacity::SWAPS), "{failure}");
            }
        });
        assert_eq!(engine.swap(), api::machine::Swap::Disk);
    }

    /// cl-1585: what an idle GPU's worker keeps loaded in the computer's RAM gives way to a run's files.
    #[cfg(target_os = "linux")]
    #[test]
    fn an_idle_workers_loaded_models_make_room_for_a_runs_files() {
        let machine = OneGpu::rental(&[("none", 0), ("most", 60)]);
        *machine.cached.lock().unwrap() = OneGpu::ram(70);
        machine.in_project(|| {
            let first = machine.takes("first", "none", 1, None);
            machine.comes_to(&first, State::Completed);
            assert!(machine.released.lock().unwrap().is_empty());
            let second = machine.takes("second", "most", 0, None);
            machine.comes_to(&second, State::Starting);
            assert_eq!(machine.released.lock().unwrap().len(), 1);
        });
    }

    /// cl-1585: two runs each wait for a call, whose files don't fit beside the runs' own. One call ends, so its run does, and the
    /// other call goes.
    #[cfg(target_os = "linux")]
    #[test]
    fn of_two_calls_that_fit_only_once_a_run_ends_one_goes() {
        for gpus in [[0, 1], [1, 0]] {
            let (machine, calls) = OneGpu::rental_with_calls(&[("caller", 30), ("call", 60)]);
            let engine = &machine.service.engine;
            machine.in_project(|| {
                let runs = ["a", "b"].map(|id| {
                    let run = machine.takes(id, "caller", 0, None);
                    machine.comes_to(&run, State::Starting);
                    run
                });
                let made = [0, 1].map(|at| {
                    let call = machine.takes(&format!("{}/0", ["a", "b"][at]), "call", gpus[at], Some(&runs[at]));
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    assert_eq!(engine.get(&call).unwrap().state, State::Queued, "run b still works");
                    calls.begin_in_process_wait(engine.run_key(&runs[at]));
                    call
                });
                machine.comes_to(&made[1], State::Failed);
                assert!(engine.get(&made[1]).unwrap().failure.unwrap().contains("machine_memory_small"));
                assert_eq!(engine.get(&made[0]).unwrap().state, State::Queued);
                engine.cancel(&runs[1], "u").unwrap();
                machine.comes_to(&made[0], if gpus[0] == 1 { State::Completed } else { State::Starting });
            });
        }
    }

    /// cl-1585: another run's files go after a dispatch pass found no room for a call, and before it ends that call for good.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_call_that_fits_at_the_last_moment_goes() {
        // On the GPU, the call before it goes first, and it still waits.
        for (gpus, made) in [(0, vec!["call"]), (1, vec!["none", "call"])] {
            let (machine, calls) = OneGpu::rental_with_calls(&[("none", 0), ("caller", 30), ("call", 60)]);
            let (engine, pool) = (&machine.service.engine, machine.service.pool().unwrap());
            machine.in_project(|| {
                let run = machine.takes("a", "caller", 0, None);
                machine.comes_to(&run, State::Starting);
                let others = pool.hold_files(engine, engine.run_key("another"), OneGpu::ram(70)).unwrap();
                let made: Vec<String> = made.iter().map(|function| machine.takes(&format!("a/{function}"), function, gpus, Some(&run))).collect();
                calls.begin_in_process_wait(engine.run_key(&run));
                std::thread::sleep(std::time::Duration::from_millis(100));
                assert!(made.iter().all(|call| engine.get(call).unwrap().state == State::Queued));
                let mut held = pool.files_held.lock().unwrap();
                engine.notify_activity();
                std::thread::sleep(std::time::Duration::from_millis(100)); // the pass wants to know what is held
                pool.scheduler.files_gone(others.job);
                held.remove(&others.run);
                drop(held);
                made.iter().for_each(|call| machine.comes_to(call, if gpus == 1 { State::Completed } else { State::Starting }));
            });
        }
    }

    /// cl-1585: of the calls that don't fit, one ends whose caller holds memory. A plain project's caller holds none.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_plain_projects_call_does_not_end_for_an_encrypted_ones_files() {
        const PLAIN: &str = "scratch:0123456789abcdef0123456789abcdef";
        let (machine, calls) = OneGpu::rental_with_calls(&[("none", 0), ("all", 100), ("call", 10)]);
        let engine = &machine.service.engine;
        fn plain<R>(f: impl FnOnce() -> R) -> R { crate::sealed_vault::within_scope(PLAIN.into(), f) }
        engine.sealed_vault().unwrap().unlock_scope(PLAIN, [0x78; 32], "u").unwrap();
        let other = plain(|| {
            let other = machine.takes("p", "none", 0, None);
            machine.comes_to(&other, State::Starting);
            other
        });
        let (run, call) = machine.in_project(|| {
            let run = machine.takes("a", "all", 0, None);
            machine.comes_to(&run, State::Starting);
            let call = machine.takes("a/0", "call", 0, Some(&run));
            calls.begin_in_process_wait(engine.run_key(&run));
            (run, call)
        });
        let others_call = plain(|| {
            let others_call = machine.takes("p/0", "none", 1, Some(&other));
            std::thread::sleep(std::time::Duration::from_millis(50));
            assert_eq!(engine.get(&others_call).unwrap().state, State::Queued);
            calls.begin_in_process_wait(engine.run_key(&other));
            others_call
        });
        machine.in_project(|| {
            machine.comes_to(&call, State::Failed);
            engine.cancel(&run, "u").unwrap();
        });
        plain(|| machine.comes_to(&others_call, State::Completed));
    }

    /// cl-1585: a run that has begun and whose own job finds no room now, as a paused one's may, ends nothing by itself either.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_run_whose_own_job_finds_no_room_is_no_run_that_will_end() {
        let (machine, calls) = OneGpu::rental_with_calls(&[("caller", 30), ("call", 60)]);
        let (engine, pool) = (&machine.service.engine, machine.service.pool().unwrap());
        machine.in_project(|| {
            let runs = ["a", "b"].map(|id| {
                let run = machine.takes(id, "caller", 0, None);
                machine.comes_to(&run, State::Starting);
                run
            });
            let again = JobSpec { id: pool.host_budget.alloc_job_id(), files_bytes: OneGpu::ram(60), allowed_widths: vec![1], ..JobSpec::default() };
            let meta = crate::scheduler::shell::JobMeta { run_key: Some(engine.run_key(&runs[0])), ..Default::default() };
            pool.scheduler.submit_job(again, meta, crate::scheduler::shell::JobAction::OnDispatch(Box::new(|_| ())));
            let call = machine.takes("b/0", "call", 0, Some(&runs[1]));
            calls.begin_in_process_wait(engine.run_key(&runs[1]));
            machine.comes_to(&call, State::Failed);
            // Had it been the run itself.
            let said = format!("paused run could not resume: {}", api::output_capacity::NO_ROOM);
            assert_eq!(filled_memory(engine, &said).unwrap().code, "machine_memory_small");
        });
    }

    /// cr-506: another program takes the memory as a run is about to start. The run waits, says for what, and starts once it's back.
    #[cfg(unix)]
    #[test]
    fn a_run_its_worker_has_no_memory_for_waits_and_starts_once_it_is_back() {
        const GIB: u64 = 1 << 30;
        let machine = OneGpu::new();
        machine.reads(12 * GIB, Some(0));
        let short = machine.short.clone();
        let mut refusals = short.lock().unwrap();
        let run = machine.asks("short", OneGpu::GENERATION);
        machine.comes_to(&run, State::Running);
        std::thread::sleep(std::time::Duration::from_millis(30));
        refusals.push((GIB, 5 * GIB));
        drop(refusals);
        machine.waits(&run, "waiting for GPU memory: 1.0 GiB free, needs 5.0 GiB");
        let back = machine.service.engine.get(&run).unwrap();
        assert_eq!((back.started_at_ms, back.executed_ms), (0, 0), "an attempt that computed nothing takes none of its time");
        machine.reads(4 * GIB, Some(11 * GIB));
        machine.waits(&run, "waiting for GPU memory: 4.0 GiB free, needs 5.0 GiB");
        machine.reads(6 * GIB, Some(9 * GIB));
        machine.comes_to(&run, State::Completed);
        assert_eq!(machine.service.engine.get(&run).unwrap().attempt, 2);
    }

    /// cr-506: so does one that another run called, which is kept in memory only.
    #[cfg(unix)]
    #[test]
    fn a_called_run_its_worker_has_no_memory_for_waits_too() {
        const GIB: u64 = 1 << 30;
        let machine = OneGpu::new();
        let engine = &machine.service.engine;
        machine.reads(12 * GIB, Some(0));
        machine.short.lock().unwrap().push((GIB, 5 * GIB));
        let invocation = crate::journal::Invocation { package: "_/demo".into(), module: "demo:app".into(), entrypoint: "generate".into(), generation: OneGpu::GENERATION.into(), gpus: 1, degree: 1, ..Default::default() };
        let parent = engine.accept_runs("u", vec![crate::journal::Accepting { id: "caller", digest: "sha256:caller", invocation: invocation.clone(), objects: &[], spec: b"{}" }], false).unwrap().into_iter().next().unwrap().unwrap().0;
        let run = engine.accept_child("u", "called", "sha256:called", crate::journal::Invocation { parent: parent.id.clone(), ..invocation }, &parent, None).unwrap().0.id;
        // The scheduler has its worker's report too: a reading from before that doesn't count, and there's only one here.
        let reported = || machine.service.pool().unwrap().scheduler().gpu_status_overlays()[&PhysicalGpuId::new("GPU-one")].nvml_free_bytes == GIB;
        let until = Instant::now() + std::time::Duration::from_secs(10);
        while engine.get(&run).unwrap().needs_vram.is_none() || !reported() {
            assert!(Instant::now() < until, "{:?} {:?}", engine.get(&run).unwrap().state, engine.get(&run).unwrap().failure);
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!((engine.get(&run).unwrap().state, engine.get(&run).unwrap().needs_vram), (State::Queued, Some(5 * GIB)));
        machine.reads(6 * GIB, Some(9 * GIB));
        machine.comes_to(&run, State::Completed);
        assert_eq!(engine.get(&run).unwrap().attempt, 2);
    }

    /// cl-1576: the machine's stop leaves the run behind the one that computes in its line.
    #[cfg(unix)]
    #[test]
    fn a_stop_leaves_the_run_behind_in_line() {
        let machine = OneGpu::new();
        let engine = machine.service.engine.clone();
        let answers = machine.answers.clone();
        let answer = answers.lock().unwrap();
        let computes = machine.asks("computes", OneGpu::GENERATION);
        machine.comes_to(&computes, State::Running);
        let behind = machine.asks("behind", OneGpu::GENERATION);
        let until = Instant::now() + std::time::Duration::from_secs(10);
        while !engine.owns_key(&engine.run_key(&behind)) && engine.get(&behind).unwrap().waiting.is_none() {
            assert!(Instant::now() < until, "{:?}", engine.get(&behind).unwrap());
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        machine.service.force_stop().unwrap();
        drop(answer);
        let ended = |run: &str| engine.get(run).map(|run| (run.state, run.failure)).unwrap();
        assert_eq!(ended(&behind), (State::Queued, None));
        assert_ne!(ended(&computes).0, State::Queued, "it had begun to compute");
    }

    /// A chat's box that's rendered asks as any render does. Its caller holds on to it too, and another ask of the project ends meanwhile.
    #[cfg(unix)]
    #[test]
    fn a_hold_never_shuts_out_the_run_it_is_on() {
        use api::machine::Priority::{Interactive, Normal};
        let machine = OneGpu::new();
        let (engine, pool, answers) = (machine.service.engine.clone(), machine.service.pool().unwrap(), machine.answers.clone());
        let hold = |run: &str| pool.keep_gpu(&engine, &engine.get(run).unwrap());
        let in_line = |id: &str| {
            let run = machine.asks_at(id, OneGpu::GENERATION, Normal);
            let until = Instant::now() + std::time::Duration::from_secs(10);
            while !engine.owns_key(&engine.run_key(&run)) && engine.get(&run).unwrap().waiting.is_none() {
                assert!(Instant::now() < until, "{:?}", engine.get(&run).unwrap());
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            run
        };
        let answer = answers.lock().unwrap();
        let message = machine.asks_at("message", OneGpu::GENERATION, Interactive);
        machine.comes_to(&message, State::Running);
        let rendered = in_line("rendered");
        let held = hold(&rendered);
        drop(answer);
        machine.comes_to(&rendered, State::Completed);
        assert!(held.is_none());

        let answer = answers.lock().unwrap();
        let message = machine.asks_at("another", OneGpu::GENERATION, Interactive);
        machine.comes_to(&message, State::Running);
        let (held, behind) = (hold(&message), in_line("behind"));
        drop(answer);
        machine.comes_to(&message, State::Completed);
        std::thread::sleep(std::time::Duration::from_millis(300));
        assert_eq!(engine.get(&behind).unwrap().state, State::Queued, "it's kept for the message");
        drop(held.unwrap());
        machine.comes_to(&behind, State::Completed);
    }

    /// The scheduler's journal and the logs call what a run loads by its name here.
    #[cfg(unix)]
    #[test]
    fn what_is_loaded_goes_by_this_starts_names() {
        let machine = OneGpu::new();
        let run = machine.asks("run", OneGpu::GENERATION);
        machine.comes_to(&run, State::Completed);
        let plan = Plan::weightless(OneGpu::GENERATION, "demo:app", "generate", 1);
        let digest = tensorfs::sha256::hex_digest(&crate::boundary_json::exact(&serde_json::json!({"generation": OneGpu::GENERATION, "application": "demo:app", "slots": [], "degree": 1})));
        let root = &machine.service.pool().unwrap().root;
        let holds = |text: &str| crate::execution::tests::scan_dir_for_canaries(root, &[text.as_bytes()]).0;
        assert!(holds(&plan.construction).iter().any(|file| file.to_string_lossy().contains(crate::scheduler::SCHEDULER_WAL_FILE)));
        assert_eq!(holds(&digest), Vec::<PathBuf>::new());
        assert_ne!(name_here(&digest), digest);
    }

    /// What was written with other names goes at the first start that has its own, and never again.
    #[test]
    fn files_with_other_names_go_once() {
        let dir = tempfile::tempdir().unwrap();
        let logs = dir.path().join("logs");
        fs::create_dir(&logs).unwrap();
        let files = [dir.path().join(crate::scheduler::SCHEDULER_WAL_FILE), logs.join("memory.log"), logs.join("memory.log.1")];
        for left in [false, true] {
            for file in &files { fs::write(file, "names").unwrap(); }
            forget_old_names(dir.path(), &logs).unwrap();
            assert!(files.iter().all(|file| file.exists() == left));
        }
    }

    /// cl-1576: it puts a run whose models are still loading back in line.
    #[cfg(unix)]
    #[test]
    fn a_stop_puts_a_run_that_loads_back_in_line() {
        let mut machine = OneGpu::new();
        let (pool, held) = (machine.service.pool().unwrap(), machine.service.catalog.resolve(OneGpu::GENERATION).unwrap());
        // An engine of its own: the service's dispatcher would prepare the run itself.
        let engine = Engine::open(&machine.dir.path().join("another"), crate::storage::open(&machine.dir.path().join("store")).unwrap()).unwrap();
        let loads = machine.loads.clone();
        let loading = loads.lock().unwrap();
        let invocation = crate::journal::Invocation { package: "_/demo".into(), entrypoint: "generate".into(), gpus: 1, ..Default::default() };
        let run = engine.accept_runs("u", vec![crate::journal::Accepting { id: "loads", digest: "sha256:loads", invocation, objects: &[], spec: b"{}" }], false).unwrap().into_iter().next().unwrap().unwrap().0;
        let slot = PlanSlot { binding: Binding { application: held.record.application.clone(), ..Binding::default() }, lane: "bf16".into(), precision: "bf16".into(), selected_encoded_bytes: 0, on_demand: false, adapted: None, view: None };
        let mut plan = Plan { id: "p-loads".into(), construction: "c-loads".into(), executor: String::new(), executor_binary: None, installation: "m".into(), generation: held.record.identity.clone(), entrypoint: "generate".into(), slots: vec![slot], sources: vec![], unbound: BTreeMap::new(), degree: 1 };
        plan.bind_native_executor(held.record.native_executor.as_ref()).unwrap();
        let run = engine.bind_prepared(&run.id, run.invocation, &plan.id, Default::default(), None).unwrap();
        let spec = pool.build_job_spec(&engine, &run, &held, &plan);
        pool.submit_gpu_run(&engine, &run, held, plan, spec, None).unwrap();
        let comes_to = |state: State| {
            let until = Instant::now() + std::time::Duration::from_secs(10);
            while engine.get(&run.id).unwrap().state != state {
                assert!(Instant::now() < until, "{:?}", engine.get(&run.id).unwrap());
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        };
        comes_to(State::Running);
        pool.stopped.store(true, Ordering::Release);
        machine.worker.kill().unwrap();
        machine.worker.wait().unwrap();
        pool.stop().unwrap();
        comes_to(State::Queued);
        let back = engine.get(&run.id).unwrap();
        assert_eq!((back.waiting_reason.as_deref(), back.started_at_ms, back.failure), (Some(crate::journal::PREPARING), 0, None));
        drop(loading);
    }

    /// cr-506: a run that got less memory than runs usually ask, and ran out of it, runs once more with that.
    #[cfg(unix)]
    #[test]
    fn a_run_that_ran_out_of_little_memory_waits_for_what_runs_usually_ask() {
        const GIB: u64 = 1 << 30;
        let machine = OneGpu::new();
        let (pool, engine) = (machine.service.pool().unwrap(), &machine.service.engine);
        let outcome = |code: &str| executor_api::Outcome { terminal: "failed".into(), origin: "runtime".into(), code: code.into(), message: "it ended".into(), traceback: String::new(), paused_checkpoint: None };
        let one = PhysicalGpuId::new("GPU-one");
        let own = || pool.scheduler().gpu_status_overlays()[&one].warm_models.concat();
        let ends_as = |id: &str, construction: &str, code: &str| pool.waits_for_vram(engine, id, construction, 8 * GIB, &[0], 0, &Frame { ok: true, quiescent: true, outcome: Some(outcome(code)), ..Default::default() }).unwrap();
        let ends = |id: &str, code: &str| ends_as(id, &own(), code);
        let lacks_ram = |id: &str, at| {
            let short = executor_api::Shortage::of(executor_api::Memory::Ram, at);
            pool.waits_for_vram(engine, id, &own(), 8 * GIB, &[0], 0, &Frame { ok: true, quiescent: true, outcome: Some(outcome(short.code())), short: Some(short), ..Default::default() }).unwrap()
        };
        // The scheduler takes its time over what a worker says.
        pool.scheduler().before_each_event(|event| {
            if matches!(event, crate::scheduler::types::Event::ResidencyReport { .. }) { std::thread::sleep(std::time::Duration::from_millis(100)) }
        });
        // Its worker reports what is free, and 5 GiB that it can give back.
        let after = |id: &str, free: u64| {
            machine.answers.lock().unwrap().insert(PhysicalGpuId::new("GPU-one"), free);
            let run = machine.asks(id, OneGpu::GENERATION);
            machine.comes_to(&run, State::Completed);
            run
        };
        let run = after("little", 2 * GIB);
        assert_eq!(ends(&run, "device_out_of_memory"), Some(8 * GIB));
        assert_eq!(lacks_ram(&run, executor_api::ShortAt::GpuFull), Some(8 * GIB), "it asked for RAM as the GPU was full");
        assert_eq!(lacks_ram(&run, executor_api::ShortAt::Frames), None, "a video's frames are in RAM however much the GPU has");
        assert_eq!(ends(&run, "execution_failed"), None, "it ended for another reason");
        let run = after("enough", 4 * GIB);
        assert_eq!(ends(&run, "device_out_of_memory"), None, "it had what runs usually ask");
        assert_eq!(ends_as(&run, "another model", "device_out_of_memory"), Some(8 * GIB), "an idle one was beside it");
        assert_eq!(ends_as(&run, "another model", "execution_failed"), None);
        for (session, waits) in [(7, None), (0, Some(8 * GIB))] {
            for name in [&own(), "its other name"] {
                pool.note_resident_vram(0, None, name, GIB);
                pool.resident_session_is(0, name, session);
            }
            assert_eq!(ends_as(&run, "its other name", "device_out_of_memory"), waits, "session {session}: a run's own second name can't make way for it");
        }
        let (held, worker) = (own(), pool.scheduler().gpu_occupancy()[0].worker_incarnation);
        pool.scheduler().update_warm_models(one.clone(), worker, Vec::new());
        pool.scheduler().caught_up();
        assert_eq!(own(), "", "it gave all its weights");
        assert_eq!(ends_as(&run, "another model", "device_out_of_memory"), Some(8 * GIB), "it holds more than those");
        assert_eq!(ends_as(&run, &held, "device_out_of_memory"), None, "the run's own model");
        machine.reads(4 * GIB, Some(0));
        machine.short.lock().unwrap().push((GIB, 8 * GIB));
        let run = machine.asks("again", OneGpu::GENERATION);
        machine.waits(&run, "waiting for GPU memory: 1.0 GiB free, needs 8.0 GiB");
        assert_eq!(ends(&run, "device_out_of_memory"), None, "it got that already");
        pool.stop().unwrap();
        pool.scheduler().caught_up();
    }

    /// cr-506: a run that needs more than its card can have free ends with the reason: the driver and Cozy's own worker take some of
    /// 16 GiB, here 1. Where the driver doesn't tell what other programs hold, it waits only for what runs usually ask.
    #[cfg(unix)]
    #[test]
    fn a_run_no_card_can_have_the_memory_for_ends() {
        const GIB: u64 = 1 << 30;
        let machine = OneGpu::new();
        let get = |run: &str| machine.service.engine.get(run).unwrap();
        machine.reads(12 * GIB, Some(3 * GIB));
        machine.short.lock().unwrap().push((12 * GIB, 15 * GIB + (64 << 20)));
        let run = machine.asks("too big", OneGpu::GENERATION);
        machine.waits(&run, "waiting for GPU memory: 12.0 GiB free, needs 15.1 GiB");
        machine.reads(12 * GIB, Some(3 * GIB));
        machine.comes_to(&run, State::Failed);
        let ended = get(&run).failure.unwrap();
        assert!(ended.contains("device_out_of_memory") && ended.contains("it needs 15.06 GiB free, and 15.00 GiB is the most it can get here"), "{ended}");
        // A worker that refuses whatever it gets doesn't get the run over and over.
        *machine.short.lock().unwrap() = vec![(15 * GIB, 14 * GIB); 100];
        machine.reads(15 * GIB, Some(0));
        let run = machine.asks("again", OneGpu::GENERATION);
        let until = Instant::now() + std::time::Duration::from_secs(20);
        while get(&run).state != State::Failed {
            assert!(Instant::now() < until, "{:?}", get(&run).waiting);
            machine.reads(15 * GIB, Some(0));
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(get(&run).attempt, 18, "it asks 14 GiB, and 64 MiB more each time, up to 15");
        machine.reads(14 * GIB, None);
        *machine.short.lock().unwrap() = vec![(GIB, 5 * GIB)];
        let run = machine.asks("not told", OneGpu::GENERATION);
        machine.comes_to(&run, State::Failed);
        assert_eq!(get(&run).attempt, 1);
        let refused = |needs: u64| machine.service.pool().unwrap().waits_for_vram(&machine.service.engine, &run, "", 4 * GIB, &[0], 0, &Frame { ok: true, quiescent: true, needs_free_bytes: Some(needs), ..Default::default() }).unwrap();
        assert_eq!((refused(4 * GIB), refused(5 * GIB)), (Some(4 * GIB), None));
    }

    /// cr-506: a run canceled while its worker refuses it for want of memory is canceled, and doesn't wait again.
    #[cfg(unix)]
    #[test]
    fn a_run_canceled_as_its_worker_refuses_it_is_canceled() {
        const GIB: u64 = 1 << 30;
        let machine = OneGpu::new();
        machine.reads(12 * GIB, Some(0));
        let short = machine.short.clone();
        let mut refusals = short.lock().unwrap();
        let run = machine.asks("canceled", OneGpu::GENERATION);
        machine.comes_to(&run, State::Running);
        machine.invokes(1);
        machine.service.engine.cancel(&run, "u").unwrap();
        refusals.push((GIB, 5 * GIB));
        drop(refusals);
        machine.comes_to(&run, State::Canceled);
    }

    /// cl-1596: a run that broke the GPU ends with its own failure once its killed worker has gone.
    #[cfg(unix)]
    #[test]
    fn a_run_that_broke_the_gpu_ends_once_its_worker_has_gone() {
        let mut machine = OneGpu::new();
        *machine.fault.lock().unwrap() = Some("the attention kernel broke the GPU".into());
        let run = machine.asks("faulted", OneGpu::GENERATION);
        machine.ends_with_its_worker(&run, State::Failed);
        assert!(machine.service.engine.get(&run).unwrap().failure.unwrap().contains("the attention kernel broke the GPU"));
        let next = machine.asks("next", OneGpu::GENERATION);
        machine.comes_to(&next, State::Completed);
    }

    /// cl-1596: so does one canceled meanwhile, as canceled.
    #[cfg(unix)]
    #[test]
    fn a_canceled_run_ends_once_its_killed_worker_has_gone() {
        let mut machine = OneGpu::new();
        *machine.fault.lock().unwrap() = Some("the attention kernel broke the GPU".into());
        let answers = machine.answers.clone();
        let answer = answers.lock().unwrap();
        let run = machine.asks("canceled", OneGpu::GENERATION);
        machine.comes_to(&run, State::Running);
        machine.invokes(1);
        machine.service.engine.cancel(&run, "u").unwrap();
        drop(answer);
        machine.ends_with_its_worker(&run, State::Canceled);
    }

    /// cl-1599: an ordinary cancel of a running GPU job forwards the cancel once and does not spin
    /// the dispatch loop while the worker finishes its current step.
    #[cfg(unix)]
    #[test]
    fn a_canceled_gpu_run_does_not_spin_the_dispatch_loop() {
        let machine = OneGpu::new();
        let engine = &machine.service.engine;
        let (invoking_tx, invoking_rx) = std::sync::mpsc::channel();
        let (cancel_seen_tx, cancel_seen_rx) = std::sync::mpsc::channel();
        let (finish_step_tx, finish_step_rx) = std::sync::mpsc::channel();
        *machine.invoking.lock().unwrap() = Some(invoking_tx);
        *machine.cancel_seen.lock().unwrap() = Some(cancel_seen_tx);
        *machine.cancel_finish.lock().unwrap() = Some(finish_step_rx);
        let run = machine.asks("slow-cancel", OneGpu::GENERATION);
        invoking_rx.recv_timeout(std::time::Duration::from_secs(10)).expect("worker entered invoke");
        machine.comes_to(&run, State::Running);

        engine.cancel(&run, "u").unwrap();
        cancel_seen_rx.recv_timeout(std::time::Duration::from_secs(10)).expect("worker received Command::Cancel");
        // Let the single forwarded cancel settle, then measure dispatch passes over 200 ms while the worker finishes its step.
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert_eq!(engine.get(&run).unwrap().state, State::Running);
        let passes_before = engine.activity_epoch();
        std::thread::sleep(std::time::Duration::from_millis(200));
        let passes_during = engine.activity_epoch() - passes_before;
        assert!(passes_during < 5, "dispatch loop spun {passes_during} times in 200 ms while a canceled worker stopped");

        finish_step_tx.send(()).unwrap();
        machine.comes_to(&run, State::Canceled);
        let cancels_sent = machine.cancels.lock().unwrap().len();
        assert!(cancels_sent <= 2, "expected bounded cancel delivery (halt + at most 1 forward), got {cancels_sent}");

        let next = machine.asks("after-cancel", OneGpu::GENERATION);
        machine.comes_to(&next, State::Completed);
    }

    /// cl-1599: a cancel arriving while the worker is loading (before `PrepareRequest`/`Invoke`)
    /// does not spin the dispatch loop, is never dropped by the worker, and skips `Invoke` cleanly.
    #[cfg(unix)]
    #[test]
    fn a_gpu_run_canceled_during_load_never_invokes_and_does_not_spin() {
        let machine = OneGpu::new();
        let engine = &machine.service.engine;
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (gate_tx, gate_rx) = std::sync::mpsc::channel();
        *machine.load_started.lock().unwrap() = Some(started_tx);
        *machine.load_gate.lock().unwrap() = Some(gate_rx);

        let run = machine.asks("cancel-during-load", OneGpu::GENERATION);
        started_rx.recv_timeout(std::time::Duration::from_secs(10)).expect("worker entered load");
        machine.comes_to(&run, State::Running);

        engine.cancel(&run, "u").unwrap();
        let until = Instant::now() + std::time::Duration::from_secs(10);
        while machine.cancels.lock().unwrap().is_empty() {
            assert!(Instant::now() < until, "worker never received Command::Cancel during load");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
        let passes_before = engine.activity_epoch();
        std::thread::sleep(std::time::Duration::from_millis(180));
        let passes_during = engine.activity_epoch() - passes_before;
        assert!(passes_during < 5, "dispatch loop spun {passes_during} times in 180 ms while canceled during load");

        gate_tx.send(()).unwrap();
        machine.comes_to(&run, State::Canceled);
        assert!(machine.scopes.lock().unwrap().is_empty(), "canceled run must not send Invoke after Load");
        // What it loaded stays on the GPU, and the engine knows it.
        let (pool, loaded) = (machine.service.pool().unwrap(), machine.loads.lock().unwrap()[0].clone());
        assert!(pool.levels.lock().unwrap().contains_key(&ConstructionLaneKey::new(&loaded.1, 0)));
        let until = Instant::now() + std::time::Duration::from_secs(10);
        while pool.scheduler().gpu_status_overlays()[&loaded.0].warm_models != [loaded.1.clone()] {
            assert!(Instant::now() < until, "{:?}", pool.scheduler().gpu_status_overlays()[&loaded.0].warm_models);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }

        let next = machine.asks("after-load-cancel", OneGpu::GENERATION);
        machine.comes_to(&next, State::Completed);
        assert_eq!(machine.scopes.lock().unwrap().len(), 1);
    }

    /// cl-1599: a cancel arriving while the permanent worker is still starting (`Hello` not yet
    /// received) cancels the queued run without spinning and never dispatches it once the worker starts.
    #[cfg(unix)]
    #[test]
    fn a_gpu_run_canceled_while_worker_is_starting_cancels_cleanly() {
        let (spawn_tx, spawn_rx) = std::sync::mpsc::channel();
        let machine = OneGpu::starting(spawn_rx);
        let engine = &machine.service.engine;

        let run = machine.asks("cancel-while-starting", OneGpu::GENERATION);
        let until = Instant::now() + std::time::Duration::from_secs(10);
        while machine.service.job(&engine.run_key(&run)).is_none() {
            assert!(Instant::now() < until, "run was never submitted to scheduler while worker starts");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }

        engine.cancel(&run, "u").unwrap();
        machine.comes_to(&run, State::Canceled);
        let until = Instant::now() + std::time::Duration::from_secs(10);
        while machine.service.job(&engine.run_key(&run)).is_some() {
            assert!(Instant::now() < until, "canceled queued run stayed in submitted_gpu_jobs");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let passes_before = engine.activity_epoch();
        std::thread::sleep(std::time::Duration::from_millis(150));
        let passes_during = engine.activity_epoch() - passes_before;
        assert!(passes_during < 5, "dispatch loop spun {passes_during} times while worker was still starting");

        spawn_tx.send(()).unwrap();
        let next = machine.asks("after-worker-start", OneGpu::GENERATION);
        machine.comes_to(&next, State::Completed);
        assert_eq!(machine.scopes.lock().unwrap().len(), 1, "canceled run must never execute once worker registers");
    }

    /// cl-1599: canceling a paused GPU run while another run holds the GPU settles it as canceled
    /// without spinning the dispatch loop.
    #[cfg(unix)]
    #[test]
    fn a_paused_gpu_run_canceled_while_waiting_to_resume_does_not_spin() {
        let machine = OneGpu::new();
        let engine = &machine.service.engine;
        let (pause_tx, pause_rx) = std::sync::mpsc::channel();
        *machine.pauses.lock().unwrap() = Some(pause_rx);
        let render = machine.asks("paused-render", OneGpu::GENERATION);
        machine.comes_to(&render, State::Running);
        let answers = machine.answers.clone();
        let answer = answers.lock().unwrap();
        let question = machine.asks_at("interactive-holder", OneGpu::GENERATION, api::machine::Priority::Interactive);
        let until = Instant::now() + std::time::Duration::from_secs(10);
        while machine.service.job(&engine.run_key(&question)).is_none() {
            assert!(Instant::now() < until, "interactive job not submitted");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        pause_tx.send(()).unwrap();
        let until = Instant::now() + std::time::Duration::from_secs(10);
        while !engine.get(&render).unwrap().progress.as_deref().is_some_and(|p| p.contains(r#""stage":"paused""#)) {
            assert!(Instant::now() < until, "render never paused");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }

        engine.cancel(&render, "u").unwrap();
        machine.comes_to(&render, State::Canceled);
        std::thread::sleep(std::time::Duration::from_millis(20));
        let passes_before = engine.activity_epoch();
        std::thread::sleep(std::time::Duration::from_millis(180));
        let passes_during = engine.activity_epoch() - passes_before;
        assert!(passes_during < 5, "dispatch loop spun {passes_during} times after canceling a paused run");

        drop(answer);
        machine.comes_to(&question, State::Completed);
    }

    /// cl-1596: and a call kept only in memory, whose caller hears of it.
    #[cfg(unix)]
    #[test]
    fn a_call_that_broke_the_gpu_ends_once_its_worker_has_gone() {
        let mut machine = OneGpu::new();
        *machine.fault.lock().unwrap() = Some("the attention kernel broke the GPU".into());
        let engine = machine.service.engine.clone();
        let invocation = crate::journal::Invocation { package: "_/demo".into(), module: "demo:app".into(), entrypoint: "generate".into(), generation: OneGpu::GENERATION.into(), gpus: 1, degree: 1, ..Default::default() };
        let caller = engine.accept_runs("u", vec![crate::journal::Accepting { id: "caller", digest: "sha256:caller", invocation: invocation.clone(), objects: &[], spec: b"{}" }], false).unwrap().remove(0).unwrap().0;
        let called = crate::journal::Invocation { parent: caller.id.clone(), ..invocation };
        let call = engine.accept_child("u", "caller/0", "sha256:call", called.clone(), &caller, Some(crate::journal::PREPARING)).unwrap().0.id;
        assert!(engine.is_ephemeral_child(&call));
        let (tell, told) = std::sync::mpsc::channel();
        assert!(engine.on_completion(&call, Box::new(move |run| { let _ = tell.send(run.state); })));
        engine.bind_prepared(&call, called, "", Default::default(), None).unwrap();
        machine.ends_with_its_worker(&call, State::Failed);
        assert_eq!(told.recv_timeout(std::time::Duration::from_secs(10)).unwrap(), State::Failed);
        assert!(engine.get(&call).unwrap().failure.unwrap().contains("the attention kernel broke the GPU"));
    }

    /// cl-1596: and one whose killed worker is found stuck in the kernel, though it never goes.
    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "takes a minute; run it alone with --ignored after `cargo build -p platform --example stuck-process`"]
    fn a_run_that_broke_the_gpu_ends_though_its_worker_is_stuck() {
        let stuck = std::env::current_exe().unwrap().ancestors().nth(2).unwrap().join("examples/stuck-process");
        let mut machine = OneGpu::with(&mut std::process::Command::new(stuck));
        *machine.fault.lock().unwrap() = Some("the attention kernel broke the GPU".into());
        let run = machine.asks("faulted", OneGpu::GENERATION);
        // As the scheduler waits for a worker it killed.
        let worker = platform::process::Exact::open(&Birth::of(machine.worker.id()).unwrap()).unwrap().unwrap();
        assert!(crate::process::reap(&worker, None, true).err().unwrap().to_string().contains("stuck in the kernel"));
        machine.comes_to(&run, State::Failed);
        assert!(machine.service.engine.get(&run).unwrap().failure.unwrap().contains("the attention kernel broke the GPU"));
        assert!(machine.worker.try_wait().unwrap().is_none(), "it ended though its worker is still there");
    }

    /// cl-1474: a run granted the GPU while the journal takes no write is sent again once it does.
    #[cfg(unix)]
    #[test]
    fn a_run_whose_claim_was_not_written_is_sent_again() {
        let machine = OneGpu::new();
        let held = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let holds = held.clone();
        machine.service.hold_while(move || holds.load(Ordering::Acquire));
        let run = machine.asks("claimed", OneGpu::GENERATION);
        let locked = machine.journal();
        locked.execute_batch("BEGIN IMMEDIATE").unwrap();
        held.store(false, Ordering::Release);
        machine.service.engine.notify_activity();
        std::thread::sleep(std::time::Duration::from_millis(700));
        assert_eq!(machine.service.engine.get(&run).unwrap().state, State::Queued);
        locked.execute_batch("ROLLBACK").unwrap();
        machine.comes_to(&run, State::Completed);
    }

    /// cl-1474: a run that ends while the journal takes no write ends as it did once it does, and holds no other run off the GPU.
    #[cfg(unix)]
    #[test]
    fn a_run_whose_end_was_not_written_ends_and_frees_the_gpu() {
        let machine = OneGpu::new();
        let answers = machine.answers.clone();
        let answer = answers.lock().unwrap();
        let run = machine.asks("ended", OneGpu::GENERATION);
        machine.comes_to(&run, State::Running);
        let next = machine.asks("next", OneGpu::GENERATION);
        let locked = machine.journal();
        locked.execute_batch("BEGIN IMMEDIATE").unwrap();
        drop(answer);
        std::thread::sleep(std::time::Duration::from_millis(700));
        assert_eq!(machine.service.engine.get(&run).unwrap().state, State::Running);
        locked.execute_batch("ROLLBACK").unwrap();
        machine.comes_to(&next, State::Completed);
        machine.comes_to(&run, State::Completed);
    }

    /// cl-1474: a run whose claim the journal refuses for good fails, and isn't sent over and over.
    #[cfg(unix)]
    #[test]
    fn a_run_whose_claim_is_refused_fails() {
        let machine = OneGpu::new();
        machine.journal().execute_batch("CREATE TRIGGER refused BEFORE UPDATE ON executions WHEN NEW.state = 'starting' BEGIN SELECT RAISE(ABORT, 'not this one'); END").unwrap();
        let run = machine.asks("refused", OneGpu::GENERATION);
        machine.comes_to(&run, State::Failed);
        assert!(machine.service.engine.get(&run).unwrap().failure.unwrap().contains("not this one"));
    }

    /// cl-1474: a stop whose record can't be flushed still reaches the run, and one bound then is still sent.
    #[cfg(unix)]
    #[test]
    fn what_is_written_and_not_flushed_still_happens() {
        let machine = OneGpu::new();
        let engine = &machine.service.engine;
        let disk = engine.with_journal(|journal| Ok(journal.committed().0)).unwrap();
        disk.set_wal(true);
        let invocation = crate::journal::Invocation { package: "_/demo".into(), module: "demo:app".into(), entrypoint: "generate".into(), generation: OneGpu::GENERATION.into(), gpus: 1, degree: 1, ..Default::default() };
        let accept = |id: &str| engine.accept_runs("u", vec![crate::journal::Accepting { id, digest: &format!("sha256:{id}"), invocation: invocation.clone(), objects: &[], spec: &[] }], false).unwrap().into_iter().next().unwrap().unwrap().0.id;
        let (bound, stopped) = (accept("bound"), accept("stopped"));
        let stop = engine.run_stop(&stopped);
        disk.refuse(true);
        assert!(engine.cancel(&stopped, "u").is_err(), "said to be on disk");
        assert!(stop.is_cancelled(), "the run never heard of its stop");
        engine.bind_prepared(&bound, invocation.clone(), "", Default::default(), None).unwrap();
        let until = Instant::now() + std::time::Duration::from_secs(10);
        while engine.get(&bound).unwrap().state == State::Queued {
            assert!(Instant::now() < until, "a run bound then was never sent");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        engine.accept_runs("u", vec![crate::journal::Accepting { id: "late", digest: "sha256:late", invocation: invocation.clone(), objects: &[], spec: b"{}" }], true).unwrap();
        disk.refuse(false);
        assert_eq!(engine.cancel(&stopped, "u").unwrap().state, State::Canceled);
    }

    /// cl-1474, cl-1659: a run whose end is written and can't be flushed is told of once it can, and not as it's tried again.
    #[cfg(unix)]
    #[test]
    fn a_run_whose_end_was_not_flushed_is_told_of_once_it_is() {
        let machine = OneGpu::new();
        let (tell, told) = std::sync::mpsc::channel();
        machine.service.engine.on_settled(Box::new(move |run| { let _ = tell.send(run.id.clone()); }));
        // Flushed, wherever this test's folder is.
        machine.service.engine.with_journal(|journal| { journal.committed().0.set_wal(true); Ok(()) }).unwrap();
        let answers = machine.answers.clone();
        let answer = answers.lock().unwrap();
        let run = machine.asks("ended", OneGpu::GENERATION);
        machine.comes_to(&run, State::Running);
        // Its start is on disk before the log goes: what can't be flushed is its end.
        let (disk, started) = machine.service.engine.with_journal(|journal| Ok(journal.committed())).unwrap();
        disk.wait(started).unwrap();
        disk.refuse(true);
        drop(answer);
        machine.comes_to(&run, State::Completed);
        // Dispatch tries again each second.
        assert!(told.recv_timeout(std::time::Duration::from_millis(2500)).is_err(), "told of before its end was on disk");
        disk.refuse(false);
        assert_eq!(told.recv_timeout(std::time::Duration::from_secs(10)).unwrap(), run);
    }

    /// cl-1474: a run whose record can't be written holds up no other run.
    #[cfg(unix)]
    #[test]
    fn a_run_that_cannot_be_written_holds_up_no_other() {
        let machine = OneGpu::new();
        let held = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let holds = held.clone();
        machine.service.hold_while(move || holds.load(Ordering::Acquire));
        // Its package is gone, so it is to be failed, and that can't be written.
        let stuck = machine.asks("stuck", "55555555555555555555555555555555");
        let run = machine.asks("after", OneGpu::GENERATION);
        machine.journal().execute_batch(&format!("CREATE TRIGGER stuck BEFORE UPDATE ON executions WHEN OLD.id = {stuck} BEGIN SELECT RAISE(ABORT, 'not this one'); END")).unwrap();
        held.store(false, Ordering::Release);
        machine.service.engine.notify_activity();
        machine.comes_to(&run, State::Completed);
        assert_eq!(machine.service.engine.get(&stuck).unwrap().state, State::Queued);
    }

    /// cl-1474: a project whose disk is full holds no other run off the GPU, and its own run ends as it did once there's room.
    #[cfg(unix)]
    #[test]
    fn a_run_whose_project_is_full_holds_up_no_other() {
        let machine = OneGpu::new();
        let storage = machine.project("project");
        let engine = &machine.service.engine;
        let answers = machine.answers.clone();
        let answer = answers.lock().unwrap();
        let run = machine.asks_in(&storage, "private").unwrap();
        machine.comes_to(&run, State::Running);
        let records = crate::private_io::records(&storage).unwrap();
        records.full(true);
        drop(answer);
        // Its end is kept, and nobody owns it any more: it's in the way of the next run unless the scheduler knows.
        while engine.owns_key(&engine.run_key(&run)) {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let next = machine.asks("next", OneGpu::GENERATION);
        machine.comes_to(&next, State::Completed);
        assert_eq!(engine.get(&run).unwrap().state, State::Running);
        records.full(false);
        machine.comes_to(&run, State::Completed);
    }

    /// cl-1529: a project's folder goes as its run renders, or while its run waits in line, for a GPU or without one. Other runs get the
    /// GPU all the same, and nothing is tried over and over. Once the folder is back, and nothing else happens on the machine, the run that
    /// rendered ends as failed, since its outputs had nowhere to go, and the one that waited goes.
    #[cfg(unix)]
    #[test]
    fn a_folder_gone_with_a_run_keeps_no_other_off_the_gpu() {
        use std::sync::atomic::{AtomicBool, Ordering};
        for (renders, gpus) in [(true, 1), (false, 1), (false, 0)] {
            let case = format!("renders: {renders}, GPUs: {gpus}");
            let machine = OneGpu::new();
            let engine = &machine.service.engine;
            let held = Arc::new(AtomicBool::new(!renders));
            let holds = held.clone();
            machine.service.hold_while(move || holds.load(Ordering::Relaxed));
            let answers = machine.answers.clone();
            let answer = answers.lock().unwrap();
            let storage = machine.project("project");
            let run = machine.asks_with(&storage, "private", gpus).unwrap();
            if renders {
                let until = Instant::now() + std::time::Duration::from_secs(10);
                while machine.scopes.lock().unwrap().is_empty() {
                    assert!(Instant::now() < until, "its worker was never asked");
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
            let elsewhere = machine.dir.path().join("elsewhere");
            fs::rename(&storage.view_root, &elsewhere).unwrap();
            drop(answer);
            held.store(false, Ordering::Relaxed);
            let next = machine.asks("next", OneGpu::GENERATION);
            machine.comes_to(&next, State::Completed);
            // The last steps of the run that ended may still wake dispatch. Then nothing does.
            let until = Instant::now() + std::time::Duration::from_secs(10);
            loop {
                let before = engine.activity_epoch();
                std::thread::sleep(std::time::Duration::from_millis(300));
                let woken = engine.activity_epoch() - before;
                if woken == 0 {
                    break;
                }
                assert!(Instant::now() < until, "{case}: dispatch is still woken, {woken} times in 300 ms");
            }
            let waits = crate::private_journal::for_all(|| engine.get(&run)).unwrap();
            assert_eq!((waits.state == State::Queued, waits.waiting.is_some_and(|why| why.contains("folder"))), (!renders, !renders), "{case}");
            fs::rename(&elsewhere, &storage.view_root).unwrap();
            if gpus > 0 {
                machine.comes_to(&run, if renders { State::Failed } else { State::Completed });
                let why = engine.get(&run).unwrap().failure.unwrap_or_default();
                assert_eq!(why.contains("project_folder_gone"), renders, "{case}: {why}");
                continue;
            }
            let until = Instant::now() + std::time::Duration::from_secs(10);
            while engine.get(&run).unwrap().state == State::Queued {
                assert!(Instant::now() < until, "{case}: it still waits");
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        }
    }

    #[cfg(unix)]
    fn private_run(machine: &OneGpu) -> (LocalPrivateStorage, String) {
        let storage = machine.project("project");
        let run = machine.asks_in(&storage, "private").unwrap();
        machine.comes_to(&run, State::Running);
        (storage, run)
    }

    #[cfg(unix)]
    fn texts(machine: &OneGpu, run: &str) -> Vec<String> {
        let logs = machine.service.engine.logs(run).unwrap();
        // The phases of its executor are lines too, without a text, and come when they come.
        logs.iter().filter_map(|line| Some(serde_json::from_slice::<serde_json::Value>(&line.product).unwrap()["text"].as_str()?.to_owned())).collect()
    }

    /// cl-1564: what can't be written of one run is no other's failure, and is written once it can be.
    #[cfg(unix)]
    #[test]
    fn a_full_project_keeps_no_other_runs_outcome_back() {
        let machine = OneGpu::new();
        let engine = &machine.service.engine;
        let other = machine.asks("other", OneGpu::GENERATION);
        machine.comes_to(&other, State::Completed);
        let answers = machine.answers.clone();
        let _answer = answers.lock().unwrap();
        let (storage, run) = private_run(&machine);
        let records = crate::private_io::records(&storage).unwrap();
        records.full(true);
        let lines = ["x".repeat(50_000), "y".repeat(50_000)];
        std::thread::scope(|threads| {
            // While the journal is in use its writer has the first line in hand, and the second waits with the other run's flush.
            let commit = engine.with_journal_coalesced(|_| {
                engine.append_log(&run, "info", &lines[0]).unwrap();
                std::thread::sleep(std::time::Duration::from_millis(200));
                engine.append_log(&run, "info", &lines[1]).unwrap();
                let commit = threads.spawn(|| engine.commit_public_terminal(&other, b"its outcome".to_vec()).unwrap());
                std::thread::sleep(std::time::Duration::from_millis(200));
                Ok(commit)
            }).unwrap();
            commit.join().unwrap();
        });
        records.full(false);
        assert!(texts(&machine, &run).ends_with(&lines));
    }

    /// cl-1564: a full project's run keeps as many lines as its log takes, in their order, and its log says that there were more.
    #[cfg(unix)]
    #[test]
    fn a_full_projects_log_is_written_once_there_is_room() {
        let machine = OneGpu::new();
        let engine = &machine.service.engine;
        let answers = machine.answers.clone();
        let _answer = answers.lock().unwrap();
        let (storage, run) = private_run(&machine);
        let records = crate::private_io::records(&storage).unwrap();
        records.full(true);
        for n in 0..600 {
            engine.append_package_log(&run, "info", &n.to_string()).unwrap();
        }
        records.full(false);
        let said = texts(&machine, &run);
        assert!(said.last().unwrap().contains("were dropped"), "{said:?}");
        let lines: Vec<usize> = said.iter().filter_map(|line| line.parse().ok()).collect();
        assert!(lines.len() > 500 && lines.iter().copied().eq(0..lines.len()), "{lines:?}");
    }

    /// cl-1564: what the journal refused leaves nothing in the run's project, however often it's asked for.
    #[cfg(unix)]
    #[test]
    fn a_refused_write_leaves_nothing_in_its_project() {
        let machine = OneGpu::new();
        machine.service.hold_while(|| true);
        let engine = &machine.service.engine;
        let storage = machine.project("project");
        let invocation = crate::journal::Invocation { package: "_/demo".into(), module: "demo:app".into(), entrypoint: "generate".into(), generation: OneGpu::GENERATION.into(), gpus: 1, degree: 1, local_private: Some(storage.clone()), ..Default::default() };
        let accept = |id: &str| engine.accept_runs("u", vec![crate::journal::Accepting { id, digest: "sha256:private", invocation: invocation.clone(), objects: &[], spec: b"{}" }], false);
        let run = accept("private").unwrap().remove(0).unwrap().0;
        let kept = || crate::project_objects::on(&storage, |project| Ok(project.query_row("SELECT COUNT(*) FROM payloads", [], |row| row.get::<_, i64>(0)).unwrap())).unwrap();
        let before = kept();
        let prepared = crate::journal::Invocation { lane: "int8".into(), ..run.invocation.clone() };
        let bind = || engine.bind_prepared(&run.id, prepared.clone(), "", Default::default(), None);
        for change in ["INSERT", "UPDATE"] {
            machine.journal().execute_batch(&format!("CREATE TRIGGER refuses_{change} BEFORE {change} ON executions BEGIN SELECT RAISE(ABORT,'refused'); END")).unwrap();
        }
        assert!(accept("another").is_err() && bind().is_err());
        assert_eq!(kept(), before);
        machine.journal().execute_batch("DROP TRIGGER refuses_UPDATE").unwrap();
        bind().unwrap();
        assert!(kept() > before);
    }

    /// cl-1529: a project's folder stops answering before its run starts, or while it computes. The one GPU goes to another project's run
    /// that waits for it, and the machine stops. If it doesn't, the project's run goes on once its folder answers.
    #[cfg(unix)]
    #[test]
    fn a_silent_project_keeps_the_gpu_from_nobody() {
        use std::sync::atomic::{AtomicBool, Ordering};
        for (computes, stops) in [(false, false), (true, false), (false, true), (true, true)] {
            let case = format!("computes: {computes}, stops: {stops}");
            let machine = OneGpu::new();
            let held = Arc::new(AtomicBool::new(true));
            let holds = held.clone();
            machine.service.hold_while(move || holds.load(Ordering::Relaxed));
            let engine = &machine.service.engine;
            let goes = || { held.store(false, Ordering::Relaxed); engine.notify_activity(); };
            let (one, other) = (machine.project("one"), machine.project("other"));
            let marker = fs::read(one.view_root.join(LOCAL_PRIVATE_MARKER)).unwrap();
            let answers = machine.answers.clone();
            let answer = answers.lock().unwrap();
            let run = machine.asks_in(&one, "run").unwrap();
            if computes {
                goes();
                machine.comes_to(&run, State::Running);
            }
            let waits = machine.asks_in(&other, "waits").unwrap();
            let silent = crate::execution::tests::Silent::at(&one.view_root);
            let (stopped, waiting) = silent.during(|| {
                goes();
                drop(answer);
                machine.comes_to(&waits, State::Completed);
                let later = machine.asks_in(&other, "later").unwrap();
                machine.comes_to(&later, State::Completed);
                assert!(!engine.state(&run).unwrap().terminal(), "{case}");
                let (tell, told) = std::sync::mpsc::channel();
                let service = machine.service.clone();
                if stops { std::thread::spawn(move || tell.send(service.force_stop())); }
                stops.then(|| told.recv_timeout(std::time::Duration::from_secs(20)).is_ok())
            });
            silent.answers(waiting, &marker);
            assert_ne!(stopped, Some(false), "{case}: the stop waits for the folder");
            if stops { continue; }
            machine.comes_to(&run, State::Completed);
            let until = Instant::now() + std::time::Duration::from_secs(10);
            while one.view_root.join(crate::private_io::AREA).join("staging").join(&run).exists() {
                assert!(Instant::now() < until, "{case}: its files are still there");
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        }
    }

    /// The same for a call that a run of the project makes: it's only in memory, and asks the folder too.
    #[cfg(unix)]
    #[test]
    fn a_silent_projects_call_keeps_the_gpu_from_nobody() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let machine = OneGpu::new();
        let held = Arc::new(AtomicBool::new(true));
        let holds = held.clone();
        machine.service.hold_while(move || holds.load(Ordering::Relaxed));
        let engine = &machine.service.engine;
        let (one, other) = (machine.project("one"), machine.project("other"));
        let marker = fs::read(one.view_root.join(LOCAL_PRIVATE_MARKER)).unwrap();
        let caller = machine.asks_with(&one, "caller", 0).unwrap();
        assert!(engine.with_journal(|j| j.claim(&caller, 0)).unwrap());
        let caller = engine.get(&caller).unwrap();
        held.store(false, Ordering::Relaxed);
        let silent = crate::execution::tests::Silent::at(&one.view_root);
        let (call, waiting) = silent.during(|| {
            let invocation = crate::journal::Invocation { parent: caller.id.clone(), root: caller.id.clone(), gpus: 1, degree: 1, ..caller.invocation.clone() };
            let call = engine.accept_child("u", "call", "sha256:call", invocation, &caller, Some(crate::journal::PREPARING)).unwrap().0;
            engine.bind_prepared(&call.id, call.invocation, "", Default::default(), None).unwrap();
            machine.comes_to(&call.id, State::Starting);
            let waits = machine.asks_in(&other, "waits").unwrap();
            machine.comes_to(&waits, State::Completed);
            machine.comes_to(&call.id, State::Queued);
            call.id
        });
        silent.answers(waiting, &marker);
        machine.comes_to(&call, State::Completed);
    }

    /// cl-1529: a call waits for its project's folder, which doesn't answer, and is canceled. It ends, and its access and the models held
    /// for it go.
    #[cfg(unix)]
    #[test]
    fn a_silent_projects_canceled_call_holds_nothing() {
        let machine = OneGpu::new();
        let engine = &machine.service.engine;
        let runs = crate::serve::wire_runs(&crate::origin::Machine::new(crate::storage::open(&machine.dir.path().join("held")).unwrap(), None).unwrap(), &machine.service, None).unwrap();
        let one = machine.project("one");
        let marker = fs::read(one.view_root.join(LOCAL_PRIVATE_MARKER)).unwrap();
        machine.service.hold_while(|| true);
        let caller = machine.asks_with(&one, "caller", 0).unwrap();
        assert!(engine.with_journal(|j| j.claim(&caller, 0)).unwrap());
        let caller = engine.get(&caller).unwrap();
        let silent = crate::execution::tests::Silent::at(&one.view_root);
        let (_, waiting) = silent.during(|| {
            let invocation = crate::journal::Invocation { parent: caller.id.clone(), root: caller.id.clone(), gpus: 1, degree: 1, ..caller.invocation.clone() };
            let call = engine.accept_child("u", "call", "sha256:call", invocation, &caller, Some(crate::journal::PREPARING)).unwrap().0;
            let key = engine.run_key(&call.id);
            runs.contexts.lock().unwrap().insert(key.clone(), Default::default());
            engine.bind_prepared(&call.id, call.invocation, "", Default::default(), None).unwrap();
            machine.comes_to(&call.id, State::Starting);
            assert_eq!(engine.cancel(&call.id, "u").unwrap().state, State::Starting);
            machine.comes_to(&call.id, State::Canceled);
            let until = Instant::now() + std::time::Duration::from_secs(10);
            while runs.contexts.lock().unwrap().contains_key(&key) {
                assert!(Instant::now() < until, "it still holds its access");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        });
        silent.answers(waiting, &marker);
    }

    /// cl-1529: a run whose folder didn't answer begins again while its first start still takes files there: neither touches the other's.
    #[test]
    fn a_run_that_begins_again_has_files_of_its_own() {
        let machine = OneGpu::new();
        machine.service.hold_while(|| true);
        let (pool, held) = (machine.service.pool().unwrap(), machine.service.catalog.resolve(OneGpu::GENERATION).unwrap());
        let engine = &machine.service.engine;
        let storage = machine.project("project");
        let clip = crate::private_io::store(&storage).unwrap().put_bytes(b"a clip").unwrap();
        let input = crate::journal::InputFile { input_id: "clip".into(), digest: format!("sha256:{}", clip.sha256), length: clip.length, media_type: "video/mp4".into(), order: 0 };
        let invocation = crate::journal::Invocation { package: "_/demo".into(), entrypoint: "generate".into(), gpus: 1, inputs: vec![input], local_private: Some(storage.clone()), ..Default::default() };
        let run = engine.accept_runs("u", vec![crate::journal::Accepting { id: "run", digest: "sha256:run", invocation, objects: &[], spec: b"{}" }], false).unwrap().remove(0).unwrap().0;
        let plan = Plan { id: "p".into(), construction: "c".into(), executor: String::new(), executor_binary: None, installation: "m".into(), generation: held.record.identity.clone(), entrypoint: "generate".into(), slots: vec![], sources: vec![], unbound: BTreeMap::new(), degree: 1 };
        let own = crate::journal::Installation { actor: "u".into(), alias: "own".into(), generation: "o".repeat(32), package: "local/own".into(), interface: b"{}".to_vec(), ..Default::default() };
        crate::private_io::within(Some(storage.clone()), || engine.bind_installation(own.clone())).unwrap();
        let takes = || pool.takes(&run, &held, &plan, false)(engine, &run.id).unwrap();
        let clip = |files: &RunFiles| fs::read(&files.inputs.inputs["clip"].local).ok();
        let (first, second) = (takes(), takes());
        assert!(first.installed.contains(&own), "it may call its project's own packages");
        assert_ne!(first.spool.0, second.spool.0);
        let left = first.spool.0.clone();
        drop(first);
        assert!(!left.exists());
        assert_eq!(clip(&second).as_deref(), Some(b"a clip".as_slice()));
    }

    /// cl-1529: what the machine's own disk keeps of an encrypted project's run says nothing of the project: neither where it is, nor
    /// what its caller named the run, nor what was asked.
    #[cfg(unix)]
    #[test]
    fn the_machine_keeps_nothing_that_says_which_encrypted_project_ran() {
        let machine = OneGpu::new();
        let view = machine.dir.path().join("SecretFilm");
        fs::create_dir(&view).unwrap();
        let storage = LocalPrivateStorage { project_id: crate::uuid::simple().to_string(), generation: 1, view_root: platform::durable::canonical(&view).unwrap(), ordinary: false };
        let marker = LocalPrivateMarker { format_version: 1, storage: storage.clone(), token: "a".repeat(64) };
        fs::write(view.join(LOCAL_PRIVATE_MARKER), serde_json::to_vec(&marker).unwrap()).unwrap();
        crate::private_io::register(&storage, &marker.token, "u").unwrap();
        fn told(folder: &Path, said: &[&str], found: &mut Vec<String>) {
            for file in fs::read_dir(folder).unwrap().flatten() {
                let path = file.path();
                if file.file_type().unwrap().is_dir() { told(&path, said, found); continue; }
                let bytes = [path.to_string_lossy().as_bytes(), &fs::read(&path).unwrap_or_default()].concat();
                found.extend(said.iter().filter(|said| bytes.windows(said.len()).any(|at| at == said.as_bytes())).map(|said| format!("{said} in {}", path.display())));
            }
        }
        let engine = &machine.service.engine;
        let nothing = |when: &str| {
            engine.flush_journal();
            let mut found = vec![];
            told(&machine.dir.path().join("exec"), &["SecretFilm", "CallersName", "a prompt", "a line it wrote"], &mut found);
            assert_eq!(found, Vec::<String>::new(), "{when}");
        };
        let answers = machine.answers.clone();
        let answer = answers.lock().unwrap();
        let invocation = crate::journal::Invocation { package: "_/demo".into(), module: "demo:app".into(), entrypoint: "generate".into(), generation: OneGpu::GENERATION.into(), gpus: 1, degree: 1, local_private: Some(storage.clone()), ..Default::default() };
        // One that is yet to be prepared, and one that goes.
        let accept = |id: &str, spec: &[u8]| engine.accept_runs("u", vec![crate::journal::Accepting { id, digest: "sha256:run", invocation: invocation.clone(), objects: &[], spec }], false).unwrap().remove(0).unwrap().0;
        accept("CallersName", b"{\"prompt\":\"a prompt\"}");
        let run = accept("CallersName, again", &[]);
        nothing("accepted");
        engine.bind_prepared(&run.id, run.invocation, "", Default::default(), None).unwrap();
        machine.comes_to(&run.id, State::Running);
        engine.append_log(&run.id, "info", "a line it wrote").unwrap();
        nothing("running");
        drop(answer);
        machine.comes_to(&run.id, State::Completed);
        nothing("completed");
        assert!(engine.read_journal(|journal| journal.project_roots()).unwrap().contains_key(&storage.project_id));
    }

    /// cl-1564, cl-1518: a call of a run is recorded though another program holds the journal, or its project's records, as it's asked for.
    #[cfg(unix)]
    #[test]
    fn a_call_is_recorded_though_the_journal_is_held() {
        let machine = OneGpu::new();
        machine.service.hold_while(|| true);
        let engine = &machine.service.engine;
        let project = machine.project("project");
        let (run, private) = (machine.asks("run", OneGpu::GENERATION), machine.asks_in(&project, "private").unwrap());
        // As where the project couldn't be kept from other programs.
        let turn = crate::private_io::turn(&project.project_id).unwrap();
        crate::private_io::rest(&[(project.project_id.clone(), turn)].into(), &[]);
        let records = rusqlite::Connection::open(project.view_root.join(".vault-machine/objects.sqlite3")).unwrap();
        for (run, other) in [(run, machine.journal()), (private, records)] {
            other.execute_batch("BEGIN IMMEDIATE").unwrap();
            engine.append_call(&run, "child", b"{}").unwrap().unwrap();
            engine.flush_journal();
            other.execute_batch("ROLLBACK").unwrap();
            // Engine's own emptying of a WAL refuses a write for a moment too.
            let recorded = || engine.calls(&run).unwrap().len() == 1;
            assert!((0..100).any(|_| recorded() || { std::thread::sleep(std::time::Duration::from_millis(10)); false }));
        }
    }

    /// cr-627: no runtime says how long its stages took, so the time a run takes was known only as a whole, whatever its size and steps.
    #[cfg(unix)]
    #[test]
    fn a_run_keeps_how_long_its_stages_and_steps_took() {
        let machine = OneGpu::new();
        let engine = &machine.service.engine;
        let step = |step: u64, ms: f64| Frame { stage: "denoising".into(), position: Some(step), total: Some(3), step_ms: Some(ms), advance: step, ..Default::default() };
        let stage = |stage: &str| Frame { stage: stage.into(), step_ms: Some(0.0), ..Default::default() };
        *machine.shows.lock().unwrap() = vec![stage("encoding prompt"), stage("denoising"), step(1, 25.0), step(2, 15.0), step(3, 16.0), stage("decoding")];
        let run = machine.asks("run", OneGpu::GENERATION);
        machine.comes_to(&run, State::Completed);
        let measured: serde_json::Value = serde_json::from_slice(&engine.measurements(&run).unwrap().unwrap()).unwrap();
        let times = &measured["attribution"];
        let names: Vec<&str> = times["stages"].as_object().unwrap().keys().map(String::as_str).collect();
        assert_eq!(names, ["decoding", "denoising", "encoding prompt"]);
        let of = |stage: &str, what: &str| times["stages"][stage][what].as_f64().unwrap();
        assert!(names.iter().all(|stage| of(stage, "total_ms") == of(stage, "ended_unix_ms") - of(stage, "started_unix_ms")), "{times}");
        assert_eq!((of("encoding prompt", "ended_unix_ms"), of("denoising", "ended_unix_ms")), (of("denoising", "started_unix_ms"), of("decoding", "started_unix_ms")));
        let steps = &times["steps"]["denoising"];
        assert_eq!((steps["count"].as_u64(), steps["first_ms"].as_f64(), steps["last_ms"].as_f64()), (Some(3), Some(25.0), Some(16.0)));
        let run = engine.get(&run).unwrap();
        let (began, ended) = (times["stages"]["encoding prompt"]["started_unix_ms"].as_u64().unwrap(), times["stages"]["decoding"]["ended_unix_ms"].as_u64().unwrap());
        assert!(run.started_at_ms <= began && began <= ended && ended <= run.finished_at_ms, "{} {began} {ended} {}", run.started_at_ms, run.finished_at_ms);
    }

    /// cr-592: the worker a paused run goes on with counts from 0, and nothing of it showed until it had counted as much as the first.
    #[cfg(unix)]
    #[test]
    fn a_paused_runs_progress_goes_on_where_it_stopped() {
        let machine = OneGpu::new();
        let engine = &machine.service.engine;
        let answers = machine.answers.clone();
        let _answer = answers.lock().unwrap();
        let run = machine.asks("run", OneGpu::GENERATION);
        machine.comes_to(&run, State::Running);
        let pool = machine.service.pool().unwrap();
        let shows = |worker: &mut crate::calls::Seen, stage: &str, advance: u64| {
            crate::calls::observe(engine, &pool, &run, worker, &Frame { stage: stage.into(), advance, ..Default::default() }, None);
            let shown = engine.get(&run).unwrap();
            let progress: serde_json::Value = serde_json::from_str(shown.progress.as_deref().unwrap()).unwrap();
            (progress["stage"].as_str().unwrap().to_owned(), shown.completed_units)
        };
        let mut first = crate::calls::Seen::beginning(engine, &run);
        assert_eq!(shows(&mut first, "encoding", 3), ("encoding".to_owned(), 3));
        let mut next = crate::calls::Seen::beginning(engine, &run);
        assert_eq!(shows(&mut next, "denoising", 0), ("denoising".to_owned(), 3));
        assert_eq!(shows(&mut next, "decoding", 1), ("decoding".to_owned(), 4));
    }

    /// cl-1707: a question gets the GPU between two steps of a render, whose progress says so, whatever is written of the run meanwhile.
    #[cfg(unix)]
    #[test]
    fn a_render_that_a_question_pauses_says_so() {
        let machine = OneGpu::new();
        let engine = &machine.service.engine;
        let (pause, told) = std::sync::mpsc::channel();
        *machine.pauses.lock().unwrap() = Some(told);
        let render = machine.asks("render", OneGpu::GENERATION);
        machine.comes_to(&render, State::Running);
        engine.observe_progress(&render, 4, r#"{"stage":"denoising","step_ms":900.0,"position":4,"total":8}"#.into()).unwrap();
        let answers = machine.answers.clone();
        let answer = answers.lock().unwrap();
        let question = machine.asks_at("question", OneGpu::GENERATION, api::machine::Priority::Interactive);
        let until = |what: &str, is: &dyn Fn() -> bool| {
            let end = Instant::now() + std::time::Duration::from_secs(10);
            while !is() {
                assert!(Instant::now() < end, "{what}: {:?}", engine.get(&render).unwrap().progress);
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        };
        until("the question is in line", &|| machine.service.job(&engine.run_key(&question)).is_some());
        // That it pauses is also a line of its log, which is written only once it has said so.
        let later = engine.writes_nothing_itself();
        pause.send(()).unwrap();
        let says_paused = || engine.get(&render).unwrap().progress.is_some_and(|progress| progress.contains(r#""stage":"paused""#));
        until("the render says it's paused", &says_paused);
        engine.flush_journal();
        assert!(engine.logs(&render).unwrap().iter().any(|line| String::from_utf8_lossy(&line.product).contains("paused at step 4/8")));
        assert!(says_paused(), "{:?}", engine.get(&render).unwrap().progress);
        drop(later);
        engine.cancel(&render, "u").unwrap();
        machine.comes_to(&render, State::Canceled);
        drop(answer);
        machine.comes_to(&question, State::Completed);
    }

    /// cl-1729: a workflow's picture is a call of its own. A question pauses it, and the workflow's box says so until the picture goes on.
    #[cfg(unix)]
    #[test]
    fn a_workflow_whose_picture_a_question_pauses_says_so() {
        let machine = OneGpu::new();
        let engine = &machine.service.engine;
        let (pause, told) = std::sync::mpsc::channel();
        *machine.pauses.lock().unwrap() = Some(told);
        let invocation = crate::journal::Invocation { package: "_/demo".into(), module: "demo:app".into(), entrypoint: "generate".into(), generation: OneGpu::GENERATION.into(), gpus: 1, degree: 1, ..Default::default() };
        let flow = engine.accept_runs("u", vec![crate::journal::Accepting { id: "flow", digest: "sha256:flow", invocation: crate::journal::Invocation { gpus: 0, degree: 0, ..invocation.clone() }, objects: &[], spec: b"{}" }], false).unwrap().remove(0).unwrap().0;
        engine.with_journal(|j| { assert!(j.claim(&flow.id, 0)?); j.register_process(&flow.id, Birth::own()?)?; j.running(&flow.id, None) }).unwrap();
        let own = r#"{"stage":"Generating the front view","step_ms":0.0}"#;
        engine.observe_progress(&flow.id, 1, own.into()).unwrap();
        let picture = engine.accept_child("u", "flow/0", "sha256:picture", invocation.clone(), &flow, Some(crate::journal::PREPARING)).unwrap().0.id;
        engine.bind_prepared(&picture, crate::journal::Invocation { parent: flow.id.clone(), ..invocation }, "", Default::default(), None).unwrap();
        machine.comes_to(&picture, State::Running);
        let answers = machine.answers.clone();
        let answer = answers.lock().unwrap();
        let question = machine.asks_at("question", OneGpu::GENERATION, api::machine::Priority::Interactive);
        let says = || engine.get(&flow.id).unwrap().progress.unwrap();
        let until = |what: &str, is: &dyn Fn() -> bool| {
            let end = Instant::now() + std::time::Duration::from_secs(10);
            while !is() {
                assert!(Instant::now() < end, "{what}: {}", says());
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        };
        until("the question is in line", &|| machine.service.job(&engine.run_key(&question)).is_some());
        assert_eq!(says(), own);
        pause.send(()).unwrap();
        until("the workflow says it's paused", &|| says().contains(r#""stage":"paused""#));
        drop(answer);
        machine.comes_to(&question, State::Completed);
        until("the workflow says what it said before", &|| says() == own);
        machine.comes_to(&picture, State::Completed);
        engine.finish(&flow.id, Outcome::Completed(crate::journal::ResultRecord { value: serde_json::json!({}), artifacts: vec![], asset_bindings: vec![], adjustments: vec![] })).unwrap();
    }

    /// cl-1518: the scheduler's own thread ends a run that it refuses, and waits there for no other run's outcome, whose maker may be waiting
    /// for the scheduler.
    #[cfg(unix)]
    #[test]
    fn a_refused_run_waits_for_no_other_runs_outcome() {
        let machine = OneGpu::new();
        let service = &machine.service;
        let origin = crate::origin::Machine::new(crate::storage::open(&machine.dir.path().join("models")).unwrap(), None).unwrap();
        let runs = Arc::new(crate::runs::Runs {
            objects: Arc::new(crate::objects::Objects::new(service.engine.clone())), publisher: crate::published::Publisher::new(origin), service: service.clone(),
            own_hub: None, contexts: Default::default(), projection: Default::default(), wasm_memo: Default::default(), need_fetches: Default::default(),
        });
        let makes = Arc::downgrade(&runs);
        service.engine.on_settled(Box::new(move |record| if let Some(runs) = makes.upgrade() { runs.settled(record) }));
        let answer = machine.answers.lock().unwrap();
        let running = machine.asks("running", OneGpu::GENERATION);
        machine.comes_to(&running, State::Running);
        let refused = machine.asks("refused", OneGpu::GENERATION);
        let job = loop {
            if let Some(job) = service.job(&service.engine.run_key(&refused)) { break job }
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        runs.projection.at(&service.engine.run_key(&running), || {
            let pool = service.pool().unwrap();
            pool.scheduler().plan_failed(job, "no live GPU can serve width 1");
            let (answers, answered) = std::sync::mpsc::channel();
            std::thread::spawn(move || answers.send(pool.scheduler().release_constructions_outcome(1, &[], "test")));
            assert!(answered.recv_timeout(std::time::Duration::from_secs(20)).is_ok(), "the scheduler waits for another run's outcome");
        });
        machine.comes_to(&refused, State::Failed);
        assert!(service.engine.public_terminal(&refused).unwrap().is_some());
        drop(answer);
    }

    /// cl-1650: a project's folder is deleted while a run of it renders and another waits in line. The render goes on. As it ends the
    /// project's records go, the other leaves the line, and the worker forgets what it kept of the project.
    #[cfg(unix)]
    #[test]
    fn a_deleted_projects_render_goes_on_and_takes_its_records_as_it_ends() {
        let machine = OneGpu::new();
        let (service, engine) = (&machine.service, &machine.service.engine);
        let origin = crate::origin::Machine::new(crate::storage::open(&machine.dir.path().join("models")).unwrap(), None).unwrap();
        let _runs = crate::serve::wire_runs(&origin, service, None).unwrap();
        let answers = machine.answers.clone();
        let answer = answers.lock().unwrap();
        let (storage, renders) = private_run(&machine);
        let behind = machine.asks_in(&storage, "behind").unwrap();
        let comes = |what: &str, is: &dyn Fn() -> bool| {
            let until = Instant::now() + std::time::Duration::from_secs(10);
            while !is() {
                assert!(Instant::now() < until, "{what}");
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        };
        comes("the other waits in line", &|| service.job(&engine.run_key(&behind)).is_some());
        let stop = engine.run_stop(&renders);
        fs::remove_dir_all(&storage.view_root).unwrap();
        assert!(!engine.forget_project(&storage.project_id).unwrap());
        assert!(engine.owns_key(&engine.run_key(&renders)) && !stop.is_cancelled() && machine.forgot.lock().unwrap().is_empty());
        drop(answer);
        let gone = |run: &str| engine.get(run).is_err_and(|error| error.kind() == io::ErrorKind::NotFound);
        comes("their records go", &|| gone(&renders) && gone(&behind));
        comes("the other leaves the line", &|| service.job(&engine.run_key(&behind)).is_none());
        // It hears so twice if both end at the same moment.
        comes("the worker forgets the project", &|| !machine.forgot.lock().unwrap().is_empty());
        assert!(machine.forgot.lock().unwrap().iter().all(|gone| *gone == storage.project_id));
        let other = machine.asks("other", OneGpu::GENERATION);
        machine.comes_to(&other, State::Completed);
    }

    /// A project's warm set comes back as the machine first opens it after a start. Opened again later, it leaves the set that was sent last.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_project_opened_again_leaves_the_warm_set_as_it_is() {
        const SCOPE: &str = "project:beta";
        const KEY: [u8; 32] = [0x78; 32];
        let runs_of = |machine: &OneGpu| {
            let origin = crate::origin::Machine::new(crate::storage::open(&machine.dir.path().join("models")).unwrap(), None).unwrap();
            Arc::new(crate::runs::Runs {
                objects: Arc::new(crate::objects::Objects::new(machine.service.engine.clone())), publisher: crate::published::Publisher::new(origin), service: machine.service.clone(),
                own_hub: None, contexts: Default::default(), projection: Default::default(), wasm_memo: Default::default(), need_fetches: Default::default(),
            })
        };
        let opens = |machine: &OneGpu, runs: &Arc<crate::runs::Runs>| {
            let vault = machine.service.engine.sealed_vault().unwrap();
            assert!(vault.is_scope_locked(SCOPE));
            runs.open_scope(vault, SCOPE, KEY, "u").unwrap();
        };
        let locks = |machine: &OneGpu, runs: &crate::runs::Runs| {
            let lifecycle = crate::machine::lifecycle::Lifecycle::open(machine.dir.path().join("idle.json"), false, true, 900_000, false).unwrap();
            machine.service.engine.sealed_vault().unwrap().let_go(|_, _| true);
            assert!(!runs.lock_unused(&lifecycle));
        };
        let levels = |machine: &OneGpu| machine.service.pool().unwrap().warm_set("u").iter().map(|member| member.level).collect::<Vec<_>>();

        // A machine that kept a tool ready for the project, and what it has of it on its disk.
        let before = OneGpu::rental(&[("most", 0)]);
        let runs = runs_of(&before);
        opens(&before, &runs);
        let item = serde_json::to_vec(&api::machine::WarmItem { entrypoint: "most".into(), level: api::machine::WarmLevel::Imported, ..Default::default() }).unwrap();
        let kept = KeptMember {
            installation: "demo".into(), level: Level::Imported.name().into(), preparation: String::new(),
            item: base64::Engine::encode(&base64::engine::general_purpose::STANDARD, item),
        };
        crate::sealed_vault::within_scope(SCOPE.into(), || {
            let engine = &before.service.engine;
            engine.bind_installation(crate::journal::Installation {
                actor: "u".into(), alias: "demo".into(), generation: OneGpu::GENERATION.into(), package: "_/demo".into(), release: "0.30.0".into(),
                interface: b"{}".to_vec(), hub: String::new(), manifest: String::new(),
            }).unwrap();
            engine.with_journal(|journal| journal.replace_warm_set("u", &[serde_json::to_string(&kept).unwrap()])).unwrap();
        });
        locks(&before, &runs);

        let machine = OneGpu::rental(&[("most", 0)]);
        let scopes = |machine: &OneGpu| machine.service.engine.sealed_vault().unwrap().vault_root().to_path_buf();
        let names = |machine: &OneGpu| fs::read_dir(scopes(machine)).unwrap().map(|entry| entry.unwrap().file_name()).collect::<BTreeSet<_>>();
        let left: Vec<_> = names(&before).difference(&names(&machine)).cloned().collect();
        assert_eq!(left.len(), 1);
        assert!(std::process::Command::new("cp").arg("-R").arg(scopes(&before).join(&left[0])).arg(scopes(&machine)).status().unwrap().success());
        let (runs, pool) = (runs_of(&machine), machine.service.pool().unwrap());
        opens(&machine, &runs);
        assert_eq!(levels(&machine), [Level::Imported]);

        pool.set_members("u", vec![Member::new(machine.service.catalog.resolve(OneGpu::GENERATION).unwrap(), None, Level::Installed, None, None)]);
        locks(&machine, &runs);
        opens(&machine, &runs);
        assert_eq!(levels(&machine), [Level::Installed]);
    }

    /// A lock drops the project's warm set, and no other caller's. The next opening brings it back. A run that's going keeps the lock away.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_locked_projects_warm_set_goes_and_comes_back() {
        let machine = OneGpu::rental(&[("most", 0)]);
        let service = &machine.service;
        let (engine, pool) = (&service.engine, service.pool().unwrap());
        let vault = engine.sealed_vault().unwrap().clone();
        let origin = crate::origin::Machine::new(crate::storage::open(&machine.dir.path().join("models")).unwrap(), None).unwrap();
        let runs = Arc::new(crate::runs::Runs {
            objects: Arc::new(crate::objects::Objects::new(engine.clone())), publisher: crate::published::Publisher::new(origin), service: service.clone(),
            own_hub: None, contexts: Default::default(), projection: Default::default(), wasm_memo: Default::default(), need_fetches: Default::default(),
        });
        let lifecycle = crate::machine::lifecycle::Lifecycle::open(machine.dir.path().join("idle.json"), false, true, 900_000, false).unwrap();
        let payload = api::machine::Json::parse(r#"{"prompt":"a field"}"#.to_owned()).unwrap();
        let item = api::machine::WarmItem { entrypoint: "most".into(), level: api::machine::WarmLevel::Gpu, payload: Some(payload.clone()), ..Default::default() };
        let kept = KeptMember {
            installation: "demo".into(), level: Level::Gpu.name().into(), preparation: String::new(),
            item: base64::Engine::encode(&base64::engine::general_purpose::STANDARD, serde_json::to_vec(&item).unwrap()),
        };
        machine.in_project(|| {
            engine.bind_installation(crate::journal::Installation {
                actor: "u".into(), alias: "demo".into(), generation: OneGpu::GENERATION.into(), package: "_/demo".into(), release: "0.30.0".into(),
                interface: b"{}".to_vec(), hub: String::new(), manifest: String::new(),
            }).unwrap();
            engine.with_journal(|journal| journal.replace_warm_set("u", &[serde_json::to_string(&kept).unwrap()])).unwrap();
            assert!(vault.take_warm_set(OneGpu::PROJECT));
            runs.restore_warm_sets().unwrap();
        });
        pool.set_members("v", vec![Member::new(service.catalog.resolve(OneGpu::GENERATION).unwrap(), None, Level::Installed, None, None)]);
        let sets = || (pool.warm_set("u"), pool.warm_set("v").len());
        let (of_project, others) = sets();
        assert_eq!((of_project.len(), others), (1, 1));
        assert_eq!(of_project[0].payload, Some(payload.clone()));
        let in_memory = Arc::downgrade(&of_project[0]);
        drop(of_project);

        let answers = machine.answers.lock().unwrap();
        let run = machine.in_project(|| machine.takes("run", "most", 1, None));
        machine.in_project(|| machine.comes_to(&run, State::Running));
        vault.let_go(|_, _| true);
        assert!(runs.lock_unused(&lifecycle), "a run is going");
        assert!(!runs.lock_if_unused(OneGpu::PROJECT, &lifecycle).unwrap(), "a run is going");
        assert_eq!((sets().0.len(), vault.is_scope_locked(OneGpu::PROJECT)), (1, false));
        drop(answers);
        let until = Instant::now() + std::time::Duration::from_secs(10);
        while !vault.is_scope_locked(OneGpu::PROJECT) || in_memory.strong_count() > 0 {
            assert!(Instant::now() < until, "locked: {}, held {} times", vault.is_scope_locked(OneGpu::PROJECT), in_memory.strong_count());
            runs.lock_unused(&lifecycle);
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let (of_project, others) = sets();
        assert_eq!((of_project.len(), others), (0, 1));

        // An opening that a lock overtakes leaves it to the next one.
        runs.take_up_warm_set(&vault, OneGpu::PROJECT);
        assert_eq!(sets().0.len(), 0);
        let opens = |scope: &str| drop(runs.open_scope(&vault, scope, [0x77; 32], "u").unwrap());
        opens(OneGpu::PROJECT);
        assert_eq!(sets().0[0].payload, Some(payload));

        // The same caller's set of another project, or one sent since, stays as it's opened again. Its own comes back once that's gone.
        let locks = |scope: &str| {
            vault.let_go(|of, _| of == scope);
            let until = Instant::now() + std::time::Duration::from_secs(10);
            while !vault.is_scope_locked(scope) {
                assert!(Instant::now() < until, "{scope} isn't locked");
                runs.lock_unused(&lifecycle);
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        };
        let of = || pool.members.lock().unwrap().get("u").and_then(|set| set.scope.clone());
        let another = || vec![Member::new(service.catalog.resolve(OneGpu::GENERATION).unwrap(), None, Level::Installed, None, None)];
        let (project, ordinary) = ("project:beta", "scratch:55555555555555555555555555555555");
        for (other, sent) in [(project, true), (project, false), (ordinary, true)] {
            locks(OneGpu::PROJECT);
            opens(other);
            crate::sealed_vault::within_scope(other.into(), || match sent {
                true => pool.set_members("u", another()),
                false => assert!(pool.restore_members("u", another())),
            });
            opens(OneGpu::PROJECT);
            assert_eq!(of().as_deref(), Some(other), "sent: {sent}");
            match other == project {
                true => locks(other),
                false => pool.set_members("u", vec![]),
            }
            assert_eq!(of(), None);
            locks(OneGpu::PROJECT);
            opens(OneGpu::PROJECT);
            assert_eq!(of().as_deref(), Some(OneGpu::PROJECT));
        }
        // An ordinary one that was itself restored makes way.
        locks(OneGpu::PROJECT);
        assert!(crate::sealed_vault::within_scope(ordinary.into(), || pool.restore_members("u", another())));
        opens(OneGpu::PROJECT);
        assert_eq!(of().as_deref(), Some(OneGpu::PROJECT));
    }

    /// cl-1564: a run's end waits for what the run was told before it, also when there's room for the end alone.
    #[cfg(unix)]
    #[test]
    fn a_runs_end_never_goes_before_its_records() {
        let machine = OneGpu::new();
        machine.service.hold_while(|| true);
        let engine = &machine.service.engine;
        let result = || crate::journal::ResultRecord { value: serde_json::json!({}), artifacts: vec![], asset_bindings: vec![], adjustments: vec![] };
        let (fits, ends, canceled) = (machine.asks("fits", OneGpu::GENERATION), machine.asks("ends", OneGpu::GENERATION), machine.asks("canceled", OneGpu::GENERATION));
        let birth = Birth::of(std::process::id()).unwrap();
        engine.with_journal(|journal| { assert!(journal.claim(&ends, 1)?); journal.register_process(&ends, birth.clone())?; journal.running(&ends, None) }).unwrap();
        let finish = || engine.finish(&ends, Outcome::Completed(result()));
        let cancel = || engine.cancel(&canceled, "actor");
        engine.with_journal(|journal| journal.full(true)).unwrap();
        for run in [&ends, &canceled] {
            engine.append_call(run, "child", serde_json::json!("x".repeat(1 << 20)).to_string().as_bytes()).unwrap().unwrap();
        }
        assert!(crate::journal::unwritten(&finish().unwrap_err()) && crate::journal::unwritten(&cancel().unwrap_err()));
        assert!([&ends, &canceled].iter().all(|run| !engine.get(run).unwrap().state.terminal()));
        assert_eq!(engine.cancel(&fits, "actor").unwrap().state, State::Canceled);
        engine.with_journal(|journal| journal.full(false)).unwrap();
        assert_eq!((finish().unwrap().state, cancel().unwrap().state), (State::Completed, State::Canceled));
        assert!([&ends, &canceled].iter().all(|run| engine.calls(run).unwrap().len() == 1));
    }

    /// cl-1564: a machine that stops gives up a record that can't be written, and then writes how its run ended.
    #[cfg(unix)]
    #[test]
    fn a_stop_writes_an_end_that_waited_for_a_record() {
        let machine = OneGpu::new();
        machine.service.hold_while(|| true);
        let engine = &machine.service.engine;
        let run = machine.asks("run", OneGpu::GENERATION);
        let birth = Birth::of(std::process::id()).unwrap();
        engine.with_journal(|journal| { assert!(journal.claim(&run, 1)?); journal.register_process(&run, birth.clone())?; journal.running(&run, None)?; journal.full(true) }).unwrap();
        engine.append_call(&run, "child", serde_json::json!("x".repeat(1 << 20)).to_string().as_bytes()).unwrap().unwrap();
        let result = crate::journal::ResultRecord { value: serde_json::json!({}), artifacts: vec![], asset_bindings: vec![], adjustments: vec![] };
        assert!(crate::journal::unwritten(&engine.finish(&run, Outcome::Completed(result)).unwrap_err()));
        machine.service.force_stop().unwrap();
        assert_eq!(engine.get(&run).unwrap().state, State::Completed);
    }

    /// cl-1564: a run whose answer is known already ends with it, also when the journal can't take that at first.
    #[cfg(unix)]
    #[test]
    fn a_known_answer_waits_for_the_journal() {
        let machine = OneGpu::new();
        machine.service.hold_while(|| true);
        let engine = &machine.service.engine;
        let invocation = crate::journal::Invocation { package: "_/demo".into(), module: "demo:app".into(), entrypoint: "generate".into(), generation: OneGpu::GENERATION.into(), gpus: 1, degree: 1, ..Default::default() };
        let run = engine.accept_runs("u", vec![crate::journal::Accepting { id: "run", digest: "sha256:run", invocation, objects: &[], spec: b"{}" }], false).unwrap().remove(0).unwrap().0.id;
        // As its preparation begins (`Runs::prepare`).
        engine.observe_progress(&run, 0, "{}".into()).unwrap();
        engine.with_journal(|journal| journal.full(true)).unwrap();
        let answer = crate::journal::ResultRecord { value: serde_json::json!("x".repeat(1 << 20)), artifacts: vec![], asset_bindings: vec![], adjustments: vec![] };
        let call = crate::service::Call { entrypoint: "generate".into(), gpus: 1, degree: 1, ..Default::default() };
        // A refused try wakes nobody, who may wait for the same.
        let (epoch, invocation) = (engine.activity_epoch(), engine.get(&run).unwrap().invocation);
        assert!(crate::journal::unwritten(&engine.bind_prepared(&run, invocation, "", Default::default(), Some(answer.clone())).unwrap_err()));
        assert_eq!(engine.activity_epoch(), epoch);
        std::thread::scope(|threads| {
            let bound = threads.spawn(|| machine.service.bind_prepared(&run, OneGpu::GENERATION, call, "", Default::default(), Some(answer)));
            // It says why it waits.
            let mut seen = engine.observed_epoch();
            while engine.get(&run).unwrap().waiting.is_none_or(|why| !why.contains("disk is full")) {
                assert!(!bound.is_finished());
                seen = engine.wait_observed(seen, None);
            }
            engine.with_journal(|journal| journal.full(false)).unwrap();
            assert_eq!(bound.join().unwrap().unwrap().state, State::Completed);
        });
    }

    /// cl-1518: other programs read a project's records at any time, and write to them only while it has no unfinished run. So none comes
    /// between a run and its records, and one that writes as a run is sent holds up no other project's.
    #[cfg(unix)]
    #[test]
    fn no_other_program_writes_to_a_project_with_an_unfinished_run() {
        let machine = OneGpu::new();
        let (one, two) = (machine.project("one"), machine.project("two"));
        crate::private_io::records(&one).unwrap();
        let other = || {
            let other = rusqlite::Connection::open(one.view_root.join(".vault-machine/objects.sqlite3")).unwrap();
            other.busy_timeout(std::time::Duration::ZERO).unwrap();
            other
        };
        let (reader, writer) = (other(), other());
        reader.execute_batch("BEGIN").unwrap();
        reader.query_row("SELECT COUNT(*) FROM payloads", [], |row| row.get::<_, i64>(0)).unwrap();
        writer.execute_batch("BEGIN IMMEDIATE").unwrap();
        let refused = crate::objects::Refused::from(machine.asks_in(&one, "late").unwrap_err());
        assert_eq!(refused.code, "file_held");
        assert!(refused.message.contains("objects.sqlite3 is open in another program"), "{}", refused.message);
        let run = machine.asks_in(&two, "two").unwrap();
        machine.comes_to(&run, State::Completed);
        writer.execute_batch("ROLLBACK").unwrap();

        let writes = || writer.execute_batch("BEGIN IMMEDIATE; COMMIT");
        let engine = &machine.service.engine;
        let answers = machine.answers.clone();
        let answer = answers.lock().unwrap();
        let running = machine.asks_in(&one, "late").unwrap();
        machine.comes_to(&running, State::Running);
        writes().unwrap_err();
        let (waits, stopped) = (machine.asks_in(&one, "waits").unwrap(), machine.asks_in(&one, "stopped").unwrap());
        assert_eq!(engine.cancel(&stopped, "u").unwrap().state, State::Canceled);
        engine.cancel(&running, "u").unwrap();
        writes().unwrap_err();
        drop(answer);
        machine.comes_to(&waits, State::Completed);
        assert!(engine.get(&running).unwrap().state.terminal());
        let until = Instant::now() + std::time::Duration::from_secs(10);
        while writes().is_err() {
            assert!(Instant::now() < until, "its last run ended, and it's still held");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let run = machine.asks_in(&one, "after").unwrap();
        machine.comes_to(&run, State::Completed);
    }

    /// cl-1474: a run on a CPU executor that lives on ends without waiting for that process to exit.
    #[cfg(unix)]
    #[test]
    fn a_run_on_a_living_executor_ends_once_its_end_is_written() {
        let machine = OneGpu::new();
        machine.service.hold_while(|| true);
        let engine = &machine.service.engine;
        let run = machine.asks("cpu", OneGpu::GENERATION);
        struct Executor(std::process::Child);
        impl Drop for Executor {
            fn drop(&mut self) {
                let _ = self.0.kill();
                let _ = self.0.wait();
            }
        }
        let mut executor = Executor(std::process::Command::new("sleep").arg("600").spawn().unwrap());
        let birth = Birth::of(executor.0.id()).unwrap();
        engine.with_journal(|journal| { assert!(journal.claim(&run, 1)?); journal.register_process(&run, birth.clone())?; journal.running(&run, None) }).unwrap();
        let locked = machine.journal();
        locked.execute_batch("BEGIN IMMEDIATE").unwrap();
        let result = crate::journal::ResultRecord { value: serde_json::json!({}), artifacts: vec![], asset_bindings: vec![], adjustments: vec![] };
        let error = engine.finish(&run, Outcome::Completed(result)).unwrap_err();
        settle(&machine.service.pool().unwrap(), engine, &run, &error).unwrap_err();
        engine.notify_activity();
        assert_eq!(engine.get(&run).unwrap().state, State::Running);
        locked.execute_batch("ROLLBACK").unwrap();
        machine.comes_to(&run, State::Completed);
        assert!(executor.0.try_wait().unwrap().is_none());
    }

    #[cfg(unix)]
    #[test]
    fn surgical_eviction_preserves_warm_aba_unrelated_gpu_and_unconfirmed_accounting() {
        use crate::scheduler::leases::test_helpers::{lease_counts, open_active_writer};
        const GIB: u64 = 1 << 30;
        let dir = tempfile::tempdir().expect("tempdir");
        let writer = open_active_writer(&dir.path().join("store"));
        let h = writer.lock().unwrap().handle();
        let (ba, bb, bc, bg1) = (h.put_bytes(&[0x11u8; 4096]).unwrap(), h.put_bytes(&[0x22u8; 8192]).unwrap(), h.put_bytes(&[0x33u8; 2048]).unwrap(), h.put_bytes(&[0x44u8; 1024]).unwrap());
        let (bd, be) = (h.put_bytes(&[0x55u8; 512]).unwrap(), h.put_bytes(&[0x66u8; 256]).unwrap());
        let store = Arc::new(writer.lock().unwrap().store().clone());
        let (g0, g1) = (PhysicalGpuId::new("GPU-surg-0"), PhysicalGpuId::new("GPU-surg-1"));
        let mut cfg: GpuConfig = serde_json::from_value(serde_json::json!({ "devices": "0,1" })).unwrap();
        cfg.inventory = vec![
            crate::machine::receipt::Gpu { device_index: 0, device_name: "G0".into(), device_uuid: g0.0.clone(), driver_version: "570.0".into(), memory_bytes: 16 * GIB, pci_bus_id: "0000:01:00.0".into(), compute_cap: "8.9".into(), memory_class: "discrete".into() },
            crate::machine::receipt::Gpu { device_index: 1, device_name: "G1".into(), device_uuid: g1.0.clone(), driver_version: "570.0".into(), memory_bytes: 16 * GIB, pci_bus_id: "0000:02:00.0".into(), compute_cap: "8.9".into(), memory_class: "discrete".into() },
        ];
        let sp = Arc::new(MockObsSpawner { root: dir.path().join("w"), nvml_free: Arc::new(Mutex::new(BTreeMap::from([(g0.clone(), 12 * GIB), (g1.clone(), 12 * GIB)]))), ..Default::default() });
        let pool = Pool::new_with_spawner(&dir.path().join("pool"), cfg, store.clone(), Some(Arc::clone(&sp) as Arc<dyn crate::scheduler::shell::WorkerSpawner>)).expect("pool");
        pool.set_store_writer(Arc::clone(&writer));
        let engine = Engine::open(&dir.path().join("exec"), store).expect("engine");
        let bin = dir.path().join("stub-runtime");
        fs::write(&bin, b"stub").unwrap();
        fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).unwrap();
        let gens = dir.path().join("gens");
        let iface = serde_json::json!({"format": "cozy.package.interface/1", "application": "demo:app", "entrypoints": [{"name": "generate", "models": []}]});
        crate::published::publish_native_generation(&gens, "88888888888888888888888888888888", "_/demo", "0.30.0", &iface, "sha256:demo", &crate::native_executor::NativeExecutor::StrassenMultiCall(bin)).unwrap();
        let catalog = crate::catalog::Catalog::new(&gens).unwrap();
        fn wait_pred(mut pred: impl FnMut() -> bool) { let dl = Instant::now() + std::time::Duration::from_secs(4); while Instant::now() < dl && !pred() { std::thread::sleep(std::time::Duration::from_millis(10)); } assert!(pred()); }
        wait_pred(|| pool.scheduler().gpu_occupancy().len() == 2 && pool.scheduler().gpu_occupancy().iter().all(|o| !o.out_of_service && !o.busy && o.worker_pid.is_some()));
        let lacked = std::cell::Cell::new(None);
        let parts = std::cell::Cell::new(vec![]);
        let run_on = |id: &str, model: &str, sha: &str, bytes: u64, target_gpu: &PhysicalGpuId| {
            let held = catalog.resolve("88888888888888888888888888888888").unwrap();
            let rec = engine.accept_runs("u", vec![crate::journal::Accepting { id, digest: &format!("sha256:{id}"), invocation: crate::journal::Invocation { package: "_/demo".into(), entrypoint: "generate".into(), gpus: 1, ..Default::default() }, objects: &[], spec: b"{}" }], false).unwrap().into_iter().next().unwrap().unwrap().0;
            let mut plan = Plan { id: format!("p-{model}"), construction: model.into(), executor: String::new(), executor_binary: None, installation: "m".into(), generation: held.record.identity.clone(), entrypoint: "generate".into(), slots: vec![PlanSlot { binding: Binding { application: held.record.application.clone(), snapshot: sha.to_owned(), components: parts.take(), ..Binding::default() }, lane: "bf16".into(), precision: "bf16".into(), selected_encoded_bytes: bytes, on_demand: false, adapted: None, view: None }], sources: vec![], unbound: BTreeMap::new(), degree: 1 };
            plan.bind_native_executor(held.record.native_executor.as_ref()).unwrap();
            let mut rec = engine.bind_prepared(&rec.id, rec.invocation.clone(), &plan.id, Default::default(), None).unwrap();
            if let Some(needs) = lacked.take() {
                // Its worker had too little memory for it once already.
                engine.with_journal(|journal| journal.claim(&rec.id, 1)).unwrap();
                engine.wait_for_vram(&rec.id, needs).unwrap();
                rec = engine.get(&rec.id).unwrap();
            }
            let mut spec = pool.build_job_spec(&engine, &rec, &held, &plan);
            spec.preferred_gpus = vec![target_gpu.clone()];
            pool.submit_gpu_run(&engine, &rec, held, plan, spec, None).unwrap();
            let rid = rec.id.clone();
            wait_pred(|| engine.get(&rid).unwrap().state == State::Completed);
            wait_pred(|| pool.scheduler().gpu_occupancy().iter().all(|o| !o.busy));
        };

        // (a) A -> B -> A stays warm on GPU 0 when both fit (0 evictions, 0 cold reload of A).
        run_on("r-a1", "model-a", &ba.sha256, 2 * GIB, &g0);
        wait_pred(|| pool.scheduler().gpu_status_overlays().get(&g0).is_some_and(|ov| ov.telemetry_reported && ov.nvml_free_bytes == 12 * GIB));
        sp.nvml_free.lock().unwrap().insert(g0.clone(), 9 * GIB);
        run_on("r-b1", "model-b", &bb.sha256, 3 * GIB, &g0);
        wait_pred(|| pool.scheduler().gpu_status_overlays().get(&g0).is_some_and(|ov| ov.nvml_free_bytes == 9 * GIB));
        run_on("r-a2", "model-a", &ba.sha256, 2 * GIB, &g0);
        assert!(sp.released.lock().unwrap().is_empty(), "A->B->A fitting on GPU 0 must perform 0 evictions");
        assert_eq!(*sp.loads.lock().unwrap(), vec![(g0.clone(), "model-a".into()), (g0.clone(), "model-b".into())]);
        assert_eq!(lease_counts(&writer), (2, 4096 + 8192));
        // Two names of one session, as a model with and without a LoRA: they hold it once, and it stays for as long as one of them does.
        let evict = |keep: Option<&str>| {
            let on = pool.scheduler().gpu_occupancy()[0].clone();
            pool.evict_idle_permanent_worker_on_gpu(&g0, on.worker_incarnation, on.worker_pid, 0, keep, EvictTarget::All)
        };
        let share = |session: u64| ["model-a", "model-b"].map(|name| pool.resident_session_is(0, name, session));
        assert_eq!(pool.tracked_resident_bytes_on(0, None), 5 * GIB);
        share(7);
        assert_eq!(pool.tracked_resident_bytes_on(0, None), 3 * GIB);
        assert_eq!(evict(Some("model-a")), (0, 0));
        // Nor does its idle name go while the other one runs.
        let pid = pool.scheduler().gpu_occupancy()[0].worker_pid.expect("its worker");
        let runs = |calls: Option<usize>| {
            let mut models = pool.models.lock().unwrap();
            let live = &mut models.entry(pid).or_default().live;
            live.remove("model-a");
            live.extend(calls.map(|calls| ("model-a".to_owned(), calls)));
        };
        runs(Some(1));
        assert_eq!(evict(None), (0, 0));
        runs(None);
        assert!(sp.released.lock().unwrap().is_empty());
        share(0);
        // A computer short of RAM gets none back from a card's own memory, so both stay (cr-514).
        assert!(pool.give_host_ram(false).is_none() && sp.released.lock().unwrap().is_empty());

        // (b) A run for which there's too little room sends nobody away: its worker has idle models give what lacks (cr-745). Only once that
        // wasn't enough do they leave whole. A resident of GPU 1 stays untouched.
        run_on("r-g1", "model-gpu1", &bg1.sha256, 3 * GIB, &g1);
        wait_pred(|| pool.scheduler().gpu_status_overlays().get(&g1).is_some_and(|ov| ov.warm_models.iter().any(|m| m == "model-gpu1")));
        let inc0 = pool.scheduler().gpu_occupancy()[0].worker_incarnation;
        let full = |models: &[&str]| {
            let resident = |model: &&str| executor_api::ResidentModel { construction: (*model).into(), gpu: 0, tier: executor_api::ResidencyTier::Gpu, ..Default::default() };
            pool.scheduler().residency_report(g0.clone(), inc0, executor_api::GpuResidency {
                gpu: g0.clone(), local_ordinal: 0, worker_incarnation: inc0, nvml_free_bytes: GIB / 2, varena_reclaimable_bytes: 5 * GIB,
                resident_models: models.iter().map(resident).collect(), ..Default::default()
            });
            wait_pred(|| pool.scheduler().gpu_status_overlays().get(&g0).is_some_and(|ov| ov.nvml_free_bytes == GIB / 2));
        };
        full(&["model-a", "model-b"]);
        sp.nvml_free.lock().unwrap().insert(g0.clone(), 8 * GIB);
        run_on("r-c1", "model-c", &bc.sha256, GIB, &g0);
        assert!(sp.released.lock().unwrap().is_empty(), "nobody leaves beforehand");
        full(&["model-a", "model-b", "model-c"]);
        lacked.set(Some(4 * GIB));
        run_on("r-d1", "model-d", &bd.sha256, 4 * GIB, &g0);
        let rels = sp.released.lock().unwrap().clone();
        for model in ["model-a", "model-b", "model-c"] {
            assert!(rels.iter().any(|(g, v)| *g == g0 && v.iter().any(|c| c == model)), "{model}");
        }
        let gone = |model: &str| sp.released.lock().unwrap().iter().any(|(_, v)| v.iter().any(|c| c == model));
        assert!(!gone("model-d"));
        // No computer has RAM for these weights, so the idle one leaves whole beforehand, but not for one that's there already.
        full(&["model-d"]);
        run_on("r-e1", "model-e", &be.sha256, 1 << 50, &g0);
        assert!(gone("model-d"));
        run_on("r-d2", "model-d", &bd.sha256, GIB, &g0);
        full(&["model-d", "model-e"]);
        sp.released.lock().unwrap().clear();
        run_on("r-e2", "model-e", &be.sha256, 1 << 50, &g0);
        assert!(!gone("model-d"));
        let rels = sp.released.lock().unwrap().clone();
        assert!(!rels.iter().any(|(g, _)| *g == g1) && pool.scheduler().gpu_status_overlays()[&g1].warm_models.iter().any(|m| m == "model-gpu1"));
        assert_eq!(lease_counts(&writer), (3, 1024 + 512 + 256));

        // (c) Failed/ignored release_constructions keeps resident accounting & bytes charged intact.
        let occ1 = pool.scheduler().gpu_occupancy()[1].clone();
        let pid1 = occ1.worker_pid.expect("gpu1 pid");
        pool.models.lock().unwrap().insert(pid1, ExecutorModels { constructions: BTreeMap::from([("model-gpu1".into(), vec![bg1.sha256.clone()])]), ..Default::default() });
        sp.ignore_release.lock().unwrap().insert(g1.clone());
        assert_eq!(pool.evict_idle_permanent_worker_on_gpu(&g1, occ1.worker_incarnation, Some(pid1), 1, None, EvictTarget::All), (0, 0));
        assert_eq!(pool.tracked_resident_bytes_on(1, Some(pid1)), 3 * GIB);
        assert!(pool.models.lock().unwrap()[&pid1].constructions.contains_key("model-gpu1") && pool.levels.lock().unwrap().contains_key(&ConstructionLaneKey::new("model-gpu1", 1)));
        assert!(pool.scheduler().gpu_status_overlays()[&g1].warm_models.iter().any(|m| m == "model-gpu1"));
        assert_eq!(lease_counts(&writer), (3, 1024 + 512 + 256));
        sp.ignore_release.lock().unwrap().remove(&g1);
        pool.evict_idle().expect("final evict");
        assert_eq!(lease_counts(&writer), (0, 0));

        // An idle machine lets go of its models, but not of one that is kept warm (cl-1880), on none of the cards that hold it. The
        // kept function has two on-demand models that its calls go without, one of them another part of the same checkpoint. A model that is
        // another part of it is another one.
        let held = catalog.resolve("88888888888888888888888888888888").unwrap();
        let slot = |sha: &str, bytes: u64, components: &[&str], on_demand: bool| PlanSlot { binding: Binding { application: held.record.application.clone(), snapshot: sha.to_owned(), components: components.iter().map(|part| part.to_string()).collect(), ..Binding::default() }, lane: "bf16".into(), precision: "bf16".into(), selected_encoded_bytes: bytes, on_demand, adapted: None, view: None };
        let (a, b) = (|on_demand| slot(&ba.sha256, 2 * GIB, &["dit"], on_demand), |on_demand| slot(&bb.sha256, 3 * GIB, &[], on_demand));
        let name = |slot: PlanSlot| construction(&held.record.identity, &[slot], 1).unwrap();
        let (kept, other_part) = (name(a(false)), name(slot(&ba.sha256, 2 * GIB, &["dit_ref"], false)));
        let (name_b, name_gpu1) = (name(b(false)), name(slot(&bg1.sha256, 3 * GIB, &[], false)));
        let keep = |level: Option<Level>| {
            let mut plan = Plan { id: "p-kept".into(), construction: "gpu-".into(), executor: String::new(), executor_binary: None, installation: "m".into(), generation: held.record.identity.clone(), entrypoint: "generate".into(), slots: vec![slot(&ba.sha256, GIB, &["encoder"], true), a(false), b(true)], sources: vec![], unbound: BTreeMap::new(), degree: 1 };
            plan.bind_native_executor(held.record.native_executor.as_ref()).unwrap();
            pool.set_members("u", level.map(|level| Member::new(held.clone(), Some(plan), level, None, None)).into_iter().collect());
        };
        let goes = || {
            let before = sp.released.lock().unwrap().len();
            pool.release_idle();
            pool.scheduler().caught_up();
            sp.released.lock().unwrap()[before..].iter().flat_map(|(_, names)| names.clone()).collect::<BTreeSet<_>>()
        };
        parts.set(vec!["dit_ref".into()]);
        run_on("r-k0", "gpu-other-part", &ba.sha256, 2 * GIB, &g0);
        keep(Some(Level::Gpu));
        assert_eq!((pool.level(&other_part), pool.members("u")[0].0 < Level::Host), (Some(Level::Gpu), true));
        assert_eq!(goes(), BTreeSet::from([other_part]));
        keep(None);
        parts.set(vec!["dit".into()]);
        run_on("r-k1", "gpu-a", &ba.sha256, 2 * GIB, &g0);
        run_on("r-k2", "gpu-b", &bb.sha256, 3 * GIB, &g0);
        run_on("r-k3", "gpu-gpu1", &bg1.sha256, 3 * GIB, &g1);
        parts.set(vec!["dit".into()]);
        run_on("r-k4", "gpu-a", &ba.sha256, 2 * GIB, &g1);
        keep(Some(Level::Gpu));
        assert_eq!(goes(), BTreeSet::from([name_b.clone(), name_gpu1.clone()]));
        assert_eq!((pool.level(&kept), pool.level(&name_b), pool.level(&name_gpu1)), (Some(Level::Gpu), None, None));
        assert_eq!(pool.members("u"), [(Level::Gpu, "")]);
        for (at, gpu) in [&g0, &g1].into_iter().enumerate() {
            assert_eq!((pool.tracked_resident_bytes_on(at, None), &pool.scheduler().gpu_status_overlays()[gpu].warm_models), (2 * GIB, &vec![kept.clone()]));
        }
        keep(None);
        assert_eq!(goes(), BTreeSet::from([kept.clone()]));
        assert_eq!((pool.level(&kept), lease_counts(&writer)), (None, (0, 0)));

        // (d) An idle model goes for the little that's missing only while the other card runs something: what others miss, and on a
        // rented machine, where nothing is kept for others, what the run grew by.
        *sp.cached.lock().unwrap() = 1;
        let computer = Arc::new(Mutex::new(memory::Look::default()));
        let seen = Arc::clone(&computer);
        let host = memory::Host::watch_with(HostMode::Shared, &pool.notes, move || *seen.lock().unwrap()).expect("watch");
        let gone_for = |look: memory::Look| {
            *computer.lock().unwrap() = look;
            wait_pred(|| { host.nudge(); host.found() == Some(look) });
            let before = sp.released.lock().unwrap().len();
            pool.host_short(&host);
            sp.released.lock().unwrap()[before..].to_vec()
        };
        let others = memory::Look { available: 20 << 30, outside: (5 << 30) - (200 << 20), reserve: 5 << 30, calls: 1, ..Default::default() };
        let rented = memory::Look { available: 1 << 30, need: (1 << 30) + (600 << 20), outside: -1, reserve: -1, calls: 1, ..Default::default() };
        for (id, look) in [("r-g2", others), ("r-g3", rented)] {
            run_on(id, "model-gpu1", &bg1.sha256, 3 * GIB, &g1);
            assert_eq!(gone_for(look), [], "the only call is the run that has just ended");
            let (tx, rx) = std::sync::mpsc::channel();
            pool.scheduler().submit_job(
                JobSpec { id: pool.host_budget.alloc_job_id(), model_key: "another".into(), allowed_widths: vec![1], preferred_gpus: vec![g0.clone()], ..JobSpec::default() },
                JobMeta::default(), JobAction::OnDispatch(Box::new(move |r| { let _ = tx.send(r); })),
            );
            let running = rx.recv().unwrap().unwrap();
            wait_pred(|| pool.scheduler().gpu_occupancy()[0].busy);
            assert_eq!(gone_for(look), [(g1.clone(), vec!["model-gpu1".to_owned()])]);
            running.finish(true, "");
            wait_pred(|| pool.scheduler().gpu_occupancy().iter().all(|o| !o.busy));
        }
        host.stop();

        // (e) The two names of a session leave together. One of them alone gives nothing back.
        run_on("r-h1", "model-a", &ba.sha256, 2 * GIB, &g0);
        run_on("r-h2", "model-b", &bb.sha256, 3 * GIB, &g0);
        share(7);
        let all = pool.tracked_resident_bytes_on(0, None);
        pool.remove_resident_vram_on(0, None, "model-a");
        assert_eq!(pool.tracked_resident_bytes_on(0, None), all);
        pool.note_resident_vram(0, None, "model-a", 2 * GIB);
        share(7);
        let before = sp.released.lock().unwrap().len();
        let (names, bytes) = evict(None);
        assert_eq!((bytes, pool.tracked_resident_bytes_on(0, None)), (all, 0));
        let gone = sp.released.lock().unwrap()[before..].to_vec();
        assert!(names >= 2 && gone.contains(&(g0.clone(), vec!["model-a".to_owned(), "model-b".to_owned()])), "{gone:?}");
        pool.stop().expect("stop pool");
    }

    #[cfg(unix)]
    #[test]
    fn a21_scope_id_propagates_distinct_projects_on_same_worker() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = crate::storage::open(&dir.path().join("store")).expect("store");
        let mut cfg: GpuConfig = serde_json::from_value(serde_json::json!({ "devices": "0" })).unwrap();
        cfg.inventory = vec![crate::machine::receipt::Gpu { device_index: 0, device_name: "G0".into(), device_uuid: "GPU-a21-0".into(), driver_version: "570.0".into(), memory_bytes: 32 << 30, pci_bus_id: "0000:01:00.0".into(), compute_cap: "8.9".into(), memory_class: "discrete".into() }];
        let sp = Arc::new(MockObsSpawner { root: dir.path().join("w"), ..Default::default() });
        let pool = Pool::new_with_spawner(&dir.path().join("pool"), cfg, store.clone(), Some(Arc::clone(&sp) as Arc<dyn crate::scheduler::shell::WorkerSpawner>)).expect("pool");
        let engine = Engine::open_with_options(&dir.path().join("exec"), store, false, api::config::EncryptObjects::Ephemeral, false, crate::sealed_vault::no_swap).expect("engine");
        let vault = engine.sealed_vault().expect("sealed vault");
        vault.unlock_scope("project:a21-alpha", [0x11; 32], "shared-user").unwrap();
        vault.unlock_scope("project:a21-beta", [0x22; 32], "shared-user").unwrap();
        let bin = dir.path().join("stub-runtime");
        fs::write(&bin, b"stub").unwrap();
        fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).unwrap();
        let gens = dir.path().join("gens");
        let iface = serde_json::json!({"format": "cozy.package.interface/1", "application": "demo:app", "entrypoints": [{"name": "generate", "models": []}]});
        crate::published::publish_native_generation(&gens, "99999999999999999999999999999999", "_/demo", "0.30.0", &iface, "sha256:demo", &crate::native_executor::NativeExecutor::StrassenMultiCall(bin)).unwrap();
        let catalog = crate::catalog::Catalog::new(&gens).unwrap();
        fn wait_pred(mut pred: impl FnMut() -> bool) { let dl = Instant::now() + std::time::Duration::from_secs(4); while Instant::now() < dl && !pred() { std::thread::sleep(std::time::Duration::from_millis(10)); } assert!(pred()); }
        wait_pred(|| pool.scheduler().gpu_occupancy().first().is_some_and(|o| !o.out_of_service && o.worker_pid.is_some()));
        let run_scoped = |scope: &str, req_id: &str| crate::sealed_vault::within_scope(scope.into(), || {
            let held = catalog.resolve("99999999999999999999999999999999").unwrap();
            let rec = engine.accept_runs("shared-user", vec![crate::journal::Accepting { id: req_id, digest: &format!("sha256:{req_id}"), invocation: crate::journal::Invocation { package: "_/demo".into(), entrypoint: "generate".into(), gpus: 1, ..Default::default() }, objects: &[], spec: b"{}" }], false).unwrap().into_iter().next().unwrap().unwrap().0;
            let mut plan = Plan { id: "p-a21".into(), construction: "c-a21".into(), executor: String::new(), executor_binary: None, installation: "m".into(), generation: held.record.identity.clone(), entrypoint: "generate".into(), slots: vec![], sources: vec![], unbound: BTreeMap::new(), degree: 1 };
            plan.bind_native_executor(held.record.native_executor.as_ref()).unwrap();
            let rec = engine.bind_prepared(&rec.id, rec.invocation.clone(), &plan.id, Default::default(), None).unwrap();
            let spec = pool.build_job_spec(&engine, &rec, &held, &plan);
            let sid = spec.scope_id;
            pool.submit_gpu_run(&engine, &rec, held, plan, spec, None).unwrap();
            let (rid, scope_s) = (rec.id.clone(), scope.to_owned());
            wait_pred(|| crate::sealed_vault::within_scope(scope_s.clone(), || engine.get(&rid).unwrap().state == State::Completed));
            wait_pred(|| pool.scheduler().gpu_occupancy().iter().all(|o| !o.busy));
            sid
        });
        let (s_a1, s_b, s_a2) = (run_scoped("project:a21-alpha", "req-a1"), run_scoped("project:a21-beta", "req-b1"), run_scoped("project:a21-alpha", "req-a2"));
        assert!(s_a1 != executor_api::ScopeId(0) && s_b != executor_api::ScopeId(0) && s_a1 != s_b && s_a1 == s_a2);
        assert_eq!(pool.scheduler().gpu_occupancy()[0].worker_incarnation, 1);
        assert_eq!(*sp.scopes.lock().unwrap(), vec![Some(s_a1), Some(s_b), Some(s_a1)]);
        pool.stop().expect("stop pool");
    }

    /// A worker that takes two calls at once and keeps what it holds of each by the id it was given, as `gpu-worker` does.
    #[cfg(unix)]
    struct TwoCallsSpawner {
        inc: std::sync::atomic::AtomicU64,
        root: PathBuf,
        /// Lets it answer the calls it has, the last first.
        answer: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
        /// The ids of the calls it was given.
        given: Arc<Mutex<Vec<String>>>,
    }
    #[cfg(unix)]
    impl crate::scheduler::shell::WorkerSpawner for TwoCallsSpawner {
        fn next_incarnation(&self, _: &PhysicalGpuId, min: u64) -> io::Result<u64> { Ok(self.inc.fetch_add(1, Ordering::AcqRel).saturating_add(1).max(min)) }
        fn spawn_worker(&self, gpu: &PhysicalGpuId, _: u32, inc: u64, _: bool) -> io::Result<Option<crate::scheduler::shell::SpawnedWorker>> {
            use executor_api::{Command, Frame, Outcome, ResultRef};
            let (engine_stream, mut commands) = platform::ipc::pair()?;
            let (writer, peer) = (Arc::new(Mutex::new(engine_stream.try_clone()?)), Arc::new(Mutex::new(commands.try_clone()?)));
            fs::create_dir_all(&self.root)?;
            let send = move |frame: Frame| { let _ = crate::seam::write_body(&mut peer.lock().unwrap(), &serde_json::to_vec(&frame).unwrap()); };
            let ended = |id: &str, terminal: &str, prompt: &str| {
                let body = serde_json::to_vec(&serde_json::json!({"text": prompt})).unwrap();
                let result = (terminal == "succeeded").then(|| ResultRef::from_canonical_bytes(format!("sha256:{}", tensorfs::sha256::hex_digest(&body)), &body));
                Frame { reply: "invoke".into(), request_id: id.into(), ok: true, quiescent: true, outcome: Some(Outcome { terminal: terminal.into(), origin: String::new(), code: String::new(), message: String::new(), traceback: String::new(), paused_checkpoint: None }), result_ref: result, ..Frame::default() }
            };
            // The calls that run: each one's id, and the prompt prepared for it.
            let (calls, given) = (Arc::new(Mutex::new(Vec::<(String, String)>::new())), self.given.clone());
            if let Some(answer) = self.answer.lock().unwrap().take() {
                let (calls, send) = (calls.clone(), send.clone());
                std::thread::spawn(move || while answer.recv().is_ok() {
                    for (id, prompt) in calls.lock().unwrap().drain(..).rev() { send(ended(&id, "succeeded", &prompt)); }
                });
            }
            std::thread::spawn(move || {
                let mut reader = crate::seam::FrameReader::default();
                let (mut prepared, mut preparing) = (BTreeMap::<String, String>::new(), vec![]);
                while let Ok(Some(raw)) = reader.read_body(&mut commands) {
                    match Command::decode(&raw).unwrap() {
                        Command::Start(_) => send(Frame { reply: "start".into(), ok: true, quiescent: true, ..Frame::default() }),
                        Command::Load(_) => send(Frame { reply: "load".into(), ok: true, quiescent: true, ..Frame::default() }),
                        Command::PrepareRequest(call) => {
                            prepared.insert(call.request_id.clone(), call.payload.0["prompt"].as_str().unwrap().to_owned());
                            preparing.push(call.request_id);
                            if preparing.len() == 2 {
                                for id in preparing.drain(..) { send(Frame { reply: "prepare_request".into(), request_id: id, ok: true, quiescent: true, ..Frame::default() }); }
                            }
                        }
                        Command::Invoke(call) => {
                            given.lock().unwrap().push(call.request_id.clone());
                            let mut calls = calls.lock().unwrap();
                            calls.push((call.request_id.clone(), prepared.remove(&call.request_id).unwrap_or_else(|| "nothing prepared".into())));
                            if calls.len() == 2 {
                                for (id, prompt) in calls.iter() {
                                    let text = executor_api::TextFrame { output: "text".into(), delta: prompt.clone(), ..Default::default() };
                                    send(Frame { event: Some(executor_api::Event::Progress), kind: device_executor::Kind::Text, request_id: id.clone(), text: Some(text), ..Frame::default() });
                                }
                            }
                        }
                        Command::Cancel(call) => calls.lock().unwrap().retain(|(id, prompt)| {
                            let runs_on = *id != call.request_id;
                            if !runs_on { send(ended(id, "canceled", prompt)); }
                            runs_on
                        }),
                        _ => {}
                    }
                }
            });
            let hello = executor_api::Hello { option_b_worker: 1, concurrent_llm: 1, gpu_uuid: gpu.0.clone(), worker_incarnation: inc, ..Default::default() };
            Ok(Some(crate::scheduler::shell::SpawnedWorker::new(hello, engine_stream, writer, Some(42_000 + inc as u32), None, self.root.clone(), None, None)))
        }
    }

    #[cfg(unix)]
    #[test]
    fn each_call_a_worker_takes_at_once_is_answered_by_its_own_job_id() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::storage::open(&dir.path().join("store")).unwrap();
        let mut cfg: GpuConfig = serde_json::from_value(serde_json::json!({ "devices": "0" })).unwrap();
        cfg.inventory = vec![crate::machine::receipt::Gpu { device_index: 0, device_name: "G0".into(), device_uuid: "GPU-two-calls".into(), driver_version: "570.0".into(), memory_bytes: 32 << 30, pci_bus_id: "0000:01:00.0".into(), compute_cap: "8.9".into(), memory_class: "discrete".into() }];
        let (answer, answers) = std::sync::mpsc::channel();
        let spawner = Arc::new(TwoCallsSpawner { inc: Default::default(), root: dir.path().join("w"), answer: Mutex::new(Some(answers)), given: Default::default() });
        let given = spawner.given.clone();
        let pool = Pool::new_with_spawner(&dir.path().join("pool"), cfg, store.clone(), Some(spawner as Arc<dyn crate::scheduler::shell::WorkerSpawner>)).unwrap();
        let engine = Engine::open_with_options(&dir.path().join("exec"), store, false, api::config::EncryptObjects::Ephemeral, false, crate::sealed_vault::no_swap).unwrap();
        let callers = ["scratch:a", "scratch:b"];
        for (caller, key) in callers.iter().zip([[0x11; 32], [0x22; 32]]) { engine.sealed_vault().unwrap().unlock_scope(caller, key, "u").unwrap(); }
        let bin = dir.path().join("stub-runtime");
        fs::write(&bin, b"stub").unwrap();
        fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).unwrap();
        let (gens, generation) = (dir.path().join("gens"), "88888888888888888888888888888888");
        let iface = serde_json::json!({"format": "cozy.package.interface/1", "application": "demo:app", "entrypoints": [{"name": "ask", "models": []}]});
        crate::published::publish_native_generation(&gens, generation, "_/demo", "0.30.0", &iface, "sha256:demo", &crate::native_executor::NativeExecutor::StrassenMultiCall(bin)).unwrap();
        let catalog = crate::catalog::Catalog::new(&gens).unwrap();
        let wait = |what: &str, pred: &dyn Fn() -> bool| {
            let until = Instant::now() + std::time::Duration::from_secs(10);
            while !pred() { assert!(Instant::now() < until, "{what}"); std::thread::sleep(std::time::Duration::from_millis(10)); }
        };
        wait("the worker is up", &|| pool.scheduler().gpu_occupancy().first().is_some_and(|o| !o.out_of_service && o.worker_pid.is_some()));
        let asks = |caller: &str, round: &str| crate::sealed_vault::within_scope(caller.into(), || {
            let held = catalog.resolve(generation).unwrap();
            let invocation = crate::journal::Invocation { package: "_/demo".into(), module: "demo:app".into(), entrypoint: "ask".into(), generation: generation.into(), gpus: 1, input: serde_json::json!({"prompt": format!("{round} of {caller}")}), ..Default::default() };
            let run = engine.accept_runs("u", vec![crate::journal::Accepting { id: round, digest: &format!("sha256:{round}"), invocation, objects: &[], spec: b"{}" }], false).unwrap().remove(0).unwrap().0;
            let mut plan = Plan { id: "p".into(), construction: "llm".into(), executor: String::new(), executor_binary: None, installation: "m".into(), generation: held.record.identity.clone(), entrypoint: "ask".into(), slots: vec![], sources: vec![], unbound: BTreeMap::new(), degree: 1 };
            plan.bind_native_executor(held.record.native_executor.as_ref()).unwrap();
            let run = engine.bind_prepared(&run.id, run.invocation, &plan.id, Default::default(), None).unwrap();
            let spec = JobSpec { concurrency: api::ConcurrencyMode::Multiplexed, ..pool.build_job_spec(&engine, &run, &held, &plan) };
            pool.submit_gpu_run(&engine, &run, held, plan, spec, None).unwrap();
            run.id
        });
        let of = |caller: &str, id: &str| crate::sealed_vault::within_scope(caller.into(), || engine.get(id).unwrap());
        let ends = |caller: &str, id: &str, state: State| wait(&format!("{caller}'s run {id} is {:?}, not {state:?}: {:?}", of(caller, id).state, of(caller, id).failure), &|| of(caller, id).state == state);
        let heard = |caller: &str, id: &str| crate::sealed_vault::within_scope(caller.into(), || engine.texts_after(id, &mut BTreeMap::new()).into_iter().map(|news| news.words).collect::<String>());
        let hear_their_own = |ids: &[String; 2], round: &str| for (caller, id) in callers.iter().zip(ids) {
            wait(&format!("{caller} hears {:?}", heard(caller, id)), &|| heard(caller, id) == format!("{round} of {caller}"));
        };

        let ids = callers.map(|caller| asks(caller, "first"));
        hear_their_own(&ids, "first");
        answer.send(()).unwrap();
        for (caller, id) in callers.iter().zip(&ids) {
            ends(caller, id, State::Completed);
            assert_eq!(of(caller, id).result.unwrap().value["text"], format!("first of {caller}"));
        }

        let ids = callers.map(|caller| asks(caller, "second"));
        hear_their_own(&ids, "second");
        crate::sealed_vault::within_scope(callers[0].into(), || engine.cancel(&ids[0], "u").unwrap());
        ends(callers[0], &ids[0], State::Canceled);
        assert_eq!(of(callers[1], &ids[1]).state, State::Running);
        answer.send(()).unwrap();
        ends(callers[1], &ids[1], State::Completed);
        assert_eq!(of(callers[1], &ids[1]).result.unwrap().value["text"], format!("second of {}", callers[1]));
        let given = given.lock().unwrap();
        assert_eq!(given.iter().collect::<BTreeSet<_>>().len(), 4, "each call has an id of its own: {given:?}");
        pool.stop().unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn cr422_live_worker_settle_and_ltx25_pcie_auto_width() {
        struct ChildKillGuard(std::process::Child);
        impl Drop for ChildKillGuard { fn drop(&mut self) { let _ = self.0.kill(); let _ = self.0.wait(); } }
        const GIB: u64 = 1 << 30;
        let dir = tempfile::tempdir().expect("tempdir");
        let store = crate::storage::open(&dir.path().join("store")).expect("store");
        let engine = Engine::open(&dir.path().join("exec"), store.clone()).expect("engine");
        let child = ChildKillGuard(std::process::Command::new("sh").args(["-c", "sleep 30"]).spawn().expect("spawn sleep"));
        let standalone_child = ChildKillGuard(std::process::Command::new("sh").args(["-c", "sleep 30"]).spawn().expect("spawn standalone"));
        let live_birth = Birth::of(child.0.id()).expect("child birth");
        let standalone_birth = Birth::of(standalone_child.0.id()).expect("standalone birth");
        assert!(live_birth.pid != std::process::id() && !live_birth.ended().unwrap() && !standalone_birth.ended().unwrap());
        let (g0, g1) = (PhysicalGpuId::new("GPU-cr422-0"), PhysicalGpuId::new("GPU-cr422-1"));
        let mut cfg: GpuConfig = serde_json::from_value(serde_json::json!({ "devices": "0,1" })).unwrap();
        cfg.inventory = vec![
            crate::machine::receipt::Gpu { device_index: 0, device_name: "G0".into(), device_uuid: g0.0.clone(), driver_version: "570.0".into(), memory_bytes: 24 * GIB, pci_bus_id: "0000:01:00.0".into(), compute_cap: "8.9".into(), memory_class: "discrete".into() },
            crate::machine::receipt::Gpu { device_index: 1, device_name: "G1".into(), device_uuid: g1.0.clone(), driver_version: "570.0".into(), memory_bytes: 24 * GIB, pci_bus_id: "0000:02:00.0".into(), compute_cap: "8.9".into(), memory_class: "discrete".into() },
        ];
        let sp = Arc::new(MockObsSpawner { root: dir.path().join("w"), births: Arc::new(Mutex::new(BTreeMap::from([(g0.clone(), live_birth.clone())]))), ..Default::default() });
        let pool = Pool::new_with_spawner(&dir.path().join("pool"), cfg, store, Some(Arc::clone(&sp) as Arc<dyn crate::scheduler::shell::WorkerSpawner>)).expect("pool");
        pool.host_budget.set_budget_bytes(128 * GIB);
        let dl = Instant::now() + std::time::Duration::from_secs(4);
        while Instant::now() < dl && !pool.scheduler().is_live_worker_birth(&live_birth) { std::thread::sleep(std::time::Duration::from_millis(10)); }
        assert!(pool.scheduler().is_live_worker_birth(&live_birth) && !pool.scheduler().is_live_worker_birth(&standalone_birth));

        // 1. Live Option B permanent worker settles immediately; standalone live process & dying permanent worker (`alive == false`) still defer!
        let run_settle = |id: &str, birth: &Birth| -> crate::journal::Execution {
            let rec = engine.accept_runs("u", vec![crate::journal::Accepting { id, digest: &format!("sha256:{id}"), invocation: crate::journal::Invocation { package: "_/demo".into(), entrypoint: "generate".into(), gpus: 2, ..Default::default() }, objects: &[], spec: b"{}" }], false).unwrap().into_iter().next().unwrap().unwrap().0;
            engine.bind_prepared(&rec.id, rec.invocation, "", crate::journal::CallMemo::default(), None).unwrap();
            let ((done_tx, done_rx), pool_s, b_reg) = (std::sync::mpsc::channel(), Arc::clone(&pool), birth.clone());
            assert!(engine.dispatch_managed(&rec.id, 2, |_, _| Ok(()), move |eng, rid, _| {
                eng.register_managed(&rid, b_reg, Arc::new(|| Ok(())))?;
                assert!(eng.authorize_managed(&rid, None)?);
                let _ = eng.cancel(&rid, "u")?;
                settle(&pool_s, &eng, &rid, &io::Error::other("follower rank 1 failed: canceled cleanly"))?;
                let _ = done_tx.send(());
                Ok(())
            }).unwrap());
            done_rx.recv_timeout(std::time::Duration::from_secs(4)).expect("settle completed");
            engine.get(&rec.id).unwrap()
        };
        let settled = run_settle("r-live-settle", &live_birth);
        assert!(settled.state.terminal() && settled.state == State::Canceled && settled.pending_completion.is_none() && !live_birth.ended().unwrap());
        let deferred_standalone = run_settle("r-standalone-defer", &standalone_birth);
        assert!(!deferred_standalone.state.terminal() && deferred_standalone.pending_completion.is_some());
        pool.scheduler().mark_worker_dead_for_test(&live_birth);
        assert!(pool.scheduler().gpu_occupancy().iter().any(|o| !o.out_of_service && o.birth.as_ref() == Some(&live_birth)));
        assert!(!pool.scheduler().is_live_worker_birth(&live_birth));
        let deferred_dying = run_settle("r-dying-worker-defer", &live_birth);
        assert!(!deferred_dying.state.terminal() && deferred_dying.pending_completion.is_some());

        // 2. `record.size == None` falls back to `JobSize::of(&input)` (preserving `refs`) so ltx-2.5 10s 720p picks width 2 on PcieFast.
        let bin = dir.path().join("stub-runtime");
        fs::write(&bin, b"stub").unwrap();
        fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).unwrap();
        let (gens, iface) = (dir.path().join("gens"), serde_json::json!({"format": "cozy.package.interface/1", "application": "ltx25:app", "entrypoints": [{"name": "generate", "models": []}]}));
        crate::published::publish_native_generation(&gens, "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "_/ltx-2.5", "0.30.0", &iface, "sha256:ltx25", &crate::native_executor::NativeExecutor::StrassenMultiCall(bin.clone())).unwrap();
        let canonical = fs::canonicalize(&bin).unwrap_or_else(|_| bin.clone());
        pool.strassen_capabilities.lock().unwrap().insert((canonical.clone(), true), CachedStrassenCapabilities { stamp: binary_file_stamp(&canonical), option_b_worker: true, parallel_capabilities: Vec::new(), sidecar_schema_hash: None, sidecar_sha256: None, probe_failed: false });
        let held = crate::catalog::Catalog::new(&gens).unwrap().resolve("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa").unwrap();
        let ltx_rec = engine.accept_runs("u", vec![crate::journal::Accepting { id: "r-ltx25-auto", digest: "sha256:r-ltx25-auto", invocation: crate::journal::Invocation { package: "_/ltx-2.5".into(), entrypoint: "generate".into(), gpus: 0, widths: vec![1, 2], input: serde_json::json!({"duration_s": 10.0, "resolution": "720p"}), ..Default::default() }, objects: &[], spec: b"{}" }], false).unwrap().into_iter().next().unwrap().unwrap().0;
        assert!(ltx_rec.size.is_none());
        let mut ltx_plan = Plan { id: "p-ltx25".into(), construction: "c-ltx25".into(), executor: String::new(), executor_binary: None, installation: "m".into(), generation: held.record.identity.clone(), entrypoint: "generate".into(), slots: vec![], sources: vec![], unbound: BTreeMap::new(), degree: 2 };
        ltx_plan.bind_native_executor(held.record.native_executor.as_ref()).unwrap();
        let ltx_spec = pool.build_job_spec(&engine, &ltx_rec, &held, &ltx_plan);
        assert_eq!(ltx_spec.workload_tokens, 29_506);
        assert!(ltx_spec.allowed_widths == vec![1, 2] && !ltx_spec.explicit_width);
        let mut h3_rec = ltx_rec.clone();
        h3_rec.invocation.package = "_/minimax-h3".into();
        let h3_no_refs = pool.build_job_spec(&engine, &h3_rec, &held, &ltx_plan).workload_tokens;
        h3_rec.size = Some(api::machine::JobSize { refs: Some(2), ..Default::default() });
        assert_eq!(pool.build_job_spec(&engine, &h3_rec, &held, &ltx_plan).workload_tokens, h3_no_refs + 2048);
        let mut core = crate::scheduler::Core::new();
        let _ = core.apply(Tick(0), crate::scheduler::types::Event::BootTopology { gpus: vec![GpuDeviceInfo { gpu: g0.clone(), ordinal: 0, total_vram_bytes: 24 * GIB }, GpuDeviceInfo { gpu: g1.clone(), ordinal: 1, total_vram_bytes: 24 * GIB }], topology: PairwiseTopology::PcieOnly, host_budget_limit_bytes: 128 * GIB, external_lease_required: false });
        for g in [&g0, &g1] { let _ = core.apply(Tick(1), crate::scheduler::types::Event::WorkerRegistered { gpu: g.clone(), worker_incarnation: 1, step_yield: true, nccl_version: 23203 }); }
        let cmds = core.apply(Tick(2), crate::scheduler::types::Event::SubmitJob(ltx_spec));
        assert!(cmds.iter().any(|c| matches!(c, crate::scheduler::types::Command::MintNcclUniqueId { gang_gpus, .. } if gang_gpus.len() == 2)));
        pool.stop().expect("stop pool");
        drop((child, standalone_child));
    }

    #[cfg(unix)]
    #[test]
    fn cr454_deterministic_worker_init_panic_fails_as_worker_init_failed_with_stderr_without_retry() {
        use crate::scheduler::shell::{SpawnedWorker, WorkerSpawner};
        use std::{os::unix::process::ExitStatusExt, sync::atomic::{AtomicU64, AtomicUsize}};

        const PANIC_STDERR: &str = "thread 'main' panicked at crates/gpu-worker/src/plugin_host.rs:125:14:\nbuilt-in qwen_lm EntrypointPackage registration must never collide: describe/dispatch mismatch";
        struct InitPanicSpawner {
            inc: AtomicU64,
            spawns: Arc<AtomicUsize>,
        }
        impl WorkerSpawner for InitPanicSpawner {
            fn next_incarnation(&self, _: &PhysicalGpuId, min: u64) -> io::Result<u64> {
                Ok(self.inc.fetch_add(1, Ordering::AcqRel).saturating_add(1).max(min))
            }
            fn spawn_worker(&self, _: &PhysicalGpuId, _: u32, _: u64, _: bool) -> io::Result<Option<SpawnedWorker>> {
                self.spawns.fetch_add(1, Ordering::AcqRel);
                Err(io::Error::other(device_executor::EndedBeforeStart {
                    status: std::process::ExitStatus::from_raw(101 << 8),
                    stderr_tail: PANIC_STDERR.to_owned(),
                }))
            }
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let store = crate::storage::open(&dir.path().join("store")).expect("store");
        let mut cfg: GpuConfig = serde_json::from_value(serde_json::json!({ "devices": "0" })).unwrap();
        cfg.inventory = vec![crate::machine::receipt::Gpu {
            device_index: 0, device_name: "Mock GPU 0".into(), device_uuid: "GPU-init-0".into(),
            driver_version: "570.0".into(), memory_bytes: 24 << 30, pci_bus_id: "0000:01:00.0".into(), compute_cap: "8.9".into(), memory_class: "discrete".into(),
        }];
        let spawns = Arc::new(AtomicUsize::new(0));
        let spawner = Arc::new(InitPanicSpawner { inc: AtomicU64::new(0), spawns: Arc::clone(&spawns) });
        let pool = Pool::new_with_spawner(&dir.path().join("pool"), cfg, store.clone(), Some(spawner as Arc<dyn WorkerSpawner>)).expect("pool");
        let engine = Engine::open(&dir.path().join("exec"), store.clone()).expect("engine");
        let bin = dir.path().join("stub-runtime");
        fs::write(&bin, b"stub").unwrap();
        fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).unwrap();
        let gens_dir = dir.path().join("gens");
        let iface = serde_json::json!({"format": "cozy.package.interface/1", "application": "demo:app", "entrypoints": [{"name": "ask", "models": []}]});
        crate::published::publish_native_generation(&gens_dir, "44444444444444444444444444444444", "_/demo", "0.30.0", &iface, "sha256:demo", &crate::native_executor::NativeExecutor::StrassenMultiCall(bin)).unwrap();
        let catalog = crate::catalog::Catalog::new(&gens_dir).unwrap();
        let held = catalog.resolve("44444444444444444444444444444444").unwrap();

        let deadline = Instant::now() + std::time::Duration::from_secs(4);
        while Instant::now() < deadline && pool.worker_init_failure(1).is_none() {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(pool.worker_init_failure(1).is_some(), "expected worker_init_failure after EndedBeforeStart");
        assert!(!pool.scheduler().gpu_occupancy()[0].spawn_retryable, "deterministic init panic must not be retryable");

        let rec = engine.accept_runs("u", vec![crate::journal::Accepting {
            id: "run-init-panic", digest: "sha256:run-init-panic",
            invocation: crate::journal::Invocation { package: "_/demo".into(), entrypoint: "ask".into(), gpus: 1, ..Default::default() },
            objects: &[], spec: b"{}",
        }], false).unwrap().into_iter().next().unwrap().unwrap().0;
        let mut plan = Plan { id: "p-init".into(), construction: "c-init".into(), executor: String::new(), executor_binary: None, installation: "m".into(), generation: held.record.identity.clone(), entrypoint: "ask".into(), slots: vec![], sources: vec![], unbound: BTreeMap::new(), degree: 1 };
        plan.bind_native_executor(held.record.native_executor.as_ref()).unwrap();
        let rec = engine.bind_prepared(&rec.id, rec.invocation.clone(), &plan.id, Default::default(), None).unwrap();
        let spec = pool.build_job_spec(&engine, &rec, &held, &plan);
        let submitted = pool.submit_gpu_run(&engine, &rec, catalog.resolve("44444444444444444444444444444444").unwrap(), plan, spec, None).unwrap();
        assert!(submitted.is_none(), "deterministic init failure must fail immediately on submit");

        let failed = engine.get(&rec.id).unwrap();
        assert_eq!(failed.state, State::Failed);
        let fj: serde_json::Value = serde_json::from_str(failed.failure.as_deref().expect("failure")).unwrap();
        assert_eq!(fj["code"].as_str(), Some("worker_init_failed"), "must NOT be misclassified as gpu_lost: {fj}");
        assert!(fj["message"].as_str().is_some_and(|m| m.contains("plugin_host.rs:125")), "expected panic line in failure message: {fj}");
        assert_eq!(spawns.load(Ordering::Acquire), 1, "deterministic init panic must NOT retry spawning");

        let (_, triage_bytes) = engine
            .triage(&failed.id)
            .expect("read triage")
            .expect("lifecycle triage recorded");
        let triage_json: serde_json::Value = serde_json::from_slice(&triage_bytes).unwrap();
        assert!(
            triage_json["executor"]["stderr_tail"].as_str().is_some_and(|s| s.contains("describe/dispatch mismatch")),
            "expected full panic stderr retained in triage: {triage_json}"
        );
        pool.stop().expect("stop pool");
    }

    #[cfg(unix)]
    #[test]
    fn cr454_signal_killed_worker_before_start_stays_retryable_and_recovers() {
        use crate::scheduler::shell::{SpawnedWorker, WorkerSpawner};
        use std::{os::unix::process::ExitStatusExt, sync::atomic::{AtomicU64, AtomicUsize}};

        struct SigkillThenOkSpawner {
            inc: AtomicU64,
            spawns: Arc<AtomicUsize>,
        }
        impl WorkerSpawner for SigkillThenOkSpawner {
            fn next_incarnation(&self, _: &PhysicalGpuId, min: u64) -> io::Result<u64> {
                Ok(self.inc.fetch_add(1, Ordering::AcqRel).saturating_add(1).max(min))
            }
            fn spawn_worker(&self, _: &PhysicalGpuId, _: u32, _: u64, _: bool) -> io::Result<Option<SpawnedWorker>> {
                let n = self.spawns.fetch_add(1, Ordering::AcqRel);
                if n == 0 {
                    // Wait status `9` = killed by SIGKILL (no normal exit code -> `status.code().is_none()`).
                    Err(io::Error::other(device_executor::EndedBeforeStart {
                        status: std::process::ExitStatus::from_raw(9),
                        stderr_tail: String::new(),
                    }))
                } else {
                    Ok(None)
                }
            }
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let store = crate::storage::open(&dir.path().join("store")).expect("store");
        let mut cfg: GpuConfig = serde_json::from_value(serde_json::json!({ "devices": "0" })).unwrap();
        cfg.inventory = vec![crate::machine::receipt::Gpu {
            device_index: 0, device_name: "Mock GPU 0".into(), device_uuid: "GPU-sig-0".into(),
            driver_version: "570.0".into(), memory_bytes: 24 << 30, pci_bus_id: "0000:01:00.0".into(), compute_cap: "8.9".into(), memory_class: "discrete".into(),
        }];
        let spawns = Arc::new(AtomicUsize::new(0));
        let spawner = Arc::new(SigkillThenOkSpawner { inc: AtomicU64::new(0), spawns: Arc::clone(&spawns) });
        let pool = Pool::new_with_spawner(&dir.path().join("pool"), cfg, store, Some(spawner as Arc<dyn WorkerSpawner>)).expect("pool");

        let deadline = Instant::now() + std::time::Duration::from_secs(4);
        while Instant::now() < deadline
            && !pool.scheduler().gpu_occupancy().first().is_some_and(|o| o.out_of_service && o.spawn_retryable)
        {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let occ = &pool.scheduler().gpu_occupancy()[0];
        assert!(occ.out_of_service && occ.spawn_retryable, "signal death (SIGKILL) before Hello must stay retryable: {occ:?}");
        assert!(!occ.spawn_init_error, "signal death must NOT be marked deterministic init error: {occ:?}");
        assert!(pool.worker_init_failure(1).is_none(), "signal death must NOT report worker_init_failed");

        // Trigger recovery after transient SIGKILL -> second spawn succeeds and restores GPU!
        let deadline = Instant::now() + std::time::Duration::from_secs(4);
        while Instant::now() < deadline
            && pool.scheduler().gpu_occupancy().first().is_some_and(|o| o.out_of_service)
        {
            let _ = pool.scheduler().try_respawn_failed_workers();
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let recovered = &pool.scheduler().gpu_occupancy()[0];
        assert!(!recovered.out_of_service, "GPU must recover after signal death respawn: {recovered:?}");
        assert!(spawns.load(Ordering::Acquire) >= 2, "expected retry spawn after SIGKILL");
        pool.stop().expect("stop pool");
    }

    #[test]
    fn pool_arbiter_managed_boots_unleased_with_zero_spawns_and_healthy_occupancy() {
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
        struct CountingSpawner {
            inc: AtomicU64,
            spawns: Arc<AtomicUsize>,
        }
        impl WorkerSpawner for CountingSpawner {
            fn next_incarnation(&self, _gpu: &PhysicalGpuId, min: u64) -> io::Result<u64> {
                Ok(self.inc.fetch_add(1, Ordering::AcqRel).saturating_add(1).max(min))
            }
            fn spawn_worker(
                &self,
                _gpu: &PhysicalGpuId,
                _ordinal: u32,
                _incarnation: u64,
                _multi_gpu: bool,
            ) -> io::Result<Option<crate::scheduler::shell::SpawnedWorker>> {
                self.spawns.fetch_add(1, Ordering::AcqRel);
                Ok(None)
            }
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let store = crate::storage::open(&dir.path().join("store")).expect("store");
        let mut cfg: GpuConfig = serde_json::from_value(serde_json::json!({
            "devices": "0,1,2,3",
            "arbiter_managed": true,
        }))
        .unwrap();
        cfg.inventory = (0..4)
            .map(|i| crate::machine::receipt::Gpu {
                device_index: i,
                device_name: format!("Mock GPU {i}"),
                device_uuid: format!("GPU-arb-{i}"),
                driver_version: "580.65.06".into(),
                memory_bytes: 24 << 30,
                pci_bus_id: format!("0000:0{}:00.0", i + 1),
                compute_cap: "8.9".into(),
                memory_class: String::new(),
            })
            .collect();
        let spawns = Arc::new(AtomicUsize::new(0));
        let spawner = Arc::new(CountingSpawner {
            inc: AtomicU64::new(0),
            spawns: Arc::clone(&spawns),
        });
        let pool = Pool::new_with_spawner(
            &dir.path().join("pool"),
            cfg,
            store,
            Some(spawner as Arc<dyn WorkerSpawner>),
        )
        .expect("arbiter-managed pool must boot immediately without waiting for workers");
        pool.scheduler().caught_up();

        assert_eq!(spawns.load(Ordering::Acquire), 0, "arbiter-managed Pool::new must spawn 0 workers");
        assert_eq!(pool.serving_width(), 4);
        assert!(pool.out_reasons().is_empty());
        assert!(pool.unservable(None, 4).is_none());
        assert!(pool.worker_init_failure(4).is_none());
        let (states, active) = pool.physical_device_occupancy();
        assert_eq!(states.len(), 4);
        assert!(states.iter().all(|(out, busy, root)| !out && !busy && root.is_none()));
        assert!(active.is_empty());
        assert!(
            pool.scheduler()
                .gpu_occupancy()
                .iter()
                .all(|o| !o.out_of_service && o.worker_incarnation == 0)
        );
        pool.stop().expect("stop pool");
    }

    #[cfg(unix)]
    #[test]
    fn models_entry_drop_cleans_tenants_levels_and_resident_accounting_across_lease_cycles() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = crate::storage::open(&dir.path().join("store")).expect("store");
        let mut cfg: GpuConfig = serde_json::from_value(serde_json::json!({
            "devices": "0",
            "arbiter_managed": true,
        }))
        .unwrap();
        cfg.inventory = vec![crate::machine::receipt::Gpu {
            device_index: 0,
            device_name: "Mock GPU 0".into(),
            device_uuid: "GPU-cleanup-0".into(),
            driver_version: "580.65.06".into(),
            memory_bytes: 24 << 30,
            pci_bus_id: "0000:01:00.0".into(),
            compute_cap: "8.9".into(),
            memory_class: String::new(),
        }];
        let pool = Pool::new(&dir.path().join("pool"), cfg, store).expect("pool");

        // Spawn two real child processes representing worker lease cycle 1 (retiring) and cycle 2 (live).
        let mut child1 = std::process::Command::new("sleep").arg("60").spawn().expect("child1");
        let mut child2 = std::process::Command::new("sleep").arg("60").spawn().expect("child2");
        let pid1 = child1.id();
        let pid2 = child2.id();
        let birth1 = Birth::of(pid1).expect("birth1");
        let birth2 = Birth::of(pid2).expect("birth2");
        let exact1 = Exact::open(&birth1).expect("open1").expect("exact1");
        let exact2 = Exact::open(&birth2).expect("open2").expect("exact2");

        pool.models.lock().unwrap().insert(pid1, ExecutorModels::default());
        pool.models.lock().unwrap().insert(pid2, ExecutorModels::default());
        pool.tenants.lock().unwrap().insert(
            pid1,
            Tenant { plan: "node-worker-0".into(), start: 0, width: 1, exact: exact1 },
        );
        pool.tenants.lock().unwrap().insert(
            pid2,
            Tenant { plan: "node-worker-0".into(), start: 0, width: 1, exact: exact2 },
        );
        let app: App = ("gen-1".into(), "app-1".into());
        pool.record_active_gpu_level(0, 1, "model-cycle1", app.clone(), birth1.clone(), vec!["m1".into()]);
        pool.record_active_gpu_level(0, 1, "model-cycle1-nopid", app.clone(), birth1.clone(), vec!["m1b".into()]);
        pool.record_active_gpu_level(0, 1, "model-cycle2", app, birth2.clone(), vec!["m2".into()]);
        pool.note_resident_vram(0, Some(pid1), "model-cycle1", 4 << 30);
        pool.ensure_resident_vram(0, None, "model-cycle1-nopid", 2 << 30);
        pool.note_resident_vram(0, Some(pid2), "model-cycle2", 6 << 30);

        let entry1 = ModelsEntry {
            models: Arc::downgrade(&pool.models),
            tenants: Arc::downgrade(&pool.tenants),
            levels: Arc::downgrade(&pool.levels),
            resident_accounting: Arc::downgrade(&pool.resident_accounting),
            pid: pid1,
            birth: birth1,
            owner: WorkerLeaseOwner::Permanent {
                gpu: PhysicalGpuId::new("GPU-cleanup-0"),
                incarnation: 1,
            },
            leases: Arc::clone(&pool.worker_leases),
        };
        drop(entry1);

        // Retired cycle 1 worker must leave zero entries in models, tenants (pidfd), levels, or resident_accounting!
        assert!(!pool.models.lock().unwrap().contains_key(&pid1));
        assert!(!pool.tenants.lock().unwrap().contains_key(&pid1));
        assert!(!pool.levels.lock().unwrap().contains_key(&ConstructionLaneKey::new("model-cycle1", 0)));
        assert!(!pool.levels.lock().unwrap().contains_key(&ConstructionLaneKey::new("model-cycle1-nopid", 0)));
        assert!(!pool.resident_accounting.lock().unwrap().contains_key(&ConstructionLaneKey::new("model-cycle1", 0)));
        assert!(!pool.resident_accounting.lock().unwrap().contains_key(&ConstructionLaneKey::new("model-cycle1-nopid", 0)));

        // Newer cycle 2 worker on the same ordinal must remain untouched!
        assert!(pool.models.lock().unwrap().contains_key(&pid2));
        assert!(pool.tenants.lock().unwrap().contains_key(&pid2));
        assert!(pool.levels.lock().unwrap().contains_key(&ConstructionLaneKey::new("model-cycle2", 0)));
        assert!(pool.resident_accounting.lock().unwrap().contains_key(&ConstructionLaneKey::new("model-cycle2", 0)));

        let _ = child1.kill();
        let _ = child1.wait();
        let _ = child2.kill();
        let _ = child2.wait();
        pool.stop().expect("stop pool");
    }

    /// A warm set with a linked model (whose shared `machine.base_store` folder hangs) and another
    /// model that is completely local: `Fetch::keep` checks `answers` before `want` so the linked
    /// model fails cleanly without stalling `Pool::keeping`, and the local model (plus other
    /// actors' local warm sets) keeps warm while the folder is still hanging.
    #[cfg(unix)]
    #[test]
    fn a_hanging_shared_folder_does_not_stall_a_local_model_in_the_warm_set() {
        use crate::origin::{priority, Machine, Remote};
        use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Header, Location, ObjectRef, Tensor, Tree};

        struct Nowhere;
        impl tensorfs::fetch::Origin for Nowhere {
            fn locate<'a>(&'a self, _: &'a [ObjectRef]) -> tensorfs::fetch::Boxed<'a, tensorfs::err::Result<Vec<tensorfs::fetch::Location>>> {
                Box::pin(async { Ok(vec![]) })
            }
        }
        let header_of = |chunk: ObjectRef| {
            let component = Component {
                name: "transformer".into(),
                class: ClassRef::new("diffusers", "0", "Model"),
                config: Config::new(),
                assets: BTreeMap::new(),
                config_file: None,
                tensors: vec![Tensor {
                    key: "weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![4, 8],
                    body: Body::Data(Location { chunk: 0, offset: 0, length: 64 }),
                }],
            };
            Header::new(vec![chunk], None, vec![component], BTreeMap::new()).unwrap().to_cbor().unwrap()
        };

        let gpu = OneGpu::new();
        let pool = gpu.service.pool().unwrap();
        let store = pool.store.clone();
        let engine = gpu.service.engine.clone();
        let held = gpu.service.catalog.resolve(OneGpu::GENERATION).unwrap();

        let base = gpu.dir.path().join("base");
        let theirs = crate::storage::Store::shared(&base).unwrap();
        let shared_bytes = vec![0x42u8; tensorfs::fetch::LINKED as usize + 1];
        let shared_weights = theirs.put_bytes(&shared_bytes).unwrap();
        let shared_header = theirs.put_bytes(&header_of(shared_weights.clone())).unwrap();
        let shared_tree = theirs
            .put_tree(&Tree::of("bf16", shared_header.clone(), &BTreeMap::new()).unwrap())
            .unwrap();
        let shared_pulled = crate::held_models::Pulled {
            model: "org/shared".into(),
            release: "1".into(),
            lane: "bf16".into(),
            tree: shared_tree,
        };
        shared_pulled.record(&theirs, "https://hub.example", true).unwrap();
        drop(theirs);

        let mut layout = crate::machine::grant::Layout::new(gpu.dir.path(), Some(store.root().to_path_buf()));
        layout.base_store = Some(base.clone());
        let machine = Machine::of_layout(store.clone(), &layout, false).unwrap();
        let since = Instant::now();
        while !shared_pulled.taken(&store) {
            assert!(since.elapsed().as_secs() < 30, "shared model was not named in store");
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let remote = Remote { origin: Arc::new(Nowhere), trust: None };
        machine
            .weights(&remote, std::slice::from_ref(&shared_weights), priority::EMERGENCY, &Default::default())
            .unwrap();
        assert!(store.is_link(&shared_weights.sha256));
        assert_eq!(
            crate::storage::chunks(&crate::storage::checkpoint(&store, &shared_header.id()).unwrap(), &[]),
            vec![shared_weights.clone()],
            "shared checkpoint must resolve its linked weight chunk"
        );

        pool.set_machine(machine.clone());

        // A completely local model (own file in `store`, never linked to `base`).
        let local_weights = store.put_bytes(&[0x11u8; 64]).unwrap();
        let local_header = store.put_bytes(&header_of(local_weights.clone())).unwrap();
        let local_tree = store
            .put_tree(&Tree::of("bf16", local_header.clone(), &BTreeMap::new()).unwrap())
            .unwrap();
        crate::held_models::Pulled {
            model: "org/local".into(),
            release: "1".into(),
            lane: "bf16".into(),
            tree: local_tree,
        }
        .record(&store, "https://hub.example", true)
        .unwrap();
        assert!(store.owns(&local_weights) && !store.is_link(&local_weights.sha256));

        let plan_for = |construction: &str, header: &ObjectRef| Plan {
            id: format!("plan-{construction}"),
            construction: construction.into(),
            executor: environment(OneGpu::GENERATION, "demo:app", 1).unwrap(),
            executor_binary: None,
            installation: "demo".into(),
            generation: OneGpu::GENERATION.into(),
            entrypoint: "generate".into(),
            slots: vec![PlanSlot {
                binding: Binding {
                    application: "demo:app".into(),
                    snapshot: header.id(),
                    ..Binding::default()
                },
                lane: "bf16".into(),
                precision: "bf16".into(),
                selected_encoded_bytes: 1024,
                on_demand: false,
                adapted: None,
                view: None,
            }],
            sources: vec![],
            unbound: BTreeMap::new(),
            degree: 1,
        };
        let linked_plan = plan_for("warm-linked", &shared_header);
        let local_plan = plan_for("warm-local", &local_header);
        let other_local_plan = plan_for("warm-other-local", &local_header);
        let hub = Some(crate::hub::Source {
            origin: "https://hub.example".into(),
            ca_der: None,
            capability: None,
            local: crate::hub::Local::Asked,
            known_as: String::new(),
        });

        let linked_member = Member::new(
            held.clone(),
            Some(linked_plan.clone()),
            Level::Gpu,
            Some(crate::access::Fetch::new(machine.clone(), hub.clone(), u64::MAX)),
            None,
        );
        let local_member = Member::new(
            held.clone(),
            Some(local_plan.clone()),
            Level::Gpu,
            Some(crate::access::Fetch::new(machine.clone(), hub.clone(), u64::MAX)),
            None,
        );
        let both_fetch = crate::access::Fetch::new(machine.clone(), hub.clone(), u64::MAX);
        let offline_plan = plan_for("warm-offline", &local_header);
        let no_hub = hub.clone().map(|hub| crate::hub::Source { origin: "not a hub".into(), ..hub });
        let offline_fetch = crate::access::Fetch::new(machine.clone(), no_hub, u64::MAX);
        let offline_member = Member::new(held.clone(), Some(offline_plan.clone()), Level::Gpu, Some(offline_fetch.clone()), None);
        let unfetched_member = Member::new(held.clone(), Some(linked_plan.clone()), Level::Gpu, None, None);
        let other_local_member = Member::new(
            held,
            Some(other_local_plan.clone()),
            Level::Gpu,
            Some(crate::access::Fetch::new(machine.clone(), hub, u64::MAX)),
            None,
        );
        pool.set_members("u", vec![linked_member, local_member]);
        pool.set_members("v", vec![other_local_member]);

        // Hang the shared folder: whoever opens `base/format` blocks until a writer writes it.
        let format = base.join("format");
        let kept_format = fs::read(&format).unwrap();
        fs::remove_file(&format).unwrap();
        assert!(std::process::Command::new("mkfifo").arg(&format).status().unwrap().success());

        std::thread::scope(|scope| {
            let keep_u = scope.spawn(|| pool.keep(&engine, "u"));
            // `answers` gives up on the hanging folder; only AFTER `pool.keep` has returned and
            // warmed the local model do we unblock the FIFO!
            while !keep_u.is_finished() {
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            keep_u.join().unwrap();

            // A load answers before the scheduler's thread has put the model on its list.
            let listed = |plan: &Plan| {
                let since = Instant::now();
                while pool.level(&plan.construction) != Some(Level::Gpu) && since.elapsed().as_secs() < 30 {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
            };
            listed(&local_plan);
            let members_u = pool.members("u");
            assert_eq!(members_u.len(), 2);
            assert!(
                members_u[0].0 < Level::Gpu && !members_u[0].1.is_empty(),
                "linked model must be held back while base_store hangs: {members_u:?}"
            );
            assert_eq!(
                pool.level(&linked_plan.construction),
                None,
                "linked model must not be loaded while base_store hangs"
            );
            assert_eq!(
                (members_u[1].0, members_u[1].1, pool.level(&local_plan.construction)),
                (Level::Gpu, "", Some(Level::Gpu)),
                "completely local model in the same warm set must keep warm: {members_u:?}"
            );

            // A load that nobody waits for asks first too, with nothing to download: it would hold the GPU as long as the folder hangs.
            assert!(!pool.can_be_read(&linked_plan) && pool.can_be_read(&local_plan));
            assert_eq!((pool.to_stage(&linked_plan.read()).len(), pool.to_stage(&local_plan.read()).len()), (0, 1));
            // Refused as a whole, and again: what comes first isn't wanted without what comes after it.
            let both = [local_plan.read(), linked_plan.read()].concat();
            assert!(both_fetch.keep(&both).is_err() && both_fetch.keep(&both).is_err());
            pool.set_members("w", vec![unfetched_member]);
            pool.keep(&engine, "w");
            assert_eq!((pool.members("w")[0].1, pool.level(&linked_plan.construction)), (AWAY, None));

            // Wait for the previous prewarm grant's async scheduler release before warming actor "v".
            let wait_idle = || {
                let deadline = Instant::now() + std::time::Duration::from_secs(5);
                while pool.scheduler().gpu_occupancy().iter().all(|o| o.busy) && Instant::now() < deadline {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
            };
            wait_idle();

            // Another actor's warm request for a local model does NOT stall while the folder is still hanging.
            let t0 = Instant::now();
            pool.keep(&engine, "v");
            assert!(
                t0.elapsed() < std::time::Duration::from_secs(2),
                "other local warm set stalled on hanging base_store ({:?})",
                t0.elapsed()
            );
            listed(&other_local_plan);
            assert_eq!(pool.members("v"), vec![(Level::Gpu, "")]);
            assert_eq!(pool.level(&other_local_plan.construction), Some(Level::Gpu));

            // Re-running actor "u"'s keep while the folder is still known to be hanging returns immediately too.
            let t1 = Instant::now();
            pool.keep(&engine, "u");
            assert!(
                t1.elapsed() < std::time::Duration::from_secs(2),
                "subsequent keep stalled on already-hanging base_store ({:?})",
                t1.elapsed()
            );

            // Unblock the abandoned blocking read on `base/format`.
            assert!(!machine.shared().unwrap().answering(), "expected abandoned look on hanging base/format");
            fs::write(&format, &kept_format).unwrap();
        });

        // Once the shared folder answers again, the linked model warms cleanly too.
        fs::remove_file(&format).unwrap();
        fs::write(&format, &kept_format).unwrap();
        let deadline = Instant::now() + std::time::Duration::from_secs(5);
        while (!machine.shared().unwrap().answering() || pool.scheduler().gpu_occupancy().iter().all(|o| o.busy))
            && Instant::now() < deadline
        {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        pool.keep(&engine, "u");
        assert_eq!(pool.members("u"), vec![(Level::Gpu, ""), (Level::Gpu, "")]);
        assert_eq!(pool.level(&linked_plan.construction), Some(Level::Gpu));

        // A model that's all here keeps warm, though its Hub can't even be asked.
        let free = Instant::now() + std::time::Duration::from_secs(5);
        while pool.scheduler().gpu_occupancy().iter().all(|o| o.busy) && Instant::now() < free {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(offline_fetch.keep(&offline_plan.read()).is_err());
        pool.set_members("x", vec![offline_member]);
        pool.keep(&engine, "x");
        assert_eq!((pool.members("x"), pool.level(&offline_plan.construction)), (vec![(Level::Gpu, "")], Some(Level::Gpu)));
    }

    #[test]
    fn foreign_at_start_quarantines_without_arbiter_and_stays_in_service_with_arbiter() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        let dir = tempfile::tempdir().expect("tempdir");
        let store = crate::storage::open(&dir.path().join("store")).expect("store");
        let gpu_row = crate::machine::receipt::Gpu {
            device_index: 0,
            device_name: "NVIDIA RTX PRO 6000 Blackwell Server Edition".into(),
            device_uuid: "GPU-arb-0".into(),
            driver_version: "615.71.10".into(),
            memory_bytes: 96 * GIB,
            pci_bus_id: "0000:01:00.0".into(),
            compute_cap: "12.0".into(),
            memory_class: "discrete".into(),
        };
        // Simulate a sibling process holding 1.1 GiB (> IDLE_USE) at boot.
        let sibling_reading = || {
            let used = 1126 * MIB;
            Some(platform::gpu::Reading {
                total: 96 * GIB,
                free: 96 * GIB - used,
                used,
                display: false,
                processes: Some(BTreeMap::new()),
            })
        };

        // 1. Dedicated machine without arbiter: quarantines GPU 0.
        let mut standalone_cfg: GpuConfig = serde_json::from_value(serde_json::json!({
            "devices": "0",
            "host": { "mode": "dedicated" },
            "arbiter_managed": false,
        }))
        .unwrap();
        standalone_cfg.inventory = vec![gpu_row.clone()];
        let standalone = Pool::new(&dir.path().join("standalone"), standalone_cfg, store.clone()).expect("standalone pool");
        standalone.record_foreign_at_start(|_| sibling_reading());
        assert_eq!(standalone.serving_width(), 0, "non-arbiter dedicated GPU must quarantine on foreign VRAM");
        let reasons = standalone.out_of_service();
        assert!(
            reasons.get(&0).is_some_and(|(why, _)| why.contains("was in use when this machine started")),
            "expected foreign-VRAM quarantine reason, got: {reasons:?}"
        );
        standalone.stop().expect("stop standalone");

        // 2. Arbiter-managed instance: `foreign_at_start` returns early without probing NVML or
        //    spawning a watcher thread, keeping the GPU in service.
        let mut arbiter_cfg: GpuConfig = serde_json::from_value(serde_json::json!({
            "devices": "0",
            "host": { "mode": "dedicated" },
            "arbiter_managed": true,
        }))
        .unwrap();
        arbiter_cfg.inventory = vec![gpu_row];
        let arbiter_pool = Pool::new(&dir.path().join("arbiter"), arbiter_cfg, store).expect("arbiter pool");
        arbiter_pool.foreign_at_start();
        assert!(arbiter_pool.foreign_watch.lock().unwrap().is_none(), "arbiter-managed pool must not spawn gpu-foreign watcher");
        assert_eq!(arbiter_pool.serving_width(), 1, "arbiter-managed GPU must stay in service");
        assert!(arbiter_pool.out_of_service().is_empty(), "arbiter-managed GPU must have zero foreign faults");
        arbiter_pool.stop().expect("stop arbiter pool");
    }

    #[test]
    fn foreign_watcher_returns_gpu_once_used_vram_drops_to_idle() {
        const GIB: u64 = 1 << 30;
        let dir = tempfile::tempdir().expect("tempdir");
        let store = crate::storage::open(&dir.path().join("store")).expect("store");
        let gpu_row = crate::machine::receipt::Gpu {
            device_index: 0,
            device_name: "NVIDIA RTX PRO 6000 Blackwell Server Edition".into(),
            device_uuid: "GPU-sweep-0".into(),
            driver_version: "615.71.10".into(),
            memory_bytes: 96 * GIB,
            pci_bus_id: "0000:01:00.0".into(),
            compute_cap: "12.0".into(),
            memory_class: "discrete".into(),
        };

        // Non-arbiter dedicated pool keeps GPU 0 quarantined while used > IDLE_USE, and returns to
        // service once used <= IDLE_USE.
        let mut standalone_cfg: GpuConfig = serde_json::from_value(serde_json::json!({
            "devices": "0",
            "host": { "mode": "dedicated" },
            "arbiter_managed": false,
        }))
        .unwrap();
        standalone_cfg.inventory = vec![gpu_row];
        let standalone_pool =
            Pool::new(&dir.path().join("standalone-sweep"), standalone_cfg, store).expect("standalone pool");
        standalone_pool.foreign.lock().unwrap().insert(
            0,
            Foreign {
                at: std::time::Instant::now(),
                bytes: 24 * GIB,
                pids: vec![42_002],
                ended: vec![42_002],
            },
        );
        standalone_pool.refresh_out();
        let mut standalone_told = std::collections::BTreeSet::new();
        let (back, _, left) =
            standalone_pool.reconcile_foreign_gpus(&[(0, Some(20 * GIB))], &mut standalone_told);
        assert!(back.is_empty());
        assert_eq!(left, 1);
        assert_eq!(standalone_pool.serving_width(), 0);

        let (back, _, left) =
            standalone_pool.reconcile_foreign_gpus(&[(0, Some(IDLE_USE))], &mut standalone_told);
        assert_eq!(back, vec![0]);
        assert_eq!(left, 0);
        assert_eq!(standalone_pool.serving_width(), 1);
        standalone_pool.stop().expect("stop standalone pool");
    }

    #[test]
    fn free_vram_uses_welcome_vram_share_and_ignores_transient_lease_cap() {
        const GIB: u64 = 1 << 30;
        const CUDA: u64 = 512 << 20;
        let dir = tempfile::tempdir().expect("tempdir");
        let store = crate::storage::open(&dir.path().join("store")).expect("store");
        let gpu_row = crate::machine::receipt::Gpu {
            device_index: 0,
            device_name: "NVIDIA RTX PRO 6000 Blackwell Server Edition".into(),
            device_uuid: "GPU-cap-0".into(),
            driver_version: "615.71.10".into(),
            memory_bytes: 96 * GIB,
            pci_bus_id: "0000:01:00.0".into(),
            compute_cap: "12.0".into(),
            memory_class: "discrete".into(),
        };

        // 1. Non-arbiter machine: returns raw `fresh_free - CUDA`.
        let mut standalone_cfg: GpuConfig = serde_json::from_value(serde_json::json!({
            "devices": "0",
            "arbiter_managed": false,
        }))
        .unwrap();
        standalone_cfg.inventory = vec![gpu_row.clone()];
        let standalone = Pool::new(&dir.path().join("standalone"), standalone_cfg, store.clone()).expect("standalone");
        assert_eq!(standalone.free_vram_with(1, |_| Some(95 * GIB)), Some(95 * GIB - CUDA));
        standalone.stop().expect("stop standalone");

        // 2. Arbiter-managed machine:
        //    - Arbiter omitting `Welcome.vram_share_bytes`: falls back to `device_total - CUDA`.
        //    - Explicit per-GPU shares (96 GiB, 48 GiB, 24 GiB): uses exact stable
        //      `vram_share_bytes - CUDA`, immune to raw NVML dips and unaffected by a prior job's
        //      smaller transient `active_external_lease().vram_cap_bytes`.
        let mut arbiter_cfg: GpuConfig = serde_json::from_value(serde_json::json!({
            "devices": "0",
            "arbiter_managed": true,
        }))
        .unwrap();
        arbiter_cfg.inventory = vec![gpu_row.clone()];
        let arbiter = Pool::new(&dir.path().join("arbiter"), arbiter_cfg, store.clone()).expect("arbiter");

        assert_eq!(
            arbiter.free_vram_with(1, |_| Some(4 * GIB)),
            Some(96 * GIB - CUDA),
            "arbiter omitting Welcome.vram_share_bytes must fall back to device_total - CUDA"
        );

        // Full-card share
        arbiter.scheduler().set_arbiter_vram_share_for_test(Some(96 * GIB));
        assert_eq!(arbiter.free_vram_with(1, |_| Some(95 * GIB)), Some(96 * GIB - CUDA));

        // Half-card share
        arbiter.scheduler().set_arbiter_vram_share_for_test(Some(48 * GIB));
        assert_eq!(arbiter.free_vram_with(1, |_| Some(95 * GIB)), Some(48 * GIB - CUDA));

        // Quarter-card share: immune to both raw 95 GiB and transient 4 GiB sibling dips.
        arbiter.scheduler().set_arbiter_vram_share_for_test(Some(24 * GIB));
        assert_eq!(arbiter.free_vram_with(1, |_| Some(95 * GIB)), Some(24 * GIB - CUDA));
        assert_eq!(arbiter.free_vram_with(1, |_| Some(4 * GIB)), Some(24 * GIB - CUDA));

        // Active small lease (6 GiB from a prior job) must not downgrade quantization budget.
        arbiter.scheduler().set_external_lease_for_test(Some(
            crate::scheduler::types::ExternalGpuLease {
                lease_id: "lease-prior-job".into(),
                gpu_indices: vec![0],
                vram_cap_bytes: 6 * GIB,
                time_slice_ms: 10_000,
                ..Default::default()
            },
        ));
        assert_eq!(
            arbiter.free_vram_with(1, |_| Some(95 * GIB)),
            Some(24 * GIB - CUDA),
            "transient per-job lease vram_cap_bytes must never leak into quantization free_vram"
        );

        // Even after a worker reports telemetry, CUDA overhead stays subtracted consistently so
        // quantization never jumps +512 MiB mid-session.
        arbiter.scheduler().update_nvml_free(PhysicalGpuId::new("GPU-cap-0"), 1, 90 * GIB);
        arbiter.scheduler().caught_up();
        assert_eq!(arbiter.free_vram_with(1, |_| Some(90 * GIB)), Some(24 * GIB - CUDA));
        arbiter.stop().expect("stop arbiter");

        // 3. Configured `gpu_memory_limit` still tightens below both Welcome share and device_total.
        let mut capped_cfg: GpuConfig = serde_json::from_value(serde_json::json!({
            "devices": "0",
            "arbiter_managed": true,
            "gpu_memory_limit": 8 * GIB,
        }))
        .unwrap();
        capped_cfg.inventory = vec![gpu_row];
        let capped = Pool::new(&dir.path().join("capped"), capped_cfg, store).expect("capped");
        assert_eq!(capped.free_vram_with(1, |_| Some(95 * GIB)), Some(8 * GIB - CUDA));
        capped.scheduler().set_arbiter_vram_share_for_test(Some(24 * GIB));
        assert_eq!(capped.free_vram_with(1, |_| Some(95 * GIB)), Some(8 * GIB - CUDA));
        capped.stop().expect("stop capped");
    }

    #[test]
    fn parent_parked_standalone_child_admitted_within_remaining_lease_headroom() {
        const GIB: u64 = 1 << 30;
        let dir = tempfile::tempdir().expect("tempdir");
        let store = crate::storage::open(&dir.path().join("store")).expect("store");
        let gpu_id = PhysicalGpuId::new("GPU-parent-0");
        let mut cfg: GpuConfig = serde_json::from_value(serde_json::json!({
            "devices": "0",
            "arbiter_managed": true,
        }))
        .unwrap();
        cfg.inventory = vec![crate::machine::receipt::Gpu {
            device_index: 0,
            device_name: "NVIDIA RTX PRO 6000 Blackwell Server Edition".into(),
            device_uuid: gpu_id.as_str().into(),
            driver_version: "615.71.10".into(),
            memory_bytes: 96 * GIB,
            pci_bus_id: "0000:01:00.0".into(),
            compute_cap: "12.0".into(),
            memory_class: "discrete".into(),
        }];
        let pool = Pool::new(&dir.path().join("pool"), cfg, store).expect("pool");

        // Grant a 16 GiB external arbiter lease `C`.
        pool.scheduler().set_external_lease_for_test(Some(
            crate::scheduler::types::ExternalGpuLease {
                lease_id: "lease-16g".into(),
                gpu_indices: vec![0],
                vram_cap_bytes: 16 * GIB,
                time_slice_ms: 10_000,
                ..Default::default()
            },
        ));

        // Parked permanent parent holds `U = 6 GiB` live VRAM on GPU 0 (raw physical free = 90 GiB).
        let mut overlays = BTreeMap::new();
        overlays.insert(
            gpu_id.clone(),
            GpuStatusOverlay {
                telemetry_reported: true,
                nvml_free_bytes: 90 * GIB,
                varena_pinned_bytes: 6 * GIB,
                varena_reclaimable_bytes: 0,
                ..Default::default()
            },
        );

        // Without an active/parked permanent parent, child receives the full lease cap `C`.
        assert_eq!(
            pool.standalone_parent_parked_vram_check(&gpu_id, 0, 4 * GIB, Some(16 * GIB), &overlays),
            (Some(0), Some(16 * GIB))
        );

        // With permanent parent parked holding U = 6 GiB under lease C = 16 GiB:
        // - Child needing 4 GiB <= C - U (10 GiB) is admitted and capped to remaining 10 GiB.
        // - Child needing 12 GiB > C - U (10 GiB) is refused with 2 GiB shortfall.
        let _parent_guard = pool.mark_permanent_gpus_active(std::slice::from_ref(&gpu_id));
        let (admit_shortfall, child_cap) =
            pool.standalone_parent_parked_vram_check(&gpu_id, 0, 4 * GIB, Some(16 * GIB), &overlays);
        assert_eq!(admit_shortfall, Some(0), "child needing 4 GiB must fit in 10 GiB remaining headroom");
        assert_eq!(child_cap, Some(10 * GIB), "child must be capped to C - U = 10 GiB so parent + child <= C");

        let (refuse_shortfall, _) =
            pool.standalone_parent_parked_vram_check(&gpu_id, 0, 12 * GIB, Some(16 * GIB), &overlays);
        assert_eq!(refuse_shortfall, Some(2 * GIB), "child needing 12 GiB must fail with 2 GiB shortfall");

        // Even if the arbiter disconnects after GangGrant cleared `active_external_lease`, the
        // grant's explicit `external_vram_cap` still enforces remaining lease headroom rather than
        // falling back to raw 90 GiB physical free VRAM.
        pool.scheduler().set_external_lease_for_test(None);
        assert!(pool.scheduler().active_external_lease().is_none());
        let (disc_shortfall, disc_cap) =
            pool.standalone_parent_parked_vram_check(&gpu_id, 0, 12 * GIB, Some(16 * GIB), &overlays);
        assert_eq!(disc_shortfall, Some(2 * GIB), "disconnect after GangGrant must still enforce lease cap");
        assert_eq!(disc_cap, Some(10 * GIB));

        // When `external_vram_cap` is None (non-arbiter), child_cap stays None.
        let (non_arb_shortfall, non_arb_cap) =
            pool.standalone_parent_parked_vram_check(&gpu_id, 0, 4 * GIB, None, &overlays);
        assert_eq!(non_arb_shortfall, Some(0));
        assert_eq!(non_arb_cap, None);

        drop(_parent_guard);
        pool.stop().expect("stop pool");

        // When configured `gpu_memory_limit` (12 GiB) is tighter than the external lease cap
        // (16 GiB), both admission shortfall and `child_cap` honor the tighter 12 GiB ceiling
        // (12 - 6 = 6 GiB remaining).
        let mut tighter_cfg: GpuConfig = serde_json::from_value(serde_json::json!({
            "devices": "0",
            "arbiter_managed": true,
            "gpu_memory_limit": 12 * GIB,
        }))
        .unwrap();
        tighter_cfg.inventory = vec![crate::machine::receipt::Gpu {
            device_index: 0,
            device_name: "NVIDIA RTX PRO 6000 Blackwell Server Edition".into(),
            device_uuid: gpu_id.as_str().into(),
            driver_version: "615.71.10".into(),
            memory_bytes: 96 * GIB,
            pci_bus_id: "0000:01:00.0".into(),
            compute_cap: "12.0".into(),
            memory_class: "discrete".into(),
        }];
        let tighter_store = crate::storage::open(&dir.path().join("store-tighter")).expect("store");
        let tighter_pool =
            Pool::new(&dir.path().join("pool-tighter"), tighter_cfg, tighter_store).expect("tighter pool");
        let _tighter_guard = tighter_pool.mark_permanent_gpus_active(std::slice::from_ref(&gpu_id));
        let (tight_admit_shortfall, tight_child_cap) = tighter_pool
            .standalone_parent_parked_vram_check(&gpu_id, 0, 4 * GIB, Some(16 * GIB), &overlays);
        assert_eq!(tight_admit_shortfall, Some(0));
        assert_eq!(
            tight_child_cap,
            Some(6 * GIB),
            "child cap must honor tighter gpu_memory_limit (12 - 6 = 6 GiB)"
        );
        let (tight_refuse_shortfall, _) = tighter_pool
            .standalone_parent_parked_vram_check(&gpu_id, 0, 8 * GIB, Some(16 * GIB), &overlays);
        assert_eq!(
            tight_refuse_shortfall,
            Some(2 * GIB),
            "child needing 8 GiB must fail against 6 GiB remaining under tighter gpu_memory_limit"
        );
        drop(_tighter_guard);
        tighter_pool.stop().expect("stop tighter pool");
    }

    #[test]
    fn build_job_spec_captures_bound_on_demand_pipeline_slots() {
        const GIB: u64 = 1 << 30;
        let dir = tempfile::tempdir().expect("tempdir");
        let store = crate::storage::open(&dir.path().join("store")).expect("store");
        let mut cfg: GpuConfig = serde_json::from_value(serde_json::json!({ "devices": "0" })).unwrap();
        cfg.inventory = vec![crate::machine::receipt::Gpu {
            device_index: 0,
            device_name: "NVIDIA RTX PRO 6000 Blackwell Server Edition".into(),
            device_uuid: "GPU-pipe-0".into(),
            driver_version: "615.71.10".into(),
            memory_bytes: 96 * GIB,
            pci_bus_id: "0000:01:00.0".into(),
            compute_cap: "12.0".into(),
            memory_class: "discrete".into(),
        }];
        let pool = Pool::new(&dir.path().join("pool"), cfg, store.clone()).expect("pool");
        pool.host_budget.set_budget_bytes(128 * GIB);
        let engine = Engine::open(&dir.path().join("exec"), store).expect("engine");

        let bin = dir.path().join("dummy-bin");
        fs::write(&bin, b"stub").unwrap();
        #[cfg(unix)]
        fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).unwrap();
        let gens_dir = dir.path().join("gens");
        let h3 = api::builtins::find_by_application("h3:app").expect("h3 builtin");
        crate::published::publish_native_generation(
            &gens_dir,
            "77777777777777777777777777777777",
            "_/minimax-h3",
            "0.30.0",
            &h3.interface_value(),
            "sha256:h3",
            &crate::native_executor::NativeExecutor::StrassenMultiCall(bin),
        )
        .unwrap();
        let catalog = crate::catalog::Catalog::new(&gens_dir).unwrap();
        let held = catalog.resolve("77777777777777777777777777777777").unwrap();
        let rec = engine
            .accept_runs(
                "u",
                vec![crate::journal::Accepting {
                    id: "r-pipe",
                    digest: "sha256:r-pipe",
                    invocation: crate::journal::Invocation {
                        package: "_/minimax-h3".into(),
                        entrypoint: "generate".into(),
                        gpus: 1,
                        priority: api::machine::Priority::Normal,
                        ..Default::default()
                    },
                    objects: &[],
                    spec: b"{}",
                }],
                false,
            )
            .unwrap()
            .into_iter()
            .next()
            .unwrap()
            .unwrap()
            .0;

        let mut plan = Plan {
            id: "p-pipe".into(),
            construction: "c-pipe".into(),
            executor: String::new(),
            executor_binary: None,
            installation: "m".into(),
            generation: held.record.identity.clone(),
            entrypoint: "generate".into(),
            slots: vec![
                PlanSlot {
                    binding: Binding { application: held.record.application.clone(), ..Binding::default() },
                    lane: "nvfp4".into(),
                    precision: "nvfp4".into(),
                    selected_encoded_bytes: 8 * GIB,
                    on_demand: false,
                    adapted: None,
                    view: None,
                },
                PlanSlot {
                    binding: Binding { application: held.record.application.clone(), ..Binding::default() },
                    lane: "int8".into(),
                    precision: "int8".into(),
                    selected_encoded_bytes: 8 * GIB,
                    on_demand: true,
                    adapted: None,
                    view: None,
                },
            ],
            sources: vec![],
            unbound: BTreeMap::new(),
            degree: 1,
        };
        plan.bind_native_executor(held.record.native_executor.as_ref()).unwrap();

        let spec = pool.build_job_spec(&engine, &rec, &held, &plan);
        // Non-arbiter per_rank / concurrent stay at eager 8 GiB + 1 GiB activation = 9 GiB.
        assert_eq!((spec.per_rank_vram_bytes, spec.concurrent_vram_bytes), (4 * GIB, 9 * GIB));
        // Bound slots (eager 8 GiB + bound on_demand 8 GiB = 16 GiB + 2 GiB activation = 18 GiB).
        assert_eq!(spec.bound_slots_vram_bytes, 18 * GIB);
        pool.stop().expect("stop pool");
    }

    #[cfg(unix)]
    #[test]
    fn heterogeneous_4gpu_grant_evict_shortfall_uses_per_gpu_caps() {
        use crate::scheduler::shell::{SpawnedWorker, WorkerSpawner};
        use std::sync::atomic::AtomicU64;

        const GIB: u64 = 1 << 30;
        struct HetEvictSpawner {
            inc: AtomicU64,
            released: Arc<Mutex<Vec<(PhysicalGpuId, Vec<String>)>>>,
            root: PathBuf,
        }
        impl WorkerSpawner for HetEvictSpawner {
            fn next_incarnation(&self, _: &PhysicalGpuId, min: u64) -> io::Result<u64> {
                Ok(self.inc.fetch_add(1, Ordering::AcqRel).saturating_add(1).max(min))
            }
            fn spawn_worker(
                &self,
                gpu: &PhysicalGpuId,
                ordinal: u32,
                inc: u64,
                _: bool,
            ) -> io::Result<Option<SpawnedWorker>> {
                let worker_pid = 42_000u32 + ordinal * 10 + inc as u32;
                let (engine_stream, mut peer_read) = platform::ipc::pair()?;
                let writer = Arc::new(Mutex::new(engine_stream.try_clone()?));
                let mut peer_write = peer_read.try_clone()?;
                let worker_root = self.root.join(format!("w-{ordinal}-{inc}"));
                fs::create_dir_all(&worker_root)?;
                let released = Arc::clone(&self.released);
                let gpu_clone = gpu.clone();
                std::thread::spawn(move || {
                    let mut reader = crate::seam::FrameReader::default();
                    let mut send = |f: &executor_api::Frame| {
                        serde_json::to_vec(f)
                            .ok()
                            .is_some_and(|b| crate::seam::write_body(&mut peer_write, &b).is_ok())
                    };
                    // Report 78 GiB free + 18 GiB reclaimable warm residency on boot.
                    let _ = send(&executor_api::Frame {
                        event: Some(executor_api::Event::ResidencyReport),
                        gpu_residency: vec![executor_api::GpuResidency {
                            gpu: gpu_clone.clone(),
                            worker_incarnation: inc,
                            nvml_free_bytes: 78 * GIB,
                            varena_reclaimable_bytes: 18 * GIB,
                            ..Default::default()
                        }],
                        ..Default::default()
                    });
                    while let Ok(Some(raw)) = reader.read_body(&mut peer_read) {
                        let Ok(cmd) = executor_api::Command::decode(&raw) else { continue };
                        match cmd {
                            executor_api::Command::Hello => {
                                let _ = send(&executor_api::Frame {
                                    reply: "hello".into(),
                                    ok: true,
                                    quiescent: true,
                                    hello: executor_api::Hello {
                                        option_b_worker: 1,
                                        gpu_uuid: gpu_clone.0.clone(),
                                        worker_incarnation: inc,
                                        ..Default::default()
                                    },
                                    ..Default::default()
                                });
                            }
                            executor_api::Command::MintNcclUniqueId(m) => {
                                let _ = send(&executor_api::Frame {
                                    event: Some(executor_api::Event::NcclUniqueIdMinted),
                                    reply: "mint_nccl_unique_id".into(),
                                    ok: true,
                                    quiescent: true,
                                    comm_id: m.comm_id,
                                    comm_generation: m.comm_generation,
                                    gang_gpus: m.gang_gpus,
                                    nccl_unique_id_b64: format!("UID-{}", m.comm_id),
                                    hello: executor_api::Hello {
                                        gpu_uuid: gpu_clone.0.clone(),
                                        worker_incarnation: inc,
                                        ..Default::default()
                                    },
                                    ..Default::default()
                                });
                            }
                            executor_api::Command::InitNcclComm(i) => {
                                let _ = send(&executor_api::Frame {
                                    event: Some(executor_api::Event::NcclCommReady),
                                    reply: "init_nccl_comm".into(),
                                    ok: true,
                                    quiescent: true,
                                    comm_id: i.comm_id,
                                    comm_generation: i.comm_generation,
                                    gang_gpus: i.gang_gpus,
                                    nccl_comm_bytes: 0,
                                    hello: executor_api::Hello {
                                        gpu_uuid: gpu_clone.0.clone(),
                                        worker_incarnation: inc,
                                        ..Default::default()
                                    },
                                    ..Default::default()
                                });
                            }
                            executor_api::Command::Release(rel) => {
                                released.lock().unwrap().push((gpu_clone.clone(), rel.constructions));
                            }
                            _ => {}
                        }
                    }
                });
                Ok(Some(SpawnedWorker::new(
                    executor_api::Hello {
                        option_b_worker: 1,
                        gpu_uuid: gpu.0.clone(),
                        worker_incarnation: inc,
                        nccl_version: 23203,
                        ..Default::default()
                    },
                    engine_stream,
                    writer,
                    Some(worker_pid),
                    None,
                    worker_root,
                    None,
                    None,
                )))
            }
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let store = crate::storage::open(&dir.path().join("store")).expect("store");
        let gpus: Vec<PhysicalGpuId> = (0..4)
            .map(|i| PhysicalGpuId::new(format!("GPU-het-evict-{i}")))
            .collect();
        let mut cfg: GpuConfig = serde_json::from_value(serde_json::json!({
            "devices": "0,1,2,3",
            "arbiter_managed": true,
        }))
        .unwrap();
        cfg.inventory = (0..4)
            .map(|i| crate::machine::receipt::Gpu {
                device_index: i,
                device_name: "NVIDIA RTX PRO 6000 Blackwell Server Edition".into(),
                device_uuid: gpus[i as usize].as_str().into(),
                driver_version: "615.71.10".into(),
                memory_bytes: 96 * GIB,
                pci_bus_id: format!("0000:0{}:00.0", i + 1),
                compute_cap: "12.0".into(),
                memory_class: "discrete".into(),
            })
            .collect();
        let released = Arc::new(Mutex::new(Vec::<(PhysicalGpuId, Vec<String>)>::new()));
        let spawner = Arc::new(HetEvictSpawner {
            inc: AtomicU64::new(0),
            released: Arc::clone(&released),
            root: dir.path().join("workers"),
        });
        let pool = Pool::new_with_spawner(&dir.path().join("pool"), cfg, store, Some(spawner))
            .expect("pool");

        // Heterogeneous 4-GPU lease: [63, 63, 63, 24] GiB (`vram_cap_bytes` summary = min = 24 GiB).
        // Under `arbiter_managed = true`, workers spawn lazily once the lease is granted.
        let mut gpu_vram_caps = BTreeMap::new();
        gpu_vram_caps.insert(0, 63 * GIB);
        gpu_vram_caps.insert(1, 63 * GIB);
        gpu_vram_caps.insert(2, 63 * GIB);
        gpu_vram_caps.insert(3, 24 * GIB);
        pool.scheduler().set_external_lease_for_test(Some(
            crate::scheduler::types::ExternalGpuLease {
                lease_id: "lease-het-4gpu".into(),
                gpu_indices: vec![0, 1, 2, 3],
                vram_cap_bytes: 24 * GIB,
                gpu_vram_caps,
                time_slice_ms: 15_000,
                requested_ideal_gpus: 4,
            },
        ));
        pool.scheduler().caught_up();

        // Wait for all 4 leased workers to spawn, register, and deliver their ResidencyReport.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while std::time::Instant::now() < deadline {
            let occ = pool.scheduler().gpu_occupancy();
            let ov = pool.scheduler().gpu_status_overlays();
            if occ.iter().filter(|o| !o.out_of_service && o.worker_incarnation > 0).count() == 4
                && gpus.iter().all(|g| ov.get(g).is_some_and(|o| o.telemetry_reported))
            {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }

        // Record an 18 GiB warm model on all 4 GPUs.
        for occ in pool.scheduler().gpu_occupancy() {
            pool.scheduler()
                .update_warm_models(occ.gpu.clone(), occ.worker_incarnation, vec!["c-warm".into()]);
            pool.resident_accounting.lock().unwrap().insert(
                ConstructionLaneKey::new("c-warm", occ.ordinal as usize),
                ResidentAccounting {
                    pid: occ.worker_pid,
                    last_used_seq: 1,
                    vram_bytes: 18 * GIB,
                    session: 0,
                },
            );
        }
        pool.scheduler().caught_up();

        // Acquire a real 4-GPU GangGrant whose gang-wide summary `external_vram_cap_bytes` is 24 GiB.
        let (grant_tx, grant_rx) = std::sync::mpsc::channel();
        pool.scheduler().submit_job(
            crate::scheduler::types::JobSpec {
                id: executor_api::JobId(4201),
                priority: crate::scheduler::types::Priority::Normal,
                model_key: "minimax-h3".into(),
                allowed_widths: vec![4],
                is_gang_capable: true,
                explicit_width: true,
                per_rank_vram_bytes: 6 * GIB,
                per_rank_host_ram_bytes: 2 * GIB,
                ..Default::default()
            },
            JobMeta::default(),
            JobAction::OnDispatch(Box::new(move |res| {
                let _ = grant_tx.send(res);
            })),
        );
        let grant = grant_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("4-GPU grant")
            .expect("grant ok");
        assert_eq!(grant.external_vram_cap_bytes, Some(24 * GIB));
        for ord in 0..3usize {
            assert_eq!(grant.external_vram_cap_for_gpu(&gpus[ord]), Some(63 * GIB));
        }
        assert_eq!(grant.external_vram_cap_for_gpu(&gpus[3]), Some(24 * GIB));

        // Even if the active external lease disconnects after GangGrant, `evict_idle_for_grant`
        // must enforce each rank's own granted cap ([63, 63, 63, 24] GiB):
        // - GPUs 0, 1, 2 (63 GiB cap, 18 GiB warm): 45 GiB free >= 20 GiB -> zero eviction!
        // - GPU 3 (24 GiB cap, 18 GiB warm): 6 GiB free < 20 GiB -> evicts ONLY GPU 3!
        pool.scheduler().set_external_lease_for_test(None);
        pool.scheduler().caught_up();

        let evicted = pool.evict_idle_for_grant(&grant, None, EvictTarget::FitIncoming(20 * GIB));
        assert_eq!(evicted, 1, "only GPU 3 (24 GiB cap) should evict its 18 GiB warm model");
        assert_eq!(
            *released.lock().unwrap(),
            vec![(gpus[3].clone(), vec!["c-warm".to_owned()])],
            "GPUs 0-2 (63 GiB cap) must NOT have their warm model smeared-evicted by GPU 3's 24 GiB cap"
        );
        grant.finish(true, "");
        pool.stop().expect("stop pool");
    }

}
