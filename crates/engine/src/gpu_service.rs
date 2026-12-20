//! The pool runs every call on a retained executor of its environment, App and degree: deviceless
//! (degree 0), on one GPU, or on a group of K (rank 0 forms followers), which loads each
//! construction it serves once. Runtime owns allocations and model residency in each executor.
//! Engine schedules calls with GPU permits, ends idle executors, and observes exact process
//! exit. Engine owns acceptance and run custody.
use executor_api::{
    CUDA_CONTEXT_POISONED_CODE, is_frame_cuda_poisoned as is_reply_cuda_poisoned,
    is_sticky_cuda_fault,
};
use platform::contain::{host_memory, host_pressure::HostMode};
use platform::process::{Birth, Exact};
use crate::{
    catalog::HeldGeneration,
    device_executor::{
        self, channel_lost, Answer, Binding, Cancellation, Command, Construction,
        DeviceExecutor, ExecutorConfig, Frame, Invoke, Load, Map,
        InputFile, InputMetadata, PrepareRequest, Request, Services, Start,
    },
    execution::{Engine, Stoppable},
    scheduler::allocation::Claims,
    journal::{
        AssetBinding, Execution, Failure, Outcome, Preparation, State,
    },
    launch_identity::Seal,
    memory::{self, MemoryLog, Tenant},
    sealed_vault::{RootKey, RunKey},
};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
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
mod prewarm;
mod residency;
pub(crate) use load_ahead::Predicted;
use residency::{
    ConstructionLaneKey, ResidentLevel, SIDECAR_LLM_PREFIX, SessionKey, rank_placement_starts,
};

/// `binding`'s snapshot when it is a view this process keeps (`storage::view`), as the executor
/// opens it: its bytes, which no store holds.
fn view(binding: &Binding) -> Option<executor_api::View> {
    use base64::{engine::general_purpose::STANDARD, Engine as _};
    crate::storage::view(&binding.snapshot).map(|view| executor_api::View {
        header: STANDARD.encode(&view.header),
        own: view.own.iter().map(|o| STANDARD.encode(o)).collect(),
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
    /// How a call shares a GPU that drives a display (a shared machine's `machine.display_pace`):
    /// sent in Start when one of its lane's GPUs drives one now.
    #[serde(default)]
    pub display_pace: Option<executor_api::DisplayPace>,
    /// Explicitly configured locations; the executor seal is imposed on top of them.
    #[serde(default)]
    pub environment: BTreeMap<String, String>,
    /// Verified provisioned sidecar directory passed to Strassen executors on argv (`cl-1379`).
    #[serde(default)]
    pub sidecar_dir: Option<PathBuf>,
    /// Verified `cozy-llama` binary path passed to Strassen executors on argv (`cl-1379`).
    #[serde(default)]
    pub llm_bin: Option<PathBuf>,
    #[serde(default)]
    pub host: HostOptions,
    /// Top-level `dev = true`: unhides dev-only options.
    #[serde(default)]
    pub dev: bool,
    /// Dev-only flag (`dev = true` + `machine.cuda_graph_replay_audit = true`): sent in Start,
    /// executors audit CUDA graph replays.
    #[serde(default)]
    pub cuda_graph_replay_audit: bool,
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
    /// Per-process ephemeral run-data root (`0o700`, `/dev/shm` tmpfs when available) used in
    /// zero-trace mode for executor roots, `stdout.log`/`stderr.log`, and `tmp/`.
    #[serde(default)]
    pub ephemeral_root: Option<PathBuf>,
}
impl GpuConfig {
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
    /// Components the model class declares placeable (`@placeable`): in a group, Engine names
    /// the GPU that keeps each at Load (`Binding::homes`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub placeable: Vec<String>,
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
    /// them: Runtime's Load/Invoke key and its measured figures' key.
    #[serde(default)]
    pub construction: String,
    /// Its executors' key: unified by canonical native Strassen binary + degree for built-in
    /// `cozy-runtime` packages (so every built-in model family shares ONE process & CUDA context
    /// per GPU lane), or by environment's App and degree (`environment`) for isolated executors
    /// (`cozy-llm`, future `.wasm` plugins).
    #[serde(default)]
    pub executor: String,
    /// Canonical native Strassen binary path when this plan targets the unified `cozy-runtime`
    /// pool (`#4301`). `None` for non-Strassen executors (`cozy-llm`, sandboxed `.wasm` plugins).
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
        let construction = format!("plan-{}", digest(serde_json::json!({"generation": generation,
            "application": application, "slots": [], "degree": degree})));
        Self {
            id: format!("plan-{}", digest(serde_json::json!({"construction": construction, "entrypoint": entrypoint}))),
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
    /// The plan a journaled preparation binds.
    pub(crate) fn of(preparation: &Preparation) -> io::Result<Self> {
        let mut plan: Plan =
            serde_json::from_slice(&preparation.document).map_err(io::Error::other)?;
        if plan.id != preparation.id || plan.installation != preparation.installation {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "The saved model setup on this machine is inconsistent with its journal record. Retry the run to rebuild it.",
            ));
        }
        // Derived again, so a preparation journaled under an earlier key shares executors too.
        if let Some(application) = plan.slots.first().map(|slot| slot.binding.application.clone()) {
            plan.construction = construction(&plan.generation, &application, &plan.slots, plan.degree)?;
            plan.executor = match plan.executor_binary.as_deref() {
                Some(binary) => unified_strassen_environment(binary, plan.degree)?,
                None => environment(&plan.generation, &application, plan.degree)?,
            };
        } else if plan.construction.is_empty() {
            plan.construction = plan.id.clone();
        }
        if plan.executor.is_empty() {
            plan.executor = plan.construction.clone();
        }
        Ok(plan)
    }
    /// Normalize an older journaled plan (without `executor_binary`) onto the unified Strassen
    /// executor pool when `native` is `NativeExecutor::Strassen(_)`. Non-Strassen executors
    /// (`NativeExecutor::Llm(_)`, future `.wasm` plugins) keep their isolated per-app key.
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
        }
        Ok(())
    }
    /// The same plan on `degree` GPUs: the machine picks a root's width as it starts (cl-816).
    pub(crate) fn at(mut self, degree: u32) -> io::Result<Self> {
        if degree == self.degree || self.degree == 0 || degree == 0 {
            return Ok(self);
        }
        let Some(application) = self.slots.first().map(|slot| slot.binding.application.clone()) else { return Ok(self) };
        self.degree = degree;
        self.construction = construction(&self.generation, &application, &self.slots, degree)?;
        self.executor = match self.executor_binary.as_deref() {
            Some(binary) => unified_strassen_environment(binary, degree)?,
            None => environment(&self.generation, &application, degree)?,
        };
        Ok(self)
    }
    /// The request's weight precision (`PrepareRequest::bits`): its main model's lane width, the
    /// first slot built up front (the one `--lane` names). At 16 the Runtime attends exactly. Read
    /// from the slot's precision family, which a plan journaled by an earlier Engine carries too.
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
        let unresolved: Vec<&String> = wants.needed.iter().filter(|slot| slot.starts_with(&own) && self.selected(slot).is_none()).collect();
        if !unresolved.is_empty() {
            tracing::warn!("plan {}: no checkpoint here for {unresolved:?}, which its request needs", self.id);
        }
        crate::access::Needs::of(needs::resolved(wants, |slot| self.reads(slot)))
    }
    /// All its calls may read, on-demand slots too: what a `downloaded` warm set member holds,
    /// asked for by name, so its first call waits on no download (cl-790).
    pub(crate) fn read(&self) -> Vec<(String, Vec<String>)> {
        merged(&self.slots).into_iter().map(|s| (s.manifest, s.components)).collect()
    }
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
    match model.get("components") {
        Some(declared) => names(declared),
        None => {
            let used = model.get("component_use").and_then(serde_json::Value::as_object);
            let used: std::collections::BTreeSet<String> = used.into_iter().flatten().flat_map(|(_, components)| names(components)).collect();
            used.into_iter().collect()
        }
    }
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

/// Why a member stays at `installed`: nothing of it loads on a GPU.
const UNBOUND: &str = "its function binds no model on a GPU, or the store let its weights go";
/// What a member holds on a machine with no GPU: its code (a function that binds a model is
/// refused there).
pub(crate) fn without_gpus(asked: Level) -> (Level, &'static str) {
    (Level::Installed, if asked > Level::Installed { UNBOUND } else { "" })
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

/// One executor process: its environment's App on a lane, with every construction it loaded.
struct Session {
    private_project: Option<String>,
    /// Encrypted/private project scopes served by this session (`cl-1416` / RB-3).
    touched_projects: std::collections::BTreeSet<String>,
    /// The executors' key it serves (`Plan::executor`).
    env: String,
    /// Its lane's first GPU (envelope index), for groups as well as one-GPU replicas.
    start: usize,
    generation: String,
    /// The App it serves: its environment's root, or a callee's App in it.
    application: String,
    /// GPUs of its lane (1 for single-GPU, K for in-process multi-GPU gang).
    degree: u32,
    /// Its Start ran: its devices, group and package are up.
    started: bool,
    /// Immutable categorical device mode, negotiated before this executor opens CUDA.
    /// Each construction it loaded, and where Engine last had its models brought (Runtime places
    /// them): `host` once loaded, `gpu` after a call or a `gpu` warming.
    loaded: BTreeMap<String, Level>,
    /// Per-construction `(generation, application)` so one unified `cozy-runtime` process serving
    /// multiple model packages records accurate `levels` and generation retirement per construction.
    loaded_apps: BTreeMap<String, App>,
    /// Per-construction manifests for accurate per-level `StatusFrame::resident` reporting inside
    /// a unified multi-model `cozy-runtime` process.
    loaded_manifests: BTreeMap<String, Vec<String>>,
    executor: DeviceExecutor,
    /// When it last came back idle: idle executors end least recently used first.
    used: Instant,
    /// How this executor was launched (fork or spawn) and its start's timings.
    launch: Launch,
    /// Its row of `Serving`: the manifests its constructions read.
    serving: u64,
    /// Why its Runtime serves its GPUs none of its native kernels, as its Start said (cl-913); empty: it does.
    kernels_absent: String,
    /// Whose call or predicted request it served last (`load_ahead`): another's model is never evicted for a guess.
    user: Option<load_ahead::SessionUse>,
    /// The on-demand models a predicted request's load built in it ahead, as `<construction>#<parameter>` (cl-1123).
    built: std::collections::BTreeSet<String>,
    /// Estimated host-RAM footprint (bytes) of standalone `cozy-llama` weights + runtime when
    /// this session holds a live `NativeExecutor::Llm` process (`MG-1`, D2).
    llm_host_bytes: u64,
    /// Per-construction encoded weight sizes recorded at load/call time so idle `Level::Host`
    /// warm Strassen caches stay accurately accounted in `HostRamBudget` until released.
    loaded_host_bytes: BTreeMap<String, u64>,
    /// Last explicit `Invoke.host_ram_credit_bytes` granted to this worker (`S2`).
    last_host_ram_credit_bytes: Option<u64>,
    /// RAII host-RAM reservation held while this session sits idle with retained host caches
    /// (standalone `cozy-llama` weights or Strassen `Level::Host` constructions), dropped
    /// automatically on eviction, termination, or worker reap/loss.
    retained_host_lease: Option<crate::scheduler::host_budget::HostRamGrant>,
    /// Engine-assigned monotonic worker incarnation for this spawned Strassen worker (`>= 1`),
    /// or `0` for non-Strassen / stub sessions (`scheduler-nccl.md` Finding #4).
    worker_incarnation: u64,
}
impl Session {
    fn lane(&self) -> std::ops::Range<usize> {
        self.start..self.start + self.degree as usize
    }
    fn retained_host_ram_bytes(&self) -> u64 {
        if self.llm_host_bytes > 0 {
            return self.llm_host_bytes;
        }
        let host_constructions: u64 = self
            .loaded
            .iter()
            .filter(|(_, level)| **level == Level::Host)
            .filter_map(|(name, _)| self.loaded_host_bytes.get(name).copied())
            .fold(0u64, u64::saturating_add);
        match self.last_host_ram_credit_bytes {
            Some(credit) => host_constructions.min(credit),
            None => host_constructions,
        }
    }
    fn effective_worker_incarnation(&self) -> u64 {
        if self.executor.hello.worker_incarnation > 0 {
            self.executor.hello.worker_incarnation
        } else {
            self.worker_incarnation
        }
    }
    fn is_native(&self) -> bool {
        matches!(self.launch.mode, "native" | "node_daemon")
    }
    fn is_standalone_cozy_llama(&self) -> bool {
        self.started
            && !self.executor.is_lane_attached()
            && self.executor.hello.runtime_version.starts_with("cozy-llama/")
    }
    fn is_isolated_wasm_gpu_worker(&self) -> bool {
        !self.executor.is_lane_attached()
            && self
                .executor
                .hello
                .runtime_version
                .starts_with("cozy-wasm-gpu-worker/")
    }
}

#[derive(Clone)]
struct Leader {
    private_project: Option<String>,
    birth: Birth,
    /// Its session's `env`, and the constructions it loaded.
    env: String,
    constructions: std::collections::BTreeSet<String>,
    start: usize,
    degree: usize,
    lookahead: Option<device_executor::Lookahead>,
    /// Out-of-band command line for sending `Command::Prewarm` hints while active Model A steps
    /// (`hello.prewarms > 0 && degree <= 1`).
    prewarm: Option<device_executor::Line>,
}

/// Each live executor's loaded constructions, the models (headers) each reads, and those its calls run on now: what its holds
/// in the store are for (tfs-303). One that takes `release` lets an idle one go while it runs another.
#[derive(Default)]
struct ExecutorModels {
    /// What tells it constructions go (`Command::Release`); None: it keeps all it loaded (an older Runtime, a group).
    line: Option<device_executor::Line>,
    /// Additional lane-scoped `Command::Release` lines for a multi-lane node-wide `cozy-runtime`
    /// daemon (keyed by [`SessionKey`]), so releasing a construction reaches every
    /// lane sharing the daemon PID.
    extra_lines: BTreeMap<SessionKey, device_executor::Line>,
    /// Per-lane constructions owned by attached lanes of a multi-lane node-wide daemon, keyed by
    /// [`SessionKey`]. Kept reconciled into `constructions` when a lane closes so
    /// TensorFS GC never loses track of a live sibling or gang lane's models.
    lane_constructions: BTreeMap<SessionKey, BTreeMap<String, Vec<String>>>,
    constructions: BTreeMap<String, Vec<String>>,
    /// StoreWriter lease IDs pinned per loaded construction (`tfs-315`, `tfs-316`).
    construction_leases: BTreeMap<String, Vec<String>>,
    /// Active store leases echoed in `Hello::active_leases` on worker connect/reconnect.
    hello_leases: Vec<String>,
    /// Each construction a call of its runs on, and how many.
    live: BTreeMap<String, usize>,
}

struct StoreLeaseGuard { writer: Option<crate::storage::SharedStoreWriter>, leases: Vec<String> }
impl StoreLeaseGuard { fn disarm(&mut self) -> Vec<String> { self.writer = None; std::mem::take(&mut self.leases) } }
impl Drop for StoreLeaseGuard { fn drop(&mut self) { if let Some(w) = self.writer.take() { release_store_leases(&w, &self.leases); } } }
fn release_store_leases(writer: &crate::storage::SharedStoreWriter, leases: &[String]) {
    if leases.is_empty() { return; }
    let mut w = writer.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    for id in leases { let _ = w.release_lease(id); }
}

/// Executor `pid`'s entry in `Pool::models`, gone when its process (or last attached lane) exits.
struct ModelsEntry(Weak<Mutex<BTreeMap<u32, ExecutorModels>>>, u32, Option<SessionKey>, Option<Weak<Mutex<tensorfs::store::StoreWriter>>>);
impl Drop for ModelsEntry {
    fn drop(&mut self) {
        let mut released_leases = Vec::new();
        if let Some(models) = self.0.upgrade() {
            let mut models = models.lock().unwrap();
            if let Some(lane_key) = &self.2 {
                if let Some(entry) = models.get_mut(&self.1) {
                    entry.extra_lines.remove(lane_key);
                    entry.lane_constructions.remove(lane_key);
                    if entry.line.is_none() {
                        entry.constructions.clear();
                        for lane_map in entry.lane_constructions.values() {
                            for (construction, manifests) in lane_map {
                                entry
                                    .constructions
                                    .entry(construction.clone())
                                    .or_insert_with(|| manifests.clone());
                            }
                        }
                    }
                    if entry.line.is_none() && entry.extra_lines.is_empty() {
                        if let Some(removed) = models.remove(&self.1) {
                            released_leases.extend(removed.construction_leases.into_values().flatten());
                        }
                    }
                }
            } else if let Some(removed) = models.remove(&self.1) {
                released_leases.extend(removed.construction_leases.into_values().flatten());
            }
        }
        if let Some(w) = self.3.as_ref().and_then(Weak::upgrade) { release_store_leases(&w, &released_leases); }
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

/// An executor's models as the disk sees them (`Pool::executor_models`): the headers its calls run on, and each idle
/// construction's.
pub(crate) struct LoadedModels {
    pub live: std::collections::BTreeSet<String>,
    pub idle: BTreeMap<String, std::collections::BTreeSet<String>>,
}

/// What this call proved about the executor it returned. A cache handoff is never inferred
/// from the pool map later: another call in its family may already have borrowed it.
enum Disposition {
    Unknown(Vec<Birth>),
    Cached,
    ProvenEnded(Vec<Birth>),
    /// Wraps the settled disposition with a per-run sidecar error message so `Pool::run()` can
    /// trigger JIT sidecar recovery after `finish_returned` without shared pool state.
    SidecarError {
        inner: Box<Disposition>,
        message: String,
    },
}
impl Default for Disposition {
    fn default() -> Self { Self::Unknown(vec![]) }
}
impl Disposition {
    fn with_sidecar_error(self, message: Option<String>) -> Self {
        match message {
            Some(message) => Self::SidecarError {
                inner: Box::new(self),
                message,
            },
            None => self,
        }
    }

    fn sidecar_error(&self) -> Option<&str> {
        match self {
            Self::SidecarError { message, .. } => Some(message.as_str()),
            _ => None,
        }
    }
}

/// Quiescent GPU work has handed these host bytes to the managed worker. No executor or
/// GPU permit is retained here; the generation outlives any idle-session teardown.
struct Postprocess {
    spool: crate::execution::Spool,
    reply: Frame,
    _generation: Arc<File>,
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
        let encoded = device_executor::postprocess(&self.spool.0, &self.reply);
        note("end", Some(encoded.is_ok()));
        let outcome = if engine.get(id)?.cancel_actor.is_some() {
            Outcome::Canceled
        } else {
            let result = encoded.and_then(|(value, bindings)| {
                say(engine, id, "saving the outputs");
                let adjusted = device_executor::adjustments(id, &self.reply);
                engine.managed_result_record(id, &self.spool.0, value, output_bindings(bindings), adjusted)
            });
            match result {
                Ok(result) => Outcome::Completed(result),
                Err(error) => Outcome::Failed(Failure::custody(&error.to_string())),
            }
        };
        // Journal publication is after custody, and atomically respects a cancellation that
        // arrived after the last check. Its detached process cannot be a later borrower.
        engine.finish(id, outcome)?;
        Ok(())
    }
}

/// How a session's executor came to exist, for the load record.
#[derive(Clone, Debug, Serialize)]
struct Launch {
    /// `node_daemon` or `native`.
    mode: &'static str,
    /// From the launch decision to the executor's Hello.
    ms: f64,
    /// Its Start: wall time and the executor's own legs.
    start_ms: f64,
    start: Vec<(String, f64)>,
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
fn construction(generation: &str, application: &str, slots: &[PlanSlot], degree: u32) -> io::Result<String> {
    let built: Vec<PlanSlot> = slots.iter().cloned()
        .map(|mut slot| { slot.binding.model_binding_path.clear(); slot }).collect();
    Ok(format!("gpu-{}", canonical_digest(serde_json::json!({"generation": generation,
        "application": application, "slots": built, "degree": degree}))?))
}

/// Executors' key: the package environment's App and degree. Every construction of it on a lane
/// loads into one process, whose Runtime decides where their weights live (xs-113).
fn environment(generation: &str, application: &str, degree: u32) -> io::Result<String> {
    Ok(format!("env-{}", canonical_digest(serde_json::json!({"generation": generation,
        "application": application, "degree": degree}))?))
}

/// Canonical Strassen binary identifier for unified per-GPU-lane `cozy-runtime` pooling (`#4301`)
/// and node-daemon map keying, keeping standalone `cozy-runtime` and unified `cozy __cozy_runtime`
/// distinct even if both ever pointed to the same path (`#4429`).
fn strassen_daemon_key(binary: &Path, multi_call: bool) -> String {
    let canonical = fs::canonicalize(binary).unwrap_or_else(|_| binary.to_path_buf());
    let mut key = canonical.to_string_lossy().into_owned();
    if multi_call {
        key.push_str(":multi_call");
    }
    key
}

/// Canonical Strassen binary identifier for unified per-GPU-lane `cozy-runtime` pooling (`#4301`).
/// Returns `None` for non-Strassen executors (`cozy-llm`, `.wasm` plugins).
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

/// Canonical Strassen binary identifier for attaching to the shared multi-lane `cozy-runtime`
/// node daemon (`#4346`, `#4591`).
///
/// Owner decision (2026-12-15):
/// Unified executor key for native Strassen (`cozy-runtime`) on a GPU lane (`#4301`): keyed by
/// canonical Strassen binary + degree (NOT per model package/generation), eliminating duplicate
/// ~500 MiB CUDA contexts and unifying the in-process host-RAM LRU & chunk-SHA dedup pools.
fn unified_strassen_environment(binary: &str, degree: u32) -> io::Result<String> {
    Ok(format!(
        "env-strassen-{}",
        canonical_digest(serde_json::json!({
            "runtime": "cozy-runtime",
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
        request_id: record.id.clone(),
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
    /// Single daemon-owned StoreWriter issuing/releasing worker leases (`tfs-315`, `tfs-316`).
    store_writer: Mutex<Option<crate::storage::SharedStoreWriter>>,
    /// This machine's memory log, in its store's `logs`.
    notes: MemoryLog,
    /// Single node-wide host-RAM budget ledger shared across GPU lanes.
    host_budget: Arc<crate::scheduler::HostRamBudget>,
    /// Monotonic per-GPU-lane worker incarnation counters (`scheduler-nccl.md` Finding #4).
    /// Keyed by envelope device entry (`"0"`, `"1"`, ..., or `""` for deviceless). Every
    /// Strassen worker spawn increments the covered GPU(s) (`1 -> 2 -> 3 ...`) and passes
    /// `--worker-incarnation <n>` on argv so `cozy-runtime` fences stale frames across respawns.
    worker_incarnations: Mutex<BTreeMap<String, u64>>,
    /// Each root's lane and each GPU's call (`scheduler::allocation`).
    allocations: Arc<crate::scheduler::allocation::Allocations>,
    /// Idle GPU executors by [`SessionKey`] (`env` and lane `start`): a call takes its own out
    /// for its run. One per environment, App, degree and lane.
    sessions: Mutex<BTreeMap<SessionKey, Session>>,
    /// Idle deviceless executors, least recently used first: any number per `env`, as many as
    /// ran at once. They end with their generation.
    deviceless: Mutex<Vec<Session>>,
    /// Set (under `sessions`) once the pool stops: an executor coming back then is ended.
    stopped: std::sync::atomic::AtomicBool,
    /// Exact live executor lane leaders by PID, including sessions taken out for a call.
    leaders: Mutex<BTreeMap<u32, Leader>>,
    /// Per-lane leaders keyed by [`SessionKey`].
    lane_leaders: Mutex<BTreeMap<SessionKey, Leader>>,
    /// Every live executor's constructions and what its calls run on (tfs-303), by PID.
    models: Arc<Mutex<BTreeMap<u32, ExecutorModels>>>,
    /// Every live GPU executor process (leaders and followers), with exact exit ownership.
    tenants: memory::Tenants,
    /// Each caller's warm set, in the order it sent it.
    members: Mutex<BTreeMap<String, Vec<Arc<Member>>>>,
    /// One pass over the warm sets at a time.
    keeping: Mutex<()>,
    /// Each construction a cached executor holds, by [`ConstructionLaneKey`] (`construction` and
    /// its lane `start`): its App, residency level, exact owner, and lane width, retained during
    /// its call.
    levels: Mutex<BTreeMap<ConstructionLaneKey, ResidentLevel>>,
    /// Each envelope GPU and its measurement book, in envelope order.
    devices: Vec<Device>,
    /// Every pair of its GPUs reaches the other over NVLink (NVML): the link a group crosses.
    nvlinked: bool,
    /// Rich pairwise GPU interconnect topology probed once at startup via NVML.
    interconnect: api::machine::InterconnectClass,
    /// Measured peaks, persisted per GPU model.
    peaks: memory::Peaks,
    /// Woken by memory events alongside the GPU permits' scheduling events.
    engine: std::sync::OnceLock<Weak<Engine>>,
    /// The host rule's watcher, while the pool lives; nudged to look when a call begins, an
    /// executor's frame comes or measurements change.
    host: Option<Arc<memory::Host>>,
    /// Held while the pool lives: the thread blocked on measurement events ends with it.
    events: Option<memory::Reacting>,
    /// Idle executors watched for their exit, once the pool is built (none where it cannot watch).
    exits: std::sync::OnceLock<Exits>,
    /// Disk stall watcher handle: stopped and joined on pool shutdown/drop.
    disk_watch: Mutex<Option<crate::disk::DiskWatch>>,
    /// Memoized Model methods' results, shared by every run on this machine.
    memo: Option<Arc<crate::memo::Memo>>,
    private_memos: Mutex<BTreeMap<(String, u64), Arc<crate::memo::Memo>>>,
    /// The calls running on its GPUs, by request: the host rule reads them.
    running: memory::Running,
    /// Each run with an executor on its GPUs, by request: its lane, which a GPU fault fails.
    /// Active GPU executions, by scope-qualified run key, and the envelope lane each runs on.
    lanes: Mutex<BTreeMap<RunKey, std::ops::Range<usize>>>,
    /// Driver faults that failed no run, by GPU: the next run ending there carries them.
    unreported: Mutex<Vec<(usize, String)>>,
    /// GPUs out of service, by the killed executor stuck in the kernel that holds their memory (cl-935).
    lost: Mutex<BTreeMap<u32, Lost>>,
    /// GPUs put out of service by hardware-fatal NVML faults (`GpuLost`, Xid 48/79/95/119/120;
    /// `cl-1415` / RB-2), by envelope index.
    hardware_faults: Mutex<BTreeMap<usize, String>>,
    /// GPUs out of service, by envelope index: in use at this run's start by processes it doesn't own (cl-935).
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
    /// Predicted requests whose weights it puts on a GPU while none is wanted (cl-1123).
    ahead: load_ahead::Ahead,
    prewarm: prewarm::Prewarm,
    /// Optional single-flight on-demand sidecar self-healer checked before spawning native GPU executors.
    sidecar_healer: Mutex<Option<Arc<crate::machine::local_sidecars::SidecarHealer>>>,
    /// Stamp-keyed cache of the active on-disk GPU kernel sidecar's real SHA-256 and probed ABI schema hash.
    active_sidecar_cache: crate::machine::local_sidecars::ActiveSidecarCache,
    /// Cached Option B per-GPU worker `Hello` capabilities keyed by `(canonical_binary, multi_call)`,
    /// populated lazily via a zero-CUDA one-shot `Hello` probe and from live Strassen worker sessions.
    strassen_capabilities: Mutex<BTreeMap<(PathBuf, bool), CachedStrassenCapabilities>>,
    /// Serializes cold one-shot `Hello` capability probes without blocking non-probing cache readers.
    strassen_probe_lock: Mutex<()>,
    /// Active in-flight standalone `cozy-llama` host-RAM reservations by GPU lane (`MG-1`, D2),
    /// paired with `HostRamBudget` so concurrent multi-GPU LLM jobs cannot exceed node host RAM.
    active_llm_lanes: Mutex<BTreeMap<usize, ActiveLlmLane>>,
    /// Memoized CPU-resident tensor byte totals (e.g. Qwen4 PLE tables) per `Plan.id`.
    llm_plan_cpu_bytes_cache: Mutex<BTreeMap<String, u64>>,
    /// Deterministic test override for live available host RAM (`None` in production).
    #[cfg(test)]
    test_host_available_bytes: Mutex<Option<u64>>,
    // Drop session/resource custody before ending the actual spawning thread.
    launcher: crate::child_launcher::ChildLauncher,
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
/// Reserve for an idle standalone `cozy-llama` CUDA primary context after `Map(Level::Ram)`
/// (~430 MiB observed on RTX 4090/5090) when deciding whether to keep the process alive for
/// fast `PinnedGgufHostCache` swap-back instead of terminating the PID.
const COZY_LLAMA_IDLE_CONTEXT_BYTES: u64 = 512 * 1024 * 1024;
/// Minimum GPU VRAM headroom (beyond `incoming_gpu_bytes + COZY_LLAMA_IDLE_CONTEXT_BYTES`)
/// required to keep a demoted standalone `cozy-llama` daemon alive on an overlapping GPU.
const COZY_LLAMA_DEMOTE_VRAM_HEADROOM_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Minimum available host RAM required to retain a demoted standalone `cozy-llama`
/// `PinnedGgufHostCache` across cross-executor swaps.
const COZY_LLAMA_DEMOTE_MIN_HOST_RAM_BYTES: u64 = 4 * 1024 * 1024 * 1024;
/// Conservative disk-to-VRAM cold-load throughput (1.2 GiB/s) used for multi-GPU soonest-finish
/// placement (`xs-262`, 11-17 rule): a 36 GiB checkpoint estimates ~30 s cold load, matching
/// observed cold reloads on datacenter pods (~25–35 s).
const SOONEST_COLD_LOAD_BYTES_PER_SEC: u64 = 1_288_490_189;
/// Conservative pinned-host-RAM-to-VRAM PCIe reload throughput (15 GiB/s) when a free GPU
/// already holds the target construction warm in host RAM (`Level::Host`).
const SOONEST_RAM_LOAD_BYTES_PER_SEC: u64 = 15 * (1 << 30);

fn estimate_load_ms(model_bytes: u64, bytes_per_sec: u64) -> u64 {
    if model_bytes == 0 || bytes_per_sec == 0 {
        return 0;
    }
    ((u128::from(model_bytes) * 1000) / u128::from(bytes_per_sec)).min(u128::from(u64::MAX)) as u64
}

/// Estimates remaining runtime (ms) for an active GPU run from live step progress or
/// historical `estimate::whole_ms`. Returns `None` whenever unknown or overrun (`elapsed >= est`)
/// so soonest-finish placement never stalls indefinitely (`xs-262`).
fn estimate_run_remaining_ms(engine: &Engine, record: &Execution, now_ms: u64) -> Option<u64> {
    if !matches!(record.state, State::Starting | State::Running) {
        return None;
    }
    let started_at = match record.started_at_ms {
        0 => record.starting_at_ms,
        at => at,
    };
    if started_at == 0 || now_ms <= started_at {
        return None;
    }
    let elapsed_ms = now_ms - started_at;
    if let Some(progress) = record
        .progress
        .as_deref()
        .and_then(|p| serde_json::from_str::<serde_json::Value>(p).ok())
    {
        let pos = progress.get("position").and_then(serde_json::Value::as_u64).unwrap_or(0);
        let total = progress.get("total").and_then(serde_json::Value::as_u64).unwrap_or(0);
        if pos > 0 && total > pos {
            let remaining = (u128::from(elapsed_ms) * u128::from(total - pos)) / u128::from(pos);
            return Some(remaining.min(u128::from(u64::MAX)) as u64);
        }
    }
    let whole_ms = crate::estimate::whole_ms(engine, record).ok().flatten()?;
    if !whole_ms.is_finite() || whole_ms <= 0.0 {
        return None;
    }
    let whole = whole_ms as u64;
    whole.checked_sub(elapsed_ms).filter(|&rem| rem > 0)
}

/// Returns `true` when `record`'s latest progress indicates a peak-VRAM stage (VAE decode /
/// encode / upscaling / muxing), during which Tier 1 shared-GPU VLM co-tenancy defers (`cl-1414` SC-7).
/// Strictly typed peak-decode stage detection (`cl-1443`): NEVER matches `"vae"` / `"decod"`
/// substrings on human stage labels!
fn is_in_peak_vae_stage(record: &Execution) -> bool {
    let Some(progress) = record
        .progress
        .as_deref()
        .and_then(|p| serde_json::from_str::<serde_json::Value>(p).ok())
    else {
        return false;
    };
    let Some(phase_val) = progress.get("phase").cloned() else {
        return false;
    };
    serde_json::from_value::<executor_api::StagePhase>(phase_val)
        .is_ok_and(executor_api::StagePhase::is_peak)
}

/// Whether a conflicting idle standalone `cozy-llama` process should be demoted via
/// `Command::Map(Level::Ram)` (retaining its `PinnedGgufHostCache` in host RAM and ~430 MiB CUDA
/// context) instead of being terminated outright.
fn should_keep_demoted_cozy_llama(
    gpu_total_bytes: Option<u64>,
    incoming_gpu_bytes: u64,
    host_available_bytes: u64,
) -> bool {
    let total = match gpu_total_bytes {
        Some(total) if total > 0 => total,
        _ => return false,
    };
    if host_available_bytes < COZY_LLAMA_DEMOTE_MIN_HOST_RAM_BYTES {
        return false;
    }
    let needed = incoming_gpu_bytes
        .saturating_add(COZY_LLAMA_IDLE_CONTEXT_BYTES)
        .saturating_add(COZY_LLAMA_DEMOTE_VRAM_HEADROOM_BYTES);
    total >= needed
}

/// Whether `pid`, as this machine sees it, is a Cozy executor of an earlier run of THIS machine:
/// a native `cozy-runtime` / `cozy-llama` worker that doesn't descend from this run AND belongs
/// to this machine's containment namespace or root directory (`cl-1416` / RB-9), so starting one
/// Cozy engine never SIGKILLs another same-UID Cozy engine's live executors.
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
        .any(|arg| *arg == b"__cozy_runtime" || *arg == b"__cozy_wasm_gpu_worker")
        || (has_connect && (exe_name == b"cozy-runtime" || exe_name == b"cozy-llama"));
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
    /// Its observed figures; None where the inventory does not name this GPU.
    memory: Option<Arc<memory::Gpu>>,
    /// What its executors hold and ask for. They and it meet here without any wire.
    #[cfg(target_os = "linux")]
    ledger: Option<Arc<varena::ledger::Table>>,
    /// Open while it drove a display at the pool's start: its use is read for each request.
    display: Option<platform::gpu::Device>,
}

impl Device {
    /// What its executors hold.
    #[cfg(target_os = "linux")]
    fn executors_hold(&self) -> u64 {
        self.ledger.as_ref().map_or(0, |table| table.held())
    }
    #[cfg(not(target_os = "linux"))]
    fn executors_hold(&self) -> u64 {
        0
    }
    /// What its executors hold and could give back.
    #[cfg(target_os = "linux")]
    fn idle_bytes(&self) -> u64 {
        self.ledger.as_ref().map_or(0, |table| table.idle())
    }
    #[cfg(not(target_os = "linux"))]
    fn idle_bytes(&self) -> u64 {
        0
    }
}

#[derive(Clone, Debug)]
pub(super) struct ActiveLlmLane {
    pub(super) env: String,
    pub(super) construction: String,
    pub(super) host_bytes: u64,
    pub(super) active_calls: usize,
}

pub(super) struct ActiveLlmGuard {
    pub(super) pool: Arc<Pool>,
    pub(super) start: usize,
}

impl Drop for ActiveLlmGuard {
    fn drop(&mut self) {
        self.pool.release_active_llm_lane(self.start);
    }
}

pub(crate) struct Permit {
    pool: Arc<Pool>,
    // Field order matters: drop `host_grant` and `active_llm` BEFORE `token` so the node-wide
    // `HostRamBudget` reservation and `active_llm_lanes` occupancy are released BEFORE
    // `token::drop` wakes queued dispatchers.
    host_grant: Option<crate::scheduler::host_budget::HostRamGrant>,
    desired_host_bytes: u64,
    is_llm: bool,
    active_llm: Option<ActiveLlmGuard>,
    token: crate::scheduler::allocation::Permit,
}
/// A deviceless root's allocation (Slurm-style), held while its call runs: its children's GPU
/// steps run in its lane.
pub(crate) struct RootAllocation {
    pool: Arc<Pool>,
    engine: Weak<Engine>,
    hold: crate::scheduler::allocation::Hold,
}
impl Drop for RootAllocation {
    fn drop(&mut self) {
        let Some(engine) = self.engine.upgrade() else { return };
        if let Some(Some(lane)) = self.pool.allocations.bound(self.hold.root()) {
            self.pool.note_gpus(&engine, self.hold.root(), "release", lane, None);
        }
    }
}
impl Permit {
    /// A prefetch's prewarm holds this call slot (`gpu_allocation::Permit::hint`).
    fn hint(&mut self) {
        self.token.hint();
    }

    pub(crate) fn is_shared_interactive(&self) -> bool {
        self.token.is_shared_interactive()
    }

    pub(crate) fn host_grant_job_id(&self) -> Option<crate::scheduler::JobId> {
        self.host_grant
            .as_ref()
            .map(crate::scheduler::host_budget::HostRamGrant::job_id)
    }

    pub(crate) fn host_grant_bytes(&self) -> u64 {
        self.host_grant
            .as_ref()
            .map_or(0, crate::scheduler::host_budget::HostRamGrant::granted_bytes)
    }

    /// Atomically absorb a reused session's retained host-RAM lease into this permit's active
    /// grant under `HostRamBudget`'s mutex (zero gap, zero double-charging).
    fn absorb_session_lease(&mut self, lease: crate::scheduler::host_budget::HostRamGrant) {
        if let Some(active) = self.host_grant.as_mut() {
            active.absorb(lease, self.desired_host_bytes, self.is_llm);
        } else {
            let mut lease = lease;
            let _ = lease.resize_up_to_or_force_sole(self.desired_host_bytes, self.is_llm);
            self.host_grant = Some(lease);
        }
    }

    /// If an expected idle session vanished before `run_on` started, attempt to top up the
    /// active grant toward `desired_host_bytes` (strictly bounded by `HostRamBudget`).
    fn refresh_host_grant_if_short(&mut self) {
        if let Some(active) = self.host_grant.as_mut() {
            if active.granted_bytes() < self.desired_host_bytes {
                let _ = active.resize_up_to_or_force_sole(self.desired_host_bytes, self.is_llm);
            }
        }
    }

    /// Atomically transfer `retained_bytes` from this active permit into a retained idle-session
    /// lease, releasing any excess active bytes immediately.
    fn transfer_to_retained_session_lease(
        &mut self,
        retained_bytes: u64,
        allow_force_if_sole: bool,
    ) -> Option<crate::scheduler::host_budget::HostRamGrant> {
        self.host_grant
            .as_mut()
            .and_then(|grant| grant.split_retained(retained_bytes, allow_force_if_sole))
    }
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
            engine.read_journal(|j| j.ready()).is_ok_and(|ready| {
                ready.iter().any(|record| {
                    if record.invocation.degree == 0 {
                        return false;
                    }
                    match root {
                        None => true,
                        Some(rk) if rk.scope == scope => record.root_seq() <= rk.seq,
                        // Any real queued GPU request in another scope also preempts a prefetch hint.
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

impl Pool {
    pub(crate) fn new(root: &Path, config: GpuConfig, store: Arc<Store>) -> io::Result<Arc<Self>> {
        fs::create_dir_all(root)?;
        let notes = MemoryLog::at(store.root().join("logs"));
        // Weight sources and output transport can retain many descriptors; executors inherit
        // this process limit even though GPU handles no longer cross the seam.
        platform::process::raise_fd_limit();
        crate::process::keep_cores();
        let envelope = config.envelope();
        let incarnation = crate::uuid::simple();
        crate::launch_identity::remove_stale_jit(root, &incarnation);
        remove_old_executor_roots(root);
        let peaks = memory::Peaks::at(root.join("peaks"), notes.clone());
        let tenants = memory::Tenants::default();
        let devices: Vec<Device> = envelope.iter().map(|entry| {
            #[cfg(target_os = "linux")]
            let open = || memory::row(entry, &config.inventory)
                .and_then(|row| varena::ledger::parse_uuid(&row.device_uuid))
                .and_then(|uuid| varena::ledger::Table::open(&uuid)
                    .map_err(|error| tracing::warn!("GPU {entry} has no ledger: {error}")).ok());
            Device {
                entry: entry.clone(),
                memory: memory::Gpu::create(entry, &config.inventory, config.gpu_memory_limit, &peaks, &notes).map(Arc::new),
                #[cfg(target_os = "linux")]
                ledger: open().map(Arc::new),
                display: memory::row(entry, &config.inventory)
                    .and_then(|row| platform::gpu::Device::open(&row.device_uuid).ok())
                    .filter(|device| device.display_active().unwrap_or(false))
                    .inspect(|_| tracing::info!("GPU {entry} drives a display: each run keeps free what it uses plus {} MiB", DISPLAY_MARGIN >> 20)),
            }
        }).collect();
        let gpus = devices.iter().filter_map(|d| d.memory.clone()).collect();
        let running = memory::Running::default();
        let host = memory::Host::watch(config.host.mode, gpus, running.clone(), &notes);
        let launcher = crate::child_launcher::ChildLauncher::new()?;
        let memo = if config.zero_trace {
            None
        } else {
            Some(Arc::new(crate::memo::Memo::open(root.join("stage-memo"))?))
        };
        let mut initial_worker_incarnations = load_worker_incarnations(root, config.zero_trace)?;
        if !config.zero_trace {
            // Migrate any legacy UUID-keyed counters into the device's envelope entry (and
            // vice versa) using max() so strict monotonicity holds across ordinal & UUID keys.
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
        let pool = Arc::new_cyclic(|pool: &Weak<Self>| {
            let gpus = devices.iter().filter_map(|d| d.memory.clone()).map(memory::Source::Gpu);
            let sources: Vec<memory::Source> = gpus.chain(host.clone().map(memory::Source::Host)).collect();
            let observations = pool.clone();
            let woke = move |woke| match (observations.upgrade(), woke) {
                (Some(pool), memory::Woke::Gpu) => pool.memory_changed(),
                (Some(pool), memory::Woke::HostShort) => pool.host_short(),
                (None, _) => {}
            };
            let events = match sources.is_empty() {
                true => None,
                false => memory::react(sources, woke)
                    .map_err(|error| tracing::warn!("memory: no memory observation events: {error}"))
                    .ok(),
            };
            let probed_interconnect = match platform::gpu::probe_interconnect(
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
            };
            let host_budget = Arc::new(crate::scheduler::HostRamBudget::new(
                crate::scheduler::HostRamBudget::default_node_host_budget_bytes(),
            ));
            Self {
                exits: std::sync::OnceLock::new(),
                disk_watch: Mutex::new(None),
                launcher,
                root: root.to_path_buf(),
                serving: Arc::default(),
                host_budget,
                worker_incarnations: Mutex::new(initial_worker_incarnations),
                allocations: crate::scheduler::allocation::Allocations::new(envelope.len()),
                nvlinked: matches!(
                    probed_interconnect,
                    api::machine::InterconnectClass::NvSwitchFull
                ) && envelope.len() > 1,
                interconnect: probed_interconnect,
                devices,
                peaks,
                engine: Default::default(),
                host,
                events,
                incarnation,
                config,
                store,
                store_writer: Mutex::new(None),
                notes,
                sessions: Mutex::new(BTreeMap::new()),
                deviceless: Mutex::new(Vec::new()),
                stopped: Default::default(),
                leaders: Mutex::default(),
                lane_leaders: Mutex::default(),
                models: Arc::default(),
                tenants,
                members: Mutex::new(BTreeMap::new()),
                keeping: Mutex::new(()),
                levels: Mutex::new(BTreeMap::new()),
                memo,
            private_memos: Mutex::default(),
                running,
                lanes: Mutex::default(),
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
                prewarm: Default::default(),
                sidecar_healer: Mutex::new(None),
                active_sidecar_cache: Default::default(),
                strassen_capabilities: Mutex::new(BTreeMap::new()),
                strassen_probe_lock: Mutex::new(()),
                active_llm_lanes: Mutex::new(BTreeMap::new()),
                llm_plan_cpu_bytes_cache: Mutex::new(BTreeMap::new()),
                #[cfg(test)]
                test_host_available_bytes: Mutex::new(None),
            }
        });
        // Started once the pool is built: inside `new_cyclic` its first upgrade found no pool and it
        // ended, so an idle executor that exited stayed a zombie until the next call (cl-885).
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
    /// Each GPU's ledger and the host's supervised: an asker no peer could help gets an idle executor ended. Started once the
    /// pool is built, as `Exits` is: a supervisor whose first upgrade finds no pool takes it for the pool's end and stops.
    #[cfg(target_os = "linux")]
    fn supervise_ledgers(self: &Arc<Self>) {
        let mut threads = self.ledger_threads.lock().unwrap();
        for (index, table) in self.devices.iter().enumerate().filter_map(|(index, d)| Some((index, d.ledger.clone()?))) {
            let pool = Arc::downgrade(self);
            let stop = self.ledger_stop.clone();
            let watching = std::thread::Builder::new().name(format!("gpu-ledger-{index}"))
                .spawn(move || table.supervise_until(&stop, |askers| pool.upgrade().map(|pool| pool.end_idle_on(index, askers))));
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
                let watching = std::thread::Builder::new().name("host-ledger".into())
                    .spawn(move || table.supervise_until(&stop, |askers| pool.upgrade().map(|pool| pool.end_idle_for_host(askers))));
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
        self.devices.iter().filter_map(|device| {
            let gpu = device.memory.as_ref()?;
            Some((gpu.uuid.clone(), gpu.status(&self.tenants)?))
        }).collect()
    }

    /// A request's final measurements changed. Wake observations and persist high-water values.
    fn memory_changed(&self) {
        self.nudge_host();
        if let Some(engine) = self.engine.get().and_then(Weak::upgrade) { engine.notify_activity(); }
        let gpus: Vec<_> = self.devices.iter().filter_map(|device| device.memory.as_deref()).collect();
        let models: std::collections::BTreeSet<_> = gpus.iter().map(|gpu| gpu.model.as_str()).collect();
        for model in models {
            self.peaks.save(model, gpus.iter().filter(|gpu| gpu.model == model).map(|gpu| &gpu.figures));
        }
    }
    /// The host is short of what its running calls must keep free: one idle process ends,
    /// least recently used first: a deviceless executor, else an executor on a GPU no call
    /// holds (outside every warm set first).
    fn host_short(&self) {
        let ended = match () {
            () if self.end_idle_deviceless(|_| true) => "deviceless",
            () if self.end_lru_idle() => "gpu",
            () => "",
        };
        self.notes.note(serde_json::json!({"event": "host_short", "ended": ended}));
    }
    /// End the least recently used idle GPU executor (outside every warm set first) whose lane's
    /// call slots are free meanwhile; whether one ended.
    fn end_lru_idle(&self) -> bool {
        let members: std::collections::BTreeSet<String> = {
            let sets = self.members.lock().unwrap();
            sets.values().flatten().filter_map(|m| m.plan.as_ref().map(|p| p.construction.clone())).collect()
        };
        let mut idle: Vec<(bool, Instant, SessionKey, std::ops::Range<usize>)> = {
            let sessions = self.sessions.lock().unwrap();
            sessions.iter().map(|(key, s)| (s.loaded.keys().any(|c| members.contains(c)), s.used, key.clone(), s.lane())).collect()
        };
        idle.sort_by_key(|(member, used, _, _)| (*member, *used));
        idle.into_iter().any(|(_, _, key, lane)| {
            let Some(_upkeep) = self.allocations.upkeep(lane) else { return false };
            self.end_session(&key)
        })
    }

    /// An asker on GPU `index` stays short after every peer trimmed. Only an exit returns a CUDA
    /// context: end the least recently used idle executor there, warm sets last and one outside the
    /// ledger first (all it holds is held: no ask reaches it), never an asker's own (an idle executor
    /// recording a graph asked, and the supervisor ended it: every SDXL call on an 8 GB card started
    /// a new process, 35140-35161). Whether one ended.
    #[cfg(target_os = "linux")]
    fn end_idle_on(&self, index: usize, askers: &[u32]) -> bool {
        self.end_idle_where(|session| session.degree != 0 && session.lane().contains(&index), askers)
    }
    /// A call stays short of host memory after every idle tier gave its pages back (the host's
    /// ledger page): end an idle deviceless executor, else the least
    /// recently used idle GPU executor (warm sets last), never an asker's own. v1 ended every idle
    /// neighbour at a model switch. Whether one ended.
    #[cfg(target_os = "linux")]
    fn end_idle_for_host(&self, askers: &[u32]) -> bool {
        let ended = match () {
            () if self.end_idle_deviceless(|_| true) => "deviceless",
            () if self.end_idle_where(|session| session.degree != 0, askers) => "gpu",
            () => "",
        };
        self.notes.note(serde_json::json!({"event": "host_asked", "askers": askers, "ended": ended}));
        !ended.is_empty()
    }
    #[cfg(target_os = "linux")]
    fn end_idle_where(&self, which: impl Fn(&Session) -> bool, askers: &[u32]) -> bool {
        let warm: std::collections::BTreeSet<String> = self
            .members
            .lock()
            .unwrap()
            .values()
            .flatten()
            .filter_map(|member| member.plan.as_ref().map(|plan| plan.construction.clone()))
            .collect();
        let key = self
            .sessions
            .lock()
            .unwrap()
            .iter()
            .filter(|(_, session)| which(session))
            .filter(|(_, session)| {
                !executor_births(&session.executor.birth)
                    .iter()
                    .any(|birth| askers.contains(&birth.pid))
            })
            .min_by_key(|(_, session)| {
                let is_warm = session.loaded.keys().any(|key| warm.contains(key));
                // Prefer retiring isolated non-Strassen executors (isolated custom-GPU-kernel
                // `.wasm` child workers first to reclaim their ~400 MiB dedicated context, then
                // standalone `cozy-llm` outside the `varena` ledger) before unified Strassen /
                // node-daemon sessions of the same warm-set priority.
                let is_strassen =
                    session.env.starts_with("env-strassen-") || session.executor.is_lane_attached();
                let is_isolated_custom_gpu = session.is_isolated_wasm_gpu_worker();
                (is_warm, is_strassen, !is_isolated_custom_gpu, session.used)
            })
            .map(|(key, _)| key.clone());
        key.is_some_and(|key| self.end_session(&key))
    }
    /// The lane's least room now: each GPU's size less what its executors hold (their ledger), 0
    /// where the inventory doesn't name it. How `place` ranks lanes for a new executor; a reading
    /// only, varena decides every byte.
    fn lane_room(&self, lane: std::ops::Range<usize>) -> u64 {
        lane.map(|index| self.devices.get(index).map_or(0, |device| {
            let size = self.inventory(&device.entry).map_or(0, |gpu| gpu.memory_bytes);
            size.saturating_sub(device.executors_hold())
        })).min().unwrap_or(0)
    }
    /// Current minimum driver free bytes, used only for exit diagnostics.
    fn free(&self, lane: &std::ops::Range<usize>) -> Option<u64> {
        lane.clone().map(|index| self.devices.get(index)?.memory.as_ref()?.free()).collect::<Option<Vec<_>>>()?
            .into_iter().min()
    }

    /// End the least recently used idle deviceless executor `which` picks; whether one ended.
    fn end_idle_deviceless(&self, which: impl Fn(&Session) -> bool) -> bool {
        let victim = {
            let mut idle = self.deviceless.lock().unwrap();
            idle.iter().position(&which).map(|at| idle.remove(at))
        };
        let Some(session) = victim else {
            return false;
        };
        let (plan, start) = (session.env.clone(), session.start);
        if let Err(error) = session.executor.terminate() {
            tracing::warn!("ending idle deviceless executor of {plan}: {error}");
        }
        self.ended(&plan, start);
        true
    }
    /// End idle executor `key` and observe its exit: what it held goes back. Whether it was idle.
    fn end_session(&self, key: &SessionKey) -> bool {
        let Some(mut session) = self.sessions.lock().unwrap().remove(key) else {
            return false;
        };
        let (plan, start, degree) = (session.env.clone(), session.start, session.degree);
        let lane_attached = session.executor.is_lane_attached();
        let birth = session.executor.birth.clone();
        // Keep the retained host-RAM lease charged until the process has exited.
        let _retained_lease = session.retained_host_lease.take();
        self.notes.note(serde_json::json!({"event": "end_idle", "plan": plan,
            "constructions": session.loaded.keys().collect::<Vec<_>>(), "gpus": start..start + degree as usize}));
        if let Err(error) = self.terminate_session_executor(
            session.executor,
            &format!("ending idle executor {key}"),
        ) {
            tracing::warn!("memory: ending idle executor {key}: {error}");
        }
        drop(_retained_lease);
        if lane_attached {
            self.retire_lane_session(&plan, start, &birth, true);
        } else {
            self.ended(&plan, start);
        }
        true
    }

    /// Proactively retire (or demote standalone `cozy-llama` to `Level::Ram`) idle sibling
    /// executors from a different OS process / executor family on overlapping GPUs before starting
    /// or invoking a single-GPU (or already-started) GPU session.
    #[cfg_attr(not(test), allow(dead_code))]
    fn prepare_gpu_call(&self, engine: &Engine, id: &str, incoming: &Session) -> io::Result<usize> {
        self.prepare_gpu_call_for_bytes(engine, id, incoming, 0)
    }

    fn prepare_gpu_call_for_bytes(
        &self,
        engine: &Engine,
        id: &str,
        incoming: &Session,
        incoming_gpu_bytes: u64,
    ) -> io::Result<usize> {
        let host_avail = u64::try_from(host_memory::read().available).unwrap_or(0);
        self.prepare_gpu_call_for_bytes_with_host_avail(
            engine,
            id,
            incoming,
            incoming_gpu_bytes,
            host_avail,
        )
    }

    fn prepare_gpu_call_for_bytes_with_host_avail(
        &self,
        engine: &Engine,
        id: &str,
        incoming: &Session,
        incoming_gpu_bytes: u64,
        host_available_bytes: u64,
    ) -> io::Result<usize> {
        let (retired_count, retired_lane_attached) = self.retire_conflicting_idle_executors(
            engine,
            id,
            incoming,
            incoming_gpu_bytes,
            host_available_bytes,
            "freeing GPUs from an idle executor",
            "cross_executor_retired_idle",
            false,
        )?;
        let _ = (retired_lane_attached, incoming_gpu_bytes);
        Ok(retired_count)
    }

    /// NCCL's collective startup allocates directly in CUDA. A cooperative allocation
    /// can ask an idle tenant to trim, but this allocation cannot. Under the group's
    /// existing call permit, retire idle contexts on its lane before creating any rank.
    ///
    /// When `incoming` is attached to a multi-lane node-wide `cozy-runtime` daemon (Phase 3
    /// `#4346`), sibling idle lanes owned by the SAME daemon process stay alive untouched: the
    /// daemon's in-process `GpuLaneScheduler` + `GpuMemoryAuthority` quiesces their GPU models to
    /// shared Host RAM without process teardown or CUDA context destruction.
    fn prepare_group_start(&self, engine: &Engine, id: &str, incoming: &Session) -> io::Result<()> {
        let lane = incoming.lane();
        let incoming_daemon = incoming
            .executor
            .is_lane_attached()
            .then_some(&incoming.executor.birth);
        let _ = self.retire_conflicting_idle_executors(
            engine,
            id,
            incoming,
            0,
            0,
            "freeing GPUs for the new group",
            "group_start_retired_idle",
            true,
        )?;

        // On a multi-lane node-wide daemon, sibling lanes in the same process keep their CUDA
        // contexts intentionally and demote idle models to Host RAM in-process.
        if incoming_daemon.is_some() {
            return Ok(());
        }

        // On a dedicated lane, the driver must also have finished giving back its
        // memory. Host PIDs in its accounting may be outside our PID namespace.
        // A current family member can legitimately hold memory across a nested call.
        if self.config.host.mode != HostMode::Dedicated {
            return Ok(());
        }
        let run_key = engine.run_key(id);
        let other: Vec<_> = self.lanes.lock().unwrap().iter()
            .filter(|(run, _)| **run != run_key)
            .map(|(_, lane)| lane.clone())
            .collect();
        let check: Vec<_> = lane.filter(|index| !other.iter().any(|lane| lane.contains(index)))
            .filter_map(|index| platform::gpu::Device::open(&self.devices[index].entry).ok().map(|device| (index, device)))
            .collect();
        // Wait while GPU memory held by retired executors is still falling (cl-1376, design/liveness.md §2);
        // fail only once GPU used bytes remain completely static past patience (never a magic 30 s clock).
        let mut tracker = platform::liveness::Tracker::new(Instant::now());
        let mut waiting = false;
        loop {
            let epoch = engine.activity_epoch();
            let mut total_used = 0u64;
            let mut busy = None;
            for (index, device) in &check {
                if let Ok(reading) = device.read() {
                    let used = reading.total.saturating_sub(reading.free);
                    total_used = total_used.saturating_add(used);
                    if !reading.display && used > IDLE_USE && busy.is_none() {
                        busy = Some((*index, used));
                    }
                }
            }
            let Some((index, used)) = busy else { return Ok(()) };
            if !id.is_empty() && engine.get(id)?.cancel_actor.is_some() {
                return Err(io::Error::new(io::ErrorKind::Interrupted, "canceled while waiting for GPU memory"));
            }
            let obs = platform::liveness::Observation {
                held_bytes: Some(total_used),
                ..Default::default()
            };
            let report = tracker.observe(&obs, Instant::now());
            if report.is_stalled() {
                return Err(group_memory_held(format!(
                    "GPU {} still holds {:.1} GiB before the group could start ({})",
                    self.index(index), used as f64 / (1u64 << 30) as f64, report.summary(),
                )));
            }
            if !id.is_empty() && !std::mem::replace(&mut waiting, true) {
                say(engine, id, "waiting for GPU memory to be released");
            }
            engine.wait_activity(epoch, Some(std::time::Duration::from_millis(100)));
        }
    }
    pub(crate) fn memo(&self) -> Option<&crate::memo::Memo> {
        self.memo.as_deref()
    }

    /// The kernel store; live executors and kernel boots hold their namespace's lock.
    pub(crate) fn kernel_caches(&self) -> crate::reclaim::KernelCaches {
        crate::reclaim::KernelCaches {
            root: self.root.join("kernels"),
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
    /// The first `degree` GPUs' least free bytes, counting what idle peers hold: they give it back
    /// when asked, so it is room a new model can plan on. Only a 4-bit floor's lane resolves by it.
    pub(crate) fn free_vram(&self, degree: u32) -> Option<u64> {
        self.devices.iter().take(degree as usize).filter_map(|d| Some(d.memory.as_ref()?.free()? + d.idle_bytes())).min()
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
    /// The machine's display pace for a call on these GPUs when one of them drives a display now
    /// (NVML's display-active: a desktop is initialized on it), else none.
    fn display_pace(&self, gpus: &[Device]) -> Option<executor_api::DisplayPace> {
        let pace = self.config.display_pace?;
        let shown = gpus.iter().find(|gpu| {
            let id = gpu.memory.as_ref().map_or(gpu.entry.as_str(), |memory| memory.uuid.as_str());
            if platform::gpu::is_monitored(id) {
                platform::gpu::cached_display_active(id).unwrap_or(false)
            } else {
                platform::gpu::Device::open(id).and_then(|device| device.display_active()).unwrap_or(false)
            }
        })?;
        tracing::info!(
            "GPU {} drives a display: its calls pause {} ms after each {} ms",
            shown.entry, pace.pause_ms, pace.work_ms
        );
        Some(pace)
    }

    fn lane_devices(&self, start: usize, degree: u32) -> io::Result<String> {
        Ok(self
            .lane(start, degree)?
            .iter()
            .map(|d| d.entry.as_str())
            .collect::<Vec<_>>()
            .join(","))
    }
    /// Executor-visible logical CUDA ordinals for `gpus` starting at envelope index `start`, sent
    /// in `Invoke.target_devices` as the single source of truth for GPU assignment (empty for CPU).
    ///
    /// - A lane-attached node-wide daemon is sealed to `all_devices()` (`0..N`), so envelope slots
    ///   `start..start + gpus.len()` map directly to logical ordinals `start..start + gpus.len()`.
    /// - A standalone per-lane spawned executor is sealed to `lane_devices(start, degree)`, so its
    ///   CUDA-visible logical ordinals are always `0..gpus.len()`.
    fn lane_target_devices(&self, start: usize, gpus: &[Device], lane_attached: bool) -> Vec<i32> {
        if gpus.is_empty() {
            return Vec::new();
        }
        let base = if lane_attached { start } else { 0 };
        (0..gpus.len()).map(|offset| (base + offset) as i32).collect()
    }
    /// Every GPU in this machine's envelope, comma-separated (used to seal the single node-wide
    /// `cozy-runtime` daemon across GPUs `0..N-1`).
    fn all_devices(&self) -> io::Result<String> {
        Ok(self
            .devices
            .iter()
            .map(|d| d.entry.as_str())
            .collect::<Vec<_>>()
            .join(","))
    }
    /// `env`'s executor on the lane from `start` is gone, its processes with it: once their
    /// exits are proven, each GPU of the lane reaps their rows.
    fn ended(&self, env: &str, start: usize) {
        let lane_key = SessionKey::new(env, start);
        self.lane_leaders.lock().unwrap().remove(&lane_key);
        let mut births: Vec<Birth> = self.leaders.lock().unwrap().values()
            .filter(|leader| leader.env == env && leader.start == start).map(|leader| leader.birth.clone()).collect();
        births.extend(self.tenants.lock().unwrap().values()
            .filter(|t| t.plan == env && t.start == start).map(|t| t.exact.birth().clone()));
        self.retire(env, start, &births);
    }
    /// Retire only proven exited incarnations. Another same-environment/lane session may already
    /// be running or cached; neither its row nor its most recent measured levels are ours. Every
    /// construction the gone process held leaves `levels`.
    fn retire(&self, env: &str, start: usize, births: &[Birth]) {
        let gone: std::collections::HashSet<&Birth> = births.iter()
            .filter(|birth| birth.ended().unwrap_or(false)).collect();
        if gone.is_empty() {
            return;
        }
        self.levels.lock().unwrap().retain(|_, entry| !gone.contains(&entry.owner));
        self.leaders.lock().unwrap().retain(|_, leader|
            !(leader.env == env && leader.start == start && gone.contains(&leader.birth)));
        self.lane_leaders.lock().unwrap().retain(|_, leader| !gone.contains(&leader.birth));
        self.tenants.lock().unwrap().retain(|_, t|
            !(t.plan == env && t.start == start && gone.contains(t.exact.birth())));
        // Only now is what it held free: an asker waits on this, not on its lock dropping.
        self.ledgers_exited();
    }
    /// Processes with rows in the ledgers exited: each ledger reaps their rows, and what they held is the driver's again.
    pub(crate) fn ledgers_exited(&self) {
        #[cfg(target_os = "linux")]
        for ledger in self.devices.iter().filter_map(|device| device.ledger.as_ref()).chain(self.host_ledger.get()) {
            ledger.exited();
        }
    }
    /// Wake the engine on memory events and after every GPU allocation change that frees.
    pub(crate) fn wake_on_freed(&self, engine: &Arc<Engine>) {
        let _ = self.engine.set(Arc::downgrade(engine));
        let engine = Arc::downgrade(engine);
        self.allocations.wake_with(move || if let Some(engine) = engine.upgrade() { engine.notify_activity() });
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
        let pool = Arc::downgrade(self);
        platform::gpu::watch_faults(Arc::new(move |fault| {
            if let Some(pool) = pool.upgrade() {
                pool.faulted(&fault);
            }
        }));
    }

    /// A killed executor found stuck in the kernel takes the GPUs whose memory it holds out of
    /// service until it exits (cl-935).
    pub(crate) fn watch_stuck(self: &Arc<Self>) {
        let pool = Arc::downgrade(self);
        let lose = move |stuck: &platform::contain::Stuck| {
            let (pool, stuck, pid) = (pool.clone(), stuck.clone(), stuck.pid);
            let lose = std::thread::Builder::new().name(format!("lost-{pid}")).spawn(move || {
                if let Some(pool) = pool.upgrade() {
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
    /// (a container, whose pids aren't the driver's) its executor's lane. Back once it exits.
    fn lose(self: &Arc<Self>, stuck: platform::contain::Stuck) {
        let pid = stuck.pid;
        let tenant = self.tenants.lock().unwrap().get(&pid).map(|t| (t.start..t.start + t.width.max(1), t.exact.try_clone()));
        let readings: Vec<Option<platform::gpu::Reading>> = self.devices.iter()
            .map(|d| {
                if platform::gpu::is_monitored(&d.entry) {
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
        self.refresh_out();
        let exact = match tenant.and_then(|(_, exact)| exact.ok()) {
            Some(exact) => Some(exact),
            None => Birth::of(pid).ok().and_then(|birth| Exact::open(&birth).ok().flatten()),
        };
        match exact {
            Some(exact) if exact.wait().is_ok() => (),
            // Unwatchable: looked for once a second.
            _ => while platform::contain::stuck().iter().any(|s| s.pid == pid) {
                std::thread::sleep(std::time::Duration::from_secs(1));
            },
        }
        self.found(pid);
    }

    /// `pid` exited: the GPUs no other stuck process holds are back in service.
    fn found(&self, pid: u32) {
        let mut lost = self.lost.lock().unwrap();
        let Some(gone) = lost.remove(&pid) else { return };
        drop(lost);
        let back: Vec<u32> = gone.gpus.iter().map(|(gpu, _)| *gpu).collect();
        tracing::info!("pid {pid} exited: GPU {back:?} no longer held by it");
        self.notes.note(serde_json::json!({"event": "gpu_back", "pid": pid, "gpus": back}));
        self.refresh_out();
    }

    /// The GPU's index as `nvidia-smi` numbers it.
    fn index(&self, device: usize) -> u32 {
        self.inventory(&self.devices[device].entry).map_or(device as u32, |g| g.device_index)
    }

    /// Machine GPU indices (`nvidia-smi` numbering) currently held by root request `seq`
    /// (empty while queued or on CPU).
    pub(crate) fn gpus_held(&self, seq: u64) -> Vec<u32> {
        let root = crate::sealed_vault::RootKey::new(crate::sealed_vault::current_scope(), seq);
        self.allocations
            .devices_held(&root)
            .into_iter()
            .filter(|&device| device < self.devices.len())
            .map(|device| self.index(device))
            .collect()
    }

    /// Why each GPU (by envelope index) is out of service, and whether it has been long enough
    /// (a stuck process, or [`platform::contain::STALL`] of a foreign one) for runs waiting on it to fail.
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

    /// The allocation table's GPUs out of service follow `out_of_service`; dispatch wakes.
    fn refresh_out(&self) {
        let out = self.out_of_service();
        let (gone, back): (Vec<usize>, Vec<usize>) = (0..self.devices.len()).partition(|d| out.contains_key(d));
        self.allocations.set_out(&back, false);
        self.allocations.set_out(&gone, true);
        if let Some(engine) = self.engine.get().and_then(Weak::upgrade) {
            engine.notify_activity();
        }
    }

    /// Why each GPU out of service is, by UUID (`machine show`).
    pub(crate) fn out_reasons(&self) -> BTreeMap<String, String> {
        self.out_of_service().into_iter()
            .filter_map(|(d, (why, _))| Some((self.inventory(&self.devices[d].entry)?.device_uuid.clone(), why)))
            .collect()
    }

    /// At its start, before any executor of this run: a GPU whose memory is in use is held by
    /// processes this machine doesn't run (cl-935: across heine's Engine restart an earlier
    /// executor kept 20 GB of GPU 0, and the next run there failed out of memory). Each earlier
    /// executor of its own it can see is ended; the GPU is out of service until its memory is back.
    /// A dedicated machine counts any such use, seen or not (a container's driver pids aren't its
    /// own); a shared one only its own executors', as other programs' memory is theirs.
    pub(crate) fn foreign_at_start(self: &Arc<Self>) {
        let dedicated = matches!(self.config.host.mode, HostMode::Dedicated);
        let mut found = BTreeMap::new();
        // The executors it ended, by GPU: their exits are what it waits for.
        let mut holders: Vec<(usize, Exact)> = vec![];
        for (d, device) in self.devices.iter().enumerate() {
            let Ok(reading) = platform::gpu::Device::open(&device.entry).and_then(|gpu| gpu.read()) else { continue };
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
            if let Some(ephemeral) = self.config.ephemeral_root.as_deref() {
                own_roots.push(ephemeral);
            }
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
            return;
        }
        *self.foreign.lock().unwrap() = found;
        for (d, (why, _)) in self.out_of_service() {
            tracing::warn!("GPU {} out of service: {why}", self.index(d));
        }
        self.notes.note(serde_json::json!({"event": "gpu_foreign", "gpus": self.out_reasons()}));
        self.refresh_out();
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
            let mut back = Vec::new();
            let mut foreign = pool.foreign.lock().unwrap();
            for (d, used) in readings {
                match used {
                    Some(u) if u <= IDLE_USE => {
                        foreign.remove(&d);
                        back.push(d);
                    }
                    Some(u) => {
                        // Cl-1376: when we ended an earlier executor of ours and GPU used bytes
                        // are still falling, the driver is actively releasing memory — reset the
                        // stillness clock rather than failing waiting runs at 60 s from boot.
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
                tracing::info!(target: crate::config::MACHINE, "GPU {}: the memory held at start is back; in service", pool.index(*d));
            }
            if !back.is_empty() || settled {
                pool.refresh_out();
            }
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

    /// The widest lane of GPUs in service: what a root may be given.
    pub(crate) fn serving_width(&self) -> usize {
        self.allocations.serving()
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
            !self.out_of_service().is_empty(),
        )
    }

    /// Why `lane` can't run now: a GPU of it out of service, or, unbound, wider than any lane in
    /// service. A run waiting for it fails as the machine's (`gpu_lost`), for its client to place it again.
    pub(crate) fn unservable(&self, lane: Option<std::ops::Range<usize>>, width: usize) -> Option<String> {
        let out = self.out_of_service();
        let settled: Vec<usize> = out.iter().filter(|(_, (_, settled))| *settled).map(|(d, _)| *d).collect();
        if settled.is_empty() {
            return None;
        }
        let blocked = match lane {
            Some(lane) => lane.clone().any(|d| settled.contains(&d)),
            None => {
                let serving = (0..self.devices.len()).collect::<Vec<_>>();
                let widest = serving.split(|d| settled.contains(d)).map(<[usize]>::len).max().unwrap_or(0);
                width > widest
            }
        };
        blocked.then(|| {
            let why: Vec<String> = settled.iter().map(|d| format!("GPU {}: {}", self.index(*d), out[d].0)).collect();
            let gpus = if width == 1 { "a working GPU".to_owned() } else { format!("{width} working GPUs side by side") };
            format!("This machine doesn't have {gpus} for this run ({}).", why.join("; "))
        })
    }

    /// Immediately `SIGKILL` every active GPU executor and supervised `cozy-runtime` daemon
    /// without blocking on `wait`/`reap`, and fail all in-flight GPU runs (`cl-1435`).
    ///
    /// Invoked by the NVML-wedge watchdog after 60 s of continuous driver unresponsiveness so a
    /// livelocked CUDA/VMM job releases the NVIDIA kernel driver (`os_acquire_rwlock_read`).
    pub(crate) fn kill_all_gpu_processes_nonblocking(&self, reason: &str) -> usize {
        let mut killed_pids = std::collections::BTreeSet::new();
        let tenant_handles: Vec<(u32, Exact)> = {
            let tenants = self.tenants.lock().unwrap_or_else(|e| e.into_inner());
            tenants
                .iter()
                .filter_map(|(&pid, tenant)| Some((pid, tenant.exact.try_clone().ok()?)))
                .collect()
        };
        for (pid, exact) in tenant_handles {
            match exact.kill() {
                Ok(()) => {
                    killed_pids.insert(pid);
                }
                Err(err) => {
                    tracing::warn!(pid, "failed to SIGKILL GPU tenant during driver wedge: {err}");
                }
            }
        }
        let active_runs: Vec<RunKey> = {
            let lanes = self.lanes.lock().unwrap_or_else(|e| e.into_inner());
            lanes.keys().cloned().collect()
        };
        if let Some(engine) = self.engine.get().and_then(Weak::upgrade) {
            for key in active_runs {
                engine.fault_key(&key, Failure::machine("gpu_driver_wedged", reason.to_owned()));
            }
        }
        killed_pids.len()
    }

    fn faulted(&self, fault: &platform::gpu::Fault) {
        let uuid = |entry: &str| memory::row(entry, &self.config.inventory).map(|row| row.device_uuid.clone());
        let Some(device) = self.devices.iter().position(|d| {
            d.entry == fault.index.to_string() || d.entry == fault.uuid || uuid(&d.entry).as_deref() == Some(&fault.uuid)
        }) else {
            return; // not a GPU of this machine
        };
        if !fault.fails_work() {
            self.unreported.lock().unwrap().push((device, fault.to_string()));
            return tracing::info!("{fault}");
        }
        // RB-2: context-local Xids (13/31/43) carry no PID from NVML; do NOT blindly collateral-kill
        // every co-resident run on this GPU — per-process sticky CUDA errors attribute the faulting
        // process cleanly while healthy co-tenants / desktop apps remain undisturbed.
        if fault.is_context_local() {
            tracing::warn!(
                device,
                "{fault}: context-local Xid observed; relying on per-process CUDA fault attribution instead of failing co-resident runs"
            );
            self.unreported.lock().unwrap().push((device, fault.to_string()));
            return;
        }
        // RB-2: hardware-fatal Xids (`GpuLost`, 48, 79, 95, 119, 120) take the GPU `out_of_service`
        // immediately so `machine show` reports it, dispatch & `load_ahead` stop placing work on it,
        // and idle executors on that GPU are ended.
        if fault.is_hardware_fatal() {
            let reason = fault.to_string();
            tracing::error!(device, "{reason}: marking GPU out of service and ending idle executors");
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
            // End idle executors whose lane touches `device`.
            let idle_keys: Vec<SessionKey> = self
                .sessions
                .lock()
                .unwrap()
                .iter()
                .filter(|(_, s)| s.lane().contains(&device))
                .map(|(k, _)| k.clone())
                .collect();
            for key in idle_keys {
                self.end_session(&key);
            }
        }
        let runs: Vec<RunKey> = self.lanes.lock().unwrap().iter()
            .filter(|(_, lane)| lane.contains(&device)).map(|(key, _)| key.clone()).collect();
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
            false => drop(sets.insert(actor.into(), members)),
        }
    }
    /// `actor`'s warm set without the members of removed `generations`.
    pub(crate) fn drop_members(&self, actor: &str, generations: &std::collections::BTreeSet<String>) {
        let mut kept = self.warm_set(actor);
        let before = kept.len();
        kept.retain(|member| !generations.contains(&member.held.record.identity));
        if kept.len() != before {
            self.set_members(actor, kept);
        }
    }
    /// A removed generation leaves memory now: each idle executor of it ends while its lane's
    /// call slots are free, then its import-only parent once childless, then the GPU weights no
    /// installed generation read. One in a call ends with the call's tenancy, as any idle
    /// executor does.
    pub(crate) fn end_generation(&self, identity: &str) {
        self.end_idle_of(|generation| generation == identity);
    }
    /// This computer's machine idle a while: every idle executor outside the warm sets ends, so
    /// its CUDA context and memory go back with its process. A member's executor stays (it yields
    /// under memory pressure as ever). Import-only parents (host memory, no GPU) stay the whole
    /// idle window (`release_parents`, or the exit), so a package used in the last quarter hour
    /// forks without importing.
    pub(crate) fn release_idle(&self) {
        let members: std::collections::BTreeSet<String> = self.members.lock().unwrap().values().flatten()
            .filter(|member| member.level >= Level::Host)
            .filter_map(|member| member.plan.as_ref().map(|plan| plan.construction.clone())).collect();
        self.end_idle_executors(|session| !session.loaded.keys().any(|construction| members.contains(construction)));
    }
    /// A warm set keeps something in memory here (a member at `imported` or above that binds a
    /// model), so this computer's machine stays up for it instead of exiting idle.
    pub(crate) fn keeps_warm(&self) -> bool {
        self.members.lock().unwrap().values().flatten().any(|member| member.level >= Level::Imported && member.plan.is_some())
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
        self.end_idle_executors(|session| {
            which(&session.generation)
                || session
                    .loaded_apps
                    .values()
                    .any(|(generation, _)| which(generation))
        });
    }
    /// Each idle executor's processes, its leader first, and when it last came back idle, least
    /// recently used first: what a full disk may end to let the models they hold open go
    /// (`Service::room_for`).
    pub(crate) fn idle_executors(&self) -> Vec<(Vec<u32>, Instant)> {
        let each = |s: &Session| {
            let mut pids = vec![s.executor.birth.pid];
            for birth in executor_births(&s.executor.birth) {
                if !pids.contains(&birth.pid) {
                    pids.push(birth.pid);
                }
            }
            (pids, s.used)
        };
        let mut idle: Vec<(Vec<u32>, Instant)> = self.sessions.lock().unwrap().values().map(each).collect();
        idle.extend(self.deviceless.lock().unwrap().iter().map(each));
        idle.sort_by_key(|(_, used)| *used);
        idle
    }
    /// Each executor that lets an idle construction go (`release`), with the models its calls run on and each idle
    /// construction's, by their headers' digests (a view's, its base's): what its holds in the store are for (tfs-303). An
    /// idle one is listed too: one taken for a call as it is ended lets go instead (e2e 44063971753).
    pub(crate) fn executor_models(&self) -> BTreeMap<u32, LoadedModels> {
        let header = |manifest: &String| match crate::storage::view(manifest) {
            Some(view) => view.recipe.base.trim_start_matches("sha256:").to_owned(),
            None => manifest.trim_start_matches("sha256:").to_owned(),
        };
        let models = self.models.lock().unwrap();
        (models.iter())
            .filter(|(_, entry)| entry.line.is_some() || !entry.extra_lines.is_empty())
            .map(|(pid, entry)| {
                let (live, idle): (Vec<_>, Vec<_>) = entry.constructions.iter().partition(|(c, _)| entry.live.contains_key(*c));
                let live = live.into_iter().flat_map(|(_, manifests)| manifests.iter().map(header)).collect();
                let idle = idle.into_iter().map(|(c, manifests)| (c.clone(), manifests.iter().map(header).collect())).collect();
                (*pid, LoadedModels { live, idle })
            })
            .filter(|(_, busy)| !busy.idle.is_empty())
            .collect()
    }
    pub(crate) fn set_store_writer(&self, writer: crate::storage::SharedStoreWriter) { *self.store_writer.lock().unwrap() = Some(writer); }
    fn store_writer(&self) -> Option<crate::storage::SharedStoreWriter> { self.store_writer.lock().unwrap().clone() }

    pub(crate) fn active_worker_leases(&self) -> std::collections::BTreeSet<String> {
        let mut out = std::collections::BTreeSet::new();
        for e in self.models.lock().unwrap().values() {
            out.extend(e.hello_leases.iter().chain(e.construction_leases.values().flatten()).cloned());
        }
        for s in self.sessions.lock().unwrap().values() { out.extend(s.executor.hello.active_leases.iter().cloned()); }
        for s in self.deviceless.lock().unwrap().iter() { out.extend(s.executor.hello.active_leases.iter().cloned()); }
        out
    }

    fn acquire_store_lease(&self, selections: &[(String, Vec<String>)], worker_id: String) -> io::Result<StoreLeaseGuard> {
        let Some(writer) = self.store_writer() else { return Ok(StoreLeaseGuard { writer: None, leases: Vec::new() }) };
        let digests = crate::storage::lease_digests_for(&self.store, selections);
        if digests.is_empty() { return Ok(StoreLeaseGuard { writer: None, leases: Vec::new() }); }
        let id = writer.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
            .acquire_lease(digests, worker_id).map_err(crate::storage::io_error)?;
        Ok(StoreLeaseGuard { writer: Some(writer), leases: vec![id] })
    }

    /// Tells executor `pid` its idle constructions `which` go, their models' holds with them (tfs-303): its next call on one
    /// loads it anew. False when it can't be told, or one is running a call now.
    pub(crate) fn release_constructions(&self, pid: u32, which: &[String]) -> bool {
        let mut released_leases = Vec::new();
        {
            let mut models = self.models.lock().unwrap();
            let Some(entry) = models.get_mut(&pid) else { return false };
            if which.iter().any(|c| entry.live.contains_key(c)) {
                return false;
            }
            let mut sent_any = false;
            if let Some(line) = &entry.line {
                sent_any |= line.send(&Command::Release(executor_api::Release {
                    constructions: which.to_vec(),
                }));
            }
            for line in entry.extra_lines.values() {
                sent_any |= line.send(&Command::Release(executor_api::Release {
                    constructions: which.to_vec(),
                }));
            }
            if !sent_any {
                return false;
            }
            for construction in which {
                entry.constructions.remove(construction);
                if let Some(leases) = entry.construction_leases.remove(construction) {
                    released_leases.extend(leases);
                }
                for lane_map in entry.lane_constructions.values_mut() {
                    lane_map.remove(construction);
                }
            }
        }
        if let Some(w) = self.store_writer() { release_store_leases(&w, &released_leases); }
        // Drop `self.models` before locking `self.levels` and `self.leaders` (preserves lock order).
        self.levels.lock().unwrap().retain(|key, entry| {
            !(entry.owner.pid == pid && which.iter().any(|c| c == &key.construction))
        });
        if let Some(leader) = self.leaders.lock().unwrap().get_mut(&pid) {
            for construction in which {
                leader.constructions.remove(construction);
            }
        }
        for leader in self
            .lane_leaders
            .lock()
            .unwrap()
            .values_mut()
            .filter(|leader| leader.birth.pid == pid)
        {
            for construction in which {
                leader.constructions.remove(construction);
            }
        }
        true
    }
    /// What `session` loaded and its executor let go since (`release`) is no longer loaded: its next call loads it again.
    fn released(&self, session: &mut Session) {
        let pid = session.executor.birth.pid;
        let Some(kept) = self
            .models
            .lock()
            .unwrap()
            .get(&pid)
            .filter(|entry| entry.line.is_some() || !entry.extra_lines.is_empty())
            .map(|entry| entry.constructions.clone())
        else {
            return;
        };
        let removed: Vec<ConstructionLaneKey> = session
            .loaded
            .keys()
            .filter(|construction| !kept.contains_key(*construction))
            .map(|construction| ConstructionLaneKey::new(construction, session.start))
            .collect();
        session.loaded.retain(|construction, _| kept.contains_key(construction));
        session.loaded_apps.retain(|construction, _| kept.contains_key(construction));
        session.loaded_manifests.retain(|construction, _| kept.contains_key(construction));
        if !removed.is_empty() {
            let mut levels = self.levels.lock().unwrap();
            for key in &removed {
                if levels.get(key).is_some_and(|entry| entry.owner == session.executor.birth) {
                    levels.remove(key);
                }
            }
        }
        if let Some(leader) = self.leaders.lock().unwrap().get_mut(&pid) {
            leader.constructions.retain(|construction| kept.contains_key(construction));
        }
        let lane_key = SessionKey::new(&session.env, session.start);
        if let Some(leader) = self.lane_leaders.lock().unwrap().get_mut(&lane_key) {
            leader.constructions.retain(|construction| kept.contains_key(construction));
        }
    }
    /// Construction `construction` of executor `pid` runs a call until the guard drops: it isn't let go meanwhile. Its first call
    /// and its last one's end move what a download may take (`reclaim::frees`): a measure is asked, never waited for.
    fn live(&self, pid: u32, construction: &str) -> Live {
        let first = self.models.lock().unwrap().get_mut(&pid).is_some_and(|entry| {
            let count = entry.live.entry(construction.to_owned()).or_default();
            *count += 1;
            *count == 1
        });
        if first {
            crate::reclaim::ask_reclaimable();
        }
        Live(Arc::downgrade(&self.models), pid, construction.to_owned())
    }
    /// An executor came back idle or was taken for work: the idle set is watched anew for exits, and what a download may take is
    /// asked to be measured again (`reclaim::ask_reclaimable`, cl-1235), so Status's figure moves with it rather than at the next
    /// sweep; the caller never waits for it.
    fn idle_changed(&self) {
        self.exits.get().into_iter().for_each(Exits::changed);
        crate::reclaim::ask_reclaimable();
    }
    /// Ends the idle executor of process `pid` and waits, as long as `EXIT_WAIT`, for every process of it to exit: what
    /// they hold open goes only then (pod-session 43861913736: H3's group ended, its model still held a moment later, and
    /// the install was refused). Whether one was.
    pub(crate) fn end_idle_executor(&self, pid: u32) -> bool {
        let of = |s: &Session| (s.executor.birth.pid == pid).then(|| session_exit_births(s));
        let births = self.sessions.lock().unwrap().values().find_map(of);
        let births = births.or_else(|| self.deviceless.lock().unwrap().iter().find_map(of)).unwrap_or_default();
        let key = self.sessions.lock().unwrap().iter().find(|(_, s)| s.executor.birth.pid == pid).map(|(key, s)| (key.clone(), s.start, s.degree));
        let ended = match key {
            Some((key, start, degree)) => {
                let Some(permit) = self.allocations.upkeep(start..start + degree as usize) else {
                    return false;
                };
                let ended = self.end_session(&key);
                drop(permit);
                ended
            }
            None => self.end_idle_deviceless(|s| s.executor.birth.pid == pid),
        };
        if ended {
            // Wait for each ended executor process to exit while it progresses, stopping only
            // once exited or confirmed stuck in the kernel (cl-1376: no magic 30 s EXIT_WAIT).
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
        }
        ended
    }
    /// Every idle executor `which` names ends.
    fn end_idle_executors(&self, which: impl Fn(&Session) -> bool) {
        let lanes: Vec<(String, usize, u32)> = {
            let sessions = self.sessions.lock().unwrap();
            let idle = sessions.values().filter(|s| which(s));
            idle.map(|s| (s.env.clone(), s.start, s.degree)).collect()
        };
        for (plan, start, degree) in lanes {
            let Some(permit) = self.allocations.upkeep(start..start + degree as usize) else {
                continue;
            };
            self.end_session(&SessionKey::new(&plan, start));
            drop(permit);
        }
        while self.end_idle_deviceless(&which) {}
    }
    /// One pass over `actor`'s warm set: each member is brought as far toward its level as
    /// it can. It keeps the reason when it stops short.
    pub(crate) fn keep(self: &Arc<Self>, engine: &Arc<Engine>, actor: &str) {
        self.keep_with(engine, actor, None);
    }

    pub(crate) fn keep_preparing(self: &Arc<Self>, engine: &Arc<Engine>, actor: &str, preparation: &Stoppable) {
        self.keep_with(engine, actor, Some(preparation));
    }

    fn keep_with(self: &Arc<Self>, engine: &Arc<Engine>, actor: &str, preparation: Option<&Stoppable>) {
        let _pass = self.keeping.lock().unwrap();
        for member in self.warm_set(actor) {
            if preparation.is_some_and(|preparation| preparation.stop.is_cancelled()) {
                if member.payload.is_some() { *member.prepared.lock().unwrap() = Some(false); }
                *member.held_back.lock().unwrap() = "its warm preparation was canceled";
                continue;
            }
            // From `downloaded` up, all its calls may read comes behind every call's.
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
    /// Every warm set's pass, off the caller's thread: after a call ends, when room may
    /// have come back for a member a request pushed down.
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
    /// A member's executor loaded on the lane a call of it is placed on (`place`), once that
    /// lane's call slots are free: empty once it is, else why not.
    fn load_member(self: &Arc<Self>, engine: &Arc<Engine>, member: &Member, plan: &Plan, preparation: Option<&Stoppable>) -> &'static str {
        let (held, level) = (&member.held, member.level);
        if member.payload.is_some() {
            if let Some(ready) = *member.prepared.lock().unwrap() {
                return if !ready { "its program was held back; explicitly warm again to retry" }
                    else if self.level(&plan.construction).is_some_and(|holds| holds >= level) { "" }
                    else { "its prepared program may have retired; explicitly warm again to prepare" };
            }
        } else if self.level(&plan.construction).is_some_and(|holds| holds >= level) {
            return "";
        }
        let Some((start, mut permit)) = self.place_with_executor(
            plan,
            (None, None),
            None,
            held.record.native_executor.as_ref(),
            &mut vec![None; self.width()],
        ) else {
            return "a request holds the GPU; it loads when that ends";
        };
        // A request queued for the GPU goes first; the member comes back after it.
        if gpu_request_queued(engine, None) {
            return "a request is queued; it loads after";
        }
        let mut result = self.prewarm_with_permit(
            engine,
            held,
            plan.clone(),
            start,
            member.fetch.clone(),
            preparation,
            Some(&mut permit),
        );
        if preparation.is_some_and(|preparation| preparation.stop.is_cancelled()) {
            if member.payload.is_some() { *member.prepared.lock().unwrap() = Some(false); }
            return "its warm preparation was canceled";
        }
        if let (Ok("loaded" | "already loaded"), Level::Gpu | Level::Host) = (&result, level) {
            result = self.map_member(engine, plan, start, member, preparation, &[], false);
        }
        match result {
            Ok("loaded" | "already loaded" | "mapped") => "",
            Ok(held_back) => held_back,
            Err(error) => {
                tracing::warn!("warm set: loading {}: {error}", plan.construction);
                "its load failed (the machine's log says why)"
            }
        }
    }
    /// Warming a loaded member: its executor, on the lane from `start`, loads its models at
    /// `level` (`gpu`, or `host` in RAM; Runtime places them), its on-demand ones `build` names built
    /// first (cl-1123): "mapped", or why not.
    fn map_member(&self, engine: &Arc<Engine>, plan: &Plan, start: usize, member: &Member,
        preparation: Option<&Stoppable>, build: &[String], force: bool) -> io::Result<&'static str> {
        let level = member.level;
        let key = ConstructionLaneKey::new(&plan.construction, start);
        let holds = self.levels.lock().unwrap().get(&key).map(|entry| entry.level);
        if !force && holds == Some(level) && member.payload.is_none() && build.is_empty() {
            return Ok("mapped");
        }
        let Some(mut session) = self.sessions.lock().unwrap().remove(&SessionKey::new(&plan.executor, start)) else {
            return Ok("its executor ended");
        };
        self.idle_changed();
        let _live = self.live(session.executor.birth.pid, &plan.construction);
        self.released(&mut session);
        if !session.loaded.contains_key(&plan.construction) {
            self.keep_idle(engine, session)?;
            return Ok("its executor no longer holds it");
        }
        if member.payload.is_some() {
            // Runtime 0.35 records a package's loop at its first call (author.denoise_loop);
            // no executor prepares a program from a warm payload.
            *member.prepared.lock().unwrap() = Some(false);
            self.keep_idle(engine, session)?;
            return Ok("its executor does not prepare programs from a warm payload");
        }
        let request_id = preparation.map(|p| p.id().to_owned())
            .unwrap_or_else(|| format!("warm:{}:{}", plan.id, session.executor.birth.pid));
        let cancel = session.executor.cancellation();
        cancel.serve(&request_id);
        let halt = preparation.map(|preparation| {
            let (cancel, id) = (cancel.clone(), request_id.clone());
            preparation.during(move || cancel.cancel(&id))
        });
        // A warm declaration gets one attempt even when its factory refuses or the process
        // dies. Repeating a keeper pass must never create a capture/OOM/crash loop.
        if member.payload.is_some() { *member.prepared.lock().unwrap() = Some(false); }
        let mut callbacks = Callbacks {
            engine, pool: self, id: preparation.map_or("", Stoppable::id), seen: Default::default(),
            generation: &member.held.record, spool: None, caller: None, calls: None,
            host: self.host.as_deref(),
            reported_busy_without_progress: false,
        };
        let reply = session.executor.command(
            &Command::Map(Map {
                construction: plan.construction.clone(),
                level: if level == Level::Gpu { executor_api::Level::Gpu } else { executor_api::Level::Ram },
                request_id: if member.payload.is_some() { request_id } else { String::new() },
                entrypoint: plan.entrypoint.clone(),
                payload: member.payload.as_ref().map(|payload| executor_api::Json(
                    serde_json::from_str(payload.get()).expect("validated warm payload"))),
                build: build.to_vec(),
            }),
            &mut callbacks,
        );
        let cuda_poisoned = reply.as_ref().is_ok_and(is_reply_cuda_poisoned);
        let usable = reply.as_ref().is_ok_and(|reply|
            reply.poisoned.is_empty() && !cuda_poisoned && (member.payload.is_none() || reply.quiescent));
        let ready = member.payload.is_some() && usable
            && reply.as_ref().is_ok_and(|reply| reply.ok && reply.prepared == Some(true));
        if let Ok(ref map_reply) = reply {
            if map_reply.ok {
                if let Some(snapshot) = map_reply.resident_models.as_deref() {
                    self.reconcile_resident_models(&mut session, snapshot);
                }
                session.built.extend(build.iter().map(|parameter| format!("{}#{parameter}", plan.construction)));
            }
        }
        if member.payload.is_some() {
            *member.prepared.lock().unwrap() = Some(ready && usable);
        }
        // Join any cloned delivery before publishing the session idle for a later request.
        cancel.disable();
        drop(halt);
        if usable {
            let lane_attached = session.executor.is_lane_attached();
            let birth = session.executor.birth.clone();
            let births = session_exit_births(&session);
            if let Err(error) = self.keep_idle(engine, session) {
                self.await_non_daemon_exits(engine, &births);
                self.retire_lane_session(&plan.executor, start, &birth, lane_attached);
                return Err(error);
            }
        } else {
            // A command with no proven completion never returns its GPU permit while its
            // exact executor might still execute. retire_canceled joins every rank's exit.
            self.retire_canceled(engine, preparation.map_or("warm", Stoppable::id), session);
        }
        let reply = reply?;
        if !reply.ok {
            tracing::warn!("warm set: mapping {}: {} {}", plan.construction, reply.code, reply.detail);
            return Ok("its warm preparation failed (the machine's log says why)");
        }
        if !usable {
            return Ok("its preparation did not prove GPU completion; the executor ended");
        }
        if member.payload.is_some() && reply.prepared != Some(true) {
            return Ok("its program was held back; explicitly warm again to retry");
        }
        Ok("mapped")
    }
    /// What each of `actor`'s members holds now, and why that is lower than it asked.
    pub(crate) fn members(&self, actor: &str) -> Vec<(Level, &'static str)> {
        let holds = |member: &Arc<Member>| {
            let (holds, held_back) = (self.holding(member), *member.held_back.lock().unwrap());
            match (holds < member.level, holds, held_back) {
                (false, ..) => (holds, ""),
                (true, _, "") => (holds, "a request took its room; it returns when room does"),
                (true, ..) => (holds, held_back),
            }
        };
        self.warm_set(actor).iter().map(holds).collect()
    }
    /// Last explicit factory outcomes, not reservations or current graph-validity claims.
    pub(crate) fn prepared_members(&self, actor: &str) -> Vec<Option<bool>> {
        self.warm_set(actor).iter().map(|member| *member.prepared.lock().unwrap()).collect()
    }
    fn warm_set(&self, actor: &str) -> Vec<Arc<Member>> {
        let sets = self.members.lock().unwrap();
        sets.get(actor).cloned().unwrap_or_default()
    }
    fn holding(&self, member: &Member) -> Level {
        let executor = member.plan.as_ref().and_then(|plan| self.level(&plan.construction));
        let executor = if member.payload.is_some() && *member.prepared.lock().unwrap() != Some(true) {
            executor.map(|level| level.min(Level::Host))
        } else { executor };
        match (executor, &member.plan) {
            (Some(level), _) => level,
            (None, Some(plan)) if self.downloaded(plan) => Level::Downloaded,
            _ => Level::Installed,
        }
    }
    /// Keep an executor idle for its next call, noting what a loaded one holds for Status.
    /// Once the pool stopped, or a cancel killed it, it ends instead.
    fn keep_idle(&self, engine: &Arc<Engine>, session: Session) -> io::Result<Disposition> {
        self.keep_idle_with_permit(engine, session, None)
    }

    fn keep_idle_with_permit(
        &self,
        engine: &Arc<Engine>,
        mut session: Session,
        mut permit: Option<&mut Permit>,
    ) -> io::Result<Disposition> {
        // Idle, a shared executor holds no project's memo (cl-984).
        session.executor.keep_memo(self.memo.clone());
        // Merge any private project scopes sent via lookahead or direct `PrepareRequest` so
        // `close_project_namespace` always closes idle sessions that prepared private work
        // (`cl-1416` / RB-3).
        for scope in session.executor.touched_projects() {
            session.touched_projects.insert(scope);
        }
        let key = SessionKey::new(&session.env, session.start);
        let killed = !session.executor.idle() || session.executor.abandoned_lookahead();
        if session.degree == 0 {
            let mut idle = self.deviceless.lock().unwrap();
            if !killed && !self.stopped.load(Ordering::Acquire) {
                idle.push(session);
                drop(idle);
                self.idle_changed();
                return Ok(Disposition::Cached);
            }
            drop(idle);
            let births = executor_births(&session.executor.birth);
            let (plan, start) = (session.env.clone(), session.start);
            let _retained_lease = session.retained_host_lease.take();
            session.executor.terminate()?;
            drop(_retained_lease);
            self.retire_returned(&plan, start, &births);
            return Ok(Disposition::ProvenEnded(births));
        }
        let mut session = session;
        // Sync any constructions released mid-call before locking `self.sessions` so they are
        // never resurrected into `self.levels`.
        self.released(&mut session);
        loop {
            let mut sessions = self.sessions.lock().unwrap();
            let dead = !session.executor.is_alive();
            if killed || dead || self.stopped.load(Ordering::Acquire) {
                drop(sessions);
                let (plan, start) = (session.env.clone(), session.start);
                let lane_attached = session.executor.is_lane_attached();
                let birth = session.executor.birth.clone();
                let births = session_exit_births(&session);
                let _retained_lease = session.retained_host_lease.take();
                let term = self.terminate_session_executor(
                    session.executor,
                    &format!("ending uncacheable lane {key}"),
                );
                drop(_retained_lease);
                self.retire_lane_session(&plan, start, &birth, lane_attached);
                term?;
                return Ok(Disposition::ProvenEnded(births));
            }
            if let Some(mut replaced) = sessions.remove(&key) {
                drop(sessions);
                let replaced_attached = replaced.executor.is_lane_attached();
                let replaced_birth = replaced.executor.birth.clone();
                let births = session_exit_births(&replaced);
                let (plan, start) = (replaced.env.clone(), replaced.start);
                let _replaced_lease = replaced.retained_host_lease.take();
                if let Err(error) = self.terminate_session_executor(
                    replaced.executor,
                    &format!("ending replaced executor {key}"),
                ) {
                    tracing::warn!("ending replaced executor {key}: {error}");
                }
                drop(_replaced_lease);
                self.await_non_daemon_exits(engine, &births);
                self.retire_lane_session(&plan, start, &replaced_birth, replaced_attached);
                continue;
            }
            session.used = Instant::now();
            // Account for any retained host-RAM caches (standalone `cozy-llama` or Strassen
            // `Level::Host` constructions) atomically in `HostRamBudget` until this idle
            // session is reused, evicted, or reaped (`S2`).
            let retained_host_bytes = session.retained_host_ram_bytes();
            let is_llm_session = session.llm_host_bytes > 0;
            if let Some(permit) = permit.as_deref_mut() {
                if let Some(existing) = session.retained_host_lease.take() {
                    permit.absorb_session_lease(existing);
                }
                session.retained_host_lease =
                    permit.transfer_to_retained_session_lease(retained_host_bytes, is_llm_session);
            } else if retained_host_bytes == 0 {
                session.retained_host_lease = None;
            } else if let Some(existing) = session.retained_host_lease.as_mut() {
                let _ = existing.resize_up_to_or_force_sole(retained_host_bytes, is_llm_session);
            } else if is_llm_session {
                session.retained_host_lease = Some(
                    self.host_budget
                        .try_grant_exact(retained_host_bytes, true)
                        .unwrap_or_else(|| self.host_budget.grant_up_to(retained_host_bytes)),
                );
            } else {
                let grant = self.host_budget.grant_up_to(retained_host_bytes);
                session.retained_host_lease = (grant.granted_bytes() > 0).then_some(grant);
            }
            let fallback_app = (session.generation.clone(), session.application.clone());
            let width = (session.degree as usize).max(1);
            let mut levels = self.levels.lock().unwrap();
            for (construction, level) in &session.loaded {
                let entry_key = ConstructionLaneKey::new(construction, session.start);
                if *level < Level::Host {
                    if levels.get(&entry_key).is_some_and(|e| e.owner == session.executor.birth) {
                        levels.remove(&entry_key);
                    }
                    continue;
                }
                let app = session
                    .loaded_apps
                    .get(construction)
                    .cloned()
                    .unwrap_or_else(|| fallback_app.clone());
                let manifests = session
                    .loaded_manifests
                    .get(construction)
                    .cloned()
                    .unwrap_or_default();
                levels.insert(
                    entry_key,
                    ResidentLevel {
                        app,
                        level: *level,
                        owner: session.executor.birth.clone(),
                        width,
                        manifests,
                    },
                );
            }
            drop(levels);
            sessions.insert(key, session);
            drop(sessions);
            self.idle_changed();
            return Ok(Disposition::Cached);
        }
    }

    /// A canceled invocation leaves no reusable GPU session. For a standalone process, kills its
    /// exact owning process and waits for exit; for a `lane_attached` handle on a living shared
    /// node-wide daemon, closes ONLY the lane socket and cleans up lane-scoped `levels` /
    /// `lane_leaders` immediately without waiting for the shared daemon OS process to exit.
    fn retire_canceled(&self, engine: &Arc<Engine>, id: &str, mut session: Session) -> Disposition {
        let lane = session.lane();
        let lane_attached = session.executor.is_lane_attached();
        let birth = session.executor.birth.clone();
        let births = session_exit_births(&session);
        let (plan, start, began) = (session.env.clone(), session.start, Instant::now());
        let _retained_lease = session.retained_host_lease.take();
        let before = self.free(&lane);
        let ended = self.terminate_session_executor(
            session.executor,
            &format!("retiring canceled run {id} on GPU {lane:?}"),
        );
        drop(_retained_lease);
        self.await_non_daemon_exits(engine, &births);
        self.retire_lane_session(&plan, start, &birth, lane_attached);
        self.notes.note(serde_json::json!({"event": "canceled_executor_exit", "request": id,
            "plan": plan, "free_before": before, "free_after": self.free(&lane),
            "exit_ms": began.elapsed().as_secs_f64() * 1e3,
            "lane_attached": lane_attached,
            "terminate_error": ended.err().map(|error| error.to_string())}));
        Disposition::ProvenEnded(births)
    }
    fn retire_returned(&self, plan: &str, start: usize, births: &[Birth]) {
        self.retire(plan, start, births);
    }

    fn retire_lane_session(&self, env: &str, start: usize, birth: &Birth, _lane_attached: bool) {
        let lane_key = SessionKey::new(env, start);
        self.lane_leaders.lock().unwrap().remove(&lane_key);
        self.retire(env, start, std::slice::from_ref(birth));
    }

    fn terminate_session_executor(
        &self,
        executor: DeviceExecutor,
        _context: &str,
    ) -> io::Result<device_executor::Ended> {
        executor.terminate()
    }

    fn await_non_daemon_exits(&self, engine: &Arc<Engine>, births: &[Birth]) {
        if !births.is_empty() {
            await_executor_exit(engine, births);
        }
    }

    /// Complete the old call's bookkeeping before publishing, using its explicit return fact.
    /// In particular a Cached executor may already be running for another family member.
    fn finish_returned(
        &self, engine: &Arc<Engine>, id: &str, plan: &str, start: usize,
        disposition: &Disposition,
    ) -> io::Result<()> {
        let mut settled = disposition;
        while let Disposition::SidecarError { inner, .. } = settled {
            settled = inner;
        }
        match settled {
            Disposition::Cached => (),
            Disposition::ProvenEnded(births) => {
                if !births.is_empty() {
                    self.retire_returned(plan, start, births);
                }
            }
            Disposition::SidecarError { .. } => unreachable!(),
            Disposition::Unknown(owned) => {
                // Registration may have failed before persisting these owned processes.
                // A second journal error cannot authorize releasing their live lane.
                let record = engine.get(id);
                let mut births = owned.clone();
                if let Ok(record) = &record {
                    if let Some(pending) = &record.pending_completion {
                        births.extend(pending.processes.iter().cloned());
                    }
                    if births.is_empty() {
                        births.extend(record.process.iter().flat_map(executor_births));
                    }
                }
                if !births.is_empty() {
                    await_executor_exit(engine, &births);
                    self.retire_returned(plan, start, &births);
                }
                record?;
            }
        }
        // A journal error here cannot turn a known cache handoff into an unknown teardown.
        engine.finish_pending(id)
    }

    /// Whether the store holds the structure of every model `plan` binds.
    pub(crate) fn holds(&self, plan: &Plan) -> bool {
        plan.selections().iter().all(|selected| crate::storage::held(&self.store, &selected.manifest).is_ok())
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
    /// Every idle executor's exit handle, for [`Exits`].
    fn idle_handles(&self) -> Vec<std::fs::File> {
        let mut handles: Vec<_> = self.sessions.lock().unwrap().values().filter_map(|s| s.executor.observer_pidfd().ok()).collect();
        handles.extend(self.deviceless.lock().unwrap().iter().filter_map(|s| s.executor.observer_pidfd().ok()));
        handles
    }
    /// Idle executors that exited leave the pool, and their processes are reaped as they go.
    fn reap(&self) {
        let ended = |s: &Session| s.executor.birth.ended().unwrap_or(false);
        drop(self.deviceless.lock().unwrap().extract_if(.., |s| ended(s)).collect::<Vec<_>>());
        let gone: Vec<Session> = {
            let mut sessions = self.sessions.lock().unwrap();
            let keys: Vec<SessionKey> = sessions.iter().filter(|(_, s)| ended(s)).map(|(key, _)| key.clone()).collect();
            keys.iter().filter_map(|key| sessions.remove(key)).collect()
        };
        for session in gone {
            let births = executor_births(&session.executor.birth);
            self.retire_returned(&session.env, session.start, &births);
        }
        let gone: Vec<_> = self.tenants.lock().unwrap().values().filter(|t| t.exact.ended())
            .map(|t| (t.plan.clone(), t.start, t.exact.birth().clone())).collect();
        for (plan, start, birth) in gone {
            self.retire_returned(&plan, start, &[birth]);
        }
    }
    /// A call's degree as its declaration, this machine, and `generation`'s executor set it:
    /// 0 for `accelerator=False` or a machine with no GPU, else its constructed slots' group,
    /// or the GPUs a call that constructs nothing asks for (one by default), up to what the
    /// machine and executor support. Legacy single-GPU-process native Strassen (`cozy-runtime`)
    /// binaries cap their scheduled degree to `1`; multi-lane `cozy-runtime` daemons advertising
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

    /// Conservative allowlist of `(canonical_family, entrypoint)` pairs eligible to trigger a
    /// cold-pool `Hello` capability probe before any lane has been opened. Warm daemons always
    /// read their cached `Hello::parallel_capabilities` directly for any `(family, entrypoint)`.
    fn is_cold_probe_ulysses_candidate(canonical_family: &str, entrypoint: &str) -> bool {
        match canonical_family {
            "minimax-h3" => matches!(
                entrypoint,
                "generate"
                    | "fl2va_segment"
                    | "ref2va_segment"
                    | "edit"
                    | "retake"
                    | "regenerate_shot"
                    | "orbit"
            ),
            "minimax-h3-image" => matches!(entrypoint, "generate" | "edit"),
            "ltx25" => matches!(entrypoint, "generate" | "retake"),
            "kandinsky-6" => entrypoint == "generate",
            _ => false,
        }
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
                Seal::prepare(&self.root, &self.incarnation, "option-b-probe", "")?;
            seal.group = false;
            seal.tensorfs_home = Some(self.store.root().to_path_buf());
            seal.ephemeral_tmp = self.ephemeral_tmp()?;
            let (environment, sidecar_dir) = self.executor_environment_with_sidecars();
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
                llm_bin: self.config.llm_bin.clone(),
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
                    "Option B cozy-runtime Hello capability probe failed; capping to degree=1"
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
        allow_probe: bool,
    ) -> Option<Vec<u32>> {
        if self.devices.len() <= 1 || self.stopped.load(Ordering::Acquire) {
            return None;
        }
        let leaf = package.rsplit('/').next().unwrap_or(package);
        let canonical_family = match leaf {
            "ltx-2.5" => "ltx25",
            other => other,
        };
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
        let effective_probe =
            allow_probe && Self::is_cold_probe_ulysses_candidate(canonical_family, entrypoint);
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
        if entry.get("accelerator").and_then(serde_json::Value::as_bool) != Some(false) {
            if let Some(generation_rec) = generation {
                if let Some(ep_name) = entry.get("name").and_then(serde_json::Value::as_str) {
                    if let Some(degrees) = self.runtime_parallel_degrees(
                        generation_rec.native_executor.as_ref(),
                        &generation_rec.package,
                        ep_name,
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

    /// True when `generation` can schedule multi-GPU groups (`degree > 1`) on this pool:
    /// either the executor family natively spawns follower groups (`Llm`), OR this pool has
    /// negotiated `Hello::multi_lane > 0` with a node-wide `cozy-runtime` daemon for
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
            Some(exec) if exec.supports_multi_gpu_group() => true,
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
                allow_probe,
            );
            if runtime_degrees.is_none() && has_calls {
                if let Some(calls) = entry.get("calls").and_then(serde_json::Value::as_array) {
                    for call in calls {
                        if let Some(fn_name) =
                            call.get("function").and_then(serde_json::Value::as_str)
                        {
                            if let Some(found) = self.runtime_parallel_degrees(
                                generation.native_executor.as_ref(),
                                &generation.package,
                                fn_name,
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
        let models = api::interface::models(entry).to_vec();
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
            self.runtime_parallel_degrees(native_executor, &installed.package, entrypoint, true)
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
        let (mut planned, mut sources) = (vec![], vec![]);
        for (model, (path, parameter, source_path, canonical_path, canonical_param)) in
            models.iter().zip(&slots)
        {
            if unbound.contains_key(parameter) {
                continue;
            }
            let class = model
                .get("class")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| {
                    invalid(&format!(
                        "Model slot '{path}' is missing its model class in the package metadata."
                    ))
                })?;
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
                });
                continue;
            }
            let on_demand = model.get("on_demand").and_then(serde_json::Value::as_bool) == Some(true);
            let bind = || -> io::Result<PlanSlot> {
                let mut wanted = std::collections::BTreeSet::new();
                // Explicit caller component selector (`REF:component,…`, e.g.
                // `prunaai/p-h3-image@0.2.1:prompt_upsampler`) overrides the slot's default
                // declared component name(s); otherwise use the callable's declared components.
                if let Some(explicit) = chosen.filter(|c| !c.components.is_empty()) {
                    for component in &explicit.components {
                        wanted.insert(component.clone());
                    }
                } else if let Some(declared) = model.get("components").and_then(serde_json::Value::as_array) {
                    for component in declared {
                        wanted.insert(
                            component
                                .as_str()
                                .ok_or_else(|| invalid("declared component is not a name"))?
                                .to_string(),
                        );
                    }
                } else if let Some(use_map) = model
                    .get("component_use")
                    .and_then(serde_json::Value::as_object)
                {
                    for components in use_map.values() {
                        for component in components
                            .as_array()
                            .ok_or_else(|| invalid("declared component use is not an array"))?
                        {
                            wanted.insert(
                                component
                                    .as_str()
                                    .ok_or_else(|| invalid("declared component is not a name"))?
                                    .to_string(),
                            );
                        }
                    }
                }
                let components: Vec<_> = grant
                    .components
                    .iter()
                    .filter(|c| wanted.is_empty() || wanted.contains(*c))
                    .cloned()
                    .collect();
                let missing: Vec<&str> = wanted.iter().filter(|c| !components.contains(c)).map(String::as_str).collect();
                if components.is_empty() || !missing.is_empty() {
                    let model = if grant.model.is_empty() { grant.manifest.clone() } else { grant.model.clone() };
                    return Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        format!(
                            "{path} uses {} that its model {model} does not hold (it holds {})",
                            if missing.is_empty() { "components".to_string() } else { missing.join(", ") },
                            if grant.components.is_empty() { "none".to_string() } else { grant.components.join(", ") }
                        ),
                    ));
                }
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
                    model_class: class.into(),
                    model_binding_path: path.clone(),
                    model_parameter_name: parameter.clone(),
                    components,
                    snapshot: grant.manifest.clone(),
                    tree: grant.tree.clone(),
                    release: format!("{}@{}", installed.package, installed.release),
                    package: installed.package.clone(),
                    model: format!("{}@{}", grant.model, grant.release),
                    ..Default::default()
                };
                let placeable = model.get("placeable").and_then(serde_json::Value::as_array).into_iter().flatten()
                    .map(|c| c.as_str().map(str::to_owned).ok_or_else(|| invalid("A model's placeable component entry must be a string name.")))
                    .collect::<io::Result<Vec<_>>>()?;
                if placeable.iter().any(|c| !binding.components.contains(c)) {
                    return Err(invalid(&format!("Model slot '{path}' lists a placeable component that is not in its loaded components.")));
                }
                Ok(PlanSlot {
                    binding,
                    lane: grant.lane.clone(),
                    precision: precision(&self.store, &grant.manifest),
                    selected_encoded_bytes,
                    on_demand,
                    placeable,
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
        let construction = construction(&installed.generation, application, &planned, degree)?;
        let mut identity = serde_json::json!({"construction": construction, "entrypoint": entrypoint, "slots": planned, "sources": sources});
        if !unbound.is_empty() {
            identity["unbound"] = serde_json::json!(unbound);
        }
        let id = format!("plan-{}", canonical_digest(identity)?);
        let executor_binary = canonical_strassen_binary(native_executor);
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
    fn permit(self: &Arc<Self>, root: Option<&RootKey>, family: Option<&RunKey>, devices: std::ops::Range<usize>, claims: &Claims) -> Option<Permit> {
        let token = self.allocations.call(root, family, devices, claims)?;
        Some(Permit {
            pool: self.clone(),
            host_grant: None,
            desired_host_bytes: 0,
            is_llm: false,
            active_llm: None,
            token,
        })
    }
    /// Resets transient per-pass interactive waiter state in `Allocations` (`xs-262`).
    pub(crate) fn begin_dispatch_pass(&self) {
        self.allocations.begin_dispatch_pass();
    }
    /// Physical per-GPU occupancy and out-of-service snapshot in envelope index order `0..N`
    /// for contiguous-range width estimation (`Codex §5`).
    pub(crate) fn physical_device_occupancy(
        &self,
    ) -> (Vec<(bool, bool, Option<RootKey>)>, Vec<(RunKey, std::ops::Range<usize>)>) {
        let states = self.allocations.device_states();
        let active_lanes: Vec<(RunKey, std::ops::Range<usize>)> = self
            .lanes
            .lock()
            .unwrap()
            .iter()
            .map(|(key, lane)| (key.clone(), lane.clone()))
            .collect();
        (states, active_lanes)
    }
    /// A deviceless root's allocation, `width` GPUs, held while its call runs. None for a
    /// root with no GPU work.
    pub(crate) fn root(self: &Arc<Self>, engine: &Arc<Engine>, record: &Execution, width: usize) -> Option<RootAllocation> {
        (width > 0).then(|| RootAllocation {
            hold: self.allocations.register_with_priority(
                engine.root_key(record.root_seq()),
                width,
                record.invocation.priority,
                record.accepted_at_ms,
            ),
            pool: self.clone(),
            engine: Arc::downgrade(engine),
        })
    }
    /// Whether root `root` holds GPUs whose width is still to be chosen: it never bound a lane (`Allocations::open`).
    pub(crate) fn open(&self, root: &RootKey) -> bool {
        self.allocations.open(root)
    }
    /// Root `root`'s width as the machine packs its queue now, while it is open, and about how long it waits for it
    /// (`Allocations::choose`).
    pub(crate) fn choose(&self, root: &RootKey, width: u32, wait_ms: Option<u64>) {
        self.allocations.choose(root, width as usize, wait_ms);
    }
    /// When dispatch next re-plans an open root's told GPU wait, absent events (`Allocations::told_due`).
    pub(crate) fn told_due(&self) -> Option<std::time::Instant> {
        self.allocations.told_due()
    }
    /// `Context.release_gpus()` of a root: its lane ends now; its next step queues again at
    /// its original place.
    pub(crate) fn release(&self, engine: &Engine, root: &RootKey) {
        if let Some(lane) = self.allocations.release(root) {
            self.note_gpus(engine, root, "release", lane, None);
        }
    }
    /// Yield only an idle between-step lane for source I/O. An active GPU parent keeps
    /// its registered lane so its awaited family child can enter after the source arrives.
    pub(crate) fn release_for_fetch(&self, engine: &Engine, root: &RootKey) {
        if let Some(lane) = self.allocations.release_between_steps(root) {
            self.note_gpus(engine, root, "release", lane, None);
        }
    }
    /// `root`'s lane, bound now when free; `Err(None)` while it waits, `Err(Some(why))` when its
    /// holder is a request that has ended with no thread of it left (`Engine::root_in_flight`)
    /// and still holds it: nothing will release that. A holder in teardown still has its thread,
    /// so it is waited for; a prefetch's prewarm is stopped with its owner instead. Each
    /// transition is logged on the root run as a `gpu` entry: a grant, a wait naming its current
    /// blocker, and a lane that ended for it as its younger holder's release behind it.
    pub(crate) fn root_lane(
        &self,
        engine: &Engine,
        root: &RootKey,
        claims: &mut Claims,
        affinity: &crate::scheduler::allocation::GpuAffinity,
    ) -> Result<std::ops::Range<usize>, Option<String>> {
        let (lane, yielded) = self.allocations.lane_with_affinity(root, claims, affinity);
        for (holder, lane) in yielded {
            self.note_gpus(engine, &holder, "release", lane, Some(root));
        }
        match lane {
            crate::scheduler::allocation::Lane::Held { lane, new } => {
                if new {
                    self.note_gpus(engine, root, "grant", lane.clone(), None);
                    // Its width, chosen as this call went (cl-1187): what its later calls are prepared at and its time is counted at.
                    let root_id = root.id_string();
                    if let Err(error) = crate::sealed_vault::within_scope_opt(root.scope.as_deref(), || {
                        engine.set_width(&root_id, lane.len() as u32)
                    }) {
                        tracing::warn!(%root, "its width was not kept: {error}");
                    }
                }
                Ok(lane)
            }
            crate::scheduler::allocation::Lane::Waiting { behind, blocker, new } => {
                // Ended, with no thread of it left to drop what it holds, and still holding it: an
                // attempt's slots end before its thread does, so this order rules out its teardown.
                if let crate::scheduler::allocation::Blocker::Request { root: holder_root, hint: false } = blocker {
                    let holder_id = holder_root.id_string();
                    let holder_result = crate::sealed_vault::within_scope_opt(holder_root.scope.as_deref(), || {
                        engine.get(&holder_id)
                    });
                    // If the holder's vault scope is locked, treat the holder as still tearing down
                    // rather than declaring it stuck and failing the waiting run.
                    if !holder_result
                        .as_ref()
                        .is_err_and(|err| crate::sealed_vault::downcast_locked(err).is_some())
                    {
                        let holder = holder_result.ok();
                        if holder.as_ref().is_none_or(|record| record.state.terminal())
                            && !engine.root_in_flight(&holder_root)
                            && self.allocations.holds(&holder_root)
                        {
                            let name = if holder_root.scope == root.scope {
                                holder
                                    .and_then(|record| record.submission.map(|s| s.request_id))
                                    .filter(|id| !id.is_empty())
                                    .unwrap_or_else(|| "Another render".into())
                            } else {
                                "Another render".into()
                            };
                            // Nothing else will release its lane, and no command restarts a rented Engine.
                            if let Some(lane) = self.allocations.release(&holder_root) {
                                tracing::warn!(%root, holder = %holder_root, "the GPU lane {lane:?} of {name}, which has ended, was never released: released now");
                                self.note_gpus(engine, &holder_root, "release", lane, Some(root));
                            }
                            // A call slot is a thread's, which may still be on the card: that one isn't ours to take.
                            if self.allocations.holds(&holder_root) {
                                return Err(Some(format!("{name} ended but still holds the GPU this run needs, and nothing will \
                                    free it, so this run failed instead of waiting.")));
                            }
                            return self.root_lane(engine, root, claims, affinity);
                        }
                    }
                }
                // A root not started yet just stays queued.
                let root_id = root.id_string();
                let root_running = crate::sealed_vault::within_scope_opt(root.scope.as_deref(), || {
                    engine.get(&root_id)
                })
                .is_ok_and(|record| matches!(record.state, State::Starting | State::Running));
                if new && root_running {
                    self.note_gpus(engine, root, "wait", 0..0, behind.as_ref());
                }
                Err(None)
            }
        }
    }
    /// A root's allocation changed (`grant`, `wait` behind `behind`, `release`): one `gpu`
    /// entry on its log, with its envelope GPUs and width.
    fn note_gpus(&self, engine: &Engine, root: &RootKey, state: &str, gpus: std::ops::Range<usize>, behind: Option<&RootKey>) {
        // Never leak another encrypted vault scope's request_id into this root's log.
        let behind_name = behind
            .filter(|other| other.scope == root.scope)
            .and_then(|other| {
                let id = other.id_string();
                crate::sealed_vault::within_scope_opt(other.scope.as_deref(), || engine.get(&id))
                    .ok()
                    .and_then(|record| record.submission.map(|s| s.request_id))
            })
            .unwrap_or_default();
        let width = self.allocations.width(root);
        let mut body = serde_json::json!({"gpu": {"state": state, "gpus": gpus.collect::<Vec<_>>(),
            "width": width, "behind": behind_name}});
        if let Some(left) = self.allocations.wait_ms(root).filter(|_| state == "wait") {
            body["gpu"]["left_ms"] = left.max(1).into();
        }
        let root_id = root.id_string();
        if let Err(error) = crate::sealed_vault::within_scope_opt(root.scope.as_deref(), || {
            engine.append_gpu(&root_id, &body)
        }) {
            tracing::warn!("gpu allocation entry: {error}");
        }
    }
    /// The first actual waiting GPU root may prepare on one compatible active executor, and when
    /// it targets a different not-yet-loaded model, pre-stages its local TensorFS weights into
    /// host RAM in the background once the active GPU job is stepping (`stage_queued_next`).
    /// This grants no device permit, changes no queue order and never invokes its handler.
    pub(crate) fn lookahead(self: &Arc<Self>, engine: &Arc<Engine>, next: Option<(&RunKey, &Execution, &Plan)>) {
        let next = next.filter(|(key, record, plan)| plan.degree == 1 && record.invocation.parent.is_empty()
            && engine.get_in_scope(key).is_ok_and(|now| now.state == State::Queued && now.cancel_actor.is_none()));
        self.stage_queued_next(engine, next);
        let leaders = self.leaders.lock().unwrap();
        let lane_leaders = self.lane_leaders.lock().unwrap();
        let all_leaders: Vec<(usize, &Leader)> = leaders
            .values()
            .chain(lane_leaders.values())
            .enumerate()
            .collect();
        let selected = next.and_then(|(key, _, plan)| {
            all_leaders
                .iter()
                .filter(|(_, leader)| {
                    leader.env == plan.executor
                        && leader.constructions.contains(&plan.construction)
                        && !leader.birth.ended().unwrap_or(true)
                        && leader
                            .lookahead
                            .as_ref()
                            .is_some_and(|a| a.active() || a.pending(key))
                })
                .min_by_key(|(_, leader)| {
                    (
                        !leader
                            .lookahead
                            .as_ref()
                            .is_some_and(|a| a.pending(key)),
                        leader.start,
                    )
                })
                .map(|(idx, _)| *idx)
        });
        let offers: Vec<_> = all_leaders
            .iter()
            .filter_map(|(idx, leader)| {
                let ahead = leader.lookahead.clone()?;
                let current = ahead.current();
                Some((ahead, current, selected == Some(*idx)))
            })
            .collect();
        drop((lane_leaders, leaders));
        for (ahead, current, selected) in offers {
            // Dispatch claims the journal before its worker borrows the Session. Leaving
            // Queue is not revocation: that worker may not have promoted the slot yet.
            if ahead.queued().is_some_and(|key| engine.get_in_scope(&key).is_ok_and(|record|
                matches!(record.state, State::Starting | State::Running) && record.cancel_actor.is_none())) {
                continue;
            }
            let offered = next.filter(|_| selected);
            ahead.offer(
                offered.map(|(key, record, plan)| {
                    let project_scope = crate::sealed_vault::within_scope_opt(
                        key.scope.as_deref(),
                        || engine.private_storage(&record.id).ok().flatten().map(|s| s.project_id),
                    );
                    (key.scope.clone(), prepare_request(record, plan, project_scope))
                }),
                current.as_ref(),
                offered.and_then(|(_, record, _)| record.submission.as_ref()).map(|submission| submission.request_id.as_str()),
            );
        }
    }
    /// Where `plan` runs now, with its lane's call slots: inside its root's `lane` when it has
    /// one, else (a standalone call, or warming with no root) on GPUs no root holds or older
    /// request claims. Prefer a lane hosting its executor, then of the lanes whose call permits
    /// are available the one with the most room (`lane_room`): a new model takes an empty GPU
    /// before one where another's weights stay warm (cl-1119). None: it waits, and a standalone call
    /// claims those GPUs from later requests. Actual allocations decide capacity; measured peaks
    /// never block a permitted family call.
    fn place(
        self: &Arc<Self>,
        plan: &Plan,
        (root, family): (Option<&RootKey>, Option<&RunKey>),
        lane: Option<std::ops::Range<usize>>,
        claims: &mut Claims,
    ) -> Option<(usize, Permit)> {
        self.place_with_executor(plan, (root, family), lane, None, claims)
    }

    fn place_with_executor(
        self: &Arc<Self>,
        plan: &Plan,
        (root, family): (Option<&RootKey>, Option<&RunKey>),
        lane: Option<std::ops::Range<usize>>,
        native_executor: Option<&crate::native_executor::NativeExecutor>,
        claims: &mut Claims,
    ) -> Option<(usize, Permit)> {
        let range = lane.clone().unwrap_or(0..self.devices.len());
        let degree = plan.degree as usize;
        let starts = range.start..(range.end + 1).saturating_sub(degree);
        let take = |start: usize, claims: &Claims| {
            self.permit(root, family, start..start + degree, claims).map(|permit| (start, permit))
        };
        let hosts: Vec<usize> = self.hosting(plan).into_iter().map(|(start, _)| start).filter(|s| starts.contains(s)).collect();
        let mut affinity = self.gpu_affinity(&plan.construction);
        affinity.conflicting_executor_lanes =
            self.conflicting_executor_lanes(plan, native_executor);
        affinity.prefer_high_gpu = self.prefer_high_gpu_for_executor(native_executor);
        let room: BTreeMap<usize, u64> = match starts.len() > 1 {
            true => starts.clone().map(|start| (start, self.lane_room(start..start + degree))).collect(),
            false => BTreeMap::new(),
        };
        let candidates = rank_placement_starts(starts, degree, &affinity, &hosts, &room);
        let incoming_llm_host_bytes = self.plan_llm_host_ram_bytes(plan, native_executor);
        let mut placed: Option<(usize, Permit)> = None;
        let mut host_ram_wait_lanes: Vec<usize> = Vec::new();
        for start in &candidates {
            if incoming_llm_host_bytes > 0 {
                if let Err(wait_lanes) =
                    self.check_llm_host_ram_for_lane(*start, &plan.executor, incoming_llm_host_bytes)
                {
                    for lane_start in wait_lanes {
                        if !host_ram_wait_lanes.contains(&lane_start) {
                            host_ram_wait_lanes.push(lane_start);
                        }
                    }
                    continue;
                }
            }
            let Some((_, mut permit)) = take(*start, claims) else {
                continue;
            };
            if incoming_llm_host_bytes > 0 {
                match self.commit_llm_host_lease(*start, plan, incoming_llm_host_bytes, false) {
                    Ok((grant, active_llm)) => {
                        permit.host_grant = Some(grant);
                        permit.desired_host_bytes = incoming_llm_host_bytes;
                        permit.is_llm = true;
                        permit.active_llm = Some(active_llm);
                        placed = Some((*start, permit));
                        break;
                    }
                    Err(wait_lanes) => {
                        drop(permit);
                        for lane_start in wait_lanes {
                            if !host_ram_wait_lanes.contains(&lane_start) {
                                host_ram_wait_lanes.push(lane_start);
                            }
                        }
                        continue;
                    }
                }
            } else {
                let (grant, desired) = self.commit_strassen_host_grant(*start, plan);
                permit.host_grant = Some(grant);
                permit.desired_host_bytes = desired;
                permit.is_llm = false;
                placed = Some((*start, permit));
                break;
            }
        }
        let deferred_host_ram = placed.is_none() && !host_ram_wait_lanes.is_empty();
        match (&placed, root) {
            (None, Some(root)) if lane.is_none() && deferred_host_ram => {
                host_ram_wait_lanes
                    .iter()
                    .flat_map(|start| *start..start + degree)
                    .for_each(|d| {
                        if let Some(slot) = claims.get_mut(d) {
                            slot.get_or_insert_with(|| root.clone());
                        }
                    });
            }
            (None, Some(root)) if lane.is_none() && hosts.is_empty() => {
                self.allocations.claim(root, degree, claims);
            }
            (None, Some(root)) if lane.is_none() => hosts.iter().flat_map(|start| *start..start + degree).for_each(|d| {
                claims[d].get_or_insert_with(|| root.clone());
            }),
            (Some((start, _)), _) if !hosts.contains(start) => {
                self.notes.note(serde_json::json!({"event": "place", "plan": plan.construction,
                    "gpus": self.lane_devices(*start, plan.degree).unwrap_or_default(), "running_on": hosts.iter()
                        .map(|d| &self.devices[*d].entry).collect::<Vec<_>>(), "room": room.iter()
                        .map(|(s, free)| (self.devices[*s].entry.clone(), *free)).collect::<BTreeMap<_, _>>()}));
            }
            _ => {}
        }
        placed
    }
    /// Tier 1 shared-GPU interactive VLM admission (`xs-262`, Owner decision 2026-12-17):
    /// when NO GPU is free and a live user-blocked `Interactive` `cozy-llama` (`qwen4/ask`)
    /// request arrives, checks whether any busy in-service GPU has sufficient live NVML free VRAM
    /// + reclaimable `varena` slabs (`>= max(vlm_footprint + 4 GiB, 24 GiB)` on 48–192 GiB GPUs)
    /// to co-locate the short VLM call without evicting or aborting the active background render.
    ///
    /// Strict OOM safety:
    /// - Never spawns a second concurrent `cozy-llama` on a GPU where `plan.executor` is already busy.
    /// - Skips GPUs whose active background run is in a peak VAE decode stage.
    /// - Enforces max 1 concurrent interactive co-tenant per GPU via `Allocations::call_shared_interactive`.
    /// - On insufficient headroom (e.g. 12–32 GiB consumer GPU, unknown live free VRAM, or peak
    ///   VAE decode), returns `None` so dispatch falls back cleanly to high-priority queue admission.
    ///
    /// Phase 3 hook (`xs-262` Tier 2 step-boundary VMM yield): when this returns `None` on a tight
    /// GPU, [`Self::place_for_dispatch`] records an `Interactive` claim on the busy GPU via
    /// `Allocations::claim_with_priority`, which is the exact signal point where Phase 3's
    /// `StepYieldGate` will request the active Strassen diffusion loop to pause at its next step
    /// boundary and unmap its `varena` VMM slabs.
    fn try_shared_interactive_place(
        self: &Arc<Self>,
        engine: &Engine,
        plan: &Plan,
        root: &RootKey,
        affinity: &crate::scheduler::allocation::GpuAffinity,
        native_executor: Option<&crate::native_executor::NativeExecutor>,
    ) -> Option<(usize, Permit)> {
        if plan.degree != 1
            || !matches!(native_executor, Some(crate::native_executor::NativeExecutor::Llm(_)))
            || !self.allocations.free_devices().is_empty()
        {
            return None;
        }
        let vlm_footprint_bytes = plan_gpu_bytes_for_executor(plan, native_executor);
        let active_lanes: Vec<(RunKey, std::ops::Range<usize>)> = self
            .lanes
            .lock()
            .unwrap()
            .iter()
            .map(|(key, lane)| (key.clone(), lane.clone()))
            .collect();
        // Owner decision (2026-12-18, `cl-1414` SC-7): Tier 1 co-tenancy is strictly for 1-GPU
        // renders; NEVER admit a co-tenant onto any GPU participating in a multi-GPU gang!
        let gang_busy_gpus: std::collections::HashSet<usize> = active_lanes
            .iter()
            .filter(|(_, lane)| lane.len() > 1)
            .flat_map(|(_, lane)| lane.clone())
            .collect();
        let vae_busy_gpus: std::collections::HashSet<usize> = active_lanes
            .iter()
            .filter(|(run_key, _)| {
                engine
                    .get_in_scope(run_key)
                    .ok()
                    .is_some_and(|rec| is_in_peak_vae_stage(&rec))
            })
            .flat_map(|(_, lane)| lane.clone())
            .collect();
        let idle_llama_lanes: std::collections::HashSet<usize> = self
            .sessions
            .lock()
            .unwrap()
            .values()
            .filter(|s| s.env == plan.executor)
            .map(|s| s.start)
            .collect();
        let busy_llama_gpus: std::collections::HashSet<usize> = self
            .leaders
            .lock()
            .unwrap()
            .values()
            .filter(|l| {
                l.env == plan.executor
                    && !l.birth.ended().unwrap_or(true)
                    && !idle_llama_lanes.contains(&l.start)
            })
            .map(|l| l.start)
            .collect();

        struct SharedCandidate {
            vlm_already_warm: bool,
            vlm_ram_warm: bool,
            available: u64,
            device: usize,
            headroom: crate::scheduler::allocation::SharedVramHeadroom,
        }
        let mut candidates: Vec<SharedCandidate> = Vec::new();
        for d in 0..self.devices.len() {
            if gang_busy_gpus.contains(&d)
                || vae_busy_gpus.contains(&d)
                || busy_llama_gpus.contains(&d)
            {
                continue;
            }
            let gpu_total_bytes = self.gpu_total_bytes(d);
            let live_free_bytes = self.devices[d].memory.as_ref().and_then(|m| m.free());
            let reclaimable_varena_bytes = self.devices[d].idle_bytes();
            let vlm_already_warm = affinity.is_vram_warm(&(d..d + 1));
            let vlm_ram_warm = affinity.ram_lanes.iter().any(|l| l.contains(&d));
            let headroom = crate::scheduler::allocation::SharedVramHeadroom {
                gpu_total_bytes,
                live_free_bytes,
                reclaimable_varena_bytes,
                vlm_footprint_bytes,
                vlm_already_warm,
            };
            if let Some(available) = headroom.available_bytes().filter(|_| headroom.sufficient()) {
                candidates.push(SharedCandidate {
                    vlm_already_warm,
                    vlm_ram_warm,
                    available,
                    device: d,
                    headroom,
                });
            }
        }
        // Prefer highest GPU index on ties (matching `prefer_high_gpu_for_executor` for `cozy-llama`,
        // `cl-1414` SC-7) so interactive VLM traffic stays separated from GPU 0 primary DiTs.
        candidates.sort_by(|a, b| {
            (b.vlm_already_warm, b.vlm_ram_warm, b.available, b.device).cmp(&(
                a.vlm_already_warm,
                a.vlm_ram_warm,
                a.available,
                a.device,
            ))
        });
        let incoming_llm_host_bytes = self.plan_llm_host_ram_bytes(plan, native_executor);
        for cand in candidates {
            let (available, device, headroom) = (cand.available, cand.device, cand.headroom);
            if incoming_llm_host_bytes > 0
                && self
                    .check_llm_host_ram_for_lane(device, &plan.executor, incoming_llm_host_bytes)
                    .is_err()
            {
                continue;
            }
            if let Some(token) = self.allocations.call_shared_interactive(root, device, headroom) {
                let (host_grant, desired_host_bytes, is_llm, active_llm) =
                    if incoming_llm_host_bytes > 0 {
                        match self.commit_llm_host_lease(
                            device,
                            plan,
                            incoming_llm_host_bytes,
                            true,
                        ) {
                            Ok((grant, guard)) => {
                                (Some(grant), incoming_llm_host_bytes, true, Some(guard))
                            }
                            Err(_) => {
                                drop(token);
                                continue;
                            }
                        }
                    } else {
                        let (grant, desired) = self.commit_strassen_host_grant(device, plan);
                        (Some(grant), desired, false, None)
                    };
                tracing::info!(
                    %root,
                    gpu = %self.devices[device].entry,
                    available_mib = available >> 20,
                    live_free_mib = headroom.live_free_bytes.unwrap_or(0) >> 20,
                    reclaimable_varena_mib = headroom.reclaimable_varena_bytes >> 20,
                    vlm_footprint_mib = headroom.vlm_footprint_bytes >> 20,
                    "tier1 shared-gpu interactive VLM admitted alongside busy 1-GPU render (xs-262)"
                );
                self.notes.note(serde_json::json!({
                    "event": "shared_interactive_admit",
                    "root": root.seq,
                    "plan": plan.construction,
                    "gpu": self.devices[device].entry,
                    "available_bytes": available,
                    "live_free_bytes": headroom.live_free_bytes,
                    "reclaimable_varena_bytes": headroom.reclaimable_varena_bytes,
                    "vlm_footprint_bytes": headroom.vlm_footprint_bytes,
                    "vlm_already_warm": headroom.vlm_already_warm,
                }));
                return Some((
                    device,
                    Permit {
                        pool: self.clone(),
                        host_grant,
                        desired_host_bytes,
                        is_llm,
                        active_llm,
                        token,
                    },
                ));
            }
        }
        None
    }

    /// Dispatch-time placement extending [`Self::place`] with:
    /// 1. Multi-GPU soonest-finish warm-GPU deferral (`xs-262`, 11-17 rule),
    /// 2. Priority-aware between-step yielding for `Interactive` requests, and
    /// 3. Tier 1 shared-GPU interactive VLM admission when all GPUs are busy with sufficient
    ///    live headroom + reclaimable `varena` slabs (`xs-262`, Owner decision 2026-12-17).
    #[allow(clippy::too_many_arguments)]
    fn place_for_dispatch(
        self: &Arc<Self>,
        engine: &Engine,
        plan: &Plan,
        (root, family): (Option<&RootKey>, Option<&RunKey>),
        lane: Option<std::ops::Range<usize>>,
        priority: api::machine::RequestPriority,
        native_executor: Option<&crate::native_executor::NativeExecutor>,
        claims: &mut Claims,
    ) -> Option<(usize, Permit)> {
        let range = lane.clone().unwrap_or(0..self.devices.len());
        let degree = plan.degree as usize;
        let starts = range.start..(range.end + 1).saturating_sub(degree);
        let hosts: Vec<usize> = self
            .hosting(plan)
            .into_iter()
            .map(|(start, _)| start)
            .filter(|s| starts.contains(s))
            .collect();
        let affinity = self.gpu_affinity_for_plan(engine, plan, native_executor);
        let room: BTreeMap<usize, u64> = match starts.len() > 1 {
            true => starts
                .clone()
                .map(|start| (start, self.lane_room(start..start + degree)))
                .collect(),
            false => BTreeMap::new(),
        };
        let candidates = rank_placement_starts(starts, degree, &affinity, &hosts, &room);
        let incoming_llm_host_bytes = self.plan_llm_host_ram_bytes(plan, native_executor);
        let mut placed: Option<(usize, Permit)> = None;
        let mut deferred_soonest = false;
        let mut host_ram_wait_lanes: Vec<usize> = Vec::new();
        for start in &candidates {
            let cand = *start..*start + degree;
            if incoming_llm_host_bytes > 0 {
                if let Err(wait_lanes) =
                    self.check_llm_host_ram_for_lane(*start, &plan.executor, incoming_llm_host_bytes)
                {
                    tracing::info!(
                        root = root.map_or(0, |r| r.seq),
                        candidate_gpu = *start,
                        active_llm_gpus = ?wait_lanes,
                        incoming_host_mib = incoming_llm_host_bytes >> 20,
                        budget_mib = self.host_budget.total_budget_bytes() >> 20,
                        "host-ram-bound: deferring concurrent cozy-llama spawn to wait/reuse warm LLM GPU (MG-1, D2)"
                    );
                    for lane_start in wait_lanes {
                        if !host_ram_wait_lanes.contains(&lane_start) {
                            host_ram_wait_lanes.push(lane_start);
                        }
                    }
                    continue;
                }
            }
            if lane.is_none() && self.devices.len() > 1 {
                if let Some((warm_lane, wait_ms)) =
                    self.allocations
                        .should_wait_for_warm_lane(root, degree, &cand, claims, &affinity)
                {
                    tracing::info!(
                        root = root.map_or(0, |r| r.seq),
                        warm_gpus = ?warm_lane,
                        wait_ms,
                        free_load_ms = affinity.load_ms(&cand),
                        "soonest-finish: waiting for warm GPU instead of cold-loading free GPU (xs-262)"
                    );
                    deferred_soonest = true;
                    break;
                }
            }
            let (token, yielded) =
                self.allocations
                    .call_with_priority(root, family, cand, priority, claims);
            for (holder, ended) in yielded {
                self.note_gpus(engine, &holder, "release", ended, root);
            }
            if let Some(token) = token {
                if incoming_llm_host_bytes > 0 {
                    match self.commit_llm_host_lease(*start, plan, incoming_llm_host_bytes, false) {
                        Ok((grant, active_llm)) => {
                            placed = Some((
                                *start,
                                Permit {
                                    pool: self.clone(),
                                    host_grant: Some(grant),
                                    desired_host_bytes: incoming_llm_host_bytes,
                                    is_llm: true,
                                    active_llm: Some(active_llm),
                                    token,
                                },
                            ));
                            break;
                        }
                        Err(wait_lanes) => {
                            drop(token);
                            tracing::info!(
                                root = root.map_or(0, |r| r.seq),
                                candidate_gpu = *start,
                                active_llm_gpus = ?wait_lanes,
                                incoming_host_mib = incoming_llm_host_bytes >> 20,
                                budget_mib = self.host_budget.total_budget_bytes() >> 20,
                                "host-ram-bound: deferring concurrent cozy-llama spawn at lease commit (MG-1, D2)"
                            );
                            for lane_start in wait_lanes {
                                if !host_ram_wait_lanes.contains(&lane_start) {
                                    host_ram_wait_lanes.push(lane_start);
                                }
                            }
                            continue;
                        }
                    }
                } else {
                    let (grant, desired) = self.commit_strassen_host_grant(*start, plan);
                    placed = Some((
                        *start,
                        Permit {
                            pool: self.clone(),
                            host_grant: Some(grant),
                            desired_host_bytes: desired,
                            is_llm: false,
                            active_llm: None,
                            token,
                        },
                    ));
                    break;
                }
            }
        }
        let deferred_host_ram = placed.is_none() && !host_ram_wait_lanes.is_empty();
        if placed.is_none()
            && !deferred_soonest
            && !deferred_host_ram
            && lane.is_none()
            && priority.is_interactive()
        {
            if let Some(root_key) = root {
                placed = self.try_shared_interactive_place(
                    engine,
                    plan,
                    root_key,
                    &affinity,
                    native_executor,
                );
            }
        }
        match (&placed, root) {
            (None, Some(_)) if deferred_soonest => {}
            (None, Some(root)) if lane.is_none() && deferred_host_ram => {
                if priority.is_interactive() {
                    self.allocations.mark_interactive_waiter(root);
                }
                host_ram_wait_lanes
                    .iter()
                    .flat_map(|start| *start..start + degree)
                    .for_each(|d| {
                        if let Some(slot) = claims.get_mut(d) {
                            slot.get_or_insert_with(|| root.clone());
                        }
                    });
            }
            (None, Some(root)) if lane.is_none() && hosts.is_empty() => {
                // High-priority queue fallback (and Phase 3 step-boundary VMM yield hook point
                // when `priority.is_interactive()` cannot fit in Tier 1 headroom).
                self.allocations.claim_with_priority(root, degree, priority, claims);
            }
            (None, Some(root)) if lane.is_none() => {
                if priority.is_interactive() {
                    self.allocations.mark_interactive_waiter(root);
                }
                hosts.iter().flat_map(|start| *start..start + degree).for_each(|d| {
                    claims[d].get_or_insert_with(|| root.clone());
                });
            }
            (Some((start, _)), _) if !hosts.contains(start) => {
                self.notes.note(serde_json::json!({"event": "place", "plan": plan.construction,
                    "gpus": self.lane_devices(*start, plan.degree).unwrap_or_default(), "running_on": hosts.iter()
                        .map(|d| &self.devices[*d].entry).collect::<Vec<_>>(), "room": room.iter()
                        .map(|(s, free)| (self.devices[*s].entry.clone(), *free)).collect::<BTreeMap<_, _>>()}));
            }
            _ => {}
        }
        placed
    }
    /// Run `record` on an executor of its plan, or leave it queued (false). A deviceless root
    /// registers its lane for its children's GPU steps while it runs; a GPU call runs on the
    /// GPUs `place` gives it, inside its root's lane when that root holds one.
    /// `width`: the root's as the machine packs its queue (`estimate::widths`), when it chooses.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dispatch(
        self: &Arc<Self>,
        engine: &Arc<Engine>,
        record: &Execution,
        held: HeldGeneration,
        mut plan: Plan,
        width: Option<u32>,
        claims: &mut Claims,
        calls: Option<Arc<crate::calls::Calls>>,
        admit: impl FnOnce() -> io::Result<bool>,
    ) -> io::Result<bool> {
        plan.bind_native_executor(held.record.native_executor.as_ref())?;
        let root = engine.root_key(record.root_seq());
        if record.invocation.parent.is_empty() && record.invocation.gpus > 0 {
            if let Some(why) = self.unservable(None, record.invocation.gpus as usize) {
                engine.fail_unstarted(&record.id, "gpu_lost", why)?;
                return Ok(false);
            }
            if let Some(why) = self.insufficient_gpus(record.invocation.gpus) {
                engine.fail_unstarted(&record.id, ::api::estimate::INSUFFICIENT_GPUS, why)?;
                return Ok(false);
            }
        }
        if plan.degree == 0 {
            if !admit()? { return Ok(false); }
            // Its widest in service, until its first call binds its lane at the width the machine's packing then gives it (cl-1187):
            // what its calls prepared before that fit within.
            let widths = &record.invocation.widths;
            let width = match record.invocation.gpus {
                0 => (widths.iter().copied().filter(|width| *width as usize <= self.serving_width()).max())
                    .or_else(|| widths.first().copied())
                    .unwrap_or_else(|| held.record.widest_group(self.serving_width()).min(1)) as usize,
                gpus => gpus as usize,
            };
            if let Some(why) = (record.invocation.parent.is_empty() && width > 0).then(|| self.unservable(None, width)).flatten() {
                engine.fail_unstarted(&record.id, "gpu_lost", why)?;
                return Ok(false);
            }
            let root = (record.invocation.parent.is_empty() && self.width() > 0)
                .then(|| self.root(engine, record, width))
                .flatten();
            let held_width = root.as_ref().map_or(0, |root| self.allocations.width(root.hold.root()) as u32);
            let pool = self.clone();
            return engine.dispatch_managed(&record.id, held_width, move |engine, id| {
                let result = pool.run(&engine, &id, held, plan, 0, calls.as_ref(), None);
                // The deviceless root's GPU children have returned before its CPU output work.
                drop(root);
                let result = result.and_then(|post| post.map_or(Ok(()), |post| post.finish(&engine, &id)));
                if let Err(error) = &result { settle(&pool, &engine, &id, error)?; }
                if let Some(calls) = &calls {
                    calls.ended(&id);
                }
                result
            });
        }
        let width = width.or_else(|| record.invocation.widths.first().copied());
        let plan = match width.filter(|_| record.invocation.parent.is_empty() && record.invocation.gpus == 0) {
            Some(width) => plan.at(width)?,
            None => plan,
        };
        // Legacy single-GPU-process executors cap multi-GPU plans to 1 GPU before placement;
        // multi-lane node-wide `cozy-runtime` daemons (`Hello::multi_lane > 0`) support in-process
        // multi-GPU Ulysses gangs (`degree > 1`). Use cached capability state here because
        // `dispatch()` runs under `Service::stopped` and must never block on a subprocess spawn
        // (`Runs::prepare()` / `published.rs` already probed before queuing).
        let plan = if !self.supports_multi_gpu_cached(&held.record) && plan.degree > 1 {
            plan.at(1)?
        } else {
            plan
        };
        let lane = match self.allocations.registered(&root) {
            true => {
                // Resolve the effective construction for this root's width so the affinity hint
                // matches the exact construction key stored in `self.levels`.
                let root_width = self.allocations.width(&root).min(self.devices.len());
                let affinity_plan = if root_width > 0 && plan.degree as usize > root_width && !plan.slots.is_empty() {
                    let entry = api::interface::entrypoint(&held.record.interface, &record.invocation.entrypoint);
                    plan.clone().at(entry.map_or(1, |entry| self.degree_for_cached(entry, Some(&held.record), root_width as u32)))?
                } else {
                    plan.clone()
                };
                let affinity = self.gpu_affinity_for_plan(
                    engine,
                    &affinity_plan,
                    held.record.native_executor.as_ref(),
                );
                match self.root_lane(engine, &root, claims, &affinity) {
                    Ok(lane) => Some(lane),
                    Err(None) => return Ok(false),
                    Err(Some(why)) => {
                        engine.fail_unstarted(&record.id, "gpu_holder_ended", why)?;
                        return Ok(false);
                    }
                }
            }
            false => None,
        };
        // A call prepared before its root's lane was bound narrower (cl-1187) takes the widest group it declares there.
        let plan = match &lane {
            Some(lane) if plan.degree as usize > lane.len() && !plan.slots.is_empty() => {
                let entry = api::interface::entrypoint(&held.record.interface, &record.invocation.entrypoint);
                plan.at(entry.map_or(1, |entry| self.degree_for_cached(entry, Some(&held.record), lane.len() as u32)))?
            }
            _ => plan,
        };
        if let Some(why) = self.unservable(lane.clone(), plan.degree as usize) {
            engine.fail_unstarted(&record.id, "gpu_lost", why)?;
            return Ok(false);
        }
        let family_key = record.family().map(|fam| engine.run_key(fam));
        let Some((start, mut permit)) = self.place_for_dispatch(
            engine,
            &plan,
            (Some(&root), family_key.as_ref()),
            lane,
            record.invocation.priority,
            held.record.native_executor.as_ref(),
            claims,
        ) else {
            return Ok(false);
        };
        // Count CPU output owners after this GPU slot is held. A prior call can return while
        // preparation resolves; it cannot turn a stale pre-placement count into a new grant.
        if !admit()? { return Ok(false); }
        engine.dispatch_managed(&record.id, plan.degree, move |engine, id| {
            let pool = permit.pool.clone();
            let result = pool.run(&engine, &id, held, plan, start, calls.as_ref(), Some(&mut permit));
            // Session return and process detachment are already proven. CPU encoding uses
            // the existing managed worker after the next GPU call is allowed to start.
            drop(permit);
            let result = result.and_then(|post| post.map_or(Ok(()), |post| post.finish(&engine, &id)));
            if let Err(error) = &result { settle(&pool, &engine, &id, error)?; }
            if let Some(calls) = &calls { calls.ended(&id); }
            pool.keep_all(&engine);
            result
        })
    }
    /// The host watcher looks now (a nudge; the host's own events wake it too).
    fn nudge_host(&self) {
        if let Some(host) = &self.host {
            host.nudge();
        }
    }

    /// The call's memory decisions (varena's record of its request, in order: lowering, cuts,
    /// parks, exhaustion, evictions of declared or working pages, each with its trigger, site,
    /// need, freed bytes and level), one memory-log line each: why a run lowered, cut or failed.
    /// Each record is relayed whole; the run's measurements keep them with the rest of its stats.
    fn note_decisions(&self, run: &str, pid: u32, gpus: &str, reply: &Frame) {
        let decisions = reply.memory.as_ref().and_then(|stats| stats.get("decisions")).and_then(serde_json::Value::as_array);
        for decision in decisions.into_iter().flatten() {
            let mut line = serde_json::Map::from_iter([("event".to_string(), "decision".into()), ("run".to_string(), run.into()),
                ("pid".to_string(), pid.into()), ("gpus".to_string(), gpus.into())]);
            line.extend(decision.as_object().into_iter().flatten().map(|(k, v)| (k.clone(), v.clone())));
            self.notes.note(serde_json::Value::Object(line));
        }
    }

    /// A running parent's hint that it will call `plan` next (`model_prefetch`, H3 long-form's
    /// `prefetch(motion_segment)`): load it in the background once its GPU permits are available,
    /// without waiting for the parent's own run to end.
    /// It takes the GPU's call slot like any call, so a child call in flight finishes first, and
    /// loads only inside its root's lane: once bound, until released.
    pub(crate) fn prefetch(self: &Arc<Self>, engine: &Arc<Engine>, held: HeldGeneration, plan: Plan, (root, family): (RootKey, Option<RunKey>), owner: String, fetch: Arc<crate::access::Fetch>) {
        let (pool, engine) = (self.clone(), engine.clone());
        let active_scope = root.scope.clone();
        let started = std::thread::Builder::new()
            .name("executor-prefetch".into())
            .spawn(move || {
                let scope_for_watch = active_scope.clone();
                crate::sealed_vault::within_optional_scope(active_scope, move || {
                let active = || pool.allocations.registered(&root) && engine.get(&owner).is_ok_and(|record| {
                    record.state == State::Running && record.cancel_actor.is_none()
                });
                if !active() { return; }
                let key = plan.construction.clone();
                if pool.hosting(&plan).iter().any(|(_, loaded)| *loaded) {
                    return;
                }
                // Queued requests of its root and older roots go first; a released lane ends
                // the hint.
                let (start, mut permit) = loop {
                    let epoch = engine.activity_epoch();
                    if !active() { return; }
                    match pool.allocations.bound(&root) {
                        Some(None) => return,
                        Some(Some(lane)) if !gpu_request_queued(&engine, Some(&root)) => {
                            let mut claims = vec![None; pool.width()];
                            if let Some(placed) = pool.place(&plan, (Some(&root), family.as_ref()), Some(lane), &mut claims) {
                                break placed;
                            }
                        }
                        _ => {}
                    }
                    engine.wait_activity(epoch, None);
                };
                if !active() { return; }
                // The hint lives no longer than its owner: once the owner's run ends or its root
                // releases, its executor is killed, so the GPU's call slot and memory go back. A
                // prewarm that outlived its shot held a 4090 for 3 h 50 min (0.2.0 gate 41159884913).
                permit.hint();
                pool.notes.note(serde_json::json!({"event": "prefetch_prewarm", "plan": key, "owner": owner, "gpu": start}));
                let stop = engine.stoppable(&format!("prefetch:{owner}:{key}"));
                let done = std::sync::atomic::AtomicBool::new(false);
                let _ = std::thread::scope(|scope| {
                    scope.spawn(|| {
                        crate::sealed_vault::within_optional_scope(scope_for_watch, || loop {
                            let epoch = engine.activity_epoch();
                            if done.load(std::sync::atomic::Ordering::Acquire) { return; }
                            if !active() || pool.allocations.bound(&root).is_some_and(|lane| lane.is_none()) {
                                pool.notes.note(serde_json::json!({"event": "prefetch_halted", "plan": key, "owner": owner}));
                                return stop.halt();
                            }
                            engine.wait_activity(epoch, None);
                        });
                    });
                    let result = pool.prewarm_with_permit(
                        &engine,
                        &held,
                        plan,
                        start,
                        Some(fetch),
                        Some(&stop),
                        Some(&mut permit),
                    );
                    done.store(true, std::sync::atomic::Ordering::Release);
                    engine.notify_activity();
                    result
                });
                });
            });
        if let Err(error) = started {
            tracing::warn!("executor prefetch: {error}");
        }
    }

    /// Load `plan` on the lane from `start`, whose call slots the caller holds: into its
    /// environment's idle executor there, else a new one.
    fn prewarm(
        &self,
        engine: &Arc<Engine>,
        held: &HeldGeneration,
        plan: Plan,
        start: usize,
        fetch: Option<Arc<crate::access::Fetch>>,
        preparation: Option<&Stoppable>,
    ) -> io::Result<&'static str> {
        self.prewarm_with_permit(engine, held, plan, start, fetch, preparation, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn prewarm_with_permit(
        &self,
        engine: &Arc<Engine>,
        held: &HeldGeneration,
        mut plan: Plan,
        start: usize,
        fetch: Option<Arc<crate::access::Fetch>>,
        preparation: Option<&Stoppable>,
        mut permit: Option<&mut Permit>,
    ) -> io::Result<&'static str> {
        plan.bind_native_executor(held.record.native_executor.as_ref())?;
        let mut retained = self.sessions.lock().unwrap().remove(&SessionKey::new(&plan.executor, start));
        if let Some(session) = retained.as_mut() {
            self.idle_changed();
            self.released(session);
        }
        let cancellation = Mutex::new(None::<Cancellation>);
        let halt = Mutex::new(None);
        let serve = |cancel: &Cancellation| {
            if let Some(preparation) = preparation {
                let (cancel, id) = (cancel.clone(), preparation.id().to_owned());
                cancel.serve(&id);
                *cancellation.lock().unwrap() = Some(cancel.clone());
                *halt.lock().unwrap() = Some(preparation.during(move || cancel.cancel(&id)));
            }
        };
        let mut session = match retained {
            Some(mut session) if session.loaded.contains_key(&plan.construction) => {
                if let Some(lease) = session.retained_host_lease.take() {
                    if let Some(permit) = permit.as_deref_mut() {
                        permit.absorb_session_lease(lease);
                    } else {
                        session.retained_host_lease = Some(lease);
                    }
                }
                self.keep_idle_with_permit(engine, session, permit.as_deref_mut())?;
                return Ok("already loaded");
            }
            Some(mut session) => {
                if let Some(lease) = session.retained_host_lease.take() {
                    if let Some(permit) = permit.as_deref_mut() {
                        permit.absorb_session_lease(lease);
                    } else {
                        session.retained_host_lease = Some(lease);
                    }
                }
                serve(&session.executor.cancellation());
                session
            }
            None => {
                let llm_host_bytes =
                    self.plan_llm_host_ram_bytes(&plan, held.record.native_executor.as_ref());
                if llm_host_bytes > 0 {
                    let owns_lane_exclusively =
                        permit.as_deref().is_none_or(|p| !p.is_shared_interactive());
                    self.retire_idle_cozy_llama_on_other_lanes(
                        start,
                        Some(&plan.executor),
                        llm_host_bytes,
                        owns_lane_exclusively,
                        permit.as_deref_mut().and_then(|p| p.host_grant.as_mut()),
                        llm_host_bytes,
                    );
                }
                if let Some(permit) = permit.as_deref_mut() {
                    permit.refresh_host_grant_if_short();
                }
                let born = Mutex::new(vec![]);
                let created = self.new_session(engine, held, &plan, start, |birth, cancel| {
                    born.lock().unwrap().push(birth.clone());
                    serve(cancel);
                    Ok(())
                });
                match created {
                    Ok(session) => session,
                    Err(error) => {
                        if let Some(cancel) = cancellation.lock().unwrap().as_ref() { cancel.disable(); }
                        drop(halt);
                        let births = born.into_inner().unwrap();
                        self.await_non_daemon_exits(engine, &births);
                        if !births.is_empty() {
                            self.retire_returned(&plan.executor, start, &births);
                        }
                        return Err(error);
                    }
                }
            }
        };
        let key = plan.executor.clone();
        let result = self.call(
            engine,
            "",
            held,
            plan,
            &mut session,
            true,
            None,
            fetch,
            None,
            None,
            permit.as_deref_mut(),
        );
        if let Some(cancel) = cancellation.lock().unwrap().as_ref() { cancel.disable(); }
        drop(halt);
        match result {
            Ok(_) => {
                let lane_attached = session.executor.is_lane_attached();
                let birth = session.executor.birth.clone();
                let births = session_exit_births(&session);
                if let Err(error) = self.keep_idle_with_permit(engine, session, permit) {
                    self.await_non_daemon_exits(engine, &births);
                    self.retire_lane_session(&key, start, &birth, lane_attached);
                    return Err(error);
                }
                Ok("loaded")
            }
            Err(error) => {
                let lane_attached = session.executor.is_lane_attached();
                let birth = session.executor.birth.clone();
                let births = session_exit_births(&session);
                let _retained_lease = session.retained_host_lease.take();
                let (error, _) = ended_with(engine, "", error, session.executor, None);
                drop(_retained_lease);
                self.await_non_daemon_exits(engine, &births);
                self.retire_lane_session(&key, start, &birth, lane_attached);
                Err(error)
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn watchers_joined(&self) -> bool {
        let disk = self.disk_watch.lock().unwrap_or_else(|e| e.into_inner()).is_none();
        let host = self.host.as_ref().is_none_or(|h| h.is_joined());
        let events = self.events.as_ref().is_none_or(|e| e.is_joined());
        let exits = self.exits.get().is_none_or(|e| e.thread.lock().unwrap_or_else(|e| e.into_inner()).is_none());
        let foreign = self.foreign_watch.lock().unwrap_or_else(|e| e.into_inner()).is_none();
        #[cfg(target_os = "linux")]
        let ledgers = self.ledger_threads.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
        #[cfg(not(target_os = "linux"))]
        let ledgers = true;
        disk && host && events && exits && foreign && ledgers
    }

    /// Stops and joins every pool-owned background watcher thread (`disk-stalls`, `host-pressure`,
    /// `memory-events`, `executor-exits`, `gpu-ledger-*`, `host-ledger`, `gpu-foreign`). Idempotent.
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
            for ledger in self.devices.iter().filter_map(|device| device.ledger.as_ref()).chain(self.host_ledger.get()) {
                ledger.wake_supervisor();
            }
            let handles = std::mem::take(&mut *self.ledger_threads.lock().unwrap_or_else(|e| e.into_inner()));
            for handle in handles {
                if handle.thread().id() != std::thread::current().id() {
                    let _ = handle.join();
                }
            }
        }
        if let Some(ForeignWatch { signal, stop, thread }) = self.foreign_watch.lock().unwrap_or_else(|e| e.into_inner()).take() {
            stop.store(true, Ordering::Release);
            signal.set();
            if thread.thread().id() != std::thread::current().id() {
                let _ = thread.join();
            }
        }
    }

    /// Halts speculative load-ahead and terminates all idle GPU executors and idle supervised
    /// node-wide daemons (`registered_lane_stream_count() == 0`) without stopping the pool or
    /// disturbing active foreground runs (`POST /v1/evict`, ev-025).
    pub(crate) fn evict_idle(&self) -> io::Result<api::machine::Evicted> {
        self.halt_all_ahead();
        let victims: Vec<Session> = {
            let mut sessions = self.sessions.lock().unwrap();
            let mut drained: Vec<Session> = std::mem::take(&mut *sessions).into_values().collect();
            let mut deviceless = self.deviceless.lock().unwrap();
            drained.extend(deviceless.drain(..));
            drained
        };
        let mut evicted_executors = 0u32;
        let mut retired = Vec::with_capacity(victims.len());
        let mut first_error = None;
        for session in victims {
            let (plan, start) = (session.env.clone(), session.start);
            let lane_attached = session.executor.is_lane_attached();
            let birth = session.executor.birth.clone();
            let births = session_exit_births(&session);
            let terminated = self.terminate_session_executor(
                session.executor,
                &format!("evicting idle executor {plan}"),
            );
            self.retire_lane_session(&plan, start, &birth, lane_attached);
            if let Err(error) = terminated {
                tracing::warn!("evicting idle executor of {plan}: {error}");
                if first_error.is_none() {
                    first_error = Some(error);
                }
            } else {
                evicted_executors = evicted_executors.saturating_add(1);
            }
            if !births.is_empty() {
                retired.push((plan, start, births));
            }
        }
        if !retired.is_empty() {
            let deadline = Instant::now() + std::time::Duration::from_secs(5);
            while Instant::now() < deadline {
                if retired
                    .iter()
                    .flat_map(|(_, _, births)| births.iter())
                    .all(|birth| birth.ended().unwrap_or(true))
                {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
            for (plan, start, births) in &retired {
                self.retire(plan, *start, births);
            }
            self.ledgers_exited();
            self.idle_changed();
        }
        if let Some(error) = first_error {
            return Err(error);
        }
        let active_runs = self.lanes.lock().unwrap().len() as u32;
        Ok(api::machine::Evicted {
            evicted_executors,
            evicted_daemons: 0,
            active_runs,
        })
    }

    /// Terminates all idle native executor sessions (`sessions` + `deviceless`) and waits
    /// (bounded 5s) for process exit and GPU memory release without stopping the pool.
    /// Called during live Strassen hot-swap after `Updates::drain()` has closed admission.
    pub(crate) fn retire_native_executors(&self) -> io::Result<()> {
        self.retire_native_executors_inner(true)
    }

    fn retire_native_executors_inner(&self, _retire_node_daemons: bool) -> io::Result<()> {
        // Clear cached worker Hello observations and on-disk sidecar stamps so hot-swapped
        // kernels immediately reflect their new SHA-256 on `/v1/status` (`cl-1446`).
        self.strassen_capabilities.lock().unwrap().clear();
        self.active_sidecar_cache.clear();
        let mut victims: Vec<Session> = Vec::new();
        {
            let mut sessions = self.sessions.lock().unwrap();
            let keys: Vec<SessionKey> = sessions
                .iter()
                .filter(|(_, session)| session.is_native())
                .map(|(key, _)| key.clone())
                .collect();
            for key in keys {
                if let Some(session) = sessions.remove(&key) {
                    victims.push(session);
                }
            }
        }
        {
            let mut deviceless = self.deviceless.lock().unwrap();
            let mut idx = 0;
            while idx < deviceless.len() {
                if deviceless[idx].is_native() {
                    victims.push(deviceless.remove(idx));
                } else {
                    idx += 1;
                }
            }
        }
        let mut retired = Vec::with_capacity(victims.len());
        let mut first_error = None;
        for session in victims {
            let (plan, start) = (session.env.clone(), session.start);
            let lane_attached = session.executor.is_lane_attached();
            let birth = session.executor.birth.clone();
            let births = session_exit_births(&session);
            let terminated = self.terminate_session_executor(
                session.executor,
                &format!("retiring idle native executor {plan}"),
            );
            self.retire_lane_session(&plan, start, &birth, lane_attached);
            if let Err(error) = terminated {
                tracing::warn!("retiring idle native executor of {plan}: {error}");
                if first_error.is_none() {
                    first_error = Some(error);
                }
            }
            if !births.is_empty() {
                retired.push((plan, start, births));
            }
        }
        if retired.is_empty() {
            return match first_error {
                Some(error) => Err(error),
                None => Ok(()),
            };
        }
        let deadline = Instant::now() + std::time::Duration::from_secs(5);
        while Instant::now() < deadline {
            if retired
                .iter()
                .flat_map(|(_, _, births)| births.iter())
                .all(|birth| birth.ended().unwrap_or(true))
            {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        for (plan, start, births) in &retired {
            self.retire(plan, *start, births);
        }
        self.ledgers_exited();
        self.idle_changed();
        if let Some(error) = first_error {
            return Err(error);
        }
        let lingering: Vec<u32> = retired
            .iter()
            .flat_map(|(_, _, births)| births.iter())
            .filter(|birth| !birth.ended().unwrap_or(true))
            .map(|birth| birth.pid)
            .collect();
        if !lingering.is_empty() {
            return Err(io::Error::other(format!(
                "idle native executor(s) did not exit within 5s: {lingering:?}"
            )));
        }
        Ok(())
    }

    pub(crate) fn stop(&self) -> io::Result<()> {
        let sessions = {
            let mut sessions = self.sessions.lock().unwrap();
            self.stopped.store(true, Ordering::Release);
            std::mem::take(&mut *sessions)
        };
        let mut first_error = None;
        let mut record = |res: io::Result<()>| {
            if let Err(error) = res {
                if first_error.is_none() {
                    first_error = Some(error);
                }
            }
        };
        let deviceless = std::mem::take(&mut *self.deviceless.lock().unwrap());
        for mut session in sessions.into_values().chain(deviceless) {
            let (plan, start) = (session.env.clone(), session.start);
            let _retained_lease = session.retained_host_lease.take();
            record(session.executor.terminate().map(|_| ()));
            drop(_retained_lease);
            self.ended(&plan, start);
        }
        self.strassen_capabilities.lock().unwrap().clear();
        self.active_sidecar_cache.clear();
        self.store_writer.lock().unwrap().take();
        self.stop_watchers();
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// A new executor root and its socket path. The socket is named through this process's
    /// descriptor of the root (Linux `sun_path` limit).
    /// Its root is with its code (cl-984): the machine's for an installed package, its project's (`.vault-machine/executors`)
    /// for a project's own code, whose interface, logs and caches are the project's.
    fn executor_endpoint(&self, _held: &HeldGeneration) -> io::Result<(PathBuf, PathBuf, File)> {
        self.endpoint_in(None)
    }

    fn endpoint_in(&self, area: Option<&Path>) -> io::Result<(PathBuf, PathBuf, File)> {
        let base = match area {
            Some(area) => area.join("executors"),
            None => match &self.config.ephemeral_root {
                Some(ephemeral) => ephemeral.join("executors"),
                None => self.root.clone(),
            },
        };
        fs::create_dir_all(&base)?;
        let root = base.join(crate::uuid::simple());
        fs::create_dir(&root)?;
        let directory = platform::durable::open_dir(&root)?;
        // Linux names it through this process's descriptor of the root; elsewhere it is the
        // root's own, or a short private one when that is too long. A project's may be on a filesystem that holds no
        // socket inode (securefs): its socket is a short one outside, named by a digest.
        #[cfg(target_os = "linux")]
        let socket = match area {
            Some(_) => crate::device_executor::socket_path(&root, "executor")?,
            None => PathBuf::from(format!("/proc/{}/fd/{}/executor", std::process::id(), std::os::fd::AsRawFd::as_raw_fd(&directory))),
        };
        #[cfg(not(target_os = "linux"))]
        let socket = crate::device_executor::socket_path(&root, "executor")?;
        Ok((root, socket, directory))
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

    /// The machine's executor of `held` on the lane from `start`: every project's runs share it, each call in its own
    /// scratch inside its project (cl-984). Its own files are with its code: a project's own code's executor keeps its JIT
    /// scope (bytecode, compiler caches, temporary files), home and working directory in that project, as it does its root;
    /// the kernel store is the machine's.
    /// Registers an on-demand GPU sidecar self-healer consulted before spawning native executors
    /// and after any sidecar missing/ABI failure.
    pub(crate) fn set_sidecar_healer(
        &self,
        healer: Arc<crate::machine::local_sidecars::SidecarHealer>,
    ) {
        *self.sidecar_healer.lock().unwrap() = Some(healer);
    }

    fn executor_environment_with_sidecars(&self) -> (BTreeMap<String, String>, Option<PathBuf>) {
        let mut environment = self.config.environment.clone();
        let mut sidecar_dir = self.config.sidecar_dir.clone();
        let healer = self.sidecar_healer.lock().unwrap().clone();
        if let Some(healer) = healer {
            match healer.ensure_ready() {
                Some(provisioned) => {
                    crate::machine::local_sidecars::apply_executor_env_refresh(
                        &mut environment,
                        &provisioned,
                    );
                    sidecar_dir = Some(provisioned.lib_dir);
                }
                None => {
                    // Fail closed: never fall back to a stale cached sidecar directory when
                    // strict kernel verification/healing failed.
                    sidecar_dir = None;
                }
            }
        }
        (environment, sidecar_dir)
    }

    fn maybe_heal_sidecars_after_error(&self, message: &str) {
        if !crate::machine::local_sidecars::is_sidecar_error(message) {
            return;
        }
        let healer = self.sidecar_healer.lock().unwrap().clone();
        if let Some(healer) = healer {
            if healer.heal_after_error(message) {
                let pool_idle = self.lanes.lock().unwrap().is_empty();
                let _ = self.retire_native_executors_inner(pool_idle);
            }
        }
    }

    fn executor_config(
        &self,
        held: &HeldGeneration,
        root: PathBuf,
        socket: PathBuf,
        start: usize,
        degree: u32,
    ) -> io::Result<ExecutorConfig> {
        let mut seal = Seal::prepare(&self.root, &self.incarnation, &held.record.identity, &self.lane_devices(start, degree)?)?;
        // A group's NCCL seal (NVLS off, peer memory only over NVLink).
        seal.group = degree > 1;
        seal.tensorfs_home = Some(self.store.root().to_path_buf());
        seal.ephemeral_tmp = self.ephemeral_tmp()?;
        let (environment, sidecar_dir) = self.executor_environment_with_sidecars();
        let native = held.record.native_executor.clone().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "This cached package installation uses the retired Python runtime and can no longer run. Retry the run to reinstall the native version.",
            )
        })?;
        Ok(ExecutorConfig {
            native,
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
            llm_bin: self.config.llm_bin.clone(),
        })
    }

    /// The installed package interface, written where the executor reads it, scoped per
    /// `(generation, application)` so multiple packages sharing one unified `cozy-runtime`
    /// process never overwrite each other's interface file.
    fn interface_file(
        &self,
        executor: &DeviceExecutor,
        held: &HeldGeneration,
    ) -> io::Result<PathBuf> {
        let key = format!("{}\0{}", held.record.identity, held.record.application);
        let tag = &tensorfs::sha256::hex_digest(key.as_bytes())[..16];
        let path = executor.root_path().join(format!("package-interface-{tag}.json"));
        if !path.exists() {
            fs::write(&path, serde_json::to_vec(&held.record.interface)?)?;
        }
        Ok(path)
    }
    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        engine: &Arc<Engine>,
        id: &str,
        held: HeldGeneration,
        plan: Plan,
        start: usize,
        calls: Option<&Arc<crate::calls::Calls>>,
        permit: Option<&mut Permit>,
    ) -> io::Result<Option<Postprocess>> {
        let key = plan.executor.clone();
        let run_key = engine.run_key(id);
        let mut disposition = Disposition::default();
        if plan.degree > 0 {
            self.lanes.lock().unwrap().insert(run_key.clone(), start..start + plan.degree as usize);
        }
        let mut result = self.run_on(engine, id, held, plan, start, calls, &mut disposition, permit);
        let lane = self.lanes.lock().unwrap().remove(&run_key);
        self.unstepped(&run_key);
        if let (Ok(Some(post)), Some(lane)) = (&mut result, lane) {
            self.report_faults(lane, post);
        }
        self.finish_returned(engine, id, &key, start, &disposition)?;
        engine.drop_scratch(id);
        let sidecar_msg = disposition
            .sidecar_error()
            .map(str::to_owned)
            .or_else(|| {
                result
                    .as_ref()
                    .err()
                    .map(ToString::to_string)
                    .filter(|m| crate::machine::local_sidecars::is_sidecar_error(m))
            });
        if let Some(msg) = sidecar_msg {
            self.maybe_heal_sidecars_after_error(&msg);
        }
        result
    }

    pub(crate) fn memo_for_private(&self, scope: &api::machine::LocalPrivateStorage) -> io::Result<Arc<crate::memo::Memo>> {
        let key = (scope.project_id.clone(), scope.generation);
        let mut memos = self.private_memos.lock().unwrap();
        if let Some(memo) = memos.get(&key) { return Ok(memo.clone()); }
        let memo = Arc::new(crate::memo::Memo::open(crate::private_io::root(scope)?.join("stage-memo"))?);
        memos.insert(key, memo.clone());
        Ok(memo)
    }

    /// The caller first proves this project has no active work/finalization. Public executors are untouched.
    pub(crate) fn close_private_namespace(&self, scope: &api::machine::LocalPrivateStorage) -> io::Result<()> {
        self.close_project_namespace(&scope.project_id)
    }

    /// Project `id`'s executors and memo tier go: its storage closes, or its folder is gone (cl-1031).
    /// Also sends `Command::ForgetProject` to every live shared node daemon so Tier-0 stage memo
    /// and pre-encode caches for `id` are dropped before lock/seal completes (`cl-1416` / RB-3).
    pub(crate) fn close_project_namespace(&self, id: &str) -> io::Result<()> {
        let id = &id.to_owned();
        let keys: Vec<_> = self
            .sessions
            .lock()
            .unwrap()
            .iter()
            .filter(|(_, session)| {
                session.private_project.as_ref() == Some(id)
                    || session.touched_projects.contains(id.as_str())
                    || session.executor.touches_project(id.as_str())
            })
            .map(|(key, _)| key.clone())
            .collect();
        for key in keys {
            self.end_session(&key);
        }
        let cpu: Vec<_> = self
            .deviceless
            .lock()
            .unwrap()
            .extract_if(.., |session| {
                session.private_project.as_ref() == Some(id)
                    || session.touched_projects.contains(id.as_str())
                    || session.executor.touches_project(id.as_str())
            })
            .collect();
        for session in cpu {
            let (plan, start) = (session.env.clone(), session.start);
            session.executor.terminate()?;
            self.ended(&plan, start);
        }
        self.reap();
        if self.leaders.lock().unwrap().values().any(|leader| leader.private_project.as_ref() == Some(id) && !leader.birth.ended().unwrap_or(false)) {
            return Err(io::Error::new(io::ErrorKind::ResourceBusy, "a private executor has not exited"));
        }
        self.private_memos.lock().unwrap().retain(|(project, _), _| project != id);
        Ok(())
    }

    /// A run ending on these GPUs carries what the driver said there that failed no run.
    fn report_faults(&self, lane: std::ops::Range<usize>, post: &mut Postprocess) {
        let mut unreported = self.unreported.lock().unwrap();
        let said: Vec<serde_json::Value> = unreported.extract_if(.., |(device, _)| lane.contains(device))
            .map(|(_, fault)| serde_json::json!({
                "field": "gpu", "kind": "warn", "requested": "", "applied": "", "reason": fault, "source": "driver",
            }))
            .collect();
        match &mut post.reply.adjustments {
            serde_json::Value::Array(rows) => rows.extend(said),
            other if !said.is_empty() => *other = serde_json::Value::Array(said),
            _ => {}
        }
    }

    /// One call on the lane from `start` (none, deviceless): an idle executor of its environment
    /// there leaves the pool for the call (or one starts), and comes back once it served it.
    #[allow(clippy::too_many_arguments)]
    fn run_on(
        &self,
        engine: &Arc<Engine>,
        id: &str,
        held: HeldGeneration,
        plan: Plan,
        start: usize,
        calls: Option<&Arc<crate::calls::Calls>>,
        disposition: &mut Disposition,
        mut permit: Option<&mut Permit>,
    ) -> io::Result<Option<Postprocess>> {
        let private = engine.private_storage(id)?;
        // Retain the exact cancellation object registered for this invocation. Removing its
        // map entry cannot revoke a Halt clone another thread already took.
        let cancellation = Mutex::new(None::<Cancellation>);
        // A cancel ends the call's executor and children with it.
        let stops = |cancel: Cancellation| {
            cancel.serve(id);
            *cancellation.lock().unwrap() = Some(cancel.clone());
            let (request, calls) = (id.to_string(), calls.map(Arc::downgrade));
            Arc::new(move || {
                let canceled = cancel.cancel(&request);
                if let Some(calls) = calls.as_ref().and_then(std::sync::Weak::upgrade) {
                    calls.stop_children(&request);
                }
                canceled
            })
        };
        let (key, degree) = (SessionKey::new(&plan.executor, start), plan.degree);
        let retained = match degree {
            0 => {
                let mut idle = self.deviceless.lock().unwrap();
                idle.retain(|session| !session.executor.birth.ended().unwrap_or(true));
                let newest = idle.iter().rposition(|s| s.env == plan.executor && s.loaded.contains_key(&plan.construction))
                    .or_else(|| idle.iter().rposition(|s| s.env == plan.executor));
                newest.map(|at| idle.remove(at))
            }
            _ => {
                self.reap();
                self.sessions.lock().unwrap().remove(&key)
            }
        };
        if retained.is_some() {
            self.idle_changed();
        }
        // A request that loads models and starts cold (a new executor, or its models not loaded in the one it takes): from here
        // until they are loaded, no background download takes the disk, the link or the page cache from it (cl-1118).
        let request = engine.get(id).is_ok_and(|record| !record.invocation.background);
        let loads = request && (!plan.slots.is_empty() || !plan.sources.is_empty());
        let cold = loads && retained.as_ref().is_none_or(|session| !session.started || !session.loaded.contains_key(&plan.construction));
        let starting = cold.then(tensorfs::fetch::starting);
        let session = match retained {
            Some(mut session) => {
                if let Some(lease) = session.retained_host_lease.take() {
                    if let Some(permit) = permit.as_deref_mut() {
                        permit.absorb_session_lease(lease);
                    }
                }
                *disposition = Disposition::Unknown(session_exit_births(&session));
                engine.register_managed(
                    id,
                    session.executor.birth.clone(),
                    stops(session.executor.cancellation()),
                )?;
                session
            }
            None => {
                let llm_host_bytes =
                    self.plan_llm_host_ram_bytes(&plan, held.record.native_executor.as_ref());
                if llm_host_bytes > 0 {
                    let owns_lane_exclusively =
                        permit.as_deref().is_none_or(|p| !p.is_shared_interactive());
                    self.retire_idle_cozy_llama_on_other_lanes(
                        start,
                        Some(&plan.executor),
                        llm_host_bytes,
                        owns_lane_exclusively,
                        permit.as_deref_mut().and_then(|p| p.host_grant.as_mut()),
                        llm_host_bytes,
                    );
                }
                if let Some(permit) = permit.as_deref_mut() {
                    permit.refresh_host_grant_if_short();
                }
                say(engine, id, "starting the executor");
                let born = Mutex::new(vec![]);
                let on_birth = |birth: &Birth, cancel: &Cancellation| {
                    born.lock().unwrap().extend(executor_births(birth));
                    engine.register_managed(id, birth.clone(), stops(cancel.clone()))
                };
                let created = self.new_session(engine, &held, &plan, start, on_birth);
                let births: Vec<Birth> = born.into_inner().unwrap();
                *disposition = Disposition::Unknown(births.clone());
                match created {
                    Err(error) if error.kind() == io::ErrorKind::Unsupported => {
                        let outcome = Outcome::Failed(Failure::machine("executor_unsupported", error.to_string()));
                        if births.is_empty() {
                            engine.finish(id, outcome)?;
                        } else {
                            engine.defer_completion(id, outcome, births)?;
                        }
                        return Ok(None);
                    }
                    session => session?,
                }
            }
        };
        *disposition = Disposition::Unknown(session_exit_births(&session));
        // A project's call keeps its files in its project only on a Runtime with per-call scratch (cl-1055): on an older one they'd land
        // in this executor's own folders, so it doesn't start. Calcifer moves the machine first; this is for what got past that.
        if private.is_some()
            && !held.record.is_native()
            && !api::release::on_runtime_minor(&session.executor.hello.runtime_version)
        {
            let said = format!("this machine's Runtime {} can't keep a project's files in the project: `cozy machine update local` moves it",
                session.executor.hello.runtime_version);
            if let Some(cancel) = cancellation.lock().unwrap().as_ref() { cancel.disable(); }
            engine.returned_managed(id, &session.executor.birth)?;
            *disposition = self.keep_idle_with_permit(engine, session, permit.as_deref_mut())?;
            engine.finish(id, Outcome::Failed(Failure::machine("runtime_outdated", said)))?;
            return Ok(None);
        }
        // A shared executor's memoized stages are this run's project's, or the machine's for a run of none (cl-984).
        let mut session = session;
        let actor = engine.get(id).ok().and_then(|record| record.submission).map(|s| s.actor).unwrap_or_default();
        if let Some(scope) = &private {
            session.touched_projects.insert(scope.project_id.clone());
            if !session.executor.is_lane_attached() {
                session.private_project = Some(scope.project_id.clone());
                if let Some(leader) = self.leaders.lock().unwrap().get_mut(&session.executor.birth.pid) {
                    leader.private_project = Some(scope.project_id.clone());
                }
            }
        }
        session.user.get_or_insert_default().scope = (actor, private.as_ref().map(|scope| scope.project_id.clone()));
        session.executor.keep_memo(match &private { Some(scope) => Some(self.memo_for_private(scope)?), None => self.memo.clone() });
        // A development Runtime build is named by its build, not only its version.
        let hello = &session.executor.hello;
        let build = &held.record.runtime_build;
        let runtime = match build.split_once('+') {
            Some((version, _)) if version == hello.runtime_version => build.clone(),
            _ => hello.runtime_version.clone(),
        };
        let facts = crate::journal::ExecutorFacts::observed(session.executor.birth.pid, runtime, hello.tensorfs_version.clone());
        if !engine.authorize_managed(id, Some(facts))? {
            if let Some(cancel) = cancellation.lock().unwrap().as_ref() { cancel.disable(); }
            *disposition = if degree > 0 { self.retire_canceled(engine, id, session) }
                else {
                    engine.returned_managed(id, &session.executor.birth)?;
                    self.keep_idle_with_permit(engine, session, permit.as_deref_mut())?
                };
            engine.finish_stopped(id)?;
            return Ok(None);
        }
        let fresh = plan.clone();
        // Its models stay held until its executor holds them, a fresh one's too when this one never started it (tfs-302).
        let fetch = calls.map(|calls| engine.get(id).map(|record| calls.fetch(&record))).transpose()?;
        let error = {
            let mut session = session;
            let mut sidecar_error: Option<String> = None;
            match self.call(
                engine,
                id,
                &held,
                plan,
                &mut session,
                false,
                calls,
                fetch.clone(),
                starting,
                Some(&mut sidecar_error),
                permit.as_deref_mut(),
            ) {
                Ok(post) => {
                    // Serialize against any old in-flight Halt before the executor becomes
                    // available to a new invocation. Late clones are harmless after this.
                    if let Some(cancel) = cancellation.lock().unwrap().as_ref() { cancel.disable(); }
                    // A caller can submit again as soon as finish publishes. Its predecessor
                    // must already be idle, or gone if it cannot be reused. A call that stopped when
                    // asked leaves its executor as a failure does (cl-1154).
                    let settled = if post.is_none() && degree > 0 && session.executor.killed() && engine.get(id)?.cancel_actor.is_some() {
                        self.retire_canceled(engine, id, session)
                    } else {
                        engine.returned_managed(id, &session.executor.birth)?;
                        self.keep_idle_with_permit(engine, session, permit.as_deref_mut())?
                    };
                    *disposition = settled.with_sidecar_error(sidecar_error);
                    return Ok(post);
                }
                Err(error) => {
                    let births = session_exit_births(&session);
                    *disposition = Disposition::Unknown(births);
                    let _retained_lease = session.retained_host_lease.take();
                    if undelivered(&error) {
                        let (err, _, _) = ending(error, session.executor, None);
                        drop(_retained_lease);
                        err
                    } else {
                        let (err, _) = ended_with(engine, id, error, session.executor, None);
                        drop(_retained_lease);
                        return Err(err);
                    }
                }
            }
        }; // the rest of the ended session (sources, grants) goes here
        // Never started: once that exit is observed, this dispatch runs it on a fresh executor
        // (cold, so a second loss is FAILED). An unproven exit stays charged.
        if !undelivered(&error) || engine.get(id)?.pending_completion.is_some() {
            return Err(error);
        }
        tracing::warn!("execution {id}: {error}; starting it on a fresh executor");
        if let Disposition::Unknown(births) = disposition {
            self.retire_returned(&fresh.executor, start, births);
        }
        if !engine.redeliver(id)? {
            return Ok(None); // canceled meanwhile
        }
        self.run_on(engine, id, held, fresh, start, calls, disposition, permit)
    }

    /// Allocate the next strictly monotonic worker incarnation (`>= 1`) for the GPU lane
    /// `(start, degree)` (`scheduler-nccl.md` Finding #4). Multi-GPU lanes advance every covered
    /// GPU past their shared maximum so each GPU receives a strictly higher incarnation.
    ///
    /// Persists atomically to `worker-incarnations.json` BEFORE committing the in-memory
    /// advance (except in `zero_trace` mode, which stays strictly in-memory with zero disk I/O),
    /// failing closed on write/rename errors rather than silently risking incarnation reuse.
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
        let mut counters = self.worker_incarnations.lock().unwrap();
        let current = keys
            .iter()
            .filter_map(|k| counters.get(k).copied())
            .max()
            .unwrap_or(0);
        let next = current.saturating_add(1).max(1);
        let mut updated = counters.clone();
        for key in keys {
            updated.insert(key, next);
        }
        if !self.config.zero_trace {
            save_worker_incarnations(&self.root, &updated)?;
        }
        *counters = updated;
        Ok(next)
    }

    /// Launch an isolated per-GPU pure-executor worker for `plan`'s environment (`cl-1443`,
    /// Option B) and open its selected metadata sources and CPU-buffer grants.
    fn new_session(
        &self,
        engine: &Arc<Engine>,
        held: &HeldGeneration,
        plan: &Plan,
        start: usize,
        on_birth: impl Fn(&Birth, &Cancellation) -> io::Result<()>,
    ) -> io::Result<Session> {
        let launched = Instant::now();
        let (root, socket, directory) = self.executor_endpoint(held)?;
        let config = self.executor_config(held, root, socket, start, plan.degree)?;
        let is_strassen = !matches!(config.native, crate::native_executor::NativeExecutor::Llm(_));
        // An exclusive scheduler grant is not proof that a capped model fits
        // in this container. Refuse before spawning, without changing placement.
        #[cfg(target_os = "linux")]
        if let Some(cap) = self.config.gpu_memory_limit.filter(|&n| !is_strassen && n > 0) {
            let host = varena::ledger::host::budget();
            executor_api::admit_llm_offload(plan_gpu_bytes(plan), cap, host.room())
                .map_err(|e| io::Error::other(Refused {
                    code: "insufficient_host_ram".into(), detail: e.to_string(),
                }))?;
        }
        let assigned_incarnation = if is_strassen {
            Some(self.next_worker_incarnation(start, plan.degree)?)
        } else {
            None
        };
        let mut executor = DeviceExecutor::spawn_owned_with_incarnation(
            config,
            assigned_incarnation,
            &self.launcher,
            &on_birth,
        )?;
        let worker_incarnation = if executor.hello.worker_incarnation > 0 {
            executor.hello.worker_incarnation
        } else {
            assigned_incarnation.unwrap_or(0)
        };
        if let Some(native) = held.record.native_executor.as_ref() {
            self.record_strassen_hello(native, &executor.hello);
        }
        executor.retain_until_exit(directory);
        let mode = "native";
        let launch = Launch {
            mode,
            ms: launched.elapsed().as_secs_f64() * 1e3,
            start_ms: 0.0,
            start: vec![],
        };
        executor.retain_until_exit(WakeOnExit(Arc::downgrade(engine)));
        // A single process's Runtime that takes `release` lets an idle construction go while it runs another (tfs-303).
        let lane_key = SessionKey::new(&plan.executor, start);
        let line = (executor.hello.releases > 0
            && (plan.degree <= 1 || executor.hello.option_b_worker > 0))
            .then(|| executor.line());
        let writer_weak = self.store_writer().as_ref().map(Arc::downgrade);
        if executor.is_lane_attached() {
            let mut models = self.models.lock().unwrap();
            let entry = models.entry(executor.birth.pid).or_default();
            if let Some(line) = line { entry.extra_lines.insert(lane_key.clone(), line); }
            entry.hello_leases.extend(executor.hello.active_leases.iter().cloned());
            drop(models);
            executor.retain_until_exit(ModelsEntry(Arc::downgrade(&self.models), executor.birth.pid, Some(lane_key.clone()), writer_weak));
        } else {
            self.models.lock().unwrap().insert(executor.birth.pid, ExecutorModels {
                line, hello_leases: executor.hello.active_leases.clone(), ..Default::default()
            });
            executor.retain_until_exit(ModelsEntry(Arc::downgrade(&self.models), executor.birth.pid, None, writer_weak));
        }
        executor.keep_memo(self.memo.clone());
        if plan.degree > 0 {
            let exact = Exact::open(&executor.birth)?.ok_or_else(|| io::Error::other("executor exited before its start"))?;
            let (tenant_start, tenant_width) = if executor.is_lane_attached() {
                (0, self.devices.len().max(1))
            } else {
                (start, plan.degree as usize)
            };
            let tenant = Tenant { plan: plan.executor.clone(), start: tenant_start, width: tenant_width, exact };
            self.tenants.lock().unwrap().insert(executor.birth.pid, tenant);
            let leader = Leader {
                private_project: None,
                birth: executor.birth.clone(), env: plan.executor.clone(), constructions: Default::default(), start,
                degree: plan.degree as usize,
                lookahead: (plan.degree == 1).then(|| executor.lookahead()),
                prewarm: (executor.hello.prewarms > 0 && plan.degree <= 1).then(|| executor.line()),
            };
            if executor.is_lane_attached() {
                self.lane_leaders.lock().unwrap().insert(lane_key, leader);
            } else {
                self.leaders.lock().unwrap().insert(executor.birth.pid, leader);
            }
        }
        let selections = plan.selections();
        let id = self.serving.next.fetch_add(1, Ordering::Relaxed);
        self.serving.held.lock().unwrap().insert(
            id,
            selections.iter().map(|s| s.manifest.clone()).collect(),
        );
        // Kept until the process is seen to exit, not until its session is dropped: an
        // executor whose exit is unproven may still read these files.
        executor.retain_until_exit(ServingHold {
            serving: self.serving.clone(),
            id,
        });
        Ok(Session {
            private_project: None,
            touched_projects: Default::default(),
            env: plan.executor.clone(),
            start,
            generation: plan.generation.clone(),
            application: held.record.application.clone(),
            degree: plan.degree,
            started: false,
            loaded: BTreeMap::new(),
            loaded_apps: BTreeMap::new(),
            loaded_manifests: BTreeMap::new(),
            executor,
            used: Instant::now(),
            launch,
            serving: id,
            kernels_absent: String::new(),
            user: None,
            built: Default::default(),
            llm_host_bytes: 0,
            loaded_host_bytes: BTreeMap::new(),
            last_host_ram_credit_bytes: None,
            retained_host_lease: None,
            worker_incarnation,
        })
    }

    /// Start the process once, load the plan's construction into it once and invoke it, active
    /// (unless `load_only`: a prewarm). A known outcome stays in the journal until run_on returns
    /// its executor idle or proves its teardown ended. `cold` holds every background download until
    /// its models are loaded (cl-1118).
    #[allow(clippy::too_many_arguments)]
    fn call(
        &self,
        engine: &Arc<Engine>,
        id: &str,
        held: &HeldGeneration,
        plan: Plan,
        session: &mut Session,
        load_only: bool,
        calls: Option<&Arc<crate::calls::Calls>>,
        _fetch: Option<Arc<crate::access::Fetch>>,
        cold: Option<tensorfs::fetch::Starting>,
        sidecar_error: Option<&mut Option<String>>,
        mut permit: Option<&mut Permit>,
    ) -> io::Result<Option<Postprocess>> {
        let (start, degree) = (session.start, plan.degree);
        let plan_weights = plan_gpu_bytes(&plan);
        if plan_weights > 0 {
            session
                .loaded_host_bytes
                .insert(plan.construction.clone(), plan_weights);
        }
        let llm_host_bytes =
            self.plan_llm_host_ram_bytes(&plan, held.record.native_executor.as_ref());
        if llm_host_bytes > 0 {
            let owns_lane_exclusively =
                permit.as_deref().is_none_or(|p| !p.is_shared_interactive());
            self.retire_idle_cozy_llama_on_other_lanes(
                start,
                Some(&plan.executor),
                llm_host_bytes,
                owns_lane_exclusively,
                permit.as_deref_mut().and_then(|p| p.host_grant.as_mut()),
                llm_host_bytes,
            );
            session.llm_host_bytes = session.llm_host_bytes.max(llm_host_bytes);
        }
        // Weightless plans hold their GPUs in one process without forming a group.
        let ranks = if plan.slots.is_empty() { 1 } else { degree.max(1) };
        if degree > 0 {
            if !session.started && ranks > 1 {
                self.prepare_group_start(engine, id, session)?;
            } else {
                let incoming_vram_bytes = plan_gpu_bytes_for_executor(
                    &plan,
                    held.record.native_executor.as_ref(),
                );
                self.prepare_gpu_call_for_bytes(engine, id, session, incoming_vram_bytes)?;
            }
        }
        let construction = plan.construction.clone();
        // Live before what it let go is read: a release after this refuses its construction (tfs-303).
        let _live = self.live(session.executor.birth.pid, &construction);
        self.released(session);
        let gpus = self.lane(start, degree)?;
        // Its GPUs' readings (recorded ones, under `machine.gpu_samples`): one slowed most of its load (heat, a host's power limit) warns as it goes.
        let samples = self.config.gpu_samples.as_deref().and_then(crate::slowed::samples);
        let replayed = samples.is_some();
        let hot: platform::gpu::Slowed = {
            let (engine, id) = (engine.clone(), id.to_owned());
            let vault_scope = crate::sealed_vault::current_scope()
                .or_else(|| engine.vault_scope_for_run(&id));
            let private = crate::private_io::current();
            Box::new(move |used: &platform::gpu::Used| {
                crate::sealed_vault::within_optional_scope(vault_scope.clone(), || {
                    crate::private_io::within(private.clone(), || {
                        crate::slowed::ran(&engine, &id, std::slice::from_ref(used), replayed, false);
                    });
                });
            })
        };
        let driver = match samples {
            Some(samples) => platform::gpu::Peak::replay(samples, Some(hot)),
            None => platform::gpu::Peak::watch(gpus.iter().map(|d| d.entry.clone()).collect(), Some(hot)),
        };
        // A call begins: the host is looked at before it grows.
        self.nudge_host();
        let retained = session.started;
        if retained {
            session.executor.begin_request();
        }
        // A retained executor that went away while idle: this call's first command enters no
        // handler (Load and PrepareRequest alike), so the attempt never started (`run_on`).
        let before_entry = |error: io::Error| match retained && channel_lost(&error) {
            true => io::Error::other(Undelivered(format!("retained executor cannot prepare this request before entry: {error}"))),
            false => error,
        };
        let lane = self.lane_devices(start, degree)?;
        let target_devices =
            self.lane_target_devices(start, gpus, session.executor.is_lane_attached());
        let mut callbacks = Callbacks {
            engine,
            pool: self,
            id,
            seen: Default::default(),
            generation: &held.record,
            spool: None,
            caller: None,
            calls,
            host: self.host.as_deref(),
            reported_busy_without_progress: false,
        };
        if !session.started {
            if !load_only {
                say(engine, id, "starting the executor");
            }
            // Runtime initializes and validates its allocator. Engine schedules device work
            // and owns no allocator-specific protocol or backend-name admission gate.
            let interface_path = self.interface_file(&session.executor, held)?;
            let wasm = held
                .record
                .native_executor
                .as_ref()
                .and_then(|n| n.wasm_module());
            let starting = Instant::now();
            // Each executor owns its GPU allocations. The existing GPU permits schedule
            // calls; no page manager, CUDA handle transport or second admission loop runs here.
            let started = command_ok(session.executor.command(
                &Command::Start(Start {
                    devices: lane.clone(),
                    application: held.record.application.clone(),
                    package_interface: interface_path.clone(),
                    call_interfaces: crate::calls::call_interfaces(held),
                    constructions: constructions(&plan),
                    memo: session.executor.memo_settings(),
                    gpu_memory_limit: self.config.gpu_memory_limit,
                    shared: self.config.host.mode == HostMode::Shared,
                    display_limit: self.display_limit(&lane),
                    display_pace: self.display_pace(gpus),
                    dev: self.config.cuda_graph_replay_audit,
                    wasm_module: wasm.map(|(p, _)| p.to_path_buf()),
                    wasm_sha256: wasm.map(|(_, s)| s.to_owned()),
                }),
                &mut callbacks,
            )?)?;
            session.launch.start_ms = starting.elapsed().as_secs_f64() * 1e3;
            session.kernels_absent.clone_from(&started.kernels_absent);
            if degree > 0 {
                crate::slowed::started(&started.kernels_absent);
            }
            session.launch.start =
                serde_json::from_value(started.stages.clone()).unwrap_or_default();
            if session.launch.mode == "spawn" {
                crate::machine::speed::imported(std::time::Duration::from_secs_f64(session.launch.ms / 1e3), &session.launch.start);
            }
            session.started = true;
        }
        if !session.loaded.contains_key(&construction) {
            // Ensure this package's interface JSON is written to its own per-app file inside the
            // executor's root and hold this generation alive until the unified process exits.
            let interface_path = self.interface_file(&session.executor, held)?;
            session.executor.retain_until_exit(held.retention());
            let construction_manifests: Vec<String> =
                plan.selections().into_iter().map(|s| s.manifest).collect();
            // Its manifests are held against storage reclaim for as long as the process lives.
            if let Some(manifests) = self.serving.held.lock().unwrap().get_mut(&session.serving) {
                for manifest in &construction_manifests {
                    if !manifests.contains(manifest) {
                        manifests.push(manifest.clone());
                    }
                }
            }
            if !load_only && !plan.slots.is_empty() {
                say(engine, id, &loading_models_stage(&plan.slots, start, degree));
            }
            // The request's signer, whose capability the Runtime keeps apart.
            let actor = engine.get(id).ok().and_then(|record| record.submission).map(|s| s.actor).unwrap_or_default();
            let load_sel: Vec<_> = plan.selections().into_iter().map(|s| (s.manifest, s.components)).collect();
            let mut load_lease_guard = self.acquire_store_lease(&load_sel, format!("load-{construction}-pid-{}", session.executor.birth.pid))?;
            let load = match plan.slots.first() {
                // A call that constructs nothing: its weightless construction.
                None => Command::Load(Box::new(Load {
                    tensorfs: calls.and_then(|calls| calls.tensorfs(id)),
                    actor: actor.clone(),
                    construction: construction.clone(),
                    devices: lane.clone(),
                    models: vec![Binding {
                        application: held.record.application.clone(),
                        package_interface: interface_path.to_string_lossy().into_owned(),
                        ..Binding::default()
                    }],
                    attention_pin: String::new(),
                    store_leases: load_lease_guard.leases.clone(),
                })),
                Some(_) => {
                    let store = self.store.root().to_string_lossy().into_owned();
                    let homes = Self::homes(&plan, gpus);
                    let load = |slot: &PlanSlot| {
                        let mut binding = slot.binding.clone();
                        binding.package_interface = interface_path.to_string_lossy().into();
                        binding.store = store.clone();
                        binding.homes = homes.get(&slot.binding.model_binding_path).cloned().unwrap_or_default();
                        binding.view = view(&binding);
                        binding
                    };
                    Command::Load(Box::new(Load {
                        tensorfs: calls.and_then(|calls| calls.tensorfs(id)),
                        actor,
                        construction: construction.clone(),
                        devices: lane.clone(),
                        models: plan.slots.iter().map(load).collect(),
                        // The request it loads for names a kernel: its build is imported first.
                        attention_pin: match load_only {
                            true => String::new(),
                            false => engine.get(id)?.invocation.attention_kernel,
                        },
                        store_leases: load_lease_guard.leases.clone(),
                    }))
                }
            };
            let loaded_reply = command_ok(session.executor.command(&load, &mut callbacks).map_err(before_entry)?)?;
            let load_leases = load_lease_guard.disarm();
            session.loaded.insert(construction.clone(), Level::Host);
            session.loaded_apps.insert(
                construction.clone(),
                (plan.generation.clone(), held.record.application.clone()),
            );
            session
                .loaded_manifests
                .insert(construction.clone(), construction_manifests.clone());
            if let Some(snapshot) = loaded_reply.resident_models.as_deref() {
                self.reconcile_resident_models(session, snapshot);
            }
            let lane_key = SessionKey::new(&session.env, session.start);
            if let Some(entry) = self.models.lock().unwrap().get_mut(&session.executor.birth.pid) {
                entry
                    .constructions
                    .insert(construction.clone(), construction_manifests.clone());
                if !load_leases.is_empty() {
                    entry.construction_leases.entry(construction.clone()).or_default().extend(load_leases);
                }
                if session.executor.is_lane_attached() {
                    entry
                        .lane_constructions
                        .entry(lane_key.clone())
                        .or_default()
                        .insert(construction.clone(), construction_manifests);
                }
            }
            if let Some(leader) = self.leaders.lock().unwrap().get_mut(&session.executor.birth.pid) {
                leader.constructions.insert(construction.clone());
            }
            if let Some(leader) = self.lane_leaders.lock().unwrap().get_mut(&lane_key) {
                leader.constructions.insert(construction.clone());
            }
        }
        // Its models are loaded: the background downloads go on at once (cl-1118).
        drop(cold);
        if load_only {
            return Ok(None);
        }
        let record = engine.get(id)?;
        let project_scope = engine.private_storage(id)?.map(|scope| scope.project_id);
        let prepared = session.executor.command(
            &Command::PrepareRequest(prepare_request(&record, &plan, project_scope.clone())),
            &mut callbacks,
        );
        // A retained executor that went away while idle: PrepareRequest enters no handler,
        // so the attempt never started (see `run_on`).
        let prepared = prepared.map_err(|error| match retained && (channel_lost(&error)
            || error.get_ref().is_some_and(|e| e.is::<device_executor::AbandonedPreparation>())) {
            true => io::Error::other(Undelivered(format!(
                "retained executor cannot prepare this request before entry: {error}"
            ))),
            false => error,
        })?;
        if !prepared.ok && is_reply_cuda_poisoned(&prepared) {
            let detail = if !prepared.detail.is_empty() {
                prepared.detail.clone()
            } else if !prepared.poisoned.is_empty() {
                prepared.poisoned.clone()
            } else {
                "sticky fatal CUDA driver fault poisoned the executor context".into()
            };
            if let Err(error) = session.executor.kill() {
                tracing::warn!("run {id}: killing CUDA-poisoned executor after prepare_request: {error}");
            }
            if retained {
                // This request never entered a handler on the retained executor — retire the
                // poisoned daemon/executor and let `run_on` automatically redeliver on a fresh
                // healthy process.
                return Err(io::Error::other(Undelivered(format!(
                    "retained executor CUDA context poisoned before entry: {detail}"
                ))));
            }
            keep_lifecycle_triage(
                engine,
                id,
                session.executor.birth.pid,
                CUDA_CONTEXT_POISONED_CODE,
                &detail,
                &session.executor.stderr_tail(),
                &detail,
            );
            return Err(io::Error::other(Refused {
                code: CUDA_CONTEXT_POISONED_CODE.into(),
                detail,
            }));
        }
        if !prepared.ok
            && !matches!(
                prepared.code.as_str(),
                "executor_not_ready" | "poisoned_generation"
            )
        {
            // Canceled while it waited for its attention kernel's compile (Runtime 0.23.4).
            if prepared.terminal == "canceled" && engine.get(id)?.cancel_actor.is_some() {
                defer_completion(engine, id, session, Outcome::Canceled)?;
                return Ok(None);
            }
            // A pre-entry refusal leaves the executor Ready; the run ends with its reason.
            let terminal = if prepared.terminal.is_empty() {
                "refused"
            } else {
                &prepared.terminal
            };
            let failure =
                Failure::executor(terminal, &prepared.origin, &prepared.code, &prepared.detail);
            keep_triage(
                engine,
                id,
                &session.executor,
                &device_executor::Outcome {
                    terminal: terminal.into(),
                    origin: prepared.origin.clone(),
                    code: prepared.code.clone(),
                    message: prepared.detail.clone(),
                    traceback: prepared.traceback.clone(),
                },
                "",
            );
            defer_completion(engine, id, session, Outcome::Failed(failure))?;
            if let Some(slot) = sidecar_error {
                if crate::machine::local_sidecars::is_sidecar_error(&prepared.detail) {
                    *slot = Some(prepared.detail.clone());
                }
            }
            return Ok(None);
        }
        let prepared = command_ok(prepared)?;
        // The GPU permits already scheduled this call. Its shape names only its measurements.
        let shape = shape(&prepared.features);
        let ranks = gpus.iter().map(|gpu| memory::Rank {
            pid: session.executor.birth.pid,
            gpu: gpu.memory.as_ref().map_or_else(String::new, |memory| memory.uuid.clone()),
        }).collect();
        let run_key = engine.run_key(id);
        let call = memory::Call { ranks, package: construction.clone(), shape: shape.clone() };
        let dispatched = Dispatched::new(gpus, run_key.clone(), &construction, &shape, self.running.clone());
        self.running.start(run_key.clone(), call);
        let spool = engine.staging(id)?;
        let spool_owner = crate::execution::Spool(spool.clone());
        let input_store = engine.store_for(id)?;
        // What the call writes by default stays in its project (cl-984): its folder there, and its project's store.
        let scratch = engine.scratch(id)?;
        session.executor.scratch_call(&scratch);
        let store = engine.private_storage(id)?.map(|_| input_store.root().to_path_buf());
        let inputs = stage_inputs(
            engine,
            id,
            &spool,
            &record.invocation.inputs,
        )?;
        callbacks.spool = Some(spool.clone());
        let document = held.record.app(&record.invocation.module)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "installed output App is absent"))?.2;
        // The attempt's calls reach their records; its sources and outputs, its weights grant.
        let caller = calls.map(|calls| calls.caller(&record, held, document, &spool));
        callbacks.caller = caller.as_ref();
        let entry = api::interface::entrypoint(document, &plan.entrypoint).cloned().unwrap_or_default();
        let weights = api::interface::weights_outputs(&entry)
            .filter_map(|(output, max_bytes)| Some((output.to_owned(), max_bytes?)))
            .collect();
        let operation = crate::call_memo::operation(&held.record, &record.invocation.module, api::interface::invocable(&entry))
            .map(|(operation, _)| operation)
            .unwrap_or_default();
        if degree > 0 && !session.kernels_absent.is_empty() {
            crate::slowed::without_kernels(engine, id, &session.kernels_absent);
        }
        let invoking = session.executor.lookahead().invoking(run_key.clone());
        // Request cooperative stop on cancel so the reply preserves measured timings (cl-1154).
        let stoppable = session.executor.stoppable(id);
        engine.watch_previews(id, session.executor.previews(id));
        engine.notify_activity(); // Queued work may have arrived before this executor became ready.
        self.invoked(run_key.clone());
        if degree > 0 && !plan.slots.is_empty() {
            session.user.get_or_insert_default().last_invoked = Some(construction.clone());
            self.record_active_gpu_level(&session, &construction);
        }
        // Atomic per-job host-RAM grant (`S2`): send the exact non-overlapping grant held by this
        // job's RAII `HostRamGrant` (or carve a scoped grant for deviceless calls without a GPU
        // permit). Never copy read-only `self.host_budget.available_bytes()` onto `Invoke`.
        let _scoped_deviceless_grant = if permit.is_none() {
            let desired = self.plan_strassen_host_ram_bytes(&plan);
            Some(self.host_budget.grant_up_to(desired))
        } else {
            None
        };
        let (sched_job_id, host_ram_credit_bytes) = if let Some(permit) = permit.as_deref() {
            let job_id = permit
                .host_grant_job_id()
                .unwrap_or_else(|| self.host_budget.alloc_job_id());
            (job_id, permit.host_grant_bytes())
        } else if let Some(ref grant) = _scoped_deviceless_grant {
            (grant.job_id(), grant.granted_bytes())
        } else {
            (self.host_budget.alloc_job_id(), 0)
        };
        session.last_host_ram_credit_bytes = Some(host_ram_credit_bytes);
        let sched_scope_id = self
            .host_budget
            .scope_id_for(engine.current_vault_scope().as_deref());
        let sched_gpu_ordinals: Vec<u32> = (0..gpus.len())
            .map(|offset| (session.start + offset) as u32)
            .collect();
        let invoke_sel: Vec<_> = plan.sources.iter().map(|s| (s.manifest.clone(), s.components.clone()))
            .chain(plan.selections().into_iter().map(|s| (s.manifest, s.components))).collect();
        let invoke_lease_guard = self.acquire_store_lease(&invoke_sel, format!("invoke-{id}-pid-{}", session.executor.birth.pid))?;
        let invoke_cmd = Command::Invoke(Box::new(Invoke {
            tensorfs: calls.and_then(|calls| calls.tensorfs(id)),
            // A weights output Engine uploads itself, as a commit in its lane (`publish`).
            destination: String::new(),
            actor: record.submission.as_ref().map(|submission| submission.actor.clone()).unwrap_or_default(),
            operation,
            family: record.family().unwrap_or_default().into(),
            max_output_bytes: crate::output_capacity::for_callable(document, &plan.entrypoint,
                crate::reclaim::measure(&spool).map_or(0, |disk| disk.free()))?,
            request_id: id.into(),
            construction: construction.clone(),
            entrypoint: plan.entrypoint.clone(),
            spool: spool.clone(),
            deadline_s: None,
            attention_kernel: record.invocation.attention_kernel.clone(),
            attention_capture: record.invocation.attention_capture.clone(),
            bits: plan.bits(),
            inputs: inputs.inputs,
            trees: inputs.trees,
            sources: plan.sources.iter().map(|s| (s.parameter.clone(), s.manifest.clone())).collect(),
            unbound: plan.unbound.clone(),
            weights,
            display_limit: self.display_limit(&lane),
            scratch: Some(scratch),
            store,
            target_devices,
            project_scope,
            job_id: Some(sched_job_id),
            attempt_id: Some(executor_api::AttemptId(u64::from(record.attempt.max(1)))),
            scope_id: Some(sched_scope_id),
            worker_incarnation: session.effective_worker_incarnation(),
            gpus: sched_gpu_ordinals,
            group_generation: 0,
            vram_budget: self.config.gpu_memory_limit,
            host_ram_credit_bytes: Some(host_ram_credit_bytes),
            nccl_bootstrap: None,
            store_leases: invoke_lease_guard.leases.clone(),
        }));
        // Owner decision (2026-12-16, Q19): "We don't want a buggy kernel to bill forever, ideally
        // we have some safeguard. But I also don't like magic-number timeouts."
        // No magic 5-minute wall-clock kill on custom `.wasm` GPU kernels: supervise via
        // `platform::liveness` (NVML per-PID with device-busy fallback + OS meters), surface
        // `busy_without_progress` loudly in StatusFrame/logs, and guarantee immediate SIGKILL
        // of the isolated worker on user cancel (never waiting for the GPU).
        let uses_custom_gpu_kernels = held
            .record
            .native_executor
            .as_ref()
            .is_some_and(crate::native_executor::NativeExecutor::uses_custom_gpu_kernels);
        session
            .executor
            .set_immediate_kill_on_cancel(uses_custom_gpu_kernels);
        let gpu_entries: Vec<String> = gpus.iter().map(|d| d.entry.clone()).collect();
        let reply = session
            .executor
            .command_observed(&invoke_cmd, &mut callbacks, &gpu_entries);
        drop(invoke_lease_guard);
        session.executor.set_immediate_kill_on_cancel(false);
        engine.set_liveness(id, None);
        drop((invoking, stoppable));
        engine.watch_previews(id, None);
        let reply = reply?;
        // When the reply came (with the executor's handler and device-lease times) and when it
        // was recorded: the executor's tail after its last stage and Engine's before
        // `gpu_returned`, apart.
        let phase = |phase: serde_json::Value| {
            if let Err(error) = engine.append_log(id, "info", &phase.to_string()) {
                tracing::warn!("run {id}: {error}");
            }
        };
        let metrics = reply.metrics.clone().unwrap_or_default();
        phase(serde_json::json!({"phase": "executor_replied", "handler_ms": metrics.handler_ms,
            "device_lease_ms": metrics.device_lease_ms, "d2h_wait_ms": metrics.d2h_wait_ms}));
        dispatched.record(&reply, &self.config.inventory);
        if let Some(snapshot) = reply.resident_models.as_deref() {
            self.reconcile_resident_models(session, snapshot);
        }
        self.note_decisions(id, session.executor.birth.pid, &lane, &reply);
        let used = driver.map(platform::gpu::Peak::end).unwrap_or_default();
        record_measurements(engine, id, &plan, &reply, &used);
        crate::slowed::ran(engine, id, &used, replayed, true);
        phase(serde_json::json!({"phase": "measurements_recorded"}));
        if reply.attention_applied {
            if let Err(error) = engine.apply_attention(id) {
                tracing::warn!("run {id}: applied attention pin not recorded: {error}");
            }
        }
        let cuda_poisoned = is_reply_cuda_poisoned(&reply);
        let lost_state = !reply.quiescent || !reply.poisoned.is_empty() || cuda_poisoned;
        if !reply.ok || lost_state {
            let mut reason = unsettled(&reply);
            if cuda_poisoned && reason.code != CUDA_CONTEXT_POISONED_CODE {
                reason.code = CUDA_CONTEXT_POISONED_CODE.into();
            }
            let fault = match (reply.poisoned.is_empty(), cuda_poisoned) {
                (false, _) => reply.poisoned.clone(),
                (true, true) => reason.detail.clone(),
                (true, false) if lost_state => {
                    "the executor did not settle quiescent".to_string()
                }
                (true, false) => String::new(),
            };
            match reply.outcome.as_ref().filter(|o| !o.traceback.is_empty()) {
                Some(outcome) => keep_triage(engine, id, &session.executor, outcome, &fault),
                None if lost_state => {
                    keep_lifecycle_triage(engine, id, session.executor.birth.pid,
                        &reason.code, &reason.detail, &session.executor.stderr_tail(), &fault);
                }
                None => {}
            }
            // Its GPU state is lost: its own allocations are destroyed at its exit, never kept
            // for another executor; it is killed now, since
            // a graceful end could spin on that state and keep its GPU memory from every later call.
            // A plain failure (quiescent) is the package's on a healthy GPU: its pages stay.
            if lost_state {
                if cuda_poisoned {
                    tracing::warn!(
                        run = id,
                        pid = session.executor.birth.pid,
                        lane_attached = session.executor.is_lane_attached(),
                        detail = %reason.detail,
                        "sticky fatal CUDA fault detected; retiring poisoned executor instead of keeping it idle"
                    );
                    if let Err(error) = session.executor.kill() {
                        tracing::warn!("run {id}: killing its CUDA-poisoned executor: {error}");
                    }
                } else if let Err(error) = session.executor.kill() {
                    tracing::warn!("run {id}: stopping its unsettled executor: {error}");
                }
            }
            // The run ends once the executor is gone; its own reason travels with it, typed.
            return Err(io::Error::other(reason));
        }
        let outcome = reply
            .outcome
            .as_ref()
            .ok_or_else(|| io::Error::other("device outcome absent"))?;
        match outcome.terminal.as_str() {
            "succeeded" => {
                return Ok(Some(Postprocess {
                    spool: spool_owner,
                    reply,
                    _generation: held.retention(),
                }));
            }
            "canceled" if engine.get(id)?.cancel_actor.is_some() => {
                defer_completion(engine, id, session, Outcome::Canceled)?;
            }
            _ => {
                keep_triage(engine, id, &session.executor, outcome, "");
                let sidecar_msg = outcome.message.clone();
                defer_completion(engine, id, session, Outcome::Failed(Failure::executor(
                    &outcome.terminal,
                    &outcome.origin,
                    &outcome.code,
                    &outcome.message,
                )))?;
                if let Some(slot) = sidecar_error {
                    if crate::machine::local_sidecars::is_sidecar_error(&sidecar_msg) {
                        *slot = Some(sidecar_msg);
                    }
                }
            }
        }
        Ok(None)
    }

    /// For a group, each slot's placeable components and the GPU that keeps them: the group's second,
    /// which leaves GPU 0 for what only it does. No bytes in this: memory is varena's.
    fn homes(plan: &Plan, gpus: &[Device]) -> BTreeMap<String, BTreeMap<String, u32>> {
        if gpus.len() < 2 {
            return BTreeMap::new();
        }
        plan.slots.iter().filter(|slot| !slot.placeable.is_empty())
            .map(|slot| (slot.binding.model_binding_path.clone(), slot.placeable.iter().map(|component| (component.clone(), 1)).collect()))
            .collect()
    }
}

/// No deadline authorizes release: exact kernel exits wake the existing activity loop.
fn await_executor_exit(engine: &Arc<Engine>, births: &[Birth]) {
    let left = || -> io::Result<Vec<Birth>> {
        let mut left = vec![];
        for birth in births {
            if !birth.ended()? { left.push(birth.clone()); }
            left.extend(platform::process::group_members(birth).into_iter().filter(|b| !b.ended().unwrap_or(false)));
        }
        Ok(left)
    };
    let exited = || left().map(|left| left.is_empty());
    let mut watched = std::collections::HashSet::new();
    loop {
        let epoch = engine.activity_epoch();
        match left() {
            Ok(left) if left.is_empty() => return,
            // Killed and stuck in the kernel: shown in the machine's status, never waited on.
            Ok(left) if platform::contain::all_stuck(&left) => return,
            Ok(_) => (),
            Err(error) => tracing::warn!("pending executor exit remains unproven: {error}"),
        }
        let members = births.iter().flat_map(platform::process::group_members);
        for birth in births.iter().cloned().chain(members) {
            if watched.insert(birth.clone()) {
                if let Err(error) = engine.watch_process(birth) {
                    tracing::warn!("pending executor exit observer: {error}");
                }
            }
        }
        // A birth can exit before watch_process opens its handle (which then needs no
        // watcher). Re-read after registration so that exit cannot be a lost wake.
        if exited().is_ok_and(|exited| exited) {
            continue;
        }
        // Woken by an exit; the sample is how often a member stuck in the kernel is looked for.
        engine.wait_activity(epoch, Some(std::time::Duration::from_millis(100)));
    }
}

fn executor_births(leader: &Birth) -> Vec<Birth> {
    let mut processes = platform::process::group_members(leader);
    processes.push(leader.clone());
    processes
}

/// Process births that must be awaited before a session's teardown is proven complete.
///
/// For a `lane_attached` handle on a still-living shared node-wide daemon, closing the lane
/// socket does NOT exit the shared daemon OS process, so returning `Vec::new()` prevents
/// single-lane cancel/error/replace paths from deadlocking in `await_executor_exit`. If the
/// shared daemon itself actually died (`!is_alive()`), returns the daemon's birth as usual.
fn session_exit_births(session: &Session) -> Vec<Birth> {
    if session.executor.is_lane_attached() && session.executor.is_alive() {
        return Vec::new();
    }
    executor_births(&session.executor.birth)
}

fn defer_completion(
    engine: &Arc<Engine>, id: &str, session: &Session, outcome: Outcome,
) -> io::Result<()> {
    // Always name the exact registered executor birth so `journal.defer_completion`
    // holds custody cleanly until `returned_managed` clears `pending.processes` and `keep_idle`
    // preserves the warm lane session, or `settle` filters live shared node-daemon births on error.
    engine.defer_completion(id, outcome, executor_births(&session.executor.birth))
}

/// A request's shape key: its normalized features (PrepareRequest's axes, in name order) as
/// `axis=value` joined by `,`, with `%`, `,`, `=` and `|` escaped, so two feature sets never
/// share a key and none splits the ledger's `<package>|<shape>`; `-` when it has none.
fn shape(features: &BTreeMap<String, serde_json::Value>) -> String {
    let escape = |text: &str| text.replace('%', "%25").replace(',', "%2C").replace('=', "%3D").replace('|', "%7C");
    let value = |v: &serde_json::Value| v.as_u64().map_or_else(|| v.to_string(), |n| n.to_string());
    let axes: Vec<String> = features.iter().map(|(axis, v)| format!("{}={}", escape(axis), escape(&value(v)))).collect();
    match axes.is_empty() {
        true => "-".into(),
        false => axes.join(","),
    }
}

/// A call's measurement keys on its lane's GPUs, and its host accounting until it ends.
struct Dispatched<'a> {
    gpus: &'a [Device],
    key: RunKey,
    running: memory::Running,
}

/// One GPU's row of an Invoke reply's `memory.varena`: its figures, never its trace.
///
/// Accepts both multi-rank array entries (`[{"gpu": 0, "stats": {"request": ..., "host": ...}}]`)
/// and single-device `cozy-llama` snapshot objects (`{"device": 0, "room": ..., "stats": ...}`).
#[derive(Deserialize)]
struct GpuMeasurement {
    #[serde(alias = "device")]
    gpu: i64,
    #[serde(default)]
    stats: RequestFigures,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct RequestFigures {
    request: String,
    host: Option<u64>,
}

fn parse_varena_measurements(
    value: &serde_json::Value,
) -> Result<Vec<GpuMeasurement>, serde_json::Error> {
    match value {
        serde_json::Value::Object(_) => GpuMeasurement::deserialize(value).map(|row| vec![row]),
        _ => Vec::<GpuMeasurement>::deserialize(value),
    }
}

impl<'a> Dispatched<'a> {
    fn new(gpus: &'a [Device], key: RunKey, package: &str, shape: &str, running: memory::Running) -> Self {
        gpus.iter().filter_map(|gpu| gpu.memory.as_ref()).for_each(|memory| memory.figures.dispatch(key.clone(), package, shape));
        Self { gpus, key, running }
    }

    /// Each GPU's final figures from the settled Invoke reply (every rank's row), recorded
    /// under the call's key before the key goes.
    fn record(&self, reply: &Frame, inventory: &[crate::machine::receipt::Gpu]) {
        let Some(value) = reply.memory.as_ref().and_then(|m| m.get("varena")) else { return };
        let rows = match parse_varena_measurements(value) {
            Ok(rows) => rows,
            Err(error) => return tracing::warn!("memory: request {}'s final figures unread: {error}", self.key),
        };
        for gpu in self.gpus {
            let Some(memory) = &gpu.memory else { continue };
            let Some(index) = memory::row(&gpu.entry, inventory).map(|row| i64::from(row.device_index)) else { continue };
            if let Some(host) = rows.iter().find(|row| row.gpu == index && row.stats.request == self.key.id).and_then(|row| row.stats.host) {
                memory.figures.record_request(&self.key, host);
            }
        }
    }
}

impl Drop for Dispatched<'_> {
    fn drop(&mut self) {
        self.running.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.key);
        for memory in self.gpus.iter().filter_map(|gpu| gpu.memory.as_ref()) {
            memory.figures.undispatch(&self.key);
        }
    }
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
    if crash.is_some() {
        crate::process::kept_core(&ended.status);
    }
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

/// Every error ends the run once its executor is gone: FAILED with the reason, or CANCELED
/// when a cancel was journaled. Nothing returns to the queue to fail again.
fn settle(_pool: &Pool, engine: &Arc<Engine>, id: &str, error: &io::Error) -> io::Result<()> {
    let record = engine.get(id)?;
    if record.state.terminal() {
        return Ok(());
    }
    if let Some(pending) = record.pending_completion {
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
    } else if let Some(stalled) = error
        .get_ref()
        .and_then(|inner| inner.downcast_ref::<device_executor::ExecutorStalled>())
    {
        let code = if stalled.report.evidence
            == Some(platform::liveness::Evidence::BusyWithoutProgress)
        {
            "busy_without_progress_timeout"
        } else {
            "run_stalled"
        };
        Outcome::Failed(Failure::machine(code, stalled.to_string()))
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
            if !ended && !platform::contain::all_stuck(std::slice::from_ref(&birth)) =>
        {
            engine.defer_completion(id, outcome, vec![birth])
        }
        _ => engine.finish(id, outcome).map(drop),
    }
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
            fs::create_dir_all(parent)?;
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

pub(crate) fn keep_triage(
    engine: &Engine,
    id: &str,
    executor: &DeviceExecutor,
    outcome: &device_executor::Outcome,
    fault: &str,
) {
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
            executor_pid: executor.birth.pid,
            stderr_tail: &executor.stderr_tail(),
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

fn group_memory_held(detail: String) -> io::Error {
    io::Error::other(Refused { code: "gpu_lost".into(), detail })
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
pub(crate) fn record_measurements(engine: &Engine, id: &str, plan: &Plan, reply: &Frame, driver: &[platform::gpu::Used]) {
    let run = engine.get(id).ok();
    // What the machine had of its weights and what it fetched for it (`journal::Account`, cl-1102).
    let weights = run.as_ref().and_then(|run| run.needs);
    // Its size by its function's own variables (cl-1286): what `cozy package benchmarks` makes its row's request of.
    let size = run.as_ref().and_then(|run| run.size.clone());
    let software = run.and_then(|run| run.executor.map(|executor| executor.software(run.attempt)));
    let mut measurements = measured(plan, reply, software, call_memory(reply, driver));
    if let Some(weights) = weights {
        measurements["weights"] = serde_json::json!(weights);
    }
    if let Some(size) = size {
        measurements["size"] = serde_json::json!(size);
    }
    let recorded = serde_json::to_vec(&measurements)
        .map_err(io::Error::other)
        .and_then(|bytes| engine.with_journal_coalesced(|journal| journal.record_measurements(id, &bytes)));
    if let Err(error) = recorded {
        tracing::warn!("run {id}: measurements not kept: {error}");
    }
}

/// The call's memory: torch's high-water marks over the call and varena's record of the request
/// kept whole as `stats`, as its executor measured them, and `driver`, each GPU's bytes in use as
/// NVML read them from the call's start to its reply (the release gate's peak VRAM). None when
/// nothing was measured.
fn call_memory(reply: &Frame, driver: &[platform::gpu::Used]) -> Option<serde_json::Value> {
    if reply.memory.is_none() && reply.metrics.is_none() && driver.is_empty() {
        return None;
    }
    let metrics = reply.metrics.clone().unwrap_or_default();
    let known = |v: Option<i64>| v.and_then(|v| u64::try_from(v).ok()).map(serde_json::Value::from);
    let fields = [("peak_allocated_bytes", known(metrics.peak_vram_bytes)),
        ("peak_reserved_bytes", known(metrics.peak_reserved_bytes)), ("stats", reply.memory.clone().map(serde_json::Value::Object)),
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
    serde_json::json!({"attribution": reply.attribution, "software": software, "execution": reply.execution,
        "observations": kernels, "memory": memory, "residency": reply.residency, "models": plan.models()})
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
        if let Some(host) = self.host {
            host.nudge();
        }
        if let (device_executor::Kind::Text, Some(text)) = (frame.kind, &frame.text) {
            if frame.request_id.is_empty() || frame.request_id == self.id {
                self.engine.observe_text(self.id, text);
            }
            return;
        }
        if let (device_executor::Kind::Preview, Some(preview)) = (frame.kind, &frame.preview) {
            if frame.request_id.is_empty() || frame.request_id == self.id {
                if let Err(error) = self.engine.observe_preview(self.id, preview) {
                    tracing::warn!("run {}: its preview: {error}", self.id);
                }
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
        if let Some(Request::Publish(publish)) = &frame.request {
            drop(descriptor);
            let answer = match &self.spool {
                Some(spool) => crate::products::publish(self.engine, self.generation, self.id, spool, frame.seq, publish),
                None => Answer::unavailable(frame.seq),
            };
            return Ok((answer, None));
        }
        if let Some(Request::CheckpointItem(item)) = &frame.request {
            drop(descriptor);
            let publish = |tree: &str| match self.calls {
                Some(calls) => calls.publish(self.id, tree, &item.output),
                None => Ok(None),
            };
            return Ok((crate::products::checkpoint(self.engine, self.generation, self.id, frame.seq, item, &publish), None));
        }
        if let Some(Request::ModelNeed(need)) = &frame.request {
            drop(descriptor);
            let answer = match self.calls {
                Some(calls) => calls.model_need_for(self.id, frame.seq, need),
                None => Answer::unavailable(frame.seq),
            };
            return Ok((answer, None));
        }
        drop(descriptor);
        match self.caller {
            Some(caller) => caller.seam(frame),
            None => Ok((Answer::unavailable(frame.seq), None)),
        }
    }
}

#[cfg(test)]
mod pool_tests {
    use super::*;

    #[test]
    fn unified_strassen_executor_key_shares_one_process_across_apps_while_isolating_non_strassen() {
        let dir = tempfile::tempdir().unwrap();
        let strassen_bin = dir.path().join("cozy-runtime");
        let llm_bin = dir.path().join("cozy-llama");
        fs::write(&strassen_bin, b"bin").unwrap();
        fs::write(&llm_bin, b"bin").unwrap();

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
                placeable: vec![],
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
        let mut llm_a = make_plan("gen-llm-a", "qwen-chat");
        let mut llm_b = make_plan("gen-llm-b", "llama-chat");
        let mut wasm_a = make_plan("gen-wasm-a", "plugin-alpha");
        let mut wasm_b = make_plan("gen-wasm-b", "plugin-beta");

        let strassen_exec = crate::native_executor::NativeExecutor::Strassen(strassen_bin.clone());
        let llm_exec = crate::native_executor::NativeExecutor::Llm(llm_bin);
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
        llm_a.bind_native_executor(Some(&llm_exec)).unwrap();
        llm_b.bind_native_executor(Some(&llm_exec)).unwrap();
        wasm_a.bind_native_executor(Some(&wasm_exec_a)).unwrap();
        wasm_b.bind_native_executor(Some(&wasm_exec_b)).unwrap();

        // All built-in Strassen model families share ONE unified executor pool key per lane!
        assert_eq!(fibo.executor, flux.executor);
        assert_eq!(fibo.executor, birefnet.executor);
        assert!(fibo.executor.starts_with("env-strassen-"));
        // Unified multi-call `cozy __cozy_runtime` uses a distinct `:multi_call` key from standalone.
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

        // Non-Strassen executors (cozy-llm and sandboxed `.wasm` plugins) stay isolated per app!
        assert_ne!(llm_a.executor, llm_b.executor);
        assert_ne!(llm_a.executor, fibo.executor);
        assert!(llm_a.executor_binary.is_none());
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
pub(super) mod gpu_affinity_tests {
    use super::*;

    pub(super) fn fake_birth(pid: u32) -> Birth {
        Birth { pid, boot_id: "test-boot".into(), start_ticks: 100 }
    }

    pub(super) fn resident(level: Level, width: usize, pid: u32) -> ResidentLevel {
        ResidentLevel {
            app: ("gen-1".into(), "app:main".into()),
            level,
            owner: fake_birth(pid),
            width,
            manifests: Vec::new(),
        }
    }

    pub(super) fn make_pool(devices: &str) -> (tempfile::TempDir, Arc<Pool>) {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Arc::new(Store::open(dir.path().join("store")).expect("store"));
        let cfg: GpuConfig = serde_json::from_value(serde_json::json!({ "devices": devices }))
            .expect("gpu config");
        let pool = Pool::new(&dir.path().join("pool"), cfg, store).expect("pool");
        (dir, pool)
    }

    pub(super) fn test_plan(construction: &str, executor: &str, degree: u32) -> Plan {
        Plan {
            id: format!("plan-{construction}"),
            construction: construction.into(),
            executor: executor.into(),
            executor_binary: None,
            installation: "inst".into(),
            generation: "gen-1".into(),
            entrypoint: "run".into(),
            slots: vec![],
            sources: vec![],
            unbound: BTreeMap::new(),
            degree,
        }
    }

    fn spawn_test_sleeper() -> std::process::Child {
        #[cfg(unix)]
        let mut command = {
            let mut cmd = std::process::Command::new("sleep");
            cmd.arg("60");
            cmd
        };
        #[cfg(windows)]
        let mut command = {
            let mut cmd = std::process::Command::new("ping");
            cmd.args(["-n", "60", "127.0.0.1"]);
            cmd
        };
        command
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        platform::process::own_group(&mut command);
        command.spawn().expect("spawn test sleeper")
    }

    pub(super) fn make_stub_session(env: &str, start: usize, degree: u32, loaded: BTreeMap<String, Level>) -> Session {
        let executor = DeviceExecutor::stub_for_test(spawn_test_sleeper(), vec![]).expect("stub executor");
        Session {
            private_project: None,
            touched_projects: Default::default(),
            env: env.into(),
            start,
            generation: "gen-1".into(),
            application: "app:main".into(),
            degree,
            started: true,
            loaded,
            loaded_apps: BTreeMap::new(),
            loaded_manifests: BTreeMap::new(),
            executor,
            used: Instant::now(),
            launch: Launch { mode: "spawn", ms: 0.0, start_ms: 0.0, start: vec![] },
            serving: 0,
            kernels_absent: String::new(),
            user: None,
            built: Default::default(),
            llm_host_bytes: 0,
            loaded_host_bytes: BTreeMap::new(),
            last_host_ram_credit_bytes: None,
            retained_host_lease: None,
            worker_incarnation: 0,
        }
    }

    #[test]
    fn release_constructions_and_keep_idle_prune_levels_without_resurrection() {
        let (dir, pool) = make_pool("0,1");
        let engine = Engine::open(&dir.path().join("exec"), pool.store.clone()).expect("engine");
        let session = make_stub_session(
            "env-shared",
            0,
            1,
            BTreeMap::from([
                ("model-a".to_owned(), Level::Gpu),
                ("model-b".to_owned(), Level::Gpu),
            ]),
        );
        let birth = session.executor.birth.clone();
        let pid = birth.pid;

        // Register executor in models, leaders, and levels (plus another executor on GPU 1).
        pool.models.lock().unwrap().insert(
            pid,
            ExecutorModels {
                line: Some(session.executor.line()),
                extra_lines: BTreeMap::new(),
                constructions: BTreeMap::from([
                    ("model-a".to_owned(), vec!["m-a".to_owned()]),
                    ("model-b".to_owned(), vec!["m-b".to_owned()]),
                ]),
                lane_constructions: BTreeMap::new(),
                live: BTreeMap::new(),
                ..Default::default()
            },
        );
        pool.leaders.lock().unwrap().insert(
            pid,
            Leader {
                private_project: None,
                birth: birth.clone(),
                env: "env-shared".into(),
                constructions: std::collections::BTreeSet::from([
                    "model-a".to_owned(),
                    "model-b".to_owned(),
                ]),
                start: 0,
                degree: 1,
                lookahead: None,
                prewarm: None,
            },
        );
        {
            let mut levels = pool.levels.lock().unwrap();
            levels.insert(
                ConstructionLaneKey::new("model-a", 0),
                ResidentLevel {
                    app: ("gen-1".into(), "app:main".into()),
                    level: Level::Gpu,
                    owner: birth.clone(),
                    width: 1,
                    manifests: Vec::new(),
                },
            );
            levels.insert(
                ConstructionLaneKey::new("model-b", 0),
                ResidentLevel {
                    app: ("gen-1".into(), "app:main".into()),
                    level: Level::Gpu,
                    owner: birth.clone(),
                    width: 1,
                    manifests: Vec::new(),
                },
            );
            levels.insert(ConstructionLaneKey::new("model-a", 1), resident(Level::Gpu, 1, pid + 999));
        }

        // Simulate an active call on model-b while model-a is idle.
        let _live_b = pool.live(pid, "model-b");
        assert!(
            !pool.release_constructions(pid, &["model-b".to_owned()]),
            "must refuse releasing a live construction"
        );
        assert!(pool.levels.lock().unwrap().contains_key(&ConstructionLaneKey::new("model-b", 0)));

        // Releasing idle model-a mid-call prunes levels & leaders for this pid immediately,
        // without touching GPU 1's unrelated owner of model-a.
        assert!(pool.release_constructions(pid, &["model-a".to_owned()]));
        assert!(!pool.levels.lock().unwrap().contains_key(&ConstructionLaneKey::new("model-a", 0)));
        assert!(pool.levels.lock().unwrap().contains_key(&ConstructionLaneKey::new("model-a", 1)));
        assert!(pool.levels.lock().unwrap().contains_key(&ConstructionLaneKey::new("model-b", 0)));
        assert!(!pool.leaders.lock().unwrap()[&pid].constructions.contains("model-a"));
        assert_eq!(pool.gpu_affinity("model-a").vram_lanes, vec![1..2]);

        // When the busy session returns via keep_idle (with stale model-a still in its local
        // `session.loaded`), keep_idle calls `released()` and must NOT resurrect model-a.
        let disposition = pool.keep_idle(&engine, session).expect("keep_idle");
        assert!(matches!(disposition, Disposition::Cached));
        assert!(
            !pool.levels.lock().unwrap().contains_key(&ConstructionLaneKey::new("model-a", 0)),
            "keep_idle must not resurrect released construction into levels"
        );
        assert!(pool.levels.lock().unwrap().contains_key(&ConstructionLaneKey::new("model-b", 0)));
        assert_eq!(pool.gpu_affinity("model-a").vram_lanes, vec![1..2]);
        assert_eq!(pool.gpu_affinity("model-b").vram_lanes, vec![0..1]);

        drop(_live_b);
        pool.stop().expect("stop pool");
    }

    #[test]
    fn released_and_retire_prune_levels_accurately() {
        let (_dir, pool) = make_pool("0,1");

        // 1. Direct Pool::released() prunes dropped constructions owned by session's birth only.
        let mut session = make_stub_session(
            "env-rel",
            0,
            1,
            BTreeMap::from([
                ("model-drop".to_owned(), Level::Gpu),
                ("model-keep".to_owned(), Level::Host),
            ]),
        );
        let birth = session.executor.birth.clone();
        let pid = birth.pid;
        pool.models.lock().unwrap().insert(
            pid,
            ExecutorModels {
                line: Some(session.executor.line()),
                extra_lines: BTreeMap::new(),
                constructions: BTreeMap::from([("model-keep".to_owned(), vec!["m-keep".to_owned()])]),
                lane_constructions: BTreeMap::new(),
                live: BTreeMap::new(),
                ..Default::default()
            },
        );
        {
            let mut levels = pool.levels.lock().unwrap();
            levels.insert(
                ConstructionLaneKey::new("model-drop", 0),
                ResidentLevel {
                    app: ("gen-1".into(), "app:main".into()),
                    level: Level::Gpu,
                    owner: birth.clone(),
                    width: 1,
                    manifests: Vec::new(),
                },
            );
            levels.insert(
                ConstructionLaneKey::new("model-keep", 0),
                ResidentLevel {
                    app: ("gen-1".into(), "app:main".into()),
                    level: Level::Host,
                    owner: birth.clone(),
                    width: 1,
                    manifests: Vec::new(),
                },
            );
            levels.insert(ConstructionLaneKey::new("other-gpu", 1), resident(Level::Gpu, 1, pid + 500));
        }

        pool.released(&mut session);
        assert!(!session.loaded.contains_key("model-drop"));
        assert!(session.loaded.contains_key("model-keep"));
        assert!(!pool.levels.lock().unwrap().contains_key(&ConstructionLaneKey::new("model-drop", 0)));
        assert!(pool.levels.lock().unwrap().contains_key(&ConstructionLaneKey::new("model-keep", 0)));
        assert!(pool.levels.lock().unwrap().contains_key(&ConstructionLaneKey::new("other-gpu", 1)));
        assert_eq!(pool.gpu_affinity("model-keep").ram_lanes, vec![0..1]);
        assert!(pool.gpu_affinity("model-drop").vram_lanes.is_empty());

        // 2. Pool::retire() removes levels owned by a proven-exited birth while keeping live ones.
        session.executor.terminate().expect("terminate stub executor");
        assert!(birth.ended().unwrap_or(false));
        pool.retire("env-rel", 0, &[birth]);
        assert!(!pool.levels.lock().unwrap().contains_key(&ConstructionLaneKey::new("model-keep", 0)));
        assert!(pool.levels.lock().unwrap().contains_key(&ConstructionLaneKey::new("other-gpu", 1)));
        assert!(pool.gpu_affinity("model-keep").ram_lanes.is_empty());

        pool.stop().expect("stop pool");
    }

    #[test]
    fn loading_models_stage_reports_count_size_and_gpu_lane() {
        let slot = |bytes: u64, on_demand: bool| PlanSlot {
            binding: Binding::default(),
            lane: String::new(),
            precision: String::new(),
            selected_encoded_bytes: bytes,
            on_demand,
            placeable: vec![],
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
            placeable: vec![],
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

    #[cfg(target_os = "linux")]
    #[test]
    fn end_idle_on_evicts_isolated_cozy_llm_before_older_strassen_session() {
        let (dir, pool) = make_pool("0");
        let engine = Engine::open(&dir.path().join("exec"), pool.store.clone()).expect("engine");

        let strassen = make_stub_session(
            "env-strassen-unified",
            0,
            1,
            BTreeMap::from([("flux-2".to_owned(), Level::Gpu)]),
        );
        let llm = make_stub_session(
            "env-qwen4-ask",
            0,
            1,
            BTreeMap::from([("qwen4-ask".to_owned(), Level::Gpu)]),
        );
        let strassen_birth = strassen.executor.birth.clone();
        let llm_birth = llm.executor.birth.clone();

        assert!(matches!(
            pool.keep_idle(&engine, strassen).expect("cache strassen"),
            Disposition::Cached
        ));
        // Make `llm` strictly MORE recently used than `strassen` so LRU alone would pick `strassen`.
        std::thread::sleep(std::time::Duration::from_millis(5));
        assert!(matches!(
            pool.keep_idle(&engine, llm).expect("cache llm"),
            Disposition::Cached
        ));

        assert!(pool.end_idle_on(0, &[]));
        assert!(
            llm_birth.ended().unwrap_or(false),
            "non-ledger isolated cozy-llm must be evicted before Strassen session"
        );
        assert!(
            !strassen_birth.ended().unwrap_or(true),
            "Strassen session must remain cached while isolated cozy-llm is evicted first"
        );
        {
            let sessions = pool.sessions.lock().unwrap();
            assert_eq!(sessions.len(), 1);
            assert!(sessions.contains_key(&SessionKey::new("env-strassen-unified", 0)));
        }

        pool.stop().expect("stop pool");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn end_idle_on_evicts_isolated_custom_gpu_kernel_worker_first() {
        let (dir, pool) = make_pool("0");
        let engine = Engine::open(&dir.path().join("exec"), pool.store.clone()).expect("engine");

        let strassen = make_stub_session(
            "env-strassen-unified",
            0,
            1,
            BTreeMap::from([("flux-2".to_owned(), Level::Gpu)]),
        );
        let mut llm = make_stub_session(
            "env-qwen4-ask",
            0,
            1,
            BTreeMap::from([("qwen4-ask".to_owned(), Level::Gpu)]),
        );
        llm.executor.hello.runtime_version = "cozy-llama/0.29.0".into();

        let mut custom_wasm = make_stub_session(
            "env-wasm-custom-kernel",
            0,
            1,
            BTreeMap::from([("acme-custom-kernel".to_owned(), Level::Gpu)]),
        );
        custom_wasm.executor.hello.runtime_version = "cozy-wasm-gpu-worker/0.29.0".into();

        let strassen_birth = strassen.executor.birth.clone();
        let llm_birth = llm.executor.birth.clone();
        let custom_birth = custom_wasm.executor.birth.clone();

        assert!(matches!(
            pool.keep_idle(&engine, strassen).expect("cache strassen"),
            Disposition::Cached
        ));
        std::thread::sleep(std::time::Duration::from_millis(5));
        assert!(matches!(
            pool.keep_idle(&engine, llm).expect("cache llm"),
            Disposition::Cached
        ));
        std::thread::sleep(std::time::Duration::from_millis(5));
        // Even though `custom_wasm` is the MOST recently used session, VRAM pressure must reap
        // the isolated custom-GPU-kernel worker first to free its dedicated ~400 MiB+ context.
        assert!(matches!(
            pool.keep_idle(&engine, custom_wasm)
                .expect("cache custom wasm"),
            Disposition::Cached
        ));

        assert!(pool.end_idle_on(0, &[]));
        assert!(
            custom_birth.ended().unwrap_or(false),
            "idle isolated custom-GPU-kernel worker must be reaped first when VRAM is needed"
        );
        assert!(!llm_birth.ended().unwrap_or(true));
        assert!(!strassen_birth.ended().unwrap_or(true));

        pool.stop().expect("stop pool");
    }

    #[test]
    fn parse_varena_measurements_accepts_array_and_cozy_llama_object() {
        // 1. Multi-rank array payload (legacy/torch per-rank figures)
        let array_val = serde_json::json!([
            {"gpu": 0, "stats": {"request": "req-1", "host": 4096}},
            {"gpu": 1, "stats": {"request": "req-1"}}
        ]);
        let rows = parse_varena_measurements(&array_val).expect("parse array");
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].gpu, 0);
        assert_eq!(rows[0].stats.request, "req-1");
        assert_eq!(rows[0].stats.host, Some(4096));
        assert_eq!(rows[1].gpu, 1);
        assert_eq!(rows[1].stats.host, None);

        // 2. Single-device `cozy-llama` `VarenaBackend::telemetry_json` map payload
        let llama_obj = serde_json::json!({
            "device": 0,
            "room": {
                "capacity": 34_000_000_000u64,
                "working_live": 0,
                "pinned": 0,
                "weights_resident": 22_000_000_000u64,
                "free": 12_000_000_000u64
            },
            "stats": {
                "weights_resident": 22_000_000_000u64,
                "working_live": 0,
                "allocations": 10,
                "frees": 10
            }
        });
        let llama_rows = parse_varena_measurements(&llama_obj).expect("parse cozy-llama map");
        assert_eq!(llama_rows.len(), 1);
        assert_eq!(llama_rows[0].gpu, 0);
        assert_eq!(llama_rows[0].stats.host, None);

        // 3. Invalid primitive still returns an error.
        let invalid = serde_json::json!("not-a-row-or-array");
        assert!(parse_varena_measurements(&invalid).is_err());
    }

    #[test]
    fn selected_bytes_excludes_cpu_resident_ple_tensors() {
        use tensorfs::format::{Body, Component, Dtype, Header, Location, Tensor};

        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::open(dir.path()).expect("open store");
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

    #[test]
    fn should_keep_demoted_cozy_llama_checks_vram_and_host_ram_headroom() {
        const GIB: u64 = 1 << 30;
        // 32 GB RTX 5090 + 18 GB DiT + 64 GB host RAM -> keep demoted cozy-llama alive.
        assert!(should_keep_demoted_cozy_llama(Some(32 * GIB), 18 * GIB, 64 * GIB));
        // 24 GB RTX 4090 + 16 GB DiT + 64 GB host RAM -> keep demoted cozy-llama alive.
        assert!(should_keep_demoted_cozy_llama(Some(24 * GIB), 16 * GIB, 64 * GIB));
        // 24 GB RTX 4090 + 22 GB DiT -> tight VRAM, must kill PID for the last ~430 MiB.
        assert!(!should_keep_demoted_cozy_llama(Some(24 * GIB), 22 * GIB, 64 * GIB));
        // Tight host RAM (< 4 GiB available) -> must kill PID.
        assert!(!should_keep_demoted_cozy_llama(Some(32 * GIB), 18 * GIB, 2 * GIB));
        // Unknown GPU capacity -> conservative kill fallback.
        assert!(!should_keep_demoted_cozy_llama(None, 0, 64 * GIB));
    }

}

#[cfg(all(test, unix))]
pub(crate) mod node_daemon_tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    pub(crate) fn write_mock_cozy_runtime(dir: &Path, name: &str, multi_lane: u32) -> PathBuf {
        write_mock_cozy_runtime_with_caps(dir, name, multi_lane, "[]")
    }

    pub(crate) fn write_mock_cozy_runtime_with_caps(
        dir: &Path,
        name: &str,
        multi_lane: u32,
        parallel_caps_json: &str,
    ) -> PathBuf {
        let path = dir.join(name);
        let script = format!(
            r#"#!/usr/bin/python3
import json, os, socket, struct, sys, threading

SEALED_NAMES = [
    "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "OMP_NUM_THREADS",
    "TMPDIR", "CUDA_CACHE_PATH",
    "NCCL_GRAPH_REGISTER", "NCCL_LOCAL_REGISTER", "NCCL_RUNTIME_CONNECT",
    "NCCL_NVLS_ENABLE",
]
MULTI_LANE = {multi_lane}
PARALLEL_CAPS = {parallel_caps_json}

def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)

def read_frame(sock):
    hdr = recv_exact(sock, 4)
    if hdr is None:
        return None
    (length,) = struct.unpack(">I", hdr)
    body = recv_exact(sock, length)
    if body is None:
        return None
    return json.loads(body.decode("utf-8"))

def write_frame(sock, obj):
    raw = json.dumps(obj).encode("utf-8")
    sock.sendall(struct.pack(">I", len(raw)) + raw)

def serve_conn(sock):
    try:
        while True:
            cmd = read_frame(sock)
            if cmd is None:
                break
            name = cmd.get("cmd", "")
            if name == "hello":
                sealed = {{k: os.environ.get(k, "") for k in SEALED_NAMES}}
                reply = {{
                    "reply": "hello",
                    "ok": True,
                    "pid": os.getpid(),
                    "ppid": os.getppid(),
                    "pgid": os.getpgrp(),
                    "runtime_version": "cozy-runtime/0.29.0-test",
                    "tensorfs_version": "0.28.0",
                    "sealed": sealed,
                    "previews": 1,
                    "releases": 1,
                    "prewarms": 1,
                }}
                if MULTI_LANE > 0:
                    reply["option_b_worker"] = MULTI_LANE
                if PARALLEL_CAPS:
                    reply["parallel_capabilities"] = PARALLEL_CAPS
                write_frame(sock, reply)
            elif name == "open_lane":
                if MULTI_LANE == 0:
                    write_frame(sock, {{
                        "reply": "open_lane", "ok": False,
                        "code": "unsupported", "detail": "legacy single-lane binary",
                    }})
                    continue
                target = cmd.get("socket", "")
                try:
                    lane_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    lane_sock.connect(target)
                except Exception as err:
                    write_frame(sock, {{
                        "reply": "open_lane", "ok": False,
                        "code": "connect_failed", "detail": str(err),
                    }})
                    continue
                t = threading.Thread(target=serve_conn, args=(lane_sock,), daemon=True)
                t.start()
                write_frame(sock, {{"reply": "open_lane", "ok": True, "quiescent": True}})
            elif name == "start":
                write_frame(sock, {{"reply": "start", "ok": True, "quiescent": True}})
            elif name == "load":
                write_frame(sock, {{"reply": "load", "ok": True, "quiescent": True, "resident_models": []}})
            elif name == "map":
                write_frame(sock, {{"reply": "map", "ok": True, "quiescent": True, "resident_models": []}})
            elif name in ("cancel", "release", "preview", "prewarm"):
                pass
            else:
                write_frame(sock, {{"reply": name, "ok": False, "code": "unsupported", "detail": name}})
    except Exception:
        pass
    finally:
        try:
            sock.close()
        except Exception:
            pass

def main():
    sys.stderr.write("mock-node-daemon-stderr-marker\n")
    sys.stderr.flush()
    endpoint = None
    args = sys.argv[1:]
    for i, a in enumerate(args):
        if a in ("--connect", "--socket") and i + 1 < len(args):
            endpoint = args[i + 1]
    if not endpoint:
        sys.exit(2)
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(endpoint)
    serve_conn(s)

if __name__ == "__main__":
    main()
"#
        );
        fs::write(&path, script).expect("write mock cozy-runtime");
        let mut perms = fs::metadata(&path).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&path, perms).expect("chmod +x");
        path
    }

    fn make_held_strassen_gen(dir: &Path, binary: PathBuf) -> HeldGeneration {
        let gens_dir = dir.join("gens");
        fs::create_dir_all(&gens_dir).unwrap();
        let gen_id = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let h3_builtin =
            api::builtins::find_by_application("h3:app").expect("minimax-h3 builtin present");
        crate::published::publish_native_generation(
            &gens_dir,
            gen_id,
            "_/minimax-h3",
            "0.29.0",
            &h3_builtin.interface_value(),
            "sha256:h3-phase3",
            &crate::native_executor::NativeExecutor::Strassen(binary),
        )
        .expect("publish native generation");
        let catalog = crate::catalog::Catalog::new(&gens_dir).unwrap();
        catalog.resolve(gen_id).expect("resolve generation")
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
                placeable: vec![],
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
                message: "cozy-llama sidecar failed: CUDA_ERROR_ILLEGAL_ADDRESS (CUresult 700)".into(),
                traceback: String::new(),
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
            }),
            ..Frame::default()
        };
        assert!(!is_reply_cuda_poisoned(&invalid_input_reply));
    }


    #[test]
    fn lane_target_devices_populates_executor_visible_logical_ordinals_and_empty_for_cpu() {
        // Test partitioned physical envelope ("2,3") AND UUID-addressed envelope ("GPU-aaaa,GPU-bbbb")
        // so both node-daemon (`lane_attached = true`, sealed to `all_devices()`) and standalone
        // per-lane executors (`lane_attached = false`, sealed to `lane_devices(start, degree)`)
        // always emit executor-visible logical CUDA ordinals matching `CUDA_VISIBLE_DEVICES`.
        for devices in ["2,3", "GPU-aaaa,GPU-bbbb"] {
            let dir = tempfile::tempdir().expect("tempdir");
            let store = Arc::new(Store::open(dir.path().join("store")).expect("store"));
            let cfg: GpuConfig = serde_json::from_value(serde_json::json!({ "devices": devices }))
                .expect("gpu config");
            let pool = Pool::new(&dir.path().join("pool"), cfg, store).expect("pool");

            let cpu_lane = pool.lane(0, 0).expect("cpu lane");
            assert!(pool.lane_target_devices(0, cpu_lane, true).is_empty());
            assert!(pool.lane_target_devices(0, cpu_lane, false).is_empty());

            let gpu0 = pool.lane(0, 1).expect("envelope slot 0");
            assert_eq!(pool.lane_target_devices(0, gpu0, true), vec![0]);
            assert_eq!(pool.lane_target_devices(0, gpu0, false), vec![0]);

            // Envelope slot 1: node daemon sees all 2 devices so slot 1 is logical ordinal 1;
            // standalone executor is sealed to just slot 1 so its logical CUDA ordinal is 0!
            let gpu1 = pool.lane(1, 1).expect("envelope slot 1");
            assert_eq!(pool.lane_target_devices(1, gpu1, true), vec![1]);
            assert_eq!(pool.lane_target_devices(1, gpu1, false), vec![0]);

            let gang01 = pool.lane(0, 2).expect("gang 0..2");
            assert_eq!(pool.lane_target_devices(0, gang01, true), vec![0, 1]);
            assert_eq!(pool.lane_target_devices(0, gang01, false), vec![0, 1]);

            pool.stop().expect("stop pool");
        }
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

    fn write_mock_cozy_llama(
        dir: &Path,
        name: &str,
        keep_in_ram: bool,
        map_log_path: &Path,
    ) -> PathBuf {
        let path = dir.join(name);
        let ram_models = if keep_in_ram {
            r#"[{"construction": "qwen4-ask", "gpu": 0, "tier": "ram", "needs_load": True}]"#
        } else {
            "[]"
        };
        let script = format!(
            r#"#!/usr/bin/python3
import json, os, socket, struct, sys

SEALED_NAMES = [
    "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "OMP_NUM_THREADS",
    "TMPDIR", "CUDA_CACHE_PATH",
    "NCCL_GRAPH_REGISTER", "NCCL_LOCAL_REGISTER", "NCCL_RUNTIME_CONNECT",
    "NCCL_NVLS_ENABLE",
]
MAP_LOG = {map_log:?}

def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)

def read_frame(sock):
    hdr = recv_exact(sock, 4)
    if hdr is None:
        return None
    (length,) = struct.unpack(">I", hdr)
    body = recv_exact(sock, length)
    if body is None:
        return None
    return json.loads(body.decode("utf-8"))

def write_frame(sock, obj):
    raw = json.dumps(obj).encode("utf-8")
    sock.sendall(struct.pack(">I", len(raw)) + raw)

def main():
    endpoint = None
    args = sys.argv[1:]
    for i, a in enumerate(args):
        if a in ("--socket", "--connect") and i + 1 < len(args):
            endpoint = args[i + 1]
    if not endpoint:
        sys.exit(2)
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(endpoint)
    try:
        while True:
            cmd = read_frame(s)
            if cmd is None:
                break
            name = cmd.get("cmd", "")
            if name == "hello":
                sealed = {{k: os.environ.get(k, "") for k in SEALED_NAMES}}
                write_frame(s, {{
                    "reply": "hello",
                    "ok": True,
                    "pid": os.getpid(),
                    "ppid": os.getppid(),
                    "pgid": os.getpgrp(),
                    "runtime_version": "cozy-llama/0.29.0-test",
                    "tensorfs_version": "0.28.0",
                    "sealed": sealed,
                    "previews": 0,
                    "releases": 1,
                }})
            elif name == "map":
                with open(MAP_LOG, "a") as fh:
                    fh.write(json.dumps(cmd) + "\n")
                write_frame(s, {{
                    "reply": "map",
                    "ok": True,
                    "quiescent": True,
                    "resident_models": {ram_models},
                }})
            elif name in ("start", "load"):
                write_frame(s, {{"reply": name, "ok": True, "quiescent": True}})
            elif name in ("cancel", "release", "preview", "prewarm"):
                pass
            else:
                write_frame(s, {{"reply": name, "ok": False, "code": "unsupported", "detail": name}})
    finally:
        try:
            s.close()
        except Exception:
            pass

if __name__ == "__main__":
    main()
"#,
            map_log = map_log_path.to_string_lossy(),
            ram_models = ram_models,
        );
        fs::write(&path, script).expect("write mock cozy-llama");
        let mut perms = fs::metadata(&path).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&path, perms).expect("chmod +x");
        path
    }

    #[test]
    fn prepare_gpu_call_demotes_standalone_cozy_llama_to_ram_and_falls_back_when_tight() {
        const GIB: u64 = 1 << 30;
        let dir = tempfile::tempdir().expect("tempdir");
        let map_log = dir.path().join("map.log");
        let llama_bin = write_mock_cozy_llama(dir.path(), "mock-cozy-llama", true, &map_log);
        let store = Arc::new(Store::open(dir.path().join("store")).expect("store"));
        let mut cfg: GpuConfig =
            serde_json::from_value(serde_json::json!({ "devices": "0" })).expect("gpu config");
        cfg.inventory = vec![crate::machine::receipt::Gpu {
            device_index: 0,
            device_name: "Mock RTX 5090".into(),
            device_uuid: "GPU-mock-0".into(),
            driver_version: "570.0".into(),
            memory_bytes: 32 * GIB,
            pci_bus_id: "0000:01:00.0".into(),
            compute_cap: "12.0".into(),
            memory_class: "discrete".into(),
        }];
        let pool = Pool::new(&dir.path().join("pool"), cfg, store.clone()).expect("pool");
        let engine = Engine::open(&dir.path().join("exec"), store).expect("engine");

        let gens_dir = dir.path().join("gens-llm");
        fs::create_dir_all(&gens_dir).unwrap();
        let qwen4_builtin = api::builtins::find("qwen4").expect("qwen4 builtin");
        let gen_id = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        crate::published::publish_native_generation(
            &gens_dir,
            gen_id,
            "_/qwen4",
            "0.1.0",
            &qwen4_builtin.interface_value(),
            "sha256:qwen4-test",
            &crate::native_executor::NativeExecutor::Llm(llama_bin.clone()),
        )
        .expect("publish llm gen");
        let catalog = crate::catalog::Catalog::new(&gens_dir).unwrap();
        let held_llm = catalog.resolve(gen_id).expect("resolve llm gen");
        let llm_plan = Plan {
            id: "plan-qwen4".into(),
            construction: "qwen4-ask".into(),
            executor: "env-qwen4-ask".into(),
            executor_binary: None,
            installation: "qwen4".into(),
            generation: held_llm.record.identity.clone(),
            entrypoint: "ask".into(),
            slots: vec![],
            sources: vec![],
            unbound: BTreeMap::new(),
            degree: 1,
        };
        let mut llm_session = pool
            .new_session(&engine, &held_llm, &llm_plan, 0, |_, _| Ok(()))
            .expect("spawn mock cozy-llama");
        llm_session.started = true;
        llm_session.loaded.insert("qwen4-ask".into(), Level::Gpu);
        llm_session
            .loaded_manifests
            .insert("qwen4-ask".into(), vec!["sha256:qwen4".into()]);
        if let Some(entry) = pool.models.lock().unwrap().get_mut(&llm_session.executor.birth.pid) {
            entry
                .constructions
                .insert("qwen4-ask".into(), vec!["sha256:qwen4".into()]);
        }
        let llm_birth = llm_session.executor.birth.clone();
        assert!(matches!(
            pool.keep_idle(&engine, llm_session).expect("keep llm idle"),
            Disposition::Cached
        ));
        assert!(
            pool.warm_gpu_constructions().contains("qwen4-ask"),
            "idle cozy-llama must be tracked as GPU-warm before cross-executor demotion"
        );

        // 1. Incoming `cozy-runtime` job needing 14 GiB on 32 GiB GPU: demotes standalone
        //    `cozy-llama` via `Command::Map(Level::Ram)` instead of killing the PID!
        let dit_bin = write_mock_cozy_runtime(dir.path(), "mock-cozy-runtime-demote", 1);
        let held_dit = make_held_strassen_gen(&dir.path().join("dit-gens"), dit_bin.clone());
        let dit_plan = make_strassen_plan(&held_dit, &dit_bin, 1);
        let incoming_dit = pool
            .new_session(&engine, &held_dit, &dit_plan, 0, |_, _| Ok(()))
            .expect("open cozy-runtime lane 0");
        let retired = pool
            .prepare_gpu_call_for_bytes_with_host_avail(
                &engine,
                "",
                &incoming_dit,
                14 * GIB,
                64 * GIB,
            )
            .expect("prepare_gpu_call demotes cozy-llama");
        assert_eq!(
            retired,
            0,
            "cozy-llama should be demoted, not killed (map_log={:?})",
            fs::read_to_string(&map_log)
        );
        assert!(
            !llm_birth.ended().unwrap_or(true),
            "demoted standalone cozy-llama PID must stay alive for PinnedGgufHostCache reload"
        );
        assert_eq!(pool.gpu_affinity("qwen4-ask").ram_lanes, vec![0..1]);
        assert!(pool.warm_gpu_constructions().is_empty());
        let logged_maps = fs::read_to_string(&map_log).expect("read map log");
        let map_lines: Vec<&str> = logged_maps.lines().collect();
        assert_eq!(map_lines.len(), 1);
        let map_cmd: serde_json::Value =
            serde_json::from_str(map_lines[0]).expect("parse logged map command");
        assert_eq!(map_cmd["cmd"], "map");
        assert_eq!(map_cmd["construction"], "*");
        assert_eq!(map_cmd["level"], "ram");

        // 2. Second DiT call on the same 32 GiB GPU leaves the already-demoted `cozy-llama` alone
        //    with zero duplicate `Map` IPC and zero PID kill.
        let retired2 = pool
            .prepare_gpu_call_for_bytes_with_host_avail(
                &engine,
                "",
                &incoming_dit,
                16 * GIB,
                64 * GIB,
            )
            .expect("second DiT call keeps demoted cozy-llama");
        assert_eq!(retired2, 0);
        assert!(!llm_birth.ended().unwrap_or(true));
        assert_eq!(
            fs::read_to_string(&map_log).expect("read map log").lines().count(),
            1,
            "already-demoted cozy-llama must not receive duplicate Map(Ram) commands"
        );

        // 3. Incoming huge job needing 31 GiB on 32 GiB GPU: VRAM too tight for ~430 MiB context,
        //    so `prepare_gpu_call_for_bytes` falls back to terminating the PID!
        let retired3 = pool
            .prepare_gpu_call_for_bytes_with_host_avail(
                &engine,
                "",
                &incoming_dit,
                31 * GIB,
                64 * GIB,
            )
            .expect("tight VRAM kills demoted cozy-llama");
        assert_eq!(retired3, 1);
        assert!(
            llm_birth.ended().unwrap_or(false),
            "tight VRAM fallback must terminate standalone cozy-llama PID"
        );

        drop(incoming_dit);
        pool.stop().expect("stop pool");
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
                    model_class: "CustomDit".into(),
                    model_binding_path: "run.models.m".into(),
                    model_parameter_name: "m".into(),
                    components: vec!["transformer".into()],
                    store: String::new(),
                    snapshot: "sha256:1111".into(),
                    tree: None,
                    release: "1.0".into(),
                    package: "acme/pkg".into(),
                    model: "acme/model@1.0".into(),
                    view: None,
                    homes: BTreeMap::new(),
                },
                lane: "bf16".into(),
                precision: "bf16".into(),
                selected_encoded_bytes: 2 * 1024 * 1024 * 1024,
                on_demand: false,
                placeable: vec![],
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

    #[test]
    fn root_lane_skips_stuck_holder_recovery_when_holder_scope_is_locked() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Arc::new(Store::open(dir.path().join("store")).expect("store"));
        let cfg: GpuConfig =
            serde_json::from_value(serde_json::json!({ "devices": "0" })).expect("gpu config");
        let pool = Pool::new(&dir.path().join("pool"), cfg, store.clone()).expect("pool");
        let engine = Engine::open_with_options(
            &dir.path().join("exec"),
            store,
            false,
            api::config::EncryptObjects::Ephemeral,
            false,
        )
        .expect("engine");
        let vault = engine.sealed_vault().expect("sealed vault");
        vault.unlock_scope("project:lock-a", [0x11; 32], "actor-a").unwrap();
        vault.unlock_scope("project:lock-b", [0x22; 32], "actor-b").unwrap();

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

        let rec_a = accept_in("project:lock-a", "actor-a", "req-a");
        let rec_b = accept_in("project:lock-b", "actor-b", "req-b");
        let holder_root = RootKey::new(Some("project:lock-a".into()), rec_a.root_seq());
        let waiter_root = RootKey::new(Some("project:lock-b".into()), rec_b.root_seq());

        // Holder acquires the lane and a call slot, marks terminal in its journal, then its scope
        // locks before teardown releases the call slot.
        let _hold_a = pool.allocations.register(holder_root.clone(), 1);
        let _hold_b = pool.allocations.register(waiter_root.clone(), 1);
        let mut claims = vec![None; 1];
        let affinity = crate::scheduler::allocation::GpuAffinity::default();
        let lane = pool
            .root_lane(&engine, &holder_root, &mut claims, &affinity)
            .expect("holder gets lane");
        assert_eq!(lane, 0..1);
        let slot = pool
            .allocations
            .call(Some(&holder_root), None, 0..1, &claims)
            .expect("holder gets call slot");
        crate::sealed_vault::within_scope("project:lock-a".into(), || {
            engine
                .end_preparation(
                    &rec_a.id,
                    crate::journal::Outcome::Failed(Failure::machine("done", "done")),
                )
                .unwrap();
        });
        assert!(!engine.root_in_flight(&holder_root));
        vault.lock_scope("project:lock-a").unwrap();

        // Waiter in scope B must stay queued (`Err(None)`), NOT fail with stuck-holder recovery.
        let mut waiter_claims = vec![None; 1];
        let outcome = pool.root_lane(&engine, &waiter_root, &mut waiter_claims, &affinity);
        assert_eq!(
            outcome,
            Err(None),
            "locked holder scope must be treated as tearing down, not stuck-holder failure"
        );
        assert!(pool.allocations.holds(&holder_root));

        // Control check: once scope A is unlocked and its journal confirms it is terminal with no
        // owned thread in flight, stuck-holder recovery DOES fire for the leaked call slot.
        vault.unlock_scope("project:lock-a", [0x11; 32], "actor-a").unwrap();
        let mut waiter_claims_after_unlock = vec![None; 1];
        let recovered =
            pool.root_lane(&engine, &waiter_root, &mut waiter_claims_after_unlock, &affinity);
        assert!(
            matches!(recovered, Err(Some(ref msg)) if msg.contains("Another render ended")),
            "unlocked terminal holder with leaked call slot must still trigger stuck-holder error, got {recovered:?}"
        );

        drop(slot);
        drop(_hold_b);
        drop(_hold_a);
        pool.stop().expect("stop pool");
    }

    #[test]
    fn disk_stalled_and_figures_isolate_same_run_id_across_scopes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Arc::new(Store::open(dir.path().join("store")).expect("store"));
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
        let call_a = memory::Call { ranks: vec![], package: "pkg-a".into(), shape: "s1".into() };
        let call_b = memory::Call { ranks: vec![], package: "pkg-b".into(), shape: "s2".into() };

        let dispatched_a =
            Dispatched::new(&pool.devices, key_a.clone(), "pkg-a", "s1", pool.running.clone());
        pool.running.start(key_a.clone(), call_a);
        let dispatched_b =
            Dispatched::new(&pool.devices, key_b.clone(), "pkg-b", "s2", pool.running.clone());
        pool.running.start(key_b.clone(), call_b);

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

        // Dropping dispatched_a must not undispatch or drop dispatched_b's figures/running entry.
        drop(dispatched_a);
        assert_eq!(pool.running.lock().unwrap().len(), 1);
        assert!(pool.running.lock().unwrap().contains_key(&key_b));
        if let Some(mem) = &pool.devices[0].memory {
            mem.figures.record_request(&key_b, 4096);
            assert_eq!(mem.figures.host_peak("pkg-b", "s2"), Some(4096));
            assert_eq!(mem.figures.host_peak("pkg-a", "s1"), None);
        }
        drop(dispatched_b);
        assert!(pool.running.lock().unwrap().is_empty());

        pool.stop().expect("stop pool");
    }

    #[test]
    fn option_b_hello_probe_unlocks_advertised_ulysses_degrees_and_caps_unadvertised() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Arc::new(Store::open(dir.path().join("store")).expect("store"));
        let cfg_2gpu: GpuConfig =
            serde_json::from_value(serde_json::json!({ "devices": "0,1" })).expect("2-gpu config");
        let pool = Pool::new(&dir.path().join("pool"), cfg_2gpu, store).expect("pool");

        let ulysses_bin = write_mock_cozy_runtime_with_caps(
            dir.path(),
            "mock-option-b-ulysses",
            1,
            r#"[{"family": "minimax-h3", "entrypoints": ["generate", "fl2va_segment", "ref2va_segment", "regenerate_shot"], "supported_degrees": [1, 2, 4, 7, 8]}]"#,
        );
        let no_nccl_bin = write_mock_cozy_runtime_with_caps(dir.path(), "mock-option-b-no-nccl", 1, "[]");
        let legacy_bin = write_mock_cozy_runtime_with_caps(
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

    fn write_mock_cozy_runtime_recording_argv(
        dir: &Path,
        name: &str,
        argv_log_path: &Path,
    ) -> PathBuf {
        let path = dir.join(name);
        let script = format!(
            r#"#!/usr/bin/python3
import json, os, socket, struct, sys

SEALED_NAMES = [
    "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "OMP_NUM_THREADS",
    "TMPDIR", "CUDA_CACHE_PATH",
    "NCCL_GRAPH_REGISTER", "NCCL_LOCAL_REGISTER", "NCCL_RUNTIME_CONNECT",
    "NCCL_NVLS_ENABLE",
]
ARGV_LOG = {argv_log:?}

def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)

def read_frame(sock):
    hdr = recv_exact(sock, 4)
    if hdr is None:
        return None
    (length,) = struct.unpack(">I", hdr)
    body = recv_exact(sock, length)
    if body is None:
        return None
    return json.loads(body.decode("utf-8"))

def write_frame(sock, obj):
    raw = json.dumps(obj).encode("utf-8")
    sock.sendall(struct.pack(">I", len(raw)) + raw)

def main():
    args = sys.argv[1:]
    with open(ARGV_LOG, "a") as fh:
        fh.write(json.dumps(args) + "\n")
    endpoint = None
    worker_inc = 0
    for i, a in enumerate(args):
        if a in ("--connect", "--socket") and i + 1 < len(args):
            endpoint = args[i + 1]
        elif a == "--worker-incarnation" and i + 1 < len(args):
            worker_inc = int(args[i + 1])
    if not endpoint or worker_inc < 1:
        sys.stderr.write(f"missing endpoint or invalid --worker-incarnation: {{args}}\n")
        sys.exit(2)
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(endpoint)
    try:
        while True:
            cmd = read_frame(s)
            if cmd is None:
                break
            name = cmd.get("cmd", "")
            if name == "hello":
                sealed = {{k: os.environ.get(k, "") for k in SEALED_NAMES}}
                write_frame(s, {{
                    "reply": "hello",
                    "ok": True,
                    "pid": os.getpid(),
                    "ppid": os.getppid(),
                    "pgid": os.getpgrp(),
                    "runtime_version": "cozy-runtime/0.29.0-test",
                    "tensorfs_version": "0.28.0",
                    "sealed": sealed,
                    "previews": 1,
                    "releases": 1,
                    "prewarms": 1,
                    "option_b_worker": 1,
                    "worker_incarnation": worker_inc,
                }})
            elif name in ("start", "load", "map"):
                write_frame(s, {{"reply": name, "ok": True, "quiescent": True}})
            else:
                write_frame(s, {{"reply": name, "ok": False, "code": "unsupported", "detail": name}})
    finally:
        try:
            s.close()
        except Exception:
            pass

if __name__ == "__main__":
    main()
"#,
            argv_log = argv_log_path.to_string_lossy(),
        );
        fs::write(&path, script).expect("write mock cozy-runtime recording argv");
        let mut perms = fs::metadata(&path).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&path, perms).expect("chmod +x");
        path
    }

    #[test]
    fn worker_spawn_and_respawn_increment_worker_incarnation_argv_and_scheduler() {
        let dir = tempfile::tempdir().expect("tempdir");
        let argv_log = dir.path().join("worker-argv.jsonl");
        let runtime_bin =
            write_mock_cozy_runtime_recording_argv(dir.path(), "mock-cozy-inc", &argv_log);
        let store = Arc::new(Store::open(dir.path().join("store")).expect("store"));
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
        // alongside `__cozy_runtime`.
        for expected in 1u64..=3 {
            let session = pool
                .new_session(&engine, &held, &plan, 0, |_, _| Ok(()))
                .expect("spawn strassen worker on lane 0");
            assert_eq!(session.executor.hello.worker_incarnation, expected);
            assert_eq!(session.effective_worker_incarnation(), expected);
            session.executor.terminate().expect("terminate lane 0 worker");
        }

        // GPU lane 1 maintains its own independent monotonic incarnation counter (1 -> 2).
        for expected in 1u64..=2 {
            let session = pool
                .new_session(&engine, &held, &plan, 1, |_, _| Ok(()))
                .expect("spawn strassen worker on lane 1");
            assert_eq!(session.executor.hello.worker_incarnation, expected);
            assert_eq!(session.effective_worker_incarnation(), expected);
            session.executor.terminate().expect("terminate lane 1 worker");
        }

        pool.stop().expect("stop pool 1");

        // Reopen Pool against the same pool root: next spawn on lane 0 must get 4
        // (strictly > 3, never resetting to 1 across Engine restarts).
        let reopened = Pool::new(&pool_root, make_cfg(), store).expect("reopen pool");
        let after_restart = reopened
            .new_session(&engine, &held, &plan, 0, |_, _| Ok(()))
            .expect("spawn after Engine restart");
        assert_eq!(after_restart.executor.hello.worker_incarnation, 4);
        assert_eq!(after_restart.effective_worker_incarnation(), 4);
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
                "multi-call Strassen worker must launch __cozy_runtime"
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
        let store = Arc::new(Store::open(dir.path().join("store")).expect("store"));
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

}
