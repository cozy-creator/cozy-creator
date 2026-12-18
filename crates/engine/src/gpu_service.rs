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
    gpu_allocation::Claims,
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
pub(crate) use load_ahead::Predicted;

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
}
impl Session {
    fn lane(&self) -> std::ops::Range<usize> {
        self.start..self.start + self.degree as usize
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
    /// daemon (keyed by `session_key(&env, start)`), so releasing a construction reaches every
    /// lane sharing the daemon PID.
    extra_lines: BTreeMap<String, device_executor::Line>,
    /// Per-lane constructions owned by attached lanes of a multi-lane node-wide daemon, keyed by
    /// `session_key(&env, start)`. Kept reconciled into `constructions` when a lane closes so
    /// TensorFS GC never loses track of a live sibling or gang lane's models.
    lane_constructions: BTreeMap<String, BTreeMap<String, Vec<String>>>,
    constructions: BTreeMap<String, Vec<String>>,
    /// Each construction a call of its runs on, and how many.
    live: BTreeMap<String, usize>,
}

/// Executor `pid`'s entry in `Pool::models`, gone when its process (or last attached lane) exits.
struct ModelsEntry(Weak<Mutex<BTreeMap<u32, ExecutorModels>>>, u32, Option<String>);
impl Drop for ModelsEntry {
    fn drop(&mut self) {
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
                        models.remove(&self.1);
                    }
                }
            } else {
                models.remove(&self.1);
            }
        }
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

/// The `sessions` key of `plan`'s executor whose lane starts at GPU `start`.
fn session_key(plan: &str, start: usize) -> String {
    match start {
        0 => plan.into(),
        _ => format!("{plan}@{start}"),
    }
}

/// Inverse of [`session_key`]: splits `"<plan>@<start>"` back into `(<plan>, <start>)`, defaulting
/// to `start = 0` when no numeric `@<start>` suffix is present.
fn parse_session_key(key: &str) -> (&str, usize) {
    match key.rsplit_once('@') {
        Some((plan, start)) => match start.parse::<usize>() {
            Ok(start) => (plan, start),
            Err(_) => (key, 0),
        },
        None => (key, 0),
    }
}

/// Prefix used by `cozy-runtime` for runtime-owned `cozy-llama` sidecar checkpoints reported
/// through `Frame::resident_models` (`#4474`). Excluded from app `levels()` and job construction
/// warm sets while still reported in `StatusFrame::resident` and `gpu_affinity` `other_vram_lanes`.
const SIDECAR_LLM_PREFIX: &str = "sidecar-llm:";

/// Per-construction residency record kept in [`Pool::levels`], tracking which GPU lane width the
/// owning executor holds so multi-GPU affinity can match exact lanes and avoid evicting other
/// resident models.
struct ResidentLevel {
    app: App,
    level: Level,
    owner: Birth,
    width: usize,
    /// Checkpoint manifest digests (`sha256:<hex>`) held by this construction or runtime sidecar,
    /// enabling [`Pool::resident`] to report both active and idle GPU residency accurately (`#4474`).
    manifests: Vec<String>,
}

/// Build a [`crate::gpu_allocation::GpuAffinity`] hint for `target` from a snapshot of resident
/// `(construction, lane, level)` entries across the machine's GPUs.
fn affinity_from_levels<'a>(
    target: &str,
    entries: impl IntoIterator<Item = (&'a str, std::ops::Range<usize>, Level)>,
) -> crate::gpu_allocation::GpuAffinity {
    let mut affinity = crate::gpu_allocation::GpuAffinity::default();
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
fn rank_placement_starts(
    starts: std::ops::Range<usize>,
    degree: usize,
    affinity: &crate::gpu_allocation::GpuAffinity,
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
/// - Pure-Strassen `.wasm` packages (`uses_custom_gpu_kernels: false`) share Strassen's in-process
///   CUDA/Metal context via the multi-lane `cozy-runtime` node daemon (0 extra VRAM overhead).
/// - `.wasm` packages bundling custom `.fatbin`/`.ptx`/`.metallib` GPU kernels
///   (`uses_custom_gpu_kernels: true`) return `None` so Engine spawns an isolated child OS process
///   (`cozy __cozy_wasm_gpu_worker`) with its own dedicated CUDA/Metal context and hard `SIGKILL`
///   watchdog.
fn node_daemon_strassen_binary(
    native: Option<&crate::native_executor::NativeExecutor>,
) -> Option<String> {
    match native {
        Some(crate::native_executor::NativeExecutor::Strassen(path)) => {
            Some(strassen_daemon_key(path, false))
        }
        Some(crate::native_executor::NativeExecutor::StrassenMultiCall(path)) => {
            Some(strassen_daemon_key(path, true))
        }
        Some(crate::native_executor::NativeExecutor::StrassenWasm {
            binary,
            multi_call,
            uses_custom_gpu_kernels: false,
            ..
        }) => Some(strassen_daemon_key(binary, *multi_call)),
        Some(crate::native_executor::NativeExecutor::StrassenWasm {
            uses_custom_gpu_kernels: true,
            ..
        })
        | Some(crate::native_executor::NativeExecutor::Llm(_))
        | None => None,
    }
}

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

/// Per-binary supervisor entry for Shape A's single node-wide `cozy-runtime` daemon owning all
/// envelope GPUs `0..N-1` (`cozy-creator#4346`, Phase 3).
///
/// Negotiates capability strictly via `Hello::multi_lane`:
/// - `multi_lane > 0` -> keeps one persistent `cozy-runtime` process alive and opens concurrent
///   per-GPU and multi-GPU Ulysses gang lanes via `Command::OpenLane` (restarting cleanly on crash).
/// - `multi_lane == 0` -> refused cleanly (all v0.1 `cozy-runtime` binaries support multi-lane).
#[derive(Default)]
struct NodeDaemonEntry {
    state: Mutex<Option<NodeDaemonState>>,
    /// Signaled whenever `state` leaves [`NodeDaemonState::Starting`] (`cl-1415` / RB-8).
    ready: std::sync::Condvar,
    /// Truthful runtime-advertised multi-GPU capabilities from `Hello::parallel_capabilities`.
    capabilities: Mutex<Vec<executor_api::ParallelCapability>>,
    /// Dedicated multi-TE GPU ordinals from `Hello::dedicated_te_gpus`.
    dedicated_te_gpus: Mutex<Vec<i32>>,
}

/// Cooldown after a failed cold multi-lane capability probe before another speculative probe
/// retries the same binary (bypassed by actual run launches in `open_node_daemon_lane` and
/// cleared by `retire_native_executors` on Strassen hot-swap).
const NODE_DAEMON_PROBE_COOLDOWN: std::time::Duration = std::time::Duration::from_secs(10);

enum NodeDaemonState {
    /// A `spawn_owned` + `Hello` handshake is currently in flight off-lock (`cl-1415` / RB-8).
    /// Non-blocking readers (`is_live_node_daemon`, `reap`, `idle_handles`) treat this as
    /// not-yet-live without blocking unrelated dispatch/settle, while concurrent callers of
    /// `ensure_node_daemon_for_binary` wait on `NodeDaemonEntry::ready`.
    Starting,
    Active {
        control: Arc<NodeDaemonControl>,
        seal: Seal,
        _dir: File,
        wake_attached: bool,
    },
    /// Binary previously negotiated `Hello::multi_lane > 0` on this pool and its daemon was later
    /// retired or reaped; read-only/cached dispatch checks stay multi-GPU until hot-swap
    /// (`retire_native_executors`) clears `node_daemons`.
    MultiLaneKnown,
    /// A speculative cold capability probe failed to spawn or complete `Hello`; suppresses
    /// repeated spawn storms during [`NODE_DAEMON_PROBE_COOLDOWN`].
    ProbeFailed {
        at: Instant,
    },
}

/// Shared handle to a node-wide `cozy-runtime` daemon's control executor (`cl-1415` / `cl-1416`).
/// Liveness, lane-count, pidfd, and kill queries never lock the control IPC mutex so
/// `NodeDaemonEntry::state` and `Pool::draining_daemons` are never held across blocking IPC.
struct NodeDaemonControl {
    birth: Birth,
    exact: platform::process::Exact,
    lanes: device_executor::LaneRegistryHandle,
    external_gpus: u32,
    line: device_executor::Line,
    executor: Mutex<Option<DeviceExecutor>>,
}

impl NodeDaemonControl {
    fn new(executor: DeviceExecutor) -> io::Result<Arc<Self>> {
        let birth = executor.birth.clone();
        let exact = executor.clone_exact()?;
        let lanes = executor.lane_registry();
        let external_gpus = executor.hello.external_gpus;
        let line = executor.line();
        Ok(Arc::new(Self {
            birth,
            exact,
            lanes,
            external_gpus,
            line,
            executor: Mutex::new(Some(executor)),
        }))
    }

    fn is_alive(&self) -> bool {
        !self.exact.ended()
    }

    fn registered_lane_stream_count(&self) -> usize {
        self.lanes.len()
    }

    fn has_other_registered_lanes(&self, exclude_token: Option<u64>) -> bool {
        self.lanes.has_other(exclude_token)
    }

    fn observer_pidfd(&self) -> io::Result<File> {
        Ok(self.exact.try_clone()?.into_file())
    }

    fn kill(&self) -> io::Result<()> {
        self.exact.kill().map_err(io::Error::from)
    }

    fn retain_until_exit(&self, resource: impl Send + 'static) {
        if let Some(exec) = self.executor.lock().unwrap().as_mut() {
            exec.retain_until_exit(resource);
        }
    }

    fn command(
        &self,
        cmd: &Command,
        services: &mut impl device_executor::Services,
    ) -> io::Result<device_executor::Frame> {
        let mut guard = self.executor.lock().unwrap();
        let Some(exec) = guard.as_mut() else {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "node daemon control already terminated",
            ));
        };
        if !exec.is_alive() {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "node daemon already exited",
            ));
        }
        exec.command(cmd, services)
    }

    #[allow(clippy::too_many_arguments)]
    fn open_lane(
        &self,
        lane_root: PathBuf,
        lane_socket: PathBuf,
        lane_id: &str,
        devices: &str,
        seal: &Seal,
        generation_hold: Option<Arc<File>>,
        on_birth: &impl Fn(&Birth, &Cancellation) -> io::Result<()>,
    ) -> io::Result<DeviceExecutor> {
        let mut guard = self.executor.lock().unwrap();
        let Some(exec) = guard.as_mut() else {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "node daemon control already terminated",
            ));
        };
        exec.open_lane(
            lane_root,
            lane_socket,
            lane_id,
            devices,
            seal,
            generation_hold,
            on_birth,
        )
    }

    /// Force-terminate the daemon, killing `exact` first so any concurrent off-lock control IPC
    /// wakes immediately instead of blocking teardown.
    fn terminate(&self) -> io::Result<Option<device_executor::Ended>> {
        let _ = self.exact.kill();
        let exec = self.executor.lock().unwrap().take();
        exec.map(DeviceExecutor::terminate).transpose()
    }

    fn terminate_gracefully(
        &self,
        grace: std::time::Duration,
    ) -> io::Result<Option<device_executor::Ended>> {
        let exec = self.executor.lock().unwrap().take();
        exec.map(|e| e.terminate_gracefully(grace)).transpose()
    }
}

/// A retired node-wide daemon whose CUDA context was poisoned on one GPU, kept alive strictly
/// while healthy sibling GPU lanes finish their in-flight invokes (`cl-1415` / RB-1; Owner
/// decision 2026-12-18). Terminated as soon as active sibling lanes reach 0.
struct DrainingNodeDaemon {
    control: Arc<NodeDaemonControl>,
    _dir: File,
    fault_reason: String,
}

pub(crate) struct Pool {
    root: PathBuf,
    serving: Arc<Serving>,
    /// Scopes JIT caches to this machine run; earlier runs' scopes are removed at start.
    incarnation: String,
    config: GpuConfig,
    store: Arc<Store>,
    /// This machine's memory log, in its store's `logs`.
    notes: MemoryLog,
    /// Each root's lane and each GPU's call (`gpu_allocation`).
    allocations: Arc<crate::gpu_allocation::Allocations>,
    /// Idle GPU executors by `session_key` of their `env`: a call takes its own out for its run.
    /// One per environment, App, degree and lane.
    sessions: Mutex<BTreeMap<String, Session>>,
    /// Supervised node-wide multi-lane `cozy-runtime` daemons keyed by canonical binary path.
    /// Declared after `sessions` so attached lane sockets close before daemon control processes
    /// terminate during drop.
    node_daemons: Mutex<BTreeMap<String, Arc<NodeDaemonEntry>>>,
    /// Retired node daemons draining active healthy sibling GPU lanes before termination
    /// (`cl-1415` / RB-1).
    draining_daemons: Mutex<Vec<DrainingNodeDaemon>>,
    /// Recorded faulting cause/GPU for retired or crashed node daemons so sibling runs that die
    /// from a shared-daemon crash/OOM carry the real fault cause instead of generic `signal: 9`.
    daemon_faults: Mutex<std::collections::HashMap<Birth, String>>,
    /// Idle deviceless executors, least recently used first: any number per `env`, as many as
    /// ran at once. They end with their generation.
    deviceless: Mutex<Vec<Session>>,
    /// Set (under `sessions`) once the pool stops: an executor coming back then is ended.
    stopped: std::sync::atomic::AtomicBool,
    /// Exact live executor lane leaders by PID, including sessions taken out for a call.
    leaders: Mutex<BTreeMap<u32, Leader>>,
    /// Per-lane leaders for multi-lane node-daemon sessions sharing one daemon PID (keyed by
    /// `session_key(&env, start)`).
    lane_leaders: Mutex<BTreeMap<String, Leader>>,
    /// Every live executor's constructions and what its calls run on (tfs-303), by PID.
    models: Arc<Mutex<BTreeMap<u32, ExecutorModels>>>,
    /// Every live GPU executor process (leaders and followers), with exact exit ownership.
    tenants: memory::Tenants,
    /// Each caller's warm set, in the order it sent it.
    members: Mutex<BTreeMap<String, Vec<Arc<Member>>>>,
    /// One pass over the warm sets at a time.
    keeping: Mutex<()>,
    /// Each construction a cached executor holds, by `session_key` of the construction and its
    /// lane: its App, residency level, exact owner, and lane width, retained during its call.
    levels: Mutex<BTreeMap<String, ResidentLevel>>,
    /// Active Tier 2 yieldable background GPU invokes keyed by scope-qualified `RunKey` (`xs-262`).
    active_yieldable: Mutex<BTreeMap<RunKey, Arc<ActiveYieldable>>>,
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
    /// Optional single-flight on-demand sidecar self-healer checked before spawning native GPU executors.
    sidecar_healer: Mutex<Option<Arc<crate::machine::local_sidecars::SidecarHealer>>>,
    // Drop session/resource custody before ending the actual spawning thread.
    launcher: crate::child_launcher::ChildLauncher,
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
///
/// Prefers the typed `phase` field emitted by `cozy-runtime` (`"decode"` / `"peak_vram"`), falling
/// back to `stage` substring matching only when `phase` is absent on older progress JSON.
fn is_in_peak_vae_stage(record: &Execution) -> bool {
    let Some(progress) = record
        .progress
        .as_deref()
        .and_then(|p| serde_json::from_str::<serde_json::Value>(p).ok())
    else {
        return false;
    };
    if let Some(phase) = progress.get("phase").and_then(serde_json::Value::as_str) {
        return matches!(phase, "decode" | "peak_vram");
    }
    let Some(stage) = progress.get("stage").and_then(serde_json::Value::as_str) else {
        return false;
    };
    let lower = stage.to_ascii_lowercase();
    lower.contains("vae") || lower.contains("decod") || lower.contains("upscal")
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

/// Residual VRAM held by a live idle `cozy-runtime` node daemon (CUDA primary context +
/// cuBLAS/cuDNN handles + optional warm companion `cozy-llama` sidecar CUDA context, ~1.4 GiB
/// observed on RTX 4090 after Fibo-2).
const COZY_RUNTIME_DAEMON_IDLE_CONTEXT_BYTES: u64 = 1536 * 1024 * 1024;
/// Minimum extra GPU VRAM headroom (beyond `incoming_gpu_bytes +
/// COZY_RUNTIME_DAEMON_IDLE_CONTEXT_BYTES`) required to keep an idle `cozy-runtime` node daemon
/// alive across a cross-executor handoff to a standalone executor (covering incoming KV cache,
/// compute scratch, and NVIDIA driver reserve; combined with idle context = 4 GiB).
const COZY_RUNTIME_DAEMON_KEEP_VRAM_HEADROOM_BYTES: u64 = 2560 * 1024 * 1024;
/// Graceful EOF shutdown wait when terminating an idle `cozy-runtime` node daemon so its
/// `ExecutorSession::drop` terminates any detached shared `cozy-llama` sidecar (including its
/// 2s `SIGTERM` -> `SIGKILL` fallback) before Engine kills `cozy-runtime`.
const NODE_DAEMON_GRACEFUL_SHUTDOWN_WAIT: std::time::Duration =
    std::time::Duration::from_secs(5);

/// Whether GPU VRAM is tight enough for `incoming_gpu_bytes` (e.g. Qwen4-35B ~22.8 GB on a
/// 24 GB RTX 4090) that any idle `cozy-runtime` node daemon (and its companion `cozy-llama`
/// sidecar) must be terminated to reclaim 100% of VRAM (`0 MiB` residual context) instead of
/// staying alive with closed/demoted lanes.
///
/// On 32 GB+ GPUs (RTX 5090, H100, etc.) where `gpu_total - incoming_gpu_bytes >= 4 GiB`,
/// returns `false` so the node daemon stays warm for fast lane reuse.
fn should_terminate_idle_node_daemon_for_vram(
    gpu_total_bytes: Option<u64>,
    incoming_gpu_bytes: u64,
) -> bool {
    if incoming_gpu_bytes == 0 {
        return false;
    }
    let total = match gpu_total_bytes {
        Some(total) if total > 0 => total,
        _ => return false,
    };
    let needed = incoming_gpu_bytes
        .saturating_add(COZY_RUNTIME_DAEMON_IDLE_CONTEXT_BYTES)
        .saturating_add(COZY_RUNTIME_DAEMON_KEEP_VRAM_HEADROOM_BYTES);
    total < needed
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

/// Coordination state for a single active Tier 2 yieldable background GPU invoke (`xs-262`).
#[derive(Debug, Clone, PartialEq, Eq)]
enum Tier2YieldPhase {
    Running,
    Pending {
        for_root: RootKey,
        requested_at: Instant,
    },
    Yielded {
        for_root: RootKey,
        freed_bytes: u64,
        leased: bool,
    },
    Declined,
}

struct ActiveYieldable {
    run_key: RunKey,
    lane: std::ops::Range<usize>,
    priority: api::machine::RequestPriority,
    line: device_executor::Line,
    phase: Mutex<Tier2YieldPhase>,
}

/// RAII registration guard removing an invoke from `Pool::active_yieldable` when `Command::Invoke`
/// completes, errors, or unwinds (`xs-262`).
struct ActiveYieldableReg<'a> {
    pool: &'a Pool,
    run_key: RunKey,
    active: Option<Arc<ActiveYieldable>>,
}

impl Drop for ActiveYieldableReg<'_> {
    fn drop(&mut self) {
        if self.active.is_some() {
            self.pool.active_yieldable.lock().unwrap().remove(&self.run_key);
        }
    }
}

/// RAII drop guard attached to a Tier 2 interactive [`Permit`] (`xs-262`, Owner decision 2026-12-18):
/// unloads/demotes the interactive `cozy-llama` session on `device` FIRST (so `<44 GiB` GPUs have
/// full VRAM back before the paused DiT remaps 20+ GiB of VMM slabs), then guarantees
/// `Command::Resume` is sent to the yielded background invoke whenever the interactive call
/// finishes, fails, cancels, or unwinds.
struct Tier2ResumeGuard {
    pool: Arc<Pool>,
    device: usize,
    yieldable: Arc<ActiveYieldable>,
}

impl Drop for Tier2ResumeGuard {
    fn drop(&mut self) {
        self.pool.unload_idle_llm_before_tier2_resume(self.device);
        {
            let mut phase = self.yieldable.phase.lock().unwrap();
            *phase = Tier2YieldPhase::Running;
        }
        let _ = self.yieldable.line.send(&Command::Resume(executor_api::Resume {
            request_id: self.yieldable.run_key.id.clone(),
        }));
    }
}

pub(crate) struct Permit {
    pool: Arc<Pool>,
    // Drop `_tier2_resume` BEFORE `token` so `cozy-llama` is unloaded and `Command::Resume` is
    // sent while `yielded_interactive` still holds `device` (preventing a second interactive job
    // from racing in before the paused DiT resumes).
    _tier2_resume: Option<Tier2ResumeGuard>,
    token: crate::gpu_allocation::Permit,
}
/// A deviceless root's allocation (Slurm-style), held while its call runs: its children's GPU
/// steps run in its lane.
pub(crate) struct RootAllocation {
    pool: Arc<Pool>,
    engine: Weak<Engine>,
    hold: crate::gpu_allocation::Hold,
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
            Self {
                exits: std::sync::OnceLock::new(),
                disk_watch: Mutex::new(None),
                launcher,
                root: root.to_path_buf(),
                serving: Arc::default(),
                allocations: crate::gpu_allocation::Allocations::new(envelope.len()),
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
                notes,
                sessions: Mutex::new(BTreeMap::new()),
                node_daemons: Mutex::new(BTreeMap::new()),
                draining_daemons: Mutex::new(Vec::new()),
                daemon_faults: Mutex::new(std::collections::HashMap::new()),
                deviceless: Mutex::new(Vec::new()),
                stopped: Default::default(),
                leaders: Mutex::default(),
                lane_leaders: Mutex::default(),
                models: Arc::default(),
                tenants,
                members: Mutex::new(BTreeMap::new()),
                keeping: Mutex::new(()),
                levels: Mutex::new(BTreeMap::new()),
                active_yieldable: Mutex::new(BTreeMap::new()),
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
                sidecar_healer: Mutex::new(None),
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
        let mut idle: Vec<(bool, Instant, String, std::ops::Range<usize>)> = {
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
    fn end_session(&self, key: &str) -> bool {
        let Some(session) = self.sessions.lock().unwrap().remove(key) else {
            return false;
        };
        let (plan, start, degree) = (session.env.clone(), session.start, session.degree);
        let lane_attached = session.executor.is_lane_attached();
        let birth = session.executor.birth.clone();
        self.notes.note(serde_json::json!({"event": "end_idle", "plan": plan,
            "constructions": session.loaded.keys().collect::<Vec<_>>(), "gpus": start..start + degree as usize}));
        if let Err(error) = self.terminate_session_executor(
            session.executor,
            &format!("ending idle executor {key}"),
        ) {
            tracing::warn!("memory: ending idle executor {key}: {error}");
        }
        if lane_attached {
            self.retire_lane_session(&plan, start, &birth, true);
        } else {
            self.ended(&plan, start);
        }
        true
    }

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
    fn gpu_total_bytes(&self, index: usize) -> Option<u64> {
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
    fn session_holds_gpu_vram(&self, session: &Session) -> bool {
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
    fn session_holds_host_cache(&self, session: &Session) -> bool {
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
    fn retire_conflicting_idle_executors(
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
        let mut kept_demoted = std::collections::HashSet::<String>::new();
        loop {
            let popped = {
                let mut sessions = self.sessions.lock().unwrap();
                let key = sessions
                    .iter()
                    .find(|(key, session)| {
                        !kept_demoted.contains(key.as_str())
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
                            self.sync_external_busy_gpus_to_node_daemons();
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
        let (mut retired_count, retired_lane_attached) = self.retire_conflicting_idle_executors(
            engine,
            id,
            incoming,
            incoming_gpu_bytes,
            host_available_bytes,
            "freeing GPUs from an idle executor",
            "cross_executor_retired_idle",
            false,
        )?;
        // On tight-VRAM GPUs (e.g. 24 GB RTX 4090 when incoming `qwen4-35b` needs ~22.8 GB),
        // merely closing idle `cozy-runtime` lanes leaves ~950 MiB of daemon CUDA primary context
        // + ~430 MiB of sidecar `cozy-llama` CUDA context on the GPU, forcing partial CPU spill.
        // When VRAM headroom is tight for a standalone incoming job, gracefully terminate any
        // completely idle (`registered_lane_stream_count() == 0`) node-wide `cozy-runtime` daemon
        // so both processes exit cleanly and return 100% of VRAM (`0 MiB` residual).
        let mut terminated_idle_daemons = 0usize;
        let run_key = engine.run_key(id);
        let gpu_shared_with_active = incoming.degree > 0
            && self
                .lanes
                .lock()
                .unwrap()
                .iter()
                .any(|(run, other_lane)| {
                    *run != run_key && incoming.lane().any(|d| other_lane.contains(&d))
                });
        if incoming.degree > 0 && !incoming.executor.is_lane_attached() && !gpu_shared_with_active {
            let mut min_gpu_total: Option<u64> = None;
            let mut all_known = true;
            for gpu in incoming.lane() {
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
            if should_terminate_idle_node_daemon_for_vram(gpu_total, incoming_gpu_bytes) {
                terminated_idle_daemons = self.retire_idle_node_daemons(
                    engine,
                    id,
                    incoming,
                    "freeing GPUs from an idle executor",
                    "cross_executor_terminated_idle_node_daemon",
                );
                retired_count += terminated_idle_daemons;
            }
        }
        // When a non-daemon standalone executor (e.g. `cozy-llm`, either fresh spawn OR reloading
        // after `Map(Level::Ram)`) just closed an idle `lane_attached` `cozy-runtime` lane on a
        // dedicated host (and kept the node daemon alive on a spacious GPU), give the daemon's
        // async `ExecutorSession::drop` a short bounded window to release VMM slabs/VAE/sidecar
        // VRAM back to CUDA before `Load` runs (non-fatal on timeout because the live node daemon
        // retains its primary CUDA context).
        let incoming_needs_gpu_load =
            !incoming.started || !incoming.loaded.values().any(|&level| level == Level::Gpu);
        if retired_count > 0
            && retired_lane_attached
            && terminated_idle_daemons == 0
            && !incoming.executor.is_lane_attached()
            && incoming_needs_gpu_load
            && self.config.host.mode == HostMode::Dedicated
        {
            let lane = incoming.lane();
            let other: Vec<_> = self
                .lanes
                .lock()
                .unwrap()
                .iter()
                .filter(|(run, _)| **run != run_key)
                .map(|(_, lane)| lane.clone())
                .collect();
            let check: Vec<_> = lane
                .filter(|index| !other.iter().any(|lane| lane.contains(index)))
                .filter_map(|index| {
                    platform::gpu::Device::open(&self.devices[index].entry)
                        .ok()
                        .map(|device| (index, device))
                })
                .collect();
            let deadline = Instant::now() + std::time::Duration::from_secs(2);
            loop {
                let epoch = engine.activity_epoch();
                let still_busy = check.iter().any(|(_, device)| {
                    device.read().ok().is_some_and(|reading| {
                        !reading.display && reading.total.saturating_sub(reading.free) > IDLE_USE
                    })
                });
                if !still_busy {
                    break;
                }
                if !id.is_empty() && engine.get(id)?.cancel_actor.is_some() {
                    return Err(io::Error::new(
                        io::ErrorKind::Interrupted,
                        "canceled while waiting for GPU memory",
                    ));
                }
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    break;
                }
                engine.wait_activity(
                    epoch,
                    Some(remaining.min(std::time::Duration::from_millis(50))),
                );
            }
        }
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
    /// Probed pairwise GPU interconnect topology (probed once at startup via NVML).
    pub(crate) fn interconnect(&self) -> api::machine::InterconnectClass {
        self.interconnect
    }
    /// Logical GPU ordinals currently advertised by the live/cached `cozy-runtime` daemon as
    /// dedicated multi-TE cache GPUs (`Hello::dedicated_te_gpus`).
    pub(crate) fn dedicated_te_gpus(&self) -> Vec<i32> {
        let entries: Vec<Arc<NodeDaemonEntry>> = {
            let map = self.node_daemons.lock().unwrap();
            map.values().cloned().collect()
        };
        for entry in entries {
            let gpus = entry.dedicated_te_gpus.lock().unwrap();
            if !gpus.is_empty() {
                return gpus.clone();
            }
        }
        Vec::new()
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
        let lane_key = session_key(env, start);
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
        self.sync_external_busy_gpus_to_node_daemons();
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
        let daemon_entries: Vec<Arc<NodeDaemonEntry>> = {
            let daemons = self.node_daemons.lock().unwrap_or_else(|e| e.into_inner());
            daemons.values().cloned().collect()
        };
        for entry in daemon_entries {
            if let Ok(guard) = entry.state.try_lock() {
                if let Some(NodeDaemonState::Active { control, .. }) = guard.as_ref() {
                    let pid = control.birth.pid;
                    if !killed_pids.contains(&pid) {
                        match control.kill() {
                            Ok(()) => {
                                killed_pids.insert(pid);
                            }
                            Err(err) => {
                                tracing::warn!(pid, "failed to SIGKILL cozy-runtime daemon during driver wedge: {err}");
                            }
                        }
                    }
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
            let idle_keys: Vec<String> = self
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
    /// Tells executor `pid` its idle constructions `which` go, their models' holds with them (tfs-303): its next call on one
    /// loads it anew. False when it can't be told, or one is running a call now.
    pub(crate) fn release_constructions(&self, pid: u32, which: &[String]) -> bool {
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
                for lane_map in entry.lane_constructions.values_mut() {
                    lane_map.remove(construction);
                }
            }
        }
        // Drop `self.models` before locking `self.levels` and `self.leaders` (preserves lock order).
        self.levels.lock().unwrap().retain(|key, entry| {
            !(entry.owner.pid == pid && which.iter().any(|c| c == parse_session_key(key).0))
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
        let removed: Vec<String> = session
            .loaded
            .keys()
            .filter(|construction| !kept.contains_key(*construction))
            .map(|construction| session_key(construction, session.start))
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
        let lane_key = session_key(&session.env, session.start);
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
            self.end_session(&session_key(&plan, start));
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
        let Some((start, _permit)) = self.place_with_executor(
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
        let mut result = self.prewarm(engine, held, plan.clone(), start, member.fetch.clone(), preparation);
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
        let key = session_key(&plan.construction, start);
        let holds = self.levels.lock().unwrap().get(&key).map(|entry| entry.level);
        if !force && holds == Some(level) && member.payload.is_none() && build.is_empty() {
            return Ok("mapped");
        }
        let Some(mut session) = self.sessions.lock().unwrap().remove(&session_key(&plan.executor, start)) else {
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
            active_yieldable: None,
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
            if level != Level::Gpu {
                self.sync_external_busy_gpus_to_node_daemons();
            }
        } else {
            if cuda_poisoned && session.executor.is_lane_attached() {
                let cause = reply
                    .as_ref()
                    .ok()
                    .map(|r| {
                        if !r.poisoned.is_empty() {
                            r.poisoned.clone()
                        } else if !r.detail.is_empty() {
                            r.detail.clone()
                        } else {
                            "sticky fatal CUDA fault during warm map".into()
                        }
                    })
                    .unwrap_or_else(|| "sticky fatal CUDA fault during warm map".into());
                let cause = format!("GPU {} {cause}", self.index(start));
                self.retire_poisoned_node_daemon_with_context(
                    &session.executor.birth,
                    session.executor.lane_stream_token(),
                    Some(cause),
                );
            }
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
    /// The highest level an executor of `plan` holds, on any GPU.
    fn level(&self, plan: &str) -> Option<Level> {
        let levels = self.levels.lock().unwrap();
        let of_plan = levels.iter().filter(|(key, _)| parse_session_key(key).0 == plan);
        of_plan.map(|(_, entry)| entry.level).max()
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
    fn keep_idle(&self, engine: &Arc<Engine>, mut session: Session) -> io::Result<Disposition> {
        // Idle, a shared executor holds no project's memo (cl-984).
        session.executor.keep_memo(self.memo.clone());
        // Merge any private project scopes sent via lookahead or direct `PrepareRequest` so
        // `close_project_namespace` always closes idle sessions that prepared private work
        // (`cl-1416` / RB-3).
        for scope in session.executor.touched_projects() {
            session.touched_projects.insert(scope);
        }
        let key = session_key(&session.env, session.start);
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
            session.executor.terminate()?;
            self.retire_returned(&plan, start, &births);
            return Ok(Disposition::ProvenEnded(births));
        }
        let mut session = session;
        // Sync any constructions released mid-call before locking `self.sessions` so they are
        // never resurrected into `self.levels`.
        self.released(&mut session);
        loop {
            let mut sessions = self.sessions.lock().unwrap();
            // Check `is_draining_node_daemon` (and process liveness) UNDER `self.sessions` lock so
            // there is zero TOCTOU window between `retire_poisoned_node_daemon_with_context`
            // pushing to `draining_daemons` + sweeping `self.sessions` and a healthy sibling
            // returning idle (`cl-1415` / RB-1).
            let draining_or_dead = session.executor.is_lane_attached()
                && (self.is_draining_node_daemon(&session.executor.birth)
                    || !session.executor.is_alive());
            if killed || draining_or_dead || self.stopped.load(Ordering::Acquire) {
                drop(sessions);
                let (plan, start) = (session.env.clone(), session.start);
                let lane_attached = session.executor.is_lane_attached();
                let birth = session.executor.birth.clone();
                let births = session_exit_births(&session);
                let term = self.terminate_session_executor(
                    session.executor,
                    &format!("ending uncacheable lane {key}"),
                );
                self.retire_lane_session(&plan, start, &birth, lane_attached);
                term?;
                return Ok(Disposition::ProvenEnded(births));
            }
            if let Some(replaced) = sessions.remove(&key) {
                drop(sessions);
                let replaced_attached = replaced.executor.is_lane_attached();
                let replaced_birth = replaced.executor.birth.clone();
                let births = session_exit_births(&replaced);
                let (plan, start) = (replaced.env.clone(), replaced.start);
                if let Err(error) = self.terminate_session_executor(
                    replaced.executor,
                    &format!("ending replaced executor {key}"),
                ) {
                    tracing::warn!("ending replaced executor {key}: {error}");
                }
                self.await_non_daemon_exits(engine, &births);
                self.retire_lane_session(&plan, start, &replaced_birth, replaced_attached);
                continue;
            }
            session.used = Instant::now();
            let fallback_app = (session.generation.clone(), session.application.clone());
            let width = (session.degree as usize).max(1);
            let mut levels = self.levels.lock().unwrap();
            for (construction, level) in &session.loaded {
                let entry_key = session_key(construction, session.start);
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
    fn retire_canceled(&self, engine: &Arc<Engine>, id: &str, session: Session) -> Disposition {
        let lane = session.lane();
        let lane_attached = session.executor.is_lane_attached();
        let birth = session.executor.birth.clone();
        let births = session_exit_births(&session);
        let (plan, start, began) = (session.env.clone(), session.start, Instant::now());
        let before = self.free(&lane);
        let ended = self.terminate_session_executor(
            session.executor,
            &format!("retiring canceled run {id} on GPU {lane:?}"),
        );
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

    /// Clean up a retired lane session: if the lane was attached to a still-living shared node-wide
    /// daemon, drops only this lane's `lane_leaders` and `levels` on `start` without disturbing
    /// sibling GPU lanes or waiting for the shared daemon PID to exit. If the underlying process
    /// actually exited (standalone or crashed daemon), runs full `retire`.
    fn retire_lane_session(&self, env: &str, start: usize, birth: &Birth, lane_attached: bool) {
        let lane_key = session_key(env, start);
        self.lane_leaders.lock().unwrap().remove(&lane_key);
        if lane_attached && !birth.ended().unwrap_or(false) {
            self.levels.lock().unwrap().retain(|key, entry| {
                !(entry.owner == *birth && parse_session_key(key).1 == start)
            });
            self.reap_draining_node_daemons();
            self.idle_changed();
            return;
        }
        self.retire(env, start, std::slice::from_ref(birth));
        self.reap_draining_node_daemons();
    }

    /// Record the faulting GPU/cause for a retired or crashed node daemon so sibling runs whose
    /// IPC stream breaks on daemon death report the real fault cause (`cl-1415` / RB-1).
    fn record_daemon_fault(&self, birth: &Birth, reason: String) {
        let mut faults = self.daemon_faults.lock().unwrap();
        if faults.len() >= 64 {
            if let Some(oldest) = faults.keys().next().cloned() {
                faults.remove(&oldest);
            }
        }
        faults.entry(birth.clone()).or_insert(reason);
    }

    /// Look up any recorded faulting cause for `birth`.
    fn daemon_fault_reason(&self, birth: &Birth) -> Option<String> {
        self.daemon_faults.lock().unwrap().get(birth).cloned()
    }

    /// True when `birth` belongs to a retired node daemon that is currently draining active
    /// healthy sibling GPU lanes (`cl-1415` / RB-1).
    fn is_draining_node_daemon(&self, birth: &Birth) -> bool {
        self.draining_daemons
            .lock()
            .unwrap()
            .iter()
            .any(|d| d.control.birth == *birth)
    }

    /// Terminate `executor`, escalating to poisoned-daemon retirement if a `lane_attached` handle
    /// refuses to quiesce within grace (`TimedOut`) so a hung lane thread never leaks its GPU lease
    /// inside an active shared daemon (`cl-1415` / RB-5).
    fn terminate_session_executor(
        &self,
        executor: DeviceExecutor,
        context: &str,
    ) -> io::Result<device_executor::Ended> {
        let lane_attached = executor.is_lane_attached();
        let lane_token = executor.lane_stream_token();
        let birth = executor.birth.clone();
        let result = executor.terminate();
        if lane_attached
            && result
                .as_ref()
                .is_err_and(|err| err.kind() == io::ErrorKind::TimedOut)
        {
            self.retire_poisoned_node_daemon_with_context(
                &birth,
                lane_token,
                Some(format!("{context}: lane refused to quiesce within grace")),
            );
        }
        result
    }

    /// Terminate any draining node daemon whose active sibling lanes have reached 0 (or whose
    /// underlying OS process already exited; `cl-1415` / RB-1).
    fn reap_draining_node_daemons(&self) {
        self.reap_draining_node_daemons_excluding(None);
    }

    /// Like [`Self::reap_draining_node_daemons`], optionally excluding `faulting_lane_token` on
    /// `poisoned_birth` when called synchronously from `retire_poisoned_node_daemon_with_context`
    /// before the faulting lane itself has closed its socket.
    fn reap_draining_node_daemons_excluding(
        &self,
        exclude: Option<(&Birth, Option<u64>)>,
    ) {
        let ready: Vec<DrainingNodeDaemon> = {
            let mut draining = self.draining_daemons.lock().unwrap();
            let mut finished = Vec::new();
            let mut i = 0;
            while i < draining.len() {
                let no_other_lanes = match exclude {
                    Some((birth, token)) if draining[i].control.birth == *birth => {
                        !draining[i].control.has_other_registered_lanes(token)
                    }
                    _ => draining[i].control.registered_lane_stream_count() == 0,
                };
                if !draining[i].control.is_alive() || no_other_lanes {
                    finished.push(draining.swap_remove(i));
                } else {
                    i += 1;
                }
            }
            finished
        };
        for item in ready {
            let birth = item.control.birth.clone();
            tracing::info!(
                pid = birth.pid,
                fault = %item.fault_reason,
                "all healthy sibling lanes drained from retired node daemon; terminating daemon"
            );
            if let Err(err) = item.control.terminate() {
                tracing::warn!(
                    pid = birth.pid,
                    error = %err,
                    "terminating drained node-wide cozy-runtime daemon failed"
                );
            }
            self.purge_dead_node_daemon(&birth);
        }
    }

    /// True when `birth` belongs to an active or draining, still-alive supervised node-wide
    /// `cozy-runtime` daemon (which must never be waited on by single-lane `await_executor_exit`
    /// paths). Non-blocking on [`NodeDaemonState::Starting`] (`cl-1415` / RB-8).
    fn is_live_node_daemon(&self, birth: &Birth) -> bool {
        if self
            .draining_daemons
            .lock()
            .unwrap()
            .iter()
            .any(|d| d.control.birth == *birth && d.control.is_alive())
        {
            return true;
        }
        let entries: Vec<Arc<NodeDaemonEntry>> = {
            self.node_daemons.lock().unwrap().values().cloned().collect()
        };
        entries.into_iter().any(|entry| {
            let state = entry.state.lock().unwrap();
            matches!(
                state.as_ref(),
                Some(NodeDaemonState::Active { control, .. })
                    if control.birth == *birth && control.is_alive()
            )
        })
    }

    /// Wait for process exit ONLY for births that are NOT a currently-alive supervised node-wide
    /// daemon (preventing infinite deadlocks on single-lane cancel/error/replace paths).
    fn await_non_daemon_exits(&self, engine: &Arc<Engine>, births: &[Birth]) {
        let wait_on: Vec<Birth> = births
            .iter()
            .filter(|b| !self.is_live_node_daemon(b))
            .cloned()
            .collect();
        if !wait_on.is_empty() {
            await_executor_exit(engine, &wait_on);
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
                // Never block waiting for a still-alive supervised node-wide daemon OS process
                // when only a single lane failed or was canceled!
                births.retain(|b| !self.is_live_node_daemon(b));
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
        let daemons: Vec<Arc<NodeDaemonEntry>> =
            self.node_daemons.lock().unwrap().values().cloned().collect();
        for entry in daemons {
            let state = entry.state.lock().unwrap();
            if let Some(NodeDaemonState::Active { control, .. }) = state.as_ref() {
                if let Ok(fd) = control.observer_pidfd() {
                    handles.push(fd);
                }
            }
        }
        for draining in self.draining_daemons.lock().unwrap().iter() {
            if let Ok(fd) = draining.control.observer_pidfd() {
                handles.push(fd);
            }
        }
        handles
    }
    /// Idle executors that exited leave the pool, and their processes are reaped as they go.
    fn reap(&self) {
        let ended = |s: &Session| s.executor.birth.ended().unwrap_or(false);
        drop(self.deviceless.lock().unwrap().extract_if(.., |s| ended(s)).collect::<Vec<_>>());
        let gone: Vec<Session> = {
            let mut sessions = self.sessions.lock().unwrap();
            let keys: Vec<String> = sessions.iter().filter(|(_, s)| ended(s)).map(|(key, _)| key.clone()).collect();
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
        let daemons: Vec<Arc<NodeDaemonEntry>> =
            self.node_daemons.lock().unwrap().values().cloned().collect();
        for entry in daemons {
            let dead_control = {
                let mut state = entry.state.lock().unwrap();
                match state.as_ref() {
                    Some(NodeDaemonState::Active { control, .. }) if !control.is_alive() => {
                        match std::mem::replace(&mut *state, Some(NodeDaemonState::MultiLaneKnown)) {
                            Some(NodeDaemonState::Active { control, .. }) => Some(control),
                            _ => None,
                        }
                    }
                    _ => None,
                }
            };
            if let Some(control) = dead_control {
                let dead_birth = control.birth.clone();
                tracing::warn!(
                    pid = dead_birth.pid,
                    "reaping exited idle node-wide cozy-runtime daemon"
                );
                let _ = control.terminate();
                self.purge_dead_node_daemon(&dead_birth);
            }
        }
        self.reap_draining_node_daemons();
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

    /// Look up truthful multi-GPU degrees for `(package, entrypoint)` solely from the runtime's
    /// advertised `Hello::parallel_capabilities`. Returns `None` whenever the runtime has not
    /// advertised multi-GPU support for `(package, entrypoint)` (fail-closed single-GPU).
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
        if !self.node_daemon_supports_multi_lane(binary, multi_call, effective_probe) {
            return None;
        }
        let canonical_path = fs::canonicalize(binary).unwrap_or_else(|_| binary.to_path_buf());
        let daemon_key = strassen_daemon_key(&canonical_path, multi_call);
        let entry = {
            let map = self.node_daemons.lock().unwrap();
            map.get(&daemon_key).cloned()
        }?;
        let caps = entry.capabilities.lock().unwrap().clone();
        if caps.is_empty() {
            return None;
        }
        let cap = caps.iter().find(|cap| {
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
        match native {
            None => true,
            Some(exec) if exec.supports_multi_gpu_group() => true,
            Some(crate::native_executor::NativeExecutor::Strassen(bin)) => {
                self.node_daemon_supports_multi_lane(bin, false, allow_probe)
            }
            Some(crate::native_executor::NativeExecutor::StrassenMultiCall(bin)) => {
                self.node_daemon_supports_multi_lane(bin, true, allow_probe)
            }
            Some(_) => false,
        }
    }

    /// True when a node-wide `cozy-runtime` daemon for `binary` supports `Hello::multi_lane > 0`
    /// on this multi-GPU pool.
    ///
    /// When `allow_probe` is `true`, a fresh multi-GPU pool before Run #1 has spawned any lane
    /// (or after a daemon was retired/exited) lazily ensures/probes the node daemon once (`Hello`
    /// handshake only, zero GPU memory) so Run #1 immediately unlocks multi-GPU Ulysses gang
    /// scheduling (`degree > 1`). When `allow_probe` is `false`, returns cached capability only
    /// without spawning any subprocess.
    pub(crate) fn node_daemon_supports_multi_lane(
        &self,
        binary: &Path,
        multi_call: bool,
        allow_probe: bool,
    ) -> bool {
        if self.stopped.load(Ordering::Acquire) || self.devices.len() <= 1 {
            return false;
        }
        let canonical_path = fs::canonicalize(binary).unwrap_or_else(|_| binary.to_path_buf());
        let daemon_key = strassen_daemon_key(&canonical_path, multi_call);
        let entry = {
            let map = self.node_daemons.lock().unwrap();
            map.get(&daemon_key).cloned()
        };
        if let Some(entry) = entry {
            let state = entry.state.lock().unwrap();
            match state.as_ref() {
                Some(NodeDaemonState::Active { control, .. }) if control.is_alive() => return true,
                Some(NodeDaemonState::Active { .. }) | Some(NodeDaemonState::MultiLaneKnown)
                    if !allow_probe =>
                {
                    return true;
                }
                Some(NodeDaemonState::ProbeFailed { at })
                    if !allow_probe || at.elapsed() < NODE_DAEMON_PROBE_COOLDOWN =>
                {
                    return false;
                }
                _ => {}
            }
        }
        if !allow_probe || !canonical_path.is_file() {
            return false;
        }
        match self.ensure_node_daemon_for_binary(
            None,
            None,
            &daemon_key,
            &canonical_path,
            multi_call,
            true,
        ) {
            Ok(Some(_)) => true,
            Ok(None) => false,
            Err(err) => {
                tracing::debug!(
                    binary = %daemon_key,
                    error = %err,
                    "node-wide cozy-runtime multi-lane capability probe failed; capping to degree=1"
                );
                false
            }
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
        Some(Permit { pool: self.clone(), token, _tier2_resume: None })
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
        affinity: &crate::gpu_allocation::GpuAffinity,
    ) -> Result<std::ops::Range<usize>, Option<String>> {
        let (lane, yielded) = self.allocations.lane_with_affinity(root, claims, affinity);
        for (holder, lane) in yielded {
            self.note_gpus(engine, &holder, "release", lane, Some(root));
        }
        match lane {
            crate::gpu_allocation::Lane::Held { lane, new } => {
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
            crate::gpu_allocation::Lane::Waiting { behind, blocker, new } => {
                // Ended, with no thread of it left to drop what it holds, and still holding it: an
                // attempt's slots end before its thread does, so this order rules out its teardown.
                if let crate::gpu_allocation::Blocker::Request { root: holder_root, hint: false } = blocker {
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
    /// The GPUs with an executor of `plan`'s environment now, by envelope index (a lane's first),
    /// each with whether it loaded `plan`'s construction; those that did first.
    /// Whether an executor holds `plan`'s construction loaded: its call reads no weights.
    pub(crate) fn loaded(&self, plan: &Plan) -> bool {
        self.hosting(plan).iter().any(|(_, loaded)| *loaded)
    }

    /// Record a construction's active `Level::Gpu` residency in [`Pool::levels`] as an invocation
    /// begins so [`Pool::resident`] includes checked-out active GPU sessions alongside idle ones
    /// (`#4474`). Deviceless (`degree == 0`) sessions never touch GPU residency.
    fn record_active_gpu_level(&self, session: &Session, construction: &str) {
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
            session_key(construction, session.start),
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
    fn reconcile_resident_models(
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
            let entry_key = session_key(c, session.start);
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
            let (c, start) = parse_session_key(key);
            if c.starts_with(SIDECAR_LLM_PREFIX) {
                return false;
            }
            if start == session.start {
                return lane.clone().any(|g| {
                    matches!(
                        by_gpu_construction.get(&(g, c.to_owned())),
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
                    session_key(&c, gpu_idx),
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
            let sibling_key = session_key(&c, gpu_idx);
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
            let (_, start) = parse_session_key(key);
            let width = entry.width.max(1);
            let gpus: Vec<u32> = (start..start + width)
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
                entry.level == Level::Gpu
                    && !parse_session_key(key).0.starts_with(SIDECAR_LLM_PREFIX)
            })
            .map(|(key, _)| parse_session_key(key).0.to_owned())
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
            let (construction, start) = parse_session_key(key);
            if construction.starts_with(SIDECAR_LLM_PREFIX) {
                continue;
            }
            let width = entry.width.max(1);
            for device in start..start + width {
                by_gpu
                    .entry(device)
                    .or_default()
                    .insert(construction.to_owned());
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
    fn prefer_high_gpu_for_executor(
        &self,
        native_executor: Option<&crate::native_executor::NativeExecutor>,
    ) -> bool {
        self.devices.len() > 1
            && matches!(
                native_executor,
                Some(crate::native_executor::NativeExecutor::Llm(_))
            )
    }

    /// PID of the active shared multi-lane `cozy-runtime` node daemon serving `plan`, if any.
    fn active_node_daemon_pid(
        &self,
        plan: &Plan,
        native_executor: Option<&crate::native_executor::NativeExecutor>,
    ) -> Option<u32> {
        let daemon_key = node_daemon_strassen_binary(native_executor)
            .or_else(|| plan.executor_binary.clone())?;
        let entry = self.node_daemons.lock().unwrap().get(&daemon_key).cloned()?;
        let state = entry.state.lock().unwrap();
        match state.as_ref() {
            Some(NodeDaemonState::Active { control, .. }) if control.is_alive() => {
                Some(control.birth.pid)
            }
            _ => None,
        }
    }

    /// GPU lanes currently holding a warm (`Level::Host` or `Level::Gpu`) model in a *conflicting*
    /// executor family (e.g. standalone `cozy-llama` when `plan` targets `cozy-runtime`, or
    /// `cozy-runtime` when `plan` targets standalone `cozy-llama`), excluding `plan.construction`
    /// itself and runtime-owned `sidecar-llm:*` entries.
    fn conflicting_executor_lanes(
        &self,
        plan: &Plan,
        native_executor: Option<&crate::native_executor::NativeExecutor>,
    ) -> Vec<std::ops::Range<usize>> {
        let incoming_daemon_pid = self.active_node_daemon_pid(plan, native_executor);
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
            let (construction, start) = parse_session_key(key);
            if construction == plan.construction || construction.starts_with(SIDECAR_LLM_PREFIX) {
                continue;
            }
            let Some((owner_env, owner_lane_attached)) =
                owners.get(&(entry.owner.clone(), start))
            else {
                continue;
            };
            if *owner_env == plan.executor {
                continue;
            }
            if *owner_lane_attached
                && incoming_daemon_pid.is_some_and(|daemon_pid| daemon_pid == entry.owner.pid)
            {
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
    pub(crate) fn gpu_affinity(&self, construction: &str) -> crate::gpu_allocation::GpuAffinity {
        let levels = self.levels.lock().unwrap();
        affinity_from_levels(
            construction,
            levels.iter().map(|(key, entry)| {
                let (resident, start) = parse_session_key(key);
                let lane = start..start + entry.width.max(1);
                (resident, lane, entry.level)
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
    ) -> crate::gpu_allocation::GpuAffinity {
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

    fn hosting(&self, plan: &Plan) -> Vec<(usize, bool)> {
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
        let placed = candidates.iter().find_map(|start| take(*start, claims));
        match (&placed, root) {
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
        affinity: &crate::gpu_allocation::GpuAffinity,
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
            headroom: crate::gpu_allocation::SharedVramHeadroom,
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
            let headroom = crate::gpu_allocation::SharedVramHeadroom {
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
        for cand in candidates {
            let (available, device, headroom) = (cand.available, cand.device, cand.headroom);
            if let Some(token) = self.allocations.call_shared_interactive(root, device, headroom) {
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
                return Some((device, Permit { pool: self.clone(), token, _tier2_resume: None }));
            }
        }
        None
    }

    /// Tier 2 cooperative step-boundary pause/resume admission (`xs-262`, Owner decision 2026-12-18):
    /// when Tier 0 (free GPU) and Tier 1 (`>=44 GiB` 1-GPU co-tenancy) cannot place an `Interactive`
    /// LLM/VLM call (e.g. `<44 GiB` consumer GPU or active multi-GPU gang), non-blockingly asks a
    /// yieldable background invoke to pause at its next step boundary (`Command::Yield`), and on
    /// the immediate wakeup after `Event::Yielded`, grants an interactive lease with an RAII
    /// [`Tier2ResumeGuard`] that guarantees `Command::Resume` on completion, error, or cancel.
    fn try_tier2_yield_interactive_place(
        self: &Arc<Self>,
        engine: &Engine,
        plan: &Plan,
        root: &RootKey,
        native_executor: Option<&crate::native_executor::NativeExecutor>,
    ) -> Option<(usize, Permit)> {
        if plan.degree != 1
            || !matches!(native_executor, Some(crate::native_executor::NativeExecutor::Llm(_)))
            || !self.allocations.free_devices().is_empty()
        {
            return None;
        }
        let candidates: Vec<Arc<ActiveYieldable>> = {
            let map = self.active_yieldable.lock().unwrap();
            let mut list: Vec<Arc<ActiveYieldable>> = map
                .values()
                .filter(|y| !y.priority.is_interactive() && !y.lane.is_empty())
                .cloned()
                .collect();
            // Prefer highest GPU index in lane (`N-1`) to keep interactive LLM off GPU 0.
            list.sort_by_key(|y| std::cmp::Reverse(y.lane.end));
            list
        };
        if candidates.is_empty() {
            return None;
        }

        // Pass 1: if any background invoke is ALREADY yielded at a step boundary, claim its
        // highest-index GPU immediately and attach the RAII `Command::Resume` drop guard!
        for y in &candidates {
            let device = y.lane.end.saturating_sub(1);
            let mut phase = y.phase.lock().unwrap();
            if let Tier2YieldPhase::Yielded {
                freed_bytes,
                leased: false,
                ..
            } = *phase
            {
                if let Some(token) = self.allocations.call_yielded_interactive(root, device) {
                    *phase = Tier2YieldPhase::Yielded {
                        for_root: root.clone(),
                        freed_bytes,
                        leased: true,
                    };
                    drop(phase);
                    tracing::info!(
                        root = ?root,
                        yielded_run = %y.run_key,
                        gpu = %self.devices[device].entry,
                        freed_mib = freed_bytes >> 20,
                        "tier2 step-boundary yielded GPU leased to interactive VLM (xs-262)"
                    );
                    self.notes.note(serde_json::json!({
                        "event": "tier2_yield_interactive_admit",
                        "root": root.seq,
                        "scope": root.scope,
                        "yielded_run": y.run_key.id,
                        "yielded_scope": y.run_key.scope,
                        "plan": plan.construction,
                        "gpu": self.devices[device].entry,
                        "freed_bytes": freed_bytes,
                    }));
                    return Some((
                        device,
                        Permit {
                            pool: self.clone(),
                            _tier2_resume: Some(Tier2ResumeGuard {
                                pool: self.clone(),
                                device,
                                yieldable: Arc::clone(y),
                            }),
                            token,
                        },
                    ));
                }
            }
        }

        // Pass 2: if a yield is already in flight (Pending) for a candidate, wait for its
        // `Event::Yielded` wakeup without issuing duplicate `Command::Yield` requests.
        let now = Instant::now();
        for y in &candidates {
            let phase = y.phase.lock().unwrap();
            if matches!(*phase, Tier2YieldPhase::Pending { .. }) {
                return None;
            }
        }

        // Pass 3: non-blockingly send `Command::Yield` to the best eligible background invoke
        // (skipping runs already in peak VAE decode or declined).
        for y in &candidates {
            if engine
                .get_in_scope(&y.run_key)
                .ok()
                .is_some_and(|rec| is_in_peak_vae_stage(&rec))
            {
                continue;
            }
            let should_send = {
                let mut phase = y.phase.lock().unwrap();
                match *phase {
                    Tier2YieldPhase::Running => {
                        *phase = Tier2YieldPhase::Pending {
                            for_root: root.clone(),
                            requested_at: now,
                        };
                        true
                    }
                    _ => false,
                }
            };
            if should_send {
                let sent = y.line.send(&Command::Yield(executor_api::Yield {
                    request_id: y.run_key.id.clone(),
                    reason: "interactive_preempt".into(),
                }));
                if sent {
                    tracing::info!(
                        root = ?root,
                        target_run = %y.run_key,
                        lane = ?y.lane,
                        "tier2 requested cooperative step-boundary yield for interactive VLM (xs-262)"
                    );
                    // Safety watchdog: if the interactive waiter is cancelled before claiming a
                    // yielded GPU, automatically send `Command::Resume` so no render stays stuck.
                    let watch_y = Arc::clone(y);
                    let watch_root = root.clone();
                    let _ = std::thread::Builder::new()
                        .name("tier2-yield-watchdog".into())
                        .spawn(move || {
                            std::thread::sleep(std::time::Duration::from_secs(15));
                            let resume_unclaimed = {
                                let mut phase = watch_y.phase.lock().unwrap();
                                match &*phase {
                                    Tier2YieldPhase::Yielded {
                                        for_root,
                                        leased: false,
                                        ..
                                    } if *for_root == watch_root => {
                                        *phase = Tier2YieldPhase::Running;
                                        true
                                    }
                                    Tier2YieldPhase::Pending {
                                        for_root,
                                        requested_at,
                                    } if *for_root == watch_root && *requested_at == now => {
                                        *phase = Tier2YieldPhase::Running;
                                        true
                                    }
                                    _ => false,
                                }
                            };
                            if resume_unclaimed {
                                let _ = watch_y.line.send(&Command::Resume(executor_api::Resume {
                                    request_id: watch_y.run_key.id.clone(),
                                }));
                            }
                        });
                    return None;
                } else {
                    *y.phase.lock().unwrap() = Tier2YieldPhase::Declined;
                }
            }
        }
        None
    }

    /// Unload or demote any idle standalone `cozy-llama` session occupying `device` BEFORE
    /// sending `Command::Resume` to a Tier 2 step-boundary yielded background render (`xs-262`).
    ///
    /// On `>= 44 GiB` GPUs (e.g. 48–192 GiB multi-GPU gangs), prefers `Command::Map(Level::Ram)`
    /// so `PinnedGgufHostCache` stays warm in host RAM while freeing 100% of GPU weights & KV
    /// cache; on `< 44 GiB` consumer GPUs (or if `Map(Level::Ram)` declines/fails), terminates the
    /// idle `cozy-llama` PID so 0 bytes of residual CUDA context remain before the paused DiT
    /// remaps 20+ GiB of VMM slabs.
    fn unload_idle_llm_before_tier2_resume(&self, device: usize) {
        let large_gpu = self
            .gpu_total_bytes(device)
            .is_some_and(|total| total >= crate::gpu_allocation::SHARED_INTERACTIVE_MIN_GPU_BYTES);
        let mut kept_demoted = std::collections::HashSet::<String>::new();
        let mut changed = false;
        loop {
            let popped = {
                let mut sessions = self.sessions.lock().unwrap();
                let key = sessions
                    .iter()
                    .find(|(key, session)| {
                        !kept_demoted.contains(key.as_str())
                            && session.is_standalone_cozy_llama()
                            && session.lane().contains(&device)
                    })
                    .map(|(key, _)| key.clone());
                key.and_then(|key| sessions.remove(&key).map(|session| (key, session)))
            };
            let Some((key, mut previous)) = popped else { break };

            if large_gpu {
                let holds_gpu = self.session_holds_gpu_vram(&previous);
                let keep_alive = if !holds_gpu {
                    self.session_holds_host_cache(&previous)
                        && !self.stopped.load(Ordering::Acquire)
                        && previous.executor.idle()
                } else {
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
                        _ => false,
                    }
                };
                if keep_alive {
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
                        let plan = stale.env.clone();
                        let start = stale.start;
                        let lane_attached = stale.executor.is_lane_attached();
                        let birth = stale.executor.birth.clone();
                        let _ = stale.executor.terminate();
                        self.retire_lane_session(&plan, start, &birth, lane_attached);
                    }
                    kept_demoted.insert(key);
                    changed = true;
                    continue;
                }
            }

            let (plan, start) = (previous.env.clone(), previous.start);
            let lane_attached = previous.executor.is_lane_attached();
            let birth = previous.executor.birth.clone();
            let _ = previous.executor.terminate();
            self.retire_lane_session(&plan, start, &birth, lane_attached);
            changed = true;
        }
        if changed {
            self.idle_changed();
            self.sync_external_busy_gpus_to_node_daemons();
        }
    }

    /// Notify every live supervised `cozy-runtime` node daemon that advertises
    /// `Hello::external_gpus > 0` of which logical GPU ordinals are currently held by external
    /// non-daemon executors (standalone `cozy-llama`, isolated workers) so `TePlacementRouter`
    /// never grabs a peer GPU owned by Engine (`cl-1414` SC-8).
    fn sync_external_busy_gpus_to_node_daemons(&self) {
        let mut daemon_pids = std::collections::BTreeSet::<u32>::new();
        let mut lines = Vec::<device_executor::Line>::new();
        {
            let daemons = self.node_daemons.lock().unwrap();
            for entry in daemons.values() {
                if let Some(NodeDaemonState::Active { control, .. }) = &*entry.state.lock().unwrap() {
                    daemon_pids.insert(control.birth.pid);
                    // Capability gate (`cl-1414` SC-8): never send `Command::ExternalGpus` to an
                    // older node daemon that does not advertise `external_gpus > 0`, or its
                    // control socket would fail to decode the unknown command.
                    if control.external_gpus > 0 {
                        lines.push(control.line.clone());
                    }
                }
            }
        }
        if lines.is_empty() {
            return;
        }
        // Snapshot idle external sessions whose constructions are completely demoted off GPU VRAM
        // (e.g. `cozy-llama` in `Level::Host` RAM cache) without nesting locks.
        let idle_candidates: Vec<(u32, Birth)> = {
            let sessions = self.sessions.lock().unwrap();
            sessions
                .values()
                .filter(|s| {
                    !s.executor.is_lane_attached()
                        && !s.loaded.values().any(|&level| level == Level::Gpu)
                })
                .map(|s| (s.executor.birth.pid, s.executor.birth.clone()))
                .collect()
        };
        let demoted_idle_pids: std::collections::BTreeSet<u32> = if idle_candidates.is_empty() {
            std::collections::BTreeSet::new()
        } else {
            let levels = self.levels.lock().unwrap();
            idle_candidates
                .into_iter()
                .filter(|(_, birth)| {
                    !levels
                        .values()
                        .any(|entry| entry.owner == *birth && entry.level == Level::Gpu)
                })
                .map(|(pid, _)| pid)
                .collect()
        };
        let mut busy: Vec<i32> = {
            let leaders = self.leaders.lock().unwrap();
            leaders
                .iter()
                .filter(|(pid, leader)| {
                    !daemon_pids.contains(pid)
                        && !demoted_idle_pids.contains(pid)
                        && !leader.birth.ended().unwrap_or(true)
                })
                .flat_map(|(_, leader)| {
                    let width = leader.degree.max(1);
                    (leader.start..leader.start.saturating_add(width))
                        .filter_map(|gpu| i32::try_from(gpu).ok())
                })
                .collect()
        };
        busy.sort_unstable();
        busy.dedup();
        let cmd = Command::ExternalGpus(executor_api::ExternalGpus { busy_devices: busy });
        for line in lines {
            let _ = line.send(&cmd);
        }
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
        let mut placed: Option<(usize, Permit)> = None;
        let mut deferred_soonest = false;
        for start in &candidates {
            let cand = *start..*start + degree;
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
                placed = Some((*start, Permit { pool: self.clone(), token, _tier2_resume: None }));
                break;
            }
        }
        if placed.is_none() && !deferred_soonest && lane.is_none() && priority.is_interactive() {
            if let Some(root_key) = root {
                placed = self
                    .try_shared_interactive_place(
                        engine,
                        plan,
                        root_key,
                        &affinity,
                        native_executor,
                    )
                    .or_else(|| {
                        self.try_tier2_yield_interactive_place(
                            engine,
                            plan,
                            root_key,
                            native_executor,
                        )
                    });
            }
        }
        match (&placed, root) {
            (None, Some(_)) if deferred_soonest => {}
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
                let result = pool.run(&engine, &id, held, plan, 0, calls.as_ref());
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
        let Some((start, permit)) = self.place_for_dispatch(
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
            let result = pool.run(&engine, &id, held, plan, start, calls.as_ref());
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
                    let result = pool.prewarm(&engine, &held, plan, start, Some(fetch), Some(&stop));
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
        mut plan: Plan,
        start: usize,
        fetch: Option<Arc<crate::access::Fetch>>,
        preparation: Option<&Stoppable>,
    ) -> io::Result<&'static str> {
        plan.bind_native_executor(held.record.native_executor.as_ref())?;
        let mut retained = self.sessions.lock().unwrap().remove(&session_key(&plan.executor, start));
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
            Some(session) if session.loaded.contains_key(&plan.construction) => {
                self.keep_idle(engine, session)?;
                return Ok("already loaded");
            }
            Some(session) => {
                serve(&session.executor.cancellation());
                session
            }
            None => {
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
                        let non_daemon: Vec<Birth> = births
                            .into_iter()
                            .filter(|b| !self.is_live_node_daemon(b))
                            .collect();
                        if !non_daemon.is_empty() {
                            self.retire_returned(&plan.executor, start, &non_daemon);
                        }
                        return Err(error);
                    }
                }
            }
        };
        let key = plan.executor.clone();
        let result = self.call(engine, "", held, plan, &mut session, true, None, fetch, None, None);
        if let Some(cancel) = cancellation.lock().unwrap().as_ref() { cancel.disable(); }
        drop(halt);
        match result {
            Ok(_) => {
                let lane_attached = session.executor.is_lane_attached();
                let birth = session.executor.birth.clone();
                let births = session_exit_births(&session);
                if let Err(error) = self.keep_idle(engine, session) {
                    self.await_non_daemon_exits(engine, &births);
                    self.retire_lane_session(&key, start, &birth, lane_attached);
                    return Err(error);
                }
                Ok("loaded")
            }
            Err(error) => {
                let lane_attached = session.executor.is_lane_attached();
                let lane_token = session.executor.lane_stream_token();
                let birth = session.executor.birth.clone();
                let births = session_exit_births(&session);
                let daemon_fault = lane_attached
                    .then(|| self.daemon_fault_reason(&birth))
                    .flatten();
                let (error, quiesce_timed_out) =
                    ended_with(engine, "", error, session.executor, daemon_fault.as_deref());
                if lane_attached && quiesce_timed_out {
                    self.retire_poisoned_node_daemon_with_context(
                        &birth,
                        lane_token,
                        Some(format!("warm load on GPU {start} refused to quiesce")),
                    );
                }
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

    /// Terminates all idle native executor sessions (`sessions` + `deviceless`) and waits
    /// (bounded 5s) for process exit and GPU memory release without stopping the pool.
    /// Called during live Strassen hot-swap after `Updates::drain()` has closed admission.
    pub(crate) fn retire_native_executors(&self) -> io::Result<()> {
        self.retire_native_executors_inner(true)
    }

    fn retire_native_executors_inner(&self, retire_node_daemons: bool) -> io::Result<()> {
        let mut victims: Vec<Session> = Vec::new();
        {
            let mut sessions = self.sessions.lock().unwrap();
            let keys: Vec<String> = sessions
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
        // Terminate supervised node-wide daemons when permitted (`retire_node_daemons`) BEFORE
        // waiting for process exit so lane-attached handles never spin for 5s against a live
        // daemon and hot-swap never leaves an old binary running. During on-demand JIT sidecar
        // healing while other GPU lanes are active, skip terminating live shared daemons so we
        // never SIGTERM active jobs on sibling GPUs.
        let daemon_births = if retire_node_daemons {
            match self.terminate_all_node_daemons() {
                Ok(births) => births,
                Err(error) => {
                    if first_error.is_none() {
                        first_error = Some(error);
                    }
                    Vec::new()
                }
            }
        } else {
            Vec::new()
        };
        if retired.is_empty() && daemon_births.is_empty() {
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
                .chain(daemon_births.iter())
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
            .chain(daemon_births.iter())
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
        for session in sessions.into_values().chain(deviceless) {
            let (plan, start) = (session.env.clone(), session.start);
            record(session.executor.terminate().map(|_| ()));
            self.ended(&plan, start);
        }
        record(self.terminate_all_node_daemons().map(|_| ()));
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
            if let Some(provisioned) = healer.ensure_ready() {
                crate::machine::local_sidecars::apply_executor_env_refresh(
                    &mut environment,
                    &provisioned,
                );
                sidecar_dir = Some(provisioned.lib_dir);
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
    fn run(
        &self,
        engine: &Arc<Engine>,
        id: &str,
        held: HeldGeneration,
        plan: Plan,
        start: usize,
        calls: Option<&Arc<crate::calls::Calls>>,
    ) -> io::Result<Option<Postprocess>> {
        let key = plan.executor.clone();
        let run_key = engine.run_key(id);
        let mut disposition = Disposition::default();
        if plan.degree > 0 {
            self.lanes.lock().unwrap().insert(run_key.clone(), start..start + plan.degree as usize);
        }
        let mut result = self.run_on(engine, id, held, plan, start, calls, &mut disposition);
        let lane = self.lanes.lock().unwrap().remove(&run_key);
        self.sync_external_busy_gpus_to_node_daemons();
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
        // Evict all Tier-0 stage-memo, pre-encode, and prepared-request state for `id` inside
        // every live shared multi-lane node daemon. Clone control handles under lock and perform
        // blocking `Command::ForgetProject` IPC strictly OFF-LOCK so supervisor mutexes are never
        // held across IPC (`cl-1416` / RB-3).
        let forget_cmd = Command::ForgetProject(executor_api::ForgetProject {
            project: id.clone(),
        });
        let entries: Vec<Arc<NodeDaemonEntry>> = {
            self.node_daemons.lock().unwrap().values().cloned().collect()
        };
        let mut active_controls: Vec<Arc<NodeDaemonControl>> = Vec::new();
        for entry in entries {
            let guard = entry.state.lock().unwrap();
            if let Some(NodeDaemonState::Active { control, .. }) = guard.as_ref() {
                if control.is_alive() {
                    active_controls.push(Arc::clone(control));
                }
            }
        }
        let draining_controls: Vec<Arc<NodeDaemonControl>> = {
            self.draining_daemons
                .lock()
                .unwrap()
                .iter()
                .filter(|d| d.control.is_alive())
                .map(|d| Arc::clone(&d.control))
                .collect()
        };
        for control in active_controls {
            if let Err(err) = control.command(&forget_cmd, &mut device_executor::Baseline) {
                tracing::warn!(
                    pid = control.birth.pid,
                    project = %id,
                    error = %err,
                    "ForgetProject on live node daemon failed"
                );
            }
        }
        for control in draining_controls {
            let _ = control.command(&forget_cmd, &mut device_executor::Baseline);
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
        let (key, degree) = (session_key(&plan.executor, start), plan.degree);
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
            Some(session) => {
                *disposition = Disposition::Unknown(session_exit_births(&session));
                engine.register_managed(
                    id,
                    session.executor.birth.clone(),
                    stops(session.executor.cancellation()),
                )?;
                session
            }
            None => {
                say(engine, id, "starting the executor");
                let born = Mutex::new(vec![]);
                let on_birth = |birth: &Birth, cancel: &Cancellation| {
                    born.lock().unwrap().extend(executor_births(birth));
                    engine.register_managed(id, birth.clone(), stops(cancel.clone()))
                };
                let created = self.new_session(engine, &held, &plan, start, on_birth);
                let births: Vec<Birth> = born
                    .into_inner()
                    .unwrap()
                    .into_iter()
                    .filter(|b| !self.is_live_node_daemon(b))
                    .collect();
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
            *disposition = self.keep_idle(engine, session)?;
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
                    self.keep_idle(engine, session)?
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
                        self.keep_idle(engine, session)?
                    };
                    *disposition = settled.with_sidecar_error(sidecar_error);
                    return Ok(post);
                }
                Err(error) => {
                    let lane_attached = session.executor.is_lane_attached();
                    let lane_token = session.executor.lane_stream_token();
                    let daemon_still_alive = lane_attached && session.executor.is_alive();
                    let birth = session.executor.birth.clone();
                    let births = session_exit_births(&session);
                    if daemon_still_alive {
                        *disposition = Disposition::ProvenEnded(Vec::new());
                    } else {
                        *disposition = Disposition::Unknown(births);
                    }
                    let daemon_fault = lane_attached
                        .then(|| self.daemon_fault_reason(&birth))
                        .flatten();
                    if undelivered(&error) {
                        let (err, _, quiesce_timed_out) =
                            ending(error, session.executor, daemon_fault.as_deref());
                        if lane_attached && quiesce_timed_out {
                            self.retire_poisoned_node_daemon_with_context(
                                &birth,
                                lane_token,
                                Some(format!("run {id}: lane on GPU {start} refused to quiesce")),
                            );
                        }
                        if daemon_still_alive {
                            self.retire_lane_session(&fresh.executor, start, &birth, true);
                        }
                        err
                    } else {
                        let (err, quiesce_timed_out) = ended_with(
                            engine,
                            id,
                            error,
                            session.executor,
                            daemon_fault.as_deref(),
                        );
                        if lane_attached && quiesce_timed_out {
                            self.retire_poisoned_node_daemon_with_context(
                                &birth,
                                lane_token,
                                Some(format!("run {id}: lane on GPU {start} refused to quiesce")),
                            );
                        }
                        if daemon_still_alive {
                            self.retire_lane_session(&fresh.executor, start, &birth, true);
                        }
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
        self.run_on(engine, id, held, fresh, start, calls, disposition)
    }

    /// Return or create the per-binary supervisor entry for a node-wide `cozy-runtime` daemon.
    fn node_daemon_entry(&self, binary: &str) -> Arc<NodeDaemonEntry> {
        let mut daemons = self.node_daemons.lock().unwrap();
        daemons
            .entry(binary.to_owned())
            .or_insert_with(|| Arc::new(NodeDaemonEntry::default()))
            .clone()
    }

    /// Purge all stale idle sessions, `levels`, `leaders`, `lane_leaders`, `models`, and `tenants`
    /// owned by a crashed/exited node daemon incarnation so zero stale leases or warm-affinity
    /// entries survive daemon restart.
    fn purge_dead_node_daemon(&self, dead_birth: &Birth) {
        let removed: Vec<Session> = {
            let mut sessions = self.sessions.lock().unwrap();
            let keys: Vec<String> = sessions
                .iter()
                .filter(|(_, s)| s.executor.birth == *dead_birth)
                .map(|(k, _)| k.clone())
                .collect();
            keys.into_iter()
                .filter_map(|k| sessions.remove(&k))
                .collect()
        };
        for session in removed {
            let _ = session.executor.terminate();
        }
        self.levels
            .lock()
            .unwrap()
            .retain(|_, entry| entry.owner != *dead_birth);
        self.leaders
            .lock()
            .unwrap()
            .retain(|_, leader| leader.birth != *dead_birth);
        self.lane_leaders
            .lock()
            .unwrap()
            .retain(|_, leader| leader.birth != *dead_birth);
        self.tenants
            .lock()
            .unwrap()
            .retain(|_, t| t.exact.birth() != dead_birth);
        self.models.lock().unwrap().remove(&dead_birth.pid);
        self.ledgers_exited();
        self.idle_changed();
    }

    /// Retire a supervised node-wide `cozy-runtime` daemon whose CUDA context has been poisoned
    /// on a GPU lane (`cl-1415` / RB-1; Owner decision 2026-12-18: Harden Shape A):
    /// - Marks the supervisor slot back to `MultiLaneKnown` so new lanes spawn a fresh daemon.
    /// - Immediately closes all idle sessions attached to `poisoned_birth`.
    /// - If healthy sibling lanes on OTHER GPUs are still actively executing, moves the daemon
    ///   into `draining_daemons` so they finish their current invoke cleanly, terminating the
    ///   daemon once active sibling lanes reach 0; otherwise terminates immediately.
    ///
    /// Returns `true` when an active daemon matching `poisoned_birth` was found and retired.
    fn retire_poisoned_node_daemon(&self, poisoned_birth: &Birth) -> bool {
        self.retire_poisoned_node_daemon_with_context(poisoned_birth, None, None)
    }

    fn retire_poisoned_node_daemon_with_context(
        &self,
        poisoned_birth: &Birth,
        faulting_lane_token: Option<u64>,
        fault_reason: Option<String>,
    ) -> bool {
        let recorded_reason = fault_reason
            .unwrap_or_else(|| "sticky fatal CUDA fault poisoned a GPU lane".into());
        self.record_daemon_fault(poisoned_birth, recorded_reason.clone());
        let entries: Vec<Arc<NodeDaemonEntry>> = {
            self.node_daemons.lock().unwrap().values().cloned().collect()
        };
        let mut retired = false;
        let mut taken_daemons: Vec<(Arc<NodeDaemonControl>, File)> = Vec::new();
        for entry in entries {
            let taken = {
                let mut guard = entry.state.lock().unwrap();
                match guard.as_ref() {
                    Some(NodeDaemonState::Active { control, .. })
                        if control.birth == *poisoned_birth =>
                    {
                        std::mem::replace(&mut *guard, Some(NodeDaemonState::MultiLaneKnown))
                    }
                    _ => None,
                }
            };
            if let Some(NodeDaemonState::Active { control, _dir, .. }) = taken {
                taken_daemons.push((control, _dir));
                retired = true;
            }
        }
        // Register `poisoned_birth` in `draining_daemons` BEFORE sweeping `self.sessions` so no
        // healthy sibling finishing `Ok` in `keep_idle` can observe `is_draining_node_daemon ==
        // false` and strand an idle lane on the poisoned daemon (`cl-1415` / RB-1 TOCTOU fix).
        if !taken_daemons.is_empty() {
            let mut draining = self.draining_daemons.lock().unwrap();
            for (control, dir) in taken_daemons {
                draining.push(DrainingNodeDaemon {
                    control,
                    _dir: dir,
                    fault_reason: recorded_reason.clone(),
                });
            }
        }
        // Close all idle sessions attached to `poisoned_birth` immediately so they cannot be
        // reused and so only genuinely active in-flight sibling lanes remain registered.
        let idle_sessions: Vec<Session> = {
            let mut sessions = self.sessions.lock().unwrap();
            let keys: Vec<String> = sessions
                .iter()
                .filter(|(_, s)| s.executor.birth == *poisoned_birth)
                .map(|(k, _)| k.clone())
                .collect();
            keys.into_iter()
                .filter_map(|k| sessions.remove(&k))
                .collect()
        };
        for session in idle_sessions {
            let (env, start) = (session.env.clone(), session.start);
            let _ = session.executor.terminate();
            let lane_key = session_key(&env, start);
            self.lane_leaders.lock().unwrap().remove(&lane_key);
            self.levels.lock().unwrap().retain(|key, entry| {
                !(entry.owner == *poisoned_birth && parse_session_key(key).1 == start)
            });
        }
        // Reap immediately if no healthy sibling lanes remain (excluding `faulting_lane_token`),
        // terminating the poisoned daemon and purging its metadata right away; otherwise leave it
        // in `draining_daemons` until the remaining healthy sibling lanes finish.
        self.reap_draining_node_daemons_excluding(Some((poisoned_birth, faulting_lane_token)));
        if self.is_draining_node_daemon(poisoned_birth) {
            tracing::warn!(
                pid = poisoned_birth.pid,
                fault = %recorded_reason,
                "marking CUDA-poisoned node daemon as draining while healthy sibling GPU lanes finish"
            );
            self.idle_changed();
        } else if !retired {
            self.purge_dead_node_daemon(poisoned_birth);
        }
        retired
    }

    /// Gracefully terminate every active node-wide `cozy-runtime` daemon that has zero attached
    /// lanes (`registered_lane_stream_count() == 0`) so tight-VRAM GPUs (e.g. 24 GB RTX 4090
    /// loading a ~22.8 GB standalone LLM) reclaim 100% of VRAM (daemon primary CUDA context +
    /// sidecar `cozy-llama` CUDA context). Transitions each retired daemon entry back to
    /// `MultiLaneKnown` so the next `cozy-runtime` call respawns cleanly without re-probing.
    fn retire_idle_node_daemons(
        &self,
        engine: &Engine,
        id: &str,
        incoming: &Session,
        stage_message: &str,
        note_event: &str,
    ) -> usize {
        let entries: Vec<Arc<NodeDaemonEntry>> = {
            self.node_daemons.lock().unwrap().values().cloned().collect()
        };
        let lane = incoming.lane();
        let mut terminated = 0usize;
        for entry in entries {
            let taken = {
                let mut guard = entry.state.lock().unwrap();
                match guard.as_ref() {
                    Some(NodeDaemonState::Active { control, .. })
                        if control.birth != incoming.executor.birth
                            && control.registered_lane_stream_count() == 0 =>
                    {
                        std::mem::replace(&mut *guard, Some(NodeDaemonState::MultiLaneKnown))
                    }
                    _ => None,
                }
            };
            if let Some(NodeDaemonState::Active { control, .. }) = taken {
                if !id.is_empty() {
                    say(engine, id, stage_message);
                }
                let birth = control.birth.clone();
                let pid = birth.pid;
                tracing::info!(
                    pid,
                    incoming = %incoming.env,
                    gpus = ?lane,
                    "terminating idle node-wide cozy-runtime daemon to reclaim full VRAM for tight incoming job"
                );
                if let Err(err) = control.terminate_gracefully(NODE_DAEMON_GRACEFUL_SHUTDOWN_WAIT) {
                    tracing::warn!(
                        pid,
                        error = %err,
                        "graceful termination of idle node-wide cozy-runtime daemon failed"
                    );
                }
                self.purge_dead_node_daemon(&birth);
                self.idle_changed();
                self.notes.note(serde_json::json!({
                    "event": note_event,
                    "pid": pid,
                    "incoming": incoming.env,
                    "gpus": lane,
                }));
                terminated += 1;
            }
        }
        terminated
    }

    /// Terminate every active supervised node-wide `cozy-runtime` daemon cleanly, returning the
    /// terminated daemon `Birth`s so callers like `retire_native_executors` can await their exit.
    fn terminate_all_node_daemons(&self) -> io::Result<Vec<Birth>> {
        let entries: Vec<Arc<NodeDaemonEntry>> = {
            let mut daemons = self.node_daemons.lock().unwrap();
            std::mem::take(&mut *daemons).into_values().collect()
        };
        let mut first_error = None;
        let mut terminated_births = Vec::new();
        for entry in entries {
            let state = {
                let mut guard = entry.state.lock().unwrap();
                let prev = guard.take();
                entry.ready.notify_all();
                prev
            };
            if let Some(NodeDaemonState::Active { control, .. }) = state {
                let birth = control.birth.clone();
                terminated_births.push(birth.clone());
                if let Err(err) = control.terminate() {
                    if first_error.is_none() {
                        first_error = Some(err);
                    }
                }
                self.purge_dead_node_daemon(&birth);
            }
        }
        let draining = std::mem::take(&mut *self.draining_daemons.lock().unwrap());
        for item in draining {
            let birth = item.control.birth.clone();
            terminated_births.push(birth.clone());
            if let Err(err) = item.control.terminate() {
                if first_error.is_none() {
                    first_error = Some(err);
                }
            }
            self.purge_dead_node_daemon(&birth);
        }
        match first_error {
            Some(err) => Err(err),
            None => Ok(terminated_births),
        }
    }

    /// Ensure the single node-wide `cozy-runtime` daemon owning all envelope GPUs `0..N-1` is
    /// running for `binary`, requiring `Hello::multi_lane > 0`.
    fn ensure_node_daemon(
        &self,
        engine: &Arc<Engine>,
        held: &HeldGeneration,
        binary: &str,
    ) -> io::Result<Option<Arc<NodeDaemonEntry>>> {
        let (binary_path, multi_call) = match held.record.native_executor.as_ref() {
            Some(crate::native_executor::NativeExecutor::Strassen(path)) => (path.clone(), false),
            Some(crate::native_executor::NativeExecutor::StrassenMultiCall(path)) => {
                (path.clone(), true)
            }
            Some(crate::native_executor::NativeExecutor::StrassenWasm {
                binary,
                multi_call,
                uses_custom_gpu_kernels: false,
                ..
            }) => (binary.clone(), *multi_call),
            Some(crate::native_executor::NativeExecutor::StrassenWasm {
                uses_custom_gpu_kernels: true,
                ..
            }) => return Ok(None),
            _ => (PathBuf::from(binary), false),
        };
        self.ensure_node_daemon_for_binary(
            Some(engine),
            Some(held),
            binary,
            &binary_path,
            multi_call,
            false,
        )
    }

    fn ensure_node_daemon_for_binary(
        &self,
        engine: Option<&Arc<Engine>>,
        held: Option<&HeldGeneration>,
        binary: &str,
        binary_path: &Path,
        multi_call: bool,
        is_probe: bool,
    ) -> io::Result<Option<Arc<NodeDaemonEntry>>> {
        struct CleanupDir(Option<PathBuf>);
        impl Drop for CleanupDir {
            fn drop(&mut self) {
                if let Some(path) = self.0.take() {
                    let _ = fs::remove_dir_all(&path);
                }
            }
        }

        struct StartingGuard<'a> {
            entry: &'a NodeDaemonEntry,
            restore: Option<Option<NodeDaemonState>>,
        }
        impl Drop for StartingGuard<'_> {
            fn drop(&mut self) {
                if let Some(prev) = self.restore.take() {
                    let mut guard = self.entry.state.lock().unwrap_or_else(|e| e.into_inner());
                    if matches!(guard.as_ref(), Some(NodeDaemonState::Starting)) {
                        *guard = prev;
                    }
                    self.entry.ready.notify_all();
                }
            }
        }

        if self.stopped.load(Ordering::Acquire) || self.devices.is_empty() {
            return Ok(None);
        }
        let entry = self.node_daemon_entry(binary);
        // RB-8: transition to `NodeDaemonState::Starting` and DROP `entry.state` before running
        // `DeviceExecutor::spawn_owned` + `Hello` so non-blocking readers (`is_live_node_daemon`,
        // `reap`, `idle_handles`) never stall on daemon startup.
        let mut starting_guard = loop {
            let mut guard = entry.state.lock().unwrap();
            while matches!(guard.as_ref(), Some(NodeDaemonState::Starting)) {
                if self.stopped.load(Ordering::Acquire) {
                    return Ok(None);
                }
                guard = entry.ready.wait(guard).unwrap();
            }
            if self.stopped.load(Ordering::Acquire) {
                return Ok(None);
            }
            match guard.as_mut() {
                Some(NodeDaemonState::ProbeFailed { at })
                    if is_probe && at.elapsed() < NODE_DAEMON_PROBE_COOLDOWN =>
                {
                    return Ok(None);
                }
                Some(NodeDaemonState::Active {
                    control,
                    wake_attached,
                    ..
                }) if control.is_alive() => {
                    let attach_wake = if !*wake_attached {
                        engine
                            .map(Arc::downgrade)
                            .or_else(|| self.engine.get().cloned())
                            .map(|weak| {
                                *wake_attached = true;
                                (Arc::clone(control), weak)
                            })
                    } else {
                        None
                    };
                    drop(guard);
                    if let Some((control, weak)) = attach_wake {
                        control.retain_until_exit(WakeOnExit(weak));
                    }
                    return Ok(Some(entry));
                }
                Some(NodeDaemonState::Active { .. }) => {
                    // Unexpected daemon crash: reap dead control handle off-lock, purge stale
                    // lanes/levels, and retry loop cleanly.
                    if let Some(NodeDaemonState::Active { control, .. }) =
                        std::mem::replace(&mut *guard, Some(NodeDaemonState::MultiLaneKnown))
                    {
                        let dead_birth = control.birth.clone();
                        drop(guard);
                        tracing::warn!(
                            pid = dead_birth.pid,
                            binary = %binary,
                            "node-wide cozy-runtime daemon exited unexpectedly; restarting cleanly"
                        );
                        let _ = control.terminate();
                        self.purge_dead_node_daemon(&dead_birth);
                        continue;
                    }
                }
                Some(NodeDaemonState::MultiLaneKnown)
                | Some(NodeDaemonState::ProbeFailed { .. })
                | None => {}
                Some(NodeDaemonState::Starting) => unreachable!(),
            }
            let prev = std::mem::replace(&mut *guard, Some(NodeDaemonState::Starting));
            drop(guard);
            break StartingGuard {
                entry: &entry,
                restore: Some(prev),
            };
        };

        let spawned = (|| -> io::Result<(DeviceExecutor, Seal, File, PathBuf)> {
            let (root, socket, dir) = match held {
                Some(held) => self.executor_endpoint(held)?,
                None => self.endpoint_in(None)?,
            };
            // Declare `cleanup_root` before `dir` so on any early error return, `dir` drops first
            // and `CleanupDir` deletes the `<uuid>/` endpoint directory without leaking.
            let mut cleanup_root = CleanupDir(Some(root.clone()));
            let dir = dir;
            let all_devices = self.all_devices()?;
            let seal_identity = held.map_or(binary, |h| h.record.identity.as_str());
            let mut seal = Seal::prepare(&self.root, &self.incarnation, seal_identity, &all_devices)?;
            seal.group = self.devices.len() > 1;
            seal.tensorfs_home = Some(self.store.root().to_path_buf());
            seal.ephemeral_tmp = self.ephemeral_tmp()?;
            let native = match held {
                Some(held) => match held.record.native_executor.as_ref() {
                    Some(crate::native_executor::NativeExecutor::StrassenWasm {
                        binary,
                        multi_call,
                        uses_custom_gpu_kernels: false,
                        ..
                    }) => {
                        if *multi_call {
                            crate::native_executor::NativeExecutor::StrassenMultiCall(
                                binary.clone(),
                            )
                        } else {
                            crate::native_executor::NativeExecutor::Strassen(binary.clone())
                        }
                    }
                    Some(crate::native_executor::NativeExecutor::StrassenWasm {
                        uses_custom_gpu_kernels: true,
                        ..
                    }) => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "Custom-GPU-kernel .wasm packages must run in an isolated process and cannot attach to the shared node daemon.",
                        ));
                    }
                    Some(other) => other.clone(),
                    None => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "This cached package installation uses the retired Python runtime and can no longer run. Retry the run to reinstall the native version.",
                        ));
                    }
                },
                None if multi_call => {
                    crate::native_executor::NativeExecutor::StrassenMultiCall(binary_path.to_path_buf())
                }
                None => crate::native_executor::NativeExecutor::Strassen(binary_path.to_path_buf()),
            };
            let (environment, sidecar_dir) = self.executor_environment_with_sidecars();
            let config = ExecutorConfig {
                native,
                root: root.clone(),
                socket,
                environment,
                seal: seal.clone(),
                generation_hold: held.map(HeldGeneration::retention),
                cgroup_namespace: Some(platform::contain::namespace(
                    self.root.parent().unwrap_or(&self.root),
                )),
                ephemeral_logs: self.config.zero_trace,
                sidecar_dir,
                llm_bin: self.config.llm_bin.clone(),
            };
            let control = DeviceExecutor::spawn_owned(config, &self.launcher, |_, _| Ok(()))?;
            cleanup_root.0 = None;
            Ok((control, seal, dir, root))
        })();

        let (mut control, seal, dir, root) = match spawned {
            Ok(parts) => parts,
            Err(err) => {
                if is_probe {
                    let mut guard = entry.state.lock().unwrap();
                    *guard = Some(NodeDaemonState::ProbeFailed { at: Instant::now() });
                    starting_guard.restore = None;
                    entry.ready.notify_all();
                }
                return Err(err);
            }
        };
        if control.hello.multi_lane == 0 {
            tracing::warn!(
                pid = control.birth.pid,
                binary = %binary,
                runtime = %control.hello.runtime_version,
                "cozy-runtime does not advertise multi_lane in Hello; refusing legacy single-lane binary"
            );
            let _ = control.terminate();
            drop(dir);
            let _ = fs::remove_dir_all(&root);
            if is_probe {
                let mut guard = entry.state.lock().unwrap();
                *guard = Some(NodeDaemonState::ProbeFailed { at: Instant::now() });
                starting_guard.restore = None;
                entry.ready.notify_all();
            }
            return Err(io::Error::other(format!(
                "cozy-runtime ({binary}) does not advertise multi_lane in Hello"
            )));
        }

        if self.stopped.load(Ordering::Acquire) {
            let _ = control.terminate();
            drop(dir);
            let _ = fs::remove_dir_all(&root);
            return Ok(None);
        }
        let wake_attached = if let Some(weak) = engine
            .map(Arc::downgrade)
            .or_else(|| self.engine.get().cloned())
        {
            control.retain_until_exit(WakeOnExit(weak));
            true
        } else {
            false
        };
        *entry.capabilities.lock().unwrap() = control.hello.parallel_capabilities.clone();
        *entry.dedicated_te_gpus.lock().unwrap() = control.hello.dedicated_te_gpus.clone();
        tracing::info!(
            pid = control.birth.pid,
            binary = %binary,
            devices = %seal.devices,
            runtime = %control.hello.runtime_version,
            parallel_families = control.hello.parallel_capabilities.len(),
            dedicated_te_gpus = ?control.hello.dedicated_te_gpus,
            "started node-wide multi-lane cozy-runtime daemon (Phase 3 #4346)"
        );
        let control = match NodeDaemonControl::new(control) {
            Ok(control) => control,
            Err(err) => {
                drop(dir);
                let _ = fs::remove_dir_all(&root);
                return Err(err);
            }
        };
        {
            let mut guard = entry.state.lock().unwrap();
            if self.stopped.load(Ordering::Acquire) {
                *guard = None;
                starting_guard.restore = None;
                entry.ready.notify_all();
                drop(guard);
                let _ = control.terminate();
                drop(dir);
                let _ = fs::remove_dir_all(&root);
                return Ok(None);
            }
            *guard = Some(NodeDaemonState::Active {
                control,
                seal,
                _dir: dir,
                wake_attached,
            });
            starting_guard.restore = None;
            entry.ready.notify_all();
        }
        self.idle_changed();
        drop(starting_guard);
        Ok(Some(entry))
    }

    /// Open a concurrent lane connection (`Command::OpenLane`) on the supervised node-wide
    /// `cozy-runtime` daemon for `plan` on `start..start+plan.degree`.
    ///
    /// Automatically recovers and restarts the daemon once if the existing daemon exited
    /// unexpectedly between calls. Returns `Ok(None)` when the binary is legacy single-lane
    /// (`Hello::multi_lane == 0`) or non-Strassen.
    fn open_node_daemon_lane(
        &self,
        engine: &Arc<Engine>,
        held: &HeldGeneration,
        plan: &Plan,
        start: usize,
        on_birth: impl Fn(&Birth, &Cancellation) -> io::Result<()>,
    ) -> io::Result<Option<DeviceExecutor>> {
        if plan.degree == 0 {
            return Ok(None);
        }
        let Some(binary) = node_daemon_strassen_binary(held.record.native_executor.as_ref()) else {
            return Ok(None);
        };
        let devices = self.lane_devices(start, plan.degree)?;
        let lane_id = format!("lane-{start}-deg-{}", plan.degree);

        for attempt in 0..2 {
            let Some(entry) = self.ensure_node_daemon(engine, held, &binary)? else {
                return Ok(None);
            };
            let (lane_root, lane_socket, lane_dir) = self.executor_endpoint(held)?;
            let target = {
                let guard = entry.state.lock().unwrap();
                match guard.as_ref() {
                    Some(NodeDaemonState::Active { control, seal, .. }) => {
                        Some((Arc::clone(control), seal.clone()))
                    }
                    Some(NodeDaemonState::Starting)
                    | Some(NodeDaemonState::MultiLaneKnown)
                    | Some(NodeDaemonState::ProbeFailed { .. })
                    | None => None,
                }
            };
            let opened = match &target {
                Some((control, seal)) => control.open_lane(
                    lane_root,
                    lane_socket,
                    &lane_id,
                    &devices,
                    seal,
                    Some(held.retention()),
                    &on_birth,
                ),
                None => Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "node daemon state cleared concurrently",
                )),
            };
            match opened {
                Ok(mut lane) => {
                    lane.retain_until_exit(lane_dir);
                    return Ok(Some(lane));
                }
                Err(err) if attempt == 0 => {
                    let err_text = err.to_string();
                    let daemon_poisoned = err_text.contains(CUDA_CONTEXT_POISONED_CODE)
                        || is_sticky_cuda_fault(&err_text);
                    let daemon_dead = match &target {
                        Some((control, _)) => {
                            !control.is_alive() || channel_lost(&err) || daemon_poisoned
                        }
                        None => true,
                    };
                    if !daemon_dead {
                        return Err(err);
                    }
                    if let Some((failed_control, _)) = target {
                        let taken = {
                            let mut guard = entry.state.lock().unwrap();
                            match guard.as_ref() {
                                Some(NodeDaemonState::Active { control, .. })
                                    if control.birth == failed_control.birth =>
                                {
                                    guard.take()
                                }
                                _ => None,
                            }
                        };
                        if let Some(NodeDaemonState::Active { control, .. }) = taken {
                            let dead_birth = control.birth.clone();
                            tracing::warn!(
                                pid = dead_birth.pid,
                                poisoned = daemon_poisoned,
                                error = %err,
                                "node daemon lost or CUDA-poisoned during open_lane; restarting daemon and retrying lane"
                            );
                            let _ = control.terminate();
                            self.purge_dead_node_daemon(&dead_birth);
                        }
                    }
                    continue;
                }
                Err(err) => return Err(err),
            }
        }
        Ok(None)
    }

    #[cfg(all(test, unix))]
    pub(crate) fn node_daemon_pid_for(&self, binary: &Path) -> Option<u32> {
        let canonical = fs::canonicalize(binary)
            .unwrap_or_else(|_| binary.to_path_buf())
            .to_string_lossy()
            .into_owned();
        let entry = self.node_daemons.lock().unwrap().get(&canonical).cloned()?;
        let state = entry.state.lock().unwrap();
        match state.as_ref() {
            Some(NodeDaemonState::Active { control, .. }) => Some(control.birth.pid),
            _ => None,
        }
    }

    #[cfg(all(test, unix))]
    pub(crate) fn node_daemon_registered_lanes_for(&self, binary: &Path) -> Option<usize> {
        let canonical = fs::canonicalize(binary)
            .unwrap_or_else(|_| binary.to_path_buf())
            .to_string_lossy()
            .into_owned();
        let entry = self.node_daemons.lock().unwrap().get(&canonical).cloned()?;
        let state = entry.state.lock().unwrap();
        match state.as_ref() {
            Some(NodeDaemonState::Active { control, .. }) => {
                Some(control.registered_lane_stream_count())
            }
            _ => None,
        }
    }

    #[cfg(all(test, unix))]
    pub(crate) fn kill_node_daemon_for_test(&self, binary: &Path) -> io::Result<()> {
        let canonical = fs::canonicalize(binary)
            .unwrap_or_else(|_| binary.to_path_buf())
            .to_string_lossy()
            .into_owned();
        let entry = self
            .node_daemons
            .lock()
            .unwrap()
            .get(&canonical)
            .cloned()
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "no node daemon for binary"))?;
        let state = entry.state.lock().unwrap();
        match state.as_ref() {
            Some(NodeDaemonState::Active { control, .. }) => control.kill(),
            _ => Err(io::Error::new(io::ErrorKind::NotFound, "node daemon not active")),
        }
    }

    /// Launch an executor for `plan`'s environment (multi-lane node daemon for native Strassen
    /// when `Hello::multi_lane > 0`, else spawn) and open its selected metadata sources and
    /// CPU-buffer grants.
    fn new_session(
        &self,
        engine: &Arc<Engine>,
        held: &HeldGeneration,
        plan: &Plan,
        start: usize,
        on_birth: impl Fn(&Birth, &Cancellation) -> io::Result<()>,
    ) -> io::Result<Session> {
        let launched = Instant::now();
        let daemon_lane = if plan.degree > 0 && held.record.is_native() {
            self.open_node_daemon_lane(engine, held, plan, start, &on_birth)?
        } else {
            None
        };
        let (mut executor, mode) = match daemon_lane {
            Some(lane) => (lane, "node_daemon"),
            None => {
                let (root, socket, directory) = self.executor_endpoint(held)?;
                let config = self.executor_config(held, root, socket, start, plan.degree)?;
                let mut executor = DeviceExecutor::spawn_owned(
                    config,
                    &self.launcher,
                    &on_birth,
                )?;
                executor.retain_until_exit(directory);
                (executor, "native")
            }
        };
        let launch = Launch {
            mode,
            ms: launched.elapsed().as_secs_f64() * 1e3,
            start_ms: 0.0,
            start: vec![],
        };
        executor.retain_until_exit(WakeOnExit(Arc::downgrade(engine)));
        // A single process's Runtime that takes `release` lets an idle construction go while it runs another (tfs-303).
        // Multi-lane node daemons handle gang lanes in-process without followers, so GC release lines
        // are valid for multi-GPU gang lanes too.
        let lane_key = session_key(&plan.executor, start);
        let line = (executor.hello.releases > 0
            && (plan.degree <= 1 || executor.hello.multi_lane > 0))
            .then(|| executor.line());
        if executor.is_lane_attached() {
            let mut models = self.models.lock().unwrap();
            let entry = models.entry(executor.birth.pid).or_default();
            if let Some(line) = line {
                entry.extra_lines.insert(lane_key.clone(), line);
            }
            drop(models);
            executor.retain_until_exit(ModelsEntry(
                Arc::downgrade(&self.models),
                executor.birth.pid,
                Some(lane_key.clone()),
            ));
        } else {
            self.models
                .lock()
                .unwrap()
                .insert(executor.birth.pid, ExecutorModels { line, ..Default::default() });
            executor.retain_until_exit(ModelsEntry(
                Arc::downgrade(&self.models),
                executor.birth.pid,
                None,
            ));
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
    ) -> io::Result<Option<Postprocess>> {
        let (start, degree) = (session.start, plan.degree);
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
            active_yieldable: None,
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
                    }))
                }
            };
            let loaded_reply = command_ok(session.executor.command(&load, &mut callbacks).map_err(before_entry)?)?;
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
            let lane_key = session_key(&session.env, session.start);
            if let Some(entry) = self.models.lock().unwrap().get_mut(&session.executor.birth.pid) {
                entry
                    .constructions
                    .insert(construction.clone(), construction_manifests.clone());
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
            if session.executor.is_lane_attached() {
                let cause = format!("GPU {lane} sticky CUDA fault during prepare_request: {detail}");
                if !self.retire_poisoned_node_daemon_with_context(
                    &session.executor.birth,
                    session.executor.lane_stream_token(),
                    Some(cause),
                ) {
                    let _ = session.executor.kill();
                }
            } else if let Err(error) = session.executor.kill() {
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
        self.sync_external_busy_gpus_to_node_daemons();
        let _yieldable_reg = if degree > 0 && session.executor.hello.step_yield > 0 {
            let entry = Arc::new(ActiveYieldable {
                run_key: run_key.clone(),
                lane: start..start + degree as usize,
                priority: record.invocation.priority,
                line: session.executor.line(),
                phase: Mutex::new(Tier2YieldPhase::Running),
            });
            self.active_yieldable
                .lock()
                .unwrap()
                .insert(run_key.clone(), Arc::clone(&entry));
            callbacks.active_yieldable = Some(Arc::clone(&entry));
            ActiveYieldableReg {
                pool: self,
                run_key,
                active: Some(entry),
            }
        } else {
            ActiveYieldableReg {
                pool: self,
                run_key,
                active: None,
            }
        };
        let reply = session
            .executor
            .command_observed(&invoke_cmd, &mut callbacks, &gpu_entries);
        callbacks.active_yieldable = None;
        drop(_yieldable_reg);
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
                    if session.executor.is_lane_attached() {
                        let cause = format!("GPU {lane} sticky CUDA fault: {}", reason.detail);
                        if !self.retire_poisoned_node_daemon_with_context(
                            &session.executor.birth,
                            session.executor.lane_stream_token(),
                            Some(cause),
                        ) {
                            if let Err(error) = session.executor.kill() {
                                tracing::warn!("run {id}: closing its CUDA-poisoned lane: {error}");
                            }
                        }
                    } else if let Err(error) = session.executor.kill() {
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
fn settle(pool: &Pool, engine: &Arc<Engine>, id: &str, error: &io::Error) -> io::Result<()> {
    let record = engine.get(id)?;
    if record.state.terminal() {
        return Ok(());
    }
    if let Some(pending) = record.pending_completion {
        // A still-living shared node daemon does not exit on a single-lane error: filter live
        // node-daemon births before checking `ended()` so a held lane outcome finishes verbatim
        // instead of hanging forever watching the shared daemon PID.
        let non_daemon: Vec<Birth> = pending
            .processes
            .into_iter()
            .filter(|b| !pool.is_live_node_daemon(b))
            .collect();
        let all_exited = non_daemon
            .iter()
            .try_fold(true, |acc, b| Ok::<bool, io::Error>(acc && b.ended()?))?;
        if all_exited {
            engine.finish(id, pending.outcome)?;
        } else {
            for birth in non_daemon {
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
            if !ended
                && !pool.is_live_node_daemon(&birth)
                && !platform::contain::all_stuck(std::slice::from_ref(&birth)) =>
        {
            engine.defer_completion(id, outcome, vec![birth])
        }
        _ => engine.finish(id, outcome).map(drop),
    }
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
    /// Optional Tier 2 yield state for this invoke (`xs-262`).
    active_yieldable: Option<Arc<ActiveYieldable>>,
}
impl Services for Callbacks<'_> {
    fn is_yielded(&self) -> bool {
        self.active_yieldable.as_ref().is_some_and(|y| {
            matches!(*y.phase.lock().unwrap(), Tier2YieldPhase::Yielded { .. })
        })
    }
    fn yielded(&mut self, frame: &Frame) {
        let Some(ref y) = self.active_yieldable else {
            return;
        };
        let woke = {
            let mut phase = y.phase.lock().unwrap();
            match frame.yield_status.as_str() {
                "yielded" => match &*phase {
                    Tier2YieldPhase::Pending { for_root, .. } => {
                        let for_root = for_root.clone();
                        *phase = Tier2YieldPhase::Yielded {
                            for_root,
                            freed_bytes: frame.freed_bytes.unwrap_or(0),
                            leased: false,
                        };
                        true
                    }
                    // Never overwrite an active Tier 2 lease (`leased: true`), a duplicate
                    // `"yielded"` frame, or a late frame after `Command::Resume`.
                    Tier2YieldPhase::Yielded { .. }
                    | Tier2YieldPhase::Running
                    | Tier2YieldPhase::Declined => false,
                },
                _ => match &*phase {
                    Tier2YieldPhase::Pending { .. } => {
                        *phase = Tier2YieldPhase::Declined;
                        true
                    }
                    Tier2YieldPhase::Yielded { .. }
                    | Tier2YieldPhase::Running
                    | Tier2YieldPhase::Declined => false,
                },
            }
        };
        if woke {
            self.pool.allocations.notify_freed();
        }
    }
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
mod gpu_affinity_tests {
    use super::*;

    fn fake_birth(pid: u32) -> Birth {
        Birth { pid, boot_id: "test-boot".into(), start_ticks: 100 }
    }

    fn resident(level: Level, width: usize, pid: u32) -> ResidentLevel {
        ResidentLevel {
            app: ("gen-1".into(), "app:main".into()),
            level,
            owner: fake_birth(pid),
            width,
            manifests: Vec::new(),
        }
    }

    fn make_pool(devices: &str) -> (tempfile::TempDir, Arc<Pool>) {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Arc::new(Store::open(dir.path().join("store")).expect("store"));
        let cfg: GpuConfig = serde_json::from_value(serde_json::json!({ "devices": devices }))
            .expect("gpu config");
        let pool = Pool::new(&dir.path().join("pool"), cfg, store).expect("pool");
        (dir, pool)
    }

    fn test_plan(construction: &str, executor: &str, degree: u32) -> Plan {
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

    #[test]
    fn parse_session_key_round_trips_start_indices() {
        assert_eq!(parse_session_key(&session_key("gpu-abc", 0)), ("gpu-abc", 0));
        assert_eq!(parse_session_key(&session_key("gpu-abc", 1)), ("gpu-abc", 1));
        assert_eq!(parse_session_key(&session_key("gpu-abc", 3)), ("gpu-abc", 3));
        assert_eq!(parse_session_key("org/model@v1"), ("org/model@v1", 0));
        assert_eq!(parse_session_key(&session_key("org/model@v1", 2)), ("org/model@v1", 2));
    }

    #[test]
    fn pool_gpu_affinity_and_place_prefer_vram_then_ram_then_cold() {
        let (_dir, pool) = make_pool("0,1");

        // GPU 0 holds Model A in VRAM, GPU 1 holds Model B in VRAM.
        {
            let mut levels = pool.levels.lock().unwrap();
            levels.insert(session_key("model-a", 0), resident(Level::Gpu, 1, 1001));
            levels.insert(session_key("model-b", 1), resident(Level::Gpu, 1, 1002));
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
        assert_eq!(lane, crate::gpu_allocation::Lane::Held { lane: 1..2, new: true });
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
            levels.insert(session_key("model-a", 0), resident(Level::Gpu, 1, 1001));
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
            levels.insert(session_key("model-b", 0), resident(Level::Host, 1, 2001));
            levels.insert(session_key("model-a", 1), resident(Level::Gpu, 1, 2002));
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
            levels.insert(session_key("model-a-2x", 0), resident(Level::Gpu, 2, 3001));
            levels.insert(session_key("model-b-2x", 2), resident(Level::Gpu, 2, 3002));
        }

        let aff_b = pool.gpu_affinity("model-b-2x");
        assert_eq!(aff_b.vram_lanes, vec![2..4]);
        assert_eq!(aff_b.other_vram_lanes, vec![0..2]);

        let _hold_b = pool.allocations.register(RootKey::unscoped(20), 2);
        let mut claims = vec![None; 4];
        let (lane, _) = pool.allocations.lane_with_affinity(&RootKey::unscoped(20), &mut claims, &aff_b);
        assert_eq!(lane, crate::gpu_allocation::Lane::Held { lane: 2..4, new: true });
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
        let empty = crate::gpu_allocation::GpuAffinity::default();
        // When both GPUs are equally cold, an idle executor of the same env wins.
        assert_eq!(rank_placement_starts(0..2, 1, &empty, &[1], &BTreeMap::new()), vec![1, 0]);
        // When neither hosts the env, the GPU with more free VRAM room wins (cl-1119).
        let room = BTreeMap::from([(0, 10_000), (1, 80_000)]);
        assert_eq!(rank_placement_starts(0..2, 1, &empty, &[], &room), vec![1, 0]);
        // When all else is equal, lowest GPU index wins.
        assert_eq!(rank_placement_starts(0..3, 1, &empty, &[], &BTreeMap::new()), vec![0, 1, 2]);
        // Interactive LLM (`prefer_high_gpu = true`) picks the highest cold GPU index first.
        let llm_cold = crate::gpu_allocation::GpuAffinity {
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
            .insert(session_key("qwen4-ask", 1), resident(Level::Gpu, 1, 5001));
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
            levels.insert(session_key("flux2-gen", 0), resident(Level::Gpu, 1, 6001));
            levels.insert(session_key("sdxl-gen", 0), resident(Level::Host, 1, 6001));
        }
        pool.lane_leaders.lock().unwrap().insert(
            session_key("env-strassen-1", 0),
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
            session_key("sidecar-llm:sha256:te-qwen", 1),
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

    fn make_stub_session(env: &str, start: usize, degree: u32, loaded: BTreeMap<String, Level>) -> Session {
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
                session_key("model-a", 0),
                ResidentLevel {
                    app: ("gen-1".into(), "app:main".into()),
                    level: Level::Gpu,
                    owner: birth.clone(),
                    width: 1,
                    manifests: Vec::new(),
                },
            );
            levels.insert(
                session_key("model-b", 0),
                ResidentLevel {
                    app: ("gen-1".into(), "app:main".into()),
                    level: Level::Gpu,
                    owner: birth.clone(),
                    width: 1,
                    manifests: Vec::new(),
                },
            );
            levels.insert(session_key("model-a", 1), resident(Level::Gpu, 1, pid + 999));
        }

        // Simulate an active call on model-b while model-a is idle.
        let _live_b = pool.live(pid, "model-b");
        assert!(
            !pool.release_constructions(pid, &["model-b".to_owned()]),
            "must refuse releasing a live construction"
        );
        assert!(pool.levels.lock().unwrap().contains_key(&session_key("model-b", 0)));

        // Releasing idle model-a mid-call prunes levels & leaders for this pid immediately,
        // without touching GPU 1's unrelated owner of model-a.
        assert!(pool.release_constructions(pid, &["model-a".to_owned()]));
        assert!(!pool.levels.lock().unwrap().contains_key(&session_key("model-a", 0)));
        assert!(pool.levels.lock().unwrap().contains_key(&session_key("model-a", 1)));
        assert!(pool.levels.lock().unwrap().contains_key(&session_key("model-b", 0)));
        assert!(!pool.leaders.lock().unwrap()[&pid].constructions.contains("model-a"));
        assert_eq!(pool.gpu_affinity("model-a").vram_lanes, vec![1..2]);

        // When the busy session returns via keep_idle (with stale model-a still in its local
        // `session.loaded`), keep_idle calls `released()` and must NOT resurrect model-a.
        let disposition = pool.keep_idle(&engine, session).expect("keep_idle");
        assert!(matches!(disposition, Disposition::Cached));
        assert!(
            !pool.levels.lock().unwrap().contains_key(&session_key("model-a", 0)),
            "keep_idle must not resurrect released construction into levels"
        );
        assert!(pool.levels.lock().unwrap().contains_key(&session_key("model-b", 0)));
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
            },
        );
        {
            let mut levels = pool.levels.lock().unwrap();
            levels.insert(
                session_key("model-drop", 0),
                ResidentLevel {
                    app: ("gen-1".into(), "app:main".into()),
                    level: Level::Gpu,
                    owner: birth.clone(),
                    width: 1,
                    manifests: Vec::new(),
                },
            );
            levels.insert(
                session_key("model-keep", 0),
                ResidentLevel {
                    app: ("gen-1".into(), "app:main".into()),
                    level: Level::Host,
                    owner: birth.clone(),
                    width: 1,
                    manifests: Vec::new(),
                },
            );
            levels.insert(session_key("other-gpu", 1), resident(Level::Gpu, 1, pid + 500));
        }

        pool.released(&mut session);
        assert!(!session.loaded.contains_key("model-drop"));
        assert!(session.loaded.contains_key("model-keep"));
        assert!(!pool.levels.lock().unwrap().contains_key(&session_key("model-drop", 0)));
        assert!(pool.levels.lock().unwrap().contains_key(&session_key("model-keep", 0)));
        assert!(pool.levels.lock().unwrap().contains_key(&session_key("other-gpu", 1)));
        assert_eq!(pool.gpu_affinity("model-keep").ram_lanes, vec![0..1]);
        assert!(pool.gpu_affinity("model-drop").vram_lanes.is_empty());

        // 2. Pool::retire() removes levels owned by a proven-exited birth while keeping live ones.
        session.executor.terminate().expect("terminate stub executor");
        assert!(birth.ended().unwrap_or(false));
        pool.retire("env-rel", 0, &[birth]);
        assert!(!pool.levels.lock().unwrap().contains_key(&session_key("model-keep", 0)));
        assert!(pool.levels.lock().unwrap().contains_key(&session_key("other-gpu", 1)));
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
        assert!(!pool.levels.lock().unwrap().contains_key(&session_key("model-c", 0)));
        assert_eq!(pool.gpu_affinity("model-b").vram_lanes, vec![0..1]);
        assert_eq!(pool.gpu_affinity("model-a").ram_lanes, vec![0..1]);
        assert!(pool.gpu_affinity("model-a").vram_lanes.is_empty());
        assert!(pool.gpu_affinity("model-c").vram_lanes.is_empty());
        assert!(pool.gpu_affinity("model-c").ram_lanes.is_empty());

        // Returning via `keep_idle` MUST NOT resurrect evicted `model-c` or demoted `model-a`!
        let disp = pool.keep_idle(&engine, session).expect("keep_idle");
        assert!(matches!(disp, Disposition::Cached));
        assert!(!pool.levels.lock().unwrap().contains_key(&session_key("model-c", 0)));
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
            !pool.levels.lock().unwrap().contains_key(&session_key("vlm-qwen4", 1)),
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
            levels.insert(session_key("model-h3", 0), resident(Level::Gpu, 1, 1001));
            levels.insert(session_key("model-qwen", 1), resident(Level::Gpu, 1, 1002));
            levels.insert(session_key("model-flux-ram", 0), resident(Level::Host, 1, 1001));
            levels.insert(
                session_key("sidecar-llm:sha256:te", 1),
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
            assert!(sessions.contains_key(&session_key("env-qwen36-ask", 1)));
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
                .contains_key(&session_key("env-qwen36-ask", 1)),
            "disjoint GPU 1 idle session must still stay cached"
        );

        drop(incoming_llm);
        pool.stop().expect("stop pool");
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
            assert!(sessions.contains_key(&session_key("env-strassen-unified", 0)));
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

    #[test]
    fn should_terminate_idle_node_daemon_for_vram_checks_tight_vs_spacious_gpus() {
        const GIB: u64 = 1 << 30;
        const RTX_4090_BYTES: u64 = 25_757_220_864; // ~23.99 GiB
        const RTX_5090_BYTES: u64 = 34_190_917_632; // ~31.84 GiB
        const QWEN4_35B_BYTES: u64 = 22_800_000_000; // 22.8 GB decimal (~21.23 GiB)

        // 24 GB RTX 4090 + 22.8 GB Qwen4-35B -> tight (< 4 GiB margin), must terminate idle daemon.
        assert!(should_terminate_idle_node_daemon_for_vram(
            Some(RTX_4090_BYTES),
            QWEN4_35B_BYTES
        ));
        // 32 GB RTX 5090 + 22.8 GB Qwen4-35B -> spacious (~10.6 GiB margin), keep daemon alive.
        assert!(!should_terminate_idle_node_daemon_for_vram(
            Some(RTX_5090_BYTES),
            QWEN4_35B_BYTES
        ));
        // 80 GB H100 + 22.8 GB Qwen4-35B -> spacious, keep daemon alive.
        assert!(!should_terminate_idle_node_daemon_for_vram(
            Some(80 * GIB),
            QWEN4_35B_BYTES
        ));
        // 24 GB RTX 4090 + small 6 GB LLM -> spacious (~18 GiB margin), keep daemon alive.
        assert!(!should_terminate_idle_node_daemon_for_vram(
            Some(RTX_4090_BYTES),
            6 * GIB
        ));
        // 32 GB RTX 5090 + huge 29 GiB model -> tight, terminate idle daemon.
        assert!(should_terminate_idle_node_daemon_for_vram(
            Some(RTX_5090_BYTES),
            29 * GIB
        ));
        // Zero incoming bytes or unknown GPU capacity -> never terminate proactively.
        assert!(!should_terminate_idle_node_daemon_for_vram(
            Some(RTX_4090_BYTES),
            0
        ));
        assert!(!should_terminate_idle_node_daemon_for_vram(
            None,
            QWEN4_35B_BYTES
        ));
    }
}

#[cfg(all(test, unix))]
pub(crate) mod node_daemon_tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use std::time::Duration;

    pub(crate) fn write_mock_cozy_runtime(dir: &Path, name: &str, multi_lane: u32) -> PathBuf {
        let path = dir.join(name);
        let script = format!(
            r#"#!/usr/bin/python3
import json, os, socket, struct, sys, threading

SEALED_NAMES = [
    "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "OMP_NUM_THREADS",
    "TMPDIR", "CUDA_CACHE_PATH", "NCCL_NVLS_ENABLE",
]
MULTI_LANE = {multi_lane}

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
                    reply["multi_lane"] = MULTI_LANE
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
    fn node_daemon_opens_parallel_lanes_unlocks_multi_gpu_and_recovers_from_crash() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mock_bin = write_mock_cozy_runtime(dir.path(), "mock-cozy-runtime-v3", 1);
        let store = Arc::new(Store::open(dir.path().join("store")).expect("store"));
        let cfg: GpuConfig = serde_json::from_value(serde_json::json!({ "devices": "0,1" }))
            .expect("gpu config");
        let pool = Pool::new(&dir.path().join("pool"), cfg, store.clone()).expect("pool");
        let engine = Engine::open(&dir.path().join("exec"), store).expect("engine");
        let held = make_held_strassen_gen(dir.path(), mock_bin.clone());
        let upscale_entry =
            api::interface::entrypoint(&held.record.interface, "upscale").unwrap();

        // On a cold 2-GPU pool, `supports_multi_gpu_for` lazily probes `Hello` once (~10ms, zero
        // GPU VRAM) and subsequent lanes attach to the exact same probed daemon PID without
        // double-spawning. Static JSON manifests no longer force `degree > 1`, so `degree_for`
        // stays single-GPU (`1`) until `Hello::parallel_capabilities` advertises wired multi-rank
        // execution.
        assert!(pool.node_daemon_pid_for(&mock_bin).is_none());
        assert!(pool.supports_multi_gpu_for(&held.record));
        assert_eq!(pool.degree_for(upscale_entry, Some(&held.record), 0), 1);
        let probed_pid = pool
            .node_daemon_pid_for(&mock_bin)
            .expect("cold capability probe must spawn node daemon once");

        // 1. Open Lane 0 (GPU 0) and Lane 1 (GPU 1) -> BOTH attach to THAT SAME daemon PID!
        let plan_1gpu = make_strassen_plan(&held, &mock_bin, 1);
        let mut lane0 = pool
            .new_session(&engine, &held, &plan_1gpu, 0, |_, _| Ok(()))
            .expect("open lane 0");
        let mut lane1 = pool
            .new_session(&engine, &held, &plan_1gpu, 1, |_, _| Ok(()))
            .expect("open lane 1");

        assert_eq!(lane0.launch.mode, "node_daemon");
        assert_eq!(lane1.launch.mode, "node_daemon");
        assert!(lane0.executor.is_lane_attached());
        assert!(lane1.executor.is_lane_attached());
        let daemon_pid = pool
            .node_daemon_pid_for(&mock_bin)
            .expect("node daemon pid active");
        assert_eq!(daemon_pid, probed_pid);
        assert_eq!(lane0.executor.birth.pid, daemon_pid);
        assert_eq!(lane1.executor.birth.pid, daemon_pid);

        // Capability negotiated (`Hello::multi_lane == 1`), while static JSON manifests stay
        // single-GPU (`degree == 1`, `widths == [1]`) until runtime advertises real capabilities.
        assert!(pool.supports_multi_gpu_for(&held.record));
        assert_eq!(pool.degree_for(upscale_entry, Some(&held.record), 0), 1);
        assert_eq!(pool.widths(upscale_entry, &held.record, 0), vec![1]);

        // Return Lane 0 and Lane 1 idle with cached models, then open Gang Lane 0..2 on SAME PID.
        lane0.started = true;
        lane0.loaded.insert("gpu-img-0".into(), Level::Gpu);
        lane1.started = true;
        lane1.loaded.insert("gpu-img-1".into(), Level::Gpu);
        assert!(matches!(
            pool.keep_idle(&engine, lane0).expect("keep lane 0 idle"),
            Disposition::Cached
        ));
        assert!(matches!(
            pool.keep_idle(&engine, lane1).expect("keep lane 1 idle"),
            Disposition::Cached
        ));

        let plan_2gpu = make_strassen_plan(&held, &mock_bin, 2);
        let mut gang = pool
            .new_session(&engine, &held, &plan_2gpu, 0, |_, _| Ok(()))
            .expect("open gang lane 0..2");
        assert_eq!(gang.launch.mode, "node_daemon");
        assert_eq!(gang.executor.birth.pid, daemon_pid);

        // `prepare_group_start` and `prepare_gpu_call` must NOT kill idle single-GPU lanes of the same NodeDaemon!
        pool.prepare_group_start(&engine, "gang-req-1", &gang)
            .expect("prepare_group_start keeps same-daemon lanes alive");
        assert_eq!(
            pool.prepare_gpu_call(&engine, "gang-req-1", &gang)
                .expect("prepare_gpu_call keeps same-daemon lanes alive"),
            0
        );
        assert_eq!(
            pool.sessions.lock().unwrap().len(),
            2,
            "idle GPU 0 & GPU 1 lanes must stay alive in pool across Ulysses gang start"
        );
        // Gang Start succeeds cleanly in-process because `multi_lane == 1`!
        let start_reply = gang
            .executor
            .command(
                &Command::Start(Start {
                    devices: "0,1".into(),
                    application: held.record.application.clone(),
                    ..Start::default()
                }),
                &mut device_executor::Baseline,
            )
            .expect("gang Start");
        assert!(start_reply.ok);
        drop(gang);

        // 2. Crash & Recovery: unexpectedly kill the node daemon process and verify supervisor
        //    purges all stale idle lanes/levels and restarts a fresh daemon cleanly!
        pool.kill_node_daemon_for_test(&mock_bin)
            .expect("kill node daemon");
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            let dead = pool
                .sessions
                .lock()
                .unwrap()
                .values()
                .next()
                .is_none_or(|s| !s.executor.is_alive());
            if dead {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }

        // Opening a lane after unexpected daemon crash must transparently recover with a NEW PID,
        // purging stale `levels` and idle sessions from `daemon_pid` with zero leaked leases!
        let recovered_lane0 = pool
            .new_session(&engine, &held, &plan_1gpu, 0, |_, _| Ok(()))
            .expect("recover lane 0 after daemon crash");
        let recovered_lane1 = pool
            .new_session(&engine, &held, &plan_1gpu, 1, |_, _| Ok(()))
            .expect("recover lane 1 after daemon crash");
        let new_pid = pool
            .node_daemon_pid_for(&mock_bin)
            .expect("new node daemon pid active");
        assert_ne!(new_pid, daemon_pid, "crashed daemon must be replaced by a fresh PID");
        assert_eq!(recovered_lane0.executor.birth.pid, new_pid);
        assert_eq!(recovered_lane1.executor.birth.pid, new_pid);
        assert!(
            pool.levels
                .lock()
                .unwrap()
                .values()
                .all(|lvl| lvl.owner.pid != daemon_pid),
            "stale levels owned by crashed daemon must be purged completely"
        );

        drop((recovered_lane0, recovered_lane1));
        pool.stop().expect("stop pool cleanly");
    }

    #[test]
    fn node_daemon_refuses_legacy_single_lane_cozy_runtime() {
        let dir = tempfile::tempdir().expect("tempdir");
        // Simulate a legacy `cozy-runtime` binary that does NOT advertise `multi_lane` in `Hello`.
        let legacy_bin = write_mock_cozy_runtime(dir.path(), "mock-cozy-runtime-legacy", 0);
        let store = Arc::new(Store::open(dir.path().join("store")).expect("store"));
        let cfg: GpuConfig = serde_json::from_value(serde_json::json!({ "devices": "0,1" }))
            .expect("gpu config");
        let pool = Pool::new(&dir.path().join("pool"), cfg, store.clone()).expect("pool");
        let engine = Engine::open(&dir.path().join("exec"), store).expect("engine");
        let held = make_held_strassen_gen(dir.path(), legacy_bin.clone());
        let plan_1gpu = make_strassen_plan(&held, &legacy_bin, 1);

        let err = pool
            .new_session(&engine, &held, &plan_1gpu, 0, |_, _| Ok(()))
            .err()
            .expect("multi_lane == 0 must be refused without legacy single-lane fallback");
        assert!(
            err.to_string().contains("multi_lane"),
            "expected multi_lane refusal error, got: {err}"
        );
        assert!(pool.node_daemon_pid_for(&legacy_bin).is_none());
        assert!(!pool.supports_multi_gpu_for(&held.record));
        pool.stop().expect("stop pool cleanly");
    }

    #[test]
    fn lane_cancel_replace_retire_and_gang_gc_work_cleanly_without_killing_or_leaking_daemon() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mock_bin = write_mock_cozy_runtime(dir.path(), "mock-cozy-runtime-v3-reg", 1);
        let store = Arc::new(Store::open(dir.path().join("store")).expect("store"));
        let cfg: GpuConfig = serde_json::from_value(serde_json::json!({ "devices": "0,1" }))
            .expect("gpu config");
        let pool = Pool::new(&dir.path().join("pool"), cfg, store.clone()).expect("pool");
        let engine = Engine::open(&dir.path().join("exec"), store).expect("engine");
        let held = make_held_strassen_gen(dir.path(), mock_bin.clone());
        let plan_1gpu = make_strassen_plan(&held, &mock_bin, 1);
        let plan_2gpu = make_strassen_plan(&held, &mock_bin, 2);

        // Open Lane 0 (GPU 0) and Lane 1 (GPU 1) on ONE shared node daemon.
        let lane0 = pool
            .new_session(&engine, &held, &plan_1gpu, 0, |_, _| Ok(()))
            .expect("open lane 0");
        let mut lane1 = pool
            .new_session(&engine, &held, &plan_1gpu, 1, |_, _| Ok(()))
            .expect("open lane 1");
        let daemon_pid = pool
            .node_daemon_pid_for(&mock_bin)
            .expect("node daemon pid active");
        assert_eq!(pool.node_daemon_registered_lanes_for(&mock_bin), Some(2));

        // Fix #11: Node daemon registers a single full-node tenant span (0..2), so Lane 1 does not
        // clobber Lane 0's tenant coverage.
        {
            let tenants = pool.tenants.lock().unwrap();
            let tenant = tenants.get(&daemon_pid).expect("daemon tenant registered");
            assert_eq!((tenant.start, tenant.width), (0, 2));
        }

        // Fix #9: Lane handles share the daemon's real `stderr.log` root so triage reads daemon stderr.
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut saw_marker = false;
        while Instant::now() < deadline {
            if lane1
                .executor
                .stderr_tail()
                .contains("mock-node-daemon-stderr-marker")
            {
                saw_marker = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            saw_marker,
            "lane_attached handle must read shared daemon stderr.log"
        );

        // Fix #1 & #2: Cancelling Lane 0 via `Cancellation::cancel` + `retire_canceled` must
        // return promptly (<2s), NEVER SIGKILL the shared daemon, leave Lane 1 healthy, and
        // unregister Lane 0's FD from `LaneStreamRegistry` (Fix #5).
        let cancel_lane0 = lane0.executor.cancellation();
        cancel_lane0
            .cancel("req-cancel-lane0")
            .expect("cancel lane 0");
        let started_retire = Instant::now();
        let disp = pool.retire_canceled(&engine, "req-cancel-lane0", lane0);
        assert!(
            started_retire.elapsed() < Duration::from_secs(2),
            "retire_canceled on lane_attached handle must not deadlock waiting for shared daemon exit"
        );
        assert!(matches!(disp, Disposition::ProvenEnded(ref b) if b.is_empty()));
        assert_eq!(pool.node_daemon_registered_lanes_for(&mock_bin), Some(1));
        assert!(
            lane1.executor.is_alive(),
            "cancelling Lane 0 must NEVER kill shared node daemon"
        );
        let lane1_start = lane1
            .executor
            .command(
                &Command::Start(Start {
                    devices: "1".into(),
                    application: held.record.application.clone(),
                    ..Start::default()
                }),
                &mut device_executor::Baseline,
            )
            .expect("Lane 1 must remain responsive after Lane 0 cancel");
        assert!(lane1_start.ok);

        // Fix #1: Replacing an idle Lane 0 in `keep_idle` returns promptly (<2s) without deadlocking.
        let mut lane0_a = pool
            .new_session(&engine, &held, &plan_1gpu, 0, |_, _| Ok(()))
            .expect("open lane 0a");
        lane0_a.started = true;
        lane0_a.loaded.insert("gpu-model-a".into(), Level::Gpu);
        assert!(matches!(
            pool.keep_idle(&engine, lane0_a).expect("cache lane 0a"),
            Disposition::Cached
        ));
        let mut lane0_b = pool
            .new_session(&engine, &held, &plan_1gpu, 0, |_, _| Ok(()))
            .expect("open lane 0b");
        lane0_b.started = true;
        lane0_b.loaded.insert("gpu-model-b".into(), Level::Gpu);
        let started_replace = Instant::now();
        assert!(matches!(
            pool.keep_idle(&engine, lane0_b).expect("replace lane 0a with 0b"),
            Disposition::Cached
        ));
        assert!(
            started_replace.elapsed() < Duration::from_secs(2),
            "replacing idle lane_attached session must not deadlock waiting for shared daemon exit"
        );
        assert_eq!(pool.node_daemon_registered_lanes_for(&mock_bin), Some(2));

        // Fix #7: Opening a 2-GPU gang lane registers its GC release line in `pool.models` even
        // though `plan.degree == 2`, because `Hello::multi_lane > 0`.
        let gang = pool
            .new_session(&engine, &held, &plan_2gpu, 0, |_, _| Ok(()))
            .expect("open 2-GPU gang lane");
        let gang_key = session_key(&plan_2gpu.executor, 0);
        {
            let models = pool.models.lock().unwrap();
            let entry = models.get(&daemon_pid).expect("daemon models entry");
            assert!(
                entry.extra_lines.contains_key(&gang_key),
                "multi-lane 2-GPU gang lane must register its GC release line"
            );
        }

        // Drop all open/cached lane sessions -> `LaneStreamRegistry` returns to 0 (Fix #5: 0 FD leaks).
        drop((gang, lane1));
        pool.end_session(&session_key(&plan_1gpu.executor, 0));
        assert_eq!(pool.sessions.lock().unwrap().len(), 0);
        assert_eq!(
            pool.node_daemon_registered_lanes_for(&mock_bin),
            Some(0),
            "closed lane handles must unregister from LaneStreamRegistry with zero FD leaks"
        );

        // Fix #4: `retire_native_executors()` MUST terminate an idle node daemon even when
        // `pool.sessions` is empty (`victims.is_empty()`), promptly (<2s) without a 5s spin!
        let started_hot_swap = Instant::now();
        pool.retire_native_executors()
            .expect("retire_native_executors must terminate idle node daemon");
        assert!(
            started_hot_swap.elapsed() < Duration::from_secs(2),
            "retire_native_executors must not spin waiting on already-terminated daemon"
        );
        assert!(
            pool.node_daemon_pid_for(&mock_bin).is_none(),
            "idle node daemon must be terminated during hot-swap retirement"
        );

        pool.stop().expect("stop pool cleanly");
    }

    #[test]
    fn defer_completion_finishes_cleanly_on_live_shared_node_daemon_without_masking_error() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mock_bin = write_mock_cozy_runtime(dir.path(), "mock-cozy-runtime-defer", 1);
        let store = Arc::new(Store::open(dir.path().join("store")).expect("store"));
        let cfg: GpuConfig = serde_json::from_value(serde_json::json!({ "devices": "0,1" }))
            .expect("gpu config");
        let pool = Pool::new(&dir.path().join("pool"), cfg, store.clone()).expect("pool");
        let engine = Engine::open(&dir.path().join("exec"), store).expect("engine");
        let held = make_held_strassen_gen(dir.path(), mock_bin.clone());
        let plan_1gpu = make_strassen_plan(&held, &mock_bin, 1);

        // Open a lane on a live shared node daemon (`session_exit_births(&lane0)` is empty!).
        let lane0 = pool
            .new_session(&engine, &held, &plan_1gpu, 0, |_, _| Ok(()))
            .expect("open lane 0");
        assert!(
            session_exit_births(&lane0).is_empty(),
            "live lane_attached session on shared node daemon must report empty exit births"
        );

        let inv = crate::journal::Invocation {
            package: "test/pkg".into(),
            generation: "gen-1".into(),
            module: "m".into(),
            entrypoint: "image".into(),
            input: serde_json::json!({}),
            local_private: None,
            attention_kernel: String::new(),
            attention_capture: String::new(),
            gpus: 0,
            lane: String::new(),
            inputs: Vec::new(),
            degree: 1,
            widths: vec![1],
            prepares: false,
            background: false,
            parent: String::new(),
            root: String::new(),
            family: String::new(),
            priority: api::machine::RequestPriority::default(),
        };
        let accepted = engine
            .accept_runs(
                "actor-1",
                vec![crate::journal::Accepting {
                    id: "run-media-failed",
                    digest: "sha256:0000000000000000000000000000000000000000000000000000000000000000",
                    invocation: inv,
                    objects: &[],
                    spec: &[],
                }],
                true,
            )
            .expect("accept run");
        let (record, _) = accepted.into_iter().next().unwrap().expect("accepted record");
        let id = record.id;
        engine
            .with_journal(|j| {
                assert!(j.claim(&id, 1)?);
                j.register_process(&id, lane0.executor.birth.clone())?;
                j.running(&id, None)?;
                Ok(())
            })
            .expect("transition run to Running");

        // 1. Happy lane-return lifecycle on a live shared node daemon:
        //    `defer_completion` holds the outcome under the exact executor birth so `returned_managed`
        //    succeeds (allowing `keep_idle` to preserve the warm lane!) and `finish_pending` publishes
        //    the verbatim `media_failed` error without `executor_invalidated` masking.
        defer_completion(
            &engine,
            &id,
            &lane0,
            Outcome::Failed(Failure::executor(
                "failed",
                "runtime",
                "media_failed",
                "corrupt reference image",
            )),
        )
        .expect("defer_completion must hold outcome with exact executor birth on live node daemon");

        let held_rec = engine.get(&id).expect("held record");
        assert_eq!(held_rec.state, crate::journal::State::Running);
        assert!(
            held_rec.pending_completion.is_some(),
            "defer_completion must keep run active with pending_completion until returned_managed"
        );

        engine
            .returned_managed(&id, &lane0.executor.birth)
            .expect("returned_managed must succeed so Pool::run_on preserves warm lane via keep_idle");
        let after_return = engine.get(&id).expect("after_return record");
        assert!(after_return.process.is_none());
        assert!(
            after_return
                .pending_completion
                .as_ref()
                .is_some_and(|p| p.processes.is_empty()),
            "returned_managed must clear pending_completion.processes"
        );

        engine
            .finish_pending(&id)
            .expect("finish_pending must publish verbatim held outcome");

        let finished = engine.get(&id).expect("finished record");
        assert_eq!(finished.state, crate::journal::State::Failed);
        assert!(finished.pending_completion.is_none());
        let failure_encoded = finished.failure.as_deref().expect("failure recorded");
        assert!(
            failure_encoded.contains("media_failed")
                && failure_encoded.contains("corrupt reference image"),
            "verbatim executor error must be preserved without executor_invalidated masking, got: {failure_encoded}"
        );
        assert!(
            !failure_encoded.contains("executor_invalidated"),
            "must not mask media_failed into executor_invalidated"
        );

        // 2. Post-defer error fallback (`settle()`): if cleanup errors before `returned_managed`,
        //    `settle` must filter the still-living shared node daemon birth and finish verbatim
        //    instead of hanging forever waiting for the shared daemon to exit.
        let inv2 = crate::journal::Invocation {
            package: "test/pkg".into(),
            generation: "gen-1".into(),
            module: "m".into(),
            entrypoint: "image".into(),
            input: serde_json::json!({}),
            local_private: None,
            attention_kernel: String::new(),
            attention_capture: String::new(),
            gpus: 0,
            lane: String::new(),
            inputs: Vec::new(),
            degree: 1,
            widths: vec![1],
            prepares: false,
            background: false,
            parent: String::new(),
            root: String::new(),
            family: String::new(),
            priority: api::machine::RequestPriority::default(),
        };
        let accepted2 = engine
            .accept_runs(
                "actor-1",
                vec![crate::journal::Accepting {
                    id: "run-media-failed-settle",
                    digest: "sha256:1111111111111111111111111111111111111111111111111111111111111111",
                    invocation: inv2,
                    objects: &[],
                    spec: &[],
                }],
                true,
            )
            .expect("accept run 2");
        let (record2, _) = accepted2.into_iter().next().unwrap().expect("accepted record 2");
        let id2 = record2.id;
        engine
            .with_journal(|j| {
                assert!(j.claim(&id2, 1)?);
                j.register_process(&id2, lane0.executor.birth.clone())?;
                j.running(&id2, None)?;
                Ok(())
            })
            .expect("transition run 2 to Running");
        defer_completion(
            &engine,
            &id2,
            &lane0,
            Outcome::Failed(Failure::executor(
                "failed",
                "runtime",
                "media_failed",
                "settle path error",
            )),
        )
        .expect("defer_completion run 2");
        settle(&pool, &engine, &id2, &io::Error::other("post-response cleanup failed"))
            .expect("settle must finish held outcome when only live node daemon birth remains");
        let settled = engine.get(&id2).expect("settled record");
        assert_eq!(settled.state, crate::journal::State::Failed);
        assert!(settled.pending_completion.is_none());
        let settled_failure = settled.failure.as_deref().expect("settled failure");
        assert!(
            settled_failure.contains("media_failed") && settled_failure.contains("settle path error"),
            "settle must preserve verbatim error, got: {settled_failure}"
        );

        drop(lane0);
        pool.stop().expect("stop pool cleanly");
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

    fn write_mock_fault_cozy_runtime(
        dir: &Path,
        name: &str,
        multi_lane: u32,
        mode: &str,
        counter_file: &Path,
    ) -> PathBuf {
        let path = dir.join(name);
        let counter_str = counter_file.to_string_lossy();
        let script = format!(
            r#"#!/usr/bin/python3
import json, os, socket, struct, sys, threading

SEALED_NAMES = [
    "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "OMP_NUM_THREADS",
    "TMPDIR", "CUDA_CACHE_PATH", "NCCL_NVLS_ENABLE",
]
MULTI_LANE = {multi_lane}
MODE = {mode:?}
COUNTER_FILE = {counter_str:?}
LOCK = threading.Lock()

def next_invoke_count():
    with LOCK:
        try:
            n = int(open(COUNTER_FILE).read().strip())
        except Exception:
            n = 0
        n += 1
        with open(COUNTER_FILE, "w") as f:
            f.write(str(n))
        return n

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
            req_id = cmd.get("request_id", "")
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
                    reply["multi_lane"] = MULTI_LANE
                write_frame(sock, reply)
            elif name == "open_lane":
                if MULTI_LANE == 0:
                    write_frame(sock, {{
                        "reply": "open_lane", "ok": False,
                        "code": "unsupported", "detail": "legacy single-lane binary",
                    }})
                    continue
                if MODE == "open_lane_poison_once":
                    n = next_invoke_count()
                    if n == 1:
                        # Simulate a still-alive daemon refusing open_lane with cuda_context_poisoned.
                        write_frame(sock, {{
                            "reply": "open_lane", "ok": False,
                            "code": "cuda_context_poisoned",
                            "detail": "CUDA context poisoned by prior sticky fault",
                            "quiescent": False,
                            "poisoned": "CUDA_ERROR_ILLEGAL_ADDRESS (CUresult 700)",
                        }})
                        continue
                target = cmd.get("socket", "")
                lane_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                lane_sock.connect(target)
                t = threading.Thread(target=serve_conn, args=(lane_sock,), daemon=True)
                t.start()
                write_frame(sock, {{"reply": "open_lane", "ok": True, "quiescent": True}})
            elif name == "start":
                write_frame(sock, {{"reply": "start", "ok": True, "quiescent": True}})
            elif name in ("load", "map"):
                write_frame(sock, {{"reply": name, "ok": True, "quiescent": True, "resident_models": []}})
            elif name == "prepare_request":
                if MODE == "prepare_poison_on_second":
                    n = next_invoke_count()
                    if n == 2:
                        write_frame(sock, {{
                            "reply": "prepare_request", "ok": False, "request_id": req_id,
                            "code": "cuda_context_poisoned",
                            "detail": "CUDA context poisoned by sibling lane",
                            "terminal": "failed",
                            "origin": "runtime",
                            "quiescent": False,
                            "poisoned": "CUDA_ERROR_ILLEGAL_ADDRESS (CUresult 700)",
                        }})
                        continue
                write_frame(sock, {{
                    "reply": "prepare_request", "ok": True, "request_id": req_id,
                    "quiescent": True, "features": {{}},
                }})
            elif name == "invoke":
                n = next_invoke_count() if MODE in (
                    "sticky_cuda_poisoned_code",
                    "sticky_cuda_raw_msg",
                    "oom_non_sticky",
                ) else 0
                if n == 1 and MODE == "sticky_cuda_poisoned_code":
                    # Even if a worker left quiescent=true / poisoned="", engine must still recycle!
                    write_frame(sock, {{
                        "reply": "invoke", "ok": True, "request_id": req_id,
                        "quiescent": True,
                        "resident_models": [],
                        "outcome": {{
                            "terminal": "failed",
                            "origin": "runtime",
                            "code": "cuda_context_poisoned",
                            "message": "minimax-h3 execution failed: cuStreamSynchronize failed: CUDA_ERROR_ILLEGAL_ADDRESS (CUresult 700)",
                        }},
                    }})
                elif n == 1 and MODE == "sticky_cuda_raw_msg":
                    write_frame(sock, {{
                        "reply": "invoke", "ok": True, "request_id": req_id,
                        "quiescent": True,
                        "resident_models": [],
                        "outcome": {{
                            "terminal": "failed",
                            "origin": "runtime",
                            "code": "execution_failed",
                            "message": "minimax-h3 execution failed: cuLaunchKernel failed: CUDA_ERROR_ILLEGAL_ADDRESS (CUresult 700)",
                        }},
                    }})
                elif n == 1 and MODE == "oom_non_sticky":
                    write_frame(sock, {{
                        "reply": "invoke", "ok": True, "request_id": req_id,
                        "quiescent": True,
                        "resident_models": [],
                        "outcome": {{
                            "terminal": "failed",
                            "origin": "runtime",
                            "code": "device_out_of_memory",
                            "message": "cuMemAlloc_v2 failed: CUDA_ERROR_OUT_OF_MEMORY (CUresult 2)",
                        }},
                    }})
                else:
                    write_frame(sock, {{
                        "reply": "invoke", "ok": True, "request_id": req_id,
                        "quiescent": True,
                        "resident_models": [],
                        "outcome": {{"terminal": "succeeded", "origin": "", "code": "", "message": ""}},
                    }})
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
        fs::write(&path, script).expect("write mock fault cozy-runtime");
        let mut perms = fs::metadata(&path).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&path, perms).expect("chmod +x");
        path
    }

    fn accept_claimed_test_run(
        engine: &Arc<Engine>,
        held: &HeldGeneration,
        run_id: &str,
        digest_hex: &str,
    ) -> String {
        let inv = crate::journal::Invocation {
            package: held.record.package.clone(),
            generation: held.record.identity.clone(),
            module: held.record.application.clone(),
            entrypoint: "upscale".into(),
            input: serde_json::json!({}),
            local_private: None,
            attention_kernel: String::new(),
            attention_capture: String::new(),
            gpus: 1,
            lane: "0".into(),
            inputs: Vec::new(),
            degree: 1,
            widths: vec![1],
            prepares: false,
            background: false,
            parent: String::new(),
            root: String::new(),
            family: String::new(),
            priority: api::machine::RequestPriority::default(),
        };
        let accepted = engine
            .accept_runs(
                "actor-1",
                vec![crate::journal::Accepting {
                    id: run_id,
                    digest: &format!("sha256:{digest_hex}"),
                    invocation: inv,
                    objects: &[],
                    spec: &[],
                }],
                true,
            )
            .expect("accept run");
        let (record, _) = accepted
            .into_iter()
            .next()
            .expect("one accepted entry")
            .expect("run accepted cleanly");
        let id = record.id;
        engine
            .with_journal(|j| {
                assert!(j.claim(&id, 1)?);
                Ok(())
            })
            .expect("claim run");
        id
    }

    #[test]
    fn gpu_service_retires_poisoned_node_daemon_and_standalone_executor_but_keeps_oom_idle() {
        // 1. Multi-lane NodeDaemon returning `cuda_context_poisoned`: must retire & recycle daemon
        //    (NOT keep idle), preserve verbatim failure on run 1, and spawn a fresh PID on run 2!
        {
            let dir = tempfile::tempdir().expect("tempdir");
            let counter = dir.path().join("counter");
            let mock_bin = write_mock_fault_cozy_runtime(
                dir.path(),
                "mock-node-daemon-poison",
                1,
                "sticky_cuda_poisoned_code",
                &counter,
            );
            let store = Arc::new(Store::open(dir.path().join("store")).expect("store"));
            let cfg: GpuConfig = serde_json::from_value(serde_json::json!({ "devices": "0,1" }))
                .expect("gpu config");
            let pool = Pool::new(&dir.path().join("pool"), cfg, store.clone()).expect("pool");
            let engine = Engine::open(&dir.path().join("exec"), store).expect("engine");
            let held = make_held_strassen_gen(dir.path(), mock_bin.clone());
            let plan = make_strassen_plan(&held, &mock_bin, 1);

            // Seed a second idle lane on GPU 1 of the same daemon to prove sibling lanes are purged too.
            let lane1 = pool
                .new_session(&engine, &held, &plan, 1, |_, _| Ok(()))
                .expect("open sibling lane 1");
            let first_pid = pool
                .node_daemon_pid_for(&mock_bin)
                .expect("first node daemon pid");
            pool.keep_idle(&engine, lane1).expect("cache sibling lane 1");
            assert_eq!(pool.sessions.lock().unwrap().len(), 1);

            let id1 = accept_claimed_test_run(&engine, &held, "run-poison-1", &"a".repeat(64));
            let mut disp1 = Disposition::Cached;
            let err1 = pool
                .run_on(&engine, &id1, held.clone(), plan.clone(), 0, None, &mut disp1)
                .err()
                .expect("sticky CUDA fault must return Err rather than Ok(None)/keep_idle");
            settle(&pool, &engine, &id1, &err1).expect("settle run 1");

            let rec1 = engine.get(&id1).expect("run 1 record");
            assert_eq!(rec1.state, crate::journal::State::Failed);
            let fail1 = rec1.failure.as_deref().expect("run 1 failure");
            assert!(
                fail1.contains(CUDA_CONTEXT_POISONED_CODE)
                    && fail1.contains("CUDA_ERROR_ILLEGAL_ADDRESS (CUresult 700)"),
                "run 1 must record cuda_context_poisoned + verbatim detail, got: {fail1}"
            );
            assert!(
                pool.sessions.lock().unwrap().is_empty(),
                "poisoned daemon lanes (including idle siblings) must NOT remain cached"
            );
            assert!(
                pool.node_daemon_pid_for(&mock_bin).is_none(),
                "poisoned node daemon must be retired and removed from supervisor map"
            );

            // Run 2 immediately spawns a fresh healthy daemon with a NEW PID and succeeds!
            let id2 = accept_claimed_test_run(&engine, &held, "run-poison-2", &"b".repeat(64));
            let mut disp2 = Disposition::Cached;
            let post2 = pool
                .run_on(&engine, &id2, held.clone(), plan.clone(), 0, None, &mut disp2)
                .expect("run 2 on fresh daemon must succeed");
            assert!(post2.is_some(), "run 2 must return succeeded Postprocess");
            let second_pid = pool
                .node_daemon_pid_for(&mock_bin)
                .expect("fresh node daemon pid");
            assert_ne!(
                first_pid, second_pid,
                "run 2 must execute on a freshly spawned NodeDaemon PID"
            );
            assert_eq!(
                pool.sessions.lock().unwrap().len(),
                1,
                "healthy fresh lane should stay idle after succeeding"
            );

            pool.stop().expect("stop pool cleanly");
        }

        // 2. Standalone (non-daemon `NativeExecutor::Llm`) executor returning raw
        //    `CUDA_ERROR_ILLEGAL_ADDRESS`: must be retired/killed (NOT kept idle), and run 2
        //    spawns a fresh PID and succeeds!
        {
            let dir = tempfile::tempdir().expect("tempdir");
            let counter = dir.path().join("counter");
            let mock_bin = write_mock_fault_cozy_runtime(
                dir.path(),
                "mock-standalone-poison",
                0,
                "sticky_cuda_raw_msg",
                &counter,
            );
            let store = Arc::new(Store::open(dir.path().join("store")).expect("store"));
            let cfg: GpuConfig = serde_json::from_value(serde_json::json!({ "devices": "0" }))
                .expect("gpu config");
            let pool = Pool::new(&dir.path().join("pool"), cfg, store.clone()).expect("pool");
            let engine = Engine::open(&dir.path().join("exec"), store).expect("engine");
            let gens_dir = dir.path().join("gens");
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
                &crate::native_executor::NativeExecutor::Llm(mock_bin.clone()),
            )
            .expect("publish standalone native generation");
            let catalog = crate::catalog::Catalog::new(&gens_dir).unwrap();
            let held = catalog.resolve(gen_id).expect("resolve generation");
            let mut plan = make_strassen_plan(&held, &mock_bin, 1);
            plan.executor = "env-llm-standalone".into();
            plan.executor_binary = None;

            let id1 = accept_claimed_test_run(&engine, &held, "run-standalone-1", &"c".repeat(64));
            let mut disp1 = Disposition::Cached;
            let err1 = pool
                .run_on(&engine, &id1, held.clone(), plan.clone(), 0, None, &mut disp1)
                .err()
                .expect("standalone sticky CUDA fault must retire executor");
            settle(&pool, &engine, &id1, &err1).expect("settle standalone run 1");

            let rec1 = engine.get(&id1).expect("standalone run 1");
            assert_eq!(rec1.state, crate::journal::State::Failed);
            let fail1 = rec1.failure.as_deref().expect("standalone failure");
            assert!(
                fail1.contains(CUDA_CONTEXT_POISONED_CODE)
                    && fail1.contains("CUDA_ERROR_ILLEGAL_ADDRESS"),
                "standalone sticky fault must classify as cuda_context_poisoned: {fail1}"
            );
            assert!(
                pool.sessions.lock().unwrap().is_empty(),
                "poisoned standalone executor must NOT be kept idle"
            );
            let pid1 = rec1.executor.as_ref().expect("run 1 executor facts").pid;

            let id2 = accept_claimed_test_run(&engine, &held, "run-standalone-2", &"d".repeat(64));
            let mut disp2 = Disposition::Cached;
            let post2 = pool
                .run_on(&engine, &id2, held.clone(), plan.clone(), 0, None, &mut disp2)
                .expect("standalone run 2 must succeed on fresh process");
            assert!(post2.is_some());
            let rec2 = engine.get(&id2).expect("standalone run 2");
            let pid2 = rec2.executor.as_ref().expect("run 2 executor facts").pid;
            assert_ne!(pid1, pid2, "standalone run 2 must spawn a fresh process PID");

            pool.stop().expect("stop pool cleanly");
        }

        // 3. Non-sticky OOM (`CUDA_ERROR_OUT_OF_MEMORY`): executor stays healthy & idle (same PID)!
        {
            let dir = tempfile::tempdir().expect("tempdir");
            let counter = dir.path().join("counter");
            let mock_bin = write_mock_fault_cozy_runtime(
                dir.path(),
                "mock-oom-non-sticky",
                1,
                "oom_non_sticky",
                &counter,
            );
            let store = Arc::new(Store::open(dir.path().join("store")).expect("store"));
            let cfg: GpuConfig = serde_json::from_value(serde_json::json!({ "devices": "0" }))
                .expect("gpu config");
            let pool = Pool::new(&dir.path().join("pool"), cfg, store.clone()).expect("pool");
            let engine = Engine::open(&dir.path().join("exec"), store).expect("engine");
            let held = make_held_strassen_gen(dir.path(), mock_bin.clone());
            let plan = make_strassen_plan(&held, &mock_bin, 1);

            let id1 = accept_claimed_test_run(&engine, &held, "run-oom-1", &"e".repeat(64));
            let mut disp1 = Disposition::Cached;
            let post1 = pool
                .run_on(&engine, &id1, held.clone(), plan.clone(), 0, None, &mut disp1)
                .expect("non-sticky OOM must return Ok(None) and keep healthy executor idle");
            assert!(post1.is_none());
            assert!(matches!(disp1, Disposition::Cached));
            let pid1 = pool
                .node_daemon_pid_for(&mock_bin)
                .expect("healthy daemon must remain alive after OOM");
            assert_eq!(
                pool.sessions.lock().unwrap().len(),
                1,
                "healthy lane must remain cached after non-sticky OOM"
            );
            engine.finish_pending(&id1).expect("finish pending OOM");

            let id2 = accept_claimed_test_run(&engine, &held, "run-oom-2", &"f".repeat(64));
            let mut disp2 = Disposition::Cached;
            let post2 = pool
                .run_on(&engine, &id2, held.clone(), plan.clone(), 0, None, &mut disp2)
                .expect("run 2 after OOM must succeed on the same warm daemon");
            assert!(post2.is_some());
            let pid2 = pool
                .node_daemon_pid_for(&mock_bin)
                .expect("same daemon still alive");
            assert_eq!(pid1, pid2, "non-sticky OOM must reuse the same healthy daemon PID");

            pool.stop().expect("stop pool cleanly");
        }
    }

    #[test]
    fn open_node_daemon_lane_recycles_poisoned_daemon_and_prepare_on_retained_lane_auto_retries() {
        // 1. [P1-3] `open_node_daemon_lane`: when a still-alive daemon refuses `open_lane` with
        //    `cuda_context_poisoned` on attempt 0, Engine must terminate/purge it and succeed on
        //    attempt 1 with a brand-new daemon PID!
        {
            let dir = tempfile::tempdir().expect("tempdir");
            let counter = dir.path().join("counter");
            let mock_bin = write_mock_fault_cozy_runtime(
                dir.path(),
                "mock-open-lane-poison",
                1,
                "open_lane_poison_once",
                &counter,
            );
            let store = Arc::new(Store::open(dir.path().join("store")).expect("store"));
            let cfg: GpuConfig = serde_json::from_value(serde_json::json!({ "devices": "0,1" }))
                .expect("gpu config");
            let pool = Pool::new(&dir.path().join("pool"), cfg, store.clone()).expect("pool");
            let engine = Engine::open(&dir.path().join("exec"), store).expect("engine");
            let held = make_held_strassen_gen(dir.path(), mock_bin.clone());
            let plan = make_strassen_plan(&held, &mock_bin, 1);

            // Pre-spawn the daemon so we can capture its first PID before `open_lane` refuses.
            let binary = canonical_strassen_binary(held.record.native_executor.as_ref())
                .expect("canonical binary");
            pool.ensure_node_daemon(&engine, &held, &binary)
                .expect("spawn initial daemon");
            let first_pid = pool
                .node_daemon_pid_for(&mock_bin)
                .expect("initial daemon pid");

            let lane = pool
                .open_node_daemon_lane(&engine, &held, &plan, 0, |_, _| Ok(()))
                .expect("open_node_daemon_lane must recycle poisoned daemon and succeed on retry")
                .expect("node daemon lane opened");
            let second_pid = pool
                .node_daemon_pid_for(&mock_bin)
                .expect("recycled daemon pid");
            assert_ne!(
                first_pid, second_pid,
                "open_node_daemon_lane must replace the poisoned daemon with a fresh PID"
            );
            assert_eq!(lane.birth.pid, second_pid);
            drop(lane);
            pool.stop().expect("stop pool cleanly");
        }

        // 2. [P1-4] `PrepareRequest` on a retained lane returning `cuda_context_poisoned`:
        //    must retire the poisoned daemon and return `Undelivered` so `run_on` automatically
        //    retries innocent Run B on a freshly spawned healthy daemon!
        {
            let dir = tempfile::tempdir().expect("tempdir");
            let counter = dir.path().join("counter");
            let mock_bin = write_mock_fault_cozy_runtime(
                dir.path(),
                "mock-prepare-poison-retained",
                1,
                "prepare_poison_on_second",
                &counter,
            );
            let store = Arc::new(Store::open(dir.path().join("store")).expect("store"));
            let cfg: GpuConfig = serde_json::from_value(serde_json::json!({ "devices": "0" }))
                .expect("gpu config");
            let pool = Pool::new(&dir.path().join("pool"), cfg, store.clone()).expect("pool");
            let engine = Engine::open(&dir.path().join("exec"), store).expect("engine");
            let held = make_held_strassen_gen(dir.path(), mock_bin.clone());
            let plan = make_strassen_plan(&held, &mock_bin, 1);

            // Run 1 succeeds and leaves its lane cached/retained on `first_pid`.
            let id1 = accept_claimed_test_run(&engine, &held, "run-prep-1", &"1".repeat(64));
            let mut disp1 = Disposition::Cached;
            let post1 = pool
                .run_on(&engine, &id1, held.clone(), plan.clone(), 0, None, &mut disp1)
                .expect("run 1 must succeed");
            assert!(post1.is_some());
            let first_pid = pool
                .node_daemon_pid_for(&mock_bin)
                .expect("first daemon pid");
            assert_eq!(pool.sessions.lock().unwrap().len(), 1);

            // Run 2 picks up the retained lane, receives `cuda_context_poisoned` on
            // `prepare_request`, retires `first_pid`, and automatically retries via `Undelivered`
            // on a fresh daemon (`second_pid != first_pid`) — succeeding transparently!
            let id2 = accept_claimed_test_run(&engine, &held, "run-prep-2", &"2".repeat(64));
            let mut disp2 = Disposition::Cached;
            let post2 = pool
                .run_on(&engine, &id2, held.clone(), plan.clone(), 0, None, &mut disp2)
                .expect("run 2 must transparently redeliver on a fresh healthy daemon");
            assert!(post2.is_some());
            let second_pid = pool
                .node_daemon_pid_for(&mock_bin)
                .expect("second daemon pid");
            assert_ne!(
                first_pid, second_pid,
                "retained prepare_request poison must recycle daemon and succeed on a fresh PID"
            );

            pool.stop().expect("stop pool cleanly");
        }
    }

    #[test]
    fn cold_multi_gpu_pool_ignores_static_json_degrees_and_probes_multi_lane_daemon() {
        // 1. Fresh cold 2-GPU pool with a multi-lane `cozy-runtime` (`Hello::multi_lane == 1`):
        //    Static JSON `sequence_parallel: { degrees: [2, 4] }` claims are IGNORED (`degree == 1`,
        //    `widths == [1]`, zero unnecessary daemon probe). Explicit multi-lane capability checks
        //    (`supports_multi_gpu_for`) still probe once, cache the daemon PID, and survive retirement.
        {
            let dir = tempfile::tempdir().expect("tempdir");
            let mock_bin = write_mock_cozy_runtime(dir.path(), "mock-cozy-runtime-cold-ulysses", 1);
            let store = Arc::new(Store::open(dir.path().join("store")).expect("store"));
            let cfg: GpuConfig = serde_json::from_value(serde_json::json!({ "devices": "0,1" }))
                .expect("gpu config");
            let pool = Pool::new(&dir.path().join("pool"), cfg, store.clone()).expect("pool");
            let engine = Engine::open(&dir.path().join("exec"), store).expect("engine");
            let held = make_held_strassen_gen(dir.path(), mock_bin.clone());

            let single_gpu_entry = serde_json::json!({
                "name": "single_gpu",
                "models": [
                    { "path": "single_gpu.models.base", "class": "SingleGpuModel" }
                ]
            });
            let stale_json_ulysses_entry = serde_json::json!({
                "name": "ulysses_generate",
                "models": [
                    {
                        "path": "ulysses_generate.models.base",
                        "class": "UlyssesModel",
                        "sequence_parallel": { "degrees": [2, 4] }
                    }
                ]
            });

            // Truly cold pool: neither single-GPU nor stale static JSON `sequence_parallel` claims
            // spawn a daemon or lock GPUs 1..K-1.
            assert!(pool.node_daemon_pid_for(&mock_bin).is_none());
            assert_eq!(pool.degree_for(&single_gpu_entry, Some(&held.record), 0), 1);
            assert_eq!(pool.widths(&single_gpu_entry, &held.record, 0), vec![1]);
            assert_eq!(pool.degree_for(&stale_json_ulysses_entry, Some(&held.record), 0), 1);
            assert_eq!(pool.degree_for(&stale_json_ulysses_entry, Some(&held.record), 2), 1);
            assert_eq!(pool.widths(&stale_json_ulysses_entry, &held.record, 0), vec![1]);
            assert_eq!(pool.widths(&stale_json_ulysses_entry, &held.record, 2), vec![1]);
            assert!(
                pool.node_daemon_pid_for(&mock_bin).is_none(),
                "stale static JSON sequence_parallel claims must never trigger multi-GPU scheduling or spawn a daemon"
            );

            // Explicit capability probe unlocks `supports_multi_gpu_for` and caches the daemon PID.
            assert!(pool.supports_multi_gpu_for(&held.record));
            assert!(pool.supports_multi_gpu_for_native(held.record.native_executor.as_ref()));

            let probed_pid = pool
                .node_daemon_pid_for(&mock_bin)
                .expect("capability probe must spawn and cache active node daemon");

            // Gang session opens directly on the already-probed daemon PID (zero double-spawn).
            let plan_2gpu = make_strassen_plan(&held, &mock_bin, 2);
            let mut gang = pool
                .new_session(&engine, &held, &plan_2gpu, 0, |_, _| Ok(()))
                .expect("open 2-GPU gang lane");
            assert_eq!(gang.launch.mode, "node_daemon");
            assert_eq!(gang.executor.birth.pid, probed_pid);
            let start_reply = gang
                .executor
                .command(
                    &Command::Start(Start {
                        devices: "0,1".into(),
                        application: held.record.application.clone(),
                        ..Start::default()
                    }),
                    &mut device_executor::Baseline,
                )
                .expect("gang Start");
            assert!(start_reply.ok);

            // After a poisoned daemon is retired (clearing `node_daemons` state back to `None`),
            // the next capability probe cleanly spawns a fresh daemon.
            let old_birth = gang.executor.birth.clone();
            drop(gang);
            assert!(pool.retire_poisoned_node_daemon(&old_birth));
            assert!(pool.node_daemon_pid_for(&mock_bin).is_none());
            assert!(pool.supports_multi_gpu_for(&held.record));
            let new_pid = pool
                .node_daemon_pid_for(&mock_bin)
                .expect("post-retirement probe must spawn fresh daemon");
            assert_ne!(new_pid, probed_pid);

            pool.stop().expect("stop multi-lane pool cleanly");
        }

        // 2. Fresh cold 2-GPU pool with a legacy single-lane `cozy-runtime` (`Hello::multi_lane == 0`):
        //    MUST refuse multi-GPU capability, refuse session launch, and never leave a lingering daemon.
        {
            let dir = tempfile::tempdir().expect("tempdir");
            let legacy_bin = write_mock_cozy_runtime(dir.path(), "mock-cozy-runtime-cold-legacy", 0);
            let store = Arc::new(Store::open(dir.path().join("store")).expect("store"));
            let cfg: GpuConfig = serde_json::from_value(serde_json::json!({ "devices": "0,1" }))
                .expect("gpu config");
            let pool = Pool::new(&dir.path().join("pool"), cfg, store.clone()).expect("pool");
            let engine = Engine::open(&dir.path().join("exec"), store).expect("engine");
            let held = make_held_strassen_gen(dir.path(), legacy_bin.clone());
            let ulysses_entry = serde_json::json!({
                "name": "ulysses_generate",
                "models": [
                    { "path": "ulysses_generate.models.base", "class": "UlyssesModel" }
                ]
            });

            assert!(pool.node_daemon_pid_for(&legacy_bin).is_none());
            assert_eq!(pool.degree_for(&ulysses_entry, Some(&held.record), 0), 1);
            assert_eq!(pool.degree_for(&ulysses_entry, Some(&held.record), 2), 1);
            assert_eq!(pool.widths(&ulysses_entry, &held.record, 0), vec![1]);
            assert_eq!(pool.widths(&ulysses_entry, &held.record, 2), vec![1]);
            assert!(!pool.supports_multi_gpu_for(&held.record));
            assert!(pool.node_daemon_pid_for(&legacy_bin).is_none());

            let plan_1gpu = make_strassen_plan(&held, &legacy_bin, 1);
            assert!(
                pool.new_session(&engine, &held, &plan_1gpu, 0, |_, _| Ok(()))
                    .is_err()
            );
            pool.stop().expect("stop legacy pool cleanly");
        }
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
    fn cached_checks_never_spawn_probe_failure_cleans_dir_with_cooldown_and_idle_daemon_reaps() {
        // 1. Read-only/cached helpers (`widths_cached`, `degree_for_cached`,
        //    `supports_multi_gpu_cached`) AND pure-CPU (`accelerator: false`, no/empty `calls`)
        //    entrypoints MUST NEVER spawn a daemon on a cold 2-GPU pool.
        {
            let dir = tempfile::tempdir().expect("tempdir");
            let mock_bin = write_mock_cozy_runtime(dir.path(), "mock-cozy-runtime-readonly", 1);
            let store = Arc::new(Store::open(dir.path().join("store")).expect("store"));
            let cfg: GpuConfig = serde_json::from_value(serde_json::json!({ "devices": "0,1" }))
                .expect("gpu config");
            let pool = Pool::new(&dir.path().join("pool"), cfg, store).expect("pool");
            let held = make_held_strassen_gen(dir.path(), mock_bin.clone());
            let ulysses_entry = serde_json::json!({
                "name": "ulysses_generate",
                "models": [
                    { "path": "ulysses_generate.models.base", "class": "UlyssesModel" }
                ]
            });
            let cpu_no_calls = serde_json::json!({
                "name": "quantize",
                "accelerator": false,
                "models": []
            });
            let cpu_empty_calls = serde_json::json!({
                "name": "quantize_empty",
                "accelerator": false,
                "calls": [],
                "models": []
            });

            assert!(!pool.supports_multi_gpu_cached(&held.record));
            assert_eq!(pool.degree_for_cached(&ulysses_entry, Some(&held.record), 0), 1);
            assert_eq!(pool.degree_for_cached(&ulysses_entry, Some(&held.record), 2), 1);
            assert_eq!(pool.widths_cached(&ulysses_entry, &held.record, 0), vec![1]);
            assert_eq!(pool.widths_cached(&ulysses_entry, &held.record, 2), vec![1]);
            assert_eq!(pool.widths(&cpu_no_calls, &held.record, 0), vec![1]);
            assert_eq!(pool.widths(&cpu_empty_calls, &held.record, 2), vec![1]);
            assert!(
                pool.node_daemon_pid_for(&mock_bin).is_none(),
                "read-only cached checks and pure-CPU entrypoints must never spawn a daemon"
            );

            // 2. Once probed active, `idle_handles()` includes the daemon's pidfd, and if the
            //    idle daemon crashes before Run #1, `reap()` reaps it cleanly and preserves
            //    `supports_multi_gpu_cached == true` (`MultiLaneKnown`) for queued dispatches.
            assert!(pool.supports_multi_gpu_for(&held.record));
            let pid = pool
                .node_daemon_pid_for(&mock_bin)
                .expect("probed daemon active");
            assert_eq!(
                pool.idle_handles().len(),
                1,
                "active probed node daemon pidfd must be tracked by idle_handles()"
            );
            pool.kill_node_daemon_for_test(&mock_bin)
                .expect("kill idle probed daemon");
            let deadline = Instant::now() + Duration::from_secs(5);
            while Instant::now() < deadline {
                pool.reap();
                if pool.node_daemon_pid_for(&mock_bin).is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            assert!(
                pool.node_daemon_pid_for(&mock_bin).is_none(),
                "reap() must remove dead idle probed daemon (pid={pid})"
            );
            assert!(
                pool.idle_handles().is_empty(),
                "reaped daemon must no longer appear in idle_handles()"
            );
            assert!(
                pool.supports_multi_gpu_cached(&held.record),
                "cached capability stays MultiLaneKnown across crash/reap until hot-swap"
            );
            // Hot-swap (`retire_native_executors`) clears `MultiLaneKnown`.
            pool.retire_native_executors().expect("retire native");
            assert!(!pool.supports_multi_gpu_cached(&held.record));
            pool.stop().expect("stop pool");
        }

        // 3. Probe failure cleanup & cooldown: a broken binary leaves ZERO leaked `<uuid>/`
        //    directories under `pool.root`, suppresses repeated spawns during cooldown, and
        //    clears cooldown on `retire_native_executors()` (Strassen hot-swap).
        {
            use std::os::unix::fs::PermissionsExt;

            let dir = tempfile::tempdir().expect("tempdir");
            let counter_file = dir.path().join("probe-count");
            let broken_bin = dir.path().join("broken-cozy-runtime");
            fs::write(
                &broken_bin,
                format!("#!/bin/sh\necho x >> {}\nexit 1\n", counter_file.display()),
            )
            .expect("write broken binary");
            let mut perms = fs::metadata(&broken_bin).unwrap().permissions();
            perms.set_mode(0o755);
            fs::set_permissions(&broken_bin, perms).expect("chmod");

            let store = Arc::new(Store::open(dir.path().join("store")).expect("store"));
            let cfg: GpuConfig = serde_json::from_value(serde_json::json!({ "devices": "0,1" }))
                .expect("gpu config");
            let pool_root = dir.path().join("pool");
            let pool = Pool::new(&pool_root, cfg, store).expect("pool");
            let held = make_held_strassen_gen(dir.path(), broken_bin.clone());

            // Snapshot entries in `pool_root` before failed probes.
            let count_uuid_dirs = || -> usize {
                fs::read_dir(&pool_root)
                    .map(|rd| {
                        rd.filter_map(Result::ok)
                            .filter(|e| {
                                let name = e.file_name();
                                let s = name.to_string_lossy();
                                s.len() == 32 && s.bytes().all(|b| b.is_ascii_hexdigit())
                            })
                            .count()
                    })
                    .unwrap_or(0)
            };
            assert_eq!(count_uuid_dirs(), 0);

            // Call `supports_multi_gpu_for` 4 times back-to-back: broken binary must only be
            // spawned ONCE due to `ProbeFailed` cooldown, and must leak ZERO `<uuid>/` directories!
            for _ in 0..4 {
                assert!(!pool.supports_multi_gpu_for(&held.record));
            }
            let launches = fs::read_to_string(&counter_file)
                .unwrap_or_default()
                .lines()
                .count();
            assert_eq!(
                launches, 1,
                "ProbeFailed cooldown must prevent spawn storms on broken binaries"
            );
            assert_eq!(
                count_uuid_dirs(),
                0,
                "failed cold probe must remove its temporary <uuid>/ endpoint directory"
            );

            // Strassen hot-swap (`retire_native_executors`) clears the cooldown so a newly swapped
            // binary is probed freshly on the next capability check.
            pool.retire_native_executors().expect("retire native");
            assert!(!pool.supports_multi_gpu_for(&held.record));
            let launches_after = fs::read_to_string(&counter_file)
                .unwrap_or_default()
                .lines()
                .count();
            assert_eq!(
                launches_after, 2,
                "retire_native_executors must clear ProbeFailed cooldown for hot-swapped binary"
            );
            assert_eq!(count_uuid_dirs(), 0);

            pool.stop().expect("stop pool");
        }
    }

    #[test]
    fn multi_call_node_daemon_uses_subcommand_arg_and_distinct_cache_key() {
        let dir = tempfile::tempdir().expect("tempdir");
        let argv_file = dir.path().join("argv.json");
        let mock_cozy = dir.path().join("mock-cozy-multicall");
        let script = format!(
            r#"#!/usr/bin/python3
import json, os, socket, struct, sys

SEALED_NAMES = [
    "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "OMP_NUM_THREADS",
    "TMPDIR", "CUDA_CACHE_PATH", "NCCL_NVLS_ENABLE",
]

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

args = sys.argv[1:]
with open({argv_path:?}, "w", encoding="utf-8") as f:
    json.dump(args, f)

# Require hidden multi-call subcommand as argv[1], followed by --connect <endpoint>.
if len(args) < 3 or args[0] != "__cozy_runtime" or args[1] != "--connect":
    sys.exit(2)

s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.connect(args[2])
try:
    while True:
        cmd = read_frame(s)
        if cmd is None:
            break
        if cmd.get("cmd") == "hello":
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
                "multi_lane": 1,
            }})
finally:
    s.close()
"#,
            argv_path = argv_file.to_string_lossy()
        );
        fs::write(&mock_cozy, script).expect("write mock multi-call cozy");
        let mut perms = fs::metadata(&mock_cozy).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&mock_cozy, perms).expect("chmod +x");

        let standalone_exec = crate::native_executor::NativeExecutor::Strassen(mock_cozy.clone());
        let multi_exec =
            crate::native_executor::NativeExecutor::StrassenMultiCall(mock_cozy.clone());
        let standalone_key =
            canonical_strassen_binary(Some(&standalone_exec)).expect("standalone key");
        let multi_key = canonical_strassen_binary(Some(&multi_exec)).expect("multi-call key");
        assert_ne!(standalone_key, multi_key);
        assert_eq!(multi_key, format!("{standalone_key}:multi_call"));

        let store = Arc::new(Store::open(dir.path().join("store")).expect("store"));
        let cfg: GpuConfig = serde_json::from_value(serde_json::json!({ "devices": "0,1" }))
            .expect("gpu config");
        let pool = Pool::new(&dir.path().join("pool"), cfg, store).expect("pool");

        // Probing `StrassenMultiCall` must pass `argv[1] == "__cozy_runtime"` and cache under `:multi_call`.
        assert!(
            pool.supports_multi_gpu_for_native(Some(&multi_exec)),
            "multi-call node daemon probe must succeed when invoked with __cozy_runtime"
        );
        let recorded: Vec<String> =
            serde_json::from_str(&fs::read_to_string(&argv_file).expect("read recorded argv"))
                .expect("parse recorded argv");
        assert_eq!(
            recorded.first().map(String::as_str),
            Some(crate::native_executor::RUNTIME_SUBCOMMAND)
        );
        assert_eq!(recorded.get(1).map(String::as_str), Some("--connect"));

        {
            let map = pool.node_daemons.lock().unwrap();
            assert!(
                map.contains_key(&multi_key),
                "node_daemons must cache multi-call daemon under :multi_call key"
            );
            assert!(
                !map.contains_key(&standalone_key),
                "node_daemons must not collide with standalone binary key"
            );
        }

        pool.stop().expect("stop pool");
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
    "TMPDIR", "CUDA_CACHE_PATH", "NCCL_NVLS_ENABLE",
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
    fn prepare_gpu_call_terminates_idle_node_daemon_on_tight_vram_and_keeps_on_spacious_gpu() {
        const GIB: u64 = 1 << 30;
        const RTX_4090_BYTES: u64 = 25_757_220_864;
        const RTX_5090_BYTES: u64 = 34_190_917_632;
        const QWEN4_35B_BYTES: u64 = 22_800_000_000;

        let run_case = |gpu_bytes: u64, expect_daemon_terminated: bool| {
            let dir = tempfile::tempdir().expect("tempdir");
            let dit_bin = write_mock_cozy_runtime(dir.path(), "mock-cozy-runtime-vram", 1);
            let map_log = dir.path().join("map.log");
            let llama_bin =
                write_mock_cozy_llama(dir.path(), "mock-cozy-llama-vram", true, &map_log);
            let store = Arc::new(Store::open(dir.path().join("store")).expect("store"));
            let mut cfg: GpuConfig =
                serde_json::from_value(serde_json::json!({ "devices": "0" })).expect("gpu config");
            cfg.inventory = vec![crate::machine::receipt::Gpu {
                device_index: 0,
                device_name: "Mock GPU".into(),
                device_uuid: "GPU-mock-0".into(),
                driver_version: "570.0".into(),
                memory_bytes: gpu_bytes,
                pci_bus_id: "0000:01:00.0".into(),
                compute_cap: "8.9".into(),
                memory_class: "discrete".into(),
            }];
            let pool = Pool::new(&dir.path().join("pool"), cfg, store.clone()).expect("pool");
            let engine = Engine::open(&dir.path().join("exec"), store).expect("engine");

            let held_dit = make_held_strassen_gen(&dir.path().join("dit-gens"), dit_bin.clone());
            let dit_plan = make_strassen_plan(&held_dit, &dit_bin, 1);
            let mut dit_session = pool
                .new_session(&engine, &held_dit, &dit_plan, 0, |_, _| Ok(()))
                .expect("open cozy-runtime lane 0");
            dit_session.started = true;
            dit_session.loaded.insert("fibo-2".into(), Level::Gpu);
            let daemon_pid = pool
                .node_daemon_pid_for(&dit_bin)
                .expect("node daemon must be running after opening lane 0");
            let daemon_birth = dit_session.executor.birth.clone();
            assert_eq!(daemon_birth.pid, daemon_pid);
            assert!(matches!(
                pool.keep_idle(&engine, dit_session).expect("keep dit idle"),
                Disposition::Cached
            ));

            let gens_dir = dir.path().join("gens-llm");
            fs::create_dir_all(&gens_dir).unwrap();
            let qwen4_builtin = api::builtins::find("qwen4").expect("qwen4 builtin");
            let gen_id = "cccccccccccccccccccccccccccccccc";
            crate::published::publish_native_generation(
                &gens_dir,
                gen_id,
                "_/qwen4",
                "0.1.0",
                &qwen4_builtin.interface_value(),
                "sha256:qwen4-test",
                &crate::native_executor::NativeExecutor::Llm(llama_bin),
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
            let incoming_llm = pool
                .new_session(&engine, &held_llm, &llm_plan, 0, |_, _| Ok(()))
                .expect("spawn standalone cozy-llama");

            let retired = pool
                .prepare_gpu_call_for_bytes_with_host_avail(
                    &engine,
                    "",
                    &incoming_llm,
                    QWEN4_35B_BYTES,
                    64 * GIB,
                )
                .expect("prepare_gpu_call_for_bytes");

            if expect_daemon_terminated {
                assert_eq!(
                    retired, 2,
                    "tight VRAM must retire both the idle lane and its idle node daemon"
                );
                assert!(
                    pool.node_daemon_pid_for(&dit_bin).is_none(),
                    "tight 24 GB GPU must terminate idle cozy-runtime node daemon to free 100% VRAM"
                );
                assert!(
                    daemon_birth.ended().unwrap_or(false),
                    "terminated idle node daemon OS process must have exited"
                );
            } else {
                assert_eq!(
                    retired, 1,
                    "spacious GPU retires only the idle lane while keeping node daemon alive"
                );
                assert_eq!(
                    pool.node_daemon_pid_for(&dit_bin),
                    Some(daemon_pid),
                    "spacious 32 GB GPU must keep node daemon alive for fast lane reuse"
                );
                assert!(
                    !daemon_birth.ended().unwrap_or(true),
                    "node daemon OS process must remain alive on spacious 32 GB GPU"
                );
            }

            drop(incoming_llm);
            pool.stop().expect("stop pool");
        };

        // RTX 4090 (24 GB) with 22.8 GB Qwen4-35B -> terminates idle node daemon.
        run_case(RTX_4090_BYTES, true);
        // RTX 5090 (32 GB) with 22.8 GB Qwen4-35B -> keeps node daemon warm.
        run_case(RTX_5090_BYTES, false);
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
        let builtin_strassen =
            crate::native_executor::NativeExecutor::StrassenMultiCall(cozy_bin);

        // 1. Pure-Strassen `.wasm` shares the multi-lane `cozy-runtime` node daemon key with
        //    built-in Strassen (in-process over shared CUDA/Metal context, 0 extra VRAM).
        assert_eq!(
            node_daemon_strassen_binary(Some(&pure_wasm)),
            node_daemon_strassen_binary(Some(&builtin_strassen)),
            "pure-Strassen .wasm must attach to the shared cozy-runtime node daemon"
        );
        // 2. Custom-GPU-kernel `.wasm` NEVER attaches to the shared node daemon — Engine spawns
        //    an isolated `cozy __cozy_wasm_gpu_worker` child OS process.
        assert!(
            node_daemon_strassen_binary(Some(&custom_gpu_wasm)).is_none(),
            "custom-GPU-kernel .wasm must bypass shared node daemon and spawn an isolated child worker"
        );

        // 3. VRAM budget accounting: pure-Strassen `.wasm` adds 0 extra VRAM; isolated
        //    custom-GPU-kernel worker accounts for +400 MiB base CUDA/Metal context overhead.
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
        let affinity = crate::gpu_allocation::GpuAffinity::default();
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
    fn active_yieldable_isolates_same_run_id_across_scopes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Arc::new(Store::open(dir.path().join("store")).expect("store"));
        let mut cfg: GpuConfig =
            serde_json::from_value(serde_json::json!({ "devices": "0,1" })).expect("gpu config");
        cfg.inventory = (0..2)
            .map(|idx| crate::machine::receipt::Gpu {
                device_index: idx,
                device_name: "Mock GPU".into(),
                device_uuid: format!("GPU-yield-{idx}"),
                driver_version: "570.0".into(),
                memory_bytes: 24 << 30,
                pci_bus_id: format!("0000:0{}:00.0", idx + 1),
                compute_cap: "8.9".into(),
                memory_class: "discrete".into(),
            })
            .collect();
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
        vault.unlock_scope("project:yield-a", [0x51; 32], "actor-a").unwrap();
        vault.unlock_scope("project:yield-b", [0x52; 32], "actor-b").unwrap();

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

        let rec_a = accept_in("project:yield-a", "actor-a", "req-yield-a");
        let rec_b = accept_in("project:yield-b", "actor-b", "req-yield-b");
        assert_eq!(rec_a.id, rec_b.id, "both scopes share SQLite autoincrement id == 1");

        // Mark scope B's run "1" (on GPU 1, preferred first by lane.end) as in peak VAE decode;
        // scope A's run "1" (on GPU 0) stays in normal denoising.
        crate::sealed_vault::within_scope("project:yield-b".into(), || {
            engine
                .observe_progress(
                    &rec_b.id,
                    1,
                    serde_json::json!({"phase": "decode", "stage": "vae_decode"}).to_string(),
                )
                .unwrap();
        });

        let key_a = RunKey::new(Some("project:yield-a".into()), &rec_a.id);
        let key_b = RunKey::new(Some("project:yield-b".into()), &rec_b.id);
        let entry_a = Arc::new(ActiveYieldable {
            run_key: key_a.clone(),
            lane: 0..1,
            priority: api::machine::RequestPriority::Background,
            line: device_executor::Line::closed(),
            phase: Mutex::new(Tier2YieldPhase::Running),
        });
        let entry_b = Arc::new(ActiveYieldable {
            run_key: key_b.clone(),
            lane: 1..2,
            priority: api::machine::RequestPriority::Background,
            line: device_executor::Line::closed(),
            phase: Mutex::new(Tier2YieldPhase::Running),
        });

        {
            let mut map = pool.active_yieldable.lock().unwrap();
            map.insert(key_a.clone(), Arc::clone(&entry_a));
            map.insert(key_b.clone(), Arc::clone(&entry_b));
            assert_eq!(
                map.len(),
                2,
                "both scopes' id == 1 must coexist in Pool::active_yieldable"
            );
        }
        let reg_a = ActiveYieldableReg {
            pool: &pool,
            run_key: key_a.clone(),
            active: Some(Arc::clone(&entry_a)),
        };
        let reg_b = ActiveYieldableReg {
            pool: &pool,
            run_key: key_b.clone(),
            active: Some(Arc::clone(&entry_b)),
        };

        // Occupy both GPUs so Tier 2 candidate evaluation runs (`free_devices().is_empty()`).
        let _hold_a = pool.allocations.register(RootKey::new(key_a.scope.clone(), rec_a.root_seq()), 1);
        let _hold_b = pool.allocations.register(RootKey::new(key_b.scope.clone(), rec_b.root_seq()), 1);
        let mut claims = vec![None; 2];
        let _ = pool.allocations.lane(&RootKey::new(key_a.scope.clone(), rec_a.root_seq()), &mut claims);
        let _ = pool.allocations.lane(&RootKey::new(key_b.scope.clone(), rec_b.root_seq()), &mut claims);

        let llm_exec = crate::native_executor::NativeExecutor::Llm(std::path::PathBuf::from("cozy-llama"));
        let plan = Plan::weightless("gen", "qwen4", "ask", 1);
        let interactive_root = RootKey::new(Some("project:yield-a".into()), 99);
        // No ambient scope set: `try_tier2_yield_interactive_place` must use `engine.get_in_scope(&y.run_key)`.
        // Scope B's run "1" (lane 1..2, evaluated first) is in `vae_decode` -> skipped (stays Running).
        // Scope A's run "1" (lane 0..1) is NOT in VAE decode -> attempted (closed Line -> Declined).
        let _ = pool.try_tier2_yield_interactive_place(
            &engine,
            &plan,
            &interactive_root,
            Some(&llm_exec),
        );
        assert!(
            matches!(*entry_b.phase.lock().unwrap(), Tier2YieldPhase::Running),
            "scope B's run 1 in peak VAE decode must be skipped via engine.get_in_scope"
        );
        assert!(
            matches!(*entry_a.phase.lock().unwrap(), Tier2YieldPhase::Declined),
            "scope A's run 1 (not in VAE decode) must be reached independently"
        );

        // Dropping reg_a must remove only key_a while keeping key_b registered.
        drop(reg_a);
        {
            let map = pool.active_yieldable.lock().unwrap();
            assert_eq!(map.len(), 1);
            assert!(!map.contains_key(&key_a));
            assert!(map.contains_key(&key_b));
        }
        drop(reg_b);
        assert!(pool.active_yieldable.lock().unwrap().is_empty());

        pool.stop().expect("stop pool");
    }
}
