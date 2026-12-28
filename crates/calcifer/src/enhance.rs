//! Thin host UX layer for prompt enhancement (`cl-1454`, `cl-1496`).
//!
//! - **Layer 1 ([`compile_project_prompt`] / [`compile_bound_prompt`]):** Deterministically
//!   compiles Cozy canvas syntax (`<Edit:Photo> with <Woman1>`) or direct `cozy run` payloads
//!   into a project-agnostic [`CanonicalPrompt`], preserving the target model manifest's exact
//!   reference label format (`<Picture {n}>`, `<image{n}>`, `image {n}`).
//! - **Layer 2 ([`EnhancerService`]):** Host memoization (256-entry FIFO cache), blur-to-render
//!   in-flight coalescing, and graceful raw-prompt fallback delegating all prompt rewriting,
//!   1024 px reference-image capping, `PROMPT_GUIDE.md` assembly, and output validation to the
//!   configured composable enhancer package (default `_/prompt-enhancer/enhance`, or any
//!   compatible third-party `.wasm` package).

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque},
    future::Future,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU8, AtomicU64, Ordering},
    },
};

use ::api::{
    calcifer::On,
    canonical_prompt::{
        CanonicalMedia, CanonicalPrompt, EnhancerMode, guide_sha256, resolve_prompt_guide,
    },
    error::{Error, Kind},
    interface::{Callable, Interface, Type},
    machine::Priority,
    param_inference::{
        InferableParamSpec, collect_explicit_fields, collect_inferable_params,
        sanitize_param_value,
    },
};
use futures_util::{
    FutureExt as _,
    future::{BoxFuture, Shared, WeakShared},
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio::sync::{oneshot, watch};

use crate::{
    api::Api,
    project::{binder, format::EnhancedPrompt},
    vlm,
};

/// Maximum cached enhanced prompts held in memory (FIFO eviction).
const MAX_CACHE_ENTRIES: usize = 256;

/// A seed for a rewrite somebody asked to have anew: another each time, so that neither the model nor what it answered before gives the same
/// words. Never 0, which is what a rewrite without one is sampled with.
fn fresh_seed() -> u64 {
    let mut bytes = [0u8; 8];
    getrandom::fill(&mut bytes).expect("OS provides randomness");
    (u64::from_le_bytes(bytes) >> 11).max(1)
}

/// Successful enhanced prompt result with provenance metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct EnhancedResult {
    pub prompt: String,
    pub rewriter: String,
    pub rewriter_label: String,
    pub checkpoint: String,
    pub reused: bool,
    pub timing_ms: u64,
    /// Sanitized invocation parameters inferred for user-unset inferable fields (`xs-291`).
    pub params: BTreeMap<String, Value>,
}

impl EnhancedResult {
    /// Converts this enhancement result into the existing project CRDT [`EnhancedPrompt`] schema.
    pub(crate) fn to_crdt_entry(&self, basis: Option<String>) -> EnhancedPrompt {
        EnhancedPrompt {
            prompt: Some(self.prompt.clone()),
            negative_prompt: None,
            active: true,
            basis,
            rewriter: Some(self.rewriter.clone()),
            rewriter_label: Some(self.rewriter_label.clone()),
            checkpoint: (!self.checkpoint.is_empty()).then(|| self.checkpoint.clone()),
            reused: Some(self.reused),
            timing_ms: Some(self.timing_ms),
            inferred_params: self.params.clone(),
        }
    }
}

/// Decoded payload returned by `_/prompt-enhancer/enhance` or any compatible drop-in `.wasm`
/// prompt-enhancer package (`{ prompt, rewriter?, checkpoint?, rewriter_label?, params? }`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct EnhancerPackageReply {
    pub prompt: String,
    pub rewriter: Option<String>,
    pub rewriter_label: Option<String>,
    pub checkpoint: String,
    pub params: BTreeMap<String, Value>,
}

impl EnhancerPackageReply {
    pub(crate) fn from_result_value(val: &Value) -> Result<Self, Error> {
        let Some(obj) = val.as_object() else {
            return Err(Error::new(
                Kind::Unavailable,
                "enhance_invalid",
                "prompt enhancer returned a non-object result",
            ));
        };
        let prompt = obj
            .get("prompt")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                Error::new(
                    Kind::Unavailable,
                    "enhance_invalid",
                    "prompt enhancer returned an empty prompt",
                )
            })?
            .to_owned();
        let rewriter = obj
            .get("rewriter")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let rewriter_label = obj
            .get("rewriter_label")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let checkpoint = obj
            .get("checkpoint")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or_default()
            .to_owned();
        let mut params = BTreeMap::new();
        if let Some(Value::Object(raw_params)) = obj.get("params") {
            for (k, v) in raw_params {
                if !k.trim().is_empty() && !v.is_null() {
                    params.insert(k.clone(), v.clone());
                }
            }
        }
        Ok(Self {
            prompt,
            rewriter,
            rewriter_label,
            checkpoint,
            params,
        })
    }
}

/// Outcome of a Layer 2 enhancement attempt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum EnhanceOutcome {
    Enhanced(EnhancedResult),
    /// `no_room`: none of its machines has the disk space for its rewriter. `unsent`: its run came back from a machine that ended. `refused`:
    /// its rewriter gave no usable answer, and why.
    Skipped { note: String, no_room: bool, unsent: Option<Error>, refused: Option<String> },
    /// The same, for a model that reads its prompt in a form of its own: nothing is sent to it until a person says so (cl-1819).
    Unwritten(Error),
    /// Canceled explicitly by the user (e.g. drawer or Machine Queue Cancel) or superseded (`cl-1855`).
    /// Carries a user-facing note so an explicit render that joined the canceled rewrite still
    /// records why the typed prompt was used, while speculative-only callers stay silent.
    Canceled { note: String },
    Off,
}

/// A prompt to rewrite, for the function it goes to.
pub(crate) struct PromptFor<'a> {
    pub package: &'a str,
    pub entrypoint: &'a str,
    pub model_target: &'a str,
    pub callable: &'a Callable,
    pub interface: Option<&'a Interface>,
    pub made: &'a Map<String, Value>,
    pub canonical: &'a CanonicalPrompt,
    /// Raw inputs for this call (used to detect an `edit_frame` and derive explicit user-locked keys when `explicit_fields` is `None`).
    pub explicit_inputs: &'a Map<String, Value>,
    /// Optional pre-captured set of user-explicit fields (taken before schema defaults or
    /// normalization, e.g. on direct `cozy run`). When `None`, derived from `explicit_inputs`.
    pub explicit_fields: Option<&'a BTreeSet<String>>,
    pub mode: EnhancerMode,
}

/// A rewrite as its package is asked for it: all it takes, so a run that waits for its own keeps it (cl-1578).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Rewriting {
    pub(crate) target: String,
    pub(crate) input: Map<String, Value>,
    cache_key: String,
    pub(crate) mode: EnhancerMode,
    pub(crate) label: String,
    /// Exact user-unset inferable parameter specs sent to the enhancer (strict allowlist for
    /// validating returned `reply.params`, `xs-291`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) inferable_params: Vec<InferableParamSpec>,
    /// The model it's for, as a person reads it.
    #[serde(default)]
    model: String,
    /// That one reads nothing but a form of its own.
    #[serde(default)]
    in_form: bool,
}

/// The code of a render that wasn't sent, as its prompt couldn't be rewritten into its model's form.
pub(crate) const UNWRITTEN: &str = "prompt_unwritten";

impl Rewriting {
    /// What this rewrite is known by in `project`, to `EnhancerService::runs`.
    pub(crate) fn key(&self, project: &str) -> String { owned(project, &self.cache_key) }

    /// Stable cache key for this exact compiled prompt/media/model/rewriter request.
    pub(crate) fn cache_key(&self) -> &str {
        &self.cache_key
    }

    /// The same words written another way: they take the place of those written before (`cache_key`).
    pub(crate) fn anew(mut self) -> Self {
        self.input.insert("seed".into(), json!(fresh_seed()));
        self
    }
}

/// Live phase of a queued or in-progress speculative prompt enhancement (`cl-1855`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SpeculativePhase {
    Queued,
    Enhancing,
}

impl SpeculativePhase {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Enhancing => "enhancing",
        }
    }
}

/// Callback invoked when a speculative enhancement moves between `Queued` and `Enhancing`.
pub(crate) type PhaseCallback = Arc<dyn Fn(SpeculativePhase, Option<&str>) + Send + Sync>;

/// Internal sentinel error code when a waiting `Priority::Batch` enhancement is withdrawn
/// because Render (`Normal`) or Refresh (`Interactive`) took over (`cl-1855`).
pub(crate) const WITHDRAWN: &str = "enhance_withdrawn";
/// Error code when a prompt enhancement run is canceled explicitly (`cl-1855`).
pub(crate) const CANCELED: &str = "canceled";

const STAGE_WAITING: u8 = 0;
const STAGE_COMPUTING: u8 = 1;
const STAGE_WITHDRAWN: u8 = 2;

/// Lock-free execution stage for one in-flight enhancement run (`cl-1855`).
///
/// Coordinates withdraw-and-reask vs coalesce cleanly in Calcifer without engine priority-promotion:
/// - While `Waiting` (queued behind an active render), a higher-priority caller (`Normal` Render
///   or `Interactive` Refresh) atomically transitions `Waiting -> Withdrawn` via
///   [`Self::try_withdraw`], cancels the queued `Batch` run, and asks again at its own priority.
/// - Once [`Self::mark_computing`] transitions `Waiting -> Computing` (GPU grant / execution
///   started), higher-priority callers see `try_withdraw() == false` and coalesce onto the
///   computing run with zero duplicate GPU work.
/// - `AtomicU8::compare_exchange` enforces a strict linearizable total order on the race where
///   computation starts right as withdraw fires: strictly one side wins.
pub(crate) struct StageControl {
    state: AtomicU8,
    withdraw_tx: watch::Sender<bool>,
}

impl StageControl {
    pub(crate) fn new(computing: bool) -> Self {
        let (withdraw_tx, _) = watch::channel(false);
        Self {
            state: AtomicU8::new(if computing { STAGE_COMPUTING } else { STAGE_WAITING }),
            withdraw_tx,
        }
    }

    /// Transitions `Waiting -> Computing`. Returns `true` if now computing (or already was);
    /// returns `false` if already withdrawn by a higher-priority caller.
    pub(crate) fn mark_computing(&self) -> bool {
        matches!(
            self.state.compare_exchange(
                STAGE_WAITING,
                STAGE_COMPUTING,
                Ordering::AcqRel,
                Ordering::Acquire,
            ),
            Ok(_) | Err(STAGE_COMPUTING)
        )
    }

    /// Atomically transitions `Waiting -> Withdrawn` and signals the withdraw channel.
    /// Returns `true` iff this call withdrew a waiting run; `false` if already computing or
    /// already withdrawn.
    pub(crate) fn try_withdraw(&self) -> bool {
        if self
            .state
            .compare_exchange(
                STAGE_WAITING,
                STAGE_WITHDRAWN,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            let _ = self.withdraw_tx.send(true);
            true
        } else {
            false
        }
    }

    pub(crate) fn is_waiting(&self) -> bool {
        self.state.load(Ordering::Acquire) == STAGE_WAITING
    }

    pub(crate) fn is_withdrawn(&self) -> bool {
        self.state.load(Ordering::Acquire) == STAGE_WITHDRAWN
    }

    pub(crate) fn subscribe_withdraw(&self) -> watch::Receiver<bool> {
        self.withdraw_tx.subscribe()
    }
}

/// Box identity attached to an enhancement call so Machine Queue rows display the box name and
/// Machine Queue Cancel clears the box's live status immediately (`cl-1855`).
#[derive(Clone, Debug)]
pub(crate) struct BoxLabel {
    pub box_id: String,
    pub box_name: String,
    pub generation: Option<u64>,
}

/// Where a rewrite's run goes, and who waits for it.
#[derive(Default)]
pub(crate) struct Place {
    pub project: Option<String>,
    pub on: Vec<On>,
    /// Nobody named the machine in `on` for it: were that one lost, the rewrite is placed again.
    pub placed: bool,
    pub hub: String,
    /// `Interactive`: someone asked for this rewrite and waits. `Normal`: part of a render. `Batch`: prepared while they type.
    pub priority: Priority,
    /// Whether a `Priority::Batch` request may queue onto a busy ready machine rather than
    /// refusing immediately when no machine is idle (`cl-1855`). Set `true` only for speculative
    /// prompt enhancement; other background `Batch` callers (such as `divide.rs`) keep `false`.
    pub queue_when_busy: bool,
    pub cancel: Option<watch::Receiver<bool>>,
    /// Dropped once a run for it is in line, this one's or an earlier one's, or can't be yet as its machine is made ready: who waits for that hears it.
    pub in_line: Option<oneshot::Sender<()>>,
    /// Its box's turn to have a rewrite made ahead (cl-1766), kept until its run has ended or is being stopped: whoever asks may go while
    /// that is still being recorded.
    pub turn: Option<Turn>,
    /// Told its run, once there is one.
    pub began: Option<Box<dyn FnOnce(&crate::RunId) + Send + Sync>>,
    /// Execution stage handle (`Waiting` -> `Computing` / `Withdrawn`, `cl-1855`).
    pub stage: Option<Arc<StageControl>>,
    /// Optional phase observer (`Queued` -> `Enhancing`) for live box UI status (`cl-1855`).
    pub phase: Option<PhaseCallback>,
    /// Optional owning box identity for Machine Queue display & cancel syncing (`cl-1855`).
    pub box_label: Option<BoxLabel>,
}

pub(crate) type Turn = Arc<tokio::sync::OwnedMutexGuard<()>>;

#[derive(Default)]
struct CacheState {
    /// Each with the number of the rewrite that made it (`EnhancerService::numbers`).
    entries: HashMap<String, (u64, EnhancedResult)>,
    order: VecDeque<String>,
}

impl CacheState {
    fn get(&self, key: &str) -> Option<&EnhancedResult> {
        self.entries.get(key).map(|(_, kept)| kept)
    }

    fn insert(&mut self, key: String, number: u64, value: EnhancedResult) {
        if self.entries.contains_key(&key) {
            self.entries.insert(key, (number, value));
            return;
        }
        if self.entries.len() >= MAX_CACHE_ENTRIES
            && let Some(oldest) = self.order.pop_front()
        {
            self.entries.remove(&oldest);
        }
        self.order.push_back(key.clone());
        self.entries.insert(key, (number, value));
    }
}

/// The key a rewrite of `project` is kept by: another project's of the same words is its own.
fn owned(project: &str, cache_key: &str) -> String { format!("{project}/{cache_key}") }

/// Resolves the effective prompt enhancer mode for `(package, entrypoint)` (Owner decision
/// 2026-12-25 / `cl-1629`): `Official` uses the pipeline's declared native rewriter when present
/// and falls back cleanly to `Qwen4` otherwise.
pub(crate) fn effective_enhancer_mode(
    mode: &EnhancerMode,
    package: &str,
    interface: Option<&Interface>,
    entrypoint: &str,
) -> EnhancerMode {
    if *mode == EnhancerMode::Official
        && ::api::calcifer::tool::resolve_native_rewriter_config(package, interface, entrypoint)
            .is_none()
    {
        return EnhancerMode::Qwen4;
    }
    mode.clone()
}

/// The models that rewrite a prompt for built-in `target` (`package/function`) in `mode`, by their repositories: what its render needs beside
/// its own. None where nothing rewrites it.
pub(crate) fn rewriters(mode: &EnhancerMode, target: &str) -> Vec<String> {
    let named = |checkpoint: &str| checkpoint.split(['@', ':']).next().unwrap_or_default().to_owned();
    let (package, entrypoint) = target.split('@').next().and_then(|target| target.rsplit_once('/')).unwrap_or((target, ""));
    let interface = ::api::builtins::find(package).map(|builtin| builtin.interface());
    let callable = interface.as_ref().and_then(|interface| interface.callables.iter().find(|callable| callable.name == entrypoint));
    if *mode == EnhancerMode::Off || is_non_enhanced_package(package) || callable.is_some_and(|it| it.no_enhance || !it.allows_prompt_enhancement()) {
        return vec![];
    }
    let official = match effective_enhancer_mode(mode, package, interface.as_ref(), entrypoint) {
        EnhancerMode::Official => ::api::calcifer::tool::resolve_native_rewriter_config(package, interface.as_ref(), entrypoint),
        _ => None,
    };
    let Some((config, callable)) = official.zip(callable) else { return vec![named(crate::vlm::default_qwen4_checkpoint())] };
    let slots = [config.slots_for(false), config.slots_for(true)].concat();
    let own = callable.models.iter().filter(|slot| slots.iter().any(|name| slot.param.eq_ignore_ascii_case(name)));
    own.filter_map(|slot| slot.default.as_deref().map(named)).collect()
}

/// Built-in LLM and enhancer packages that must never recursively enhance their own prompts.
pub(crate) fn is_non_enhanced_package(package: &str) -> bool {
    let short = package.trim().strip_prefix("_/").unwrap_or(package.trim());
    matches!(
        short,
        "qwen4" | "qwen3" | "qwen3.5" | "qwen3.6" | "prompt-enhancer"
    )
}

/// Whether a run of `callable` has its prompt rewritten first, where neither Settings nor the run turn that off. A package Cozy has no
/// prompt guide for is only rewritten by a rewriter the run names.
pub(crate) fn rewrites(package: &str, interface: &Interface, callable: &Callable) -> bool {
    callable.allows_prompt_enhancement()
        && !is_non_enhanced_package(package)
        && (::api::builtins::find(package).is_some() || interface.prompt_guide.is_some())
}

#[derive(Clone)]
struct RewriteError {
    error: Error,
    note: String,
}

/// A rewrite under way, `Shared` by all who wait for it: it goes on while one of them does, and is dropped, its run canceled, with the
/// last. Failed, it says why, and what a render that goes on without it says.
type Rewrite = BoxFuture<'static, Result<EnhancedResult, RewriteError>>;

struct InFlightEntry {
    number: u64,
    priority: Priority,
    stage: Arc<StageControl>,
    future: WeakShared<Rewrite>,
}

/// Metadata linking a live enhancement `RunId` to its owning box and execution stage (`cl-1855`).
struct RunMeta {
    key: String,
    number: u64,
    project_id: String,
    box_id: String,
    box_name: String,
    rewriter_label: String,
    generation: Option<u64>,
    stage: Arc<StageControl>,
}

/// Single active speculative enhancement slot for one `(project_id, box_id)` (`cl-1855`).
struct SpeculativeSlot {
    generation: u64,
    cache_key: String,
    waiters: usize,
    cancel_tx: watch::Sender<bool>,
    entered_tx: watch::Sender<bool>,
    status: ::api::calcifer::project::EnhancingNow,
    on_change: Option<Arc<dyn Fn() + Send + Sync>>,
}

/// Claim returned by [`EnhancerService::begin_speculative`], ensuring at most 1 speculative
/// enhancement slot exists per `(project_id, box_id)`.
pub(crate) struct SpeculativeClaim {
    pub(crate) generation: u64,
    pub(crate) cancel_rx: watch::Receiver<bool>,
    pub(crate) entered_rx: watch::Receiver<bool>,
    pub(crate) turn: Arc<tokio::sync::Mutex<()>>,
    #[allow(dead_code)]
    pub(crate) coalesced: bool,
    pub(crate) guard: SpeculativeGuard,
}

/// RAII guard that releases one waiter from `(project_id, box_id)`'s speculative slot on drop,
/// removing the slot and notifying listeners only if `generation` still owns it and no waiter remains.
pub(crate) struct SpeculativeGuard {
    service: EnhancerService,
    key: (String, String),
    generation: u64,
}

impl Drop for SpeculativeGuard {
    fn drop(&mut self) {
        let on_change = {
            let mut slots = self.service.slots.lock().expect("enhancer slots lock");
            let Some(slot) = slots.get_mut(&self.key) else {
                drop(slots);
                self.service.prune_unused_turn(&self.key);
                return;
            };
            if slot.generation != self.generation {
                drop(slots);
                self.service.prune_unused_turn(&self.key);
                return;
            }
            slot.waiters = slot.waiters.saturating_sub(1);
            if slot.waiters == 0 {
                slots.remove(&self.key).and_then(|old| old.on_change)
            } else {
                None
            }
        };
        self.service.prune_unused_turn(&self.key);
        if let Some(cb) = on_change {
            cb();
        }
    }
}

/// Memoized, in-flight coalesced prompt enhancement service owned by [`Api`].
#[derive(Clone, Default)]
pub(crate) struct EnhancerService {
    cache: Arc<Mutex<CacheState>>,
    /// The newest rewrite under way of each key, with its number, priority, and stage.
    in_flight: Arc<Mutex<HashMap<String, InFlightEntry>>>,
    /// At most 1 active speculative enhancement slot per `(project_id, box_id)` (`cl-1855`).
    slots: Arc<Mutex<HashMap<(String, String), SpeculativeSlot>>>,
    /// Per-`(project_id, box_id)` serialization turn so a superseded speculative run finishes
    /// issuing cancel before its replacement submits (`cl-1766`, `cl-1855`).
    turns: Arc<Mutex<HashMap<(String, String), Arc<tokio::sync::Mutex<()>>>>>,
    /// Counts the rewrites and speculative slot generations as they begin.
    numbers: Arc<AtomicU64>,
    /// The run that makes each rewrite under way, by its key, with its number.
    runs: Arc<Mutex<HashMap<String, (u64, crate::RunId)>>>,
    /// Live enhancement run metadata for Machine Queue labeling, waiting status, and cancel (`cl-1855`).
    run_meta: Arc<Mutex<HashMap<crate::RunId, RunMeta>>>,
    /// The keys of those whose rewriter gave no usable answer: asked again, each needs another seed, or it gives the same one.
    refused: Arc<Mutex<HashSet<String>>>,
}

/// A rewrite's place in `in_flight` by its key and number, until it ends or a newer one has it.
struct InFlight(EnhancerService, String, u64);

impl Drop for InFlight {
    fn drop(&mut self) {
        let mut in_flight = self.0.in_flight.lock().expect("enhancer in_flight lock");
        if in_flight.get(&self.1).is_some_and(|entry| entry.number == self.2) {
            in_flight.remove(&self.1);
        }
        drop(in_flight);
        self.0
            .runs
            .lock()
            .expect("enhancer runs lock")
            .retain(|key, (number, _)| (&*key, *number) != (&self.1, self.2));
        self.0
            .run_meta
            .lock()
            .expect("enhancer run_meta lock")
            .retain(|_, meta| (&*meta.key, meta.number) != (&self.1, self.2));
    }
}

impl EnhancerService {
    /// The run that rewrites the prompts `project` waits for under each key now (`Rewriting::key`).
    pub(crate) fn runs(&self) -> HashMap<String, crate::RunId> {
        self.runs.lock().expect("enhancer runs lock").iter().map(|(key, (_, run))| (key.clone(), run.clone())).collect()
    }

    /// Human-readable Machine Queue label including the owning box name for active enhancement
    /// run `id` (e.g. `"Shot · Prompt enhancement (Qwen-4)"`, `cl-1855`).
    pub(crate) fn run_display_label(&self, id: &crate::RunId) -> Option<String> {
        let meta = self.run_meta.lock().expect("enhancer run_meta lock");
        let entry = meta.get(id)?;
        let box_name = entry.box_name.trim();
        if box_name.is_empty() {
            return None;
        }
        let label = entry.rewriter_label.trim();
        if label.is_empty() {
            Some(format!("{box_name} · Prompt enhancement"))
        } else {
            Some(format!("{box_name} · Prompt enhancement ({label})"))
        }
    }

    /// Whether enhancement run `id` is still waiting for a GPU grant (`STAGE_WAITING`, `cl-1855`).
    pub(crate) fn is_run_waiting(&self, id: &crate::RunId) -> bool {
        self.run_meta
            .lock()
            .expect("enhancer run_meta lock")
            .get(id)
            .is_some_and(|meta| meta.stage.is_waiting())
    }

    /// Cancels the speculative box slot associated with `id` (when a user clicks Cancel on the
    /// enhancement row in Machine Queue) so both Machine Queue and `EnhancedPromptDrawer` clear
    /// immediately (`cl-1855`).
    pub(crate) fn cancel_by_run(&self, id: &crate::RunId) -> bool {
        let target = {
            let meta = self.run_meta.lock().expect("enhancer run_meta lock");
            meta.get(id)
                .filter(|m| !m.box_id.is_empty())
                .map(|m| (m.project_id.clone(), m.box_id.clone(), m.generation))
        };
        let Some((project_id, box_id, generation)) = target else {
            return false;
        };
        let key = (project_id, box_id);
        let removed = {
            let mut slots = self.slots.lock().expect("enhancer slots lock");
            let matches = slots
                .get(&key)
                .is_some_and(|slot| generation.is_none_or(|g| slot.generation == g));
            if matches { slots.remove(&key) } else { None }
        };
        self.prune_unused_turn(&key);
        let Some(slot) = removed else {
            return false;
        };
        let _ = slot.cancel_tx.send(true);
        if let Some(cb) = slot.on_change {
            cb();
        }
        true
    }

    /// `project` is let go, by a lock for one: how its prompts were rewritten isn't kept, and
    /// every speculative enhancement slot for `project` is canceled immediately (`cl-1855`).
    pub(crate) fn forget(&self, project: &str) {
        let (its, mut cache) = (owned(project, ""), self.cache.lock().expect("enhancer cache lock"));
        cache.entries.retain(|key, _| !key.starts_with(&its));
        cache.order.retain(|key| !key.starts_with(&its));
        drop(cache);
        self.refused.lock().expect("refused lock").retain(|key| !key.starts_with(&its));
        let canceled: Vec<(watch::Sender<bool>, Option<Arc<dyn Fn() + Send + Sync>>)> = {
            let mut slots = self.slots.lock().expect("enhancer slots lock");
            let keys: Vec<(String, String)> = slots
                .keys()
                .filter(|(proj, _)| proj == project)
                .cloned()
                .collect();
            keys.into_iter()
                .filter_map(|k| slots.remove(&k))
                .map(|slot| (slot.cancel_tx, slot.on_change))
                .collect()
        };
        self.turns
            .lock()
            .expect("enhancer turns lock")
            .retain(|(proj, _), _| proj != project);
        self.run_meta
            .lock()
            .expect("enhancer run_meta lock")
            .retain(|_, meta| meta.project_id != project);
        for (tx, on_change) in canceled {
            let _ = tx.send(true);
            if let Some(cb) = on_change {
                cb();
            }
        }
    }

    /// Claims the single speculative enhancement slot for `(project_id, box_id)` (`cl-1855`).
    /// - If an active speculative slot for the exact same `cache_key` already exists, coalesces
    ///   onto it without canceling.
    /// - If a different `cache_key` was queued/running for that box, immediately supersedes and
    ///   cancels the previous slot so at most 1 speculative enhancement exists per box.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn begin_speculative(
        &self,
        project_id: &str,
        box_id: &str,
        cache_key: String,
        initial_phase: SpeculativePhase,
        rewriter_label: String,
        model_key: String,
        on_change: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> SpeculativeClaim {
        let key = (project_id.to_owned(), box_id.to_owned());
        let turn = {
            let mut turns = self.turns.lock().expect("enhancer turns lock");
            turns.entry(key.clone()).or_default().clone()
        };
        let (claim, superseded_tx, notify) = {
            let mut slots = self.slots.lock().expect("enhancer slots lock");
            if let Some(existing) = slots.get_mut(&key)
                && existing.cache_key == cache_key
                && !*existing.cancel_tx.borrow()
            {
                existing.waiters += 1;
                if on_change.is_some() {
                    existing.on_change = on_change;
                }
                let generation = existing.generation;
                let cancel_rx = existing.cancel_tx.subscribe();
                let entered_rx = existing.entered_tx.subscribe();
                let guard = SpeculativeGuard {
                    service: self.clone(),
                    key: key.clone(),
                    generation,
                };
                (
                    SpeculativeClaim {
                        generation,
                        cancel_rx,
                        entered_rx,
                        turn,
                        coalesced: true,
                        guard,
                    },
                    None,
                    None,
                )
            } else {
                let generation = self.numbers.fetch_add(1, Ordering::Relaxed) + 1;
                let (cancel_tx, cancel_rx) = watch::channel(false);
                let (entered_tx, entered_rx) = watch::channel(false);
                let notify = on_change.clone();
                let old = slots.insert(
                    key.clone(),
                    SpeculativeSlot {
                        generation,
                        cache_key,
                        waiters: 1,
                        cancel_tx,
                        entered_tx,
                        status: ::api::calcifer::project::EnhancingNow {
                            phase: initial_phase.as_str().to_owned(),
                            rewriter_label,
                            model_key,
                            machine: None,
                        },
                        on_change,
                    },
                );
                let guard = SpeculativeGuard {
                    service: self.clone(),
                    key,
                    generation,
                };
                (
                    SpeculativeClaim {
                        generation,
                        cancel_rx,
                        entered_rx,
                        turn,
                        coalesced: false,
                        guard,
                    },
                    old.map(|slot| slot.cancel_tx),
                    notify,
                )
            }
        };
        if let Some(tx) = superseded_tx {
            let _ = tx.send(true);
        }
        if let Some(cb) = notify {
            cb();
        }
        claim
    }

    /// Updates the live phase/machine of `(project_id, box_id)`'s active speculative slot if
    /// `generation` still owns it, invoking `on_change` when the visible status changes.
    pub(crate) fn update_speculative_phase(
        &self,
        project_id: &str,
        box_id: &str,
        generation: u64,
        phase: SpeculativePhase,
        machine: Option<&str>,
    ) {
        let notify = {
            let mut slots = self.slots.lock().expect("enhancer slots lock");
            let Some(slot) = slots.get_mut(&(project_id.to_owned(), box_id.to_owned())) else {
                return;
            };
            if slot.generation != generation {
                return;
            }
            let next_phase = phase.as_str();
            let next_machine = machine
                .map(str::trim)
                .filter(|m| !m.is_empty())
                .map(str::to_owned);
            let changed = slot.status.phase != next_phase
                || (next_machine.is_some() && slot.status.machine != next_machine);
            if !changed {
                return;
            }
            slot.status.phase = next_phase.to_owned();
            if next_machine.is_some() {
                slot.status.machine = next_machine;
            }
            slot.on_change.clone()
        };
        if let Some(cb) = notify {
            cb();
        }
    }

    /// Updates `(project_id, box_id)`'s active speculative slot phase/machine when its `cache_key`
    /// matches (used when an explicit Refresh takes over a matching queued speculative slot).
    pub(crate) fn update_speculative_phase_for_key(
        &self,
        project_id: &str,
        box_id: &str,
        cache_key: &str,
        phase: SpeculativePhase,
        machine: Option<&str>,
    ) {
        let notify = {
            let mut slots = self.slots.lock().expect("enhancer slots lock");
            let Some(slot) = slots.get_mut(&(project_id.to_owned(), box_id.to_owned())) else {
                return;
            };
            if slot.cache_key != cache_key {
                return;
            }
            let next_phase = phase.as_str();
            let next_machine = machine
                .map(str::trim)
                .filter(|m| !m.is_empty())
                .map(str::to_owned);
            let changed = slot.status.phase != next_phase
                || (next_machine.is_some() && slot.status.machine != next_machine);
            if !changed {
                return;
            }
            slot.status.phase = next_phase.to_owned();
            if next_machine.is_some() {
                slot.status.machine = next_machine;
            }
            slot.on_change.clone()
        };
        if let Some(cb) = notify {
            cb();
        }
    }

    /// Prunes `(project_id, box_id)`'s per-box turn entry when no claim, waiter, or guard still
    /// holds a reference to it so deleted boxes never accumulate entries in open projects (`cl-1855`).
    fn prune_unused_turn(&self, key: &(String, String)) {
        let mut turns = self.turns.lock().expect("enhancer turns lock");
        if turns.get(key).is_some_and(|turn| Arc::strong_count(turn) == 1) {
            turns.remove(key);
        }
    }

    /// Signals coalesced waiters on any active speculative slot for `(project_id, raw_cache_key)`
    /// that the slot's request has registered in `in_flight` (or hit cache) so they may join
    /// immediately without waiting on the box turn (`cl-1855`).
    fn mark_speculative_entered(&self, project_id: &str, raw_cache_key: &str) {
        let slots = self.slots.lock().expect("enhancer slots lock");
        for ((proj, _), slot) in slots.iter() {
            if proj == project_id && slot.cache_key == raw_cache_key {
                let _ = slot.entered_tx.send(true);
            }
        }
    }

    /// Cancels and removes any active speculative enhancement slot for `(project_id, box_id)`
    /// (on prompt/tool/model edit, draft switch, box deletion, or explicit Cancel, `cl-1855`).
    pub(crate) fn cancel_box(&self, project_id: &str, box_id: &str) -> bool {
        let key = (project_id.to_owned(), box_id.to_owned());
        let removed = {
            let mut slots = self.slots.lock().expect("enhancer slots lock");
            slots.remove(&key)
        };
        self.prune_unused_turn(&key);
        let Some(slot) = removed else {
            return false;
        };
        let _ = slot.cancel_tx.send(true);
        if let Some(cb) = slot.on_change {
            cb();
        }
        true
    }

    /// Cancels `(project_id, box_id)`'s active speculative slot only if it targets a different
    /// `cache_key` (used by explicit Refresh so matching `Batch` runs stay alive to coalesce & promote).
    pub(crate) fn cancel_box_if_different(
        &self,
        project_id: &str,
        box_id: &str,
        cache_key: &str,
    ) -> bool {
        let key = (project_id.to_owned(), box_id.to_owned());
        let removed = {
            let mut slots = self.slots.lock().expect("enhancer slots lock");
            if slots.get(&key).is_some_and(|slot| slot.cache_key != cache_key) {
                slots.remove(&key)
            } else {
                None
            }
        };
        self.prune_unused_turn(&key);
        let Some(slot) = removed else {
            return false;
        };
        let _ = slot.cancel_tx.send(true);
        if let Some(cb) = slot.on_change {
            cb();
        }
        true
    }

    /// Snapshot of active speculative enhancement statuses for `project_id`, keyed by `box_id`.
    pub(crate) fn enhancing_for_project(
        &self,
        project_id: &str,
    ) -> HashMap<String, ::api::calcifer::project::EnhancingNow> {
        let slots = self.slots.lock().expect("enhancer slots lock");
        slots
            .iter()
            .filter(|((proj, _), _)| proj == project_id)
            .map(|((_, box_id), slot)| (box_id.clone(), slot.status.clone()))
            .collect()
    }

    /// Memoized + in-flight coalesced execution core (also directly unit-testable without a GPU).
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn enhance_with<F, Fut>(
        &self,
        cache_key: String,
        mode: &EnhancerMode,
        fallback_label: String,
        force: bool,
        hard_fail: bool,
        run_enhancer: F,
    ) -> Result<EnhanceOutcome, Error>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<EnhancerPackageReply, Error>> + Send + 'static,
    {
        self.enhance_with_params(
            "",
            cache_key,
            mode,
            fallback_label,
            Vec::new(),
            force,
            hard_fail,
            None,
            |_, _| run_enhancer(),
        )
        .await
    }

    /// Memoized + in-flight coalesced execution core with strict validation of returned `params`
    /// against `allowed_params` (`xs-291`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn enhance_with_params<F, Fut>(
        &self,
        project: &str,
        cache_key: String,
        mode: &EnhancerMode,
        fallback_label: String,
        allowed_params: Vec<InferableParamSpec>,
        force: bool,
        hard_fail: bool,
        in_line: Option<oneshot::Sender<()>>,
        run_enhancer: F,
    ) -> Result<EnhanceOutcome, Error>
    where
        F: FnOnce(Option<oneshot::Sender<()>>, u64) -> Fut,
        Fut: Future<Output = Result<EnhancerPackageReply, Error>> + Send + 'static,
    {
        self.enhance_with_priority_numbered(
            project,
            cache_key,
            mode,
            fallback_label,
            allowed_params,
            Priority::Normal,
            force,
            hard_fail,
            in_line,
            move |in_line, _, number| run_enhancer(in_line, number),
        )
        .await
    }

    /// Memoized + in-flight coalesced execution core with withdraw-and-reask (`cl-1855`):
    /// - If a higher-priority caller (`Normal` Render or `Interactive` Refresh) arrives while a
    ///   matching speculative `Batch` run is still **waiting (queued)**, atomically withdraws the
    ///   waiting `Batch` run (canceling it cleanly) and immediately asks again at the caller's
    ///   priority (`Normal` or `Interactive`).
    /// - If the matching `Batch` run is **already computing**, coalesces and waits for it (zero
    ///   duplicate GPU computation).
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn enhance_with_priority<F, Fut>(
        &self,
        project: &str,
        cache_key: String,
        mode: &EnhancerMode,
        fallback_label: String,
        allowed_params: Vec<InferableParamSpec>,
        priority: Priority,
        force: bool,
        hard_fail: bool,
        in_line: Option<oneshot::Sender<()>>,
        run_enhancer: F,
    ) -> Result<EnhanceOutcome, Error>
    where
        F: FnOnce(Option<oneshot::Sender<()>>, Arc<StageControl>) -> Fut,
        Fut: Future<Output = Result<EnhancerPackageReply, Error>> + Send + 'static,
    {
        self.enhance_with_priority_numbered(
            project,
            cache_key,
            mode,
            fallback_label,
            allowed_params,
            priority,
            force,
            hard_fail,
            in_line,
            move |in_line, stage, _| run_enhancer(in_line, stage),
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn enhance_with_priority_numbered<F, Fut>(
        &self,
        project: &str,
        cache_key: String,
        mode: &EnhancerMode,
        fallback_label: String,
        allowed_params: Vec<InferableParamSpec>,
        priority: Priority,
        force: bool,
        hard_fail: bool,
        mut in_line: Option<oneshot::Sender<()>>,
        run_enhancer: F,
    ) -> Result<EnhanceOutcome, Error>
    where
        F: FnOnce(Option<oneshot::Sender<()>>, Arc<StageControl>, u64) -> Fut,
        Fut: Future<Output = Result<EnhancerPackageReply, Error>> + Send + 'static,
    {
        if *mode == EnhancerMode::Off {
            return Ok(EnhanceOutcome::Off);
        }

        let raw_cache_key = cache_key;
        let cache_key = owned(project, &raw_cache_key);
        let reused = |hit: EnhancedResult| {
            EnhanceOutcome::Enhanced(EnhancedResult {
                reused: true,
                timing_ms: 0,
                ..hit
            })
        };

        // Join an existing in-flight call for the same cache key, or withdraw-and-reask if a
        // waiting `Priority::Batch` run is overtaken by `Normal` (Render) or `Interactive`
        // (Refresh) (`cl-1539`, `cl-1855`).
        let cancel_label = fallback_label.clone();
        let canceled_note = move || {
            format!("Prompt enhancement ({cancel_label}) was canceled; using typed prompt.")
        };
        let mut asks = Some((fallback_label, allowed_params, run_enhancer));
        let mut joined_after_withdraw = false;
        loop {
            let hit = self.cache.lock().expect("enhancer cache lock").get(&cache_key).cloned();
            if let Some(hit) = hit.filter(|_| !force) {
                self.mark_speculative_entered(project, &raw_cache_key);
                return Ok(reused(hit));
            }

            enum Action {
                Join(Shared<Rewrite>),
                Start(Shared<Rewrite>),
                YieldAndRetry,
            }

            let action = {
                let mut in_flight = self.in_flight.lock().expect("enhancer in_flight lock");
                let existing = in_flight.get(&cache_key).and_then(|entry| {
                    entry
                        .future
                        .upgrade()
                        .map(|going| (entry.priority, entry.stage.clone(), going))
                });
                match existing {
                    // Waiting Batch + higher-priority caller (Render / Refresh):
                    // atomically try to withdraw the waiting Batch run and swap in our new run.
                    Some((existing_prio, existing_stage, going))
                        if existing_prio == Priority::Batch && priority > Priority::Batch =>
                    {
                        if existing_stage.try_withdraw() {
                            in_flight.remove(&cache_key);
                            let Some((fallback_label, allowed_params, run_enhancer)) = asks.take() else {
                                return Ok(EnhanceOutcome::Canceled { note: canceled_note() });
                            };
                            let number = self.numbers.fetch_add(1, Ordering::Relaxed);
                            let stage = Arc::new(StageControl::new(false));
                            let rewrite = self.rewrite(
                                cache_key.clone(),
                                number,
                                mode.clone(),
                                fallback_label,
                                allowed_params,
                                stage.clone(),
                                run_enhancer(in_line.take(), stage.clone(), number),
                            );
                            in_flight.insert(
                                cache_key.clone(),
                                InFlightEntry {
                                    number,
                                    priority,
                                    stage,
                                    future: rewrite.downgrade().expect("not polled yet"),
                                },
                            );
                            Action::Start(rewrite)
                        } else if existing_stage.is_withdrawn() {
                            Action::YieldAndRetry
                        } else {
                            // Already computing on GPU: coalesce and wait (zero duplicate compute!).
                            drop(in_line.take());
                            Action::Join(going)
                        }
                    }
                    // Already running/queued at Normal/Interactive (or Batch joining same key):
                    // coalesce unless explicit Refresh `force` asks for a fresh non-Batch rewrite.
                    Some((_, _, going)) if !force => {
                        drop(in_line.take());
                        Action::Join(going)
                    }
                    _ => {
                        let Some((fallback_label, allowed_params, run_enhancer)) = asks.take() else {
                            return Ok(EnhanceOutcome::Canceled { note: canceled_note() });
                        };
                        let number = self.numbers.fetch_add(1, Ordering::Relaxed);
                        let stage = Arc::new(StageControl::new(false));
                        let rewrite = self.rewrite(
                            cache_key.clone(),
                            number,
                            mode.clone(),
                            fallback_label,
                            allowed_params,
                            stage.clone(),
                            run_enhancer(in_line.take(), stage.clone(), number),
                        );
                        in_flight.insert(
                            cache_key.clone(),
                            InFlightEntry {
                                number,
                                priority,
                                stage,
                                future: rewrite.downgrade().expect("not polled yet"),
                            },
                        );
                        Action::Start(rewrite)
                    }
                }
            };
            self.mark_speculative_entered(project, &raw_cache_key);
            let (rewrite, joined) = match action {
                Action::Join(r) => (r, true),
                Action::Start(r) => (r, false),
                Action::YieldAndRetry => {
                    tokio::task::yield_now().await;
                    continue;
                }
            };
            return match rewrite.await {
                Ok(done) if joined => Ok(reused(done)),
                Ok(done) => Ok(EnhanceOutcome::Enhanced(done)),
                // Our waiting Batch run was withdrawn by a Render/Refresh that immediately replaced
                // it in `in_flight` (or populated `cache`): loop once to join that single answer.
                Err(fail) if fail.error.code == WITHDRAWN => {
                    if !joined_after_withdraw {
                        joined_after_withdraw = true;
                        continue;
                    }
                    Ok(EnhanceOutcome::Canceled { note: canceled_note() })
                }
                // Made ahead, that one was put off until the Render, which this may be (cl-1754).
                Err(fail) if joined && fail.error.code == vlm::DEFERRED => continue,
                // Explicit cancel (e.g. Machine Queue Cancel or drawer Cancel): calm for
                // speculative callers, while explicit renders record the user-visible note.
                Err(fail) if fail.error.code == CANCELED => {
                    Ok(EnhanceOutcome::Canceled { note: fail.note })
                }
                // Cut off by Calcifer's stop, it's no failed rewrite: what waits for it asks again after the start (cl-1628).
                Err(fail) if hard_fail || fail.error.code == vlm::STOPPING => Err(fail.error),
                Err(fail) => Ok(EnhanceOutcome::Skipped {
                    note: fail.note,
                    no_room: ["machine_disk_full", crate::project::UNSENT].contains(&fail.error.code.as_str()),
                    refused: (fail.error.code == vlm::REFUSED).then(|| fail.error.message.clone()),
                    unsent: Some(fail.error).filter(|error| error.code == crate::project::UNSENT),
                }),
            };
        }
    }

    /// The rewrite `run_enhancer` makes, kept in the cache if it can be used. Once a newer one with its key has answered, it answers the same
    /// instead, however it ended, and keeps nothing.
    #[allow(clippy::too_many_arguments)]
    fn rewrite(
        &self,
        key: String,
        number: u64,
        mode: EnhancerMode,
        fallback_label: String,
        allowed_params: Vec<InferableParamSpec>,
        stage: Arc<StageControl>,
        run_enhancer: impl Future<Output = Result<EnhancerPackageReply, Error>> + Send + 'static,
    ) -> Shared<Rewrite> {
        let place = InFlight(self.clone(), key, number);
        let scope = crate::private_io::current();
        let stage_for_cache = stage.clone();
        let made = async move {
            let started_ms = crate::store::now_ms();
            let mut withdraw_rx = stage.subscribe_withdraw();
            let withdrawn_err = || RewriteError {
                error: Error::new(
                    Kind::Conflict,
                    WITHDRAWN,
                    "Speculative enhancement was withdrawn for a higher-priority request.",
                ),
                note: String::new(),
            };
            let reply = tokio::select! {
                biased;
                _ = withdraw_rx.wait_for(|w| *w) => return Err(withdrawn_err()),
                res = run_enhancer => res.map_err(|error| {
                    let note = if error.code == CANCELED {
                        format!(
                            "Prompt enhancement ({fallback_label}) was canceled; using typed prompt."
                        )
                    } else {
                        format!(
                            "Prompt enhancement ({fallback_label}) skipped ({}); using raw prompt.",
                            error.message
                        )
                    };
                    RewriteError { error, note }
                })?,
            };
            if stage.is_withdrawn() {
                return Err(withdrawn_err());
            }
            let timing_ms = crate::store::now_ms().saturating_sub(started_ms).max(0) as u64;
            let prompt = reply.prompt.trim().to_owned();
            if prompt.is_empty() {
                return Err(RewriteError {
                    error: Error::new(
                        Kind::Unavailable,
                        "enhance_invalid",
                        format!("Prompt enhancement ({fallback_label}) returned empty output."),
                    ),
                    note: format!(
                        "Prompt enhancement ({fallback_label}) returned empty output; using raw prompt."
                    ),
                });
            }
            let rewriter = match &mode {
                EnhancerMode::Custom(target) => target.clone(),
                _ => mode.as_str().to_owned(),
            };
            let rewriter_label = match &mode {
                EnhancerMode::Custom(_) => reply
                    .rewriter_label
                    .or(reply.rewriter)
                    .unwrap_or(fallback_label),
                _ => reply.rewriter_label.unwrap_or(fallback_label),
            };
            let mut validated_params = BTreeMap::new();
            for (k, v) in reply.params {
                if let Some(spec) = allowed_params.iter().find(|s| s.name == k)
                    && let Some(clean) = sanitize_param_value(&v, spec)
                {
                    validated_params.insert(k, clean);
                }
            }
            Ok(EnhancedResult {
                prompt,
                rewriter,
                rewriter_label,
                checkpoint: reply.checkpoint,
                reused: false,
                timing_ms,
                params: validated_params,
            })
        };
        crate::private_io::context(scope, async move {
            let InFlight(service, key, number) = &place;
            let made = made.await;
            if stage_for_cache.is_withdrawn() {
                return Err(RewriteError {
                    error: Error::new(
                        Kind::Conflict,
                        WITHDRAWN,
                        "Speculative enhancement was withdrawn for a higher-priority request.",
                    ),
                    note: String::new(),
                });
            }
            let mut cache = service.cache.lock().expect("enhancer cache lock");
            if let Some((_, newer)) = cache.entries.get(key).filter(|(by, _)| by > number) {
                return Ok(EnhancedResult { reused: true, timing_ms: 0, ..newer.clone() });
            }
            if let Ok(done) = &made {
                cache.insert(key.clone(), *number, done.clone());
            }
            made
        })
        .boxed()
        .shared()
    }

    /// Has `prompt` rewritten in a run at `place`, or by one that's under way for the same words, or as it was rewritten before.
    pub(crate) async fn enhance(
        &self,
        api: &Arc<Api>,
        prompt: PromptFor<'_>,
        place: Place,
        force: bool,
        hard_fail: bool,
    ) -> Result<EnhanceOutcome, Error> {
        match prompt.rewriting() {
            None => Ok(EnhanceOutcome::Off),
            Some(rewriting) if force => self.rewritten(api, rewriting.anew(), place, force, hard_fail).await,
            Some(rewriting) => self.rewritten(api, rewriting, place, force, hard_fail).await,
        }
    }

    /// What `rewriting` comes to ([`Self::enhance`]).
    pub(crate) async fn rewritten(
        &self,
        api: &Arc<Api>,
        rewriting: Rewriting,
        mut place: Place,
        force: bool,
        hard_fail: bool,
    ) -> Result<EnhanceOutcome, Error> {
        let Rewriting { target, mut input, cache_key, mode, label, inferable_params, model, in_form } = rewriting;
        let own = matches!(mode, EnhancerMode::Custom(_));
        let (api, project) = (api.clone(), place.project.clone().unwrap_or_default());
        let in_line = place.in_line.take();
        let priority = place.priority;
        let box_label = place.box_label.take();
        let key = owned(&project, &cache_key);
        let (runs, run_meta, by) = (self.runs.clone(), self.run_meta.clone(), key.clone());
        let meta_project = project.clone();
        let meta_label = label.clone();
        if self.refused.lock().expect("refused lock").contains(&key) {
            input.insert("seed".into(), json!(fresh_seed()));
        }
        let outcome = self
            .enhance_with_priority_numbered(
                &project,
                cache_key,
                &mode,
                label,
                inferable_params,
                priority,
                force,
                hard_fail,
                in_line,
                |in_line, stage, number| async move {
                    if own {
                        without_unknown_seed(&api, &place, &target, &mut input).await;
                    }
                    let stage_for_meta = stage.clone();
                    let began: Option<Box<dyn FnOnce(&crate::RunId) + Send + Sync>> =
                        Some(Box::new(move |run| {
                            let mut runs = runs.lock().expect("enhancer runs lock");
                            if runs.get(&by).is_none_or(|(newer, _)| *newer < number) {
                                runs.insert(by.clone(), (number, run.clone()));
                            }
                            drop(runs);
                            let (box_id, box_name, generation) = match box_label {
                                Some(b) => (b.box_id, b.box_name, b.generation),
                                None => (String::new(), String::new(), None),
                            };
                            run_meta.lock().expect("enhancer run_meta lock").insert(
                                run.clone(),
                                RunMeta {
                                    key: by,
                                    number,
                                    project_id: meta_project,
                                    box_id,
                                    box_name,
                                    rewriter_label: meta_label,
                                    generation,
                                    stage: stage_for_meta,
                                },
                            );
                        }));
                    EnhancerPackageReply::from_result_value(
                        &vlm::run_json_call(
                            &api,
                            Place {
                                queue_when_busy: place.queue_when_busy
                                    || priority == Priority::Batch,
                                in_line,
                                began,
                                stage: Some(stage),
                                ..place
                            },
                            &target,
                            input,
                        )
                        .await?,
                    )
                },
            )
            .await?;
        let EnhanceOutcome::Skipped { refused: Some(why), no_room, unsent, .. } = outcome else {
            if matches!(outcome, EnhanceOutcome::Enhanced(_)) {
                self.refused.lock().expect("refused lock").remove(&key);
            }
            return Ok(outcome);
        };
        self.refused.lock().expect("refused lock").insert(key);
        let headline = format!("The prompt couldn't be rewritten for {}", if model.is_empty() { "its model" } else { &model });
        Ok(match in_form {
            true => EnhanceOutcome::Unwritten(Error::new(Kind::Validation, UNWRITTEN, format!("{headline}.")).remedy(why)),
            false => EnhanceOutcome::Skipped { note: format!("{headline}, so it goes as you wrote it. {why}"), no_room, unsent, refused: Some(why) },
        })
    }
}

/// A person's own rewriter that doesn't declare `seed` isn't sent it, as it would refuse the whole call: that came after the first such
/// rewriters (cl-1740). If its package can't be read here, the call itself says why.
async fn without_unknown_seed(api: &Arc<Api>, place: &Place, target: &str, input: &mut Map<String, Value>) {
    let on = place.on.first().cloned().unwrap_or_else(|| On::Machine("local".into()));
    let Ok(package) = crate::project::host::Host::new(api).read_published(&place.hub, target, &on).await else { return };
    let function = target.split('@').next().and_then(|target| target.rsplit('/').next()).unwrap_or_default();
    let interface = Interface::parse(package.document()).ok();
    let Some(callable) = interface.as_ref().and_then(|interface| interface.callables.iter().find(|callable| callable.name == function)) else { return };
    if !callable.request.open && !callable.has_field("seed") {
        input.remove("seed");
    }
}

impl PromptFor<'_> {
    /// The configured composable enhancer package's call for this prompt (default `_/prompt-enhancer/enhance`, or any custom
    /// `<org>/<pkg>/<fn>` `.wasm` package). None: it isn't rewritten.
    pub(crate) fn rewriting(&self) -> Option<Rewriting> {
        if self.mode == EnhancerMode::Off
            || self.canonical.prompt.trim().is_empty()
            || !self.callable.allows_prompt_enhancement()
            || self.callable.no_enhance
            || is_non_enhanced_package(self.package)
        {
            return None;
        }
        let mode = effective_enhancer_mode(&self.mode, self.package, self.interface, self.entrypoint);
        let enhancer_target = mode.target()?.to_owned();
        let pkg_mode = mode.package_mode().unwrap_or("qwen4");

        // Resolve guide for the target model:
        // - Third-party `.wasm` enhancers (`EnhancerMode::Custom`) do not embed `cozy-model-catalog`,
        //   so always forward the full resolved `PROMPT_GUIDE.md` (TensorHub override or built-in).
        // - Built-in `_/prompt-enhancer/enhance` embeds the catalog, so only forward an override
        //   when TensorHub overrides the built-in guide or the target is a non-built-in model.
        let guide_override = resolve_guide_for_mode(&mode, self.package, self.interface);
        let guide_sig = guide_override
            .as_deref()
            .map(guide_sha256)
            .or_else(|| resolve_prompt_guide(self.package, self.interface).map(|g| guide_sha256(&g)))
            .unwrap_or_default();

        // Forward any user-overridden official upsampler slot ref / LoRA from `self.made` when in
        // `Official` mode; defaults are resolved declaratively inside `_/prompt-enhancer/enhance`.
        let has_images = self
            .canonical
            .media
            .iter()
            .any(|m| m.kind.eq_ignore_ascii_case("image") && m.asset.starts_with("sha256:"));
        // The official one's checkpoint is sent by its name, and by the part of it that's read, chosen or not: its machine would find
        // the same, and a quote reads it here.
        let (checkpoint_override, official_checkpoint, loras_override, official_label) =
            if mode == EnhancerMode::Official
                && let Some(cfg) = ::api::calcifer::tool::resolve_native_rewriter_config(self.package, self.interface, self.entrypoint)
            {
                let slots = || cfg.slots_for(has_images).iter().filter_map(|leaf| self.callable.models.iter().find(|slot| slot.param.eq_ignore_ascii_case(leaf)));
                let of = |checkpoint: &str, slot: &::api::interface::Slot| ::api::model_ref::with_components(checkpoint, &slot.components);
                let ckpt_ov = slots().find_map(|slot| Some(of(&slot_override_ref(self.made, &slot.param)?, slot)));
                let label = if cfg.label.trim().is_empty() {
                    "Official".to_owned()
                } else {
                    cfg.label.clone()
                };
                let own = slots().find_map(|slot| Some(of(slot.default.as_deref().map(str::trim).filter(|model| !model.is_empty())?, slot)));
                (ckpt_ov, own, Vec::new(), Some(label))
            } else {
                (None, None, Vec::new(), None)
            };

        let explicit_owned;
        let explicit_fields = match self.explicit_fields {
            Some(set) => set,
            None => {
                explicit_owned = collect_explicit_fields(self.explicit_inputs);
                &explicit_owned
            }
        };
        let inferable_params =
            collect_inferable_params(self.callable, self.explicit_inputs, explicit_fields);
        let inferable_sig = serde_json::to_string(&inferable_params).unwrap_or_default();

        let cache_sig = guide_sha256(&format!(
            "{enhancer_target}|{guide_sig}|{}|{}|{inferable_sig}",
            checkpoint_override.as_deref().unwrap_or(""),
            loras_override.join(",")
        ));
        let cache_key = self
            .canonical
            .cache_key(self.model_target, &mode, &cache_sig);

        let label = official_label.unwrap_or_else(|| mode.label().to_owned());
        let target_model = format!(
            "{}/{}",
            self.package.trim().strip_prefix("_/").unwrap_or(self.package.trim()),
            self.entrypoint
        );
        let input = build_enhancer_input(
            self.canonical,
            pkg_mode,
            &target_model,
            guide_override,
            checkpoint_override.or(official_checkpoint),
            loras_override,
            &inferable_params,
        );
        let builtin = ::api::builtins::find(self.package);
        Some(Rewriting {
            target: enhancer_target,
            input,
            cache_key,
            mode,
            label,
            inferable_params,
            model: builtin.as_ref().map_or_else(|| self.package.to_owned(), |builtin| builtin.title()),
            in_form: builtin.and_then(|builtin| builtin.spec.prompting.form).is_some_and(|form| form.is_all_it_reads()),
        })
    }
}

/// Builds the typed wire payload accepted by `_/prompt-enhancer/enhance` and any compatible
/// drop-in `.wasm` prompt-enhancer package.
pub(crate) fn build_enhancer_input(
    canonical: &CanonicalPrompt,
    mode: &str,
    target_model: &str,
    guide_override: Option<String>,
    checkpoint_override: Option<String>,
    loras_override: Vec<String>,
    inferable_params: &[InferableParamSpec],
) -> Map<String, Value> {
    let mut input = Map::new();
    input.insert("prompt".into(), Value::String(canonical.prompt.clone()));
    if !canonical.media.is_empty() {
        input.insert(
            "media".into(),
            serde_json::to_value(&canonical.media).unwrap_or_else(|_| json!([])),
        );
    }
    let image_digests: Vec<Value> = canonical
        .media
        .iter()
        .filter(|m| m.kind.eq_ignore_ascii_case("image") && m.asset.starts_with("sha256:"))
        .map(|m| Value::String(m.asset.clone()))
        .collect();
    if !image_digests.is_empty() {
        input.insert("images".into(), Value::Array(image_digests));
    }
    input.insert("mode".into(), Value::String(mode.to_owned()));
    if !target_model.trim().is_empty() {
        input.insert("target_model".into(), Value::String(target_model.to_owned()));
    }
    if let Some(guide) = guide_override.filter(|g| !g.trim().is_empty()) {
        input.insert("guide".into(), Value::String(guide));
    }
    if let Some(ar) = canonical
        .aspect_ratio
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        input.insert("aspect_ratio".into(), Value::String(ar.to_owned()));
    }
    if let Some(neg) = canonical
        .negative_prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        input.insert("negative_prompt".into(), Value::String(neg.to_owned()));
    }
    if let Some(edit_mode) = canonical
        .edit_mode
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        input.insert("edit_mode".into(), Value::String(edit_mode.to_owned()));
    }
    if let Some(duration_s) = canonical
        .duration_s
        .filter(|d| d.is_finite() && *d > 0.0)
    {
        input.insert("duration_s".into(), json!(duration_s));
    }
    if let Some(generate_audio) = canonical.generate_audio {
        input.insert("generate_audio".into(), Value::Bool(generate_audio));
    }
    if let Some(hear_source_audio) = canonical.hear_source_audio {
        input.insert("hear_source_audio".into(), Value::Bool(hear_source_audio));
    }
    if let Some(ckpt) = checkpoint_override.filter(|s| !s.trim().is_empty()) {
        input.insert("checkpoint".into(), Value::String(ckpt));
    }
    if !loras_override.is_empty() {
        input.insert(
            "loras".into(),
            Value::Array(loras_override.into_iter().map(Value::String).collect()),
        );
    }
    if !inferable_params.is_empty() {
        let items: Vec<Value> = inferable_params
            .iter()
            .filter_map(|p| serde_json::to_value(p).ok())
            .collect();
        if !items.is_empty() {
            input.insert("inferable_params".into(), Value::Array(items));
        }
    }
    input
}

/// Returns the Markdown guide forwarded to the enhancer package for `mode`:
/// - For external `.wasm` drop-in enhancers (`EnhancerMode::Custom`), always resolves the full
///   `PROMPT_GUIDE.md` (TensorHub override or built-in catalog guide) because third-party packages
///   do not embed `cozy-model-catalog`.
/// - For built-in `_/prompt-enhancer/enhance`, only forwards a TensorHub override or non-built-in
///   guide so built-in models resolve directly from the package's embedded catalog.
fn resolve_guide_for_mode(
    mode: &EnhancerMode,
    package: &str,
    interface: Option<&Interface>,
) -> Option<String> {
    if matches!(mode, EnhancerMode::Custom(_)) {
        return resolve_prompt_guide(package, interface);
    }
    resolve_guide_override(package, interface)
}

/// Returns an explicit Markdown guide override only when the loaded interface overrides a built-in
/// `PROMPT_GUIDE.md` (e.g. from TensorHub) or belongs to a non-built-in package. Built-in models
/// without an override let `_/prompt-enhancer/enhance` resolve their catalog `PROMPT_GUIDE.md`.
fn resolve_guide_override(package: &str, interface: Option<&Interface>) -> Option<String> {
    let iface = interface?;
    if let Some(guide) = iface
        .prompt_guide
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let builtin_guide = ::api::builtins::find(package)
            .and_then(|b| b.spec.prompt_guide)
            .map(str::trim);
        if builtin_guide != Some(guide) {
            return Some(guide.to_owned());
        }
        return None;
    }
    if ::api::builtins::find(package).is_none() {
        return resolve_prompt_guide(package, Some(iface));
    }
    None
}

/// Returns `true` for Workflow (1) blank-prompt single-image outpaints (`cr-584`): e.g. a box
/// whose prompt is only `<edit:hold>` / `<image1>` / `<Picture 1>` with an outpainting
/// `edit_frame`. Skipping prompt enhancement prevents the default rewriter from expanding a
/// blank pure-outpaint request into prose that would flip runtime `is_blank_edit_prompt` to
/// `false`.
fn is_blank_single_image_outpaint(
    edit_frame_val: Option<&Value>,
    prompt_text: &str,
    media: &[CanonicalMedia],
) -> bool {
    let Some(ef_val) = edit_frame_val else {
        return false;
    };
    let Ok(Some(ef)) = strassen_media::edit_frame::EditFrame::from_value(ef_val) else {
        return false;
    };
    ef.has_outpaint()
        && media.len() == 1
        && media[0].kind.eq_ignore_ascii_case("image")
        && strassen_media::edit_frame::is_blank_edit_prompt(prompt_text)
}

fn resolve_canonical_duration_s(
    callable: &Callable,
    primary: &Map<String, Value>,
    fallback: Option<&Map<String, Value>>,
) -> Option<f64> {
    let extract = |map: &Map<String, Value>| {
        ["duration_s", "duration"]
            .into_iter()
            .find_map(|k| map.get(k).and_then(Value::as_f64).filter(|d| d.is_finite() && *d > 0.0))
    };
    extract(primary)
        .or_else(|| fallback.and_then(extract))
        .or_else(|| {
            callable
                .request
                .fields
                .iter()
                .find(|f| f.name == "duration_s" || f.name == "duration")
                .and_then(|f| f.default.as_ref())
                .and_then(Value::as_f64)
                .filter(|d| d.is_finite() && *d > 0.0)
        })
}

fn resolve_canonical_bool(
    callable: &Callable,
    name: &str,
    primary: &Map<String, Value>,
    fallback: Option<&Map<String, Value>>,
) -> Option<bool> {
    primary
        .get(name)
        .and_then(Value::as_bool)
        .or_else(|| fallback.and_then(|m| m.get(name)).and_then(Value::as_bool))
        .or_else(|| {
            callable
                .request
                .fields
                .iter()
                .find(|f| f.name == name)
                .and_then(|f| f.default.as_ref())
                .and_then(Value::as_bool)
        })
}

/// Layer 1: Deterministically compiles a project box's Cozy canvas prompt (`<Edit:Photo>`,
/// `<Woman1>`, `<text_box>`) into a project-agnostic [`CanonicalPrompt`] using `project::binder`
/// and the target model manifest's declared reference label format.
pub(crate) fn compile_project_prompt(
    call: &binder::Call<'_>,
) -> Result<Option<CanonicalPrompt>, Error> {
    if binder::primary_prompt_field(call.callable).is_none() {
        return Ok(None);
    }
    let mut raw_call = *call;
    raw_call.enhanced = None;
    let bound = binder::bind(&raw_call)?;
    // A trimmed plate isn't cut yet, so its clip and range say which it is.
    let plate = file_at(&bound.payload, "plate").and_then(|file| match file.strip_prefix(binder::CUT) {
        Some(n) => bound.cuts.get(n.parse::<usize>().ok()?).map(|cut| format!("{} {}", cut.source, cut.range)),
        None => file.starts_with("sha256:").then(|| file.to_owned()),
    });
    let edits = plate.map(|plate| ("video", plate));
    Ok(canonical(call.callable, &bound.payload, call.fields, edits))
}

/// Compiles an already-bound `cozy run` request payload into a [`CanonicalPrompt`] for direct CLI
/// / HTTP prompt enhancement (`cl-1496`).
pub(crate) fn compile_bound_prompt(
    callable: &Callable,
    payload: &Map<String, Value>,
) -> Option<CanonicalPrompt> {
    let references = payload.get(binder::primary_prompt_field(callable)?).map(needs::labels::references).unwrap_or_default();
    let given = |asset: &str, role: Option<&str>| references.iter().any(|one| {
        one.get("file").and_then(Value::as_str) == Some(asset) && role.is_none_or(|role| one.get("role").and_then(Value::as_str) == Some(role))
    });
    let held = |at| file_at(payload, at).filter(|file| file.starts_with("sha256:"));
    // The picture an upscale or an image-to-image starts from is shown to the rewriter as well, which the words may not say.
    let edits = held("plate").filter(|plate| !given(plate, Some("edit"))).map(|plate| ("video", plate.to_owned()))
        .or_else(|| held("image").filter(|image| !given(image, None)).map(|image| ("image", image.to_owned())));
    let mut prompt = canonical(callable, payload, payload, edits)?;
    prompt.edit_mode = words_of(payload.get("edit"));
    Some(prompt)
}

/// The file `payload` gives at `at`, alone or with others beside it.
fn file_at<'a>(payload: &'a Map<String, Value>, at: &str) -> Option<&'a str> {
    let given = payload.get(at)?;
    given.as_str().or_else(|| given.get("file")?.as_str())
}

fn words_of(value: Option<&Value>) -> Option<String> {
    value?.as_str().map(str::trim).filter(|words| !words.is_empty()).map(str::to_owned)
}

/// What a rewriter is told of a bound call, the same for a box and for `cozy run` (cl-1804). `fields` is what was asked, for what
/// `payload` leaves out; `edits`, the kind and file of what it works on, where that isn't in the prompt.
fn canonical(
    callable: &Callable,
    payload: &Map<String, Value>,
    fields: &Map<String, Value>,
    edits: Option<(&str, String)>,
) -> Option<CanonicalPrompt> {
    let primary_field = binder::primary_prompt_field(callable)?;
    let written = payload.get(primary_field)?;
    let prompt = written.as_str().or_else(|| written.get("text")?.as_str())?.trim();
    if prompt.is_empty() {
        return None;
    }
    let mut request = fields.clone();
    request.extend(payload.iter().map(|(at, value)| (at.clone(), value.clone())));
    let request = Value::Object(request);
    let spec = callable.request.fields.iter().find(|field| field.name == primary_field).and_then(|field| match field.ty.plain() {
        Type::Prompt(spec) => Some(spec),
        _ => None,
    });
    let references = needs::labels::references(written);
    let mut media: Vec<CanonicalMedia> = references.iter().enumerate().map(|(idx, one)| {
        let said = |at: &str| one.get(at).and_then(Value::as_str);
        let key = said("key").unwrap_or_default();
        let label = match spec {
            Some(spec) => needs::labels::render(spec, &callable.request, &request, &references, idx, key, false),
            None if key.is_empty() => String::new(),
            None => format!("<{key}>"),
        };
        CanonicalMedia {
            slot: idx + 1,
            role: said("role").unwrap_or("reference").to_owned(),
            kind: said("type").unwrap_or("image").to_owned(),
            label,
            asset: said("file").unwrap_or_default().to_owned(),
            description: words_of(one.get("description")),
        }
    }).collect();
    let unnamed = |role: &str, kind: &str, asset: String| CanonicalMedia {
        slot: 1, role: role.to_owned(), kind: kind.to_owned(), label: String::new(), asset, description: None,
    };
    // What it edits is bound apart from the prompt's mentions. The rewriter hears its role and which it is, without a label its words
    // could take for one of theirs. Only images are attached to the vision model.
    let edit_mode = edits.as_ref().and_then(|_| request.get("edit")?.as_str().map(str::to_owned));
    if let Some((kind, asset)) = edits {
        media.insert(0, unnamed("edit", kind, asset));
    }
    // The frames it starts from or ends at, likewise.
    for role in ["first_frame", "last_frame"] {
        if let Some(asset) = file_at(payload, role).filter(|file| file.starts_with("sha256:"))
            && !media.iter().any(|one| one.asset == asset && one.role == role)
        {
            media.push(unnamed(role, "image", asset.to_owned()));
        }
    }
    media.iter_mut().enumerate().for_each(|(at, one)| one.slot = at + 1);
    // What binding made of a field counts, also when nothing is left of it.
    let bound = |at: &str| payload.get(at).or_else(|| fields.get(at));
    if is_blank_single_image_outpaint(bound("edit_frame"), prompt, &media) {
        return None;
    }
    Some(CanonicalPrompt {
        prompt: prompt.to_owned(),
        edit_mode,
        negative_prompt: words_of(bound("negative_prompt")),
        aspect_ratio: words_of(bound("aspect_ratio")),
        duration_s: resolve_canonical_duration_s(callable, payload, Some(fields)),
        generate_audio: resolve_canonical_bool(callable, "generate_audio", payload, Some(fields)),
        hear_source_audio: resolve_canonical_bool(callable, "hear_source_audio", payload, Some(fields)),
        media,
    })
}

/// Writes an enhanced prompt back into the bound payload of a `cozy run`, whose prompt is `primary_field`, preserving any
/// structured `Prompt` object's `references` array cleanly.
pub(crate) fn apply_enhanced_prompt_to_payload(
    primary_field: &str,
    payload: &mut Map<String, Value>,
    enhanced_prompt: &str,
) -> bool {
    match payload.get_mut(primary_field) {
        Some(Value::Object(obj)) => {
            obj.insert("text".into(), Value::String(enhanced_prompt.to_owned()));
            true
        }
        Some(Value::String(s)) => {
            *s = enhanced_prompt.to_owned();
            true
        }
        _ => false,
    }
}

/// Applies validated inferred parameters returned by `_/prompt-enhancer/enhance` onto a direct
/// `cozy run` payload, strictly honoring `explicit_fields` precedence and `allowed_specs`
/// allowlisting (`xs-291`). Returns the exact map of applied parameters for provenance recording.
pub(crate) fn apply_inferred_params_to_payload(
    payload: &mut Map<String, Value>,
    inferred: &BTreeMap<String, Value>,
    allowed_specs: &[InferableParamSpec],
    explicit_fields: &BTreeSet<String>,
) -> BTreeMap<String, Value> {
    let has_edit_frame = explicit_fields.contains("edit_frame")
        || payload.get("edit_frame").is_some_and(|v| !v.is_null());
    let mut applied = BTreeMap::new();
    for (key, raw_val) in inferred {
        if explicit_fields.contains(key) || (key == "aspect_ratio" && has_edit_frame) {
            continue;
        }
        let Some(spec) = allowed_specs.iter().find(|s| s.name == *key) else {
            continue;
        };
        let Some(clean) = sanitize_param_value(raw_val, spec) else {
            continue;
        };
        if !payload.get(key).is_some_and(|v| !v.is_null()) {
            payload.insert(key.clone(), clean.clone());
            applied.insert(key.clone(), clean);
        }
    }
    applied
}

/// The words `payload` holds in `field`, whether that's plain text or a prompt.
fn words_in<'a>(payload: &'a Map<String, Value>, field: &str) -> &'a str {
    let held = payload.get(field);
    held.and_then(Value::as_str).or_else(|| held?.get("text")?.as_str()).unwrap_or_default()
}

/// The words of `typed` that `sent` holds others for, by field: what a run asked again starts from (cl-1648).
pub(crate) fn typed_words(typed: &Map<String, Value>, sent: &Map<String, Value>) -> std::collections::BTreeMap<String, String> {
    (sent.keys().map(|field| (field, words_in(typed, field))))
        .filter(|&(field, words)| words != words_in(sent, field))
        .map(|(field, words)| (field.clone(), words.to_owned()))
        .collect()
}

fn slot_override_ref(made: &Map<String, Value>, slot_leaf: &str) -> Option<String> {
    let models = made.get("models")?.as_object()?;
    for (k, v) in models {
        if ::api::model_ref::slot_leaf(k).eq_ignore_ascii_case(slot_leaf) {
            let raw = v
                .as_str()
                .or_else(|| v.get("ref").and_then(Value::as_str))
                .map(str::trim)
                .filter(|s| !s.is_empty());
            if let Some(found) = raw {
                return Some(found.to_owned());
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    /// What a waiting render needs right after its room is there, and isn't offered for removal (cl-1762).
    #[test]
    fn a_renders_rewriter_is_known_before_its_prompt_is() {
        let qwen4 = vec!["openuncensored/qwen4-35b-a3b-uncensored".to_owned()];
        assert_eq!(rewriters(&EnhancerMode::Qwen4, "flux.3-klein/image"), qwen4);
        assert_eq!(rewriters(&EnhancerMode::Official, "qwen-image-2/image@0.1.0"), ["darrellbest/qwen-image-2.1-pe-i2i-abliterated", "pottokao/qwen-image-2.1-pe-t2i-abliterated"]);
        assert_eq!(rewriters(&EnhancerMode::Off, "flux.3-klein/image"), Vec::<String>::new());
        assert_eq!(rewriters(&EnhancerMode::Qwen4, "qwen4/ask"), Vec::<String>::new());
    }

    fn sample_canonical() -> CanonicalPrompt {
        CanonicalPrompt {
            prompt: "Edit <Picture 1> swap person-1 with <Picture 2> and person-2 with <Picture 3>"
                .into(),
            media: vec![
                CanonicalMedia {
                    slot: 1,
                    role: "edit".into(),
                    kind: "image".into(),
                    label: "<Picture 1>".into(),
                    asset: "sha256:1111".into(),
                    description: None,
                },
                CanonicalMedia {
                    slot: 2,
                    role: "reference".into(),
                    kind: "image".into(),
                    label: "<Picture 2>".into(),
                    asset: "sha256:2222".into(),
                    description: None,
                },
                CanonicalMedia {
                    slot: 3,
                    role: "reference".into(),
                    kind: "image".into(),
                    label: "<Picture 3>".into(),
                    asset: "sha256:3333".into(),
                    description: None,
                },
            ],
            negative_prompt: None,
            edit_mode: None,
            aspect_ratio: Some("16:9".into()),
            duration_s: None,
            generate_audio: None,
            hear_source_audio: None,
        }
    }

    #[tokio::test]
    async fn memoization_hits_on_repeat_and_invalidates_on_prompt_media_model_or_mode_change() {
        async fn run(
            svc: &EnhancerService,
            c: &CanonicalPrompt,
            target: &str,
            mode: &EnhancerMode,
            guide: &str,
            calls: &Arc<AtomicUsize>,
        ) -> EnhanceOutcome {
            let calls = calls.clone();
            let key = c.cache_key(target, mode, guide);
            svc.enhance_with(
                key,
                mode,
                mode.label().to_owned(),
                false,
                false,
                || async move {
                    let n = calls.fetch_add(1, Ordering::SeqCst) + 1;
                    Ok(EnhancerPackageReply {
                        prompt: format!(
                            "The photo in <Picture 1> with <Picture 2> and <Picture 3> (pass {n})."
                        ),
                        rewriter: Some("qwen4".into()),
                        rewriter_label: Some("Qwen-4".into()),
                        checkpoint: "openuncensored/qwen4-35b-a3b-uncensored@0.4.0-rc.1".into(),
                        params: BTreeMap::new(),
                    })
                },
            )
            .await
            .unwrap()
        }

        let svc = EnhancerService::default();
        let canonical = sample_canonical();
        let guide = guide_sha256("# Guide v1");
        let calls = Arc::new(AtomicUsize::new(0));

        let first = run(
            &svc,
            &canonical,
            "minimax-h3-image/generate",
            &EnhancerMode::Qwen4,
            &guide,
            &calls,
        )
        .await;
        let second = run(
            &svc,
            &canonical,
            "minimax-h3-image/generate",
            &EnhancerMode::Qwen4,
            &guide,
            &calls,
        )
        .await;
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        match (&first, &second) {
            (EnhanceOutcome::Enhanced(a), EnhanceOutcome::Enhanced(b)) => {
                assert!(!a.reused);
                assert!(b.reused);
                assert_eq!(b.timing_ms, 0);
                assert_eq!(a.prompt, b.prompt);
            }
            other => panic!("expected Enhanced hit, got {other:?}"),
        }

        let mut changed_prompt = canonical.clone();
        changed_prompt.prompt.push_str(" in rain");
        let _ = run(
            &svc,
            &changed_prompt,
            "minimax-h3-image/generate",
            &EnhancerMode::Qwen4,
            &guide,
            &calls,
        )
        .await;
        assert_eq!(calls.load(Ordering::SeqCst), 2);

        let mut changed_media = canonical.clone();
        changed_media.media[0].asset = "sha256:9999".into();
        let _ = run(
            &svc,
            &changed_media,
            "minimax-h3-image/generate",
            &EnhancerMode::Qwen4,
            &guide,
            &calls,
        )
        .await;
        assert_eq!(calls.load(Ordering::SeqCst), 3);

        let _ = run(
            &svc,
            &canonical,
            "p-h3-image/generate",
            &EnhancerMode::Qwen4,
            &guide,
            &calls,
        )
        .await;
        assert_eq!(calls.load(Ordering::SeqCst), 4);

        let _ = run(
            &svc,
            &canonical,
            "minimax-h3-image/generate",
            &EnhancerMode::Official,
            &guide,
            &calls,
        )
        .await;
        assert_eq!(calls.load(Ordering::SeqCst), 5);

        let custom = EnhancerMode::Custom("acme/custom-enhancer/enhance".into());
        let custom_out = run(
            &svc,
            &canonical,
            "minimax-h3-image/generate",
            &custom,
            &guide,
            &calls,
        )
        .await;
        assert_eq!(calls.load(Ordering::SeqCst), 6);
        assert!(matches!(
            custom_out,
            EnhanceOutcome::Enhanced(ref res) if res.rewriter == "acme/custom-enhancer/enhance"
        ));

        let off = run(
            &svc,
            &canonical,
            "minimax-h3-image/generate",
            &EnhancerMode::Off,
            &guide,
            &calls,
        )
        .await;
        assert_eq!(off, EnhanceOutcome::Off);
        assert_eq!(calls.load(Ordering::SeqCst), 6);
    }

    #[tokio::test]
    async fn graceful_fallback_skips_cleanly_when_enhancer_unavailable_or_empty() {
        let svc = EnhancerService::default();
        let canonical = sample_canonical();
        let key = canonical.cache_key("minimax-h3-image/generate", &EnhancerMode::Qwen4, "g");

        let skipped = svc
            .enhance_with(
                key.clone(),
                &EnhancerMode::Qwen4,
                "Qwen-4".into(),
                false,
                false,
                || async {
                    Err(Error::new(
                        Kind::Unavailable,
                        "no_machine",
                        "no GPU machine available for prompt-enhancer/enhance",
                    ))
                },
            )
            .await
            .expect("soft fallback must not error");
        match skipped {
            EnhanceOutcome::Skipped { note, .. } => {
                assert!(note.contains("skipped"));
                assert!(note.contains("using raw prompt"));
            }
            other => panic!("expected Skipped, got {other:?}"),
        }

        // Cut off by Calcifer's stop, it isn't skipped (cl-1628).
        let stopped = svc
            .enhance_with(key.clone(), &EnhancerMode::Qwen4, "Qwen-4".into(), false, false, || async {
                Err(Error::new(Kind::Unavailable, vlm::STOPPING, "Calcifer is stopping."))
            })
            .await;
        assert_eq!(stopped.unwrap_err().code, vlm::STOPPING);

        // Empty output from a custom package also falls back softly.
        let empty = svc
            .enhance_with(
                key.clone(),
                &EnhancerMode::Qwen4,
                "Qwen-4".into(),
                false,
                false,
                || async {
                    Ok(EnhancerPackageReply {
                        prompt: "   ".into(),
                        rewriter: None,
                        rewriter_label: None,
                        checkpoint: String::new(),
                        params: BTreeMap::new(),
                    })
                },
            )
            .await
            .expect("empty output must fall back softly");
        assert!(matches!(empty, EnhanceOutcome::Skipped { .. }));

        // Subsequent healthy call succeeds cleanly because failed attempts were not cached.
        let ok = svc
            .enhance_with(
                key,
                &EnhancerMode::Qwen4,
                "Qwen-4".into(),
                false,
                false,
                || async {
                    Ok(EnhancerPackageReply {
                        prompt: "Edit <Picture 1> with <Picture 2> and <Picture 3>.".into(),
                        rewriter: Some("qwen4".into()),
                        rewriter_label: Some("Qwen-4".into()),
                        checkpoint: "ckpt".into(),
                        params: BTreeMap::new(),
                    })
                },
            )
            .await
            .unwrap();
        assert!(matches!(ok, EnhanceOutcome::Enhanced(_)));
    }

    /// A Render meets the rewrite made ahead of it while that is still being placed. Put off until the Render, it's that one's to ask for;
    /// failed for any other reason, both have failed.
    #[tokio::test]
    async fn who_joined_a_rewrite_that_was_put_off_asks_for_itself() {
        for (code, asked) in [(vlm::DEFERRED, true), ("machine_lost", false)] {
            let svc = EnhancerService::default();
            let key = sample_canonical().cache_key("minimax-h3-image/generate", &EnhancerMode::Qwen4, "g");
            let gate = Arc::new(tokio::sync::Notify::new());
            let held = gate.clone();
            let mut ahead = Box::pin(svc.enhance_with(key.clone(), &EnhancerMode::Qwen4, "Qwen-4".into(), false, false, || async move {
                held.notified().await;
                Err(Error::new(Kind::Unavailable, code, "not now"))
            }));
            assert!((&mut ahead).now_or_never().is_none());
            let mut render = Box::pin(svc.enhance_with(key, &EnhancerMode::Qwen4, "Qwen-4".into(), false, false, || async {
                Ok(EnhancerPackageReply { prompt: "Rewritten.".into(), rewriter: None, rewriter_label: None, checkpoint: "ckpt".into(), params: BTreeMap::new() })
            }));
            assert!((&mut render).now_or_never().is_none());
            gate.notify_one();
            let (ahead, render) = tokio::join!(ahead, render);
            assert!(matches!(ahead.unwrap(), EnhanceOutcome::Skipped { .. }));
            match render.unwrap() {
                EnhanceOutcome::Enhanced(done) if asked => assert!(done.prompt == "Rewritten." && !done.reused),
                EnhanceOutcome::Skipped { .. } if !asked => {}
                other => panic!("{code}: {other:?}"),
            }
        }
    }

    #[tokio::test]
    async fn concurrent_in_flight_calls_coalesce_to_one_enhancer_invocation() {
        let svc = Arc::new(EnhancerService::default());
        let canonical = sample_canonical();
        let key = canonical.cache_key("minimax-h3-image/generate", &EnhancerMode::Qwen4, "g");
        let calls = Arc::new(AtomicUsize::new(0));
        let gate = Arc::new(tokio::sync::Notify::new());
        let started = Arc::new(tokio::sync::Notify::new());

        let svc1 = svc.clone();
        let k1 = key.clone();
        let calls1 = calls.clone();
        let gate1 = gate.clone();
        let started1 = started.clone();
        let first = tokio::spawn(async move {
            svc1.enhance_with(
                k1,
                &EnhancerMode::Qwen4,
                "Qwen-4".into(),
                false,
                false,
                || async move {
                    calls1.fetch_add(1, Ordering::SeqCst);
                    started1.notify_one();
                    gate1.notified().await;
                    Ok(EnhancerPackageReply {
                        prompt: "Edit <Picture 1> with <Picture 2> and <Picture 3>.".into(),
                        rewriter: Some("qwen4".into()),
                        rewriter_label: Some("Qwen-4".into()),
                        checkpoint: "ckpt".into(),
                        params: BTreeMap::new(),
                    })
                },
            )
            .await
            .unwrap()
        });

        started.notified().await;

        let svc2 = svc.clone();
        let calls2 = calls.clone();
        let second = tokio::spawn(async move {
            svc2.enhance_with(
                key,
                &EnhancerMode::Qwen4,
                "Qwen-4".into(),
                false,
                false,
                || async move {
                    calls2.fetch_add(1, Ordering::SeqCst);
                    Ok(EnhancerPackageReply {
                        prompt: "should never execute".into(),
                        rewriter: None,
                        rewriter_label: None,
                        checkpoint: String::new(),
                        params: BTreeMap::new(),
                    })
                },
            )
            .await
            .unwrap()
        });

        tokio::task::yield_now().await;
        gate.notify_one();

        let (r1, r2) = tokio::join!(first, second);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        match (r1.unwrap(), r2.unwrap()) {
            (EnhanceOutcome::Enhanced(a), EnhanceOutcome::Enhanced(b)) => {
                assert_eq!(a.prompt, b.prompt);
                assert!(!a.reused && b.reused);
            }
            other => panic!("expected both callers to receive Enhanced, got {other:?}"),
        }
    }

    /// Two boxes wait for one rewrite: it lasts as long as one of them does, and no longer.
    #[tokio::test]
    async fn a_shared_rewrite_lasts_while_one_waits_for_it() {
        let svc = EnhancerService::default();
        let (calls, gate) = (Arc::new(AtomicUsize::new(0)), Arc::new(tokio::sync::Notify::new()));
        let asks = || {
            let (calls, gate) = (calls.clone(), gate.clone());
            svc.enhance_with("key".into(), &EnhancerMode::Qwen4, "Qwen-4".into(), false, false, || async move {
                calls.fetch_add(1, Ordering::SeqCst);
                gate.notified().await;
                Ok(EnhancerPackageReply {
                    prompt: "Edit <Picture 1> with <Picture 2> and <Picture 3>.".to_owned(),
                    rewriter: Some("qwen4".into()),
                    rewriter_label: Some("Qwen-4".into()),
                    checkpoint: "ckpt".into(),
                    params: BTreeMap::new(),
                })
            })
        };
        for both_leave in [true, false] {
            let (mut first, mut second) = (Box::pin(asks()), Box::pin(asks()));
            assert!((&mut first).now_or_never().is_none() && (&mut second).now_or_never().is_none());
            drop(first);
            if both_leave {
                drop(second);
                assert_eq!(Arc::strong_count(&gate), 1, "dropped, as its run is canceled");
            } else {
                gate.notify_one();
                assert!(matches!(second.await.unwrap(), EnhanceOutcome::Enhanced(rewritten) if rewritten.reused));
            }
        }
        assert_eq!(calls.load(Ordering::SeqCst), 2, "one for each two");
    }

    #[test]
    fn official_mode_keeps_declared_native_rewriter_and_falls_back_to_qwen4_otherwise() {
        let qwen2 = ::api::builtins::find("qwen-image-2").expect("qwen-image-2");
        let qwen2_iface = qwen2.interface();
        assert_eq!(
            effective_enhancer_mode(
                &EnhancerMode::Official,
                qwen2.package,
                Some(&qwen2_iface),
                "image",
            ),
            EnhancerMode::Official
        );

        let h3_image = ::api::builtins::find("minimax-h3-image").expect("minimax-h3-image");
        let h3_image_iface = h3_image.interface();
        assert_eq!(
            effective_enhancer_mode(
                &EnhancerMode::Official,
                h3_image.package,
                Some(&h3_image_iface),
                "generate",
            ),
            EnhancerMode::Official
        );

        let klein = ::api::builtins::find("flux.3-klein").expect("flux.3-klein");
        let klein_iface = klein.interface();
        assert_eq!(
            effective_enhancer_mode(
                &EnhancerMode::Official,
                klein.package,
                Some(&klein_iface),
                "image",
            ),
            EnhancerMode::Official
        );

        assert_eq!(
            effective_enhancer_mode(&EnhancerMode::Official, "sdxl", None, "generate"),
            EnhancerMode::Qwen4
        );

        let h3_video = ::api::builtins::find("minimax-h3").expect("minimax-h3");
        let h3_video_iface = h3_video.interface();
        assert_eq!(
            effective_enhancer_mode(
                &EnhancerMode::Official,
                h3_video.package,
                Some(&h3_video_iface),
                "generate",
            ),
            EnhancerMode::Qwen4
        );
        assert_eq!(
            effective_enhancer_mode(
                &EnhancerMode::Off,
                h3_video.package,
                Some(&h3_video_iface),
                "generate",
            ),
            EnhancerMode::Off
        );
    }

    /// A Refresh overtakes the rewrite before it, which waits for a busy card (cl-1740): its words count for both and stay, however the older
    /// one ends. If the older one fails first, whoever asks then still joins the newer.
    #[tokio::test]
    async fn a_refresh_counts_over_the_rewrite_it_overtakes() {
        type Answer = oneshot::Receiver<Result<&'static str, &'static str>>;
        let ask = |service: &EnhancerService, force: bool, answer: Answer| {
            let service = service.clone();
            tokio::spawn(async move {
                let run = || async move {
                    let words = answer.await.unwrap().map_err(|why| Error::new(Kind::Unavailable, "failed", why))?;
                    Ok(EnhancerPackageReply { prompt: words.into(), rewriter: None, rewriter_label: None, checkpoint: String::new(), params: BTreeMap::new() })
                };
                match service.enhance_with("key".into(), &EnhancerMode::Qwen4, "Qwen4".into(), force, false, run).await.unwrap() {
                    EnhanceOutcome::Enhanced(result) => result.prompt,
                    other => format!("{other:?}"),
                }
            })
        };
        let begun = async |service: &EnhancerService, count: u64| while service.numbers.load(Ordering::Relaxed) < count { tokio::task::yield_now().await };
        for older_ends in [Ok("older"), Err("no")] {
            let service = EnhancerService::default();
            let ((older, old), (newer, new)) = (oneshot::channel(), oneshot::channel());
            let older_ask = ask(&service, false, old);
            begun(&service, 1).await;
            let newer_ask = ask(&service, true, new);
            begun(&service, 2).await;
            newer.send(Ok("newer")).unwrap();
            assert_eq!(newer_ask.await.unwrap(), "newer");
            older.send(older_ends).unwrap();
            assert_eq!(older_ask.await.unwrap(), "newer", "{older_ends:?}");
            assert_eq!(ask(&service, false, oneshot::channel().1).await.unwrap(), "newer", "what's kept, {older_ends:?}");
        }

        let service = EnhancerService::default();
        let ((older, old), (newer, new)) = (oneshot::channel(), oneshot::channel());
        let older_ask = ask(&service, false, old);
        begun(&service, 1).await;
        let newer_ask = ask(&service, true, new);
        begun(&service, 2).await;
        older.send(Err("no")).unwrap();
        assert!(older_ask.await.unwrap().contains("Skipped"));
        let joins = ask(&service, false, oneshot::channel().1);
        tokio::task::yield_now().await;
        newer.send(Ok("newer")).unwrap();
        assert_eq!((newer_ask.await.unwrap(), joins.await.unwrap()), ("newer".into(), "newer".into()));
        assert_eq!(service.numbers.load(Ordering::Relaxed), 2, "a third began");
    }

    #[test]
    fn non_enhanced_packages_exclude_llms_and_prompt_enhancer() {
        assert!(is_non_enhanced_package("_/qwen4"));
        assert!(is_non_enhanced_package("qwen3.5"));
        assert!(is_non_enhanced_package("_/prompt-enhancer"));
        assert!(is_non_enhanced_package("prompt-enhancer"));
        assert!(!is_non_enhanced_package("_/flux.3-klein"));
        assert!(!is_non_enhanced_package("minimax-h3-image"));
    }

    #[test]
    fn custom_wasm_enhancer_receives_builtin_prompt_guide_while_builtin_enhancer_omits_redundant_copy() {
        let builtin = ::api::builtins::find("minimax-h3-image").expect("minimax-h3-image builtin");
        let iface = builtin.interface();

        // Built-in `_/prompt-enhancer/enhance` already embeds `cozy-model-catalog`, so no override is sent.
        assert!(
            resolve_guide_for_mode(&EnhancerMode::Qwen4, builtin.package, Some(&iface)).is_none()
        );

        // External `.wasm` drop-in enhancers do NOT embed `cozy-model-catalog`, so Calcifer forwards
        // the built-in `PROMPT_GUIDE.md` in `guide`.
        let custom_mode = EnhancerMode::Custom("acme/my-enhancer/enhance".into());
        let custom_guide = resolve_guide_for_mode(&custom_mode, builtin.package, Some(&iface))
            .expect("custom enhancer must receive built-in PROMPT_GUIDE.md");
        assert!(custom_guide.contains("<Picture 1>"));
    }

    /// A negative prompt that names only a box that's gone is bound to nothing: the rewriter isn't told the name instead.
    #[test]
    fn what_binding_leaves_nothing_of_isnt_told_as_typed() {
        let tool = ::api::builtins::find("qwen-image-2").unwrap().interface().callables.into_iter().find(|it| it.name == "image").unwrap();
        let fields = |negative: Value| Map::from_iter([("prompt".to_owned(), json!("A fox")), ("negative_prompt".to_owned(), negative)]);
        let told = |payload: &Map<String, Value>| canonical(&tool, payload, &fields(json!("<Fog>")), None).unwrap().negative_prompt;
        assert_eq!(told(&fields(json!(""))), None);
        assert_eq!(told(&Map::from_iter([("prompt".to_owned(), json!("A fox"))])).as_deref(), Some("<Fog>"));
    }

    #[test]
    fn compile_bound_prompt_covers_map_refs_plate_and_standalone_image() {
        // 1. Map-form `prompt.references` (both object and bare string entries).
        let klein = ::api::builtins::find("flux.3-klein").expect("flux.3-klein");
        let klein_iface = klein.interface();
        let klein_call = klein_iface
            .callables
            .iter()
            .find(|c| c.name == "image")
            .unwrap();
        let map_payload: Map<String, Value> = serde_json::from_value(json!({
            "prompt": {
                "text": "Put image 1 beside image 2",
                "references": {
                    "hero": { "file": "sha256:1111", "role": "edit", "type": "image" },
                    "prop": "sha256:2222"
                }
            }
        }))
        .unwrap();
        let map_canonical =
            compile_bound_prompt(klein_call, &map_payload).expect("map-form references compiled");
        assert_eq!(map_canonical.media.len(), 2);
        assert_eq!(map_canonical.media[0].asset, "sha256:1111");
        assert_eq!(map_canonical.media[0].role, "edit");
        assert_eq!(map_canonical.media[1].asset, "sha256:2222");

        // 2. Standalone `image` field (e.g. `qwen-image-2/upscale`).
        let qwen2 = ::api::builtins::find("qwen-image-2").expect("qwen-image-2");
        let qwen2_iface = qwen2.interface();
        let upscale_call = qwen2_iface
            .callables
            .iter()
            .find(|c| c.name == "upscale")
            .unwrap();
        let upscale_payload: Map<String, Value> = serde_json::from_value(json!({
            "image": "sha256:aaaa",
            "prompt": {
                "text": "Restore sharp film grain matching <image1>",
                "references": [
                    { "key": "ref1", "file": "sha256:bbbb", "role": "reference", "type": "image" }
                ]
            }
        }))
        .unwrap();
        let upscale_canonical =
            compile_bound_prompt(upscale_call, &upscale_payload).expect("upscale compiled");
        assert_eq!(upscale_canonical.media.len(), 2);
        assert_eq!(upscale_canonical.media[0].slot, 1);
        assert_eq!(upscale_canonical.media[0].role, "edit");
        assert_eq!(upscale_canonical.media[0].kind, "image");
        assert_eq!(upscale_canonical.media[0].asset, "sha256:aaaa");
        assert_eq!(upscale_canonical.media[1].slot, 2);
        assert_eq!(upscale_canonical.media[1].asset, "sha256:bbbb");

        // 3. Standalone video `plate` + `edit` mode (e.g. `minimax-h3/edit`).
        let h3 = ::api::builtins::find("minimax-h3").expect("minimax-h3");
        let h3_iface = h3.interface();
        let edit_call = h3_iface
            .callables
            .iter()
            .find(|c| c.name == "edit")
            .unwrap();
        let plate_payload: Map<String, Value> = serde_json::from_value(json!({
            "plate": "sha256:cccc",
            "edit": "replace",
            "prompt": {
                "text": "Replace the hat with <ref>",
                "references": [
                    { "key": "ref", "file": "sha256:dddd", "role": "reference", "type": "image" }
                ]
            }
        }))
        .unwrap();
        let plate_canonical =
            compile_bound_prompt(edit_call, &plate_payload).expect("plate compiled");
        assert_eq!(plate_canonical.edit_mode.as_deref(), Some("replace"));
        assert_eq!(plate_canonical.media.len(), 2);
        assert_eq!(plate_canonical.media[0].slot, 1);
        assert_eq!(plate_canonical.media[0].role, "edit");
        assert_eq!(plate_canonical.media[0].kind, "video");
        assert_eq!(plate_canonical.media[0].asset, "sha256:cccc");
        assert_eq!(plate_canonical.media[1].slot, 2);
        assert_eq!(plate_canonical.media[1].asset, "sha256:dddd");
    }

    #[test]
    fn blank_single_image_outpaint_skips_enhancement_while_prompted_and_cjk_edits_enhance() {
        let qwen2 = ::api::builtins::find("qwen-image-2").expect("qwen-image-2");
        let qwen2_iface = qwen2.interface();
        let qwen2_call = qwen2_iface
            .callables
            .iter()
            .find(|c| c.name == "image")
            .expect("qwen-image-2/image");
        let outpaint = json!({"x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0});

        // 1. Bare `<image1>` + single image + outpaint `edit_frame` -> skip enhancement (`None`)
        //    so default Qwen-4 does not expand a blank pure outpaint into an edit paragraph.
        let blank_payload: Map<String, Value> = serde_json::from_value(json!({
            "prompt": {
                "text": "<image1>",
                "references": [
                    {"key": "hold", "type": "image", "role": "edit", "file": "sha256:1111"}
                ]
            },
            "edit_frame": outpaint,
        }))
        .unwrap();
        assert!(compile_bound_prompt(qwen2_call, &blank_payload).is_none());

        // 2. CJK edit prompt + outpaint `edit_frame` -> NOT blank, still enhances.
        let cjk_payload: Map<String, Value> = serde_json::from_value(json!({
            "prompt": {
                "text": "<image1> 把背景换成暗黑地牢",
                "references": [
                    {"key": "hold", "type": "image", "role": "edit", "file": "sha256:1111"}
                ]
            },
            "edit_frame": outpaint,
        }))
        .unwrap();
        assert!(compile_bound_prompt(qwen2_call, &cjk_payload).is_some());

        // 3. Prompted pure outpaint (`preserve_interior: true` + extension guidance) -> enhances.
        let guided_payload: Map<String, Value> = serde_json::from_value(json!({
            "prompt": {
                "text": "Extend <image1> into a sunlit courtyard",
                "references": [
                    {"key": "hold", "type": "image", "role": "edit", "file": "sha256:1111"}
                ]
            },
            "edit_frame": {"x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0, "preserve_interior": true},
        }))
        .unwrap();
        assert!(compile_bound_prompt(qwen2_call, &guided_payload).is_some());

        // 4. Multi-ref outpaint -> always enhances (Workflow 2).
        let multi_payload: Map<String, Value> = serde_json::from_value(json!({
            "prompt": {
                "text": "<image1> <image2>",
                "references": [
                    {"key": "hold", "type": "image", "role": "edit", "file": "sha256:1111"},
                    {"key": "sophia", "type": "image", "role": "reference", "file": "sha256:2222"}
                ]
            },
            "edit_frame": outpaint,
        }))
        .unwrap();
        assert!(compile_bound_prompt(qwen2_call, &multi_payload).is_some());
    }

    #[tokio::test]
    async fn inferable_params_cache_key_validation_and_user_locked_precedence() {
        let qwen2 = ::api::builtins::find("qwen-image-2").expect("qwen-image-2");
        let mut qwen2_iface = qwen2.interface();
        for field in qwen2_iface.callables.iter_mut().flat_map(|c| &mut c.request.fields).filter(|f| f.name == "aspect_ratio") {
            field.extra.insert("inferable".into(), json!(true));
        }
        let qwen2_call = qwen2_iface
            .callables
            .iter()
            .find(|c| c.name == "image")
            .unwrap();
        let canonical = CanonicalPrompt {
            prompt: "a wide panoramic sunset".into(),
            media: Vec::new(),
            edit_mode: None,
            negative_prompt: None,
            aspect_ratio: None,
            duration_s: None,
            generate_audio: None,
            hear_source_audio: None,
        };

        // 1. Unset aspect_ratio sends `inferable_params: [aspect_ratio]`; locked aspect_ratio omits it
        //    and produces a distinct cache key.
        let unset_inputs = Map::from_iter([("prompt".into(), json!("a wide panoramic sunset"))]);
        let rw_unset = PromptFor {
            package: qwen2.package,
            entrypoint: "image",
            model_target: "qwen-image-2/image",
            callable: qwen2_call,
            interface: Some(&qwen2_iface),
            made: &Map::new(),
            canonical: &canonical,
            explicit_inputs: &unset_inputs,
            explicit_fields: None,
            mode: EnhancerMode::Qwen4,
        }
        .rewriting()
        .expect("rewriting built");
        assert_eq!(
            rw_unset.inferable_params.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(),
            vec!["aspect_ratio"]
        );
        assert!(rw_unset.input.contains_key("inferable_params"));

        let locked_inputs = Map::from_iter([
            ("prompt".into(), json!("a wide panoramic sunset")),
            ("aspect_ratio".into(), json!("1:1")),
        ]);
        let rw_locked = PromptFor {
            package: qwen2.package,
            entrypoint: "image",
            model_target: "qwen-image-2/image",
            callable: qwen2_call,
            interface: Some(&qwen2_iface),
            made: &Map::new(),
            canonical: &canonical,
            explicit_inputs: &locked_inputs,
            explicit_fields: None,
            mode: EnhancerMode::Qwen4,
        }
        .rewriting()
        .expect("rewriting built");
        assert!(rw_locked.inferable_params.is_empty());
        assert!(!rw_locked.input.contains_key("inferable_params"));
        assert_ne!(rw_unset.cache_key, rw_locked.cache_key);

        // 2. Host defense-in-depth drops undeclared or invalid keys from `reply.params`.
        let svc = EnhancerService::default();
        let outcome = svc
            .enhance_with_params(
                "",
                rw_unset.cache_key.clone(),
                &EnhancerMode::Qwen4,
                "Qwen-4".into(),
                rw_unset.inferable_params.clone(),
                false,
                false,
                None,
                |_, _| async {
                    Ok(EnhancerPackageReply {
                        prompt: "A sweeping wide panoramic sunset over ridges.".into(),
                        rewriter: Some("qwen4".into()),
                        rewriter_label: Some("Qwen-4".into()),
                        checkpoint: "ckpt".into(),
                        params: BTreeMap::from([
                            ("aspect_ratio".into(), json!("16:9")),
                            ("turbo".into(), json!(false)),
                            ("seed".into(), json!(123)),
                        ]),
                    })
                },
            )
            .await
            .unwrap();
        match outcome {
            EnhanceOutcome::Enhanced(res) => {
                assert_eq!(res.params, BTreeMap::from([("aspect_ratio".into(), json!("16:9"))]));
            }
            other => panic!("expected Enhanced, got {other:?}"),
        }

        // 3. `apply_inferred_params_to_payload` sets what's unset and never what's explicit.
        let inferred = BTreeMap::from([("aspect_ratio".into(), json!("16:9"))]);
        let allowed = &rw_unset.inferable_params;
        let mut payload = Map::from_iter([("aspect_ratio".into(), json!("1:1"))]);
        let explicit = BTreeSet::from(["aspect_ratio".to_owned()]);
        assert!(apply_inferred_params_to_payload(&mut payload, &inferred, allowed, &explicit).is_empty());
        assert_eq!(payload["aspect_ratio"], json!("1:1"));
        payload.clear();
        assert_eq!(apply_inferred_params_to_payload(&mut payload, &inferred, allowed, &BTreeSet::new()), inferred);
        assert_eq!(payload["aspect_ratio"], json!("16:9"));
    }

    #[test]
    fn video_duration_and_audio_flags_plumb_into_canonical_prompt_wire_input_and_cache_key() {
        let h3 = ::api::builtins::find("minimax-h3").expect("minimax-h3");
        let h3_iface = h3.interface();
        let gen_call = h3_iface
            .callables
            .iter()
            .find(|c| c.name == "generate")
            .unwrap();
        let edit_call = h3_iface
            .callables
            .iter()
            .find(|c| c.name == "edit")
            .unwrap();

        // 1. Default `minimax-h3/generate` resolves schema defaults (5.0s, generate_audio=true, hear_source_audio=false).
        let gen_default_payload: Map<String, Value> = serde_json::from_value(json!({
            "prompt": { "text": "A sailboat crossing calm turquoise water." }
        }))
        .unwrap();
        let gen_default = compile_bound_prompt(gen_call, &gen_default_payload).unwrap();
        assert_eq!(gen_default.duration_s, Some(5.0));
        assert_eq!(gen_default.generate_audio, Some(true));
        assert_eq!(gen_default.hear_source_audio, Some(false));

        // 2. Explicit overrides (15s, muted) plumb through `build_enhancer_input` and produce a distinct cache key.
        let gen_15_muted_payload: Map<String, Value> = serde_json::from_value(json!({
            "prompt": { "text": "A sailboat crossing calm turquoise water." },
            "duration_s": 15.0,
            "generate_audio": false,
            "hear_source_audio": false
        }))
        .unwrap();
        let gen_15_muted = compile_bound_prompt(gen_call, &gen_15_muted_payload).unwrap();
        assert_eq!(gen_15_muted.duration_s, Some(15.0));
        assert_eq!(gen_15_muted.generate_audio, Some(false));
        assert_eq!(gen_15_muted.hear_source_audio, Some(false));

        let wire = build_enhancer_input(
            &gen_15_muted,
            "qwen4",
            "minimax-h3/generate",
            None,
            None,
            Vec::new(),
            &[],
        );
        assert_eq!(wire.get("duration_s"), Some(&json!(15.0)));
        assert_eq!(wire.get("generate_audio"), Some(&json!(false)));
        assert_eq!(wire.get("hear_source_audio"), Some(&json!(false)));
        assert_ne!(
            gen_default.cache_key("minimax-h3/generate", &EnhancerMode::Qwen4, "g"),
            gen_15_muted.cache_key("minimax-h3/generate", &EnhancerMode::Qwen4, "g")
        );

        // 3. `minimax-h3/edit` defaults to hear_source_audio=true, generate_audio=false, duration_s=None unless specified.
        let edit_payload: Map<String, Value> = serde_json::from_value(json!({
            "plate": "sha256:cccc",
            "prompt": { "text": "Replace the jacket with a dark wool coat." }
        }))
        .unwrap();
        let edit_canonical = compile_bound_prompt(edit_call, &edit_payload).unwrap();
        assert_eq!(edit_canonical.duration_s, None);
        assert_eq!(edit_canonical.generate_audio, Some(false));
        assert_eq!(edit_canonical.hear_source_audio, Some(true));

        // 4. Explicit `"duration_s": null` never shadows `"duration": 15.0`.
        let null_shadow_payload: Map<String, Value> = serde_json::from_value(json!({
            "prompt": { "text": "A sailboat crossing calm turquoise water." },
            "duration_s": null,
            "duration": 15.0
        }))
        .unwrap();
        let null_shadow = compile_bound_prompt(gen_call, &null_shadow_payload).unwrap();
        assert_eq!(null_shadow.duration_s, Some(15.0));

        // 5. Image models leave all three video/audio fields omitted (`None`).
        let klein = ::api::builtins::find("flux.3-klein").expect("flux.3-klein");
        let klein_iface = klein.interface();
        let klein_call = klein_iface
            .callables
            .iter()
            .find(|c| c.name == "image")
            .unwrap();
        let img_payload: Map<String, Value> =
            serde_json::from_value(json!({ "prompt": "A red fox in snow." })).unwrap();
        let img_canonical = compile_bound_prompt(klein_call, &img_payload).unwrap();
        assert_eq!(img_canonical.duration_s, None);
        assert_eq!(img_canonical.generate_audio, None);
        assert_eq!(img_canonical.hear_source_audio, None);
    }

    #[tokio::test]
    async fn speculative_slot_supersedes_in_place_per_box_id_and_cancels_on_edit_or_lock_cl1855() {
        let svc = EnhancerService::default();
        let changes = Arc::new(AtomicUsize::new(0));
        let on_change = || {
            let c = changes.clone();
            Some(Arc::new(move || {
                c.fetch_add(1, Ordering::SeqCst);
            }) as Arc<dyn Fn() + Send + Sync>)
        };

        // Rapid 5 edits on the same immutable `(project_id, box_id)` supersede 1..=4 immediately
        // and leave strictly 1 active slot holding the 5th prompt.
        let mut claims = Vec::new();
        for i in 1..=5 {
            let claim = svc.begin_speculative(
                "proj-1",
                "box-immutable-id",
                format!("key-{i}"),
                SpeculativePhase::Queued,
                "Qwen-4".into(),
                "minimax-h3-image/generate".into(),
                on_change(),
            );
            assert!(!claim.coalesced, "distinct prompt edit {i} must supersede previous slot");
            claims.push(claim);
        }
        for (idx, claim) in claims[..4].iter().enumerate() {
            assert!(
                *claim.cancel_rx.borrow(),
                "superseded speculative edit {} must be canceled immediately",
                idx + 1
            );
        }
        assert!(!*claims[4].cancel_rx.borrow(), "5th (latest) edit must remain active");

        // Same cache key on the same box coalesces cleanly without canceling the active slot.
        let dup = svc.begin_speculative(
            "proj-1",
            "box-immutable-id",
            "key-5".into(),
            SpeculativePhase::Queued,
            "Qwen-4".into(),
            "minimax-h3-image/generate".into(),
            on_change(),
        );
        assert!(dup.coalesced);
        assert!(!*claims[4].cancel_rx.borrow());

        // Live phase transition Queued -> Enhancing updates visible box snapshot cleanly.
        let snap_q = svc.enhancing_for_project("proj-1");
        assert_eq!(snap_q["box-immutable-id"].phase, "queued");
        assert_eq!(snap_q["box-immutable-id"].rewriter_label, "Qwen-4");
        svc.update_speculative_phase(
            "proj-1",
            "box-immutable-id",
            claims[4].generation,
            SpeculativePhase::Enhancing,
            Some("pod-a"),
        );
        let snap_e = svc.enhancing_for_project("proj-1");
        assert_eq!(snap_e["box-immutable-id"].phase, "enhancing");
        assert_eq!(snap_e["box-immutable-id"].machine.as_deref(), Some("pod-a"));

        // Stale guard drops from superseded claims 1..=4 must NOT disturb active slot 5.
        claims.drain(..4);
        assert!(svc.enhancing_for_project("proj-1").contains_key("box-immutable-id"));

        // Another box in the same project has an independent slot.
        let other_box = svc.begin_speculative(
            "proj-1",
            "box-other-id",
            "key-other".into(),
            SpeculativePhase::Queued,
            "Qwen-4".into(),
            "minimax-h3-image/generate".into(),
            on_change(),
        );
        assert_eq!(svc.enhancing_for_project("proj-1").len(), 2);

        // cancel_box cancels only the targeted box, and dropping its claims prunes its unused turn entry.
        assert!(svc.cancel_box("proj-1", "box-immutable-id"));
        assert!(*claims[0].cancel_rx.borrow());
        assert!(*dup.cancel_rx.borrow());
        assert!(!*other_box.cancel_rx.borrow());
        assert_eq!(svc.enhancing_for_project("proj-1").len(), 1);
        drop(claims);
        drop(dup);
        assert!(
            !svc.turns
                .lock()
                .unwrap()
                .contains_key(&("proj-1".into(), "box-immutable-id".into())),
            "unused box turn entry must be pruned when all claims drop"
        );
        assert!(
            svc.turns
                .lock()
                .unwrap()
                .contains_key(&("proj-1".into(), "box-other-id".into())),
            "active box turn entry must stay while its claim is alive"
        );

        // Project lock (`forget`) cancels all remaining slots for that project.
        svc.forget("proj-1");
        assert!(*other_box.cancel_rx.borrow());
        assert!(svc.enhancing_for_project("proj-1").is_empty());
        assert!(changes.load(Ordering::SeqCst) > 0);
    }

    /// Case (a): When a speculative `Priority::Batch` enhancement is still **waiting (queued)**,
    /// Render (`Priority::Normal`) or Refresh (`Priority::Interactive`) withdraws it cleanly and
    /// immediately asks again at its own priority; both callers get the single resulting answer
    /// and the withdrawn `Batch` run's future is dropped/canceled immediately (`cl-1855`).
    #[tokio::test]
    async fn waiting_batch_is_withdrawn_and_reasked_at_normal_and_interactive_cl1855() {
        for (caller_prio, force, expected_prompt) in [
            (Priority::Normal, false, "Render normal rewrite."),
            (Priority::Interactive, false, "Refresh interactive rewrite."),
            (Priority::Interactive, true, "Forced refresh interactive rewrite."),
        ] {
            let svc = Arc::new(EnhancerService::default());
            let batch_started = Arc::new(tokio::sync::Notify::new());
            let batch_dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));

            struct DropFlag(Arc<std::sync::atomic::AtomicBool>);
            impl Drop for DropFlag {
                fn drop(&mut self) {
                    self.0.store(true, Ordering::SeqCst);
                }
            }

            let (svc_bg, started_bg, dropped_bg) =
                (svc.clone(), batch_started.clone(), batch_dropped.clone());
            let bg = tokio::spawn(async move {
                svc_bg
                    .enhance_with_priority(
                        "proj-1",
                        "wait-key".into(),
                        &EnhancerMode::Qwen4,
                        "Qwen-4".into(),
                        vec![],
                        Priority::Batch,
                        false,
                        false,
                        None,
                        move |_, _stage| async move {
                            let _guard = DropFlag(dropped_bg);
                            started_bg.notify_one();
                            // Remains waiting (never calls `stage.mark_computing()`).
                            std::future::pending::<Result<EnhancerPackageReply, Error>>().await
                        },
                    )
                    .await
                    .unwrap()
            });
            batch_started.notified().await;

            // Higher-priority caller arrives while Batch is still waiting -> withdraws & re-asks!
            let replacement_calls = Arc::new(AtomicUsize::new(0));
            let replacement_calls_inner = replacement_calls.clone();
            let expected = expected_prompt.to_owned();
            let high = svc
                .enhance_with_priority(
                    "proj-1",
                    "wait-key".into(),
                    &EnhancerMode::Qwen4,
                    "Qwen-4".into(),
                    vec![],
                    caller_prio,
                    force,
                    false,
                    None,
                    move |_, stage| async move {
                        replacement_calls_inner.fetch_add(1, Ordering::SeqCst);
                        assert!(stage.mark_computing());
                        Ok(EnhancerPackageReply {
                            prompt: expected,
                            rewriter: Some("qwen4".into()),
                            rewriter_label: Some("Qwen-4".into()),
                            checkpoint: "ckpt".into(),
                            params: BTreeMap::new(),
                        })
                    },
                )
                .await
                .unwrap();

            let bg_res = bg.await.unwrap();
            assert_eq!(replacement_calls.load(Ordering::SeqCst), 1);
            assert!(
                batch_dropped.load(Ordering::SeqCst),
                "withdrawn Batch future must be dropped/canceled immediately"
            );
            for outcome in [high, bg_res] {
                match outcome {
                    EnhanceOutcome::Enhanced(res) => assert_eq!(res.prompt, expected_prompt),
                    other => panic!("expected Enhanced, got {other:?}"),
                }
            }
            assert!(
                svc.in_flight.lock().unwrap().is_empty(),
                "zero dangling in_flight entries left behind"
            );
        }
    }

    /// Case (b): When a matching `Priority::Batch` enhancement is **already computing**, Render
    /// (`Normal`) and Refresh (`Interactive`) coalesce and wait for it — zero duplicate compute
    /// and zero cancellation (`cl-1855`).
    #[tokio::test]
    async fn computing_batch_coalesces_without_duplicate_compute_cl1855() {
        let svc = Arc::new(EnhancerService::default());
        let calls = Arc::new(AtomicUsize::new(0));
        let computing = Arc::new(tokio::sync::Notify::new());
        let gate = Arc::new(tokio::sync::Notify::new());

        let (svc_bg, calls_bg, computing_bg, gate_bg) =
            (svc.clone(), calls.clone(), computing.clone(), gate.clone());
        let bg = tokio::spawn(async move {
            svc_bg
                .enhance_with_priority(
                    "proj-1",
                    "computing-key".into(),
                    &EnhancerMode::Qwen4,
                    "Qwen-4".into(),
                    vec![],
                    Priority::Batch,
                    false,
                    false,
                    None,
                    move |_, stage| async move {
                        calls_bg.fetch_add(1, Ordering::SeqCst);
                        assert!(stage.mark_computing(), "Batch enters Computing state");
                        computing_bg.notify_one();
                        gate_bg.notified().await;
                        Ok(EnhancerPackageReply {
                            prompt: "Already computing on GPU.".into(),
                            rewriter: Some("qwen4".into()),
                            rewriter_label: Some("Qwen-4".into()),
                            checkpoint: "ckpt".into(),
                            params: BTreeMap::new(),
                        })
                    },
                )
                .await
                .unwrap()
        });
        computing.notified().await;

        let (svc_r, calls_r) = (svc.clone(), calls.clone());
        let render = tokio::spawn(async move {
            svc_r
                .enhance_with_priority(
                    "proj-1",
                    "computing-key".into(),
                    &EnhancerMode::Qwen4,
                    "Qwen-4".into(),
                    vec![],
                    Priority::Normal,
                    false,
                    false,
                    None,
                    move |_, _| async move {
                        calls_r.fetch_add(1, Ordering::SeqCst);
                        panic!("Render must coalesce onto already-computing Batch run");
                    },
                )
                .await
                .unwrap()
        });

        let (svc_i, calls_i) = (svc.clone(), calls.clone());
        let refresh = tokio::spawn(async move {
            svc_i
                .enhance_with_priority(
                    "proj-1",
                    "computing-key".into(),
                    &EnhancerMode::Qwen4,
                    "Qwen-4".into(),
                    vec![],
                    Priority::Interactive,
                    true,
                    false,
                    None,
                    move |_, _| async move {
                        calls_i.fetch_add(1, Ordering::SeqCst);
                        panic!("Refresh must coalesce onto already-computing Batch run");
                    },
                )
                .await
                .unwrap()
        });

        tokio::task::yield_now().await;
        gate.notify_one();

        let (r_bg, r_render, r_ref) = tokio::join!(bg, render, refresh);
        assert_eq!(calls.load(Ordering::SeqCst), 1, "strictly one GPU invocation");
        for outcome in [r_bg.unwrap(), r_render.unwrap(), r_ref.unwrap()] {
            match outcome {
                EnhanceOutcome::Enhanced(res) => assert_eq!(res.prompt, "Already computing on GPU."),
                other => panic!("expected Enhanced, got {other:?}"),
            }
        }
        assert!(svc.in_flight.lock().unwrap().is_empty());
    }

    /// Case (c): Race where the Batch run tries to enter `Computing` right as Render withdraws it:
    /// `StageControl`'s atomic CAS linearizes both sides so strictly one answer counts and zero
    /// dangling `in_flight` or `run_meta` entries remain (`cl-1855`).
    #[tokio::test]
    async fn race_between_mark_computing_and_withdraw_yields_single_answer_cl1855() {
        // Interleaving 1: `try_withdraw` wins just before `mark_computing` fires -> `mark_computing`
        // returns false, Batch does NOT pollute cache, and both callers receive Render's single answer.
        let svc = Arc::new(EnhancerService::default());
        let stage_slot: Arc<Mutex<Option<Arc<StageControl>>>> = Arc::new(Mutex::new(None));
        let entered = Arc::new(tokio::sync::Notify::new());
        let proceed_batch = Arc::new(tokio::sync::Notify::new());

        let (svc_bg, stage_bg, entered_bg, proceed_bg) = (
            svc.clone(),
            stage_slot.clone(),
            entered.clone(),
            proceed_batch.clone(),
        );
        let bg = tokio::spawn(async move {
            svc_bg
                .enhance_with_priority(
                    "proj-1",
                    "race-key".into(),
                    &EnhancerMode::Qwen4,
                    "Qwen-4".into(),
                    vec![],
                    Priority::Batch,
                    false,
                    false,
                    None,
                    move |_, stage| async move {
                        *stage_bg.lock().unwrap() = Some(stage.clone());
                        entered_bg.notify_one();
                        proceed_bg.notified().await;
                        // Even if Batch wakes right after withdraw, `mark_computing` returns false!
                        assert!(!stage.mark_computing(), "withdrawn stage must reject mark_computing");
                        Ok(EnhancerPackageReply {
                            prompt: "STALE BATCH ANSWER THAT MUST NOT COUNT".into(),
                            rewriter: Some("qwen4".into()),
                            rewriter_label: Some("Qwen-4".into()),
                            checkpoint: "ckpt".into(),
                            params: BTreeMap::new(),
                        })
                    },
                )
                .await
                .unwrap()
        });
        entered.notified().await;

        let render_gate = Arc::new(tokio::sync::Notify::new());
        let render_started = Arc::new(tokio::sync::Notify::new());
        let (svc_r, r_started, r_gate) =
            (svc.clone(), render_started.clone(), render_gate.clone());
        let render = tokio::spawn(async move {
            svc_r
                .enhance_with_priority(
                    "proj-1",
                    "race-key".into(),
                    &EnhancerMode::Qwen4,
                    "Qwen-4".into(),
                    vec![],
                    Priority::Normal,
                    false,
                    false,
                    None,
                    move |_, stage| async move {
                        assert!(stage.mark_computing());
                        r_started.notify_one();
                        r_gate.notified().await;
                        Ok(EnhancerPackageReply {
                            prompt: "Authoritative Render answer.".into(),
                            rewriter: Some("qwen4".into()),
                            rewriter_label: Some("Qwen-4".into()),
                            checkpoint: "ckpt".into(),
                            params: BTreeMap::new(),
                        })
                    },
                )
                .await
                .unwrap()
        });
        render_started.notified().await;
        // Let Batch race right after Render withdrew it.
        let captured = stage_slot.lock().unwrap().clone().unwrap();
        assert!(captured.is_withdrawn());
        assert!(!captured.mark_computing());
        proceed_batch.notify_one();
        render_gate.notify_one();

        let (bg_out, render_out) = tokio::join!(bg, render);
        for outcome in [bg_out.unwrap(), render_out.unwrap()] {
            match outcome {
                EnhanceOutcome::Enhanced(res) => {
                    assert_eq!(res.prompt, "Authoritative Render answer.");
                }
                other => panic!("expected authoritative Enhanced, got {other:?}"),
            }
        }
        assert!(svc.in_flight.lock().unwrap().is_empty());
        assert!(svc.run_meta.lock().unwrap().is_empty());

        // Interleaving 2: `mark_computing` wins first -> `try_withdraw` returns false.
        let s2 = StageControl::new(false);
        assert!(s2.mark_computing());
        assert!(!s2.try_withdraw());
        assert!(!s2.is_waiting());
        assert!(!s2.is_withdrawn());
    }
}
