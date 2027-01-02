//! Thin host UX layer for prompt enhancement (`cl-1454`, `cl-1496`).
//!
//! - **Layer 1 ([`compile_project_bundle`] / [`compile_bound_bundle`]):** Deterministically
//!   compiles Cozy canvas syntax (`<Edit:Photo> with <Woman1>`) or direct `cozy run` payloads
//!   into a Stage 1 semantic [`PromptBundle`] (plus [`CanonicalPrompt`] for legacy/official modes).
//! - **Layer 2 ([`EnhancerService`]):** Host memoization (256-entry FIFO cache), blur-to-render
//!   in-flight coalescing, and graceful raw-prompt fallback delegating all prompt rewriting,
//!   1024 px reference-image capping, `PROMPT_GUIDE.md` assembly, and output validation to the
//!   configured composable enhancer package (default `_/prompt-enhancer/enhance`, or any
//!   compatible third-party `.wasm` package).

use std::{
    borrow::Cow,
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
    interface::{Callable, Field, Interface, Type},
    invocation_plan::{
        AssetRole, AvailableAsset, PromptBody, PromptBundle, RefLimits, SelectedRef,
        resolve_plan_references,
    },
    machine::Priority,
    param_inference::{
        InferableParamSpec, KEEP_SIZE, collect_explicit_fields, collect_inferable_params, sized_by_hand,
        is_param_locked, sanitize_param_value,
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
    /// Semantic reference IDs selected by Qwen-4 (`cl-1851`).
    pub selected_references: Vec<String>,
    /// Semantic reference IDs omitted by Qwen-4 (`cl-1851`).
    pub omitted_references: Vec<String>,
    /// Semantic reference IDs explicitly pinned by the user (`locked_include: true`, `cl-1851`).
    pub pinned_references: Vec<String>,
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
            workflow: None,
            selected_references: self.selected_references.clone(),
            omitted_references: self.omitted_references.clone(),
            pinned_references: self.pinned_references.clone(),
        }
    }
}

/// Decoded payload returned by `_/prompt-enhancer/enhance` or any compatible drop-in `.wasm`
/// prompt-enhancer package (`{ prompt, rewriter?, checkpoint?, rewriter_label?, references?, params? }`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct EnhancerPackageReply {
    pub prompt: String,
    pub rewriter: Option<String>,
    pub rewriter_label: Option<String>,
    pub checkpoint: String,
    pub references: Option<Vec<SelectedRef>>,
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
        let prompt = match obj.get("prompt") {
            Some(Value::String(s)) if !s.trim().is_empty() => s.trim().to_owned(),
            Some(Value::Object(map)) if !map.is_empty() => {
                serde_json::to_string(map).unwrap_or_default()
            }
            _ => {
                return Err(Error::new(
                    Kind::Unavailable,
                    "enhance_invalid",
                    "prompt enhancer returned an empty prompt",
                ));
            }
        };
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
        let references = match obj.get("references") {
            Some(Value::Array(items)) => Some(
                items
                    .iter()
                    .filter_map(|item| serde_json::from_value::<SelectedRef>(item.clone()).ok())
                    .filter(|r| !r.id.is_empty())
                    .collect(),
            ),
            _ => None,
        };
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
            references,
            params,
        })
    }
}

/// Outcome of a Layer 2 enhancement attempt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum EnhanceOutcome {
    Enhanced(EnhancedResult),
    /// `unagreed`: it would download more to a person's own computer than they agreed to, as its machine says (`vlm::unagreed`).
    /// `no_room`: none of its machines has the disk space for its rewriter. `unsent`: its run came back from a machine that ended. `refused`:
    /// its rewriter gave no usable answer, and why.
    Skipped { note: String, no_room: bool, unagreed: Option<Error>, unsent: Option<Error>, refused: Option<String> },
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
    /// Optional Stage 1 semantic [`PromptBundle`] (`cl-1851`), used for `Qwen4` mode so Qwen-4
    /// sees semantic `<id>` / `<group>` asset identities rather than pre-baked slot labels.
    pub bundle: Option<&'a PromptBundle>,
    /// Semantic reference IDs explicitly pinned by the user (`locked_include: true`).
    pub pinned_references: &'a [String],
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
    /// Stage 1 semantic bundle used to resolve `selected_references` / `omitted_references` (`cl-1851`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) bundle: Option<PromptBundle>,
    /// User-pinned semantic reference IDs carried into CRDT provenance (`cl-1851`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) pinned_references: Vec<String>,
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
    /// What its model is called.
    pub(crate) fn reads(&self) -> String {
        if self.mode == EnhancerMode::Qwen4 { "Qwen4".into() } else { self.label.clone() }
    }

    /// The files it looks at, by digest: its pictures, and the clip of an edit.
    pub(crate) fn looks_at(&self) -> impl Iterator<Item = &str> {
        let pictures = self.input.get("images").and_then(Value::as_array).into_iter().flatten();
        pictures.chain(self.input.get("clip")).filter_map(Value::as_str)
    }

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
/// Coordinates withdraw-and-reask vs coalesce cleanly in Calcifer without the engine changing a priority:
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
    /// `RunRequest::downloads`.
    pub downloads: ::api::machine::Allowed,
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

/// What rewrites a prompt for `entrypoint` of `package` in `mode`, asked before there is one: its models are the same for every prompt,
/// but for whether it has `pictures`.
pub(crate) fn rewriting_ahead(package: &str, entrypoint: &str, interface: &Interface, made: &Map<String, Value>, pictures: bool, mode: EnhancerMode) -> Option<Rewriting> {
    let callable = interface.callables.iter().find(|callable| callable.name == entrypoint)?;
    let picture = json!({"slot": 1, "role": "edit", "kind": "image", "label": "<image1>", "asset": "sha256:0"});
    let media = if pictures { vec![picture] } else { vec![] };
    let canonical = serde_json::from_value(json!({"prompt": "-", "media": media})).ok()?;
    let target = format!("{package}/{entrypoint}");
    let prompt = PromptFor {
        package, entrypoint, model_target: &target, callable, interface: Some(interface), made, canonical: &canonical,
        bundle: None, pinned_references: &[], explicit_inputs: &Map::new(), explicit_fields: None, mode,
    };
    prompt.rewriting()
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
                .map(|m| (m.project_id.clone(), m.box_id.clone(), m.generation, m.key.clone()))
        };
        let Some((project_id, box_id, generation, rewrites)) = target else {
            return false;
        };
        let key = (project_id, box_id);
        let removed = {
            let mut slots = self.slots.lock().expect("enhancer slots lock");
            let matches = slots
                .get(&key)
                .is_some_and(|slot| generation.map_or_else(|| owned(&key.0, &slot.cache_key) == rewrites, |g| slot.generation == g));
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
        self.cancel_project(project);
        self.turns
            .lock()
            .expect("enhancer turns lock")
            .retain(|(proj, _), _| proj != project);
        self.run_meta
            .lock()
            .expect("enhancer run_meta lock")
            .retain(|_, meta| meta.project_id != project);
    }

    /// Ends every rewrite made ahead for `project`.
    pub(crate) fn cancel_project(&self, project: &str) {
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

    /// The rewrite made ahead that a box has now, by its number. None: it has none.
    pub(crate) fn ahead(&self, project_id: &str, box_id: &str) -> Option<u64> {
        self.slots.lock().expect("enhancer slots lock").get(&(project_id.to_owned(), box_id.to_owned())).map(|slot| slot.generation)
    }

    /// Cancels and removes any active speculative enhancement slot for `(project_id, box_id)`
    /// (on new words, another tool, box deletion, or explicit Cancel, `cl-1855`).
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
    /// `cache_key` (used by explicit Refresh: a matching `Batch` run is joined, or withdrawn and asked for anew).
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
        self.enhance_with_bundle(
            "",
            cache_key,
            mode,
            fallback_label,
            Vec::new(),
            None,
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
        self.enhance_with_bundle(
            project,
            cache_key,
            mode,
            fallback_label,
            allowed_params,
            None,
            Vec::new(),
            force,
            hard_fail,
            in_line,
            run_enhancer,
        )
        .await
    }

    /// Memoized + in-flight coalesced execution core validating returned `params` and resolving
    /// `selected_references` / `omitted_references` against `bundle` (`cl-1851`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn enhance_with_bundle<F, Fut>(
        &self,
        project: &str,
        cache_key: String,
        mode: &EnhancerMode,
        fallback_label: String,
        allowed_params: Vec<InferableParamSpec>,
        bundle: Option<PromptBundle>,
        pinned_references: Vec<String>,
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
            bundle,
            pinned_references,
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
            None,
            Vec::new(),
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
        bundle: Option<PromptBundle>,
        pinned_references: Vec<String>,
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
        let mut asks = Some((fallback_label, allowed_params, bundle, pinned_references, run_enhancer));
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
            }

            // What this one doesn't join is let go of after the lock: were it the last to hold it, its end (`InFlight`) takes the lock itself.
            let mut let_go = None;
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
                            let_go = Some(going);
                            in_flight.remove(&cache_key);
                            let Some((fallback_label, allowed_params, bundle, pinned_references, run_enhancer)) = asks.take() else {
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
                                bundle,
                                pinned_references,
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
                    other => {
                        let_go = other.map(|(_, _, going)| going);
                        let Some((fallback_label, allowed_params, bundle, pinned_references, run_enhancer)) = asks.take() else {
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
                            bundle,
                            pinned_references,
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
            drop(let_go);
            self.mark_speculative_entered(project, &raw_cache_key);
            let (rewrite, joined) = match action {
                Action::Join(r) => (r, true),
                Action::Start(r) => (r, false),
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
                    unagreed: Some(&fail.error).filter(|error| error.code == vlm::UNAGREED).cloned(),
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
        bundle: Option<PromptBundle>,
        pinned_references: Vec<String>,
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
            let (selected_references, omitted_references) = match (&bundle, &reply.references) {
                (Some(b), Some(refs)) if !b.selectable_asset_ids().is_empty() => {
                    let body = PromptBody::Text(prompt.clone());
                    let resolved = resolve_plan_references(b, Some(refs.as_slice()), &body);
                    (resolved.selected_ids, resolved.omitted_ids)
                }
                _ => (Vec::new(), Vec::new()),
            };
            Ok(EnhancedResult {
                prompt,
                rewriter,
                rewriter_label,
                checkpoint: reply.checkpoint,
                reused: false,
                timing_ms,
                params: validated_params,
                selected_references,
                omitted_references,
                pinned_references,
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
    ///
    /// Returns a type-erased [`BoxFuture`] to break the async `Send` auto-trait cycle with
    /// `vlm::submit_internal_run` -> `runs::request_vlm`.
    pub(crate) fn rewritten<'a>(
        &'a self,
        api: &Arc<Api>,
        rewriting: Rewriting,
        mut place: Place,
        force: bool,
        hard_fail: bool,
    ) -> BoxFuture<'a, Result<EnhanceOutcome, Error>> {
        let api = api.clone();
        async move {
            let Rewriting { target, mut input, cache_key, mode, label, inferable_params, bundle, pinned_references, model, in_form } = rewriting;
            let own = matches!(mode, EnhancerMode::Custom(_));
            let project = place.project.clone().unwrap_or_default();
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
                    bundle,
                    pinned_references,
                    priority,
                    force,
                    hard_fail,
                    in_line,
                    |in_line, stage, number| async move {
                        if own {
                            fit_custom_enhancer_input(&api, &place, &target, &mut input).await;
                        }
                        // Only the part that's used leaves this computer. Without it the rewriter goes by the words.
                        if let Some((clip, part)) = input.get("clip").and_then(Value::as_str).and_then(|clip| clip.split_once(' ')) {
                            match crate::project::held_part(&api, place.project.as_deref().unwrap_or_default(), clip, part).await {
                                Ok(part) => input.insert("clip".into(), json!(part)),
                                Err(_) => input.remove("clip"),
                            };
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
            let EnhanceOutcome::Skipped { refused: Some(why), no_room, unagreed, unsent, .. } = outcome else {
                if matches!(outcome, EnhanceOutcome::Enhanced(_)) {
                    self.refused.lock().expect("refused lock").remove(&key);
                }
                return Ok(outcome);
            };
            self.refused.lock().expect("refused lock").insert(key);
            let headline = format!("The prompt couldn't be rewritten for {}", if model.is_empty() { "its model" } else { &model });
            Ok(match in_form {
                true => EnhanceOutcome::Unwritten(Error::new(Kind::Validation, UNWRITTEN, format!("{headline}.")).remedy(why)),
                false => EnhanceOutcome::Skipped { note: format!("{headline}, so it goes as you wrote it. {why}"), no_room, unagreed, unsent, refused: Some(why) },
            })
        }
        .boxed()
    }
}

/// Project closed-schema third-party `.wasm` enhancers down to ONLY the fields they declare
/// (`cl-1740`, `cl-1851`): e.g. stripping `seed`, `available_assets`, `prompt_form`, `locked_params`,
/// or `ref_limits` when the custom `.wasm` does not declare them.
async fn fit_custom_enhancer_input(api: &Arc<Api>, place: &Place, target: &str, input: &mut Map<String, Value>) {
    let on = place.on.first().cloned().unwrap_or_else(|| On::Machine("local".into()));
    let Ok(package) = crate::project::host::Host::new(api).read_published(&place.hub, target, &on).await else { return };
    let function = target.split('@').next().and_then(|target| target.rsplit('/').next()).unwrap_or_default();
    let interface = Interface::parse(package.document()).ok();
    let Some(callable) = interface.as_ref().and_then(|interface| interface.callables.iter().find(|callable| callable.name == function)) else { return };
    if !callable.request.open {
        input.retain(|field, _| callable.has_field(field));
    }
}

/// Marks `pickup` as present in `fields` when a project render supplies `pickup` out-of-band
/// (`next.take.pickup`), keeping `PromptFor::rewriting()` aligned with
/// `binder::Binder::inferred_top_level_value()` for `When("pickup")` inferable fields such as
/// `carried_frames` (`cl-1844`).
pub(crate) fn prompt_inputs_with_pickup<'a>(
    fields: &'a Map<String, Value>,
    has_pickup: bool,
) -> Cow<'a, Map<String, Value>> {
    if has_pickup && fields.get("pickup").is_none_or(Value::is_null) {
        let mut with_pickup = fields.clone();
        with_pickup.insert("pickup".to_owned(), Value::Bool(true));
        Cow::Owned(with_pickup)
    } else {
        Cow::Borrowed(fields)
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
        let use_bundle = mode == EnhancerMode::Qwen4 && self.bundle.is_some();
        let cache_key = if let Some(bundle) = self.bundle.filter(|_| use_bundle) {
            bundle.cache_key(&mode, &cache_sig)
        } else {
            self.canonical
                .cache_key(self.model_target, &mode, &cache_sig)
        };

        let label = official_label.unwrap_or_else(|| mode.label().to_owned());
        let target_model = format!(
            "{}/{}",
            self.package.trim().strip_prefix("_/").unwrap_or(self.package.trim()),
            self.entrypoint
        );
        let input = if let Some(bundle) = self.bundle.filter(|_| use_bundle) {
            build_bundle_enhancer_input(
                bundle,
                pkg_mode,
                &target_model,
                guide_override,
                checkpoint_override.or(official_checkpoint),
                loras_override,
                &inferable_params,
            )
        } else {
            build_enhancer_input(
                self.canonical,
                pkg_mode,
                &target_model,
                guide_override,
                checkpoint_override.or(official_checkpoint),
                loras_override,
                &inferable_params,
            )
        };
        let builtin = ::api::builtins::find(self.package);
        Some(Rewriting {
            target: enhancer_target,
            input,
            cache_key,
            mode,
            label,
            inferable_params,
            bundle: self.bundle.filter(|_| use_bundle).cloned(),
            pinned_references: self.pinned_references.to_vec(),
            model: builtin.as_ref().map_or_else(|| self.package.to_owned(), |builtin| builtin.title()),
            in_form: builtin.and_then(|builtin| builtin.spec.prompting.form).is_some_and(|form| form.is_all_it_reads()),
        })
    }
}

/// Builds the Stage 1 semantic `PromptBundle` wire payload accepted by `_/prompt-enhancer/enhance`
/// in Qwen-4 mode (`cl-1851`): preserves semantic `<id>` / `<group>` mentions without premature
/// slot-label baking and attaches `available_assets`, `prompt_form`, `locked_params`, `ref_limits`,
/// and 1:1 ordered `images`.
pub(crate) fn build_bundle_enhancer_input(
    bundle: &PromptBundle,
    mode: &str,
    target_model: &str,
    guide_override: Option<String>,
    checkpoint_override: Option<String>,
    loras_override: Vec<String>,
    inferable_params: &[InferableParamSpec],
) -> Map<String, Value> {
    let mut input = Map::new();
    input.insert("prompt".into(), Value::String(bundle.human_prompt.clone()));
    if !bundle.available_assets.is_empty() {
        // Strip internal pass-through wire objects (`raw_ref`) and `metadata` before sending to Qwen-4.
        let wire_assets: Vec<AvailableAsset> = bundle
            .available_assets
            .iter()
            .cloned()
            .map(|mut asset| {
                asset.raw_ref = None;
                asset.metadata.clear();
                asset
            })
            .collect();
        input.insert(
            "available_assets".into(),
            serde_json::to_value(&wire_assets).unwrap_or_else(|_| json!([])),
        );
    }
    input.insert(
        "prompt_form".into(),
        Value::String(bundle.prompt_form.as_str().to_owned()),
    );
    if !bundle.locked_params.is_empty() {
        input.insert("locked_params".into(), json!(bundle.locked_params));
    }
    if let Some(limits) = &bundle.ref_limits {
        input.insert("ref_limits".into(), json!(limits));
    }
    let image_digests: Vec<Value> = bundle
        .available_assets
        .iter()
        .filter(|a| a.kind.eq_ignore_ascii_case("image") && a.asset.starts_with("sha256:"))
        .map(|a| Value::String(a.asset.clone()))
        .collect();
    if !image_digests.is_empty() {
        input.insert("images".into(), Value::Array(image_digests));
    }
    // Only where the rewriter may have to say what happens in it.
    let motion = bundle.edit_mode.as_deref().map_or_else(|| inferable_params.iter().any(|param| param.name == "edit"), |edit| ["motion_transfer", "previs"].contains(&edit));
    if motion && let Some(clip) = bundle.available_assets.iter().find(|a| a.role == AssetRole::Edit && a.kind == "video" && a.asset.starts_with("sha256:")) {
        // A trimmed one isn't cut yet: behind its digest stand the frames (`compile_project_bundle`), for `rewritten` to cut.
        input.insert("clip".into(), json!(clip.asset));
    }
    input.insert("mode".into(), Value::String(mode.to_owned()));
    if !target_model.trim().is_empty() {
        input.insert("target_model".into(), Value::String(target_model.to_owned()));
    }
    if let Some(guide) = guide_override.filter(|g| !g.trim().is_empty()) {
        input.insert("guide".into(), Value::String(guide));
    }
    if let Some(ar) = bundle
        .aspect_ratio
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        input.insert("aspect_ratio".into(), Value::String(ar.to_owned()));
    }
    if let Some(neg) = bundle
        .negative_prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        input.insert("negative_prompt".into(), Value::String(neg.to_owned()));
    }
    if let Some(edit_mode) = bundle
        .edit_mode
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        input.insert("edit_mode".into(), Value::String(edit_mode.to_owned()));
    }
    if let Some(duration_s) = bundle.duration_s.filter(|d| d.is_finite() && *d > 0.0) {
        input.insert("duration_s".into(), json!(duration_s));
    }
    if let Some(generate_audio) = bundle.generate_audio {
        input.insert("generate_audio".into(), Value::Bool(generate_audio));
    }
    if let Some(hear_source_audio) = bundle.hear_source_audio {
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
        return resolve_prompt_guide(package, interface).map(|guide| ::api::guides::for_plain_text(package, guide));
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

fn is_unset_inferable(
    callable: &Callable,
    name: &str,
    explicit_fields: &BTreeSet<String>,
) -> bool {
    callable.field(name).is_some_and(Field::is_inferable)
        && !is_param_locked(callable, name, explicit_fields)
}

fn resolve_canonical_duration_s(
    callable: &Callable,
    primary: &Map<String, Value>,
    fallback: Option<&Map<String, Value>>,
    explicit_fields: &BTreeSet<String>,
) -> Option<f64> {
    if is_unset_inferable(callable, "duration_s", explicit_fields)
        || is_unset_inferable(callable, "duration", explicit_fields)
    {
        return None;
    }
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
    explicit_fields: &BTreeSet<String>,
) -> Option<bool> {
    if is_unset_inferable(callable, name, explicit_fields) {
        return None;
    }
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

/// Layer 1: Deterministically compiles a project box's Cozy canvas prompt into BOTH:
/// - Stage 1 semantic [`PromptBundle`] (preserving `<ashlyn>`, `<Edit:Photo>`, `<Face:ashlyn>`
///   without premature slot-label baking, `cl-1851`), used for Qwen-4 and Stage 2B direct-send, and
/// - Legacy [`CanonicalPrompt`] (pre-rendered native labels), used for `mode == "official"`
///   upsamplers and legacy custom `.wasm` enhancers.
pub(crate) fn compile_project_bundle(
    call: &binder::Call<'_>,
    pinned_references: &[String],
) -> Result<Option<(PromptBundle, CanonicalPrompt)>, Error> {
    let Some(primary_field) = binder::primary_prompt_field(call.callable) else {
        return Ok(None);
    };
    let mut raw_call = *call;
    raw_call.enhanced = None;
    let bound = binder::bind(&raw_call)?;
    let explicit_fields = collect_explicit_fields(call.fields);
    // A trimmed plate isn't cut yet, so its clip and range say which it is.
    let plate = file_at(&bound.payload, "plate").and_then(|file| match file.strip_prefix(binder::CUT) {
        Some(n) => bound.cuts.get(n.parse::<usize>().ok()?).map(|cut| format!("{} {}", cut.source, cut.range)),
        None => file.starts_with("sha256:").then(|| file.to_owned()),
    });
    let edits = plate.map(|plate| ("video", plate));
    let empty_kinds = HashMap::new();
    let Some(canon) = canonical(call.callable, &bound.payload, call.fields, edits.clone(), &explicit_fields, &empty_kinds) else {
        return Ok(None);
    };
    let human_prompt = binder::semantic_human_prompt(call).unwrap_or_else(|| canon.prompt.clone());
    // It's written in full already.
    if ::api::guides::written_in_form(call.package, &human_prompt) {
        return Ok(None);
    }
    let bundle = build_prompt_bundle(
        call.package,
        call.callable,
        primary_field,
        &bound.payload,
        call.fields,
        &explicit_fields,
        &human_prompt,
        &canon,
        edits,
        pinned_references,
        &empty_kinds,
    );
    Ok(Some((bundle, canon)))
}

/// Compiles a bound `cozy run` request payload into BOTH Stage 1 [`PromptBundle`] (using
/// `raw_prompt_text` captured after `Doc::worded` / mention normalization when available) and
/// [`CanonicalPrompt`].
pub(crate) fn compile_bound_bundle(
    package: &str,
    callable: &Callable,
    payload: &Map<String, Value>,
    raw_prompt_text: Option<&str>,
    explicit_fields: &BTreeSet<String>,
    media_kinds: &HashMap<&str, &str>,
) -> Option<(PromptBundle, CanonicalPrompt)> {
    let primary_field = binder::primary_prompt_field(callable)?;
    let references = payload
        .get(primary_field)
        .map(needs::labels::references)
        .unwrap_or_default();
    let given = |asset: &str, role: Option<&str>| {
        references.iter().any(|one| {
            one.get("file").and_then(Value::as_str) == Some(asset)
                && role.is_none_or(|role| one.get("role").and_then(Value::as_str) == Some(role))
        })
    };
    let held = |at| file_at(payload, at).filter(|file| file.starts_with("sha256:"));
    let edits = held("plate")
        .filter(|plate| !given(plate, Some("edit")))
        .map(|plate| ("video", plate.to_owned()))
        .or_else(|| {
            held("image")
                .filter(|image| !given(image, None))
                .map(|image| ("image", image.to_owned()))
        });
    let mut canon = canonical(callable, payload, payload, edits.clone(), explicit_fields, media_kinds)?;
    canon.edit_mode = if is_unset_inferable(callable, "edit", explicit_fields) {
        None
    } else {
        words_of(payload.get("edit"))
    };
    let human_prompt = raw_prompt_text
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| canon.prompt.clone());
    let bundle = build_prompt_bundle(
        package,
        callable,
        primary_field,
        payload,
        payload,
        explicit_fields,
        &human_prompt,
        &canon,
        edits,
        &[],
        media_kinds,
    );
    Some((bundle, canon))
}

/// Pick a unique ID for a synthetic `slot_only` context asset so it never collides with a
/// selectable user reference asset (or character group) of the same normalized name (`cl-1851`).
fn unique_slot_only_id(existing: &[AvailableAsset], preferred: &str) -> String {
    let collides = |candidate: &str| {
        let key = ::api::invocation_plan::asset_key(candidate);
        existing.iter().any(|a| {
            ::api::invocation_plan::asset_key(&a.id) == key
                || a.group
                    .as_deref()
                    .is_some_and(|g| ::api::invocation_plan::asset_key(g) == key)
        })
    };
    if !collides(preferred) {
        return preferred.to_owned();
    }
    let prefixed = format!("slot.{preferred}");
    if !collides(&prefixed) {
        return prefixed;
    }
    for n in 2usize.. {
        let candidate = format!("slot.{preferred}.{n}");
        if !collides(&candidate) {
            return candidate;
        }
    }
    unreachable!()
}

#[allow(clippy::too_many_arguments)]
fn build_prompt_bundle(
    package: &str,
    callable: &Callable,
    primary_field: &str,
    payload: &Map<String, Value>,
    fields: &Map<String, Value>,
    explicit_fields: &BTreeSet<String>,
    human_prompt: &str,
    canon: &CanonicalPrompt,
    edits: Option<(&str, String)>,
    pinned_references: &[String],
    media_kinds: &HashMap<&str, &str>,
) -> PromptBundle {
    let prompt_spec = callable
        .request
        .fields
        .iter()
        .find(|f| f.name == primary_field)
        .and_then(|f| match f.ty.plain() {
            Type::Prompt(spec) => Some(spec),
            _ => None,
        });
    let prompt_refs = payload
        .get(primary_field)
        .map(needs::labels::references)
        .unwrap_or_default();
    let mut available_assets = binder::available_assets_from_references_with_kinds(
        &prompt_refs,
        pinned_references,
        media_kinds,
        prompt_spec,
    );

    // Top-level slot assets (`plate`, `image`, `first_frame`, `last_frame`) are shown to Qwen-4
    // for visual context with `slot_only: true` without entering `prompt.references[]`.
    if let Some((kind, asset)) = edits {
        let preferred = if kind == "video" { "plate" } else { "source_image" };
        let id = unique_slot_only_id(&available_assets, preferred);
        available_assets.insert(
            0,
            AvailableAsset {
                id,
                group: None,
                kind: kind.to_owned(),
                role: AssetRole::Edit,
                asset,
                description: None,
                mentioned: true,
                locked_edit: true,
                locked_include: true,
                slot_only: true,
                asset_type: None,
                metadata: Map::new(),
                raw_ref: None,
            },
        );
    }
    for (slot_name, role) in [
        ("first_frame", AssetRole::FirstFrame),
        ("last_frame", AssetRole::LastFrame),
    ] {
        if let Some(asset) = file_at(payload, slot_name).filter(|f| f.starts_with("sha256:"))
            && !available_assets
                .iter()
                .any(|a| a.asset == asset && a.role == role)
        {
            let id = unique_slot_only_id(&available_assets, slot_name);
            available_assets.push(AvailableAsset {
                id,
                group: None,
                kind: "image".to_owned(),
                role,
                asset: asset.to_owned(),
                description: None,
                mentioned: true,
                locked_edit: false,
                locked_include: false,
                slot_only: true,
                asset_type: None,
                metadata: Map::new(),
                raw_ref: None,
            });
        }
    }

    // Include ONLY prompt-relevant / inferable scalar parameters in `locked_params` (never `seed`,
    // non-inferable sampler knobs like `steps`/`cfg`, or raw file hashes) so multi-seed /
    // parameter-sweep runs share the exact same Qwen-4 rewrite & cache key (`cl-1851`).
    const PROSE_AFFECTING_PARAMS: &[&str] = &[
        "aspect_ratio",
        "duration_s",
        "duration",
        "generate_audio",
        "hear_source_audio",
        "edit",
    ];
    let locked_params: BTreeMap<String, Value> = callable
        .request
        .fields
        .iter()
        .filter(|field| {
            let is_prose_param = PROSE_AFFECTING_PARAMS.contains(&field.name.as_str());
            let is_inferable_scalar = field.is_inferable()
                && !matches!(
                    field.ty.plain(),
                    Type::Asset(_)
                        | Type::Media { .. }
                        | Type::Prompt(_)
                        | Type::Seed
                        | Type::Model
                        | Type::Tree
                        | Type::Pickup(_)
                )
                && field.name != "seed"
                // No words differ for a size (cl-1806).
                && !["megapixels", KEEP_SIZE].contains(&field.name.as_str());
            (is_prose_param || is_inferable_scalar)
                && ::api::param_inference::is_param_locked(callable, &field.name, explicit_fields)
        })
        .filter_map(|field| {
            let v = fields
                .get(&field.name)
                .or_else(|| field.aliases().find_map(|alias| fields.get(alias)))
                .or_else(|| payload.get(&field.name))?
                .clone();
            if v.is_null() || v.as_str().is_some_and(|s| s.trim().starts_with("sha256:")) {
                return None;
            }
            Some((field.name.clone(), v))
        })
        .collect();
    let inferable_params = collect_inferable_params(callable, fields, explicit_fields);
    let form = binder::prompt_form_for_package(package);
    let target_model = format!(
        "{}/{}",
        package.trim().strip_prefix("_/").unwrap_or(package.trim()),
        callable.name
    );

    let mut bundle = PromptBundle {
        human_prompt: human_prompt.to_owned(),
        available_assets,
        target_model,
        prompt_form: form.kind(),
        locked_params,
        inferable_params,
        ref_limits: RefLimits::for_callable_with_edit_mode(
            package,
            callable,
            prompt_spec,
            canon.edit_mode.as_deref(),
        ),
        edit_mode: canon.edit_mode.clone(),
        negative_prompt: canon.negative_prompt.clone(),
        aspect_ratio: canon.aspect_ratio.clone(),
        duration_s: canon.duration_s,
        generate_audio: canon.generate_audio,
        hear_source_audio: canon.hear_source_audio,
    };
    bundle.lock_required_single_reference();
    bundle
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
/// `payload` leaves out; `edits`, the kind and file of what it works on, where that isn't in the prompt; `explicit_fields`, the user-locked
/// fields so unset inferable fields are omitted instead of backfilled with schema defaults (`cl-1844`).
fn canonical(
    callable: &Callable,
    payload: &Map<String, Value>,
    fields: &Map<String, Value>,
    edits: Option<(&str, String)>,
    explicit_fields: &BTreeSet<String>,
    media_kinds: &HashMap<&str, &str>,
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
        let kind = one
            .as_object()
            .map(|obj| binder::infer_reference_kind(obj, media_kinds, spec))
            .unwrap_or_else(|| "image".to_owned());
        CanonicalMedia {
            slot: idx + 1,
            role: said("role").unwrap_or("reference").to_owned(),
            kind,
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
    let edit_mode = if is_unset_inferable(callable, "edit", explicit_fields) {
        None
    } else {
        edits.as_ref().and_then(|_| request.get("edit")?.as_str().map(str::to_owned))
    };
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
        aspect_ratio: if is_unset_inferable(callable, "aspect_ratio", explicit_fields) {
            None
        } else {
            words_of(bound("aspect_ratio"))
        },
        duration_s: resolve_canonical_duration_s(callable, payload, Some(fields), explicit_fields),
        generate_audio: resolve_canonical_bool(callable, "generate_audio", payload, Some(fields), explicit_fields),
        hear_source_audio: resolve_canonical_bool(callable, "hear_source_audio", payload, Some(fields), explicit_fields),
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
/// `cozy run` payload, strictly honoring alias-aware `explicit_fields` precedence and
/// `allowed_specs` allowlisting (`xs-291`). Returns the exact map of applied parameters for
/// provenance recording.
pub(crate) fn apply_inferred_params_to_payload(
    callable: Option<&Callable>,
    payload: &mut Map<String, Value>,
    inferred: &BTreeMap<String, Value>,
    allowed_specs: &[InferableParamSpec],
    explicit_fields: &BTreeSet<String>,
) -> BTreeMap<String, Value> {
    let has_edit_frame = explicit_fields.contains("edit_frame")
        || payload.get("edit_frame").is_some_and(|v| !v.is_null());
    let has_first_frame = explicit_fields.contains("first_frame")
        || payload.get("first_frame").is_some_and(|v| !v.is_null());
    let mut applied = BTreeMap::new();
    for (key, raw_val) in inferred {
        let locked = match callable {
            Some(c) => is_param_locked(c, key, explicit_fields),
            None => explicit_fields.contains(key),
        };
        let sized = key == KEEP_SIZE && (has_edit_frame || has_first_frame || callable.is_some_and(|c| sized_by_hand(c, explicit_fields)));
        if locked || sized || (key == "aspect_ratio" && (has_edit_frame || has_first_frame)) {
            continue;
        }
        let Some(spec) = allowed_specs.iter().find(|s| s.name == *key) else {
            continue;
        };
        let Some(clean) = sanitize_param_value(raw_val, spec) else {
            continue;
        };
        let alias_in_payload = callable.is_some_and(|c| {
            c.field(key).is_some_and(|f| {
                f.aliases()
                    .any(|alias| payload.get(alias).is_some_and(|v| !v.is_null()))
            })
        });
        if !alias_in_payload && !payload.get(key).is_some_and(|v| !v.is_null()) {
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
                        references: None,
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
                        references: None,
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
                        references: None,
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
                Ok(EnhancerPackageReply { prompt: "Rewritten.".into(), rewriter: None, rewriter_label: None, checkpoint: "ckpt".into(), references: None, params: BTreeMap::new() })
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
                        references: None,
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
                        references: None,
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
                    references: None,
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
                    Ok(EnhancerPackageReply { prompt: words.into(), rewriter: None, rewriter_label: None, checkpoint: String::new(), references: None, params: BTreeMap::new() })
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
        assert!(custom_guide.contains("MiniMax-H3-Image"));
    }

    /// A negative prompt that names only a box that's gone is bound to nothing: the rewriter isn't told the name instead.
    #[test]
    fn what_binding_leaves_nothing_of_isnt_told_as_typed() {
        let tool = ::api::builtins::find("qwen-image-2").unwrap().interface().callables.into_iter().find(|it| it.name == "image").unwrap();
        let fields = |negative: Value| Map::from_iter([("prompt".to_owned(), json!("A fox")), ("negative_prompt".to_owned(), negative)]);
        let (no_fields, no_kinds) = (BTreeSet::new(), HashMap::new());
        let told = |payload: &Map<String, Value>| canonical(&tool, payload, &fields(json!("<Fog>")), None, &no_fields, &no_kinds).unwrap().negative_prompt;
        assert_eq!(told(&fields(json!(""))), None);
        assert_eq!(told(&Map::from_iter([("prompt".to_owned(), json!("A fox"))])).as_deref(), Some("<Fog>"));
    }

    #[test]
    fn compile_bound_bundle_covers_map_refs_plate_and_standalone_image() {
        let no_kinds = HashMap::new();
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
        let (_, map_canonical) = compile_bound_bundle(
            klein.package,
            klein_call,
            &map_payload,
            None,
            &collect_explicit_fields(&map_payload),
            &no_kinds,
        )
        .expect("map-form references compiled");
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
        let (_, upscale_canonical) = compile_bound_bundle(
            qwen2.package,
            upscale_call,
            &upscale_payload,
            None,
            &collect_explicit_fields(&upscale_payload),
            &no_kinds,
        )
        .expect("upscale compiled");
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
        let (_, plate_canonical) = compile_bound_bundle(
            h3.package,
            edit_call,
            &plate_payload,
            None,
            &collect_explicit_fields(&plate_payload),
            &no_kinds,
        )
        .expect("plate compiled");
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
        let no_kinds = HashMap::new();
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
        assert!(compile_bound_bundle(qwen2.package, qwen2_call, &blank_payload, None, &collect_explicit_fields(&blank_payload), &no_kinds).is_none());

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
        assert!(compile_bound_bundle(qwen2.package, qwen2_call, &cjk_payload, None, &collect_explicit_fields(&cjk_payload), &no_kinds).is_some());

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
        assert!(compile_bound_bundle(qwen2.package, qwen2_call, &guided_payload, None, &collect_explicit_fields(&guided_payload), &no_kinds).is_some());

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
        assert!(compile_bound_bundle(qwen2.package, qwen2_call, &multi_payload, None, &collect_explicit_fields(&multi_payload), &no_kinds).is_some());
    }

    #[tokio::test]
    async fn inferable_params_cache_key_validation_and_user_locked_precedence() {
        let qwen2 = ::api::builtins::find("qwen-image-2").expect("qwen-image-2");
        let qwen2_iface = qwen2.interface();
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

        // 1. What's unset is asked about; a shape and a size set by hand aren't, nor whether to keep the original's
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
            bundle: None,
            pinned_references: &[],
            explicit_inputs: &unset_inputs,
            explicit_fields: None,
            mode: EnhancerMode::Qwen4,
        }
        .rewriting()
        .expect("rewriting built");
        assert_eq!(
            rw_unset.inferable_params.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(),
            vec!["aspect_ratio", "megapixels", "keep_size"]
        );
        assert!(rw_unset.input.contains_key("inferable_params"));

        let locked_inputs = Map::from_iter([
            ("prompt".into(), json!("a wide panoramic sunset")),
            ("aspect_ratio".into(), json!("1:1")),
            ("megapixels".into(), json!(2)),
        ]);
        let rw_locked = PromptFor {
            package: qwen2.package,
            entrypoint: "image",
            model_target: "qwen-image-2/image",
            callable: qwen2_call,
            interface: Some(&qwen2_iface),
            made: &Map::new(),
            canonical: &canonical,
            bundle: None,
            pinned_references: &[],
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
                        references: None,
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

        // 3. `apply_inferred_params_to_payload` sets what's unset and never what's explicit (including aliases).
        let inferred = BTreeMap::from([("aspect_ratio".into(), json!("16:9"))]);
        let allowed = &rw_unset.inferable_params;
        let mut payload = Map::from_iter([("aspect_ratio".into(), json!("1:1"))]);
        let explicit = BTreeSet::from(["aspect_ratio".to_owned()]);
        assert!(
            apply_inferred_params_to_payload(Some(qwen2_call), &mut payload, &inferred, allowed, &explicit)
                .is_empty()
        );
        assert_eq!(payload["aspect_ratio"], json!("1:1"));
        payload.clear();
        assert_eq!(
            apply_inferred_params_to_payload(Some(qwen2_call), &mut payload, &inferred, allowed, &BTreeSet::new()),
            inferred
        );
        assert_eq!(payload["aspect_ratio"], json!("16:9"));

        // Megapixels set by hand win over the original's size, which was read before they were.
        let kept = BTreeMap::from([("megapixels".into(), json!(1.98)), ("keep_size".into(), json!(true))]);
        payload.clear();
        assert_eq!(apply_inferred_params_to_payload(Some(qwen2_call), &mut payload, &kept, allowed, &BTreeSet::new()), kept);
        payload = Map::from_iter([("megapixels".into(), json!(8))]);
        assert!(apply_inferred_params_to_payload(Some(qwen2_call), &mut payload, &kept, allowed, &BTreeSet::from(["megapixels".to_owned()])).is_empty());

        // Alias lock (`duration=` blocks inferred `duration_s` on `minimax-h3/generate`).
        let h3_iface = ::api::builtins::find("minimax-h3").expect("minimax-h3").interface();
        let h3_gen = h3_iface.callables.iter().find(|c| c.name == "generate").unwrap();
        let h3_allowed = collect_inferable_params(h3_gen, &Map::new(), &BTreeSet::new());
        let h3_inferred = BTreeMap::from([
            ("duration_s".into(), json!(12.0)),
            ("generate_audio".into(), json!(false)),
        ]);
        let mut alias_payload = Map::new();
        let alias_explicit = BTreeSet::from(["duration".to_owned()]);
        let alias_applied = apply_inferred_params_to_payload(
            Some(h3_gen),
            &mut alias_payload,
            &h3_inferred,
            &h3_allowed,
            &alias_explicit,
        );
        assert_eq!(alias_applied, BTreeMap::from([("generate_audio".into(), json!(false))]));
        assert!(!alias_payload.contains_key("duration_s"));
        assert_eq!(alias_payload["generate_audio"], json!(false));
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

        let no_kinds = HashMap::new();
        // 1. Unset `minimax-h3/generate` omits inferable `duration_s`/`generate_audio`/`hear_source_audio`
        //    from `CanonicalPrompt` so the user JSON never contradicts `inferable_params` (`cl-1844`).
        let gen_unset_payload: Map<String, Value> = serde_json::from_value(json!({
            "prompt": { "text": "A sailboat crossing calm turquoise water." }
        }))
        .unwrap();
        let gen_unset_explicit = collect_explicit_fields(&gen_unset_payload);
        let (gen_unset_bundle, gen_unset) =
            compile_bound_bundle(h3.package, gen_call, &gen_unset_payload, None, &gen_unset_explicit, &no_kinds).unwrap();
        assert_eq!(gen_unset.duration_s, None);
        assert_eq!(gen_unset.generate_audio, None);
        assert_eq!(gen_unset.hear_source_audio, None);
        let gen_unset_rw = PromptFor {
            package: h3.package,
            entrypoint: "generate",
            model_target: "minimax-h3/generate",
            callable: gen_call,
            interface: Some(&h3_iface),
            made: &Map::new(),
            canonical: &gen_unset,
            bundle: Some(&gen_unset_bundle),
            pinned_references: &[],
            explicit_inputs: &gen_unset_payload,
            explicit_fields: Some(&gen_unset_explicit),
            mode: EnhancerMode::Qwen4,
        }
        .rewriting()
        .expect("rewriting built");
        assert_eq!(
            gen_unset_rw.inferable_params.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(),
            vec!["duration_s", "hear_source_audio", "generate_audio"]
        );
        assert!(!gen_unset_rw.input.contains_key("duration_s"));
        assert!(!gen_unset_rw.input.contains_key("generate_audio"));
        assert!(!gen_unset_rw.input.contains_key("hear_source_audio"));

        // 1b. Project `--pickup` renders supply `pickup` out-of-band via `next.take.pickup`;
        //     `prompt_inputs_with_pickup` offers `carried_frames` (`When("pickup")`) to Qwen-4
        //     with a distinct cache key, while explicit `carried_frames` stays locked (`cl-1844`).
        let pickup_inputs = prompt_inputs_with_pickup(&gen_unset_payload, true);
        let gen_pickup_rw = PromptFor {
            package: h3.package,
            entrypoint: "generate",
            model_target: "minimax-h3/generate",
            callable: gen_call,
            interface: Some(&h3_iface),
            made: &Map::new(),
            canonical: &gen_unset,
            bundle: Some(&gen_unset_bundle),
            pinned_references: &[],
            explicit_inputs: pickup_inputs.as_ref(),
            explicit_fields: Some(&gen_unset_explicit),
            mode: EnhancerMode::Qwen4,
        }
        .rewriting()
        .expect("pickup rewriting built");
        assert_eq!(
            gen_pickup_rw
                .inferable_params
                .iter()
                .map(|s| s.name.as_str())
                .collect::<Vec<_>>(),
            vec![
                "duration_s",
                "hear_source_audio",
                "generate_audio",
                "carried_frames",
            ]
        );
        assert_ne!(gen_pickup_rw.cache_key, gen_unset_rw.cache_key);

        let mut explicit_with_carried = gen_unset_explicit.clone();
        explicit_with_carried.insert("carried_frames".to_owned());
        let gen_pickup_locked_rw = PromptFor {
            package: h3.package,
            entrypoint: "generate",
            model_target: "minimax-h3/generate",
            callable: gen_call,
            interface: Some(&h3_iface),
            made: &Map::new(),
            canonical: &gen_unset,
            bundle: Some(&gen_unset_bundle),
            pinned_references: &[],
            explicit_inputs: pickup_inputs.as_ref(),
            explicit_fields: Some(&explicit_with_carried),
            mode: EnhancerMode::Qwen4,
        }
        .rewriting()
        .expect("pickup locked rewriting built");
        assert!(
            !gen_pickup_locked_rw
                .inferable_params
                .iter()
                .any(|s| s.name == "carried_frames"),
            "explicit carried_frames must stay locked on pickup renders"
        );

        // 2. Explicit overrides (15s, muted) plumb through `build_enhancer_input`, suppress `inferable_params`,
        //    and produce a distinct cache key.
        let gen_15_muted_payload: Map<String, Value> = serde_json::from_value(json!({
            "prompt": { "text": "A sailboat crossing calm turquoise water." },
            "duration_s": 15.0,
            "generate_audio": false,
            "hear_source_audio": false
        }))
        .unwrap();
        let gen_15_explicit = collect_explicit_fields(&gen_15_muted_payload);
        let (_, gen_15_muted) =
            compile_bound_bundle(h3.package, gen_call, &gen_15_muted_payload, None, &gen_15_explicit, &no_kinds).unwrap();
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
            gen_unset.cache_key("minimax-h3/generate", &EnhancerMode::Qwen4, "g"),
            gen_15_muted.cache_key("minimax-h3/generate", &EnhancerMode::Qwen4, "g")
        );

        // 3. Unset `minimax-h3/edit` omits inferable `edit_mode`/`generate_audio`/`hear_source_audio`, and has no length to say;
        //    explicit `edit` populates `edit_mode` and removes `edit` from `inferable_params`.
        let edit_payload: Map<String, Value> = serde_json::from_value(json!({
            "plate": "sha256:cccc",
            "prompt": { "text": "Replace the jacket with a dark wool coat." }
        }))
        .unwrap();
        let edit_explicit = collect_explicit_fields(&edit_payload);
        let (_, edit_canonical) =
            compile_bound_bundle(h3.package, edit_call, &edit_payload, None, &edit_explicit, &no_kinds).unwrap();
        assert_eq!(edit_canonical.edit_mode, None);
        assert_eq!(edit_canonical.duration_s, None);
        assert_eq!(edit_canonical.generate_audio, None);
        assert_eq!(edit_canonical.hear_source_audio, None);

        let edit_locked_payload: Map<String, Value> = serde_json::from_value(json!({
            "plate": "sha256:cccc",
            "edit": "character_swap",
            "prompt": { "text": "Replace the jacket with a dark wool coat." }
        }))
        .unwrap();
        let edit_locked_explicit = collect_explicit_fields(&edit_locked_payload);
        let (_, edit_locked) =
            compile_bound_bundle(h3.package, edit_call, &edit_locked_payload, None, &edit_locked_explicit, &no_kinds).unwrap();
        assert_eq!(edit_locked.edit_mode.as_deref(), Some("character_swap"));
        assert_eq!(edit_locked.duration_s, None);

        // 4. Explicit `"duration_s": null` never shadows `"duration": 15.0` (alias locks `duration_s`).
        let null_shadow_payload: Map<String, Value> = serde_json::from_value(json!({
            "prompt": { "text": "A sailboat crossing calm turquoise water." },
            "duration_s": null,
            "duration": 15.0
        }))
        .unwrap();
        let null_shadow_explicit = collect_explicit_fields(&null_shadow_payload);
        let (_, null_shadow) =
            compile_bound_bundle(h3.package, gen_call, &null_shadow_payload, None, &null_shadow_explicit, &no_kinds).unwrap();
        assert_eq!(null_shadow.duration_s, Some(15.0));
        assert_eq!(null_shadow.generate_audio, None);
        assert_eq!(null_shadow.hear_source_audio, None);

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
        let (_, img_canonical) = compile_bound_bundle(
            klein.package,
            klein_call,
            &img_payload,
            None,
            &collect_explicit_fields(&img_payload),
            &no_kinds,
        )
        .unwrap();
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
                            references: None,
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
                            references: None,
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
                            references: None,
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
                            references: None,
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

    #[tokio::test]
    async fn different_seed_steps_and_file_fields_reuse_cached_rewrite_with_single_call() {
        let qwen2 = ::api::builtins::find("qwen-image-2").expect("qwen-image-2");
        let qwen2_iface = qwen2.interface();
        let qwen2_call = qwen2_iface
            .callables
            .iter()
            .find(|c| c.name == "generate")
            .unwrap();
        let no_kinds = HashMap::new();

        let make_rewriting = |seed: u64, steps: u64| {
            let payload: Map<String, Value> = serde_json::from_value(json!({
                "prompt": "A red fox trotting across fresh snow at dawn",
                "seed": seed,
                "steps": steps,
                "aspect_ratio": "16:9"
            }))
            .unwrap();
            let explicit = collect_explicit_fields(&payload);
            let (bundle, canonical) = compile_bound_bundle(
                qwen2.package,
                qwen2_call,
                &payload,
                Some("A red fox trotting across fresh snow at dawn"),
                &explicit,
                &no_kinds,
            )
            .expect("bundle compiled");
            assert!(
                !bundle.locked_params.contains_key("seed"),
                "seed must never enter locked_params: {:?}",
                bundle.locked_params
            );
            assert!(
                !bundle.locked_params.contains_key("steps"),
                "non-inferable steps must never enter locked_params: {:?}",
                bundle.locked_params
            );
            assert_eq!(
                bundle.locked_params.get("aspect_ratio"),
                Some(&json!("16:9"))
            );
            PromptFor {
                package: qwen2.package,
                entrypoint: "generate",
                model_target: "qwen-image-2/generate",
                callable: qwen2_call,
                interface: Some(&qwen2_iface),
                made: &Map::new(),
                canonical: &canonical,
                bundle: Some(&bundle),
                pinned_references: &[],
                explicit_inputs: &payload,
                explicit_fields: Some(&explicit),
                mode: EnhancerMode::Qwen4,
            }
            .rewriting()
            .expect("rewriting built")
        };

        let rw_a = make_rewriting(101, 20);
        let rw_b = make_rewriting(202, 40);
        assert_eq!(
            rw_a.cache_key, rw_b.cache_key,
            "runs differing only in seed/steps must share exact cache_key"
        );
        assert_eq!(rw_a.input, rw_b.input);

        let svc = EnhancerService::default();
        let calls = Arc::new(AtomicUsize::new(0));
        for (idx, rw) in [rw_a, rw_b].into_iter().enumerate() {
            let calls_clone = Arc::clone(&calls);
            let outcome = svc
                .enhance_with_bundle(
                    "proj",
                    rw.cache_key,
                    &rw.mode,
                    rw.label,
                    rw.inferable_params,
                    rw.bundle,
                    rw.pinned_references,
                    false,
                    false,
                    None,
                    move |_, _| async move {
                        calls_clone.fetch_add(1, Ordering::SeqCst);
                        Ok(EnhancerPackageReply {
                            prompt: "A crisp winter dawn photograph of a red fox trotting across untouched snow.".into(),
                            rewriter: Some("qwen4".into()),
                            rewriter_label: Some("Qwen-4".into()),
                            checkpoint: "qwen4".into(),
                            references: Some(vec![]),
                            params: BTreeMap::new(),
                        })
                    },
                )
                .await
                .unwrap();
            match outcome {
                EnhanceOutcome::Enhanced(res) => {
                    assert_eq!(res.reused, idx == 1, "second seed/steps run must be a cache hit");
                }
                other => panic!("expected Enhanced, got {other:?}"),
            }
        }
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "two runs differing only in seed/steps must invoke the rewriter strictly once"
        );
    }
}
