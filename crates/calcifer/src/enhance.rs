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
    borrow::Cow,
    collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque},
    future::Future,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use ::api::{
    calcifer::On,
    canonical_prompt::{
        CanonicalMedia, CanonicalPrompt, EnhancerMode, guide_sha256, resolve_prompt_guide,
    },
    error::{Error, Kind},
    interface::{Callable, Field, Interface, Type},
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
    /// Written for [`Faces`]: only the face sheet of each Character goes with it.
    pub faces: bool,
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
            faces: self.faces,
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
    pub faces: bool,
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
            faces: obj.get("faces").and_then(Value::as_bool).unwrap_or_default(),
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
    /// What Qwen4 may rewrite instead, if the edit shows no more than faces.
    pub faces: Option<&'a Faces>,
    /// Raw inputs for this call (used to detect an `edit_frame` and derive explicit user-locked keys when `explicit_fields` is `None`).
    pub explicit_inputs: &'a Map<String, Value>,
    /// Optional pre-captured set of user-explicit fields (taken before schema defaults or
    /// normalization, e.g. on direct `cozy run`). When `None`, derived from `explicit_inputs`.
    pub explicit_fields: Option<&'a BTreeSet<String>>,
    pub mode: EnhancerMode,
}

/// An edit's request with only the face sheet of each Character, and its words as they were typed (xs-294).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct Faces {
    asked: String,
    prompt: String,
    media: Vec<CanonicalMedia>,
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
    /// What its model is called.
    pub(crate) fn reads(&self) -> String {
        if self.mode == EnhancerMode::Qwen4 { "Qwen4".into() } else { self.label.clone() }
    }

    /// What this rewrite is known by in `project`, to `EnhancerService::runs`.
    pub(crate) fn key(&self, project: &str) -> String { owned(project, &self.cache_key) }

    /// The same words written another way: they take the place of those written before (`cache_key`).
    fn anew(mut self) -> Self {
        self.input.insert("seed".into(), json!(fresh_seed()));
        self
    }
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
    pub cancel: Option<watch::Receiver<bool>>,
    /// Dropped once a run for it is in line, this one's or an earlier one's, or can't be yet as its machine is made ready: who waits for that hears it.
    pub in_line: Option<oneshot::Sender<()>>,
    /// Its box's turn to have a rewrite made ahead (cl-1766), kept until its run has ended or is being stopped: whoever asks may go while
    /// that is still being recorded.
    pub turn: Option<Turn>,
    /// Told its run, once there is one.
    pub began: Option<Box<dyn FnOnce(&crate::RunId) + Send + Sync>>,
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
        faces: None, explicit_inputs: &Map::new(), explicit_fields: None, mode,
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
/// Memoized, in-flight coalesced prompt enhancement service owned by [`Api`].
#[derive(Clone, Default)]
pub(crate) struct EnhancerService {
    cache: Arc<Mutex<CacheState>>,
    /// The newest rewrite under way of each key, with its number.
    in_flight: Arc<Mutex<HashMap<String, (u64, WeakShared<Rewrite>)>>>,
    /// Counts the rewrites as they begin: of two with one key, as a Refresh makes them, the later one's words count.
    numbers: Arc<AtomicU64>,
    /// The run that makes each rewrite under way, by its key, with its number.
    runs: Arc<Mutex<HashMap<String, (u64, crate::RunId)>>>,
    /// The keys of those whose rewriter gave no usable answer: asked again, each needs another seed, or it gives the same one.
    refused: Arc<Mutex<HashSet<String>>>,
}

/// A rewrite's place in `in_flight` by its key and number, until it ends or a newer one has it.
struct InFlight(EnhancerService, String, u64);

impl Drop for InFlight {
    fn drop(&mut self) {
        let mut in_flight = self.0.in_flight.lock().expect("enhancer in_flight lock");
        if in_flight.get(&self.1).is_some_and(|(number, _)| *number == self.2) {
            in_flight.remove(&self.1);
        }
        drop(in_flight);
        self.0.runs.lock().expect("enhancer runs lock").retain(|key, (number, _)| (&*key, *number) != (&self.1, self.2));
    }
}

impl EnhancerService {
    /// The run that rewrites the prompts `project` waits for under each key now (`Rewriting::key`).
    pub(crate) fn runs(&self) -> HashMap<String, crate::RunId> {
        self.runs.lock().expect("enhancer runs lock").iter().map(|(key, (_, run))| (key.clone(), run.clone())).collect()
    }

    /// `project` is let go, by a lock for one: how its prompts were rewritten isn't kept.
    pub(crate) fn forget(&self, project: &str) {
        let (its, mut cache) = (owned(project, ""), self.cache.lock().expect("enhancer cache lock"));
        cache.entries.retain(|key, _| !key.starts_with(&its));
        cache.order.retain(|key| !key.starts_with(&its));
        self.refused.lock().expect("refused lock").retain(|key| !key.starts_with(&its));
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
        mut in_line: Option<oneshot::Sender<()>>,
        run_enhancer: F,
    ) -> Result<EnhanceOutcome, Error>
    where
        F: FnOnce(Option<oneshot::Sender<()>>, u64) -> Fut,
        Fut: Future<Output = Result<EnhancerPackageReply, Error>> + Send + 'static,
    {
        if *mode == EnhancerMode::Off {
            return Ok(EnhanceOutcome::Off);
        }

        let cache_key = owned(project, &cache_key);
        let reused = |hit: EnhancedResult| {
            EnhanceOutcome::Enhanced(EnhancedResult {
                reused: true,
                timing_ms: 0,
                ..hit
            })
        };
        let hit = self.cache.lock().expect("enhancer cache lock").get(&cache_key).cloned();
        if let Some(hit) = hit.filter(|_| !force) {
            return Ok(reused(hit));
        }

        // Join an existing in-flight call for the same cache key (e.g. Render arriving while
        // speculative blur/idle pre-enhance is already running) so zero duplicate work runs,
        // and dropping all waiters immediately cancels the underlying enhancement run (`cl-1539`).
        let mut asks = Some((fallback_label, allowed_params, run_enhancer));
        loop {
            let (rewrite, joined) = {
                let mut in_flight = self.in_flight.lock().expect("enhancer in_flight lock");
                match in_flight.get(&cache_key).filter(|_| !force).and_then(|(_, going)| going.upgrade()) {
                    Some(going) => {
                        // That one's run is in line, or as good as.
                        drop(in_line.take());
                        (going, true)
                    }
                    None => {
                        let (fallback_label, allowed_params, run_enhancer) = asks.take().expect("asked for itself once");
                        let number = self.numbers.fetch_add(1, Ordering::Relaxed);
                        let rewrite = self.rewrite(cache_key.clone(), number, mode.clone(), fallback_label, allowed_params, run_enhancer(in_line.take(), number));
                        in_flight.insert(cache_key.clone(), (number, rewrite.downgrade().expect("not polled yet")));
                        (rewrite, false)
                    }
                }
            };
            return match rewrite.await {
                Ok(done) if joined => Ok(reused(done)),
                Ok(done) => Ok(EnhanceOutcome::Enhanced(done)),
                // Made ahead, that one was put off until the Render, which this may be (cl-1754).
                Err(fail) if joined && fail.error.code == vlm::DEFERRED => continue,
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
    fn rewrite(
        &self,
        key: String,
        number: u64,
        mode: EnhancerMode,
        fallback_label: String,
        allowed_params: Vec<InferableParamSpec>,
        run_enhancer: impl Future<Output = Result<EnhancerPackageReply, Error>> + Send + 'static,
    ) -> Shared<Rewrite> {
        let place = InFlight(self.clone(), key, number);
        let scope = crate::private_io::current();
        let made = async move {
            let started_ms = crate::store::now_ms();
            let reply = run_enhancer.await.map_err(|error| {
                let note = format!(
                    "Prompt enhancement ({fallback_label}) skipped ({}); using raw prompt.",
                    error.message
                );
                RewriteError { error, note }
            })?;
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
                faces: reply.faces,
                params: validated_params,
            })
        };
        crate::private_io::context(scope, async move {
            let InFlight(service, key, number) = &place;
            let made = made.await;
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
            let Rewriting { target, mut input, cache_key, mode, label, inferable_params, model, in_form } = rewriting;
            let own = matches!(mode, EnhancerMode::Custom(_));
            let project = place.project.clone().unwrap_or_default();
            let in_line = place.in_line.take();
            let key = owned(&project, &cache_key);
            let (runs, by) = (self.runs.clone(), key.clone());
            if self.refused.lock().expect("refused lock").contains(&key) {
                input.insert("seed".into(), json!(fresh_seed()));
            }
            let outcome = self.enhance_with_params(&project, cache_key, &mode, label, inferable_params, force, hard_fail, in_line, |in_line, number| async move {
                if own {
                    without_unknown(&api, &place, &target, &mut input).await;
                }
                let began: Option<Box<dyn FnOnce(&crate::RunId) + Send + Sync>> =
                    Some(Box::new(move |run| {
                        let mut runs = runs.lock().expect("enhancer runs lock");
                        if runs.get(&by).is_none_or(|(newer, _)| *newer < number) {
                            runs.insert(by, (number, run.clone()));
                        }
                    }));
                EnhancerPackageReply::from_result_value(&vlm::run_json_call(&api, Place { in_line, began, ..place }, &target, input).await?)
            })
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

/// What came after the first rewriters: a person's own that doesn't declare one of these would refuse the whole call for it.
const LATER: [&str; 2] = ["seed", "inferable_params"];

/// Takes from `input` what a person's own rewriter doesn't declare of [`LATER`] (cl-1740). If its package can't be read here, the call itself
/// says why.
async fn without_unknown(api: &Arc<Api>, place: &Place, target: &str, input: &mut Map<String, Value>) {
    let on = place.on.first().cloned().unwrap_or_else(|| On::Machine("local".into()));
    let Ok(package) = crate::project::host::Host::new(api).read_published(&place.hub, target, &on).await else { return };
    let function = target.split('@').next().and_then(|target| target.rsplit('/').next()).unwrap_or_default();
    let interface = Interface::parse(package.document()).ok();
    let Some(callable) = interface.as_ref().and_then(|interface| interface.callables.iter().find(|callable| callable.name == function)) else { return };
    if !callable.request.open {
        LATER.iter().filter(|field| !callable.has_field(field)).for_each(|field| drop(input.remove(*field)));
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

        // Only Cozy's own enhancer is asked which it takes, and Qwen4 is what chooses.
        let faces = self.faces.filter(|_| mode == EnhancerMode::Qwen4);
        let cache_sig = guide_sha256(&format!(
            "{enhancer_target}|{guide_sig}|{}|{}|{inferable_sig}{}",
            checkpoint_override.as_deref().unwrap_or(""),
            loras_override.join(","),
            if faces.is_some() { "|faces" } else { "" }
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
        let mut input = build_enhancer_input(
            self.canonical,
            pkg_mode,
            &target_model,
            guide_override,
            checkpoint_override.or(official_checkpoint),
            loras_override,
            &inferable_params,
        );
        input.extend(faces.map(|faces| ("faces".to_owned(), json!(faces))));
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
    let explicit_fields = collect_explicit_fields(call.fields);
    // A trimmed plate isn't cut yet, so its clip and range say which it is.
    let plate = file_at(&bound.payload, "plate").and_then(|file| match file.strip_prefix(binder::CUT) {
        Some(n) => bound.cuts.get(n.parse::<usize>().ok()?).map(|cut| format!("{} {}", cut.source, cut.range)),
        None => file.starts_with("sha256:").then(|| file.to_owned()),
    });
    let edits = plate.map(|plate| ("video", plate));
    Ok(canonical(call.callable, &bound.payload, call.fields, edits, &explicit_fields))
}

/// What Qwen4 may rewrite instead of `whole`, which `call` compiled to. None: its model isn't known to go better so (`face_alone`), it edits no
/// picture or gives it another frame or shape, which may show more of a person than Qwen4 sees, or no Character's body sheet goes with it.
pub(crate) fn compile_faces(call: &binder::Call<'_>, whole: &CanonicalPrompt) -> Option<Faces> {
    whole.media.iter().find(|one| one.role == "edit").filter(|one| one.kind == "image")?;
    let framed = [binder::EDIT_FRAME_FIELD, "aspect_ratio"].iter().any(|at| call.fields.get(*at).is_some_and(|set| !set.is_null()));
    let able = ::api::guides::for_tool(call.package, None, None).is_some_and(|guide| guide.capabilities.iter().any(|can| can == "face_alone"));
    if framed || !able {
        return None;
    }
    let faces = EnhancedPrompt { faces: true, ..Default::default() };
    let bound = binder::bind(&binder::Call { enhanced: Some(&faces), ..*call }).ok()?;
    let close = canonical(call.callable, &bound.payload, call.fields, None, &collect_explicit_fields(call.fields)).filter(|close| close.media.len() < whole.media.len())?;
    let asked = words_of(call.fields.get(binder::primary_prompt_field(call.callable)?))?;
    Some(Faces { asked, prompt: close.prompt, media: close.media })
}

/// Compiles an already-bound `cozy run` request payload into a [`CanonicalPrompt`] for direct CLI
/// / HTTP prompt enhancement (`cl-1496`).
pub(crate) fn compile_bound_prompt(
    callable: &Callable,
    payload: &Map<String, Value>,
    explicit_fields: &BTreeSet<String>,
) -> Option<CanonicalPrompt> {
    let references = payload.get(binder::primary_prompt_field(callable)?).map(needs::labels::references).unwrap_or_default();
    let given = |asset: &str, role: Option<&str>| references.iter().any(|one| {
        one.get("file").and_then(Value::as_str) == Some(asset) && role.is_none_or(|role| one.get("role").and_then(Value::as_str) == Some(role))
    });
    let held = |at| file_at(payload, at).filter(|file| file.starts_with("sha256:"));
    // The picture an upscale or an image-to-image starts from is shown to the rewriter as well, which the words may not say.
    let edits = held("plate").filter(|plate| !given(plate, Some("edit"))).map(|plate| ("video", plate.to_owned()))
        .or_else(|| held("image").filter(|image| !given(image, None)).map(|image| ("image", image.to_owned())));
    let mut prompt = canonical(callable, payload, payload, edits, explicit_fields)?;
    prompt.edit_mode = if is_unset_inferable(callable, "edit", explicit_fields) {
        None
    } else {
        words_of(payload.get("edit"))
    };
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
/// `payload` leaves out; `edits`, the kind and file of what it works on, where that isn't in the prompt; `explicit_fields`, the user-locked
/// fields so unset inferable fields are omitted instead of backfilled with schema defaults (`cl-1844`).
fn canonical(
    callable: &Callable,
    payload: &Map<String, Value>,
    fields: &Map<String, Value>,
    edits: Option<(&str, String)>,
    explicit_fields: &BTreeSet<String>,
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
                        faces: false,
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
                        faces: false,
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
                        faces: false,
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
                Ok(EnhancerPackageReply { prompt: "Rewritten.".into(), rewriter: None, rewriter_label: None, checkpoint: "ckpt".into(), faces: false, params: BTreeMap::new() })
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
                        faces: false,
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
                        faces: false,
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
                    faces: false,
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
                    Ok(EnhancerPackageReply { prompt: words.into(), rewriter: None, rewriter_label: None, checkpoint: String::new(), faces: false, params: BTreeMap::new() })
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
        let empty = BTreeSet::new();
        let told = |payload: &Map<String, Value>| canonical(&tool, payload, &fields(json!("<Fog>")), None, &empty).unwrap().negative_prompt;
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
        let map_canonical = compile_bound_prompt(
            klein_call,
            &map_payload,
            &collect_explicit_fields(&map_payload),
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
        let upscale_canonical = compile_bound_prompt(
            upscale_call,
            &upscale_payload,
            &collect_explicit_fields(&upscale_payload),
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
        let plate_canonical = compile_bound_prompt(
            edit_call,
            &plate_payload,
            &collect_explicit_fields(&plate_payload),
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
        assert!(
            compile_bound_prompt(qwen2_call, &blank_payload, &collect_explicit_fields(&blank_payload))
                .is_none()
        );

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
        assert!(
            compile_bound_prompt(qwen2_call, &cjk_payload, &collect_explicit_fields(&cjk_payload))
                .is_some()
        );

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
        assert!(
            compile_bound_prompt(qwen2_call, &guided_payload, &collect_explicit_fields(&guided_payload))
                .is_some()
        );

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
        assert!(
            compile_bound_prompt(qwen2_call, &multi_payload, &collect_explicit_fields(&multi_payload))
                .is_some()
        );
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
            faces: None,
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
            faces: None,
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
                        faces: false,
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

        // 1. Unset `minimax-h3/generate` omits inferable `duration_s`/`generate_audio`/`hear_source_audio`
        //    from `CanonicalPrompt` so the user JSON never contradicts `inferable_params` (`cl-1844`).
        let gen_unset_payload: Map<String, Value> = serde_json::from_value(json!({
            "prompt": { "text": "A sailboat crossing calm turquoise water." }
        }))
        .unwrap();
        let gen_unset_explicit = collect_explicit_fields(&gen_unset_payload);
        let gen_unset = compile_bound_prompt(gen_call, &gen_unset_payload, &gen_unset_explicit).unwrap();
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
            faces: None,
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
            faces: None,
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
            faces: None,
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
        let gen_15_muted =
            compile_bound_prompt(gen_call, &gen_15_muted_payload, &gen_15_explicit).unwrap();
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
        let edit_canonical = compile_bound_prompt(edit_call, &edit_payload, &edit_explicit).unwrap();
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
        let edit_locked =
            compile_bound_prompt(edit_call, &edit_locked_payload, &edit_locked_explicit).unwrap();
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
        let null_shadow =
            compile_bound_prompt(gen_call, &null_shadow_payload, &null_shadow_explicit).unwrap();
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
        let img_canonical =
            compile_bound_prompt(klein_call, &img_payload, &collect_explicit_fields(&img_payload))
                .unwrap();
        assert_eq!(img_canonical.duration_s, None);
        assert_eq!(img_canonical.generate_audio, None);
        assert_eq!(img_canonical.hear_source_audio, None);
    }
}
