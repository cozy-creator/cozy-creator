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
    collections::{BTreeMap, BTreeSet, HashMap, VecDeque},
    future::Future,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use ::api::{
    calcifer::On,
    canonical_prompt::{
        CanonicalMedia, CanonicalPrompt, EnhancerMode, guide_sha256, has_selectable_media,
        parse_raw_selected_slots, renumber_positional_label, resolve_prompt_guide,
        validate_selected_slots,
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

/// Monotonic counter mixed into forced Refresh enhancer seeds so rapid clicks never collide.
static REFRESH_SEED_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Generates a fresh non-zero 53-bit seed for forced Refresh enhancement (`cl-1740`),
/// mixing a monotonic counter with `now_ms()` via splitmix64 so back-to-back clicks never collide
/// and always bust Engine's `qwen4/ask` / `qwen3.5/ask` memoization cache.
fn next_refresh_seed() -> u64 {
    const MAX_SAFE_SEED: u64 = (1u64 << 53) - 1;
    let seq = REFRESH_SEED_COUNTER.fetch_add(1, Ordering::Relaxed);
    let now = crate::store::now_ms().max(0) as u64;
    let mut z = seq
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(now.wrapping_mul(0xD1B5_4A32_D192_ED03));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    let seed = (z ^ (z >> 31)) & MAX_SAFE_SEED;
    if seed == 0 { 1 } else { seed }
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
    /// 1-indexed media slots selected by dynamic reference-image selection (`xs-294`).
    /// Empty when dynamic selection was inactive or fell back to keeping all slots.
    pub selected_slots: Vec<usize>,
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
            selected_slots: self.selected_slots.clone(),
        }
    }
}

/// Decoded payload returned by `_/prompt-enhancer/enhance` or any compatible drop-in `.wasm`
/// prompt-enhancer package (`{ prompt, rewriter?, checkpoint?, rewriter_label?, params?, selected_slots? }`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct EnhancerPackageReply {
    pub prompt: String,
    pub rewriter: Option<String>,
    pub rewriter_label: Option<String>,
    pub checkpoint: String,
    pub params: BTreeMap<String, Value>,
    pub selected_slots: Option<Vec<usize>>,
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
        let selected_slots = match obj.get("selected_slots") {
            None | Some(Value::Null) => None,
            Some(raw) => match parse_raw_selected_slots(Some(raw)) {
                Some(slots) => Some(slots),
                None => {
                    return Err(Error::new(
                        Kind::Unavailable,
                        "enhance_invalid",
                        "prompt enhancer returned malformed selected_slots",
                    ));
                }
            },
        };
        Ok(Self {
            prompt,
            rewriter,
            rewriter_label,
            checkpoint,
            params,
            selected_slots,
        })
    }
}

/// Outcome of a Layer 2 enhancement attempt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum EnhanceOutcome {
    Enhanced(EnhancedResult),
    Skipped { note: String },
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
    target: String,
    pub(crate) input: Map<String, Value>,
    cache_key: String,
    pub(crate) mode: EnhancerMode,
    pub(crate) label: String,
    /// Exact user-unset inferable parameter specs sent to the enhancer (strict allowlist for
    /// validating returned `reply.params`, `xs-291`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) inferable_params: Vec<InferableParamSpec>,
    /// Compiled media slots sent to the enhancer (host fail-closed allowlist for validating
    /// `reply.selected_slots` and filtering bound payloads, `xs-294`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) media: Vec<CanonicalMedia>,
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
    pub cancel: Option<watch::Receiver<bool>>,
    /// Dropped once a run for it is in line, this one's or an earlier one's, or can't be yet as its machine is made ready: who waits for that hears it.
    pub in_line: Option<oneshot::Sender<()>>,
}

#[derive(Default)]
struct CacheState {
    entries: HashMap<String, EnhancedResult>,
    order: VecDeque<String>,
}

impl CacheState {
    fn get(&self, key: &str) -> Option<&EnhancedResult> {
        self.entries.get(key)
    }

    fn insert(&mut self, key: String, value: EnhancedResult) {
        if self.entries.contains_key(&key) {
            self.entries.insert(key, value);
            return;
        }
        if self.entries.len() >= MAX_CACHE_ENTRIES
            && let Some(oldest) = self.order.pop_front()
        {
            self.entries.remove(&oldest);
        }
        self.order.push_back(key.clone());
        self.entries.insert(key, value);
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
/// Memoized, in-flight coalesced prompt enhancement service owned by [`Api`].
#[derive(Clone, Default)]
pub(crate) struct EnhancerService {
    cache: Arc<Mutex<CacheState>>,
    in_flight: Arc<Mutex<HashMap<String, WeakShared<Rewrite>>>>,
}

/// A rewrite's place in `in_flight`, until it ends.
struct InFlight(EnhancerService, String);

impl Drop for InFlight {
    fn drop(&mut self) {
        self.0.in_flight.lock().expect("enhancer in_flight lock").remove(&self.1);
    }
}

impl EnhancerService {
    /// `project` is let go, by a lock for one: how its prompts were rewritten isn't kept.
    pub(crate) fn forget(&self, project: &str) {
        let (its, mut cache) = (owned(project, ""), self.cache.lock().expect("enhancer cache lock"));
        cache.entries.retain(|key, _| !key.starts_with(&its));
        cache.order.retain(|key| !key.starts_with(&its));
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
            |_| run_enhancer(),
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
        F: FnOnce(Option<oneshot::Sender<()>>) -> Fut,
        Fut: Future<Output = Result<EnhancerPackageReply, Error>> + Send + 'static,
    {
        self.enhance_with_options(
            project,
            cache_key,
            mode,
            fallback_label,
            allowed_params,
            Vec::new(),
            force,
            hard_fail,
            in_line,
            run_enhancer,
        )
        .await
    }

    /// Memoized + in-flight coalesced execution core with host defense-in-depth validation of
    /// returned `params` (`xs-291`) and `selected_slots` (`xs-294`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn enhance_with_options<F, Fut>(
        &self,
        project: &str,
        cache_key: String,
        mode: &EnhancerMode,
        fallback_label: String,
        allowed_params: Vec<InferableParamSpec>,
        allowed_media: Vec<CanonicalMedia>,
        force: bool,
        hard_fail: bool,
        mut in_line: Option<oneshot::Sender<()>>,
        run_enhancer: F,
    ) -> Result<EnhanceOutcome, Error>
    where
        F: FnOnce(Option<oneshot::Sender<()>>) -> Fut,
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
        let mut asks = Some((fallback_label, allowed_params, allowed_media, run_enhancer));
        loop {
            let (rewrite, joined) = {
                let mut in_flight = self.in_flight.lock().expect("enhancer in_flight lock");
                match in_flight.get(&cache_key).filter(|_| !force).and_then(WeakShared::upgrade) {
                    Some(going) => {
                        // That one's run is in line, or as good as.
                        drop(in_line.take());
                        (going, true)
                    }
                    None => {
                        let (fallback_label, allowed_params, allowed_media, run_enhancer) =
                            asks.take().expect("asked for itself once");
                        let rewrite = self.rewrite(
                            cache_key.clone(),
                            mode.clone(),
                            fallback_label,
                            allowed_params,
                            allowed_media,
                            run_enhancer(in_line.take()),
                        );
                        in_flight.insert(cache_key.clone(), rewrite.downgrade().expect("not polled yet"));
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
                Err(fail) => Ok(EnhanceOutcome::Skipped { note: fail.note }),
            };
        }
    }

    /// The rewrite `run_enhancer` makes, kept in the cache if it can be used.
    fn rewrite(
        &self,
        key: String,
        mode: EnhancerMode,
        fallback_label: String,
        allowed_params: Vec<InferableParamSpec>,
        allowed_media: Vec<CanonicalMedia>,
        run_enhancer: impl Future<Output = Result<EnhancerPackageReply, Error>> + Send + 'static,
    ) -> Shared<Rewrite> {
        let place = InFlight(self.clone(), key);
        let scope = crate::private_io::current();
        crate::private_io::context(scope, async move {
            let InFlight(service, key) = &place;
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
            let validated_slots = match reply.selected_slots {
                None => Vec::new(),
                Some(raw_slots) => {
                    if !has_selectable_media(&allowed_media) {
                        // Ignore redundant all-slot echo; fail closed if a package illegally dropped
                        // slots when no selectable character references existed.
                        let all_slots: Vec<usize> = allowed_media.iter().map(|m| m.slot).collect();
                        let raw_set: BTreeSet<usize> = raw_slots.iter().copied().collect();
                        let ordered_raw: Vec<usize> = allowed_media
                            .iter()
                            .filter(|m| raw_set.contains(&m.slot))
                            .map(|m| m.slot)
                            .collect();
                        if !allowed_media.is_empty()
                            && (ordered_raw != all_slots || raw_set.len() != all_slots.len())
                        {
                            return Err(RewriteError {
                                error: Error::new(
                                    Kind::Unavailable,
                                    "enhance_invalid",
                                    format!(
                                        "Prompt enhancement ({rewriter_label}) attempted to drop pinned references."
                                    ),
                                ),
                                note: format!(
                                    "Prompt enhancement ({rewriter_label}) attempted to drop pinned references; using raw prompt."
                                ),
                            });
                        }
                        Vec::new()
                    } else {
                        let Some(checked) = validate_selected_slots(&allowed_media, &raw_slots) else {
                            return Err(RewriteError {
                                error: Error::new(
                                    Kind::Unavailable,
                                    "enhance_invalid",
                                    format!(
                                        "Prompt enhancement ({rewriter_label}) returned out-of-range selected_slots."
                                    ),
                                ),
                                note: format!(
                                    "Prompt enhancement ({rewriter_label}) returned invalid reference selection; using raw prompt."
                                ),
                            });
                        };
                        let raw_set: BTreeSet<usize> = raw_slots.iter().copied().collect();
                        let ordered_raw: Vec<usize> = allowed_media
                            .iter()
                            .filter(|m| raw_set.contains(&m.slot))
                            .map(|m| m.slot)
                            .collect();
                        if checked != ordered_raw {
                            return Err(RewriteError {
                                error: Error::new(
                                    Kind::Unavailable,
                                    "enhance_invalid",
                                    format!(
                                        "Prompt enhancement ({rewriter_label}) attempted to drop a mandatory reference."
                                    ),
                                ),
                                note: format!(
                                    "Prompt enhancement ({rewriter_label}) dropped a required reference; using raw prompt."
                                ),
                            });
                        }
                        checked
                    }
                }
            };
            let done = EnhancedResult {
                prompt,
                rewriter,
                rewriter_label,
                checkpoint: reply.checkpoint,
                reused: false,
                timing_ms,
                params: validated_params,
                selected_slots: validated_slots,
            };
            service.cache.lock().expect("enhancer cache lock").insert(key.clone(), done.clone());
            Ok(done)
        })
        .boxed()
        .shared()
    }

    /// Builds the enhancer package invocation for `prompt`, attaching a fresh non-zero seed on
    /// `force: true` (Refresh) while omitting `seed` on normal/speculative calls so they stay
    /// deterministic and cacheable (`cl-1740`).
    pub(crate) fn prepare_rewriting(
        &self,
        prompt: &PromptFor<'_>,
        force: bool,
    ) -> Option<Rewriting> {
        prompt.rewriting_with_seed(force.then(next_refresh_seed))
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
        match self.prepare_rewriting(&prompt, force) {
            None => Ok(EnhanceOutcome::Off),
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
        let Rewriting {
            target,
            input,
            cache_key,
            mode,
            label,
            inferable_params,
            media,
        } = rewriting;
        let (api, project) = (api.clone(), place.project.clone().unwrap_or_default());
        let in_line = place.in_line.take();
        self.enhance_with_options(
            &project,
            cache_key,
            &mode,
            label,
            inferable_params,
            media,
            force,
            hard_fail,
            in_line,
            |in_line| async move {
                EnhancerPackageReply::from_result_value(
                    &vlm::run_json_call(&api, Place { in_line, ..place }, &target, input).await?,
                )
            },
        )
        .await
    }
}

impl PromptFor<'_> {
    /// The configured composable enhancer package's call for this prompt (default `_/prompt-enhancer/enhance`, or any custom
    /// `<org>/<pkg>/<fn>` `.wasm` package). None: it isn't rewritten.
    pub(crate) fn rewriting(&self) -> Option<Rewriting> {
        self.rewriting_with_seed(None)
    }

    /// Like [`Self::rewriting`], with an optional non-zero `seed` override (used on forced
    /// Refresh so Engine's LLM memoization and sampling produce a fresh variation while keeping
    /// the same `cache_key` so the refreshed prompt replaces the cached entry).
    pub(crate) fn rewriting_with_seed(&self, seed: Option<u64>) -> Option<Rewriting> {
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
            seed,
        );
        Some(Rewriting {
            target: enhancer_target,
            input,
            cache_key,
            mode,
            label,
            inferable_params,
            media: self.canonical.media.clone(),
        })
    }
}

/// Builds the typed wire payload accepted by `_/prompt-enhancer/enhance` and any compatible
/// drop-in `.wasm` prompt-enhancer package.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_enhancer_input(
    canonical: &CanonicalPrompt,
    mode: &str,
    target_model: &str,
    guide_override: Option<String>,
    checkpoint_override: Option<String>,
    loras_override: Vec<String>,
    inferable_params: &[InferableParamSpec],
    seed: Option<u64>,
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
    if let Some(expansion) = canonical
        .canvas_expansion
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        input.insert("canvas_expansion".into(), Value::String(expansion.to_owned()));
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
    if let Some(seed) = seed {
        input.insert("seed".into(), json!(seed));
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

/// Concise outward canvas-expansion description derived from `edit_frame` when `has_outpaint()`
/// is true (e.g. `"expanded outward (left +25%, right +25%; interior freely editable)"`).
/// Returns `None` when `edit_frame` is absent, identity, or a pure crop (`cl-1740`).
fn describe_canvas_expansion(
    edit_frame_val: Option<&Value>,
    prompt_text: &str,
    media: &[CanonicalMedia],
) -> Option<String> {
    const EXPAND_EPS: f64 = 1e-6;
    let ef_val = edit_frame_val?;
    let ef = strassen_media::edit_frame::EditFrame::from_value(ef_val)
        .ok()
        .flatten()?;
    if !ef.has_outpaint() {
        return None;
    }
    let mut sides = Vec::with_capacity(4);
    let push_side = |sides: &mut Vec<String>, side: &str, delta: f64| {
        if delta > EXPAND_EPS {
            let pct = (delta * 100.0).round().max(1.0) as u64;
            sides.push(format!("{side} +{pct}%"));
        }
    };
    push_side(&mut sides, "left", -ef.x);
    push_side(&mut sides, "right", ef.x + ef.w - 1.0);
    push_side(&mut sides, "top", -ef.y);
    push_side(&mut sides, "bottom", ef.y + ef.h - 1.0);
    if sides.is_empty() {
        return None;
    }
    let image_count = media
        .iter()
        .filter(|m| m.kind.eq_ignore_ascii_case("image"))
        .count();
    if image_count == 0 {
        return None;
    }
    let interior = if strassen_media::edit_frame::is_pure_outpaint(Some(ef), prompt_text, image_count) {
        "interior preserved"
    } else {
        "interior freely editable"
    };
    Some(format!("expanded outward ({}; {interior})", sides.join(", ")))
}

/// Extracts dynamic reference-selection metadata (`character_group`, `sheet_kind`, `pinned`)
/// from a bound `prompt.references[]` item (`xs-294`).
pub(crate) fn extract_media_selection_meta(
    r: &Value,
    role: &str,
) -> (Option<String>, Option<String>, bool) {
    let meta = r.get("metadata").and_then(Value::as_object);
    let explicit_group = r
        .get("character_group")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let character_group = explicit_group.or_else(|| {
        let char_id = meta
            .and_then(|m| m.get("character_id"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())?;
        let look_id = meta
            .and_then(|m| m.get("look_id"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        Some(match look_id {
            Some(look) => format!("{char_id}:{look}"),
            None => char_id.to_owned(),
        })
    });
    let sheet_kind = r
        .get("sheet_kind")
        .and_then(Value::as_str)
        .or_else(|| meta.and_then(|m| m.get("sheet")).and_then(Value::as_str))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let has_explicit_scope = meta
        .and_then(|m| m.get("scope"))
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty());
    let explicit_pinned = r
        .get("pinned")
        .and_then(Value::as_bool)
        .or_else(|| meta.and_then(|m| m.get("pinned")).and_then(Value::as_bool));
    let pinned = role.eq_ignore_ascii_case("edit")
        || character_group.is_none()
        || has_explicit_scope
        || explicit_pinned.unwrap_or(false);
    (character_group, sheet_kind, pinned)
}

/// Finalizes `pinned` flags across the complete compiled `media` list (including prepended
/// `plate`/`image` and appended `first_frame`/`last_frame` slots):
/// - Any character group with only 1 sheet is marked `pinned = true`.
/// - When dynamic reference selection is active (`has_selectable_media`), every mandatory slot
///   (`role == "edit"`, standalone refs, `first_frame`/`last_frame`) carries explicit `pinned: true`
///   in the JSON sent to Qwen-4.
/// - When dynamic selection is inactive, standalone non-character slots omit redundant `pinned`
///   from serialized JSON while [`CanonicalMedia::is_pinned`] still enforces fail-closed pinning.
fn finalize_media_selection_flags(media: &mut [CanonicalMedia]) {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for m in media.iter() {
        if let Some(group) = m
            .character_group
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            *counts.entry(group.to_owned()).or_default() += 1;
        }
    }
    for m in media.iter_mut() {
        if let Some(group) = m
            .character_group
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            && counts.get(group).copied().unwrap_or(0) <= 1
        {
            m.pinned = true;
        }
    }
    let selectable = has_selectable_media(media);
    for m in media.iter_mut() {
        if selectable {
            m.pinned = m.is_pinned();
        } else if m.character_group.is_none() {
            m.pinned = false;
        }
    }
}

/// Layer 1: Deterministically compiles a project box's Cozy canvas prompt (`<Edit:Photo>`,
/// `<Woman1>`, `<text_box>`) into a project-agnostic [`CanonicalPrompt`] using `project::binder`
/// and the target model manifest's declared reference label format.
pub(crate) fn compile_project_prompt(
    call: &binder::Call<'_>,
) -> Result<Option<CanonicalPrompt>, Error> {
    let Some(primary_field) = binder::primary_prompt_field(call.callable) else {
        return Ok(None);
    };
    let mut raw_call = *call;
    raw_call.enhanced = None;
    let bound = binder::bind(&raw_call)?;

    let mut request_map = call.fields.clone();
    for (k, v) in &bound.payload {
        request_map.insert(k.clone(), v.clone());
    }
    let request_ctx = Value::Object(request_map);

    let field_spec = call
        .callable
        .request
        .fields
        .iter()
        .find(|f| f.name == primary_field);

    let (prompt_text, mut media) = match bound.payload.get(primary_field) {
        Some(Value::Object(obj)) => {
            let text = obj
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .trim()
                .to_owned();
            if text.is_empty() {
                return Ok(None);
            }
            let refs = obj
                .get("references")
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let prompt_spec = field_spec.and_then(|f| match f.ty.plain() {
                Type::Prompt(spec) => Some(spec),
                _ => None,
            });
            let mut items = Vec::with_capacity(refs.len());
            for (idx, r) in refs.iter().enumerate() {
                let key = r.get("key").and_then(Value::as_str).unwrap_or_default();
                let role = r
                    .get("role")
                    .and_then(Value::as_str)
                    .unwrap_or("reference")
                    .to_owned();
                let kind = r
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or("image")
                    .to_owned();
                let asset = r
                    .get("file")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                let description = r
                    .get("description")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned);
                let label = match prompt_spec {
                    Some(spec) => binder::render_label(
                        spec,
                        &call.callable.request,
                        &request_ctx,
                        refs,
                        idx,
                        key,
                        false,
                    ),
                    None => format!("<{key}>"),
                };
                let (character_group, sheet_kind, pinned) = extract_media_selection_meta(r, &role);
                items.push(CanonicalMedia {
                    slot: idx + 1,
                    role,
                    kind,
                    label,
                    asset,
                    description,
                    character_group,
                    sheet_kind,
                    pinned,
                });
            }
            (text, items)
        }
        Some(Value::String(text)) => {
            let trimmed = text.trim().to_owned();
            if trimmed.is_empty() {
                return Ok(None);
            }
            (trimmed, Vec::new())
        }
        _ => return Ok(None),
    };

    // An edit plate is bound separately from prompt mentions. Give the rewriter
    // its role and identity without inventing a numbered video reference or
    // changing any image labels. Only images are attached to the vision model.
    // A trimmed plate isn't cut yet, so its clip and range say which it is.
    let mut edit_mode = None;
    let plate = bound
        .payload
        .get("plate")
        .and_then(|plate| plate.as_str().or_else(|| plate.get("file")?.as_str()));
    let plate = plate.and_then(|file| match file.strip_prefix(binder::CUT) {
        Some(n) => bound
            .cuts
            .get(n.parse::<usize>().ok()?)
            .map(|cut| format!("{} {}", cut.source, cut.range)),
        None => file.starts_with("sha256:").then(|| file.to_owned()),
    });
    if let Some(asset) = plate {
        edit_mode = request_ctx
            .get("edit")
            .and_then(Value::as_str)
            .map(str::to_owned);
        for m in &mut media {
            m.slot += 1;
        }
        media.insert(
            0,
            CanonicalMedia {
                slot: 1,
                role: "edit".into(),
                kind: "video".into(),
                label: String::new(),
                asset,
                description: None,
                character_group: None,
                sheet_kind: None,
                pinned: true,
            },
        );
    }

    // Include explicit first_frame / last_frame image slots when present (e.g. I2V/FL2V)
    // with an empty label so the enhancer sees the conditioning frames without inventing fake tags.
    for slot_role in ["first_frame", "last_frame"] {
        if let Some(val) = bound.payload.get(slot_role) {
            let asset = val
                .as_str()
                .or_else(|| val.get("file").and_then(Value::as_str))
                .unwrap_or_default();
            if asset.starts_with("sha256:")
                && !media.iter().any(|m| m.asset == asset && m.role == slot_role)
            {
                let slot = media.len() + 1;
                media.push(CanonicalMedia {
                    slot,
                    role: slot_role.to_owned(),
                    kind: "image".to_owned(),
                    label: String::new(),
                    asset: asset.to_owned(),
                    description: None,
                    character_group: None,
                    sheet_kind: None,
                    pinned: true,
                });
            }
        }
    }
    finalize_media_selection_flags(&mut media);

    // Only honor `edit_frame` when the active tool's binder actually kept it in `bound.payload`
    // (switching a box with a leftover `edit_frame` to a tool that does not declare `edit_frame`
    // must never leak `canvas_expansion` or blank-outpaint skipping, `cl-1740`).
    let edit_frame_val = bound.payload.get("edit_frame");
    if is_blank_single_image_outpaint(edit_frame_val, &prompt_text, &media) {
        return Ok(None);
    }
    let canvas_expansion = describe_canvas_expansion(edit_frame_val, &prompt_text, &media);

    let negative_prompt = bound
        .payload
        .get("negative_prompt")
        .or_else(|| call.fields.get("negative_prompt"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let aspect_ratio = bound
        .payload
        .get("aspect_ratio")
        .or_else(|| call.fields.get("aspect_ratio"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    let duration_s =
        resolve_canonical_duration_s(call.callable, &bound.payload, Some(call.fields));
    let generate_audio =
        resolve_canonical_bool(call.callable, "generate_audio", &bound.payload, Some(call.fields));
    let hear_source_audio = resolve_canonical_bool(
        call.callable,
        "hear_source_audio",
        &bound.payload,
        Some(call.fields),
    );

    Ok(Some(CanonicalPrompt {
        prompt: prompt_text,
        media,
        edit_mode,
        negative_prompt,
        aspect_ratio,
        duration_s,
        generate_audio,
        hear_source_audio,
        canvas_expansion,
    }))
}

/// Compiles an already-bound `cozy run` request payload into a [`CanonicalPrompt`] for direct CLI
/// / HTTP prompt enhancement (`cl-1496`).
pub(crate) fn compile_bound_prompt(
    callable: &Callable,
    payload: &Map<String, Value>,
) -> Option<CanonicalPrompt> {
    let primary_field = binder::primary_prompt_field(callable)?;
    let field_spec = callable
        .request
        .fields
        .iter()
        .find(|f| f.name == primary_field);
    let request_ctx = Value::Object(payload.clone());

    let (prompt_text, mut media) = match payload.get(primary_field) {
        Some(Value::Object(obj)) => {
            let text = obj
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .trim()
                .to_owned();
            if text.is_empty() {
                return None;
            }
            let normalized_refs: Vec<Value> = match obj.get("references") {
                Some(Value::Array(items)) => items.clone(),
                Some(Value::Object(map)) => map
                    .iter()
                    .filter_map(|(k, val)| match val {
                        Value::Object(ref_obj) => {
                            let mut cloned = ref_obj.clone();
                            cloned
                                .entry("key".to_owned())
                                .or_insert_with(|| Value::String(k.clone()));
                            Some(Value::Object(cloned))
                        }
                        Value::String(file) if !file.trim().is_empty() => Some(json!({
                            "key": k,
                            "file": file.trim(),
                            "role": "reference",
                            "type": "image",
                        })),
                        _ => None,
                    })
                    .collect(),
                _ => Vec::new(),
            };
            let refs = normalized_refs.as_slice();
            let prompt_spec = field_spec.and_then(|f| match f.ty.plain() {
                Type::Prompt(spec) => Some(spec),
                _ => None,
            });
            let mut items = Vec::with_capacity(refs.len());
            for (idx, r) in refs.iter().enumerate() {
                let key = r.get("key").and_then(Value::as_str).unwrap_or_default();
                let role = r
                    .get("role")
                    .and_then(Value::as_str)
                    .unwrap_or("reference")
                    .to_owned();
                let kind = r
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or("image")
                    .to_owned();
                let asset = r
                    .get("file")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                let description = r
                    .get("description")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned);
                let label = match prompt_spec {
                    Some(spec) => binder::render_label(
                        spec,
                        &callable.request,
                        &request_ctx,
                        refs,
                        idx,
                        key,
                        false,
                    ),
                    None if !key.is_empty() => format!("<{key}>"),
                    None => String::new(),
                };
                let (character_group, sheet_kind, pinned) = extract_media_selection_meta(r, &role);
                items.push(CanonicalMedia {
                    slot: idx + 1,
                    role,
                    kind,
                    label,
                    asset,
                    description,
                    character_group,
                    sheet_kind,
                    pinned,
                });
            }
            (text, items)
        }
        Some(Value::String(text)) => {
            let trimmed = text.trim().to_owned();
            if trimmed.is_empty() {
                return None;
            }
            (trimmed, Vec::new())
        }
        _ => return None,
    };

    // Standalone `image` input (e.g. `qwen-image-2/upscale`, `sdxl/image` img2img start image):
    // prepend as slot 1 with empty label so the vision enhancer sees the base picture without
    // inventing a synthetic tag that the user's prompt didn't use.
    if let Some(val) = payload.get("image") {
        let asset = val
            .as_str()
            .or_else(|| val.get("file").and_then(Value::as_str))
            .unwrap_or_default();
        if asset.starts_with("sha256:") && !media.iter().any(|m| m.asset == asset) {
            for m in &mut media {
                m.slot += 1;
            }
            media.insert(
                0,
                CanonicalMedia {
                    slot: 1,
                    role: "edit".into(),
                    kind: "image".into(),
                    label: String::new(),
                    asset: asset.to_owned(),
                    description: None,
                    character_group: None,
                    sheet_kind: None,
                    pinned: true,
                },
            );
        }
    }

    // Standalone video `plate` input (e.g. `minimax-h3/edit`), matching `compile_project_prompt`.
    if let Some(val) = payload.get("plate") {
        let asset = val
            .as_str()
            .or_else(|| val.get("file").and_then(Value::as_str))
            .unwrap_or_default();
        if asset.starts_with("sha256:") && !media.iter().any(|m| m.asset == asset && m.role == "edit")
        {
            for m in &mut media {
                m.slot += 1;
            }
            media.insert(
                0,
                CanonicalMedia {
                    slot: 1,
                    role: "edit".into(),
                    kind: "video".into(),
                    label: String::new(),
                    asset: asset.to_owned(),
                    description: None,
                    character_group: None,
                    sheet_kind: None,
                    pinned: true,
                },
            );
        }
    }

    for slot_role in ["first_frame", "last_frame"] {
        if let Some(val) = payload.get(slot_role) {
            let asset = val
                .as_str()
                .or_else(|| val.get("file").and_then(Value::as_str))
                .unwrap_or_default();
            if asset.starts_with("sha256:")
                && !media.iter().any(|m| m.asset == asset && m.role == slot_role)
            {
                let slot = media.len() + 1;
                media.push(CanonicalMedia {
                    slot,
                    role: slot_role.to_owned(),
                    kind: "image".to_owned(),
                    label: String::new(),
                    asset: asset.to_owned(),
                    description: None,
                    character_group: None,
                    sheet_kind: None,
                    pinned: true,
                });
            }
        }
    }
    finalize_media_selection_flags(&mut media);

    let edit_frame_val = payload.get("edit_frame");
    if is_blank_single_image_outpaint(edit_frame_val, &prompt_text, &media) {
        return None;
    }
    let canvas_expansion = describe_canvas_expansion(edit_frame_val, &prompt_text, &media);

    let negative_prompt = payload
        .get("negative_prompt")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let aspect_ratio = payload
        .get("aspect_ratio")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let edit_mode = payload
        .get("edit")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    let duration_s = resolve_canonical_duration_s(callable, payload, None);
    let generate_audio = resolve_canonical_bool(callable, "generate_audio", payload, None);
    let hear_source_audio = resolve_canonical_bool(callable, "hear_source_audio", payload, None);

    Some(CanonicalPrompt {
        prompt: prompt_text,
        media,
        edit_mode,
        negative_prompt,
        aspect_ratio,
        duration_s,
        generate_audio,
        hear_source_audio,
        canvas_expansion,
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

/// Renumbers a positional reference `key` stored in `prompt.references[].key` (or a map key in
/// map-form `prompt.references`), handling both unbracketed (`"Picture 3"`, `"image3"`,
/// `"image_3"`, `"ref_image_2"`) and already-formatted labels (`"<Picture 3>"`, `"image 3"`).
fn renumber_positional_ref_key(key: &str, img_pos: usize) -> Option<String> {
    let trimmed = key.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(renumbered) = renumber_positional_label(trimmed, img_pos) {
        return Some(renumbered);
    }
    let bracketed = format!("<{trimmed}>");
    renumber_positional_label(&bracketed, img_pos).and_then(|s| {
        s.strip_prefix('<')
            .and_then(|t| t.strip_suffix('>'))
            .map(str::to_owned)
    })
}

/// Filters `payload[primary_field].references` on a direct `cozy run` according to fail-closed
/// validated `selected_slots` (`xs-294`) and atomically renumbers any positional image `key`s
/// (such as `"Picture 3"` -> `"Picture 2"`) so `RefIndex::lookup` stays 1-for-1 aligned with the
/// renumbered `prompt.text`. Returns the exact 1-indexed slots kept for provenance.
pub(crate) fn apply_selected_slots_to_payload(
    primary_field: &str,
    payload: &mut Map<String, Value>,
    selected_slots: &[usize],
    media: &[CanonicalMedia],
) -> Vec<u32> {
    if selected_slots.is_empty() || media.is_empty() {
        return Vec::new();
    }
    let Some(validated) = validate_selected_slots(media, selected_slots) else {
        return Vec::new();
    };
    let kept_set: BTreeSet<usize> = validated.iter().copied().collect();
    // Standalone `image` or `plate` prepended at slot 1 by `compile_bound_prompt` shifts
    // `prompt.references[idx]` slots by `prompt_ref_offset`.
    let prompt_ref_offset = media
        .iter()
        .take_while(|m| m.role.eq_ignore_ascii_case("edit") && m.label.trim().is_empty())
        .count();

    if let Some(Value::Object(prompt_obj)) = payload.get_mut(primary_field) {
        match prompt_obj.get_mut("references") {
            Some(Value::Array(items)) => {
                let mut idx = 0usize;
                items.retain(|_| {
                    let slot = prompt_ref_offset + idx + 1;
                    idx += 1;
                    kept_set.contains(&slot)
                });
                let mut img_pos = 0usize;
                for item in items.iter_mut() {
                    let Some(obj) = item.as_object_mut() else {
                        continue;
                    };
                    let is_image = obj
                        .get("type")
                        .and_then(Value::as_str)
                        .unwrap_or("image")
                        .eq_ignore_ascii_case("image");
                    if !is_image {
                        continue;
                    }
                    img_pos += 1;
                    if let Some(old_key) = obj.get("key").and_then(Value::as_str)
                        && let Some(new_key) = renumber_positional_ref_key(old_key, img_pos)
                        && new_key != old_key
                    {
                        obj.insert("key".to_owned(), Value::String(new_key));
                    }
                }
            }
            Some(Value::Object(map)) => {
                let old_map = std::mem::take(map);
                let mut new_map = Map::with_capacity(old_map.len());
                let mut idx = 0usize;
                let mut img_pos = 0usize;
                for (k, mut val) in old_map {
                    // Match `compile_bound_prompt`'s exact `filter_map` predicate so skipped
                    // non-object / blank-string entries never shift slot numbering.
                    let counts_as_ref = matches!(&val, Value::Object(_))
                        || matches!(&val, Value::String(file) if !file.trim().is_empty());
                    if !counts_as_ref {
                        continue;
                    }
                    let slot = prompt_ref_offset + idx + 1;
                    idx += 1;
                    if !kept_set.contains(&slot) {
                        continue;
                    }
                    let is_image = match &val {
                        Value::Object(obj) => obj
                            .get("type")
                            .and_then(Value::as_str)
                            .unwrap_or("image")
                            .eq_ignore_ascii_case("image"),
                        Value::String(_) => true,
                        _ => false,
                    };
                    let mut final_map_key = k;
                    if is_image {
                        img_pos += 1;
                        if let Some(new_k) = renumber_positional_ref_key(&final_map_key, img_pos) {
                            final_map_key = new_k;
                        }
                        if let Value::Object(ref mut obj) = val
                            && let Some(old_key) = obj.get("key").and_then(Value::as_str)
                            && let Some(new_key) = renumber_positional_ref_key(old_key, img_pos)
                            && new_key != old_key
                        {
                            obj.insert("key".to_owned(), Value::String(new_key));
                        }
                    }
                    new_map.insert(final_map_key, val);
                }
                *map = new_map;
            }
            _ => {}
        }
    }
    validated
        .into_iter()
        .filter_map(|s| u32::try_from(s).ok())
        .collect()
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
    use std::sync::atomic::AtomicUsize;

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
                    character_group: None,
                    sheet_kind: None,
                    pinned: true,
                },
                CanonicalMedia {
                    slot: 2,
                    role: "reference".into(),
                    kind: "image".into(),
                    label: "<Picture 2>".into(),
                    asset: "sha256:2222".into(),
                    description: None,
                    character_group: None,
                    sheet_kind: None,
                    pinned: true,
                },
                CanonicalMedia {
                    slot: 3,
                    role: "reference".into(),
                    kind: "image".into(),
                    label: "<Picture 3>".into(),
                    asset: "sha256:3333".into(),
                    description: None,
                    character_group: None,
                    sheet_kind: None,
                    pinned: true,
                },
            ],
            negative_prompt: None,
            edit_mode: None,
            aspect_ratio: Some("16:9".into()),
            duration_s: None,
            generate_audio: None,
            hear_source_audio: None,
            canvas_expansion: None,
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
                        selected_slots: None,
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
            EnhanceOutcome::Skipped { note } => {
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
                        selected_slots: None,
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
                        selected_slots: None,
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
                Ok(EnhancerPackageReply { prompt: "Rewritten.".into(), rewriter: None, rewriter_label: None, checkpoint: "ckpt".into(), params: BTreeMap::new(), selected_slots: None })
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
                        selected_slots: None,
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
                        selected_slots: None,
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
                    selected_slots: None,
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
            canvas_expansion: None,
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
                |_| async {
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
                        selected_slots: None,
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
            None,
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
    async fn force_refresh_supplies_distinct_nonzero_seeds_while_normal_calls_omit_seed() {
        let qwen2 = ::api::builtins::find("qwen-image-2").expect("qwen-image-2");
        let qwen2_iface = qwen2.interface();
        let qwen2_call = qwen2_iface
            .callables
            .iter()
            .find(|c| c.name == "image")
            .unwrap();
        let canonical = CanonicalPrompt {
            prompt: "a red fox in fresh snow".into(),
            media: Vec::new(),
            edit_mode: None,
            negative_prompt: None,
            aspect_ratio: None,
            duration_s: None,
            generate_audio: None,
            hear_source_audio: None,
            canvas_expansion: None,
        };
        let inputs = Map::from_iter([("prompt".into(), json!("a red fox in fresh snow"))]);
        let prompt = PromptFor {
            package: qwen2.package,
            entrypoint: "image",
            model_target: "qwen-image-2/image",
            callable: qwen2_call,
            interface: Some(&qwen2_iface),
            made: &Map::new(),
            canonical: &canonical,
            explicit_inputs: &inputs,
            explicit_fields: None,
            mode: EnhancerMode::Qwen4,
        };
        let svc = EnhancerService::default();

        // 1. Normal/speculative (`force: false`) omits `seed` so calls stay deterministic & cacheable.
        let normal = svc
            .prepare_rewriting(&prompt, false)
            .expect("normal rewriting");
        assert!(
            !normal.input.contains_key("seed"),
            "force: false must omit seed, got: {:?}",
            normal.input.get("seed")
        );

        // 2. Back-to-back `force: true` Refresh calls supply distinct non-zero seeds while
        //    keeping the same `cache_key` so the refreshed prompt overwrites the cached entry.
        let refresh_a = svc
            .prepare_rewriting(&prompt, true)
            .expect("first forced rewriting");
        let refresh_b = svc
            .prepare_rewriting(&prompt, true)
            .expect("second forced rewriting");
        let seed_a = refresh_a
            .input
            .get("seed")
            .and_then(Value::as_u64)
            .expect("force: true must attach u64 seed");
        let seed_b = refresh_b
            .input
            .get("seed")
            .and_then(Value::as_u64)
            .expect("second force: true must attach u64 seed");
        assert_ne!(seed_a, 0, "refresh seed must be non-zero");
        assert_ne!(seed_b, 0, "refresh seed must be non-zero");
        assert_ne!(
            seed_a, seed_b,
            "rapid back-to-back Refresh clicks must produce distinct seeds"
        );
        assert_eq!(normal.cache_key, refresh_a.cache_key);
        assert_eq!(refresh_a.cache_key, refresh_b.cache_key);

        // 3. Binding `_/prompt-enhancer/enhance` via `runs::bind::bind` must NOT synthesize a
        //    random idempotency seed when `seed` is omitted, and must preserve explicit `seed`.
        let tmp = tempfile::tempdir().unwrap();
        let make_terms = |key: &str, input: Map<String, Value>| crate::runs::bind::Terms {
            input: Some(input),
            inputs: vec![],
            input_text: None,
            assets: vec![],
            fidelities: vec![],
            loras: vec![],
            key: key.into(),
            paths: Default::default(),
            digests: None,
            clips: crate::runs::clip::Clips {
                dir: tmp.path().join("clips"),
                home: platform::paths::Home::under(tmp.path()),
            },
            project: None,
            artifacts: Default::default(),
        };
        let pe = ::api::builtins::find("_/prompt-enhancer").expect("prompt-enhancer builtin");
        let pe_iface = pe.interface();
        let pe_call = pe_iface
            .callables
            .iter()
            .find(|c| c.name == "enhance")
            .unwrap();
        let normal_terms = make_terms("vlm-normal-1", normal.input.clone());
        let bound_normal = crate::runs::bind::bind(
            "_/prompt-enhancer/enhance",
            None,
            pe.spec.summary,
            &pe_iface,
            pe_call,
            &normal_terms,
        )
        .await
        .expect("bind normal prompt-enhancer call");
        assert!(
            !bound_normal.payload.contains_key("seed"),
            "bind::bind must not inject a random seed into prompt-enhancer/enhance when omitted"
        );
        let forced_terms = make_terms("vlm-forced-1", refresh_a.input.clone());
        let bound_forced = crate::runs::bind::bind(
            "_/prompt-enhancer/enhance",
            None,
            pe.spec.summary,
            &pe_iface,
            pe_call,
            &forced_terms,
        )
        .await
        .expect("bind forced prompt-enhancer call");
        assert_eq!(bound_forced.payload.get("seed"), Some(&json!(seed_a)));
    }

    #[test]
    fn compile_bound_prompt_populates_canvas_expansion_on_outpaint_only() {
        let qwen2 = ::api::builtins::find("qwen-image-2").expect("qwen-image-2");
        let qwen2_iface = qwen2.interface();
        let qwen2_call = qwen2_iface
            .callables
            .iter()
            .find(|c| c.name == "image")
            .unwrap();

        let make_bound = |edit_frame: Value| -> Map<String, Value> {
            serde_json::from_value(json!({
                "prompt": {
                    "text": "Edit <image1> to place the subject in a dark castle hall",
                    "references": [
                        {"key": "hold", "type": "image", "role": "edit", "file": "sha256:1111"}
                    ]
                },
                "edit_frame": edit_frame,
            }))
            .unwrap()
        };

        let outpaint_editable = compile_bound_prompt(
            qwen2_call,
            &make_bound(json!({"x": -0.25, "y": -0.15, "w": 1.5, "h": 1.3})),
        )
        .expect("outpaint compiles");
        assert_eq!(
            outpaint_editable.canvas_expansion.as_deref(),
            Some("expanded outward (left +25%, right +25%, top +15%, bottom +15%; interior freely editable)")
        );
        let enhancer_input = build_enhancer_input(
            &outpaint_editable,
            "qwen4",
            "qwen-image-2/image",
            None,
            None,
            Vec::new(),
            &[],
            None,
        );
        assert_eq!(
            enhancer_input.get("canvas_expansion"),
            Some(&json!(
                "expanded outward (left +25%, right +25%, top +15%, bottom +15%; interior freely editable)"
            ))
        );

        let outpaint_preserved = compile_bound_prompt(
            qwen2_call,
            &make_bound(json!({"x": -0.25, "y": 0.0, "w": 1.5, "h": 1.0, "preserve_interior": true})),
        )
        .expect("preserved outpaint compiles");
        assert_eq!(
            outpaint_preserved.canvas_expansion.as_deref(),
            Some("expanded outward (left +25%, right +25%; interior preserved)")
        );

        let identity = compile_bound_prompt(
            qwen2_call,
            &make_bound(json!({"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0})),
        )
        .expect("identity compiles");
        assert_eq!(identity.canvas_expansion, None);

        let pure_crop = compile_bound_prompt(
            qwen2_call,
            &make_bound(json!({"x": 0.1, "y": 0.1, "w": 0.6, "h": 0.6})),
        )
        .expect("pure crop compiles");
        assert_eq!(pure_crop.canvas_expansion, None);

        // Pure T2I (zero attached images) with a leftover outpaint `edit_frame` must NOT leak `canvas_expansion`.
        let t2i_with_leftover_frame: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "A lantern-lit mountain shrine at dusk",
            "edit_frame": {"x": -0.25, "y": -0.15, "w": 1.5, "h": 1.3},
        }))
        .unwrap();
        let t2i = compile_bound_prompt(qwen2_call, &t2i_with_leftover_frame).expect("t2i compiles");
        assert_eq!(t2i.canvas_expansion, None);
    }

    #[tokio::test]
    async fn dynamic_selection_metadata_host_defense_in_depth_and_direct_payload_filtering() {
        let h3_img = ::api::builtins::find("minimax-h3-image").expect("minimax-h3-image");
        let h3_img_iface = h3_img.interface();
        let h3_img_call = h3_img_iface
            .callables
            .iter()
            .find(|c| c.name == "generate")
            .unwrap();

        let bound_payload: Map<String, Value> = serde_json::from_value(json!({
            "prompt": {
                "text": "Edit <Picture 1> headshot of <Picture 2> <Picture 3> beside <Picture 4>",
                "references": [
                    { "key": "hold", "type": "image", "role": "edit", "file": "sha256:1111" },
                    {
                        "key": "Alice face", "type": "image", "role": "reference", "file": "sha256:2222",
                        "metadata": { "character_id": "alice-id", "look_id": "default", "sheet": "face" }
                    },
                    {
                        "key": "Alice body", "type": "image", "role": "reference", "file": "sha256:3333",
                        "metadata": { "character_id": "alice-id", "look_id": "default", "sheet": "body" }
                    },
                    {
                        "key": "Bob face", "type": "image", "role": "reference", "file": "sha256:4444",
                        "metadata": { "character_id": "bob-id", "look_id": "default", "sheet": "face", "scope": "face" }
                    }
                ]
            }
        }))
        .unwrap();

        let canonical = compile_bound_prompt(h3_img_call, &bound_payload).expect("compiles");
        assert_eq!(canonical.media.len(), 4);
        assert!(canonical.media[0].pinned, "edit slot must be pinned");
        assert!(!canonical.media[1].pinned, "expandable Alice face must be selectable");
        assert_eq!(canonical.media[1].character_group.as_deref(), Some("alice-id:default"));
        assert_eq!(canonical.media[1].sheet_kind.as_deref(), Some("face"));
        assert!(!canonical.media[2].pinned, "expandable Alice body must be selectable");
        assert_eq!(canonical.media[2].sheet_kind.as_deref(), Some("body"));
        assert!(canonical.media[3].pinned, "explicit scope=face slot must be pinned");
        assert!(has_selectable_media(&canonical.media));

        // Host defense-in-depth accepts valid selection [1, 2, 4] and rejects illegal drops or out-of-range.
        let svc = EnhancerService::default();
        let valid = svc
            .enhance_with_options(
                "",
                "dyn-valid".into(),
                &EnhancerMode::Qwen4,
                "Qwen-4".into(),
                Vec::new(),
                canonical.media.clone(),
                false,
                false,
                None,
                |_| async {
                    Ok(EnhancerPackageReply {
                        prompt: "<Picture 1> edited with <Picture 2> beside <Picture 3>.".into(),
                        rewriter: Some("qwen4".into()),
                        rewriter_label: Some("Qwen-4".into()),
                        checkpoint: "ckpt".into(),
                        params: BTreeMap::new(),
                        selected_slots: Some(vec![1, 2, 4]),
                    })
                },
            )
            .await
            .unwrap();
        match valid {
            EnhanceOutcome::Enhanced(res) => {
                assert_eq!(res.selected_slots, vec![1, 2, 4]);
            }
            other => panic!("expected Enhanced, got {other:?}"),
        }

        // Illegal drop of `role: "edit"` (slot 1), pinned `<Face:Bob>` (slot 4), all sheets of Alice,
        // or out-of-range slot 99 must fail closed to Skipped (raw prompt fallback).
        for bad_slots in [vec![2, 4], vec![1, 2], vec![1, 4], vec![1, 2, 99]] {
            let outcome = svc
                .enhance_with_options(
                    "",
                    format!("dyn-bad-{bad_slots:?}"),
                    &EnhancerMode::Qwen4,
                    "Qwen-4".into(),
                    Vec::new(),
                    canonical.media.clone(),
                    false,
                    false,
                    None,
                    move |_| async move {
                        Ok(EnhancerPackageReply {
                            prompt: "bad".into(),
                            rewriter: Some("qwen4".into()),
                            rewriter_label: Some("Qwen-4".into()),
                            checkpoint: "ckpt".into(),
                            params: BTreeMap::new(),
                            selected_slots: Some(bad_slots),
                        })
                    },
                )
                .await
                .unwrap();
            assert!(
                matches!(outcome, EnhanceOutcome::Skipped { .. }),
                "illegal selection must fall back cleanly to raw prompt, got: {outcome:?}"
            );
        }

        // Direct `cozy run` payload filtering removes ONLY slot 3 (Alice body) and returns [1, 2, 4].
        let mut filtered_payload = bound_payload.clone();
        let applied = apply_selected_slots_to_payload(
            "prompt",
            &mut filtered_payload,
            &[1, 2, 4],
            &canonical.media,
        );
        assert_eq!(applied, vec![1, 2, 4]);
        let files: Vec<&str> = filtered_payload["prompt"]["references"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["file"].as_str().unwrap())
            .collect();
        assert_eq!(files, vec!["sha256:1111", "sha256:2222", "sha256:4444"]);

        // Direct `cozy run` with leading video `plate` at slot 1 shifts `prompt.references` by +1
        // AND atomically renumbers positional `"Picture N"` keys so `RefIndex::lookup` matches
        // the renumbered `prompt.text` 1-for-1 (no stale `"Picture 3"`/`"Picture 4"` aliasing).
        let h3_vid = ::api::builtins::find("minimax-h3").expect("minimax-h3");
        let h3_vid_iface = h3_vid.interface();
        let h3_edit_call = h3_vid_iface
            .callables
            .iter()
            .find(|c| c.name == "edit")
            .unwrap();
        let mut video_payload: Map<String, Value> = serde_json::from_value(json!({
            "plate": "sha256:0000",
            "edit": "character_swap",
            "prompt": {
                "text": "Swap <Picture 1> <Picture 2> with <Picture 3> <Picture 4>",
                "references": [
                    {
                        "key": "Picture 1", "type": "image", "role": "reference", "file": "sha256:2222",
                        "metadata": { "character_id": "alice-id", "look_id": "default", "sheet": "face" }
                    },
                    {
                        "key": "Picture 2", "type": "image", "role": "reference", "file": "sha256:3333",
                        "metadata": { "character_id": "alice-id", "look_id": "default", "sheet": "body" }
                    },
                    {
                        "key": "Picture 3", "type": "image", "role": "reference", "file": "sha256:4444",
                        "metadata": { "character_id": "bob-id", "look_id": "default", "sheet": "face" }
                    },
                    {
                        "key": "Picture 4", "type": "image", "role": "reference", "file": "sha256:5555",
                        "metadata": { "character_id": "bob-id", "look_id": "default", "sheet": "body" }
                    }
                ]
            }
        }))
        .unwrap();
        let video_canonical = compile_bound_prompt(h3_edit_call, &video_payload).expect("compiles");
        assert_eq!(video_canonical.media.len(), 5);
        assert_eq!(video_canonical.media[0].role, "edit");
        assert_eq!(video_canonical.media[0].kind, "video");
        let vid_applied = apply_selected_slots_to_payload(
            "prompt",
            &mut video_payload,
            &[1, 2, 4, 5],
            &video_canonical.media,
        );
        assert_eq!(vid_applied, vec![1, 2, 4, 5]);
        let vid_refs = video_payload["prompt"]["references"].as_array().unwrap();
        let vid_files: Vec<&str> = vid_refs.iter().map(|r| r["file"].as_str().unwrap()).collect();
        let vid_keys: Vec<&str> = vid_refs.iter().map(|r| r["key"].as_str().unwrap()).collect();
        assert_eq!(vid_files, vec!["sha256:2222", "sha256:4444", "sha256:5555"]);
        assert_eq!(
            vid_keys,
            vec!["Picture 1", "Picture 2", "Picture 3"],
            "kept positional keys must be renumbered sequentially for MiniMax-H3 RefIndex"
        );

        // Map-form `prompt.references` skips invalid/blank entries just like `compile_bound_prompt`
        // and renumbers positional map + inner `key` entries atomically.
        let mut map_payload: Map<String, Value> = serde_json::from_value(json!({
            "plate": "sha256:0000",
            "edit": "character_swap",
            "prompt": {
                "text": "Swap <Picture 1> <Picture 2> and <Picture 3>",
                "references": {
                    "Picture 0_empty": "   ",
                    "Picture 1": {
                        "key": "Picture 1", "type": "image", "role": "reference", "file": "sha256:2222",
                        "metadata": { "character_id": "alice-id", "look_id": "default", "sheet": "face" }
                    },
                    "Picture 2": {
                        "key": "Picture 2", "type": "image", "role": "reference", "file": "sha256:3333",
                        "metadata": { "character_id": "alice-id", "look_id": "default", "sheet": "body" }
                    },
                    "Picture 3": {
                        "key": "Picture 3", "type": "image", "role": "reference", "file": "sha256:4444"
                    }
                }
            }
        }))
        .unwrap();
        let map_canonical = compile_bound_prompt(h3_edit_call, &map_payload).expect("map compiles");
        assert_eq!(map_canonical.media.len(), 4);
        let map_applied = apply_selected_slots_to_payload(
            "prompt",
            &mut map_payload,
            &[1, 2, 4],
            &map_canonical.media,
        );
        assert_eq!(map_applied, vec![1, 2, 4]);
        let kept_map = map_payload["prompt"]["references"].as_object().unwrap();
        assert_eq!(kept_map.len(), 2);
        assert_eq!(kept_map["Picture 1"]["file"], json!("sha256:2222"));
        assert_eq!(kept_map["Picture 1"]["key"], json!("Picture 1"));
        assert_eq!(kept_map["Picture 2"]["file"], json!("sha256:4444"));
        assert_eq!(kept_map["Picture 2"]["key"], json!("Picture 2"));
    }
}
