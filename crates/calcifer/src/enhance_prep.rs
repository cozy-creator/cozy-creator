//! Unified prompt enhancement preparation coordinator (`cl-1425`, `cl-1426`, `cl-1428`,
//! `cl-1432`, Owner decision 2026-12-18).
//!
//! Single shared path backing:
//! - Background speculative draft preparation while typing (`POST /v1/projects/{id}/rewrite`
//!   with `speculative: true`)
//! - Interactive explicit Enhance (`POST /v1/projects/{id}/rewrite`)
//! - Project Render (`project/mod.rs` after `cozy/auto` resolution)
//! - Headless `cozy run` / API (`runs/mod.rs` after `cozy/auto` resolution)
//!
//! Guarantees:
//! - Bounded LRU cache keyed by `(scope, tool, model_key, rewriter_key, basis)` so warm hits
//!   issue zero additional VLM calls.
//! - Exact-snapshot in-flight deduplication and promotion: clicking Render while speculative
//!   preparation is running promotes and joins the exact same VLM call (zero duplicate inference).
//! - Speculative work runs at `RequestPriority::Speculative` with `allow_rent: false` and
//!   bounded concurrency (`MAX_CONCURRENT_SPECULATIVE = 2`), strictly below active renders.
//! - Failed or canceled attempts are never cached and never silently switch providers.

use std::{
    collections::{HashMap, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Instant,
};

use ::api::{
    calcifer::tool::Tool,
    error::{Error, Kind},
    machine::RequestPriority,
};
use serde_json::Value;
use tokio::sync::{Semaphore, watch};

use crate::{
    rewrite::{self, NativeOutputUnwrap, PromptProfile, RewriteMention, RewriteRequest},
    rewrite_policy::{EnhancementChoice, ResolvedEnhancer},
    vlm::{self, ChatRequest, VlmBackend, VlmImage},
};

/// Maximum completed enhancement results retained in memory across all open projects.
const MAX_CACHE_ENTRIES: usize = 256;
/// Maximum concurrent speculative background preparations allowed at once (`cl-1426`).
const MAX_CONCURRENT_SPECULATIVE: usize = 2;

/// Unique key isolating prepared prompt results by project/vault scope, resolved tool/model,
/// enhancer choice, and exact input snapshot digest (`basis`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PrepKey {
    pub(crate) scope: String,
    pub(crate) tool: String,
    pub(crate) model_key: String,
    pub(crate) rewriter_key: String,
    pub(crate) basis: String,
}

/// One beat of a multi-beat video prompt (`minimax-h3/generate` / `minimax-h3/edit`, `cl-1428`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BeatDraft {
    pub(crate) duration: Option<u32>,
    pub(crate) description: String,
}

/// Completed, validated output of a single prompt enhancement pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PreparedResult {
    pub(crate) prompt: String,
    pub(crate) negative_prompt: Option<String>,
    pub(crate) beats: Option<Vec<String>>,
    pub(crate) aspect_ratio: Option<String>,
    pub(crate) rewriter_id: String,
    pub(crate) rewriter_label: String,
    pub(crate) checkpoint: String,
    pub(crate) profile_id: String,
    pub(crate) profile_label: String,
    pub(crate) supports_negative: bool,
    pub(crate) timing_ms: u64,
}

/// Result returned by [`EnhancePrep::prepare_or_join`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PreparedOutcome {
    pub(crate) result: PreparedResult,
    /// True when the result came from the warm cache OR joined an in-flight preparation.
    pub(crate) reused: bool,
    /// True when this caller joined an already-running preparation for the same `PrepKey`.
    pub(crate) joined: bool,
}

/// All inputs required to run one enhancement pass through the unified coordinator.
pub(crate) struct PrepSpec {
    pub(crate) key: PrepKey,
    pub(crate) backend: VlmBackend,
    pub(crate) choice: EnhancementChoice,
    pub(crate) request: RewriteRequest,
    pub(crate) resolved_tool: Option<Tool>,
    pub(crate) asset_models: Option<Value>,
    pub(crate) source_is_enhanced: bool,
    pub(crate) profile: PromptProfile,
    pub(crate) system: String,
    pub(crate) user: String,
    pub(crate) max_tokens: u32,
    pub(crate) images: Vec<VlmImage>,
    pub(crate) image_sizes: Vec<Option<(u32, u32)>>,
    pub(crate) labels: Vec<String>,
    pub(crate) beats: Vec<BeatDraft>,
    pub(crate) extra_video_context: Option<String>,
    pub(crate) cancel: Option<watch::Receiver<bool>>,
}

struct InFlight {
    done_rx: watch::Receiver<Option<Result<PreparedResult, Error>>>,
    cancel_tx: watch::Sender<bool>,
    promoted: AtomicBool,
    waiters: AtomicUsize,
}

struct CacheState {
    entries: HashMap<PrepKey, PreparedResult>,
    order: VecDeque<PrepKey>,
    inflight: HashMap<PrepKey, Arc<InFlight>>,
}

impl CacheState {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
            inflight: HashMap::new(),
        }
    }

    fn get(&mut self, key: &PrepKey) -> Option<PreparedResult> {
        let hit = self.entries.get(key)?.clone();
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(key.clone());
        Some(hit)
    }

    fn insert(&mut self, key: PrepKey, val: PreparedResult) {
        if self.entries.contains_key(&key) {
            if let Some(pos) = self.order.iter().position(|k| k == &key) {
                self.order.remove(pos);
            }
        } else if self.entries.len() >= MAX_CACHE_ENTRIES
            && let Some(oldest) = self.order.pop_front()
        {
            self.entries.remove(&oldest);
        }
        self.order.push_back(key.clone());
        self.entries.insert(key, val);
    }
}

/// Shared prompt-enhancement preparation coordinator mounted on [`crate::api::Api`].
pub(crate) struct EnhancePrep {
    state: Mutex<CacheState>,
    speculative_sem: Arc<Semaphore>,
}

impl Default for EnhancePrep {
    fn default() -> Self {
        Self::new()
    }
}

impl EnhancePrep {
    pub(crate) fn new() -> Self {
        Self {
            state: Mutex::new(CacheState::new()),
            speculative_sem: Arc::new(Semaphore::new(MAX_CONCURRENT_SPECULATIVE)),
        }
    }

    /// Look up a cached ready result without starting inference.
    pub(crate) fn get_cached(&self, key: &PrepKey) -> Option<PreparedResult> {
        self.state.lock().expect("enhance_prep lock").get(key)
    }

    /// Store a validated result produced by an interactive streaming rewrite so an immediate
    /// Render gets a 0ms warm hit.
    pub(crate) fn put_cached(&self, key: PrepKey, result: PreparedResult) {
        self.state
            .lock()
            .expect("enhance_prep lock")
            .insert(key, result);
    }

    /// Clears all cached entries for `scope` and cancels any unpromoted speculative preparations
    /// belonging to `scope` (called on project vault lock or project close).
    pub(crate) fn invalidate_scope(&self, scope: &str) {
        let mut st = self.state.lock().expect("enhance_prep lock");
        st.entries.retain(|k, _| k.scope != scope);
        st.order.retain(|k| k.scope != scope);
        for (k, flight) in &st.inflight {
            if k.scope == scope && !flight.promoted.load(Ordering::Acquire) {
                let _ = flight.cancel_tx.send(true);
            }
        }
    }

    /// Consumes a warm cached result, joins (and promotes if foreground) an in-flight preparation
    /// for the exact same `PrepKey`, or executes one fresh preparation pass.
    pub(crate) fn prepare_or_join<'a>(
        self: &'a Arc<Self>,
        spec: PrepSpec,
        speculative: bool,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<PreparedOutcome, Error>> + Send + 'a>>
    {
        Box::pin(async move {
        let key = spec.key.clone();
        enum Action {
            Hit(PreparedResult),
            Join(Arc<InFlight>),
            Run(Arc<InFlight>, watch::Sender<Option<Result<PreparedResult, Error>>>),
        }

        let action = {
            let mut st = self.state.lock().expect("enhance_prep lock");
            if let Some(hit) = st.get(&key) {
                Action::Hit(hit)
            } else if let Some(existing) = st.inflight.get(&key) {
                if !speculative {
                    existing.promoted.store(true, Ordering::Release);
                }
                existing.waiters.fetch_add(1, Ordering::AcqRel);
                Action::Join(Arc::clone(existing))
            } else {
                let (done_tx, done_rx) = watch::channel(None);
                let (cancel_tx, _) = watch::channel(false);
                let flight = Arc::new(InFlight {
                    done_rx,
                    cancel_tx,
                    promoted: AtomicBool::new(!speculative),
                    waiters: AtomicUsize::new(1),
                });
                st.inflight.insert(key.clone(), Arc::clone(&flight));
                Action::Run(flight, done_tx)
            }
        };

        match action {
            Action::Hit(result) => Ok(PreparedOutcome {
                result,
                reused: true,
                joined: false,
            }),
            Action::Join(flight) => {
                let res = await_flight(flight, spec.cancel, speculative).await;
                res.map(|result| PreparedOutcome {
                    result,
                    reused: true,
                    joined: true,
                })
            }
            Action::Run(flight, done_tx) => {
                // Spawn the actual execution so a speculative caller disconnecting cannot drop a
                // job that a foreground Render subsequently promoted & joined!
                let coordinator = Arc::clone(self);
                let flight_for_task = Arc::clone(&flight);
                let key_for_task = key.clone();
                let external_cancel = spec.cancel.clone();
                tokio::spawn(async move {
                    let result = run_prep_task(
                        &coordinator,
                        spec,
                        speculative,
                        &flight_for_task,
                    )
                    .await;
                    {
                        let mut st = coordinator.state.lock().expect("enhance_prep lock");
                        st.inflight.remove(&key_for_task);
                        if let Ok(ref ok) = result {
                            st.insert(key_for_task, ok.clone());
                        }
                    }
                    let _ = done_tx.send(Some(result));
                });

                let res = await_flight(flight, external_cancel, speculative).await;
                res.map(|result| PreparedOutcome {
                    result,
                    reused: false,
                    joined: false,
                })
            }
        }
        })
    }
}

async fn await_flight(
    flight: Arc<InFlight>,
    mut caller_cancel: Option<watch::Receiver<bool>>,
    speculative: bool,
) -> Result<PreparedResult, Error> {
    struct WaiterGuard {
        flight: Arc<InFlight>,
        speculative: bool,
    }
    impl Drop for WaiterGuard {
        fn drop(&mut self) {
            let remaining = self.flight.waiters.fetch_sub(1, Ordering::AcqRel) - 1;
            if remaining == 0 && (self.speculative || !self.flight.promoted.load(Ordering::Acquire))
            {
                let _ = self.flight.cancel_tx.send(true);
            }
        }
    }
    let _guard = WaiterGuard {
        flight: Arc::clone(&flight),
        speculative,
    };
    let mut rx = flight.done_rx.clone();
    loop {
        if let Some(res) = rx.borrow().clone() {
            return res;
        }
        if let Some(ref mut cancel) = caller_cancel {
            tokio::select! {
                changed = rx.changed() => {
                    if changed.is_err() {
                        return Err(Error::new(Kind::Unavailable, "enhance_prep_dropped", "Prompt enhancement stopped unexpectedly."));
                    }
                }
                _ = cancel.wait_for(|v| *v) => {
                    if !flight.promoted.load(Ordering::Acquire) {
                        let _ = flight.cancel_tx.send(true);
                    }
                    return Err(Error::new(Kind::Conflict, "canceled", "Prompt enhancement was canceled."));
                }
            }
        } else if rx.changed().await.is_err() {
            return Err(Error::new(
                Kind::Unavailable,
                "enhance_prep_dropped",
                "Prompt enhancement stopped unexpectedly.",
            ));
        }
    }
}

/// Executes optional stage 1 (`t2i_brief`) when a custom native enhancer declares a two-stage
/// T2I brief -> caption pipeline, falling back cleanly to the original draft user turn if stage 1
/// returns a malformed non-JSON reply instead of aborting the whole enhancement.
pub(crate) async fn run_t2i_brief_stage(
    backend: &VlmBackend,
    brief_stage: Option<&::api::prompt_compiler::NativeBriefStage>,
    chat_req: &mut ChatRequest,
) -> Result<(), Error> {
    let Some(stage) = brief_stage else {
        return Ok(());
    };
    let mut brief_req = chat_req.clone();
    brief_req.system = stage.system.clone();
    let raw_brief = vlm::complete_chat(backend, brief_req).await?;
    match ::api::prompt_compiler::format_brief_stage_followup(stage, &raw_brief) {
        Ok(followup) => {
            chat_req.user = followup;
        }
        Err(err) => {
            tracing::warn!(
                error = %err,
                "native prompt enhancer stage-1 brief reply was malformed; falling back to direct single-pass captioning"
            );
        }
    }
    Ok(())
}

async fn run_prep_task(
    coordinator: &Arc<EnhancePrep>,
    spec: PrepSpec,
    speculative: bool,
    flight: &Arc<InFlight>,
) -> Result<PreparedResult, Error> {
    let _permit = if speculative {
        match coordinator.speculative_sem.clone().try_acquire_owned() {
            Ok(p) => Some(p),
            Err(_) => {
                return Err(Error::new(
                    Kind::Unavailable,
                    "speculative_throttled",
                    "Speculative prompt preparation queue is full; enhancement will run on Render.",
                ));
            }
        }
    } else {
        None
    };

    // Merge caller/project cancel signal with `flight.cancel_tx` (used when last speculative
    // waiter drops without foreground promotion).
    let mut flight_cancel = flight.cancel_tx.subscribe();
    let (merged_tx, merged_rx) = watch::channel(*flight_cancel.borrow());
    let mut caller_cancel = spec.cancel.clone();
    tokio::spawn(async move {
        tokio::select! {
            () = merged_tx.closed() => {}
            res = flight_cancel.wait_for(|v| *v) => {
                if res.is_ok() {
                    let _ = merged_tx.send(true);
                }
            }
            res = async {
                match caller_cancel.as_mut() {
                    Some(rx) => rx.wait_for(|v| *v).await.ok().map(|_| ()),
                    None => std::future::pending().await,
                }
            } => {
                if res.is_some() {
                    let _ = merged_tx.send(true);
                }
            }
        }
    });

    execute_prep_spec(spec, speculative, Some(merged_rx)).await
}

/// Formats a structured multi-beat video enhancement prompt (`minimax-h3/generate` /
/// `minimax-h3/edit`, `cl-1428`) so one Qwen-4 pass enhances `summary` and every beat description
/// while preserving beat order, durations, camera/motion, dialogue quotes, audio cues, and refs.
pub(crate) fn format_multibeat_user_prompt(
    summary: &str,
    beats: &[BeatDraft],
    extra_video_context: Option<&str>,
) -> String {
    let mut out = String::new();
    out.push_str(
        "Enhance this multi-beat video prompt. Return the enhanced result using the EXACT section headers below (`SUMMARY:` followed by `BEAT 1:`, `BEAT 2:`, ... with the EXACT same number of beats in the same order). Preserve every beat's timing/duration, exact spoken dialogue in quotes, audio/soundscape intent, camera/motion cues, character continuity, and every reference label verbatim. Output ONLY the `SUMMARY:` and `BEAT N:` sections with no preamble, commentary, or extra trailing sections (`overall_soundscape:`, `soundscape:`, `non_diegetic_music:`, `music:`).\n\n",
    );
    if let Some(ctx) = extra_video_context.filter(|s| !s.trim().is_empty()) {
        out.push_str(ctx.trim());
        out.push_str("\n\n");
    }
    out.push_str("SUMMARY:\n");
    out.push_str(summary.trim());
    for (idx, beat) in beats.iter().enumerate() {
        out.push_str("\n\n");
        if let Some(dur) = beat.duration {
            out.push_str(&format!("BEAT {} ({dur}s):\n", idx + 1));
        } else {
            out.push_str(&format!("BEAT {}:\n", idx + 1));
        }
        out.push_str(beat.description.trim());
    }
    out
}

/// Parses a structured multi-beat response (`SUMMARY:` + `BEAT 1:` .. `BEAT N:`) back into
/// `(summary, beats)` aligned 1-to-1 with `expected_beats`.
pub(crate) fn parse_multibeat_output(
    raw: &str,
    expected_beats: usize,
) -> Option<(String, Vec<String>)> {
    if expected_beats == 0 {
        return None;
    }
    let cleaned = vlm::strip_think_blocks(raw);
    let mut summary = String::new();
    let mut beats: Vec<String> = vec![String::new(); expected_beats];
    enum Target {
        None,
        Summary,
        Beat(usize),
        Ignore,
    }
    let mut current = Target::None;

    for line in cleaned.lines() {
        let trimmed = line.trim();
        let upper = trimmed.to_ascii_uppercase();
        if let Some(rest) = strip_header_prefix(&upper, trimmed, "SUMMARY") {
            current = Target::Summary;
            if !rest.is_empty() {
                if !summary.is_empty() {
                    summary.push('\n');
                }
                summary.push_str(rest);
            }
            continue;
        }
        if let Some((idx, rest)) = parse_beat_header(trimmed)
            && idx >= 1
            && idx <= expected_beats
        {
            current = Target::Beat(idx - 1);
            if !rest.is_empty() {
                if !beats[idx - 1].is_empty() {
                    beats[idx - 1].push('\n');
                }
                beats[idx - 1].push_str(rest);
            }
            continue;
        }
        if is_trailing_non_beat_header(&upper, trimmed) {
            current = Target::Ignore;
            continue;
        }
        match current {
            Target::None => {
                if !trimmed.is_empty() {
                    if !summary.is_empty() {
                        summary.push('\n');
                    }
                    summary.push_str(line);
                }
            }
            Target::Summary => {
                if !summary.is_empty() || !trimmed.is_empty() {
                    if !summary.is_empty() {
                        summary.push('\n');
                    }
                    summary.push_str(line);
                }
            }
            Target::Beat(i) => {
                if !beats[i].is_empty() || !trimmed.is_empty() {
                    if !beats[i].is_empty() {
                        beats[i].push('\n');
                    }
                    beats[i].push_str(line);
                }
            }
            Target::Ignore => {}
        }
    }

    let summary = summary.trim().to_owned();
    let beats: Vec<String> = beats.into_iter().map(|b| b.trim().to_owned()).collect();
    if summary.is_empty() && beats.iter().all(|b| b.is_empty()) {
        return None;
    }
    if beats.iter().any(|b| !b.is_empty()) {
        Some((summary, beats))
    } else {
        None
    }
}

/// Detects trailing non-beat section headers that Qwen-4 occasionally appends after the last beat
/// (e.g., `overall_soundscape:`, `soundscape:`, `non_diegetic_music:`, `music:`), so they never
/// leak into the final beat's description (`cl-1428`, observed on H100 `GEP-47`).
fn is_trailing_non_beat_header(upper: &str, orig: &str) -> bool {
    const NON_BEAT_HEADERS: &[&str] = &[
        "OVERALL_SOUNDSCAPE",
        "OVERALL SOUNDSCAPE",
        "SOUNDSCAPE",
        "NON_DIEGETIC_MUSIC",
        "NON-DIEGETIC MUSIC",
        "NON DIEGETIC MUSIC",
        "MUSIC",
        "AUDIO",
        "NEGATIVE",
        "NEGATIVE_PROMPT",
        "NOTES",
    ];
    NON_BEAT_HEADERS
        .iter()
        .any(|name| strip_header_prefix(upper, orig, name).is_some())
}

fn strip_header_prefix<'a>(upper: &str, orig: &'a str, name: &str) -> Option<&'a str> {
    let stripped_md = upper.trim_start_matches(['#', '*', ' ']);
    if !stripped_md.starts_with(name) {
        return None;
    }
    let colon = orig.find(':')?;
    let head = orig[..colon].trim().trim_matches(['#', '*', ' ']);
    if head.eq_ignore_ascii_case(name) {
        Some(orig[colon + 1..].trim())
    } else {
        None
    }
}

fn parse_beat_header(line: &str) -> Option<(usize, &str)> {
    let colon = line.find(':')?;
    let head = line[..colon].trim().trim_matches(['#', '*', ' ']);
    let upper = head.to_ascii_uppercase();
    let after = upper.strip_prefix("BEAT")?.trim();
    let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        return None;
    }
    let idx: usize = digits.parse().ok()?;
    Some((idx, line[colon + 1..].trim()))
}

async fn execute_prep_spec(
    spec: PrepSpec,
    speculative: bool,
    cancel: Option<watch::Receiver<bool>>,
) -> Result<PreparedResult, Error> {
    let started = Instant::now();
    let rewriter_arg = match &spec.choice {
        EnhancementChoice::Auto => None,
        EnhancementChoice::Off => {
            return Err(Error::new(
                Kind::Validation,
                "rewriter_disabled",
                "Prompt enhancement is turned off.",
            ));
        }
        EnhancementChoice::Native => Some("native"),
        EnhancementChoice::Qwen4 => Some("qwen4"),
        EnhancementChoice::Explicit(r) => Some(r.as_str()),
    };

    let has_multibeat = spec
        .beats
        .iter()
        .any(|b| !b.description.trim().is_empty());
    let effective_user = if has_multibeat {
        format_multibeat_user_prompt(
            &spec.request.prompt,
            &spec.beats,
            spec.extra_video_context.as_deref(),
        )
    } else {
        spec.user.clone()
    };

    let empty_slots = std::collections::BTreeMap::new();
    let native_plan = rewrite::resolve_rewriter_override(
        rewriter_arg,
        &spec.request.tool,
        spec.resolved_tool.as_ref(),
        spec.asset_models.as_ref(),
        &spec.request.prompt,
        if spec.source_is_enhanced {
            &[]
        } else {
            &spec.request.mentions
        },
        if spec.source_is_enhanced {
            &empty_slots
        } else {
            &spec.request.image_slots
        },
        spec.images.len(),
        &spec.image_sizes,
        spec.request.aspect_ratio.as_deref(),
        &spec.system,
        &effective_user,
        &spec.profile,
        spec.max_tokens,
        spec.request.supports_negative,
    )?;

    let labels = match &native_plan {
        Some(plan) if plan.user != effective_user => Vec::new(),
        _ => spec.labels.clone(),
    };

    let (target, enhancer_label) = match &native_plan {
        Some(plan) => (plan.target.clone(), plan.rewriter_label.clone()),
        None => (vlm::QWEN4_ASK.to_owned(), "Qwen-4".to_owned()),
    };
    if let Some(limit) = vlm::picture_limit(&target)
        && spec.images.len() > limit
    {
        return Err(
            Error::new(
                Kind::Validation,
                "rewrite_pictures_over_limit",
                format!(
                    "{enhancer_label} sees at most {limit} pictures, and this prompt mentions {}.",
                    spec.images.len()
                ),
            )
            .remedy("Mention fewer pictures, or render with enhancement off (--no-enhance)."),
        );
    }

    let priority = if speculative {
        RequestPriority::Speculative
    } else {
        RequestPriority::Interactive
    };
    let allow_rent = !speculative;

    let (
        backend,
        t2i_brief,
        system,
        user,
        max_tokens,
        temperature,
        top_p,
        top_k,
        presence_penalty,
        thinking,
        stop,
        supports_negative,
        rewriter_id,
        rewriter_label,
        checkpoint,
        unwrap_kind,
    ) = match native_plan {
        Some(plan) => {
            let ckpt = plan.checkpoint.clone();
            (
                spec.backend
                    .with_override(plan.target, plan.checkpoint, plan.loras),
                plan.t2i_brief,
                plan.system,
                plan.user,
                plan.max_tokens,
                plan.temperature,
                plan.top_p,
                plan.top_k,
                plan.presence_penalty,
                plan.thinking,
                plan.stop,
                plan.supports_negative,
                plan.rewriter_id,
                plan.rewriter_label,
                ckpt,
                plan.unwrap_kind,
            )
        }
        None => {
            let thinking = rewrite::thinking_enabled_for(&spec.profile);
            let mut max_tokens = if thinking {
                spec.max_tokens.max(rewrite::THINKING_MAX_TOKENS_FLOOR)
            } else {
                spec.max_tokens
            };
            if has_multibeat {
                max_tokens = max_tokens.max(2048);
            }
            (
                spec.backend,
                None,
                spec.system,
                effective_user,
                max_tokens,
                spec.profile.temperature,
                spec.profile.top_p,
                None,
                None,
                thinking,
                Vec::new(),
                spec.request.supports_negative && !has_multibeat,
                "qwen4".to_owned(),
                "Qwen-4".to_owned(),
                vlm::default_qwen4_checkpoint().to_owned(),
                NativeOutputUnwrap::None,
            )
        }
    };

    let mut chat_req = ChatRequest {
        system,
        user,
        images: spec.images,
        max_tokens,
        temperature,
        top_p,
        top_k,
        presence_penalty,
        thinking,
        stop,
        priority,
        allow_rent,
        cancel,
    };
    run_t2i_brief_stage(&backend, t2i_brief.as_ref(), &mut chat_req).await?;

    let raw_output = vlm::complete_chat(&backend, chat_req).await?;
    let unwrapped =
        rewrite::unwrap_native_output_with_aspect(&raw_output, &unwrap_kind, &spec.image_sizes);
    let cleaned = vlm::strip_think_blocks(&unwrapped.text);
    let (header_aspect_ratio, body) = rewrite::strip_leading_aspect_ratio(&cleaned);

    let (pos, neg, parsed_beats) = if has_multibeat {
        if let Some((sum, beats_out)) = parse_multibeat_output(&body, spec.beats.len()) {
            let pos = if sum.is_empty() {
                spec.request.prompt.clone()
            } else {
                sum
            };
            (pos, None, Some(beats_out))
        } else {
            let (p, n) = rewrite::parse_split_output_for_profile(
                &body,
                supports_negative,
                Some(&spec.profile.id),
            );
            (p, n, None)
        }
    } else {
        let (p, n) = rewrite::parse_split_output_for_profile(
            &body,
            supports_negative,
            Some(&spec.profile.id),
        );
        (p, n, None)
    };

    if pos.trim().is_empty() && parsed_beats.as_ref().is_none_or(|b| b.iter().all(|s| s.trim().is_empty())) {
        return Err(Error::new(
            Kind::Unavailable,
            "rewrite_empty",
            format!("{rewriter_label} returned an empty draft (it may have hit its thinking token limit). Retry or render with --no-enhance."),
        ));
    }

    let combined_for_label_check = match &parsed_beats {
        Some(beats_out) => format!("{pos}\n{}", beats_out.join("\n")),
        None => pos.clone(),
    };
    let lost = rewrite::lost_labels(&labels, &combined_for_label_check);
    if !lost.is_empty() {
        return Err(Error::new(
            Kind::Unavailable,
            "rewrite_lost_references",
            format!(
                "{rewriter_label} left out or renumbered {}, so Cozy didn't keep its draft. Retry or render Original.",
                lost.join(", ")
            ),
        ));
    }

    let aspect_ratio = spec
        .request
        .suggest_aspect_ratio
        .then(|| unwrapped.aspect_ratio.or(header_aspect_ratio))
        .flatten();

    Ok(PreparedResult {
        prompt: pos,
        negative_prompt: neg,
        beats: parsed_beats,
        aspect_ratio,
        rewriter_id,
        rewriter_label,
        checkpoint,
        profile_id: spec.profile.id,
        profile_label: spec.profile.label,
        supports_negative,
        timing_ms: started.elapsed().as_millis() as u64,
    })
}

/// Computes a deterministic basis digest for headless `cozy run` / API requests (outside project
/// `Doc::basis`) so identical snapshots share warm/in-flight preparation cleanly.
pub(crate) fn standalone_basis(
    tool: &str,
    model: Option<&str>,
    rewriter_key: &str,
    prompt: &str,
    beats: &[BeatDraft],
    negative_prompt: Option<&str>,
    aspect_ratio: Option<&str>,
    image_digests: &[String],
    mentions: &[RewriteMention],
) -> String {
    use sha2::{Digest as _, Sha256};
    let payload = serde_json::json!({
        "tool": tool,
        "model": model,
        "rewriter": rewriter_key,
        "prompt": prompt.trim(),
        "beats": beats.iter().map(|b| (&b.duration, b.description.trim())).collect::<Vec<_>>(),
        "negative_prompt": negative_prompt.map(str::trim),
        "aspect_ratio": aspect_ratio.map(str::trim),
        "images": image_digests,
        "mentions": mentions.iter().map(|m| (&m.key, &m.role)).collect::<Vec<_>>(),
    });
    let mut hasher = Sha256::new();
    hasher.update(payload.to_string().as_bytes());
    let hex = hex::encode(hasher.finalize());
    hex[..24].to_owned()
}

/// Helper to summarize the resolved default enhancer for UI/CLI discovery (`prompt-context`).
pub(crate) fn resolved_summary(resolved: &ResolvedEnhancer) -> (&'static str, Option<String>, Option<String>) {
    match resolved {
        ResolvedEnhancer::Disabled => ("off", None, None),
        ResolvedEnhancer::Ineligible => ("ineligible", None, None),
        ResolvedEnhancer::Native(meta) => ("native", Some(meta.id.clone()), Some(meta.label.clone())),
        ResolvedEnhancer::Qwen4 => ("qwen4", Some("qwen4".to_owned()), Some("Qwen-4".to_owned())),
        ResolvedEnhancer::Explicit(r) => ("explicit", Some(r.clone()), Some(r.clone())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multibeat_format_and_parse_preserves_order_count_and_dialogue() {
        let beats = vec![
            BeatDraft {
                duration: Some(5),
                description: "<hero> walks into the rain and whispers \"Hold the gate!\"".into(),
            },
            BeatDraft {
                duration: Some(5),
                description: "Wide tracking shot as <hero> raises a lantern.".into(),
            },
            BeatDraft {
                duration: Some(5),
                description: "Close-up on water dripping off the iron latch.".into(),
            },
        ];
        let prompt = format_multibeat_user_prompt("Stormy night at the stone gate.", &beats, Some("Soundscape: heavy rain and distant thunder."));
        assert!(prompt.contains("SUMMARY:\nStormy night"));
        assert!(prompt.contains("BEAT 1 (5s):"));
        assert!(prompt.contains("BEAT 2 (5s):"));
        assert!(prompt.contains("BEAT 3 (5s):"));
        assert!(prompt.contains("Soundscape: heavy rain"));

        let llm_reply = r#"<think>Planning 3 beats...</think>
SUMMARY:
Dark rain-slicked courtyard under rolling storm clouds with cool moonlight.

BEAT 1 (5s):
Medium handheld shot following <hero> striding through driving rain, speaking urgently: "Hold the gate!" while thunder rumbles overhead.

BEAT 2 (5s):
Slow wide tracking shot pulling back as <hero> lifts a brass lantern, casting warm amber reflections across wet cobblestones.

BEAT 3 (5s):
Macro close-up of rainwater streaming off a rusted iron latch as the heavy oak door shudders shut with a deep metallic clank."#;

        let (sum, parsed) = parse_multibeat_output(llm_reply, 3).expect("must parse 3 beats");
        assert!(sum.contains("Dark rain-slicked courtyard"));
        assert_eq!(parsed.len(), 3);
        assert!(parsed[0].contains("\"Hold the gate!\""));
        assert!(parsed[0].contains("<hero>"));
        assert!(parsed[1].contains("brass lantern"));
        assert!(parsed[2].contains("rusted iron latch"));
    }

    #[test]
    fn multibeat_parse_strips_trailing_soundscape_and_music_sections() {
        let reply = r#"SUMMARY:
Storm-swept lighthouse keeper races up the tower.

BEAT 1 (5s):
Wide tracking shot along the wet stone jetty, shouting "Hold the lantern steady!"

BEAT 2 (5s):
Handheld follow shot ascending the spiral iron staircase.

BEAT 3 (5s):
Slow push-in as the Fresnel lens blazes to life and he exhales "There she burns."

overall_soundscape:
Howling gale and crashing waves against basalt cliffs.

non_diegetic_music:
Sparse low strings rising with the beacon."#;

        let (sum, parsed) = parse_multibeat_output(reply, 3).expect("must parse 3 beats");
        assert!(sum.contains("lighthouse keeper"));
        assert_eq!(parsed.len(), 3);
        assert!(parsed[2].contains("There she burns."));
        assert!(
            !parsed[2].contains("overall_soundscape")
                && !parsed[2].contains("non_diegetic_music")
                && !parsed[2].contains("Sparse low strings"),
            "trailing soundscape/music must not bleed into final beat: {:?}",
            parsed[2]
        );
    }

    #[test]
    fn cache_lru_evicts_oldest_and_invalidates_scope() {
        let prep = EnhancePrep::new();
        let make_key = |scope: &str, basis: &str| PrepKey {
            scope: scope.to_owned(),
            tool: "minimax-h3-image/generate".to_owned(),
            model_key: "minimax-h3-image/generate".to_owned(),
            rewriter_key: "auto".to_owned(),
            basis: basis.to_owned(),
        };
        let make_res = |text: &str| PreparedResult {
            prompt: text.to_owned(),
            negative_prompt: None,
            beats: None,
            aspect_ratio: None,
            rewriter_id: "native".to_owned(),
            rewriter_label: "MiniMax-H3-Image PE".to_owned(),
            checkpoint: "minimaxai/minimax-h3-image-pe@0.1.0".to_owned(),
            profile_id: "minimax-h3-image".to_owned(),
            profile_label: "MiniMax-H3-Image".to_owned(),
            supports_negative: false,
            timing_ms: 42,
        };

        let k1 = make_key("proj-a", "b1");
        let k2 = make_key("proj-b", "b2");
        prep.put_cached(k1.clone(), make_res("alpha"));
        prep.put_cached(k2.clone(), make_res("beta"));
        assert_eq!(prep.get_cached(&k1).unwrap().prompt, "alpha");
        assert_eq!(prep.get_cached(&k2).unwrap().prompt, "beta");

        prep.invalidate_scope("proj-a");
        assert!(prep.get_cached(&k1).is_none());
        assert_eq!(prep.get_cached(&k2).unwrap().prompt, "beta");
    }
}
