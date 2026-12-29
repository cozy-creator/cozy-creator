//! Shared fast Vision-Language Model (VLM) client for Calcifer.
//!
//! Used by both per-asset auto-captioning (`POST /v1/projects/{id}/assets/{name}/caption`) and
//! the Universal Live Prompt Rewriter (`POST /v1/projects/{id}/rewrite`).
//!
//! Resolution order (`VlmBackend::resolve`, cl-1382):
//! 1. Refuse if any retired VLM env var (`COZY_VLM_BASE_URL`, `COZY_VLM_API_KEY`, `COZY_VLM_MODEL`,
//!    `COZY_LLAMA_URL`, `COZY_LLAMA_API_KEY`) is set (`config_retired`, cl-1378).
//! 2. Submit `qwen4/ask` unpinned through Calcifer's unified placement path (soonest-finish across
//!    eligible machines, encrypted-project peer exclusion of cl-1363, or renting under the caller's
//!    agreement when `--on new:<card>` is requested).
use std::{
    fmt,
    sync::{Arc, OnceLock},
};

use ::api::{
    calcifer::{Agreed, Event, On, Run, RunRequest, Status},
    error::{Error, Kind},
    ids::RunId,
};
use base64::Engine as _;
use serde_json::{Map, Value};
use tokio::sync::{broadcast, oneshot, watch};

use crate::{api::Api, store::RunJournal};

/// Cozy's own VLM callable: chat, captions, routing and the Qwen-4 prompt enhancer.
pub(crate) const QWEN4_ASK: &str = "qwen4/ask";

/// Default TensorHub checkpoint used when routing through a ready GPU machine's `qwen4/ask` tool,
/// derived from the built-in `qwen4` package manifest's `ask` model slot default.
pub(crate) fn default_qwen4_checkpoint() -> &'static str {
    static CHECKPOINT: OnceLock<String> = OnceLock::new();
    CHECKPOINT
        .get_or_init(|| {
            ::api::builtins::find("qwen4")
                .expect("built-in qwen4 package must be registered")
                .interface()
                .callables
                .into_iter()
                .find(|c| c.name == "ask")
                .and_then(|c| c.models.into_iter().find(|slot| slot.param == "model"))
                .and_then(|slot| slot.default)
                .expect("built-in qwen4/ask must declare a default model slot")
        })
        .as_str()
}
/// Maximum number of preparation runs (`Submitted { preparing: true, .. }`, such as a fresh
/// machine's runtime update or local package install) to wait out before re-submitting `qwen4/ask`.
const MAX_PREPARE_ATTEMPTS: usize = 3;

/// An image attached to a multimodal VLM user turn.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct VlmImage {
    /// Standard base64-encoded image bytes (used only if `file_sha256` is absent).
    pub(crate) base64: String,
    /// Optional project CAS digest (`sha256:<hex>`) so Calcifer machine runs can reference the
    /// file directly without re-staging bytes.
    pub(crate) file_sha256: Option<String>,
}

impl VlmImage {
    /// Creates a digest-only image reference for `CalciferRun` backends without reading or
    /// base64-encoding file bytes from disk.
    pub(crate) fn from_sha256(file_sha256: String) -> Self {
        Self {
            base64: String::new(),
            file_sha256: Some(file_sha256),
        }
    }
}

/// Parameters for a single VLM chat request (streaming or non-streaming).
#[derive(Clone)]
pub(crate) struct ChatRequest {
    pub(crate) system: String,
    pub(crate) user: String,
    /// Its words are finished: a `<title>` in them names no box of the project (`RunRequest::plain`). Only the router's are still
    /// the user's own.
    pub(crate) plain: bool,
    pub(crate) images: Vec<VlmImage>,
    /// Optional longest-edge cap (pixels) passed as `max_edge` to vision-capable VLM targets
    /// (`qwen4/ask`, `qwen3.5/ask`) to avoid blowing up vision token counts on multi-megapixel inputs.
    pub(crate) max_edge: Option<u32>,
    pub(crate) max_tokens: u32,
    pub(crate) temperature: f32,
    pub(crate) top_p: Option<f32>,
    pub(crate) top_k: Option<i32>,
    pub(crate) presence_penalty: Option<f32>,
    pub(crate) thinking: bool,
    pub(crate) stop: Vec<String>,
    /// `Interactive` where someone waits for the answer, `Normal` for a part of a render, `Batch` for what is prepared while they type.
    pub(crate) priority: ::api::machine::Priority,
    /// Whether this call is allowed to rent a new GPU (`On::New`). Always `false` for speculative
    /// background drafting (`cl-1426`).
    pub(crate) allow_rent: bool,
    /// `RunRequest::downloads`.
    pub(crate) downloads: ::api::machine::Allowed,
    /// Optional cancellation signal; when `true`, the request aborts promptly.
    pub(crate) cancel: Option<watch::Receiver<bool>>,
}

impl fmt::Debug for ChatRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChatRequest")
            .field("system_len", &self.system.len())
            .field("user_len", &self.user.len())
            .field("plain", &self.plain)
            .field("images", &self.images.len())
            .field("max_edge", &self.max_edge)
            .field("max_tokens", &self.max_tokens)
            .field("temperature", &self.temperature)
            .field("top_p", &self.top_p)
            .field("top_k", &self.top_k)
            .field("presence_penalty", &self.presence_penalty)
            .field("thinking", &self.thinking)
            .field("stop", &self.stop.len())
            .field("priority", &self.priority)
            .field("allow_rent", &self.allow_rent)
            .field("has_cancel", &self.cancel.is_some())
            .finish()
    }
}

/// Resolved backend for fast VLM chat completions.
#[derive(Clone)]
pub(crate) enum VlmBackend {
    /// Calcifer `qwen4/ask` (or overridden native rewriter `qwen3.5/ask`) run placed through
    /// Calcifer's unified placement path (cl-1382).
    CalciferRun {
        api: Arc<Api>,
        project_id: Option<String>,
        on: Vec<On>,
        hub: String,
        agreed: Option<Agreed>,
        target: String,
        checkpoint: String,
        loras: Vec<String>,
    },
}

impl fmt::Debug for VlmBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CalciferRun {
                project_id,
                on,
                hub,
                target,
                checkpoint,
                loras,
                ..
            } => f
                .debug_struct("VlmBackend::CalciferRun")
                .field("project_id", project_id)
                .field("on", on)
                .field("hub", hub)
                .field("target", target)
                .field("checkpoint", checkpoint)
                .field("loras", loras)
                .finish(),
        }
    }
}

impl VlmBackend {
    /// Resolves an unpinned Calcifer `qwen4/ask` VLM backend placed by Calcifer's unified
    /// placement path (soonest-finish, project pinned machines, encrypted-project peer exclusion
    /// of cl-1363). Refuses loudly (`config_retired`) if any retired VLM env var is set (cl-1378).
    pub(crate) fn resolve(api: &Arc<Api>, project_id: Option<&str>) -> Result<Self, Error> {
        Self::resolve_with(api, project_id, Vec::new(), String::new(), None)
    }

    /// Resolves a Calcifer `qwen4/ask` VLM backend with explicit placement target (`on`), `hub`,
    /// and rental `agreed` ceiling (for `model=auto` routing runs that may rent on `On::New`).
    pub(crate) fn resolve_with(
        api: &Arc<Api>,
        project_id: Option<&str>,
        on: Vec<On>,
        hub: String,
        agreed: Option<Agreed>,
    ) -> Result<Self, Error> {
        ::api::config::check_retired_vlm_env()?;
        let hub = if hub.trim().is_empty() {
            crate::runs::hub(api, "")
        } else {
            hub
        };
        Ok(Self::CalciferRun {
            api: api.clone(),
            project_id: project_id.map(str::to_owned),
            on,
            hub,
            agreed,
            target: QWEN4_ASK.to_owned(),
            checkpoint: default_qwen4_checkpoint().to_owned(),
            loras: Vec::new(),
        })
    }
}

pub(crate) use ::api::think::strip_think_blocks;

/// Completed VLM response text plus wire stop metadata (`finish_reason`) from the run result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ChatCompletion {
    /// Raw model text before `<think>` stripping so prompt enhancers can reject unclosed reasoning
    /// blocks or unwrap structured official upsampler envelopes before validation.
    pub(crate) raw_text: String,
    /// Wire `finish_reason` reported by the LLM runtime (`"stop"`, `"length"`, `"capacity"`, ...).
    pub(crate) finish_reason: Option<String>,
}

/// Asks the VLM and returns its whole answer, its thinking stripped.
pub(crate) async fn complete_chat(backend: &VlmBackend, req: ChatRequest) -> Result<String, Error> {
    ask(backend, req).await?.answer().await
}

async fn ask(backend: &VlmBackend, req: ChatRequest) -> Result<Asked, Error> {
    if is_canceled(req.cancel.as_ref()) {
        return Err(Error::new(
            Kind::Conflict,
            "canceled",
            "VLM request was canceled.",
        ));
    }
    let VlmBackend::CalciferRun {
        api,
        project_id,
        on,
        hub,
        agreed,
        target,
        checkpoint,
        loras,
    } = backend;
    ask_calcifer_run(
        api,
        project_id.as_deref(),
        on,
        hub,
        agreed.as_ref(),
        target,
        checkpoint,
        loras,
        req,
    )
    .await
}

/// Evidence from the completed VLM attempt. A requested priority or a placement
/// quote is never evidence that the machine executed the call at that priority.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub(crate) struct ChatExecution {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) executed_machine: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) effective_priority: Option<::api::machine::Priority>,
}

impl ChatExecution {
    /// Of a run on `machine` that ended with `outcome`; empty unless it ran there and succeeded.
    pub(crate) fn of(machine: String, outcome: &::api::machine::Outcome) -> Self {
        if outcome.status != "succeeded" || outcome.memoized {
            return Self::default();
        }
        Self { executed_machine: Some(machine), effective_priority: outcome.priority }
    }
}

pub(crate) async fn complete_chat_with_execution(
    backend: &VlmBackend,
    req: ChatRequest,
) -> Result<(String, ChatExecution), Error> {
    let VlmBackend::CalciferRun { api, .. } = backend;
    let asked = ask(backend, req).await?;
    let (project, id) = (asked.run.project_id.clone(), asked.guard.id.clone());
    let out = asked.answer().await?;
    let execution = crate::api::find_scoped(api, project.as_deref(), id.as_str()).await.ok().and_then(|row| Some(ChatExecution::of(api.calcifer.machine_name_now(row.machine.as_deref()?), row.outcome.as_ref()?)));
    Ok((out, execution.unwrap_or_default()))
}

fn is_canceled(cancel: Option<&watch::Receiver<bool>>) -> bool {
    cancel.is_some_and(|rx| *rx.borrow())
}

async fn wait_canceled(cancel: Option<&mut watch::Receiver<bool>>) {
    match cancel {
        Some(rx) => {
            let _ = rx.wait_for(|v| *v).await;
        }
        None => std::future::pending::<()>().await,
    }
}

/// The code of what a stop of Calcifer cut off: it didn't fail, and what asked for it asks again after the start.
pub(crate) const STOPPING: &str = "calcifer_stopping";
/// A function's own no to what it was asked (`strassen::AuthorError::REFUSED`).
pub(crate) const REFUSED: &str = "request_refused";
/// A rewrite made ahead isn't sent now: it's left for the Render.
pub(crate) const DEFERRED: &str = "speculative_deferred";

fn stopping() -> Error {
    Error::new(Kind::Unavailable, STOPPING, "Calcifer is stopping.")
}

struct CalciferRunGuard {
    api: Arc<Api>,
    id: RunId,
    ended: bool,
    /// Given up after its run is canceled.
    _turn: Option<crate::enhance::Turn>,
}

impl Drop for CalciferRunGuard {
    fn drop(&mut self) {
        crate::machines::lock(&self.api.calcifer.awaited).remove(&self.id);
        if !self.ended
            && let Err(err) = self.api.calcifer.cancel(&self.id)
        {
            tracing::warn!(run = %self.id, "canceling VLM run after caller dropped stream: {err}");
        }
    }
}

/// A question put to a VLM: its run, followed to its end. Dropped before that, the run is canceled.
struct Asked {
    guard: CalciferRunGuard,
    /// Its run as it was submitted.
    run: Run,
    tail: broadcast::Receiver<(RunId, Event)>,
    stop: watch::Receiver<bool>,
    cancel: Option<watch::Receiver<bool>>,
    withdraw: Option<watch::Receiver<bool>>,
    stage: Option<Arc<crate::enhance::StageControl>>,
    phase: Option<crate::enhance::PhaseCallback>,
    started_busy: bool,
}

impl Asked {
    /// Awaits its run's end; an error if it failed.
    async fn ended(mut self) -> Result<Run, Error> {
        let project = self.run.project_id.clone();
        let mut had_gpu_wait = self.run.waiting.as_deref().is_some_and(|w| !w.is_empty());
        let report_phase = |phase: &Option<crate::enhance::PhaseCallback>,
                            next: crate::enhance::SpeculativePhase,
                            machine: Option<&str>| {
            if let Some(cb) = phase {
                cb(next, machine);
            }
        };
        let mark_computing = |stage: &Option<Arc<crate::enhance::StageControl>>| -> Result<(), Error> {
            if let Some(stage) = stage
                && !stage.mark_computing()
            {
                return Err(Error::new(
                    Kind::Conflict,
                    crate::enhance::WITHDRAWN,
                    "Speculative enhancement was withdrawn for a higher-priority request.",
                ));
            }
            Ok(())
        };
        while !is_terminal_status(self.run.status) {
            let received = tokio::select! {
                biased;
                () = wait_canceled(Some(&mut self.stop)) => return Err(stopping()),
                () = wait_canceled(self.withdraw.as_mut()) => {
                    return Err(Error::new(
                        Kind::Conflict,
                        crate::enhance::WITHDRAWN,
                        "Speculative enhancement was withdrawn for a higher-priority request.",
                    ));
                }
                () = wait_canceled(self.cancel.as_mut()) => {
                    return Err(Error::new(
                        Kind::Conflict,
                        crate::enhance::CANCELED,
                        "VLM request was canceled.",
                    ));
                }
                received = self.tail.recv() => received,
            };
            match received {
                Ok((
                    id,
                    Event::Completed { run, .. }
                    | Event::Failed { run, .. }
                    | Event::Canceled { run, .. },
                )) if id == self.guard.id => self.run = run,
                Ok((id, Event::Queued { run, .. })) if id == self.guard.id => {
                    if self.started_busy
                        || run.machine.is_none()
                        || run.waiting.as_deref().is_some_and(|w| !w.is_empty())
                    {
                        report_phase(
                            &self.phase,
                            crate::enhance::SpeculativePhase::Queued,
                            run.machine.as_deref(),
                        );
                    }
                    self.run = run;
                }
                Ok((id, Event::Waiting { reason, gpus, .. })) if id == self.guard.id => {
                    if reason.is_empty() {
                        // Only treat a cleared wait as active GPU computation once the run has
                        // actually been granted a GPU (or started on an idle machine and is
                        // already `InProgress`). Clearing pre-send waits like `"sending to ..."`
                        // or CPU-side `"importing ..."` while the machine is busy must NOT flip a
                        // queued speculative rewrite into `Computing` / `Enhancing` (`cl-1855`).
                        let has_gpu = self.guard.api.calcifer.had_gpu(&self.guard.id);
                        if has_gpu
                            || (!self.started_busy
                                && !had_gpu_wait
                                && self.run.status == Status::InProgress)
                        {
                            mark_computing(&self.stage)?;
                            had_gpu_wait = false;
                            self.started_busy = false;
                            report_phase(
                                &self.phase,
                                crate::enhance::SpeculativePhase::Enhancing,
                                self.run.machine.as_deref(),
                            );
                        }
                    } else {
                        had_gpu_wait |= gpus.is_some();
                        report_phase(
                            &self.phase,
                            crate::enhance::SpeculativePhase::Queued,
                            self.run.machine.as_deref(),
                        );
                    }
                }
                Ok((id, Event::Progress { progress, .. })) if id == self.guard.id => {
                    let has_gpu = self.guard.api.calcifer.had_gpu(&self.guard.id);
                    if progress.waiting_on.is_empty()
                        && (has_gpu
                            || (!self.started_busy
                                && !had_gpu_wait
                                && self.run.status == Status::InProgress))
                    {
                        mark_computing(&self.stage)?;
                        had_gpu_wait = false;
                        self.started_busy = false;
                        report_phase(
                            &self.phase,
                            crate::enhance::SpeculativePhase::Enhancing,
                            self.run.machine.as_deref(),
                        );
                    }
                }
                Ok((
                    id,
                    Event::OutputDelta { .. }
                    | Event::OutputTextDelta { .. }
                    | Event::ReasoningTextDelta { .. },
                )) if id == self.guard.id => {
                    mark_computing(&self.stage)?;
                    had_gpu_wait = false;
                    self.started_busy = false;
                    report_phase(
                        &self.phase,
                        crate::enhance::SpeculativePhase::Enhancing,
                        self.run.machine.as_deref(),
                    );
                }
                Ok((id, Event::InProgress { run, .. })) if id == self.guard.id => {
                    let machine = run.machine.as_deref();
                    let has_gpu = run.gpu_width.is_some()
                        || self.guard.api.calcifer.had_gpu(&self.guard.id);
                    if run.waiting.as_deref().is_some_and(|w| !w.is_empty()) {
                        had_gpu_wait = true;
                        report_phase(&self.phase, crate::enhance::SpeculativePhase::Queued, machine);
                    } else if has_gpu || (!self.started_busy && !had_gpu_wait) {
                        mark_computing(&self.stage)?;
                        had_gpu_wait = false;
                        self.started_busy = false;
                        report_phase(&self.phase, crate::enhance::SpeculativePhase::Enhancing, machine);
                    }
                    self.run = run;
                }
                Ok(_) => {}
                Err(broadcast::error::RecvError::Lagged(_)) => {
                    self.run = crate::api::as_it_stands(&self.guard.api, project.as_deref(), &self.guard.id).await?;
                }
                Err(broadcast::error::RecvError::Closed) => return Err(stopping()),
            }
        }
        self.guard.ended = true;
        if self.run.status == Status::Canceled {
            return Err(Error::new(
                Kind::Conflict,
                crate::enhance::CANCELED,
                "VLM request was canceled.",
            ));
        }
        if self.run.status != Status::Completed {
            let missed = self.guard.api.machines.never_came(&self.run);
            // Lost with a machine that takes nothing any more, it's asked again elsewhere. On one that stays it failed: its engine starts anew each
            // time, and would again.
            let gone = || self.run.machine.as_deref().is_some_and(|machine| self.guard.api.machines.gone(machine).is_some());
            if self.run.reason.as_ref().is_some_and(|reason| reason.code == crate::project::UNSENT || reason.code == ::api::calcifer::MACHINE_LOST && gone()) {
                let said = missed.as_ref().map(|missed| missed.line.clone()).or(self.run.reason.map(|reason| reason.message));
                let mut unsent = Error::new(Kind::Unavailable, crate::project::UNSENT, said.unwrap_or_default());
                unsent.metadata = missed.and_then(|missed| serde_json::to_value(missed).ok());
                return Err(unsent);
            }
            if let Some(reason) = self.run.reason.as_ref().filter(|reason| reason.code == UNAGREED && self.run.machine.as_deref() == Some("local")) {
                let mut unagreed = Error::new(Kind::Conflict, UNAGREED, reason.message.clone());
                unagreed.metadata = Some(serde_json::json!({"needs_bytes": reason.needs_bytes}));
                return Err(unagreed);
            }
            let (code, said) = match self.run.reason {
                Some(reason) if reason.code == REFUSED => (REFUSED, reason.message),
                Some(reason) => ("vlm_run_failed", reason.message),
                None => ("vlm_run_failed", "VLM run failed on machine.".to_owned()),
            };
            return Err(Error::new(Kind::Unavailable, code, said));
        }
        Ok(self.run)
    }

    /// Completed raw response text + `finish_reason` from the settled run result.
    async fn complete(self) -> Result<ChatCompletion, Error> {
        let result = self.ended().await?.result;
        let raw_text = extract_qwen_result_text(result.as_ref()).unwrap_or_default();
        let finish_reason = extract_qwen_finish_reason(result.as_ref());
        Ok(ChatCompletion {
            raw_text,
            finish_reason,
        })
    }

    /// Its answer, as its run's result holds it: words said on the way may be of an attempt that was lost.
    async fn answer(self) -> Result<String, Error> {
        let done = self.complete().await?;
        Ok(strip_think_blocks(&done.raw_text).trim().to_owned())
    }
}

pub(crate) fn extract_qwen_result_text(result: Option<&Value>) -> Option<String> {
    let obj = result?.as_object()?;
    if let Some(texts) = obj.get("texts").and_then(Value::as_array)
        && let Some(first) = texts.first().and_then(Value::as_str)
    {
        return Some(first.to_owned());
    }
    obj.get("text").and_then(Value::as_str).map(str::to_owned)
}

pub(crate) fn extract_qwen_finish_reason(result: Option<&Value>) -> Option<String> {
    result?
        .as_object()?
        .get("finish_reason")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PrepareRetryState {
    waited: usize,
    max_attempts: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrepareStep {
    /// The submitted run is ready to stream directly (`preparing == false`).
    Ready,
    /// Wait for the returned preparation run to finish, then re-submit under a fresh key.
    WaitAndRetry,
    /// Exceeded `max_attempts` consecutive `preparing == true` responses; fail with `vlm_preparing`.
    Exhausted,
}

impl PrepareRetryState {
    fn new(max_attempts: usize) -> Self {
        Self {
            waited: 0,
            max_attempts,
        }
    }

    fn on_submitted(&mut self, preparing: bool) -> PrepareStep {
        if !preparing {
            return PrepareStep::Ready;
        }
        if self.waited >= self.max_attempts {
            return PrepareStep::Exhausted;
        }
        self.waited += 1;
        PrepareStep::WaitAndRetry
    }
}

fn is_terminal_status(status: Status) -> bool {
    matches!(
        status,
        Status::Completed | Status::Failed | Status::Canceled
    )
}

fn prep_subject(run: &Run) -> String {
    match run.machine.as_deref().filter(|m| !m.trim().is_empty()) {
        Some(machine) => format!("Machine {machine} preparation ({})", run.target),
        None => format!("Calcifer preparation ({})", run.target),
    }
}

fn vlm_preparing_error(run: &Run) -> Error {
    let message = match run.machine.as_deref().filter(|m| !m.trim().is_empty()) {
        Some(machine) => format!(
            "Machine {machine} is still installing or preparing ({}) before VLM can run. Retry once it finishes.",
            run.target
        ),
        None => format!(
            "Calcifer is still running a preparation update ({}) before VLM can run. Retry once it finishes.",
            run.target
        ),
    };
    Error::new(Kind::Unavailable, "vlm_preparing", message)
        .remedy("Wait for preparation to complete and retry.")
}

fn prep_stream_closed_error(run: &Run) -> Error {
    let target = match run.machine.as_deref().filter(|m| !m.trim().is_empty()) {
        Some(m) => format!("machine {m} preparation ({})", run.target),
        None => format!("Calcifer preparation ({})", run.target),
    };
    Error::new(
        Kind::Unavailable,
        "preparation_failed",
        format!("Lost Calcifer event stream while waiting for {target}."),
    )
}

fn prep_run_failed_error(run: &Run, canceled: bool) -> Error {
    let subject = prep_subject(run);
    let detail = run
        .reason
        .as_ref()
        .map(|r| r.message.trim())
        .filter(|msg| !msg.is_empty());
    let msg = match (canceled, detail) {
        (true, Some(detail)) => format!("{subject} was canceled: {detail}"),
        (true, None) => format!("{subject} was canceled."),
        (false, Some(detail)) => format!("{subject} failed: {detail}"),
        (false, None) => format!("{subject} failed."),
    };
    Error::new(Kind::Unavailable, "preparation_failed", msg)
}

enum PrepareOutcome {
    Pending,
    Completed,
    Failed(Error),
}

fn classify_prepare_run(run: &Run) -> PrepareOutcome {
    match run.status {
        Status::Completed => PrepareOutcome::Completed,
        Status::Failed => PrepareOutcome::Failed(prep_run_failed_error(run, false)),
        Status::Canceled => PrepareOutcome::Failed(prep_run_failed_error(run, true)),
        _ => PrepareOutcome::Pending,
    }
}

fn classify_prepare_event(event: &Event) -> PrepareOutcome {
    match event {
        Event::Completed { .. } => PrepareOutcome::Completed,
        Event::Failed { run, .. } => PrepareOutcome::Failed(prep_run_failed_error(run, false)),
        Event::Canceled { run, .. } => PrepareOutcome::Failed(prep_run_failed_error(run, true)),
        _ => PrepareOutcome::Pending,
    }
}

pub(crate) async fn wait_for_preparing_run<F>(
    run: &Run,
    tail: &mut broadcast::Receiver<(RunId, Event)>,
    stop: &mut watch::Receiver<bool>,
    mut cancel: Option<&mut watch::Receiver<bool>>,
    lookup_run: F,
) -> Result<(), Error>
where
    F: Fn(&RunId) -> Option<Run>,
{
    match classify_prepare_run(run) {
        PrepareOutcome::Completed => return Ok(()),
        PrepareOutcome::Failed(err) => return Err(err),
        PrepareOutcome::Pending => {}
    }

    // Cl-1375: rely on the preparation run's own lifecycle/liveness events and user cancel,
    // never a 600 s wall-clock `prep_deadline` that kills a slow package install or update.
    loop {
        let received = tokio::select! {
            biased;
            () = wait_canceled(Some(&mut *stop)) => {
                return Err(stopping());
            }
            () = wait_canceled(cancel.as_deref_mut()) => {
                return Err(Error::new(
                    Kind::Conflict,
                    "canceled",
                    "VLM request was canceled.",
                ));
            }
            ev = tail.recv() => ev,
        };

        match received {
            Ok((id, event)) if id == run.id => match classify_prepare_event(&event) {
                PrepareOutcome::Completed => return Ok(()),
                PrepareOutcome::Failed(err) => return Err(err),
                PrepareOutcome::Pending => {}
            },
            Ok(_) => {}
            Err(broadcast::error::RecvError::Lagged(_)) => match lookup_run(&run.id).map(|now| classify_prepare_run(&now)) {
                // No record of it: it ended, and was cleared away once a newer one had.
                None | Some(PrepareOutcome::Completed) => return Ok(()),
                Some(PrepareOutcome::Failed(err)) => return Err(err),
                Some(PrepareOutcome::Pending) => {}
            },
            Err(broadcast::error::RecvError::Closed) => {
                if let Some(snapshot) = lookup_run(&run.id) {
                    match classify_prepare_run(&snapshot) {
                        PrepareOutcome::Completed => return Ok(()),
                        PrepareOutcome::Failed(err) => return Err(err),
                        PrepareOutcome::Pending => {}
                    }
                }
                return Err(prep_stream_closed_error(run));
            }
        }
    }
}

fn target_declares_field(target: &str, field: &str) -> bool {
    let trimmed = target.trim().strip_prefix("_/").unwrap_or(target.trim());
    let Some((package, function)) = trimmed.split_once('/') else {
        return false;
    };
    let Some(card) = ::api::builtins::find(package).map(|b| b.interface()) else {
        return false;
    };
    card.callables
        .into_iter()
        .find(|callable| callable.name == function)
        .is_some_and(|callable| callable.request.fields.iter().any(|f| f.name == field))
}

fn build_vlm_input(
    target: &str,
    image_digests: Vec<String>,
    req: &ChatRequest,
) -> Map<String, Value> {
    let mut input = Map::new();
    input.insert("prompt".into(), Value::String(req.user.clone()));
    if !req.system.trim().is_empty() {
        input.insert("system".into(), Value::String(req.system.clone()));
    }
    if !image_digests.is_empty() {
        input.insert(
            "images".into(),
            Value::Array(image_digests.into_iter().map(Value::String).collect()),
        );
    }
    if let Some(max_edge) = req.max_edge
        && target_declares_field(target, "max_edge")
    {
        input.insert("max_edge".into(), Value::from(max_edge));
    }
    input.insert("thinking".into(), Value::Bool(req.thinking));
    input.insert("max_tokens".into(), Value::from(req.max_tokens));
    input.insert(
        "temperature".into(),
        Value::from(f64::from(req.temperature)),
    );
    if let Some(top_p) = req.top_p {
        input.insert("top_p".into(), Value::from(f64::from(top_p)));
    }
    if let Some(top_k) = req.top_k {
        input.insert("top_k".into(), Value::from(top_k));
    }
    if let Some(pp) = req.presence_penalty {
        input.insert("presence_penalty".into(), Value::from(f64::from(pp)));
    }
    if !req.stop.is_empty() {
        input.insert(
            "stop".into(),
            Value::Array(req.stop.iter().cloned().map(Value::String).collect()),
        );
    }
    ::api::builtins::plain_sampling(target, &mut input);
    input
}

/// Invokes a composable Cozy package target (such as `_/prompt-enhancer/enhance` or a custom
/// third-party `.wasm` prompt enhancer) through Calcifer's unified placement, speculative idle
/// gating, `preparing: true` retry loop, and cancel-on-drop guard, returning its settled JSON
/// result document (`cl-1496`).
pub(crate) async fn run_json_call(
    api: &Arc<Api>,
    place: crate::enhance::Place,
    target: &str,
    input: Map<String, Value>,
) -> Result<Value, Error> {
    Ok(run_call(api, place, target, input).await?.result.unwrap_or(Value::Null))
}

/// `run_json_call`, answered by its run, which has files too.
pub(crate) async fn run_call(
    api: &Arc<Api>,
    place: crate::enhance::Place,
    target: &str,
    input: Map<String, Value>,
) -> Result<Run, Error> {
    run_call_with_agreed(api, place, target, input, None).await
}

/// `run_call` with an optional explicit rental `agreed` ceiling (used by node-scoped Director Chat).
pub(crate) async fn run_call_with_agreed(
    api: &Arc<Api>,
    place: crate::enhance::Place,
    target: &str,
    input: Map<String, Value>,
    agreed: Option<&Agreed>,
) -> Result<Run, Error> {
    let crate::enhance::Place {
        project,
        on,
        placed,
        hub,
        downloads,
        priority,
        queue_when_busy,
        cancel,
        in_line,
        turn,
        began,
        stage,
        phase,
        box_label: _,
    } = place;
    ::api::config::check_retired_vlm_env()?;
    let hub = if hub.trim().is_empty() {
        crate::runs::hub(api, "")
    } else {
        hub.to_owned()
    };
    let ended = async {
        let asked = submit_internal_run(
            api,
            project.as_deref(),
            &on,
            placed,
            &hub,
            agreed,
            target,
            input,
            Vec::new(),
            Vec::new(),
            true,
            priority,
            priority > ::api::machine::Priority::Batch,
            queue_when_busy,
            downloads,
            cancel,
            in_line,
            turn,
            stage,
            phase,
        )
        .await?;
        if let Some(began) = began {
            began(&asked.run.id);
        }
        asked.ended().await
    }
    .await;
    // A stop cancels it too (`vlm_routes::project_cancel_signal`), whichever is heard first.
    ended.map_err(|error| if *api.stop_signal().borrow() { stopping() } else { error })
}

#[allow(clippy::too_many_arguments)]
async fn ask_calcifer_run(
    api: &Arc<Api>,
    project_id: Option<&str>,
    on: &[On],
    hub: &str,
    agreed: Option<&Agreed>,
    target: &str,
    checkpoint: &str,
    loras: &[String],
    req: ChatRequest,
) -> Result<Asked, Error> {
    let mut image_digests = Vec::with_capacity(req.images.len());
    for img in &req.images {
        if let Some(sha) = &img.file_sha256 {
            image_digests.push(sha.clone());
        } else {
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(img.base64.trim())
                .map_err(|_| {
                    Error::new(
                        Kind::Validation,
                        "vlm_invalid_image",
                        "VLM image is not valid base64.",
                    )
                })?;
            let api_stage = api.clone();
            let proj_stage = project_id.map(str::to_owned);
            let digest = tokio::task::spawn_blocking(move || match proj_stage.as_deref() {
                Some(proj) => crate::runs::files::hold_in(&api_stage, proj, &bytes),
                None => crate::runs::files::hold(&bytes),
            })
            .await
            .map_err(|e| crate::project::unfinished(&e, "vlm_stage_task"))??;
            image_digests.push(digest.to_string());
        }
    }

    let input = build_vlm_input(target, image_digests, &req);
    submit_internal_run(
        api,
        project_id,
        on,
        false,
        hub,
        agreed,
        target,
        input,
        vec![format!("model.model={checkpoint}")],
        loras.to_vec(),
        req.plain,
        req.priority,
        req.allow_rent,
        false,
        req.downloads,
        req.cancel,
        None,
        None,
        None,
        None,
    )
    .await
}

/// The code of a run that a person's own computer doesn't download something large for, as they haven't agreed to it
/// (`machine::RunSpec::downloads`).
pub(crate) const UNAGREED: &str = "download_unagreed";

/// How many bytes that would have been, where that's why a run ended.
pub(crate) fn unagreed(why: &Error) -> Option<u64> {
    (why.code == UNAGREED).then(|| why.metadata.as_ref().and_then(|told| told["needs_bytes"].as_u64()).unwrap_or(0))
}

/// What the key of each run begins with that Calcifer asks for by itself.
pub(crate) const OWN_KEY: &str = "vlm-";

#[allow(clippy::too_many_arguments)]
async fn submit_internal_run(
    api: &Arc<Api>,
    project_id: Option<&str>,
    on: &[On],
    placed: bool,
    hub: &str,
    agreed: Option<&Agreed>,
    target: &str,
    input: Map<String, Value>,
    terms: Vec<String>,
    loras: Vec<String>,
    plain: bool,
    priority: ::api::machine::Priority,
    allow_rent: bool,
    queue_when_busy: bool,
    downloads: ::api::machine::Allowed,
    mut cancel: Option<watch::Receiver<bool>>,
    mut in_line: Option<oneshot::Sender<()>>,
    turn: Option<crate::enhance::Turn>,
    stage: Option<Arc<crate::enhance::StageControl>>,
    phase: Option<crate::enhance::PhaseCallback>,
) -> Result<Asked, Error> {
    let withdraw = stage.as_ref().map(|s| s.subscribe_withdraw());
    let mut effective_on: Vec<On> = if allow_rent {
        on.to_vec()
    } else {
        on.iter()
            .filter(|o| !matches!(o, On::New(_)))
            .cloned()
            .collect()
    };
    if priority == ::api::machine::Priority::Batch {
        if effective_on.contains(&On::Any) {
            effective_on.clear();
        }
        // Of its project's machines, when it names none.
        effective_on = crate::placement::candidates(api, &crate::placement::Work::named(project_id, &effective_on))?.machines;
        if queue_when_busy {
            // Speculative prompt enhancements never rent a new GPU (`allow_rent: false`, cl-1426).
            // When GPUs are busy, queue on ready machines at `Priority::Batch` (`Flex`) behind
            // active renders instead of skipping (`cl-1855`, preferring idle ready machines, else
            // shortest ETA via `runs::prepare`).
            effective_on.retain(|on| matches!(on, On::Machine(name) if api.machines.ready(name)));
            if effective_on.is_empty() {
                return Err(Error::new(
                    Kind::Unavailable,
                    DEFERRED,
                    "No ready GPU machine is available; prompt enhancement will run when you press Render.",
                ));
            }
        } else {
            // Other background `Batch` callers without per-box supersede/withdraw (such as
            // `divide.rs`) remain strictly idle-machine-only and never rent a new GPU (`cl-1426`).
            effective_on.retain(|on| matches!(on, On::Machine(name) if api.machines.idle(name)));
            if effective_on.is_empty() {
                return Err(Error::new(
                    Kind::Unavailable,
                    DEFERRED,
                    "All ready machines are busy; prompt enhancement will run when you press Render.",
                ));
            }
        }
    }

    let ask = RunRequest {
        target: target.to_owned(),
        on: effective_on,
        hub: hub.to_owned(),
        input: Some(input),
        terms,
        loras,
        project: project_id.map(str::to_owned),
        agreed: if allow_rent { agreed.cloned() } else { None },
        no_enhance: true,
        plain,
        downloads,
        ahead: priority == ::api::machine::Priority::Batch,
        // Send speculative prompt enhancements (`queue_when_busy`) at true `Priority::Batch`
        // (`Flex`) so they never preempt or delay active renders; if Render (`Normal`) or Refresh
        // (`Interactive`) arrives while still queued, Calcifer withdraws the waiting Batch run and
        // re-asks immediately (`cl-1855`). Idle-only `Batch` callers (`divide.rs`) keep RC's
        // `priority.max(Normal)` behavior.
        priority: if queue_when_busy {
            priority
        } else {
            priority.max(::api::machine::Priority::Normal)
        },
        ..Default::default()
    };

    let mut stop = api.stop_signal();
    let mut prepare_state = PrepareRetryState::new(MAX_PREPARE_ATTEMPTS);

    let (submitted, guard, tail, started_busy) = loop {
        if *stop.borrow() {
            return Err(stopping());
        }
        if withdraw.as_ref().is_some_and(|rx| *rx.borrow()) {
            return Err(Error::new(
                Kind::Conflict,
                crate::enhance::WITHDRAWN,
                "Speculative enhancement was withdrawn for a higher-priority request.",
            ));
        }
        if cancel.as_ref().is_some_and(|rx| *rx.borrow()) {
            return Err(Error::new(
                Kind::Conflict,
                crate::enhance::CANCELED,
                "VLM request was canceled.",
            ));
        }

        let mut tail = api.calcifer.subscribe();
        // Sample machine busyness BEFORE `request_vlm` submits `submitted.run` so a fast local
        // driver accepting this run cannot make it count itself as busy (`cl-1855`).
        let load_before = api.calcifer.machine_load(true).unwrap_or_default();
        let mut nonce = [0u8; 12];
        getrandom::fill(&mut nonce).expect("OS provides randomness");
        let key = format!("{OWN_KEY}{}", hex::encode(nonce));
        // In a task of its own: a caller gone as its run is recorded leaves it canceled, not queued with no one to follow it.
        let (owner, ask, turn) = (api.clone(), ask.clone(), turn.clone());
        let submitting = async move {
            let submitted = crate::runs::request_vlm(&owner, &key, ask, placed).await?;
            #[cfg(test)]
            drop(owner.calcifer.unnoted.lock().await);
            if !submitted.preparing {
                if queue_when_busy && priority == ::api::machine::Priority::Batch {
                    owner.calcifer.mark_speculative_rewrite(&submitted.run.id);
                }
                crate::machines::lock(&owner.calcifer.awaited).insert(submitted.run.id.clone(), submitted.run.machine.clone().unwrap_or_default());
                owner.calcifer.noted();
            }
            let guard = CalciferRunGuard {
                id: submitted.run.id.clone(),
                ended: submitted.preparing,
                api: owner,
                _turn: turn,
            };
            Ok::<_, Error>((submitted, guard))
        };
        let submitting = tokio::spawn(crate::private_io::context(crate::private_io::current(), submitting));
        let (submitted, guard) = submitting.await.map_err(|e| crate::project::unfinished(&e, "vlm_submit"))??;
        // It's in line, or can't be before its machine is ready.
        drop(in_line.take());
        match prepare_state.on_submitted(submitted.preparing) {
            PrepareStep::Ready => {
                let machine = submitted.run.machine.as_deref();
                let busy_now = machine.is_some_and(|m| {
                    let canonical = api.calcifer.machine_name_now(m);
                    load_before
                        .get(&canonical)
                        .is_some_and(|&(running, _)| running > 0)
                        || !api.machines.ready(m)
                });
                let waiting = submitted
                    .run
                    .waiting
                    .as_deref()
                    .is_some_and(|w| !w.is_empty());
                let queued_initially = busy_now || waiting || machine.is_none();
                if !queued_initially
                    && let Some(stage) = &stage
                    && !stage.mark_computing()
                {
                    return Err(Error::new(
                        Kind::Conflict,
                        crate::enhance::WITHDRAWN,
                        "Speculative enhancement was withdrawn for a higher-priority request.",
                    ));
                }
                if let Some(cb) = &phase {
                    let initial = if queued_initially {
                        crate::enhance::SpeculativePhase::Queued
                    } else {
                        crate::enhance::SpeculativePhase::Enhancing
                    };
                    cb(initial, machine);
                }
                break (submitted, guard, tail, busy_now);
            }
            PrepareStep::Exhausted => {
                // Never cancel shared singleton preparation runs (`Prepared::Install` /
                // `Prepared::Cozy`); let them finish in the background.
                return Err(vlm_preparing_error(&submitted.run));
            }
            PrepareStep::WaitAndRetry => {
                // Preparation runs are shared machine/daemon maintenance runs, NOT owned by this
                // single VLM request. Its `CalciferRunGuard` counts as ended, so caller
                // cancellation simply stops waiting without canceling the shared update.
                tracing::info!(
                    run = %submitted.run.id,
                    machine = submitted.run.machine.as_deref().unwrap_or(""),
                    target = %submitted.run.target,
                    attempt = prepare_state.waited,
                    max_attempts = MAX_PREPARE_ATTEMPTS,
                    "waiting for preparation run before re-submitting VLM request"
                );
                wait_for_preparing_run(
                    &submitted.run,
                    &mut tail,
                    &mut stop,
                    cancel.as_mut(),
                    |run_id| {
                        api.calcifer
                            .run_store(run_id.as_str())
                            .and_then(|store| store.run(run_id.as_str()))
                            .ok()
                            .flatten()
                            .and_then(|row| api.calcifer.record(&row).ok())
                    },
                )
                .await?;
            }
        }
    };

    Ok(Asked {
        guard,
        run: submitted.run,
        tail,
        stop,
        cancel,
        withdraw,
        stage,
        phase,
        started_busy,
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn a_route_says_where_and_at_which_priority_its_chat_ran() {
        use ::api::machine::{Outcome, Priority};

        let said = |outcome: Outcome| serde_json::to_value(ChatExecution::of("pod".into(), &outcome)).unwrap();
        let ran = Outcome { status: "succeeded".into(), priority: Some(Priority::Interactive), ..Default::default() };
        assert_eq!(said(ran.clone()), json!({"executed_machine": "pod", "effective_priority": "interactive"}));
        assert_eq!(said(Outcome { priority: None, ..ran.clone() }), json!({"executed_machine": "pod"}));
        assert_eq!(said(Outcome { memoized: true, ..ran.clone() }), json!({}));
        assert_eq!(said(Outcome { status: "failed".into(), ..ran }), json!({}));
    }

    #[test]
    fn default_qwen4_checkpoint_matches_builtin_qwen4_ask_slot_default() {
        let builtin = ::api::builtins::find("qwen4").expect("qwen4 builtin");
        let expected = builtin
            .interface()
            .callables
            .into_iter()
            .find(|c| c.name == "ask")
            .and_then(|c| c.models.into_iter().find(|slot| slot.param == "model"))
            .and_then(|slot| slot.default)
            .expect("qwen4/ask model slot default");
        assert_eq!(default_qwen4_checkpoint(), expected);
    }

    // Note: select_vlm_machine and its tests were removed in cl-1382; VLM runs are now
    // submitted unpinned and placed through Calcifer's unified soonest-finish placement path.


    #[tokio::test]
    async fn vlm_resolve_is_unpinned_and_never_refuses_vlm_unavailable_cl1382() {
        let dir = tempfile::tempdir().unwrap();
        let home = platform::paths::Home::under(dir.path());
        home.open().unwrap();
        let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
        let cfg = ::api::config::Config::default();
        let machines = crate::machines::Machines::start_with_resume(calcifer.clone(), home, dir.path(), &cfg, false);
        let api = crate::api::Api::new(calcifer.clone(), machines.clone(), "vlm-placement-test");

        let backend = VlmBackend::resolve(&api, Some("proj-1")).expect("must resolve unpinned without ready GPU");
        match backend {
            VlmBackend::CalciferRun { project_id, on, agreed, .. } => {
                assert_eq!(project_id.as_deref(), Some("proj-1"));
                assert!(on.is_empty(), "VLM run must be unpinned so unified placement chooses soonest-finish");
                assert!(agreed.is_none());
            }
        }
        let rental_backend = VlmBackend::resolve_with(&api, None, vec![On::New("rtx-4090".into())], String::new(), None)
            .expect("standalone routing on a new rental must resolve cleanly");
        match rental_backend {
            VlmBackend::CalciferRun { project_id, on, .. } => {
                assert!(project_id.is_none());
                assert_eq!(on, vec![On::New("rtx-4090".into())]);
            }
        }

        machines.close();
        calcifer.close();
    }

    fn test_prep_run_snapshot(
        id: &str,
        target: &str,
        machine: Option<&str>,
        status: &str,
        reason: Option<(&str, &str)>,
    ) -> Run {
        let reason_val = reason.map(|(code, message)| {
            json!({
                "code": code,
                "message": message,
                "origin": "machine",
            })
        });
        serde_json::from_value(json!({
            "id": id,
            "number": 2,
            "kind": "call",
            "target": target,
            "hub": "https://tensorhub.com",
            "machine": machine,
            "status": status,
            "reason": reason_val,
            "created_at_ms": 2_000,
        }))
        .unwrap()
    }

    #[test]
    fn prepare_retry_state_bounds_retries_and_formats_prep_errors() {
        let mut immediate = PrepareRetryState::new(MAX_PREPARE_ATTEMPTS);
        assert_eq!(immediate.on_submitted(false), PrepareStep::Ready);
        assert_eq!(immediate.waited, 0);

        let mut bounded = PrepareRetryState::new(MAX_PREPARE_ATTEMPTS);
        for expected in 1..=MAX_PREPARE_ATTEMPTS {
            assert_eq!(bounded.on_submitted(true), PrepareStep::WaitAndRetry);
            assert_eq!(bounded.waited, expected);
        }
        // A non-preparing response on the attempt right after the final prep retry succeeds.
        let mut succeeds_on_last = bounded.clone();
        assert_eq!(succeeds_on_last.on_submitted(false), PrepareStep::Ready);
        // Another consecutive preparing response exceeds the cap and fails cleanly.
        assert_eq!(bounded.on_submitted(true), PrepareStep::Exhausted);

        let machine_prep = test_prep_run_snapshot(
            "run-prep-m",
            "machine/update",
            Some("kyouko"),
            "queued",
            None,
        );
        let machine_err = vlm_preparing_error(&machine_prep);
        assert_eq!(machine_err.kind, Kind::Unavailable);
        assert_eq!(machine_err.code, "vlm_preparing");
        assert!(machine_err.message.contains("kyouko"));
        assert!(machine_err.remedy.is_some());

        let daemon_prep = test_prep_run_snapshot("run-prep-c", "cozy/update", None, "queued", None);
        let daemon_err = vlm_preparing_error(&daemon_prep);
        assert_eq!(daemon_err.kind, Kind::Unavailable);
        assert_eq!(daemon_err.code, "vlm_preparing");
        assert!(daemon_err.message.contains("Calcifer"));
        assert!(!daemon_err.message.contains("kyouko"));
    }

    #[tokio::test]
    async fn wait_for_preparing_run_handles_already_terminal_runs() {
        let (_tx, mut tail) = broadcast::channel::<(RunId, Event)>(4);
        let (_stop_tx, mut stop_rx) = watch::channel(false);

        let completed = test_prep_run_snapshot(
            "run-prep-done",
            "machine/update",
            Some("kyouko"),
            "completed",
            None,
        );
        assert!(
            wait_for_preparing_run(&completed, &mut tail, &mut stop_rx, None, |_| {
                None
            })
            .await
            .is_ok()
        );

        let failed = test_prep_run_snapshot(
            "run-prep-fail",
            "machine/update",
            Some("kyouko"),
            "failed",
            Some(("install_failed", "wheel hash mismatch")),
        );
        let err =
            wait_for_preparing_run(&failed, &mut tail, &mut stop_rx, None, |_| None)
                .await
                .expect_err("failed prep run must return error");
        assert_eq!(err.kind, Kind::Unavailable);
        assert_eq!(err.code, "preparation_failed");
        assert!(
            err.message
                .contains("Machine kyouko preparation (machine/update)")
        );
        assert!(err.message.contains("wheel hash mismatch"));

        let daemon_failed = test_prep_run_snapshot(
            "run-prep-cozy-fail",
            "cozy/update",
            None,
            "failed",
            Some(("download_failed", "release tarball checksum mismatch")),
        );
        let err = wait_for_preparing_run(
            &daemon_failed,
            &mut tail,
            &mut stop_rx,
            None,
            |_| None,
        )
        .await
        .expect_err("failed daemon prep run must return error");
        assert_eq!(err.kind, Kind::Unavailable);
        assert_eq!(err.code, "preparation_failed");
        assert!(err.message.contains("Calcifer preparation (cozy/update)"));
        assert!(err.message.contains("release tarball checksum mismatch"));

        let canceled = test_prep_run_snapshot(
            "run-prep-cancel",
            "machine/update",
            Some("kyouko"),
            "canceled",
            Some(("superseded", "superseded by newer release")),
        );
        let err =
            wait_for_preparing_run(&canceled, &mut tail, &mut stop_rx, None, |_| None)
                .await
                .expect_err("canceled prep run must return error");
        assert_eq!(err.kind, Kind::Unavailable);
        assert_eq!(err.code, "preparation_failed");
        assert!(err.message.contains("canceled"));
        assert!(err.message.contains("superseded by newer release"));
    }

    #[tokio::test]
    async fn wait_for_preparing_run_tracks_events_cancel_lag_and_closed() {
        let queued = test_prep_run_snapshot(
            "run-prep-live",
            "machine/update",
            Some("kyouko"),
            "queued",
            None,
        );
        let other_id = RunId::try_from("run-unrelated-1".to_owned()).unwrap();

        // 1. Live prep run progresses and completes on broadcast stream.
        let (tx, mut tail) = broadcast::channel::<(RunId, Event)>(8);
        let (_stop_tx, mut stop_rx) = watch::channel(false);
        let (_cancel_tx, mut cancel_rx) = watch::channel(false);
        let _ = tx.send((
            other_id.clone(),
            Event::Failed {
                sequence_number: 1,
                run: test_prep_run_snapshot(
                    "run-unrelated-1",
                    "machine/update",
                    Some("other"),
                    "failed",
                    Some(("boom", "unrelated error")),
                ),
            },
        ));
        let _ = tx.send((
            queued.id.clone(),
            Event::InProgress {
                sequence_number: 2,
                run: test_prep_run_snapshot(
                    "run-prep-live",
                    "machine/update",
                    Some("kyouko"),
                    "in_progress",
                    None,
                ),
            },
        ));
        let _ = tx.send((
            queued.id.clone(),
            Event::Completed {
                sequence_number: 3,
                run: test_prep_run_snapshot(
                    "run-prep-live",
                    "machine/update",
                    Some("kyouko"),
                    "completed",
                    None,
                ),
            },
        ));
        assert!(
            wait_for_preparing_run(
                &queued,
                &mut tail,
                &mut stop_rx,
                Some(&mut cancel_rx),
                |_| None,
            )
            .await
            .is_ok()
        );

        // 2. Live prep run fails and surfaces actual reason.
        let (tx, mut tail) = broadcast::channel::<(RunId, Event)>(4);
        let _ = tx.send((
            queued.id.clone(),
            Event::Failed {
                sequence_number: 4,
                run: test_prep_run_snapshot(
                    "run-prep-live",
                    "machine/update",
                    Some("kyouko"),
                    "failed",
                    Some(("runtime_update_failed", "no space left on device")),
                ),
            },
        ));
        let err = wait_for_preparing_run(
            &queued,
            &mut tail,
            &mut stop_rx,
            Some(&mut cancel_rx),
            |_| None,
        )
        .await
        .expect_err("live failure must return error");
        assert_eq!(err.kind, Kind::Unavailable);
        assert_eq!(err.code, "preparation_failed");
        assert!(err.message.contains("no space left on device"));

        // 3. User cancellation stops waiting cleanly without canceling the shared prep run.
        let (_tx, mut tail) = broadcast::channel::<(RunId, Event)>(4);
        let (cancel_tx, mut cancel_rx) = watch::channel(false);
        let _ = cancel_tx.send(true);
        let err = wait_for_preparing_run(
            &queued,
            &mut tail,
            &mut stop_rx,
            Some(&mut cancel_rx),
            |_| None,
        )
        .await
        .expect_err("user cancel must return canceled error");
        assert_eq!(err.kind, Kind::Conflict);
        assert_eq!(err.code, "canceled");

        // 4. Calcifer stop signal stops waiting cleanly.
        let (stop_tx, mut stop_rx_stopping) = watch::channel(false);
        let _ = stop_tx.send(true);
        let err = wait_for_preparing_run(
            &queued,
            &mut tail,
            &mut stop_rx_stopping,
            None,
            |_| None,
        )
        .await
        .expect_err("stop signal must return calcifer_stopping error");
        assert_eq!(err.kind, Kind::Unavailable);
        assert_eq!(err.code, "calcifer_stopping");

        // 5. Broadcast lag recovers completion from the store lookup callback, or from there being no record any more.
        let (lag_tx, mut lag_tail) = broadcast::channel::<(RunId, Event)>(1);
        let lag = || for n in 1..=2 {
            let _ = lag_tx.send((other_id.clone(), Event::Log { sequence_number: n, at_ms: 1_000, level: "info".into(), text: "msg".into() }));
        };
        lag();
        let completed = test_prep_run_snapshot(
            "run-prep-live",
            "machine/update",
            Some("kyouko"),
            "completed",
            None,
        );
        assert!(
            wait_for_preparing_run(&queued, &mut lag_tail, &mut stop_rx, None, |id| {
                (id == &queued.id).then(|| completed.clone())
            })
            .await
            .is_ok()
        );
        lag();
        let ended = wait_for_preparing_run(&queued, &mut lag_tail, &mut stop_rx, None, |_| None);
        assert!(tokio::time::timeout(std::time::Duration::from_secs(5), ended).await.expect("it goes on waiting").is_ok());

        // 6. Broadcast channel closing recovers terminal completion/failure via snapshot lookup,
        // and returns an error when no terminal state is present.
        let (closed_ok_tx, mut closed_ok_tail) = broadcast::channel::<(RunId, Event)>(1);
        drop(closed_ok_tx);
        assert!(
            wait_for_preparing_run(
                &queued,
                &mut closed_ok_tail,
                &mut stop_rx,
                None,
                |id| (id == &queued.id).then(|| completed.clone()),
            )
            .await
            .is_ok()
        );

        let (closed_fail_tx, mut closed_fail_tail) = broadcast::channel::<(RunId, Event)>(1);
        drop(closed_fail_tx);
        let failed = test_prep_run_snapshot(
            "run-prep-live",
            "machine/update",
            Some("kyouko"),
            "failed",
            Some(("update_failed", "ssh unreachable")),
        );
        let err = wait_for_preparing_run(
            &queued,
            &mut closed_fail_tail,
            &mut stop_rx,
            None,
            |id| (id == &queued.id).then(|| failed.clone()),
        )
        .await
        .expect_err("closed stream with failed snapshot must return terminal error");
        assert_eq!(err.kind, Kind::Unavailable);
        assert_eq!(err.code, "preparation_failed");
        assert!(err.message.contains("ssh unreachable"));

        let (closed_lost_tx, mut closed_lost_tail) = broadcast::channel::<(RunId, Event)>(1);
        drop(closed_lost_tx);
        let err = wait_for_preparing_run(
            &queued,
            &mut closed_lost_tail,
            &mut stop_rx,
            None,
            |_| None,
        )
        .await
        .expect_err("closed stream without terminal snapshot must return stream-lost error");
        assert_eq!(err.kind, Kind::Unavailable);
        assert_eq!(err.code, "preparation_failed");
        assert!(err.message.contains("Lost Calcifer event stream"));
    }

    #[test]
    fn build_vlm_input_serializes_max_edge_for_supported_targets_only() {
        let mut req = ChatRequest {
            system: "guide".into(),
            user: "enhance this".into(),
            plain: true,
            images: Vec::new(),
            max_edge: Some(1024),
            max_tokens: 1024,
            temperature: 0.35,
            top_p: Some(0.9),
            top_k: Some(40),
            presence_penalty: None,
            thinking: false,
            stop: Vec::new(),
            priority: ::api::machine::Priority::Interactive,
            allow_rent: true,
            downloads: Default::default(),
            cancel: None,
        };

        let q4 = build_vlm_input("qwen4/ask", vec!["sha256:1111".into()], &req);
        assert_eq!(q4.get("max_edge"), Some(&json!(1024)));

        let q35 = build_vlm_input("qwen3.5/ask", vec!["sha256:1111".into()], &req);
        assert_eq!(q35.get("max_edge"), Some(&json!(1024)));

        // Non-Qwen targets without a `max_edge` field (e.g. `hunyuan-image-3/think`) omit it.
        let hy = build_vlm_input("hunyuan-image-3/think", vec!["sha256:1111".into()], &req);
        assert_eq!(hy.get("max_edge"), None);

        req.max_edge = None;
        let omitted = build_vlm_input("qwen4/ask", vec!["sha256:1111".into()], &req);
        assert_eq!(omitted.get("max_edge"), None);
    }

    #[test]
    fn extract_qwen_finish_reason_reads_wire_stop_reason() {
        let len = json!({"texts": ["The target"], "finish_reason": "length"});
        assert_eq!(
            extract_qwen_finish_reason(Some(&len)).as_deref(),
            Some("length")
        );
        let stop = json!({"texts": ["Done."], "finish_reason": "stop"});
        assert_eq!(
            extract_qwen_finish_reason(Some(&stop)).as_deref(),
            Some("stop")
        );
        let absent = json!({"texts": ["Done."]});
        assert_eq!(extract_qwen_finish_reason(Some(&absent)), None);
    }
}
