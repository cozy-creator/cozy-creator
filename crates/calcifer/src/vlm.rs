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
//!    agreement when `--on new` is requested).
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
use tokio::sync::{broadcast, watch};

use crate::{api::Api, store::RunJournal};

/// Cozy's own VLM callable: chat, captions, routing and the Qwen-4 prompt enhancer.
pub(crate) const QWEN4_ASK: &str = "qwen4/ask";

/// How many pictures one ask of `target` (`qwen4/ask`, `qwen3.5/ask`) takes, as its built-in card declares (`images.max_length`).
pub(crate) fn picture_limit(target: &str) -> Option<usize> {
    let (package, function) = target.split_once('/')?;
    let card = ::api::builtins::find(package)?.interface();
    let ask = card.callables.into_iter().find(|callable| callable.name == function)?;
    let images = ask.request.fields.into_iter().find(|field| field.name == "images")?;
    images.constraints.max_length.and_then(|max| usize::try_from(max).ok())
}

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
    /// Scheduling priority (`Interactive` for foreground user-blocked calls; `Speculative` for
    /// background typing preparation strictly below active renders).
    pub(crate) priority: ::api::machine::RequestPriority,
    /// Whether this call is allowed to rent a new GPU (`On::New`). Always `false` for speculative
    /// background drafting (`cl-1426`).
    pub(crate) allow_rent: bool,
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

    /// Overrides the target callable, model checkpoint, and optional LoRA terms for a native
    /// rewriter run while preserving unified Calcifer placement and vault isolation.
    pub(crate) fn with_override(
        self,
        target: impl Into<String>,
        checkpoint: impl Into<String>,
        loras: Vec<String>,
    ) -> Self {
        match self {
            Self::CalciferRun {
                api,
                project_id,
                on,
                hub,
                agreed,
                ..
            } => Self::CalciferRun {
                api,
                project_id,
                on,
                hub,
                agreed,
                target: target.into(),
                checkpoint: checkpoint.into(),
                loras,
            },
        }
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

/// Asks the VLM and returns both raw text and `finish_reason` so callers can reject truncated
/// (`finish_reason == "length"`) or unclosed-`<think>` completions cleanly.
pub(crate) async fn complete_chat_detailed(
    backend: &VlmBackend,
    req: ChatRequest,
) -> Result<ChatCompletion, Error> {
    ask(backend, req).await?.complete().await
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
    pub(crate) effective_priority: Option<::api::machine::RequestPriority>,
}

#[derive(Default)]
struct RunningAttempts {
    priorities: std::collections::HashMap<(String, String), ::api::machine::RequestPriority>,
}

impl RunningAttempts {
    fn observe(&mut self, id: &RunId, machine: &str, queue: &[::api::machine::Queued]) {
        for entry in queue {
            if entry.own && entry.running && crate::store::calcifer_id(&entry.run) == id.as_str() {
                self.priorities.insert((machine.to_owned(), entry.run.clone()), entry.priority);
            }
        }
    }

    fn observe_machines(&mut self, api: &Api, id: &RunId) {
        let seen = crate::machines::lock(&api.machines.seen);
        for (name, state) in seen.iter() {
            if let Some(queue) = state.frame.as_ref().and_then(|f| f.queue.as_deref()) {
                self.observe(id, name, queue);
            }
        }
    }

    fn settled(
        &self,
        machine: Option<&str>,
        sent_id: &str,
        outcome: Option<&::api::machine::Outcome>,
    ) -> ChatExecution {
        let Some(machine) = machine.filter(|s| !s.trim().is_empty()) else {
            return ChatExecution::default();
        };
        if !outcome.is_some_and(|o| o.status == "succeeded" && !o.memoized) {
            return ChatExecution::default();
        }
        let key = (machine.to_owned(), sent_id.to_owned());
        ChatExecution {
            executed_machine: Some(machine.to_owned()),
            effective_priority: self.priorities.get(&key).copied(),
        }
    }
}

/// Watch the existing Engine status stream alongside this response. Completed
/// roots leave the status queue, so retain the observation until the winning
/// attempt and actual machine are known from the settled run journal.
pub(crate) async fn complete_chat_with_execution(
    backend: &VlmBackend,
    req: ChatRequest,
) -> Result<(String, ChatExecution), Error> {
    let VlmBackend::CalciferRun { api, .. } = backend;
    let mut changed = api.calcifer.machines_changed();
    let asked = ask(backend, req).await?;
    let id = asked.guard.id.clone();
    let mut seen = RunningAttempts::default();
    seen.observe_machines(api, &id);
    let mut answer = std::pin::pin!(asked.answer());
    let out = loop {
        tokio::select! {
            answer = &mut answer => break answer?,
            Ok(()) = changed.changed() => seen.observe_machines(api, &id),
        }
    };
    let execution = api.calcifer.run_store(id.as_str())
        .and_then(|store| store.run(id.as_str()))
        .ok()
        .flatten()
        .map(|row| {
            let machine = row.machine.as_deref().map(|name| api.calcifer.machine_name_now(name));
            seen.settled(machine.as_deref(), row.sent_id().as_str(), row.outcome.as_ref())
        })
        .unwrap_or_default();
    Ok((out, execution))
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

struct CalciferRunGuard {
    api: Arc<Api>,
    id: RunId,
    ended: bool,
}

impl Drop for CalciferRunGuard {
    fn drop(&mut self) {
        if !self.ended
            && let Err(err) = self.api.calcifer.cancel(&self.id)
        {
            tracing::warn!(run = %self.id, "canceling VLM run after caller dropped stream: {err}");
        }
    }
}

/// Outcome of an internal JSON package call (`vlm::run_json_call`), preserving the executing
/// machine and whether this call provisioned a new rental even on terminal run failure so
/// `--on new` callers can reuse the newly rented pod instead of double-renting (`cl-1496`).
pub(crate) struct JsonCallOutcome {
    pub result: Result<Value, Error>,
    pub executed_machine: Option<String>,
    pub rented_new: bool,
}

/// A question put to a VLM: its run, followed to its end. Dropped before that, the run is canceled.
struct Asked {
    guard: CalciferRunGuard,
    /// Its run as it was submitted.
    run: Run,
    tail: broadcast::Receiver<(RunId, Event)>,
    stop: watch::Receiver<bool>,
    cancel: Option<watch::Receiver<bool>>,
}

impl Asked {
    fn execution_facts(&self) -> (Option<String>, bool) {
        let (calcifer, id) = (&self.guard.api.calcifer, self.guard.id.as_str());
        let row = calcifer
            .run_store(id)
            .and_then(|store| store.run(id))
            .ok()
            .flatten();
        let machine = self
            .run
            .machine
            .clone()
            .or_else(|| row.as_ref().and_then(|r| r.machine.clone()));
        let rented_new = row
            .as_ref()
            .is_some_and(|r| r.wants == "new" || r.wants.starts_with("new:"));
        (machine, rented_new)
    }

    /// Awaits terminal completion and returns the settled run's JSON result document.
    async fn result_value(self) -> Result<Value, Error> {
        self.into_json_call_outcome().await?.result
    }

    /// Awaits terminal completion and returns [`JsonCallOutcome`], preserving `executed_machine`
    /// and `rented_new` even when the run ends in `Failed`/`Canceled` so `--on new` callers do not
    /// double-rent a second GPU pod (`cl-1496`).
    async fn into_json_call_outcome(mut self) -> Result<JsonCallOutcome, Error> {
        while !is_terminal_status(self.run.status) {
            let received = tokio::select! {
                received = self.tail.recv() => received,
                () = wait_canceled(Some(&mut self.stop)) => return Err(Error::new(Kind::Unavailable, "calcifer_stopping", "Calcifer is stopping.")),
                () = wait_canceled(self.cancel.as_mut()) => return Err(Error::new(Kind::Conflict, "canceled", "VLM request was canceled.")),
            };
            match received {
                Ok((
                    id,
                    Event::Completed { run, .. }
                    | Event::Failed { run, .. }
                    | Event::Canceled { run, .. },
                )) if id == self.guard.id => self.run = run,
                Ok(_) => {}
                Err(broadcast::error::RecvError::Lagged(_)) => {
                    if let Some(run) = self.record() {
                        self.run = run;
                    }
                }
                Err(broadcast::error::RecvError::Closed) => {
                    return Err(Error::new(
                        Kind::Unavailable,
                        "calcifer_stopping",
                        "Calcifer is stopping.",
                    ));
                }
            }
        }
        self.guard.ended = true;
        let (executed_machine, rented_new) = self.execution_facts();
        if self.run.status != Status::Completed {
            let said = self
                .run
                .reason
                .as_ref()
                .map(|reason| reason.message.clone());
            return Ok(JsonCallOutcome {
                result: Err(Error::new(
                    Kind::Unavailable,
                    "vlm_run_failed",
                    said.unwrap_or_else(|| "VLM run failed on machine.".to_owned()),
                )),
                executed_machine,
                rented_new,
            });
        }
        Ok(JsonCallOutcome {
            result: Ok(self.run.result.unwrap_or(Value::Null)),
            executed_machine,
            rented_new,
        })
    }

    /// Completed raw response text + `finish_reason` from the settled run result.
    async fn complete(self) -> Result<ChatCompletion, Error> {
        let result = self.result_value().await?;
        let raw_text = extract_qwen_result_text(Some(&result)).unwrap_or_default();
        let finish_reason = extract_qwen_finish_reason(Some(&result));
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

    fn record(&self) -> Option<Run> {
        let (calcifer, id) = (&self.guard.api.calcifer, self.guard.id.as_str());
        let row = calcifer
            .run_store(id)
            .and_then(|store| store.run(id))
            .ok()??;
        calcifer.record(&row).ok()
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
                return Err(Error::new(
                    Kind::Unavailable,
                    "calcifer_stopping",
                    "Calcifer is stopping.",
                ));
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
            Err(broadcast::error::RecvError::Lagged(_)) => {
                if let Some(snapshot) = lookup_run(&run.id) {
                    match classify_prepare_run(&snapshot) {
                        PrepareOutcome::Completed => return Ok(()),
                        PrepareOutcome::Failed(err) => return Err(err),
                        PrepareOutcome::Pending => {}
                    }
                }
            }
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
/// result document and executing machine name (`cl-1496`).
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_json_call(
    api: &Arc<Api>,
    project_id: Option<&str>,
    on: &[On],
    hub: &str,
    agreed: Option<&Agreed>,
    rent_for_jobs: Option<&[crate::rentals::Placing]>,
    target: &str,
    input: Map<String, Value>,
    priority: ::api::machine::RequestPriority,
    allow_rent: bool,
    cancel: Option<watch::Receiver<bool>>,
) -> Result<JsonCallOutcome, Error> {
    if is_canceled(cancel.as_ref()) {
        return Err(Error::new(
            Kind::Conflict,
            "canceled",
            "Request was canceled.",
        ));
    }
    ::api::config::check_retired_vlm_env()?;
    let hub = if hub.trim().is_empty() {
        crate::runs::hub(api, "")
    } else {
        hub.to_owned()
    };
    let asked = submit_internal_run(
        api,
        project_id,
        on,
        &hub,
        agreed,
        rent_for_jobs,
        target,
        input,
        Vec::new(),
        Vec::new(),
        true,
        priority,
        allow_rent,
        cancel,
    )
    .await?;
    asked.into_json_call_outcome().await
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
            .map_err(|e| Error::new(Kind::Internal, "vlm_stage_task", e.to_string()))??;
            image_digests.push(digest.to_string());
        }
    }

    let input = build_vlm_input(target, image_digests, &req);
    submit_internal_run(
        api,
        project_id,
        on,
        hub,
        agreed,
        None,
        target,
        input,
        vec![format!("model.model={checkpoint}")],
        loras.to_vec(),
        req.plain,
        req.priority,
        req.allow_rent,
        req.cancel,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn submit_internal_run(
    api: &Arc<Api>,
    project_id: Option<&str>,
    on: &[On],
    hub: &str,
    agreed: Option<&Agreed>,
    rent_for_jobs: Option<&[crate::rentals::Placing]>,
    target: &str,
    input: Map<String, Value>,
    terms: Vec<String>,
    loras: Vec<String>,
    plain: bool,
    priority: ::api::machine::RequestPriority,
    allow_rent: bool,
    mut cancel: Option<watch::Receiver<bool>>,
) -> Result<Asked, Error> {
    let mut effective_on: Vec<On> = if allow_rent {
        on.to_vec()
    } else {
        on.iter()
            .filter(|o| !matches!(o, On::New(_)))
            .cloned()
            .collect()
    };
    if priority.is_speculative() {
        // Owner decision (2026-12-18, cl-1426): speculative draft preparation must NEVER rent a
        // new GPU and must NEVER evict or delay an active render on a busy machine. Restrict
        // placement to already-ready, currently idle machines (running == 0).
        let idle_ready: Vec<String> = api
            .machines
            .list(false)
            .await
            .map(|list| {
                list.machines
                    .into_iter()
                    .filter(|m| m.state == ::api::calcifer::MachineState::Ready && m.running == 0)
                    .map(|m| m.name)
                    .collect()
            })
            .unwrap_or_default();
        let filtered: Vec<On> = if effective_on.is_empty()
            || effective_on.iter().any(|o| matches!(o, On::Any))
        {
            idle_ready.into_iter().map(On::Machine).collect()
        } else {
            effective_on
                .into_iter()
                .filter(|o| match o {
                    On::Machine(name) => idle_ready.iter().any(|r| r == name),
                    _ => false,
                })
                .collect()
        };
        if filtered.is_empty() {
            return Err(Error::new(
                Kind::Unavailable,
                "speculative_deferred",
                "All ready machines are busy; prompt enhancement will run when you press Render.",
            ));
        }
        effective_on = filtered;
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
        ..Default::default()
    };

    let mut stop = api.stop_signal();
    let mut prepare_state = PrepareRetryState::new(MAX_PREPARE_ATTEMPTS);

    let (submitted, guard, tail) = loop {
        if *stop.borrow() {
            return Err(Error::new(
                Kind::Unavailable,
                "calcifer_stopping",
                "Calcifer is stopping.",
            ));
        }
        if cancel.as_ref().is_some_and(|rx| *rx.borrow()) {
            return Err(Error::new(
                Kind::Conflict,
                "canceled",
                "VLM request was canceled.",
            ));
        }

        let mut tail = api.calcifer.subscribe();
        let mut nonce = [0u8; 12];
        getrandom::fill(&mut nonce).expect("OS provides randomness");
        let key = format!("vlm-{}", hex::encode(nonce));
        if allow_rent
            && matches!(ask.on.as_slice(), [On::New(_)])
            && let Some(jobs) = rent_for_jobs.filter(|j| !j.is_empty())
        {
            crate::runs::keep_auto_jobs(api, project_id, &key, jobs).await?;
        }
        // Owner decision (2026-12-17, xs-262; 2026-12-18, cl-1426): live user-blocked VLM requests
        // run at `RequestPriority::Interactive`; speculative drafting prep is gated above to idle
        // ready machines (no rentals, no busy GPUs) and sent on the wire as `Background` so
        // pre-#4909 remote GPU engines accept the batch JSON without serde unknown-variant errors.
        let wire_priority = if priority.is_speculative() {
            ::api::machine::RequestPriority::Background
        } else {
            priority
        };
        // In a task of its own: a caller gone as its run is recorded leaves it canceled, not queued with no one to follow it.
        let (owner, ask) = (api.clone(), ask.clone());
        let submitting = async move {
            let submitted = crate::runs::request_vlm(&owner, &key, ask, wire_priority).await?;
            let guard = CalciferRunGuard { id: submitted.run.id.clone(), ended: submitted.preparing, api: owner };
            Ok::<_, Error>((submitted, guard))
        };
        let submitting = tokio::spawn(crate::private_io::context(crate::private_io::current(), submitting));
        let (submitted, guard) = submitting.await.map_err(|e| Error::internal("vlm_submit", e.to_string()))??;
        match prepare_state.on_submitted(submitted.preparing) {
            PrepareStep::Ready => break (submitted, guard, tail),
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
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn observed_route_uses_only_completed_machine_and_matching_running_attempt() {
        use ::api::machine::{Outcome, Queued, RequestPriority};

        let mut attempts = RunningAttempts::default();
        let id = RunId::mint([42; 12]);
        let mut root = Queued {
            own: true,
            run: id.to_string(),
            priority: RequestPriority::Interactive,
            ..Default::default()
        };
        let success = Outcome { status: "succeeded".into(), ..Default::default() };
        let done = |seen: &RunningAttempts| {
            seen.settled(Some("pod"), id.as_str(), Some(&success))
        };
        attempts.observe(&id, "pod", &[root.clone()]);
        assert_eq!(done(&attempts).effective_priority, None, "only queued");
        root.running = true;
        attempts.observe(&id, "elsewhere", &[root.clone()]);
        root.own = false;
        attempts.observe(&id, "pod", &[root.clone()]);
        root.own = true;
        root.run = RunId::mint([1; 12]).to_string();
        attempts.observe(&id, "pod", &[root.clone()]);
        let missing = serde_json::to_value(done(&attempts)).unwrap();
        assert_eq!(missing, json!({"executed_machine": "pod"}));

        root.run = id.to_string();
        attempts.observe(&id, "pod", &[root.clone()]);
        assert_eq!(
            serde_json::to_value(done(&attempts)).unwrap(),
            json!({"executed_machine": "pod", "effective_priority": "interactive"})
        );
        root.run = format!("{id}~2");
        assert_eq!(attempts.settled(Some("pod"), &root.run, Some(&success)).effective_priority, None);
        root.priority = RequestPriority::Background;
        attempts.observe(&id, "pod", &[root.clone()]);
        let retry = attempts.settled(Some("pod"), &root.run, Some(&success));
        assert_eq!(retry.effective_priority, Some(RequestPriority::Background));

        let memo = Outcome { memoized: true, ..success.clone() };
        for outcome in [Some(&memo), None] {
            let unseen = attempts.settled(Some("pod"), id.as_str(), outcome);
            assert_eq!(serde_json::to_value(unseen).unwrap(), json!({}));
        }
        assert_eq!(attempts.settled(None, id.as_str(), Some(&success)), ChatExecution::default());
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
        let rental_backend = VlmBackend::resolve_with(&api, None, vec![On::New(None)], String::new(), None)
            .expect("standalone routing with --on new must resolve cleanly");
        match rental_backend {
            VlmBackend::CalciferRun { project_id, on, .. } => {
                assert!(project_id.is_none());
                assert_eq!(on, vec![On::New(None)]);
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

        // 5. Broadcast lag recovers completion from the store lookup callback.
        let (lag_tx, mut lag_tail) = broadcast::channel::<(RunId, Event)>(1);
        let _ = lag_tx.send((
            other_id.clone(),
            Event::Log {
                sequence_number: 1,
                at_ms: 1_000,
                level: "info".into(),
                text: "msg 1".into(),
            },
        ));
        let _ = lag_tx.send((
            other_id,
            Event::Log {
                sequence_number: 2,
                at_ms: 2_000,
                level: "info".into(),
                text: "msg 2".into(),
            },
        ));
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
            priority: ::api::machine::RequestPriority::Interactive,
            allow_rent: true,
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
