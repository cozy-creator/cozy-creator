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
    collections::VecDeque,
    fmt,
    sync::{Arc, OnceLock},
};

use ::api::{
    calcifer::{Agreed, Event, On, Run, RunRequest, Status},
    error::{Error, Kind},
    ids::RunId,
};
use base64::Engine as _;
use futures_util::{
    StreamExt as _,
    stream::{self, BoxStream},
};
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

/// Strips `<think>...</think>` and Gemma-4 `<|channel>thought...<channel|>` reasoning blocks
/// cleanly across arbitrary streaming chunk boundaries, including pre-opened reasoning blocks that
/// emit an unmatched closing `</think>` / `<channel|>` without a preceding opening tag.
#[derive(Debug, Default)]
pub(crate) struct ThinkStripper {
    in_think: bool,
    pending: String,
    trim_after_think: bool,
    emitted_any: bool,
}

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const CHANNEL_OPEN: &str = "<|channel>";
const CHANNEL_CLOSE: &str = "<channel|>";

impl ThinkStripper {
    /// Feeds a streamed delta chunk and returns any visible text safe to emit immediately.
    pub(crate) fn push(&mut self, chunk: &str) -> String {
        if chunk.is_empty() {
            return String::new();
        }
        self.pending.push_str(chunk);
        let mut out = String::new();

        loop {
            if self.in_think {
                if let Some((idx, close_len)) = find_first_close_tag(&self.pending) {
                    self.pending.drain(..idx + close_len);
                    self.in_think = false;
                    if !self.emitted_any {
                        self.trim_after_think = true;
                    }
                    continue;
                }
                let keep = trailing_prefix_len_any(&self.pending, &[THINK_CLOSE, CHANNEL_CLOSE]);
                let drop_len = self.pending.len() - keep;
                if drop_len > 0 {
                    self.pending.drain(..drop_len);
                }
                break;
            }

            if self.trim_after_think {
                let trimmed_len = self.pending.len() - self.pending.trim_start().len();
                if trimmed_len > 0 {
                    self.pending.drain(..trimmed_len);
                }
                if self.pending.is_empty() {
                    break;
                }
                if !self.pending.starts_with('<') {
                    self.trim_after_think = false;
                }
            }

            let open_match = find_first_open_tag(&self.pending);
            let close_match = find_first_close_tag(&self.pending);

            // An unmatched `</think>` / `<channel|>` before any opening tag means the chat
            // template pre-opened thinking in the prompt; discard everything buffered before it
            // (and clear anything collected in this `push` call) so reasoning never leaks.
            if let Some((close_idx, close_len)) = close_match
                && open_match.is_none_or(|(open_idx, _)| close_idx < open_idx)
            {
                out.clear();
                self.pending.drain(..close_idx + close_len);
                self.in_think = false;
                self.emitted_any = false;
                self.trim_after_think = true;
                continue;
            }

            if let Some((idx, open_len)) = open_match {
                let visible = &self.pending[..idx];
                if !visible.is_empty() {
                    out.push_str(visible);
                    self.emitted_any = true;
                    self.trim_after_think = false;
                }
                self.pending.drain(..idx + open_len);
                self.in_think = true;
                continue;
            }

            let keep = trailing_prefix_len_any(
                &self.pending,
                &[THINK_OPEN, THINK_CLOSE, CHANNEL_OPEN, CHANNEL_CLOSE],
            );
            let emit_len = self.pending.len() - keep;
            if emit_len > 0 {
                out.push_str(&self.pending[..emit_len]);
                self.pending.drain(..emit_len);
                self.emitted_any = true;
                self.trim_after_think = false;
            }
            break;
        }

        out
    }

    /// Flushes any buffered visible text at end-of-stream. Unclosed `<think>` content is discarded.
    pub(crate) fn finish(&mut self) -> String {
        if self.in_think {
            self.pending.clear();
            return String::new();
        }
        let mut rest = std::mem::take(&mut self.pending);
        if self.trim_after_think {
            let trimmed = rest.trim_start().to_owned();
            rest = trimmed;
        }
        rest
    }
}

pub(crate) use ::api::think::strip_think_blocks;

fn find_first_open_tag(haystack: &str) -> Option<(usize, usize)> {
    [
        (THINK_OPEN, THINK_OPEN.len()),
        (CHANNEL_OPEN, CHANNEL_OPEN.len()),
    ]
    .into_iter()
    .filter_map(|(tag, len)| find_ascii_ci(haystack, tag).map(|idx| (idx, len)))
    .min_by_key(|&(idx, _)| idx)
}

fn find_first_close_tag(haystack: &str) -> Option<(usize, usize)> {
    [
        (THINK_CLOSE, THINK_CLOSE.len()),
        (CHANNEL_CLOSE, CHANNEL_CLOSE.len()),
    ]
    .into_iter()
    .filter_map(|(tag, len)| find_ascii_ci(haystack, tag).map(|idx| (idx, len)))
    .min_by_key(|&(idx, _)| idx)
}

fn trailing_prefix_len_any(text: &str, tags: &[&str]) -> usize {
    tags.iter()
        .map(|tag| trailing_prefix_len(text, tag))
        .max()
        .unwrap_or(0)
}

/// Finds the first ASCII case-insensitive occurrence of pure-ASCII `needle` inside `haystack`.
fn find_ascii_ci(haystack: &str, needle: &str) -> Option<usize> {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() || h.len() < n.len() {
        return None;
    }
    h.windows(n.len())
        .position(|window| window.eq_ignore_ascii_case(n))
}

/// Returns the longest suffix length of `text` (strictly `< tag.len()`) matching a prefix of
/// pure-ASCII `tag` case-insensitively. Because `tag` is pure ASCII, any matched suffix consists
/// purely of ASCII bytes and therefore always starts on a valid UTF-8 character boundary.
fn trailing_prefix_len(text: &str, tag: &str) -> usize {
    let bytes = text.as_bytes();
    let tag_bytes = tag.as_bytes();
    let max_len = bytes.len().min(tag_bytes.len().saturating_sub(1));
    for len in (1..=max_len).rev() {
        if bytes[bytes.len() - len..].eq_ignore_ascii_case(&tag_bytes[..len]) {
            return len;
        }
    }
    0
}

/// Streams assistant text deltas from the resolved VLM backend with `<think>...</think>` stripped.
pub(crate) async fn stream_chat(
    backend: &VlmBackend,
    req: ChatRequest,
) -> Result<BoxStream<'static, Result<String, Error>>, Error> {
    stream_chat_with_id(backend, req).await.map(|(_, stream)| stream)
}

type ChatStream = BoxStream<'static, Result<String, Error>>;

async fn stream_chat_with_id(
    backend: &VlmBackend,
    req: ChatRequest,
) -> Result<(RunId, ChatStream), Error> {
    if is_canceled(req.cancel.as_ref()) {
        return Err(Error::new(
            Kind::Conflict,
            "canceled",
            "VLM request was canceled.",
        ));
    }
    match backend {
        VlmBackend::CalciferRun {
            api,
            project_id,
            on,
            hub,
            agreed,
            target,
            checkpoint,
            loras,
        } => {
            stream_calcifer_run(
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
    }
}

/// Executes a non-streaming VLM completion and returns the cleaned text (with `<think>` stripped).
pub(crate) async fn complete_chat(backend: &VlmBackend, req: ChatRequest) -> Result<String, Error> {
    if is_canceled(req.cancel.as_ref()) {
        return Err(Error::new(
            Kind::Conflict,
            "canceled",
            "VLM request was canceled.",
        ));
    }
    let mut stream = stream_chat(backend, req).await?;
    let mut out = String::new();
    while let Some(chunk) = stream.next().await {
        out.push_str(&chunk?);
    }
    Ok(out.trim().to_owned())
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
    let (id, mut stream) = stream_chat_with_id(backend, req).await?;
    let mut seen = RunningAttempts::default();
    seen.observe_machines(api, &id);
    let mut out = String::new();
    loop {
        tokio::select! {
            item = stream.next() => match item {
                Some(chunk) => out.push_str(&chunk?),
                None => break,
            },
            Ok(()) = changed.changed() => seen.observe_machines(api, &id),
        }
    }
    let execution = api.calcifer.run_store(id.as_str())
        .and_then(|store| store.run(id.as_str()))
        .ok()
        .flatten()
        .map(|row| {
            let machine = row.machine.as_deref().map(|name| api.calcifer.machine_name_now(name));
            seen.settled(machine.as_deref(), row.sent_id().as_str(), row.outcome.as_ref())
        })
        .unwrap_or_default();
    Ok((out.trim().to_owned(), execution))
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

struct CalciferRunStreamState {
    guard: CalciferRunGuard,
    tail: broadcast::Receiver<(RunId, Event)>,
    stop: watch::Receiver<bool>,
    cancel: Option<watch::Receiver<bool>>,
    stripper: ThinkStripper,
    emitted_raw: String,
    pending: VecDeque<Result<String, Error>>,
    done: bool,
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
        "vlm_run_failed",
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
    Error::new(Kind::Unavailable, "vlm_run_failed", msg)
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

async fn wait_for_preparing_run<F>(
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

fn reconcile_run_snapshot(st: &mut CalciferRunStreamState) {
    let Ok(Some(row)) = st
        .guard
        .api
        .calcifer
        .run_store(st.guard.id.as_str())
        .and_then(|store| store.run(st.guard.id.as_str()))
    else {
        return;
    };
    let Ok(run) = st.guard.api.calcifer.record(&row) else {
        return;
    };
    let terminal = is_terminal_status(run.status);
    if let Some(first_text) = run.text.first()
        && let Some(rest) = first_text.text.strip_prefix(st.emitted_raw.as_str())
        && !rest.is_empty()
    {
        st.emitted_raw.push_str(rest);
        let visible = st.stripper.push(rest);
        if !visible.is_empty() {
            st.pending.push_back(Ok(visible));
        }
    }
    if terminal {
        st.guard.ended = true;
        st.done = true;
        if run.status == Status::Completed {
            if let Some(full) = extract_qwen_result_text(run.result.as_ref())
                && let Some(rest) = full.strip_prefix(st.emitted_raw.as_str())
                && !rest.is_empty()
            {
                let visible = st.stripper.push(rest);
                if !visible.is_empty() {
                    st.pending.push_back(Ok(visible));
                }
            }
            let tail = st.stripper.finish();
            if !tail.is_empty() {
                st.pending.push_back(Ok(tail));
            }
        } else {
            let msg = run
                .reason
                .as_ref()
                .map(|r| r.message.clone())
                .unwrap_or_else(|| "VLM machine run failed.".to_owned());
            st.pending.push_back(Err(Error::new(
                Kind::Unavailable,
                "vlm_run_failed",
                msg,
            )));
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
    input
}

#[allow(clippy::too_many_arguments)]
async fn stream_calcifer_run(
    api: &Arc<Api>,
    project_id: Option<&str>,
    on: &[On],
    hub: &str,
    agreed: Option<&Agreed>,
    target: &str,
    checkpoint: &str,
    loras: &[String],
    req: ChatRequest,
) -> Result<(RunId, ChatStream), Error> {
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

    let mut effective_on: Vec<On> = if req.allow_rent {
        on.to_vec()
    } else {
        on.iter()
            .filter(|o| !matches!(o, On::New(_)))
            .cloned()
            .collect()
    };
    if req.priority.is_speculative() {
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
        terms: vec![format!("model.model={checkpoint}")],
        loras: loras.to_vec(),
        project: project_id.map(str::to_owned),
        agreed: if req.allow_rent { agreed.cloned() } else { None },
        no_enhance: true,
        ..Default::default()
    };

    let mut stop = api.stop_signal();
    let mut cancel = req.cancel;
    let mut prepare_state = PrepareRetryState::new(MAX_PREPARE_ATTEMPTS);

    let (submitted, tail) = loop {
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
        // Owner decision (2026-12-17, xs-262; 2026-12-18, cl-1426): live user-blocked VLM requests
        // run at `RequestPriority::Interactive`; speculative drafting prep is gated above to idle
        // ready machines (no rentals, no busy GPUs) and sent on the wire as `Background` so
        // pre-#4909 remote GPU engines accept the batch JSON without serde unknown-variant errors.
        let wire_priority = if req.priority.is_speculative() {
            ::api::machine::RequestPriority::Background
        } else {
            req.priority
        };
        let submitted = crate::runs::request_vlm(
            api,
            &key,
            ask.clone(),
            wire_priority,
        )
        .await?;
        match prepare_state.on_submitted(submitted.preparing) {
            PrepareStep::Ready => break (submitted, tail),
            PrepareStep::Exhausted => {
                // Never cancel shared singleton preparation runs (`Prepared::Install` /
                // `Prepared::Cozy`); let them finish in the background.
                return Err(vlm_preparing_error(&submitted.run));
            }
            PrepareStep::WaitAndRetry => {
                // Preparation runs are shared machine/daemon maintenance runs, NOT owned by this
                // single VLM request. Intentionally do NOT attach `CalciferRunGuard`, so caller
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

    let mut pending = VecDeque::new();
    let mut stripper = ThinkStripper::default();
    let mut ended = false;
    let mut done = false;

    if is_terminal_status(submitted.run.status) {
        ended = true;
        done = true;
        if submitted.run.status == Status::Completed {
            if let Some(full) = extract_qwen_result_text(submitted.run.result.as_ref()) {
                let mut visible = stripper.push(&full);
                visible.push_str(&stripper.finish());
                if !visible.is_empty() {
                    pending.push_back(Ok(visible));
                }
            }
        } else {
            let msg = submitted
                .run
                .reason
                .as_ref()
                .map(|r| r.message.clone())
                .unwrap_or_else(|| "VLM run failed on machine.".to_owned());
            pending.push_back(Err(Error::new(Kind::Unavailable, "vlm_run_failed", msg)));
        }
    }

    let id = submitted.run.id.clone();
    let state = CalciferRunStreamState {
        guard: CalciferRunGuard {
            api: api.clone(),
            id: submitted.run.id,
            ended,
        },
        tail,
        stop,
        cancel,
        stripper,
        emitted_raw: String::new(),
        pending,
        done,
    };

    let s = stream::unfold(state, |mut st| async move {
        loop {
            if let Some(item) = st.pending.pop_front() {
                if item.is_err() {
                    st.done = true;
                }
                return Some((item, st));
            }
            if st.done {
                return None;
            }
            // Cl-1375 / cl-1401: event-driven wakeup on run broadcast events and cancellation
            // (reconciling from the store only on `RecvError::Lagged` or `Closed`), with no
            // wall-clock timeout or 1 s poll timer.
            let received = tokio::select! {
                ev = st.tail.recv() => ev,
                () = wait_canceled(Some(&mut st.stop)) => {
                    st.done = true;
                    return Some((Err(Error::new(Kind::Unavailable, "calcifer_stopping", "Calcifer is stopping.")), st));
                }
                () = wait_canceled(st.cancel.as_mut()) => {
                    st.done = true;
                    return Some((Err(Error::new(Kind::Conflict, "canceled", "VLM request was canceled.")), st));
                }
            };

            match received {
                Ok((id, event)) if id == st.guard.id => {
                    match event {
                        Event::OutputTextDelta { delta, .. } => {
                            if !delta.is_empty() {
                                st.emitted_raw.push_str(&delta);
                                let visible = st.stripper.push(&delta);
                                if !visible.is_empty() {
                                    st.pending.push_back(Ok(visible));
                                }
                            }
                        }
                        Event::Completed { run, .. } => {
                            st.guard.ended = true;
                            st.done = true;
                            if let Some(full) = extract_qwen_result_text(run.result.as_ref())
                                && let Some(rest) = full.strip_prefix(st.emitted_raw.as_str())
                                && !rest.is_empty()
                            {
                                let visible = st.stripper.push(rest);
                                if !visible.is_empty() {
                                    st.pending.push_back(Ok(visible));
                                }
                            }
                            let tail = st.stripper.finish();
                            if !tail.is_empty() {
                                st.pending.push_back(Ok(tail));
                            }
                        }
                        Event::Failed { run, .. } | Event::Canceled { run, .. } => {
                            st.guard.ended = true;
                            st.done = true;
                            let msg = run
                                .reason
                                .as_ref()
                                .map(|r| r.message.clone())
                                .unwrap_or_else(|| "VLM machine run did not complete.".to_owned());
                            st.pending.push_back(Err(Error::new(
                                Kind::Unavailable,
                                "vlm_run_failed",
                                msg,
                            )));
                        }
                        _ => {}
                    }
                }
                Ok(_) => {}
                Err(broadcast::error::RecvError::Lagged(_)) => {
                    // Recover any missed deltas, progress, or terminal state from the run record.
                    reconcile_run_snapshot(&mut st);
                }
                Err(broadcast::error::RecvError::Closed) => {
                    reconcile_run_snapshot(&mut st);
                    st.done = true;
                }
            }
        }
    });

    Ok((id, s.boxed()))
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

    #[test]
    fn think_stripper_handles_split_tags_mentions_and_unclosed_blocks() {
        // Tag split arbitrarily across chunk boundaries, with leading newlines after </think>,
        // while preserving `<hero>` and `<edit:hero>` mention brackets intact!
        let chunks = [
            "<th",
            "ink>internal reasoning <hero>",
            " more thought</th",
            "ink>\n\nA cinematic shot of <",
            "hero> beside <edit:hero>",
            " in golden light.<think>tail thought",
            "</think> Done.",
        ];
        let mut stripper = ThinkStripper::default();
        let mut out = String::new();
        for c in chunks {
            out.push_str(&stripper.push(c));
        }
        out.push_str(&stripper.finish());
        assert_eq!(
            out,
            "A cinematic shot of <hero> beside <edit:hero> in golden light. Done."
        );

        // Unclosed `<think>` at end of stream must never leak reasoning traces.
        assert_eq!(
            strip_think_blocks("Visible prompt <hero> <think>leaked reasoning"),
            "Visible prompt <hero> "
        );

        // Pure visible text with `<` mentions passes through cleanly.
        assert_eq!(
            strip_think_blocks("Keep <edit:mara> holding <sword>"),
            "Keep <edit:mara> holding <sword>"
        );

        // Pre-opened thinking where completion starts directly inside thinking and emits `</think>`
        // without an opening `<think>` must discard everything before `</think>` (cl-1408).
        assert_eq!(
            strip_think_blocks(
                "Let me analyze the three reference images:\n- <Picture 1>: portrait\n</think>\n\nThe target image shows <Picture 1>."
            ),
            "The target image shows <Picture 1>."
        );
        // Same for Gemma-4 `<channel|>` closing without a preceding `<|channel>`.
        assert_eq!(
            strip_think_blocks("thought\nStep 1: inspect frame<channel|>\nA wide shot of a train."),
            "A wide shot of a train."
        );
        // Split closing tag without opening tag inside one `ThinkStripper::push`.
        let mut preopened = ThinkStripper::default();
        let mut streamed = preopened.push("Let me analyze...\n</think>\n\nClean final prompt.");
        streamed.push_str(&preopened.finish());
        assert_eq!(streamed, "Clean final prompt.");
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
        assert_eq!(err.code, "vlm_run_failed");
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
        assert_eq!(err.code, "vlm_run_failed");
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
        assert_eq!(err.code, "vlm_run_failed");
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
        assert_eq!(err.code, "vlm_run_failed");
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
        assert_eq!(err.code, "vlm_run_failed");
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
        assert_eq!(err.code, "vlm_run_failed");
        assert!(err.message.contains("Lost Calcifer event stream"));
    }

    #[test]
    fn build_vlm_input_serializes_max_edge_for_supported_targets_only() {
        let mut req = ChatRequest {
            system: "guide".into(),
            user: "enhance this".into(),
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
}
