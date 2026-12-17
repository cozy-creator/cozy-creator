//! Shared fast Vision-Language Model (VLM) client for Calcifer.
//!
//! Used by both per-asset auto-captioning (`POST /v1/projects/{id}/assets/{name}/caption`) and
//! the Universal Live Prompt Rewriter (`POST /v1/projects/{id}/rewrite`).
//!
//! Resolution order (`VlmBackend::resolve`):
//! 1. Refuse if any retired VLM env var (`COZY_VLM_BASE_URL`, `COZY_VLM_API_KEY`, `COZY_VLM_MODEL`,
//!    `COZY_LLAMA_URL`, `COZY_LLAMA_API_KEY`) is set (`config_retired`, cl-1378).
//! 2. Ready GPU machine via Calcifer `qwen4/ask` run (respecting the project's pinned machines
//!    first, then ranking by VLM checkpoint warmth in VRAM, on-disk cache, and remote-before-local
//!    load), pinned strictly to an already-ready machine so it never triggers a rental.
//! 3. Actionable `Kind::Unavailable` (`vlm_unavailable`) refusal when no backend is available.
use std::{
    collections::VecDeque,
    fmt,
    sync::{Arc, OnceLock},
    time::Duration,
};

use ::api::{
    calcifer::{Event, GpuWait, MachineKind, MachineState, On, Progress, Run, RunRequest, Status},
    error::{Error, Kind},
    ids::RunId,
    machine as v1,
    model_ref::ModelRef,
};
use base64::Engine as _;
use futures_util::{
    StreamExt as _,
    stream::{self, BoxStream},
};
use serde_json::{Map, Value};
use tokio::{
    sync::{broadcast, watch},
    time::Instant,
};

use crate::{api::Api, store::RunJournal};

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
/// Minimum GPU VRAM required to auto-select a cold machine for the default 4-bit Qwen4-35B
/// checkpoint unless the model is already cached/warm there.
const DEFAULT_VLM_MIN_VRAM_BYTES: u64 = 16 * 1024 * 1024 * 1024;
/// Default upper bound for active generation stall timeout on a Calcifer VLM run.
pub(crate) const DEFAULT_TIMEOUT: Duration = Duration::from_secs(90);
/// Maximum cumulative cold-start budget while a remote GPU run is queued, downloading weights
/// (such as the default Qwen4-35B checkpoint on a fresh pod), or starting its executor before
/// emitting its first output token.
pub(crate) const COLD_START_TIMEOUT: Duration = Duration::from_secs(600);
/// Fallback run-store poll interval while streaming a Calcifer VLM run so terminal status is
/// observed promptly even if a broadcast lifecycle event was missed or delayed.
const RUN_POLL_INTERVAL: Duration = Duration::from_secs(1);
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
    pub(crate) max_tokens: u32,
    pub(crate) temperature: f32,
    pub(crate) timeout: Duration,
    /// Optional cancellation signal; when `true`, the request aborts promptly.
    pub(crate) cancel: Option<watch::Receiver<bool>>,
}

impl fmt::Debug for ChatRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChatRequest")
            .field("system_len", &self.system.len())
            .field("user_len", &self.user.len())
            .field("images", &self.images.len())
            .field("max_tokens", &self.max_tokens)
            .field("temperature", &self.temperature)
            .field("timeout", &self.timeout)
            .field("has_cancel", &self.cancel.is_some())
            .finish()
    }
}

/// Resolved backend for fast VLM chat completions.
#[derive(Clone)]
pub(crate) enum VlmBackend {
    /// Ready GPU machine reachable through Calcifer's `qwen4/ask` run path.
    CalciferRun {
        api: Arc<Api>,
        project_id: String,
        machine: String,
        checkpoint: String,
    },
}

impl fmt::Debug for VlmBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CalciferRun {
                project_id,
                machine,
                checkpoint,
                ..
            } => f
                .debug_struct("VlmBackend::CalciferRun")
                .field("project_id", project_id)
                .field("machine", machine)
                .field("checkpoint", checkpoint)
                .finish(),
        }
    }
}

impl VlmBackend {
    /// Resolves a ready GPU machine from [`crate::placement::candidates`] (`qwen4/ask`), strictly
    /// never routing outside the machine list and never sending an encrypted project's work to a
    /// peer. Refuses loudly (`config_retired`) if any retired VLM env var is set (cl-1378).
    pub(crate) fn resolve(calcifer_ctx: Option<(&Arc<Api>, &str)>) -> Result<Self, Error> {
        ::api::config::check_retired_vlm_env()?;
        if let Some((api, project_id)) = calcifer_ctx
            && let Some(machine_backend) = Self::resolve_machine(api, project_id)
        {
            return Ok(machine_backend);
        }
        Err(Error::new(
            Kind::Unavailable,
            "vlm_unavailable",
            "No VLM backend is available. Connect a ready GPU machine.",
        )
        .remedy("Start or rent a ready GPU machine (`cozy machine rent`)."))
    }

    /// Selects an already-ready GPU machine reachable via Calcifer (`qwen4/ask`), strictly never
    /// triggering a rental. Candidate eligibility (including encrypted-project peer exclusion and
    /// pinned machines) comes exclusively from [`crate::placement::candidates`].
    fn resolve_machine(api: &Arc<Api>, project_id: &str) -> Option<Self> {
        let placed = crate::placement::candidates(
            api,
            &crate::placement::Work::for_project(Some(project_id)),
        )
        .ok()?;
        let eligible_names: Vec<String> = placed
            .machines
            .into_iter()
            .filter_map(|on| match on {
                On::Machine(name) => Some(name),
                _ => None,
            })
            .collect();
        let fallback_names: Vec<String> = crate::placement::candidates(
            api,
            &crate::placement::Work::fallback(Some(project_id)),
        )
        .map(|c| {
            c.machines
                .into_iter()
                .filter_map(|on| match on {
                    On::Machine(name) => Some(name),
                    _ => None,
                })
                .collect()
        })
        .unwrap_or_default();

        let store = api.calcifer.store();
        let local_ok = platform::Os::CURRENT.local_inference();
        let candidate_for = |name: &str| -> Option<VlmMachineCandidate> {
            let row = store.machine(name).ok()??;
            if row.state != MachineState::Ready
                || row.endpoint.is_none()
                || (row.kind == MachineKind::Local && !local_ok)
                || api.machines.closing(&row.name).is_some()
                || api.machines.gone(&row.name).is_some()
            {
                return None;
            }
            let frame = api.machines.live_frame(&row.name)?;
            Some(VlmMachineCandidate {
                name: row.name,
                kind: row.kind,
                frame,
            })
        };

        let mut candidates: Vec<VlmMachineCandidate> = Vec::new();
        for name in eligible_names.iter().chain(&fallback_names) {
            if !candidates.iter().any(|c| c.name.eq_ignore_ascii_case(name))
                && let Some(c) = candidate_for(name)
            {
                candidates.push(c);
            }
        }

        let checkpoint = default_qwen4_checkpoint().to_owned();
        let machine = select_vlm_machine(
            &candidates,
            &eligible_names,
            &checkpoint,
            VlmSelectionOptions::default(),
        )?
        .to_owned();

        Some(Self::CalciferRun {
            api: api.clone(),
            project_id: project_id.to_owned(),
            machine,
            checkpoint,
        })
    }
}

/// Snapshot of a ready GPU machine considered when routing Calcifer VLM runs (`qwen4/ask`).
#[derive(Clone, Debug)]
pub(crate) struct VlmMachineCandidate {
    pub(crate) name: String,
    pub(crate) kind: MachineKind,
    pub(crate) frame: v1::StatusFrame,
}

/// Additional routing constraints for VLM machine selection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct VlmSelectionOptions {}

/// Parsed target checkpoint used to match `StatusFrame::{warm, resident, models}`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct TargetCheckpoint {
    /// Lowercased repository (`org/name` or `local/<alias>`), empty for hash-only refs.
    model: String,
    /// Optional release label (e.g. `"0.2.0"`). `None` matches any release.
    release: Option<String>,
    /// Optional explicit checkpoint/manifest digest (`sha256:<hex>`).
    digest: Option<String>,
}

impl TargetCheckpoint {
    fn parse(raw: &str) -> Self {
        let trimmed = raw.trim();
        if trimmed.starts_with("sha256:") {
            return Self {
                model: String::new(),
                release: None,
                digest: Some(trimmed.to_ascii_lowercase()),
            };
        }
        match ModelRef::parse(trimmed) {
            Ok(ModelRef::Hub { model, release }) => Self {
                model: model.to_string(),
                release,
                digest: None,
            },
            Ok(ModelRef::Checkpoint { model, checkpoint }) => Self {
                model: model.to_string(),
                release: None,
                digest: Some(checkpoint.to_string()),
            },
            Ok(ModelRef::Local(alias)) => Self {
                model: format!("local/{alias}"),
                release: None,
                digest: None,
            },
            Ok(ModelRef::Provider(_)) | Err(_) => {
                let (model, pin) = match trimmed.split_once('@') {
                    Some((m, p)) => (m.trim(), Some(p.trim())),
                    None => (trimmed, None),
                };
                if let Some(pin) = pin.filter(|p| p.starts_with("sha256:")) {
                    Self {
                        model: model.to_ascii_lowercase(),
                        release: None,
                        digest: Some(pin.to_ascii_lowercase()),
                    }
                } else {
                    let release = pin
                        .filter(|p| !p.is_empty() && !p.eq_ignore_ascii_case("latest"))
                        .map(str::to_owned);
                    Self {
                        model: model.to_ascii_lowercase(),
                        release,
                        digest: None,
                    }
                }
            }
        }
    }

    fn is_default_qwen4(&self) -> bool {
        let default_checkpoint = default_qwen4_checkpoint();
        let (default_model, default_release) = match default_checkpoint.split_once('@') {
            Some((model, release)) => (model, Some(release)),
            None => (default_checkpoint, None),
        };
        self.digest.is_none()
            && self.model.eq_ignore_ascii_case(default_model)
            && self
                .release
                .as_deref()
                .is_none_or(|r| Some(r) == default_release)
    }

    fn matches_model_choice(&self, choice: &v1::ModelChoice) -> bool {
        if let Some(digest) = &self.digest {
            return choice.manifest.eq_ignore_ascii_case(digest)
                && (self.model.is_empty()
                    || choice.model.is_empty()
                    || choice.model.eq_ignore_ascii_case(&self.model));
        }
        if self.model.is_empty() || !choice.model.eq_ignore_ascii_case(&self.model) {
            return false;
        }
        match &self.release {
            Some(release) => choice.release.is_empty() || choice.release == *release,
            None => true,
        }
    }

    fn matches_warm_item(&self, item: &v1::WarmItem) -> bool {
        if !item.models.is_empty() {
            return item
                .models
                .iter()
                .any(|choice| self.matches_model_choice(choice));
        }
        if !self.is_default_qwen4() {
            return false;
        }
        let is_qwen4_pkg = matches!(
            &item.source,
            Some(v1::WarmSource::Release(release))
                if release.package.eq_ignore_ascii_case("qwen4")
                    || release
                        .package
                        .rsplit_once('/')
                        .is_some_and(|(_, name)| name.eq_ignore_ascii_case("qwen4"))
        );
        is_qwen4_pkg
            && (item.entrypoint.eq_ignore_ascii_case("ask")
                || item.entrypoint.eq_ignore_ascii_case("caption")
                || item.entrypoint.eq_ignore_ascii_case("write"))
    }

    fn matches_model_checkpoint(&self, model: &v1::Model, ckpt: &v1::Checkpoint) -> bool {
        if let Some(digest) = &self.digest {
            return (ckpt.manifest.eq_ignore_ascii_case(digest)
                || ckpt.tree.eq_ignore_ascii_case(digest))
                && (self.model.is_empty() || model.model.eq_ignore_ascii_case(&self.model));
        }
        if self.model.is_empty() || !model.model.eq_ignore_ascii_case(&self.model) {
            return false;
        }
        if ckpt.role.eq_ignore_ascii_case("lora") {
            return false;
        }
        match &self.release {
            Some(release) => ckpt.release == *release,
            None => true,
        }
    }

    fn is_warm_in_vram(&self, frame: &v1::StatusFrame) -> bool {
        if frame
            .warm
            .iter()
            .any(|item| item.holds.eq_ignore_ascii_case("gpu") && self.matches_warm_item(item))
        {
            return true;
        }
        frame.node.resident.iter().any(|resident| {
            resident.level.eq_ignore_ascii_case("gpu")
                && resident.checkpoints.iter().any(|digest| {
                    self.digest
                        .as_deref()
                        .is_some_and(|target| digest.eq_ignore_ascii_case(target))
                        || frame.models.iter().any(|model| {
                            model.checkpoints.iter().any(|ckpt| {
                                self.matches_model_checkpoint(model, ckpt)
                                    && (ckpt.manifest.eq_ignore_ascii_case(digest)
                                        || ckpt.tree.eq_ignore_ascii_case(digest))
                            })
                        })
                })
        })
    }

    fn is_cached_on_disk(&self, frame: &v1::StatusFrame) -> bool {
        let complete_in_models = frame.models.iter().any(|model| {
            model.checkpoints.iter().any(|ckpt| {
                self.matches_model_checkpoint(model, ckpt) && checkpoint_is_complete(ckpt)
            })
        });
        if complete_in_models {
            return true;
        }
        frame.warm.iter().any(|item| {
            (item.holds.eq_ignore_ascii_case("gpu")
                || item.holds.eq_ignore_ascii_case("host")
                || item.holds.eq_ignore_ascii_case("imported")
                || item.holds.eq_ignore_ascii_case("downloaded"))
                && self.matches_warm_item(item)
        })
    }
}

fn checkpoint_is_complete(ckpt: &v1::Checkpoint) -> bool {
    match ckpt.complete {
        Some(complete) => complete,
        None => ckpt.bytes > 0 && ckpt.held_bytes >= ckpt.bytes,
    }
}

/// Summarizes GPU occupancy normalized by `frame.serving_gpus`:
/// `(saturated_tier, load_per_gpu_milli, active_runs)` where `saturated_tier` is `0` when the
/// machine has at least one free in-service GPU (`busy_gpus < serving_gpus`), else `1`.
fn gpu_load(frame: &v1::StatusFrame) -> (u8, u64, usize) {
    let serving = frame.serving_gpus as usize;
    let active_runs = frame
        .queue
        .as_ref()
        .map_or(0, Vec::len)
        .max(frame.runs.len());
    let busy_gpus: usize = match &frame.queue {
        Some(queue) => queue
            .iter()
            .map(|root| {
                if root.width > 0 {
                    root.width as usize
                } else if let Some(&width) = root.widths.first() {
                    width as usize
                } else {
                    0
                }
            })
            .sum(),
        None => frame.runs.len(),
    };
    let saturated_tier = u8::from(serving == 0 || busy_gpus >= serving);
    let load_per_gpu_milli = (busy_gpus as u64).saturating_mul(1000) / (serving.max(1) as u64);
    (saturated_tier, load_per_gpu_milli, active_runs)
}

/// Pure, deterministic machine selector for Calcifer VLM routing (`qwen4/ask`).
///
/// Only selects among already-ready GPU candidates (never triggers a rental):
/// 1. Safety filters: excludes broken, non-ready, `serving_gpus == 0`, out-of-service, and
///    VRAM-capped test pods (`memory_limit_bytes > 0`); skips `MachineKind::Peer` for encrypted
///    projects; and enforces a 16 GiB VRAM floor on cold GPUs for the default Qwen4-35B
///    checkpoint unless already warm/cached there.
/// 2. Scope filter: when `pinned` (from the project's configured machines) is non-empty,
///    restricts candidates to matching pinned machines first. If none of the pinned machines
///    are currently ready, falls back to ready non-`Added` GPU machines (`Rental` / `Local`),
///    matching `project::machines_of` / `machines::fallback` (cl-1066).
/// 3. Within eligible ready GPU candidates, ranks by:
///    - Tier 0: target VLM checkpoint already warm in VRAM (`frame.warm` / `frame.resident`)
///    - Tier 1: target VLM checkpoint already downloaded/complete on disk (`frame.models`)
///    - Tier 2: all other ready GPUs
///    Within each tier: remote ready GPU (`Rental` / `Added`) before `Local`, preferring
///    machines with free GPUs (`free_gpus > 0`) and lowest GPU-normalized load, with
///    deterministic tie-break by machine name.
pub(crate) fn select_vlm_machine<'a>(
    candidates: &'a [VlmMachineCandidate],
    pinned: &[String],
    checkpoint: &str,
    _options: VlmSelectionOptions,
) -> Option<&'a str> {
    let target = TargetCheckpoint::parse(checkpoint);
    let enforce_vram_floor = target.is_default_qwen4();

    let ready_gpus: Vec<&VlmMachineCandidate> = candidates
        .iter()
        .filter(|c| {
            if c.frame.broken.is_some()
                || !matches!(c.frame.node.phase, v1::NodePhase::Unknown | v1::NodePhase::Ready)
                || c.frame.serving_gpus == 0
                || !c.frame.gpus.iter().any(|gpu| gpu.out_of_service.is_empty())
                || c.frame.gpus.iter().any(|gpu| gpu.memory_limit_bytes > 0)
            {
                return false;
            }
            if enforce_vram_floor
                && !target.is_warm_in_vram(&c.frame)
                && !target.is_cached_on_disk(&c.frame)
            {
                let total_vram: u64 = c
                    .frame
                    .gpus
                    .iter()
                    .filter(|gpu| gpu.out_of_service.is_empty())
                    .map(|gpu| gpu.memory_bytes)
                    .fold(0u64, u64::saturating_add);
                if total_vram > 0 && total_vram < DEFAULT_VLM_MIN_VRAM_BYTES {
                    return false;
                }
            }
            true
        })
        .collect();
    if ready_gpus.is_empty() {
        return None;
    }

    let eligible: Vec<&VlmMachineCandidate> = if pinned.is_empty() {
        ready_gpus
    } else {
        let matched: Vec<&VlmMachineCandidate> = ready_gpus
            .iter()
            .copied()
            .filter(|c| pinned.iter().any(|name| name.eq_ignore_ascii_case(&c.name)))
            .collect();
        if !matched.is_empty() {
            matched
        } else {
            ready_gpus
                .into_iter()
                .filter(|c| c.kind != MachineKind::Peer)
                .collect()
        }
    };

    eligible
        .into_iter()
        .min_by_key(|&c| {
            let cache_tier: u8 = if target.is_warm_in_vram(&c.frame) {
                0
            } else if target.is_cached_on_disk(&c.frame) {
                1
            } else {
                2
            };
            let locality_tier: u8 = match c.kind {
                MachineKind::Rental | MachineKind::Peer => 0,
                MachineKind::Local | MachineKind::Unknown => 1,
            };
            let (saturated_tier, load_per_gpu_milli, active_runs) = gpu_load(&c.frame);
            (
                cache_tier,
                locality_tier,
                saturated_tier,
                load_per_gpu_milli,
                active_runs,
                c.name.as_str(),
            )
        })
        .map(|c| c.name.as_str())
}

/// Strips `<think>...</think>` reasoning blocks cleanly across arbitrary streaming chunk boundaries.
#[derive(Debug, Default)]
pub(crate) struct ThinkStripper {
    in_think: bool,
    pending: String,
    trim_after_think: bool,
    emitted_any: bool,
}

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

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
                if let Some(idx) = find_ascii_ci(&self.pending, THINK_CLOSE) {
                    self.pending.drain(..idx + THINK_CLOSE.len());
                    self.in_think = false;
                    if !self.emitted_any {
                        self.trim_after_think = true;
                    }
                    continue;
                }
                let keep = trailing_prefix_len(&self.pending, THINK_CLOSE);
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

            if let Some(idx) = find_ascii_ci(&self.pending, THINK_OPEN) {
                let visible = &self.pending[..idx];
                if !visible.is_empty() {
                    out.push_str(visible);
                    self.emitted_any = true;
                    self.trim_after_think = false;
                }
                self.pending.drain(..idx + THINK_OPEN.len());
                self.in_think = true;
                continue;
            }

            let keep = trailing_prefix_len(&self.pending, THINK_OPEN);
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

/// Strips all `<think>...</think>` blocks from a complete non-streamed response.
pub(crate) fn strip_think_blocks(text: &str) -> String {
    let mut stripper = ThinkStripper::default();
    let mut out = stripper.push(text);
    out.push_str(&stripper.finish());
    out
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
            machine,
            checkpoint,
        } => stream_calcifer_run(api, project_id, machine, checkpoint, req).await,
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

/// Tracks the furthest real forward progress observed on a remote Calcifer VLM run so pure
/// local ETA countdown ticks (`Event::Progress` with unchanged stage/bytes/steps/timestamp)
/// cannot mask a genuinely stalled download or generation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct ProgressWatermark {
    stage: String,
    bytes_done: u64,
    completed: u64,
    at_ms: i64,
}

impl ProgressWatermark {
    fn advance(&mut self, progress: &Progress) -> bool {
        if self.stage != progress.stage {
            self.stage.clone_from(&progress.stage);
            self.bytes_done = progress.bytes_done;
            self.completed = progress.completed;
            self.at_ms = self.at_ms.max(progress.at_ms);
            return true;
        }
        let moved = progress.bytes_done > self.bytes_done
            || progress.completed > self.completed
            || (progress.at_ms > 0 && progress.at_ms > self.at_ms);
        if moved {
            self.bytes_done = self.bytes_done.max(progress.bytes_done);
            self.completed = self.completed.max(progress.completed);
            self.at_ms = self.at_ms.max(progress.at_ms);
        }
        moved
    }
}

fn is_healthy_wait_reason(reason: &str) -> bool {
    let lower = reason.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return true;
    }
    !(lower.contains("hasn't answered")
        || lower.contains("has been failing")
        || lower.contains("is ending")
        || lower.contains("shut itself down")
        || lower.contains("can't start"))
}

/// Two-phase timeout tracker for remote Calcifer `qwen4/ask` runs:
/// - **Cold-start phase** (before the first output token): starts with an idle stall window of
///   `stall_timeout` (default 90s) and resets that window whenever real forward progress arrives
///   (lifecycle transitions, advancing download/load progress, healthy queue/GPU wait updates, or
///   startup logs), bounded by a hard `cold_start_timeout` ceiling (default 600s).
/// - **Active generation phase** (after the first output token): resets the `stall_timeout`
///   window on every non-empty token delta or advancing progress event, bounded by a hard
///   `generation_ceiling` from the first token so a stalled generator still fails after 90s.
#[derive(Clone, Debug)]
struct CalciferRunTimeout {
    stall_timeout: Duration,
    generation_ceiling: Duration,
    cold_start_deadline: Instant,
    generation_deadline: Option<Instant>,
    stall_deadline: Instant,
    saw_output: bool,
    watermark: ProgressWatermark,
    last_lifecycle: Option<(Status, Option<String>)>,
    last_waiting: Option<(String, Option<GpuWait>)>,
}

impl CalciferRunTimeout {
    fn new(now: Instant, stall_timeout: Duration, cold_start_timeout: Duration) -> Self {
        let cold_cap = cold_start_timeout.max(stall_timeout);
        Self {
            stall_timeout,
            generation_ceiling: cold_cap,
            cold_start_deadline: now + cold_cap,
            generation_deadline: None,
            stall_deadline: now + stall_timeout,
            saw_output: false,
            watermark: ProgressWatermark::default(),
            last_lifecycle: None,
            last_waiting: None,
        }
    }

    fn seed_from_run(&mut self, run: &Run) {
        self.last_lifecycle = Some((run.status, run.machine_state.clone()));
        if let Some(progress) = run.progress.as_ref() {
            let _ = self.watermark.advance(progress);
        }
        if let Some(waiting) = run.waiting.as_ref() {
            self.last_waiting = Some((waiting.clone(), None));
        }
    }

    fn deadline(&self) -> Instant {
        match self.generation_deadline {
            Some(gen_cap) => self.stall_deadline.min(gen_cap),
            None => self.stall_deadline.min(self.cold_start_deadline),
        }
    }

    fn in_cold_start(&self) -> bool {
        !self.saw_output
    }

    fn on_output_delta(&mut self, now: Instant) {
        if !self.saw_output {
            self.saw_output = true;
            self.generation_deadline = Some(now + self.generation_ceiling);
        }
        self.stall_deadline = now + self.stall_timeout;
    }

    fn on_run_snapshot(&mut self, run: &Run, now: Instant) {
        let state_key = (run.status, run.machine_state.clone());
        let state_changed = self.last_lifecycle.as_ref() != Some(&state_key);
        if state_changed {
            self.last_lifecycle = Some(state_key);
        }
        let progress_moved = run
            .progress
            .as_ref()
            .is_some_and(|progress| self.watermark.advance(progress));
        if progress_moved || (state_changed && !self.saw_output) {
            self.stall_deadline = now + self.stall_timeout;
        }
    }

    fn on_event(&mut self, event: &Event, now: Instant) {
        match event {
            Event::OutputTextDelta { delta, .. } => {
                if !delta.is_empty() {
                    self.on_output_delta(now);
                }
            }
            Event::Progress { progress } => {
                if self.watermark.advance(progress) {
                    self.stall_deadline = now + self.stall_timeout;
                }
            }
            Event::Created { run, .. }
            | Event::Queued { run, .. }
            | Event::InProgress { run, .. } => {
                self.on_run_snapshot(run, now);
            }
            Event::Waiting { reason, gpus } => {
                if !self.saw_output {
                    let wait_key = (reason.clone(), *gpus);
                    let changed = self.last_waiting.as_ref() != Some(&wait_key);
                    self.last_waiting = Some(wait_key);
                    if changed && is_healthy_wait_reason(reason) {
                        self.stall_deadline = now + self.stall_timeout;
                    }
                }
            }
            Event::Log { text, .. } => {
                if !self.saw_output && !text.trim().is_empty() {
                    self.stall_deadline = now + self.stall_timeout;
                }
            }
            _ => {}
        }
    }

    fn timeout_error(&self) -> Error {
        let message = if self.in_cold_start() {
            "Timed out waiting for VLM model download or startup on GPU machine."
        } else {
            "Timed out waiting for VLM tokens from GPU machine."
        };
        Error::new(Kind::Unavailable, "vlm_timeout", message)
    }
}

struct CalciferRunStreamState {
    guard: CalciferRunGuard,
    tail: broadcast::Receiver<(RunId, Event)>,
    stop: watch::Receiver<bool>,
    cancel: Option<watch::Receiver<bool>>,
    timeout: CalciferRunTimeout,
    next_poll: Instant,
    stripper: ThinkStripper,
    emitted_raw: String,
    pending: VecDeque<Result<String, Error>>,
    done: bool,
}

fn extract_qwen_result_text(result: Option<&Value>) -> Option<String> {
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

fn vlm_preparing_error(machine: &str, run: &Run) -> Error {
    let message = if run.machine.as_deref().is_none_or(|m| m.trim().is_empty()) {
        format!(
            "Calcifer is still running a preparation update ({}) before VLM can run. Retry once it finishes.",
            run.target
        )
    } else {
        format!(
            "Machine {machine} is still installing or preparing ({}) before VLM can run. Retry once it finishes.",
            run.target
        )
    };
    Error::new(Kind::Unavailable, "vlm_preparing", message)
        .remedy("Wait for preparation to complete and retry.")
}

fn prep_timeout_error(run: Option<&Run>, machine: &str) -> Error {
    let message = match run {
        Some(run) => match run.machine.as_deref().filter(|m| !m.trim().is_empty()) {
            Some(m) => format!(
                "Timed out waiting for machine {m} preparation ({}) to finish.",
                run.target
            ),
            None => format!(
                "Timed out waiting for Calcifer preparation ({}) to finish.",
                run.target
            ),
        },
        None => {
            format!("Timed out waiting for preparation on {machine} to finish before starting VLM.")
        }
    };
    Error::new(Kind::Unavailable, "vlm_timeout", message)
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
    prep_deadline: Instant,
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
            () = tokio::time::sleep_until(prep_deadline) => {
                return Err(prep_timeout_error(Some(run), ""));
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

fn reconcile_run_snapshot(st: &mut CalciferRunStreamState, include_live_text: bool) {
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
    let now = Instant::now();
    st.timeout.on_run_snapshot(&run, now);
    let terminal = is_terminal_status(run.status);
    if (include_live_text || terminal)
        && let Some(first_text) = run.text.first()
        && let Some(rest) = first_text.text.strip_prefix(st.emitted_raw.as_str())
        && !rest.is_empty()
    {
        st.timeout.on_output_delta(now);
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

async fn stream_calcifer_run(
    api: &Arc<Api>,
    project_id: &str,
    machine: &str,
    checkpoint: &str,
    req: ChatRequest,
) -> Result<BoxStream<'static, Result<String, Error>>, Error> {
    let req_timeout = req.timeout;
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
            let proj_stage = project_id.to_owned();
            let digest = tokio::task::spawn_blocking(move || {
                crate::runs::files::hold_in(&api_stage, &proj_stage, &bytes)
            })
            .await
            .map_err(|e| Error::new(Kind::Internal, "vlm_stage_task", e.to_string()))??;
            image_digests.push(digest.to_string());
        }
    }

    let mut input = Map::new();
    input.insert("prompt".into(), Value::String(req.user));
    if !req.system.trim().is_empty() {
        input.insert("system".into(), Value::String(req.system));
    }
    if !image_digests.is_empty() {
        input.insert(
            "images".into(),
            Value::Array(image_digests.into_iter().map(Value::String).collect()),
        );
    }
    input.insert("thinking".into(), Value::Bool(false));
    input.insert("max_tokens".into(), Value::from(req.max_tokens));
    input.insert(
        "temperature".into(),
        Value::from(f64::from(req.temperature)),
    );

    let ask = RunRequest {
        target: "qwen4/ask".to_owned(),
        on: vec![On::Machine(machine.to_owned())],
        hub: crate::runs::hub(api, ""),
        input: Some(input),
        terms: vec![format!("model.model={checkpoint}")],
        project: Some(project_id.to_owned()),
        ..Default::default()
    };

    let mut stop = api.stop_signal();
    let mut cancel = req.cancel;
    let mut prepare_state = PrepareRetryState::new(MAX_PREPARE_ATTEMPTS);
    let prep_deadline = Instant::now() + COLD_START_TIMEOUT.max(req_timeout);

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
        if Instant::now() >= prep_deadline {
            return Err(prep_timeout_error(None, machine));
        }

        let mut tail = api.calcifer.subscribe();
        let mut nonce = [0u8; 12];
        getrandom::fill(&mut nonce).expect("OS provides randomness");
        let key = format!("vlm-{}", hex::encode(nonce));
        let submitted = crate::runs::request(api, &key, ask.clone()).await?;
        match prepare_state.on_submitted(submitted.preparing) {
            PrepareStep::Ready => break (submitted, tail),
            PrepareStep::Exhausted => {
                // Never cancel shared singleton preparation runs (`Prepared::Install` /
                // `Prepared::Cozy`); let them finish in the background.
                return Err(vlm_preparing_error(machine, &submitted.run));
            }
            PrepareStep::WaitAndRetry => {
                // Preparation runs are shared machine/daemon maintenance runs, NOT owned by this
                // single VLM request. Intentionally do NOT attach `CalciferRunGuard`, so caller
                // cancellation or timeout simply stops waiting without canceling the shared update.
                tracing::info!(
                    run = %submitted.run.id,
                    machine,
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
                    prep_deadline,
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

    // Give the actual `qwen4/ask` run its own fresh cold-start/stall timeout budget independent of
    // any time spent waiting for machine or daemon preparation above.
    let mut timeout = CalciferRunTimeout::new(Instant::now(), req_timeout, COLD_START_TIMEOUT);
    timeout.seed_from_run(&submitted.run);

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

    let state = CalciferRunStreamState {
        guard: CalciferRunGuard {
            api: api.clone(),
            id: submitted.run.id,
            ended,
        },
        tail,
        stop,
        cancel,
        timeout,
        next_poll: Instant::now() + RUN_POLL_INTERVAL,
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
            let deadline = st.timeout.deadline();
            let poll_at = st.next_poll.min(deadline);
            let received = tokio::select! {
                ev = st.tail.recv() => Some(ev),
                () = tokio::time::sleep_until(poll_at), if poll_at < deadline => None,
                () = tokio::time::sleep_until(deadline) => {
                    st.done = true;
                    return Some((Err(st.timeout.timeout_error()), st));
                }
                () = wait_canceled(Some(&mut st.stop)) => {
                    st.done = true;
                    return Some((Err(Error::new(Kind::Unavailable, "calcifer_stopping", "Calcifer is stopping.")), st));
                }
                () = wait_canceled(st.cancel.as_mut()) => {
                    st.done = true;
                    return Some((Err(Error::new(Kind::Conflict, "canceled", "VLM request was canceled.")), st));
                }
            };

            let Some(received) = received else {
                st.next_poll = Instant::now() + RUN_POLL_INTERVAL;
                reconcile_run_snapshot(&mut st, false);
                continue;
            };

            match received {
                Ok((id, event)) if id == st.guard.id => {
                    let now = Instant::now();
                    st.next_poll = now + RUN_POLL_INTERVAL;
                    st.timeout.on_event(&event, now);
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
                    st.next_poll = Instant::now() + RUN_POLL_INTERVAL;
                    reconcile_run_snapshot(&mut st, true);
                }
                Err(broadcast::error::RecvError::Closed) => {
                    reconcile_run_snapshot(&mut st, true);
                    st.done = true;
                }
            }
        }
    });

    Ok(s.boxed())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const TEST_VLM_MODEL: &str = "openuncensored/qwen4-35b-a3b-uncensored";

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
        assert!(TargetCheckpoint::parse(default_qwen4_checkpoint()).is_default_qwen4());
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
    }

    #[test]
    fn resolve_without_machine_returns_vlm_unavailable_without_env_hints() {
        let err = VlmBackend::resolve(None).unwrap_err();
        assert_eq!(err.kind, Kind::Unavailable);
        assert_eq!(err.code, "vlm_unavailable");
        assert!(!err.message.contains("COZY_VLM_BASE_URL"));
        assert!(!err.message.contains("COZY_LLAMA_URL"));
        assert!(
            err.remedy
                .as_deref()
                .is_none_or(|r| !r.contains("COZY_VLM_BASE_URL") && !r.contains("COZY_LLAMA_URL"))
        );
    }

    const GIB: u64 = 1024 * 1024 * 1024;

    fn ready_gpu_candidate(name: &str, kind: MachineKind) -> VlmMachineCandidate {
        ready_multi_gpu_candidate(name, kind, 1, 80 * GIB)
    }

    fn ready_multi_gpu_candidate(
        name: &str,
        kind: MachineKind,
        gpu_count: u32,
        vram_per_gpu_bytes: u64,
    ) -> VlmMachineCandidate {
        let gpus = (0..gpu_count)
            .map(|index| v1::Gpu {
                index,
                name: "NVIDIA H100".into(),
                memory_bytes: vram_per_gpu_bytes,
                ..Default::default()
            })
            .collect();
        VlmMachineCandidate {
            name: name.to_owned(),
            kind,
            frame: v1::StatusFrame {
                node: v1::NodeStatus { phase: v1::NodePhase::Ready, ..Default::default() },
                gpus,
                serving_gpus: gpu_count,
                ..Default::default()
            },
        }
    }

    fn warm_vlm_item(model: &str, release: &str, holds: &str) -> v1::WarmItem {
        v1::WarmItem {
            source: Some(v1::WarmSource::Release(v1::Release {
                package: "cozy/qwen4".into(),
                ..Default::default()
            })),
            entrypoint: "ask".into(),
            models: vec![v1::ModelChoice {
                parameter: "model".into(),
                model: model.to_owned(),
                release: release.to_owned(),
                ..Default::default()
            }],
            level: v1::WarmLevel::Gpu,
            holds: holds.to_owned(),
            ..Default::default()
        }
    }

    fn cached_vlm_model(
        model: &str,
        release: &str,
        manifest: &str,
        complete: Option<bool>,
    ) -> v1::Model {
        v1::Model {
            model: model.to_owned(),
            checkpoints: vec![v1::Checkpoint {
                release: release.to_owned(),
                manifest: manifest.to_owned(),
                role: "model".into(),
                complete,
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    #[test]
    fn select_vlm_machine_respects_project_pinned_machine_over_alphabetical_order() {
        let opts = VlmSelectionOptions::default();
        let mut gremmy = ready_gpu_candidate("gremmy", MachineKind::Rental);
        gremmy
            .frame
            .warm
            .push(warm_vlm_item(TEST_VLM_MODEL, "0.2.0", "gpu"));
        let zodd = ready_gpu_candidate("zodd", MachineKind::Rental);
        let candidates = vec![gremmy, zodd];

        // Project explicitly pinned to `zodd` must pick `zodd`, never `gremmy`.
        assert_eq!(
            select_vlm_machine(
                &candidates,
                &["zodd".to_owned()],
                default_qwen4_checkpoint(),
                opts,
            ),
            Some("zodd")
        );

        // Multiple pinned machines restrict scope to pinned candidates and still rank within them.
        let mut kuro = ready_gpu_candidate("kuro", MachineKind::Rental);
        kuro.frame.models.push(cached_vlm_model(
            TEST_VLM_MODEL,
            "0.2.0",
            "sha256:kuro",
            Some(true),
        ));
        let mut three = candidates.clone();
        three.push(kuro);
        assert_eq!(
            select_vlm_machine(
                &three,
                &["zodd".to_owned(), "kuro".to_owned()],
                default_qwen4_checkpoint(),
                opts,
            ),
            Some("kuro")
        );

        // When none of the pinned machines are currently ready, fall back to a ready rental
        // (and never to an unnamed Peer machine).
        let stranger = ready_gpu_candidate("alpha-peer", MachineKind::Peer);
        let rental = ready_gpu_candidate("gremmy", MachineKind::Rental);
        assert_eq!(
            select_vlm_machine(
                &[stranger.clone(), rental],
                &["offline-pod".to_owned()],
                default_qwen4_checkpoint(),
                opts,
            ),
            Some("gremmy")
        );
        assert_eq!(
            select_vlm_machine(
                &[stranger],
                &["offline-pod".to_owned()],
                default_qwen4_checkpoint(),
                opts,
            ),
            None
        );
    }

    #[test]
    fn select_vlm_machine_prefers_warm_then_cached_on_disk_for_target_checkpoint() {
        let opts = VlmSelectionOptions::default();

        // Warm in VRAM (`frame.warm`) beats cold alphabetically earlier `gremmy`.
        let gremmy_cold = ready_gpu_candidate("gremmy", MachineKind::Rental);
        let mut zodd_warm = ready_gpu_candidate("zodd", MachineKind::Rental);
        zodd_warm
            .frame
            .warm
            .push(warm_vlm_item(TEST_VLM_MODEL, "0.2.0", "gpu"));
        assert_eq!(
            select_vlm_machine(
                &[gremmy_cold.clone(), zodd_warm],
                &[],
                default_qwen4_checkpoint(),
                opts,
            ),
            Some("zodd")
        );

        // Warm via idle executor residency (`frame.resident` + `frame.models`) also wins.
        let mut zodd_resident = ready_gpu_candidate("zodd", MachineKind::Rental);
        zodd_resident.frame.models.push(cached_vlm_model(
            TEST_VLM_MODEL,
            "0.2.0",
            "sha256:qwen4v02",
            Some(true),
        ));
        zodd_resident.frame.node.resident.push(v1::Resident {
            checkpoints: vec!["sha256:qwen4v02".into()],
            gpus: vec![0],
            level: "gpu".into(),
        });
        assert_eq!(
            select_vlm_machine(
                &[gremmy_cold.clone(), zodd_resident.clone()],
                &[],
                default_qwen4_checkpoint(),
                opts,
            ),
            Some("zodd")
        );

        // Warm in VRAM beats merely cached on disk.
        let mut gremmy_cached = ready_gpu_candidate("gremmy", MachineKind::Rental);
        gremmy_cached.frame.models.push(cached_vlm_model(
            TEST_VLM_MODEL,
            "0.2.0",
            "sha256:qwen4v02",
            Some(true),
        ));
        assert_eq!(
            select_vlm_machine(
                &[gremmy_cached, zodd_resident],
                &[],
                default_qwen4_checkpoint(),
                opts,
            ),
            Some("zodd")
        );

        // Complete on disk (`frame.models`) beats partial download and wrong release.
        let mut gremmy_partial = ready_gpu_candidate("gremmy", MachineKind::Rental);
        gremmy_partial.frame.models.push(cached_vlm_model(
            TEST_VLM_MODEL,
            "0.2.0",
            "sha256:partial",
            Some(false),
        ));
        gremmy_partial.frame.models.push(cached_vlm_model(
            TEST_VLM_MODEL,
            "0.1.0",
            "sha256:old",
            Some(true),
        ));
        let mut zodd_cached = ready_gpu_candidate("zodd", MachineKind::Rental);
        zodd_cached.frame.models.push(cached_vlm_model(
            TEST_VLM_MODEL,
            "0.2.0",
            "sha256:qwen4v02",
            Some(true),
        ));
        assert_eq!(
            select_vlm_machine(
                &[gremmy_partial, zodd_cached.clone()],
                &[],
                default_qwen4_checkpoint(),
                opts,
            ),
            Some("zodd")
        );

        // Unpinned checkpoint ref without `@release` still matches cached checkpoint of the repo.
        assert_eq!(
            select_vlm_machine(&[gremmy_cold, zodd_cached], &[], TEST_VLM_MODEL, opts),
            Some("zodd")
        );
    }

    #[test]
    fn select_vlm_machine_normalizes_load_by_serving_gpus_and_prefers_remote_before_local() {
        let opts = VlmSelectionOptions::default();

        // 2x H100 `zodd` with 1 active 1-GPU job still has 1 free GPU and beats saturated 1x H100 `gremmy`.
        let mut gremmy_saturated =
            ready_multi_gpu_candidate("gremmy", MachineKind::Rental, 1, 80 * GIB);
        gremmy_saturated.frame.queue = Some(vec![v1::Queued {
            running: true,
            width: 1,
            widths: vec![1],
            ..Default::default()
        }]);
        let mut zodd_two_gpu = ready_multi_gpu_candidate("zodd", MachineKind::Rental, 2, 80 * GIB);
        zodd_two_gpu.frame.queue = Some(vec![v1::Queued {
            running: true,
            width: 1,
            widths: vec![1],
            ..Default::default()
        }]);
        assert_eq!(
            select_vlm_machine(
                &[gremmy_saturated.clone(), zodd_two_gpu.clone()],
                &[],
                default_qwen4_checkpoint(),
                opts,
            ),
            Some("zodd")
        );

        // Completely idle 1x GPU remote beats half-busy 2x GPU remote.
        let gremmy_idle = ready_gpu_candidate("gremmy", MachineKind::Rental);
        assert_eq!(
            select_vlm_machine(
                &[zodd_two_gpu, gremmy_idle.clone()],
                &[],
                default_qwen4_checkpoint(),
                opts,
            ),
            Some("gremmy")
        );

        // Saturated remote still beats idle local GPU.
        let local_idle = ready_multi_gpu_candidate("local", MachineKind::Local, 1, 24 * GIB);
        assert_eq!(
            select_vlm_machine(
                &[local_idle.clone(), gremmy_saturated],
                &[],
                default_qwen4_checkpoint(),
                opts,
            ),
            Some("gremmy")
        );

        // When `frame.queue` is absent, `frame.runs.len()` still prefers the least busy remote.
        let mut gremmy_busy_runs = ready_gpu_candidate("gremmy", MachineKind::Rental);
        gremmy_busy_runs.frame.runs.push(v1::RunState::default());
        let zodd_idle = ready_gpu_candidate("zodd", MachineKind::Rental);
        assert_eq!(
            select_vlm_machine(
                &[gremmy_busy_runs, zodd_idle.clone()],
                &[],
                default_qwen4_checkpoint(),
                opts,
            ),
            Some("zodd")
        );

        // Equal idle remotes tie-break deterministically by machine name.
        assert_eq!(
            select_vlm_machine(
                &[zodd_idle, gremmy_idle],
                &[],
                default_qwen4_checkpoint(),
                opts,
            ),
            Some("gremmy")
        );

        // Local GPU with sufficient VRAM is used when no remote GPU is ready.
        assert_eq!(
            select_vlm_machine(&[local_idle], &[], default_qwen4_checkpoint(), opts),
            Some("local")
        );
    }

    #[test]
    fn select_vlm_machine_enforces_safety_filters_and_never_triggers_rental() {
        let opts = VlmSelectionOptions::default();

        // Empty candidate list never triggers a rental.
        assert_eq!(
            select_vlm_machine(&[], &[], default_qwen4_checkpoint(), opts),
            None
        );

        let cpu_only = VlmMachineCandidate {
            name: "cpu-box".into(),
            kind: MachineKind::Rental,
            frame: v1::StatusFrame {
                node: v1::NodeStatus { phase: v1::NodePhase::Ready, ..Default::default() },
                ..Default::default()
            },
        };
        let mut zero_serving = ready_gpu_candidate("zero-serving", MachineKind::Rental);
        zero_serving.frame.serving_gpus = 0;
        let mut booting = ready_gpu_candidate("booting-pod", MachineKind::Rental);
        booting.frame.node.phase = v1::NodePhase::Booting;
        let mut broken = ready_gpu_candidate("broken-pod", MachineKind::Rental);
        broken.frame.broken = Some(v1::Broken {
            code: "stuck_in_driver".into(),
            message: "GPU hung".into(),
        });
        let mut out_of_service = ready_gpu_candidate("oos-pod", MachineKind::Rental);
        out_of_service.frame.gpus[0].out_of_service = "held by another process".into();
        let mut capped_test_pod = ready_gpu_candidate("capped-pod", MachineKind::Rental);
        capped_test_pod.frame.gpus[0].memory_limit_bytes = 24 * GIB;

        assert_eq!(
            select_vlm_machine(
                &[
                    cpu_only,
                    zero_serving,
                    booting,
                    broken,
                    out_of_service,
                    capped_test_pod,
                ],
                &[],
                default_qwen4_checkpoint(),
                opts,
            ),
            None
        );

        // Plaintext unpinned project may use a ready `Peer` machine when passed in by `placement::candidates`.
        let peer = ready_gpu_candidate("alpha-peer", MachineKind::Peer);
        assert_eq!(
            select_vlm_machine(&[peer], &[], default_qwen4_checkpoint(), opts),
            Some("alpha-peer")
        );
    }

    #[test]
    fn select_vlm_machine_enforces_vram_floor_for_default_qwen4_unless_cached_or_overridden() {
        let opts = VlmSelectionOptions::default();

        // Cold 8 GiB local laptop GPU must be skipped for default 4-bit Qwen4-35B.
        let local_8gb = ready_multi_gpu_candidate("local", MachineKind::Local, 1, 8 * GIB);
        assert_eq!(
            select_vlm_machine(&[local_8gb.clone()], &[], default_qwen4_checkpoint(), opts),
            None
        );

        // 16 GiB+ cold GPU passes the VRAM floor.
        let local_16gb = ready_multi_gpu_candidate("local", MachineKind::Local, 1, 16 * GIB);
        assert_eq!(
            select_vlm_machine(&[local_16gb], &[], default_qwen4_checkpoint(), opts),
            Some("local")
        );

        // 8 GiB GPU is allowed when the checkpoint is already downloaded/complete on disk.
        let mut local_8gb_cached = local_8gb.clone();
        local_8gb_cached.frame.models.push(cached_vlm_model(
            TEST_VLM_MODEL,
            "0.2.0",
            "sha256:qwen4v02",
            Some(true),
        ));
        assert_eq!(
            select_vlm_machine(&[local_8gb_cached], &[], default_qwen4_checkpoint(), opts),
            Some("local")
        );

        // Non-default smaller checkpoint is not subject to the default Qwen4-35B 16 GiB floor.
        assert_eq!(
            select_vlm_machine(
                &[local_8gb],
                &[],
                "custom/small-vlm-4b@0.1.0",
                opts,
            ),
            Some("local")
        );
    }

    fn test_run_snapshot(status: &str, machine_state: Option<&str>) -> Run {
        serde_json::from_value(json!({
            "id": "run-vlm-cold-1",
            "number": 1,
            "kind": "call",
            "target": "qwen4/ask",
            "hub": "https://tensorhub.com",
            "machine": "kanao",
            "status": status,
            "machine_state": machine_state,
            "created_at_ms": 1_000,
        }))
        .unwrap()
    }

    #[test]
    fn calcifer_run_timeout_extends_through_cold_download_and_enforces_stall_and_cap() {
        let t0 = Instant::now();
        let mut tracker = CalciferRunTimeout::new(t0, DEFAULT_TIMEOUT, COLD_START_TIMEOUT);
        assert!(tracker.in_cold_start());
        assert_eq!(tracker.deadline(), t0 + Duration::from_secs(90));

        // Seed queued state; duplicate queued event does not extend the deadline.
        tracker.seed_from_run(&test_run_snapshot("queued", Some("queued")));
        tracker.on_event(
            &Event::Queued {
                sequence_number: 1,
                run: test_run_snapshot("queued", Some("queued")),
            },
            t0 + Duration::from_secs(30),
        );
        assert_eq!(tracker.deadline(), t0 + Duration::from_secs(90));

        // Transition into downloading + advancing bytes pushes the 90s stall window past 90s!
        tracker.on_event(
            &Event::InProgress {
                sequence_number: 2,
                run: test_run_snapshot("in_progress", Some("downloading")),
            },
            t0 + Duration::from_secs(40),
        );
        assert_eq!(tracker.deadline(), t0 + Duration::from_secs(130));

        // Actively downloading 36.9 GB across 240s succeeds without hitting the 90s timeout.
        tracker.on_event(
            &Event::Progress {
                progress: Progress {
                    stage: "downloading weights".into(),
                    bytes_done: 10 * GIB,
                    bytes_total: 37 * GIB,
                    at_ms: 100_000,
                    ..Default::default()
                },
            },
            t0 + Duration::from_secs(100),
        );
        assert_eq!(tracker.deadline(), t0 + Duration::from_secs(190));

        // Pure local ETA countdown ticks with unchanged stage/bytes/steps/at_ms must NOT extend!
        tracker.on_event(
            &Event::Progress {
                progress: Progress {
                    stage: "downloading weights".into(),
                    bytes_done: 10 * GIB,
                    bytes_total: 37 * GIB,
                    at_ms: 100_000,
                    eta_s: Some(120),
                    ..Default::default()
                },
            },
            t0 + Duration::from_secs(150),
        );
        assert_eq!(tracker.deadline(), t0 + Duration::from_secs(190));

        // Unhealthy machine wait ("hasn't answered") must NOT extend the stall window.
        tracker.on_event(
            &Event::Waiting {
                reason: "kanao hasn't answered for 30s".into(),
                gpus: None,
            },
            t0 + Duration::from_secs(170),
        );
        assert_eq!(tracker.deadline(), t0 + Duration::from_secs(190));

        // Advancing bytes again extends the stall window cleanly.
        tracker.on_event(
            &Event::Progress {
                progress: Progress {
                    stage: "downloading weights".into(),
                    bytes_done: 37 * GIB,
                    bytes_total: 37 * GIB,
                    at_ms: 180_000,
                    ..Default::default()
                },
            },
            t0 + Duration::from_secs(180),
        );
        assert_eq!(tracker.deadline(), t0 + Duration::from_secs(270));

        // Stage change into startup resets per-stage byte counters so later progress still counts.
        tracker.on_event(
            &Event::Progress {
                progress: Progress {
                    stage: "starting the executor".into(),
                    at_ms: 240_000,
                    ..Default::default()
                },
            },
            t0 + Duration::from_secs(240),
        );
        assert_eq!(tracker.deadline(), t0 + Duration::from_secs(330));

        // Cold-start cumulative budget is still hard-capped at COLD_START_TIMEOUT (600s).
        tracker.on_event(
            &Event::Log {
                sequence_number: 3,
                at_ms: 560_000,
                level: "info".into(),
                text: "loading model shards".into(),
            },
            t0 + Duration::from_secs(560),
        );
        assert_eq!(tracker.deadline(), t0 + Duration::from_secs(600));
        let cold_err = tracker.timeout_error();
        assert_eq!(cold_err.kind, Kind::Unavailable);
        assert_eq!(cold_err.code, "vlm_timeout");

        // Once the first output token arrives, active generation gets a fresh 90s stall window,
        // and idle logs no longer extend it.
        tracker.on_event(
            &Event::OutputTextDelta {
                output_index: 0,
                item_id: "text".into(),
                delta: "A cinematic".into(),
            },
            t0 + Duration::from_secs(570),
        );
        assert!(!tracker.in_cold_start());
        assert_eq!(tracker.deadline(), t0 + Duration::from_secs(660));

        tracker.on_event(
            &Event::Log {
                sequence_number: 4,
                at_ms: 600_000,
                level: "info".into(),
                text: "debug noise".into(),
            },
            t0 + Duration::from_secs(600),
        );
        assert_eq!(tracker.deadline(), t0 + Duration::from_secs(660));

        // Another token resets the active generation 90s stall timer.
        tracker.on_event(
            &Event::OutputTextDelta {
                output_index: 0,
                item_id: "text".into(),
                delta: " shot".into(),
            },
            t0 + Duration::from_secs(610),
        );
        assert_eq!(tracker.deadline(), t0 + Duration::from_secs(700));
        let gen_err = tracker.timeout_error();
        assert_eq!(gen_err.kind, Kind::Unavailable);
        assert_eq!(gen_err.code, "vlm_timeout");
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
        let machine_err = vlm_preparing_error("kyouko", &machine_prep);
        assert_eq!(machine_err.kind, Kind::Unavailable);
        assert_eq!(machine_err.code, "vlm_preparing");
        assert!(machine_err.message.contains("kyouko"));
        assert!(machine_err.remedy.is_some());

        let daemon_prep = test_prep_run_snapshot("run-prep-c", "cozy/update", None, "queued", None);
        let daemon_err = vlm_preparing_error("kyouko", &daemon_prep);
        assert_eq!(daemon_err.kind, Kind::Unavailable);
        assert_eq!(daemon_err.code, "vlm_preparing");
        assert!(daemon_err.message.contains("Calcifer"));
        assert!(!daemon_err.message.contains("kyouko"));

        let timeout_machine = prep_timeout_error(Some(&machine_prep), "kyouko");
        assert_eq!(timeout_machine.kind, Kind::Unavailable);
        assert_eq!(timeout_machine.code, "vlm_timeout");
        assert!(
            timeout_machine
                .message
                .contains("machine kyouko preparation")
        );
        assert!(!timeout_machine.message.contains("VLM model download"));

        let timeout_daemon = prep_timeout_error(Some(&daemon_prep), "kyouko");
        assert_eq!(timeout_daemon.code, "vlm_timeout");
        assert!(timeout_daemon.message.contains("Calcifer preparation"));
        assert!(!timeout_daemon.message.contains("kyouko"));
    }

    #[tokio::test]
    async fn wait_for_preparing_run_handles_already_terminal_runs() {
        let (_tx, mut tail) = broadcast::channel::<(RunId, Event)>(4);
        let (_stop_tx, mut stop_rx) = watch::channel(false);
        let deadline = Instant::now() + Duration::from_secs(60);

        let completed = test_prep_run_snapshot(
            "run-prep-done",
            "machine/update",
            Some("kyouko"),
            "completed",
            None,
        );
        assert!(
            wait_for_preparing_run(&completed, &mut tail, &mut stop_rx, None, deadline, |_| {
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
            wait_for_preparing_run(&failed, &mut tail, &mut stop_rx, None, deadline, |_| None)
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
            deadline,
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
            wait_for_preparing_run(&canceled, &mut tail, &mut stop_rx, None, deadline, |_| None)
                .await
                .expect_err("canceled prep run must return error");
        assert_eq!(err.kind, Kind::Unavailable);
        assert_eq!(err.code, "vlm_run_failed");
        assert!(err.message.contains("canceled"));
        assert!(err.message.contains("superseded by newer release"));
    }

    #[tokio::test]
    async fn wait_for_preparing_run_tracks_events_cancel_timeout_lag_and_closed() {
        let queued = test_prep_run_snapshot(
            "run-prep-live",
            "machine/update",
            Some("kyouko"),
            "queued",
            None,
        );
        let other_id = RunId::try_from("run-unrelated-1".to_owned()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(60);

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
                deadline,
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
            deadline,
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
            deadline,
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
            deadline,
            |_| None,
        )
        .await
        .expect_err("stop signal must return calcifer_stopping error");
        assert_eq!(err.kind, Kind::Unavailable);
        assert_eq!(err.code, "calcifer_stopping");

        // 5. Dedicated prep_deadline expiry returns a preparation-specific vlm_timeout error.
        let (_tx, mut quiet_tail) = broadcast::channel::<(RunId, Event)>(4);
        let short_deadline = Instant::now() + Duration::from_millis(5);
        let err = wait_for_preparing_run(
            &queued,
            &mut quiet_tail,
            &mut stop_rx,
            None,
            short_deadline,
            |_| None,
        )
        .await
        .expect_err("expired prep_deadline must return vlm_timeout");
        assert_eq!(err.kind, Kind::Unavailable);
        assert_eq!(err.code, "vlm_timeout");
        assert!(err.message.contains("machine kyouko preparation"));
        assert!(!err.message.contains("VLM model download"));

        // 6. Broadcast lag recovers completion from the store lookup callback.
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
            wait_for_preparing_run(&queued, &mut lag_tail, &mut stop_rx, None, deadline, |id| {
                (id == &queued.id).then(|| completed.clone())
            })
            .await
            .is_ok()
        );

        // 7. Broadcast channel closing recovers terminal completion/failure via snapshot lookup,
        // and returns an error when no terminal state is present.
        let (closed_ok_tx, mut closed_ok_tail) = broadcast::channel::<(RunId, Event)>(1);
        drop(closed_ok_tx);
        assert!(
            wait_for_preparing_run(
                &queued,
                &mut closed_ok_tail,
                &mut stop_rx,
                None,
                deadline,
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
            deadline,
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
            deadline,
            |_| None,
        )
        .await
        .expect_err("closed stream without terminal snapshot must return stream-lost error");
        assert_eq!(err.kind, Kind::Unavailable);
        assert_eq!(err.code, "vlm_run_failed");
        assert!(err.message.contains("Lost Calcifer event stream"));
    }
}
