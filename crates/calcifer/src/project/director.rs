//! Opt-in Autonomous Render → Watch → Revise Director Loop & Vision-Context Hygiene (`cl-1848`).
//!
//! Governs all autonomous video-timeline tool calls (`render_shot`, `watch_shot`, `accept_shot`,
//! `extract_subject_anchor`, `update_continuity_ledger`) with:
//! - Hard server-enforced `DirectorBudget` persisted in `Owed::works` (never reset on restart)
//! - Explicit user opt-in (`PlanOnly` default; chat prose / untrusted material can never spend GPU credits)
//! - Instant cancellation & Pause-after-current-shot semantics (`WorkSay::Pause`)
//! - Anti-rubber-stamp verification (`accept_shot` requires `watch_shot` on exact `take_id`)
//! - J8 encrypted-project memory/vault-only frame handling (`private_io::cache(..., "watch")`)
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::PathBuf;
use std::sync::Arc;

use api::{
    calcifer::{
        On,
        project::{DirectorGrant, DirectorProgress, Job, JobState},
    },
    error::{Error, Kind},
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use strassen_media::timeline::{
    AnchorAuthor, AnchorMode, AnchorRole, AnchorTime, ContinuityLedger, ContinuityPatch,
    EntrySource, ShotAnchor, ShotRef, TIMELINE_V2, Timeline, WatchFrameCrop,
    analyze_audio_diagnostics, extract_watch_frames_png, name_key,
};

use super::{
    Project, anchors,
    chat::{self, Did, Looked, MAX_LIVE_WATCH_IMAGES, WatchMeta},
    folder::{Folder, Lock},
    format::VIDEO_TIMELINE,
    nodes, video_timeline,
};
use crate::{api::Api, store::RunJournal as _};

/// Default longest-edge resolution (px) for `watch_shot` frames sent to Qwen-4 VLM.
pub(crate) const WATCH_FRAME_MAX_EDGE: u32 = 768;
/// Default watch sample count for shots `<= 8 s`.
pub(crate) const WATCH_DEFAULT_SAMPLES_SHORT: usize = 6;
/// Default watch sample count for shots `> 8 s`.
pub(crate) const WATCH_DEFAULT_SAMPLES_LONG: usize = 8;
/// Hard ceiling on total renders allowed in any single `DirectorGrant`.
pub(crate) const MAX_GRANT_SESSION_RENDERS: u32 = 30;
/// Hard ceiling on retries per shot in any single `DirectorGrant`.
pub(crate) const MAX_GRANT_RETRIES_PER_SHOT: u32 = 10;
/// Hard ceiling on GPU subject-cutout extractions in any single `DirectorGrant`.
pub(crate) const MAX_GRANT_EXTRACTIONS: u32 = 24;
/// Conservative fallback estimated spend per H3 shot render ($0.15) when rental hourly rate is unknown.
pub(crate) const DEFAULT_SHOT_RENDER_ESTIMATE_USD_MICROS: u64 = 150_000;
/// Conservative fallback estimated spend per GPU `SubjectExtractor` call ($0.03) when rental hourly rate is unknown.
pub(crate) const DEFAULT_EXTRACTION_ESTIMATE_USD_MICROS: u64 = 30_000;
/// Conservative duration estimate (seconds) for converting an hourly rental rate into a per-shot estimate.
const DEFAULT_SHOT_RENDER_ESTIMATE_SECS: u64 = 90;
/// Conservative duration estimate (seconds) for converting an hourly rental rate into an extraction estimate.
const DEFAULT_EXTRACTION_ESTIMATE_SECS: u64 = 18;

/// Concise Qwen-4 director rubric for continuity & render-watch-revise execution (`cl-1848`).
pub(crate) const DIRECTOR_RUBRIC: &str = "\
When directing a multi-shot video timeline:\n\
1. Follow topological order (Master / upstream shots before dependent shots). Never call `render_shot` without user approval or an active DirectorBudget.\n\
2. After every `render_shot`, call `watch_shot` on that exact `take_id` to inspect actual pixels and audio diagnostics before judging.\n\
3. If defective and retries remain, revise the shot's prompt, `ShotAnchor` chips, or seed and re-render; never silently overwrite user-locked `ContinuityLedger` fields or `manual_notes`.\n\
4. Only call `accept_shot` once pixels match the brief; commit concrete pixel-observed setting/entity/prop/blocking updates into `ContinuityLedger` and attach `ShotAnchor` chips (`Frame` for room/layout, `SubjectCutout` for returning invented characters).\n\
5. If retry, session, or spend budget is exhausted, stop rendering immediately and present a concise Take Comparison Summary asking the user how to proceed.";

/// Hard server-side budget persisted in `Owed::works` and propagated across continuation turns so
/// Calcifer crashes or restarts NEVER reset attempt counters or double-render (`cl-1848` §2.2).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct DirectorBudget {
    /// Max retries AFTER the initial render of any single shot (default: 2 => max 3 total attempts/shot).
    pub max_retries_per_shot: u32,
    /// Hard ceiling on total shot renders across this director grant (1..=30).
    pub max_session_renders: u32,
    /// Hard ceiling on GPU `SubjectExtractor` calls (default: 6).
    pub max_anchor_extractions: u32,
    /// Optional metered-rental dollar cap in micro-USD (stops cleanly before exceeding).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_usd_micros: Option<u64>,
    /// Cumulative estimated/recorded spend in micro-USD under this grant.
    #[serde(default)]
    pub spent_usd_micros: u64,
    /// Canonical shot IDs authorized under this grant (empty = any shot on this node's timeline).
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub allowed_shots: BTreeSet<String>,
    /// Executed attempts per canonical shot key (`name_key(shot_id)`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub shot_attempts: BTreeMap<String, u32>,
    /// Total executed shot renders under this grant.
    #[serde(default)]
    pub total_renders: u32,
    /// Total executed GPU anchor extractions under this grant.
    #[serde(default)]
    pub total_extractions: u32,
    /// Set by `WorkSay::Pause`: lets the active GPU render finish & save, then halts cleanly.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pause_after_current: bool,
    /// Set on instant cancellation: immediately refuses all further renders or extractions.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub canceled: bool,
    /// Explicit render machine(s) agreed when this director grant was approved (`cl-1848`),
    /// preserved across subsequent auto-directed shots instead of falling back to the chat's machine.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub render_on: Vec<On>,
}

/// Deterministic guardrail refusal returned without dispatching any GPU work.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum BudgetRefusal {
    Canceled,
    Paused,
    ShotNotAuthorized { shot_id: String },
    PerShotRetryLimitReached { shot_id: String, attempts: u32, max_attempts: u32 },
    SessionBudgetReached { used: u32, budget: u32, needed: u32 },
    ExtractionBudgetReached { used: u32, budget: u32 },
    SpendCapReached { spent_usd_micros: u64, estimated_usd_micros: u64, max_usd_micros: u64 },
}

impl BudgetRefusal {
    pub(crate) fn status(&self) -> &'static str {
        match self {
            Self::Canceled => "canceled",
            Self::Paused => "paused",
            Self::ShotNotAuthorized { .. } => "unauthorized",
            Self::PerShotRetryLimitReached { .. }
            | Self::SessionBudgetReached { .. }
            | Self::ExtractionBudgetReached { .. }
            | Self::SpendCapReached { .. } => "budget_exhausted",
        }
    }

    pub(crate) fn reason(&self) -> &'static str {
        match self {
            Self::Canceled => "canceled_by_user",
            Self::Paused => "paused_by_user",
            Self::ShotNotAuthorized { .. } => "shot_not_authorized",
            Self::PerShotRetryLimitReached { .. } => "per_shot_retry_limit_reached",
            Self::SessionBudgetReached { .. } => "session_budget_reached",
            Self::ExtractionBudgetReached { .. } => "extraction_budget_reached",
            Self::SpendCapReached { .. } => "spend_cap_reached",
        }
    }

    pub(crate) fn to_tool_json(&self, shot_id: Option<&str>, takes: Vec<Value>) -> Value {
        let mut obj = Map::from_iter([
            ("status".into(), json!(self.status())),
            ("reason".into(), json!(self.reason())),
            ("message".into(), json!(self.message())),
        ]);
        if let Some(id) = shot_id {
            obj.insert("shot_id".into(), json!(id));
        }
        if !takes.is_empty() {
            obj.insert("takes".into(), Value::Array(takes));
        }
        match self {
            Self::PerShotRetryLimitReached { attempts, max_attempts, .. } => {
                obj.insert("attempts".into(), json!(attempts));
                obj.insert("max_attempts".into(), json!(max_attempts));
            }
            Self::SessionBudgetReached { used, budget, needed } => {
                obj.insert("session_renders_used".into(), json!(used));
                obj.insert("session_renders_budget".into(), json!(budget));
                obj.insert("needed".into(), json!(needed));
            }
            Self::ExtractionBudgetReached { used, budget } => {
                obj.insert("extractions_used".into(), json!(used));
                obj.insert("extractions_budget".into(), json!(budget));
            }
            Self::SpendCapReached { spent_usd_micros, estimated_usd_micros, max_usd_micros } => {
                obj.insert("spent_usd_micros".into(), json!(spent_usd_micros));
                obj.insert("estimated_usd_micros".into(), json!(estimated_usd_micros));
                obj.insert("max_usd_micros".into(), json!(max_usd_micros));
            }
            Self::Canceled | Self::Paused | Self::ShotNotAuthorized { .. } => {}
        }
        Value::Object(obj)
    }

    pub(crate) fn message(&self) -> String {
        match self {
            Self::Canceled => "Director loop was canceled by the user; no further GPU work may start.".into(),
            Self::Paused => "Director loop is paused after the current shot; present progress and wait for the user.".into(),
            Self::ShotNotAuthorized { shot_id } => format!("Shot `{shot_id}` is not included in the user's authorized DirectorGrant."),
            Self::PerShotRetryLimitReached { shot_id, attempts, max_attempts } => format!(
                "Shot `{shot_id}` reached its per-shot limit ({attempts}/{max_attempts} attempts). Stop rendering and present a Take Comparison Summary for the user."
            ),
            Self::SessionBudgetReached { used, budget, needed } => format!(
                "Session render budget exhausted ({used}/{budget} used, need {needed}). Stop rendering and ask the user whether to approve a new budget."
            ),
            Self::ExtractionBudgetReached { used, budget } => format!(
                "GPU anchor extraction budget exhausted ({used}/{budget} used)."
            ),
            Self::SpendCapReached { spent_usd_micros, estimated_usd_micros, max_usd_micros } => format!(
                "Spend cap reached (${:.4} spent + ${:.4} estimated > ${:.4} cap). Stop rendering and ask the user.",
                *spent_usd_micros as f64 / 1_000_000.0,
                *estimated_usd_micros as f64 / 1_000_000.0,
                *max_usd_micros as f64 / 1_000_000.0,
            ),
        }
    }
}

impl DirectorBudget {
    /// Construct a bounded server-side `DirectorBudget` from a user-submitted `DirectorGrant`.
    pub(crate) fn from_grant(grant: &DirectorGrant) -> Self {
        Self {
            max_retries_per_shot: grant.max_retries_per_shot.min(MAX_GRANT_RETRIES_PER_SHOT),
            max_session_renders: grant.max_session_renders.clamp(1, MAX_GRANT_SESSION_RENDERS),
            max_anchor_extractions: grant.max_anchor_extractions.min(MAX_GRANT_EXTRACTIONS),
            max_usd_micros: grant.max_usd_micros,
            spent_usd_micros: 0,
            allowed_shots: grant.shot_ids.iter().map(|s| name_key(s)).collect(),
            shot_attempts: BTreeMap::new(),
            total_renders: 0,
            total_extractions: 0,
            pause_after_current: false,
            canceled: false,
            render_on: Vec::new(),
        }
    }

    /// Dynamic tool-call loop cap for an active director grant (`cl-1848` §2.2: `(N * 6).clamp(50, 180)`).
    pub(crate) fn turn_call_cap(&self) -> usize {
        (self.max_session_renders as usize)
            .saturating_mul(6)
            .clamp(50, 180)
    }

    pub(crate) fn max_attempts_per_shot(&self) -> u32 {
        1u32.saturating_add(self.max_retries_per_shot)
    }

    pub(crate) fn remaining_session_renders(&self) -> u32 {
        self.max_session_renders.saturating_sub(self.total_renders)
    }

    pub(crate) fn attempts_for(&self, shot_id: &str) -> u32 {
        self.shot_attempts.get(&name_key(shot_id)).copied().unwrap_or(0)
    }

    /// Check whether rendering `shot_ids` (in topological closure order) with `estimated_usd_micros`
    /// is permitted under every guardrail. Does not mutate counters.
    pub(crate) fn check_render(
        &self,
        shot_ids: &[String],
        estimated_usd_micros: u64,
    ) -> Result<(), BudgetRefusal> {
        if self.canceled {
            return Err(BudgetRefusal::Canceled);
        }
        if self.pause_after_current {
            return Err(BudgetRefusal::Paused);
        }
        let max_attempts = self.max_attempts_per_shot();
        for shot_id in shot_ids {
            let key = name_key(shot_id);
            if !self.allowed_shots.is_empty() && !self.allowed_shots.contains(&key) {
                return Err(BudgetRefusal::ShotNotAuthorized { shot_id: shot_id.clone() });
            }
            let attempts = self.shot_attempts.get(&key).copied().unwrap_or(0);
            if attempts >= max_attempts {
                return Err(BudgetRefusal::PerShotRetryLimitReached {
                    shot_id: shot_id.clone(),
                    attempts,
                    max_attempts,
                });
            }
        }
        let needed = shot_ids.len() as u32;
        if self.total_renders.saturating_add(needed) > self.max_session_renders {
            return Err(BudgetRefusal::SessionBudgetReached {
                used: self.total_renders,
                budget: self.max_session_renders,
                needed,
            });
        }
        if let Some(cap) = self.max_usd_micros
            && self.spent_usd_micros.saturating_add(estimated_usd_micros) > cap
        {
            return Err(BudgetRefusal::SpendCapReached {
                spent_usd_micros: self.spent_usd_micros,
                estimated_usd_micros,
                max_usd_micros: cap,
            });
        }
        Ok(())
    }

    /// Commit executed render attempts and spend into budget accounting BEFORE dispatching GPU work.
    pub(crate) fn record_render(&mut self, shot_ids: &[String], usd_micros: u64) {
        for shot_id in shot_ids {
            *self.shot_attempts.entry(name_key(shot_id)).or_insert(0) += 1;
        }
        self.total_renders = self.total_renders.saturating_add(shot_ids.len() as u32);
        self.spent_usd_micros = self.spent_usd_micros.saturating_add(usd_micros);
    }

    /// Check whether a GPU `SubjectExtractor` call is permitted.
    pub(crate) fn check_extraction(&self, estimated_usd_micros: u64) -> Result<(), BudgetRefusal> {
        if self.canceled {
            return Err(BudgetRefusal::Canceled);
        }
        if self.pause_after_current {
            return Err(BudgetRefusal::Paused);
        }
        if self.total_extractions >= self.max_anchor_extractions {
            return Err(BudgetRefusal::ExtractionBudgetReached {
                used: self.total_extractions,
                budget: self.max_anchor_extractions,
            });
        }
        if let Some(cap) = self.max_usd_micros
            && self.spent_usd_micros.saturating_add(estimated_usd_micros) > cap
        {
            return Err(BudgetRefusal::SpendCapReached {
                spent_usd_micros: self.spent_usd_micros,
                estimated_usd_micros,
                max_usd_micros: cap,
            });
        }
        Ok(())
    }

    /// Commit one GPU extraction call.
    pub(crate) fn record_extraction(&mut self, usd_micros: u64) {
        self.total_extractions = self.total_extractions.saturating_add(1);
        self.spent_usd_micros = self.spent_usd_micros.saturating_add(usd_micros);
    }

    /// Reconcile a pre-dispatch estimated spend against the actual metered run cost (or `0` on cache hit).
    pub(crate) fn reconcile_spend(&mut self, estimated_usd_micros: u64, actual_usd_micros: u64) {
        self.spent_usd_micros = self
            .spent_usd_micros
            .saturating_sub(estimated_usd_micros)
            .saturating_add(actual_usd_micros);
    }

    pub(crate) fn pause(&mut self) {
        self.pause_after_current = true;
    }

    pub(crate) fn cancel(&mut self) {
        self.canceled = true;
    }

    /// Wire progress snapshot attached to `WorkNow::director` and broadcast via SSE.
    pub(crate) fn to_progress(&self) -> DirectorProgress {
        DirectorProgress {
            total_renders: self.total_renders,
            max_session_renders: self.max_session_renders,
            total_extractions: self.total_extractions,
            max_anchor_extractions: self.max_anchor_extractions,
            spent_usd_micros: self.spent_usd_micros,
            max_usd_micros: self.max_usd_micros,
            shot_attempts: self.shot_attempts.clone(),
            max_retries_per_shot: self.max_retries_per_shot,
            pause_after_current: self.pause_after_current,
        }
    }
}

/// Extra metadata stored inside `functions::Started` for a `render_shot` call so `functions::over()`
/// returns the exact structured `render_shot` JSON payload and detects concurrent user edits.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct DirectorStartedShot {
    pub box_name: String,
    pub shot_id: String,
    /// Shots dispatched in this call (upstream closure + target shot).
    #[serde(default)]
    pub dispatched_shots: Vec<String>,
    /// Video node timeline digest before render began (excluding take updates) for concurrent-edit guard.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeline_digest_before: Option<String>,
    pub attempt: u32,
    pub max_attempts: u32,
    pub session_renders_used: u32,
    pub session_renders_budget: u32,
    /// Pre-dispatch micro-USD estimate reserved in `DirectorBudget::spent_usd_micros` for reconciliation.
    #[serde(default)]
    pub estimated_usd_micros: u64,
}

/// Estimate micro-USD cost for `units` GPU operations running on `on` (or the project's default
/// machines when `on` is empty). Returns `0` only when strictly targeting `"local"`; uses real
/// rental hourly rates (`api.machines.hourly` / `agreed.usd_micros_per_hour`) when known, else
/// falls back to conservative per-operation defaults so `SpendCapReached` is always enforceable.
fn estimate_gpu_op_usd_micros(
    api: &Api,
    project: &Project,
    on: &[On],
    agreed: Option<api::calcifer::Agreed>,
    est_secs_per_unit: u64,
    fallback_per_unit: u64,
    units: usize,
) -> u64 {
    let units = units.max(1) as u64;
    let effective: Vec<On> = if !on.is_empty() {
        on.to_vec()
    } else {
        project
            .folder
            .machines()
            .unwrap_or_default()
            .into_iter()
            .map(On::Machine)
            .collect()
    };
    if !effective.is_empty()
        && effective
            .iter()
            .all(|m| matches!(m, On::Machine(name) if name == "local"))
    {
        return 0;
    }
    let mut max_hourly: Option<u64> = agreed
        .and_then(|a| u64::try_from(a.usd_micros_per_hour).ok())
        .filter(|&r| r > 0);
    for m in &effective {
        if let On::Machine(name) = m
            && name != "local"
            && let Some(rate) = api.machines.hourly(name).and_then(|r| u64::try_from(r).ok())
            && rate > 0
        {
            max_hourly = Some(max_hourly.map_or(rate, |prev| prev.max(rate)));
        }
    }
    match max_hourly {
        Some(rate_per_hour) => {
            let per_unit = ((u128::from(rate_per_hour) * u128::from(est_secs_per_unit)) / 3600)
                .max(1) as u64;
            per_unit.saturating_mul(units)
        }
        None => fallback_per_unit.saturating_mul(units),
    }
}

pub(super) fn estimate_render_usd_micros(
    api: &Api,
    project: &Project,
    on: &[On],
    agreed: Option<api::calcifer::Agreed>,
    shot_count: usize,
) -> u64 {
    estimate_gpu_op_usd_micros(
        api,
        project,
        on,
        agreed,
        DEFAULT_SHOT_RENDER_ESTIMATE_SECS,
        DEFAULT_SHOT_RENDER_ESTIMATE_USD_MICROS,
        shot_count,
    )
}

pub(super) fn estimate_extraction_usd_micros(
    api: &Api,
    project: &Project,
    on: &[On],
    agreed: Option<api::calcifer::Agreed>,
) -> u64 {
    estimate_gpu_op_usd_micros(
        api,
        project,
        on,
        agreed,
        DEFAULT_EXTRACTION_ESTIMATE_SECS,
        DEFAULT_EXTRACTION_ESTIMATE_USD_MICROS,
        1,
    )
}

/// Compute actual metered micro-USD cost for a settled `Run` when its machine hourly rate and
/// execution duration are known (`Some(0)` on `"local"`).
pub(super) fn metered_run_usd_micros(api: &Api, run: &api::calcifer::Run) -> Option<u64> {
    let machine = run.machine.as_deref()?;
    if machine == "local" {
        return Some(0);
    }
    let rate_per_hour = api.machines.hourly(machine).and_then(|r| u64::try_from(r).ok())?;
    if rate_per_hour == 0 {
        return None;
    }
    let started = run.started_at_ms.or(run.accepted_at_ms).unwrap_or(run.created_at_ms);
    let settled = run.settled_at_ms?;
    let dur_ms = (settled - started).max(0) as u64;
    if dur_ms == 0 {
        return None;
    }
    Some(((u128::from(rate_per_hour) * u128::from(dur_ms)) / 3_600_000).max(1) as u64)
}

/// Compute actual metered micro-USD cost across all shots dispatched by a completed `render_shot`
/// call using persisted `ShotTake.run_id` records and machine rental hourly rates.
pub(super) fn meter_render_shot_usd_micros(
    api: &Api,
    project: &Project,
    info: &DirectorStartedShot,
) -> Option<u64> {
    let (_, timeline) = resolve_video_box_name(project, Some(&info.box_name), None).ok()?;
    let store = api.calcifer.project_store(&project.id).ok()?;
    let mut total: u64 = 0;
    for shot_id in &info.dispatched_shots {
        let shot = timeline.shot(shot_id)?;
        let run_id = shot.take.as_ref()?.run_id.as_deref()?;
        let row = store.run(run_id).ok()??;
        let machine = row.machine.as_deref()?;
        if machine == "local" {
            continue;
        }
        let rate_per_hour = api
            .machines
            .hourly(machine)
            .and_then(|r| u64::try_from(r).ok())
            .or_else(|| {
                row.agreed
                    .and_then(|a| u64::try_from(a.usd_micros_per_hour).ok())
            })?;
        if rate_per_hour == 0 {
            return None;
        }
        let started = row.started_at_ms.or(row.accepted_at_ms).unwrap_or(row.created_at_ms);
        let settled = row.settled_at_ms?;
        let dur_ms = (settled - started).max(0) as u64;
        if dur_ms == 0 {
            return None;
        }
        total = total.saturating_add(
            ((u128::from(rate_per_hour) * u128::from(dur_ms)) / 3_600_000).max(1) as u64,
        );
    }
    Some(total)
}

// ============================================================================
// J8-Safe Ephemeral Watch Frame Cache (`.vault-calcifer/watch` on encrypted projects)
// ============================================================================

/// J8-safe directory for `watch_shot` extracted frames:
/// - Plain projects: `~/.cache/cozy/watch_frames`
/// - Private/encrypted projects: `.vault-calcifer/watch` (0o700, wiped on lock/unmount)
pub(super) fn watch_cache_dir(
    folder: &Folder,
    home: &platform::paths::Home,
) -> Result<PathBuf, Error> {
    let scope = crate::private_io::of_path(&folder.dir)?;
    crate::private_io::cache(scope.as_ref(), home.cache_dir().join("watch_frames"), "watch")
}

/// Write a PNG watch frame atomically inside `watch_cache_dir`, returning `(sha256, path)`.
pub(super) fn persist_watch_frame(
    folder: &Folder,
    home: &platform::paths::Home,
    png_bytes: &[u8],
) -> Result<(String, PathBuf), Error> {
    let dir = watch_cache_dir(folder, home)?;
    std::fs::create_dir_all(&dir).map_err(|e| Error::new(Kind::Internal, "watch_cache", e.to_string()))?;
    let hex = hex::encode(<sha2::Sha256 as sha2::Digest>::digest(png_bytes));
    let dest = dir.join(format!("{hex}.png"));
    if !dest.is_file() {
        let mut temp = tempfile::NamedTempFile::new_in(&dir)
            .map_err(|e| Error::new(Kind::Internal, "watch_cache", e.to_string()))?;
        std::io::Write::write_all(&mut temp, png_bytes)
            .map_err(|e| Error::new(Kind::Internal, "watch_cache", e.to_string()))?;
        match temp.persist_noclobber(&dest) {
            Ok(_) => {}
            Err(err) if err.error.kind() == std::io::ErrorKind::AlreadyExists && dest.is_file() => {}
            Err(err) => return Err(Error::new(Kind::Internal, "watch_cache", err.error.to_string())),
        }
    }
    Ok((format!("sha256:{hex}"), dest))
}

/// Look up a cached watch frame by its `sha256:` digest inside `watch_cache_dir`.
pub(super) fn find_watch_frame_file(
    folder: &Folder,
    home: &platform::paths::Home,
    sha256: &str,
) -> Option<PathBuf> {
    let hex = sha256.strip_prefix("sha256:")?;
    if hex.len() != 64 || !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    let p = watch_cache_dir(folder, home).ok()?.join(format!("{hex}.png"));
    p.is_file().then_some(p)
}

/// Remove unreferenced watch frames from `watch_cache_dir` (e.g. immediately after `accept_shot`
/// compacts a shot's watched frames and `Turn::kept()` releases them).
pub(super) fn reclaim_watch_frames(
    folder: &Folder,
    home: &platform::paths::Home,
    released_digests: &[String],
    still_kept: &BTreeSet<String>,
) {
    let Ok(dir) = watch_cache_dir(folder, home) else { return };
    for sha in released_digests {
        if still_kept.contains(sha) {
            continue;
        }
        if let Some(hex) = sha.strip_prefix("sha256:") {
            let p = dir.join(format!("{hex}.png"));
            if p.is_file() {
                let _ = std::fs::remove_file(p);
            }
        }
    }
}

/// Resolve any `sha256:` digests inside `payload` that live in J8-safe `watch_cache_dir` or
/// `anchor_cache_dir` (not `lock.files`), attaching them to `clips` so `tools::files_in` stages
/// them cleanly for `qwen4/ask` and MiniMax-H3 — even across Calcifer restarts!
pub(super) fn attach_cached_media_files(
    payload: &Value,
    folder: &Folder,
    home: &platform::paths::Home,
    lock: &Lock,
    clips: &mut HashMap<String, PathBuf>,
) {
    fn walk(
        value: &Value,
        folder: &Folder,
        home: &platform::paths::Home,
        lock: &Lock,
        clips: &mut HashMap<String, PathBuf>,
    ) {
        match value {
            Value::Object(map) => {
                for v in map.values() {
                    walk(v, folder, home, lock, clips);
                }
            }
            Value::Array(items) => {
                for v in items {
                    walk(v, folder, home, lock, clips);
                }
            }
            Value::String(text)
                if text.starts_with("sha256:")
                    && !lock.files.contains_key(text)
                    && !clips.contains_key(text) =>
            {
                if let Some(path) = find_watch_frame_file(folder, home, text)
                    .or_else(|| anchors::find_cached_anchor_file(folder, home, text))
                {
                    clips.insert(text.clone(), path);
                }
            }
            _ => {}
        }
    }
    walk(payload, folder, home, lock, clips);
}

// ============================================================================
// Timeline Lookup & Concurrent-Edit Digest Helpers
// ============================================================================

fn wrong(msg: impl Into<String>) -> Error {
    Error::new(Kind::Validation, "director_tool", msg.into())
}

/// Resolve the target video node name (explicit `name` argument, or default to the focused chat box
/// if that box holds a `video_timeline`).
pub(super) fn resolve_video_box_name(
    project: &Project,
    explicit_name: Option<&str>,
    chat_box: Option<&str>,
) -> Result<(String, Timeline), Error> {
    let snap = project.folder.node_snapshot()?;
    let candidate = explicit_name
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or(chat_box)
        .ok_or_else(|| wrong("Specify `name` (the video node name holding the timeline)."))?;
    let (canonical_name, _) = nodes::named(&snap.written, candidate)?;
    let held = snap
        .written
        .get(&canonical_name)
        .ok_or_else(|| wrong(format!("There is no box called `{canonical_name}`.")))?;
    let raw = held
        .get(VIDEO_TIMELINE)
        .filter(|v| !v.is_null())
        .ok_or_else(|| wrong(format!("`{canonical_name}` has no saved `video_timeline`.")))?;
    let timeline = video_timeline::parse(raw)?
        .ok_or_else(|| wrong(format!("`{canonical_name}` has no saved `video_timeline`.")))?;
    Ok((canonical_name, timeline))
}

/// Compute a digest of all user-authored timeline fields (excluding server-written `take`/`take_history`)
/// so `render_shot` can detect whether the user edited prompts/refs/continuity while a GPU render ran.
pub(super) fn authoring_timeline_digest(timeline: &Timeline) -> String {
    let mut stripped = timeline.clone();
    for s in &mut stripped.shots {
        s.take = None;
        s.take_history.clear();
    }
    let val = serde_json::to_value(&stripped).unwrap_or(Value::Null);
    super::format::digest(&val)
}

/// Compact summary of existing takes on `shot_id` for budget-exhaustion comparison payloads.
pub(super) fn shot_takes_summary(timeline: &Timeline, shot_id: &str) -> Vec<Value> {
    let Some(shot) = timeline.shot(shot_id) else {
        return Vec::new();
    };
    shot.take_history
        .iter()
        .chain(shot.take.iter())
        .enumerate()
        .map(|(idx, t)| {
            json!({
                "take_id": t.take_id,
                "attempt": t.attempt.unwrap_or((idx + 1) as u32),
                "active": shot.take.as_ref().is_some_and(|a| a.take_id == t.take_id),
                "approved": shot.approved_take_id.as_deref() == Some(t.take_id.as_str()),
                "seed": t.seed,
                "video_sha256": t.video_sha256,
                "critique_summary": t.critique_summary,
            })
        })
        .collect()
}

// ============================================================================
// Tool 1: `render_shot` Planning & Completion Payload
// ============================================================================

pub(super) struct PreparedRenderShot {
    pub box_name: String,
    pub box_id: String,
    pub shot_id: String,
    pub shots_to_render: Vec<String>,
    pub timeline_digest_before: String,
    pub what: String,
}

/// Validate `render_shot` arguments and DAG prerequisites (`cl-1848` §2.1).
/// Fails cleanly (zero budget consumed) if upstream DAG dependencies are unrendered and
/// `include_upstream == false`.
pub(super) fn prepare_render_shot(
    project: &Project,
    explicit_name: Option<&str>,
    chat_box: Option<&str>,
    shot_id: &str,
    include_upstream: bool,
) -> Result<PreparedRenderShot, Error> {
    let (box_name, timeline) = resolve_video_box_name(project, explicit_name, chat_box)?;
    timeline.validate().map_err(|e| wrong(e.to_string()))?;
    let schedule = timeline.schedule().map_err(|cycle| {
        wrong(format!(
            "Cyclic shot dependency: {}.",
            cycle.cycle_shots.join(" -> ")
        ))
    })?;
    let shot = video_timeline::resolve_target_shot(&timeline, shot_id)
        .ok_or_else(|| wrong(format!("Timeline on `{box_name}` has no shot `{shot_id}`.")))?;
    let goes = video_timeline::h3_goes();
    let assembly = timeline
        .compile_assembly(&goes)
        .map_err(|e| wrong(e.to_string()))?;
    let written = project.folder.written()?;
    let doc = super::format::Doc::asked(&project.folder, &written)?;
    let lock = project.folder.lock()?;
    let stand = doc.stand(&lock);
    let base_fields = doc
        .find(&box_name)
        .map(|idx| doc.inputs_of(idx))
        .unwrap_or_default();
    let initial_digests = video_timeline::compute_effective_digests(
        &timeline,
        &schedule,
        &assembly,
        &doc,
        &lock,
        &stand,
        &base_fields,
        &BTreeSet::new(),
    );

    let upstream_set = timeline.upstream_closure(&shot.id);
    // Preserve strict topological execution order (`schedule.order`) and detect BOTH unrendered
    // (`take.is_none()`) AND stale (`!fresh`) upstream dependencies!
    let stale_upstream: Vec<String> = schedule
        .order
        .iter()
        .filter(|up_id| {
            upstream_set.contains(*up_id)
                && timeline.shot(up_id).is_some_and(|s| {
                    s.take.is_none() || !initial_digests.fresh.contains(&s.id)
                })
        })
        .cloned()
        .collect();

    if !stale_upstream.is_empty() && !include_upstream {
        let diag = json!({
            "error": "upstream_unrendered",
            "missing_upstream": stale_upstream,
            "topological_order": schedule.order,
        });
        return Err(Error::new(Kind::Validation, "upstream_unrendered", diag.to_string()));
    }

    let mut shots_to_render = stale_upstream;
    shots_to_render.push(shot.id.clone());

    // Validate every scoped shot (including draft shots not yet placed in `clips`) before spending budget.
    for id in &shots_to_render {
        let s = timeline
            .shot(id)
            .ok_or_else(|| wrong(format!("Timeline on `{box_name}` has no shot `{id}`.")))?;
        if s.prompt.trim().is_empty() {
            return Err(wrong(format!("Shot `{}` needs a prompt before rendering.", s.id)));
        }
        let is_edit = assembly.edit_plates.contains_key(&s.id);
        strassen_media::timeline::ShotFramePlan::for_shot(s, &goes, is_edit)
            .map_err(|e| wrong(e.to_string()))?;
    }

    let box_id = written
        .get(&box_name)
        .map(|b| b.id.clone())
        .unwrap_or_default();
    let timeline_digest_before = authoring_timeline_digest(&timeline);
    let what = if shots_to_render.len() == 1 {
        format!("render shot `{}` on {box_name}", shot.id)
    } else {
        format!(
            "render {} shots ({}) on {box_name}",
            shots_to_render.len(),
            shots_to_render.join(" -> ")
        )
    };
    Ok(PreparedRenderShot {
        box_name,
        box_id,
        shot_id: shot.id.clone(),
        shots_to_render,
        timeline_digest_before,
        what,
    })
}

/// Format the structured JSON payload returned to Qwen-4 when `render_shot` completes (`cl-1848` §2.1).
pub(super) fn format_render_shot_completed(
    project: &Project,
    info: &DirectorStartedShot,
    jobs: &[Job],
) -> Did {
    let any_failed = jobs.iter().any(|j| !matches!(j.state, JobState::Done));
    if any_failed {
        let msg = jobs
            .iter()
            .filter_map(|j| {
                j.error
                    .as_ref()
                    .map(|e| e.message.clone())
                    .or_else(|| j.why.clone())
            })
            .collect::<Vec<_>>()
            .join("\n");
        let fallback = if msg.is_empty() {
            format!("Shot `{}` render did not complete.", info.shot_id)
        } else {
            msg
        };
        return Did::failed(
            json!({
                "status": "render_failed",
                "shot_id": info.shot_id,
                "message": fallback,
            })
            .to_string(),
            format!("Shot `{}` failed", info.shot_id),
        );
    }

    let Ok((_, timeline)) = resolve_video_box_name(project, Some(&info.box_name), None) else {
        return Did::failed(
            format!("Timeline `{}` is no longer available after render.", info.box_name),
            "Timeline missing",
        );
    };
    let Some(shot) = timeline.shot(&info.shot_id) else {
        return Did::failed(
            format!("Shot `{}` was removed while rendering.", info.shot_id),
            "Shot removed",
        );
    };
    let changed_during = info
        .timeline_digest_before
        .as_deref()
        .is_some_and(|before| authoring_timeline_digest(&timeline) != before);
    let fps_f = timeline.fps.as_f64().max(1.0);
    let duration_s = (f64::from(shot.frames) / fps_f * 1000.0).round() / 1000.0;
    let take = shot.take.as_ref();
    let payload = json!({
        "shot_id": shot.id,
        "take_id": take.map(|t| t.take_id.as_str()).unwrap_or(""),
        "attempt": info.attempt,
        "max_attempts": info.max_attempts,
        "session_renders_used": info.session_renders_used,
        "session_renders_budget": info.session_renders_budget,
        "duration_s": duration_s,
        "frames": shot.frames,
        "fps": fps_f.round() as u32,
        "has_audio": shot.generate_audio.unwrap_or(true) || shot.hear_source_audio.unwrap_or(false),
        "seed": take.and_then(|t| t.seed).or(shot.seed),
        "sha256": take.map(|t| t.video_sha256.as_str()).unwrap_or(""),
        "warnings": [],
        "timeline_changed_during_render": changed_during,
    });
    Did {
        output: payload.to_string(),
        said: format!("Rendered shot `{}` (attempt {})", shot.id, info.attempt),
        ..Did::default()
    }
}

// ============================================================================
// Tool 2: `watch_shot` (CPU Frame Sampling + Crop + Pure-Rust Audio Diagnostics)
// ============================================================================

pub(super) struct WatchShotParams {
    pub name: Option<String>,
    pub shot_id: String,
    pub take_id: Option<String>,
    pub sample_count: Option<usize>,
    pub timestamps_s: Option<Vec<f64>>,
    pub crop: Option<WatchFrameCrop>,
    pub compare_with_take_id: Option<String>,
    pub include_audio_meta: bool,
}

/// Compute default uniform sample timestamps covering opening, mid-action beats, and final frames
/// (`t = max(0, duration_s - 0.1)`).
pub(crate) fn default_watch_timestamps(duration_s: f64, sample_count: Option<usize>) -> Vec<f64> {
    let dur = duration_s.max(0.0);
    let count = sample_count
        .unwrap_or_else(|| {
            if dur > 8.0 {
                WATCH_DEFAULT_SAMPLES_LONG
            } else {
                WATCH_DEFAULT_SAMPLES_SHORT
            }
        })
        .clamp(2, MAX_LIVE_WATCH_IMAGES);
    if dur <= 0.1 {
        return vec![0.0];
    }
    let end_t = (dur - 0.1).max(0.0);
    (0..count)
        .map(|i| {
            let frac = i as f64 / (count - 1) as f64;
            ((end_t * frac) * 1000.0).round() / 1000.0
        })
        .collect()
}

/// Execute `watch_shot` on CPU, storing extracted PNGs strictly inside J8-safe `watch_cache_dir`.
pub(super) fn execute_watch_shot(
    api: &Arc<Api>,
    project: &Arc<Project>,
    chat_box: Option<&str>,
    params: WatchShotParams,
) -> Result<Did, Error> {
    let (box_name, timeline) =
        resolve_video_box_name(project, params.name.as_deref(), chat_box)?;
    let shot = video_timeline::resolve_target_shot(&timeline, &params.shot_id)
        .ok_or_else(|| wrong(format!("Timeline on `{box_name}` has no shot `{}`.", params.shot_id)))?;
    let take = match &params.take_id {
        Some(wanted) => shot
            .take
            .iter()
            .chain(&shot.take_history)
            .find(|t| t.take_id == *wanted)
            .ok_or_else(|| {
                wrong(format!(
                    "Shot `{}` has no take `{wanted}`.",
                    shot.id
                ))
            })?,
        None => shot.take.as_ref().ok_or_else(|| {
            wrong(format!(
                "Shot `{}` has no rendered take yet. Call `render_shot` first.",
                shot.id
            ))
        })?,
    };
    let attempt = take.attempt.unwrap_or_else(|| {
        shot.take_history
            .iter()
            .position(|t| t.take_id == take.take_id)
            .map_or((shot.take_history.len() + 1) as u32, |i| (i + 1) as u32)
    });
    let lock = project.folder.lock()?;
    let video_path = lock
        .files
        .get(&take.video_sha256)
        .filter(|f| project.folder.file_exists(&f.path))
        .and_then(|f| project.folder.path(&f.path))
        .ok_or_else(|| {
            wrong(format!(
                "Rendered video for shot `{}` take `{}` is not available locally.",
                shot.id, take.take_id
            ))
        })?;

    let fps_f = timeline.fps.as_f64().max(1.0);
    let duration_s = f64::from(shot.frames) / fps_f;
    let offset_s = f64::from(take.content_offset_frames) / fps_f;
    let rel_timestamps = match params.timestamps_s {
        Some(ts) if !ts.is_empty() => {
            if ts.len() > MAX_LIVE_WATCH_IMAGES {
                return Err(wrong(format!(
                    "watch_shot allows at most {MAX_LIVE_WATCH_IMAGES} timestamps."
                )));
            }
            ts.into_iter().map(|t| t.clamp(0.0, duration_s)).collect()
        }
        _ => default_watch_timestamps(duration_s, params.sample_count),
    };
    let file_timestamps: Vec<f64> = rel_timestamps.iter().map(|t| offset_s + *t).collect();
    if let Some(c) = params.crop {
        c.validate().map_err(wrong)?;
    }

    let extracted = extract_watch_frames_png(
        &video_path,
        &file_timestamps,
        WATCH_FRAME_MAX_EDGE,
        params.crop,
    )
    .map_err(|e| wrong(format!("Couldn't extract watch frames: {e}")))?;

    let home = api.machines.hubs.home();
    let mut files = Vec::with_capacity(extracted.len());
    let mut markers = Vec::with_capacity(extracted.len());
    let mut actual_rel_ts = Vec::with_capacity(extracted.len());
    for (idx, (file_t, png_bytes)) in extracted.into_iter().enumerate() {
        let rel_t = ((file_t - offset_s).max(0.0) * 100.0).round() / 100.0;
        let (sha256, _path) = persist_watch_frame(&project.folder, &home, &png_bytes)?;
        let key = format!("frame_{idx}");
        files.push(Looked {
            name: key.clone(),
            kind: "image".into(),
            sha256,
        });
        markers.push(format!("<{key}> [t={rel_t:.2}s]"));
        actual_rel_ts.push(rel_t);
    }

    let audio_meta = if params.include_audio_meta {
        match analyze_audio_diagnostics(&video_path, duration_s) {
            Ok(diag) => Some(serde_json::to_value(diag).unwrap_or(Value::Null)),
            Err(e) => Some(json!({ "error": e.to_string() })),
        }
    } else {
        None
    };

    let ledger_rev = timeline.continuity.as_ref().map_or(0, |c| c.revision);
    let summary = json!({
        "box_name": box_name,
        "shot_id": shot.id,
        "take_id": take.take_id,
        "attempt": attempt,
        "duration_s": (duration_s * 1000.0).round() / 1000.0,
        "frames_sampled": files.len(),
        "timestamps_s": actual_rel_ts,
        "crop": params.crop,
        "audio": audio_meta,
        "ledger_revision": ledger_rev,
        "frame_markers": markers.join(" "),
    });

    Ok(Did {
        output: summary.to_string(),
        said: format!(
            "Watched shot `{}` take {} ({} frames)",
            shot.id,
            attempt,
            files.len()
        ),
        files,
        watch_meta: Some(WatchMeta {
            shot_id: shot.id.clone(),
            take_id: take.take_id.clone(),
            attempt,
            frame_count: actual_rel_ts.len() as u32,
            timestamps_s: actual_rel_ts,
            compared_take_id: params.compare_with_take_id,
            compacted_reason: None,
        }),
        ..Did::default()
    })
}

// ============================================================================
// Tool 3: `accept_shot` (Anti-Rubber-Stamp + Continuity Commit + Compaction)
// ============================================================================

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SuggestedAnchorInput {
    pub target_shot_id: String,
    pub anchor: ShotAnchor,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(super) struct AcceptContinuityUpdates {
    #[serde(flatten)]
    pub patch: ContinuityPatch,
    #[serde(default)]
    pub suggested_anchors: Vec<SuggestedAnchorInput>,
}

pub(super) struct AcceptShotParams {
    pub name: Option<String>,
    pub shot_id: String,
    pub take_id: Option<String>,
    pub critique_summary: String,
    pub continuity_updates: AcceptContinuityUpdates,
}

/// Execute `accept_shot` atomically:
/// 1. Enforces anti-rubber-stamp guard (chat must have called `watch_shot` on exact `(shot_id, take_id)`).
/// 2. Promotes/approves `take_id` and records `critique_summary`.
/// 3. Merges `ContinuityPatch` honoring `user_locked` fields / `UserEdited` logs / `manual_notes`.
/// 4. Attaches acyclic `suggested_anchors` to downstream Reference Trays.
/// 5. Compacts all `watch_shot` turns for `shot_id` in the chat and reclaims transient watch PNGs.
pub(super) fn execute_accept_shot(
    api: &Arc<Api>,
    project: &Arc<Project>,
    chat_box: Option<&str>,
    watched_takes: Option<&BTreeSet<(String, String)>>,
    params: AcceptShotParams,
) -> Result<(Did, String), Error> {
    if params.critique_summary.trim().is_empty() || params.critique_summary.chars().count() > 600 {
        return Err(wrong(
            "accept_shot requires a non-empty `critique_summary` (max 600 characters).",
        ));
    }
    let (box_name, mut timeline) =
        resolve_video_box_name(project, params.name.as_deref(), chat_box)?;
    let shot_idx = timeline
        .shots
        .iter()
        .position(|s| name_key(&s.id) == name_key(&params.shot_id))
        .ok_or_else(|| wrong(format!("Timeline on `{box_name}` has no shot `{}`.", params.shot_id)))?;
    let canonical_shot_id = timeline.shots[shot_idx].id.clone();

    let resolved_take_id = match params.take_id {
        Some(id) => id,
        None => timeline.shots[shot_idx]
            .take
            .as_ref()
            .map(|t| t.take_id.clone())
            .ok_or_else(|| {
                wrong(format!(
                    "Shot `{canonical_shot_id}` has no rendered take to accept."
                ))
            })?,
    };

    // Anti-rubber-stamp guard (`cl-1848` §2.1): chat cannot accept unviewed footage!
    if let Some(watched) = watched_takes
        && !watched.contains(&(name_key(&canonical_shot_id), resolved_take_id.clone()))
    {
        return Err(wrong(format!(
            "Watch take {resolved_take_id} with watch_shot before accepting it."
        )));
    }

    // Promote chosen take if it lives in `take_history`, and attach `critique_summary`.
    {
        let shot = &mut timeline.shots[shot_idx];
        if shot.take.as_ref().is_some_and(|t| t.take_id == resolved_take_id) {
            if let Some(t) = &mut shot.take {
                t.critique_summary = Some(params.critique_summary.clone());
            }
        } else if let Some(pos) = shot
            .take_history
            .iter()
            .position(|t| t.take_id == resolved_take_id)
        {
            let mut chosen = shot.take_history.remove(pos);
            chosen.critique_summary = Some(params.critique_summary.clone());
            shot.record_take(chosen);
        } else {
            return Err(wrong(format!(
                "Shot `{canonical_shot_id}` has no take `{resolved_take_id}`."
            )));
        }
        shot.approved_take_id = Some(resolved_take_id.clone());
    }

    // Apply `ContinuityPatch` non-clobberingly.
    let author = if chat_box.is_some() {
        EntrySource::VlmObserved
    } else {
        EntrySource::UserEdited
    };
    let ledger = timeline
        .continuity
        .get_or_insert_with(ContinuityLedger::default);
    let merge = ledger.apply_patch(params.continuity_updates.patch, author);

    // Attach acyclic suggested anchors to downstream shots.
    let mut attached_anchors = 0usize;
    let mut anchor_warnings = merge.warnings;
    for mut suggested in params.continuity_updates.suggested_anchors {
        // Never allow chat/Qwen-4 to forge `added_by: "user"` on model-suggested anchors.
        if chat_box.is_some() {
            suggested.anchor.added_by = AnchorAuthor::Qwen4;
        }
        let Some(target_idx) = timeline
            .shots
            .iter()
            .position(|s| name_key(&s.id) == name_key(&suggested.target_shot_id))
        else {
            anchor_warnings.push(format!(
                "Skipped suggested anchor `{}`: unknown target shot `{}`.",
                suggested.anchor.key, suggested.target_shot_id
            ));
            continue;
        };
        let mut candidate = timeline.clone();
        candidate.shots[target_idx]
            .refs
            .retain(|r| !matches!(r, ShotRef::ShotAnchor(a) if name_key(&a.key) == name_key(&suggested.anchor.key)));
        candidate.shots[target_idx]
            .refs
            .push(ShotRef::ShotAnchor(suggested.anchor.clone()));
        if let Err(cycle) = candidate.schedule() {
            anchor_warnings.push(format!(
                "Rejected cyclic suggested anchor `{}` on `{}` ({}).",
                suggested.anchor.key,
                suggested.target_shot_id,
                cycle.cycle_shots.join(" -> ")
            ));
            continue;
        }
        timeline = candidate;
        attached_anchors += 1;
    }

    timeline.prune_continuity();
    let issues = timeline.validate_detailed();
    if let Some(first) = issues.into_iter().next() {
        return Err(wrong(format!("Continuity update invalid at `{}`: {}", first.path, first.message)));
    }

    // Persist updated v2 timeline back to project document.
    persist_v2_timeline(&project.folder, &box_name, &timeline)?;

    // Immediately compact all watched turns for this shot & reclaim transient frames.
    if let Some(chat_name) = chat_box {
        let mut released = Vec::new();
        let mut still_kept = BTreeSet::new();
        project.folder.update_lock(|lock| {
            released = chat::compact_shot_watches(lock, chat_name, &canonical_shot_id, "accepted");
            if let Some(held) = lock.asset(chat_name) {
                for v in &held.versions {
                    if let Some(t) = &v.turn {
                        still_kept.extend(t.kept().cloned());
                    }
                }
            }
        })?;
        reclaim_watch_frames(&project.folder, api.machines.hubs.home(), &released, &still_kept);
    }

    // Compute next unapproved topological shots for the director loop.
    let next_topological_shots: Vec<String> = timeline
        .schedule()
        .map(|s| {
            s.order
                .into_iter()
                .filter(|id| {
                    timeline
                        .shot(id)
                        .is_some_and(|sh| sh.approved_take_id.is_none())
                })
                .collect()
        })
        .unwrap_or_default();

    let output = json!({
        "accepted": true,
        "shot_id": canonical_shot_id,
        "take_id": resolved_take_id,
        "ledger_revision": merge.revision,
        "skipped_locked_fields": merge.skipped_locked_fields,
        "attached_anchors": attached_anchors,
        "warnings": anchor_warnings,
        "next_topological_shots": next_topological_shots,
    });
    let edit_tag = format!("director:accept:{canonical_shot_id}:{resolved_take_id}");
    Ok((
        Did {
            output: output.to_string(),
            said: format!("Accepted shot `{canonical_shot_id}` & updated continuity"),
            ..Did::default()
        },
        edit_tag,
    ))
}

// ============================================================================
// Tool 4: `extract_subject_anchor` (Unified `SubjectExtractor` + Acyclic Attachment)
// ============================================================================

pub(super) struct ExtractAnchorParams {
    pub name: Option<String>,
    pub shot_id: String,
    pub take_id: Option<String>,
    pub subject: String,
    pub at_s: Option<f64>,
    pub from_s: Option<f64>,
    pub until_s: Option<f64>,
    pub key: String,
    pub target_shot_ids: Vec<String>,
    pub clean_background: bool,
}

pub(super) async fn execute_extract_subject_anchor(
    api: &Arc<Api>,
    project: &Arc<Project>,
    chat_box: Option<&str>,
    on: Vec<On>,
    hub: String,
    params: ExtractAnchorParams,
) -> Result<(Did, String, Option<u64>), Error> {
    let (box_name, mut timeline) =
        resolve_video_box_name(project, params.name.as_deref(), chat_box)?;
    let source_shot = video_timeline::resolve_target_shot(&timeline, &params.shot_id)
        .ok_or_else(|| wrong(format!("Timeline on `{box_name}` has no shot `{}`.", params.shot_id)))?;
    let from_shot_id = source_shot.id.clone();
    let at = if let Some(at_s) = params.at_s {
        AnchorTime::Seconds { at_s }
    } else {
        AnchorTime::Auto {
            from_s: params.from_s,
            until_s: params.until_s,
        }
    };
    let (mode, role) = if params.clean_background {
        (
            AnchorMode::CleanBackground {
                description: params.subject.clone(),
            },
            AnchorRole::ReturnsSetting,
        )
    } else {
        (
            AnchorMode::SubjectCutout {
                subject: params.subject.clone(),
            },
            AnchorRole::ReturnsSubject,
        )
    };
    let mut anchor = ShotAnchor {
        key: params.key.clone(),
        from_shot: from_shot_id.clone(),
        take_id: params.take_id.clone(),
        at,
        mode,
        role,
        description: params.subject.clone(),
        resolved_sha256: None,
        resolved_from_video_sha256: None,
        added_by: if chat_box.is_some() {
            AnchorAuthor::Qwen4
        } else {
            AnchorAuthor::User
        },
    };

    // Validate acyclicity BEFORE spending GPU time on SubjectExtractor!
    let mut preview_tl = timeline.clone();
    let mut target_indices = Vec::new();
    for target_id in &params.target_shot_ids {
        let idx = preview_tl
            .shots
            .iter()
            .position(|s| name_key(&s.id) == name_key(target_id))
            .ok_or_else(|| wrong(format!("Unknown target shot `{target_id}`.")))?;
        preview_tl.shots[idx]
            .refs
            .retain(|r| !matches!(r, ShotRef::ShotAnchor(a) if name_key(&a.key) == name_key(&anchor.key)));
        preview_tl.shots[idx].refs.push(ShotRef::ShotAnchor(anchor.clone()));
        target_indices.push(idx);
    }
    preview_tl.schedule().map_err(|cycle| {
        wrong(format!(
            "Attaching anchor `{}` would create a cycle: {}.",
            anchor.key,
            cycle.cycle_shots.join(" -> ")
        ))
    })?;

    let lock = project.folder.lock()?;
    let resolved = anchors::materialize_cutout_anchor(
        api,
        project,
        api.machines.hubs.home(),
        &timeline,
        &lock,
        &anchor,
        on,
        hub,
        None,
    )
    .await?;

    anchor.resolved_sha256 = Some(resolved.sha256.clone());
    anchor.resolved_from_video_sha256 = Some(resolved.from_video_sha256.clone());

    for idx in target_indices {
        timeline.shots[idx]
            .refs
            .retain(|r| !matches!(r, ShotRef::ShotAnchor(a) if name_key(&a.key) == name_key(&anchor.key)));
        timeline.shots[idx].refs.push(ShotRef::ShotAnchor(anchor.clone()));
    }
    if let Some(ledger) = &mut timeline.continuity {
        for entity in &mut ledger.entities {
            if name_key(&entity.id) == name_key(&anchor.key)
                || name_key(&entity.name) == name_key(&anchor.key)
            {
                entity.best_anchor_key = Some(anchor.key.clone());
            }
        }
    }
    timeline.validate().map_err(|e| wrong(e.to_string()))?;
    persist_v2_timeline(&project.folder, &box_name, &timeline)?;

    let output = json!({
        "extracted": true,
        "key": anchor.key,
        "from_shot": from_shot_id,
        "resolved_sha256": resolved.sha256,
        "resolved_from_video_sha256": resolved.from_video_sha256,
        "attached_to": params.target_shot_ids,
    });
    let edit_tag = format!("director:anchor:{from_shot_id}:{}", anchor.key);
    Ok((
        Did {
            output: output.to_string(),
            said: format!("Extracted anchor `{}` from `{from_shot_id}`", anchor.key),
            files: vec![Looked {
                name: anchor.key.clone(),
                kind: "image".into(),
                sha256: resolved.sha256,
            }],
            ..Did::default()
        },
        edit_tag,
        resolved.actual_usd_micros,
    ))
}

// ============================================================================
// Tool 5: `update_continuity_ledger`
// ============================================================================

pub(super) fn execute_update_continuity_ledger(
    project: &Project,
    explicit_name: Option<&str>,
    chat_box: Option<&str>,
    patch: ContinuityPatch,
) -> Result<(Did, String), Error> {
    let (box_name, mut timeline) =
        resolve_video_box_name(project, explicit_name, chat_box)?;
    let author = if chat_box.is_some() {
        EntrySource::VlmObserved
    } else {
        EntrySource::UserEdited
    };
    let ledger = timeline
        .continuity
        .get_or_insert_with(ContinuityLedger::default);
    let merge = ledger.apply_patch(patch, author);
    let issues = timeline.validate_detailed();
    if let Some(first) = issues.into_iter().next() {
        return Err(wrong(format!(
            "Invalid ContinuityLedger update at `{}`: {}",
            first.path, first.message
        )));
    }
    persist_v2_timeline(&project.folder, &box_name, &timeline)?;
    let output = json!({
        "revision": merge.revision,
        "changed": merge.changed,
        "skipped_locked_fields": merge.skipped_locked_fields,
        "warnings": merge.warnings,
    });
    let edit_tag = format!("director:continuity:{box_name}:r{}", merge.revision);
    Ok((
        Did {
            output: output.to_string(),
            said: format!("Updated continuity ledger on {box_name} (rev {})", merge.revision),
            ..Did::default()
        },
        edit_tag,
    ))
}

/// Write a canonical v2 `Timeline` back to `asset_name`'s `video_timeline` field.
fn persist_v2_timeline(
    folder: &Folder,
    asset_name: &str,
    timeline: &Timeline,
) -> Result<(), Error> {
    if timeline.version != TIMELINE_V2 {
        return Err(wrong("Only canonical v2 video_timeline can be written by director tools."));
    }
    let serialized = serde_json::to_value(timeline)
        .map_err(|e| Error::new(Kind::Internal, "timeline_serialize", e.to_string()))?;
    folder.edit(|written| {
        let held = written.get_mut(asset_name)?;
        held.set(VIDEO_TIMELINE, serialized);
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::project::chat::{self, Did, Looked, Turn, WatchMeta};
    use api::calcifer::project::Called;

    #[test]
    fn director_budget_enforces_retries_session_cap_spend_cap_pause_and_cancel_across_restart() {
        let grant = DirectorGrant {
            max_retries_per_shot: 2, // max 3 total attempts per shot
            max_session_renders: 5,
            max_anchor_extractions: 2,
            max_usd_micros: Some(1_000_000), // $1.00 ceiling
            shot_ids: vec!["seg1".into(), "seg2".into()],
        };
        let mut budget = DirectorBudget::from_grant(&grant);
        assert_eq!(budget.max_attempts_per_shot(), 3);
        assert_eq!(budget.turn_call_cap(), 50);

        // Unauthorized shot rejected with zero counter mutation.
        let err = budget
            .check_render(&["seg3".into()], 100_000)
            .unwrap_err();
        assert!(matches!(err, BudgetRefusal::ShotNotAuthorized { .. }));
        assert_eq!(budget.total_renders, 0);

        // Attempts 1, 2, 3 succeed on seg1 ($0.20 each = $0.60 total).
        for attempt in 1..=3 {
            budget.check_render(&["seg1".into()], 200_000).unwrap();
            budget.record_render(&["seg1".into()], 200_000);
            assert_eq!(budget.attempts_for("seg1"), attempt);
        }
        // Attempt 4 on seg1 refused deterministically (per-shot retry limit reached).
        let retry_err = budget
            .check_render(&["seg1".into()], 200_000)
            .unwrap_err();
        assert_eq!(retry_err.status(), "budget_exhausted");
        assert_eq!(retry_err.reason(), "per_shot_retry_limit_reached");

        // Simulated Calcifer restart: serde round-trip preserves exact attempt & spend counters!
        let persisted = serde_json::to_string(&budget).unwrap();
        let mut restored: DirectorBudget = serde_json::from_str(&persisted).unwrap();
        assert_eq!(restored, budget);
        assert!(restored.check_render(&["seg1".into()], 100_000).is_err());

        // Spend cap check on seg2: $0.60 spent + $0.50 estimated > $1.00 cap -> refused!
        let spend_err = restored
            .check_render(&["seg2".into()], 500_000)
            .unwrap_err();
        assert_eq!(spend_err.reason(), "spend_cap_reached");

        // $0.20 fits inside $1.00 cap and session cap (4/5 used), then 5/5 used, then 6th fails!
        restored.check_render(&["seg2".into()], 200_000).unwrap();
        restored.record_render(&["seg2".into()], 200_000);
        restored.check_render(&["seg2".into()], 200_000).unwrap();
        restored.record_render(&["seg2".into()], 200_000);
        assert_eq!(restored.remaining_session_renders(), 0);
        let sess_err = restored.check_render(&["seg2".into()], 0).unwrap_err();
        assert_eq!(sess_err.reason(), "session_budget_reached");

        // Extraction cap enforced independently (2 max).
        restored.max_usd_micros = None;
        restored.check_extraction(0).unwrap();
        restored.record_extraction(0);
        restored.check_extraction(0).unwrap();
        restored.record_extraction(0);
        assert_eq!(
            restored.check_extraction(0).unwrap_err().reason(),
            "extraction_budget_reached"
        );

        // Pause and instant cancel guardrails override everything cleanly.
        let mut live = DirectorBudget::from_grant(&DirectorGrant {
            max_retries_per_shot: 2,
            max_session_renders: 12,
            max_anchor_extractions: 6,
            max_usd_micros: None,
            shot_ids: vec![],
        });
        assert_eq!(live.turn_call_cap(), 72);
        live.pause();
        assert_eq!(live.check_render(&["seg1".into()], 0).unwrap_err().reason(), "paused_by_user");
        live.cancel();
        assert_eq!(live.check_render(&["seg1".into()], 0).unwrap_err().reason(), "canceled_by_user");
        assert!(live.to_progress().pause_after_current);
    }

    #[test]
    fn vision_context_compaction_caps_live_images_at_12_across_5_shots_x_3_attempts_x_8_frames() {
        let mut turns: Vec<Turn> = Vec::new();
        let mut call_seq = 0usize;
        for shot_i in 1..=5 {
            let shot_id = format!("seg_{shot_i}");
            for attempt in 1..=3 {
                call_seq += 1;
                let call_id = format!("call_{call_seq}");
                let take_id = format!("tk_{shot_i}_{attempt}");
                let files: Vec<Looked> = (0..8)
                    .map(|f| Looked {
                        name: format!("frame_{f}"),
                        kind: "image".into(),
                        sha256: format!("sha256:{:064x}", call_seq * 100 + f),
                    })
                    .collect();
                let did = Did {
                    output: format!("Watched {shot_id} attempt {attempt}"),
                    said: format!("Watched {shot_id}"),
                    files,
                    watch_meta: Some(WatchMeta {
                        shot_id: shot_id.clone(),
                        take_id,
                        attempt,
                        frame_count: 8,
                        timestamps_s: vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.9],
                        compared_take_id: None,
                        compacted_reason: if shot_i < 5 { Some("accepted".into()) } else { None },
                    }),
                    ..Did::default()
                };
                let mut turn = Turn::default();
                turn.calls.push(Called {
                    id: call_id.clone(),
                    name: "watch_shot".into(),
                    arguments: "{}".into(),
                    own: true,
                    did: String::new(),
                    failed: false,
                });
                turn.did.insert(call_id, did);
                turns.push(turn);
            }
        }

        let turn_refs: Vec<&Turn> = turns.iter().collect();
        let compacted = chat::compute_watch_compaction(&turn_refs);

        let mut total_live_images = 0usize;
        let mut compacted_stub_count = 0usize;
        for (ti, turn) in turns.iter().enumerate() {
            for call in &turn.calls {
                let did = &turn.did[&call.id];
                let reason = compacted.get(&(ti, call.id.clone())).map(String::as_str);
                let wire = did.text_with_compaction(reason);
                if let Some(refs) = wire.get("references").and_then(Value::as_array) {
                    total_live_images += refs.len();
                } else {
                    let s = wire.as_str().unwrap_or_default();
                    assert!(s.contains("[Watched frames compacted:"), "{s}");
                    compacted_stub_count += 1;
                }
            }
        }
        // Only the very latest unaccepted attempt (seg_5 attempt 3 = 8 frames) remains live!
        assert_eq!(total_live_images, 8);
        assert!(total_live_images <= MAX_LIVE_WATCH_IMAGES);
        assert_eq!(compacted_stub_count, 14);

        // Accepted turns (seg_1..seg_4) release all watched PNG digests from `Turn::kept()`.
        for accepted_turn in &turns[..12] {
            assert_eq!(accepted_turn.kept().count(), 0);
        }
        // Unaccepted active turn still keeps its frame digests until accepted.
        assert_eq!(turns[14].kept().count(), 8);
    }

    #[test]
    fn default_watch_timestamps_cover_start_middle_and_final_frame() {
        let short = default_watch_timestamps(6.0, None);
        assert_eq!(short.len(), 6);
        assert_eq!(short[0], 0.0);
        assert!((short[5] - 5.9).abs() < 1e-6);

        let long = default_watch_timestamps(12.0, None);
        assert_eq!(long.len(), 8);
        assert_eq!(long[0], 0.0);
        assert!((long[7] - 11.9).abs() < 1e-6);
    }

    #[test]
    fn director_budget_reconciles_spend_and_preserves_render_on_across_restart() {
        let mut budget = DirectorBudget::from_grant(&DirectorGrant {
            max_retries_per_shot: 2,
            max_session_renders: 6,
            max_anchor_extractions: 4,
            max_usd_micros: Some(500_000),
            shot_ids: vec![],
        });
        budget.render_on = vec![On::Machine("gpu-pod-1".into())];
        budget.check_render(&["seg1".into()], 150_000).unwrap();
        budget.record_render(&["seg1".into()], 150_000);
        assert_eq!(budget.spent_usd_micros, 150_000);
        // Metered reconciliation replaces estimate with actual metered cost (e.g. $0.08).
        budget.reconcile_spend(150_000, 80_000);
        assert_eq!(budget.spent_usd_micros, 80_000);
        // Extraction cache hit reconciles $0.03 estimate down to $0.00.
        budget.check_extraction(30_000).unwrap();
        budget.record_extraction(30_000);
        budget.reconcile_spend(30_000, 0);
        assert_eq!(budget.spent_usd_micros, 80_000);
        // Round-trip preserves render_on and reconciled spend.
        let raw = serde_json::to_string(&budget).unwrap();
        let restored: DirectorBudget = serde_json::from_str(&raw).unwrap();
        assert_eq!(restored.render_on, vec![On::Machine("gpu-pod-1".into())]);
        assert_eq!(restored.spent_usd_micros, 80_000);
    }

    #[test]
    fn accept_shot_forces_qwen4_author_on_suggested_anchors_from_chat() {
        super::super::plain_tests::deep(async {
            let root = tempfile::tempdir().unwrap();
            let (api, project) = super::super::chat_tests::chat_in(root.path(), json!({})).await;
            let sha = format!("sha256:{}", "a".repeat(64));
            let digest = format!("sha256:{}", "b".repeat(64));
            project
                .folder
                .update_lock(|lock| {
                    lock.away(&sha, "rental", 1024, "seg1.mp4", false);
                })
                .unwrap();
            let tl = json!({
                "version": 2,
                "fps": { "num": 24, "den": 1 },
                "frames": 240,
                "shots": [
                    {
                        "id": "seg1",
                        "frames": 120,
                        "prompt": "Master bar shot",
                        "take": {
                            "take_id": "tk_1",
                            "video_sha256": sha,
                            "model_frames": 120,
                            "input_digest": digest
                        }
                    },
                    { "id": "seg2", "frames": 120, "prompt": "Close-up inside <bar_layout>" }
                ],
                "clips": [
                    { "id": "c1", "shot_id": "seg1", "track": "V1", "at": 0, "in": 0, "out": 120 },
                    { "id": "c2", "shot_id": "seg2", "track": "V1", "at": 120, "in": 0, "out": 120 }
                ]
            });
            super::super::chat_tests::make(
                &api,
                &project,
                json!({"name": "Movie", "exact": true, "kind": "video", "fields": {VIDEO_TIMELINE: tl}}),
            )
            .await;

            // Qwen-4 attempts to stamp `added_by: User` on a suggested anchor; server MUST force `Qwen4`.
            let watched = BTreeSet::from([(name_key("seg1"), "tk_1".to_owned())]);
            let params = AcceptShotParams {
                name: Some("Movie".into()),
                shot_id: "seg1".into(),
                take_id: Some("tk_1".into()),
                critique_summary: "Sharp lighting and blocking.".into(),
                continuity_updates: AcceptContinuityUpdates {
                    patch: ContinuityPatch::default(),
                    suggested_anchors: vec![SuggestedAnchorInput {
                        target_shot_id: "seg2".into(),
                        anchor: ShotAnchor {
                            key: "bar_layout".into(),
                            from_shot: "seg1".into(),
                            take_id: None,
                            at: AnchorTime::Last,
                            mode: AnchorMode::Frame,
                            role: AnchorRole::WorldState,
                            description: "Bar counter".into(),
                            resolved_sha256: None,
                            resolved_from_video_sha256: None,
                            added_by: AnchorAuthor::User,
                        },
                    }],
                },
            };
            execute_accept_shot(&api, &project, Some("chat"), Some(&watched), params).unwrap();
            let (_, updated) = resolve_video_box_name(&project, Some("Movie"), None).unwrap();
            let attached = updated
                .shot("seg2")
                .unwrap()
                .refs
                .iter()
                .find_map(|r| match r {
                    ShotRef::ShotAnchor(a) if a.key == "bar_layout" => Some(a),
                    _ => None,
                })
                .expect("suggested anchor attached");
            assert_eq!(
                attached.added_by,
                AnchorAuthor::Qwen4,
                "chat-suggested anchors must always be stamped added_by = Qwen4"
            );
            api.down().await.unwrap();
        });
    }
}
