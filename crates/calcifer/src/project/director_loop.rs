//! Autonomous Render -> Watch -> Diagnose -> Revise/Accept Director Loop (`cl-1848` Part 2).
//!
//! Strictly scoped to a single video box's Director Chat (`director_chat.rs`), keyed by immutable
//! `Boxed.id`, persisted in `project.db` (`director_loop` table), and NEVER active in ordinary
//! canvas chat boxes.
//!
//! Safety & accounting invariants:
//! - Never begins by itself: Director Chat may only store a pending proposal (`propose_director_loop`);
//!   starting requires an explicit user HTTP approval (`POST .../director/loop/start` with
//!   `Idempotency-Key`).
//! - Never rents (`allow_rent: false`): every quote, VLM call, shot render, and cutout targets only
//!   already-ready machines; if none is ready, stops cleanly with `NO_READY_MACHINE_MSG`.
//! - Persisted USD & render budget enforced before EVERY `render_shot` and EVERY cutout across
//!   restarts, metering the ACTUAL dispatched `run_id` from Calcifer's `RunJournal` (including
//!   failed and stopped runs).
//! - Permission strictly scoped to one `box_id` and non-empty `allowed_shots`; any new user message
//!   immediately revokes any active, pausing, paused, or proposed grant.
//! - Every rendered take is preserved in `Asset.films` (never deleted or overwritten), and every
//!   timeline/continuity edit shares a single message-scoped Undo tag (`history::as_director`) while
//!   honoring user-authored/locked continuity notes.
//! - Real pixel inspection (`watch_shot` via `extract_watch_frames_png` stored strictly inside
//!   `private_io::cache(..., "watch")`) is required before any retry or `accept_shot`, and retries
//!   require a concrete plain-English diagnosis; hitting retry/budget limit surfaces side-by-side
//!   `candidate_films` and asks the user which take they want.
//! - Encrypted projects leave ZERO extracted frames, cutouts, or notes outside the project folder.
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    path::PathBuf,
    sync::{
        Arc, LazyLock, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use api::{
    calcifer::{
        MachineKind, MachineState, On, Status as RunStatus,
        goes::FINDER,
        project::{
            Called, DirectorLoopCandidateFilm, DirectorLoopMachine, DirectorLoopResume, DirectorLoopShot,
            DirectorLoopStart, DirectorLoopStatus, DirectorLoopToggled, DirectorLoopView, Runs,
            TimelineSyncCursor,
        },
    },
    error::{Error, Kind},
    ids::RunId,
    machine::Priority,
};
use futures_util::FutureExt as _;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use strassen_media::timeline::{
    FrameSelector, Shot, ShotRef, TIMELINE_V2, Timeline, WatchFrameCrop,
    analyze_audio_diagnostics, extract_watch_frames_png, name_key,
};
use tokio::sync::{oneshot, watch};

use super::{
    Doc, Project,
    chat::{Did, Turn},
    chat_asked::{self, Asked},
    cutouts,
    db::DirectorTurnRow,
    director_chat::{
        self, DirectorModel, DirectorModelReply, DirectorModelRequest, DirectorTurnRecord,
    },
    director_compare, director_sync,
    fit, folder::{Folder, Lock, MadeFor, Version},
    format::VIDEO_TIMELINE,
    functions, host::Host,
    history, keyed, new_key, now_ms, timeline_edit, vault, video_timeline,
};
use crate::{
    api::Api,
    compute_machine::BoxFuture,
    enhance::Place,
    placement,
    store::{RunFilter, RunJournal as _},
    vlm,
};

pub(super) const PROPOSE_LOOP_TOOL: &str = "propose_director_loop";
pub(super) const RENDER_SHOT_TOOL: &str = "render_shot";
pub(super) const WATCH_SHOT_TOOL: &str = "watch_shot";
pub(super) const ACCEPT_SHOT_TOOL: &str = "accept_shot";
pub(super) const EXTRACT_ANCHOR_TOOL: &str = "extract_subject_anchor";

/// Exact message shown when no ready GPU machine is available (the loop never rents).
pub(super) const NO_READY_MACHINE_MSG: &str =
    "No ready GPU machine is available; the director loop does not rent machines.";

/// Its machine went while it worked. Go on looks for one again.
const ITS_MACHINE_IS_GONE: &str = "The loop's machine isn't ready any more. Go on looks for one that is, and starts none by itself.";

/// Hard ceiling on renders allowed in any single approved loop.
pub(super) const MAX_LOOP_RENDERS: u32 = 30;
/// Hard ceiling on retries after initial attempt per shot.
pub(super) const MAX_LOOP_RETRIES_PER_SHOT: u32 = 10;
/// Default retries per shot when omitted in proposal.
pub(super) const DEFAULT_RETRIES_PER_SHOT: u32 = 2;
/// Longest-edge cap (px) for `watch_shot` frames sent to Qwen-4.
pub(super) const WATCH_FRAME_MAX_EDGE: u32 = 768;
/// Default watch frame sample counts.
pub(super) const WATCH_DEFAULT_SAMPLES_SHORT: usize = 6;
pub(super) const WATCH_DEFAULT_SAMPLES_LONG: usize = 8;
/// Maximum live `watch_shot` images kept in model history at once.
pub(super) const MAX_LIVE_WATCH_IMAGES: usize = 12;
/// Fallback per-cutout estimate ($0.03) when rental hourly rate is unknown.
pub(super) const DEFAULT_CUTOUT_ESTIMATE_USD_MICROS: u64 = 30_000;
/// Fallback per-Qwen-4 check estimate ($0.02) when rental hourly rate is unknown.
pub(super) const DEFAULT_VLM_TURN_ESTIMATE_USD_MICROS: u64 = 20_000;
/// Duration assumptions (seconds) used when no historical timing exists for cutout / VLM runs.
const DEFAULT_CUTOUT_ESTIMATE_SECS: f64 = 18.0;
const DEFAULT_VLM_TURN_ESTIMATE_SECS: f64 = 12.0;
/// Minimum non-whitespace character count for a retry diagnosis reason.
const MIN_DIAGNOSIS_CHARS: usize = 8;

/// Callback invoked the instant a GPU or VLM run is dispatched (before awaiting completion) so
/// `in_flight_run_id` is durably persisted into SQLite `director_loop` for crash/error metering.
pub(super) type OnRunBegan = Arc<dyn Fn(&str) + Send + Sync>;

fn config_key(box_id: &str) -> String {
    format!("cfg:{box_id}")
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct DirectorLoopConfig {
    #[serde(default)]
    enabled: bool,
}

/// Whether the per-video opt-in Autonomous Director Loop toggle is enabled (default `false`).
pub(super) fn is_loop_enabled(project: &Project, box_id: &str) -> Result<bool, Error> {
    let Some(raw) = project.folder.director_loop(&config_key(box_id))? else {
        return Ok(false);
    };
    let cfg: DirectorLoopConfig = serde_json::from_str(&raw).unwrap_or_default();
    Ok(cfg.enabled)
}

/// Persist the per-video opt-in Autonomous Director Loop toggle in SQLite `director_loop`.
pub(super) fn set_loop_enabled(project: &Project, box_id: &str, enabled: bool) -> Result<(), Error> {
    let encoded = serde_json::to_string(&DirectorLoopConfig { enabled })
        .map_err(|e| Error::internal("director_loop_cfg_encode", e.to_string()))?;
    project.folder.save_director_loop(&config_key(box_id), &encoded)
}

/// Toggle per-video opt-in Autonomous Director Loop (`POST .../director/loop/toggle`).
/// Turning it OFF immediately stops any active/paused/proposed loop on that video box.
pub(super) async fn toggle_loop(
    api: &Arc<Api>,
    project: &Arc<Project>,
    box_name: &str,
    enabled: bool,
) -> Result<DirectorLoopToggled, Error> {
    let (box_id, live_name) = {
        let _access = vault::admit_root(&project.root).await?;
        project.require_view()?;
        let (box_id, live_name, _) = director_chat::resolve_video_box(project, box_name)?;
        (box_id, live_name)
    };
    if !enabled {
        let _ = stop_loop(api, project, &box_id).await?;
    }
    let _access = vault::admit_root(&project.root).await?;
    project.require_view()?;
    set_loop_enabled(project, &box_id, enabled)?;
    let loop_state = if enabled {
        read_view(api, project, &box_id, &live_name)?
    } else {
        None
    };
    let reply = DirectorLoopToggled {
        box_id,
        loop_enabled: enabled,
        loop_state,
    };
    keyed::answering(axum::http::StatusCode::OK, &reply);
    crate::events::project_changed(&project.folder.dir);
    Ok(reply)
}

/// Changes the state as it's kept, which outlives this Cozy.
fn persisted(project: &Project, box_id: &str, change: impl FnOnce(&mut DirectorLoopState)) {
    if let Ok(Some(raw)) = project.folder.director_loop(box_id)
        && let Ok(mut state) = serde_json::from_str::<DirectorLoopState>(&raw)
    {
        change(&mut state);
        let _ = save_state(project, &state);
    }
}

/// Persist `in_flight_run_id` into SQLite `director_loop` immediately upon dispatch so crash
/// recovery and post-dispatch error paths meter the exact `RunJournal` run.
pub(super) fn persist_in_flight_run_id(project: &Project, box_id: &str, run_id: &str) {
    persisted(project, box_id, |state| state.in_flight_run_id = Some(run_id.to_owned()));
}

fn make_run_began_tracker(
    project: &Arc<Project>,
    box_id: &str,
) -> (Arc<Mutex<Option<String>>>, OnRunBegan) {
    let captured: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let cap_cb = captured.clone();
    let proj_cb = project.clone();
    let box_cb = box_id.to_owned();
    let cb: OnRunBegan = Arc::new(move |rid: &str| {
        *cap_cb
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(rid.to_owned());
        persist_in_flight_run_id(&proj_cb, &box_cb, rid);
    });
    (captured, cb)
}

const AUTONOMOUS_LOOP_RUBRIC: &str = "\
You are running an APPROVED Autonomous Director Loop for this single video box.\n\
Follow these strict rules:\n\
1. Work ONLY on the approved shots in topological order (upstream shots before dependent shots).\n\
2. Call `render_shot` to render one shot at a time. Never attempt to render shots outside the approved list.\n\
3. After EVERY `render_shot`, immediately call `watch_shot` on that rendered film to inspect its actual keyframes and audio diagnostics before judging.\n\
4. If the watched film has defects and retries remain, refine the shot prompt/refs via `edit_video_timeline` (never overwriting user-locked continuity fields or manual notes) and call `render_shot` again with a concrete plain-English `reason` diagnosing what was wrong in the watched film.\n\
5. Only call `accept_shot` after calling `watch_shot` on that exact film; include a plain-English summary and any pixel-observed continuity ledger updates. Where the film came with a picture of somebody or something it has to match, judge by the pictures whether it's the same one, never by earlier words, and name every difference in `differs`. Without such a picture say nothing of likeness. If it isn't the same one, don't accept it: render again and say what differs. Accepting ends that shot: a film whose shot you still want to change isn't accepted, it's a try. Change the shot and render it again.\n\
6. If you want to carry a character or background from an already-rendered shot into a downstream shot, use `extract_subject_anchor`, before you render that one. Its prompt has to say what they do there, by the same name as `label`.\n\
7. If the loop pauses, reaches its retry/render/USD budget, or stops, halt immediately and present the rendered takes clearly so the user can decide.";

/// Active in-memory runner handle per `(project, box_id)`.
#[derive(Clone)]
pub(super) struct ActiveDirectorLoop {
    pub proposal_id: String,
    pub cancel: watch::Sender<bool>,
    pub pause: watch::Sender<bool>,
    pub done: watch::Receiver<bool>,
    pub active_run: Arc<Mutex<Option<RunId>>>,
}

impl ActiveDirectorLoop {
    /// Immediately cancel the active GPU run (if any) and the active VLM/loop task.
    pub(super) fn cancel_now(&self, api: &Api) {
        let _ = self.cancel.send(true);
        if let Some(run_id) = self
            .active_run
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
        {
            let _ = api.calcifer.cancel(&run_id);
        }
    }
}

/// A shot's render that the loop asked for.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct InFlightShot {
    pub shot_id: String,
    /// The take it was asked as, by which its film is found.
    pub take: String,
    /// The project's last run before it, and the films that whom it takes over is looked for in: what those searches cost is part of it.
    pub after_run: u64,
    pub searched: BTreeSet<String>,
}

/// Persisted state in SQLite `director_loop(box_id, record)` (`cl-1848`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct DirectorLoopState {
    pub box_id: String,
    pub proposal_id: String,
    pub status: DirectorLoopStatus,
    /// Non-empty explicit shot IDs authorized for this single box.
    pub allowed_shots: Vec<String>,
    #[serde(default)]
    pub shot_labels: BTreeMap<String, Option<String>>,
    pub max_renders: u32,
    #[serde(default)]
    pub renders_used: u32,
    pub max_retries_per_shot: u32,
    #[serde(default)]
    pub attempts_by_shot: BTreeMap<String, u32>,
    #[serde(default)]
    pub hourly_usd_micros: Option<u64>,
    #[serde(default)]
    pub estimated_per_render_usd_micros: Option<u64>,
    #[serde(default)]
    pub estimated_per_cutout_usd_micros: u64,
    #[serde(default)]
    pub estimated_per_vlm_usd_micros: u64,
    #[serde(default)]
    pub is_local_machine: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_machine: Option<String>,
    /// The id of `target_machine`'s rental: a later one can have its name again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_rental: Option<String>,
    #[serde(default)]
    pub target_on: Vec<On>,
    #[serde(default)]
    pub hub: String,
    #[serde(default)]
    pub default_max_usd_micros: Option<u64>,
    #[serde(default)]
    pub max_usd_micros: u64,
    #[serde(default)]
    pub spent_usd_micros: u64,
    /// What the dearest of its renders cost: what the next one is reckoned at where nothing else says.
    #[serde(default)]
    pub dearest_render_usd_micros: u64,
    #[serde(default)]
    pub in_flight_reserved_usd_micros: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub in_flight_run_id: Option<String>,
    /// The shot that's being made: its render goes on by itself if Cozy is closed meanwhile.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub in_flight_shot: Option<InFlightShot>,
    /// Runs whose cost isn't in the sum yet, as they hadn't ended when Cozy looked.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub uncounted_runs: Vec<String>,
    #[serde(default)]
    pub rationale: String,
    #[serde(default)]
    pub status_message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message_undo_tag: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current_shot_id: Option<String>,
    /// Most recently rendered `film_id` per `name_key(shot_id)`.
    #[serde(default)]
    pub latest_film_by_shot: BTreeMap<String, String>,
    /// Plain-English diagnoses recorded per `film_id`.
    #[serde(default)]
    pub diagnoses_by_film: BTreeMap<String, String>,
    /// All rendered `film_id`s per `name_key(shot_id)` in attempt order.
    #[serde(default)]
    pub rendered_films_by_shot: BTreeMap<String, Vec<String>>,
    /// The film that was accepted of each shot, by `name_key(shot_id)`. It counts while the shot plays that film (`fallen_out`).
    #[serde(default)]
    pub accepted_shots: BTreeMap<String, String>,
    /// By `name_key(shot_id)`, the film that a shot plays though the loop neither made nor accepted it last: the person's choice, which stands.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub chosen_films: BTreeMap<String, String>,
    /// Its machine isn't ready any more, and this one is: it waits for the person's click.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub other_machine: Option<DirectorLoopMachine>,
    /// Side-by-side comparison entries surfaced when retry or budget limit is reached.
    #[serde(default)]
    pub candidate_films: Vec<DirectorLoopCandidateFilm>,
}

impl DirectorLoopState {
    fn quoted(&mut self, quote: ReadyMachineQuote, renders: u32) {
        self.default_max_usd_micros = sum_for(&quote, renders);
        self.hourly_usd_micros = quote.hourly_usd_micros;
        self.estimated_per_render_usd_micros = quote.estimated_per_render_usd_micros;
        self.estimated_per_cutout_usd_micros = quote.estimated_per_cutout_usd_micros;
        self.estimated_per_vlm_usd_micros = quote.estimated_per_vlm_usd_micros;
        self.is_local_machine = quote.is_local_machine;
        self.target_machine = quote.target_machine;
        self.target_rental = quote.target_rental;
        self.target_on = quote.target_on;
    }

    /// `film` was made of `shot_id` by the loop.
    fn made(&mut self, shot_id: &str, film: &str) {
        let films = self.rendered_films_by_shot.entry(name_key(shot_id)).or_default();
        if !films.iter().any(|held| held == film) {
            films.push(film.to_owned());
        }
        self.latest_film_by_shot.insert(name_key(shot_id), film.to_owned());
        self.chosen_films.remove(&name_key(shot_id));
    }

    /// Nothing was sent for `shot_id`: it was no render and no try.
    fn unasked(&mut self, shot_id: &str) {
        self.renders_used = self.renders_used.saturating_sub(1);
        if let Some(tries) = self.attempts_by_shot.get_mut(&name_key(shot_id)) {
            *tries = tries.saturating_sub(1);
        }
    }

    fn nothing_in_flight(&mut self) {
        self.in_flight_reserved_usd_micros = 0;
        self.in_flight_run_id = None;
        self.in_flight_shot = None;
        self.current_shot_id = None;
    }

    pub(super) fn to_view(&self) -> DirectorLoopView {
        let shots = self
            .allowed_shots
            .iter()
            .map(|id| DirectorLoopShot {
                id: id.clone(),
                label: self.shot_labels.get(&name_key(id)).cloned().flatten(),
            })
            .collect();
        DirectorLoopView {
            box_id: self.box_id.clone(),
            proposal_id: self.proposal_id.clone(),
            status: self.status,
            shots,
            max_renders: self.max_renders,
            renders_used: self.renders_used,
            max_retries_per_shot: self.max_retries_per_shot,
            attempts_by_shot: self.attempts_by_shot.clone(),
            estimated_per_render_usd_micros: self.estimated_per_render_usd_micros,
            is_local_machine: self.is_local_machine,
            target_machine: self.target_machine.clone(),
            default_max_usd_micros: self.default_max_usd_micros,
            max_usd_micros: self.max_usd_micros,
            spent_usd_micros: self.spent_usd_micros,
            in_flight_reserved_usd_micros: self.in_flight_reserved_usd_micros,
            rationale: self.rationale.clone(),
            status_message: self.status_message.clone(),
            message_undo_tag: self.message_undo_tag.clone(),
            candidate_films: self.candidate_films.clone(),
            current_shot_id: self.current_shot_id.clone(),
            other_machine: self.other_machine.clone().filter(|_| self.status == DirectorLoopStatus::Paused),
        }
    }

    pub(super) fn max_attempts_per_shot(&self) -> u32 {
        1u32.saturating_add(self.max_retries_per_shot)
    }

    pub(super) fn attempts_for(&self, shot_id: &str) -> u32 {
        self.attempts_by_shot
            .get(&name_key(shot_id))
            .copied()
            .unwrap_or(0)
    }

    pub(super) fn is_shot_allowed(&self, shot_id: &str) -> bool {
        if self.allowed_shots.is_empty() {
            return false;
        }
        let target = name_key(shot_id);
        self.allowed_shots.iter().any(|s| name_key(s) == target)
    }

    /// Whether the sum is used up, or would be by what comes next. What nobody can estimate counts as 0, and goes on until the sum is used up.
    pub(super) fn usd_cap_exceeded(&self, estimated_next_usd_micros: u64) -> bool {
        if self.is_local_machine && self.max_usd_micros == 0 && estimated_next_usd_micros == 0 {
            return false;
        }
        let used = self.spent_usd_micros.saturating_add(self.in_flight_reserved_usd_micros);
        used >= self.max_usd_micros || used.saturating_add(estimated_next_usd_micros) > self.max_usd_micros
    }

    pub(super) fn all_shots_accepted(&self) -> bool {
        !self.allowed_shots.is_empty()
            && self
                .allowed_shots
                .iter()
                .all(|s| self.accepted_shots.contains_key(&name_key(s)))
    }
}

/// Machine readiness & price quote for the autonomous director loop (`allow_rent: false`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ReadyMachineQuote {
    pub target_machine: Option<String>,
    /// The id of `target_machine`'s rental: a later one can have its name again.
    pub target_rental: Option<String>,
    pub target_on: Vec<On>,
    pub is_local_machine: bool,
    /// None: it's free, or nobody here knows its price.
    pub hourly_usd_micros: Option<u64>,
    /// None: nothing here says how long a render takes, or what the machine costs.
    pub estimated_per_render_usd_micros: Option<u64>,
    pub estimated_per_cutout_usd_micros: u64,
    pub estimated_per_vlm_usd_micros: u64,
}

fn estimate_vlm_turn_secs(api: &Api, project: &Project, machine: &str) -> f64 {
    if let Ok(store) = api.calcifer.project_store(&project.id)
        && let Ok((rows, _, _)) = store.runs(&RunFilter { status: Some(RunStatus::Completed), machine: Some(machine.to_owned()), limit: 16, ..Default::default() })
    {
        let mut secs: Vec<f64> = rows
            .into_iter()
            .filter(|r| r.target.contains("qwen4"))
            .filter_map(|r| {
                let dur = r.settled_at_ms? - r.started_at_ms.or(r.accepted_at_ms)?;
                (dur > 0).then_some(dur as f64 / 1000.0)
            })
            .collect();
        if !secs.is_empty() {
            secs.sort_by(|a, b| a.total_cmp(b));
            return secs[secs.len() / 2].clamp(1.0, 300.0);
        }
    }
    let there = api.machines.frame(machine).and_then(|frame| {
        frame.times.as_deref()?.iter().filter(|t| t.function.contains("qwen4")).flat_map(|t| t.runs.iter().rev()).find(|r| r.ms > 0.0).map(|r| (r.ms / 1000.0).clamp(1.0, 300.0))
    });
    there.unwrap_or(DEFAULT_VLM_TURN_ESTIMATE_SECS)
}

fn secs_to_usd_micros(hourly_usd_micros: u64, secs: f64) -> u64 {
    let ms = (secs.max(0.0) * 1000.0).round() as u128;
    ((u128::from(hourly_usd_micros) * ms) / 3_600_000).max(1) as u64
}

/// `ready_machine`, and what a render of one of `allowed_shots` costs there on average, by the estimate that a box's render gets (`fit::shot_ms`).
pub(super) async fn quote_ready_machine_for_box(
    api: &Arc<Api>,
    project: &Project,
    box_name: &str,
    allowed_shots: &[String],
    requested_on: &[On],
) -> Result<ReadyMachineQuote, Error> {
    let mut quote = ready_machine(api, project, requested_on)?;
    if let Some(machine) = quote.target_machine.clone().filter(|_| !quote.is_local_machine)
        && let Some(hourly) = quote.hourly_usd_micros
        && !allowed_shots.is_empty()
    {
        let each = allowed_shots.iter().map(|shot| fit::shot_ms(api, project, box_name, shot, &machine));
        let takes: Option<Vec<u64>> = futures_util::future::join_all(each).await.into_iter().collect();
        quote.estimated_per_render_usd_micros = takes.map(|takes| {
            secs_to_usd_micros(hourly, takes.iter().sum::<u64>() as f64 / takes.len() as f64 / 1000.0)
        });
    }
    Ok(quote)
}

/// What each rental cost an hour when its Hub last said it, by its machine's name, with the rental's own id: a later rental can have the name again. A
/// Hub that's silent for a while makes nothing free.
static PRICES: LazyLock<Mutex<HashMap<String, (Option<String>, u64)>>> = LazyLock::new(Mutex::default);

pub(super) fn costs(machine: &str, rental: Option<String>, usd_micros_per_hour: u64) {
    PRICES.lock().expect("prices lock").insert(machine.to_owned(), (rental, usd_micros_per_hour));
}

fn rental_id(api: &Api, machine: &str) -> Option<String> {
    api.calcifer.store().machine(machine).ok().flatten()?.rental_id
}

fn hourly_of(api: &Api, machine: &str) -> Option<u64> {
    if let Some(rate) = api.machines.hourly(machine).and_then(|rate| u64::try_from(rate).ok()).filter(|rate| *rate > 0) {
        costs(machine, rental_id(api, machine), rate);
        return Some(rate);
    }
    let now = rental_id(api, machine);
    PRICES.lock().expect("prices lock").get(machine).filter(|(rental, _)| rental.is_none() || now.is_none() || *rental == now).map(|(_, rate)| *rate)
}

/// The ready GPU machine that the loop uses. It never orders one.
pub(super) fn ready_machine(api: &Arc<Api>, project: &Project, requested_on: &[On]) -> Result<ReadyMachineQuote, Error> {
    let filtered: Vec<On> = requested_on
        .iter()
        .filter(|on| !matches!(on, On::New(_)))
        .cloned()
        .collect();
    let candidates = match placement::candidates(
        api,
        &placement::Work::named(Some(&project.id), &filtered),
    ) {
        Ok(c) => c.machines,
        Err(_) => Vec::new(),
    };

    let store = api.calcifer.store();
    let mut ready_machines: Vec<(String, bool)> = Vec::new();
    for on in candidates {
        let On::Machine(name) = on else { continue };
        let Ok(Some(row)) = store.machine(&name) else {
            continue;
        };
        if row.state != MachineState::Ready {
            continue;
        }
        if api.machines.gone(&name).is_some() {
            continue;
        }
        let is_local = name == "local" || row.kind == MachineKind::Local;
        if is_local {
            if !platform::Os::CURRENT.local_inference() {
                continue;
            }
            if api.machines.frame(&name).is_none_or(|frame| {
                frame.gpus.is_empty()
                    || frame.gpus.iter().all(|g| !g.out_of_service.is_empty())
            }) {
                continue;
            }
        }
        // Another computer of one's own costs nothing either.
        ready_machines.push((name, row.kind != MachineKind::Rental));
    }

    let Some((chosen, is_local_machine)) = ready_machines.into_iter().next() else {
        return Ok(ReadyMachineQuote {
            target_machine: None,
            target_rental: None,
            target_on: Vec::new(),
            is_local_machine: false,
            hourly_usd_micros: None,
            estimated_per_render_usd_micros: None,
            estimated_per_cutout_usd_micros: DEFAULT_CUTOUT_ESTIMATE_USD_MICROS,
            estimated_per_vlm_usd_micros: DEFAULT_VLM_TURN_ESTIMATE_USD_MICROS,
        });
    };

    if is_local_machine {
        return Ok(ReadyMachineQuote {
            target_machine: Some(chosen.clone()),
            target_rental: None,
            target_on: vec![On::Machine(chosen)],
            is_local_machine: true,
            hourly_usd_micros: None,
            estimated_per_render_usd_micros: Some(0),
            estimated_per_cutout_usd_micros: 0,
            estimated_per_vlm_usd_micros: 0,
        });
    }

    let hourly = hourly_of(api, &chosen);
    let (per_cutout, per_vlm) = match hourly {
        Some(hourly) => (
            secs_to_usd_micros(hourly, DEFAULT_CUTOUT_ESTIMATE_SECS),
            secs_to_usd_micros(hourly, estimate_vlm_turn_secs(api, project, &chosen)),
        ),
        None => (DEFAULT_CUTOUT_ESTIMATE_USD_MICROS, DEFAULT_VLM_TURN_ESTIMATE_USD_MICROS),
    };
    Ok(ReadyMachineQuote {
        target_rental: rental_id(api, &chosen),
        target_machine: Some(chosen.clone()),
        target_on: vec![On::Machine(chosen)],
        is_local_machine: false,
        hourly_usd_micros: hourly,
        estimated_per_render_usd_micros: None,
        estimated_per_cutout_usd_micros: per_cutout,
        estimated_per_vlm_usd_micros: per_vlm,
    })
}

/// Refuses a rental whose price nobody here knows: no sum could be kept to there.
fn known_price(quote: &ReadyMachineQuote) -> Result<(), Error> {
    match (&quote.target_machine, quote.hourly_usd_micros) {
        (Some(machine), None) if !quote.is_local_machine => Err(Error::new(
            Kind::Unavailable,
            "director_loop_price_unknown",
            format!("What {machine} costs an hour isn't known here at the moment, so nothing could be kept to a sum. Try again once the Hub answers."),
        )),
        _ => Ok(()),
    }
}

/// What `renders` of them cost by the estimate; none without one: the person says the sum.
fn sum_for(quote: &ReadyMachineQuote, renders: u32) -> Option<u64> {
    quote.estimated_per_render_usd_micros.map(|one| one.saturating_mul(u64::from(renders)))
}

/// Compute actual metered micro-USD cost for a dispatched `run_id` by looking up that EXACT run
/// in Calcifer's `RunJournal` (`project.db` `runs` table), so completed, failed, and stopped runs
/// all count what they truly cost (`0` on local GPU).
pub(super) fn meter_run_usd_micros(
    api: &Api,
    project: &Project,
    run_id: &str,
    fallback_usd_micros: u64,
) -> u64 {
    let Ok(store) = api.calcifer.project_store(&project.id) else {
        return fallback_usd_micros;
    };
    let Ok(Some(row)) = store.run(run_id) else {
        return fallback_usd_micros;
    };
    let Some(machine) = row.machine.as_deref() else {
        return 0;
    };
    if machine == "local" {
        return 0;
    }
    let started = row.started_at_ms.or(row.accepted_at_ms);
    let Some(started_ms) = started else {
        // Never accepted by any remote machine -> $0 billed.
        return 0;
    };
    let settled_ms = row.settled_at_ms.unwrap_or_else(now_ms);
    let dur_ms = (settled_ms - started_ms).max(0) as u64;
    let agreed = row.agreed.and_then(|a| u64::try_from(a.usd_micros_per_hour).ok()).filter(|&r| r > 0);
    let hourly = agreed.or_else(|| hourly_of(api, machine));
    match hourly {
        Some(rate) if dur_ms > 0 => {
            ((u128::from(rate) * u128::from(dur_ms)) / 3_600_000).max(1) as u64
        }
        Some(rate) => (rate / 3600).max(1),
        None => fallback_usd_micros,
    }
}

/// Persist `DirectorLoopState` durably in `project.db` (`director_loop` table).
pub(super) fn save_state(project: &Project, state: &DirectorLoopState) -> Result<(), Error> {
    let encoded = serde_json::to_string(state)
        .map_err(|e| Error::internal("director_loop_encode", e.to_string()))?;
    project.folder.save_director_loop(&state.box_id, &encoded)
}

/// Load persisted `DirectorLoopState` from `project.db`, reconciling any orphaned `Running` or
/// `Pausing` state left behind by a Calcifer restart so spent USD and render counts never reset.
pub(super) fn load_and_reconcile(
    api: &Api,
    project: &Project,
    box_id: &str,
) -> Result<Option<DirectorLoopState>, Error> {
    let Some(raw) = project.folder.director_loop(box_id)? else {
        return Ok(None);
    };
    let mut state: DirectorLoopState = serde_json::from_str(&raw)
        .map_err(|e| Error::internal("director_loop_decode", e.to_string()))?;
    let active = project
        .director_loop_active
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(box_id);
    if active {
        return Ok(Some(state));
    }
    if let (Some(machine), Some(hourly), true) = (&state.target_machine, state.hourly_usd_micros, state.status != DirectorLoopStatus::Proposed) {
        PRICES.lock().expect("prices lock").entry(machine.clone()).or_insert_with(|| (state.target_rental.clone(), hourly));
    }
    let was = state.clone();
    // An answer that nobody waits for any more is of no use; a shot is, and goes on.
    if state.in_flight_shot.is_none()
        && let Some(run) = state.in_flight_run_id.take()
    {
        let _ = RunId::try_from(run.clone()).map(|run| api.calcifer.cancel(&run));
        state.uncounted_runs.push(run);
        state.in_flight_reserved_usd_micros = 0;
    }
    let made = settle_shot(api, project, &mut state)?;
    count_ended(api, project, &mut state);
    if matches!(state.status, DirectorLoopStatus::Running | DirectorLoopStatus::Pausing) {
        state.status = DirectorLoopStatus::Paused;
        state.status_message = match made {
            true => "Cozy was closed before this loop finished. Click Go on to continue or Stop to end.",
            false => "Cozy was closed before this loop finished. The shot it was at is still being made: Go on waits for it, Stop ends it.",
        }
        .to_owned();
    }
    if state != was {
        save_state(project, &state)?;
    }
    Ok(Some(state))
}

/// Whether a render of the box is under way.
fn is_rendering(project: &Project, box_id: &str, name: &str) -> Result<bool, Error> {
    let (walk, key) = (project.folder.walk_now()?, name_key(name));
    Ok(walk.pending.values().any(|sent| sent.box_id == box_id || name_key(&sent.asset) == key)
        || walk.walk.asks.iter().any(|ask| ask.takes.iter().any(|take| name_key(&take.asset) == key)))
}

/// Cozy or the project is being closed. The loop writes nothing any more then: what it was at is kept as it was, and goes on or is counted once it's back.
fn closing(api: &Api, project: &Project) -> bool {
    *api.stop_signal().borrow() || vault::hidden(&project.root)
}

fn closed() -> Error {
    Error::internal("director_loop_closing", "Cozy is closing.")
}

/// Waits until `over`, looking each time the project moves. False: it was stopped meanwhile.
async fn wait_until(api: &Api, project: &Project, cancel: &mut watch::Receiver<bool>, mut over: impl FnMut() -> Result<bool, Error>) -> Result<bool, Error> {
    let (mut edits, mut stops) = (crate::events::edits(), api.stop_signal());
    loop {
        if *cancel.borrow() {
            return Ok(false);
        }
        if closing(api, project) {
            return Err(closed());
        }
        if over()? {
            return Ok(true);
        }
        tokio::select! {
            _ = edits.changed() => {}
            _ = cancel.changed() => {}
            _ = stops.changed() => {}
        }
    }
}

/// Box `name`'s shot `shot_id` as the plan has it now, what it says, and the films it has.
fn shot_now(project: &Project, name: &str, shot_id: &str) -> Result<Option<(Shot, MadeFor, Vec<Version>)>, Error> {
    let (doc, lock) = (Doc::load(&project.folder)?, project.folder.lock()?);
    let Some(i) = doc.find(name) else { return Ok(None) };
    let Some(plan) = doc.assets[i].video_timeline.as_ref().and_then(|raw| video_timeline::parse(raw).ok().flatten()) else { return Ok(None) };
    let (Some(shot), Ok(schedule)) = (plan.shot(shot_id).cloned(), plan.schedule()) else { return Ok(None) };
    let says = video_timeline::shots_now(&plan, &schedule.order, &doc, &lock, &doc.stand(&lock), i, &BTreeSet::new(), None).says.remove(&shot.id);
    let films = lock.asset(&doc.assets[i].name).into_iter().flat_map(|held| held.films_of(&shot.id)).cloned().collect();
    Ok(says.map(|says| (shot, says, films)))
}

/// Whether take `take` of the project is still owed or on its way.
fn is_owed(project: &Project, take: &str) -> Result<bool, Error> {
    let walk = project.folder.walk_now()?;
    Ok(walk.walk.asks.iter().any(|ask| ask.takes.iter().any(|one| one.key == take)) || walk.pending.iter().any(|(key, sent)| sent.job_of(key) == take))
}

/// Whether the shot that the loop asked for last is still being made.
fn goes_on(project: &Project, box_id: &str) -> bool {
    let kept = project.folder.director_loop(box_id).ok().flatten().and_then(|raw| serde_json::from_str::<DirectorLoopState>(&raw).ok());
    kept.and_then(|state| state.in_flight_shot).is_some_and(|shot| is_owed(project, &shot.take).unwrap_or(true))
}

/// The film that take `take` of the box made.
fn film_of_take(project: &Project, box_id: &str, take: &str) -> Result<Option<Version>, Error> {
    let Ok((name, _, _)) = director_chat::current_box_by_id(project, box_id, "") else { return Ok(None) };
    let lock = project.folder.lock()?;
    let films = lock.asset(&name).into_iter().flat_map(|held| &held.films);
    Ok(films.into_iter().find(|film| film.of_shot.as_ref().is_some_and(|of| of.asked == take)).cloned())
}

/// Takes over the shot that was being made as Cozy closed, once its render is over: its film, and all it cost. False: it's still being made.
fn settle_shot(api: &Api, project: &Project, state: &mut DirectorLoopState) -> Result<bool, Error> {
    let Some(shot) = state.in_flight_shot.clone() else { return Ok(true) };
    if is_owed(project, &shot.take)? {
        return Ok(false);
    }
    let film = film_of_take(project, &state.box_id, &shot.take)?;
    let run = film.as_ref().and_then(|film| film.run_id.as_ref()).map(|run| run.as_str().to_owned()).or_else(|| state.in_flight_run_id.clone());
    let sent = run.is_some();
    let cost = run.map_or(0, |run| meter_run_usd_micros(api, project, &run, state.estimated_per_render_usd_micros.unwrap_or(0)));
    let searches = meter_cutout_runs_since(api, project, shot.after_run, &shot.searched, state.estimated_per_cutout_usd_micros);
    state.spent_usd_micros = state.spent_usd_micros.saturating_add(cost).saturating_add(searches);
    state.dearest_render_usd_micros = state.dearest_render_usd_micros.max(cost.saturating_add(searches));
    match film {
        Some(film) => state.made(&shot.shot_id, &film.id),
        None if !sent => state.unasked(&shot.shot_id),
        None => {}
    }
    state.nothing_in_flight();
    Ok(true)
}

/// Adds to the sum what the runs cost that have ended since.
fn count_ended(api: &Api, project: &Project, state: &mut DirectorLoopState) {
    let Ok(store) = api.calcifer.project_store(&project.id) else { return };
    let (going, ended): (Vec<String>, Vec<String>) = std::mem::take(&mut state.uncounted_runs)
        .into_iter()
        .partition(|run| store.run(run).ok().flatten().is_some_and(|row| row.settled_at_ms.is_none()));
    state.uncounted_runs = going;
    for run in ended {
        let cost = meter_run_usd_micros(api, project, &run, state.estimated_per_vlm_usd_micros);
        state.spent_usd_micros = state.spent_usd_micros.saturating_add(cost);
    }
}

/// Box `name` as it's called now, and its loop.
async fn kept(api: &Api, project: &Project, name: &str) -> Result<Option<(String, DirectorLoopState)>, Error> {
    let _access = vault::admit_root(&project.root).await?;
    project.require_view()?;
    let (box_id, name, _) = director_chat::resolve_video_box(project, name)?;
    Ok(load_and_reconcile(api, project, &box_id)?.map(|state| (name, state)))
}

/// Says anew what the loop proposed for box `name` would cost. The project isn't held while that's asked: a silent Hub takes its time.
pub(super) async fn requote(api: &Arc<Api>, project: &Project, name: &str) -> Result<(), Error> {
    let Some((name, asked)) = kept(api, project, name).await?.filter(|(_, state)| state.status == DirectorLoopStatus::Proposed) else { return Ok(()) };
    let quote = quote_ready_machine_for_box(api, project, &name, &asked.allowed_shots, &[]).await?;
    let _access = vault::admit_root(&project.root).await?;
    project.require_view()?;
    if let Some(mut state) = load_and_reconcile(api, project, &asked.box_id)?.filter(|state| *state == asked) {
        let renders = state.max_renders;
        if quote.target_machine.is_some() {
            state.status_message.clear();
        } else if state.status_message.contains(IS_STARTING) && own_is_up(api) {
            state.status_message = format!("{NO_READY_MACHINE_MSG} Start it once one is.");
        }
        state.quoted(quote, renders);
        if state != asked {
            save_state(project, &state)?;
        }
    }
    Ok(())
}

/// Read the current `DirectorLoopView` for `GET .../director`, refreshing live ready-machine
/// estimates while in `Proposed` state and enriching side-by-side candidate film previews.
pub(super) fn read_view(
    api: &Arc<Api>,
    project: &Project,
    box_id: &str,
    box_name: &str,
) -> Result<Option<DirectorLoopView>, Error> {
    let Some(mut state) = load_and_reconcile(api, project, box_id)? else {
        return Ok(None);
    };
    if state.status == DirectorLoopStatus::Proposed {
        if let Ok((_, _, Some(tl))) = director_chat::current_box_by_id(project, box_id, box_name) {
            for id in &state.allowed_shots {
                if let Some(shot) = tl.shot(id) {
                    state.shot_labels.insert(name_key(id), shot.label.clone());
                }
            }
        }
    }
    if !state.candidate_films.is_empty() {
        let live_name = director_chat::current_box_by_id(project, box_id, box_name)
            .map(|(n, _, _)| n)
            .unwrap_or_else(|_| box_name.to_owned());
        enrich_candidate_films(project, &live_name, &mut state.candidate_films);
    }
    Ok(Some(state.to_view()))
}

/// Immediately revoke any proposed, running, pausing, or paused loop grant when the user sends a
/// new Director Chat message (`POST .../director`).
pub(super) async fn revoke_for_new_message(
    api: &Arc<Api>,
    project: &Arc<Project>,
    box_id: &str,
) -> Result<(), Error> {
    let active = project
        .director_loop_active
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(box_id)
        .cloned();
    if let Some(active) = active {
        active.cancel_now(api);
        let mut done = active.done;
        let _ = done.wait_for(|&finished| finished).await;
    }

    let _access = vault::admit_root(&project.root).await?;
    project.require_view()?;
    if let Some(mut state) = load_and_reconcile(api, project, box_id)?
        && matches!(
            state.status,
            DirectorLoopStatus::Proposed
                | DirectorLoopStatus::Running
                | DirectorLoopStatus::Pausing
                | DirectorLoopStatus::Paused
        )
    {
        // Made still from before a restart: it ends too, and is counted once it has.
        if let Some(shot) = &state.in_flight_shot {
            stop_shot(api, project, &shot.take);
        }
        state.current_shot_id = None;
        state.status = DirectorLoopStatus::Stopped;
        state.status_message = "Grant ended by new message.".to_owned();
        save_state(project, &state)?;
    }
    Ok(())
}

fn stop_shot(api: &Arc<Api>, project: &Arc<Project>, take: &str) {
    let _ = super::stop_jobs(api, project, &|_, job| job == take, &|_| "Stopped by user.".to_owned());
}

/// Stop any active loop on `box_id` (canceling active GPU run + active VLM call) and permanently
/// end the grant (`Stopped` — starting again requires a new approval click).
pub(super) async fn stop_loop(
    api: &Arc<Api>,
    project: &Arc<Project>,
    box_id: &str,
) -> Result<bool, Error> {
    let active = project
        .director_loop_active
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(box_id)
        .cloned();
    let had_active = active.is_some();
    if let Some(active) = active {
        active.cancel_now(api);
        let mut done = active.done;
        let _ = done.wait_for(|&finished| finished).await;
    }

    let mut changed = had_active;
    let _access = vault::admit_root(&project.root).await?;
    project.require_view()?;
    if let Some(mut state) = load_and_reconcile(api, project, box_id)?
        && matches!(
            state.status,
            DirectorLoopStatus::Proposed
                | DirectorLoopStatus::Running
                | DirectorLoopStatus::Pausing
                | DirectorLoopStatus::Paused
        )
    {
        // Made still from before a restart: it ends too, and is counted once it has.
        if let Some(shot) = &state.in_flight_shot {
            stop_shot(api, project, &shot.take);
        }
        state.current_shot_id = None;
        state.status = DirectorLoopStatus::Stopped;
        state.status_message =
            "Stopped by user. Starting again requires a new approval.".to_owned();
        save_state(project, &state)?;
        changed = true;
    }
    Ok(changed)
}

// ============================================================================
// Tool Schemas (Proposal tool in Director Chat; Loop tools ONLY inside approved loop)
// ============================================================================

/// Proposal tool exposed to Director Chat turns: stores a pending proposal requiring explicit click.
pub(super) fn propose_tool_schema() -> Value {
    json!({
        "name": PROPOSE_LOOP_TOOL,
        "description": "Propose an autonomous render/watch/revise director loop for specific shots on THIS video node. Does NOT start rendering; stores a pending proposal showing exact shots, max renders, and estimated cost so the user can review and click Start.",
        "parameters": {
            "type": "object",
            "additionalProperties": false,
            "required": ["shot_ids", "rationale"],
            "properties": {
                "shot_ids": {
                    "type": "array",
                    "minItems": 1,
                    "items": { "type": "string" },
                    "description": "Exact shot IDs from this video node's timeline to include in the loop."
                },
                "max_renders": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_LOOP_RENDERS,
                    "description": "Maximum total renders allowed across the loop."
                },
                "max_retries_per_shot": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": MAX_LOOP_RETRIES_PER_SHOT,
                    "description": "Maximum retries per shot after its initial render (default 2)."
                },
                "rationale": {
                    "type": "string",
                    "description": "Plain-English explanation of what the loop will render and check."
                }
            }
        }
    })
}

/// Autonomous execution tools exposed ONLY inside an approved running director loop.
pub(super) fn loop_tool_schemas() -> Vec<Value> {
    let mut tools = functions::read_only_tool_schemas();
    tools.push(timeline_edit::tool_schema());
    tools.push(json!({
        "name": RENDER_SHOT_TOOL,
        "description": "Render one approved shot on this video node into Asset.films. Retrying an already-rendered shot requires calling watch_shot on its latest film first and passing a plain-English `reason` explaining what was wrong.",
        "parameters": {
            "type": "object",
            "additionalProperties": false,
            "required": ["shot_id"],
            "properties": {
                "shot_id": { "type": "string", "description": "Shot ID from the approved shot list." },
                "reason": { "type": "string", "description": "Required when retrying a shot: concrete plain-English diagnosis of what was wrong in the watched film." }
            }
        }
    }));
    tools.push(json!({
        "name": WATCH_SHOT_TOOL,
        "description": "Extract real keyframes and audio diagnostics from a rendered shot film in Asset.films so you can visually inspect the footage before retrying or accepting.",
        "parameters": {
            "type": "object",
            "additionalProperties": false,
            "required": ["shot_id"],
            "properties": {
                "shot_id": { "type": "string", "description": "Shot ID whose rendered film to inspect." },
                "film_id": { "type": "string", "description": "Optional specific film ID from Asset.films (defaults to the latest film for this shot)." },
                "sample_count": { "type": "integer", "minimum": 2, "maximum": MAX_LIVE_WATCH_IMAGES },
                "timestamps_s": { "type": "array", "items": { "type": "number" } },
                "crop": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["x", "y", "width", "height"],
                    "properties": {
                        "x": { "type": "integer", "minimum": 0, "maximum": 1000 },
                        "y": { "type": "integer", "minimum": 0, "maximum": 1000 },
                        "width": { "type": "integer", "minimum": 50, "maximum": 1000 },
                        "height": { "type": "integer", "minimum": 50, "maximum": 1000 }
                    }
                },
                "include_audio_meta": { "type": "boolean" }
            }
        }
    }));
    tools.push(json!({
        "name": ACCEPT_SHOT_TOOL,
        "description": "Accept a watched film for an approved shot, promoting it as the active film in Asset.films (keeping all other takes) and optionally committing pixel-observed continuity ledger updates.",
        "parameters": {
            "type": "object",
            "additionalProperties": false,
            "required": ["shot_id", "reason"],
            "properties": {
                "shot_id": { "type": "string" },
                "film_id": { "type": "string", "description": "Optional specific watched film ID (defaults to latest film of shot_id)." },
                "reason": { "type": "string", "description": "Plain-English summary of why this take matches the brief." },
                "differs": { "type": "string", "description": "Needed where watch_shot showed pictures to compare with: every difference you see between them and the film, in face, hair, clothes, shape, edges, pattern and colours. `nothing` only if there is none." },
                "continuity_patch": { "type": "object", "description": "Optional ContinuityLedgerPatch updates observed in actual pixels." }
            }
        }
    }));
    tools.push(json!({
        "name": EXTRACT_ANCHOR_TOOL,
        "description": "Extract a subject or background cutout from an already-rendered shot film (via cutouts cache / finder) and attach it as a ShotFrame reference on downstream approved shots.",
        "parameters": {
            "type": "object",
            "additionalProperties": false,
            "required": ["shot_id", "label", "subject", "target_shot_ids"],
            "properties": {
                "shot_id": { "type": "string" },
                "label": { "type": "string" },
                "subject": { "type": "string" },
                "at_s": { "type": "number" },
                "place": { "type": "boolean", "description": "True only for a background: the place is cut out without anybody in it. Leave it out for a person or a thing." },
                "target_shot_ids": { "type": "array", "minItems": 1, "items": { "type": "string" } }
            }
        }
    }));
    tools
}

pub(super) fn loop_function_names() -> BTreeSet<String> {
    [
        "list_boxes",
        "read_box",
        "look_at",
        timeline_edit::TOOL_NAME,
        RENDER_SHOT_TOOL,
        WATCH_SHOT_TOOL,
        ACCEPT_SHOT_TOOL,
        EXTRACT_ANCHOR_TOOL,
    ]
    .into_iter()
    .map(str::to_owned)
    .collect()
}

// ============================================================================
// Proposal Execution (`propose_director_loop`)
// ============================================================================

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProposeLoopArgs {
    shot_ids: Vec<String>,
    #[serde(default)]
    max_renders: Option<u32>,
    #[serde(default)]
    max_retries_per_shot: Option<u32>,
    rationale: String,
}

/// Handle `propose_director_loop` inside Director Chat: validates scope, quotes ready machine
/// (`allow_rent: false`), persists `DirectorLoopStatus::Proposed` for `box_id`, and NEVER renders.
pub(super) async fn execute_propose_loop(
    api: &Arc<Api>,
    project: &Arc<Project>,
    box_id: &str,
    box_name: &str,
    arguments: &str,
) -> Result<Did, Error> {
    let args: ProposeLoopArgs = match serde_json::from_str(arguments) {
        Ok(a) => a,
        Err(err) => {
            return Ok(Did::failed(
                format!("Invalid propose_director_loop arguments: {err}"),
                "Invalid loop proposal arguments",
            ));
        }
    };
    if args.shot_ids.is_empty() {
        return Ok(Did::failed(
            "propose_director_loop requires at least one shot_id in `shot_ids`.",
            "Empty shot list in proposal",
        ));
    }
    if args.rationale.trim().is_empty() {
        return Ok(Did::failed(
            "propose_director_loop requires a plain-English `rationale`.",
            "Missing rationale in proposal",
        ));
    }

    let access = vault::admit_root(&project.root).await?;
    project.require_view()?;
    if !is_loop_enabled(project, box_id)? {
        return Ok(Did::failed(
            "Autonomous director loop is turned off for this video box. Turn on Auto-direct first.",
            "Director loop is turned off",
        ));
    }
    let (live_name, _, current_tl) = director_chat::current_box_by_id(project, box_id, box_name)?;
    let Some(timeline) = current_tl else {
        return Ok(Did::failed(
            format!("Video node `{live_name}` has no saved timeline yet. Plan shots with edit_video_timeline first."),
            "No timeline to propose loop for",
        ));
    };

    let mut allowed_shots = Vec::new();
    let mut seen_keys = BTreeSet::new();
    let mut shot_labels = BTreeMap::new();
    let mut unknown = Vec::new();
    for raw_id in &args.shot_ids {
        match timeline.shot(raw_id) {
            Some(shot) => {
                let key = name_key(&shot.id);
                if seen_keys.insert(key.clone()) {
                    allowed_shots.push(shot.id.clone());
                    shot_labels.insert(key, shot.label.clone());
                }
            }
            None => unknown.push(raw_id.clone()),
        }
    }
    if !unknown.is_empty() {
        return Ok(Did::failed(
            format!("Unknown shot_ids not found on `{live_name}`: {}", unknown.join(", ")),
            "Unknown shots in proposal",
        ));
    }

    let max_retries = args
        .max_retries_per_shot
        .unwrap_or(DEFAULT_RETRIES_PER_SHOT)
        .min(MAX_LOOP_RETRIES_PER_SHOT);
    let default_renders = (allowed_shots.len() as u32)
        .saturating_mul(1u32.saturating_add(max_retries))
        .clamp(1, MAX_LOOP_RENDERS);
    let max_renders = args
        .max_renders
        .unwrap_or(default_renders)
        .clamp(1, MAX_LOOP_RENDERS);

    drop(access);
    let quote = quote_ready_machine_for_box(api, project, &live_name, &allowed_shots, &[]).await?;
    let _access = vault::admit_root(&project.root).await?;
    project.require_view()?;
    let default_max_usd_micros = sum_for(&quote, max_renders);

    let proposal_id = new_key();
    let state = DirectorLoopState {
        box_id: box_id.to_owned(),
        proposal_id: proposal_id.clone(),
        status: DirectorLoopStatus::Proposed,
        allowed_shots: allowed_shots.clone(),
        shot_labels,
        max_renders,
        renders_used: 0,
        max_retries_per_shot: max_retries,
        attempts_by_shot: BTreeMap::new(),
        hourly_usd_micros: quote.hourly_usd_micros,
        estimated_per_render_usd_micros: quote.estimated_per_render_usd_micros,
        estimated_per_cutout_usd_micros: quote.estimated_per_cutout_usd_micros,
        estimated_per_vlm_usd_micros: quote.estimated_per_vlm_usd_micros,
        is_local_machine: quote.is_local_machine,
        target_machine: quote.target_machine.clone(),
        target_rental: quote.target_rental.clone(),
        target_on: Vec::new(),
        hub: String::new(),
        default_max_usd_micros,
        max_usd_micros: default_max_usd_micros.unwrap_or(0),
        spent_usd_micros: 0,
        dearest_render_usd_micros: 0,
        in_flight_reserved_usd_micros: 0,
        in_flight_run_id: None,
        in_flight_shot: None,
        uncounted_runs: Vec::new(),
        rationale: args.rationale.trim().to_owned(),
        status_message: String::new(),
        message_undo_tag: Some(format!("director_loop:{proposal_id}")),
        current_shot_id: None,
        latest_film_by_shot: BTreeMap::new(),
        diagnoses_by_film: BTreeMap::new(),
        rendered_films_by_shot: BTreeMap::new(),
        accepted_shots: BTreeMap::new(),
        chosen_films: BTreeMap::new(),
        other_machine: None,
        candidate_films: Vec::new(),
    };
    save_state(project, &state)?;
    crate::events::project_changed(&project.folder.dir);

    let view = state.to_view();
    let out = json!({
        "status": "proposed",
        "awaiting_user_click": true,
        "proposal_id": view.proposal_id,
        "shots": view.shots,
        "max_renders": view.max_renders,
        "max_retries_per_shot": view.max_retries_per_shot,
        "estimated_per_render_usd_micros": view.estimated_per_render_usd_micros,
        "is_local_machine": view.is_local_machine,
        "default_max_usd_micros": view.default_max_usd_micros,
        "message": "Proposal saved. Wait for the user to review the scope and USD cap and click Start."
    });
    Ok(Did {
        output: out.to_string(),
        said: format!(
            "Proposed director loop for {} shot(s) (up to {max_renders} renders)",
            allowed_shots.len()
        ),
        ..Did::default()
    })
}

// ============================================================================
// J8-Safe Derived Watch Frame Cache (`clips/<source_64_hex>-watch-<frame_64_hex>.png`)
// ============================================================================

/// Shared J8-safe `clips` directory for `watch_shot` extracted frames (same rule as `cutouts.rs`
/// and `purge::forget_derived`: derived files live in `clips` with filename starting with their
/// source film's 64-char hex digest followed by `-`):
/// - Plain projects: `<home>/cache/clips`
/// - Encrypted projects: `<view_root>/.vault-calcifer/clips` (`0o700`, vanishes on lock/unmount)
pub(super) fn watch_cache_dir(
    folder: &Folder,
    home: &platform::paths::Home,
) -> Result<PathBuf, Error> {
    let scope = crate::private_io::of_path(&folder.dir)?;
    crate::private_io::cache(scope.as_ref(), home.cache_dir().join("clips"), "clips")
}

/// Write a PNG watch frame atomically inside `watch_cache_dir` as
/// `<source_64_hex>-watch-<png_64_hex>.png`, returning `(sha256, path)`.
pub(super) fn persist_watch_frame(
    folder: &Folder,
    home: &platform::paths::Home,
    source_video_sha256: &str,
    png_bytes: &[u8],
) -> Result<(String, PathBuf), Error> {
    let dir = watch_cache_dir(folder, home)?;
    std::fs::create_dir_all(&dir)
        .map_err(|e| Error::new(Kind::Internal, "watch_cache", e.to_string()))?;
    let source_hex = source_video_sha256
        .strip_prefix("sha256:")
        .unwrap_or(source_video_sha256);
    let hex = hex::encode(<sha2::Sha256 as sha2::Digest>::digest(png_bytes));
    let dest = dir.join(format!("{source_hex}-watch-{hex}.png"));
    if !dest.is_file() {
        let mut temp = tempfile::NamedTempFile::new_in(&dir)
            .map_err(|e| Error::new(Kind::Internal, "watch_cache", e.to_string()))?;
        std::io::Write::write_all(&mut temp, png_bytes)
            .map_err(|e| Error::new(Kind::Internal, "watch_cache", e.to_string()))?;
        match temp.persist_noclobber(&dest) {
            Ok(_) => {}
            Err(err)
                if err.error.kind() == std::io::ErrorKind::AlreadyExists && dest.is_file() => {}
            Err(err) => {
                return Err(Error::new(
                    Kind::Internal,
                    "watch_cache",
                    err.error.to_string(),
                ));
            }
        }
    }
    Ok((format!("sha256:{hex}"), dest))
}

/// The frame of a film of this project's that was cut out to be watched and has this hash. Both hashes are in its name, so none is read.
pub(super) fn watched_frame(folder: &Folder, home: &platform::paths::Home, lock: &Lock, sha256: &str) -> Option<PathBuf> {
    let ending = format!("-watch-{}.png", sha256.strip_prefix("sha256:")?);
    let there = std::fs::read_dir(watch_cache_dir(folder, home).ok()?).ok()?;
    there.flatten().map(|entry| entry.path()).find(|path| {
        let name = path.file_name().and_then(|name| name.to_str()).unwrap_or_default();
        name.strip_suffix(&ending).is_some_and(|film| lock.files.contains_key(&format!("sha256:{film}"))) && path.is_file()
    })
}

/// Reclaim ephemeral watch PNGs once a shot is accepted or compacted.
pub(super) fn reclaim_watch_frames(
    folder: &Folder,
    home: &platform::paths::Home,
    digests: &[String],
    still_needed: &BTreeSet<String>,
) {
    let Ok(dir) = watch_cache_dir(folder, home) else {
        return;
    };
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return;
    };
    let suffixes: Vec<String> = digests
        .iter()
        .filter(|sha| !still_needed.contains(*sha))
        .filter_map(|sha| sha.strip_prefix("sha256:"))
        .map(|hex| format!("-watch-{hex}.png"))
        .collect();
    if suffixes.is_empty() {
        return;
    }
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file()
            && p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| suffixes.iter().any(|s| n.ends_with(s)))
        {
            let _ = std::fs::remove_file(p);
        }
    }
}

// ============================================================================
// Candidate Films Summary & `watch_shot` Frame Extraction
// ============================================================================

/// Default uniform timestamps covering start, mid-action, and final frames (`duration - 0.1s`).
pub(super) fn default_watch_timestamps(duration_s: f64, sample_count: Option<usize>) -> Vec<f64> {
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

fn encode_path_segment(segment: &str) -> String {
    let mut out = String::with_capacity(segment.len());
    for byte in segment.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            use std::fmt::Write as _;
            let _ = write!(out, "%{byte:02X}");
        }
    }
    out
}

fn film_media_urls(
    project_id: &str,
    lock: &Lock,
    video_sha256: Option<&str>,
) -> (Option<String>, Option<String>, Option<String>) {
    let Some(sha) = video_sha256 else {
        return (None, None, None);
    };
    let proj_enc = encode_path_segment(project_id);
    let hex = sha.strip_prefix("sha256:").unwrap_or(sha);
    let thumb_url = Some(format!("/v1/projects/{proj_enc}/thumbs/{hex}?w=320"));
    let video_path = lock.files.get(sha).map(|f| f.path.clone());
    let video_url = video_path.as_deref().map(|path| {
        let encoded_path = path
            .split('/')
            .map(encode_path_segment)
            .collect::<Vec<_>>()
            .join("/");
        format!("/v1/projects/{proj_enc}/{encoded_path}")
    });
    (video_path, thumb_url, video_url)
}

fn enrich_candidate_films(
    project: &Project,
    box_name: &str,
    candidates: &mut [DirectorLoopCandidateFilm],
) {
    let Ok(lock) = project.folder.lock() else {
        return;
    };
    let asset = lock.asset(box_name);
    for cand in candidates.iter_mut() {
        if let Some(asset) = asset {
            let films = asset.films_of(&cand.shot_id);
            let top_id = films.first().map(|f| f.id.as_str());
            cand.plays = Some(cand.film_id.as_str()) == top_id;
            if cand.video_sha256.is_none()
                && let Some(film) = films.iter().find(|f| f.id == cand.film_id)
            {
                cand.video_sha256 = film.files.get("video").cloned();
            }
        }
        let (video_path, thumb_url, video_url) =
            film_media_urls(&project.id, &lock, cand.video_sha256.as_deref());
        if cand.video_path.is_none() {
            cand.video_path = video_path;
        }
        if cand.thumb_url.is_none() {
            cand.thumb_url = thumb_url;
        }
        if cand.video_url.is_none() {
            cand.video_url = video_url;
        }
    }
}

/// Build side-by-side candidate film cards from `Asset.films` for one shot (or all rendered shots).
pub(super) fn build_candidate_films(
    project: &Project,
    box_name: &str,
    state: &DirectorLoopState,
    only_shot: Option<&str>,
) -> Vec<DirectorLoopCandidateFilm> {
    let Ok(lock) = project.folder.lock() else {
        return Vec::new();
    };
    let Some(asset) = lock.asset(box_name) else {
        return Vec::new();
    };
    let shots: Vec<String> = match only_shot {
        Some(id) => vec![id.to_owned()],
        None => state.allowed_shots.clone(),
    };
    let mut out = Vec::new();
    for shot_id in shots {
        let films = asset.films_of(&shot_id);
        let top_id = films.first().map(|f| f.id.as_str());
        // Order oldest -> newest (attempt 1, 2, 3...) for side-by-side comparison.
        let mut chronological: Vec<&Version> = films.into_iter().collect();
        chronological.sort_by_key(|f| f.of_shot.as_ref().map_or(0, |of| of.seq));
        for (idx, film) in chronological.into_iter().enumerate() {
            let video_sha256 = film.files.get("video").cloned();
            let (video_path, thumb_url, video_url) =
                film_media_urls(&project.id, &lock, video_sha256.as_deref());
            out.push(DirectorLoopCandidateFilm {
                shot_id: shot_id.clone(),
                film_id: film.id.clone(),
                attempt: (idx + 1) as u32,
                video_sha256,
                video_path,
                thumb_url,
                video_url,
                diagnosis: state.diagnoses_by_film.get(&film.id).cloned(),
                plays: Some(film.id.as_str()) == top_id,
            });
        }
    }
    out
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WatchShotArgs {
    shot_id: String,
    #[serde(default)]
    film_id: Option<String>,
    #[serde(default)]
    sample_count: Option<usize>,
    #[serde(default)]
    timestamps_s: Option<Vec<f64>>,
    #[serde(default)]
    crop: Option<WatchFrameCrop>,
    #[serde(default = "default_true")]
    include_audio_meta: bool,
}

fn default_true() -> bool {
    true
}

/// Execute `watch_shot` on CPU: extracts real keyframes from the film in `Asset.films`, persists
/// PNGs strictly inside `private_io::cache(..., "watch")`, and returns `(Did, film_id, image_digests)`.
pub(super) fn execute_watch_shot(
    api: &Arc<Api>,
    project: &Project,
    box_id: &str,
    box_name: &str,
    arguments: &str,
) -> Result<(Did, String, String, Vec<String>, bool), Error> {
    let args: WatchShotArgs = serde_json::from_str(arguments).map_err(|e| {
        Error::new(
            Kind::Validation,
            "watch_shot_args",
            format!("Invalid watch_shot arguments: {e}"),
        )
    })?;
    let (live_name, _, tl_opt) = director_chat::current_box_by_id(project, box_id, box_name)?;
    let timeline = tl_opt.ok_or_else(|| {
        Error::new(
            Kind::Validation,
            "watch_shot_no_timeline",
            format!("Video node `{live_name}` has no saved timeline."),
        )
    })?;
    let shot = timeline.shot(&args.shot_id).ok_or_else(|| {
        Error::new(
            Kind::Validation,
            "watch_shot_unknown_shot",
            format!("Timeline on `{live_name}` has no shot `{}`.", args.shot_id),
        )
    })?;
    let lock = project.folder.lock()?;
    let asset = lock.asset(&live_name).ok_or_else(|| {
        Error::new(
            Kind::Validation,
            "watch_shot_no_film",
            format!("Shot `{}` has no rendered film in Asset.films yet.", shot.id),
        )
    })?;
    let films = asset.films_of(&shot.id);
    let film = match args.film_id.as_deref() {
        Some(wanted) => films
            .iter()
            .copied()
            .find(|f| f.id == wanted)
            .ok_or_else(|| {
                Error::new(
                    Kind::Validation,
                    "watch_shot_unknown_film",
                    format!("Shot `{}` has no film `{wanted}` in Asset.films.", shot.id),
                )
            })?,
        None => films.first().copied().ok_or_else(|| {
            Error::new(
                Kind::Validation,
                "watch_shot_no_film",
                format!("Shot `{}` has no rendered film in Asset.films yet.", shot.id),
            )
        })?,
    };
    let video_sha256 = film.files.get("video").ok_or_else(|| {
        Error::new(
            Kind::Validation,
            "watch_shot_missing_video",
            format!("Film `{}` of shot `{}` has no video file.", film.id, shot.id),
        )
    })?;
    let video_path = lock
        .files
        .get(video_sha256)
        .filter(|f| project.folder.file_exists(&f.path))
        .and_then(|f| project.folder.path(&f.path))
        .ok_or_else(|| {
            Error::new(
                Kind::Validation,
                "watch_shot_missing_local_video",
                format!(
                    "Rendered video for shot `{}` film `{}` is not available locally.",
                    shot.id, film.id
                ),
            )
        })?;

    let fps_f = timeline.fps.as_f64().max(1.0);
    let duration_s = f64::from(shot.frames) / fps_f;
    let offset_frames = film.of_shot.as_ref().map_or(0, |of| of.offset);
    let offset_s = f64::from(offset_frames) / fps_f;
    let home = api.machines.hubs.home();
    let beside = director_compare::beside(project, home, &live_name, &shot.id, &film.id)?;
    let room = MAX_LIVE_WATCH_IMAGES.saturating_sub(beside.iter().filter(|one| one.png.is_some()).count()).max(2);
    let mut rel_timestamps: Vec<f64> = match args.timestamps_s {
        Some(ts) if !ts.is_empty() => {
            if ts.len() > MAX_LIVE_WATCH_IMAGES {
                return Err(Error::new(
                    Kind::Validation,
                    "watch_shot_too_many",
                    format!("watch_shot allows at most {MAX_LIVE_WATCH_IMAGES} timestamps."),
                ));
            }
            ts.into_iter().map(|t| t.clamp(0.0, duration_s)).collect()
        }
        _ => match default_watch_timestamps(duration_s, args.sample_count) {
            all if all.len() > room => default_watch_timestamps(duration_s, Some(room)),
            all => all,
        },
    };
    let left_out = rel_timestamps.split_off(room.min(rel_timestamps.len()));
    let file_timestamps: Vec<f64> = rel_timestamps.iter().map(|t| offset_s + *t).collect();
    if let Some(c) = args.crop {
        c.validate()
            .map_err(|m| Error::new(Kind::Validation, "watch_shot_crop", m))?;
    }

    let extracted =
        extract_watch_frames_png(&video_path, &file_timestamps, WATCH_FRAME_MAX_EDGE, args.crop)
            .map_err(|e| {
                Error::new(
                    Kind::Validation,
                    "watch_shot_extract",
                    format!("Couldn't extract watch frames: {e}"),
                )
            })?;

    let mut digests = Vec::with_capacity(extracted.len());
    let mut markers = Vec::with_capacity(extracted.len());
    let mut actual_rel_ts = Vec::with_capacity(extracted.len());
    for (idx, (file_t, png_bytes)) in extracted.into_iter().enumerate() {
        let rel_t = ((file_t - offset_s).max(0.0) * 100.0).round() / 100.0;
        let (sha256, _path) = persist_watch_frame(&project.folder, home, video_sha256, &png_bytes)?;
        digests.push(sha256);
        markers.push(format!("<frame_{idx}> [t={rel_t:.2}s]"));
        actual_rel_ts.push(rel_t);
    }

    let audio_meta = if args.include_audio_meta {
        match analyze_audio_diagnostics(&video_path, duration_s) {
            Ok(diag) => Some(serde_json::to_value(diag).unwrap_or(Value::Null)),
            Err(e) => Some(json!({ "error": e.to_string() })),
        }
    } else {
        None
    };

    let frames = digests.len();
    let mut compare = Vec::new();
    for one in &beside {
        match &one.png {
            Some(png) => {
                compare.push(format!("<frame_{}> {}", digests.len(), one.shows));
                digests.push(persist_watch_frame(&project.folder, home, &one.film, png)?.0);
            }
            None => compare.push(one.shows.clone()),
        }
    }
    let compared = digests.len() > frames;

    let mut summary = json!({
        "shot_id": shot.id,
        "film_id": film.id,
        "video_sha256": video_sha256,
        "duration_s": (duration_s * 1000.0).round() / 1000.0,
        "frames_sampled": frames,
        "timestamps_s": actual_rel_ts,
        "crop": args.crop,
        "audio": audio_meta,
        "frame_markers": markers.join(" "),
    });
    if !left_out.is_empty() {
        summary["not_shown_s"] = json!(left_out);
    }
    if !compare.is_empty() {
        summary["compare_with"] = json!(compare);
    }
    if compared {
        summary["asked"] = json!("Is it the very same one in the film as in those pictures? Look at both, not at what was said before: face, hair, clothes, shape, edges, pattern, colours. Name every difference.");
    }
    let did = Did {
        output: summary.to_string(),
        said: format!("Watched shot `{}` ({frames} frames)", shot.id),
        ..Did::default()
    };
    Ok((did, shot.id.clone(), film.id.clone(), digests, compared))
}

// ============================================================================
// Shot Execution Abstraction (`LoopExecutor`) + Production Calcifer Executor
// ============================================================================

#[derive(Clone, Debug, Default)]
pub(super) struct ShotRenderOutcome {
    pub run_id: Option<String>,
    pub film_id: Option<String>,
    pub video_sha256: Option<String>,
    pub metered_usd_micros: Option<u64>,
    pub failed_message: Option<String>,
    pub canceled: bool,
}

#[derive(Clone, Debug, Default)]
pub(super) struct CutoutOutcome {
    pub run_id: Option<String>,
    pub sha256: Option<String>,
    pub cached: bool,
    pub metered_usd_micros: Option<u64>,
    pub failed_message: Option<String>,
    pub canceled: bool,
}

/// Abstraction over single-shot GPU rendering and cutout finding so production runs go straight
/// through Calcifer (`allow_rent: false`) while deterministic tests can simulate rental costs,
/// failed/stopped runs, pauses, and encrypted projects cleanly.
pub(super) trait LoopExecutor: Send + Sync {
    #[allow(clippy::too_many_arguments)]
    fn render_shot<'a>(
        &'a self,
        api: &'a Arc<Api>,
        project: &'a Arc<Project>,
        box_id: &'a str,
        box_name: &'a str,
        shot_id: &'a str,
        target_on: &'a [On],
        hub: &'a str,
        loop_id: &'a str,
        cancel: watch::Receiver<bool>,
        active_run: Arc<Mutex<Option<RunId>>>,
        on_run_began: OnRunBegan,
    ) -> BoxFuture<'a, Result<ShotRenderOutcome, Error>>;

    #[allow(clippy::too_many_arguments)]
    fn extract_cutout<'a>(
        &'a self,
        api: &'a Arc<Api>,
        project: &'a Arc<Project>,
        box_name: &'a str,
        shot_id: &'a str,
        film_sha256: &'a str,
        label: &'a str,
        subject: &'a str,
        from_s: f64,
        until_s: f64,
        place: bool,
        target_on: &'a [On],
        hub: &'a str,
        cancel: watch::Receiver<bool>,
        active_run: Arc<Mutex<Option<RunId>>>,
        on_run_began: OnRunBegan,
    ) -> BoxFuture<'a, Result<CutoutOutcome, Error>>;
}

/// Helper for deterministic unit tests: persist a rendered MP4 (+ optional latents) into
/// `project.folder` and append a new film `Version` with `OfShot` to `Asset.films`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn record_rendered_film(
    project: &Project,
    box_name: &str,
    shot_id: &str,
    video_path: &std::path::Path,
    latents_path: Option<&std::path::Path>,
    offset_frames: u32,
    holds_frames: u32,
    carry_frames: u32,
    seed: Option<u64>,
    run_number: Option<u64>,
    run_id: Option<RunId>,
    loop_id: &str,
) -> Result<(String, String), Error> {
    use super::folder::OfShot;
    let video_sha256 = project.folder.keep(video_path)?;
    let latents_sha256 = match latents_path {
        Some(p) => Some(project.folder.keep(p)?),
        None => None,
    };

    let (doc, lock) = (Doc::load(&project.folder)?, project.folder.lock()?);
    let idx = doc.find(box_name).ok_or_else(|| {
        Error::new(
            Kind::NotFound,
            "asset_unknown",
            format!("There is no box called `{box_name}`."),
        )
    })?;
    let canonical_name = doc.assets[idx].name.clone();
    let raw_tl = doc.assets[idx].video_timeline.as_ref().ok_or_else(|| {
        Error::new(
            Kind::Validation,
            "no_timeline",
            format!("`{canonical_name}` has no saved video_timeline."),
        )
    })?;
    let timeline = video_timeline::parse(raw_tl)?.ok_or_else(|| {
        Error::new(
            Kind::Validation,
            "no_timeline",
            format!("`{canonical_name}` has no saved video_timeline."),
        )
    })?;
    let shot = timeline.shot(shot_id).ok_or_else(|| {
        Error::new(
            Kind::Validation,
            "unknown_shot",
            format!("Timeline on `{canonical_name}` has no shot `{shot_id}`."),
        )
    })?;
    let order = timeline
        .schedule()
        .map_err(|_| Error::new(Kind::Validation, "timeline_cycle", "Cyclic shot dependency."))?
        .order;
    let stand = doc.stand(&lock);
    let says = video_timeline::shots_now(
        &timeline,
        &order,
        &doc,
        &lock,
        &stand,
        idx,
        &BTreeSet::new(),
        None,
    )
        .says
        .remove(&shot.id)
        .unwrap_or_default();

    let film_id = new_key();
    let mut files = BTreeMap::from([("video".to_owned(), video_sha256.clone())]);
    if let Some(lat) = latents_sha256 {
        files.insert("latents".to_owned(), lat);
    }

    project.folder.update_lock(|lock| {
        let last_seq = lock
            .asset(&canonical_name)
            .map(|held| {
                held.films
                    .iter()
                    .filter_map(|f| f.of_shot.as_ref().map(|of| of.seq))
                    .max()
                    .unwrap_or(0)
            })
            .unwrap_or(0);
        let of_shot = OfShot {
            shot: shot.id.clone(),
            made_for: BTreeMap::from([(says.key(), says)]),
            seq: last_seq + 1,
            frames: shot.frames,
            holds: holds_frames.max(shot.frames),
            offset: offset_frames,
            carry: carry_frames,
            asked: loop_id.to_owned(),
        };
        let mut film = Version {
            id: film_id.clone(),
            number: 0,
            created_at_ms: Some(now_ms()),
            files,
            seed,
            of_shot: Some(of_shot),
            run: run_number,
            run_id: run_id.clone(),
            ..Default::default()
        };
        film.number = lock.number_for(&canonical_name, "video", &film);
        lock.asset_mut(&canonical_name, "video").list(film);
    })?;
    crate::events::project_settled(&project.folder.dir);
    Ok((film_id, video_sha256))
}

fn highest_project_run_number(api: &Api, project: &Project) -> u64 {
    let Ok(store) = api.calcifer.project_store(&project.id) else {
        return 0;
    };
    store
        .runs(&RunFilter {
            limit: 1,
            ..Default::default()
        })
        .ok()
        .and_then(|(rows, _, _)| rows.first().map(|r| r.number))
        .unwrap_or(0)
}

fn meter_cutout_runs_since(
    api: &Api,
    project: &Project,
    before_run_num: u64,
    upstream_films: &BTreeSet<String>,
    fallback_per_cutout: u64,
) -> u64 {
    let Ok(store) = api.calcifer.project_store(&project.id) else {
        return 0;
    };
    let Ok((rows, _, _)) = store.runs(&RunFilter {
        limit: 32,
        ..Default::default()
    }) else {
        return 0;
    };
    let mut total = 0u64;
    for row in rows {
        if row.number <= before_run_num {
            break;
        }
        if row.target != FINDER {
            continue;
        }
        if !upstream_films.is_empty() {
            let matches_film = row
                .spec
                .payload
                .as_ref()
                .and_then(|raw| serde_json::from_str::<Value>(raw.0.get()).ok())
                .and_then(|v| v.get("video").and_then(Value::as_str).map(str::to_owned))
                .is_some_and(|sha| upstream_films.contains(&sha));
            if !matches_film {
                continue;
            }
        }
        total = total.saturating_add(meter_run_usd_micros(
            api,
            project,
            row.id.as_str(),
            fallback_per_cutout,
        ));
    }
    total
}

/// Production Calcifer executor: delegates single-shot rendering directly to Calcifer's real
/// single-shot timeline path (`super::render` with `video_shot` + `video_makes`, pinned to a
/// ready machine with `allow_rent: false`) so it shares `project.timelines` serialization,
/// pre-dispatch snapshots, `Walk::cut_out` warnings, `voice_owner`, non-duplicated refs,
/// `self.cut`, `Asset.films`, and live Machine Queue visibility.
pub(super) struct CalciferLoopExecutor;

impl LoopExecutor for CalciferLoopExecutor {
    fn render_shot<'a>(
        &'a self,
        api: &'a Arc<Api>,
        project: &'a Arc<Project>,
        box_id: &'a str,
        box_name: &'a str,
        shot_id: &'a str,
        target_on: &'a [On],
        hub: &'a str,
        _loop_id: &'a str,
        mut cancel: watch::Receiver<bool>,
        active_run: Arc<Mutex<Option<RunId>>>,
        on_run_began: OnRunBegan,
    ) -> BoxFuture<'a, Result<ShotRenderOutcome, Error>> {
        Box::pin(async move {
            let quote = quote_ready_machine_for_box(api, project, box_name, &[shot_id.to_owned()], target_on).await?;
            if quote.target_machine.is_none() {
                return Err(Error::new(
                    Kind::Unavailable,
                    "director_loop_no_ready_machine",
                    NO_READY_MACHINE_MSG,
                ));
            }

            let (live_name, upstream_films) = {
                let _access = vault::admit_root(&project.root).await?;
                project.require_view()?;
                let (live_name, _, tl_opt) =
                    director_chat::current_box_by_id(project, box_id, box_name)?;
                let mut timeline = tl_opt.ok_or_else(|| {
                    Error::new(Kind::Validation, "no_timeline", "Video node has no saved timeline.")
                })?;
                if timeline.shot(shot_id).is_none() {
                    return Err(Error::new(
                        Kind::Validation,
                        "unknown_shot",
                        format!("Timeline on `{live_name}` has no shot `{shot_id}`."),
                    ));
                }

                // Deduplicate against any in-flight manual/concurrent render on the same video box
                // so neither the loop nor manual Render can pay for the same shot twice concurrently.
                if is_rendering(project, box_id, &live_name)? {
                    return Ok(ShotRenderOutcome {
                        run_id: None,
                        film_id: None,
                        video_sha256: None,
                        metered_usd_micros: Some(0),
                        failed_message: Some(format!(
                            "A render for `{live_name}` is already in progress; wait for it to finish before rendering `{shot_id}`."
                        )),
                        canceled: false,
                    });
                }

                let mut upstream_films = BTreeSet::new();
                if let (Ok(doc), Ok(lock)) = (Doc::load(&project.folder), project.folder.lock())
                    && let Some(i) = doc.find(&live_name)
                    && let Ok(schedule) = timeline.schedule()
                {
                    let stand = doc.stand(&lock);
                    video_timeline::shots_now(
                        &timeline,
                        &schedule.order,
                        &doc,
                        &lock,
                        &stand,
                        i,
                        &BTreeSet::new(),
                        None,
                    )
                    .put_in(&mut timeline);
                    if let Some(shot) = timeline.shot(shot_id)
                        && let Ok(specs) = cutouts::wanted_for_shot(&live_name, &timeline, shot)
                    {
                        for spec in specs {
                            upstream_films.insert(spec.film);
                        }
                    }
                }
                (live_name, upstream_films)
            };

            let take_key = new_key();
            let shot = InFlightShot { shot_id: shot_id.to_owned(), take: take_key.clone(), after_run: highest_project_run_number(api, project), searched: upstream_films.clone() };
            let before_run_num = shot.after_run;
            persisted(project, box_id, |state| state.in_flight_shot = Some(shot));

            // Delegate strictly to Calcifer's real single-shot timeline path (`video_shot` +
            // `video_makes`), pinned to the already-ready target machine (`allow_rent: false`).
            let asked = Runs {
                names: vec![live_name.clone()],
                n: 1,
                on: quote.target_on.clone(),
                hub: hub.to_owned(),
                approve: false,
                join: false,
                pickup: None,
                question: None,
                pasted: vec![],
                character_look: None,
                video_shot: Some(shot_id.to_owned()),
                video_span: None,
                video_makes: Some(vec![shot_id.to_owned()]),
                returned: vec![],
                seeds: vec![],
                takes: vec![take_key.clone()],
                gpus: None,
                agreed: None,
                rewriter: Some("off".to_owned()),
                no_enhance: true,
                downloads: false,
                unattended: false,
                with: None,
            };
            let asked_reply = match super::render(api, &project.id, asked).await {
                Ok(reply) => reply,
                Err(refusal) => {
                    return Ok(ShotRenderOutcome {
                        run_id: None,
                        film_id: None,
                        video_sha256: None,
                        metered_usd_micros: Some(0),
                        failed_message: Some(refusal.0.message.clone()),
                        canceled: *cancel.borrow(),
                    });
                }
            };
            if asked_reply.takes.is_empty() {
                let msg = asked_reply
                    .said
                    .into_iter()
                    .map(|s| s.message)
                    .collect::<Vec<_>>()
                    .join(" ");
                return Ok(ShotRenderOutcome {
                    run_id: None,
                    film_id: None,
                    video_sha256: None,
                    metered_usd_micros: Some(0),
                    failed_message: Some(if msg.is_empty() {
                        format!("Shot `{shot_id}` was not queued for rendering.")
                    } else {
                        msg
                    }),
                    canceled: *cancel.borrow(),
                });
            }

            let mut edits = crate::events::edits();
            let mut stop_sig = api.stop_signal();
            let mut captured_run_id: Option<RunId> = None;
            let mut cancel_sent = false;
            loop {
                if *cancel.borrow() && !cancel_sent {
                    cancel_sent = true;
                    stop_shot(api, project, &take_key);
                }

                if closing(api, project) {
                    return Err(closed());
                }
                let walk_now = match project.folder.walk_now() {
                    Ok(w) => w,
                    Err(_) => break,
                };
                if captured_run_id.is_none()
                    && let Some(pending) = walk_now
                        .pending
                        .iter()
                        .find(|(key, sent)| sent.job_of(key) == take_key && sent.run > 0)
                        .map(|(_, sent)| sent)
                    && let Ok(store) = api.calcifer.project_store(&project.id)
                    && let Ok(Some(row)) = store.run_by_number(pending.run)
                {
                    captured_run_id = Some(row.id.clone());
                    *active_run
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(row.id.clone());
                    on_run_began(row.id.as_str());
                }

                if !is_owed(project, &take_key)? {
                    break;
                }

                tokio::select! {
                    _ = edits.changed() => {}
                    _ = cancel.changed(), if !cancel_sent => {}
                    _ = stop_sig.changed() => {}
                }
            }

            *active_run
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;

            let landed = {
                let _access = vault::admit_root(&project.root).await?;
                project.require_view()?;
                let live_name_now = director_chat::current_box_by_id(project, box_id, &live_name)
                    .map(|(n, _, _)| n)
                    .unwrap_or_else(|_| live_name.clone());
                let lock = project.folder.lock()?;
                lock.asset(&live_name_now).and_then(|asset| {
                    asset
                        .films
                        .iter()
                        .find(|f| f.of_shot.as_ref().is_some_and(|of| of.asked == take_key))
                        .cloned()
                })
            };

            let shot_run_id = landed
                .as_ref()
                .and_then(|f| f.run_id.as_ref().map(|r| r.as_str().to_owned()))
                .or_else(|| captured_run_id.as_ref().map(|r| r.as_str().to_owned()));
            if let Some(ref rid) = shot_run_id
                && captured_run_id.is_none()
            {
                on_run_began(rid);
            }

            let shot_metered = shot_run_id
                .as_deref()
                .map(|rid| {
                    meter_run_usd_micros(
                        api,
                        project,
                        rid,
                        quote.estimated_per_render_usd_micros.unwrap_or(0),
                    )
                })
                .unwrap_or(0);
            let cutout_metered = meter_cutout_runs_since(
                api,
                project,
                before_run_num,
                &upstream_films,
                quote.estimated_per_cutout_usd_micros,
            );
            let total_metered = shot_metered.saturating_add(cutout_metered);

            if let Some(film) = landed {
                Ok(ShotRenderOutcome {
                    run_id: shot_run_id,
                    film_id: Some(film.id),
                    video_sha256: film.files.get("video").cloned(),
                    metered_usd_micros: Some(total_metered),
                    failed_message: None,
                    canceled: *cancel.borrow(),
                })
            } else {
                let board = project.jobs.board();
                let mut reason = board
                    .jobs
                    .iter()
                    .find(|j| j.id == take_key)
                    .and_then(|j| {
                        j.error
                            .as_ref()
                            .map(|e| e.message.clone())
                            .or_else(|| j.why.clone())
                    })
                    .or_else(|| {
                        board
                            .ended
                            .as_ref()
                            .and_then(|e| e.error.as_ref().map(|err| err.message.clone()))
                    });
                if reason.is_none()
                    && let Some(ref rid) = shot_run_id
                    && let Ok(store) = api.calcifer.project_store(&project.id)
                    && let Ok(Some(row)) = store.run(rid)
                {
                    reason = row.reason.map(|r| r.message);
                }
                let canceled = *cancel.borrow() || cancel_sent;
                Ok(ShotRenderOutcome {
                    run_id: shot_run_id,
                    film_id: None,
                    video_sha256: None,
                    metered_usd_micros: Some(total_metered),
                    failed_message: Some(reason.unwrap_or_else(|| {
                        if canceled {
                            "Stopped by user.".to_owned()
                        } else {
                            format!("Shot `{shot_id}` render did not complete.")
                        }
                    })),
                    canceled,
                })
            }
        })
    }

    fn extract_cutout<'a>(
        &'a self,
        api: &'a Arc<Api>,
        project: &'a Arc<Project>,
        box_name: &'a str,
        _shot_id: &'a str,
        film_sha256: &'a str,
        label: &'a str,
        subject: &'a str,
        from_s: f64,
        until_s: f64,
        place_flag: bool,
        target_on: &'a [On],
        hub: &'a str,
        cancel: watch::Receiver<bool>,
        active_run: Arc<Mutex<Option<RunId>>>,
        on_run_began: OnRunBegan,
    ) -> BoxFuture<'a, Result<CutoutOutcome, Error>> {
        Box::pin(async move {
            let look = json!({
                "looks": format!("{label}: {subject}"),
                "place": place_flag,
                "from_s": from_s,
                "until_s": until_s,
            });
            let key = cutouts::cutout_key(film_sha256, &look);
            let home = api.machines.hubs.home();
            {
                let _access = vault::admit_root(&project.root).await?;
                project.require_view()?;
                let dir = cutouts::cutout_cache_dir(&project.folder, home)?;
                if let Some((sha, _)) = cutouts::find_cached_cutout(&dir, &key)? {
                    return Ok(CutoutOutcome {
                        run_id: None,
                        sha256: Some(sha),
                        cached: true,
                        metered_usd_micros: Some(0),
                        failed_message: None,
                        canceled: false,
                    });
                }
            }

            let quote = ready_machine(api, project, target_on)?;
            if quote.target_machine.is_none() {
                return Err(Error::new(
                    Kind::Unavailable,
                    "director_loop_no_ready_machine",
                    NO_READY_MACHINE_MSG,
                ));
            }
            let captured_id: Arc<Mutex<Option<RunId>>> = Arc::new(Mutex::new(None));
            let captured_for_cb = captured_id.clone();
            let active_for_cb = active_run.clone();
            let began_cb = on_run_began.clone();
            // What it finds stays until it's kept here.
            let taking = crate::Taking::new(&api.calcifer, film_sha256);
            let taken = taking.clone();
            let place = Place {
                project: Some(project.id.clone()),
                on: quote.target_on.clone(),
                hub: hub.to_owned(),
                priority: Priority::Normal,
                cancel: Some(cancel.clone()),
                began: Some(Box::new(move |rid| {
                    *captured_for_cb
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(rid.clone());
                    *active_for_cb
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(rid.clone());
                    taken.began(rid);
                    began_cb(rid.as_str());
                })),
                ..Default::default()
            };
            let asks = Map::from_iter([
                ("video".to_owned(), json!(film_sha256)),
                ("look_for".to_owned(), json!([look])),
            ]);
            let run_res = match vlm::run_call_with_rent(api, place, FINDER, asks, None, false).await {
                Ok(run) => Host::for_project(api, &project.id).wait(&run.id).await,
                Err(err) => Err(err),
            };
            *active_run
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
            let dispatched_run_id = captured_id
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();

            match run_res {
                Ok(run) => {
                    let rid_str = run.id.as_str().to_owned();
                    let metered = meter_run_usd_micros(
                        api,
                        project,
                        &rid_str,
                        quote.estimated_per_cutout_usd_micros,
                    );
                    let _access = vault::admit_root(&project.root).await?;
                    project.require_view()?;
                    let dir = cutouts::cutout_cache_dir(&project.folder, home)?;
                    cutouts::keep_found(box_name, &run, &dir, |_| Some((key.clone(), label)))?;
                    drop(taking);
                    let kept_sha = cutouts::find_cached_cutout(&dir, &key)?.map(|(sha, _)| sha);
                    Ok(CutoutOutcome {
                        run_id: Some(rid_str),
                        sha256: kept_sha.clone(),
                        cached: false,
                        metered_usd_micros: Some(metered),
                        failed_message: kept_sha
                            .is_none()
                            .then(|| format!("Subject `{label}` was not found in the shot film.")),
                        canceled: false,
                    })
                }
                Err(err) => {
                    let canceled = *cancel.borrow() || err.code == "canceled";
                    let metered = dispatched_run_id.as_ref().map(|rid| {
                        meter_run_usd_micros(
                            api,
                            project,
                            rid.as_str(),
                            quote.estimated_per_cutout_usd_micros,
                        )
                    });
                    Ok(CutoutOutcome {
                        run_id: dispatched_run_id.map(|r| r.as_str().to_owned()),
                        sha256: None,
                        cached: false,
                        metered_usd_micros: metered,
                        failed_message: Some(err.message.clone()),
                        canceled,
                    })
                }
            }
        })
    }
}

// ============================================================================
// Autonomous Loop Lifecycle: Start / Pause / Resume / Execute
// ============================================================================

pub(super) struct LoopActiveGuard {
    project: Arc<Project>,
    box_id: String,
    done_tx: watch::Sender<bool>,
}

impl LoopActiveGuard {
    fn acquire(
        project: &Arc<Project>,
        box_id: &str,
        proposal_id: &str,
    ) -> Result<
        (
            Self,
            watch::Receiver<bool>,
            watch::Receiver<bool>,
            Arc<Mutex<Option<RunId>>>,
        ),
        Error,
    > {
        // Also refuse if a normal Director Chat turn is currently active on this box.
        if project
            .director_active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(box_id)
        {
            return Err(Error::new(
                Kind::Conflict,
                "director_busy",
                "Director Chat is currently busy on this video node. Wait for it to finish.",
            ));
        }
        let mut active = project
            .director_loop_active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if active.contains_key(box_id) {
            return Err(Error::new(
                Kind::Conflict,
                "director_loop_busy",
                "An autonomous director loop is already running on this video node.",
            ));
        }
        let (cancel_tx, cancel_rx) = watch::channel(false);
        let (pause_tx, pause_rx) = watch::channel(false);
        let (done_tx, done_rx) = watch::channel(false);
        let active_run = Arc::new(Mutex::new(None));
        active.insert(
            box_id.to_owned(),
            ActiveDirectorLoop {
                proposal_id: proposal_id.to_owned(),
                cancel: cancel_tx,
                pause: pause_tx,
                done: done_rx,
                active_run: active_run.clone(),
            },
        );
        Ok((
            Self {
                project: project.clone(),
                box_id: box_id.to_owned(),
                done_tx,
            },
            cancel_rx,
            pause_rx,
            active_run,
        ))
    }
}

impl Drop for LoopActiveGuard {
    fn drop(&mut self) {
        self.project
            .director_loop_active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&self.box_id);
        let _ = self.done_tx.send(true);
    }
}

fn reject_any_rent(on: &[On]) -> Result<(), Error> {
    if on.iter().any(|m| matches!(m, On::New(_))) {
        return Err(Error::new(
            Kind::Validation,
            "director_loop_no_rent",
            "The director loop never rents machines.",
        ));
    }
    Ok(())
}

/// Prepare and persist the approved `Running` state for `POST .../director/loop/start`,
/// returning `Ok((view, Some(runner_setup)))` when ready to run or `Ok((stopped_view, None))`
/// if no ready GPU machine is available (`allow_rent: false`).
#[allow(clippy::type_complexity)]
pub(super) async fn prepare_start(
    api: &Arc<Api>,
    project: &Arc<Project>,
    box_name: &str,
    req: DirectorLoopStart,
) -> Result<
    (
        DirectorLoopView,
        Option<(
            String,
            String,
            DirectorLoopState,
            LoopActiveGuard,
            watch::Receiver<bool>,
            watch::Receiver<bool>,
            Arc<Mutex<Option<RunId>>>,
        )>,
    ),
    Error,
> {
    api::calcifer::machine_set(&req.on)?;
    reject_any_rent(&req.on)?;

    let asked = kept(api, project, box_name).await?;
    let quote = match &asked {
        Some((name, state)) => quote_ready_machine_for_box(api, project, name, &state.allowed_shots, &req.on).await?,
        None => ready_machine(api, project, &req.on)?,
    };

    let _access = vault::admit_root(&project.root).await?;
    project.require_view()?;
    let (box_id, live_name, _) = director_chat::resolve_video_box(project, box_name)?;
    if !is_loop_enabled(project, &box_id)? {
        return Err(Error::new(
            Kind::Conflict,
            "director_loop_disabled",
            "Auto-direct is turned off for this video node. Turn it on before starting the loop.",
        ));
    }
    let mut state = load_and_reconcile(api, project, &box_id)?.ok_or_else(|| {
        Error::new(
            Kind::Conflict,
            "director_loop_no_proposal",
            "There is no pending director loop proposal on this video node.",
        )
    })?;
    if state.status != DirectorLoopStatus::Proposed {
        return Err(Error::new(
            Kind::Conflict,
            "director_loop_not_proposed",
            "This director loop is not waiting for approval; ask the Director to propose a new loop.",
        ));
    }
    if req.proposal_id.as_ref().is_some_and(|wanted| !wanted.is_empty() && *wanted != state.proposal_id)
        || asked.is_none_or(|(_, asked)| asked.proposal_id != state.proposal_id)
    {
        return Err(Error::new(
            Kind::Conflict,
            "director_loop_proposal_mismatch",
            "That proposal is outdated; review the current proposal before starting.",
        ));
    }
    if state.allowed_shots.is_empty() {
        return Err(Error::new(
            Kind::Validation,
            "director_loop_empty_scope",
            "A director loop requires an explicit non-empty list of allowed shots.",
        ));
    }

    if quote.target_machine.is_none() {
        let own = comes_up(api, project, &req.on);
        state.status_message = match own {
            true => format!("{IS_STARTING}. Start the loop once it's up."),
            false => format!("{NO_READY_MACHINE_MSG} Start it once one is."),
        };
        let answer = waits(project, state);
        if own {
            starts_own(api, project, box_id);
        }
        return answer;
    }
    known_price(&quote)?;

    if let Some(mr) = req.max_renders {
        state.max_renders = mr.clamp(1, MAX_LOOP_RENDERS);
    }
    let Some(max_usd_micros) = req.max_usd_micros.or_else(|| sum_for(&quote, state.max_renders)) else {
        return Err(Error::new(
            Kind::Validation,
            "director_loop_sum_missing",
            "How long a render takes isn't known here yet, so nothing says what this costs. Say how much it may spend.",
        ));
    };

    let (guard, cancel_rx, pause_rx, active_run) =
        LoopActiveGuard::acquire(project, &box_id, &state.proposal_id)?;

    if let Some(rr) = req.max_retries_per_shot {
        state.max_retries_per_shot = rr.min(MAX_LOOP_RETRIES_PER_SHOT);
    }
    let renders = state.max_renders;
    state.quoted(quote, renders);
    state.hub = req.hub;
    state.max_usd_micros = max_usd_micros;
    state.status = DirectorLoopStatus::Running;
    state.status_message = format!(
        "Running director loop for {} shot(s).",
        state.allowed_shots.len()
    );
    state.renders_used = 0;
    state.spent_usd_micros = 0;
    state.dearest_render_usd_micros = 0;
    state.nothing_in_flight();
    state.attempts_by_shot.clear();
    state.candidate_films.clear();
    if state.message_undo_tag.is_none() {
        state.message_undo_tag = Some(format!("director_loop:{}", state.proposal_id));
    }

    save_state(project, &state)?;
    let view = state.to_view();
    keyed::answering(axum::http::StatusCode::OK, &view);
    crate::events::project_changed(&project.folder.dir);
    Ok((
        view,
        Some((box_id, live_name, state, guard, cancel_rx, pause_rx, active_run)),
    ))
}

/// Request `Pause after this shot` (`POST .../director/loop/pause`): sets `Pausing` so the active
/// shot finishes and saves its film, then transitions cleanly to `Paused` without starting the next.
pub(super) async fn pause_loop(
    api: &Arc<Api>,
    project: &Arc<Project>,
    box_name: &str,
) -> Result<DirectorLoopView, Error> {
    let _access = vault::admit_root(&project.root).await?;
    project.require_view()?;
    let (box_id, _, _) = director_chat::resolve_video_box(project, box_name)?;
    let mut state = load_and_reconcile(api, project, &box_id)?.ok_or_else(|| {
        Error::new(
            Kind::Conflict,
            "director_loop_missing",
            "There is no active director loop on this video node.",
        )
    })?;
    match state.status {
        DirectorLoopStatus::Running => {
            state.status = DirectorLoopStatus::Pausing;
            state.status_message = "Pausing after the current shot finishes.".to_owned();
            save_state(project, &state)?;
            if let Some(active) = project
                .director_loop_active
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&box_id)
            {
                let _ = active.pause.send(true);
            }
            crate::events::project_changed(&project.folder.dir);
            Ok(state.to_view())
        }
        DirectorLoopStatus::Pausing | DirectorLoopStatus::Paused => Ok(state.to_view()),
        _ => Err(Error::new(
            Kind::Conflict,
            "director_loop_not_running",
            "This director loop is not currently running.",
        )),
    }
}

/// Prepare `"Go on"` (`POST .../director/loop/resume`): clears pause (`Paused -> Running`),
/// preserving exact `spent_usd_micros`, `renders_used`, `max_usd_micros`, and `allowed_shots`.
#[allow(clippy::type_complexity)]
pub(super) async fn prepare_resume(
    api: &Arc<Api>,
    project: &Arc<Project>,
    box_name: &str,
    req: DirectorLoopResume,
) -> Result<
    (
        DirectorLoopView,
        Option<(
            String,
            String,
            DirectorLoopState,
            LoopActiveGuard,
            watch::Receiver<bool>,
            watch::Receiver<bool>,
            Arc<Mutex<Option<RunId>>>,
        )>,
    ),
    Error,
> {
    api::calcifer::machine_set(&req.on)?;
    reject_any_rent(&req.on)?;

    // The machine it was approved for, or the one the person names now. Is that one gone, another that's ready is offered, and nothing starts.
    let (quote, other) = match kept(api, project, box_name).await? {
        Some((name, state)) => {
            let on = if req.on.is_empty() { &state.target_on } else { &req.on };
            let quote = quote_ready_machine_for_box(api, project, &name, &state.allowed_shots, on).await?;
            let same = quote.target_machine.is_some() && (quote.target_machine == state.target_machine || price_is(&quote, req.usd_micros_per_hour) && !req.on.is_empty());
            match quote.target_machine.is_some() {
                _ if same => (quote, None),
                true => (quote.clone(), Some(quote)),
                false => (quote, Some(quote_ready_machine_for_box(api, project, &name, &state.allowed_shots, &[]).await?).filter(|other| other.target_machine.is_some())),
            }
        }
        None => (ready_machine(api, project, &req.on)?, None),
    };

    let _access = vault::admit_root(&project.root).await?;
    project.require_view()?;
    let (box_id, live_name, _) = director_chat::resolve_video_box(project, box_name)?;
    if !is_loop_enabled(project, &box_id)? {
        return Err(Error::new(
            Kind::Conflict,
            "director_loop_disabled",
            "Auto-direct is turned off for this video node. Turn it on before resuming.",
        ));
    }
    let mut state = load_and_reconcile(api, project, &box_id)?.ok_or_else(|| {
        Error::new(
            Kind::Conflict,
            "director_loop_missing",
            "There is no director loop on this video node.",
        )
    })?;
    if state.status == DirectorLoopStatus::Stopped {
        return Err(Error::new(
            Kind::Conflict,
            "director_loop_stopped",
            "This director loop was stopped. Ask the Director to propose a new loop to render again.",
        ));
    }
    if state.status != DirectorLoopStatus::Paused {
        return Err(Error::new(
            Kind::Conflict,
            "director_loop_not_paused",
            "This director loop is not paused.",
        ));
    }
    if req.proposal_id.as_ref().is_some_and(|asked| *asked != state.proposal_id) {
        return Err(Error::new(Kind::Conflict, "director_loop_replaced", "Another director loop is paused here by now. Look at it, then go on."));
    }
    if state.allowed_shots.is_empty() {
        return Err(Error::new(
            Kind::Validation,
            "director_loop_empty_scope",
            "Cannot resume a director loop with an empty shot list.",
        ));
    }

    if let Some(other) = other {
        known_price(&other)?;
        let name = other.target_machine.clone().unwrap_or_default();
        let asked = match req.on.first() {
            Some(On::Machine(asked)) => Some(asked),
            _ => state.target_machine.as_ref(),
        };
        state.status_message = match asked {
            Some(asked) if *asked != name => format!("{asked} isn't ready any more, {name} is."),
            _ => format!("{name} has another price than was agreed to."),
        };
        state.other_machine = Some(DirectorLoopMachine { name, usd_micros_per_hour: other.hourly_usd_micros, estimated_per_render_usd_micros: other.estimated_per_render_usd_micros.filter(|_| !other.is_local_machine) });
        return waits(project, state);
    }
    if quote.target_machine.is_none() {
        state.other_machine = None;
        let was = state.target_machine.as_deref().unwrap_or("Its machine");
        let own = comes_up(api, project, &[]);
        state.status_message = match own {
            true => format!("{was} isn't ready any more. {IS_STARTING}: Go on once it's up, or Stop to end it."),
            false => format!("{was} isn't ready any more, and neither is another. The loop doesn't rent any: Go on once one is, or Stop to end it."),
        };
        let answer = waits(project, state);
        if own {
            starts_own(api, project, box_id);
        }
        return answer;
    }
    known_price(&quote)?;
    if let Some(sum) = req.max_usd_micros {
        state.max_usd_micros = sum;
    }
    if !quote.is_local_machine && state.max_usd_micros == 0 {
        return Err(Error::new(Kind::Validation, "director_loop_sum_missing", format!("This loop cost nothing until now, and {} costs something. Say how much it may spend in all.", quote.target_machine.as_deref().unwrap_or_default())));
    }
    state.other_machine = None;

    let (guard, cancel_rx, pause_rx, active_run) =
        LoopActiveGuard::acquire(project, &box_id, &state.proposal_id)?;

    let renders = state.max_renders;
    state.quoted(quote, renders);
    if !req.hub.is_empty() {
        state.hub = req.hub;
    }
    state.status = DirectorLoopStatus::Running;
    state.status_message = "Running director loop.".to_owned();
    save_state(project, &state)?;
    let view = state.to_view();
    keyed::answering(axum::http::StatusCode::OK, &view);
    crate::events::project_changed(&project.folder.dir);
    Ok((
        view,
        Some((box_id, live_name, state, guard, cancel_rx, pause_rx, active_run)),
    ))
}

/// Whether a machine costs what was shown for it.
fn price_is(quote: &ReadyMachineQuote, shown: Option<u64>) -> bool { quote.is_local_machine && shown.is_none() || quote.hourly_usd_micros.is_some() && quote.hourly_usd_micros == shown }

pub(super) const IS_STARTING: &str = "This computer's machine is starting";

/// Whether this computer's own machine, which sleeps until it's used, isn't up yet and the loop may go there.
fn comes_up(api: &Arc<Api>, project: &Project, on: &[On]) -> bool {
    let own = On::Machine("local".to_owned());
    let may = placement::candidates(api, &placement::Work::named(Some(&project.id), on)).is_ok_and(|found| found.machines.contains(&own));
    may && !own_is_up(api) && api::calcifer::local_usable("local").is_ok() && platform::Os::CURRENT.local_inference()
}

/// Whether it runs and has said what it has.
fn own_is_up(api: &Api) -> bool { api.machines.local_runs() && api.machines.frame("local").is_some_and(|frame| frame.booting.is_none()) }

/// Starts it. If it can't, box `box_id`'s loop says why.
fn starts_own(api: &Arc<Api>, project: &Arc<Project>, box_id: String) {
    let (machines, project) = (api.machines.clone(), project.clone());
    tokio::spawn(async move {
        let Err(why) = machines.local_up().await else { return };
        tracing::warn!("the director loop's start of this computer's machine: {}", why.message);
        if let Err(untold) = didnt_start(&project, &box_id, &why.message).await {
            tracing::warn!("the director loop couldn't say so: {}", untold.message);
        }
    });
}

/// Where box `box_id`'s loop says that this computer's machine is starting, it says now why it didn't.
pub(super) async fn didnt_start(project: &Project, box_id: &str, why: &str) -> Result<(), Error> {
    let _access = vault::admit_root(&project.root).await?;
    project.require_view()?;
    let Some(raw) = project.folder.director_loop(box_id)? else { return Ok(()) };
    let mut state: DirectorLoopState = serde_json::from_str(&raw).map_err(|e| Error::internal("director_loop_decode", e.to_string()))?;
    if state.status_message.contains(IS_STARTING) {
        state.status_message = format!("This computer's machine couldn't start: {why}");
        save_state(project, &state)?;
        crate::events::project_changed(&project.folder.dir);
    }
    Ok(())
}

/// It stays as it is, proposed or paused, and says why.
fn waits<T>(project: &Arc<Project>, state: DirectorLoopState) -> Result<(DirectorLoopView, Option<T>), Error> {
    save_state(project, &state)?;
    let view = state.to_view();
    keyed::answering(axum::http::StatusCode::OK, &view);
    crate::events::project_changed(&project.folder.dir);
    Ok((view, None))
}

/// Spawn detached autonomous director loop execution on `project.spawn` (for HTTP start/resume
/// and deterministic tests), returning `(initial_view, completion_rx)`.
pub(super) async fn spawn_start_with<F, E>(
    api: &Arc<Api>,
    project: &Arc<Project>,
    box_name: &str,
    req: DirectorLoopStart,
    make_model: F,
    executor: Arc<E>,
) -> Result<(DirectorLoopView, Option<oneshot::Receiver<Result<DirectorLoopView, Error>>>), Error>
where
    F: FnOnce(
        watch::Receiver<bool>,
        Vec<On>,
        String,
        Arc<Mutex<Option<RunId>>>,
        OnRunBegan,
    ) -> Arc<dyn DirectorModel>,
    E: LoopExecutor + 'static,
{
    spawn_start_with_rounds(api, project, box_name, req, make_model, executor, None).await
}

/// `spawn_start_with` with an optional explicit `max_rounds_override` (used by tests verifying
/// clean terminal status on `max_rounds`).
pub(super) async fn spawn_start_with_rounds<F, E>(
    api: &Arc<Api>,
    project: &Arc<Project>,
    box_name: &str,
    req: DirectorLoopStart,
    make_model: F,
    executor: Arc<E>,
    max_rounds_override: Option<usize>,
) -> Result<(DirectorLoopView, Option<oneshot::Receiver<Result<DirectorLoopView, Error>>>), Error>
where
    F: FnOnce(
        watch::Receiver<bool>,
        Vec<On>,
        String,
        Arc<Mutex<Option<RunId>>>,
        OnRunBegan,
    ) -> Arc<dyn DirectorModel>,
    E: LoopExecutor + 'static,
{
    let (view, runner) = prepare_start(api, project, box_name, req).await?;
    let Some((box_id, live_name, state, guard, cancel_rx, pause_rx, active_run)) = runner else {
        return Ok((view, None));
    };
    let (vlm_dispatched, vlm_on_began) = make_run_began_tracker(project, &box_id);
    let model = make_model(
        cancel_rx.clone(),
        state.target_on.clone(),
        state.hub.clone(),
        active_run.clone(),
        vlm_on_began,
    );
    let (tx, rx) = oneshot::channel();
    let api_bg = api.clone();
    let project_bg = project.clone();
    project.spawn(async move {
        let _activity = api_bg.projects.track_submit(&api_bg, &project_bg.root);
        let res = execute_autonomous_loop_inner(
            api_bg,
            project_bg,
            box_id,
            live_name,
            state,
            guard,
            cancel_rx,
            pause_rx,
            active_run,
            vlm_dispatched,
            model.as_ref(),
            executor.as_ref(),
            max_rounds_override,
        )
        .await;
        let _ = tx.send(res);
    });
    Ok((view, Some(rx)))
}

/// Spawn detached resume execution on `project.spawn`, returning `(resumed_view, completion_rx)`.
pub(super) async fn spawn_resume_with<F, E>(
    api: &Arc<Api>,
    project: &Arc<Project>,
    box_name: &str,
    req: DirectorLoopResume,
    make_model: F,
    executor: Arc<E>,
) -> Result<(DirectorLoopView, Option<oneshot::Receiver<Result<DirectorLoopView, Error>>>), Error>
where
    F: FnOnce(
        watch::Receiver<bool>,
        Vec<On>,
        String,
        Arc<Mutex<Option<RunId>>>,
        OnRunBegan,
    ) -> Arc<dyn DirectorModel>,
    E: LoopExecutor + 'static,
{
    let (view, runner) = prepare_resume(api, project, box_name, req).await?;
    let Some((box_id, live_name, state, guard, cancel_rx, pause_rx, active_run)) = runner else {
        return Ok((view, None));
    };
    let (vlm_dispatched, vlm_on_began) = make_run_began_tracker(project, &box_id);
    let model = make_model(
        cancel_rx.clone(),
        state.target_on.clone(),
        state.hub.clone(),
        active_run.clone(),
        vlm_on_began,
    );
    let (tx, rx) = oneshot::channel();
    let api_bg = api.clone();
    let project_bg = project.clone();
    project.spawn(async move {
        let _activity = api_bg.projects.track_submit(&api_bg, &project_bg.root);
        let res = execute_autonomous_loop_inner(
            api_bg,
            project_bg,
            box_id,
            live_name,
            state,
            guard,
            cancel_rx,
            pause_rx,
            active_run,
            vlm_dispatched,
            model.as_ref(),
            executor.as_ref(),
            None,
        )
        .await;
        let _ = tx.send(res);
    });
    Ok((view, Some(rx)))
}

// ============================================================================
// Core Approved Loop Runner
// ============================================================================

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RenderShotArgs {
    shot_id: String,
    #[serde(default)]
    reason: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AcceptShotArgs {
    shot_id: String,
    #[serde(default)]
    film_id: Option<String>,
    reason: String,
    #[serde(default)]
    differs: Option<String>,
    #[serde(default)]
    continuity_patch: Option<timeline_edit::ContinuityLedgerPatch>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExtractAnchorArgs {
    shot_id: String,
    label: String,
    subject: String,
    #[serde(default)]
    at_s: Option<f64>,
    #[serde(default)]
    place: bool,
    target_shot_ids: Vec<String>,
}

struct WatchHistoryEntry {
    msg_index: usize,
    shot_key: String,
    film_id: String,
    digests: Vec<String>,
    compacted: bool,
    /// Qwen4 was asked with these pictures among its messages.
    seen: bool,
    /// Among them is one of what the film has to match (`director_compare`): accepting it says what differs.
    compared: bool,
}

/// Why a film needs no look before its shot is made again.
#[derive(Clone, Copy, PartialEq)]
enum Known {
    /// It was of other words already as the run began: there's nothing to judge.
    Outdated,
    /// It was accepted in this run.
    Accepted,
}

/// The look at `film_id` that Qwen4 still has before it: its pictures are among the messages, and it has been asked with them. No other look counts, not one from
/// before a pause, nor one of the same answer, nor one whose pictures gave way to others.
fn in_view<'a>(looks: &'a [WatchHistoryEntry], shot_key: &str, film_id: &str) -> Option<&'a WatchHistoryEntry> {
    looks.iter().rev().find(|look| look.seen && !look.compacted && look.shot_key == shot_key && look.film_id == film_id)
}

fn compact_watch_history(
    messages: &mut [Value],
    entries: &mut [WatchHistoryEntry],
    accepted_shot_key: Option<&str>,
) -> (Vec<String>, BTreeSet<String>) {
    let mut released = Vec::new();
    if let Some(shot_key) = accepted_shot_key {
        for entry in entries.iter_mut() {
            if !entry.compacted && entry.shot_key == shot_key {
                entry.compacted = true;
                released.extend(entry.digests.iter().cloned());
                if let Some(obj) = messages.get_mut(entry.msg_index).and_then(Value::as_object_mut) {
                    obj.remove("images");
                    obj.insert(
                        "text".into(),
                        Value::String(format!(
                            "[Watched frames compacted: shot {} film {} accepted]",
                            entry.shot_key, entry.film_id
                        )),
                    );
                }
            }
        }
    }

    // Enforce global live watch image ceiling (`MAX_LIVE_WATCH_IMAGES = 12`) oldest-first.
    let mut live_total: usize = entries
        .iter()
        .filter(|e| !e.compacted)
        .map(|e| e.digests.len())
        .sum();
    for entry in entries.iter_mut() {
        if live_total <= MAX_LIVE_WATCH_IMAGES {
            break;
        }
        if !entry.compacted {
            entry.compacted = true;
            live_total = live_total.saturating_sub(entry.digests.len());
            released.extend(entry.digests.iter().cloned());
            if let Some(obj) = messages.get_mut(entry.msg_index).and_then(Value::as_object_mut) {
                obj.remove("images");
                obj.insert(
                    "text".into(),
                    Value::String(format!(
                        "[Watched frames compacted: shot {} film {} superseded]",
                        entry.shot_key, entry.film_id
                    )),
                );
            }
        }
    }

    let still_needed: BTreeSet<String> = entries
        .iter()
        .filter(|e| !e.compacted)
        .flat_map(|e| e.digests.iter().cloned())
        .collect();
    (released, still_needed)
}

/// Verify that `edit_video_timeline` ops stay strictly inside `state.allowed_shots` (never
/// deleting any shot, never modifying unapproved shots, and never altering `edit_sources`,
/// `audio_tracks`, or clips outside the approved shots).
fn check_loop_edit_scope(
    state: &DirectorLoopState,
    current_tl: Option<&Timeline>,
    ops: &[timeline_edit::TimelineOp],
) -> Result<(), String> {
    use timeline_edit::TimelineOp;
    for op in ops {
        match op {
            TimelineOp::UpsertShot { id, .. } => {
                if !state.is_shot_allowed(id) {
                    return Err(format!(
                        "Shot `{id}` is outside this director loop's approved shot scope."
                    ));
                }
            }
            TimelineOp::DeleteShot { id, .. } => {
                return Err(format!(
                    "The autonomous director loop cannot delete shot `{id}`."
                ));
            }
            TimelineOp::SetKeyframes { shot_id, .. } | TimelineOp::SetRefs { shot_id, .. } => {
                if !state.is_shot_allowed(shot_id) {
                    return Err(format!(
                        "Shot `{shot_id}` is outside this director loop's approved shot scope."
                    ));
                }
            }
            TimelineOp::UpsertClip { clip } => {
                if !state.is_shot_allowed(&clip.shot_id) {
                    return Err(format!(
                        "Clip shot `{}` is outside this director loop's approved shot scope.",
                        clip.shot_id
                    ));
                }
                if let Some(tl) = current_tl
                    && let Some(existing) = tl
                        .clips
                        .iter()
                        .find(|c| name_key(&c.id) == name_key(&clip.id))
                    && !state.is_shot_allowed(&existing.shot_id)
                {
                    return Err(format!(
                        "Clip `{}` belongs to unapproved shot `{}` and cannot be modified.",
                        existing.id, existing.shot_id
                    ));
                }
            }
            TimelineOp::DeleteClip { id } => {
                let allowed_clip = current_tl.and_then(|tl| {
                    tl.clips
                        .iter()
                        .find(|c| name_key(&c.id) == name_key(id))
                        .map(|c| state.is_shot_allowed(&c.shot_id))
                });
                if allowed_clip != Some(true) {
                    return Err(format!(
                        "Clip `{id}` is outside this director loop's approved shots and cannot be deleted."
                    ));
                }
            }
            TimelineOp::SetBoundary { clip_id, .. } => {
                let allowed_clip = current_tl.and_then(|tl| {
                    tl.clips
                        .iter()
                        .find(|c| name_key(&c.id) == name_key(clip_id))
                        .map(|c| state.is_shot_allowed(&c.shot_id))
                });
                if allowed_clip != Some(true) {
                    return Err(format!(
                        "Boundary on clip `{clip_id}` is outside this director loop's approved shots."
                    ));
                }
            }
            TimelineOp::UpsertEditSource { .. } | TimelineOp::DeleteEditSource { .. } => {
                return Err(
                    "The autonomous director loop cannot add, remove, or modify edit_sources."
                        .to_owned(),
                );
            }
            TimelineOp::UpsertAudioTrack { .. } | TimelineOp::DeleteAudioTrack { .. } => {
                return Err(
                    "The autonomous director loop cannot add, remove, or modify audio_tracks."
                        .to_owned(),
                );
            }
            TimelineOp::ReplacePlan { .. } => {
                return Err(
                    "The autonomous director loop cannot use `replace_plan`; use targeted ops (`upsert_shot`, `set_refs`, `set_keyframes`, `upsert_clip`, `set_boundary`, `update_continuity_ledger`) on approved shots only."
                        .to_owned(),
                );
            }
            TimelineOp::UpdateContinuityLedger { .. } => {}
        }
    }
    Ok(())
}

/// Post-apply structural diff guard ensuring NO op (including `replace_plan`) altered any field of
/// an unapproved shot, deleted or added any shot, or altered `edit_sources`, `audio_tracks`, or
/// clips belonging to unapproved shots.
fn check_loop_timeline_diff(
    state: &DirectorLoopState,
    before_opt: Option<&Timeline>,
    after: &Timeline,
) -> Result<(), String> {
    let Some(before) = before_opt else {
        return Ok(());
    };
    let after_by_key: BTreeMap<String, &Shot> = after
        .shots
        .iter()
        .map(|s| (name_key(&s.id), s))
        .collect();
    let before_keys: BTreeSet<String> = before.shots.iter().map(|s| name_key(&s.id)).collect();

    for b_shot in &before.shots {
        let key = name_key(&b_shot.id);
        let Some(a_shot) = after_by_key.get(&key) else {
            return Err(format!(
                "The autonomous director loop cannot delete or remove shot `{}`.",
                b_shot.id
            ));
        };
        if !state.is_shot_allowed(&b_shot.id) {
            let mut b_clean = b_shot.clone();
            b_clean.take = None;
            let mut a_clean = (*a_shot).clone();
            a_clean.take = None;
            if b_clean != a_clean {
                return Err(format!(
                    "Shot `{}` is outside this director loop's approved shot scope and cannot be modified.",
                    b_shot.id
                ));
            }
        }
    }
    for a_shot in &after.shots {
        if !before_keys.contains(&name_key(&a_shot.id)) {
            return Err(format!(
                "The autonomous director loop cannot add shot `{}`.",
                a_shot.id
            ));
        }
    }
    if before.edit_sources != after.edit_sources {
        return Err(
            "The autonomous director loop cannot add, remove, or modify edit_sources.".to_owned(),
        );
    }
    if before.audio_tracks != after.audio_tracks {
        return Err(
            "The autonomous director loop cannot add, remove, or modify audio_tracks.".to_owned(),
        );
    }
    let before_unapproved_clips: Vec<_> = before
        .clips
        .iter()
        .filter(|c| !state.is_shot_allowed(&c.shot_id))
        .collect();
    let after_unapproved_clips: Vec<_> = after
        .clips
        .iter()
        .filter(|c| !state.is_shot_allowed(&c.shot_id))
        .collect();
    if before_unapproved_clips != after_unapproved_clips {
        return Err(
            "The autonomous director loop cannot add, remove, or modify clips outside the approved shots."
                .to_owned(),
        );
    }
    Ok(())
}

enum LoopEditTxOutcome {
    Applied(timeline_edit::AppliedTimelineEdit, Option<Timeline>),
    ValidationErrors(Vec<timeline_edit::TimelineValidationError>),
    ScopeRejected(String),
}

/// Apply validated `EditVideoTimelineArgs` inside a loop under the loop's single `message_undo_tag`,
/// strictly honoring user-authored and locked continuity notes via `functions::timeline_takes` +
/// `chat_asked::check_takes`.
#[allow(clippy::too_many_arguments)]
async fn apply_loop_timeline_edit(
    project: &Arc<Project>,
    box_id: &str,
    box_name: &str,
    state: &DirectorLoopState,
    parsed_args: &timeline_edit::EditVideoTimelineArgs,
    own_notes: &mut timeline_edit::Notes,
    message_undo_tag: &str,
    model: &dyn DirectorModel,
    base_input: &Map<String, Value>,
    cancel_rx: &mut watch::Receiver<bool>,
) -> Result<Did, Error> {
    let (live_name, note_takes, scope_err) = {
        let _access = vault::admit_root(&project.root).await?;
        project.require_view()?;
        let (live_name, _, current_tl) = director_chat::current_box_by_id(project, box_id, box_name)?;
        if let Err(why) = check_loop_edit_scope(state, current_tl.as_ref(), &parsed_args.ops) {
            (live_name, None, Some(why))
        } else {
            // Check continuity-note protection via `functions::timeline_takes` (treating approved
            // shots' prompts as authorized by the loop grant while protecting user-authored notes!).
            let own_shots: BTreeSet<String> = state.allowed_shots.iter().map(|s| name_key(s)).collect();
            let own_prompts: BTreeMap<String, String> = current_tl
                .as_ref()
                .map(|tl| {
                    tl.shots
                        .iter()
                        .filter(|s| own_shots.contains(&name_key(&s.id)))
                        .map(|s| (name_key(&s.id), s.prompt.clone()))
                        .collect()
                })
                .unwrap_or_default();
            let rendered = project
                .folder
                .reading_lock(|lock| director_chat::rendered_shots_of(lock, &live_name))?;
            let takes = functions::timeline_takes(
                &live_name,
                current_tl.as_ref(),
                &parsed_args.ops,
                &own_shots,
                &own_prompts,
                own_notes,
                &rendered,
            );
            (live_name, takes, None)
        }
    };

    if let Some(why) = scope_err {
        return Ok(Did::failed(why.clone(), why));
    }

    if let Some(takes) = note_takes {
        // User-authored continuity note (or deleting a rendered shot) requires explicit user ask!
        let run_check = |input: Map<String, Value>| {
            async move {
                let normalized = director_chat::normalize_input_for_ask(input);
                model
                    .raw_ask(normalized)
                    .await
                    .map(director_chat::normalize_ask_result)
            }
            .boxed()
        };
        let takes_slice = [&takes];
        let verdict = tokio::select! {
            biased;
            () = wait_flag(cancel_rx) => Asked::No,
            checked = chat_asked::check_takes(
                base_input,
                &[],
                "",
                &takes_slice,
                &run_check,
            ) => checked.ok().and_then(|v| v.into_iter().next()).unwrap_or(Asked::No),
        };
        if verdict != Asked::Yes {
            return Ok(verdict.not_done(&takes, &[]));
        }
    }

    let _access = vault::admit_root(&project.root).await?;
    project.require_view()?;
    let edit_tags = vec![message_undo_tag.to_owned()];
    let outcome: Result<LoopEditTxOutcome, Error> =
        history::as_director(&live_name, edit_tags, None, async {
            project.folder.act(|| {
                let lock = project.folder.lock()?;
                project.folder.edit(|written| {
                    let idx = written
                        .boxes
                        .iter()
                        .position(|b| !box_id.is_empty() && b.id == box_id)
                        .or_else(|| written.find(&live_name))
                        .ok_or_else(|| {
                            Error::new(Kind::NotFound, "asset_unknown", "Video node no longer exists.")
                        })?;
                    let name_now = written.boxes[idx].name.clone();
                    let current_tl_now = written.boxes[idx]
                        .get(VIDEO_TIMELINE)
                        .filter(|v| !v.is_null())
                        .and_then(|v| Timeline::from_value(v).ok());
                    let ctx = timeline_edit::ProjectContext::from_snapshot_for_box(
                        &project.folder,
                        written,
                        &lock,
                        Some(&name_now),
                    );
                    match timeline_edit::apply_and_validate(parsed_args, current_tl_now.as_ref(), &ctx) {
                        Ok(applied) => {
                            if let Err(why) = check_loop_timeline_diff(
                                state,
                                current_tl_now.as_ref(),
                                &applied.timeline,
                            ) {
                                return Ok(LoopEditTxOutcome::ScopeRejected(why));
                            }
                            let tl_value = serde_json::to_value(&applied.timeline).map_err(|e| {
                                Error::internal(
                                    "timeline_serialize",
                                    format!("Failed to serialize video_timeline: {e}"),
                                )
                            })?;
                            history::set_director_words(&applied.summary);
                            written.boxes[idx].set(VIDEO_TIMELINE, tl_value);
                            Ok(LoopEditTxOutcome::Applied(applied, current_tl_now))
                        }
                        Err(errs) => Ok(LoopEditTxOutcome::ValidationErrors(errs)),
                    }
                })
            })
        })
        .await;

    match outcome? {
        LoopEditTxOutcome::Applied(applied, prior_tl) => {
            let before = timeline_edit::notes(prior_tl.as_ref().and_then(|tl| tl.continuity.as_ref()));
            own_notes.extend(
                timeline_edit::notes(applied.timeline.continuity.as_ref())
                    .into_iter()
                    .filter(|(on, says)| before.get(on) != Some(says)),
            );
            crate::events::project_changed(&project.folder.dir);
            Ok(Did {
                output: applied.confirmation_json().to_string(),
                said: applied.summary,
                ..Did::default()
            })
        }
        LoopEditTxOutcome::ScopeRejected(why) => Ok(Did::failed(why.clone(), why)),
        LoopEditTxOutcome::ValidationErrors(errs) => {
            let body = timeline_edit::format_rejection_json(&errs, 1, 3, false, false);
            Ok(Did::failed(
                body.to_string(),
                format!("Timeline edit rejected ({} issues)", errs.len()),
            ))
        }
    }
}

async fn wait_flag(rx: &mut watch::Receiver<bool>) {
    if *rx.borrow() {
        return;
    }
    let _ = rx.wait_for(|&v| v).await;
}

/// Runs the loop to its end and writes that down, an error's too: only a Cozy that was closed leaves it `Running`.
#[allow(clippy::too_many_arguments)]
async fn execute_autonomous_loop_inner(
    api: Arc<Api>,
    project: Arc<Project>,
    box_id: String,
    box_name: String,
    mut state: DirectorLoopState,
    _guard: LoopActiveGuard,
    cancel_rx: watch::Receiver<bool>,
    pause_rx: watch::Receiver<bool>,
    active_run: Arc<Mutex<Option<RunId>>>,
    vlm_dispatched_run: Arc<Mutex<Option<String>>>,
    model: &dyn DirectorModel,
    executor: &dyn LoopExecutor,
    max_rounds_override: Option<usize>,
) -> Result<DirectorLoopView, Error> {
    let ran = run_approved_loop(
        api.clone(), project.clone(), box_id.clone(), box_name.clone(), &mut state, cancel_rx, pause_rx, active_run, vlm_dispatched_run, model, executor, max_rounds_override,
    )
    .await;
    let Err(why) = ran else { return Ok(state.to_view()) };
    if closing(&api, &project) {
        return Err(why);
    }
    {
        let _access = vault::admit_root(&project.root).await?;
        project.require_view()?;
        // What was under way when it failed is known only there, and is counted once it has ended.
        if let Some(raw) = project.folder.director_loop(&box_id)?
            && let Ok(kept) = serde_json::from_str::<DirectorLoopState>(&raw)
        {
            state.in_flight_run_id = kept.in_flight_run_id;
            state.in_flight_shot = kept.in_flight_shot;
        }
        state.status = DirectorLoopStatus::Paused;
        state.status_message = format!("This stopped because of an error: {} Click Go on to try again, or Stop to end.", why.message);
        save_state(&project, &state)?;
    }
    let turns = director_chat::load_turns(&project, &box_id).unwrap_or_default();
    let (mut ord, mut last) = (turns.last().map_or(1, |(row, _)| row.ord + 1), turns.last().map(|(row, _)| row.turn_id.clone()));
    let turn = Turn { after: last.clone(), ended: state.status_message.clone(), functions: loop_function_names(), ..Turn::default() };
    let tag = state.message_undo_tag.clone().unwrap_or_default();
    // Its box may be what's gone.
    let _ = persist_loop_and_turn(&project, &box_id, &box_name, &state, &mut ord, &mut last, turn, String::new(), false, &tag).await;
    crate::events::project_settled(&project.folder.dir);
    Ok(state.to_view())
}

/// Core Autonomous Director Loop execution engine (runs under `LoopActiveGuard`).
#[allow(clippy::too_many_arguments)]
async fn run_approved_loop(
    api: Arc<Api>,
    project: Arc<Project>,
    box_id: String,
    box_name: String,
    state: &mut DirectorLoopState,
    mut cancel_rx: watch::Receiver<bool>,
    pause_rx: watch::Receiver<bool>,
    active_run: Arc<Mutex<Option<RunId>>>,
    vlm_dispatched_run: Arc<Mutex<Option<String>>>,
    model: &dyn DirectorModel,
    executor: &dyn LoopExecutor,
    max_rounds_override: Option<usize>,
) -> Result<(), Error> {
    // The shot that was being made as Cozy closed comes first.
    if let Some(shot) = state.in_flight_shot.clone() {
        state.current_shot_id = Some(shot.shot_id.clone());
        save_state(&project, state)?;
        if !wait_until(&api, &project, &mut cancel_rx, || Ok(!is_owed(&project, &shot.take)?)).await? {
            stop_shot(&api, &project, &shot.take);
        }
        let _access = vault::admit_root(&project.root).await?;
        project.require_view()?;
        settle_shot(&api, &project, state)?;
        save_state(&project, state)?;
    }
    let message_undo_tag = state
        .message_undo_tag
        .clone()
        .unwrap_or_else(|| format!("director_loop:{}", state.proposal_id));
    state.message_undo_tag = Some(message_undo_tag.clone());

    let system_prompt = format!(
        "{}\n\n{AUTONOMOUS_LOOP_RUBRIC}",
        director_chat::static_system_prompt()
    );
    let tools = loop_tool_schemas();
    let fn_names = loop_function_names();
    let max_rounds = max_rounds_override
        .unwrap_or_else(|| (state.max_renders as usize).saturating_mul(6).clamp(16, 120))
        .max(1);

    // The person may have changed or chosen something while it was paused.
    fallen_out(&project, &box_id, &box_name, state).await?;
    let (mut messages, mut next_ord, mut last_turn_id) = {
        let _access = vault::admit_root(&project.root).await?;
        project.require_view()?;
        let existing = director_chat::load_turns(&project, &box_id)?;
        let hist = director_chat::build_history_state(&project.id, &existing);
        let ord = existing.last().map_or(1, |(r, _)| r.ord + 1);
        let after = existing.last().map(|(r, _)| r.turn_id.clone());
        let (live_name, _, _) = director_chat::current_box_by_id(&project, &box_id, &box_name)?;
        let sync = director_sync::build_sync_block(&project.folder, &box_id, &live_name, None)?;
        let mut msgs = hist.messages;
        let remaining: Vec<String> = state
            .allowed_shots
            .iter()
            .filter(|s| !state.accepted_shots.contains_key(&name_key(s)))
            .cloned()
            .collect();
        let unwatched: Vec<&str> = remaining
            .iter()
            .filter(|shot| plays_now(&project, &live_name, shot).ok().flatten().is_some_and(|film| state.latest_film_by_shot.get(&name_key(shot)) == Some(&film)))
            .map(String::as_str)
            .collect();
        let prompt = format!(
            "{}\n\n[Approved Director Loop]\nApproved shots: {}\nRemaining unaccepted shots: {}\nRenders used: {}/{}\nMax retries per shot: {}\nRendered, and to be watched first: {}\nBegin executing the approved loop in topological order.",
            sync.told,
            state.allowed_shots.join(", "),
            remaining.join(", "),
            state.renders_used,
            state.max_renders,
            state.max_retries_per_shot,
            match unwatched.is_empty() {
                true => "none".to_owned(),
                false => unwatched.join(", "),
            },
        );
        msgs.push(json!({ "role": "user", "text": prompt }));
        (msgs, ord, after)
    };

    let mut own_notes = timeline_edit::Notes::new();
    let mut watch_entries: Vec<WatchHistoryEntry> = Vec::new();
    // Films that need no look before their shot is made again.
    let mut known_films: BTreeMap<String, Known> = {
        let _access = vault::admit_root(&project.root).await?;
        project.require_view()?;
        let (live_name, _, _) = director_chat::current_box_by_id(&project, &box_id, &box_name)?;
        let mut outdated = BTreeMap::new();
        for shot in &state.allowed_shots {
            if let Some(film) = state.latest_film_by_shot.get(&name_key(shot)) && plays_now(&project, &live_name, shot)?.as_ref() != Some(film) {
                outdated.insert(film.clone(), Known::Outdated);
            }
        }
        outdated
    };

    let tools_payload = json!({ "functions": tools, "choice": "auto" });
    let base_input = director_chat::build_qwen4_ask_input(DirectorModelRequest {
        system: system_prompt.clone(),
        tools: tools_payload.clone(),
        messages: Vec::new(),
    });

    for round in 0..max_rounds {
        let is_last_round = round + 1 == max_rounds;
        count_ended(&api, &project, state);
        if *cancel_rx.borrow() {
            state.status = DirectorLoopStatus::Stopped;
            state.status_message =
                "Stopped by user. Starting again requires a new approval.".to_owned();
            break;
        }
        if *pause_rx.borrow() || state.status == DirectorLoopStatus::Pausing {
            state.status = DirectorLoopStatus::Paused;
            if state.status_message.is_empty()
                || state.status_message.starts_with("Pausing")
                || state.status_message.starts_with("Running")
            {
                state.status_message =
                    "Paused after current shot. Click Go on to continue or Stop to end.".to_owned();
            }
            break;
        }
        if state.status != DirectorLoopStatus::Running {
            break;
        }
        if state.all_shots_accepted() {
            state.status = DirectorLoopStatus::Completed;
            state.status_message = "All approved shots rendered, inspected, and accepted.".to_owned();
            break;
        }

        // Check USD budget BEFORE starting each Qwen-4 review/planning step (`cl-1848`).
        let est_vlm = if state.is_local_machine {
            0
        } else {
            state.estimated_per_vlm_usd_micros
        };
        if state.usd_cap_exceeded(est_vlm) {
            {
                let _access = vault::admit_root(&project.root).await?;
                project.require_view()?;
                let (live_name, _, _) =
                    director_chat::current_box_by_id(&project, &box_id, &box_name)?;
                state.candidate_films = build_candidate_films(&project, &live_name, state, None);
            }
            state.status = DirectorLoopStatus::BudgetReached;
            state.status_message = format!(
                "USD budget reached (${:.4} spent + ${:.4} estimated Qwen-4 review exceeds ${:.4} cap).",
                state.spent_usd_micros as f64 / 1_000_000.0,
                est_vlm as f64 / 1_000_000.0,
                state.max_usd_micros as f64 / 1_000_000.0,
            );
            let after = last_turn_id.clone();
            let _ = persist_loop_and_turn(
                &project,
                &box_id,
                &box_name,
                state,
                &mut next_ord,
                &mut last_turn_id,
                Turn {
                    after,
                    ended: state.status_message.clone(),
                    functions: fn_names.clone(),
                    ..Turn::default()
                },
                String::new(),
                false,
                &message_undo_tag,
            )
            .await;
            break;
        }

        *vlm_dispatched_run
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        if est_vlm > 0 {
            let _access = vault::admit_root(&project.root).await?;
            project.require_view()?;
            state.in_flight_reserved_usd_micros = est_vlm;
            state.in_flight_run_id = None;
            save_state(&project, state)?;
        }

        let reply = tokio::select! {
            biased;
            () = wait_flag(&mut cancel_rx) => {
                let dispatched = vlm_dispatched_run
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take();
                let side_cost = model.take_side_cost_usd_micros();
                let vlm_cost = if side_cost > 0 {
                    side_cost
                } else if let Some(rid) = dispatched.as_deref() {
                    meter_run_usd_micros(&api, &project, rid, est_vlm)
                } else {
                    0
                };
                state.spent_usd_micros = state.spent_usd_micros.saturating_add(vlm_cost);
                state.in_flight_reserved_usd_micros = 0;
                state.in_flight_run_id = None;
                state.status = DirectorLoopStatus::Stopped;
                state.status_message =
                    "Stopped by user. Starting again requires a new approval.".to_owned();
                break;
            }
            res = model.complete(DirectorModelRequest {
                system: system_prompt.clone(),
                tools: tools_payload.clone(),
                messages: messages.clone(),
            }) => match res {
                Ok(reply) => {
                    watch_entries.iter_mut().filter(|look| !look.compacted).for_each(|look| look.seen = true);
                    let dispatched = vlm_dispatched_run
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .take();
                    let run_id_for_meter = reply.run_id.as_deref().or(dispatched.as_deref());
                    let step_cost = match reply.metered_usd_micros {
                        Some(c) => c,
                        None => match run_id_for_meter {
                            Some(rid) => meter_run_usd_micros(&api, &project, rid, est_vlm),
                            None => 0,
                        },
                    };
                    let side_cost = model.take_side_cost_usd_micros();
                    state.spent_usd_micros = state
                        .spent_usd_micros
                        .saturating_add(step_cost)
                        .saturating_add(side_cost);
                    state.in_flight_reserved_usd_micros = 0;
                    state.in_flight_run_id = None;
                    reply
                }
                Err(err) if closing(&api, &project) => return Err(err),
                Err(_) if *cancel_rx.borrow() => {
                    let dispatched = vlm_dispatched_run
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .take();
                    let side_cost = model.take_side_cost_usd_micros();
                    let vlm_cost = if side_cost > 0 {
                        side_cost
                    } else if let Some(rid) = dispatched.as_deref() {
                        meter_run_usd_micros(&api, &project, rid, est_vlm)
                    } else {
                        0
                    };
                    state.spent_usd_micros = state.spent_usd_micros.saturating_add(vlm_cost);
                    state.in_flight_reserved_usd_micros = 0;
                    state.in_flight_run_id = None;
                    state.status = DirectorLoopStatus::Stopped;
                    state.status_message =
                        "Stopped by user. Starting again requires a new approval.".to_owned();
                    break;
                }
                Err(err) => {
                    let dispatched = vlm_dispatched_run
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .take();
                    let side_cost = model.take_side_cost_usd_micros();
                    let vlm_cost = if side_cost > 0 {
                        side_cost
                    } else if let Some(rid) = dispatched.as_deref() {
                        meter_run_usd_micros(&api, &project, rid, est_vlm)
                    } else {
                        0
                    };
                    state.spent_usd_micros = state.spent_usd_micros.saturating_add(vlm_cost);
                    state.in_flight_reserved_usd_micros = 0;
                    state.in_flight_run_id = None;
                    state.status = DirectorLoopStatus::Paused;
                    state.status_message = format!("Director model error: {}", err.message);
                    let after = last_turn_id.clone();
                    let _ = persist_loop_and_turn(
                        &project,
                        &box_id,
                        &box_name,
                        state,
                        &mut next_ord,
                        &mut last_turn_id,
                        Turn {
                            after,
                            ended: state.status_message.clone(),
                            functions: fn_names.clone(),
                            ..Turn::default()
                        },
                        String::new(),
                        false,
                        &message_undo_tag,
                    )
                    .await;
                    return Ok(());
                }
            }
        };

        let mut turn = Turn {
            after: last_turn_id.clone(),
            thinking: reply.thinking.clone(),
            room: reply.room,
            functions: fn_names.clone(),
            calls: reply
                .calls
                .into_iter()
                .map(|c| Called {
                    own: fn_names.contains(&c.name),
                    ..c
                })
                .collect(),
            ..Turn::default()
        };

        let mut assistant_msg = json!({
            "role": "assistant",
            "text": reply.answer_text,
        });
        if !turn.calls.is_empty() {
            assistant_msg["calls"] = Value::Array(
                turn.calls
                    .iter()
                    .map(|c| json!({ "id": c.id, "name": c.name, "arguments": c.arguments }))
                    .collect(),
            );
            if !turn.thinking.is_empty() {
                assistant_msg["thinking"] = json!(turn.thinking);
            }
        }
        messages.push(assistant_msg);

        let mut step_committed_timeline = false;
        let mut halt_loop = false;
        // What Qwen4 is to know before its next step of shots that aren't as it left them.
        let mut again: Vec<String> = Vec::new();
        let calls_snapshot = turn.calls.clone();

        for call in &calls_snapshot {
            if *cancel_rx.borrow() {
                state.status = DirectorLoopStatus::Stopped;
                state.status_message =
                    "Stopped by user. Starting again requires a new approval.".to_owned();
                halt_loop = true;
                break;
            }

            let mut watch_images_for_msg: Option<(String, String, Vec<String>, bool)> = None;
            if matches!(call.name.as_str(), RENDER_SHOT_TOOL | ACCEPT_SHOT_TOOL) {
                again.extend(fallen_out(&project, &box_id, &box_name, state).await?);
            }

            let did: Did = match call.name.as_str() {
                "list_boxes" | "read_box" | "look_at" => {
                    let _access = vault::admit_root(&project.root).await?;
                    project.require_view()?;
                    director_chat::execute_read_only_tool(&api, &project, &call.name, &call.arguments)
                        .await
                }
                timeline_edit::TOOL_NAME => match timeline_edit::parse_args(&call.arguments) {
                    Err(errs) => {
                        let body = timeline_edit::format_rejection_json(&errs, 1, 3, false, false);
                        Did::failed(body.to_string(), "Invalid timeline edit arguments")
                    }
                    Ok(parsed_args) => {
                        let res = apply_loop_timeline_edit(
                            &project,
                            &box_id,
                            &box_name,
                            state,
                            &parsed_args,
                            &mut own_notes,
                            &message_undo_tag,
                            model,
                            &base_input,
                            &mut cancel_rx,
                        )
                        .await?;
                        if !res.failed {
                            step_committed_timeline = true;
                        }
                        res
                    }
                },
                RENDER_SHOT_TOOL => {
                    let parsed: Result<RenderShotArgs, _> = serde_json::from_str(&call.arguments);
                    match parsed {
                        Err(err) => Did::failed(
                            format!("Invalid render_shot arguments: {err}"),
                            "Invalid render_shot arguments",
                        ),
                        Ok(args) => {
                            let shot_key = name_key(&args.shot_id);
                            // The person's own render of this video goes first: it may be this very shot, and is no try of the loop.
                            let busy = || is_rendering(&project, &box_id, &box_name);
                            if state.is_shot_allowed(&args.shot_id) && busy()? {
                                state.status_message = "Waiting for your own render of this video.".to_owned();
                                save_state(&project, state)?;
                                crate::events::project_changed(&project.folder.dir);
                                wait_until(&api, &project, &mut cancel_rx, || Ok(!busy()?)).await?;
                                state.status_message = "Running director loop.".to_owned();
                            }
                            if *cancel_rx.borrow() {
                                state.status = DirectorLoopStatus::Stopped;
                                state.status_message =
                                    "Stopped by user. Starting again requires a new approval.".to_owned();
                                halt_loop = true;
                                Did::failed(json!({ "status": "stopped" }).to_string(), "Stopped by user")
                            } else if *pause_rx.borrow() || state.status == DirectorLoopStatus::Pausing {
                                state.status = DirectorLoopStatus::Paused;
                                state.status_message =
                                    "Paused after current shot. Click Go on to continue or Stop to end."
                                        .to_owned();
                                halt_loop = true;
                                Did::failed(
                                    json!({ "status": "paused", "message": state.status_message })
                                        .to_string(),
                                    "Paused by user",
                                )
                            } else if state.box_id != box_id || !state.is_shot_allowed(&args.shot_id)
                            {
                                Did::failed(
                                    json!({
                                        "status": "unauthorized",
                                        "reason": "shot_not_authorized",
                                        "shot_id": args.shot_id,
                                        "message": format!(
                                            "Shot `{}` is not in this director loop's approved shot list; ask the user anew to approve it.",
                                            args.shot_id
                                        )
                                    })
                                    .to_string(),
                                    format!("Shot `{}` not authorized", args.shot_id),
                                )
                            } else {
                                let attempts = state.attempts_for(&args.shot_id);
                                let max_attempts = state.max_attempts_per_shot();
                                let same_again = {
                                    let _access = vault::admit_root(&project.root).await?;
                                    project.require_view()?;
                                    let (live_name, _, _) = director_chat::current_box_by_id(&project, &box_id, &box_name)?;
                                    would_be_the_same(&project, &live_name, &args.shot_id)?.filter(|(film, _)| state.latest_film_by_shot.get(&shot_key) == Some(film))
                                };
                                // The last film is judged before another is paid, whatever Qwen4 has changed since: it's in view, and what's wrong is said.
                                let mut retry_reject: Option<Did> = None;
                                {
                                    if let Some(prev_film_id) =
                                        state.latest_film_by_shot.get(&shot_key).cloned()
                                    {
                                        let known = known_films.get(&prev_film_id).copied();
                                        if known.is_none() && in_view(&watch_entries, &shot_key, &prev_film_id).is_none()
                                        {
                                            retry_reject = Some(Did::failed(
                                                json!({
                                                    "status": "watch_required",
                                                    "shot_id": args.shot_id,
                                                    "film_id": prev_film_id,
                                                    "message": format!(
                                                        "You don't have film `{prev_film_id}` of shot `{}` before you now. Watch it with watch_shot, and render again in your next answer.",
                                                        args.shot_id
                                                    )
                                                })
                                                .to_string(),
                                                "Watch previous take before retrying",
                                            ));
                                        } else {
                                            let reason =
                                                args.reason.as_deref().unwrap_or("").trim();
                                            if reason.chars().count() < MIN_DIAGNOSIS_CHARS && known != Some(Known::Outdated) {
                                                retry_reject = Some(Did::failed(
                                                    json!({
                                                        "status": "diagnosis_required",
                                                        "shot_id": args.shot_id,
                                                        "film_id": prev_film_id,
                                                        "message": "Provide a concrete plain-English `reason` explaining what was wrong in the watched film before retrying."
                                                    })
                                                    .to_string(),
                                                    "Diagnosis required before retrying",
                                                ));
                                            } else if !reason.is_empty() {
                                                state
                                                    .diagnoses_by_film
                                                    .insert(prev_film_id, reason.to_owned());
                                            }
                                        }
                                    }
                                }

                                // Made already for what it says now, by the person perhaps: it's looked at before another is paid.
                                let there = if state.latest_film_by_shot.contains_key(&shot_key) {
                                    None
                                } else {
                                    let _access = vault::admit_root(&project.root).await?;
                                    project.require_view()?;
                                    let (live_name, _, _) =
                                        director_chat::current_box_by_id(&project, &box_id, &box_name)?;
                                    shot_now(&project, &live_name, &args.shot_id)?.and_then(|(shot, says, films)| {
                                        films.into_iter().find(|film| film.of_shot.as_ref().is_some_and(|of| of.suits(&says, shot.frames)))
                                    })
                                };

                                if let Some(rej) = retry_reject {
                                    rej
                                } else if let Some((film_id, seed)) = same_again {
                                    Did::failed(
                                        json!({
                                            "status": "same_film_again",
                                            "shot_id": args.shot_id,
                                            "film_id": film_id,
                                            "message": format!("The user has set seed {seed} for shot `{}`, and nothing about it has changed since film `{film_id}`: the very same film would come out. Nothing was rendered. Change its words or its references so that what was wrong comes out right, then render it again.", args.shot_id),
                                        })
                                        .to_string(),
                                        "Nothing changed since that film",
                                    )
                                } else if let Some(film) = there {
                                    state.made(&args.shot_id, &film.id);
                                    save_state(&project, state)?;
                                    Did {
                                        output: json!({
                                            "status": "made_already",
                                            "shot_id": args.shot_id,
                                            "film_id": film.id,
                                            "message": "This shot has a film that was made for what it says now. Nothing was rendered. Watch it with watch_shot.",
                                        })
                                        .to_string(),
                                        said: format!("Shot `{}` has its film already", args.shot_id),
                                        ..Did::default()
                                    }
                                } else if attempts >= max_attempts {
                                    // Per-shot retry limit reached -> surface side-by-side takes & ask user!
                                    let _access = vault::admit_root(&project.root).await?;
                                    project.require_view()?;
                                    let (live_name, _, _) =
                                        director_chat::current_box_by_id(&project, &box_id, &box_name)?;
                                    let candidates = build_candidate_films(
                                        &project,
                                        &live_name,
                                        state,
                                        Some(&args.shot_id),
                                    );
                                    state.candidate_films = candidates.clone();
                                    state.status = DirectorLoopStatus::NeedsChoice;
                                    state.status_message = format!(
                                        "Shot `{}` reached its retry limit ({attempts}/{max_attempts} attempts). Compare the rendered takes side-by-side and choose which take you want.",
                                        args.shot_id
                                    );
                                    save_state(&project, state)?;
                                    halt_loop = true;
                                    Did::failed(
                                        json!({
                                            "status": "retry_limit_reached",
                                            "shot_id": args.shot_id,
                                            "attempts": attempts,
                                            "max_attempts": max_attempts,
                                            "candidate_films": candidates,
                                            "message": state.status_message,
                                        })
                                        .to_string(),
                                        format!("Shot `{}` reached retry limit", args.shot_id),
                                    )
                                } else if state.renders_used >= state.max_renders {
                                    let _access = vault::admit_root(&project.root).await?;
                                    project.require_view()?;
                                    let (live_name, _, _) =
                                        director_chat::current_box_by_id(&project, &box_id, &box_name)?;
                                    let candidates =
                                        build_candidate_films(&project, &live_name, state, None);
                                    state.candidate_films = candidates.clone();
                                    state.status = DirectorLoopStatus::BudgetReached;
                                    state.status_message = format!(
                                        "Render budget reached ({}/{} renders used). Stopped before rendering shot `{}`.",
                                        state.renders_used, state.max_renders, args.shot_id
                                    );
                                    save_state(&project, state)?;
                                    halt_loop = true;
                                    Did::failed(
                                        json!({
                                            "status": "budget_reached",
                                            "reason": "max_renders_reached",
                                            "renders_used": state.renders_used,
                                            "max_renders": state.max_renders,
                                            "candidate_films": candidates,
                                            "message": state.status_message,
                                        })
                                        .to_string(),
                                        "Render budget reached",
                                    )
                                } else {
                                    let shot_render_est = quote_ready_machine_for_box(&api, &project, &box_name, std::slice::from_ref(&args.shot_id), &state.target_on)
                                        .await?
                                        .estimated_per_render_usd_micros
                                        .unwrap_or(state.dearest_render_usd_micros);
                                    let uncached_cutouts = {
                                        let _access = vault::admit_root(&project.root).await?;
                                        project.require_view()?;
                                        count_uncached_cutouts_for_shot(&api, &project, &box_id, &box_name, &args.shot_id)
                                    };
                                    let est_next = shot_render_est.saturating_add(
                                        state
                                            .estimated_per_cutout_usd_micros
                                            .saturating_mul(uncached_cutouts as u64),
                                    );
                                    if state.usd_cap_exceeded(est_next) {
                                        let _access = vault::admit_root(&project.root).await?;
                                        project.require_view()?;
                                        let (live_name, _, _) = director_chat::current_box_by_id(
                                            &project, &box_id, &box_name,
                                        )?;
                                        let candidates = build_candidate_films(
                                            &project, &live_name, state, None,
                                        );
                                        state.candidate_films = candidates.clone();
                                        state.status = DirectorLoopStatus::BudgetReached;
                                        state.status_message = format!(
                                            "USD budget reached (${:.4} spent + ${:.4} estimated exceeds ${:.4} cap). Stopped before rendering shot `{}`.",
                                            state.spent_usd_micros as f64 / 1_000_000.0,
                                            est_next as f64 / 1_000_000.0,
                                            state.max_usd_micros as f64 / 1_000_000.0,
                                            args.shot_id
                                        );
                                        save_state(&project, state)?;
                                        halt_loop = true;
                                        Did::failed(
                                            json!({
                                                "status": "budget_reached",
                                                "reason": "usd_cap_reached",
                                                "spent_usd_micros": state.spent_usd_micros,
                                                "estimated_next_usd_micros": est_next,
                                                "max_usd_micros": state.max_usd_micros,
                                                "candidate_films": candidates,
                                                "message": state.status_message,
                                            })
                                            .to_string(),
                                            "USD budget reached",
                                        )
                                    } else {
                                        // Reserve budget and increment counters BEFORE dispatching GPU work!
                                        {
                                            let _access = vault::admit_root(&project.root).await?;
                                            project.require_view()?;
                                            state.renders_used = state.renders_used.saturating_add(1);
                                            *state
                                                .attempts_by_shot
                                                .entry(shot_key.clone())
                                                .or_insert(0) += 1;
                                            state.in_flight_reserved_usd_micros = est_next;
                                            state.in_flight_run_id = None;
                                            state.current_shot_id = Some(args.shot_id.clone());
                                            save_state(&project, state)?;
                                        }
                                        crate::events::project_changed(&project.folder.dir);

                                        let (dispatched_run, on_run_began) =
                                            make_run_began_tracker(&project, &box_id);
                                        let render_res = executor
                                            .render_shot(
                                                &api,
                                                &project,
                                                &box_id,
                                                &box_name,
                                                &args.shot_id,
                                                &state.target_on,
                                                &state.hub,
                                                &state.proposal_id,
                                                cancel_rx.clone(),
                                                active_run.clone(),
                                                on_run_began,
                                            )
                                            .await;
                                        let tracked_rid = dispatched_run
                                            .lock()
                                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                                            .clone();

                                        match render_res {
                                            Err(err) if err.code == "director_loop_no_ready_machine" => {
                                                // Never dispatched anything -> refund reservation & render count, stop cleanly.
                                                state.unasked(&args.shot_id);
                                                state.nothing_in_flight();
                                                state.status = DirectorLoopStatus::Paused;
                                                state.status_message = ITS_MACHINE_IS_GONE.to_owned();
                                                {
                                                    let _access = vault::admit_root(&project.root).await?;
                                                    if project.require_view().is_ok() {
                                                        let _ = save_state(&project, state);
                                                    }
                                                }
                                                halt_loop = true;
                                                Did::failed(
                                                    json!({
                                                        "status": "no_ready_machine",
                                                        "message": NO_READY_MACHINE_MSG,
                                                    })
                                                    .to_string(),
                                                    NO_READY_MACHINE_MSG,
                                                )
                                            }
                                            Err(err) if closing(&api, &project) => return Err(err),
                                            // Its render goes on without the loop: that's kept, and counted once it's over.
                                            Err(err) if goes_on(&project, &box_id) => return Err(err),
                                            Err(err) => {
                                                // Always meter any dispatched run even if a post-dispatch step failed!
                                                let actual_cost = tracked_rid
                                                    .as_deref()
                                                    .map(|rid| {
                                                        meter_run_usd_micros(
                                                            &api, &project, rid, est_next,
                                                        )
                                                    })
                                                    .unwrap_or(0);
                                                state.spent_usd_micros =
                                                    state.spent_usd_micros.saturating_add(actual_cost);
                                                if tracked_rid.is_none() {
                                                    state.unasked(&args.shot_id);
                                                }
                                                state.nothing_in_flight();
                                                let _access = vault::admit_root(&project.root).await?;
                                                if project.require_view().is_ok() {
                                                    let _ = save_state(&project, state);
                                                }
                                                Did::failed(
                                                    json!({
                                                        "status": "render_failed",
                                                        "shot_id": args.shot_id,
                                                        "run_id": tracked_rid,
                                                        "metered_usd_micros": actual_cost,
                                                        "spent_usd_micros": state.spent_usd_micros,
                                                        "message": err.message,
                                                    })
                                                    .to_string(),
                                                    format!("Shot `{}` render failed", args.shot_id),
                                                )
                                            }
                                            Ok(outcome) => {
                                                // Meter the ACTUAL run that was sent (including failed or stopped runs!).
                                                let effective_run_id = outcome
                                                    .run_id
                                                    .clone()
                                                    .or(tracked_rid);
                                                let actual_cost = match outcome.metered_usd_micros {
                                                    Some(c) => c,
                                                    None => match effective_run_id.as_deref() {
                                                        Some(rid) => meter_run_usd_micros(
                                                            &api, &project, rid, est_next,
                                                        ),
                                                        None => 0,
                                                    },
                                                };
                                                state.spent_usd_micros =
                                                    state.spent_usd_micros.saturating_add(actual_cost);
                                                state.dearest_render_usd_micros = state.dearest_render_usd_micros.max(actual_cost);
                                                state.nothing_in_flight();

                                                if let Some(ref fid) = outcome.film_id {
                                                    state.made(&args.shot_id, fid);
                                                } else if effective_run_id.is_none() && actual_cost == 0 {
                                                    state.unasked(&args.shot_id);
                                                }

                                                if outcome.canceled || *cancel_rx.borrow() {
                                                    state.status = DirectorLoopStatus::Stopped;
                                                    state.status_message =
                                                        "Stopped by user. Starting again requires a new approval."
                                                            .to_owned();
                                                    halt_loop = true;
                                                } else if *pause_rx.borrow()
                                                    || state.status == DirectorLoopStatus::Pausing
                                                {
                                                    state.status = DirectorLoopStatus::Paused;
                                                    state.status_message = format!(
                                                        "Paused after finishing shot `{}`. Click Go on to continue or Stop to end.",
                                                        args.shot_id
                                                    );
                                                    halt_loop = true;
                                                }

                                                {
                                                    let _access = vault::admit_root(&project.root).await?;
                                                    if project.require_view().is_ok() {
                                                        save_state(&project, state)?;
                                                    }
                                                }
                                                crate::events::project_changed(&project.folder.dir);

                                                if let Some(fid) = outcome.film_id {
                                                    Did {
                                                        output: json!({
                                                            "status": if state.status == DirectorLoopStatus::Paused { "paused_after_shot" } else { "rendered" },
                                                            "shot_id": args.shot_id,
                                                            "film_id": fid,
                                                            "video_sha256": outcome.video_sha256,
                                                            "run_id": outcome.run_id,
                                                            "attempt": state.attempts_for(&args.shot_id),
                                                            "max_attempts": state.max_attempts_per_shot(),
                                                            "renders_used": state.renders_used,
                                                            "max_renders": state.max_renders,
                                                            "metered_usd_micros": actual_cost,
                                                            "spent_usd_micros": state.spent_usd_micros,
                                                        })
                                                        .to_string(),
                                                        said: format!(
                                                            "Rendered shot `{}` (attempt {})",
                                                            args.shot_id,
                                                            state.attempts_for(&args.shot_id)
                                                        ),
                                                        ..Did::default()
                                                    }
                                                } else {
                                                    let msg = outcome.failed_message.unwrap_or_else(|| {
                                                        format!("Shot `{}` render did not complete.", args.shot_id)
                                                    });
                                                    Did::failed(
                                                        json!({
                                                            "status": if outcome.canceled { "stopped" } else { "render_failed" },
                                                            "shot_id": args.shot_id,
                                                            "run_id": outcome.run_id,
                                                            "metered_usd_micros": actual_cost,
                                                            "spent_usd_micros": state.spent_usd_micros,
                                                            "message": msg,
                                                        })
                                                        .to_string(),
                                                        format!("Shot `{}` {}", args.shot_id, if outcome.canceled { "was stopped" } else { "failed" }),
                                                    )
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                WATCH_SHOT_TOOL => {
                    let _access = vault::admit_root(&project.root).await?;
                    project.require_view()?;
                    match tokio::task::block_in_place(|| execute_watch_shot(&api, &project, &box_id, &box_name, &call.arguments)) {
                        Ok((did, shot_id, film_id, digests, compared)) => {
                            let sk = name_key(&shot_id);
                            // The film that was there before the loop, looked at without `render_shot` before: a render after it is a second try, not "made already".
                            if !state.latest_film_by_shot.contains_key(&sk) {
                                state.made(&shot_id, &film_id);
                            }
                            save_state(&project, state)?;
                            watch_images_for_msg = Some((sk, film_id, digests, compared));
                            did
                        }
                        Err(err) => Did::failed(err.message.clone(), "Could not watch shot"),
                    }
                }
                ACCEPT_SHOT_TOOL => match serde_json::from_str::<AcceptShotArgs>(&call.arguments) {
                    Err(err) => Did::failed(
                        format!("Invalid accept_shot arguments: {err}"),
                        "Invalid accept_shot arguments",
                    ),
                    Ok(args) => {
                        if args.reason.trim().is_empty() {
                            Did::failed(
                                "accept_shot requires a non-empty plain-English `reason`.",
                                "Missing accept_shot reason",
                            )
                        } else if !state.is_shot_allowed(&args.shot_id) {
                            Did::failed(
                                format!(
                                    "Shot `{}` is outside this director loop's approved shots.",
                                    args.shot_id
                                ),
                                "Shot not authorized",
                            )
                        } else {
                            let resolved = {
                                let _access = vault::admit_root(&project.root).await?;
                                project.require_view()?;
                                let (live_name, _, tl_opt) =
                                    director_chat::current_box_by_id(&project, &box_id, &box_name)?;
                                let lock = project.folder.lock()?;
                                let film_id = match args.film_id.clone() {
                                    Some(fid) => Some(fid),
                                    None => lock
                                        .asset(&live_name)
                                        .and_then(|a| a.films_of(&args.shot_id).first().map(|f| f.id.clone())),
                                };
                                (live_name, tl_opt, film_id)
                            };
                            let (live_name, _tl_opt, Some(film_id)) = resolved else {
                                turn.did.insert(
                                    call.id.clone(),
                                    Did::failed(
                                        format!("Shot `{}` has no rendered film in Asset.films.", args.shot_id),
                                        "No film to accept",
                                    ),
                                );
                                messages.push(json!({
                                    "role": "tool",
                                    "call": call.id,
                                    "text": format!("Shot `{}` has no rendered film in Asset.films.", args.shot_id),
                                }));
                                continue;
                            };
                            let sk = name_key(&args.shot_id);
                            if let Some(chosen) = state.chosen_films.get(&sk).filter(|chosen| **chosen != film_id) {
                                Did::failed(
                                    json!({
                                        "status": "another_film_chosen",
                                        "shot_id": args.shot_id,
                                        "film_id": chosen,
                                        "message": format!("Shot `{}` plays film `{chosen}` now, and that one stands. Accept it, or say what's wrong with it as you render again.", args.shot_id),
                                    })
                                    .to_string(),
                                    "Another film was chosen meanwhile",
                                )
                            } else if in_view(&watch_entries, &sk, &film_id).is_none() {
                                Did::failed(
                                    json!({
                                        "status": "watch_required",
                                        "shot_id": args.shot_id,
                                        "film_id": film_id,
                                        "message": format!(
                                            "You don't have film `{film_id}` of shot `{}` before you now. Watch it with watch_shot before accepting it, and judge it in your next answer.",
                                            args.shot_id
                                        )
                                    })
                                    .to_string(),
                                    "Watch film before accepting",
                                )
                            } else if in_view(&watch_entries, &sk, &film_id).is_some_and(|look| look.compared) && args.differs.as_deref().is_none_or(|differs| differs.trim().is_empty()) {
                                Did::failed(
                                    json!({
                                        "status": "differences_unsaid",
                                        "shot_id": args.shot_id,
                                        "film_id": film_id,
                                        "message": "You saw this film beside pictures of what it has to match. Say in `differs` what differs between them, or `nothing`. If it isn't the same one, render the shot again instead.",
                                    })
                                    .to_string(),
                                    "Say what differs before accepting",
                                )
                            } else if let Err(why) = {
                                let _access = vault::admit_root(&project.root).await?;
                                project.require_view()?;
                                accept_film(&project, &live_name, &args.shot_id, &film_id)?
                            } {
                                Did::failed(
                                    json!({
                                        "status": "film_outdated",
                                        "shot_id": args.shot_id,
                                        "film_id": film_id,
                                        "message": why,
                                    })
                                    .to_string(),
                                    "Film isn't of what its shot says now",
                                )
                            } else {
                                // Apply optional continuity patch under single message_undo_tag,
                                // honoring user_locked and user-authored notes!
                                let mut continuity_warning: Option<String> = None;
                                if let Some(patch) = args.continuity_patch {
                                    let edit_args = timeline_edit::EditVideoTimelineArgs {
                                        summary: format!(
                                            "Accept shot {} & update continuity",
                                            args.shot_id
                                        ),
                                        ops: vec![timeline_edit::TimelineOp::UpdateContinuityLedger {
                                            patch,
                                        }],
                                    };
                                    let edit_did = apply_loop_timeline_edit(
                                        &project,
                                        &box_id,
                                        &live_name,
                                        state,
                                        &edit_args,
                                        &mut own_notes,
                                        &message_undo_tag,
                                        model,
                                        &base_input,
                                        &mut cancel_rx,
                                    )
                                    .await?;
                                    if edit_did.failed {
                                        continuity_warning = Some(edit_did.output);
                                    } else {
                                        step_committed_timeline = true;
                                    }
                                }

                                {
                                    let _access = vault::admit_root(&project.root).await?;
                                    project.require_view()?;
                                    state.made(&args.shot_id, &film_id);
                                    state.accepted_shots.insert(sk.clone(), film_id.clone());
                                    known_films.insert(film_id.clone(), Known::Accepted);
                                    state
                                        .diagnoses_by_film
                                        .insert(film_id.clone(), match args.differs.as_deref().map(str::trim) {
                                            Some(differs) if !differs.is_empty() && !differs.eq_ignore_ascii_case("nothing") => format!("{} What differs: {differs}", args.reason.trim()),
                                            _ => args.reason.trim().to_owned(),
                                        });
                                    save_state(&project, state)?;
                                }

                                // Compact watched frames for this accepted shot & reclaim transient PNGs.
                                let (released, still_needed) =
                                    compact_watch_history(&mut messages, &mut watch_entries, Some(&sk));
                                if !released.is_empty() {
                                    let _access = vault::admit_root(&project.root).await?;
                                    if project.require_view().is_ok() {
                                        reclaim_watch_frames(
                                            &project.folder,
                                            api.machines.hubs.home(),
                                            &released,
                                            &still_needed,
                                        );
                                    }
                                }
                                crate::events::project_settled(&project.folder.dir);

                                Did {
                                    output: json!({
                                        "accepted": true,
                                        "shot_id": args.shot_id,
                                        "film_id": film_id,
                                        "continuity_warning": continuity_warning,
                                        "all_completed": state.all_shots_accepted(),
                                    })
                                    .to_string(),
                                    said: format!("Accepted shot `{}`", args.shot_id),
                                    ..Did::default()
                                }
                            }
                        }
                    }
                },
                EXTRACT_ANCHOR_TOOL => {
                    match serde_json::from_str::<ExtractAnchorArgs>(&call.arguments) {
                        Err(err) => Did::failed(
                            format!("Invalid extract_subject_anchor arguments: {err}"),
                            "Invalid cutout arguments",
                        ),
                        Ok(args) => {
                            if args.target_shot_ids.is_empty()
                                || args.target_shot_ids.iter().any(|t| !state.is_shot_allowed(t))
                            {
                                Did::failed(
                                    "All target_shot_ids for extract_subject_anchor must be in the approved shot scope.",
                                    "Target shots outside approved scope",
                                )
                            } else {
                                let prep = {
                                    let _access = vault::admit_root(&project.root).await?;
                                    project.require_view()?;
                                    (|| {
                                    let (live_name, _, tl_opt) = director_chat::current_box_by_id(
                                        &project, &box_id, &box_name,
                                    )?;
                                    let timeline = tl_opt.ok_or_else(|| {
                                        Error::new(
                                            Kind::Validation,
                                            "no_timeline",
                                            "Video node has no saved timeline.",
                                        )
                                    })?;
                                    let src_shot = timeline.shot(&args.shot_id).cloned().ok_or_else(|| {
                                        Error::new(
                                            Kind::Validation,
                                            "unknown_shot",
                                            format!("Unknown source shot `{}`.", args.shot_id),
                                        )
                                    })?;
                                    let lock = project.folder.lock()?;
                                    let film = lock
                                        .asset(&live_name)
                                        .and_then(|a| a.films_of(&src_shot.id).first().copied())
                                        .cloned()
                                        .ok_or_else(|| {
                                            Error::new(
                                                Kind::Validation,
                                                "no_film",
                                                format!("Shot `{}` has no rendered film yet.", src_shot.id),
                                            )
                                        })?;
                                    let video_sha = film.files.get("video").cloned().ok_or_else(|| {
                                        Error::new(
                                            Kind::Validation,
                                            "no_video",
                                            format!("Shot `{}` film has no video file.", src_shot.id),
                                        )
                                    })?;
                                    let fps = timeline.fps.as_f64().max(1.0);
                                    let offset_frames = film.of_shot.as_ref().map_or(0, |of| of.offset);
                                    let began = f64::from(offset_frames) / fps;
                                    let until = f64::from(offset_frames + src_shot.frames) / fps;
                                    let at_s = args.at_s.unwrap_or(0.0).max(0.0);
                                    // The second a render of the shot looks from, so that it finds this very picture.
                                    let frame = FrameSelector::Seconds { at_s }
                                        .resolve_editorial_frame(src_shot.frames, timeline.fps)
                                        .map_err(|why| Error::new(Kind::Validation, "timeline_invalid", why.to_string()))?;
                                    let from = (f64::from(offset_frames + frame) / fps).min(until - cutouts::LEAST_S).max(began);
                                    with_cutout(timeline.clone(), &src_shot.id, at_s, &args.label, &args.subject, args.place, &args.target_shot_ids)?;
                                    // H3 looks for them in the shot's words.
                                    let doc = Doc::load(&project.folder)?;
                                    let silent = args.target_shot_ids.iter().filter_map(|id| timeline.shot(id)).find(|shot| {
                                        let others: Vec<&str> = shot.refs.iter().filter_map(|one| one.whom()).map(|(name, _)| name).collect();
                                        video_timeline::says(&doc.expand_text_mentions(&shot.prompt, &[]), &args.label, &others) == video_timeline::Said::Never
                                    });
                                    if let Some(silent) = silent {
                                        return Err(Error::new(Kind::Validation, "whom_unsaid", format!("Shot `{}` never says `{}`, so H3 wouldn't know where they are in it. Say in its prompt what they do there, by that name, with edit_video_timeline. Then take them over.", silent.id, args.label)));
                                    }
                                    let look = json!({
                                        "looks": format!("{}: {}", args.label, args.subject),
                                        "place": args.place,
                                        "from_s": from,
                                        "until_s": until,
                                    });
                                    let cache_key = cutouts::cutout_key(&video_sha, &look);
                                    let dir = cutouts::cutout_cache_dir(
                                        &project.folder,
                                        api.machines.hubs.home(),
                                    )?;
                                    let cached = cutouts::find_cached_cutout(&dir, &cache_key)?.is_some();
                                    Ok::<_, Error>((live_name, src_shot.id, video_sha, at_s, from, until, cached))
                                    })()
                                };

                                match prep {
                                    Err(err) => Did::failed(err.message.clone(), "Cannot extract cutout"),
                                    Ok((live_name, src_shot_id, video_sha, at_s, from_s, until_s, is_cached)) => {
                                        let est = if is_cached {
                                            0
                                        } else {
                                            state.estimated_per_cutout_usd_micros
                                        };
                                        if !is_cached && state.usd_cap_exceeded(est) {
                                            state.status = DirectorLoopStatus::BudgetReached;
                                            state.status_message = format!(
                                                "USD budget reached (${:.4} spent + ${:.4} estimated cutout exceeds ${:.4} cap).",
                                                state.spent_usd_micros as f64 / 1_000_000.0,
                                                est as f64 / 1_000_000.0,
                                                state.max_usd_micros as f64 / 1_000_000.0,
                                            );
                                            let _access = vault::admit_root(&project.root).await?;
                                            if project.require_view().is_ok() {
                                                save_state(&project, state)?;
                                            }
                                            halt_loop = true;
                                            Did::failed(
                                                json!({
                                                    "status": "budget_reached",
                                                    "reason": "usd_cap_reached",
                                                    "message": state.status_message,
                                                })
                                                .to_string(),
                                                "USD budget reached before cutout",
                                            )
                                        } else {
                                            if !is_cached {
                                                let _access = vault::admit_root(&project.root).await?;
                                                project.require_view()?;
                                                state.in_flight_reserved_usd_micros = est;
                                                state.in_flight_run_id = None;
                                                save_state(&project, state)?;
                                            }
                                            let (cut_dispatched, cut_on_began) =
                                                make_run_began_tracker(&project, &box_id);
                                            let cut_res = executor
                                                .extract_cutout(
                                                    &api,
                                                    &project,
                                                    &live_name,
                                                    &src_shot_id,
                                                    &video_sha,
                                                    &args.label,
                                                    &args.subject,
                                                    from_s,
                                                    until_s,
                                                    args.place,
                                                    &state.target_on,
                                                    &state.hub,
                                                    cancel_rx.clone(),
                                                    active_run.clone(),
                                                    cut_on_began,
                                                )
                                                .await;
                                            let tracked_cut_rid = cut_dispatched
                                                .lock()
                                                .unwrap_or_else(std::sync::PoisonError::into_inner)
                                                .clone();
                                            match cut_res {
                                                _ if closing(&api, &project) => return Err(closed()),
                                                Err(err) if err.code == "director_loop_no_ready_machine" => {
                                                    state.in_flight_reserved_usd_micros = 0;
                                                    state.in_flight_run_id = None;
                                                    state.status = DirectorLoopStatus::Paused;
                                                    state.status_message = ITS_MACHINE_IS_GONE.to_owned();
                                                    let _access = vault::admit_root(&project.root).await?;
                                                    if project.require_view().is_ok() {
                                                        let _ = save_state(&project, state);
                                                    }
                                                    halt_loop = true;
                                                    Did::failed(NO_READY_MACHINE_MSG, NO_READY_MACHINE_MSG)
                                                }
                                                Err(err) => {
                                                    let actual = tracked_cut_rid
                                                        .as_deref()
                                                        .map(|rid| {
                                                            meter_run_usd_micros(
                                                                &api, &project, rid, est,
                                                            )
                                                        })
                                                        .unwrap_or(0);
                                                    state.spent_usd_micros =
                                                        state.spent_usd_micros.saturating_add(actual);
                                                    state.in_flight_reserved_usd_micros = 0;
                                                    state.in_flight_run_id = None;
                                                    let _access = vault::admit_root(&project.root).await?;
                                                    if project.require_view().is_ok() {
                                                        let _ = save_state(&project, state);
                                                    }
                                                    Did::failed(err.message.clone(), "Cutout failed")
                                                }
                                                Ok(outcome) => {
                                                    let effective_rid = outcome
                                                        .run_id
                                                        .clone()
                                                        .or(tracked_cut_rid);
                                                    let actual = match outcome.metered_usd_micros {
                                                        Some(c) => c,
                                                        None => match effective_rid.as_deref() {
                                                            Some(rid) => meter_run_usd_micros(
                                                                &api, &project, rid, est,
                                                            ),
                                                            None => 0,
                                                        },
                                                    };
                                                    state.spent_usd_micros =
                                                        state.spent_usd_micros.saturating_add(actual);
                                                    state.in_flight_reserved_usd_micros = 0;
                                                    state.in_flight_run_id = None;
                                                    if outcome.canceled || *cancel_rx.borrow() {
                                                        state.status = DirectorLoopStatus::Stopped;
                                                        state.status_message =
                                                            "Stopped by user. Starting again requires a new approval."
                                                                .to_owned();
                                                        halt_loop = true;
                                                    }
                                                    {
                                                        let _access =
                                                            vault::admit_root(&project.root).await?;
                                                        if project.require_view().is_ok() {
                                                            save_state(&project, state)?;
                                                        }
                                                    }
                                                    if let Some(sha) = outcome.sha256 {
                                                        // Attach ShotRef::ShotFrame onto target shots under single message_undo_tag.
                                                        let attached = attach_cutout_refs(
                                                            &project,
                                                            &box_id,
                                                            &live_name,
                                                            &src_shot_id,
                                                            at_s,
                                                            &args.label,
                                                            &args.subject,
                                                            args.place,
                                                            &args.target_shot_ids,
                                                            &message_undo_tag,
                                                        )
                                                        .await;
                                                        if let Err(why) = attached {
                                                            Did::failed(why.message.clone(), "Cutout not attached")
                                                        } else {
                                                        step_committed_timeline = true;
                                                        Did {
                                                            output: json!({
                                                                "extracted": true,
                                                                "label": args.label,
                                                                "from_shot": src_shot_id,
                                                                "sha256": sha,
                                                                "cached": outcome.cached,
                                                                "metered_usd_micros": actual,
                                                                "attached_to": args.target_shot_ids,
                                                            })
                                                            .to_string(),
                                                            said: format!(
                                                                "Extracted `{}` from shot `{src_shot_id}`",
                                                                args.label
                                                            ),
                                                            ..Did::default()
                                                        }
                                                        }
                                                    } else {
                                                        Did::failed(
                                                            outcome.failed_message.unwrap_or_else(
                                                                || "Cutout not found.".to_owned(),
                                                            ),
                                                            "Cutout not found",
                                                        )
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                other => Did::failed(
                    format!("Tool `{other}` is not available in the director loop."),
                    format!("Tool `{other}` not allowed"),
                ),
            };

            let msg_idx = messages.len();
            if let Some((shot_key, film_id, digests, compared)) = watch_images_for_msg {
                messages.push(json!({
                    "role": "tool",
                    "call": call.id,
                    "text": did.output,
                    "images": digests,
                }));
                watch_entries.push(WatchHistoryEntry {
                    msg_index: msg_idx,
                    shot_key,
                    film_id,
                    digests,
                    compacted: false,
                    seen: false,
                    compared,
                });
                let (released, still_needed) =
                    compact_watch_history(&mut messages, &mut watch_entries, None);
                if !released.is_empty() {
                    let _access = vault::admit_root(&project.root).await?;
                    if project.require_view().is_ok() {
                        reclaim_watch_frames(
                            &project.folder,
                            api.machines.hubs.home(),
                            &released,
                            &still_needed,
                        );
                    }
                }
            } else {
                messages.push(director_chat::tool_message_for_ask(&call.id, &did));
            }
            turn.did.insert(call.id.clone(), did);

            if halt_loop || state.status != DirectorLoopStatus::Running {
                break;
            }
        }

        // Drain any Qwen-4 side-call cost (e.g., `chat_asked` checks during timeline edits).
        let side_cost = model.take_side_cost_usd_micros();
        if side_cost > 0 {
            state.spent_usd_micros = state.spent_usd_micros.saturating_add(side_cost);
        }

        // Transition terminal state BEFORE persisting the final turn so `turn.ended` and SQLite
        // `director_loop` are ALWAYS consistent (never leaving `Running` or blank `ended`).
        if state.status == DirectorLoopStatus::Running && !halt_loop {
            again.extend(fallen_out(&project, &box_id, &box_name, state).await?);
        }
        if !again.is_empty() {
            messages.push(json!({ "role": "user", "text": format!("[Approved Director Loop]\n{}", again.join("\n")) }));
        }
        let answered = turn.calls.is_empty() && again.is_empty();
        if state.status == DirectorLoopStatus::Running && state.all_shots_accepted() {
            state.status = DirectorLoopStatus::Completed;
            state.status_message = "All approved shots rendered, inspected, and accepted.".to_owned();
        } else if state.status == DirectorLoopStatus::Running && answered {
            state.status = DirectorLoopStatus::Paused;
            if state.status_message.starts_with("Running")
                || state.status_message.starts_with("Resumed")
            {
                state.status_message =
                    "Director stopped calling tools before all shots were accepted. Click Go on to continue or Stop to end."
                        .to_owned();
            }
        } else if state.status == DirectorLoopStatus::Running && !halt_loop && is_last_round {
            {
                let _access = vault::admit_root(&project.root).await?;
                if project.require_view().is_ok()
                    && let Ok((live_name, _, _)) =
                        director_chat::current_box_by_id(&project, &box_id, &box_name)
                {
                    state.candidate_films =
                        build_candidate_films(&project, &live_name, state, None);
                }
            }
            state.current_shot_id = None;
            state.in_flight_reserved_usd_micros = 0;
            state.in_flight_run_id = None;
            state.status = DirectorLoopStatus::Stopped;
            state.status_message = "Reached maximum review rounds.".to_owned();
            halt_loop = true;
        }

        if state.status != DirectorLoopStatus::Running {
            turn.ended = state.status_message.clone();
        }
        persist_loop_and_turn(
            &project,
            &box_id,
            &box_name,
            state,
            &mut next_ord,
            &mut last_turn_id,
            turn.clone(),
            reply.answer_text,
            step_committed_timeline,
            &message_undo_tag,
        )
        .await?;

        if halt_loop || state.status != DirectorLoopStatus::Running || answered {
            break;
        }
    }

    // Defensive terminal-state guard: never exit while persisted status is still `Running`.
    if state.status == DirectorLoopStatus::Running {
        state.current_shot_id = None;
        state.in_flight_reserved_usd_micros = 0;
        state.in_flight_run_id = None;
        state.status = DirectorLoopStatus::Stopped;
        state.status_message = "Reached maximum review rounds.".to_owned();
    }

    // Final durable save of loop state.
    {
        let _access = vault::admit_root(&project.root).await?;
        if project.require_view().is_ok() {
            save_state(&project, state)?;
        }
    }
    crate::events::project_settled(&project.folder.dir);
    Ok(())
}

/// Count uncached `ShotRef::whom` cutouts required by `shot_id` so the pre-render USD budget
/// check accounts for implicit cutout searches before dispatching.
fn count_uncached_cutouts_for_shot(
    api: &Api,
    project: &Project,
    box_id: &str,
    box_name: &str,
    shot_id: &str,
) -> usize {
    let Ok((live_name, _, Some(mut timeline))) =
        director_chat::current_box_by_id(project, box_id, box_name)
    else {
        return 0;
    };
    let (Ok(doc), Ok(lock)) = (Doc::load(&project.folder), project.folder.lock()) else {
        return 0;
    };
    let Some(i) = doc.find(&live_name) else {
        return 0;
    };
    let Ok(schedule) = timeline.schedule() else {
        return 0;
    };
    let stand = doc.stand(&lock);
    video_timeline::shots_now(
        &timeline,
        &schedule.order,
        &doc,
        &lock,
        &stand,
        i,
        &BTreeSet::new(),
        None,
    )
        .put_in(&mut timeline);
    let Some(shot) = timeline.shot(shot_id) else {
        return 0;
    };
    let Ok(specs) = cutouts::wanted_for_shot(&live_name, &timeline, shot) else {
        return 0;
    };
    let Ok(dir) = cutouts::cutout_cache_dir(&project.folder, api.machines.hubs.home()) else {
        return specs.len();
    };
    specs
        .into_iter()
        .filter(|spec| spec.kept(&dir).ok().flatten().is_none())
        .count()
}

/// Shot `shot_id` of box `name` plays `film_id` from now on, if that's a film of what it says now. Else why not: a film is never taken for one of other
/// words, or the next render wouldn't make them.
fn accept_film(project: &Project, name: &str, shot_id: &str, film_id: &str) -> Result<Result<(), String>, Error> {
    let Some((shot, says, films)) = shot_now(project, name, shot_id)? else {
        return Ok(Err(format!("Shot `{shot_id}` isn't in the timeline any more.")));
    };
    let Some(of) = films.iter().find(|film| film.id == film_id).and_then(|film| film.of_shot.as_ref()) else {
        return Ok(Err(format!("Film `{film_id}` isn't one of shot `{shot_id}`.")));
    };
    if of.frames < shot.frames {
        return Ok(Err(format!("Shot `{shot_id}` is longer now than this film. Render it again.")));
    }
    if !of.suits(&says, shot.frames) {
        return Ok(Err(format!("Shot `{shot_id}` says something else now than this film was made for: it was changed since. Render it again, then watch and accept that film.")));
    }
    project.folder.update_lock(|lock| {
        let on_its_way = lock.pending.values().filter_map(|sent| sent.version.of_shot.as_ref()).map(|of| of.seq).max().unwrap_or(0);
        let held = lock.asset_mut(name, "video");
        let last = held.films.iter().filter_map(|film| film.of_shot.as_ref()).map(|of| of.seq).max().unwrap_or(0).max(on_its_way);
        if let Some(of) = held.films.iter_mut().find(|film| film.id == film_id).and_then(|film| film.of_shot.as_mut()) {
            of.seq = last + 1;
        }
    })?;
    Ok(Ok(()))
}

/// The film that shot `shot_id` of box `name` plays, if one suits what it says now.
fn plays_now(project: &Project, name: &str, shot_id: &str) -> Result<Option<String>, Error> {
    Ok(shot_now(project, name, shot_id)?.and_then(|(shot, says, films)| {
        films.into_iter().find(|film| film.of_shot.as_ref().is_some_and(|of| of.suits(&says, shot.frames))).map(|film| film.id)
    }))
}

/// The film of shot `shot_id` that a render would only make once more, and its seed: the person has set that seed, and the film was made for just what the shot
/// says now. Without a seed of theirs each render draws a new one.
fn would_be_the_same(project: &Project, name: &str, shot_id: &str) -> Result<Option<(String, u64)>, Error> {
    let Some((shot, says, films)) = shot_now(project, name, shot_id)? else { return Ok(None) };
    let doc = Doc::load(&project.folder)?;
    let of_box = || doc.find(name).and_then(|i| doc.inputs_of(i).get("seed").and_then(Value::as_u64));
    let Some(seed) = shot.seed.or_else(of_box) else { return Ok(None) };
    // One that was chosen for other words than its own was made for more than one thing.
    let same = |film: &&Version| film.seed == Some(seed) && film.of_shot.as_ref().is_some_and(|of| of.made_for.len() == 1 && of.frames == shot.frames && of.suits(&says, shot.frames));
    Ok(films.first().filter(same).map(|film| (film.id.clone(), seed)))
}

/// Takes the acceptance back of each shot that doesn't play its accepted film any more, and says of each what's to be done. A shot that plays another film
/// of what it says now has that one looked at, whoever made or chose it, before another is paid.
async fn fallen_out(project: &Project, box_id: &str, box_name: &str, state: &mut DirectorLoopState) -> Result<Vec<String>, Error> {
    let _access = vault::admit_root(&project.root).await?;
    project.require_view()?;
    let (name, _, _) = director_chat::current_box_by_id(project, box_id, box_name)?;
    let mut told = Vec::new();
    for shot_id in state.allowed_shots.clone() {
        let key = name_key(&shot_id);
        let Some(latest) = state.latest_film_by_shot.get(&key).cloned() else { continue };
        let plays = plays_now(project, &name, &shot_id)?;
        let accepted = state.accepted_shots.get(&key).cloned();
        if accepted.is_some() && accepted != plays {
            state.accepted_shots.remove(&key);
        }
        match plays {
            Some(film) if film != latest => {
                state.made(&shot_id, &film);
                state.chosen_films.insert(key, film.clone());
                told.push(format!("Shot `{shot_id}` plays film `{film}` now, not the one you looked at last. That one stands: watch it if you haven't, then accept it, or say what's wrong with it as you render again."));
            }
            Some(film) if accepted.as_ref().is_some_and(|accepted| *accepted != film) => {
                told.push(format!("Shot `{shot_id}` plays its new film `{film}` now, not the one you accepted: watch it, then accept it or say what's wrong."));
            }
            None if accepted.is_some() => {
                told.push(format!("Shot `{shot_id}` says something else now than its accepted film was made for: render it again, watch it, and accept that film."));
            }
            _ => {}
        }
    }
    if !told.is_empty() {
        save_state(project, state)?;
    }
    Ok(told)
}

/// `timeline` with whom shot `from_shot_id` shows at `at_s` as a reference of each of `target_shot_ids`; an error if a shot would then wait for itself.
fn with_cutout(mut tl: Timeline, from_shot_id: &str, at_s: f64, label: &str, subject: &str, place: bool, target_shot_ids: &[String]) -> Result<Timeline, Error> {
    let new_ref = ShotRef::ShotFrame {
        shot_id: from_shot_id.to_owned(),
        selector: FrameSelector::Seconds { at_s },
        label: Some(label.to_owned()),
        subject: Some(subject.to_owned()),
        place,
    };
    for target_id in target_shot_ids {
        let shot = tl.shots.iter_mut().find(|s| name_key(&s.id) == name_key(target_id)).ok_or_else(|| {
            Error::new(Kind::Validation, "unknown_shot", format!("Unknown target shot `{target_id}`."))
        })?;
        shot.refs.retain(|r| !matches!(r, ShotRef::ShotFrame { label: Some(l), subject: Some(_), .. } if name_key(l) == name_key(label)));
        shot.refs.push(new_ref.clone());
    }
    tl.schedule().map_err(|cycle| {
        Error::new(Kind::Validation, "timeline_cycle", format!("With `{label}` from `{from_shot_id}`, these shots would wait for each other: {}.", cycle.cycle_shots.join(" -> ")))
    })?;
    Ok(tl)
}

/// Attach a `ShotRef::ShotFrame` carrying `(label, subject, place)` onto each `target_shot_id`
/// under the loop's single `message_undo_tag`, enforcing DAG acyclicity.
#[allow(clippy::too_many_arguments)]
async fn attach_cutout_refs(
    project: &Arc<Project>,
    box_id: &str,
    live_name: &str,
    from_shot_id: &str,
    at_s: f64,
    label: &str,
    subject: &str,
    place: bool,
    target_shot_ids: &[String],
    message_undo_tag: &str,
) -> Result<(), Error> {
    let _access = vault::admit_root(&project.root).await?;
    project.require_view()?;
    let edit_tags = vec![message_undo_tag.to_owned()];
    history::as_director(live_name, edit_tags, None, async {
        project.folder.act(|| {
            project.folder.edit(|written| {
                let idx = written
                    .boxes
                    .iter()
                    .position(|b| !box_id.is_empty() && b.id == box_id)
                    .or_else(|| written.find(live_name))
                    .ok_or_else(|| {
                        Error::new(Kind::NotFound, "asset_unknown", "Video node no longer exists.")
                    })?;
                let raw = written.boxes[idx].get(VIDEO_TIMELINE).ok_or_else(|| {
                    Error::new(Kind::Validation, "no_timeline", "Video node has no timeline.")
                })?;
                let tl = Timeline::from_value(raw).map_err(|e| {
                    Error::new(Kind::Validation, "timeline_invalid", e.to_string())
                })?;
                if tl.version != TIMELINE_V2 {
                    return Err(Error::new(
                        Kind::Validation,
                        "timeline_v2_required",
                        "Cutout references require a v2 timeline.",
                    ));
                }
                let tl = with_cutout(tl, from_shot_id, at_s, label, subject, place, target_shot_ids)?;
                let val = serde_json::to_value(&tl).map_err(|e| {
                    Error::internal("timeline_serialize", e.to_string())
                })?;
                history::set_director_words(&format!("Attach `{label}` from {from_shot_id}"));
                written.boxes[idx].set(VIDEO_TIMELINE, val);
                Ok(())
            })
        })
    })
    .await
}

#[allow(clippy::too_many_arguments)]
async fn persist_loop_and_turn(
    project: &Project,
    box_id: &str,
    box_name: &str,
    state: &DirectorLoopState,
    next_ord: &mut i64,
    last_turn_id: &mut Option<String>,
    turn: Turn,
    answer_text: String,
    timeline_committed: bool,
    message_undo_tag: &str,
) -> Result<(), Error> {
    let _access = vault::admit_root(&project.root).await?;
    project.require_view()?;
    save_state(project, state)?;
    let (live_name, _, _) = director_chat::current_box_by_id(project, box_id, box_name)?;
    let cursor = director_sync::snapshot_cursor(&project.folder, box_id, &live_name)
        .unwrap_or_else(|_| TimelineSyncCursor::default());
    let turn_id = new_key();
    let record = DirectorTurnRecord {
        turn,
        answer_text,
        at_ms: now_ms(),
        timeline_committed,
        undo_tag: timeline_committed.then(|| message_undo_tag.to_owned()),
        sync_cursor: cursor,
    };
    let encoded = serde_json::to_string(&record)
        .map_err(|e| Error::internal("director_turn_encode", e.to_string()))?;
    let row = DirectorTurnRow {
        box_id: box_id.to_owned(),
        turn_id: turn_id.clone(),
        ord: *next_ord,
        after_id: last_turn_id.clone(),
        record: encoded,
    };
    project
        .folder
        .write_director_turns(vec![row], Vec::new())?;
    *next_ord += 1;
    *last_turn_id = Some(turn_id);
    crate::events::project_changed(&project.folder.dir);
    Ok(())
}

/// Build a production `Qwen4DirectorModel` strictly pinned to `allow_rent: false` for the loop,
/// tracking `active_run`, persisting `in_flight_run_id`, and metering EVERY Qwen-4 call from
/// Calcifer's `RunJournal`.
pub(super) fn qwen4_loop_model(
    api: Arc<Api>,
    project: Arc<Project>,
    on: Vec<On>,
    hub: String,
    cancel: watch::Receiver<bool>,
    active_run: Arc<Mutex<Option<RunId>>>,
    on_run_began: OnRunBegan,
) -> Arc<dyn DirectorModel> {
    Arc::new(Qwen4LoopModel {
        api,
        project,
        on,
        hub,
        cancel,
        active_run,
        on_run_began,
        side_cost_usd_micros: AtomicU64::new(0),
    })
}

struct Qwen4LoopModel {
    api: Arc<Api>,
    project: Arc<Project>,
    on: Vec<On>,
    hub: String,
    cancel: watch::Receiver<bool>,
    active_run: Arc<Mutex<Option<RunId>>>,
    on_run_began: OnRunBegan,
    side_cost_usd_micros: AtomicU64,
}

impl Qwen4LoopModel {
    fn place_tracked(&self) -> (Place, Arc<Mutex<Option<RunId>>>) {
        let captured: Arc<Mutex<Option<RunId>>> = Arc::new(Mutex::new(None));
        let cap_cb = captured.clone();
        let active_cb = self.active_run.clone();
        let began_cb = self.on_run_began.clone();
        let place = Place {
            project: Some(self.project.id.clone()),
            on: self.on.clone(),
            hub: self.hub.clone(),
            priority: Priority::Interactive,
            cancel: Some(self.cancel.clone()),
            began: Some(Box::new(move |rid| {
                *cap_cb
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(rid.clone());
                *active_cb
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(rid.clone());
                began_cb(rid.as_str());
            })),
            ..Default::default()
        };
        (place, captured)
    }

    fn clear_active(&self) {
        *self
            .active_run
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    fn meter_dispatched(&self, run_id: &str) -> u64 {
        let fallback = ready_machine(&self.api, &self.project, &self.on)
            .map(|q| q.estimated_per_vlm_usd_micros)
            .unwrap_or(DEFAULT_VLM_TURN_ESTIMATE_USD_MICROS);
        meter_run_usd_micros(&self.api, &self.project, run_id, fallback)
    }
}

impl DirectorModel for Qwen4LoopModel {
    fn complete<'a>(
        &'a self,
        req: DirectorModelRequest,
    ) -> BoxFuture<'a, Result<DirectorModelReply, Error>> {
        Box::pin(async move {
            let input = director_chat::normalize_input_for_ask(director_chat::build_qwen4_ask_input(req));
            let (place, captured) = self.place_tracked();
            let res =
                vlm::run_call_with_rent(&self.api, place, vlm::QWEN4_ASK, input, None, false).await;
            self.clear_active();
            let dispatched = captured
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();

            match res {
                Ok(run) => {
                    let rid = run.id.as_str().to_owned();
                    let metered = self.meter_dispatched(&rid);
                    let mut probe = Turn {
                        functions: loop_function_names(),
                        ..Turn::default()
                    };
                    probe.answered(&run);
                    let raw_text =
                        vlm::extract_qwen_result_text(run.result.as_ref()).unwrap_or_default();
                    let answer_text = vlm::strip_think_blocks(&raw_text).trim().to_owned();
                    Ok(DirectorModelReply {
                        answer_text,
                        thinking: probe.thinking,
                        calls: probe.calls,
                        room: probe.room,
                        run_id: Some(rid),
                        metered_usd_micros: Some(metered),
                    })
                }
                Err(err) => {
                    if let Some(rid) = dispatched {
                        let metered = self.meter_dispatched(rid.as_str());
                        self.side_cost_usd_micros
                            .fetch_add(metered, Ordering::Relaxed);
                    }
                    Err(err)
                }
            }
        })
    }

    fn raw_ask<'a>(
        &'a self,
        input: Map<String, Value>,
    ) -> BoxFuture<'a, Result<Value, Error>> {
        Box::pin(async move {
            let input = director_chat::normalize_input_for_ask(input);
            let (place, captured) = self.place_tracked();
            let res =
                vlm::run_call_with_rent(&self.api, place, vlm::QWEN4_ASK, input, None, false).await;
            self.clear_active();
            let dispatched = captured
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            match res {
                Ok(run) => {
                    let metered = self.meter_dispatched(run.id.as_str());
                    self.side_cost_usd_micros
                        .fetch_add(metered, Ordering::Relaxed);
                    Ok(director_chat::normalize_ask_result(
                        run.result.unwrap_or_default(),
                    ))
                }
                Err(err) => {
                    if let Some(rid) = dispatched {
                        let metered = self.meter_dispatched(rid.as_str());
                        self.side_cost_usd_micros
                            .fetch_add(metered, Ordering::Relaxed);
                    }
                    Err(err)
                }
            }
        })
    }

    fn take_side_cost_usd_micros(&self) -> u64 {
        self.side_cost_usd_micros.swap(0, Ordering::Relaxed)
    }
}
