//! Projects (xs-151, cl-758): a folder of assets, each a stable name holding a set of files. Calcifer opens a project by its path
//! (and keeps every folder it opened in its index) and walks it: an operation makes an asset only when it has no state, and is an
//! ordinary run, sent as soon as what it reads has settled, so independent ones run at once and the machines' schedulers place
//! them. Its function is called with them, and what it makes lands as one version of the asset, its file in `files/` and its row in
//! `project.db` (cl-803), which holds all a project says and has made, one transaction per action. The reserved package `cozy` runs
//! here, free. One walker per project takes every render asked of it, and what it owes is kept in `project.db` too, so a restarted
//! Calcifer goes on with it. Its clients ask and watch; the runs go on without them.
mod actions;
mod apply;
mod assets;
mod assistant;
pub(crate) mod auto;
mod canvas;
mod copies;
mod chat;
mod chat_fit;
mod chat_hold;
mod check_files;
pub(crate) use assistant::answers_with;
pub(crate) use check_files::put_right;
mod chat_line;
mod chat_work;
pub(crate) mod code;
mod db;
mod deleted;
mod crdt;
mod crop;
mod cutouts;
mod kept;
#[cfg(test)]
mod kept_tests;
mod director_chat;
mod director_compare;
mod director_loop;
mod director_sync;
mod timeline_diff;
mod timeline_edit;
mod benchmarks;
pub(crate) mod fit;
mod films;
mod folder;
mod functions;
pub(crate) mod format;
mod guess;
pub(crate) mod graph;
mod history;
pub(crate) mod leftovers;
mod light;
pub(crate) mod purge;

#[cfg(test)]
#[path = "retired_storage_tests.rs"]
mod retired_storage_tests;
#[cfg(test)]
mod film_tests;
#[cfg(test)]
mod plain_tests;
#[cfg(test)]
mod rewrite_tests;
mod scene_plan;
#[cfg(test)]
pub(crate) mod files_room_tests;
#[cfg(test)]
mod auto_tests;
#[cfg(test)]
mod called_models_tests;
#[cfg(test)]
mod stuck_tests;
#[cfg(test)]
mod owed_tests;
#[cfg(test)]
mod picture_size_tests;
#[cfg(test)]
mod timeline_kept_tests;
#[cfg(test)]
mod director_loop_walk_tests;
#[cfg(test)]
mod video_timeline_tests;
#[cfg(test)]
mod director_tests;
#[cfg(test)]
mod old_boxes_tests;
#[cfg(test)]
mod broken_names_tests;
#[cfg(test)]
mod director_loop_tests;
#[cfg(test)]
mod web_seed_tests;
pub(crate) mod host;
mod inspect;
mod jobs;
pub(crate) mod journal;
pub(crate) mod key;
pub(crate) use db::BusyTimeoutGuard;
pub(crate) use db::by_disk;
pub(crate) use folder::DISK_FAILED;
pub(crate) use guess::closings;
pub(crate) use journal::{OpenProject, ProjectStore, RunOwner, UNSAID};
mod keyed;
mod media_refs;
mod character;
mod video_timeline;
mod take_with;
#[cfg(test)]
mod take_with_tests;
#[cfg(test)]
mod upscales_tests;
#[cfg(test)]
mod character_tests;
mod view;
pub(crate) mod model;
mod migrate;
#[cfg(test)]
mod migrate_tests;
#[cfg(test)]
mod chat_tests;
#[cfg(test)]
mod brought_tests;
#[cfg(test)]
mod check_files_tests;
#[cfg(test)]
mod chat_fit_tests;
#[cfg(test)]
mod chat_line_tests;
#[cfg(test)]
mod purge_tests;
#[cfg(test)]
mod deleted_tests;
#[cfg(test)]
mod soon_tests;
#[cfg(test)]
mod chat_work_tests;
#[cfg(test)]
mod copied_tests;
#[cfg(test)]
mod newer_tests;
#[cfg(test)]
mod lacks_cozy_tests;
#[cfg(test)]
mod link_tests;
#[cfg(test)]
mod update_tests;
#[cfg(all(test, unix))]
mod power_loss_tests;
mod nodes;
mod timeline_plan;
mod owed;
mod remote;
mod render_plan;
pub(crate) mod seen;
mod thumbs;
pub(crate) mod binder;
pub(crate) use binder::Inline;
mod tools;
mod unknown;
mod unseen;
mod upscales;
mod draft_takes;
mod edits;
mod values;
mod vlm_routes;
mod walker;
pub(crate) mod workflows;
mod written;
pub(crate) mod vault;
pub(crate) mod vault_operation;
pub(crate) mod vault_sync;

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque},
    path::{Path as FsPath, PathBuf},
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::Instant,
};

use axum::{
    Json, Router,
    body::Bytes,
    extract::{Path, Query, State, rejection::BytesRejection},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::{IntoResponse as _, Response},
    routing::{delete, get, post, put},
};
use futures_util::{FutureExt as _, StreamExt as _, future::BoxFuture, stream::FuturesUnordered};
use ::api::canonical_prompt::EnhancerMode;
use api::{
    calcifer::{AskedPrompt, Kind as RunKind, NoteLevel, On, Run, RunQuote, StagedInput, Status as RunStatus, SubmitRun, Warning},
    choices::{self, Choices},
    config::Origin,
    error::{Error, Kind},
    ids::{Digest, RunId},
    machine as v1,
    calcifer::project::{
        Approve, Approved, Asked, Asset as Row, Cancel, Cancelled, Cut, File as Listing, Import, Imported, Job, JobState, Known, Machines as ProjectMachines, AppearanceKept as ProjectAppearance, Moved as ProjectMoved, Name as ProjectName, MainFile, Open, Opened,
        Asks, Downloads, MissedRental, NO_BUDGET, NoMachine, NoRoom, Orphan, Projects as Listed, Queued, QueuedNow, Reclaim, Reclaimed, Rename, Renamed, Rendered, Runs, Said, Standing as RowStanding, State as ProjectState, Unpin, Unpinned,
        TakeNow, Unused, VersionPrefix, Warning as ProjectWarning, With,
    },
};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use sha2::{Digest as _, Sha256};
use tokio::sync::{Notify, broadcast};
use tracing::{info, warn};

use crate::{
    store::{blocking, RunJournal},
    api::{Api, Refusal, parse},
    compaction::Room,
    placement::{self, Offer},
    plan,
};
use folder::{Ask, Coming, Failed, Files, Lock, Pending, Take, Target, Tried, Version};
use format::{ALL, Doc, Standing, State as Stand, Tool};
use graph::name_key;
pub(crate) use host::Package;
pub(crate) use kept::shots_before;
use owed::Left;
use seen::{Look, Seen};
use host::{Host, Renderer};
use jobs::{Going, Jobs, Told};
use walker::{End, Frozen, Graph, Kind as JobKind, Named, Node, Turn};
use tools::Canvas;

pub(crate) use thumbs::previews;

/// The projects this Calcifer knows: those open now, by id, which each keeps in its `project.db` (cl-819). Every one it opened is
/// in `state.db`'s `projects`, by id, with its name and where it last was. A project is open while anything reads it: a call, a
/// stream, its walk (which goes until nothing is owed), a page showing it, and a plaintext one `LINGER` after a request. The last of them
/// to let go closes it (cl-823).
#[derive(Default)]
pub(crate) struct Projects {
    open: Mutex<HashMap<String, Weak<Project>>>,
    /// Plaintext projects a request used, held until `LINGER` after the last, by id, with their project.db's file as it was then.
    lingering: Mutex<HashMap<String, Lingering>>,
    /// The projects let go with work going, as their folders were gone (`left`), and from where to where each was moved.
    left: Mutex<HashMap<String, Option<(PathBuf, PathBuf)>>>,
    /// What was last heard of each published package projects name, by `with`.
    heard: Mutex<HashMap<String, Heard>>,
    /// How many times that changed: what a read said of them is good until then.
    heard_changes: AtomicU64,
    /// Held while a project is made: two first uses of one folder (two `cozy new`s, a page and the CLI) make one.
    making: Mutex<()>,
    requests:Mutex<HashMap<PathBuf,usize>>,
    /// Run submissions being answered, apart from `requests`: one waits for its run's machine, which a vault's maximum doesn't (cl-1082).
    submits:Mutex<HashMap<PathBuf,usize>>,
}

pub(super) struct RequestActivity {api:Arc<Api>,root:PathBuf,submit:bool,
    /// Open till the answer: a project that closes with its last user would open again for each step of one request (cl-1915).
    project:Option<Arc<Project>>}
impl Drop for RequestActivity {
    fn drop(&mut self) {
        drop(self.project.take());
        let projects=&self.api.projects;
        let mut requests=if self.submit { projects.submits.lock() } else { projects.requests.lock() }.expect("project requests");
        let Some(count)=requests.get_mut(&self.root) else { return };
        *count-=1;
        if *count==0 { requests.remove(&self.root); drop(requests); vault::work_ended(&self.root); }
    }
}
impl Projects {
    pub(crate) fn active_requests(&self,root:&FsPath)->bool {
        self.requests.lock().expect("project requests").get(&vault::logical(root)).is_some_and(|count|*count>0)
    }
    /// Whether a run submission to the project is being answered (`track_submit`).
    pub(crate) fn submitting(&self,root:&FsPath)->bool {
        self.submits.lock().expect("project requests").get(&vault::logical(root)).is_some_and(|count|*count>0)
    }
    fn track_request(&self,api:&Arc<Api>,root:&FsPath)->RequestActivity {
        let root=vault::logical(root);
        *self.requests.lock().expect("project requests").entry(root.clone()).or_default()+=1;
        RequestActivity {api:api.clone(),root,submit:false,project:None}
    }
    /// A run submission being answered: it may wait for its run's machine, so it's no request a vault's lock waits for (cl-1082).
    fn track_submit(&self,api:&Arc<Api>,root:&FsPath)->RequestActivity {
        let root=vault::logical(root);
        *self.submits.lock().expect("project requests").entry(root.clone()).or_default()+=1;
        RequestActivity {api:api.clone(),root,submit:true,project:None}
    }
}

/// A package as a project's read knows it: when it was last asked of, and what that found.
#[derive(Default)]
struct Heard {
    asked: Option<Instant>,
    package: Option<Arc<Package>>,
}

/// The ids a person canceled last, the newest last, and how many ever were: what is still being planned has no take yet for a cancel to
/// find, so the write that begins it looks here (cl-1705).
#[derive(Default)]
struct Canceled {
    ever: usize,
    ids: VecDeque<String>,
}

impl Canceled {
    const KEPT: usize = 256;

    fn add(&mut self, ids: &[String]) {
        self.ever += ids.len();
        self.ids.extend(ids.iter().cloned());
        self.ids.drain(..self.ids.len().saturating_sub(Self::KEPT));
    }

    /// Whether `id` was canceled after the first `since` were.
    fn has(&self, id: &str, since: usize) -> bool {
        self.ids.iter().rev().take(self.ever - since).any(|canceled| canceled == id)
    }
}

/// What goes on for a project, until it's stopped (`stop`): then nothing more begins.
#[derive(Default)]
struct Tasks {
    going: Vec<tokio::task::AbortHandle>,
    stopped: bool,
    /// How many of them haven't ended.
    left: Arc<AtomicUsize>,
}

/// One of a project's tasks, until it has ended or been dropped.
pub(crate) struct Unended(Arc<AtomicUsize>);

impl Drop for Unended {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
        vault::nudge();
    }
}

pub(crate) struct Project {
    id: String,
    code: String,
    /// What its runs are named by, `KEY-N` (cl-987).
    key: Mutex<String>,
    /// Immutable owner. A recycled physical mount path must never choose another project's root.
    root: PathBuf,
    /// Cache ownership follows the physical mount, not a replaceable viewer authorization.
    mount_id: Option<vault::MountIdentity>,
    folder: Folder,
    /// Which file its project.db was as it opened (`db_file`): another there is another project's, or a restored copy, never this one.
    db_file: Option<(u64, u64)>,
    /// What it opens its files on rentals with that keep them, once its secret is kept. None: it's encrypted, and has a key of its own.
    store: Option<std::sync::OnceLock<crate::hosted::StoreRoot>>,
    /// What its files say, as last read.
    model: tokio::sync::Mutex<Option<Arc<model::Model>>>,
    /// What streams were last told of it.
    told: Mutex<Option<model::Told>>,
    /// What its render is doing, asset by asset.
    pub(crate) jobs: Jobs,
    /// What its walker needn't read again: the jobs, and each text.
    walker: Mutex<Walker>,
    /// Whether its one walker is going. Admission and the terminal board share this lock.
    walking: Mutex<bool>,
    /// Held by who has it say what its last lock ended, and whether a task goes on trying (`journal::make_up`).
    making_up: Mutex<bool>,
    /// Until then: why it can't, as its person reads it.
    unsaid: Mutex<Option<String>>,
    /// What's done for its chats, by whom it's for: an answer's calls (`chat_work`) or summary (`chat_fit`), a message in line (`chat_line`).
    /// Whether to look again once done.
    working: Mutex<HashMap<String, bool>>,
    /// The machine that keeps a GPU for each chat's next ask, by the chat's name key (`chat_hold`).
    holds: Mutex<HashMap<String, (String, crate::Hold)>>,
    /// Video node `box_id`s with an active node-scoped Director Chat turn in flight (`cl-1846`).
    director_active: Mutex<HashMap<String, director_chat::ActiveDirector>>,
    /// Video node `box_id`s with an active Autonomous Director Loop in flight (`cl-1848`).
    director_loop_active: Mutex<HashMap<String, director_loop::ActiveDirectorLoop>>,
    /// What such a turn waits for its person's word on, by the same id.
    director_asks: Mutex<HashMap<String, director_chat::Asking>>,
    /// The summaries of its chats under way (`chat_fit`).
    sums: tokio::sync::watch::Sender<chat_fit::Sums>,
    /// Whether its files are being measured (`measure_soon`), and if so whether more landed meanwhile, measured once it ends.
    measuring: Mutex<Option<bool>>,
    /// Its walk and its chats' calls as they go, stopped if its folder is opened elsewhere (`stop`).
    tasks: Mutex<Tasks>,
    /// Held by the one that stops it (`stop`).
    stopping: Mutex<()>,
    /// Its folder, open: where that is now tells it, moved, from a copy (`copied_from`). None of an encrypted one's.
    place: Option<std::fs::File>,
    /// Tells the walker something was asked.
    asked: Notify,
    /// Tells what's being sent that some of it was canceled.
    canceled: Notify,
    /// Of each box's timeline, by its id: one render at a time.
    timelines: Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
    /// What was canceled by its id.
    canceled_ids: Mutex<Canceled>,
    /// The takes that wait for rewrites, their own prompt's or those of others they go with, by id.
    rewriting: Mutex<HashSet<String>>,
    /// What jobs download before they begin, by key: `Source from desk`.
    fetching: Mutex<BTreeMap<String, String>>,
    /// Shared prompt-enhancement service (owns per-`(project_id, box_id)` speculative slots, `cl-1855`).
    enhancer: crate::enhance::EnhancerService,
    /// Held while a cut is made.
    cutting: Arc<Mutex<()>>,
    /// How far each Edit being rendered here is, 0 to 1.
    rendering: Arc<Mutex<BTreeMap<String, f64>>>,
    /// The last search somebody asked for (`kept::look`). What it found stays until the next one, and longer if a take or a chat has it.
    searched: Mutex<Option<Arc<crate::Taking>>>,
    /// Serializes materialization of files already stored at the Hub.
    moving: tokio::sync::Mutex<()>,
    /// What opening it did to it, for the first to read it.
    said: Mutex<Vec<String>>,
    /// What kept its last render from reaching a machine (`State::unsent`).
    unsent: Mutex<Vec<Error>>,
    /// The versions this person hasn't looked at, by box id (cl-928): `state.db`'s, held here.
    unseen: Mutex<unseen::Unseen>,
    /// The drafts of its boxes, by box id.
    draft_revs: Arc<Mutex<draft_takes::Revs>>,
    /// Its folder watched while it's open, a plain one's (`Projects::look`).
    _watch: Option<platform::watch::Watcher>,
    /// What its boxes would run is guessed while it's open (`guess::keep`), since a page first showed it.
    guessing: std::sync::atomic::AtomicBool,
    /// Each box's seed drawn for its draft (cl-1123), by name key: the one its predicted request carries, which its next render takes.
    drafts: Mutex<HashMap<String, u64>>,
    /// The box a page currently focuses in this project, if any (Owner decision 2026-12-11, Paul):
    /// focusing a box with a tool attached immediately prefetches ONLY that box's model.
    focused: tokio::sync::watch::Sender<Option<(String, Instant)>>,
}

impl Drop for Project {
    /// Nothing reads it now: what Calcifer kept of it goes with it, its folder's `project.db` connection, parts and history once no
    /// `Folder` names it. What streams were told of it goes too, and a reopen reads it anew.
    fn drop(&mut self) {
        let mut identities = IDENTITIES.lock().expect("identities lock");
        if identities.get(&self.folder.dir).is_some_and(|(id, _)| *id == self.id) {
            identities.remove(&self.folder.dir);
        }
        drop(identities);
        crate::events::project_closed(&self.id);
        guess::closed();
    }
}

/// A project held open, by a stream that shows it: it closes once nothing holds it.
pub(crate) struct Reader(Arc<Project>);

impl Reader {
    pub(crate) fn id(&self) -> &str { &self.0.id }
}

#[cfg(test)]
#[path = "presence_tests.rs"]
mod presence_tests;

#[cfg(test)]
mod code_tests;

pub(crate) fn routes(api: &Arc<Api>) -> Router<Arc<Api>> {
    Router::new()
        .route("/v1/projects", post(open).get(list))
        .route("/v1/projects/{id}", get(state))
        .route("/v1/projects/{id}/imports", post(import))
        .route("/v1/projects/{id}/canvas", get(canvas::read).patch(canvas::patch))
        .route("/v1/projects/{id}/view", get(view::read).patch(view::patch))
        .route("/v1/projects/{id}/thumbs/{sha256}", get(thumbs::thumb))
        .route("/v1/projects/{id}/runs", post(runs).get(crate::api::project_list))
        .route("/v1/projects/{id}/assistant", get(assistant::now).post(assistant::say))
        .route("/v1/projects/{id}/functions", get(functions::list))
        .route("/v1/projects/{id}/functions/{name}", post(functions::call))
        .route("/v1/projects/{id}/render-actions", post(actions::submit))
        .route("/v1/projects/{id}/render-actions/{action}", get(actions::read))
        .route("/v1/projects/{id}/render-quotes", post(render_quotes))
        .route("/v1/projects/{id}/runs/submit", post(crate::runs::submit_project))
        .route("/v1/projects/{id}/runs/{run}", get(crate::api::show))
        .route("/v1/projects/{id}/runs/{run}/cancel", post(crate::api::cancel))
        .route("/v1/projects/{id}/runs/{run}/retry", post(retry))
        .route("/v1/projects/{id}/runs/{run}/events", get(crate::api::events))
        .route("/v1/projects/{id}/runs/{run}/outputs/{name}", get(crate::outputs::serve))
        .route("/v1/projects/{id}/runs/{run}/play", get(crate::play::play))
        .route("/v1/projects/{id}/runs/{run}/preview", get(crate::previews::serve))
        .route("/v1/projects/{id}/fit", post(fit::fit))
        .route("/v1/projects/{id}/focus", post(focus))
        .route("/v1/projects/{id}/benchmarks", get(benchmarks::benchmarks))
        .route("/v1/projects/{id}/cancel", post(cancel))
        .route("/v1/projects/{id}/approve", post(approve))
        .route("/v1/projects/{id}/unpin", post(unpin))
        .route("/v1/projects/{id}/rename", post(rename))
        .route("/v1/projects/{id}/machines", put(machines))
        .route("/v1/projects/{id}/appearance", put(appearance))
        .route("/v1/projects/{id}/reclaim", post(reclaim))
        .route("/v1/projects/{id}/leftovers", get(leftovers::list))
        .route("/v1/projects/{id}/leftovers/delete", post(leftovers::delete))
        .route("/v1/projects/{id}/warnings/{warning}", delete(dismiss))
        .route("/v1/projects/{id}/assets", post(assets::create))
        .route("/v1/projects/{id}/copies", post(assets::copy))
        .route("/v1/projects/{id}/assets/{name}", get(assets::read).patch(assets::patch).delete(assets::delete))
        .route("/v1/projects/{id}/assets/{name}/caption", post(vlm_routes::caption_asset))
        .route("/v1/projects/{id}/assets/{name}/enhance", post(vlm_routes::enhance_asset).delete(vlm_routes::cancel_enhance_asset))
        .route("/v1/projects/{id}/assets/{name}/director", get(director_chat::read).post(director_chat::send).delete(director_chat::clear))
        .route("/v1/projects/{id}/assets/{name}/director/stop", post(director_chat::stop))
        .route("/v1/projects/{id}/assets/{name}/director/loop/start", post(director_chat::loop_start))
        .route("/v1/projects/{id}/assets/{name}/director/loop/pause", post(director_chat::loop_pause))
        .route("/v1/projects/{id}/assets/{name}/director/loop/resume", post(director_chat::loop_resume))
        .route("/v1/projects/{id}/assets/{name}/director/loop/toggle", post(director_chat::loop_toggle))
        .route("/v1/projects/{id}/assets/{name}/prompt-context", get(vlm_routes::context::read))
        .route("/v1/projects/{id}/assets/{name}/crop", post(crop::crop_asset))
        .route("/v1/projects/{id}/assets/{name}/as-written", post(as_written))
        .route("/v1/projects/{id}/assets/{name}/downloads", post(downloads))
        .route("/v1/projects/{id}/assets/{name}/work", post(chat_work::say))
        .route("/v1/projects/{id}/assets/{name}/messages", post(chat_line::add))
        .route("/v1/projects/{id}/assets/{name}/messages/{take}", get(chat_line::read).patch(chat_line::change))
        .route("/v1/projects/{id}/read", post(assets::read_many))
        .route("/v1/projects/{id}/assets/{name}/versions", post(assets::join))
        .route("/v1/projects/{id}/assets/{name}/films/{film}", get(films::read).post(films::choose).delete(films::discard))
        .route("/v1/projects/{id}/assets/{name}/shots/{shot}/refs/{index}/picture", get(cutouts::picture))
        .route("/v1/projects/{id}/assets/{name}/versions/{number}", delete(assets::discard).patch(assets::patch_version))
        .route("/v1/projects/{id}/assets/{name}/versions/{number}/seen", post(unseen::seen))
        .route("/v1/projects/{id}/assets/{name}/versions/{number}/upscale", post(upscales::pick))
        .route("/v1/projects/{id}/assets/{name}/upscales/{upscale}", delete(upscales::discard).post(upscales::bring_back))
        .route("/v1/projects/{id}/assets/{name}/drafts/{draft}", put(draft_takes::put).patch(draft_takes::patch).delete(draft_takes::delete))
        .route("/v1/projects/{id}/assets/{name}/drafts/{draft}/plan", post(vlm_routes::plan_draft).delete(vlm_routes::cancel_plan))
        .route("/v1/projects/{id}/files/{file}", get(file))
        .route("/v1/projects/{id}/cuts/{cut}", get(cut))
        .route("/v1/projects/{id}/nodes", get(nodes::read))
        .route("/v1/projects/{id}/apply", post(apply::apply))
        .route("/v1/projects/{id}/integrity", get(integrity))
        .route("/v1/projects/{id}/check-files", get(check_files::check))
        .route("/v1/projects/{id}/history", get(history::list))
        .route("/v1/projects/{id}/history/undo", post(history::undo))
        .route("/v1/projects/{id}/history/redo", post(history::redo))
        .route("/v1/projects/{id}/deleted", get(deleted::list))
        .route("/v1/projects/{id}/deleted/{item}", post(deleted::restore).delete(deleted::delete))
        .route_layer(axum::middleware::from_fn(history::record))
        // Outside the history's: a write answered again is no edit of its own.
        .route_layer(axum::middleware::from_fn_with_state(api.clone(), keyed::answered))
        // Inspection only needs local media. Do not attach a journal or resume jobs for this read.
        .route("/v1/projects/{id}/inspect", get(inspect::inspect))
        .route_layer(axum::middleware::from_fn_with_state(api.clone(), vault::privacy))
        .route("/v1/projects/{id}/vault", get(vault::read).post(vault::write))
        .route("/v1/projects/{id}/vault/sync", post(vault_sync::sync))
        .route("/v1/projects/{id}/vault/status", get(vault_sync::status))
        .route("/v1/vaults/clone", post(vault_sync::clone_vault))
        .route("/v1/projects/{id}/vault/operations/{operation}", axum::routing::put(vault_operation::write).delete(vault_operation::acknowledge))
        .route("/v1/projects/{id}/address", get(address))
        // Retain vault protection without attaching a journal and resuming work (keyed::answered).
        .route("/v1/projects/{id}/render-plan", get(render_plan::read)
            .route_layer(axum::middleware::from_fn_with_state(api.clone(), vault::privacy)))
        // A project's folder renamed or trashed (cl-1097): outside the layers, as nothing of it may stay open, and a locked one moves too.
        .route("/v1/projects/{id}/name", put(name))
        .route("/v1/projects/{id}", delete(delete_project))
        .route("/v1/projects/{id}/listing", delete(unlist))
        .route("/v1/projects/{id}/key", get(key::read).put(key::change))
}

/// Watches the plain project `id`'s folder `dir`, for what changes with no write of Calcifer's: a file into or out of `files/` (one
/// leaving is on another computer), another program's commit to project.db.
fn watch(id: &str, dir: &FsPath) -> Option<platform::watch::Watcher> {
    use platform::watch::{Watcher, Writes};
    let (stirred, files) = (id.to_owned(), dir.join(folder::FILES));
    let dirs = [(dir, Writes::Named(&[db::DB, db::WAL])), (files.as_path(), Writes::None)];
    Watcher::new("project-watch", &dirs, move || crate::events::project_stirred(&stirred))
        .inspect_err(|error| crate::private_io::warn_of(dir, "what other programs change in it isn't seen", || error.to_string()))
        .ok()
}

impl Projects {
    /// Each of the `stirred` open projects told to the streams if its folder's change moved its revision (`revision`). Its revision is read
    /// through its own folder, and told only while it's still open: a forget takes it out under `open` before letting go of what Calcifer
    /// kept of it (cl-822), which a look mustn't make again.
    pub(crate) fn look(&self, stirred: &std::collections::BTreeSet<String>) {
        for project in self.now_open().into_iter().filter(|project| stirred.contains(&project.id)) {
            let id = &project.id;
            let dir = &project.folder.dir;
            if vault::encrypted(&project.root) { continue; }
            if project.require_view().is_err() {
                // Its folder went: a page showing it reads it again, and says so where it stands (cl-980). Held while it's told, as below.
                let still = self.open.lock().expect("projects lock");
                if !dir.exists() && still.get(id).is_some_and(|open| open.strong_count() > 0) {
                    crate::events::project_looked(dir, "gone".to_owned());
                }
                continue;
            }
            let rev = format!("{}.{}", project.folder.stamp(), stamp(&dir.join(folder::FILES)));
            // Held while it's told: a forget waits for it.
            let still = self.open.lock().expect("projects lock");
            if still.get(id).is_some_and(|open| open.strong_count() > 0) {
                crate::events::project_looked(dir, rev);
            }
        }
    }

    /// The machine `old` named has its Hub's name now, a rental ordered under its handle (cl-1106): each open project that chose it
    /// chooses it by that name, its renders asked of it go there, and every page showing one reads it again. A closed project takes the
    /// name at its next read (`chosen`) and its next walk (`renders_follow`).
    pub(crate) fn machine_renamed(&self, api: &Api, old: &str) {
        for project in self.now_open() {
            let folder = &project.folder;
            let chose = folder.machines().is_ok_and(|machines| machines.iter().any(|name| name.eq_ignore_ascii_case(old)));
            if chose {
                drop(chosen(api, folder));
            }
            let asked = renders_follow(api, folder).unwrap_or_else(|e| {
                crate::private_io::warn_of(&folder.dir, &format!("its renders asked of {old} keep that name ({})", e.code), || e.message.clone());
                false
            });
            if chose || asked {
                crate::events::project_settled(&folder.dir);
            }
        }
    }

    /// The models that what waits in the open projects reads (`Walker::reads`).
    pub(crate) fn waited_for(&self) -> Vec<String> {
        self.now_open().iter().flat_map(|project| project.walker.lock().expect("walker lock").waited_for()).collect()
    }

    /// Each project open now, held for as long as the caller holds it.
    fn now_open(&self) -> Vec<Arc<Project>> {
        self.open.lock().expect("projects lock").values().filter_map(Weak::upgrade).collect()
    }

    /// Whether project `id` is open, maybe where it was before it moved, or was let go as it moved, with work going.
    fn worked_on(&self, id: &str) -> bool {
        self.left.lock().expect("left lock").contains_key(id) || self.open.lock().expect("projects lock").get(id).is_some_and(|open| open.strong_count() > 0)
    }

    /// Project `id` as it's open now, if it is.
    fn open_now(&self, id: &str) -> Option<Arc<Project>> {
        let project = self.open.lock().expect("projects lock").get(id).and_then(Weak::upgrade)?;
        project.require_view().ok()?;
        Some(project)
    }

    /// The project a route's `{id}` names (`api::calcifer::project::NAMED_BY`): its id, public code or name, or its folder on this computer. Open,
    /// else opened from the index. It stays open while the answer is held, and a plaintext one `LINGER` after.
    fn get(&self, api: &Arc<Api>, named: &str) -> Result<Arc<Project>, Refusal> {
        let project = self.found(api, named)?;
        self.linger(api, &project);
        Ok(project)
    }

    fn found(&self, api: &Arc<Api>, named: &str) -> Result<Arc<Project>, Refusal> {
        match self.found_now(api, named) {
            // It was moved just then: found where it is now, if it was opened there.
            Err(Refusal(error)) if error.code == crate::private_io::MOVED_AWAY => self.found_now(api, named),
            found => found,
        }
    }

    fn found_now(&self, api: &Arc<Api>, named: &str) -> Result<Arc<Project>, Refusal> {
        if let Some(project) = self.open_now(named) {
            return Ok(project);
        }
        if api::target::written_as_path(named.trim()) {
            return self.open(api, &self::named(api, named).map_err(Refusal)?).map_err(Refusal);
        }
        let entry = known(api, named.trim()).map_err(Refusal)?;
        let project = self.open(api, &entry.path).map_err(Refusal)?;
        if project.id != entry.id {
            let said = format!("{named} was in {}, but that folder holds a different project now.", entry.path.display());
            return Err(Refusal(Error::new(Kind::NotFound, "project_unknown", said).next("cozy open")));
        }
        // Opened for a call: used now, which the index lists by.
        api.calcifer.store().project_opened_while(&project.id, &project.root, Some(now_ms()), Some(&project.code), &|| project.in_place()).map_err(|error| Refusal(not_opened(error)))?;
        used_now(api, &project.id);
        Ok(project)
    }

    /// A plain project open in `dir` whose project.db isn't the file it was (its folder deleted or moved, and another there now), let go:
    /// what opens there now reads the new file, never the old one's connections and document an open project keeps shared.
    fn let_go_replaced(&self, api: &Api, dir: &FsPath) -> Result<(), Error> {
        let now = db_file(dir);
        for open in self.now_open().into_iter().filter(|open| open.place.is_some() && open.folder.dir == dir && open.db_file != now) {
            // Its work goes on where it was moved to, and what is here is a copy of it: the index says so to `copied_from`.
            if let Some(at) = moved_to(api, &open).filter(|at| at != dir) {
                reserve_code(api.calcifer.store(), &open.id, &unique_name(api, &open.id, &at, folder_name(&at))?, &at, Some(&open.code))?;
            }
            stop(api, &open)?;
        }
        Ok(())
    }

    /// Every currently open project (encrypted or plain) checkpoints and closes its SQLite
    /// connections before Calcifer exits and detaches from live vault supervisors. What goes on for it ends first, and is owed at the next
    /// start: a walk still going would see its own tasks canceled as the runtime ends, and write that down as its render's failure (cl-1833).
    pub(crate) fn close_all_open(&self, until: Instant) {
        let open: Vec<Arc<Project>> = self.now_open();
        self.open.lock().expect("projects lock").clear();
        open.iter().for_each(|project| project.stops());
        // One stuck step doesn't take the others' time to close: they have a moment to end what they're doing, and it comes last.
        let second = std::time::Duration::from_secs(1);
        let ended = until.checked_sub(5 * second).unwrap_or(until).max(Instant::now() + second).min(until);
        let (still, hangs): (Vec<_>, Vec<_>) = open.into_iter().partition(|project| project.has_stopped(ended));
        hangs.iter().for_each(|_| warn!("an open project's work didn't end as Calcifer stopped"));
        for project in still.into_iter().chain(hangs) {
            if let Ok(mut model) = project.model.try_lock() { *model = None; }
            if let Ok(mut told) = project.told.try_lock() { *told = None; }
            crate::events::release_project_readers(&project.id);
            if let Err(error) = project.folder.close_connections(true, until) {
                warn!(code = %error.code, "an open project didn't finish checkpointing as Calcifer stopped");
            }
        }
    }

    /// Every project held after its last request let go, its connections closed and its WAL emptied first: Calcifer stops. Each waits
    /// for its database's uses in flight to end, up to the stop's deadline `until`, then is left with its WAL.
    pub(crate) fn close_lingering(&self, until: Instant) {
        let lingering: Vec<Lingering> = self.lingering.lock().expect("lingering lock").drain().map(|(_, held)| held).collect();
        for held in lingering {
            if let Err(error) = held.project.folder.close_connections(true, until) {
                warn!(code = %error.code, "a project held after its request didn't close as Calcifer stopped");
            }
        }
    }

    /// `project`, a plaintext one a request used, held open until `LINGER` after this, its last use: one task a project lets it go.
    fn linger(&self, api: &Arc<Api>, project: &Arc<Project>) {
        if vault::encrypted(&project.root) {
            return;
        }
        let Ok(runtime) = tokio::runtime::Handle::try_current() else { return };
        let held = Lingering { project: project.clone(), until: Instant::now() + LINGER };
        let fresh = self.lingering.lock().expect("lingering lock").insert(project.id.clone(), held).is_none();
        if !fresh {
            return;
        }
        let (api, id) = (api.clone(), project.id.clone());
        runtime.spawn(async move {
            loop {
                let Some(until) = api.projects.lingering.lock().expect("lingering lock").get(&id).map(|held| held.until) else { return };
                tokio::time::sleep_until(until.into()).await;
                let mut lingering = api.projects.lingering.lock().expect("lingering lock");
                if lingering.get(&id).is_some_and(|held| held.until <= Instant::now()) {
                    let gone = lingering.remove(&id);
                    drop(lingering);
                    drop(gone);
                    return;
                }
            }
        });
    }

    /// Project `id` held open by a stream that shows it, until the stream lets it go.
    pub(crate) fn reader(&self, api: &Arc<Api>, id: &str) -> Result<Reader, Refusal> {
        self.event_reader(api, id, false)
    }

    pub(crate) fn event_reader(&self, api: &Arc<Api>, id: &str, observe_only: bool) -> Result<Reader, Refusal> {
        let project = self.get(api, id)?;
        // Pages prepare likely tools (cl-1104). A terminal following a
        // receipt must never warm unrelated drafts.
        if !observe_only {
            guess::keep(api, &project);
        }
        Ok(Reader(project))
    }

    /// The project in `dir` (canonical), opened if it isn't, given its id and name and recorded in the index; its walk goes on when
    /// one is owed. It stays open while the answer is held.
    fn open(&self, api: &Arc<Api>, dir: &FsPath) -> Result<Arc<Project>, Error> {
        let loaded = self.load(api, dir)?;
        self.take(api, loaded)
    }

    fn load(&self, api: &Arc<Api>, dir: &FsPath) -> Result<Loaded, Error> {
        let root = vault::logical(&vault::real(dir));
        vault::recover_opening(&root)?;
        let mount_id = vault::mount_identity(&root);
        let physical = current_view(&root)?;
        let dir = physical.as_path();
        self.let_go_replaced(api, dir)?;
        let place = Place::of(dir);
        let (folder, identified) = tokio::task::block_in_place(|| Folder::open_with(dir, api.machines.hubs.home(), |folder| {
            folder.knows(&api.packages);
            let identified = identify_loaded(api, folder, &place)?;
            let id = &identified.id;
            // Open somewhere else: its folder was moved here, since a copy has an id of its own by now.
            let moved = {
                let open = self.open.lock().expect("projects lock");
                // Asked with the turn held that an open where it is now needs: that one goes on, and stops this one.
                place.or_moved()?;
                open.get(id).and_then(Weak::upgrade)
            }.filter(|open| open.root != root || open.mount_id != mount_id || open.folder.dir != dir);
            if let Some(open) = moved && let Err(error) = stop(api, &open) { warn!("a project: its work where it was before its folder moved hasn't stopped: {}", error.code); }
            Ok(identified)
        })).map_err(|error| place.why(error))?;
        Ok(Loaded { place, mount_id, folder, identified })
    }

    fn take(&self, api: &Arc<Api>, loaded: Loaded) -> Result<Arc<Project>, Error> {
        let Loaded { place, mount_id, folder, identified: Identified { id, name, code, key } } = loaded;
        let (dir, root) = (place.dir.as_path(), place.root.clone());
        IDENTITIES.lock().expect("identities lock").insert(dir.to_owned(), (id.clone(), name));
        crate::events::project_opened(dir);
        let mut open = self.open.lock().expect("projects lock");
        place.or_moved()?;
        let file = db_file(dir);
        let project = match open.get(&id).and_then(Weak::upgrade)
            .filter(|project| project.root == root && project.mount_id == mount_id && project.folder.dir == dir && project.db_file == file) {
            Some(project) => {
                *project.key.lock().expect("key lock") = key;
                project
            }
            None => {
                let unseen=unseen::read(&folder,&id)?;
                // An encrypted project has its key for this already (`vault::ProjectWorkerScope`).
                let store = (!vault::encrypted(&root)).then(std::sync::OnceLock::new);
                if let Some(kept) = &store {
                    match store_root(&folder, &id, false) {
                        Ok(root) => drop(kept.set(root)),
                        Err(why) => warn!("a project has no key yet for what it has on rentals that keep projects: {why}"),
                    }
                }
                let place = (!vault::encrypted(&root)).then(|| std::fs::File::open(dir).ok()).flatten();
                let watch = (!vault::encrypted(&root)).then(|| watch(&id, dir)).flatten();
                let project = Arc::new(Project {
                    id: id.clone(),
                    code,
                    key: Mutex::new(key),
                    root,
                    mount_id,
                    folder,
                    db_file: file,
                    store,
                    jobs: Jobs::new(id.clone()),
                    model: tokio::sync::Mutex::default(),
                    told: Mutex::default(),
                    walker: Mutex::default(),
                    walking: Mutex::new(false),
                    making_up: Mutex::default(),
                    unsaid: Mutex::default(),
                    working: Mutex::default(),
                    holds: Mutex::default(),
                    director_active: Mutex::default(),
                    director_loop_active: Mutex::default(),
                    director_asks: Mutex::default(),
                    sums: tokio::sync::watch::Sender::default(),
                    measuring: Mutex::new(None),
                    tasks: Mutex::default(),
                    stopping: Mutex::default(),
                    place,
                    asked: Notify::new(),
                    canceled: Notify::new(),
                    timelines: Mutex::default(),
                    canceled_ids: Mutex::default(),
                    rewriting: Mutex::default(),
                    fetching: Mutex::default(),
                    enhancer: api.enhancer.clone(),
                    cutting: Arc::default(),
                    rendering: Arc::default(),
                    searched: Mutex::default(),
                    moving: tokio::sync::Mutex::default(),
                    said: Mutex::default(),
                    unsent: Mutex::default(),
                    unseen: Mutex::new(unseen),
                    draft_revs: Arc::default(),
                    _watch: watch,
                    guessing: Default::default(),
                    drafts: Mutex::default(),
                    focused: tokio::sync::watch::channel(None).0,
                });
                // What closed since the last open goes from the list.
                open.retain(|_, held| held.strong_count() > 0);
                open.insert(id, Arc::downgrade(&project));
                if let Some(board) = project.folder.last_board() {
                    project.jobs.ended_on(board);
                }
                project
            }
        };
        drop(open);
        crate::runs::files::leave(&project.id, Some(dir));
        // Calcifer finds its journal while anything holds it open.
        api.calcifer.note_open(RunOwner::of(&project, &api.calcifer));
        // Its deleted boxes looked at as it opens, if it has any.
        purge::opened(&project.id, &project.folder);
        if let Err(error) = crate::store::blocking(|| draft_takes::move_in(&project.folder)) {
            warn!(code = %error.code, "a project's drafts from an earlier Cozy wait for its next open");
        }
        // One-shot, undoable project-open migrations: legacy prompt fields (`instructions`, H3 beats), Diffusers request words.
        match crate::store::blocking(|| migrate::on_open(&project.folder)) {
            Ok(warnings) if !warnings.is_empty() => {
                let mut told = project.said.lock().expect("said lock");
                for warning in warnings {
                    if !told.contains(&warning) {
                        told.push(warning);
                    }
                }
            }
            Ok(_) => {}
            Err(error) => {
                crate::private_io::warn_of(&project.folder.dir, &format!("its migration waits for its next open ({})", error.code), || error.message.clone());
            }
        }
        // Told until a reader hears it: a project closes when nothing holds it, so this open may not be the one read.
        if let Some(said) = copy_note(&project.root) {
            let mut told = project.said.lock().expect("said lock");
            if !told.contains(&said) { told.push(said); }
        }
        project.require_view()?;
        // Moved while it worked: that goes on here, whoever opened it.
        let left = self.left.lock().expect("left lock").remove(&project.id);
        if let Some(moved) = left {
            if let Some((from, _)) = moved.filter(|(from, _)| !same_folder(from, &project.root)) { crate::private_io::left_copy(&from, &project.root); }
            let (api, id) = (api.clone(), project.id.clone());
            tokio::spawn(async move {
                if let Err(error) = api.projects.store(&api, &id).await { warn!(code = %error.code, "a moved project's work waits until it's used"); }
            });
        }
        Ok(project)
    }

}

/// A run that a person canceled: no version, and no failure of its asset.
const CANCELED: &str = "version_canceled";
/// Why a render made nothing that a lock ended.
const BY_LOCK: &str = "the project was locked";
/// A box was renamed as something landed in it (`Walk::gone_since`).
const RENAMED: &str = "asset_renamed";
/// How long what was heard of a package stands before a read asks again, in the background.
const HEARD_FOR: std::time::Duration = std::time::Duration::from_secs(5 * 60);

/// How long a plaintext project a request opened stays open after it: asked again meanwhile (a page's next read, a client's next
/// call), it isn't loaded again (cl-1010: each run list of a 3,000-box project loaded its whole document, 50–60 ms, 200 four at once).
/// An encrypted one closes with its request, as every project did.
const LINGER: std::time::Duration = std::time::Duration::from_secs(2);

/// A project held open after a request (`Projects::linger`).
struct Lingering {
    project: Arc<Project>,
    until: Instant,
}

/// A project where it was opened, or as who asks for it names it. A plain one that's open is known by its `project.db`: once its folder
/// was moved, what's at its path may be a copy with the same id.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Located {
    pub(crate) id: String,
    pub(crate) root: PathBuf,
    file: Option<(u64, u64)>,
    /// `Project::store` of one that's open.
    pub(crate) store: Option<crate::hosted::Store>,
}

impl Located {
    pub(crate) fn named(id: &str, root: &FsPath) -> Self { Self { id: id.to_owned(), root: root.to_owned(), file: None, store: None } }

    /// Whether the plain project is the one in `view`. Of one that's open, nothing there is opened to tell.
    pub(crate) fn is_in(&self, view: &FsPath) -> bool {
        match self.file {
            Some(_) => db_file(view) == self.file,
            None => vault::plain_project_id(view).as_ref() == Some(&self.id),
        }
    }
}

/// A project's folder as an open comes to it, taken before its database is opened. Moved while that goes on, the project may be open where it
/// is now before this open ends: then this one writes nothing of it, and takes nothing's place.
struct Place { dir: PathBuf, root: PathBuf, project: bool, sealed: bool, file: Option<(u64, u64)> }

impl Place {
    fn of(dir: &FsPath) -> Self {
        let root = vault::logical(dir);
        Self { dir: dir.to_owned(), project: Folder::is_project(dir), sealed: vault::has_keybag(&root), root, file: db_file(dir) }
    }

    /// Whether what was there then still is.
    fn still(&self) -> bool {
        let sealed = vault::has_keybag(&self.root);
        let same = || Folder::is_project(&self.dir) && db_file(&self.dir) == self.file;
        // A view stays for a while though its folder is gone.
        if self.dir != self.root { sealed && same() } else { sealed == self.sealed && (sealed || same()) }
    }

    fn or_moved(&self) -> Result<(), Error> {
        if self.still() { Ok(()) } else { Err(not_opened(crate::store::StoreError::ProjectMoved)) }
    }

    /// `error` as whoever asked hears it: of a project that went while it was read, only that.
    fn why(&self, error: Error) -> Error { if self.project { self.or_moved().err().unwrap_or(error) } else { error } }
}

/// A project read and known by its id, before it's open to others.
struct Loaded { place: Place, mount_id: Option<vault::MountIdentity>, folder: Folder, identified: Identified }

/// Which file `dir`'s project.db is: its device and inode. Elsewhere none: Windows can't delete a database a process has open.
fn db_file(dir: &FsPath) -> Option<(u64, u64)> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        std::fs::metadata(dir.join("project.db")).ok().map(|meta| (meta.dev(), meta.ino()))
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
        None
    }
}

/// What kind of piece of a record can't be read, and where it is.
pub(crate) fn unparsed(error: &serde_json::Error) -> String {
    format!("{:?} at line {}, column {}", error.classify(), error.line(), error.column())
}

/// Where a run of the project in `dir` lands its outputs.
pub(crate) fn landing(dir: &FsPath) -> PathBuf {
    vault::logical(dir).join(folder::RUNS)
}

/// Project `id` opened again for Calcifer's work on it, as any request opens it: none for a locked or unknown one.
pub(crate) fn reopen(api: &Arc<Api>, id: &str) -> Option<RunOwner> {
    api.projects.get(api, id).ok().map(|project| RunOwner::of(&project, &api.calcifer))
}

/// The project a run's landing folder is in, if it's one.
pub(crate) fn of_landing(out_dir: &FsPath) -> Option<&FsPath> {
    out_dir.file_name().is_some_and(|name| name == folder::RUNS).then(|| out_dir.parent()).flatten()
}

/// The folder of the project a request names (`api::calcifer::project::NAMED_BY`): its id, public code or name in the index, or the project holding
/// a folder of this computer's, by its absolute path. Never a client's folder: a relative path names none.
pub(crate) fn named(api: &Api, text: &str) -> Result<PathBuf, Error> {
    let text = text.trim();
    let path = FsPath::new(text);
    if api::target::written_as_path(text) {
        if !path.is_absolute() {
            let said = format!("{text} is a relative path, and Cozy can't tell which folder it starts from.");
            return Err(Error::new(Kind::Usage, "project_path", said).remedy("Use the project's name, id or code, or the absolute path of its folder."));
        }
        let path = &vault::of_a_project(path)?;
        in_reach(api, path)?;
        vault::recover_opening(path)?;
        let root = match path.ancestors().find(|root| vault::encrypted(root)) {
            Some(root) => { let root = vault::real(root); vault::end_moved(api, &root).err().unwrap_or(root) }
            None => holding(path)?,
        };
        refuse_own_folder(&root)?;
        return Ok(root);
    }
    Ok(known(api, text)?.path)
}

/// Whether a reader of project `id` hears its names now (runs, boxes, local packages): one this computer knows, never a locked one.
/// The one test for its events and for machines' pictures (cl-1230).
pub(crate) fn readable(api: &Api, id: &str) -> bool {
    api.calcifer.store().known_project(id).ok().flatten().is_some_and(|known| vault::require_path(&known.path).is_ok())
}

/// Where project `id` was, if its folder can't be found: gone for good, it leaves the index as `indexed` lets it go. None while it's there.
pub(crate) fn gone(api: &Api, id: &str) -> Option<PathBuf> {
    let entry = api.calcifer.store().known_project(id).ok().flatten()?;
    match entry.seen.look(&entry.path) {
        Look::There => None,
        Look::Away => Some(entry.path),
        Look::Gone => {
            let gone = (entry.id, entry.path);
            let_go(api, std::slice::from_ref(&gone)).is_ok_and(|left| left).then_some(gone.1)
        }
    }
}

/// What is said of a project whose folder can't be seen: never that it's no project, or none of this computer's.
fn out_of_reach(path: &FsPath) -> Error {
    Error::new(Kind::Conflict, "project_out_of_reach", format!("The project in {} isn't reachable now.", path.display()))
        .remedy("Connect its drive, or put its folder back. If it's gone for good, remove it from the list under Projects.")
}

/// Refused if the index has a project in `path` that can't be seen now.
fn in_reach(api: &Api, path: &FsPath) -> Result<(), Error> {
    let entry = api.calcifer.store().project_in(path).map_err(|e| Error::internal("calcifer_store", e.to_string()))?;
    match entry { Some(entry) if entry.seen.look(&entry.path) == Look::Away => Err(out_of_reach(&entry.path)), _ => Ok(()) }
}

/// Whether no folder this computer knows of holds encrypted project `id` any more: a locked one's index row has its folder and not its id,
/// which its keybag says. One that can't be read may hold it.
pub(crate) fn nowhere(store: &crate::store::Store, id: &str) -> bool {
    let another = |entry: &crate::state::KnownProject| match entry.seen.look(&entry.path) {
        Look::Gone => true,
        _ if entry.id == id => false,
        Look::Away => !entry.id.starts_with(LOCKED),
        Look::There => !vault::encrypted(&entry.path) || vault::project_id(&entry.path).is_some_and(|its| its != id),
    };
    store.project_rows().is_ok_and(|known| known.iter().all(another))
}

/// Projects whose folders are gone (deleted or moved), or that a person took off the list, leave this computer (cl-1031): Calcifer keeps
/// nothing of them, their runs' routes go, and the local machine retires every record of it: now, as its last run there ends, or, when it isn't running, as it
/// starts. Everything of value is in the folder: opened again from it, a project registers again from its own project.db. Each of `gone` is a
/// project's id and the folder that isn't there; one opened somewhere else meanwhile stays. Whether all of them left.
fn let_go(api: &Api, gone: &[(String, PathBuf)]) -> Result<bool, Error> {
    let store = api.calcifer.store();
    let left = store.projects_gone(gone).map_err(|e| Error::internal("calcifer_store", e.to_string()))?;
    let all = left.len() == gone.len();
    // One that was opened somewhere else while the index let it go is followed there.
    went(api, &left.into_iter().filter(|id| !matches!(store.known_project(id), Ok(Some(_)))).collect::<Vec<_>>());
    Ok(all)
}

/// Projects `ids` aren't where their folders were: what Calcifer follows of them there goes, and the local machine is told.
fn went(api: &Api, ids: &[String]) {
    for id in ids { left(api, id, None); }
    if let (Ok(Some(link)), Ok(runtime)) = (api.calcifer.link("local"), tokio::runtime::Handle::try_current()) {
        let ids = ids.to_vec();
        runtime.spawn(async move {
            for id in ids {
                if let Err(error) = link.project_gone(&id).await { warn!("a project whose folder is gone keeps its records on the local machine: {error}"); }
            }
        });
    }
}

/// The index, last used first. A project whose folder was deleted or moved leaves it as it's found so, and its name is free. Its
/// `project.db` keeps its id and name: opened again by its path it is back as it was, or as `<name>_2` if another took the name
/// meanwhile. One that only can't be seen, as its drive is away, stays, and is `away`.
fn indexed(api: &Api) -> Result<Vec<crate::state::KnownProject>, Error> {
    let store = api.calcifer.store();
    let failed = |e: crate::store::StoreError| Error::internal("calcifer_store", e.to_string());
    let known = store.known_projects().map_err(failed)?;
    // One whose storage change can't be recovered stays, and says why when it's opened: the others are found without it.
    let stuck: HashSet<_> = known.iter().filter(|entry| match vault::recover_conversion(&entry.path) {
        Ok(()) => false,
        Err(why) => {
            vault::once(&entry.path, "conversion", &why.code, || format!("a project's last storage change isn't finished: {}", why.code));
            true
        }
    }).map(|entry| entry.id.clone()).collect();
    let (mut here, mut gone) = (vec![], vec![]);
    for mut entry in known {
        match entry.seen.look(&entry.path) {
            Look::Gone if !stuck.contains(&entry.id) => gone.push(entry),
            look => {
                entry.away = look == Look::Away;
                here.push(entry);
            }
        }
    }
    // One that was moved and opened there since this began is looked for again, where it is now.
    if !gone.is_empty() && !let_go(api, &gone.into_iter().map(|entry| (entry.id, entry.path)).collect::<Vec<_>>())? {
        return indexed(api);
    }
    // An earlier Calcifer may have opened one of its own folders: its row stays, unlisted and unopened.
    here.retain(|entry| !own_folder(&entry.path));
    // Every project has a code, its only address (cl-1171): a plain one with none in the index gets one now; an encrypted one's is its
    // keybag's (`as_named`). One whose decryption finished only now has its own.
    for entry in here.iter_mut().filter(|entry| !entry.away) {
        if entry.id.starts_with(LOCKED) {
            if let Some(plain) = plain_again(store, entry) { *entry = plain; }
        } else if entry.code.is_empty() && !vault::encrypted(&entry.path) {
            entry.code = backfill_code(store, entry)?;
        }
    }
    Ok(here)
}

/// The project of a row that says only its folder (`Store::project_locked`), if it's encrypted no more: known by the id and code in its
/// `project.db`, which the index keeps. None while that can't be read, and for a copy of a project in another folder, whose id is that
/// one's: the row stays as it is, and opening the project says why, or gives it an id.
pub(crate) fn plain_again(store: &crate::store::Store, entry: &crate::state::KnownProject) -> Option<crate::state::KnownProject> {
    if !entry.id.starts_with(LOCKED) || vault::encrypted(&entry.path) || vault::changing(&entry.path) { return None; }
    let (id, kept) = vault::plain_address(&entry.path)?;
    if original(store, &id, &entry.path).is_some() { return None; }
    let plain = crate::state::KnownProject { id, ..entry.clone() };
    let code = match kept.map(|code| reserve_code(store, &plain.id, &plain.name, &plain.path, Some(&code))) {
        Some(reserved) if !reserved.as_ref().is_err_and(|error| error.code == "project_code_conflict") => reserved,
        // It holds none, or another project's.
        _ => backfill_code(store, &plain),
    };
    match code {
        Ok(code) => Some(crate::state::KnownProject { code, ..plain }),
        Err(error) => { crate::private_io::warn_of(&entry.path, &format!("the index couldn't keep its id ({})", error.code), || error.message.clone()); None }
    }
}

/// A plain project's code, for an index from before codes: its `project.db`'s when that's free here, else a new one, kept in the index and,
/// when it opens, in its `project.db`. Even one that can't be opened has one: its address says why.
fn backfill_code(store: &crate::store::Store, entry: &crate::state::KnownProject) -> Result<String, Error> {
    let path = entry.path.join(db::DB);
    let conn = path.is_file().then(|| db::open(&path).ok()).flatten()
        .filter(|conn| db::identity(conn).is_some_and(|(id, _)| id == entry.id));
    let kept = conn.as_ref().and_then(|conn| db::meta(conn, "code"));
    let code = match reserve_code(store, &entry.id, &entry.name, &entry.path, kept.as_deref()) {
        Err(error) if error.code == "project_code_conflict" => reserve_code(store, &entry.id, &entry.name, &entry.path, None)?,
        reserved => reserved?,
    };
    if let Some(conn) = conn.filter(|_| kept.as_deref() != Some(&code)) {
        if let Err(error) = db::set_meta(&conn, &path, "code", Some(&code)) { crate::private_io::warn_of(&entry.path, &format!("its code is kept at its next open ({})", error.code), || error.message.clone()); }
    }
    Ok(code)
}

/// A locked encrypted project as the index's row for it says it outside Calcifer: by its keybag's id and code, never the row's
/// `locked-` handle, which names only its folder here (cl-984, cl-1171). One whose keybag can't be read is named by its handle, and its
/// address says why it can't open. Any other row as it is.
fn as_named(entry: crate::state::KnownProject) -> crate::state::KnownProject {
    if !(entry.id.starts_with(LOCKED) || entry.code.is_empty() && vault::encrypted(&entry.path)) { return entry; }
    match vault::kept_in_keybag(&entry.path) {
        Some((id, code)) if entry.id.starts_with(LOCKED) => crate::state::KnownProject { id, code, ..entry },
        Some((_, code)) => crate::state::KnownProject { code, ..entry },
        None => crate::state::KnownProject { code: code::derived(&entry.id), ..entry },
    }
}

/// What the index's row of a locked encrypted project is keyed by (`Store::project_locked`).
const LOCKED: &str = "locked-";

/// The project the index knows by `text`, its id, public code or its name (in any case). A locked one by its keybag's (`as_named`).
fn known(api: &Api, text: &str) -> Result<crate::state::KnownProject, Error> {
    let entry = listed_as(api, text)?;
    if entry.away { Err(out_of_reach(&entry.path)) } else { Ok(entry) }
}

/// [`known`], also one that isn't reachable now.
fn listed_as(api: &Api, text: &str) -> Result<crate::state::KnownProject, Error> {
    let mut indexed: Vec<_> = indexed(api)?.into_iter().map(as_named).collect();
    // Copies of an encrypted project share its id and code, also with one that was decrypted: they name the one that can be read.
    indexed.sort_by_key(|entry| (entry.away, vault::locked_now(&entry.path)));
    if let Some(at) = indexed.iter().position(|entry| entry.id == text) {
        return Ok(indexed.swap_remove(at));
    }
    if let Some(code) = code::parse(text) {
        if let Some(at) = indexed.iter().position(|entry| entry.code == code) {
            return Ok(indexed.swap_remove(at));
        }
    }
    let mut named: Vec<_> = indexed.into_iter().filter(|entry| entry.name.eq_ignore_ascii_case(text)).collect();
    match named.len() {
        // One whose folder went is known by its folder alone (cl-1031): opened from it again, it is back as it was.
        0 => Err(Error::new(Kind::NotFound, "project_unknown", format!("There's no project called {text} on this computer."))
            .remedy("If its folder moved or its drive was disconnected, open the folder again where it is now.")
            .next("cozy open <folder>")),
        1 => Ok(named.remove(0)),
        _ => {
            let ids: Vec<String> = named.iter().map(|entry| format!("{} ({})", entry.id, entry.path.display())).collect();
            let said = format!("{} projects are called {text}: {}.", ids.len(), ids.join(", "));
            Err(Error::new(Kind::Conflict, "project_ambiguous", said).remedy("Name the one you mean by its id."))
        }
    }
}

/// The id of the project `named`, and the folder it's open in, which has the store its files are sent to. An encrypted project's uploads
/// stay inside its mounted storage, never the shared plaintext CAS.
pub(crate) fn private_upload_root(api: &Arc<Api>, named: &str) -> Result<(String, PathBuf), Error> {
    let project = api.projects.get(api, named).map_err(|e| e.0)?;
    project.require_view()?;
    Ok((project.id.clone(), project.folder.dir.clone()))
}

/// A message set inside another sentence: without its closing period.
pub(crate) fn inner(said: &str) -> &str {
    said.trim_end_matches('.')
}

/// The files a run is `given`, each `(path, sha256)`, kept in its project unless they're there. What Calcifer holds in `uploads` is
/// named by its content and linked; anything else is a person's file and is copied. Says what it couldn't keep.
pub(crate) fn keep_given(project: &FsPath, given: &[(PathBuf, String)], uploads: &FsPath) -> Result<Vec<String>, Error> {
    let physical = vault::resolve_path(project)?;
    let folder = Folder::at(&physical);
    // All stored first, then flushed: the first flush takes much of the others along.
    let stored: Vec<_> = given.iter().map(|(path, sha256)| (path, folder.keep_given(path, sha256, path.starts_with(uploads)))).collect();
    let unkept = stored.into_iter().filter_map(|(path, kept)| {
        let why = kept.and_then(|kept| folder.sure(&kept)).err()?;
        Some(format!("Cozy couldn't keep a copy of {} in the project ({}), so to run this again you'll need to give the file again.", path.display(), inner(&why.message)))
    });
    Ok(unkept.collect())
}

/// A run's project, whose files its request may name by hash.
#[derive(Clone)]
pub(crate) struct Holding {
    calcifer: Arc<crate::Calcifer>,
    dir: PathBuf,
    /// The request's words name none of its boxes.
    plain: bool,
}

impl std::fmt::Debug for Holding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Holding({})", self.dir.display())
    }
}

/// The hex of a hash as a request writes it: `sha256:<hex>`, or six or more hex digits.
fn written_hash(written: &str) -> Option<String> {
    let hex = written.strip_prefix("sha256:").unwrap_or(written);
    (hex.len() >= 6 && hex.bytes().all(|byte| byte.is_ascii_hexdigit())).then(|| hex.to_ascii_lowercase())
}

impl Holding {
    pub(crate) fn new(calcifer: Arc<crate::Calcifer>, dir: PathBuf) -> Self {
        Self { calcifer, dir: vault::logical(&dir), plain: false }
    }

    /// Whether the request's words are only words (`RunRequest::plain`).
    pub(crate) fn plain(self, plain: bool) -> Self {
        Self { plain, ..self }
    }

    /// The file of this project `written` names by its hash, what stays on a machine fetched now that it's named. None: it names
    /// none of them.
    pub(crate) async fn file(&self, written: &str) -> Result<Option<PathBuf>, Error> {
        let Some(hex) = written_hash(written) else { return Ok(None) };
        let physical = vault::resolve_path(&self.dir)?;
        let folder = Folder::at(&physical);
        let lock = folder.lock()?;
        match lock.matching(&hex).as_slice() {
            [] => Ok(None),
            [file] => {
                let mut path = file.path.clone();
                if file.stays() && !folder.file_exists(&path) {
                    let fetched = self.calcifer.bring(&file.sha256, &file.machine).await;
                    fetched.map_err(|why| Error::new(Kind::Unavailable, "file_on_a_machine", format!("{written} is on {}, and Cozy couldn't download it: {}.", file.machine, inner(&why.to_string()))))?;
                    // What its name ends in is known as it lands.
                    if let Some(landed) = folder.lock()?.files.get(&file.sha256) { path.clone_from(&landed.path); }
                }
                Ok(folder.path(&path))
            }
            several => Err(Error::new(Kind::Usage, "file_ambiguous", format!("{written} matches {} files in this project. Type more of its hash.", several.len()))),
        }
    }

    /// That file and its hash, remembered in `memo`, for `field` of a run: a damaged one isn't taken.
    pub(crate) async fn sound_file(&self, field: &str, written: &str, memo: Option<&FsPath>) -> Result<Option<(PathBuf, api::ids::Digest)>, Error> {
        let Some(path) = self.file(written).await? else { return Ok(None) };
        let digest = api::digests::of(memo, &path)?;
        match api::digests::named_for(&path).filter(|saved| *saved != digest) {
            Some(saved) => Err(check_files::damaged(field, &path, &saved)),
            None => Ok(Some((path, digest))),
        }
    }

    /// The frame of one of this project's films that the director loop had cut out to look at, by its hash, for `field`.
    pub(crate) async fn watched_frame(&self, field: &str, written: &str, memo: Option<&FsPath>) -> Result<Option<(PathBuf, api::ids::Digest)>, Error> {
        let Ok(expected) = written.parse::<api::ids::Digest>() else { return Ok(None) };
        let _access = vault::admit_root(&self.dir).await?;
        let folder = Folder::at(&vault::resolve_path(&self.dir)?);
        let Some(path) = director_loop::watched_frame(&folder, &folder.lock()?, written) else { return Ok(None) };
        match api::digests::of(memo, &path)? {
            digest if digest == expected => Ok(Some((path, digest))),
            _ => Err(check_files::damaged(field, &path, &expected)),
        }
    }

    /// `cozy run`'s written fields bound as Render binds a box's: mentions read this project's boxes, then the run's own references
    /// (`inline`, each with its file here), ranges are cut here, and `pickup.` terms are the gesture. Answers the call, the files it
    /// names, each where the call reads it (a box's `video.file`, cl-1183): the run's own (`given`, as attached), the project's (fetched
    /// here if a machine keeps them); what was said, and what it left out.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn bound(&self, target: &str, package: &str, title: &str, callable: &api::interface::Callable, written: Map<String, Value>, clips: &crate::runs::clip::Clips, inline: &[(binder::Inline, PathBuf)], given: &[crate::runs::bind::InputFile]) -> Result<(Map<String, Value>, Vec<crate::runs::bind::InputFile>, Vec<String>, Vec<Unused>, Option<String>), Error> {
        let _access = vault::admit_root(&self.dir).await?;
        let physical = vault::resolve_path(&self.dir)?;
        let folder = Folder::at(&physical);
        let lock = folder.lock()?;
        // With no box to name, a `<title>` in its words stays as it is.
        let doc = if self.plain { Doc::of(&folder, &written::Written::default(), &lock)? } else { Doc::load(&folder)? };
        let stand = doc.stand(&lock);
        drop(_access);
        let mut fields = written;
        let mut reserved = callable
            .tool
            .as_ref()
            .map(|tool| tool.reserved.clone())
            .unwrap_or_default();
        if reserved.is_empty()
            && let Some(builtin) = api::builtins::find(package)
        {
            reserved = builtin
                .interface()
                .callables
                .into_iter()
                .find_map(|c| {
                    c.tool
                        .filter(|t| !t.reserved.is_empty())
                        .map(|t| t.reserved)
                })
                .unwrap_or_default();
        }
        doc.worded(&mut fields, &reserved);
        let own: Vec<binder::Inline> = inline.iter().map(|(named, _)| named.clone()).collect();
        // Its pickup is written (`pickup.take=…`), which the binder reads as a run's own gesture.
        let mut gone = BTreeSet::new();
        let (mut bound, semantic_prompt) = loop {
            let call = binder::Call { name: target, tool: target, package, title, callable, fields: &fields, reserved: &reserved, doc: &doc, own: None, lock: &lock, stand: &stand, gone: &gone, pickup: None, inline: &own, enhanced: None };
            let mut bound = binder::bind(&call)?;
            // What a machine kept of a take, and can't hand over any more: the run does without it, as Render does.
            let mut left = vec![];
            for (_, _, sha256) in tools::files_in(&Value::Object(bound.payload.clone()), &folder, &lock, &HashMap::new()) {
                let Some(file) = lock.files.get(&sha256).filter(|file| file.stays() && file.media().is_none() && !gone.contains(&sha256)) else { continue };
                if !folder.file_exists(&file.path) && self.calcifer.bring(&sha256, &file.machine).await.is_err() {
                    vault::require_path(&self.dir)?;
                    left.push((sha256, file.machine.clone()));
                }
            }
            if left.is_empty() {
                bound.warnings.extend(gone.iter().filter_map(|sha256| lock.files.get(sha256)).map(|file: &folder::File| {
                    format!("{target}: {} no longer has what this take left there, so it works from the video.", file.machine)
                }));
                let semantic_prompt = binder::semantic_human_prompt(&call);
                break (bound, semantic_prompt);
            }
            gone.extend(left.into_iter().map(|(sha256, _)| sha256));
        };
        // The run's own files go as a cut clip does: by their digest, from where they are here.
        let mut cut: HashMap<String, PathBuf> = inline.iter().map(|(named, path)| (named.file.clone(), path.clone())).collect();
        cut.extend(given.iter().map(|file| (file.digest.to_string(), file.path.clone())));
        let mut digests = vec![];
        for range in &bound.cuts {
            let Some(path) = self.file(&range.source).await? else { continue };
            let fps = lock.files.get(&range.source).map_or(0.0, |file| file.fps);
            if fps <= 0.0 {
                return Err(Error::new(Kind::Unavailable, "range_unmeasured", format!("Cozy can't cut a range of {} because its frame rate hasn't been measured yet.", folder::prefix_of(&range.source))).next("cozy status"));
            }
            let mut notes = vec![];
            let ffmpeg = clips.ffmpeg().await?;
            let access = vault::admit_root(&self.dir).await?;
            let made = clips.cut(&range.range.to_string(), &path, range.range, fps, &mut notes, ffmpeg, access).await?;
            bound.warnings.extend(notes.into_iter().filter(|note| note.level == api::calcifer::NoteLevel::Warning).map(|note| note.message));
            let clip = made.clip.clone();
            let access = vault::admit_root(&self.dir).await?;
            let sha256 = tokio::task::spawn_blocking(move || {
                // Held by this blocking task now: its own reads of the project (a tool it starts) are granted beside it.
                let _access = access.here();
                folder::hash(&clip)
            }).await.map_err(|e| unfinished(&e, "clip_hash"))??;
            cut.insert(sha256.clone(), made.clip);
            digests.push(sha256);
        }
        let mut payload = Value::Object(std::mem::take(&mut bound.payload));
        binder::cuts_filled(&mut payload, &bound.cut_slots, &digests);
        let mut files = vec![];
        for (field, _, sha256) in tools::files_in(&payload, &folder, &lock, &cut) {
            if let Some(file) = given.iter().find(|file| file.digest.to_string() == sha256) {
                files.push(crate::runs::bind::InputFile { order: order_of(&field), field, ..file.clone() });
                continue;
            }
            let path = match cut.get(&sha256) {
                Some(clip) => clip.clone(),
                None => match self.file(&sha256).await? {
                    Some(path) => path,
                    None => folder.path(&lock.files[&sha256].path).ok_or_else(|| Error::new(Kind::Validation, "project_file_path", format!("invalid file path for {sha256}")))?,
                },
            };
            let sniffed = crate::runs::bind::sniff(&path)?;
            let digest = sha256.parse().map_err(|why: &str| Error::new(Kind::Internal, "digest", why))?;
            files.push(crate::runs::bind::InputFile { order: order_of(&field), shown: sha256.clone(), field, path, digest, length: sniffed.length, media_type: sniffed.media_type, remote: None });
        }
        // The binder also applies field conditions and list limits. Check the files remaining
        // after those adjustments, before a direct run can send a partial request.
        for (named, _) in inline {
            if !files.iter().any(|file| file.digest.to_string() == named.file) {
                return Err(Error::new(Kind::Validation, "reference_unbound",
                    format!("{target}: supplied reference {} was excluded by this tool's input constraints.", named.name))
                    .remedy("Use a supported reference type and check the number of attachments."));
            }
        }
        files.sort_by(|a, b| a.field.cmp(&b.field));
        Ok((payload.as_object().cloned().unwrap_or_default(), files, bound.warnings, bound.unused, semantic_prompt))
    }
}

/// What a project's run landed: which run, of what, its bytes' digest, and what's measured of them.
pub(crate) struct Landed<'a> {
    pub run_id: &'a api::ids::RunId,
    pub run: u64,
    pub target: &'a str,
    pub output: &'a str,
    pub index: u32,
    pub digest: &'a str,
    pub measured: Option<&'a Facts>,
}

/// What's measured of a file: a picture's or video's size, a video's rate and frames, a picture's alpha, a sound's length.
pub(crate) use folder::{File as Facts, Folder, sent_here};
pub(crate) use tools::shape_of;

/// What's measured of the picture, video or sound at `path`, as a project measures its files, with ffprobe (and ffmpeg, for a picture's
/// alpha) from `tools`, else PATH's. None of anything else, or with no ffprobe here.
pub(crate) fn measured(tools: &FsPath, path: &FsPath, media_type: &str) -> Option<Facts> {
    let field = ["image", "video", "audio"].into_iter().find(|field| media_type.strip_prefix(field).is_some_and(|rest| rest.starts_with('/')))?;
    if field == "image" && let Some(facts) = tools::image_facts_fast(path) {
        return Some(facts);
    }
    let (found, ffprobe) = platform::tools::ffmpeg(tools, &crate::tools::path())?;
    tools::measured(&found.path, &ffprobe, path, field)
}

/// A run's output, landed at `dest`, kept in its project's `files/` and listed there. An operation's run takes its files off the
/// list when it lands them on its version. Answers the file's path, none if nobody claims it and it's gone, what it took the place of
/// (`drop_replaced`), and what to say if its project couldn't list it.
pub(crate) fn landed(project: &FsPath, made: &Landed, dest: &FsPath) -> Result<(Option<PathBuf>, Vec<String>, Option<String>), String> {
    let physical = vault::resolve_path(project).map_err(|error| error.into_message())?;
    let project = physical.as_path();
    let output = match made.index {
        0 => made.output.to_owned(),
        n => format!("{}-{n}", made.output),
    };
    let row = folder::RunFile { run: made.run, run_id: Some(made.run_id.clone()), function: made.target.to_owned(), output, sha256: made.digest.to_owned(), ..Default::default() };
    let folder = Folder::at(project);
    let take = folder.take_run(made.run_id);
    let (kept, replaced, unlisted) = folder.adopt(dest, made.digest, row, made.measured, take).map_err(|e| e.into_message())?;
    // The file is in `files/` now, or nobody claims it. An output that grows reads its next revision whole, with nothing here to extend.
    let _ = std::fs::remove_file(dest);
    let said = unlisted.map(|why| format!("{} is saved in files/, but Cozy couldn't add it to the project: {}.", made.output, inner(&why.message)));
    Ok((kept, replaced, said))
}

/// Run `run`'s video in the project is `film`, or it has none. Any other listed as that goes, and so do `earlier`, if nothing else names them.
pub(crate) fn only_film(project: &FsPath, run: &RunId, film: Option<&str>, earlier: Vec<String>) -> Result<(), Error> {
    Folder::at(&vault::resolve_path(project)?).only_film(run, film, earlier)
}

/// All that run `run` made in `project` goes, but what something else names, and what was drawn of it.
pub(crate) fn drop_run(project: &FsPath, run: &RunId) -> Result<(), Error> {
    Folder::at(&vault::resolve_path(project)?).drop_run(run)
}

/// The files a landed one took the place of go, if nothing else names them, once their run's record names the new one.
pub(crate) fn drop_replaced(project: &FsPath, replaced: &[String]) -> Result<(), Error> {
    if replaced.is_empty() { return Ok(()) }
    Folder::at(&vault::resolve_path(project)?).drop_unused(replaced)
}

/// The file that landed at `at` in `project` is on the disk for good.
pub(crate) fn flushed(project: &FsPath, at: &FsPath) {
    if let Ok(physical) = vault::resolve_path(project) { Folder::at(&physical).flushed(at); }
}

/// An output its machine keeps, in its project's lock.
pub(crate) fn stays(project: &FsPath, sha256: &str, machine: &str, length: u64, name: &str) -> Result<(), String> {
    let physical = vault::resolve_path(project).map_err(|error| error.into_message())?;
    Folder::at(&physical).stays(sha256, machine, length, name).map_err(|e| e.into_message())
}

/// Whether the file `sha256` is here in `project`.
pub(crate) fn has_file(project: &FsPath, sha256: &str) -> bool {
    let Ok(physical) = vault::resolve_path(project) else { return false };
    let folder = Folder::at(&physical);
    folder.lock().is_ok_and(|lock| lock.files.get(sha256).is_some_and(|file| folder.file_exists(&file.path)))
}

/// Each open project's id and name by its folder, as its `project.db` keeps them, read as it opens.
static IDENTITIES: std::sync::LazyLock<Mutex<HashMap<PathBuf, (String, String)>>> = std::sync::LazyLock::new(Mutex::default);

/// The id of the project in `dir`, which its `project.db` keeps (cl-819).
pub(crate) fn project_id(dir: &FsPath) -> String {
    identity(dir).0
}

/// Best-effort identity for event correlation. Opening a native project separately requires
/// its persisted canonical identity; this fallback never repairs or initializes a project.
pub(crate) fn identity(dir: &FsPath) -> (String, String) {
    if let Some(known) = IDENTITIES.lock().expect("identities lock").get(dir) {
        return known.clone();
    }
    let root = vault::logical(dir);
    if vault::encrypted(&root) && let Some(id) = vault::project_id(&root) {
        let name = vault::resolve_path(&root).ok().and_then(|view| {
            IDENTITIES.lock().expect("identities lock").get(&view)
                .filter(|(held, _)| held == &id).map(|(_, name)| name.clone())
        }).unwrap_or_else(|| folder_name(&root));
        return (id, name);
    }
    kept_identity(dir).unwrap_or_else(|| (folder_id(dir), folder_name(dir)))
}

fn kept_identity(dir: &FsPath) -> Option<(String, String)> {
    db::identity(&db::connect(&dir.join(db::DB), true).ok()?)
}

/// Best-effort event correlation for a path without a loaded identity. This is never persisted
/// as the identity of a native project.
fn folder_id(dir: &FsPath) -> String {
    let dir = vault::logical(dir);
    format!("project-{}", &hex::encode(Sha256::digest(dir.to_string_lossy().as_bytes()))[..16])
}

/// A new project's id: 128 random bits.
fn fresh_id() -> String {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).expect("the OS gives random bytes");
    format!("project-{}", hex::encode(bytes))
}

fn folder_name(dir: &FsPath) -> String {
    dir.file_name().map(|name| name.to_string_lossy().into_owned()).unwrap_or_else(|| "untitled".into())
}

/// The current native project in `dir`, its canonical identity recorded in the index. A copy
/// another folder still holds takes a new id; a name another project has takes `_2`.
/// A project's folder identified: its id, name, public code and key.
struct Identified {
    id: String,
    name: String,
    code: String,
    key: String,
}

/// What identifying a folder keeps in its project.db: its identity, or its key (`fresh`: the keys it held go, a copy's original's).
enum Keep<'a> {
    Identity { id: &'a str, name: &'a str, code: &'a str },
    Key { key: &'a str, fresh: bool },
}

/// The project another folder in the index still holds by `id`: the one in `dir` is a copy of it.
fn original(store: &crate::store::Store, id: &str, dir: &FsPath) -> Option<crate::state::KnownProject> {
    match store.known_project(id).ok().flatten() {
        Some(known) if same_folder(&known.path, dir) => return None,
        Some(known) if holds(&known.path, id) => return Some(known),
        _ => {}
    }
    // A locked project is in the index by its folder alone (cl-1598): the keybag there says its id. Of two encrypted folders with one id,
    // each opens while the other is locked, and one that's decrypted keeps it, there (`plain_again`) and wherever it's moved.
    if vault::encrypted(dir) { return None; }
    let mut locked = store.project_roots().ok()?;
    locked.retain(|(row, _)| row.starts_with(LOCKED));
    if locked.iter().any(|(_, path)| same_folder(path, dir)) { return None; }
    let (row, _) = locked.into_iter().find(|(_, path)| holds(path, id) && !vault::decrypted_since(dir, id, path))?;
    store.known_project(&row).ok().flatten()
}

/// `original`, or the project open or let go here by `id` where it is now, which the index may have let go or not have followed: its name and folder.
/// None for that project itself, moved to `dir`: what lies where it was is the copy.
fn copied_from(api: &Api, id: &str, dir: &FsPath) -> Option<(String, PathBuf)> {
    let (open, now) = followed_to(api, id);
    if now.as_ref().is_some_and(|at| same_folder(at, dir)) { return None; }
    if let Some(known) = original(api.calcifer.store(), id, dir) { return Some((known.name, known.path)); }
    let at = now.or_else(|| open.map(|open| open.root.clone()))?;
    (!same_folder(&at, dir) && holds(&at, id)).then(|| (folder_name(&at), at))
}

/// Refused: plain project `id`, in `dir`, which the index has in another folder that can't be read now. Opened as that one it would take its
/// place, though it may be a copy; as a copy it would lose its id, though it may be that one. Asked once `copied_from` found no original: one
/// that's there by now couldn't be read then.
fn sure_of_original(api: &Api, id: &str, dir: &FsPath) -> Result<(), Error> {
    let Some(known) = api.calcifer.store().known_project(id).map_err(|e| Error::internal("calcifer_store", e.to_string()))? else { return Ok(()) };
    let at = &known.path;
    // The project itself, moved: what lies where it was isn't touched.
    if same_folder(at, dir) || known.seen.is_at(dir) || followed_to(api, id).1.is_some_and(|now| same_folder(&now, dir)) { return Ok(()); }
    let ways = match known.seen.look(at) {
        Look::Away => "Connect its drive. If it's gone for good, remove it from the list under Projects, then open this one.",
        Look::There if (if vault::encrypted(at) { vault::kept_in_keybag(at) } else { kept_identity(at) }).is_none_or(|(held, _)| held == id) =>
            "Open that one first, then this one again. Only if it can't be opened any more, move its folder away to go on with this one in its place.",
        _ => return Ok(()),
    };
    let said = format!("This is a copy of the project in {}, which can't be read now.", at.display());
    Err(Error::new(Kind::Conflict, "project_copy", said).remedy(ways))
}

/// Project `id` as it's open, if it is, and where it is now if it was moved while it was at work.
fn followed_to(api: &Api, id: &str) -> (Option<Arc<Project>>, Option<PathBuf>) {
    let open = api.projects.open.lock().expect("projects lock").get(id).and_then(Weak::upgrade);
    let let_go = || api.projects.left.lock().expect("left lock").get(id).cloned().flatten().map(|(_, to)| to);
    let now = open.as_ref().and_then(|open| moved_to(api, open)).or_else(|| let_go().filter(|at| holds(at, id)));
    (open, now)
}

/// Whether `at` leads to `dir` itself: a symlink, a second mount, its name in another case.
fn same_folder(at: &FsPath, dir: &FsPath) -> bool {
    use platform::durable::FileId;
    at == dir || FileId::at(at).is_ok_and(|other| FileId::at(dir).is_ok_and(|here| here == other))
}

/// Whether project `id` is in `at`.
fn holds(at: &FsPath, id: &str) -> bool {
    if vault::encrypted(at) { vault::kept_in_keybag(at) } else { kept_identity(at) }.is_some_and(|(held, _)| held == id)
}

/// The turn to give a new copy in `dir` its own id, from before its identity is read until it's written: opened twice at once, it gets
/// one. None for a folder that has its own.
struct CopyTurn { original: String, _gate: Option<vault::Read> }

static COPYING: std::sync::LazyLock<(Mutex<HashSet<String>>, std::sync::Condvar)> = std::sync::LazyLock::new(Default::default);

fn copy_turn(api: &Api, dir: &FsPath, kept: Option<(String, String)>) -> Result<Option<CopyTurn>, Error> {
    let logical = vault::logical(dir);
    let Some((id, _)) = kept.filter(|(id, _)| copied_from(api, id, &logical).is_some()) else { return Ok(None) };
    // Its gate first, which writing the id waits for: what holds the project alone may open it, and would wait for this turn.
    let gate = vault::read_for_writer(&logical)?;
    let (taken, freed) = &*COPYING;
    freed.wait_while(taken.lock().expect("copying lock"), |taken| taken.contains(&id)).expect("copying lock").insert(id.clone());
    Ok(Some(CopyTurn { original: id, _gate: gate }))
}

impl Drop for CopyTurn {
    fn drop(&mut self) {
        COPYING.0.lock().expect("copying lock").remove(&self.original);
        COPYING.1.notify_all();
    }
}

fn identify(api: &Api, dir: &FsPath) -> Result<Identified, Error> {
    let path = dir.join(db::DB);
    if !path.is_file() {
        return Err(Folder::not_a_project(dir));
    }
    let place = Place::of(dir);
    let mut conn = db::open(&path)?;
    let _turn = copy_turn(api, dir, db::identity(&conn))?;
    let kept = db::identity(&conn);
    let code = db::meta(&conn, "code");
    let keys = db::keys(&conn);
    let review = db::key_review(&conn);
    identify_with(api, dir, kept, code, keys, review, &|| place.still(), |keep| match keep {
        Keep::Identity { id, name, code } => db::set_identity(&mut conn, &path, id, name, Some(code)),
        Keep::Key { key, fresh } => db::set_key_now(&conn, &path, key, fresh).map(drop),
    })
}

fn identify_loaded(api: &Api, folder: &Folder, place: &Place) -> Result<Identified, Error> {
    let dir = place.dir.as_path();
    let _turn = copy_turn(api, dir, folder.canonical_identity()?)?;
    identify_with(api, dir, folder.canonical_identity()?, folder.public_code()?, folder.keys()?, folder.key_review()?, &|| place.still(), |keep| match keep {
        Keep::Identity { id, name, code } => folder.set_identity(id, name, code),
        Keep::Key { key, fresh } => folder.set_key_now(key, fresh).map(drop),
    })
}

fn identify_with(api: &Api, dir: &FsPath, kept: Option<(String, String)>, kept_code: Option<String>, kept_keys: Vec<String>, review: bool, still: &dyn Fn() -> bool, mut keep: impl FnMut(Keep<'_>) -> Result<(), Error>) -> Result<Identified, Error> {
    let store = api.calcifer.store();
    // Not a view whose project is locked: it would pass for a copy of it, and be given another id.
    let logical = vault::of_a_project(dir)?;
    refuse_own_folder(&logical)?;
    let encrypted = vault::encrypted(&logical);
    // An encrypted project's keybag's code: empty for one kept before codes were.
    let mut sealed = None;
    if encrypted {
        let keybag = project_vault::Keybag::load(&logical.join(project_vault::KEYBAG_FILE))
            .map_err(|_| Error::new(Kind::Conflict, "vault_identity", "Cozy can't read this locked project's key file."))?;
        sealed = Some(keybag.info().code);
        if kept.as_ref().is_none_or(|(id, _)| id != &keybag.info().project_id) {
            return Err(Error::new(Kind::Conflict, "vault_identity", "This locked project's id doesn't match its key file."));
        }
        if copied_from(api, &keybag.info().project_id, &logical).is_some() {
            return Err(Error::new(Kind::Conflict, "vault_copy", "Another folder already holds this locked project. Open that one, or move its folder here instead."));
        }
    }
    let (id, copy_of) = match &kept {
        Some((id, _)) => match copied_from(api, id, &logical) {
            None => {
                if !encrypted { sure_of_original(api, id, &logical)?; }
                (id.clone(), None)
            }
            Some(original) => (fresh_id(), Some(original)),
        },
        None => return Err(Error::new(Kind::Validation, "project_identity", format!("{} has no project id, so Cozy can't open it as a project.", dir.join(db::DB).display()))),
    };
    // Moved here by hand: its row says so in one write, before what's on its way to it hears that it left, and asks where it is.
    let known = store.known_project(&id).map_err(|e| Error::internal("calcifer_store", e.to_string()))?;
    if !encrypted && still() && let Some(was) = known.filter(|was| was.path != logical && !vault::keeps_index(&was.path)) && store.project_moved(&was.path, &logical).is_ok() {
        went(api, std::slice::from_ref(&id));
    }
    // Its name is its folder's (cl-1097): the index lists it so, and a folder renamed, here or by hand, renames it.
    let name = unique_name(api, &id, dir, folder_name(&logical))?;
    // Or it would take itself, where it is now, for its original, and be given another id there.
    if !still() { return Err(not_opened(crate::store::StoreError::ProjectMoved)); }
    if let Some((original, at)) = copy_of {
        let said = format!("{} is a copy of {original} ({}), so Cozy opened it as a separate project called {name}.", logical.display(), at.display());
        crate::private_io::diagnose(dir, || said.clone());
        COPIES.lock().expect("copies lock").insert(logical.clone(), said);
    }
    let kept_code = kept.as_ref().filter(|(held, _)| held == &id).and(kept_code);
    // An encrypted project's code is the one its links say (`as_named`, cl-1171): the index's while it has one, else its keybag's, which
    // it was listed by locked, or for a keybag that holds none, the one derived from its id.
    let wanted = match sealed {
        Some(sealed) => Some(match store.known_project(&id).map_err(|e| Error::internal("calcifer_store", e.to_string()))? {
            Some(known) if !known.code.is_empty() => known.code,
            _ if !sealed.is_empty() => sealed,
            _ => code::derived(&id),
        }),
        None => kept_code.clone(),
    };
    let code = store.project_opened_while(&id, &logical, None, wanted.as_deref(), still).map_err(not_opened)?;
    if encrypted { vault::keep_code(&logical, &code)?; }
    if kept.as_ref() != Some(&(id.clone(), name.clone())) || kept_code.as_deref() != Some(&code) {
        keep(Keep::Identity { id: &id, name: &name, code: &code })?;
    }
    // A copy's keys are its original's.
    let kept_keys = if kept.as_ref().is_some_and(|(held, _)| held == &id) { kept_keys } else { vec![] };
    let (key, rekeyed) = key::keyed(api, &id, &name, &logical, &kept_keys, review)?;
    if kept_keys.last() != Some(&key) || review {
        keep(Keep::Key { key: &key, fresh: kept_keys.is_empty() || rekeyed })?;
    }
    // A copy came with its original's marker, by which this computer's machine would take the original to be here still.
    if kept.as_ref().is_some_and(|(held, _)| held != &id) && logical.join(::api::machine::LOCAL_PRIVATE_MARKER).exists() {
        crate::private_io::descriptor_for_mounted(&logical, &id, 1)?;
    }
    vault::register_plain_root(&logical, &id)?;
    Ok(Identified { id, name, code, key })
}

/// Whether anything of it goes on where it was opened, or did as it was let go (`left`): a render, a run, or a chat's calls between two
/// answers. Never waits: what holds one of the locks is work too, and may be who asks.
fn at_work(api: &Api, open: &Project) -> bool {
    api.projects.left.lock().expect("left lock").contains_key(&open.id) || open.walking.try_lock().map_or(true, |walking| *walking) || api.calcifer.has_runs(&open.id) || open.working.try_lock().map_or(true, |working| !working.is_empty())
}

/// Whether an open project is `at_work`, moves or cuts files, or still owes something, as a long shot does between two of its parts.
pub(crate) fn any_at_work(api: &Api) -> bool {
    let busy = |open: &Arc<Project>| at_work(api, open) || open.moving.try_lock().is_err() || open.cutting.try_lock().is_err() || open.folder.lock().is_ok_and(|lock| lock.owes());
    api.projects.now_open().iter().any(busy)
}

/// Whether an open project, or `project`, has begun a timeline's film and not finished it (`Lock::has_a_film_begun`).
pub(crate) fn any_film_begun(api: &Api, project: Option<&str>, unbegun: &HashSet<String>, there: &dyn Fn(&str) -> bool) -> bool {
    let begun = |open: &Arc<Project>| open.folder.lock().is_ok_and(|lock| lock.has_a_film_begun(unbegun, there));
    api.projects.now_open().iter().filter(|open| project.is_none_or(|id| id == open.id)).any(begun)
}

/// Where the folder of a project at work is now, wherever it was moved: None if that can't be told.
fn moved_to(api: &Api, open: &Project) -> Option<PathBuf> {
    let at = open.place.as_ref().filter(|_| at_work(api, open)).and_then(platform::durable::path_now)?;
    kept_identity(&at).is_some_and(|(id, _)| id == open.id).then_some(at)
}

/// Project `id` isn't where it was open any more: Calcifer stops following its runs (`retire_project`), and what opens it where it is now
/// takes up what went on (`Projects::open`). `from`: only if it wasn't opened anew since that opening of it.
pub(crate) fn left(api: &Api, id: &str, from: Option<&RunOwner>) {
    if from.is_some_and(|from| api.calcifer.open_elsewhere(from)) { return; }
    let open = api.projects.open.lock().expect("projects lock").get(id).and_then(Weak::upgrade);
    if api.calcifer.has_runs(id) || open.as_ref().is_some_and(|open| at_work(api, open)) {
        let moved = open.and_then(|open| Some((open.root.clone(), moved_to(api, &open)?)));
        let mut left = api.projects.left.lock().expect("left lock");
        let known = left.entry(id.to_owned()).or_default();
        if moved.is_some() { *known = moved; }
    }
    crate::runs::files::leave(id, None);
    api.calcifer.folder_moved(id, from);
}

/// `open` is somewhere else now. What goes on for it here stops where it stands, as when Calcifer stops: what drives and exports its runs,
/// its walk and its chats' calls. Its machines go on with its runs. `project_busy`: its database is still in use where it was.
/// Several may find it there at once: one stops it, the others wait for that, and none takes anything from what has opened since.
fn stop(api: &Api, open: &Arc<Project>) -> Result<(), Error> {
    let _one = open.stopping.lock().expect("stopping lock");
    let still = api.projects.open.lock().expect("projects lock").get(&open.id).is_some_and(|now| now.as_ptr() == Arc::as_ptr(open));
    if !still { return Ok(()); }
    left(api, &open.id, None);
    open.stops();
    api.projects.lingering.lock().expect("lingering lock").retain(|_, held| !Arc::ptr_eq(&held.project, open));
    crate::events::release_project_readers(&open.id);
    crate::events::project_closed(&open.id);
    open.folder.close_connections(false, Instant::now() + vault::LOCK_DRAIN)?;
    api.projects.open.lock().expect("projects lock").retain(|_, now| now.as_ptr() != Arc::as_ptr(open));
    Ok(())
}

/// What the first open of a folder found to be a copy tells, once: its new identity, and the project it was a copy of.
static COPIES: std::sync::LazyLock<Mutex<HashMap<PathBuf, String>>> = std::sync::LazyLock::new(Mutex::default);

fn copy_told(dir: &FsPath) -> Option<String> {
    COPIES.lock().expect("copies lock").remove(&vault::logical(dir))
}

/// What a copy has to tell, still untold.
fn copy_note(dir: &FsPath) -> Option<String> {
    COPIES.lock().expect("copies lock").get(&vault::logical(dir)).cloned()
}

/// Calcifer's own folders beside a project, a conversion's stage and the original it moves aside, are never projects.
pub(crate) fn own_folder(dir: &FsPath) -> bool {
    dir.file_name().is_some_and(|name| name.to_string_lossy().starts_with(".cozy-"))
}

fn refuse_own_folder(dir: &FsPath) -> Result<(), Error> {
    if !own_folder(dir) { return Ok(()); }
    Err(Error::new(Kind::Conflict, "project_own_folder", format!("{} isn't a project. It's a folder Cozy uses while it converts a project's storage.", dir.display()))
        .remedy("Open the project next to it."))
}

/// The index reserves the code atomically. If recording it in project.db fails, the next open
/// recovers the index's assignment before answering with a public URL.
fn reserve_code(store: &crate::store::Store, id: &str, name: &str, dir: &FsPath, preferred: Option<&str>) -> Result<String, Error> {
    store.project_opened(id, name, dir, None, preferred).map_err(not_opened)
}

/// Why the index doesn't have a project as it was opened.
fn not_opened(error: crate::store::StoreError) -> Error {
    match error {
        crate::store::StoreError::ProjectCode(message) => Error::new(Kind::Conflict, "project_code_conflict", message),
        crate::store::StoreError::ProjectMoved => crate::private_io::moved_away("This project's folder was moved as Cozy opened it there. Open it where it is now."),
        other => Error::internal("calcifer_store", other.to_string()),
    }
}

/// `wanted`, or the first of `wanted_2`, `wanted_3`, … no other project in the index has, in any case: what `-p` names it by. The
/// project is `id`, in `dir`: one the index still has there was deleted and this made in its place, and holds no name.
fn unique_name(api: &Api, id: &str, dir: &FsPath, wanted: String) -> Result<String, Error> {
    let known = indexed(api)?;
    // An encrypted project is opened in its view and listed by its folder, locked under a stand-in id (`Store::project_locked`): that row
    // is its own too.
    let dir = vault::logical(dir);
    let taken = |name: &str| known.iter().any(|entry| entry.id != id && entry.path != dir && entry.name.eq_ignore_ascii_case(name));
    let names = std::iter::once(wanted.clone()).chain((2..).map(|n| format!("{wanted}_{n}")));
    Ok(names.into_iter().find(|name| !taken(name)).expect("names go on"))
}

/// What `project.changed` says of the project in `dir`: its revision in `project.db`, which moves with each commit, and how `files/` stands,
/// as a pull's files come with no commit of their own.
pub(crate) fn revision(dir: &FsPath) -> String {
    format!("{}.{}", Folder::stamp_at(dir), stamp(&dir.join(folder::FILES)))
}

/// What a file's stats say of it: another text whenever it's another file than it was.
fn stamp(path: &FsPath) -> String {
    let Ok(meta) = std::fs::metadata(path) else { return "none".to_owned() };
    let modified = meta.modified().ok().and_then(|at| at.duration_since(std::time::UNIX_EPOCH).ok());
    #[cfg(unix)]
    let file = std::os::unix::fs::MetadataExt::ino(&meta);
    #[cfg(not(unix))]
    let file = 0;
    format!("{file}-{}-{}", modified.map_or(0, |since| since.as_nanos()), meta.len())
}

/// Takes up what an earlier Calcifer left in each accessible project (plaintext projects and
/// re-adopted unlocked encrypted projects): runs not settled, outputs not exported, a walk that
/// owes. Locked encrypted projects stay closed until unlocked, and only their folders stay in the index.
pub(crate) fn resume(api: &Arc<Api>) {
    let api = api.clone();
    tokio::spawn(async move {
        let (known, busy): (Vec<_>, Vec<_>) = tokio::task::block_in_place(|| {
            let known = api.calcifer.store().known_projects().unwrap_or_else(|e| {
                warn!("the projects to resume: {e}");
                vec![]
            });
            known.into_iter().partition(|entry| vault::scrub_index(&api, entry, false))
        });
        // Each once what has it now is done, on a task of its own: neither the others nor a stop waits for that.
        for entry in busy {
            let api = api.clone();
            tokio::spawn(async move {
                tokio::task::block_in_place(|| while !vault::scrub_index(&api, &entry, true) {});
                resume_one(&api, &entry).await;
            });
        }
        for entry in known { resume_one(&api, &entry).await; }
    });
}

/// The same for the project just unlocked at `root`: it was locked as this Calcifer started, and nobody need ask for it first.
pub(super) async fn resume_unlocked(api: &Arc<Api>, root: &FsPath) {
    let known = tokio::task::block_in_place(|| api.calcifer.store().known_projects()).unwrap_or_default();
    if let Some(entry) = known.into_iter().find(|entry| entry.path == root) { resume_one(api, &entry).await; }
}

async fn resume_one(api: &Arc<Api>, entry: &crate::state::KnownProject) {
    let Some(entry) = tokio::task::block_in_place(|| owing(api, entry)) else { return };
    if let Err(error) = api.projects.store(api, &entry.id).await {
        crate::private_io::warn_of(&entry.path, &format!("its renders don't go on yet ({})", error.code), || error.message.clone());
    } else if vault::encrypted(&entry.path) {
        vault::stir();
    }
}

/// `entry` if its project holds work an earlier Calcifer left (`owes_work`), as it's known now that its storage change is finished.
fn owing(api: &Api, entry: &crate::state::KnownProject) -> Option<crate::state::KnownProject> {
    owes_work(&entry.path).then(|| api.calcifer.store().settled(entry.clone()))
}

/// Whether the project at `root` holds work an earlier Calcifer left: a run not settled, an output not exported, or a walk. A storage
/// change left unfinished is finished first; none of a locked project can be read. One whose `project.db` can't be read as it is may: its
/// open recovers it, or says why not.
fn owes_work(root: &FsPath) -> bool {
    let Ok(view) = vault::view(root) else { return false };
    let asked = format!("SELECT EXISTS (SELECT 1 FROM runs WHERE state <> 'settled') OR EXISTS (SELECT 1 FROM outputs WHERE {}) OR EXISTS (SELECT 1 FROM walk)", crate::store::OWED);
    let at = view.join(db::DB);
    // A stop in the middle of a write left that: `connect` would take the write back, and this only looks.
    if at.with_extension("db-journal").exists() {
        return true;
    }
    let read = db::connect(&at, true).ok().and_then(|conn| conn.query_row(&asked, [], |row| row.get(0)).ok());
    read.unwrap_or_else(|| at.exists())
}

/// Takes up what `store`'s project owed when the Calcifer before this one stopped.
pub(super) fn take_up(api: &Arc<Api>, store: &journal::ProjectStore) -> Result<(), Error> {
    let project = store.project();
    carry_on(api, store, &mut project.walking.lock().expect("walking lock"))?;
    chat_work::go_on(api, project);
    chat_fit::go_on(api, project);
    chat_line::go_on(api, project);
    // What a search found that nobody had yet as Cozy stopped. The film it's from may be gone by now.
    for search in project.folder.reading_lock(|lock| lock.searches())? {
        if let Some(run) = store.run(search.as_str()).map_err(|error| project.folder.said_of_journal(error.into()))? { api.calcifer.found_late(&run) }
    }
    Ok(())
}

/// `project`'s last lock ended its work, which its database couldn't take (cl-1733): its runs are canceled and what waits goes now, as at any
/// lock, and the project keeps that it was for `lock`: once, though Calcifer can't cross off its own note. How each run ended is for its
/// machine to say: one that had finished keeps what it made.
pub(super) fn end_locked(api: &Arc<Api>, project: &Arc<Project>, lock: &str) -> Result<(), Error> {
    if project.folder.last_unsaved_lock()?.as_deref() == Some(lock) { return Ok(()); }
    api.calcifer.cancel_all(&project.id, true).map_err(|error| project.folder.said_of_journal(error))?;
    let all = [format::ALL.to_owned()];
    cancelled(api, project, &all, &[], &|name| format!("{name}: the project was locked")).map_err(|refused| refused.0)?;
    project.folder.keep_unsaved_lock(lock)
}

/// What `store`'s project owes goes on if no walk of it is going: its Calcifer was started since, or its last walk stopped with an error.
/// The new walk takes each job in afresh, as nothing follows what the last one had begun.
fn carry_on(api: &Arc<Api>, store: &journal::ProjectStore, walking: &mut bool) -> Result<(), Error> {
    if *walking {
        return Ok(());
    }
    let project = store.project();
    owe_unsent(store)?;
    *project.walker.lock().expect("walker lock") = Walker::default();
    if project.folder.lock()?.owes() {
        walk_under(api, project, walking);
        // What came back to the queue while no walk was going was left there, as nobody's.
        api.calcifer.noted();
    }
    Ok(())
}

/// A take is noted as sent just before its run is recorded, and the run's number is noted after. When no walk is going, one without a
/// number has it written if its run was recorded, so that a cancel finds the run; else it was never sent, and is owed again.
fn owe_unsent(store: &journal::ProjectStore) -> Result<(), Error> {
    let folder = &store.project().folder;
    let mut unnumbered = vec![];
    for (key, _) in folder.walk_now()?.pending.into_iter().filter(|(_, pending)| pending.run == 0) {
        let run = store.keyed(&key).map_err(|e| Error::new(Kind::Unavailable, "project_journal", e.to_string()))?;
        unnumbered.push((key, run.map(|run| run.number)));
    }
    match unnumbered.is_empty() {
        true => Ok(()),
        false => folder.act(|| {
            let boxes = folder.reading_boxes(written::Written::names)?;
            folder.update_lock(|lock| {
                let listed: HashSet<String> = unnumbered.iter().map(|(key, _)| key).filter(|key| lock.lists(key)).cloned().collect();
                let mut walk = folder::WalkFile { pending: std::mem::take(&mut lock.pending), walk: std::mem::take(&mut lock.walk), ..Default::default() };
                let mut lost = vec![];
                for (key, run) in &unnumbered {
                    match run {
                        Some(number) => walk.sent_as(key, *number),
                        None if listed.contains(key) => walk.over(key),
                        None if walk.owe_again(key) => {}
                        None => lost.extend(walk.pending.get(key).map(|sent| sent.job_of(key).to_owned())),
                    }
                }
                (lock.pending, lock.walk) = (walk.pending, walk.walk);
                for job in lost { lock.fails(&job, "", Failed::of(lost_sight()), |name| boxes.contains(&name_key(name))); }
            })
        }),
    }
}

/// A task was canceled as Cozy exits: nothing it was asked for has failed.
pub(crate) const STOPPING: &str = "cozy_stopping";

/// What `error`, of a task of Cozy's own, says of who waited for it: nothing, if it was canceled (`STOPPING`).
pub(crate) fn unfinished(error: &tokio::task::JoinError, code: &str) -> Error {
    match error.is_cancelled() {
        true => Error::internal(STOPPING, "Cozy is stopping. This goes on once it's started again."),
        false => Error::internal(code, error.to_string()),
    }
}

/// Why a render ends of which its walk no longer knows how it was asked (cl-1833).
fn lost_sight() -> Error {
    Error::new(Kind::Unavailable, "render_lost", "Cozy lost track of how this render was asked for, so it wasn't made.").remedy("Press Render again.")
}

/// What project `id` in `folder` opens its files on rentals with, its secret made if there's none: `now` or not at all, else once it can be.
fn store_root(folder: &Folder, id: &str, now: bool) -> crate::hosted::Store {
    let made = |tx: &rusqlite::Transaction<'_>| db::make_store_secret(tx, id);
    let secret = match folder.journal_read(|conn| db::store_secret(conn, id)) {
        Ok(Some(secret)) => Ok(secret),
        Ok(None) if now => folder.journal_write_now(made),
        Ok(None) => folder.journal_write(made),
        Err(error) => Err(error),
    };
    let secret = secret.map_err(|error| match error {
        crate::store::StoreError::ProjectKey(why) => why,
        error => format!("the secret that opens its files there can't be kept ({error})"),
    })?;
    crate::hosted::StoreRoot::of(&secret, id).ok_or_else(|| "the key to its files there can't be made".to_owned())
}

impl Project {
    /// Whether its folder is where it's open: not deleted, nor moved, with a copy of it on its way there or not.
    fn in_place(&self) -> bool { self.root.exists() && (self.place.is_none() || db_file(&self.folder.dir) == self.db_file) }

    fn located(&self) -> Located { Located { id: self.id.clone(), root: self.root.clone(), file: self.place.as_ref().and(self.db_file), store: self.store() } }

    /// What it opens its files on rentals with, or why it can't: then it's tried again, now or not at all.
    fn store(&self) -> Option<crate::hosted::Store> {
        let kept = self.store.as_ref()?;
        if let Some(root) = kept.get() { return Some(Ok(root.clone())); }
        Some(store_root(&self.folder, &self.id, true).inspect(|root| drop(kept.set(root.clone()))))
    }

    /// `task` goes on for the project until it ends or the project is stopped (`stop`).
    fn spawn(&self, task: impl Future<Output = ()> + Send + 'static) -> tokio::task::JoinHandle<()> {
        let mut tasks = self.tasks.lock().expect("tasks lock");
        if tasks.stopped {
            return tokio::spawn(async {});
        }
        tasks.left.fetch_add(1, Ordering::AcqRel);
        let unended = Unended(tasks.left.clone());
        let task = tokio::spawn(async move {
            let _unended = unended;
            task.await;
        });
        tasks.going.retain(|task| !task.is_finished());
        tasks.going.push(task.abort_handle());
        task
    }

    /// Stops what goes on for it, each task at its next wait, and all that would still begin.
    fn stops(&self) {
        let active: Vec<_> = self
            .director_active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .map(|a| a.cancel.clone())
            .collect();
        for cancel in active {
            let _ = cancel.send(true);
        }
        // A director loop isn't told: as stopped by its person it would cancel the shot that's being made, which goes on once Cozy is back.
        let mut tasks = self.tasks.lock().expect("tasks lock");
        tasks.stopped = true;
        std::mem::take(&mut tasks.going).iter().for_each(tokio::task::AbortHandle::abort);
    }

    /// What a blocking thread does for it, which no abort reaches: a stop waits for it as for a task (`has_stopped`). None: it's stopped.
    fn step(&self) -> Option<Unended> {
        let tasks = self.tasks.lock().expect("tasks lock");
        if tasks.stopped {
            return None;
        }
        tasks.left.fetch_add(1, Ordering::AcqRel);
        Some(Unended(tasks.left.clone()))
    }

    /// Whether it's stopped (`stops`): each of its tasks ends at its next wait.
    fn is_stopped(&self) -> bool { self.tasks.lock().expect("tasks lock").stopped }

    /// Whether nothing goes on for it any more, once it's stopped (`stops`): waited for until `until`.
    fn has_stopped(&self, until: Instant) -> bool {
        let left = self.tasks.lock().expect("tasks lock").left.clone();
        vault::stirred_until(until, || left.load(Ordering::Acquire) == 0)
    }
}

/// Starts the project's walker, or tells the one going that something was asked. Its board begins once the last walk's end is told.
fn walk_under(api: &Arc<Api>, project: &Arc<Project>, walking: &mut bool) {
    if std::mem::replace(walking, true) {
        return project.asked.notify_one();
    }
    let active = project.jobs.begin();
    let walk = Walk::new(api, project);
    let api = api.clone();
    project.spawn(async move {
        let access = match vault::admit_work(&walk.project).await {
            Ok(access) => access,
            Err(error) => {
                let mut walking = walk.project.walking.lock().expect("walking lock");
                walk.project.unsent.lock().expect("unsent lock").push(error.clone());
                let ended = api::calcifer::project::Ended { error: Some(error), rendered: None, asks: vec![] };
                walk.project.jobs.end(walk.began.elapsed().as_millis() as u64, ended);
                *walking = false;
                drop(walking);
                vault::stir();
                return;
            }
        };
        drop(access);
        let following = following(&api, &walk.project, active);
        // A panic of its own ends it as an error does (cl-1830): what it still owes stays for the next walk, and the project goes on.
        let went = std::panic::AssertUnwindSafe(walk.go(&following)).catch_unwind().await.unwrap_or_else(|_| {
            // Cleared while it's held: whoever comes next finds it sound.
            let mut walker = walk.project.walker.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            *walker = Walker::default();
            walk.project.walker.clear_poison();
            drop(walker);
            // Whoever waited there for the walker's, a Render or a rename, may have panicked as well, and held this one.
            let walking = walk.project.walking.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            walk.project.walking.clear_poison();
            drop(walking);
            Err(Error::internal("walk_panicked", "Cozy made a mistake of its own and stopped rendering this project.").remedy("Press Render to go on."))
        });
        if let Err(error) = went {
            walk.measure_at_end();
            // The gate, then `walking`, then the writer: its read first, so the board it writes under `walking` is granted beside it.
            // Refused (a lock closing the project), the end goes on, its writes refused at once.
            let _read = vault::read_gate(&walk.project.root).await.ok();
            let mut walking = walk.project.walking.lock().expect("walking lock");
            walk.project.unsent.lock().expect("unsent lock").push(error.clone());
            // The stopped walk reports every accepted ask it still owes. Their
            // durable rows remain for a later walk to resume.
            if let Ok(owed) = walk.folder().walk_now() {
                walk.ended.lock().expect("ended lock").extend(owed.walk.asks.into_iter().map(|ask| ask.id));
            }
            walk.end(&mut walking, Some(error), &following);
        }
        following.abort();
        let _ = following.await;
        crate::events::project_settled(&walk.project.folder.dir);
        // Its work ended: its vault's clocks go on.
        vault::stir();
    });
}

/// Keeps the board as the project's runs go, with the warnings their logs give, each once, as its asset's.
fn following(api: &Arc<Api>, project: &Arc<Project>, active: u64) -> tokio::task::JoinHandle<()> {
    let mut tail = api.calcifer.subscribe();
    let (of, project) = (project, project.clone());
    of.spawn(async move {
        loop {
            let (id, event) = match tail.recv().await {
                Ok(heard) => heard,
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(broadcast::error::RecvError::Closed) => return,
            };
            project.jobs.ran(active, &id, &event, &project.folder.dir);
        }
    })
}

/// The board as the graph and what is on its way stand now. `run` reads a run by its number.
fn sync_jobs(project: &Project, run: impl Fn(u64) -> Option<Run>) -> Result<(), Error> {
    let Some(active) = project.jobs.active() else { return Ok(()) };
    let walk = project.folder.walk_now()?;
    let walker = project.walker.lock().expect("walker lock");
    let graph = &walker.graph;
    let noun = |job: Option<&walker::Job>| if job.is_some_and(|job| job.video) { "take" } else { "version" };
    let going = (walk.pending.iter()).map(|(key, pending)| {
        let id = pending.job_of(key);
        let job = graph.job(id);
        Going {
            job: id.to_owned(),
            asset: pending.asset.clone(),
            noun: noun(job).into(),
            number: pending.version.number,
            run: pending.run,
            earlier_ms: pending.version.execution_ms,
            shot: job.is_some_and(|job| job.shot),
            ends_at_ms: walker.sent.get(id).and_then(|offer| offer.finish_at_ms),
            gpus: walker.sent.get(id).map(|offer| offer.width).filter(|width| *width > 0),
        }
    });
    let going = going.collect();
    let sent: HashSet<&str> = walk.pending.iter().map(|(key, pending)| pending.job_of(key)).collect();
    let now = now_ms();
    let coming = (graph.open_jobs().into_iter())
        .filter(|&id| !graph.jobs[id].canceled && !sent.contains(graph.jobs[id].key.as_str()))
        .map(|id| {
            let job = &graph.jobs[id];
            let waits = graph.waits_for(id);
            let fetching = project.fetching.lock().expect("fetching lock").get(&job.key).map(|what| format!("downloading {what}"));
            let why = match waits.as_slice() {
                [] if fetching.is_some() => fetching.unwrap_or_default(),
                [] if project.rewriting.lock().expect("rewriting lock").contains(&job.key) => "prompts are being rewritten".to_owned(),
                [] => "next".to_owned(),
                [a, b, c] => format!("after {a}, {b}, {c}"),
                [a, b, c, more @ ..] => format!("after {a}, {b}, {c} and {} more", more.len()),
                waits => format!("after {}", waits.join(", ")),
            };
            let placed = walker.placed.get(&job.key);
            // Its turn come, held for a machine on its way that finishes it sooner (cl-915): `waits for pluto, ready in about 2 min`.
            let held = placed.filter(|_| waits.is_empty()).and_then(|placed| Some((placed.soonest.waits_for(now)?, placed.soonest.machine.to_string())));
            // Held for a machine that can run it (cl-1175, cl-1279): what its machines lack, said as its box says it.
            let unable = walker.unable.get(&job.key).filter(|_| waits.is_empty());
            let held = held.or_else(|| unable.map(|held| (held.line(), held.offer.machine.to_string())));
            let row = Job {
                id: job.key.clone(),
                asset: job.asset.clone(),
                noun: noun(Some(job)).into(),
                needs: waits.iter().map(|name| (*name).to_owned()).collect(),
                why: Some(held.as_ref().map_or(why, |(said, _)| said.clone())),
                machine: held.map(|(_, machine)| machine),
                gpus: placed.map(|placed| placed.soonest.width).filter(|width| *width > 0),
                starts_at_ms: placed.and_then(|placed| placed.soonest.start_at_ms),
                ends_at_ms: placed.and_then(|placed| placed.soonest.finish_at_ms),
                ..Job::default()
            };
            (row, job.shot)
        })
        .collect();
    drop(walker);
    let on = walk.walk.asks.iter().map(|ask| &ask.target).chain(walk.pending.values().map(|pending| &pending.target));
    let on = on.flat_map(|target| target.on.iter().map(ToString::to_string)).collect();
    project.jobs.sync(active, on, going, coming, run);
    Ok(())
}

/// A job not sent yet, as a plan reads it: its id, key, render, target, function and choices, the jobs it reads, and whether it's ready.
struct Unsent {
    id: usize,
    key: String,
    /// Its box.
    asset: String,
    ask: String,
    target: Target,
    with: String,
    made: Map<String, Value>,
    needs: Vec<usize>,
    ready: bool,
    priority: v1::Priority,
    /// What rewrites its prompt.
    rewriter: EnhancerMode,
}

/// What a job waits for its person's word on.
struct Unagreed {
    asks: Asks,
    /// It's for what it asks for on its way (its prompt's rewrite, Auto's choice), which goes here wherever its own run goes.
    beside: bool,
}

/// Whether what a person `agreed` to lets `bytes` come: a hundredth more is what a machine read to say how much.
fn covers(agreed: Option<&v1::Allowed>, bytes: u64) -> bool {
    agreed.is_some_and(|agreed| bytes <= agreed.bytes.saturating_add(agreed.bytes / 100))
}

/// What a person let job `key` only ask for on its way (`Ask::agreed`): its prompt's rewrite, Auto's choice.
fn beside(key: &str) -> String {
    format!("{key} beside")
}

/// Where a job whose turn is next goes: what each of its machines would do with it, and where the plan placed it.
#[derive(Clone)]
struct Placed {
    offers: Vec<Offer>,
    soonest: Offer,
}

/// What a project's walker needn't read again.
#[derive(Default)]
struct Walker {
    graph: Graph,
    /// By text's digest: asks of one text read it once.
    readings: HashMap<String, AskedText>,
    /// The asks in the graph.
    joined: HashSet<String>,
    /// Asks joined that it hasn't said anything of yet.
    greet: Vec<String>,
    /// Asks whose text doesn't read, and why.
    unread: Vec<(String, Error)>,
    /// What a render taken in owes of a box that its words don't have: it can't be made, which is said (`no_place`).
    placeless: Vec<(String, String)>,
    /// Jobs whose sending found out what their package makes: they have their turn again, read knowing that.
    again: HashSet<String>,
    /// Those of them that had it for what their package declares: once each, as two releases of one package may each find the other's kept.
    declared: HashSet<String>,
    /// Jobs behind the nearest, which the last plan didn't look at, by id: they have no turn yet, and nothing is fetched ahead for them (cl-1791).
    past: HashSet<usize>,
    /// The assets the project names now, as of its stamp.
    names: Option<(String, Arc<HashSet<String>>)>,
    /// Where each job not ready yet will most likely go, by its key, as the last plan placed it (cl-967).
    foreseen: HashMap<String, Option<On>>,
    /// Where each job whose turn is next goes, by its key, as the last plan placed it (cl-967), with its other machines' offers.
    placed: HashMap<String, Placed>,
    /// Why the last plan placed no machine for each job whose turn is next, by its key, as its line said.
    unplanned: HashMap<String, String>,
    /// What each job not sent asks of a machine, by its key, once its package and its models' cards said.
    quotables: HashMap<String, placement::Job>,
    /// Ready jobs whose quote is being read off the walk's turn (`Done::Quoted`), by key: the walk never waits on one (xs-199).
    quoting: HashSet<String>,
    /// Jobs whose quote couldn't be had, by key: why, and whether its reads gave up (the job fails at its turn) or it goes unplanned
    /// to the first of its machines that takes it, as one its package can't say.
    unquoted: HashMap<String, Unquoted>,
    /// Ready jobs every machine of which doesn't answer its frame while each is asked again, by key: they wait for one to.
    waiting: HashSet<String>,
    /// Jobs none of whose machines can run them, by key, with the offer that says why (`placement::unable`): no room on its disk for
    /// their weights (cl-1175), or no GPU (cl-1279); or that wait for a person's word (`HeldBack::asks`). They wait for one that can, that
    /// word or a rental, nothing of them sent or downloaded.
    unable: HashMap<String, HeldBack>,
    /// Jobs that this computer's machine wouldn't download something for without their person's word (`Walk::waits_for_word`), by key: nothing
    /// is sent for them until that.
    asked: HashMap<String, Unagreed>,
    /// What Auto chose for each job, by key: asked again after a question, it might choose otherwise.
    routes: HashMap<String, crate::router::AutoRoutePlan>,
    /// What became of the rental that a job was to go to, if that never came up, by key: said on its box until it's sent (cl-1799).
    missed: HashMap<String, MissedRental>,
    /// What the walk log last said of each machine not answering, by name: said again only when it changes.
    silent: HashMap<String, String>,
    /// The runs whose version's files were on their way that have arrived, by number: each arrives once, by whichever looks first.
    arrived: HashSet<u64>,
    /// Jobs waiting for another's output whose quote reads their package statically, off the plan (`Done::Foreseen`), by key: asked
    /// once while they wait, however long that takes; one that failed is asked again at its turn.
    foreseeing: HashSet<String>,
    /// Each job's planned start (none: unknown) and the machines that can run it, by its key, as the last plan said.
    starts: HashMap<String, (Option<i64>, Vec<String>)>,
    /// The models that each planned job reads, its prompt's rewriter's too, by its key: until it's over none of them goes for another (cl-1762).
    reads: HashMap<String, Vec<String>>,
    /// What each machine is told to have ready for each job, by machine and job key: its Hub, item and function; none: nothing.
    items: HashMap<(String, String), Option<(String, v1::Predicted, String)>>,
    /// Items being made.
    making: HashSet<(String, String)>,
    /// The last turn held a job for a busy machine.
    held: bool,
    /// A run sent waits on its machine, which another may take sooner (`moves`).
    waits: bool,
    /// The machines each job's run moved away from, by its key: it never goes back to one (no flapping).
    left: HashMap<String, Vec<On>>,
    /// What `moves` last quoted its runs on (`moves_key`).
    moves_seen: u64,
    /// What the machine each job went to quoted, by its key.
    sent: HashMap<String, Offer>,
    /// What's on its way may still say an old name: what each is called now, by name key.
    renamed: HashMap<String, String>,
}

/// What sends a waiting take of `name` to other machines (cl-1676).
fn elsewhere(name: &str) -> String { format!("To send {name} elsewhere, render it again the same way with --on <machine>.") }

/// A job none of the machines it may go to can run, or that waits for a person's word.
struct HeldBack {
    offer: Offer,
    /// It could be made on this computer, but downloads something large first that the person hasn't been told of (cl-1762).
    asks: Option<Asks>,
    on: Vec<On>,
    /// Whether it was said. One that waits for what it reads has it on its box only, until its turn.
    said: bool,
}

impl HeldBack {
    fn line(&self) -> String {
        match &self.asks {
            Some(asks) => format!("{} {}", asks.line, asks.detail),
            None => placement::unable_line(&self.offer, "render"),
        }
    }

    /// What its box shows of it: its line, and what can be removed for it.
    fn shows(&self) -> (String, Option<&[api::calcifer::project::Removable]>) { (self.line(), self.offer.roomless.as_ref().map(|disk| &*disk.models)) }

    /// What a terminal can do about it.
    fn ways(&self) -> String {
        match &self.asks {
            Some(asks) => format!(" {}", ::api::room::ways(asks)),
            None if self.offer.short_bytes > 0 => placement::ways_out(&self.offer, now_ms()),
            None => String::new(),
        }
    }
}

impl Walker {
    /// The models that what isn't over yet reads (`reads`).
    fn waited_for(&self) -> Vec<String> {
        let open = |key: &String| self.graph.id(key).is_some_and(|id| !matches!(self.graph.jobs[id].state, walker::State::Ended(_)));
        self.reads.iter().filter(|(key, _)| open(key)).flat_map(|(_, reads)| reads.clone()).collect()
    }

    /// What holds back take `key`: it, or what it waits for, if none of its machines can run that, and why (cl-1676).
    fn held_back(&self, key: &str) -> Vec<(&walker::Job, String)> {
        let (jobs, open) = (&self.graph.jobs, |id: &usize| !matches!(self.graph.jobs[*id].state, walker::State::Ended(_)));
        let mut ids: Vec<usize> = self.graph.id(key).into_iter().filter(open).collect();
        let mut at = 0;
        while let Some(&id) = ids.get(at) {
            let more: Vec<usize> = jobs[id].needs.iter().copied().filter(|need| open(need) && !ids.contains(need)).collect();
            ids.extend(more);
            at += 1;
        }
        ids.into_iter().filter_map(|id| Some((&jobs[id], self.unable.get(&jobs[id].key)?.line()))).collect()
    }

    /// A new version of `name`: what stands by it is worked out again, under what it's called now too.
    fn moved(&mut self, name: &str) {
        for name in [Some(name), self.renamed.get(&name_key(name)).map(String::as_str)].into_iter().flatten() {
            self.readings.values_mut().for_each(|reading| reading.moved(name));
        }
    }
}

/// One text a render was asked with, read once, and what stands by it: each asset worked out when asked of, and again once what it reads moved.
struct AskedText {
    doc: Arc<Doc>,
    nodes: Vec<Node>,
    done: Vec<Standing>,
    known: Vec<bool>,
    /// What reads each.
    readers: Vec<Vec<usize>>,
}

impl AskedText {
    fn new(doc: impl Into<Arc<Doc>>) -> Self {
        let doc: Arc<Doc> = doc.into();
        let n = doc.assets.len();
        let mut readers = vec![vec![]; n];
        for (i, reads) in doc.upstream.iter().enumerate() {
            reads.iter().for_each(|&read| readers[read].push(i));
        }
        let nodes = (0..n).map(|i| node_of(&doc, i)).collect();
        Self { nodes, done: vec![Standing::default(); n], known: vec![false; n], readers, doc }
    }

    fn ensure(&mut self, i: usize, lock: &Lock) {
        if self.known[i] {
            return;
        }
        for read in self.doc.upstream[i].clone() {
            self.ensure(read, lock);
        }
        self.done[i] = self.doc.standing(i, lock, &self.done);
        self.known[i] = true;
    }

    /// A new version of `name`: what stands by it is worked out again when next asked of.
    fn moved(&mut self, name: &str) {
        let Some(i) = self.doc.find(name) else { return };
        let mut stack = vec![i];
        while let Some(i) = stack.pop() {
            if std::mem::replace(&mut self.known[i], false) {
                stack.extend(&self.readers[i]);
            }
        }
    }

    /// What stands of asset `i` and all it reads: what sending it looks at. The rest of the list holds nothing, so it costs nothing.
    fn cone(&mut self, i: usize, lock: &Lock) -> Vec<Standing> {
        self.ensure(i, lock);
        let mut out = vec![Standing::default(); self.done.len()];
        let (mut stack, mut seen) = (vec![i], HashSet::new());
        while let Some(i) = stack.pop() {
            if seen.insert(i) {
                out[i] = self.done[i].clone();
                stack.extend(&self.doc.upstream[i]);
            }
        }
        out
    }
}

fn node_of(doc: &Doc, i: usize) -> Node {
    let asset = &doc.assets[i];
    let said = serde_json::to_string(&(&asset.target, &asset.made, &asset.inputs)).unwrap_or_default();
    let video = asset.kind == "video";
    Node {
        name: asset.name.clone(),
        spec: hex::encode(Sha256::digest(said)),
        reads: doc.upstream[i].clone(),
        after: asset.reads.iter().filter(|read| read.only_after()).map(|read| read.asset).collect(),
        free: doc.tool(i).is_some(),
        shot: video && doc.tool(i).is_none(),
        video,
    }
}

/// A frozen render as the graph reads it, by what the lock holds now.
struct Now<'a> {
    reading: &'a mut AskedText,
    lock: &'a Lock,
}

impl Frozen for Now<'_> {
    fn nodes(&self) -> &[Node] {
        &self.reading.nodes
    }

    fn order(&self) -> &[usize] {
        &self.reading.doc.order
    }

    fn holds(&mut self, i: usize) -> bool {
        self.reading.ensure(i, self.lock);
        self.reading.done[i].files.is_some()
    }
}

fn current_view(root: &FsPath) -> Result<PathBuf, Error> {
    platform::durable::canonical(&vault::view(root)?)
        .map_err(|why| Error::new(Kind::Conflict, "project_view_unavailable", why.to_string()))
}

impl Project {
    /// Its id, as its views and runs name it.
    pub(crate) fn id(&self) -> &str {
        &self.id
    }
    /// Its folder, as the index and a lock's debts name it (cl-1064).
    pub(crate) fn folder_root(&self) -> &std::path::Path { &self.root }

    /// Old references are bound to their original physical view, never a recycled drive.
    fn require_view(&self) -> Result<(), Error> {
        if self.mount_id != vault::mount_identity(&self.root) || current_view(&self.root)? != self.folder.dir || db_file(&self.folder.dir) != self.db_file {
            return Err(Error::new(Kind::Conflict, "project_view_changed", "This project's folder changed while it was open. Open the project again."));
        }
        Ok(())
    }

    /// The renders that aren't over say `to` for `from` from now on, as the lock does: their snapshots, what they plan on those, and the board. What landed under `from` stands, what lands
    /// is `to`'s, and what reads it reads on. Each snapshot keeps its place in the walk, under its new digest. The old reading stays for this walk: a turn may be holding its digest.
    fn rename_walk(&self, from: &str, to: &str) -> Result<(), Error> {
        let mut asks = self.folder.walk_now()?.walk.asks;
        let (mut digests, mut read) = (HashMap::new(), vec![]);
        for ask in asks.iter().filter(|ask| !ask.digest.is_empty()) {
            if digests.contains_key(&ask.digest) {
                continue;
            }
            // Asked before the project named it: what it plans on goes on finding the row under its old name.
            let moved = self.folder.asked(ask).and_then(|mut written| {
                written.renamed_over(from, to)?;
                let doc = Doc::asked(&self.folder, &written)?;
                Ok((written, doc))
            });
            let Ok((written, doc)) = moved else { continue };
            let (digest, snapshot) = written.snapshot();
            self.folder.keep_snapshot(&digest, &snapshot)?;
            read.push((digest.clone(), doc));
            digests.insert(ask.digest.clone(), digest);
        }
        for ask in &mut asks {
            if let Some(digest) = digests.get(&ask.digest) {
                ask.digest.clone_from(digest);
            }
        }
        self.folder.update_walk(|walk| walk.walk.asks.clone_from(&asks))?;
        for job in self.names_moved(self.walker.lock().expect("walker lock"), &[(from.to_owned(), to.to_owned())], &asks, read) {
            keep_job(&self.folder, Some(job));
        }
        Ok(())
    }

    /// The walk in memory, and the board, by the names the project has from now on: `names` as they moved, `(was, is)`, and `read`, each snapshot of
    /// `asks` renamed, by its new digest. The board's rows that ended, to keep.
    fn names_moved(&self, mut walker: std::sync::MutexGuard<'_, Walker>, names: &[(String, String)], asks: &[Ask], read: Vec<(String, Doc)>) -> Vec<Job> {
        for (was, is) in names {
            walker.graph.renamed(was, is);
            walker.renamed.insert(name_key(was), is.clone());
        }
        for (digest, doc) in read {
            let reading = AskedText::new(doc);
            walker.graph.read_again(|job_ask| asks.iter().any(|ask| ask.id == job_ask && ask.digest == digest), &reading.nodes);
            walker.readings.insert(digest, reading);
        }
        drop(walker);
        names.iter().flat_map(|(was, is)| self.jobs.renamed(was, is)).collect()
    }

    /// `merge`, which commits another computer's changes to the project, with a walk going on by the names it gave. As a rename is made: under
    /// `walking`, then in the writer's turn.
    fn merged<R>(&self, merge: impl FnOnce(&mut db::Follow<'_>) -> Result<R, Error>) -> Result<R, Error> {
        let _read = vault::read_gate_blocking(&self.root)?;
        let walking = self.walking.lock().expect("walking lock");
        let mut ended = vec![];
        let merged = merge(&mut |moved, commit| {
            if !*walking {
                return commit();
            }
            let read = moved.read.into_iter().filter_map(|(digest, written)| Some((digest, Doc::asked(&self.folder, &written).ok()?))).collect();
            // Held from before it commits until the walk has the new names: whoever looks finds both by the old ones, or both by the new.
            let walker = self.walker.lock().expect("walker lock");
            commit()?;
            ended = self.names_moved(walker, &moved.names, &moved.asks, read);
            Ok(())
        })?;
        drop(walking);
        ended.into_iter().for_each(|job| keep_job(&self.folder, Some(job)));
        self.asked.notify_one();
        history::tell(&self.folder);
        Ok(merged)
    }

    /// What render `ask` was asked with, as its walk reads it. None: it has ended, or can't be read.
    fn read_for(&self, ask: &Ask) -> Option<Arc<Doc>> {
        if let Some(reading) = self.walker.lock().expect("walker lock").readings.get(&ask.digest) {
            return Some(reading.doc.clone());
        }
        Some(Arc::new(Doc::asked(&self.folder, &self.folder.asked(ask).ok()?).ok()?))
    }

    /// Each render `lock` holds that the graph doesn't yet: its jobs made, what it left going taken in.
    fn join(&self, lock: &Lock) {
        let mut walker = self.walker.lock().expect("walker lock");
        let Walker { graph, readings, joined, greet, unread, placeless, .. } = &mut *walker;
        for ask in &lock.walk.asks {
            if !joined.insert(ask.id.clone()) {
                continue;
            }
            if !readings.contains_key(&ask.digest) {
                let read = self.folder.asked(ask).and_then(|written| Doc::asked(&self.folder, &written));
                match read {
                    Ok(doc) => drop(readings.insert(ask.digest.clone(), AskedText::new(doc))),
                    Err(error) => {
                        unread.push((ask.id.clone(), error));
                        continue;
                    }
                }
            }
            greet.push(ask.id.clone());
            let reading = readings.get_mut(&ask.digest).expect("just read");
            for (key, pending) in lock.pending.iter().filter(|(_, pending)| pending.ask == ask.id) {
                let job = pending.job_of(key);
                if graph.id(job).is_none() {
                    let at = reading.doc.find(&pending.asset);
                    let node = at.map(|i| reading.nodes[i].clone()).unwrap_or_default();
                    graph.adopt(&ask.id, job, &pending.asset, at, &node, pending.approve());
                }
            }
            graph.add(&ask.id, &mut Now { reading, lock }, &asked_of(ask));
            placeless.extend(ask.takes.iter().filter(|take| graph.id(&take.key).is_none()).map(|take| (take.key.clone(), take.asset.clone())));
        }
    }
}

/// What render `ask` owes, as the walker's graph takes it.
fn asked_of(ask: &Ask) -> walker::Asked {
    walker::Asked { takes: ask.takes.iter().map(|take| Named { key: take.key.clone(), asset: take.asset.clone(), approve: take.approve, reads: take.reads.clone() }).collect() }
}

/// What a project says while it can't take down that its last lock ended its renders (`journal::make_up`): they still look as if they were going.
pub(super) fn lock_unsaid(why: &str) -> String {
    format!("This project's last lock ended its renders, though some still look as if they were going: Cozy couldn't save that they ended.{why} Cozy keeps trying, and starts nothing new here until then.")
}

/// What a project and its render say while what landed can't go in.
pub(super) fn not_saved(why: &str) -> String {
    format!("Not saved yet: {}. Cozy will save the results as soon as it can.", inner(why))
}

/// Makes a new project at `path`, a folder of this computer's by its absolute path, named for its folder and recorded in the index as
/// used now: `cozy new` and the page's New alike (cl-980). A retry under its `Idempotency-Key` is answered once (`keyed`).
async fn open(State(api): State<Arc<Api>>, headers: HeaderMap, retry:Option<axum::Extension<keyed::CreationRetry>>, body: Result<Bytes, BytesRejection>) -> Result<Response, Refusal> {
    let mut open: Open = parse(&body?)?;
    if !open.unencrypted {
        vault::stay_in_ram();
    }
    let _ownership=crate::maintenance_source::begin_project_creation().await;
    let key = headers.get("idempotency-key").and_then(|key| key.to_str().ok());
    if open.unencrypted {
        if open.passphrase.is_some() {
            return Err(Refusal(Error::new(Kind::Usage, "vault_credential", "A project without a lock can't have a passphrase. Leave the passphrase out, or make a locked project.")));
        }
    } else {
        if !open.passphrase.as_ref().is_some_and(|pass| !pass.is_empty() && pass.len() <= 4096) {
            return Err(Refusal(Error::new(Kind::Usage, "vault_credential", "New projects are locked with a passphrase. Give one, or choose to make the project without a lock.")
                .next("cozy new <directory> --passphrase-file <file>").next("cozy new --unencrypted <directory>")));
        }
        if key.is_some() {
            return Err(Refusal(Error::new(Kind::Usage, "vault_idempotency", "A locked project can't be made with an Idempotency-Key, because its recovery secret must never be stored for a retry.")));
        }
    }
    let path = open.path.clone();
    if !path.is_absolute() {
        let said = format!("{} is a relative path. Give the absolute path of a folder on Cozy's computer.", path.display());
        return Err(Refusal(Error::new(Kind::Usage, "project_path", said)));
    }
    let engine = if open.unencrypted { None } else { Some(tokio::task::block_in_place(|| vault::preflight_creation(&api)).map_err(Refusal)?) };
    let (dir, recovery_secret) = if let Some(axum::Extension(retry)) = retry { (retry.0, None) } else {
        let _making = api.projects.making.lock().expect("making lock");
        refuse_own_folder(&path).map_err(Refusal)?;
        refuse_encrypted_parent(&path).map_err(Refusal)?;
        in_reach(&api, &path).map_err(Refusal)?;
        for name in [db::DB, project_vault::KEYBAG_FILE] {
            // One that can't be looked at may be there.
            match path.join(name).try_exists() {
                Ok(false) => {}
                Ok(true) => return Err(Refusal(already_a_project(&path))),
                // No folder can be made there, which is said below.
                Err(why) if why.kind() == std::io::ErrorKind::NotADirectory => {}
                Err(why) => {
                    let said = format!("Cozy couldn't look into the folder {}, so it made no project there: {why}.", folder_name(&path));
                    return Err(Refusal(Error::new(Kind::Unavailable, "project_io", said).remedy("Check that its drive is connected and that you may open it.")));
                }
            }
        }
        if vault::encrypted(&path) { return Err(Refusal(already_a_project(&path))); }
        let made = !path.exists();
        std::fs::create_dir_all(&path).map_err(|e| Refusal(unmakeable(&path, e)))?;
        // A folder Calcifer makes is its account's alone: a plain project is otherwise open to other accounts straight from disk.
        if made { platform::durable::make_private_dir(&path).map_err(|e| Refusal(Error::new(Kind::Internal, "project_folder_private", e.to_string())))?; }
        let name = folder_name(&path);
        tokio::task::block_in_place(|| create_new(&api, &path, &name, open.starter, open.passphrase.take(), engine.as_ref())).map_err(Refusal)?
    };
    let place = Place::of(&dir);
    // A project nothing reads is only identified: the call that reads it opens it. One open, maybe where it was before it moved, is
    // opened here.
    let unread = match dir.join(db::DB).is_file() {
        true => {
            let identified = tokio::task::block_in_place(|| identify(&api, &dir)).map_err(Refusal)?;
            (!api.projects.worked_on(&identified.id)).then_some(identified)
        },
        false => None,
    };
    let (id, code, key, said) = match unread {
        Some(Identified { id, code, key, .. }) => (id, code, key, copy_told(&dir).into_iter().collect()),
        None => {
            let project = api.projects.open(&api, &dir).map_err(Refusal)?;
            let said = std::mem::take(&mut *project.said.lock().expect("said lock"));
            copy_told(&project.root);
            (project.id.clone(), project.code.clone(), project.key(), said)
        }
    };
    let opened = opened(id, code, key, &dir);
    api.calcifer.store().project_opened_while(&opened.id, &dir, Some(now_ms()), Some(&opened.code), &|| place.still()).map_err(|error| Refusal(not_opened(error)))?;
    used_now(&api, &opened.id);
    let next = vec!["cozy open".into()];
    let response = Json(Opened { next, said, recovery_secret, ..opened }).into_response();
    Ok(if open.unencrypted { response } else { vault::private(response) })
}

/// A project folder other accounts on this computer may open, shut to them (fix, don't warn; cl-1066): what's said only when that
/// fails, in one line. On Windows, where an access list reaches into all the folder holds, it's done once per folder on a thread of its
/// own, off this read's path; a failure is said at the next read.
pub(crate) fn loosened(dir: &FsPath) -> Option<String> {
    if !platform::durable::open_to_others(dir).ok()? {
        return None;
    }
    let said = |e: &dyn std::fmt::Display| format!("Other accounts on this computer can open {}, and Cozy couldn't shut them out: {e}", dir.display());
    if !cfg!(windows) {
        return platform::durable::shut_to_others(dir).err().map(|e| said(&e));
    }
    // A folder being shut: None; one that couldn't be: why, said once, then tried again. One shut leaves, so it's shut again if reopened.
    static SHUTTING: std::sync::LazyLock<Mutex<HashMap<PathBuf, Option<String>>>> = std::sync::LazyLock::new(Mutex::default);
    let mut shutting = SHUTTING.lock().expect("shutting lock");
    match shutting.get(dir) {
        Some(None) => return None,
        Some(Some(e)) => {
            let line = said(e);
            shutting.remove(dir);
            return Some(line);
        }
        None => {}
    }
    shutting.insert(dir.to_owned(), None);
    let dir = dir.to_owned();
    std::thread::spawn(move || {
        let done = platform::durable::shut_to_others(&dir).err().map(|e| e.to_string());
        let mut shutting = SHUTTING.lock().expect("shutting lock");
        match done {
            Some(e) => shutting.insert(dir, Some(e)),
            None => shutting.remove(&dir),
        };
    });
    None
}

fn already_a_project(dir: &FsPath) -> Error {
    Error::new(Kind::Conflict, "project_exists", format!("{} is already a project.", dir.display())).next("cozy status")
}

/// A folder that can't be made, in a person's words: no permission there, or why not.
fn unmakeable(path: &FsPath, e: std::io::Error) -> Error {
    match e.kind() {
        std::io::ErrorKind::PermissionDenied => Error::new(Kind::Forbidden, "project_permission", format!("Cozy doesn't have permission to make a folder at {}.", path.display())),
        _ => Error::new(Kind::Unavailable, "project_io", format!("Cozy couldn't make a folder at {}: {e}.", path.display())),
    }
}

/// The project `id`, in `dir`, as an answer gives it.
fn opened(id: String, code: String, key: String, dir: &FsPath) -> Opened {
    Opened { id, code, key, path: dir.to_owned(), name: identity(dir).1, next: vec![], said: vec![], recovery_secret: None }
}

/// A new project called `name` in `dir`, with a new id, holding the starter film or nothing: its `project.db`, made whole and then
/// named. Its canonical folder.
pub(crate) fn made_new(api: &Api, dir: &FsPath, name: &str, starter: bool) -> Result<PathBuf, Error> {
    refuse_encrypted_parent(dir)?;
    let io = |e: platform::Error| Error::new(Kind::Unavailable, "project_io", format!("Cozy couldn't set up a project in {}: {e}.", dir.display()));
    let written = if starter { format::starter() } else { written::Written::default() };
    let canonical = platform::durable::canonical(dir).map_err(io)?;
    let (id, name) = (fresh_id(), unique_name(api, "", &canonical, name.to_owned())?);
    // Its code and key are in it from its first moment. The index has them first, and keeps a folder that's changing.
    let _changing = vault::Converting::begin(&canonical);
    let store = api.calcifer.store();
    let failed = |e: crate::store::StoreError| Error::internal("calcifer_store", e.to_string());
    let (was, new) = (store.project_in(&canonical).map_err(failed)?, id.clone());
    let made = new_database_with(&canonical, written, |conn, part| {
        // Its database has its name only once it's whole.
        identify_with(api, &canonical, Some((id, name)), None, vec![], false, &|| true, |keep| match keep {
            Keep::Identity { id, name, code } => db::set_identity(conn, part, id, name, Some(code)),
            Keep::Key { key, fresh } => db::set_key(conn, part, key, fresh),
        }).map(drop)
    });
    made.inspect_err(|_| not_made(api, &canonical, &new, was.as_ref()))?;
    crate::events::project_changed(&canonical);
    Ok(canonical)
}

/// Making project `id` in `dir` failed: the index is as it `was`, unless the project is there all the same, as when only its folder couldn't
/// be flushed.
fn not_made(api: &Api, dir: &FsPath, id: &str, was: Option<&crate::state::KnownProject>) {
    if kept_identity(dir).is_some_and(|(there, _)| there == id) { return; }
    if let Err(why) = api.calcifer.store().project_unmade(id, was) { warn!("the index has a project that wasn't made: {why}"); }
    if let Some(was) = was.filter(|was| !was.id.starts_with(LOCKED)) { let _ = vault::register_plain_root(dir, &was.id); }
}

fn new_database(dir: &FsPath, id: &str, name: &str, written: written::Written) -> Result<(), Error> {
    new_database_with(dir, written, |conn, part| db::set_identity(conn, part, id, name, None))
}

/// A project.db made whole under another name, with what `identified` writes, flushed once, then named.
fn new_database_with(dir: &FsPath, mut written: written::Written, identified: impl FnOnce(&mut rusqlite::Connection, &FsPath) -> Result<(), Error>) -> Result<(), Error> {
    written.stamp_vocab();
    let part = dir.join(format!("{}.new", db::DB));
    let creation=keyed::claimed();
    let io = |e: std::io::Error| Error::new(Kind::Unavailable, "project_io", format!("Cozy couldn't set up a project in {}: {e}.", dir.display()));
    let made = db::create_with_key(&part, &db::Stored { written: written.into(), ..Default::default() }, &[], &[], creation.as_ref())
        .and_then(|mut conn| identified(&mut conn, &part).and_then(|()| view::of_new(&conn, &part)).and_then(|()| db::whole(conn, &part)))
        .and_then(|()| platform::durable::rename_new(&part, &dir.join(db::DB)).map_err(|why| match why.kind() {
            // It was there all along, or its drive is back.
            std::io::ErrorKind::AlreadyExists => already_a_project(dir),
            _ => io(why),
        }));
    // One that couldn't be finished goes, so the folder can be tried again. One that was there before isn't this one's to remove.
    made.inspect_err(|error| if error.code != "project_db_exists" {
        for end in ["", "-wal", "-shm", "-journal"] {
            let _ = std::fs::remove_file(dir.join(format!("{}.new{end}", db::DB)));
        }
    })?;
    platform::durable::sync_dir(dir).map_err(|e| Error::new(Kind::Unavailable, "project_io", e.to_string()))
}

/// Fresh encrypted projects write their first database through the mount, never through a plaintext source folder.
fn create_new(api: &Api, dir: &FsPath, name: &str, starter: bool, passphrase: Option<String>, engine: Option<&project_mount::Provider>) -> Result<(PathBuf, Option<String>), Error> {
    let Some(passphrase) = passphrase else { return made_new(api, dir, name, starter).map(|dir| (dir, None)); };
    refuse_encrypted_parent(dir)?;
    if std::fs::read_dir(dir).map_err(|e| Error::new(Kind::Unavailable, "project_io", e.to_string()))?.next().is_some() {
        return Err(api::calcifer::project::folder_not_empty(dir));
    }
    let canonical = platform::durable::canonical(dir).map_err(|e| Error::new(Kind::Unavailable, "project_io", e.to_string()))?;
    let (id, name) = (fresh_id(), unique_name(api, "", &canonical, name.to_owned())?);
    let written = if starter { format::starter() } else { written::Written::default() };
    let engine = engine.ok_or_else(|| Error::internal("vault_provider", "encrypted creation requires the prepared provider"))?;
    let recovery = vault::create_new(api, &canonical, &id, &name, written, vault::secret(passphrase), engine)?;
    crate::events::project_changed(&canonical);
    Ok((canonical, Some(recovery)))
}

fn refuse_encrypted_parent(dir: &FsPath) -> Result<(), Error> {
    if vault::encrypted_within(dir) {
        return Err(Error::new(Kind::Conflict, "vault_nested_project", "This folder is inside a locked project. Make the new project somewhere outside it."));
    }
    Ok(())
}

/// The project folder holding a source staged by path: the nearest, up from it, that is one. A retired or incomplete project's
/// files there are never global maintenance data either.
pub(crate) fn source_project(path: &FsPath) -> Result<Option<PathBuf>, Error> {
    match owning(path, true) {
        Ok(project) => Ok(Some(project)),
        Err(error) if error.code == "project_not_found" => Ok(None),
        Err(error) => Err(error),
    }
}

/// The project folder a request names by a path: the nearest, up from it, that is one. A folder of old files (a
/// `project.canvas.yaml`) or an interrupted creation's `project.db.new` is no project (cl-930).
fn holding(path: &FsPath) -> Result<PathBuf, Error> {
    owning(path, false)
}

fn owning(path: &FsPath, source: bool) -> Result<PathBuf, Error> {
    let unavailable = || Error::new(Kind::Unavailable, "project_ownership_unavailable", "Cozy couldn't tell which project this source folder belongs to.");
    // A client can name a path only it sees (its own copy under a project's folder here): the nearest
    // ancestor that exists here decides the owner, as for any path.
    let existing = path.ancestors().find(|dir| dir.exists()).ok_or_else(unavailable)?;
    let start = platform::durable::canonical(existing).map_err(|_| unavailable())?;
    let metadata=std::fs::metadata(&start).map_err(|_|unavailable())?;
    let start=if metadata.is_file() {start.parent().ok_or_else(unavailable)?.to_owned()} else if metadata.is_dir() {start} else {return Err(unavailable());};
    for dir in vault::of_a_project(&start)?.ancestors() {
        if vault::encrypted(dir) { return Ok(dir.to_owned()); }
        for marker in [project_vault::KEYBAG_FILE, db::DB, "project.canvas.yaml", "project.db.new"] {
            match std::fs::symlink_metadata(dir.join(marker)) {
                Ok(_) if marker == project_vault::KEYBAG_FILE || marker == db::DB => return Ok(dir.to_owned()),
                Ok(_) if source => return Err(Error::new(Kind::Validation, "project_format_unsupported", "This source is inside an old or half-made project, so Cozy won't use it for maintenance.")),
                Ok(_) => {},
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {},
                Err(_) => return Err(unavailable()),
            }
        }
    }
    if source { return Err(Error::new(Kind::NotFound, "project_not_found", "This source isn't inside a project.").next("cozy new <directory>")); }
    Err(Error::new(Kind::NotFound, "project_not_found", format!("{} isn't in a project: there's no {} in it or in any folder above it.", path.display(), db::DB))
        .remedy("Run this from a project's folder, or make a new project.")
        .next("cozy new <directory>"))
}

/// Project `id` used now, which the index lists by (cl-1096): written off the caller's path, as a write waits on whatever holds the
/// writer (cl-1010).
pub(crate) fn used_now(api: &Arc<Api>, id: &str) {
    let (api, id, at) = (api.clone(), id.to_owned(), now_ms());
    let write = move || if let Err(e) = api.calcifer.store().project_used(&id, at) { warn!("state.db: {e}"); };
    match tokio::runtime::Handle::try_current() {
        Ok(runtime) => drop(runtime.spawn_blocking(write)),
        Err(_) => write(),
    }
}

fn now_ms() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |since| since.as_millis() as i64)
}

#[derive(Deserialize)]
struct Page {
    limit: Option<usize>,
    /// The last id seen.
    before: Option<String>,
}

/// The index, last used first: each project's name, where it is and its last use, and whether it is rendering. A locked one by its
/// keybag's id and code (`as_named`).
async fn list(State(api): State<Arc<Api>>, Query(page): Query<Page>) -> Result<Json<Listed>, Refusal> {
    let known = indexed(&api).map_err(Refusal)?;
    let seen: Vec<_> = known.iter().filter(|entry| !entry.away).filter_map(|entry| {
        let now = Seen::of(&entry.path);
        (now != entry.seen && now != Seen::default()).then(|| (entry.path.clone(), now))
    }).collect();
    if !seen.is_empty() && let Err(why) = api.calcifer.store().projects_seen(&seen) { warn!("where the projects lie isn't kept: {why}"); }
    let mut known: Vec<_> = known.into_iter().map(as_named).collect();
    if let Some(before) = &page.before {
        let at = known.iter().position(|entry| &entry.id == before).map_or(known.len(), |at| at + 1);
        known.drain(..at);
    }
    let limit = page.limit.unwrap_or(50).clamp(1, 1000);
    let older = known.len().saturating_sub(limit) as u64;
    let open: HashMap<String, Arc<Project>> = api.projects.now_open().into_iter().map(|project| (project.id.clone(), project)).collect();
    let projects = (known.into_iter().take(limit))
        .map(|entry| Known {
            key: readable_key(&entry.path, entry.key),
            name: entry.name,
            busy: open.get(&entry.id).is_some_and(|project| *project.walking.lock().expect("walking lock")),
            path: entry.path,
            used_at_ms: entry.used_at_ms,
            away: entry.away,
            id: entry.id,
            code: entry.code,
        })
        .collect();
    Ok(Json(Listed { projects, older }))
}

/// A compact link can reach the unlock UI using only the index, while content stays locked.
async fn address(State(api): State<Arc<Api>>, Path(reference): Path<String>) -> Result<Json<api::calcifer::project::Address>, Refusal> {
    if api::target::written_as_path(reference.trim()) {
        let project = api.projects.get(&api, &reference)?;
        let _turn = vault::read_gate(&project.root).await;
        let vault = Some(vault::status_of(&project.root));
        return Ok(Json(api::calcifer::project::Address { id: project.id.clone(), code: project.code.clone(), key: project.key(), gone: None, vault }));
    }
    let entry = known(&api, &reference).map_err(Refusal)?;
    let _turn = vault::read_gate(&entry.path).await;
    let vault = Some(vault::status_of(&entry.path));
    Ok(Json(api::calcifer::project::Address { id: entry.id, code: entry.code, key: readable_key(&entry.path, entry.key), gone: None, vault }))
}

/// A project's key (its `KEY-N`) from the index, said only while the project can be read: a locking one's is its project.db's, as a
/// locked one's is (cl-1130).
fn readable_key(path: &FsPath, key: String) -> String {
    if !key.is_empty() && vault::encrypted(path) && vault::hidden(path) { String::new() } else { key }
}

/// Where its rows differ from its document (cl-885): nowhere, always. What e2e checks after each write.
async fn integrity(State(api): State<Arc<Api>>, Path(id): Path<String>) -> Result<Json<serde_json::Value>, Refusal> {
    let project = api.projects.get(&api, &id)?;
    let differences = project.folder.integrity().map_err(Refusal)?;
    Ok(Json(serde_json::json!({ "differences": differences })))
}

/// Its assets as they stand.
async fn state(State(api): State<Arc<Api>>, Path(id): Path<String>, Query(asked): Query<Read>) -> Result<Json<ProjectState>, Refusal> {
    let project = api.projects.get(&api, &id)?;
    let id = project.id.clone();
    let covered = asked.assets.then(|| crate::events::snapshot_cursor_for(&id)).flatten();
    let folder = &project.folder;
    let model = match model::of(&api, &project).await {
        Ok(model) => model,
        Err(error) => {
            let lock = folder.lock().map_err(Refusal)?;
            if !lock.owes() {
                return Err(Refusal(error));
            }
            // A render going has its own text: what it owes, and what's wrong with the file, are the answer.
            let queue = queue(&project, &folder.walk_now().map_err(Refusal)?);
            let busy = *project.walking.lock().expect("walking lock");
            let warning = format!("{}. The render that's going keeps the text it started with, and Cozy can't start a new one until the project reads again.", inner(&error.message));
            return Ok(Json(ProjectState { covered: None, id, code: project.code.clone(), key: project.key(), path: folder.dir.clone(), assets: vec![], heads: vec![], seq: folder.seq(), queue, missing: vec![], orphans: vec![], busy, absent: 0, deleted_files: vec![], run_files: 0, cuts: vec![], warnings: vec![ProjectWarning::of_project(warning)], notes: vec![], next: vec![], board: board_of(&project), unsent: vec![], machines: chosen(&api, &project.folder).unwrap_or_default(), appearance: project.folder.appearance() }));
        }
    };
    // What a reader now holds is what any change from here is told against.
    project.told.lock().expect("told lock").get_or_insert_with(|| model::Told::now(&project, model.clone()));
    let mut state = model.state(&project, asked.assets);
    state.machines = chosen(&api, &project.folder).unwrap_or_default();
    state.appearance = project.folder.appearance();
    state.covered = covered;
    state.unsent = project.unsent.lock().expect("unsent lock").clone();
    state.warnings.extend(project.said.lock().expect("said lock").drain(..).map(ProjectWarning::of_project));
    state.warnings.extend(loosened(&project.root).into_iter().chain(vault::kept_copies(&project.root)).chain(vault::damaged_logs(&project.folder.dir)).map(ProjectWarning::of_project));
    copy_told(&project.root);
    Ok(Json(state))
}

/// `GET /v1/projects/{id}`.
#[derive(Deserialize)]
struct Read {
    /// Without them, what's said of the project besides its assets, whatever it holds.
    #[serde(default = "yes")]
    assets: bool,
}

fn yes() -> bool {
    true
}

/// Open the browser when the project needs an asset edit, transfer or render.
fn next_steps(orphans: &[Orphan], absent: u64, owed: bool) -> Vec<String> {
    (!orphans.is_empty() || absent > 0 || owed).then(|| "cozy open".to_owned()).into_iter().collect()
}

/// Its render going, or its last since Calcifer started.
fn board_of(project: &Project) -> Option<api::calcifer::project::Board> {
    // With no render yet, what its machines have ready for its boxes is still its board's to say (`Jobs::guessed`).
    Some(project.jobs.board()).filter(|board| board.seq > 0 || !board.ahead.is_empty())
}

/// What can be said of each asset whose published package has been heard of: what makes it, its tags. A read waits on no
/// Hub and writes nothing, so what isn't heard of yet is said by a later read, or a render. Local code is described only on a machine, so a render says it.
fn unmade(doc: &Doc, known: &HeardOf, lock: &Lock) -> Vec<ProjectWarning> {
    let mut said = vec![];
    for i in (0..doc.assets.len()).filter(|&i| doc.makes(i) && doc.tool(i).is_none()) {
        let Some(heard) = known.get(&doc.target(i)).filter(|heard| !heard.local) else { continue };
        if doc.tags(i).is_none() {
            said.extend(doc.said_once_read(i, &heard.tags, lock));
        }
        if doc.assets[i].pin.is_none() && !heard.makes {
            said.push(ProjectWarning::of(&doc.assets[i].name, no_function(&doc.assets[i].name, &heard.name)));
        }
    }
    said
}

/// What one read says of a package its assets name, worked out once for all of them.
struct HeardPackage {
    name: String,
    /// It in words (`Package::title`).
    title: String,
    tags: Vec<String>,
    makes: bool,
    /// The function its tool names: what its boxes' text is bound by.
    callable: Option<api::interface::Callable>,
    /// Local code, read only for `callable`: its tags and function are said once a render reads it.
    local: bool,
    /// Its interface, whose needs rules choose a box's models (`chosen_of`).
    package: Arc<Package>,
}

/// Each package a read's assets name that's been heard of, by what they call it: published, or local code as it was last described.
type HeardOf = HashMap<String, HeardPackage>;

fn known_packages(api: &Arc<Api>, doc: &Doc, dir: &FsPath) -> HeardOf {
    let targets: BTreeSet<String> = (0..doc.assets.len()).filter(|&i| doc.makes(i) && doc.tool(i).is_none()).map(|i| doc.target(i)).collect();
    (targets.into_iter().filter(|with| !with.is_empty() && !api::calcifer::tool::is_auto(with)))
        .filter_map(|with| {
            let package = heard_of(api, &with, dir)?;
            let callable = package.named.as_deref().and_then(|function| package.callable(function));
            let local = is_local(&with);
            let heard = HeardPackage { name: package.name.clone(), title: package.title(), tags: package.reserved(), makes: matches!(package.maker(), Ok(Some(_))), callable, local, package };
            Some((with, heard))
        })
        .collect()
}

/// What asset `i`'s words name that its tool can't use, and all that a render of it is refused for, as its binder finds it (`binder::judged`): nothing
/// until its package is heard of. A timeline's shots are each bound as they're made.
fn judged_of(reading: &Reading, i: usize) -> (Vec<Unused>, Vec<binder::Broken>) {
    let Reading { doc, lock, stand, known, .. } = *reading;
    // Its words can't be made at all, which is said by itself (`box_runs`).
    if doc.assets[i].refused.is_some() {
        return Default::default();
    }
    let target = doc.target(i);
    let Some((heard, callable)) = known.get(&target).filter(|_| doc.makes(i) && doc.tool(i).is_none()).and_then(|heard| Some((heard, heard.callable.as_ref()?))) else {
        return Default::default();
    };
    let plan = doc.assets[i].video_timeline.as_ref();
    let mut fields = doc.inputs_for(i, callable);
    video_timeline::shoot_fields(plan, callable, &mut fields);
    let reserved = tags_now(doc, known, i).unwrap_or(heard.tags.as_slice());
    let call = binder::Call { name: &doc.assets[i].name, tool: &target, package: &heard.name, title: &heard.title, callable, fields: &fields, reserved, doc, own: Some(i), lock, stand, gone: &BTreeSet::new(), pickup: None, inline: &[], enhanced: None };
    let (unused, broken) = binder::judged(&call);
    (unused, if video_timeline::uses_timeline_executor(plan, None) { vec![] } else { broken })
}

/// Why a render of box `name` is refused as it's written now (`binder::hindered`), for what has just written it. None too where its package isn't
/// known yet.
fn hindered(api: &Arc<Api>, folder: &Folder, name: &str) -> Option<String> {
    let asking = Asking::of(api, folder)?;
    let i = asking.doc.find(name)?;
    let asset = &asking.doc.assets[i];
    let why = match asset.refusal() {
        Some(why) => why,
        None if !asking.doc.makes(i) || asking.doc.tool(i).is_some() || video_timeline::uses_timeline_executor(asset.video_timeline.as_ref(), None) => return None,
        None => {
            let target = asking.doc.target(i);
            let api::target::Published { package, function, .. } = api::target::Published::parse(&target).ok()?;
            let package = match api::builtins::find(&package) {
                Some(builtin) => Arc::new(Package::of_card(builtin.package.to_owned(), function, &api::hub::cards::Card::from_builtin(builtin), false)),
                None => heard_of(api, &target, &folder.dir)?,
            };
            asking.with_call(&asset.name, &package, package.named.as_deref()?, |call| binder::hindered(&call))??
        }
    };
    Some([Some(why.message.as_str()), why.remedy.as_deref()].into_iter().flatten().collect::<Vec<_>>().join(" "))
}

/// The models asset `i`'s tool chose for it by its own rules (cl-1281): each slot of its function whose needs rule holds for the request a
/// render of it would send (`binder::foreseen`, as a guess reads it), by what the box holds there, else the slot's default. One that a setting
/// still left to the rewriter decides isn't chosen yet. None until its package is heard of.
fn chosen_of(reading: &Reading, i: usize) -> Option<Vec<api::calcifer::project::Chosen>> {
    let Reading { doc, lock, stand, known, .. } = *reading;
    let target = doc.target(i);
    let heard = known.get(&target).filter(|_| doc.makes(i) && doc.tool(i).is_none())?;
    let callable = heard.callable.as_ref()?;
    let entry = api::interface::entrypoint(heard.package.document(), &callable.name)?;
    let slots = api::interface::models(entry);
    let ruled = |slot: &Value| slot["needs"].is_string();
    if !slots.iter().any(ruled) {
        return Some(vec![]);
    }
    let fields = doc.inputs_for(i, callable);
    let reserved = tags_now(doc, known, i).unwrap_or(heard.tags.as_slice());
    let call = binder::Call { name: &doc.assets[i].name, tool: &target, package: &heard.name, title: &heard.title, callable, fields: &fields, reserved, doc, own: Some(i), lock, stand, gone: &BTreeSet::new(), pickup: None, inline: &[], enhanced: None };
    let answers = heard.package.admitted().answers(&callable.name, &Value::Object(binder::foreseen(&call)));
    let held = doc.assets[i].made.get("models").unwrap_or(&Value::Null);
    let open = api::param_inference::collect_inferable_params(callable, &fields, &api::param_inference::collect_explicit_fields(&fields));
    let undecided = |slot: &str| api::choices::only_for(callable, [slot]).iter().any(|only| open.iter().any(|field| field.name == only.setting));
    let chosen = slots.iter().filter(|slot| ruled(slot)).filter_map(|slot| {
        let slot_name = api::interface::slot_param(slot)?;
        let model = held[slot_name]["ref"].as_str().or(slot["default"].as_str()).filter(|_| answers.needed.contains(slot_name) && !undecided(slot_name))?;
        Some(api::calcifer::project::Chosen { slot: slot_name.to_owned(), model: model.to_owned() })
    });
    Some(chosen.collect())
}

/// The tags of what makes asset `i`, this moment: none of what Calcifer makes itself. None: they aren't known yet, and its names held back.
fn tags_now<'a>(doc: &'a Doc, known: &'a HeardOf, i: usize) -> Option<&'a [String]> {
    if doc.tool(i).is_some() {
        return Some(&[]);
    }
    if let Some(tags) = doc.tags(i) {
        return Some(tags);
    }
    known.get(&doc.target(i)).filter(|heard| !heard.local).map(|heard| heard.tags.as_slice())
}

/// Whether `with` names local code.
fn is_local(with: &str) -> bool {
    api::target::written_as_path(with) || with.ends_with(".py")
}

/// What was last heard of the package `with`, this moment: published, or local code from `dir` as described on this computer's machine.
/// If that isn't recent, it is asked again in the background.
fn heard_of(api: &Arc<Api>, with: &str, dir: &FsPath) -> Option<Arc<Package>> {
    let local = is_local(with);
    // Local code by where it is: two projects' `./tool.py` are two packages, and one absolute path is one however many projects name it.
    let key = match local && !with.starts_with('~') && !FsPath::new(with).is_absolute() {
        true => dir.join(with).display().to_string(),
        false => with.to_owned(),
    };
    let mut heard = api.projects.heard.lock().expect("heard lock");
    let entry = heard.entry(key.clone()).or_default();
    if entry.asked.is_none_or(|asked| asked.elapsed() > HEARD_FOR) {
        entry.asked = Some(Instant::now());
        let (api, with, dir) = (api.clone(), with.to_owned(), dir.to_path_buf());
        tokio::spawn(async move {
            let found = match local {
                true => Host::new(&api).described(&with, &dir).await,
                false => Host::new(&api).published("", &with, &[]).await,
            };
            if let Ok(package) = found {
                now_heard(&api, key, package);
            }
        });
    }
    entry.package.clone()
}

/// Cozy's own package `with` is heard of from here on: before a render is queued, what it takes has to be known.
async fn hear_own(api: &Arc<Api>, with: String) {
    let package = with.rsplit_once('/').map_or(with.as_str(), |(package, _)| package);
    if !api::builtins::is_builtin(package) || api.projects.heard.lock().expect("heard lock").get(&with).is_some_and(|heard| heard.package.is_some()) {
        return;
    }
    if let Ok(package) = Host::new(api).published("", &with, &[]).await {
        now_heard(api, with, package);
    }
}

fn now_heard(api: &Api, key: String, package: Package) {
    api.projects.heard.lock().expect("heard lock").entry(key).or_default().package = Some(Arc::new(package));
    package_came(api);
}

/// The open projects are read again, as a package came: a word that nothing knew may be its. Or as what rewrites prompts changed: which full texts are sent
/// goes by that.
pub(crate) fn package_came(api: &Api) {
    api.projects.heard_changes.fetch_add(1, Ordering::Relaxed);
    api.projects.now_open().iter().for_each(|project| crate::events::project_settled(&project.folder.dir));
}

/// Keeps `package`'s tags, what its function outputs and what it declares, in the lock for what reads the project. Whether asset `i` has to be read
/// again knowing it: for what it declares only where `first` says so.
fn read_tags(doc: &Doc, folder: &Folder, lock: &Lock, i: usize, package: &Package, installed: bool, first: impl FnOnce() -> bool) -> bool {
    let (key, tags, makes) = (doc.assets[i].tool.clone().unwrap_or_default(), package.reserved(), package.named_kind());
    let same = lock.reserved.get(&key) == Some(&tags) && (makes.is_none() || lock.makes.get(&key) == makes.as_ref());
    if !same
        && let Err(error) = folder.update_lock(|lock| {
            lock.reserved.insert(key.clone(), tags.clone());
            lock.makes.extend(makes.clone().map(|makes| (key.clone(), makes)));
        })
    {
        crate::private_io::warn_of(&folder.dir, "what a box makes isn't kept", || format!("{key}: {error}"));
    }
    // A box that holds a package, or runs one by a word: which function that is is what the package declares, as it's read now. A built-in's are
    // known, and an installed one's are read with the project (`workflows::learns`).
    let key = match &package.named {
        Some(function) => key.strip_suffix(function.as_str()).and_then(|held| held.strip_suffix('/')).unwrap_or_default().to_owned(),
        None => key,
    };
    let reads = package.named.is_none() || lock.workflows.contains_key(&key);
    let flows = (reads && !installed && ::api::builtins::find(&package.name).is_none()).then(|| ::api::workflow::Workflows::of(&package.interface()));
    let learned = flows.filter(|flows| lock.workflows.get(&key) != Some(flows)).is_some_and(|flows| folder.update_lock(|lock| drop(lock.workflows.insert(key.clone(), flows.clone()))).is_ok());
    learned && first() || !doc.assets[i].tool_makes && makes.is_some()
}

/// The line that says an asset's tool names a package and no function.
fn no_function(name: &str, package: &str) -> String {
    format!("{name}: {package} has no single function that makes this box, so Cozy can't tell which to use. Choose one of its functions as the box's tool.")
}

/// Whether cutting `asset` again from `inputs` would only make version `old` again: those inputs, nothing left out, and its film here and
/// as long as its pieces.
fn cuts_same(folder: &Folder, lock: &Lock, asset: &format::Asset, reads: &[format::ReadNow], inputs: &str, old: &Version) -> bool {
    let film_stands = old.files.get("video").and_then(|sha256| lock.files.get(sha256)).is_some_and(|film| folder.file_exists(&film.path));
    old.inputs == inputs && old.without.is_empty() && film_stands && tools::film_off(&asset.inputs, reads, lock, old).is_none()
}

/// The newest version of cut `asset` that cutting it again from `inputs` would only make again.
fn same_cut<'a>(folder: &Folder, lock: &'a Lock, asset: &format::Asset, reads: &[format::ReadNow], inputs: &str) -> Option<&'a Version> {
    lock.asset(&asset.name)?.succeeded_versions().rev().find(|old| cuts_same(folder, lock, asset, reads, inputs, old))
}

/// The version cut `asset` shows (`standing`: its pinned one, else its newest), when cutting it again would only make that again: then a
/// render makes nothing (cl-910). One only an older version holds is landed again as its newest, as a cut lands (cl-1310).
fn shown_cut<'a>(folder: &Folder, lock: &'a Lock, asset: &format::Asset, standing: &Standing, inputs: &str) -> Option<&'a Version> {
    let shown = lock.asset(&asset.name)?.version(standing.version()?)?;
    cuts_same(folder, lock, asset, &standing.reads, inputs, shown).then_some(shown)
}

/// What a cut of asset `i` is at the root: `<name>.mp4`.
fn cut_name(name: &str) -> String {
    format!("{}.mp4", name.replace(['/', '\\'], "_"))
}

/// What to do about a piece a cut went without: render it on the cut's machines, then cut again.
fn render_first(piece: &str, on: &str) -> String {
    match on.is_empty() {
        true => format!("Render {piece} first, then cut again."),
        false => format!("Render {piece} on {on} first, then cut again."),
    }
}

fn cut_row(doc: &Doc, folder: &Folder, lock: &Lock, stand: &[Standing], i: usize) -> Cut {
    let asset = &doc.assets[i];
    let name = cut_name(&asset.name);
    let path = folder.dir.join(&name);
    let cut_at_ms = std::fs::metadata(&path)
        .and_then(|m| m.modified())
        .ok()
        .map(|at| at.duration_since(std::time::UNIX_EPOCH).map_or(0, |since| since.as_millis() as i64));
    let canvas = Canvas::of(&asset.inputs, &mut vec![]);
    let (mut pieces, skips) = tools::pieces(&asset.inputs, &stand[i].reads, folder, lock);
    tools::past_end(&mut pieces, canvas.fps);
    let made = tools::measure(&pieces, canvas.fps);
    // The film's own length once one stands, whatever its pieces now add up to. A film the size of its version is that version, whose
    // frames are measured: a read runs no process.
    let len = |at: &FsPath| std::fs::metadata(at).ok().map(|meta| meta.len());
    let stands = stand[i].files.as_ref().and_then(|files| files.get("video")).and_then(|sha256| lock.files.get(sha256));
    let measured = stands
        .filter(|film| {
            film.frames > 0
                && len(&path).is_some()
                && folder.path(&film.path).and_then(|at| len(&at)) == len(&path)
        })
        .map(|film| film.frames);
    let frames = measured.or_else(|| folder.film_frames(&path)).or(made.as_ref().map(|made| made.frames));
    let retimed = made.map(|made| made.retimed).unwrap_or_default();
    let standing = stand[i].version().and_then(|number| lock.asset(&asset.name)?.version(number));
    let without = standing.map(|version| version.without.iter().map(folder::Without::said).collect()).unwrap_or_default();
    Cut { cut: name, path, fps: canvas.fps, cut_at_ms, frames, retimed, skips, without }
}

/// What a cut's version was cut from: each clip's asset, once, and its version when it was one.
fn cut_from(lock: &Lock, version: &Version) -> Vec<String> {
    let mut from: Vec<String> = vec![];
    for clip in &version.clips {
        let name = graph::mentions(&clip.clip).first().map_or_else(|| clip.clip.clone(), |name| (*name).to_owned());
        let number = clip.sha256.as_ref().and_then(|sha256| {
            let held = lock.asset(&name)?;
            let of = held.films.iter().find(|film| film.main() == Some(sha256)).and_then(|film| film.upscale_of.as_ref()).map(|of| of.take.as_str());
            held.versions.iter().find(|version| version.main() == Some(sha256) || of == Some(version.id.as_str()))
        });
        let said = number.map_or_else(|| name.clone(), |held| format!("{name} {}", held.number));
        if !from.iter().any(|there| there.split(' ').next() == Some(name.as_str())) {
            from.push(said);
        }
    }
    from
}

/// What its versions are called.
fn noun(doc: &Doc, lock: &Lock, i: usize) -> &'static str {
    let asset = &doc.assets[i];
    if doc.tool(i) == Some(Tool::Cut) {
        return "version";
    }
    let video = lock.asset(&asset.name).is_some_and(|held| held.versions.iter().any(|version| version.files.contains_key("video")));
    match video || asset.kind == "video" {
        true => "take",
        false => "version",
    }
}

/// A set of files as the API lists them.
fn listed(lock: &Lock, files: &Files) -> BTreeMap<String, Listing> {
    (files.iter())
        .filter_map(|(name, sha256)| {
            let file = lock.files.get(sha256)?;
            let (absent, machine) = whereabouts(file);
            Some((name.clone(), Listing { path: file.path.clone(), sha256: sha256.clone(), absent, machine, metadata: Map::new() }))
        })
        .collect()
}

/// Whether a file isn't on this computer, and the machine that keeps it if one does.
fn whereabouts(file: &folder::File) -> (bool, Option<String>) {
    let absent = !file.here;
    (absent, (absent && file.stays()).then(|| file.machine.clone()))
}

/// The most of a box of words' version a read of it says: the rest is in its file.
const WORDS_MAX: usize = 64 * 1024;

/// One file of a version, with what is measured of it so far.
fn file_of(folder: &Folder, lock: &Lock, sha256: &str, output: String, metadata: Map<String, Value>) -> Option<MainFile> {
    use std::io::Read as _;
    let file = lock.files.get(sha256)?;
    let text = (file.field() == format::TEXT && file.here)
        .then(|| {
            let at = folder.path(&file.path)?;
            let mut opened = folder::open_regular(&at).ok()?;
            let mut words = Vec::new();
            opened.by_ref().take(WORDS_MAX as u64).read_to_end(&mut words).ok()?;
            Some(String::from_utf8_lossy(&words).into_owned())
        })
        .flatten();
    let (absent, machine) = whereabouts(file);
    let measured = |number: u64| (number > 0).then_some(number);
    Some(MainFile {
        output,
        path: file.path.clone(),
        sha256: sha256.to_owned(),
        field: file.field().to_owned(),
        text,
        width: measured(file.width),
        height: measured(file.height),
        display_aspect: file.display_aspect,
        duration_ms: measured(file.lasts_ms()),
        fps: (file.fps > 0.0).then_some(file.fps),
        alpha: file.alpha > 0.0,
        absent,
        machine,
        frames: measured(file.frames),
        metadata,
    })
}

/// The file people mean by `files`, as a version lists it.
fn main_file(folder: &Folder, lock: &Lock, version: &Version) -> Option<MainFile> {
    let sha256 = version.main()?;
    let output = version.main_output()?.clone();
    let metadata = version.metadata.get(&output).cloned().unwrap_or_default();
    file_of(folder, lock, sha256, output, metadata)
}

/// Which Look a Character version belongs to (recorded on `version.fields` for both succeeded and failed takes,
/// with fallback to the owning Look's `takes` list for older versions).
fn character_look_of(asset: &format::Asset, version: &Version) -> Option<String> {
    let character = asset.character()?;
    if let Some(look) = version.fields.as_ref().and_then(|fields| fields.get("character_look")?.as_str()) {
        return Some(look.to_owned());
    }
    if version.id.is_empty() {
        return None;
    }
    character["looks"]
        .as_array()?
        .iter()
        .find(|look| look["takes"].as_array().is_some_and(|takes| takes.iter().any(|t| t["id"] == version.id)))
        .and_then(|look| look["id"].as_str())
        .map(str::to_owned)
}

/// The face sheet of a succeeded Character version, resolving inherited faces from `version.fields` or Look records.
fn character_face(folder: &Folder, lock: &Lock, asset: &format::Asset, version: &Version) -> Option<MainFile> {
    let character = asset.character()?;
    if version.is_failed() {
        return None;
    }
    let sha256 = version
        .files
        .get("face")
        .map(String::as_str)
        .or_else(|| version.fields.as_ref().and_then(|fields| fields.get("face")?.as_str()))
        .or_else(|| {
            if version.id.is_empty() {
                return None;
            }
            character["looks"]
                .as_array()?
                .iter()
                .flat_map(|look| look["takes"].as_array().into_iter().flatten())
                .find(|take| take["id"] == version.id)
                .and_then(|take| take["face"].as_str())
        })?;
    let metadata = version.metadata.get("face").cloned().unwrap_or_default();
    file_of(folder, lock, sha256, "face".to_owned(), metadata)
}

/// The most metadata a file keeps, as its Runtime bounds it.
pub(super) const METADATA_MAX: usize = 65_536;

/// What a run's `result` says of the file it returned at output `name` (`pair.thumb`, `takes[2].video`), a list's item `index` (1 first):
/// the `metadata` its function declared on it (`File.with_metadata`).
fn declared(result: Option<&Value>, name: &str, index: u32) -> Result<Map<String, Value>, String> {
    let mut at = result;
    for part in name.split('.') {
        let (field, item) = part.split_once('[').map_or((part, None), |(field, rest)| (field, rest.trim_end_matches(']').parse::<usize>().ok()));
        at = at.and_then(|value| value.get(field));
        if let Some(item) = item {
            at = at.and_then(|value| value.get(item));
        }
    }
    if index > 0 && at.is_some_and(Value::is_array) {
        at = at.and_then(|value| value.get(index as usize - 1));
    }
    let Some(said) = at.and_then(|node| node.get("metadata")).filter(|said| !said.is_null()) else { return Ok(Map::new()) };
    let said = said.as_object().ok_or("isn't a map of names to values")?;
    let length = serde_json::to_vec(said).map_or(usize::MAX, |bytes| bytes.len());
    if length > METADATA_MAX {
        return Err(format!("is {length} bytes, more than the {METADATA_MAX} allowed"));
    }
    Ok(said.clone())
}

/// The path of the file people mean by `files`.
fn main_path(lock: &Lock, files: &Files) -> Option<String> {
    folder::main_of(files).and_then(|sha256| lock.files.get(sha256)).map(|file| file.path.clone())
}

/// What a read of a project works out once, for all its rows.
#[derive(Clone, Copy)]
struct Reading<'a> {
    doc: &'a Doc,
    folder: &'a Folder,
    lock: &'a Lock,
    stand: &'a [Standing],
    known: &'a HeardOf,
}

/// The runs making each asset, by name key.
fn making_now(walk: &folder::WalkFile) -> HashMap<String, Vec<u64>> {
    let mut making: HashMap<String, Vec<u64>> = HashMap::new();
    for pending in walk.pending.values().filter(|pending| pending.run > 0 && pending.version.upscale_of.is_none()) {
        making.entry(name_key(&pending.asset)).or_default().push(pending.run);
    }
    making
}

/// Each asset's takes asked and not landed, by name key, in the order they go (cl-945), by id: each open job of the walk, what an ask holds
/// that the walk hasn't taken in yet, and what was sent. Sent, with its run once that has a number.
fn takes_now(project: &Project, walk: &folder::WalkFile) -> HashMap<String, Vec<TakeNow>> {
    let sent: HashMap<&str, &Pending> = walk.pending.iter().map(|(key, pending)| (pending.job_of(key), pending)).collect();
    let look_by_key: HashMap<&str, &str> = walk
        .walk
        .asks
        .iter()
        .flat_map(|ask| &ask.takes)
        .filter_map(|take| Some((take.key.as_str(), take.character_look.as_deref()?)))
        .collect();
    let queued = questions(project, walk);
    let sums = project.sums.borrow();
    let mut takes: HashMap<String, Vec<TakeNow>> = HashMap::new();
    let mut listed = HashSet::new();
    let held = |id: &str| {
        let lines = project.walker.lock().expect("walker lock").held_back(id).into_iter().map(|(job, line)| format!("{}: {line}", job.asset)).collect::<Vec<_>>();
        Some(lines.join(" ")).filter(|why| !why.is_empty())
    };
    let withs: HashMap<&str, &With> = walk.walk.asks.iter().flat_map(|ask| &ask.takes).filter_map(|take| Some((take.key.as_str(), take.with.as_ref()?))).collect();
    let drafts: HashMap<&str, &str> = walk.walk.asks.iter().flat_map(|ask| &ask.takes).filter_map(|take| Some((take.key.as_str(), take.draft.as_ref()?.id.as_str()))).collect();
    let numbers: HashMap<&str, u32> = walk.walk.asks.iter().flat_map(|ask| &ask.takes).map(|take| (take.key.as_str(), take.number)).collect();
    let upscales: HashMap<&str, &str> = walk.walk.asks.iter().flat_map(|ask| &ask.takes).filter_map(|take| Some((take.key.as_str(), take.upscales()?))).collect();
    let times: HashMap<&str, i64> = walk.walk.asks.iter().flat_map(|ask| &ask.takes).filter_map(|take| Some((take.key.as_str(), take.created_at_ms?))).collect();
    let mut list = |asset: &str, id: &str| {
        if listed.insert(id.to_owned()) {
            let pending = sent.get(id);
            let number = pending.map(|pending| pending.version.number).filter(|number| *number > 0).or_else(|| numbers.get(id).copied());
            let created_at_ms = pending
                .and_then(|pending| pending.version.created_at_ms.or_else(|| pending.take.as_ref()?.created_at_ms))
                .or_else(|| times.get(id).copied());
            let turn = match pending {
                Some(pending) => chat::asked(&pending.version).map(|asked| (asked, pending.version.turn.as_ref().and_then(|turn| turn.after.clone()))),
                None => queued.get(id).cloned(),
            };
            let (asked, after) = turn.map_or((None, None), |(asked, after)| (Some(asked), after));
            let character_look = pending
                .and_then(|pending| pending.take.as_ref()?.character_look.clone())
                .or_else(|| look_by_key.get(id).map(|look| (*look).to_owned()));
            takes.entry(name_key(asset)).or_default().push(TakeNow {
                id: id.to_owned(),
                number: number.filter(|number| *number > 0),
                created_at_ms,
                queued: pending.is_none(),
                run: pending.map(|pending| pending.run).filter(|run| *run > 0),
                asked: asked.map(chat::shown),
                after,
                character_look,
                with: pending.and_then(|pending| pending.take.as_ref()?.with.clone()).or_else(|| withs.get(id).map(|with| (*with).clone())),
                draft: pending.and_then(|pending| Some(pending.take.as_ref()?.draft.as_ref()?.id.clone())).or_else(|| drafts.get(id).map(|draft| (*draft).to_owned())),
                why: held(id),
                summing: sums.of(id),
                summary: pending.and_then(|pending| chat::summary(&pending.version)),
                upscale_of: pending.and_then(|pending| pending.version.upscale_of.as_ref()).map(|of| of.take.clone()).or_else(|| upscales.get(id).map(|of| (*of).to_owned())),
            });
        }
    };
    {
        let open: Vec<(String, String)> = {
            let walker = project.walker.lock().expect("walker lock");
            walker.graph.open_jobs().into_iter().map(|id| &walker.graph.jobs[id]).map(|job| (job.asset.clone(), job.key.clone())).collect()
        };
        open.iter().for_each(|(asset, key)| list(asset, key));
    }
    walk.walk.asks.iter().flat_map(|ask| &ask.takes).for_each(|take| list(&take.asset, &take.key));
    walk.pending.iter().for_each(|(key, pending)| list(&pending.asset, pending.job_of(key)));
    takes
}

/// What each take of a chat not sent yet asks, by its id, as its render's snapshot says it, and the answer it goes on from.
fn questions(project: &Project, walk: &folder::WalkFile) -> HashMap<String, (api::calcifer::project::Question, Option<String>)> {
    let mut asked = HashMap::new();
    let takes: Vec<(&Ask, &Take)> = walk.walk.asks.iter().flat_map(|ask| ask.takes.iter().filter(|take| take.chat.is_some()).map(move |take| (ask, take))).collect();
    if takes.is_empty() {
        return asked;
    }
    let Ok(lock) = project.folder.lock() else { return asked };
    for (ask, take) in takes {
        let (Some(next), Some(doc)) = (&take.chat, project.read_for(ask)) else { continue };
        let Some(i) = doc.find(&take.asset) else { continue };
        let words = doc.authoring_fields(i).get(&next.field).and_then(Value::as_str).unwrap_or_default().to_owned();
        asked.insert(take.key.clone(), (chat::question(&doc, &lock, words, next), next.after.clone()));
    }
    asked
}

/// Asset `i` as `GET /v1/projects/{id}` lists it.
fn row(reading: &Reading, i: usize) -> (Row, Vec<binder::Broken>) {
    let Reading { doc, folder, lock, stand, known } = *reading;
    let (asset, standing) = (&doc.assets[i], &stand[i]);
    let noun = noun(doc, lock, i);
    let held = lock.asset(&asset.name);
    let files = standing.files.clone().unwrap_or_default();
    let gone: Vec<&str> = (files.values())
        .filter(|sha256| lock.files.get(*sha256).is_none_or(|file| folder.missing(file)))
        .map(|sha256| folder::prefix_of(sha256))
        .collect();
    let status = match &standing.state {
        _ if !gone.is_empty() => format!("{} isn't on this computer; open the project in the browser to download it", gone.join(", ")),
        Stand::Pinned { version: None } => "approved".into(),
        Stand::Pinned { version: Some(version) } => format!("approved {noun} {version}"),
        Stand::Current(version) => format!("{noun} {version}"),
        Stand::Words => "text only".into(),
        Stand::Missing if asset.hollow => "nothing to make".into(),
        Stand::Missing => format!("no {noun} yet"),
    };
    let made = standing.version().and_then(|number| held?.version(number));
    let main = folder::main_of(&files).and_then(|sha256| lock.files.get(sha256));
    let measured = |number: fn(&folder::File) -> u64| main.map(number).filter(|&number| number > 0);
    let (absent, machine) = main.map_or((false, None), whereabouts);
    let failure = held.and_then(|held| held.failed.as_ref()).map(|failed| failed.error.clone());
    let row_standing = match &standing.state {
        Stand::Missing => RowStanding::Missing,
        _ => RowStanding::Current,
    };
    let (unused, broken) = judged_of(reading, i);
    let mut missing = tags_now(doc, known, i).map_or_else(|| doc.versions_missing(i, lock), |tags| doc.missing_names(i, tags, lock));
    if known.get(&doc.target(i)).and_then(|heard| heard.callable.as_ref()).is_some_and(binder::asks_for_words) {
        missing.retain(|mention| doc.was_named(mention, lock));
    }
    let row = Row {
        name: asset.name.clone(),
        id: asset.id.clone(),
        standing: row_standing,
        making: vec![],
        takes: vec![],
        kind: asset.kind.clone(),
        noun: noun.into(),
        tool: doc.makes(i).then(|| asset.named().to_owned()),
        runs: asset.box_runs(),
        versions: held.map_or(0, |held| held.versions.len() as u32),
        last_number: held.map_or(0, folder::Asset::last_number),
        prefixes: (held.into_iter().flat_map(|held| &held.versions))
            .filter_map(|version| {
                let prefix = match version.main() {
                    Some(sha256) => folder::prefix_of(sha256).to_owned(),
                    None if version.is_failed() => String::new(),
                    None => return None,
                };
                Some(VersionPrefix {
                    number: version.number,
                    id: version.id.clone(),
                    created_at_ms: version.created_at_ms,
                    prefix,
                    pickup: version.pickup.clone(),
                    asked: chat::asked(version).map(chat::shown),
                    after: version.turn.as_ref().and_then(|turn| turn.after.clone()),
                    summary: chat::summary(version),
                    unsummed: version.turn.as_ref().and_then(|turn| turn.unsummed.as_ref()).filter(|failed| !failed.stopped).map(|failed| failed.why.clone()),
                    slow: held.is_some_and(|held| chat::slow(held, version)),
                    short_of_ram: version.turn.as_ref().and_then(|turn| turn.room).is_some_and(|room| room.short_of_ram),
                    calls: version.turn.as_ref().map(chat::Turn::called).unwrap_or_default(),
                    ended: version.turn.as_ref().map(|turn| turn.ended.clone()).unwrap_or_default(),
                    stopped: version.turn.iter().flat_map(|turn| &turn.stopped).flat_map(|made| &made.takes).cloned().collect(),
                    latents: version.files.get("latents").and_then(|sha256| lock.files.get(sha256)).filter(|file| file.stays()).map(|file| file.machine.clone()),
                    execution_ms: (version.execution_ms > 0).then_some(version.execution_ms),
                    run: version.run,
                    main: main_file(folder, lock, version),
                    character_look: character_look_of(asset, version),
                    with: version.with.clone(),
                    upscales: held.map(|held| upscales::listed(folder, lock, held, version)).unwrap_or_default(),
                    upscaling: vec![],
                    upscale_failed: held.and_then(|held| held.upscales_failed.get(&version.id).cloned()),
                    face: character_face(folder, lock, asset, version),
                    said: version.warnings.iter().map(|line| line.strip_prefix(&format!("{}: ", asset.name)).unwrap_or(line).to_owned()).collect(),
                    aspect_ratio: version.fields.as_ref().and_then(|fields| fields.get("aspect_ratio")?.as_str()).map(str::to_owned),
                    from: cut_from(lock, version),
                    without: version.without.iter().map(folder::Without::said).collect(),
                    timeline: (!version.clips.is_empty()).then(|| {
                        let files = |name: &str| {
                            let cut = version.clips.iter().find(|clip| clip.sha256.is_some() && graph::mentions(&clip.clip).first().is_some_and(|mention| name_key(mention) == name_key(name)));
                            let why = || version.without.iter().find(|left| name_key(&left.piece) == name_key(name)).map_or_else(|| "no longer in the project".to_owned(), |left| left.why.clone());
                            cut.and_then(|clip| Some(Files::from([("file".to_owned(), clip.sha256.clone()?)]))).ok_or_else(why)
                        };
                        tools::timeline_now(version.clips.clone(), version.fps, version.fields.as_ref().unwrap_or(&Map::new()), files, lock)
                    }),
                    failure: version.failure.clone(),
                })
            })
            .collect(),
        will_make: video_timeline::will_make(doc, lock, stand, i),
        films: video_timeline::films_shown(doc, lock, stand, i).into_iter().filter_map(|(film, plays, suits)| {
            let of = film.of_shot.as_ref()?;
            Some(api::calcifer::project::ShotFilm {
                id: film.id.clone(),
                shot: of.shot.clone(),
                number: folder::shown(film.number),
                plays,
                suits,
                offset: of.offset,
                holds: of.holds,
                frames: of.frames,
                seed: film.seed,
                created_at_ms: film.created_at_ms,
                execution_ms: (film.execution_ms > 0).then_some(film.execution_ms),
                run: film.run,
                main: main_file(folder, lock, &film),
            })
        }).collect(),
        version: standing.version(),
        approved: asset.pin.as_ref().and(standing.version()),
        pinned: asset.pin.is_some(),
        starred: asset.starred,
        work: vec![],
        sums: vec![],
        messages: vec![],
        inputs: standing.inputs.clone(),
        basis: standing.basis.clone(),
        full: None,
        path: main_path(lock, &files),
        files: listed(lock, &files),
        sha256: main.map(|file| file.sha256.clone()),
        field: main.map(|file| file.field().to_owned()),
        width: measured(|file| file.width),
        height: measured(|file| file.height),
        display_aspect: main.and_then(|file| file.display_aspect),
        duration_ms: measured(folder::File::lasts_ms),
        alpha: main.is_some_and(|file| file.alpha > 0.0),
        absent,
        machine,
        made_by: made.map(|made| made.tool.clone().unwrap_or_else(|| doc.target(i))).filter(|made_by| !made_by.is_empty()),
        status,
        reads: doc.reads_of(i, &standing.reads),
        unused,
        chosen: chosen_of(reading, i),
        fields: doc.flat_fields(i),
        etag: None,
        failure,
        missing,
        timeline: (doc.tool(i) == Some(Tool::Cut)).then(|| {
            let files = |name: &str| {
                let read = standing.reads.iter().find(|read| name_key(&read.name) == name_key(name));
                let why = || if doc.find(name).is_some() { "no version yet" } else { "no longer in the project" }.to_owned();
                read.map(|read| read.files.clone()).ok_or_else(why)
            };
            tools::timeline_now(tools::clips(&asset.inputs, &standing.reads), Canvas::of(&asset.inputs, &mut vec![]).fps, &asset.inputs, files, lock)
        }),
        rendering: None,
        unseen: vec![],
        drafts: None,
        enhancing: None,
        director: None,
        assistant: false,
    };
    (row, broken)
}

/// The assets the lock keeps files of that the project no longer names, deleted boxes whose undo window hasn't ended among them, each
/// with the one new asset of its kind with no versions, if there is exactly one: what a rename left. Each file's bytes count
/// once, and only if nothing else names it.
fn orphans(doc: &Doc, folder: &Folder, lock: &Lock) -> Vec<Orphan> {
    let kept = kept_files(doc, lock);
    let empty = |kind: &str| -> Vec<&str> {
        (0..doc.assets.len())
            .filter(|&i| doc.makes(i) && doc.assets[i].kind == kind && lock.asset(&doc.assets[i].name).is_none_or(|held| !held.has_succeeded()))
            .map(|i| doc.assets[i].name.as_str())
            .collect()
    };
    let mut counted = BTreeSet::new();
    let now = now_ms();
    (lock.assets.iter())
        .filter(|(key, held)| doc.find(key).is_none() && held.holds() && !held.lapsed(now))
        .map(|(key, held)| {
            let freed: Vec<&String> = held.files().filter(|sha256| !kept.contains(*sha256) && counted.insert((*sha256).clone())).collect();
            Orphan {
                name: if held.name.is_empty() { key.clone() } else { held.name.clone() },
                kind: held.kind.clone(),
                versions: (held.own_takes().count() + held.unread.len()) as u32,
                bytes: freed.iter().map(|sha256| folder.size(lock, sha256)).sum(),
                renamed_to: match empty(&held.kind).as_slice() {
                    [only] => Some((*only).to_owned()),
                    _ => None,
                },
            }
        })
        .collect()
}

/// Every file something the file names uses: its assets' versions, what is on its way, and its file pins.
fn kept_files(doc: &Doc, lock: &Lock) -> BTreeSet<String> {
    let mut kept: BTreeSet<String> = lock.named(|key| doc.find(key).is_some()).into_iter().map(str::to_owned).collect();
    kept.extend(doc.assets.iter().filter_map(|asset| asset.pin.clone()));
    media_refs::retain(doc, lock, &mut kept);
    let clips = lock.assets.iter().filter(|(key, _)| doc.find(key).is_some()).flat_map(|(_, held)| &held.versions).flat_map(|version| &version.clips);
    kept.extend(clips.filter_map(|clip| clip.sha256.clone()));
    for (key, numbers) in doc.versions_named() {
        let read = lock.rows_of(&key).flat_map(|(_, held)| held.on_record()).filter(|version| numbers.contains(&version.number));
        kept.extend(read.flat_map(folder::Version::kept).cloned());
        let unread = lock.rows_of(&key).flat_map(|(_, held)| &held.unread).filter(|version| numbers.contains(&version.number));
        kept.extend(unread.flat_map(|version| &version.hashes).cloned());
    }
    kept
}

/// What's unread of the walk. Refused while a run that only that may know of is going, or its file has yet to land.
fn kept_landed(api: &Api, project: &Project) -> Result<Vec<Value>, Refusal> {
    let walk = project.folder.walk_now().map_err(Refusal)?;
    if walk.unread.is_empty() { return Ok(vec![]); }
    let store = api.calcifer.project_store(&project.id)?;
    // In this order: a run owes its files here before it settles.
    let going = store.unsettled()?.into_iter().chain(store.exports_owed()?.into_iter().map(|(id, _)| id));
    for id in going.filter(|id| project.folder.take_run(id)) {
        let Some(run) = store.run(id.as_str())? else { continue };
        if walk.walk.runs.contains_key(&run.number) || walk.pending.values().any(|pending| pending.run == run.number) { continue; }
        let run = api::calcifer::project::run_label(&project.key(), run.number);
        let said = format!("Run {run} started before Cozy lost its record of what was rendering, and what it makes isn't here yet. Wait for it to finish, or cancel it.");
        return Err(Refusal(Error::new(Kind::Conflict, "project_busy", said).next(format!("cozy run watch {run}"))));
    }
    Ok(walk.unread.clone())
}

/// `DELETE /v1/projects/{id}/warnings/{warning}`: its person has seen it. No file goes with it.
async fn dismiss(State(api): State<Arc<Api>>, Path((id, warning)): Path<(String, String)>) -> Result<Json<Value>, Refusal> {
    let project = api.projects.get(&api, &id)?;
    if warning != folder::UNREAD {
        return Err(Refusal(Error::new(Kind::NotFound, "warning_unknown", "This project has no such warning to dismiss.")));
    }
    blocking(|| {
        let landed = kept_landed(&api, &project)?;
        project.folder.dismiss_unread(&landed).map_err(Refusal)
    })?;
    Ok(Json(json!({})))
}

/// `POST /v1/projects/{id}/reclaim`: what it would free: orphans' versions, and any file nothing else names. `yes`, which frees it, is refused
/// for now (`leftovers::deletes_none`). What a run left in `.runs/` that `files/` doesn't hold stays, listed. Never automatic.
async fn reclaim(
    State(api): State<Arc<Api>>,
    Path(id): Path<String>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<Reclaimed>, Refusal> {
    let asked: Reclaim = parse(&body?)?;
    let project = api.projects.get(&api, &id)?;
    // So nothing below for `yes` is reached until a project can tell a file that was let go of from one that was lost (cl-1841).
    if asked.yes {
        return Err(leftovers::deletes_none());
    }
    let id = project.id.clone();
    // Run via `block_in_place` (not `spawn_blocking`) so `keyed::CLAIM` and `history::EDITING`
    // task-locals remain active throughout `folder.act()` and `keyed::answering(...)`.
    let reclaimed = blocking(|| -> Result<Reclaimed, Refusal> {
        let folder = &project.folder;
        let filter = crate::store::RunFilter {
            status: None,
            target: None,
            machine: None,
            out_dir: Some(landing(&folder.dir).to_string_lossy().into_owned()),
            before: None,
            limit: 100,
        };
        let (rows, ..) = api
            .calcifer
            .project_store(&project.id)
            .and_then(|store| store.runs(&filter))
            .map_err(Refusal::from)?;
        let going = rows.iter().any(|row| row.state != crate::store::State::Settled);
        let busy = || {
            let said = "The project is still rendering. Free up space once its renders finish.";
            Refusal(Error::new(Kind::Conflict, "project_busy", said).next("cozy status"))
        };
        if asked.yes && (going || *project.walking.lock().expect("walking lock")) {
            return Err(busy());
        }
        if asked.yes { kept_landed(&api, &project)?; }
        if !asked.yes {
            let _collecting = folder.collecting();
            let (doc, lock) = (Doc::load(folder).map_err(Refusal)?, folder.lock().map_err(Refusal)?);
            let (orphans, kept) = (orphans(&doc, folder, &lock), kept_files(&doc, &lock));
            let lost = folder.history_lost(&lock, &kept);
            let recorded = lock.recorded();
            let ((files, bytes, unrecorded, unheld), _) = folder.plan_sweep(&kept, &recorded, false).map_err(Refusal)?;
            let next = (lost.is_none() && (files > unrecorded || !orphans.is_empty()))
                .then(|| "cozy open".to_owned())
                .into_iter()
                .collect();
            return Ok(Reclaimed { orphans, files, bytes, unrecorded, deleted: false, next, lost, unheld });
        }
        // Hold `collecting` across the entire transaction and post-commit unlinks so concurrent keepers cannot race.
        let _collecting = folder.collecting();
        let (reclaimed, films, plan) = folder
            .act(|| {
                let (doc, lock) = (Doc::load(folder)?, folder.lock()?);
                if !lock.walk.asks.is_empty() || !lock.pending.is_empty() {
                    return Err(busy().0);
                }
                let (orphans, kept) = (orphans(&doc, folder, &lock), kept_files(&doc, &lock));
                let lost = folder.history_lost(&lock, &kept);
                let recorded = lock.recorded();
                if let Some(why) = &lost {
                    let remedy = format!("Restore {} from a backup, or delete the files you don't want from files/ yourself.", db::DB);
                    return Err(Error::new(Kind::Conflict, "project_history_lost", why.clone()).remedy(remedy).next("cozy status"));
                }
                // Orphaned cut films at the root, unlinked strictly after SQLite commits.
                let films: Vec<String> = lock
                    .assets
                    .iter()
                    .filter(|(key, _)| doc.find(key).is_none())
                    .map(|(_, held)| held)
                    .filter(|held| held.versions.iter().any(|version| !version.clips.is_empty()))
                    .map(|held| cut_name(&held.name))
                    .collect();
                // What a text names by number stays, on any row.
                let named = doc.versions_named();
                let row_named: BTreeMap<String, BTreeSet<u32>> = named
                    .iter()
                    .flat_map(|(key, numbers)| lock.rows_of(key).map(move |(row, _)| (row.clone(), numbers.clone())))
                    .collect();
                let ((files, bytes, unrecorded, unheld), plan) = folder.plan_sweep(&kept, &recorded, true)?;
                folder.update_lock(|lock| {
                    lock.assets.retain(|key, _| doc.find(key).is_some() || row_named.contains_key(key));
                    for (key, held) in &mut lock.assets {
                        match row_named.get(key).filter(|_| doc.find(key).is_none()) {
                            Some(numbers) => held.keep_only(numbers),
                            None => held.clear_discarded(row_named.get(key)),
                        }
                    }
                    lock.files.retain(|sha256, _| kept.contains(sha256));
                    lock.runs.retain(|row| kept.contains(&row.sha256));
                })?;
                canvas::prune(folder, &id, |name| doc.find(name).is_some())?;
                let reclaimed = Reclaimed { orphans, files, bytes, unrecorded, deleted: true, next: vec![], lost, unheld };
                keyed::answering(StatusCode::OK, &reclaimed);
                Ok((reclaimed, films, plan))
            })
            .map_err(Refusal)?;
        // SQLite committed cleanly: now execute disk removals while still holding `_collecting`.
        folder.apply_sweep(&plan);
        for name in &films {
            let mut comps = FsPath::new(name).components();
            if !matches!(comps.next(), Some(std::path::Component::Normal(_))) || comps.next().is_some() {
                continue;
            }
            for film in [folder.dir.join(name), folder.dir.join(FsPath::new(name).with_extension("otio"))] {
                if std::fs::symlink_metadata(&film).is_ok_and(|meta| meta.file_type().is_file()) {
                    let _ = std::fs::remove_file(film);
                }
            }
        }
        Ok(reclaimed)
    })?;
    Ok(Json(reclaimed))
}

/// Renames asset `from` to `to`, at once, whatever is going, and nothing else about it changes: the lock's row and all it keeps, its pin and what is pending or owed of
/// it, what renders going say of it, its row on the canvas, and its box's name and every `<from>`, unless the project has moved to `to` already. A name is no input, so
/// what stood on the text that said `from` stands on the text that says `to`. The lock goes before the text, and the old name finds its row until the text says so: a read
/// between is never of an empty box. Nothing on disk moves.
async fn rename(
    State(api): State<Arc<Api>>,
    Path(id): Path<String>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<Renamed>, Refusal> {
    let asked: Rename = parse(&body?)?;
    let project = api.projects.get(&api, &id)?;
    let id = project.id.clone();
    rename_now(&project, &id, asked).map(Json)
}

/// `PUT /v1/projects/{id}/machines` (cl-873): the machines its runs go to, each by its name or rental id as `cozy machine ls` lists it;
/// none: any machine. One ending stays: a run none of them can take says why. Every reader of the project hears it.
async fn machines(
    State(api): State<Arc<Api>>,
    Path(id): Path<String>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<ProjectMachines>, Refusal> {
    let asked: ProjectMachines = parse(&body?)?;
    let project = api.projects.get(&api, &id)?;
    let mut kept: Vec<String> = vec![];
    for written in asked.machines.iter().filter(|name| !name.trim().is_empty()) {
        let name = match On::from(written.clone()) {
            On::Machine(name) if name == "local" => {
                api::calcifer::local_usable(&name).map_err(Refusal)?;
                name
            }
            On::Machine(name) => api.machines.named_now(&name).await.map_err(Refusal)?.name,
            other => {
                let said = format!("{other} isn't a machine. Name the machines this project renders on, or leave the list empty to use any.");
                return Err(Refusal(Error::new(Kind::Usage, "project_machines", said).next("cozy machine ls")));
            }
        };
        if !kept.contains(&name) {
            kept.push(name);
        }
    }
    let on: Vec<On> = kept.iter().cloned().map(On::Machine).collect();
    let said = match kept.is_empty() {
        true => vec![],
        false => placement::candidates(&api, &placement::Work::named(Some(&project.id), &on)).map_or_else(|e| vec![e.into_message()], |placed| placed.warnings),
    };
    let answer = ProjectMachines { machines: kept, said };
    // Its answer is kept with it, in its transaction (cl-885).
    project.folder.act(|| {
        project.folder.set_machines(&answer.machines)?;
        keyed::answering(StatusCode::OK, &answer);
        Ok(())
    }).map_err(Refusal)?;
    crate::events::project_settled(&project.folder.dir);
    // What waits in the queue for a machine may have one now.
    api.machines.placing.notify_one();
    Ok(Json(answer))
}

/// `PUT /v1/projects/{id}/appearance` (cl-1097): how the page looks with it open; none, as everywhere. No history step: every reader
/// hears it, as for its machines.
async fn appearance(
    State(api): State<Arc<Api>>,
    Path(id): Path<String>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<ProjectAppearance>, Refusal> {
    let asked: ProjectAppearance = parse(&body?)?;
    if let Some(Err(why)) = asked.appearance.as_ref().map(api::calcifer::Appearance::check) {
        return Err(Refusal(Error::new(Kind::Usage, "appearance_invalid", why)));
    }
    let project = api.projects.get(&api, &id)?;
    project.folder.act(|| {
        project.folder.set_appearance(asked.appearance.as_ref())?;
        keyed::answering(StatusCode::OK, &asked);
        Ok(())
    }).map_err(Refusal)?;
    crate::events::project_settled(&project.folder.dir);
    Ok(Json(asked))
}

/// What a project's folder may be called (cl-1097): a name the folder beside it takes, never a path, nor one of Cozy's own.
fn folder_named(name: &str) -> Result<&str, Error> {
    let name = name.trim();
    let bad = |why: &str| Err(Error::new(Kind::Usage, "project_name", format!("{why}. Pick another name.")));
    if name.is_empty() { return bad("A project needs a name"); }
    if name.contains(['/', '\\', '\0']) { return bad("A project's name can't have / or \\ in it"); }
    if matches!(name, "." | "..") || name.starts_with(".cozy-") { return bad(&format!("{name} is a name Cozy keeps for itself")); }
    if name.len() > 255 { return bad("That name is too long"); }
    Ok(name)
}

/// `PUT /v1/projects/{id}/name` (cl-1097): the project called `name`. A project's name is its folder's (the index lists each by its
/// folder, and a locked one has no other), so its folder is renamed where it is; its project.db takes the name as it opens next. Locked,
/// it's renamed with no secret; unlocked and encrypted, it locks first. Every page hears the index change.
async fn name(State(api): State<Arc<Api>>, Path(named): Path<String>, body: Result<Bytes, BytesRejection>) -> Result<Json<ProjectMoved>, Refusal> {
    let asked: ProjectName = parse(&body?)?;
    let wanted = folder_named(&asked.name).map_err(Refusal)?.to_owned();
    let root = vault::location(&api, &named).map_err(Refusal)?;
    let id = vault::project_id(&root).or_else(|| vault::plain_project_id(&root)).unwrap_or_else(|| project_id(&root));
    let next = root.with_file_name(&wanted);
    if next == root {
        return Ok(Json(ProjectMoved { id, name: wanted, path: root, trashed: None, kept: vec![] }));
    }
    // Another folder there is never taken: case alone differing is the same name on most disks, and that's this folder.
    if std::fs::symlink_metadata(&next).is_ok() && !next.to_string_lossy().eq_ignore_ascii_case(&root.to_string_lossy()) {
        let said = format!("There's already a folder called {wanted} beside this project's. Pick another name.");
        return Err(Refusal(Error::new(Kind::Conflict, "project_name_taken", said)));
    }
    let streams = crate::events::showing(&id);
    tokio::task::block_in_place(|| vault::relocate(&api, &root, &vault::Relocation::Rename(next.clone()))).map_err(Refusal)?;
    // A plain one opens again at once, which keeps its new name in its project.db, and what showed it shows it again.
    if !vault::encrypted(&next) {
        crate::events::show_again(&api, &streams, &id);
        match api.projects.get(&api, &id) {
            Ok(project) => crate::events::project_settled(&project.folder.dir),
            Err(e) => crate::private_io::warn_of(&next, &format!("it opens later under its new name ({})", e.0.code), || e.0.message.clone()),
        }
    }
    crate::events::projects_changed();
    Ok(Json(ProjectMoved { id, name: wanted, path: next, trashed: None, kept: vec![] }))
}

/// `DELETE /v1/projects/{id}` (cl-1097): its folder moved to the OS trash, whole, never deleted: what's in it, encrypted or not, isn't
/// read, so a locked project needs no secret. Its runs are canceled, it leaves the index as a folder found gone does, and every page
/// hears it gone.
async fn delete_project(State(api): State<Arc<Api>>, Path(named): Path<String>) -> Result<Json<ProjectMoved>, Refusal> {
    let root = vault::location(&api, &named).map_err(Refusal)?;
    let id = vault::project_id(&root).or_else(|| vault::plain_project_id(&root)).unwrap_or_else(|| project_id(&root));
    let kept = vault::copies_left_by_deleting(&root);
    let trashed = tokio::task::block_in_place(|| vault::relocate(&api, &root, &vault::Relocation::Trash)).map_err(Refusal)?;
    // The index lets it go as for any folder gone: its row, its routes, and the local machine's records of it.
    indexed(&api).map_err(Refusal)?;
    crate::events::project_deleted(&id, &root);
    crate::events::projects_changed();
    Ok(Json(ProjectMoved { id, name: folder_name(&root), path: root, trashed, kept }))
}

/// `DELETE /v1/projects/{id}/listing`: a project that isn't reachable is taken off the list. Its folder isn't touched: opened again from
/// it, the project is back. One that is reachable stays listed.
async fn unlist(State(api): State<Arc<Api>>, Path(named): Path<String>) -> Result<Json<ProjectMoved>, Refusal> {
    let entry = listed_as(&api, named.trim()).map_err(Refusal)?;
    let back = || Refusal(Error::new(Kind::Conflict, "project_reachable", format!("{} is reachable again, so it stays on the list.", entry.name)));
    if !entry.away { return Err(back()); }
    if !let_go(&api, &[(entry.id.clone(), entry.path.clone())]).map_err(Refusal)? { return Err(back()); }
    crate::events::project_deleted(&entry.id, &entry.path);
    crate::events::projects_changed();
    Ok(Json(ProjectMoved { id: entry.id, name: entry.name, path: entry.path, trashed: None, kept: vec![] }))
}

/// Asset `from` called `to`, as `POST rename` has it, in one transaction.
fn rename_now(project: &Arc<Project>, id: &str, asked: Rename) -> Result<Renamed, Refusal> {
    // Under `walking`, as a walk's end is: it is over, or it follows this. Taken before the transaction, as every writer takes it.
    // The gate, then `walking`, then the writer: its read first, so the writes under `walking` are granted beside it and never queue.
    let _read = vault::read_gate_blocking(&project.root).map_err(Refusal)?;
    let walking = project.walking.lock().expect("walking lock");
    let done = renamed_under(project, id, asked, *walking);
    drop(walking);
    done
}

/// `rename_now` with `walking` held by the caller, whose walk `follows` is going.
fn renamed_under(project: &Arc<Project>, id: &str, asked: Rename, follows: bool) -> Result<Renamed, Refusal> {
    format::named(&asked.to).map_err(Refusal)?;
    let folder = &project.folder;
    let done = folder.act(|| {
        let refuse = |kind, code, said: String| Error::new(kind, code, said);
        let written = folder.written()?;
        let lock = folder.lock()?;
        let was = Doc::of(folder, &written, &lock)?;
        let same = name_key(&asked.to) == name_key(&asked.from);
        if was.find(&asked.to).is_none() && !same {
            format::new_name(&asked.to)?;
        }
        if was.find(&asked.from).is_some_and(|i| was.assets[i].text.is_some()) {
            format::refuse_tag(&lock, &asked.to)?;
        }
        let free = was.find(&asked.to).is_none() || same;
        let writes = was.find(&asked.from).is_some() && free;
        let said = match writes {
            true => {
                let mut said = written.clone();
                said.renamed(&asked.from, &asked.to)?;
                said
            }
            false => written,
        };
        let doc = if writes { Doc::of(folder, &said, &lock)? } else { was };
        let Some(i) = doc.find(&asked.to) else {
            return Err(refuse(Kind::NotFound, "asset_unknown", format!("There's no box called {} in this project.", asked.to)));
        };
        let mut back = lock.clone();
        back.untombstone(&asked.from);
        let old = back.asset(&asked.from).filter(|held| held.has_versions());
        if old.is_none() && !free && doc.find(&asked.from).is_some() {
            return Err(refuse(Kind::Conflict, "rename_taken", format!("There's already a box called {} in this project.", asked.to)));
        }
        if old.is_none() && !free && canvas::row(folder, &asked.from)?.is_none() {
            let said = format!("This project has no versions of {}.", asked.from);
            return Err(Error::new(Kind::NotFound, "asset_unknown", said).next("cozy status"));
        }
        let to = doc.assets[i].name.clone();
        if old.is_some() && !same && lock.asset(&to).is_some_and(|held| held.has_versions()) {
            return Err(refuse(Kind::Conflict, "rename_taken", format!("{to} already has versions of its own.")));
        }
        let (from, versions) = (asked.from.clone(), old.map_or(0, |old| old.versions.len() as u32));
        let from_key = name_key(&from);
        let has_lock_row = back.assets.contains_key(&from_key)
            || lock.pending.values().any(|pending| name_key(&pending.asset) == from_key)
            || !lock.walk.works.is_empty()
            || !lock.walk.open.is_empty()
            || !lock.walk.sums.is_empty()
            || !lock.walk.messages.is_empty();
        let saved_reads = lock.assets.values().flat_map(|held| held.on_record())
            .chain(lock.pending.values().map(|pending| &pending.version)).filter_map(|version| version.fields.as_ref())
            .any(|fields| fields.iter().any(|(key, value)| key != format::ENHANCED
                && graph::mentions_in(value).iter().any(|name| graph::mention_moved(name, &from, &to).is_some())));
        let stamps = restamps(folder, &doc, &back, &from, &to, &said);
        canvas::moved(folder, id, &from, &to)?;
        if follows || old.is_some() || has_lock_row || !stamps.is_empty() || saved_reads {
            folder.update_lock(|lock| {
                renamed(lock, &from, &to);
                if follows {
                    lock.called(&from, &to);
                }
                stamps.iter().for_each(|stamp| stamp.written(lock));
            })?;
        }
        if writes {
            folder.edit(|written| written.renamed(&from, &to))?;
        }
        match follows {
            true => {
                project.rename_walk(&from, &to)?;
                // Woken before this commits, it would find no box of the new name, and take it for deleted.
                let project = project.clone();
                folder.then(move |_| project.asked.notify_one());
            }
            false => {
                // What the project still owes is made once a walk goes again, by the names of then (cl-1833).
                if !folder.walk_now()?.walk.asks.is_empty() { project.rename_walk(&from, &to)?; }
                folder.update_lock(|lock| lock.walk.renames.retain(|(was, _)| name_key(was) != name_key(&from)))?;
            }
        }
        if doc.tool(i) == Some(Tool::Cut) {
            let (dir, from, to) = (folder.dir.clone(), from.clone(), to.clone());
            folder.then(move |_| film_renamed(&Folder::at(&dir), &from, &to));
        }
        history::renamed(folder, &from, &to);
        let renamed = Renamed { from, to, versions };
        // Its answer is kept with it, in its transaction (cl-885): an undo that renames back says its own after.
        keyed::answering(StatusCode::OK, &renamed);
        Ok(renamed)
    });
    done.map_err(Refusal)
}

/// One asset's key moved by a rename, its inputs the same: what stood on `was` stands on `is`.
struct Restamp {
    key: String,
    was: String,
    is: String,
    /// The version that was its state, on whatever key.
    stood: Option<u32>,
}

impl Restamp {
    fn written(&self, lock: &mut Lock) {
        lock.pending.values_mut().filter(|pending| name_key(&pending.asset) == self.key && pending.version.inputs == self.was).for_each(|pending| pending.version.inputs.clone_from(&self.is));
        let Some(held) = lock.assets.get_mut(&self.key) else { return };
        held.tried.iter_mut().filter(|tried| tried.inputs == self.was).for_each(|tried| tried.inputs.clone_from(&self.is));
        held.failed.iter_mut().filter(|failed| failed.inputs.as_ref() == Some(&self.was)).for_each(|failed| failed.inputs = Some(self.is.clone()));
        let stood = |version: &Version| version.inputs == self.was || Some(version.number) == self.stood;
        held.versions.iter_mut().chain(&mut held.discarded).filter(|version| stood(version)).for_each(|version| version.inputs.clone_from(&self.is));
    }
}

/// What renaming `from` to `to` moves of each key, `doc` being `written`, which says `to`, and `lock` what stands of `from`. It's read from that
/// said back, the same whether this call renames it or an import did.
fn restamps(folder: &Folder, doc: &Doc, lock: &Lock, from: &str, to: &str, written: &written::Written) -> Vec<Restamp> {
    let mut back = written.clone();
    let then = back.renamed(to, from).and_then(|()| Doc::of(folder, &back, lock));
    let Ok(then) = then else { return vec![] };
    let mut after = lock.clone();
    renamed(&mut after, from, to);
    let (was, is) = (then.stand(lock), doc.stand(&after));
    let moved = |i: usize| {
        let name = &doc.assets[i].name;
        let j = then.find(if name_key(name) == name_key(to) { from } else { name })?;
        let (old, new) = (was[j].inputs.clone()?, is[i].inputs.clone()?);
        let stood = was[j].version();
        (old != new).then(|| Restamp { key: name_key(name), was: old, is: new, stood })
    };
    (0..doc.assets.len()).filter_map(moved).collect()
}

/// A cut's film and timeline at the root go by its new name. A file already there under it is someone's, and stays: the next walk sets it aside.
fn film_renamed(folder: &Folder, from: &str, to: &str) {
    let (from, to) = (folder.dir.join(cut_name(from)), folder.dir.join(cut_name(to)));
    for (from, to) in [(from.with_extension("otio"), to.with_extension("otio")), (from, to)] {
        if !to.exists()
            && let Err(error) = std::fs::rename(&from, &to)
            && error.kind() != std::io::ErrorKind::NotFound
        {
            crate::private_io::warn_of(&folder.dir, "a film keeps its old name", || format!("{}: {error}", from.display()));
        }
    }
}

/// The lock with asset `from` called `to`: its row, what is pending or owed of it, and what a cut's versions say of it.
pub(super) fn renamed(lock: &mut Lock, from: &str, to: &str) {
    lock.untombstone(from);
    let key = name_key(from);
    let move_pickup = |pickup: &mut api::calcifer::project::Pickup| pickup.take = written::text_renamed(&pickup.take, &|name| graph::mention_moved(name, from, to));
    let move_take = |take: &mut Take| {
        take.pickup.iter_mut().for_each(move_pickup);
        if name_key(&take.asset) == key {
            take.asset = to.into();
        }
    };
    let move_snapshot = |version: &mut Version| {
        if let Some(fields) = &mut version.fields {
            fields.iter_mut().for_each(|(key, value)| written::rename_field_mentions(key, value, &|name| graph::mention_moved(name, from, to)));
        }
        version.pickup.iter_mut().for_each(move_pickup);
    };
    for version in lock.assets.values_mut().flat_map(|held| held.versions.iter_mut().chain(&mut held.discarded).chain(&mut held.films)) {
        move_snapshot(version);
        for clip in &mut version.clips {
            if let Some(moved) = graph::mentions(&clip.clip).first().and_then(|name| graph::mention_moved(name, from, to)) {
                clip.clip = format!("<{moved}>");
            }
        }
        version.without.iter_mut().filter(|left| name_key(&left.piece) == key).for_each(|left| left.piece = to.to_owned());
    }
    if let Some(mut held) = lock.assets.remove(&key) {
        held.name = to.to_owned();
        lock.assets.insert(name_key(to), held);
    }
    for pending in lock.pending.values_mut() {
        move_snapshot(&mut pending.version);
        pending.take.iter_mut().for_each(|take| move_take(take));
        if name_key(&pending.asset) == key {
            pending.asset = to.into();
        }
    }
    for ask in &mut lock.walk.asks {
        ask.takes.iter_mut().for_each(move_take);
        if ask.sent.remove(&key) {
            ask.sent.insert(name_key(to));
        }
    }
    lock.walk.works.values_mut().for_each(|work| work.renamed(from, to));
    lock.walk.open.iter_mut().for_each(|open| open.renamed(from, to));
    lock.walk.sums.values_mut().filter(|sum| name_key(&sum.name) == key).for_each(|sum| to.clone_into(&mut sum.name));
    lock.walk.messages.iter_mut().for_each(|message| message.renamed(from, to));
    lock.walk.runs.values_mut().flatten().filter(|coming| name_key(&coming.name) == key).for_each(|coming| to.clone_into(&mut coming.name));
}

/// Adds what `Runs` asks to the project's walk, answered at once (`202`; `200` when its
/// `Idempotency-Key` asked it already); its board on `GET /v1/events` says how it goes.
async fn runs(
    State(api): State<Arc<Api>>,
    Path(id): Path<String>,
    body: Result<Bytes, BytesRejection>,
) -> Result<(StatusCode, Json<Asked>), Refusal> {
    let asked: Runs = parse(&body?)?;
    Ok((StatusCode::ACCEPTED, Json(render(&api, &id, asked).await?)))
}

/// `POST /v1/projects/{id}/render-quotes` (cl-1066): what a render of `Runs` on `new:<sku>` would rent, one rental for every job it would
/// send, and its price, as `cozy run --on new:<sku>`'s is quoted; `null` for one that sends nothing to a machine. Nothing is rented, kept or sent.
async fn render_quotes(
    State(api): State<Arc<Api>>,
    Path(id): Path<String>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<Option<RunQuote>>, Refusal> {
    let asked: Runs = parse(&body?)?;
    let gpus = asked.gpus;
    let plan = planned(&api, &id, asked, &Terms::default()).await?;
    let [On::New(sku)] = plan.ask.target.on.as_slice() else { return Ok(Json(None)) };
    if !plan.needs_machine(&api).await.map_err(Refusal)? {
        return Ok(Json(None));
    }
    let hub = &plan.ask.target.hub;
    api.machines.hubs.client(hub).map_err(Refusal)?;
    Ok(Json(Some(api.machines.rental_quote(hub, sku, gpus).await.map_err(Refusal)?)))
}

/// `asked` of project `id`: what `POST /v1/projects/{id}/runs` and a retry of a box's run (`retry`, cl-1085) add to its walk. On
/// `new:<sku>` at the price its asker agreed (`render_quotes`), the one rental for all it sends is kept with its ask, and its walk
/// orders it once the ask is committed (cl-1066): nothing is bought for a render that never begins.
async fn render(api: &Arc<Api>, id: &str, asked: Runs) -> Result<Asked, Refusal> {
    render_scoped(api, id, asked, Terms::default()).await
}

/// How a render is asked, past what it asks.
#[derive(Clone, Copy, Default)]
struct Terms<'a> {
    /// By a render action, answered with its receipt (`actions`).
    receipt: bool,
    /// Every box named must be there.
    whole: bool,
    /// A chat's, going on from an answer by what its calls did (`chat_work`), and whether a person let it.
    goes_on: Option<bool>,
    /// What a message's person was looking at.
    at: Option<&'a api::calcifer::project::LookedAt>,
    /// Written with its ask, in its transaction, or neither is.
    with: Option<&'a (dyn Fn(&Ask) -> Result<(), Error> + Send + Sync)>,
    /// Keeps what a keyed request that asked it answers, in that transaction: None, this render's own answer.
    says: Option<&'a (dyn Fn(&Asked) + Send + Sync)>,
}

/// Refuses a render whose person named machines that all are gone already: it's sent nowhere else unasked. One that goes later, with the
/// render waiting for it, is another thing (`Walk::live`).
fn named_is_there(api: &Api, on: &[On]) -> Result<(), Error> {
    let gone: Option<Vec<String>> = on.iter().map(|on| if let On::Machine(name) = on { api.machines.gone(name) } else { None }).collect();
    let Some(gone) = gone.filter(|gone| !gone.is_empty()) else { return Ok(()) };
    let why = gone.iter().map(|said| inner(said)).collect::<Vec<_>>().join("; ");
    Err(Error::new(Kind::Unavailable, "machines_unavailable", format!("{why}."))
        .remedy("Nothing was sent. Pick another machine, or name none to use any.")
        .next("cozy machine ls"))
}

async fn render_scoped(api: &Arc<Api>, id: &str, asked: Runs, how: Terms<'_>) -> Result<Asked, Refusal> {
    Box::pin(async move {
        let (agreed, gpus, names) = (asked.agreed, asked.gpus, asked.names.join(" "));
        let mut plan = planned(api, id, asked, &how).await?;
        if how.goes_on.is_none() && !plan.ask.target.any {
            named_is_there(api, &plan.ask.target.on).map_err(Refusal)?;
        }
        if let [On::New(sku)] = plan.ask.target.on.clone().as_slice() {
            if !plan.needs_machine(api).await.map_err(Refusal)? {
                // What sends nothing to a machine rents nothing, and is asked of no machine that could.
                plan.goes(vec![On::Machine("local".into())]);
            } else {
                let Some(agreed) = agreed else {
                    let said = "A render that rents a machine needs the price you agreed to.";
                    return Err(Refusal(Error::new(Kind::Usage, "quote_unagreed", said).next(format!("cozy render {names} --on {}", On::New(sku.clone())))));
                };
                let (order, display_name) = api.machines.render_order(&plan.ask.target.hub, sku, gpus, agreed).await;
                let message = format!(
                    "Renting {} for this render: it renders there once it's up.",
                    crate::rentals::cards_named(display_name.as_deref(), &order.sku, order.gpus)
                );
                plan.lines.push(Said { level: NoteLevel::Info, message, names: vec![] });
                plan.ask.order = Some(order);
            }
        }
        begin(api, plan, &how)
    }).await
}

/// The key render `ask` of project `project` orders its rental under (cl-1066): the same order across retries and restarts, digested so
/// Calcifer's own row of it names neither.
pub(super) fn order_key(project: &str, ask: &str) -> String {
    format!("render-{}", &hex::encode(Sha256::digest(format!("cozy rent\0{project}\0{ask}")))[..40])
}

/// What a render asks, planned as its walk would take it (`planned`): nothing kept or sent yet.
struct Plan {
    project: Arc<Project>,
    doc: Arc<Doc>,
    lock: Lock,
    snapshot: String,
    /// The digest of the project it was planned on: its ask's, but for a question of its own.
    stood: String,
    ask: Ask,
    /// Each take it asks was asked already by its id.
    resent: bool,
    /// A take going already may answer it (`Runs::join`).
    join: bool,
    lines: Vec<Said>,
}

impl Plan {
    /// Whether it sends anything to a machine, as its walk would plan it now (`Graph::add`, beside what the project's renders have
    /// going): what Calcifer makes itself (a cut) needs none. Refused when this build can't run something it sends.
    async fn needs_machine(&self, api: &Arc<Api>) -> Result<bool, Error> {
        let mut graph = self.project.walker.lock().expect("walker lock").graph.clone();
        let mut reading = AskedText::new(self.doc.clone());
        let made = graph.add(&self.ask.id, &mut Now { reading: &mut reading, lock: &self.lock }, &asked_of(&self.ask));
        let withs: BTreeSet<String> = (made.into_iter().map(|id| &graph.jobs[id]))
            .filter(|job| !matches!(job.kind, JobKind::Free))
            .map(|job| self.doc.target(job.node))
            .collect();
        let host = Host::new(api);
        let mut needs = false;
        for with in withs {
            needs |= api::calcifer::tool::is_auto(&with) || host.needs_machine(&self.ask.target.hub, &with, &self.project.folder.dir).await?;
        }
        Ok(needs)
    }

    /// It goes `on` these machines.
    fn goes(&mut self, on: Vec<On>) {
        self.ask.takes.iter_mut().for_each(|take| take.target.on.clone_from(&on));
        self.ask.target.on = on;
    }
}

/// Builds the effective field map for a `cozy/auto`-routed call: keeps only fields declared by
/// `callable`, overlays router-validated `plan.params` (which already preserves explicit user-set
/// framing params), maps `duration` onto `duration_s` when declared, and fills required primary
/// media slots (`plate` / `image` / `video`) when a specialized concrete tool requires them.
fn build_auto_effective_fields(
    user_inputs: &Map<String, Value>,
    callable: &api::interface::Callable,
    plan: &crate::router::AutoRoutePlan,
    original_prompt: &str,
) -> Map<String, Value> {
    let declared: HashSet<&str> = callable
        .request
        .fields
        .iter()
        .map(|f| f.name.as_str())
        .collect();
    let mut fields = Map::new();
    for (k, v) in user_inputs {
        if v.is_null() {
            continue;
        }
        if declared.contains(k.as_str()) {
            fields.insert(k.clone(), v.clone());
        }
    }
    for (k, v) in &plan.params {
        if declared.contains(k.as_str()) {
            fields.insert(k.clone(), v.clone());
        }
    }
    // Map cozy/auto's prompt text onto the routed tool's declared primary prompt field verbatim.
    if !plan.prompt_field.trim().is_empty()
        && declared.contains(plan.prompt_field.as_str())
        && !fields.contains_key(plan.prompt_field.as_str())
        && !original_prompt.trim().is_empty()
    {
        fields.insert(
            plan.prompt_field.clone(),
            Value::String(original_prompt.to_owned()),
        );
    }
    if declared.contains("duration_s")
        && !fields.contains_key("duration_s")
        && let Some(dur) = user_inputs
            .get("duration")
            .or_else(|| plan.params.get("duration"))
            .filter(|v| !v.is_null())
    {
        fields.insert("duration_s".to_owned(), dur.clone());
    }
    let missing_req_slots: Vec<String> = callable
        .request
        .fields
        .iter()
        .filter(|f| {
            f.wire == api::interface::Wire::Required
                && matches!(f.name.as_str(), "image" | "video" | "plate")
                && !fields.contains_key(&f.name)
        })
        .map(|f| f.name.clone())
        .collect();
    for req_slot_name in missing_req_slots {
        let preferred_edit = graph::mentions(original_prompt)
            .into_iter()
            .find_map(|inner| {
                let parsed = graph::mention(inner)?;
                parsed
                    .is_edit()
                    .then(|| format!("<{}>", parsed.spelled(parsed.name)))
            });
        let first_ref = preferred_edit.or_else(|| {
            graph::mentions(original_prompt)
                .into_iter()
                .find_map(|inner| {
                    let parsed = graph::mention(inner)?;
                    Some(format!("<{}>", parsed.spelled(parsed.name)))
                })
        });
        if let Some(mention_tok) = first_ref {
            fields.insert(req_slot_name, Value::String(mention_tok));
        }
    }
    fields
}

/// `asked` of project `id`, planned as `render` takes it: refused, or its ask of the walk.
async fn planned(api: &Arc<Api>, id: &str, asked: Runs, how: &Terms<'_>) -> Result<Plan, Refusal> {
    let (api, id) = (api.clone(), id.to_owned());
    api::calcifer::machine_set(&asked.on).map_err(Refusal)?;
    crate::runs::validate_provisioning_gpus(asked.on.first().unwrap_or(&On::Any), asked.gpus, false).map_err(Refusal)?;
    format::rewriter_choice(asked.rewriter.as_deref().map(Value::from).as_ref()).map_err(Refusal)?;
    if asked.approve && asked.n > 1 {
        let said = format!("--approve approves one new version, but -n {} makes {}.", asked.n, asked.n);
        return Err(Refusal(Error::new(Kind::Usage, "approve_one", said).remedy("Leave out --approve or -n.")));
    }
    let hub = match asked.hub.is_empty() {
        true => api.machines.hubs.hub.to_string(),
        false => asked.hub.clone(),
    };
    Origin::parse(&hub).map_err(Refusal)?;
    let project = api.projects.get(&api, &id)?;
    api.calcifer.project_store(&project.id)?.admit_new_work()?;
    let id = project.id.clone();
    // All candidate selection flows through `placement::candidates` (cl-1363).
    let any = asked.on.is_empty();
    let placed = crate::placement::candidates(
        &api,
        &crate::placement::Work::named(Some(&id), &asked.on),
    )
    .map_err(Refusal)?;
    let on = placed.machines;
    let placement_warnings = placed.warnings;
    // What this render uses: the project as it is now, its snapshot kept by digest until the render ends.
    let mut written = project.folder.written().map_err(Refusal)?;
    let (stood, _) = written.snapshot();
    // A plan that goes the ordinary way is its box's own one shot.
    let mut asked = asked;
    if asked.target_video_shot().is_some() && asked.names.iter().all(|name| video_timeline::is_plain(written.get(name).and_then(|held| held.get(format::VIDEO_TIMELINE)))) {
        (asked.video_shot, asked.video_span) = (None, None);
    }
    let question = asked.question.as_deref().or((!asked.returned.is_empty() || how.goes_on.is_some()).then_some(""));
    let target_shot = asked.target_video_shot().map(str::to_owned);
    if let Some(with) = &asked.with {
        take_with::alone(&asked).map_err(Refusal)?;
        take_with::put(&api, &project.folder, &asked.names, with, &mut written).await.map_err(Refusal)?;
    }
    if asked.draft.is_some() && (asked.with.is_some() || question.is_some() || target_shot.is_some() || asked.character_look.is_some()) {
        return Err(Refusal(Error::new(Kind::Usage, "draft_alone", "A draft is rendered as it is, with no other tool, question, shot or Look.")));
    }
    let drafted = asked.draft.as_ref().map(|draft| draft_takes::ask(&mut written, &asked.names, draft)).transpose().map_err(Refusal)?;
    // What each box goes on from: what this render says of its one, else what the box itself says, its draft or the fields it's asked with in place.
    let takes_pickup = |held: &written::Boxed| held.get("tool").and_then(Value::as_str).and_then(|tool| crate::toolbox::installed_tool(&api, tool)).is_none_or(|tool| tool.pickup.is_some());
    let ordinary = question.is_none() && target_shot.is_none() && asked.character_look.is_none();
    let goes_on: BTreeMap<String, api::calcifer::project::Pickup> = asked.names.iter().filter_map(|name| {
        let said = asked.pickup.clone().filter(|_| asked.names.len() == 1);
        let own = || written.get(name).filter(|held| ordinary && takes_pickup(held)).and_then(|held| serde_json::from_value(held.get("pickup")?.clone()).ok());
        Some((name_key(name), said.or_else(own)?))
    }).collect();
    let (digest, snapshot, asks) = match (question, asked.character_look.as_deref()) {
        (None, None) if target_shot.is_some() => {
            video_timeline::prepare_snapshot(&mut written, &project.folder.lock().map_err(Refusal)?, &asked, target_shot.as_deref()).map_err(Refusal)?;
            let (digest, snapshot) = written.snapshot();
            (digest, snapshot, None)
        }
        _ if target_shot.is_some() => return Err(Refusal(Error::new(Kind::Usage, "video_shot", "A timeline shot render cannot also be a Character or chat request."))),
        (Some(_), Some(_)) => return Err(Refusal(Error::new(Kind::Usage, "character_look", "A Character render cannot continue a chat."))),
        (Some(question), None) => {
            if question.trim().is_empty() && asked.returned.is_empty() && how.goes_on.is_none() {
                return Err(Refusal(Error::new(Kind::Validation, "chat_empty", "Write a message first.")));
            }
            let field = put_question(&api, &project.folder, &asked.names, question, &mut written).await.map_err(Refusal)?;
            let (digest, snapshot) = written.snapshot();
            (digest, snapshot, Some(field))
        }
        (None, Some(look)) => {
            character::snapshot(&mut written, &project.folder.lock().map_err(Refusal)?, &asked, look).map_err(Refusal)?;
            let (digest, snapshot) = written.snapshot();
            (digest, snapshot, None)
        }
        (None, None) => {
            // One that goes on is its box's own words and length, not its plan's.
            let planned = Runs { names: asked.names.iter().filter(|name| !goes_on.contains_key(&name_key(name))).cloned().collect(), ..asked.clone() };
            if !planned.names.is_empty() {
                video_timeline::prepare_snapshot(&mut written, &project.folder.lock().map_err(Refusal)?, &planned, None).map_err(Refusal)?;
                for name in &planned.names {
                    if let Ok(held) = written.get_mut(name) { video_timeline::shoot(&api, held).map_err(Refusal)?; }
                }
            }
            let (digest, snapshot) = written.snapshot();
            (digest, snapshot, None)
        }
    };
    let doc = workflows::asked(&api, &project.folder, &written).map_err(Refusal)?;
    for i in asked.names.iter().filter_map(|name| doc.find(name)) {
        Box::pin(hear_own(&api, doc.target(i))).await;
    }
    let target = Target { on, hub, any };
    // Before the takes are read: one that lands meanwhile is in one of the two.
    let making = model::making(&project, &project.folder.walk_now().map_err(Refusal)?);
    let lock = project.folder.lock().map_err(Refusal)?;
    let stand = doc.stand(&lock);
    if let (Some(told), [name]) = (&asked.video_makes, asked.names.as_slice())
        && let Some(i) = doc.find(name)
        && let Some(will) = video_timeline::will_make(&doc, &lock, &stand, i)
    {
        let makes = match &target_shot {
            Some(shot) => will.shots.iter().find(|(id, _)| name_key(id) == name_key(shot)).map(|(_, makes)| makes.shots.clone()).unwrap_or_default(),
            None => will.video.shots,
        };
        if makes.iter().any(|shot| !told.contains(shot)) {
            let count = |n: usize| if n == 1 { "1 shot".to_owned() } else { format!("{n} shots") };
            let said = format!("This now makes {}, not {}: {}.", count(makes.len()), told.len(), video_timeline::called(&doc, i, &makes).join(", "));
            return Err(Refusal(Error::new(Kind::Conflict, "video_makes_more", said).remedy("Render again if that's right.")));
        }
    }
    // What the ask finds is its answer's: the walk it joins or begins says only what it does.
    let lines = std::cell::RefCell::new(Vec::<Said>::new());
    let say = |message: String| lines.borrow_mut().push(Said { level: NoteLevel::Warning, message, names: vec![] });
    for warning in placement_warnings.into_iter().chain(project.folder.machines_ended().filter(|_| any)) {
        say(warning);
    }
    let said = |name: &str, message: String| lines.borrow_mut().push(Said { level: NoteLevel::Info, message, names: vec![name.to_owned()] });
    let n = if !asked.seeds.is_empty() {
        let count = asked.seeds.len() as u32;
        if asked.n > 1 && asked.n != count {
            return Err(Refusal(Error::new(
                Kind::Usage,
                "seed_count_mismatch",
                format!("You passed -n {} with {} seed{}. Pass either --seed A,B,C alone or match -n to the seed count.", asked.n, count, if count == 1 { "" } else { "s" }),
            )));
        }
        count
    } else {
        asked.n.max(1)
    };
    if asked.approve && n > 1 {
        let said = format!("--approve approves one new version, but this render asks for {n}.");
        return Err(Refusal(Error::new(Kind::Usage, "approve_one", said).remedy("Leave out --approve, -n, or extra --seed values.")));
    }
    // Every render makes new versions of what it names, and nothing else: what they read is read as it is (cl-1192, Paul 11-18).
    if asked.pickup.is_some() && asked.names.len() != 1 {
        say("A pickup works only for one box, so Cozy ignored it for several boxes.".into());
    }
    if asked.approve && asked.names.len() != 1 {
        say("--approve works only for one box, so Cozy ignored it.".into());
    }
    let mut named = vec![];
    let mut first = None;
    for name in &asked.names {
        match find(&doc, name) {
            Ok(i) => named.push(i),
            Err(error) => {
                say(error.message.clone());
                first.get_or_insert(error);
            }
        }
    }
    let mut takes = vec![];
    let one = asked.names.len() == 1 && named.len() == 1;
    let approve = asked.approve && one;
    let asked_of: HashSet<usize> = named.iter().copied().collect();
    // Whether anything `i` reads, all the way up, is asked of here too: then what it reads is about to change.
    let reads_asked = |i: usize| {
        let (mut up, mut seen) = (doc.upstream[i].clone(), HashSet::new());
        while let Some(j) = up.pop() {
            if seen.insert(j) {
                up.extend(&doc.upstream[j]);
            }
        }
        !seen.is_disjoint(&asked_of)
    };
    let asked_as = |i: usize| {
        let default_rewriter = api.machines.prompt_enhancer();
        let rewriter = doc.assets[i].rewriter.as_deref().unwrap_or_else(|| default_rewriter.as_str());
        // By themselves too: while one it reads has nothing, `stand` says nothing of the others.
        let files: Vec<_> = doc.upstream[i].iter().map(|&read| (&doc.assets[read].description, &stand[read].files)).collect();
        let interval = asked.target_video_shot().map(|shot| (shot, &doc.assets[i].video_timeline));
        hex::encode(Sha256::digest(json!([doc.key_with_enhanced(i, &stand[i].reads, None), rewriter, files, interval]).to_string()))
    };
    let known = known_packages(&api, &doc, &project.folder.dir);
    for i in named {
        let asset = &doc.assets[i];
        let name = asset.name.clone();
        if asset.pin.is_some() && asset.hollow {
            said(&name, format!("{name} is just a file, so there's nothing to render"));
            continue;
        }
        // A cut whose shown version already cuts what it reads now would only be cut the same again: answered now, with nothing queued
        // (cl-910). One only an older version cuts is queued, and lands that film as its newest (cl-1310).
        if doc.tool(i) == Some(Tool::Cut) && !reads_asked(i)
            && let Some(version) = stand[i].inputs.as_deref().and_then(|inputs| shown_cut(&project.folder, &lock, asset, &stand[i], inputs))
        {
            said(&name, format!("{name} version {} already cuts what it reads now, so cutting it again would make the same film", version.number));
            continue;
        }
        if doc.tool(i).is_some() {
            said(&name, format!("{name} is made on this computer, for free"));
            takes.push(Take { key: new_key(), asset: name.clone(), asked_as: asked_as(i), target: target.clone(), approve, rewriter: asked.rewriter.clone(), no_enhance: asked.no_enhance, ..Take::default() });
            continue;
        }
        if asset.hollow {
            say(doc.nothing_to_make(i));
            continue;
        }
        let broken = || {
            let reading = Reading { doc: &doc, folder: &project.folder, lock: &lock, stand: &stand, known: &known };
            let mut broken = judged_of(&reading, i).1;
            broken.retain(|one| one.empty.as_ref().is_none_or(|of| !making.contains(&name_key(of)) && doc.find(of).is_none_or(|j| !asked_of.contains(&j))));
            binder::refusal(&name, &broken)
        };
        if let Some(why) = asset.refusal().or_else(broken) {
            say(why.message.clone());
            first.get_or_insert(why);
            continue;
        }
        if n > 1 && asked.seeds.is_empty()
            && let Some(fixed_seed) = doc.inputs_of(i).get("seed").and_then(Value::as_u64)
        {
            say(format!(
                "{name} has a fixed seed ({fixed_seed}), so -n {n} cannot produce distinct takes. Set `seed: null` on {name} or pass `--seed A,B,C`."
            ));
        }
        let pickup = goes_on.get(&name_key(&name)).cloned();
        // A chat by its question, its tool as this computer knows it, or the answers it has.
        let field = asks.clone().or_else(|| Some(chat::field_of(&crate::toolbox::installed_tool(&api, &doc.target(i))?.fields)?.to_owned()))
            .or_else(|| lock.asset(&name)?.versions.iter().any(folder::Version::answers).then(|| "prompt".to_owned()));
        let chat = match field {
            Some(field) => {
                let after = pickup.as_ref().map(|pickup| chat::answer(&lock, &name, &pickup.take)).transpose().map_err(Refusal)?;
                chat::returns(&name, after, &asked.returned).map_err(Refusal)?;
                let said = asked.question.as_deref().is_some_and(|question| !question.trim().is_empty());
                Some(chat::Next { field, after: after.map(|answer| answer.id.clone()), asks: said, waited: asks.is_some(), pasted: asked.pasted.clone(), returned: asked.returned.clone(), at: how.at.cloned(), again: how.goes_on == Some(true), refused: None })
            }
            None => None,
        };
        let take = |idx: u32| Take {
            key: new_key(),
            asset: name.clone(),
            asked_as: asked_as(i),
            target: target.clone(),
            approve,
            pickup: pickup.clone(),
            chat: chat.clone(),
            character_look: asked.character_look.clone(),
            with: asked.with.clone(),
            draft: drafted.clone(),
            video_shot: asked.video_shot.clone(),
            video_span: asked.video_span.clone(),
            // Each upscale is a run of its own, a retried one too.
            seed: asked.seeds.get(idx as usize).copied().filter(|_| asked.with.as_ref().is_none_or(|with| with.of.is_none())),
            rewriter: asked.rewriter.clone(),
            no_enhance: asked.no_enhance
                || asked.character_look.is_some()
                || pickup.is_none() && video_timeline::uses_timeline_executor(asset.video_timeline.as_ref(), asked.target_video_shot()),
            ..Take::default()
        };
        takes.extend((0..n).map(take));
    }
    if let (Some(error), true) = (first, how.receipt || how.whole || takes.is_empty()) {
        return Err(Refusal(error));
    }
    // The ids its asker made, one a take (cl-945): asked again with one it holds, that take isn't asked twice.
    let resent = !asked.takes.is_empty() && !takes.is_empty() && {
        if !one || asked.takes.len() != takes.len() {
            let said = format!("You gave {} take ids for {} takes. Take ids work only when you name one box, with one id per take.", asked.takes.len(), takes.len());
            return Err(Refusal(Error::new(Kind::Usage, "take_ids", said)));
        }
        if let Some(bad) = asked.takes.iter().find(|id| !is_key(id)) {
            return Err(Refusal(Error::new(Kind::Usage, "take_id", format!("{bad} isn't a take id. A take id is `project-` followed by 32 hex digits."))));
        }
        let held = takes_held(&lock);
        takes.iter_mut().zip(&asked.takes).for_each(|(take, id)| id.clone_into(&mut take.key));
        takes.retain(|take| !held.contains(take.key.as_str()));
        takes.is_empty()
    };
    let mut ask = Ask { id: new_key(), digest, target, sent: BTreeSet::new(), takes: takes.into(), order: None, downloads: asked.downloads, unattended: asked.unattended, agreed: BTreeMap::new() };
    actions::answers(&mut ask, &doc, &lock, vec![]);
    Ok(Plan { project, doc: Arc::new(doc), lock, snapshot, stood, ask, resent, join: asked.join && asked.target_video_shot().is_none(), lines: lines.into_inner() })
}

/// `question` as the words of the one chat box in `names`, in `written`, a render's own copy of the project (`Runs::question`): what it
/// mentions, reads and keeps then follows as from words its prompt field held. That field.
async fn put_question(api: &Arc<Api>, folder: &Folder, names: &[String], question: &str, written: &mut written::Written) -> Result<String, Error> {
    let [name] = names else {
        return Err(Error::new(Kind::Usage, "chat_one", "A question goes to one chat box, so name one."));
    };
    let doc = Doc::asked(folder, written)?;
    let i = find(&doc, name)?;
    let (name, with) = (&doc.assets[i].name, doc.target(i));
    let tool = match with.is_empty() {
        true => None,
        false => Some(crate::toolbox::tool_of(api, &with, &folder.dir).await?),
    };
    let Some(prompt) = tool.as_ref().and_then(|tool| chat::field_of(&tool.fields)) else {
        return Err(Error::new(Kind::Usage, "chat_unknown", format!("{name} isn't a chat, so it can't be asked a question.")));
    };
    written.set(name, &Map::from_iter([(prompt.to_owned(), question.into())]))?;
    Ok(prompt.to_owned())
}

const PLAN_CHANGED: &str = "render_plan_changed";

/// `plan` added to its project's walk, which takes it from here.
fn begin(api: &Arc<Api>, plan: Plan, how: &Terms<'_>) -> Result<Asked, Refusal> {
    let receipt = how.receipt;
    let Plan { project, doc, lock, snapshot, stood, mut ask, resent, join, mut lines } = plan;
    let (id, digest) = (project.id.clone(), ask.digest.clone());
    project.unsent.lock().expect("unsent lock").clear();
    // Hold admission through the commit and its board. The previous walk
    // publishes its end under this same lock before a new one can begin.
    // The gate, then `walking`, then the writer: its read first, so the writes under `walking` are granted beside it and never queue.
    let _read = vault::read_gate_blocking(&project.root).map_err(Refusal)?;
    let mut walking = project.walking.lock().expect("walking lock");
    let store = api.calcifer.project_store(&project.id)?;
    carry_on(api, &store, &mut walking).map_err(Refusal)?;
    let joined = *walking;
    // Bind the receipt to concrete jobs under the admission lock. A new
    // same-name job on a later board must never be silently adopted.
    project.require_view().map_err(Refusal)?;
    let mut takes = vec![];
    let stuck = |key: &str| !project.walker.lock().expect("walker lock").held_back(key).is_empty();
    if receipt || join {
        let (mut walk, mut board) = (project.folder.walk_now().map_err(Refusal)?, project.jobs.board());
        // A take told to stop answers nobody, whoever told it.
        let mut told = vec![];
        for (key, pending) in &walk.pending {
            if pending.stopped || (pending.run > 0 && store.run_by_number(pending.run)?.is_none_or(|run| run.cancel_requested)) {
                board.jobs.retain(|job| job.id != pending.job_of(key));
                told.push(key.clone());
            }
        }
        walk = walk.looked_at_without(&told);
        takes = match receipt {
            true => actions::bind(&mut ask, &doc, &lock, &board, &walk, &stuck, &mut lines).map_err(Refusal)?,
            false => actions::join(&mut ask, &doc, &lock, &board, &walk, &stuck, &mut lines),
        };
    }
    let joins: Vec<String> = takes.iter().filter(|id| !ask.takes.iter().any(|take| take.key == **id)).cloned().collect();
    takes.extend(ask.takes.iter().map(|take| take.key.clone()).filter(|id| !takes.contains(id)).collect::<Vec<_>>());
    let (added, ids) = (ask.takes.len() as u32, receipt.then_some(takes.as_slice()));
    // One transaction: its snapshot, the ask, and its key, so a retry however late runs nothing twice. What the project has lost is set aside,
    // and what's asked again fails no more.
    let lost = std::cell::Cell::new(false);
    let moved = std::cell::RefCell::new(BTreeMap::new());
    let begun = ((!joined || added > 0) && !resent).then(|| ask.id.clone());
    // Whether a box a take is of, reads or picks up from has lost its name since, to another or none: a sync or a rename may have come.
    let renamed = |now: &written::Written| {
        ask.takes.iter().any(|take| {
            let own = doc.find(&take.asset);
            let picked = take.pickup.iter().flat_map(|pickup| graph::mentions(&pickup.take)).filter_map(|said| doc.find(graph::mention(said)?.name));
            let mut boxes = own.into_iter().chain(own.into_iter().flat_map(|i| doc.assets[i].reads.iter().map(|read| read.asset))).chain(picked);
            boxes.any(|i| !now.calls(&doc.assets[i].id, &doc.assets[i].name))
        })
    };
    (project.folder.act(|| {
        if project.folder.reading_boxes(renamed)? || receipt && project.folder.written()?.snapshot().0 != stood {
            return Err(Error::new(Kind::Conflict, PLAN_CHANGED, "The project changed during planning. Review it and retry.").next("cozy get"));
        }
        how.with.map(|with| with(&ask)).transpose()?;
        // A chat asked on from an answer does no more of what that one called for.
        for next in ask.takes.iter().filter_map(|take| take.chat.as_ref()) {
            next.after.as_ref().map(|after| chat_work::halted(&project.folder, after, "the person wrote instead", "")).transpose()?;
        }
        project.folder.keep_snapshot(&digest, &snapshot)?;
        let canceled: Vec<&Take> = {
            let canceled = project.canceled_ids.lock().expect("canceled lock");
            ask.takes.iter().filter(|take| canceled.has(&take.key, 0)).collect()
        };
        project.folder.update_lock(|lock| {
            lost.set(lock.tombstone(|key| doc.find(key).is_some()));
            let mut ask = ask.clone();
            for take in &mut ask.takes {
                if let Some(held) = lock.assets.get_mut(&name_key(&take.asset)) {
                    match take.upscales() {
                        Some(of) => drop(held.upscales_failed.remove(of)),
                        None => held.failed = None,
                    }
                }
                // In the order asked, whichever is sent or lands first: `--seed 101,102` makes 101 the first of the two (cl-1573).
                if let Some(i) = doc.find(&take.asset).filter(|&i| begun.is_some() && doc.tool(i).is_none() && take.upscales().is_none()) {
                    take.number = lock.number(&take.asset, &doc.assets[i].kind);
                }
                if take.created_at_ms.is_none() {
                    take.created_at_ms = Some(now_ms());
                }
            }
            // Canceled as it was planned, it's never there for a walk to take up.
            ask.planned_without(|take| canceled.iter().any(|gone| gone.key == take.key));
            moved.replace(actions::moves(&mut lock.walk, &joins, &ask.target));
            if !moved.borrow().is_empty() { project.jobs.say_anew(); }
            if begun.is_some() {
                lock.walk.asks.push(ask);
            }
        })?;
        for take in &canceled {
            keep_job(&project.folder, project.jobs.ended(Job { id: take.key.clone(), asset: take.asset.clone(), state: JobState::Canceled, why: Some("canceled".into()), ..Job::default() }));
        }
        // Its answer is kept with it, in its transaction (cl-885), its board as the transaction knows it: what's going, and each take it
        // asks, next. What it queued behind, and the board the walk makes of it, its answer after says.
        let mut board = project.jobs.board();
        let next: Vec<Job> = (ask.takes.iter().filter(|take| !board.jobs.iter().any(|job| job.id == take.key)))
            .map(|take| {
                let noun = doc.find(&take.asset).map_or("version", |i| noun(&doc, &lock, i));
                Job { id: take.key.clone(), asset: take.asset.clone(), noun: noun.into(), why: Some("next".into()), ..Job::default() }
            })
            .collect();
        board.jobs.extend(next);
        actions::scope(&mut board, ids);
        let path = project.folder.dir.clone();
        let next = vec!["cozy status".into()];
        // What stays where it was asked to go says again why it waits, and how to send it elsewhere (cl-1676).
        let walker = project.walker.lock().expect("walker lock");
        for (job, line) in joins.iter().flat_map(|key| walker.held_back(key)).filter(|(job, _)| moved.borrow().get(&job.ask).is_none_or(|stay: &BTreeSet<String>| stay.contains(&job.key))) {
            let message = format!("{}: {line} {}", job.asset, elsewhere(&job.asset));
            if !lines.iter().any(|said| said.message == message) { lines.push(Said { level: NoteLevel::Warning, message, names: vec![job.asset.clone()] }); }
        }
        drop(walker);
        let said = lines.clone();
        let asked = Asked { id: id.clone(), ask: begun.clone(), path, joined, added, takes: takes.clone(), queued: vec![], said, next, board };
        how.says.map_or_else(|| keyed::answering(StatusCode::ACCEPTED, &asked), |says| says(&asked));
        Ok(())
    }))
    .map_err(Refusal)?;
    if lost.get() {
        purge::deleted(&project.id, now_ms() + purge::window_ms());
    }
    project.join(&project.folder.lock().map_err(Refusal)?);
    let queued = queued_now(&project, &ask.id);
    walk_under(api, &project, &mut walking);
    sync_jobs(&project, numbered(api, &project.id)).map_err(Refusal)?;
    let mut board = project.jobs.board();
    actions::scope(&mut board, ids);
    drop(walking);
    if ask.target.any {
        project.folder.machines_ended_said();
    }
    Ok(Asked { id, ask: begun, path: project.folder.dir.clone(), joined, added, takes, queued, said: lines, next: vec!["cozy status".into()], board })
}

/// `POST /v1/projects/{id}/runs/{run}/retry` (cl-1085): a run that ended without its result asked again, placed as a run naming no machine
/// is (the project's machines, else where it finishes soonest), so never on one that ended. A box's take renders again, on its inputs and
/// the seed it failed with, answered as a render is, and a chat's asks its own question again after the same answer; any other
/// call is sent again with its own input and seed.
async fn retry(
    State(api): State<Arc<Api>>,
    Path((id, run)): Path<(String, String)>,
    crate::api::IdempotencyKey(key): crate::api::IdempotencyKey,
) -> Result<Response, Refusal> {
    let row = crate::api::find_scoped(&api, Some(&id), &run).await?;
    let project = api.projects.get(&api, &id)?;
    let name = api.calcifer.run_name(&row);
    if row.state != crate::store::State::Settled {
        return Err(Refusal(Error::new(Kind::Conflict, "run_going", format!("{name} hasn't ended: nothing to retry")).next(format!("cozy run watch {name}"))));
    }
    if row.status == Some(RunStatus::Completed) && !api.calcifer.record(&row).is_ok_and(|run| run.short()) {
        return Err(Refusal(Error::new(Kind::Conflict, "run_completed", format!("{name} completed: nothing to retry"))));
    }
    let prompt = api.calcifer.prompt(&row).map_err(|e| Refusal(Error::internal("store_unreadable", e.to_string())))?;
    let shot_again = || Refusal(Error::new(Kind::Validation, "video_shot", "Review the current timeline and render the shot again. The saved timeline may have moved."));
    if prompt.asked.shot.is_some() {
        return Err(shot_again());
    }
    // Another tool's take of a box: with that tool again, whatever the box is made with. One canceled left no version to read it from.
    let seed = crate::runs::asked(&row, &prompt).and_then(|sent| sent.input.get("seed")?.as_u64());
    let named = |box_id: &str| {
        let gone = || Refusal(Error::new(Kind::NotFound, "asset_unknown", format!("The box {name} was for isn't in this project any more.")));
        Ok::<_, Refusal>(project.folder.written().map_err(Refusal)?.boxes.into_iter().find(|held| held.id == box_id).ok_or_else(gone)?.name)
    };
    // Its own draft's again, whatever the box says. Is that gone, with what it said.
    if let Some(asked) = prompt.asked.draft {
        let named = named(&asked.box_id)?;
        let there = project.folder.reading_boxes(|written| written.get(&named).is_some_and(|held| draft_takes::list(held).iter().any(|draft| draft.id == asked.draft))).map_err(Refusal)?;
        let (draft, with) = if there { (Some(asked.draft), None) } else { (None, Some(asked.with)) };
        let again = Runs { seeds: seed.into_iter().collect(), rewriter: prompt.asked.rewriter, draft, with, ..chat_work::runs(vec![named], 1, vec![]) };
        return Ok((StatusCode::ACCEPTED, Json(render(&api, &id, again).await?)).into_response());
    }
    if let Some(asked) = prompt.asked.with {
        let named = named(&asked.box_id)?;
        let again = Runs { seeds: seed.into_iter().collect(), rewriter: prompt.asked.rewriter, with: Some(asked.with), ..chat_work::runs(vec![named], 1, vec![]) };
        return Ok((StatusCode::ACCEPTED, Json(render(&api, &id, again).await?)).into_response());
    }
    let lock = project.folder.lock().map_err(Refusal)?;
    let made = lock.assets.values().find_map(|held| {
        let version = held.versions.iter().find(|version| (version.is_failed() || version.stopped()) && version.run == Some(row.number));
        (version.is_some() || held.failed.as_ref().and_then(|failed| failed.run) == Some(row.number)).then_some((held, version))
    });
    if let Some((held, version)) = made {
        let turn = version.and_then(|version| version.turn.as_ref());
        let after = turn.and_then(|turn| turn.after.as_ref()).map(|after| {
            held.by_id(after).ok_or_else(|| chat::deleted(&held.name))
        }).transpose().map_err(Refusal)?;
        let pickup = after.map(|after| api::calcifer::project::Pickup { take: format!("<{}.{}>", held.name, after.number), out_frame: 0 });
        let asked = version.and_then(chat::asked);
        let pasted = asked.as_ref().map(|asked| asked.pasted.clone()).unwrap_or_default();
        let (question, returned) = asked.map(|asked| (asked.text, asked.returned)).unzip();
        // One that went on by itself is asked as it was.
        let goes_on = turn.filter(|turn| turn.after.is_some() && turn.returned.is_empty() && !turn.asks()).map(|turn| turn.again);
        let character_look = version.and_then(|v| v.fields.as_ref()?.get("character_look")?.as_str()).map(str::to_owned);
        let video_shot = version.and_then(|v| {
            let fields = v.fields.as_ref()?;
            fields.get("video_shot").or_else(|| fields.get("video_span"))?.as_str()
        }).map(str::to_owned);
        if video_shot.is_some() {
            return Err(shot_again());
        }
        // Its own: another take of its box may have failed since, with another.
        let seeds = version.and_then(|version| version.seed).into_iter().collect();
        let asked = Runs { character_look, video_shot: None, video_span: None, video_makes: None, names: vec![held.name.clone()], n: 1, on: vec![], hub: String::new(), approve: false, join: false, pickup, question, pasted, returned: returned.unwrap_or_default(), seeds, takes: vec![], gpus: None, agreed: None, rewriter: None, no_enhance: false, downloads: false, unattended: false, with: None, draft: None };
        return Ok((StatusCode::ACCEPTED, Json(render_scoped(&api, &id, asked, Terms { goes_on, ..Terms::default() }).await?)).into_response());
    }
    if row.kind != RunKind::Call {
        return Err(Refusal(Error::new(Kind::Usage, "retry_call_only", format!("{name} is no call of a function: nothing to retry"))));
    }
    let (Some(hub), Some(asked)) = (row.hub.as_ref(), crate::runs::asked(&row, &prompt)) else {
        let said = format!("{name} ran local code, which goes from its folder");
        return Err(Refusal(Error::new(Kind::Usage, "retry_local_code", said).next(format!("cozy run {} …", row.target))));
    };
    // One that ended before its prompt was rewritten has that done now; one of several goes, whose words are divided, again.
    let divided = prompt.goes.as_ref().is_some_and(|goes| goes.divides()).then(|| "qwen4".to_owned());
    let rewriter = prompt.unwritten.map(|unwritten| unwritten.rewriting.mode.to_string()).or(divided);
    // Its input as it was bound: what its words named is in it already.
    let ask = api::calcifer::RunRequest { target: asked.target, input: Some(asked.input), hub: hub.to_string(), project: Some(project.id.clone()), plain: true, rewriter, ..Default::default() };
    vault::project_reply(&api, Some(&id), async {
        let submitted = crate::runs::request_again(&api, &key, ask, prompt.asked).await.map_err(Refusal)?;
        let status = if submitted.replay { StatusCode::OK } else { StatusCode::ACCEPTED };
        Ok((status, Json(submitted)))
    }).await
}

/// A run by its number, as its record says now.
fn numbered<'a>(api: &'a Api, project: &'a str) -> impl Fn(u64) -> Option<Run> + 'a {
    move |number| {
        let calcifer = &api.calcifer;
        calcifer.record(&calcifer.project_store(project).ok()?.run_by_number(number).ok()??).ok()
    }
}

/// What the project has to do, in the order it goes: what is running, then what each render has queued.
fn queue(project: &Project, walk: &folder::WalkFile) -> Vec<Queued> {
    let unjoined = {
        let walker = project.walker.lock().expect("walker lock");
        walk.walk.asks.iter().any(|ask| !walker.joined.contains(&ask.id))
    };
    if unjoined && let Ok(lock) = project.folder.lock() {
        project.join(&lock);
    }
    let runs: HashMap<&str, u64> = walk.pending.iter().map(|(key, pending)| (pending.job_of(key), pending.run)).collect();
    let walker = project.walker.lock().expect("walker lock");
    let graph = &walker.graph;
    let row = |id: usize| {
        let job = &graph.jobs[id];
        let run = runs.get(job.key.as_str()).copied();
        let asks = asks_of(&walker, &job.key).cloned().map(|asks| Asks { missed: walker.missed.get(&job.key).cloned(), ..asks });
        let held = walker.unable.get(&job.key).filter(|held| held.asks.is_none()).map(|held| &held.offer);
        let no_room = held.filter(|offer| offer.short_bytes > 0).map(|short| {
            let (why, detail) = placement::no_room_why(short);
            let models = short.roomless.as_ref().map(|disk| disk.models.clone()).unwrap_or_default();
            let waits = short.roomless.as_ref().is_some_and(|disk| disk.waits);
            NoRoom {
                line: placement::no_room_line(short, "render"), why, detail, ways: placement::no_room_ways(short, "render"),
                short: if waits { String::new() } else { ::api::room::bytes(short.roomless.as_ref().map_or(short.short_bytes, |disk| disk.short)) }, machine: short.machine.to_string(), models,
                rewriter: short.roomless.as_ref().and_then(|disk| disk.spared()),
                budget: short.roomless.as_ref().and_then(|disk| disk.raises()),
                missed: walker.missed.get(&job.key).cloned(),
            }
        });
        let missed = walker.missed.get(&job.key).map(|missed| format!("{} ", missed.line)).unwrap_or_default();
        let no_machine = held.filter(|offer| offer.short_bytes == 0).map(|offer| NoMachine { needs: offer.needs().into(), line: format!("{missed}{}", placement::unable_line(offer, "render")) });
        let rewriting = run.is_none_or(|run| run == 0) && project.rewriting.lock().expect("rewriting lock").contains(&job.key);
        let fetching = project.fetching.lock().expect("fetching lock").get(&job.key).cloned();
        Queued { name: job.asset.clone(), running: run.is_some(), run: run.filter(|run| *run > 0), no_room, no_machine, asks, rewriting, fetching }
    };
    // A stopped one is over, though its sender may be a moment behind. Its run, if it has one, goes until its machine ends it.
    let over = |id: &usize| graph.jobs[*id].canceled && runs.get(graph.jobs[*id].key.as_str()).is_none_or(|run| *run == 0);
    graph.open_jobs().into_iter().filter(|id| !over(id)).map(row).collect()
}

/// How many names a queued job says are ahead of it.
const AHEAD_SAID: usize = 8;

/// What `ask` queued, each with the names ahead of it. By its ask: the walk, or a read of the queue, may have taken it in before its answer.
fn queued_now(project: &Project, ask: &str) -> Vec<QueuedNow> {
    let walker = project.walker.lock().expect("walker lock");
    let graph = &walker.graph;
    let open = graph.open_jobs();
    (open.iter().enumerate())
        .filter(|&(_, &id)| graph.jobs[id].ask == ask)
        .map(|(at, &id)| QueuedNow { name: graph.jobs[id].asset.clone(), ahead: open[..at].iter().take(AHEAD_SAID).map(|&ahead| graph.jobs[ahead].asset.clone()).collect() })
        .collect()
}

/// `POST /v1/projects/{id}/assets/{name}/as-written`: its renders that wait for disk space go without their prompt's rewriter, with the
/// prompt as it was written: it needs no room then, or can be removed for theirs. The box's own choice stays, so its next render asks for
/// a rewrite again (cl-1762).
async fn as_written(State(api): State<Arc<Api>>, Path((id, name)): Path<(String, String)>) -> Result<StatusCode, Refusal> {
    let project = api.projects.get(&api, &id)?;
    let waiting: HashSet<String> = {
        let walker = project.walker.lock().expect("walker lock");
        let quoted = |key: &String, is: &dyn Fn(&placement::Job) -> bool| walker.quotables.get(key).is_some_and(is);
        // A shot whose words are to be divided can't go without: they'd be the same in each of its goes.
        let short = |key: &String| !quoted(key, &|job| job.divider.is_some()) && (quoted(key, &|job| job.rewrite.is_some()) || walker.unable.get(key).is_some_and(|held| held.offer.short_bytes > 0));
        let waits = |job: &&walker::Job| name_key(&job.asset) == name_key(&name) && short(&job.key);
        walker.graph.jobs.iter().filter(waits).map(|job| job.key.clone()).collect()
    };
    let takes = |walk: &mut folder::Owed| walk.asks.iter_mut().flat_map(|ask| &mut ask.takes).filter(|take| waiting.contains(&take.key)).for_each(|take| take.no_enhance = true);
    project.folder.update_walk(|walk| takes(&mut walk.walk)).map_err(Refusal)?;
    project.asked.notify_one();
    Ok(StatusCode::NO_CONTENT)
}

/// What a person is asked before `bytes` of `models` come to this computer, by its disk as it last said.
fn asks_here(api: &Api, bytes: u64, models: &[String]) -> Asks {
    let disk = api.machines.frame("local").and_then(|frame| frame.disk).unwrap_or_default();
    ::api::room::asks(bytes, models, disk.models_bytes, disk.free_bytes, disk.reclaimable_bytes, api.machines.models_budget())
}

/// Whether `said`, a person's yes to what they were shown, answers `asks`: it asks for no more, and for nothing else.
fn answers(said: &Downloads, asks: &Asks) -> bool {
    asks.short_bytes == 0 && asks.bytes <= said.bytes.saturating_add(said.bytes / 100) && asks.models.iter().all(|model| said.models.contains(model))
}

/// What job `key` waits for its person's word on: this computer's machine said how much, or the plan foresaw it. The larger, so that one word
/// is enough.
fn asks_of<'a>(walker: &'a Walker, key: &str) -> Option<&'a Asks> {
    let planned = walker.unable.get(key).and_then(|held| held.asks.as_ref());
    planned.into_iter().chain(walker.asked.get(key).map(|asked| &asked.asks)).max_by_key(|asks| asks.bytes)
}

/// `POST /v1/projects/{id}/assets/{name}/downloads`: a person lets its waiting renders download what they need, and with `budget_bytes`
/// says how much Cozy's models may take of this computer from now on (cl-1762). A yes is one to what they were shown: if more or something
/// else is asked for by now, nothing is agreed to or set, and its box asks anew.
async fn downloads(State(api): State<Arc<Api>>, Path((id, name)): Path<(String, String)>, body: Result<Bytes, BytesRejection>) -> Result<StatusCode, Refusal> {
    let asked: Downloads = parse(&body?)?;
    let project = api.projects.get(&api, &id)?;
    // Each question by whose it is: a job's own, or one of what it asks for on its way; and what isn't answered by what they were shown.
    let (mut waiting, mut other): (Vec<(String, String, u64)>, Option<Asks>) = (vec![], None);
    // With nothing shown they only allow Cozy's models more: that's an answer to no question, and none stands in its way.
    let shown = asked.bytes > 0;
    if shown {
        let walker = project.walker.lock().expect("walker lock");
        let own = walker.graph.jobs.iter().filter(|job| name_key(&job.asset) == name_key(&name));
        for job in own {
            let Some(asks) = asks_of(&walker, &job.key) else { continue };
            if !answers(&asked, asks) {
                other = Some(asks.clone());
                continue;
            }
            let on_its_way = walker.asked.get(&job.key).is_some_and(|asked| asked.beside && std::ptr::eq(&asked.asks, asks));
            waiting.push((job.ask.clone(), if on_its_way { beside(&job.key) } else { job.key.clone() }, asks.bytes));
        }
    }
    // The chat of a video's box asks there too.
    let director = shown && director_chat::agrees(&project, &name, &asked).unwrap_or_else(|asks| { other = Some(asks); false });
    if let Some(asks) = other.filter(|_| waiting.is_empty() && !director) {
        crate::events::project_settled(&project.folder.dir);
        // Short, its figure first, as the page cuts it off: the box says the rest.
        let said = format!("It downloads {} now, not what you agreed to.", asks.size);
        return Err(Refusal(Error::new(Kind::Conflict, "downloads_changed", said)));
    }
    let agree = |walk: &mut folder::Owed| {
        for ask in &mut walk.asks {
            for (_, key, bytes) in waiting.iter().filter(|(of, ..)| *of == ask.id) {
                ask.agreed.insert(key.clone(), v1::Allowed { bytes: *bytes, word: new_key() });
            }
        }
    };
    project.folder.update_walk(|walk| agree(&mut walk.walk)).map_err(Refusal)?;
    if let Some(bytes) = asked.budget_bytes {
        let machines = api.machines.clone();
        let set = api::calcifer::ConfigSetRequest { key: "machine.models_budget".into(), value: Some(bytes.to_string()) };
        let set = tokio::task::spawn_blocking(move || machines.patch_setting(&set)).await;
        set.map_err(|e| Refusal(Error::new(Kind::Internal, "settings_write", e.to_string())))?.map_err(Refusal)?;
    }
    project.asked.notify_one();
    Ok(StatusCode::NO_CONTENT)
}

/// `POST /v1/projects/{id}/cancel`: the names' queued work dropped and their runs canceled, as `cozy run cancel` does. `all` is
/// everything, and what the walk owes for it. What is dropped isn't sent again: what the walk owes beyond its takes is marked sent.
async fn cancel(
    State(api): State<Arc<Api>>,
    Path(id): Path<String>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<Cancelled>, Refusal> {
    let asked: Cancel = parse(&body?)?;
    let project = api.projects.get(&api, &id)?;
    let told = {
        let lock = project.folder.lock().map_err(Refusal)?;
        stop_at_machines(&api, &project, &lock, &wanted(&project.folder, &lock, &asked.names, &asked.takes).map_err(Refusal)?)
    };
    // One transaction: what the walk owes dropped, and its answer with its key (cl-885). Its runs are asked to end inside it, before it
    // commits: a resend of one that never committed asks them again, which ends nothing twice.
    let done = project.folder.act(|| {
        project.canceled_ids.lock().expect("canceled lock").add(&asked.takes);
        let mut done = cancelled(&api, &project, &asked.names, &asked.takes, &|_| "canceled".to_owned()).map_err(|Refusal(why)| why)?;
        // One that ended since was asked to stop too.
        done.canceled.extend(told.iter().filter(|run| !done.canceled.contains(run)).copied().collect::<Vec<_>>());
        keyed::answering(StatusCode::OK, &done);
        Ok(done)
    });
    Ok(Json(done.map_err(Refusal)?))
}

/// Whether a job of a box is `names`' or one of `takes`: a box's work, or one take of it by its id (cl-945), and with the assistant's what it
/// began. With `all` everything is.
fn wanted(folder: &Folder, lock: &folder::Lock, names: &[String], takes: &[String]) -> Result<impl Fn(&str, &str) -> bool + use<>, Error> {
    let all = matches!(names, [only] if name_key(only) == name_key(ALL));
    let keys: BTreeSet<String> = names.iter().map(|name| name_key(name)).collect();
    // What a chat has asked of itself since, too (`chat_work`).
    let takes = chat_work::with_next(lock, takes);
    let named = move |name: &str, take: &str| all || keys.contains(&name_key(name)) || takes.iter().any(|id| id == take);
    let started = chat_work::started(folder, lock, &named)?;
    Ok(move |name: &str, take: &str| named(name, take) || started.iter().any(|id| id == take))
}

/// `names`' queued work dropped, its rows saying `why`, and their runs canceled, or with `all` everything's.
fn cancelled(api: &Arc<Api>, project: &Arc<Project>, names: &[String], takes: &[String], why: &dyn Fn(&str) -> String) -> Result<Cancelled, Refusal> {
    let folder = &project.folder;
    let lock = folder.lock().map_err(Refusal)?;
    let all = matches!(names, [only] if name_key(only) == name_key(ALL));
    let wanted = wanted(folder, &lock, names, takes).map_err(Refusal)?;
    let takes = chat_work::with_next(&lock, takes);
    project.join(&lock);
    let (dropped, canceled) = stop_jobs(api, project, &wanted, why).map_err(Refusal)?;
    draft_takes::settle(folder).map_err(Refusal)?;
    chat_work::stopped(folder, &lock, &wanted).map_err(Refusal)?;
    chat_fit::halted(api, project, &wanted).map_err(Refusal)?;
    chat_line::stopped(project, &lock, &takes, &wanted).map_err(Refusal)?;
    project.asked.notify_one();
    sync_jobs(project, numbered(api, &project.id)).map_err(Refusal)?;
    // `all` stops what its machines have ready ahead for it too; the walker drops what fewer leave unneeded from their lists.
    if all {
        api.machines.lists.set(&api.machines, &folder.dir.to_string_lossy(), HashMap::new());
    }
    Ok(Cancelled { dropped, canceled })
}

/// Why a job of asset `name`, deleted, made nothing.
fn deleted_why(name: &str) -> String {
    format!("{name} was deleted, so Cozy won't render it")
}

/// Stops what `wanted` names of a project's jobs: what waits leaves, with a row saying `why`; what is being sent isn't sent, whatever
/// it still waits for (`Walk::send`), and a run it is making the sender cancels as it has it (`Walk::submit`); a run is canceled. None
/// of it is asked again, a restart too. Answers what left and the runs canceled.
fn stop_jobs(api: &Api, project: &Arc<Project>, wanted: &dyn Fn(&str, &str) -> bool, why: &dyn Fn(&str) -> String) -> Result<(Vec<String>, Vec<u64>), Error> {
    // The renders with something to make, from before any of it ends: the walk may finish one in between.
    let had: Vec<Ask> = project.folder.walk_now()?.walk.asks.iter().filter(|ask| !ask.takes.is_empty()).cloned().collect();
    let (waiting, going, stopped) = {
        let mut walker = project.walker.lock().expect("walker lock");
        let (dropped, going) = walker.graph.cancel(wanted);
        let rows = |ids: &[usize]| ids.iter().map(|&id| walker.graph.jobs[id].clone()).collect::<Vec<walker::Job>>();
        (rows(&dropped), rows(&going), going.iter().map(|&id| walker.graph.jobs[id].key.clone()).collect::<Vec<_>>())
    };
    #[cfg(test)]
    while api.calcifer.unsaved.try_lock().is_err() { std::thread::sleep(std::time::Duration::from_millis(5)); }
    // In the walk's own write, so a send can't come between: one being sent that has no run yet sends nothing, its run being made is
    // the sender's to cancel, and what has a run is canceled here.
    let (mut dropped, mut running, mut orders) = (waiting, vec![], vec![]);
    project.folder.update_walk(|walk| {
        for job in going {
            let on_its_way = walk.pending.iter().find(|(key, pending)| pending.job_of(key) == job.key).map(|(key, pending)| (key.clone(), pending.run));
            match on_its_way {
                Some((_, run)) if run > 0 => continue,
                Some(_) => walk.leaves(&job.key, Left::Canceled),
                None => {}
            }
            dropped.push(job);
        }
        let owed: Vec<String> = dropped.iter().map(|job| name_key(&job.asset)).collect();
        let gone: Vec<String> = walk.walk.asks.iter().flat_map(|ask| &ask.takes).filter(|take| wanted(&take.asset, &take.key)).map(|take| take.key.clone()).collect();
        gone.iter().for_each(|key| walk.leaves(key, Left::Canceled));
        for ask in &mut walk.walk.asks {
            ask.sent.extend(owed.iter().cloned());
        }
        // A render on `new` with nothing left to make stops its order (cl-1066).
        for ask in had.iter().filter(|ask| ask.order.is_some() && matches!(ask.target.on.as_slice(), [On::New(_)])) {
            if walk.walk.asks.iter().find(|now| now.id == ask.id).is_none_or(|now| now.takes.is_empty()) {
                orders.push(order_key(&project.id, &ask.id));
            }
        }
        for (key, pending) in &mut walk.pending {
            if pending.run > 0 && wanted(&pending.asset, pending.job_of(key)) {
                // The worker may have settled while Calcifer still owes local assembly.
                if pending.interval().is_some() {
                    pending.stopped = true;
                }
                running.push(pending.run);
            }
        }
    })?;
    for key in &orders {
        api.machines.stop_render_order(key)?;
    }
    for job in &dropped {
        project.unsummed(&job.key, api);
        keep_job(
            &project.folder,
            project.jobs.ended(Job {
                id: job.key.clone(),
                asset: job.asset.clone(),
                state: JobState::Canceled,
                why: Some(why(&job.asset)),
                ..Job::default()
            }),
        );
    }
    // What they wait for ends once this is saved: one that isn't leaves them going.
    let told = project.clone();
    project.folder.then(move |_| {
        told.walker.lock().expect("walker lock").graph.stop(&stopped);
        told.canceled.notify_waiters();
    });
    let store = api.calcifer.project_store(&project.id).map_err(|error|Error::new(Kind::Conflict,"project_journal",error.to_string()))?;
    let mut canceled = vec![];
    for run in running {
        let Ok(Some(row)) = store.run_by_number(run) else { continue };
        if row.state != crate::store::State::Settled {
            // Inside a delete's act, `cancel` tells the machine now and keeps the request once the act lets the writer go.
            api.calcifer.cancel(&row.id).map_err(|error| project.folder.said_of_journal(error))?;
            canceled.push(run);
        }
    }
    Ok((dropped.into_iter().map(|job| job.asset).collect(), canceled))
}

/// The runs of the jobs that `wanted` names, not yet ended, each told to stop at its machine now, and their numbers: what cancels or deletes them
/// waits for the project's writer, which a run's own progress or another program may hold, or the disk that this very run keeps busy (cl-1906).
/// None of that keeps a render going.
fn stop_at_machines(api: &Arc<Api>, project: &Project, lock: &folder::Lock, wanted: &dyn Fn(&str, &str) -> bool) -> Vec<u64> {
    let (mut told, Ok(store)) = (vec![], api.calcifer.project_store(&project.id)) else { return vec![] };
    for (_, pending) in lock.pending.iter().filter(|(key, pending)| pending.run > 0 && wanted(&pending.asset, pending.job_of(key))) {
        if let Ok(Some(row)) = store.run_by_number(pending.run) && row.state != crate::store::State::Settled {
            api.calcifer.stop_at_machine(&row.id);
            told.push(pending.run);
        }
    }
    told
}

/// `source` kept as a file of the project, in the lock.
async fn keep_file(folder: &Folder, source: &str) -> Result<folder::Kept, Refusal> {
    keep_told(folder, source, &|_, _| {}, std::future::pending()).await
}

/// `keep_file` for somebody's project: a link's file has its row in the queue while it comes, and can be stopped there (cl-1761).
async fn keep_for(api: &Api, project: &Project, source: &str) -> Result<folder::Kept, Refusal> {
    if !folder::is_url(source) {
        return keep_file(&project.folder, source).await;
    }
    let listed = api.calcifer.listed("local", Some(&project.located()), api::calcifer::OperationKind::Import, &file_in(source), 0);
    let told = |done: u64, whole: Option<u64>| match whole {
        Some(whole) => listed.sized(whole),
        None => listed.moved(done),
    };
    keep_told(&project.folder, source, &told, listed.stopped()).await
}

/// What link `source` calls its file, else its host: never its query, which can hold a key.
fn file_in(source: &str) -> String {
    let rest = source.split_once("://").map_or(source, |(_, rest)| rest).split(['?', '#']).next().unwrap_or_default();
    let host = rest.split('/').next().unwrap_or_default().rsplit('@').next().unwrap_or_default();
    rest.rsplit('/').find(|part| !part.is_empty()).filter(|_| rest.contains('/')).filter(|part| !part.contains('@')).unwrap_or(host).to_owned()
}

async fn keep_told(folder: &Folder, source: &str, told: folder::Told<'_>, stopped: impl Future<Output = ()>) -> Result<folder::Kept, Refusal> {
    // A file of the project's by the start of its hash, as `status` shows it: what lifting a take out of its asset names.
    let whole = written_hash(source).and_then(|hex| match folder.lock().ok()?.matching(&hex).as_slice() {
        [file] => Some(file.sha256.clone()),
        _ => None,
    });
    let source = whole.as_deref().unwrap_or(source);
    let mut kept = match held_name(source)? {
        None => folder.import(source, told, stopped).await.map_err(|why| match why {
            Some(why) => import_failed(source, why),
            None => Refusal(Error::new(Kind::Conflict, "import_stopped", format!("The download of {} was stopped.", file_in(source)))),
        })?,
        Some(digest) => match crate::runs::files::held_for(&folder.dir, &digest) {
            Some(at) => tokio::task::block_in_place(|| folder.take_held(&at, &digest.to_string())).map_err(|why| import_failed(source, why))?,
            None => {
                let kept = folder.own(&digest.to_string()).ok_or_else(|| not_held(source))?;
                // Another request may have stored it just now.
                folder.sure(&kept.file.path).map_err(Refusal)?;
                kept
            }
        },
    };
    // A picture's size from its header now, so its box is drawn at its shape from the first read (`Folder::keep_shapes`).
    if kept.field == "image" && kept.file.width == 0
        && let Some(path) = folder.path(&kept.file.path)
        && let Some((width, height)) = tools::shape_of(&path)
    {
        (kept.file.width, kept.file.height, kept.file.shape_only) = (width, height, true);
    }
    Ok(kept)
}

/// The digest `source` names, if it names one.
fn held_name(source: &str) -> Result<Option<Digest>, Refusal> {
    if !source.starts_with("sha256:") {
        return Ok(None);
    }
    let digest = source.parse().map_err(|why: &str| Refusal(Error::new(Kind::Usage, "file_name_invalid", format!("{source:?} isn't a file hash: {why}.")).remedy("Name the file as sha256:<hex>.")))?;
    Ok(Some(digest))
}

fn import_failed(source: &str, why: String) -> Refusal {
    // A hash is no one's to read: a person dropped a file, and is told of it by its name.
    // A link is shown without its query, which a presigned one's credential is.
    let named = if source.starts_with("sha256:") { "This file".to_owned() } else { tensorfs::fetch::shown(source).to_string() };
    let why = inner(&why);
    let said = match (why.strip_prefix("it's "), why.strip_prefix("it ")) {
        (Some(rest), _) => format!("{named} is {rest}."),
        (None, Some(rest)) => format!("{named} {rest}."),
        (None, None) => format!("{named}: {why}."),
    };
    Refusal(Error::new(Kind::Validation, "import_failed", said).remedy("Import an image, video or sound file."))
}

fn not_held(source: &str) -> Refusal {
    Refusal(Error::new(Kind::NotFound, "file_not_held", format!("Neither Cozy nor this project has the file {source}.")).remedy(format!("Upload it first with PUT /v1/files/{source}.")))
}

/// What a person's `name`, or `source`'s stem, calls an element: `file` when neither can be a name.
fn element_name(name: Option<&str>, source: &str) -> String {
    let stem = || {
        let path = match folder::is_url(source) {
            true => source.split_once("://")?.1.split_once('/')?.1.split(['?', '#']).next()?,
            false => source.strip_prefix("sha256:").map_or(Some(source), |_| None)?,
        };
        FsPath::new(path).file_stem()?.to_str().and_then(format::plain_name).map(|stem| stem.to_lowercase())
    };
    name.and_then(format::plain_name).or_else(stem).unwrap_or_else(|| "file".to_owned())
}

/// The element a kept file makes, in one transaction: one constant box more, under a name nothing has, with `at` its row, and what its drop pushed aside.
#[allow(clippy::too_many_arguments)]
fn element(project: &Project, id: &str, wanted: &str, at: Option<api::calcifer::project::Card>, description: Option<&str>, file: folder::Kept, exact: bool, moves: BTreeMap<String, api::calcifer::project::Card>, placed: &BTreeMap<String, u64>) -> Result<Imported, Refusal> {
    let folder = &project.folder;
    let made = folder.act(|| {
        let lock = folder.lock()?;
        let doc = Doc::load(folder)?;
        let name = format::free_name(&doc, &lock, wanted);
        if exact && name != wanted {
            return Err(format::name_taken(&doc, wanted));
        }
        // Its row with its box: a page that reads the name has somewhere to put it, and places nothing of its own.
        if let Some(card) = at {
            canvas::set(folder, id, BTreeMap::from([(name.clone(), Some(card))]))?;
        }
        let kept = canvas::pushed(folder, id, moves, placed)?;
        folder.edit(|written| {
            written.constant(&name, &file.file.sha256)?;
            if let Some(words) = description {
                written.set(&name, &Map::from_iter([("description".to_owned(), json!(words))]))?;
            }
            Ok(())
        })?;
        // Imported media starts at v1. Its file and numbered version are committed with the box.
        let number = std::cell::Cell::new(0);
        let version_id = std::cell::RefCell::new(None::<String>);
        folder.update_lock(|lock| {
            lock.claim(&name);
            let row = lock.files.entry(file.file.sha256.clone()).or_default();
            (row.sha256, row.path, row.here) = (file.file.sha256.clone(), file.file.path.clone(), true);
            let given = lock.joined_import(&name, file.field, Files::from([(file.field.to_owned(), file.file.sha256.clone())])).0;
            number.set(given);
            *version_id.borrow_mut() = lock.asset(&name).and_then(|held| held.version(given)).filter(|v| !v.id.is_empty()).map(|v| v.id.clone());
        })?;
        folder.keep_shapes([&file])?;
        folder.edit(|written| {
            written.selected_version(&name, number.get(), version_id.borrow().as_deref(), &file.file.sha256)?;
            if api::calcifer::tool::MEDIA.contains(&file.field) {
                written.set(&name, &Map::from_iter([(format::NODE_KIND.to_owned(), json!(file.field))]))?;
            }
            Ok(())
        })?;
        history::take(folder, &name, number.get(), if file.field == "video" { "take" } else { "version" }, history::Took::Absent, history::Took::Listed);
        let box_id = folder.reading_boxes(|written| written.get(&name).map(|held| held.id.clone()))?.unwrap_or_default();
        Ok((name, box_id, kept))
    });
    let (name, box_id, kept) = made.map_err(Refusal)?;
    Ok(Imported { name, id: box_id, sha256: file.file.sha256, field: file.field.to_owned(), path: file.file.path, already: file.already, kept })
}

/// What measures project files, one ffprobe at a time beside the thumbnails' own turns (`thumbs::FFMPEGS`): what a page shows never
/// waits behind a bulk import's measuring (cl-1054: 100 pictures imported on a Mac drew none until every import had ended).
static MEASURES: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(1);

/// What a project's files are measured as, once its ffprobe is here, from a task of its own: a read waits for neither. One task a project:
/// each import asks, and what lands while it measures is measured once it ends, never by a task of each import's measuring them all again.
fn measure_soon(api: &Arc<Api>, project: &Arc<Project>) {
    {
        let mut measuring = project.measuring.lock().expect("measuring lock");
        if let Some(again) = measuring.as_mut() {
            *again = true;
            return;
        }
        *measuring = Some(false);
    }
    let (host, project) = (Host::new(api), project.clone());
    tokio::spawn(async move {
        loop {
            measure_once(&host, &project).await;
            let mut measuring = project.measuring.lock().expect("measuring lock");
            match *measuring {
                Some(true) => *measuring = Some(false),
                _ => {
                    *measuring = None;
                    return;
                }
            }
        }
    });
}

/// `project`'s files measured that aren't yet.
async fn measure_once(host: &Host, project: &Arc<Project>) {
    let unmeasured = || project.require_view().is_ok() && project.folder.lock().is_ok_and(|lock| lock.files.values().any(folder::File::unmeasured));
    {
        let Ok(_access) = vault::admit_root(&project.root).await else { return; };
        if !unmeasured() { return; }
    }
    // ffmpeg first, holding nothing, then its turn, holding nothing of the project, then the project, holding no turn: a lock queued
    // on it waits for none of them, and while it waits no other project's thumbnails or measures wait for it (cl-1025).
    if let Err(error) = host.ffmpeg().await {
        return warn!("measuring a project's files: {}", error.code);
    }
    // Its turn, then the project now or not at all: waiting for the project holding a turn would hold up every other project's
    // measures behind one project's lock (cl-1025). Behind one, it waits its turn on the project holding none, then asks again.
    let (access, permit) = loop {
        let permit = MEASURES.acquire().await.expect("measuring's turn never closes");
        match vault::try_admit_root(&project.root) {
            Ok(Some(access)) => break (access, permit),
            Ok(None) => {}
            Err(_) => return,
        }
        drop(permit);
        let Ok(_access) = vault::admit_root(&project.root).await else { return; };
    };
    if !unmeasured() { return; }
    let (dir, project) = (project.folder.dir.clone(), project.clone());
    let measuring = tokio::task::spawn_blocking(move || {
        // This task can outlive its importer and must drain before storage is replaced.
        // Held by this blocking task now: its own reads of the project (a tool it starts) are granted beside it.
        let _access = access.here();
        let _permit = permit;
        let measured = crate::tools::quietly(|| project.folder.lock().and_then(|mut lock| project.folder.measure(&mut lock)));
        // What was read before this finished said nothing of how long a clip is.
        crate::events::project_settled(&dir);
        measured
    });
    if let Ok(Err(error)) = measuring.await {
        warn!("measuring a project's files: {}", error.code);
    }
}

/// `POST /v1/projects/{id}/imports`: `source` kept in the project as an element, in one call.
async fn import(
    State(api): State<Arc<Api>>,
    Path(id): Path<String>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<Imported>, Refusal> {
    let asked: Import = parse(&body?)?;
    let project = api.projects.get(&api, &id)?;
    let id = project.id.clone();
    let folder = &project.folder;
    let wanted = element_name(asked.name.as_deref(), &asked.source);
    if asked.exact {
        // As it's written, a space an `_`: what a name can't be is a version's or `self`, which is said, not changed.
        if let Some(name) = asked.name.as_deref().and_then(format::plain_name) {
            format::new_name(&name).map_err(Refusal)?;
        }
        let (doc, lock) = (Doc::load(folder).map_err(Refusal)?, folder.lock().map_err(Refusal)?);
        if format::free_name(&doc, &lock, &wanted) != wanted {
            return Err(Refusal(format::name_taken(&doc, &wanted)));
        }
    }
    let kept = keep_for(&api, &project, &asked.source).await?;
    let landing = (folder.path(&kept.file.path), kept.file.sha256.clone(), kept.field);
    // Its answer is kept with it, in its transaction (cl-885).
    let answer = folder.act(|| {
        let answer = element(&project, &id, &wanted, asked.at, asked.description.as_deref(), kept, asked.exact, asked.moves, &asked.placed).map_err(|Refusal(why)| why)?;
        keyed::answering(StatusCode::OK, &answer);
        Ok(answer)
    }).map_err(Refusal)?;
    // What the canvas draws of it, made now (cl-982): its page asks for it in a moment.
    if let Some(path) = landing.0 {
        thumbs::landed(path, &landing.1, landing.2, 0.0, false);
    }
    measure_soon(&api, &project);
    Ok(Json(answer))
}

/// `POST /v1/projects/{id}/approve`: the version's main file, by hash, as the asset's `approved`: its whole file set is its state until `unpin`.
async fn approve(
    State(api): State<Arc<Api>>,
    Path(id): Path<String>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<Approved>, Refusal> {
    let asked: Approve = parse(&body?)?;
    let project = api.projects.get(&api, &id)?;
    let folder = &project.folder;
    let (doc, lock) = (Doc::load(folder).map_err(Refusal)?, folder.lock().map_err(Refusal)?);
    let i = find(&doc, &asked.name).map_err(Refusal)?;
    let asset = &doc.assets[i];
    let noun = noun(&doc, &lock, i);
    let versions: Vec<&Version> = lock.asset(&asset.name).into_iter().flat_map(folder::Asset::succeeded_versions).collect();
    // A short run of digits is a version. Anything else is a file of the project's, by hash: any picture can be what this asset is.
    let wanted = asked.version.parse::<u32>().ok().filter(|_| asked.version.len() <= 6);
    let chosen = match wanted {
        None => match lock.matching(&asked.version.to_ascii_lowercase()).as_slice() {
            [file] => {
                folder.sure(&file.path).map_err(Refusal)?;
                file.sha256.clone()
            }
            [] => {
                let said = format!("No file in this project starts with {}.", asked.version);
                return Err(Refusal(Error::new(Kind::Usage, "version_unknown", said).next("cozy status")));
            }
            several => {
                let said = format!("{} matches {} files in this project. Type more of its hash.", asked.version, several.len());
                return Err(Refusal(Error::new(Kind::Usage, "version_unknown", said)));
            }
        },
        Some(wanted) => {
            let Some(sha256) = versions.iter().find(|version| version.number == wanted).and_then(|version| version.main()) else {
                let numbers: Vec<String> = versions.iter().map(|version| version.number.to_string()).collect();
                let said = match numbers.as_slice() {
                    [] => format!("{} has no {noun} yet.", asset.name),
                    numbers => format!("{} has no {noun} {wanted}. It has {}.", asset.name, numbers.join(", ")),
                };
                return Err(Refusal(Error::new(Kind::Usage, "version_unknown", said).next("cozy status")));
            };
            sha256.clone()
        }
    };
    let field = lock.files.get(&chosen).map_or_else(|| asset.kind.clone(), |file| file.field().to_owned());
    let version = wanted.and_then(|number| versions.iter().copied().find(|version| version.number == number))
        .or_else(|| versions.iter().copied().rev().find(|version| version.main() == Some(&chosen)));
    let name = asset.name.clone();
    let files = version.map_or_else(|| Files::from([(field.clone(), chosen.clone())]), |version| version.files.clone());
    let (number, path) = (version.map_or(0, |version| version.number), main_path(&lock, &files).unwrap_or_default());
    let files = listed(&lock, &files);
    // Its answer is kept with it, in its transaction (cl-885): what it approved. What settling found, its answer after says.
    let approved = folder.act(|| {
        folder.edit(|written| match version {
            Some(version) => written.selected_version(&name, version.number, (!version.id.is_empty()).then_some(version.id.as_str()), &chosen),
            None => written.approved(&name, &chosen),
        })?;
        let etag = folder.reading_boxes(|written| written.get(&name).map(written::Boxed::etag))?;
        let approved = Approved { name: name.clone(), noun: noun.into(), number, files, path, warnings: vec![], etag };
        keyed::answering(StatusCode::OK, &approved);
        Ok(approved)
    }).map_err(Refusal)?;
    let warnings = settle(&api, &project, &[&name]).await;
    let etag = folder.reading_boxes(|written| written.get(&name).map(written::Boxed::etag)).map_err(Refusal)?;
    Ok(Json(Approved { warnings, etag, ..approved }))
}

#[derive(Deserialize)]
struct FocusAsked {
    #[serde(default)]
    name: Option<String>,
}

/// `POST /v1/projects/{id}/focus` `{name: string | null}`: tells Calcifer which box the user currently focuses,
/// so `guess` immediately prefetches ONLY that box's model when it has a tool attached (Owner decision 2026-12-11, Paul).
async fn focus(
    State(api): State<Arc<Api>>,
    Path(id): Path<String>,
    body: Result<Bytes, BytesRejection>,
) -> Result<StatusCode, Refusal> {
    let FocusAsked { name } = parse(&body?)?;
    let project = api.projects.get(&api, &id)?;
    project.set_focus(name);
    Ok(StatusCode::NO_CONTENT)
}

/// `POST /v1/projects/{id}/unpin`: `approved` gone from its box, so the asset stands on its newest version again. A constant,
/// nothing but its file, keeps it: it is all it is.
async fn unpin(
    State(api): State<Arc<Api>>,
    Path(id): Path<String>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<Unpinned>, Refusal> {
    let asked: Unpin = parse(&body?)?;
    let project = api.projects.get(&api, &id)?;
    let folder = &project.folder;
    let (doc, lock) = (Doc::load(folder).map_err(Refusal)?, folder.lock().map_err(Refusal)?);
    let i = find(&doc, &asked.name).map_err(Refusal)?;
    let asset = &doc.assets[i];
    let name = asset.name.clone();
    let stand = doc.stand(&lock);
    let version = stand[i].version().filter(|_| asset.pin.is_some());
    if asset.pin.is_some() && asset.hollow && lock.asset(&name).is_none_or(|held| !held.has_succeeded()) {
        let said = format!("{name} is just a file, so there's nothing to change. To get rid of it, delete the box.");
        return Err(Refusal(Error::new(Kind::Usage, "project_edit", said).next("cozy open")));
    }
    // Its answer is kept with it, in its transaction (cl-885), as approve's is.
    folder.act(|| {
        if asset.pin.is_some() {
            folder.edit(|written| written.unapproved(&name))?;
        }
        let etag = folder.reading_boxes(|written| written.get(&name).map(written::Boxed::etag))?;
        keyed::answering(StatusCode::OK, &Unpinned { name: name.clone(), version, warnings: vec![], etag });
        Ok(())
    }).map_err(Refusal)?;
    let warnings = settle(&api, &project, &[&name]).await;
    let etag = folder.reading_boxes(|written| written.get(&name).map(written::Boxed::etag)).map_err(Refusal)?;
    Ok(Json(Unpinned { name, version, warnings, etag }))
}

/// What an approval of `names` moves at the root: the film and timeline of each that's a cut, as it stands now. It changes no other box's, and
/// looking at one reads the whole film (cl-1883). Nothing is made again (cl-1192): a box is rendered by name. What fails is answered.
async fn settle(api: &Arc<Api>, project: &Arc<Project>, names: &[&str]) -> Vec<String> {
    let walker = Walk::new(api, project);
    let read = || -> Result<_, Error> {
        let (doc, lock) = (Doc::load(walker.folder())?, walker.folder().lock()?);
        let stand = doc.stand(&lock);
        Ok((doc, lock, stand))
    };
    let (doc, lock, stand) = match read() {
        Ok(read) => read,
        Err(error) => return vec![error.into_message()],
    };
    for i in names.iter().filter_map(|name| doc.find(name)).filter(|&i| doc.tool(i) == Some(Tool::Cut)) {
        walker.film_follows(&doc, &stand, &lock, i).await;
    }
    if lock.files.values().any(folder::File::unmeasured) {
        measure_soon(api, project);
    }
    vec![]
}

/// One of the project's files by its name in files/ (`<sha256>.<ext>`): content-addressed, so its sha256 is its ETag.
async fn file(
    State(api): State<Arc<Api>>,
    Path((id, file)): Path<(String, String)>,
    Query(asked): Query<crate::files::Asked>,
    headers: HeaderMap,
) -> Result<Response, Refusal> {
    let project = api.projects.get(&api, &id)?;
    let (hex, ext) = file.split_once('.').unwrap_or((&file, ""));
    let named = hex.len() == 64
        && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        && ext.bytes().all(|b| b.is_ascii_alphanumeric());
    let Some(path) = named.then(|| project.folder.path(&format!("{}/{file}", folder::FILES))).flatten() else {
        let said = format!("{file} isn't a project file name. Project files are named <sha256>.<ext>.");
        return Err(Refusal(Error::new(Kind::Usage, "file_name", said)));
    };
    let mut response = send(&path, &format!("\"{hex}\""), &headers, asked.pieces)?;
    let private = vault::encrypted(&project.root);
    response.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static(if private { "private, no-store" } else { crate::files::IMMUTABLE }),
    );
    if let Some(name) = asked.download {
        crate::files::save_as(&mut response, &name, ext);
    }
    Ok(response)
}

/// One of the project's cuts (`edit.mp4`) or its timeline (`edit.otio`), as last made: its ETag names that cut.
async fn cut(
    State(api): State<Arc<Api>>,
    Path((id, cut)): Path<(String, String)>,
    Query(asked): Query<crate::files::Asked>,
    headers: HeaderMap,
) -> Result<Response, Refusal> {
    let project = api.projects.get(&api, &id)?;
    let doc = Doc::load(&project.folder).map_err(Refusal)?;
    let made: Vec<String> = (0..doc.assets.len()).filter(|&i| doc.tool(i) == Some(Tool::Cut)).map(|i| cut_name(&doc.assets[i].name)).collect();
    let named = |name: &String| *name == cut || FsPath::new(name).with_extension("otio") == FsPath::new(&cut);
    if !made.iter().any(named) {
        let said = format!("This project has no cut called {cut}. Its cuts are {}, each with an .otio timeline.", made.join(" and "));
        return Err(Refusal(Error::new(Kind::NotFound, "cut_unknown", said)));
    }
    let path = project.folder.dir.join(&cut);
    let modified = std::fs::metadata(&path).and_then(|m| m.modified()).ok();
    let at = modified.and_then(|at| at.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |at| at.as_nanos());
    send(&path, &format!("\"{at:x}\""), &headers, asked.pieces)
}

/// The file at `path` as `headers` ask for it (whole, or one range, in `pieces` or whole), or not found.
/// Opens with `O_NOFOLLOW` and requires a regular file so symlinks in shared project folders are never served.
fn send(path: &FsPath, etag: &str, headers: &HeaderMap, pieces: bool) -> Result<Response, Refusal> {
    let missing = |e: std::io::Error| {
        let said = format!("{} is missing: {e}.", path.display());
        Refusal(Error::new(Kind::NotFound, "file_missing", said).next("cozy open"))
    };
    let file = folder::open_regular(path).map_err(missing)?;
    let len = file.metadata().map_err(missing)?.len();
    crate::files::send(file, len, media_type(path), etag, headers, pieces)
        .map_err(|e| Refusal(Error::new(Kind::Unavailable, "project_io", format!("Cozy couldn't read {}: {e}.", path.display()))))
}

/// A version to send now: asset `i`'s because it has no state (take None), or a take's.
struct Next {
    i: usize,
    /// The job's key: its first run goes under it.
    key: String,
    take: Option<Take>,
}

/// Where a run can read a file from.
enum Reach {
    /// In `files/`, or nowhere it knows of, which a pull answers.
    Here,
    /// That machine, one it may go to, holds it.
    There(On),
    /// The machine that keeps it is there to fetch it from.
    Fetch,
    /// With the machine that kept it, or evicted by it.
    Gone,
}

/// A project's one walker: gives each job of its graph its turn as what it needs ends, and follows each run until it lands.
struct Walk {
    host: Host,
    project: Arc<Project>,
    began: Instant,
    /// What it landed, for its last word.
    tally: Mutex<Rendered>,
    /// The cuts it made, which it has said.
    cut: Mutex<BTreeSet<String>>,
    /// The films at the root it couldn't replace, which it has said.
    stays: Mutex<BTreeSet<String>>,
    /// Runs being sent, by key: recorded as owed before they go, and nothing to follow until they have gone.
    on_the_way: Mutex<HashSet<String>>,
    /// Held while a shot looks for whom it takes over from another (`cutouts`).
    looking: tokio::sync::Mutex<()>,
    /// What it did not make, for its last word.
    missed: Mutex<Missed>,
    /// How many runs failed each way on each machine: (machine, code, message).
    faults: Mutex<HashMap<(String, String, String), u32>>,
    /// The machines it stopped sending to (`fault`), with the renders that stops: one asked later tries again.
    stopped: Mutex<BTreeMap<String, BTreeSet<String>>>,
    /// The renders whose machines were all gone, which it said go where they finish soonest (cl-920).
    fell_back: Mutex<HashSet<String>>,
    /// How many times each job was placed again after its machine went as it was sent (cl-920).
    replaced: Mutex<HashMap<String, u32>>,
    /// That this computer's first need of ffprobe was met: it measures what a function reads of a file.
    measuring: AtomicBool,
    /// The ranges of videos cut on this computer, by hash, where each is: sent from there, never kept in the project.
    clips: Mutex<HashMap<String, PathBuf>>,
    /// The asks it finished, which its end names.
    ended: Mutex<Vec<String>>,
}

/// How often what's landing tries a project that won't take it.
const HELD_UP: std::time::Duration = std::time::Duration::from_secs(1);
/// What a send refused for a machine that went meanwhile says (`Machines::reach`): the job is placed again (cl-920), this many times.
pub(crate) const GONE: [&str; 3] = ["machine_ended", "machine_name_ended", "machine_ending"];
const PLACED_AGAIN: u32 = 3;
/// A shot of a video's timeline that no film came of, and no error of its own.
const UNMADE: &str = "shot_unmade";

/// Job `key` as its machines `on` quote it: the function its tool `with` names, with `made`'s choices, its package read with nothing
/// done on any machine for it (`Host::foreseen`, cl-1115: a quote never acts); else why not. The walk's quote, `fit`'s estimate and a
/// box's guess alike (cl-1004, cl-1104). `asked`: its box in its project, whose render's request its function's needs rules read (cl-1103).
#[allow(clippy::too_many_arguments)]
pub(super) async fn job_of(host: &Host, dir: &FsPath, key: String, on: Vec<On>, hub: &str, with: &str, made: Map<String, Value>, asked: Option<(&Asking, &str)>) -> Result<placement::Job, String> {
    job_and_package(host, dir, key, on, hub, with, made, asked).await.map(|(job, _)| job)
}

/// `job_of`, and the package it read for the first of `on`: a guess reads it once (cl-1123: twice, a local package's guess staged its
/// checkout twice, 80 ms each, 44204359393).
#[allow(clippy::too_many_arguments)]
pub(super) async fn job_and_package(host: &Host, dir: &FsPath, key: String, on: Vec<On>, hub: &str, with: &str, made: Map<String, Value>, asked: Option<(&Asking, &str)>) -> Result<(placement::Job, Package), String> {
    // A guess is of a box whose request may still wait for another box: its package isn't asked yet.
    let read = job_read(host, dir, key, on, hub, with, made, asked).await.map(|(job, package)| (placement::Job { refused: None, ..job }, package));
    read.map_err(|unread| match unread {
        Unquotable::Again(why) | Unquotable::Not(why) => why,
    })
}

/// Why a job has no quote: `Again`, a read that may answer if asked again (a Hub, PyPI or machine that didn't answer in time); `Not`,
/// one that won't.
enum Unquotable {
    Again(String),
    Not(String),
}

/// `job_of`, its reads timed as stages of the quote (`crate::stages`), and why not said as whether asking again may help. `asked`: its
/// box in its project, whose render's request its function's needs rules read (cl-1103); none, no request is known and no rule answers.
#[allow(clippy::too_many_arguments)]
async fn job_read(host: &Host, dir: &FsPath, key: String, on: Vec<On>, hub: &str, with: &str, made: Map<String, Value>, asked: Option<(&Asking, &str)>) -> Result<(placement::Job, Package), Unquotable> {
    let api = host.api();
    let package = match crate::stages::stage("package", host.foreseen(hub, with, dir, &on)).await {
        Err(e) if e.kind == Kind::Unavailable => return Err(Unquotable::Again(format!("{with}: {}", e.message))),
        Err(e) => return Err(Unquotable::Not(format!("{with}: {}", e.message))),
        Ok(package) => package,
    };
    let renderer = match package.maker() {
        Ok(Some(renderer)) => renderer,
        Ok(None) => return Err(Unquotable::Not(format!("{with} has no function to run"))),
        Err(e) => return Err(Unquotable::Not(format!("{with}: {}", e.message))),
    };
    let request = asked.and_then(|(asking, name)| asking.request(name, &package, &renderer.function));
    // One of several goes is quoted by its first.
    let several = package.callable(&renderer.function).zip(request.as_ref().and_then(Value::as_object)).and_then(|(callable, whole)| crate::runs::goes::of(&callable, whole, &[], false));
    let goes = several.as_ref().map_or(1, |goes| goes.count() as u32);
    let box_of = asked.and_then(|(asking, name)| asking.doc.assets.get(asking.doc.find(name)?));
    let divider = match several.as_ref().filter(|goes| box_of.is_none_or(|asset| divided_already(asset, goes).is_none())) {
        Some(goes) => divider_of(host, dir, &on, hub, goes).await,
        None => None,
    };
    let request = several.map(|goes| Value::Object(goes.go(false).0)).or(request);
    let models = crate::stages::stage("models", fit::checkpoints(&api, hub, &package, &renderer.function, &made, request.as_ref(), None)).await;
    // Its size and cost as its function's estimate reads its render's request (cl-1286); its made fields guessed where none is known.
    let cost = match request.as_ref() {
        Some(req) => {
            let admitted = package.admitted().clone();
            let function = renderer.function.clone();
            let req = req.clone();
            let pictures = asked.map(|(asking, _)| ::needs::pictures(&req, &|digest| asking.lock.measured(digest))).unwrap_or_default();
            tokio::task::spawn_blocking(move || Arc::new(admitted.cost(&function, &req, &pictures))).await.ok()
        }
        None => None,
    };
    let size = match cost.as_ref().filter(|cost| cost.sized()) {
        Some(cost) => cost.size.clone(),
        None => v1::JobSize::of(&Value::Object(made)),
    };
    let gpu = api::interface::Interface::parse(package.document()).ok().is_some_and(|interface| {
        interface.callables.iter().find(|callable| callable.name == renderer.function).is_some_and(|callable| interface.needs_gpu(callable))
    });
    let scope = crate::private_io::of_path(dir).ok().flatten();
    // Its outputs at least. Which files it sends is known only as it's sent (`Walk::outgrows`).
    let files_bytes = match scope.as_ref().is_some_and(|scope| !scope.storage.ordinary) {
        true => files_bytes(&package, &renderer.function, &Value::Null, []),
        false => 0,
    };
    // A chat's request isn't whole here: what was said before is added as it's sent.
    let talks = package.callable(&renderer.function).is_some_and(|callable| chat::prompt_of(&callable.request).is_some());
    let refused = request.as_ref().filter(|_| !talks).and_then(|request| placement::request_refused(&package.name, &renderer.function, "", request, &[]));
    let job = placement::Job { key, target: renderer.target(), function: package.estimated(&renderer.function), models, size, goes, gpus: 0, files_bytes, disk: None, gpu, priority: v1::Priority::default(), on, named: false, scope, source: None, cost, preferred_machines: vec![], refused, rewrite: None, divider, here: vec![] };
    Ok((job, package))
}

/// The words of `asset`'s shot as they're divided on its timeline, where that's into just these `goes`.
fn divided_already(asset: &format::Asset, goes: &api::calcifer::goes::Goes) -> Option<api::calcifer::goes::Divided> {
    video_timeline::divided(asset.video_timeline.as_ref()?, goes.ends())
}

/// `placement::Job::divider` of a shot made in `goes`.
async fn divider_of(host: &Host, dir: &FsPath, on: &[On], hub: &str, goes: &api::calcifer::goes::Goes) -> Option<Arc<(String, Vec<v1::ModelRef>)>> {
    let divider = api::calcifer::goes::DIVIDER;
    let package = host.foreseen(hub, divider, dir, on).await.ok()?;
    let function = divider.rsplit('/').next().unwrap_or_default();
    let models = fit::checkpoints(&host.api(), hub, &package, function, &Map::new(), Some(&Value::Object(goes.asks())), None).await;
    let name = crate::display_label::human_model_label("", &models.first()?.model, None);
    Some(Arc::new((name, models)))
}

/// The package of `rewriting`, and the models it reads.
async fn rewriter_models(host: &Host, hub: &str, dir: &FsPath, rewriting: &crate::enhance::Rewriting, here: Option<&v1::StatusFrame>) -> Option<(Package, Vec<v1::ModelRef>)> {
    let package = host.foreseen(hub, &rewriting.target, dir, &[]).await.ok()?;
    let function = rewriting.target.rsplit('/').next().unwrap_or_default();
    let models = fit::checkpoints(&host.api(), hub, &package, function, &Map::new(), Some(&Value::Object(rewriting.input.clone())), here).await;
    Some((package, models))
}

/// What a render of box `name` downloads to this computer (`placement::Job::here`), as `asking` has the box and `made` its choices: its own
/// models, what divides its words over the goes of `job`, and what rewrites its prompt with `rewriter`, unless it's rewritten already. The Hub
/// is asked only for what isn't here. Empty: it's all here, this computer hasn't said yet what it has, or the Hub doesn't say how much it is.
#[allow(clippy::too_many_arguments)]
async fn reads_here(host: &Host, dir: &FsPath, hub: &str, asking: &Asking, name: &str, made: &Map<String, Value>, rewriter: &EnhancerMode, package: &Package, job: &placement::Job) -> Vec<v1::ModelRef> {
    let (Some(at), Ok(Some(renderer))) = (asking.doc.find(name), package.maker()) else { return vec![] };
    let (asset, interface, api) = (&asking.doc.assets[at], package.interface(), host.api());
    let picture = placement::pictures(&api, &[On::Machine("local".into())], false, now_ms()).await.into_iter().flatten().next();
    let Some(here) = picture.map(|picture| picture.frame) else { return vec![] };
    let whole = asking.request(name, package, &renderer.function);
    let pictures = whole.as_ref().is_some_and(|request| request.to_string().contains("sha256:"));
    // One of several goes reads what its first does.
    let several = package.callable(&renderer.function).zip(whole.as_ref().and_then(Value::as_object)).and_then(|(callable, whole)| crate::runs::goes::of(&callable, whole, &[], false));
    let request = several.map(|goes| Value::Object(goes.go(false).0)).or(whole);
    let mut reads = fit::checkpoints(&api, hub, package, &renderer.function, made, request.as_ref(), Some(&here)).await;
    reads.extend(job.divider.iter().flat_map(|divider| divider.1.iter().cloned()));
    // One Cozy has no prompt guide for is only rewritten by what its box names.
    let guided = ::api::builtins::find(&package.name).is_some() || interface.prompt_guide.is_some() || asset.rewriter.is_some();
    let mode = crate::enhance::effective_enhancer_mode(rewriter, &package.name, Some(&interface), &renderer.function);
    if guided && job.goes <= 1 && asking.doc.enhanced_in_force(at, &asking.stand).is_none_or(|held| !held.goes_with(&mode))
        && let Some(rewriting) = crate::enhance::rewriting_ahead(&package.name, &renderer.function, &interface, &asset.made, pictures, rewriter.clone())
    {
        reads.extend(rewriter_models(host, hub, dir, &rewriting, Some(&here)).await.map(|(_, models)| models).unwrap_or_default());
    }
    reads
}

/// What rewrites the prompt of `asset`'s render `take`: its own, its box's, else what Settings say.
fn rewriter_of(take: Option<&folder::Take>, asset: &format::Asset, by_settings: &EnhancerMode) -> EnhancerMode {
    if take.is_some_and(|take| take.no_enhance) || asset.kind == format::TEXT {
        return EnhancerMode::Off;
    }
    let chosen = take.and_then(|take| take.rewriter.as_deref()).or(asset.rewriter.as_deref());
    chosen.and_then(EnhancerMode::parse_lenient).unwrap_or_else(|| by_settings.clone())
}

/// `placement::Job::files_bytes` of a run of an encrypted project: `function` of `package` with `request`, whose files are `read` (the
/// media type and size of each).
fn files_bytes<'a>(package: &Package, function: &str, request: &Value, read: impl IntoIterator<Item = (&'a str, u64)>) -> u64 {
    let function = api::interface::entrypoint(package.document(), function);
    function.and_then(|function| api::output_capacity::files(function, request, read).ok()).unwrap_or(0)
}

/// A project's boxes as their renders would ask their functions, read once (cl-1103): what each one's needs rules read, so a machine is
/// told to fetch only what that render needs, and its quote counts only that.
pub(super) struct Asking {
    doc: Doc,
    lock: Lock,
    stand: Vec<Standing>,
}

impl Asking {
    /// `folder` as it stands, each box as a render of it would be asked. None: it can't be read.
    pub(super) fn of(api: &Api, folder: &Folder) -> Option<Self> {
        Self::of_written(api, folder, folder.written().ok()?)
    }

    /// The same, `folder`'s boxes being `written`.
    pub(super) fn of_written(api: &Api, folder: &Folder, mut written: written::Written) -> Option<Self> {
        let lock = folder.lock().ok()?;
        for held in &mut written.boxes {
            // A timeline that can't be rendered yet leaves its box as it is.
            let _ = video_timeline::shoot(api, held);
        }
        let doc = Doc::of(folder, &written, &lock).ok()?;
        let stand = doc.stand(&lock);
        Some(Self { doc, lock, stand })
    }

    /// `folder` as it stands, but for box `name`, which is its timeline's `shot` alone as H3 gets it, without its references. None: there's none such.
    fn of_shot(folder: &Folder, name: &str, shot: &str) -> Option<Self> {
        let lock = folder.lock().ok()?;
        let mut written = folder.written().ok()?;
        let doc = Doc::of(folder, &written, &lock).ok()?;
        let alone = video_timeline::alone(&doc, doc.find(name)?, shot)?;
        let at = written.find(name)?;
        alone.into_iter().for_each(|(field, value)| written.boxes[at].set(&field, value));
        let doc = Doc::of(folder, &written, &lock).ok()?;
        let stand = doc.stand(&lock);
        Some(Self { doc, lock, stand })
    }

    /// `folder` as render `ask` was asked with it. None: it can't be read, or has ended.
    fn asked(folder: &Folder, ask: &str) -> Option<Self> {
        let lock = folder.lock().ok()?;
        let written = folder.asked(lock.walk.asks.iter().find(|held| held.id == ask)?).ok()?;
        let doc = Doc::of(folder, &written, &lock).ok()?;
        let stand = doc.stand(&lock);
        Some(Self { doc, lock, stand })
    }

    /// `folder` as render `ask` was asked with it, but for box `name`, which is on Auto, as if it named what `plan` chose.
    fn routed(folder: &Folder, ask: &str, name: &str, plan: &crate::router::AutoRoutePlan) -> Option<Self> {
        let lock = folder.lock().ok()?;
        let mut written = folder.asked(lock.walk.asks.iter().find(|held| held.id == ask)?).ok()?;
        let at = written.find(name)?;
        let chosen = plan.params.iter().map(|(field, value)| (field.clone(), value.clone())).chain(plan.made());
        chosen.chain([("tool".to_owned(), plan.tool.clone().into())]).for_each(|(field, value)| written.boxes[at].set(&field, value));
        let doc = Doc::of(folder, &written, &lock).ok()?;
        let stand = doc.stand(&lock);
        Some(Self { doc, lock, stand })
    }

    /// What a render of box `name` would send `function` of `package` (`binder::foreseen`): its fields bound, a mention of a box not
    /// rendered yet as its kind, and no pickup (only a gesture makes one). None: it has no such box, or `package` no such function.
    pub(super) fn request(&self, name: &str, package: &Package, function: &str) -> Option<Value> {
        self.with_call(name, package, function, |call| Value::Object(binder::foreseen(&call)))
    }

    /// Keep the canvas estimate and the read-only render plan on the same authoring snapshot and binder.
    fn with_call<T>(&self, name: &str, package: &Package, function: &str, inspect: impl FnOnce(binder::Call<'_>) -> T) -> Option<T> {
        let i = find(&self.doc, name).ok()?;
        let callable = package.callable(function)?;
        let enhanced = self.doc.enhanced_in_force(i, &self.stand);
        let mut fields = self.doc.inputs_for(i, &callable);
        if enhanced.is_none() {
            fields = self.doc.told_fields(i, fields);
        }
        let (reserved, title, tool) = (package.reserved(), package.title(), self.doc.target(i));
        let gone = BTreeSet::new();
        let call = binder::Call {
            name, tool: &tool, package: &package.name, title: &title, callable: &callable, fields: &fields, reserved: &reserved, doc: &self.doc,
            own: Some(i), lock: &self.lock, stand: &self.stand, gone: &gone, pickup: None, inline: &[], enhanced,
        };
        Some(inspect(call))
    }
}

impl Project {
    /// The seed box `name`'s draft is predicted with (cl-1123), drawn once and kept: its render sends it, so the request a machine
    /// made ready is the one it is sent, and nothing about the render changes the item it names.
    pub(super) fn draft_seed(&self, name: &str) -> u64 {
        *self.drafts.lock().expect("drafts lock").entry(name_key(name)).or_insert_with(new_seed)
    }

    /// The seed a render of box `name` takes when its seed is unset: its draft's, so the request its machine made ready is the one it
    /// is sent (cl-1123), and taken, so its next draft, and its next render, draw a fresh one. An unset seed is a new seed every render
    /// (`new_seed`), whatever the machine answers or whether the memo serves it.
    pub(super) fn take_draft_seed(&self, name: &str) -> u64 {
        self.drafts.lock().expect("drafts lock").remove(&name_key(name)).unwrap_or_else(new_seed)
    }

    /// Set or clear the currently focused box for predictive prefetching (Owner decision 2026-12-11, Paul).
    pub(super) fn set_focus(&self, name: Option<String>) {
        let normalized = name.map(|s| s.trim().to_owned()).filter(|s| !s.is_empty());
        let changed = self.focused.borrow().as_ref().map(|(held, _)| held.as_str()) != normalized.as_deref();
        if changed {
            let _ = self.focused.send(normalized.map(|n| (n, Instant::now())));
        }
    }
}

/// The request a render of a box would send `renderer`'s function (cl-1123; Paul, 11-17: "calcifer only has to worry about what it
/// knows, i.e., it predicts what the user MAY want"): `request`, its fields bound as a render binds them (`Asking::request`), with
/// `seed` as a render puts it in, its model choices taken from its fields (`made`) as a render takes them, from `source`. The spec a
/// prepare or upcoming item carries: the machine plans it as it would plan that run, and nothing about its components, lanes or
/// downloads is said.
fn predicted(renderer: &Renderer, made: &Map<String, Value>, request: Option<Value>, seed: u64, source: v1::Source) -> Result<v1::RunSpec, Error> {
    let mut payload = match request {
        Some(Value::Object(payload)) => payload,
        _ => Map::new(),
    };
    if renderer.accepts.contains("seed") && !payload.contains_key("seed") {
        payload.insert("seed".into(), json!(seed));
    }
    for field in ["models", "lora"] {
        if let Some(value) = made.get(field) {
            payload.insert(field.into(), value.clone());
        }
    }
    let called = renderer.target();
    let mut choices = Choices::new(&called, &renderer.function, &renderer.slots, renderer.call_slots());
    choices.take(&mut payload)?;
    let models = choices::wire(&choices.into_choices())?;
    let payload = v1::Json::parse(Value::Object(payload).to_string()).map_err(|e| Error::new(Kind::Internal, "payload", e.to_string()))?;
    Ok(v1::RunSpec { kind: v1::RunKind::Call, source: Some(source), entrypoint: renderer.function.clone(), payload: Some(payload), models, ..Default::default() })
}

/// The files `spec`'s payload reads (`tools::files_in`) as a run of it lists them (`Walk::submit`), and as they're written to a machine
/// ahead of it (`Calcifer::ship`), so a predicted request is its render's to the byte (cl-1123). One not on this computer is left out.
pub(super) fn predicted_inputs(folder: &Folder, lock: &Lock, spec: &v1::RunSpec) -> (Vec<v1::InputFile>, Vec<StagedInput>) {
    let Some(payload) = spec.payload.as_ref().and_then(|payload| serde_json::from_str::<Value>(payload.get()).ok()) else { return (vec![], vec![]) };
    let (mut inputs, mut staged) = (vec![], vec![]);
    for (field, path, digest) in tools::files_in(&payload, folder, lock, &HashMap::new()) {
        let (Ok(length), Ok(parsed)) = (std::fs::metadata(&path).map(|held| held.len()), digest.parse::<Digest>()) else { continue };
        inputs.push(v1::InputFile { field: field.clone(), digest: digest.clone(), length, media_type: media_type(&path).to_owned(), order: order_of(&field) });
        staged.push(StagedInput { path, digest: parsed, length });
    }
    (inputs, staged)
}

/// What a call of `function` of `package` wants of its models, by slot (cl-1103): its needs rules evaluated on `request` (none: no rule
/// answers), walked over the functions it calls (`needs::wants`), its own package's and those of `called`. A quote's alone (cl-1123):
/// what a machine fetches is its own to plan.
pub(super) fn wants(package: &Package, called: &[(String, Arc<Value>)], function: &str, request: Option<&Value>) -> ::needs::Wants {
    let answers = match request {
        Some(request) => package.admitted().answers(function, request),
        None => ::needs::Answers::default(),
    };
    let others: Vec<::needs::Other<'_>> = called.iter().map(|(name, document)| (name.as_str(), &**document)).collect();
    ::needs::wants(package.document(), &others, function, &answers)
}

/// The built-in packages that `function` of `package` calls functions of, itself or through them, each with its interface: a prompt's
/// rewriter has no model of its own, and waits for Qwen4 all the same (cl-1763). Any other package's are its machine's to walk, from the
/// environment that holds them (cl-1123).
pub(super) fn called(package: &Package, function: &str) -> Vec<(String, Arc<Value>)> {
    let mut found: Vec<(String, Arc<Value>)> = vec![];
    let calls = |document: &Value, function: &str| -> Vec<(String, String)> {
        let entry = api::interface::entrypoint(document, function);
        let calls = entry.and_then(|entry| entry["calls"].as_array()).into_iter().flatten();
        calls.filter_map(|call| Some((call["package"].as_str().unwrap_or_default().to_owned(), call["function"].as_str()?.to_owned()))).collect()
    };
    let builtin = |name: &str| api::builtins::find(name).map(|builtin| builtin.package);
    let own = |to: &str| to == package.name || builtin(to).is_some_and(|to| Some(to) == builtin(&package.name));
    // Each call still to walk, and the package it's made from: none, its own.
    let mut pending: Vec<(Option<usize>, String, String)> = calls(package.document(), function).into_iter().map(|(to, function)| (None, to, function)).collect();
    let mut walked = HashSet::new();
    while let Some((from, to, function)) = pending.pop() {
        let at = match api::builtins::find(&to) {
            _ if to.is_empty() => from,
            _ if own(&to) => None,
            None => continue,
            Some(builtin) => {
                let name = builtin.package.strip_prefix("_/").unwrap_or(builtin.package);
                Some(found.iter().position(|(held, _)| held == name).unwrap_or_else(|| {
                    found.push((name.to_owned(), builtin.cached_descriptor().interface.clone()));
                    found.len() - 1
                }))
            }
        };
        if walked.insert((at, function.clone())) {
            let document = at.map_or(package.document(), |at| &*found[at].1);
            let more = calls(document, &function);
            pending.extend(more.into_iter().map(|(to, function)| (at, to, function)));
        }
    }
    found
}

/// Why the plan placed no machine for ready job `key`, said when that changes: it goes to the first of its machines that takes it.
fn unplanned(walker: &mut Walker, dir: &str, key: &str, why: String) {
    if walker.unplanned.get(key) != Some(&why) {
        if crate::prefetch::named(FsPath::new(dir)) {
            warn!("{dir}: {key} isn't planned: {why}; it goes to the first of its machines that takes it");
        }
        crate::private_io::diagnose(FsPath::new(dir), || format!("{key} isn't planned: {why}"));
        walker.unplanned.insert(key.to_owned(), why);
    }
}

/// What `moves` quotes its waiting `runs` on, hashed: each machine's runs ahead as its quotes read them, its boot, phase, update, link
/// (to 10 MB/s), installs and timings. Bytes still to come count by the GiB, so a download's progress isn't a change.
fn moves_key(runs: &[&str], pictures: &[placement::Picture]) -> u64 {
    use std::hash::{Hash as _, Hasher as _};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    runs.hash(&mut hasher);
    for picture in pictures {
        let frame = &picture.frame;
        (picture.on.to_string(), &frame.boot_id, &frame.node.phase, frame.serving_gpus, (frame.link_bytes_per_s / 1e7) as u64, picture.ready_at_ms).hash(&mut hasher);
        (frame.update.as_ref().map(|update| &update.state), frame.environments.len(), frame.node.resident.len(), frame.models.len(), picture.ahead.len()).hash(&mut hasher);
        for root in frame.queue.iter().flatten() {
            (&root.run, &root.function, root.running, root.gpu_waits, root.gpu_at_unix_ms, root.width, root.bytes_left >> 30).hash(&mut hasher);
        }
        for timed in frame.times.iter().flatten() {
            (&timed.function, timed.runs.len()).hash(&mut hasher);
        }
    }
    hasher.finish()
}

/// How many times a quote's read that may answer if asked again is asked, backing off between (1, 2, 4, 8 s).
const QUOTE_ATTEMPTS: u32 = 5;
/// A quote going longer than this says so, and what it's waiting on, in the project's walk log.
const LONG_QUOTE: std::time::Duration = std::time::Duration::from_secs(60);

/// The code of a job that no machine gave a quote.
const UNQUOTED: &str = "quote_unavailable";

/// Why a job has no quote; `gave_up`: its reads didn't answer after every attempt, so the job fails at its turn, never waits on.
/// `silent`: the machines of its that didn't answer, which its failure names.
#[derive(Clone)]
struct Unquoted {
    code: &'static str,
    why: String,
    gave_up: bool,
    silent: Vec<String>,
}

/// Something a walker started came to its end.
enum Done {
    Sent { id: usize, key: String, ask: Arc<Ask>, name: String, kind: String, inputs: Option<String>, result: Result<(), Error> },
    Made { id: usize, ask: String, name: String, kind: String, inputs: Option<String>, result: Result<(), Error> },
    Landed { job: String, landed: Followed },
    /// All that was on its way here from a run came, or won't.
    Arrived { name: Option<String>, result: Result<(), Error> },
    Ahead,
    /// A ready job's quote, read off the walk's turn (`Walker::quoting`).
    Quoted { key: String, quotable: Result<placement::Job, Unquoted> },
    /// A waiting job's quote (`Walker::foreseeing`).
    Foreseen { key: String, quotable: Result<placement::Job, Unquoted> },
}

/// What a queued job's machine can fetch before its turn: a function as its text names it, on the machine the plan placed it on.
#[derive(Clone)]
struct Wanted {
    machine: On,
    hub: String,
    with: String,
    kind: String,
    made: Map<String, Value>,
    /// Its render, and its box, whose request there its function's needs rules read (cl-1103).
    ask: String,
    asset: String,
}


/// A run made out, not sent yet, and the quote it goes by.
struct Ready {
    submit: SubmitRun,
    offer: Option<Offer>,
}

/// A run being sent, or a take that waits for rewrites, until that's over.
struct OnTheWay<'a>(&'a Mutex<HashSet<String>>, String);

impl<'a> OnTheWay<'a> {
    fn new(held: &'a Mutex<HashSet<String>>, key: &str) -> Self {
        held.lock().expect("on the way lock").insert(key.to_owned());
        Self(held, key.to_owned())
    }
}

impl Drop for OnTheWay<'_> {
    fn drop(&mut self) {
        self.0.lock().expect("on the way lock").remove(&self.1);
    }
}

/// What a job's turn came to, done once the graph is let go.
enum Act {
    Stands { id: usize, key: String, asset: String, noun: &'static str, number: Option<u32> },
    Unread { id: usize, ask: Arc<Ask>, key: String, asset: String, kind: String, inputs: Option<String>, message: String },
    Send { id: usize, key: String, ask: Arc<Ask>, doc: Arc<Doc>, stand: Arc<Vec<Standing>>, lock: Arc<Lock>, next: Next },
    /// Its machines are all busy: it waits here for one.
    Held { id: usize },
    /// Its quote is being read: it has its turn once that is in (`Done::Quoted`).
    Quoting { id: usize },
    /// Its quote's reads didn't answer after every attempt: it fails, in one line, and never waits on them (xs-199).
    Unquoted { id: usize, ask: Arc<Ask>, key: String, asset: String, kind: String, inputs: Option<String>, code: &'static str, message: String, silent: Vec<String> },
    Tool { id: usize, ask: Arc<Ask>, doc: Arc<Doc>, stand: Arc<Vec<Standing>>, lock: Arc<Lock>, i: usize },
}

/// What a walk did not make, and how to ask for it again.
#[derive(Default)]
struct Missed {
    failed: u32,
    unsent: u32,
    names: BTreeSet<String>,
    on: Vec<On>,
}

/// How often a walk with no network looks again.
const OFFLINE: std::time::Duration = std::time::Duration::from_secs(15);

/// How often it's looked whether more of a file has come, and the rental that waits for it isn't idle: a third of its idle window.
const KEEPS: std::time::Duration = if cfg!(test) { std::time::Duration::from_millis(500) } else { std::time::Duration::from_secs(5 * 60) };

/// A run followed to its end: its key, the asset, inputs and number it was a try at if it was still owed, and what landing it came to.
struct Followed {
    key: String,
    name: Option<String>,
    inputs: Option<String>,
    run: Option<u64>,
    /// When it ended, what is on its way here from it.
    landed: Result<Result<Option<(RunId, Option<Coming>)>, Error>, Error>,
    /// Why its take is shorter than it was asked for: it's there to be seen, and failed for whatever waited for all of it.
    short: Option<Error>,
}

impl Walk {
    fn new(api: &Arc<Api>, project: &Arc<Project>) -> Self {
        Self {
            host: Host::for_project(api, &project.id),
            project: project.clone(),
            began: Instant::now(),
            tally: Mutex::default(),
            cut: Mutex::default(),
            stays: Mutex::default(),
            on_the_way: Mutex::default(),
            looking: Default::default(),
            missed: Mutex::default(),
            faults: Mutex::default(),
            stopped: Mutex::default(),
            fell_back: Mutex::default(),
            replaced: Mutex::default(),
            measuring: AtomicBool::new(false),
            clips: Mutex::new(HashMap::new()),
            ended: Mutex::default(),
        }
    }

    /// The walk's first failure as its last word when it made or missed more than that one: how far it got, and the command for the rest.
    fn last_word(&self, first: Error) -> Error {
        let tally = self.tally.lock().expect("tally lock");
        let missed = self.missed.lock().expect("missed lock");
        let made = tally.takes + tally.versions;
        let total = made + missed.failed + missed.unsent;
        if total <= 1 {
            return first;
        }
        let unsent = match missed.unsent {
            0 => String::new(),
            n => format!(" and {n} weren't sent"),
        };
        let said = format!("Rendered {made} of {total}: {} failed{unsent}. {}", missed.failed, first.message);
        // What renders the rest again, from where it was asked.
        let what = missed.names.iter().cloned().collect::<Vec<_>>().join(" ");
        let on = missed.on.iter().map(ToString::to_string).collect::<Vec<_>>().join(",");
        let on = if on.is_empty() { String::new() } else { format!(" --on {on}") };
        let first = first.into_inner();
        let mut error = Error::new(first.kind, "render_incomplete", said).cause(first.cause.unwrap_or(first.code));
        if !what.is_empty() {
            error = error.next(format!("cozy render {what}{on}"));
        }
        error.next.extend(first.next.into_iter().take(1));
        error
    }

    /// Records what `ask` is, for the last word.
    fn asked_of(&self, ask: &Ask) {
        let mut missed = self.missed.lock().expect("missed lock");
        for on in &ask.target.on {
            if !missed.on.contains(on) {
                missed.on.push(on.clone());
            }
        }
    }

    /// Take `key` of `name`, of render `ask`, isn't sent, as no machine it could go to takes it: its box says so.
    fn not_sent(&self, ask: &str, key: &str, name: &str) {
        let error = self.why_not_sent(ask);
        {
            let mut missed = self.missed.lock().expect("missed lock");
            missed.unsent += 1;
            missed.names.insert(name.to_owned());
        }
        self.keep_failed(Some(key), name, "", None, None, &error);
        keep_job(self.folder(), self.project.jobs.ended(Job { id: key.to_owned(), asset: name.to_owned(), state: JobState::NotSent, ..Job::default() }));
    }

    fn why_not_sent(&self, ask: &str) -> Error {
        let error = |said: &str| Error::new(Kind::Unavailable, "not_sent", said);
        match self.stopped.lock().expect("stopped lock").values().all(|asks| !asks.contains(ask)) {
            true => error("None of this project's machines takes work now.").remedy("Press Render again once one is back, or on a new rental."),
            false => error("Cozy stopped sending to its machine, because its last runs there failed the same way.").remedy("Press Render to try again."),
        }
    }

    /// A run failed `code`, saying `why`, on `machine`. The second alike stops what this walk's renders send there and cancels
    /// what they sent that has not begun: whatever is wrong there, the next run would pay to find it again.
    fn fault(&self, machine: &str, code: &str, why: &str) -> Result<(), Error> {
        let seen = {
            let mut faults = self.faults.lock().expect("faults lock");
            let seen = faults.entry((machine.to_owned(), code.to_owned(), why.to_owned())).or_default();
            *seen += 1;
            *seen
        };
        if seen < 2 {
            return Ok(());
        }
        let lock = self.folder().lock()?;
        let asks: BTreeSet<String> = lock.walk.asks.iter().map(|ask| ask.id.clone()).collect();
        let fresh = {
            let mut stopped = self.stopped.lock().expect("stopped lock");
            let fresh = !stopped.contains_key(machine);
            stopped.entry(machine.to_owned()).or_default().extend(asks.iter().cloned());
            fresh
        };
        if fresh {
            self.say(Told::Warning { message: format!("{seen} runs on {machine} failed the same way, so this render won't send it anything else: {}.", inner(why)), name: None });
        }
        for pending in lock.pending.values().filter(|pending| pending.run > 0 && asks.contains(&pending.ask)) {
            self.host.cancel_unstarted(pending.run, machine);
        }
        Ok(())
    }

    /// `target`'s machines (cl-1175): those it named; for one that named none, where a render naming none goes now beside where it went when
    /// asked, so a machine added or rented since takes it too: a render waiting for disk room goes to the computer added for it.
    /// Err: which machines there are isn't known now, or none may take it, and why.
    fn wider(&self, target: &Target) -> Result<Vec<On>, Error> {
        if !target.any {
            return Ok(target.on.clone());
        }
        let api = self.host.api();
        let now = crate::placement::candidates(
            &api,
            &crate::placement::Work::for_project(Some(&self.project.id)),
        )?
        .machines;
        let mut on = target.on.clone();
        on.extend(now.into_iter().filter(|machine| !target.on.contains(machine)));
        Ok(on)
    }

    /// The machines a take for `target` of render `ask` may be sent to now.
    fn may_go(&self, ask: &str, target: &Target) -> Result<Vec<On>, Error> {
        self.sending(ask, &self.wider(target)?)
    }

    /// The same as it's sent. What can't be said as the project stops is no answer: the walk ends here, and the next start goes on with it.
    async fn goes_to(&self, ask: &str, target: &Target) -> Result<Vec<On>, Error> {
        match self.may_go(ask, target) {
            Err(_) if self.project.is_stopped() => std::future::pending().await,
            known => known,
        }
    }

    /// The machine render `ask` on `new:<sku>` goes to (cl-1066): its one rental, ordered under the ask's key as its first job is sent and
    /// waited on (a slow Hub reads as ordering), the ask and its takes moved there once its Hub takes it. The order is the ask's: once the
    /// ask has ended it buys nothing more, and a cancel that leaves it nothing to make stops it (`stop_jobs`). None: `take` was canceled
    /// meanwhile, so nothing is sent. An ask on `new` with no price agreed rents nothing.
    async fn rented(&self, ask: &Ask, name: &str, take: Option<&str>) -> Result<Option<String>, Error> {
        let Some(order) = &ask.order else {
            return Err(Error::new(Kind::Usage, "quote_unagreed", format!("{name}: a render that rents a machine needs the price you agreed to.")));
        };
        let api = self.host.api();
        api.calcifer.project_store(&self.project.id).and_then(|store| store.admit_new_work()).map_err(|error| Refusal::from(error).0)?;
        let (project, id) = (Arc::downgrade(&self.project), ask.id.clone());
        let over: crate::rentals::Over =
            Arc::new(move || project.upgrade().is_some_and(|project| project.folder.walk_now().is_ok_and(|walk| !walk.walk.asks.iter().any(|mine| mine.id == id))));
        let canceled = || -> Result<bool, Error> {
            let walk = self.folder().walk_now()?;
            let mine = walk.walk.asks.iter().find(|mine| mine.id == ask.id);
            Ok(mine.is_none_or(|mine| take.is_some_and(|take| !mine.takes.iter().any(|still| still.key == take))))
        };
        let machine = match api.machines.rent_for_render(&order_key(&self.project.id, &ask.id), &ask.target.hub, order, over).await {
            Ok(machine) => machine,
            Err(_) if canceled()? => return Ok(None),
            Err(error) => return Err(error),
        };
        let on = vec![On::Machine(machine.clone())];
        self.folder().update_walk(|walk| {
            if let Some(mine) = walk.walk.asks.iter_mut().find(|mine| mine.id == ask.id) {
                let was = std::mem::replace(&mut mine.target.on, on.clone());
                mine.takes.iter_mut().filter(|take| take.target.on == was).for_each(|take| take.target.on.clone_from(&on));
            }
        })?;
        Ok(Some(machine))
    }

    /// The render that asked for job `key`.
    fn ask_of(&self, key: &str) -> Option<Ask> {
        let walk = self.folder().walk_now().map(|walk| walk.walk.asks).unwrap_or_default();
        let ask = self.project.walker.lock().expect("walker lock").graph.id_ask(key);
        walk.into_iter().find(|mine| Some(&mine.id) == ask.as_ref())
    }

    /// What job `key`, or what it asks for `on_its_way`, may download to this computer (`RunSpec::downloads`): what its person agreed to, or
    /// whatever their budget has room for where a terminal asked, which is told of it. A yes for the job holds for both, together; one for
    /// what it asks for on its way isn't one for the job.
    fn may_download(&self, key: &str, on_its_way: bool) -> v1::Allowed {
        let Some(ask) = self.ask_of(key).filter(|_| self.host.api().machines.models_budget().is_some()) else { return v1::Allowed::default() };
        if ask.downloads {
            return v1::Allowed::any();
        }
        let agreed = on_its_way.then(|| ask.agreed.get(&beside(key))).flatten().or_else(|| ask.agreed.get(key));
        agreed.cloned().unwrap_or_default()
    }

    /// Job `key` was asked for in a terminal, where nobody is there to agree on its box: it ends with what its machine says.
    fn asks_nobody(&self, key: &str) -> bool {
        self.ask_of(key).is_some_and(|ask| ask.downloads)
    }

    /// Job `key` waits for its person's word: this computer's machine wouldn't download `bytes` of `models` for it, or what it asked for on its
    /// way, without one. Its next turn comes once they agree, or it needn't go here any more (`Walk::released`). What they had agreed to is used up.
    fn waits_for_word(&self, key: &str, name: &str, bytes: u64, models: &[String], on_its_way: bool) -> Result<(), Error> {
        self.folder().update_walk(|walk| {
            for ask in &mut walk.walk.asks {
                ask.agreed.retain(|of, _| of != key && (!on_its_way || *of != beside(key)));
            }
        })?;
        let asks = asks_here(&self.host.api(), bytes, models);
        self.say(Told::Warning { message: format!("{name}: {} {} {}", asks.line, asks.detail, ::api::room::ways(&asks)), name: Some(name.to_owned()) });
        self.project.walker.lock().expect("walker lock").asked.insert(key.to_owned(), Unagreed { asks, beside: on_its_way });
        crate::events::project_settled(&self.folder().dir);
        Ok(())
    }

    /// What waited for a word that isn't needed any more has its turn again: its person agreed, or allows Cozy's models what they need, or it
    /// goes elsewhere now.
    fn released(&self) -> Result<(), Error> {
        if self.project.walker.lock().expect("walker lock").asked.is_empty() {
            return Ok(());
        }
        let api = self.host.api();
        let within = api.machines.models_budget();
        let room = api.machines.frame("local").and_then(|frame| frame.disk).map_or(0, |disk| (disk.free_bytes + disk.reclaimable_bytes).saturating_sub(::api::room::KEPT_FREE));
        let walk = self.folder().walk_now()?;
        // One that the disk had no room for has its turn again once there is some.
        let held: Vec<(String, u64, bool, bool, Option<String>)> = {
            let walker = self.project.walker.lock().expect("walker lock");
            let has_room = |asks: &Asks| asks.short_bytes > 0 && room >= asks.bytes;
            walker.asked.iter().map(|(key, asked)| (key.clone(), asked.asks.bytes, asked.beside, has_room(&asked.asks), walker.graph.id_ask(key))).collect()
        };
        let waits = |(key, bytes, on_its_way, has_room, ask): &(String, u64, bool, bool, Option<String>)| {
            let Some(ask) = walk.walk.asks.iter().find(|mine| Some(&mine.id) == ask.as_ref()) else { return false };
            let here = self.may_go(&ask.id, ask.goes(key)).map_or(true, |on| on.iter().any(On::is_local));
            let agreed = on_its_way.then(|| ask.agreed.get(&beside(key))).flatten().or_else(|| ask.agreed.get(key));
            let agreed = within.is_some() && covers(agreed, *bytes);
            here && !agreed && !has_room && within.is_none_or(|within| within < ::api::room::ENOUGH)
        };
        for (key, ..) in held.iter().filter(|held| !waits(held)) {
            self.project.walker.lock().expect("walker lock").asked.remove(key);
        }
        Ok(())
    }

    /// Where the prompt of job `key` is rewritten, of `on`: not on this computer, if the job itself goes elsewhere and Qwen4 would have to come
    /// here for it. Only to spare a question (cl-1762).
    fn rewrites_on(&self, key: &str, on: &[On]) -> Vec<On> {
        let api = self.host.api();
        let elsewhere = self.project.walker.lock().expect("walker lock").placed.get(key).is_some_and(|placed| !placed.soonest.machine.is_local());
        let qwen4 = crate::vlm::default_qwen4_checkpoint().split('@').next().unwrap_or_default();
        let has = || api.machines.frame("local").is_some_and(|frame| frame.models.iter().any(|model| model.model == qwen4));
        let away: Vec<On> = on.iter().filter(|on| !on.is_local()).cloned().collect();
        let asks = api.machines.models_budget().is_none_or(|within| within < ::api::room::ENOUGH);
        if elsewhere && asks && !away.is_empty() && !has() { away } else { on.to_vec() }
    }

    /// Which of `on` render `ask` may still send to.
    fn sending(&self, ask: &str, on: &[On]) -> Result<Vec<On>, Error> {
        let on = self.live(ask, on)?;
        let on = on.as_slice();
        let stopped = self.stopped.lock().expect("stopped lock");
        if stopped.is_empty() {
            return Ok(on.to_vec());
        }
        let stops = |machine: &str| stopped.get(machine).is_some_and(|asks| asks.contains(ask));
        let left = on.iter().filter(|on| match on {
            On::Machine(machine) => !stops(machine),
            // Whichever machine it would be may be the one.
            _ => !stopped.keys().any(|machine| stops(machine)),
        });
        Ok(left.cloned().collect())
    }

    /// Of `on`, the machines that take work now (cl-920, Paul 11-12: "if those machines are ended then either try a different machine or
    /// tell me to rent a new one"): with every one gone (ended or ending), where a render naming none goes, said once a render.
    fn live(&self, ask: &str, on: &[On]) -> Result<Vec<On>, Error> {
        let api = self.host.api();
        // Each by its name now: a rental asked by a name it had before goes where its order went (cl-1089, cl-1125).
        let on: Vec<On> = (on.iter())
            .map(|on| match on {
                On::Machine(name) => On::Machine(api.calcifer.machine_name_now(name)),
                other => other.clone(),
            })
            .collect();
        let on = on.as_slice();
        let gone: Vec<String> = (on.iter())
            .filter_map(|on| match on {
                On::Machine(name) => api.machines.gone(name),
                _ => None,
            })
            .collect();
        if gone.is_empty() || gone.len() < on.len() {
            return Ok(on.iter().filter(|on| !matches!(on, On::Machine(name) if api.machines.gone(name).is_some())).cloned().collect());
        }
        // The set a render naming none takes, under this project's storage policy. `any` alone is a rental, which never comes uninvited.
        let automatic = crate::placement::candidates(
            &api,
            &crate::placement::Work::fallback(Some(&self.project.id)),
        )?
        .machines;
        if self.fell_back.lock().expect("fell back lock").insert(ask.to_owned()) {
            let set = automatic.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ");
            let gone: Vec<&str> = gone.iter().map(|said| inner(said)).collect();
            self.say(Told::Warning { message: format!("{}. Cozy will send this render to whichever of {set} finishes soonest.", gone.join("; ")), name: None });
        }
        Ok(automatic)
    }

    /// Sizes a function reads are ffprobe's: with files to measure and none here, the walk goes on while Calcifer's start installs it,
    /// or says what goes without and how to install it.
    fn measuring(&self, lock: &Lock) {
        if !self.folder().wants_ffprobe(lock) || self.measuring.swap(true, Ordering::Relaxed) {
            return;
        }
        if crate::tools::installing_ffmpeg() {
            self.say(Told::Said { message: "Installing ffmpeg and ffprobe, which Cozy uses to measure this project's files.".into(), name: None });
        }
        let (api, project) = (self.host.api(), self.project.clone());
        tokio::spawn(async move {
            match Host::new(&api).ffmpeg().await {
                Ok(_) => project.asked.notify_one(),
                Err(error) => drop(project.jobs.told(Told::Warning { message: format!("Cozy has no ffprobe, so tools can't see the sizes of this project's files: {}. Run `cozy doctor --fix`.", inner(&error.message)), name: None })),
            }
        });
    }

    /// What it landed and how long it took, if it landed anything.
    fn rendered(&self) -> Option<Rendered> {
        let tally = self.tally.lock().expect("tally lock").clone();
        (tally.takes + tally.versions > 0).then(|| Rendered { elapsed_ms: self.began.elapsed().as_millis() as u64, ..tally })
    }

    fn folder(&self) -> &Folder {
        &self.project.folder
    }

    /// The digest `renderer`'s release must install (xs-196): the one this project's lock recorded at its first run, else its card's,
    /// recorded now. A card that disagrees with the lock is refused: a published release never changes.
    fn pinned(&self, hub: &str, renderer: &Renderer) -> Result<String, Error> {
        let hub = crate::runs::hub(&self.host.api(), hub);
        let key = format!("{}@{} {hub}", renderer.package, renderer.release);
        let recorded = self.folder().reading_lock(|lock| lock.releases.get(&key).cloned())?;
        match (recorded, renderer.digest.as_str()) {
            (Some(recorded), card) if !card.is_empty() && card != recorded => {
                let said = format!(
                    "{}@{} at {hub} has different files from the release this project used: its digest is now {card}, but the project recorded {recorded}. A published release should never change.",
                    renderer.package, renderer.release
                );
                Err(Error::new(Kind::Conflict, "release_changed", said).remedy("Use another release of this tool, and let its publisher know."))
            }
            (Some(recorded), _) => Ok(recorded),
            (None, "") if api::builtins::is_builtin(&renderer.package) => Ok(String::new()),
            (None, "") => {
                let said = format!("Cozy doesn't know which files {}@{} has, so it can't check them.", renderer.package, renderer.release);
                Err(Error::new(Kind::Conflict, "release_unpinned", said).remedy("Install the tool again."))
            }
            (None, card) => {
                self.folder().update_lock(|lock| drop(lock.releases.insert(key, card.to_owned())))?;
                Ok(card.to_owned())
            }
        }
    }

    /// The release that `renderer` runs from, staging a locally installed `.wasm` so Engine
    /// can run completely offline.
    fn release_source(
        &self,
        hub: &str,
        renderer: &Renderer,
        staged: &mut Vec<StagedInput>,
    ) -> Result<v1::Release, Error> {
        let host_api = self.host.api();
        if let Some(installed) = host_api.packages.installed_as(&renderer.package, &renderer.release) {
            // One's own changes as it's worked on; one from a Hub is held to what this project used first.
            let digest = match host_api.packages.own_version(&renderer.package) {
                Some(_) => installed.digest.clone(),
                None => self.pinned(hub, renderer)?,
            };
            let (card_digest, wasm_inputs) = installed.stage_card()?;
            staged.extend(wasm_inputs);
            return Ok(v1::Release {
                package: renderer.package.clone(),
                release: installed.version,
                digest,
                card: card_digest,
            });
        }
        Ok(v1::Release::of(&renderer.package, &renderer.release, &self.pinned(hub, renderer)?))
    }

    /// What has landed, measured: a cut and a function read those sizes, and a film is judged by its frames.
    fn measure(&self) -> Result<(), Error> {
        self.folder().measure(&mut self.folder().lock()?)
    }

    /// Measure the files the walk made here, or that landed before ffprobe was available.
    fn measure_at_end(&self) {
        if let Err(error) = self.measure() {
            warn!("measuring a project's files: {}", error.code);
        }
    }

    /// Publish and keep the old board before another request can admit a new walk.
    fn end(&self, walking: &mut bool, error: Option<Error>, following: &tokio::task::JoinHandle<()>) {
        following.abort();
        let asks = std::mem::take(&mut *self.ended.lock().expect("ended lock"));
        let ended = api::calcifer::project::Ended { error, rendered: self.rendered(), asks };
        let board = self.project.jobs.end(self.began.elapsed().as_millis() as u64, ended);
        if let Err(error) = self.folder().keep_board(&board) {
            warn!("keeping a render's board: {}", error.code);
        }
        *walking = false;
        // What a delete set aside waited for its renders to read it: looked at now.
        purge::opened(&self.project.id, &self.project.folder);
    }

    /// A render has nothing more that can go: each cut it ends on is said, and it is done.
    async fn finish(&self, id: &str) -> Result<(), Error> {
        {
            let walker = self.project.walker.lock().expect("walker lock");
            let open: Vec<&str> = walker.graph.open_jobs().into_iter().map(|job| &walker.graph.jobs[job]).filter(|job| job.ask == id).map(|job| job.asset.as_str()).collect();
            if !open.is_empty() {
                crate::private_io::warn_of(&self.folder().dir, "a render finishes with jobs still open", || format!("{open:?}"));
            }
        }
        let asks = self.folder().walk_now()?.walk.asks;
        if let Some(ask) = asks.iter().find(|ask| ask.id == id)
            && let Ok(doc) = self.folder().asked(ask).and_then(|written| Doc::asked(self.folder(), &written))
            && (0..doc.assets.len()).any(|i| doc.tool(i) == Some(Tool::Cut))
        {
            self.measure()?;
            let lock = self.folder().lock()?;
            let stand = doc.stand(&lock);
            self.say_cuts(&doc, &stand).await?;
        }
        // Under `walking`, as an ask keeps its words and joins: one asked now of the same words keeps them.
        // The gate, then `walking`, then the writer: its read first, so the writes under `walking` are granted beside it and never queue.
        let _read = vault::read_gate(&self.project.root).await?;
        let _walking = self.project.walking.lock().expect("walking lock");
        let asks = self.folder().walk_now()?.walk.asks;
        let words = asks.iter().find(|ask| ask.id == id).map(|ask| &ask.digest).filter(|digest| !asks.iter().any(|ask| ask.id != id && &ask.digest == *digest));
        // All it made is saved: a restart that still finds it ends it again.
        self.folder().soon(|| {
            if let Some(digest) = words {
                self.project.walker.lock().expect("walker lock").readings.remove(digest);
                self.folder().drop_snapshot(digest);
            }
            // What of it nobody ended can't be made any more, and says so. What was canceled a moment ago needn't: whoever did says it (`stop_jobs`).
            let left: Vec<(String, bool)> = {
                let walker = self.project.walker.lock().expect("walker lock");
                asks.iter().filter(|ask| ask.id == id).flat_map(|ask| &ask.takes).map(|take| (take.key.clone(), walker.graph.canceled(&take.key))).collect()
            };
            let boxes = self.folder().reading_boxes(written::Written::names)?;
            self.folder().update_lock(|lock| {
                for (key, canceled) in &left {
                    match canceled {
                        true => lock.leaves(key, Left::Canceled),
                        false => _ = lock.fails(key, "", Failed::of(lost_sight()), |name| boxes.contains(&name_key(name))),
                    }
                }
                lock.finishes(id);
            })
        })?;
        // What never went is over by now too.
        chat_work::go_on(&self.host.api(), &self.project);
        chat_line::go_on(&self.host.api(), &self.project);
        let mut ended = self.ended.lock().expect("ended lock");
        if !ended.iter().any(|done| done == id) {
            ended.push(id.to_owned());
        }
        Ok(())
    }

    /// `run` sent under `key`. A machine that answers no connect has recorded nothing, so it is asked
    /// again under that key; one its Hub says stopped or ended is refused at once.
    async fn send_run(&self, key: &str, run: SubmitRun) -> Result<Run, Error> {
        let run = self.of_project(run);
        self.again(|| self.host.submit(key, run.clone())).await
    }

    /// `run` as one of its project's.
    fn of_project(&self, run: SubmitRun) -> SubmitRun {
        SubmitRun { project: Some(self.project.id.clone()), out: Some(landing(&self.project.root)), ..run }
    }

    /// `ask`, and again while its machine answers no connect or the Hub doesn't answer, each attempt said. Everything asked this way
    /// is a read, or goes under a key.
    async fn again<T, F: Future<Output = Result<T, Error>>>(&self, ask: impl Fn() -> F) -> Result<T, Error> {
        let (mut backoff, mut said) = (tensorfs::fetch::Backoff::call(), false);
        loop {
            let e = match ask().await {
                Err(e) if e.transient() => e,
                answer => return answer,
            };
            if let Some((wait, message)) = backoff.again(&e.message, false, e.retry_after_s.map(std::time::Duration::from_secs)) {
                self.say(Told::Warning { message, name: None });
                tokio::time::sleep(wait).await;
                continue;
            }
            // This computer with no network tells nothing of its machine, and its job is never failed for it: it goes when the network does.
            if !(self.elsewhere() && !self.host.online().await) {
                let message = backoff.spent(&e.message);
                return Err(e.with_message(message));
            }
            if !std::mem::replace(&mut said, true) {
                self.say(Told::Warning { message: format!("{}. This computer is offline, so the render will carry on once it's back online.", inner(&e.message)), name: None });
            }
            tokio::time::sleep(OFFLINE).await;
        }
    }

    fn say(&self, told: Told) {
        keep_job(self.folder(), self.project.jobs.told(told));
    }

    /// The board as the lock stands now, with the times last quoted.
    fn sync(&self) {
        if let Err(error) = sync_jobs(&self.project, |number| self.host.numbered(number)) {
            crate::private_io::warn_of(&self.folder().dir, &format!("its board isn't kept ({})", error.code), || error.message.clone());
        }
        // What's queued is in neither file, so no write says a job left it.
        if std::mem::take(&mut self.project.walker.lock().expect("walker lock").graph.ended) {
            crate::events::project_settled(&self.folder().dir);
        }
    }

    /// `name` stands as it is: no new version comes of its render.
    fn stands(&self, key: &str, name: &str, noun: &str, number: u32, why: String) {
        let path = self.folder().lock().ok().and_then(|lock| main_path(&lock, &lock.asset(name)?.version(number)?.files));
        keep_job(
            self.folder(),
            self.project.jobs.ended(Job {
                id: key.to_owned(),
                asset: name.to_owned(),
                state: JobState::Done,
                noun: noun.to_owned(),
                number: Some(number),
                why: Some(why),
                path,
                ..Job::default()
            }),
        );
    }

    /// Gives each ready job its turn as it comes up, each sending, making or following on its own so none holds up another, and goes on
    /// as each ends or something is asked, until nothing is owed and its terminal board is kept.
    async fn go(&self, following: &tokio::task::JoinHandle<()>) -> Result<(), Error> {
        // What it was asked of by a rental's handle, renamed while no walk went, goes to the Hub's name for it (cl-1106).
        if let Err(e) = renders_follow(&self.host.api(), self.folder()) {
            crate::private_io::warn_of(&self.folder().dir, &format!("its renders keep the names they were asked of ({})", e.code), || e.message.clone());
        }
        let (mut first, mut followed) = (None, HashSet::new());
        let mut work: FuturesUnordered<BoxFuture<'_, Done>> = FuturesUnordered::new();
        // No quote is going yet: one an earlier walk left ended with it.
        {
            let mut walker = self.project.walker.lock().expect("walker lock");
            walker.quoting.clear();
            walker.foreseeing.clear();
        }
        // A project's revision moved (this Calcifer's commit, or another program's its folder watch saw): what was deleted stops.
        let mut edits = crate::events::edits();
        // A machine's Status moved (a run started or ended, bytes came, a machine came or went): a job held for a machine, or a run
        // waiting on one, is placed again (cl-1107).
        let mut machines = self.host.api().calcifer.machines_changed();
        // A machine became ready or ended: what isn't sent yet is placed again.
        let mut arrivals = self.host.api().machines.arrivals.subscribe();
        // A walk before this one's versions whose files are on their way: it isn't over until they're here, or never come.
        let walk = self.folder().walk_now()?;
        for (number, coming) in walk.walk.runs {
            if walk.pending.values().any(|pending| pending.run == number) {
                continue;
            }
            let Some(run) = self.host.numbered(number) else { continue };
            let name = coming.as_ref().map(|coming| coming.name.clone());
            work.push(async move { Done::Arrived { name, result: self.arrived_owed(&run.id, coming).await } }.boxed());
        }
        loop {
            self.in_place()?;
            // A lock that has the project waits for this walk to end. A landing that it refuses stays owed, and would be tried again at once, for ever.
            drop(vault::read_gate(&self.project.root).await?);
            self.deletions()?;
            self.joined(&mut first).await?;
            self.arrivals(&mut first)?;
            while self.turns(&mut work, &mut first).await? {}
            for (key, pending) in self.folder().walk_now()?.pending {
                if !self.on_the_way.lock().expect("on the way lock").contains(&key) && followed.insert(key.clone()) {
                    let job = pending.job_of(&key).to_owned();
                    work.push(async move { Done::Landed { job, landed: self.follow(key).await } }.boxed());
                }
            }
            // What waits for another's output is placed too, so its machine fetches ahead for it.
            if !self.project.walker.lock().expect("walker lock").graph.has_ready() {
                let unquoted = self.plan(false).await;
                self.quote_later(unquoted, &mut work);
            }
            self.moves().await;
            // What the jobs not sent will run with goes to the machines they're planned on, as each one's upcoming list (cl-967).
            let ahead = self.ahead_jobs();
            for (key, _, wanted) in &ahead {
                let On::Machine(name) = &wanted.machine else { continue };
                let at = (name.clone(), key.clone());
                {
                    let mut walker = self.project.walker.lock().expect("walker lock");
                    if walker.items.contains_key(&at) || !walker.making.insert(at.clone()) {
                        continue;
                    }
                }
                let (key, wanted) = (key.clone(), wanted.clone());
                work.push(async move {
                    let began = std::time::Instant::now();
                    let made = self.item(&key, &wanted).await;
                    crate::private_io::diagnose(&self.folder().dir, || {
                        let said = match &made {
                            Ok(Some((_, function))) => format!("{function} listed"),
                            Ok(None) => "nothing to list".into(),
                            Err(error) => format!("none: {}", error.message),
                        };
                        format!("{key} ahead on {} in {} ms: {said}", wanted.machine, began.elapsed().as_millis())
                    });
                    let item = match made {
                        Ok(item) => item,
                        Err(error) => {
                            crate::private_io::warn_of(&self.folder().dir, &format!("what a box needs isn't fetched ahead ({})", error.code), || format!("{key} on {}: {}", wanted.machine, error.message));
                            None
                        }
                    };
                    let mut walker = self.project.walker.lock().expect("walker lock");
                    walker.making.remove(&at);
                    walker.items.insert(at, item.map(|(item, function)| (wanted.hub.clone(), item, function)));
                    Done::Ahead
                }.boxed());
            }
            self.list_ahead(&ahead);
            self.finish_asks().await?;
            self.sync();
            if work.is_empty() {
                // What is going with nothing following it has ended. What this walker took in is done; an ask that came since is
                // the next turn's, so `over` finds it and the walk goes on.
                let done = {
                    let mut walker = self.project.walker.lock().expect("walker lock");
                    let going: Vec<usize> = (0..walker.graph.jobs.len()).filter(|&id| walker.graph.jobs[id].state == walker::State::Going).collect();
                    going.into_iter().for_each(|id| {
                        crate::private_io::warn_of(&self.folder().dir, "a job was going with nothing following it", || walker.graph.jobs[id].asset.to_string());
                        walker.graph.end(id, End::Done);
                    });
                    // What's ready but held for a machine (its room, cl-1175; its answer) waits below for one to change, never another turn
                    // at once, which would come round again at once, forever.
                    match (walker.graph.has_ready(), walker.held) {
                        (true, true) => None,
                        (true, false) => continue,
                        (false, _) => {
                            for id in walker.graph.open_jobs() {
                                crate::private_io::warn_of(&self.folder().dir, "nothing is going, and a job still waits", || format!("{} for {:?}", walker.graph.jobs[id].asset, walker.graph.waits_for(id)));
                            }
                            Some(walker.joined.clone())
                        }
                    }
                };
                if let Some(done) = done {
                    for ask in self.folder().walk_now()?.walk.asks.into_iter().filter(|ask| done.contains(&ask.id)) {
                        self.finish(&ask.id).await?;
                    }
                    if self.over(&mut first, following)? {
                        return Ok(());
                    }
                    continue;
                }
            }
            loop {
                tokio::select! {
                    Some(done) = work.next() => {
                        self.done(done, &mut work, &mut followed, &mut first)?;
                        break;
                    }
                    () = self.project.asked.notified() => break,
                    Ok(()) = machines.changed() => {
                        let (held, waits) = {
                            let walker = self.project.walker.lock().expect("walker lock");
                            (walker.held, walker.waits)
                        };
                        if held || (waits && self.moves().await) {
                            break;
                        }
                    }
                    Ok(()) = arrivals.changed() => break,
                    Ok(()) = edits.changed() => {
                        if self.deletions()? {
                            break;
                        }
                    }
                }
            }
            while let Some(Some(done)) = work.next().now_or_never() {
                self.done(done, &mut work, &mut followed, &mut first)?;
            }
        }
    }

    /// Each job not sent, with the machine it will most likely go to: its one, else where the last plan placed it; by its key and box.
    fn ahead_jobs(&self) -> Vec<(String, String, Wanted)> {
        let Ok(walk) = self.folder().walk_now() else { return vec![] };
        let walker = self.project.walker.lock().expect("walker lock");
        let Walker { graph, readings, placed, foreseen, unable, asked, past, .. } = &*walker;
        let mut jobs = vec![];
        for id in graph.open_jobs() {
            let job = &graph.jobs[id];
            // One none of whose machines can run it, or that waits for its person's word, fetches nothing ahead anywhere (cl-1175, cl-1279), nor
            // does one past those that are planned.
            if asked.contains_key(&job.key) || job.node == usize::MAX || job.state != walker::State::Waiting || matches!(job.kind, JobKind::Free) || unable.contains_key(&job.key) || past.contains(&id) {
                continue;
            }
            let Some(ask) = walk.walk.asks.iter().find(|ask| ask.id == job.ask) else { continue };
            let Some(reading) = readings.get(&ask.digest) else { continue };
            let target = ask.goes(&job.key);
            let asset = &reading.doc.assets[job.node];
            let machine = match target.on.as_slice() {
                [only] if !target.any => Some(only.clone()),
                _ => placed.get(&job.key).map(|placed| placed.soonest.machine.clone()).or_else(|| foreseen.get(&job.key).cloned().flatten()),
            };
            // With `any`, or none placed yet, where isn't known.
            let Some(machine @ On::Machine(_)) = machine else { continue };
            let with = reading.doc.target(job.node);
            if api::calcifer::tool::is_auto(&with) || asset.refused.is_some() {
                continue;
            }
            let wanted = Wanted { machine, hub: target.hub.clone(), with, kind: asset.kind.clone(), made: asset.made.clone(), ask: ask.id.clone(), asset: asset.name.clone() };
            jobs.push((job.key.clone(), job.asset.clone(), wanted));
        }
        jobs
    }

    /// Each machine's upcoming jobs of this walk, as far as their items are made, in the order they start (`prefetch::Lists`); their rows
    /// on the board, and only theirs.
    fn list_ahead(&self, jobs: &[(String, String, Wanted)]) {
        let api = self.host.api();
        let mut by_machine: HashMap<String, Vec<crate::prefetch::Listed>> = HashMap::new();
        {
            let walker = self.project.walker.lock().expect("walker lock");
            for (key, asset, wanted) in jobs {
                let On::Machine(name) = &wanted.machine else { continue };
                let Some(Some((hub, item, function))) = walker.items.get(&(name.clone(), key.clone())) else { continue };
                let (start_at_ms, fits) = walker.starts.get(key).cloned().unwrap_or((None, vec![]));
                let listed = crate::prefetch::Listed {
                    project: self.project.clone(),
                    asset: asset.clone(),
                    start_at_ms,
                    hub: hub.clone(),
                    item: item.clone(),
                    function: function.clone(),
                    fits,
                };
                by_machine.entry(name.clone()).or_default().push(listed);
            }
        }
        let keys: HashSet<String> = by_machine.values().flatten().map(|listed| listed.item.key.clone()).collect();
        api.machines.lists.set(&api.machines, &self.folder().dir.to_string_lossy(), by_machine);
        self.project.jobs.upcoming_kept(&keys);
    }

    /// What `wanted`'s machine has ready for job `key` (`PUT /v1/upcoming`): the function its text names, else the first of its package
    /// that makes this kind, with its model choices and what its needs rules say its box's render needs of its models (cl-1103); and
    /// the function, as its row says it. None: its package makes nothing of the kind.
    /// Local code is installed there first, as a call's is. A project's published code and its models are the machine's, as every
    /// project's are (Paul, 11-13); an encrypted project's local code goes with the run that calls it.
    async fn item(&self, key: &str, wanted: &Wanted) -> Result<Option<(v1::Predicted, String)>, Error> {
        let Wanted { machine, hub, with, kind, made, ask, asset } = wanted;
        let package = self.host.package(hub, with, &self.folder().dir, std::slice::from_ref(machine), key, None).await?;
        let Some(renderer) = package.first_making(kind) else { return Ok(None) };
        let source = v1::Source::Release(v1::Release::of(&renderer.package, &renderer.release, &self.pinned(hub, &renderer)?));
        let asking = Asking::asked(self.folder(), ask);
        let request = asking.as_ref().and_then(|asking| asking.request(asset, &package, &renderer.function));
        let mut spec = predicted(&renderer, made, request, self.project.draft_seed(asset), source)?;
        // Its LoRAs at the strengths its render's record gives them (cl-1281).
        let _ = crate::hub::models::recommended(&self.host.api().machines, hub, &mut [&mut spec.models]).await;
        // Its files as its run lists them, which that run writes there: the item is its request to the byte (cl-1123).
        if let Some(asking) = &asking {
            spec.inputs = predicted_inputs(self.folder(), &asking.lock, &spec).0;
        }
        let connected = crate::private_io::of_path(&self.folder().dir)?.is_some_and(|scope| !scope.storage.ordinary);
        Ok(Some((v1::Predicted { key: key.to_owned(), spec, interface: None, connected }, package.name.clone() + "/" + &renderer.function)))
    }

    /// Job `key` as its machines `on` quote it: the function its tool names, with `made`'s choices, its package read with nothing done on
    /// any machine for it (`job_of`); else why not. `asked`: its box, whose render's request its needs rules read (cl-1103).
    #[allow(clippy::too_many_arguments)]
    async fn quotable(&self, key: String, on: Vec<On>, hub: &str, with: &str, made: Map<String, Value>, asked: Option<(&Asking, &str)>, rewriter: &EnhancerMode) -> Result<placement::Job, Unquoted> {
        let (began, job, dir) = (std::time::Instant::now(), key.clone(), self.folder().dir.clone());
        let stages = Arc::new(Mutex::new(crate::stages::Stages::default()));
        // A read that may answer if asked again is, as any call (retry-standard-api-practice): backing off, each attempt said.
        let attempts = async {
            let mut attempt = 1;
            loop {
                match job_read(&self.host, &dir, key.clone(), on.clone(), hub, with, made.clone(), asked).await {
                    Err(Unquotable::Again(why)) if attempt < QUOTE_ATTEMPTS => {
                        let wait = std::time::Duration::from_secs(1 << (attempt - 1));
                        crate::private_io::warn_of(&dir, &format!("a quote's attempt {attempt}/{QUOTE_ATTEMPTS} failed; again in {} s", wait.as_secs()), || format!("{job} ({with}): {why}"));
                        attempt += 1;
                        tokio::time::sleep(wait).await;
                    }
                    Err(Unquotable::Again(why)) => break Err(Unquoted { code: UNQUOTED, why: format!("Cozy couldn't get an estimate from its machines after {QUOTE_ATTEMPTS} tries: {}", inner(&why)), gave_up: true, silent: vec![] }),
                    Err(Unquotable::Not(why)) => break Err(Unquoted { code: UNQUOTED, why, gave_up: false, silent: vec![] }),
                    Ok((mut job, package)) => {
                        // Asked of a person only where it goes to their own computer, and its models have less than Cozy needs.
                        let asks = self.host.api().machines.models_budget().is_none_or(|within| within < ::api::room::ENOUGH);
                        if let Some((asking, name)) = asked.filter(|_| asks && job.on.iter().any(On::is_local)) {
                            job.here = reads_here(&self.host, &dir, hub, asking, name, &made, rewriter, &package, &job).await;
                        }
                        break Ok(job);
                    }
                }
            }
        };
        let quoting = crate::stages::recorded(stages.clone(), attempts);
        tokio::pin!(quoting);
        let long = tokio::time::sleep(LONG_QUOTE);
        tokio::pin!(long);
        let mut said_long = false;
        let quoted = loop {
            tokio::select! {
                quoted = &mut quoting => break quoted,
                () = &mut long, if !said_long => {
                    said_long = true;
                    let going = stages.lock().expect("stages lock").said();
                    crate::private_io::warn_of(&dir, &format!("a quote is still going after {} s", LONG_QUOTE.as_secs()), || format!("{job} ({with}): {going}"));
                }
            }
        };
        crate::private_io::diagnose(&dir, || {
            let said = match &quoted {
                Ok(quoted) => quoted.function.clone(),
                Err(unquoted) => format!("none: {}", unquoted.why),
            };
            let stages = stages.lock().expect("stages lock").said();
            format!("quote {job} ({with}) in {} ms: {said} ({stages})", began.elapsed().as_millis())
        });
        quoted
    }

    /// Its runs waiting for a machine, in its queue, held here while it updates, or started there on its CPU alone while their GPU work
    /// waits (cl-1107), each moved to another of its machines that would finish it clearly sooner (cl-1073, Paul 11-16: an LTX run
    /// waited 40 minutes in chartreux's queue behind runs still loading their weights while kamitsure could run it): the same run
    /// (`Calcifer::move_to`). Where it waits is quoted as if asked again with what holds that machine now; it leaves only for a finish
    /// clearly sooner (`plan::clearly_sooner`), what it fetched there given up, and never goes back to a machine it left. Whether one
    /// moved. While one waits, each machine's report asks again (`go`).
    async fn moves(&self) -> bool {
        let Ok(walk) = self.folder().walk_now() else { return false };
        let api = self.host.api();
        let quotables = self.project.walker.lock().expect("walker lock").quotables.clone();
        let mut sent_or_held = vec![];
        for (key, pending) in walk.pending.iter().filter(|(_, pending)| pending.run > 0 && pending.target.on.len() > 1) {
            let Some(run) = self.host.numbered(pending.run) else { continue };
            // Accepted by its machine, whose picture says whether it waits there; or held here for it (its machine updating).
            let sent = run.accepted_at_ms.is_some();
            let waits = match sent {
                true => matches!(run.machine_state.as_deref(), Some("queued" | "starting" | "running")),
                false => run.status == RunStatus::Queued && run.started_at_ms.is_none(),
            };
            let waits = waits && run.settled_at_ms.is_none() && !api.calcifer.moving(&run.id);
            let (true, Some(machine), Some(job)) = (waits, run.machine, quotables.get(pending.job_of(key))) else { continue };
            // Between rentals and added machines: a run for this computer is made for it (its project's private storage), and one
            // made for another isn't.
            let Ok(on) = self.may_go(&pending.ask, &pending.target) else { continue };
            let on: Vec<On> = on.into_iter().filter(|on| !on.is_local()).collect();
            if machine == "local" || on.len() < 2 {
                continue;
            }
            sent_or_held.push((key.clone(), pending.job_of(key).to_owned(), run.id, On::Machine(machine), sent, placement::Job { on, ..job.clone() }));
        }
        let mut pictures = vec![];
        let now = now_ms();
        if !sent_or_held.is_empty() {
            let jobs: Vec<placement::Job> = sent_or_held.iter().map(|(.., job)| job.clone()).collect();
            let machines = placement::machines_of(&jobs);
            let scope = jobs.iter().find_map(|job| job.scope.clone());
            for picture in placement::pictures(&api, &machines, false, now).await.into_iter().flatten() {
                pictures.push(placement::scoped_picture(&api, &picture, scope.as_ref()).await);
            }
        }
        // Of those sent, the ones its machine's picture lists queued, or running on its CPU alone while their GPU work waits. Running
        // with it begun, or on a machine that doesn't say, it stays.
        let waiting: Vec<_> = (sent_or_held.into_iter())
            .filter_map(|(key, of, id, held, sent, job)| {
                let unbegun = match sent {
                    false => false,
                    true => {
                        let queue = pictures.iter().find(|picture| picture.on == held)?.frame.queue.as_ref()?;
                        let root = queue.iter().find(|root| crate::store::calcifer_id(&root.run) == id.as_str())?;
                        if root.running && !root.gpu_waits {
                            return None;
                        }
                        root.running
                    }
                };
                Some((key, of, id, held, sent, unbegun, job))
            })
            .collect();
        self.project.walker.lock().expect("walker lock").waits = !waiting.is_empty();
        if waiting.is_empty() {
            return false;
        }
        // Quoted again only when what a quote reads changed since: with no change, time alone moves no finish against another.
        let seen = moves_key(&waiting.iter().map(|(_, _, id, ..)| id.as_str()).collect::<Vec<_>>(), &pictures);
        if std::mem::replace(&mut self.project.walker.lock().expect("walker lock").moves_seen, seen) == seen {
            return false;
        }
        let jobs: Vec<placement::Job> = waiting.iter().map(|(.., job)| job.clone()).collect();
        placement::benched(&api, &jobs, pictures.iter_mut());
        let frames: Vec<&api::machine::StatusFrame> = pictures.iter().map(|picture| &picture.frame).collect();
        let mut moved = false;
        for (key, of, id, held, sent, unbegun, job) in waiting {
            let left: Vec<On> = self.project.walker.lock().expect("walker lock").left.get(&of).cloned().unwrap_or_default();
            let mut offers = vec![];
            for picture in pictures.iter().filter(|picture| job.on.contains(&picture.on) && (picture.on == held || !left.contains(&picture.on))) {
                let mut picture = picture.clone();
                if picture.on == held && sent {
                    picture.frame.queue.get_or_insert_default().retain(|root| crate::store::calcifer_id(&root.run) != id.as_str());
                }
                let mut ask = placement::asked(&job, placement::prior(&api, &picture, &job).await);
                placement::formula(&mut ask, job.cost.as_deref(), &picture);
                api::estimate::learn_reads(&frames, &mut ask);
                offers.extend(placement::quote(&picture, &[ask], now));
            }
            let Some(here) = offers.iter().find(|offer| offer.machine == held && offer.fits) else { continue };
            let Some(sooner) = placement::soonest(&offers, now).filter(|offer| offer.machine != held && plan::clearly_sooner(offer, here, now)) else { continue };
            let to = sooner.machine.to_string();
            if !api.calcifer.move_to(&id, &to, unbegun) {
                continue;
            }
            moved = true;
            let said = offers.iter().map(|offer| placement::said(offer, now)).collect::<Vec<_>>().join("; ");
            if crate::prefetch::named(&self.folder().dir) {
                info!("{}: {key} moves from {held} to {to}: {said}", self.folder().dir.display());
            }
            crate::private_io::diagnose(&self.folder().dir, || format!("{key} moves from {held} to {to}: {said}"));
            self.host.placed(&self.project.id, &id, &sooner.placed());
            self.host.quoted(&id, sooner.quoted());
            {
                let mut walker = self.project.walker.lock().expect("walker lock");
                walker.left.entry(of.clone()).or_default().push(held);
                walker.sent.insert(of, sooner.clone());
            }
        }
        moved
    }

    /// Places the jobs not sent yet (cl-967): the nearest `plan::PLANNED` for each set of machines, so that many for busy ones hold up none
    /// for another; as many again of each priority, and of those not ready yet (cl-1791). What waits for a machine that can run it is
    /// looked at beside them, as it holds up nothing either. Every machine is pictured from the Status it pushed, each
    /// job beginning once what it reads ends, ahead of it on each machine the runs sent there that it hasn't accepted yet. A ready job's
    /// place is where it goes at its turn; one waiting for another's output, where its weights are fetched ahead, else the first of its
    /// machines, as a ready one goes at its turn. A ready job waits for its package to say what it calls, but not for its install, which
    /// would hold every job of the turn (owner, cl-973). Returned to be quoted in the walk's work (`quote_later`): the ready jobs whose
    /// install is going, and the waiting jobs not quoted yet, whose package is read statically (cl-905: its install neither holds its
    /// quote nor waits for a wake to place it). Each ready job's line says where it goes and why, or why no machine was planned: then it
    /// goes to the first of its machines that takes it. `update`: as `placement::pictures`.
    async fn plan(&self, update: bool) -> Vec<Unsent> {
        let Ok(walk) = self.folder().walk_now() else { return vec![] };
        let dir = self.folder().dir.display().to_string();
        let named = crate::prefetch::named(&self.folder().dir);
        let by_settings = self.host.api().machines.prompt_enhancer();
        let (unsent, ends, foreseen, going) = {
            let mut walker = self.project.walker.lock().expect("walker lock");
            let mut past = HashSet::new();
            let graph = &walker.graph;
            // One being sent keeps what it was quoted and where it was placed.
            let going: HashSet<String> = (graph.open_jobs().into_iter()).filter(|&id| graph.jobs[id].state == walker::State::Going).map(|id| graph.jobs[id].key.clone()).collect();
            let ready: HashSet<usize> = graph.ready(usize::MAX).into_iter().collect();
            let mut nearer: HashMap<(bool, v1::Priority, Vec<On>), usize> = HashMap::new();
            let unsent: Vec<Unsent> = (graph.open_jobs().into_iter())
                .filter(|&id| graph.jobs[id].state == walker::State::Waiting)
                .filter_map(|id| {
                    let job = &graph.jobs[id];
                    if job.node == usize::MAX || matches!(job.kind, JobKind::Free) {
                        return None;
                    }
                    let ask = walk.walk.asks.iter().find(|ask| ask.id == job.ask)?;
                    let take = ask.takes.iter().find(|take| take.key == job.key);
                    let priority = take.map(folder::Take::priority).unwrap_or_default();
                    let target = ask.goes(&job.key);
                    let reading = walker.readings.get(&ask.digest)?;
                    let asset = reading.doc.assets.get(job.node)?;
                    let (with, made) = match reading.doc.target(job.node) {
                        // Which model makes it is asked at its turn. From then on it's planned as any other.
                        with if api::calcifer::tool::is_auto(&with) => walker.routes.get(&job.key).map(|plan| (plan.tool.clone(), plan.made()))?,
                        with => (with, asset.made.clone()),
                    };
                    Some(Unsent { id, key: job.key.clone(), asset: job.asset.clone(), ask: ask.id.clone(), target: target.clone(), with, made, needs: job.needs.clone(), ready: ready.contains(&id), priority, rewriter: rewriter_of(take, asset, &by_settings) })
                })
                .filter(|unsent| {
                    if walker.unable.contains_key(&unsent.key) || walker.waiting.contains(&unsent.key) {
                        return true;
                    }
                    let alike = nearer.entry((unsent.ready, unsent.priority, unsent.target.on.clone())).or_default();
                    *alike += 1;
                    let looks = *alike <= plan::PLANNED;
                    if !looks {
                        past.insert(unsent.id);
                    }
                    looks
                })
                .collect();
            // When the jobs they read that went already end, as their machines were quoted.
            let ends: HashMap<usize, Option<i64>> = (unsent.iter().flat_map(|unsent| unsent.needs.iter().copied()))
                .filter_map(|need| Some((need, walker.sent.get(&graph.jobs[need].key)?.finish_at_ms)))
                .collect();
            walker.past = past;
            (unsent, ends, walker.foreseen.clone(), going)
        };
        if unsent.is_empty() {
            return vec![];
        }
        let kept = |key: &String| going.contains(key) || unsent.iter().any(|unsent| unsent.key == *key);
        // What each asks of a machine, read once, in the walk's work: a ready job's from its package now, a waiting one's statically.
        // None is read on this turn, which would hold every job, landing and arrival of the walk while one read waits (xs-199).
        let (known, foresee): (HashSet<String>, HashSet<String>) = {
            let walker = self.project.walker.lock().expect("walker lock");
            let known = walker.quotables.keys().chain(&walker.quoting).chain(walker.unquoted.keys()).cloned().collect();
            let foresee = (unsent.iter().filter(|unsent| !unsent.ready))
                .filter(|unsent| !walker.quotables.contains_key(&unsent.key) && !walker.foreseeing.contains(&unsent.key))
                .map(|unsent| unsent.key.clone())
                .collect();
            (known, foresee)
        };
        let quoting: HashSet<String> = unsent.iter().filter(|unsent| unsent.ready && !known.contains(&unsent.key)).map(|unsent| unsent.key.clone()).collect();
        let quotables = {
            let mut walker = self.project.walker.lock().expect("walker lock");
            let pending: HashSet<&str> = walk.pending.iter().map(|(key, pending)| pending.job_of(key)).collect();
            walker.quotables.retain(|key, _| pending.contains(key.as_str()) || kept(key));
            // A rewrite refused for want of room holds its render only while the same is to rewrite it.
            for unsent in &unsent {
                if let Some(quoted) = walker.quotables.get_mut(&unsent.key) {
                    quoted.rewrite = quoted.rewrite.take().filter(|rewrite| rewrite.mode == unsent.rewriter);
                }
            }
            walker.quotables.clone()
        };
        let jobs: Vec<(usize, placement::Job)> = (unsent.iter().enumerate())
            .filter_map(|(at, unsent)| {
                let job = quotables.get(&unsent.key)?;
                // One whose machines aren't known now isn't planned, nor held by an earlier plan: its turn says what that is (`send`).
                Some((at, placement::Job { on: self.may_go(&unsent.ask, &unsent.target).ok()?, ..job.clone() }))
            })
            .collect();
        // Runs sent that their machines haven't accepted yet wait there ahead of these.
        let ahead: Vec<(On, placement::Job)> = (walk.pending.iter())
            .filter(|(_, pending)| pending.run > 0)
            .filter_map(|(key, pending)| {
                let run = self.host.numbered(pending.run)?;
                if run.accepted_at_ms.is_some() || run.settled_at_ms.is_some() {
                    return None;
                }
                Some((On::Machine(run.machine?), quotables.get(pending.job_of(key))?.clone()))
            })
            .collect();
        let api = self.host.api();
        let now = now_ms();
        let only: Vec<placement::Job> = jobs.iter().map(|(_, job)| job.clone()).collect();
        let mut machines = placement::machines_of(&only);
        for (on, _) in &ahead {
            if !machines.contains(on) {
                machines.push(on.clone());
            }
        }
        let mut pictures = vec![];
        // `local` as this project sees it: what its own runs installed there, read in its scope, as the Render estimate does (cl-1047).
        let scope = only.iter().find_map(|job| job.scope.clone());
        for (on, pictured) in machines.iter().zip(placement::pictures(&api, &machines, update, now).await) {
            match pictured {
                Ok(picture) => pictures.push(placement::scoped_picture(&api, &picture, scope.as_ref()).await),
                Err(why) => {
                    crate::private_io::warn_of(&self.folder().dir, "a machine isn't planned on", || format!("{on}: {why}"));
                    let name = on.to_string();
                    let mut walker = self.project.walker.lock().expect("walker lock");
                    if walker.silent.get(&name) != Some(&why) {
                        crate::private_io::diagnose(&self.folder().dir, || format!("{name} isn't planned on: {why}"));
                        walker.silent.insert(name, why);
                    }
                }
            }
        }
        for (on, job) in &ahead {
            if let Some(m) = plan::index(&pictures, on) {
                let prior = placement::prior(&api, &pictures[m], job).await;
                pictures[m].ahead.push(placement::asked(job, prior));
            }
        }
        // What each function never ran on a machine is timed by its release's benchmarks there (cl-1024).
        placement::benched(&api, jobs.iter().map(|(_, job)| job).chain(ahead.iter().map(|(_, job)| job)), pictures.iter_mut());
        let position: HashMap<usize, usize> = jobs.iter().enumerate().map(|(at, (unsent_at, _))| (unsent[*unsent_at].id, at)).collect();
        let (mut planned, mut rewrites) = (vec![], vec![]);
        for (at, job) in &jobs {
            let unsent = &unsent[*at];
            // One held for its rewriter has no place in the plan, or what it won't download yet would be missing for the others.
            let (rewrite, on) = match job.divider.as_deref().filter(|_| unsent.rewriter != EnhancerMode::Off) {
                // Its package won't make it, whatever its words are: it goes on to end with that (`refused_as_bound`).
                _ if job.refused.is_some() => (vec![], job.on.clone()),
                Some(divider) => placement::divided_on(job, divider, &pictures, now),
                None => (placement::rewrite_without_room(job, &pictures, now), job.on.clone()),
            };
            let machines: Vec<usize> = on.iter().filter(|_| rewrite.is_empty()).filter_map(|on| plan::index(&pictures, on)).collect();
            rewrites.push(rewrite);
            let mut priors = vec![];
            for &m in &machines {
                priors.push(placement::prior(&api, &pictures[m], job).await);
            }
            planned.push(plan::Job {
                ask: placement::asked(job, placement::Prior::default()),
                cost: job.cost.clone(),
                priors,
                machines,
                needs: unsent.needs.iter().filter_map(|need| position.get(need).copied()).collect(),
                after_at_ms: unsent.needs.iter().filter_map(|need| ends.get(need).copied().flatten()).max(),
                after_untimed: unsent.needs.iter().any(|need| ends.get(need).is_some_and(Option::is_none)),
                // Where its weights are fetched ahead: for this walk, else for its box's guess (cl-1104), so the machine a guess made
                // ready is where its render goes unless another finishes it clearly sooner.
                stay: (foreseen.get(&unsent.key).cloned().flatten())
                    .or_else(|| api.machines.lists.guessed_on(&self.folder().dir.to_string_lossy(), &unsent.asset).map(On::Machine))
                    .and_then(|on| plan::index(&pictures, &on)),
            });
        }
        // What each job's function read of its models on any machine: what it fetches on one that holds none of them (cl-967).
        let frames: Vec<&api::machine::StatusFrame> = pictures.iter().map(|picture| &picture.frame).collect();
        for job in &mut planned {
            api::estimate::learn_reads(&frames, &mut job.ask);
        }
        let mut placed = plan::plan(&pictures, &planned, now);
        for ((_, job), placement) in jobs.iter().zip(&mut placed).filter(|((_, job), _)| job.refused.is_some()) {
            placement::refuse(&mut placement.offers, job.refused.as_ref());
            placement.chosen = None;
        }
        let said = |offers: &[Offer]| offers.iter().map(|offer| placement::said(offer, now)).collect::<Vec<_>>().join("; ");
        // What a job none of whose machines can run it says, once each time it changes (cl-1175, cl-1279).
        let (mut roomless, mut rooms) = (vec![], false);
        // Those that nobody is there for, their machines and what each offered.
        let mut alone: Vec<(&Unsent, &Vec<On>, Vec<Offer>)> = vec![];
        let mut walker = self.project.walker.lock().expect("walker lock");
        for (_, unsent) in unsent.iter().enumerate().filter(|(at, _)| !jobs.iter().any(|(planned, _)| planned == at)) {
            walker.waiting.remove(&unsent.key);
            rooms |= walker.unable.remove(&unsent.key).is_some();
        }
        // The models of what was sent to this computer already, or is just being sent: nobody is asked for them twice.
        let sends = walker.placed.iter().filter(|(key, _)| going.contains(*key)).map(|(key, placed)| (key, &placed.soonest));
        let mut coming: HashSet<String> = (walker.sent.iter().chain(sends).filter(|(_, offer)| offer.machine.is_local()))
            .flat_map(|(key, _)| walker.reads.get(key).into_iter().flatten().cloned())
            .collect();
        for (((at, job), placement), rewrite) in jobs.iter().zip(placed).zip(rewrites) {
            let unsent = &unsent[*at];
            let rewriters = crate::enhance::rewriters(&unsent.rewriter, &unsent.with);
            let reads = job.models.iter().map(|model| model.model.clone()).chain(rewriters.iter().cloned()).collect();
            walker.reads.insert(unsent.key.clone(), reads);
            // It may go elsewhere now: what held it back is no longer so (cl-1676).
            if walker.unable.get(&unsent.key).is_some_and(|held| held.on != job.on) {
                walker.unable.remove(&unsent.key);
                rooms = true;
            }
            // Where a waiting job is fetched ahead, said when that changes.
            let ahead = |walker: &mut Walker, on: &On, planned: bool| {
                if walker.foreseen.insert(unsent.key.clone(), Some(on.clone())).flatten().as_ref() != Some(on) {
                    let how = if planned { "planned" } else { "no machine planned" };
                    crate::private_io::diagnose(&self.folder().dir, || format!("{} waits; fetched ahead on {on}, {how}: {}", unsent.key, said(&placement.offers)));
                }
            };
            let Some((_, chosen)) = placement.chosen else {
                walker.placed.remove(&unsent.key);
                walker.starts.remove(&unsent.key);
                // A waiting job none of its machines was planned for goes where a ready one would at its turn: the first of them that can
                // run it, which fetches ahead for it.
                let able = |on: &&On| !placement.offers.iter().any(|offer| offer.unable() && offer.machine == **on);
                match job.on.iter().find(able).filter(|_| !unsent.ready) {
                    Some(first) => ahead(&mut walker, first, false),
                    None => drop(walker.foreseen.remove(&unsent.key)),
                }
                // None of its machines can run it: no room for its weights (cl-1175, Paul 11-17: "stop them from trying to download
                // models they cannot fit"), or no GPU where nothing measured says it runs without one (cl-1279). It waits here, nothing
                // of it sent, until one can, or a rental comes; said once, at its turn. Until then it's on its box.
                let keeping = |offer: &Offer| placement::keeping(offer, if job.goes > 1 { &[] } else { &rewriters });
                let unable = placement::unable(&placement.offers).filter(|_| unsent.ready || !job.on.iter().any(|on| able(&on))).map(keeping);
                let short = placement::roomless(&rewrite);
                if let Some(offer) = short.or(unable.as_ref()) {
                    let was = walker.unable.remove(&unsent.key);
                    let said_already = was.as_ref().is_some_and(|was| was.said);
                    let held = HeldBack { offer: offer.clone(), asks: None, on: job.on.clone(), said: unsent.ready || said_already };
                    rooms |= was.is_none_or(|was| was.shows() != held.shows());
                    if unsent.ready {
                        walker.waiting.remove(&unsent.key);
                        if !said_already {
                            if named {
                                info!("{dir}: {} waits for a machine that can run it: {}", unsent.key, said(short.map_or(&placement.offers[..], std::slice::from_ref)));
                            }
                            let room = held.offer.roomless.as_ref().is_some_and(|disk| !disk.waits && !disk.never()).then(|| "there's room".to_owned());
                            let silent = job.on.iter().filter_map(|on| matches!(on, On::Machine(name) if api.machines.no_answer(name)).then(|| format!("{on} answers")));
                            let until: Vec<String> = room.into_iter().chain(silent).collect();
                            let waits = if until.is_empty() { String::new() } else { format!(" It waits, and goes on by itself once {}.", until.join(" or ")) };
                            roomless.push(Told::Warning { message: format!("{}: {}{}{waits}", unsent.asset, held.line(), held.ways()), name: Some(unsent.asset.clone()) });
                        }
                    }
                    if unsent.ready && walk.walk.asks.iter().any(|ask| ask.id == unsent.ask && ask.unattended) {
                        alone.push((unsent, &job.on, if short.is_some() { rewrite } else { placement.offers.iter().map(keeping).collect() }));
                    }
                    walker.unable.insert(unsent.key.clone(), held);
                    continue;
                }
                if unsent.ready {
                    // Every one of its machines connected and not answering its frame: it waits while they're asked again, placed once one
                    // answers, and fails, naming them, once none has after every attempt (xs-199). Never sent to one that doesn't answer.
                    let silent: Vec<(String, String, bool)> = (job.on.iter())
                        .filter_map(|on| match on {
                            On::Machine(name) => api.machines.not_answering(name).map(|(why, dropped)| (name.clone(), why, dropped)),
                            _ => None,
                        })
                        .collect();
                    if !silent.is_empty() && silent.len() == job.on.len() {
                        let said = silent.iter().map(|(name, why, _)| format!("{name}: {why}")).collect::<Vec<_>>().join("; ");
                        match silent.iter().all(|(_, _, dropped)| *dropped) {
                            true => {
                                walker.waiting.remove(&unsent.key);
                                let silent = silent.into_iter().map(|(name, ..)| name).collect();
                                walker.unquoted.insert(unsent.key.clone(), Unquoted { code: UNQUOTED, why: format!("none of the machines it can use is answering ({said})"), gave_up: true, silent });
                            }
                            false => drop(walker.waiting.insert(unsent.key.clone())),
                        }
                        unplanned(&mut walker, &dir, &unsent.key, format!("none of its machines answers: {said}"));
                        continue;
                    }
                    walker.waiting.remove(&unsent.key);
                    let why = match placement.offers.is_empty() {
                        true => "none of its machines answered".to_owned(),
                        false => said(&placement.offers),
                    };
                    unplanned(&mut walker, &dir, &unsent.key, why);
                }
                continue;
            };
            let silent = walker.waiting.remove(&unsent.key);
            // It waited with a model that was chosen without Qwen4. Now that something can run, Qwen4 is asked first, at its turn.
            if (silent || walker.unable.get(&unsent.key).is_some_and(|held| held.asks.is_none())) && walker.routes.get(&unsent.key).is_some_and(|plan| plan.unasked) {
                walker.routes.remove(&unsent.key);
                walker.quotables.remove(&unsent.key);
                walker.unable.remove(&unsent.key);
                walker.placed.remove(&unsent.key);
                walker.starts.remove(&unsent.key);
                rooms = true;
                continue;
            }
            let goes_here = well_placed(&api, &placement.offers, &chosen, None, "", now).machine.is_local();
            if goes_here {
                let ask = walk.walk.asks.iter().find(|ask| ask.id == unsent.ask);
                // A terminal asks nobody: its render goes on within a budget, saying what it downloads, and ends without one, with what sets it.
                let asks_nobody = ask.is_some_and(|ask| ask.downloads);
                let agreed = ask.and_then(|ask| ask.agreed.get(&unsent.key));
                let within = api.machines.models_budget();
                // So the person is asked before anything is sent, for all of it at once. Where this counts too little, this computer's machine
                // refuses what it would download (`Walk::roomless`).
                let here = pictures.iter().find(|picture| picture.on.is_local());
                let asks = here.and_then(|picture| placement::asks(job, picture, within, &coming)).filter(|asks| within.is_none() || !covers(agreed, asks.bytes));
                let (told, asks) = if asks_nobody && within.is_some() { (asks, None) } else { (None, asks) };
                if let Some(told) = told.filter(|_| unsent.ready && !walker.placed.contains_key(&unsent.key)) {
                    roomless.push(Told::Said { message: format!("{}: {} {}", unsent.asset, told.line, told.detail), name: Some(unsent.asset.clone()) });
                }
                if let Some(asks) = asks {
                    let was = walker.unable.remove(&unsent.key);
                    let said_already = was.as_ref().is_some_and(|was| was.said);
                    if asks_nobody {
                        let again = if asks.budget.is_some() { " Then render it again" } else { "" };
                        let why = format!("{} {} {}{again}", asks.line, asks.detail, ::api::room::ways(&asks)).trim_end_matches('.').to_owned();
                        walker.placed.remove(&unsent.key);
                        walker.unquoted.insert(unsent.key.clone(), Unquoted { code: UNQUOTED, why, gave_up: true, silent: vec![] });
                        continue;
                    }
                    let held = HeldBack { offer: chosen, asks: Some(asks), on: job.on.clone(), said: unsent.ready || said_already };
                    rooms |= was.is_none_or(|was| was.shows() != held.shows());
                    if unsent.ready && !said_already {
                        roomless.push(Told::Warning { message: format!("{}: {}{}", unsent.asset, held.line(), held.ways()), name: Some(unsent.asset.clone()) });
                    }
                    walker.placed.remove(&unsent.key);
                    walker.starts.remove(&unsent.key);
                    walker.foreseen.remove(&unsent.key);
                    walker.unable.insert(unsent.key.clone(), held);
                    continue;
                }
                coming.extend(job.models.iter().chain(&job.here).map(|model| model.model.clone()));
            }
            let was_held = walker.unable.remove(&unsent.key);
            rooms |= was_held.is_some();
            let was_held = was_held.filter(|held| held.asks.is_none()).map(|held| held.offer);
            let fits = placement.offers.iter().filter(|offer| offer.fits).map(|offer| offer.machine.to_string()).collect();
            walker.starts.insert(unsent.key.clone(), (chosen.start_at_ms, fits));
            if !unsent.ready {
                ahead(&mut walker, &chosen.machine, true);
                continue;
            }
            // Where each job goes, said when that changes: what placement weighed, for anyone asking why a job went where it did.
            if walker.placed.get(&unsent.key).is_none_or(|was| was.soonest.machine != chosen.machine) {
                let quoted = said(&placement.offers);
                if named {
                    info!("{dir}: {} goes to {}: {quoted}", unsent.key, chosen.machine);
                }
                crate::private_io::diagnose(&self.folder().dir, || format!("{} goes to {}: {quoted}", unsent.key, chosen.machine));
            }
            // Elsewhere for a disk without room for it, as its machines quote it now or as it waited for room: said in a line, once.
            let short = placement::roomless(&placement.offers).or(was_held.as_ref().filter(|held| held.short_bytes > 0 && !held.roomless.as_ref().is_some_and(|disk| disk.rewriter.is_some()))).filter(|short| short.machine != chosen.machine);
            if let Some(short) = short.filter(|_| was_held.is_some() || walker.placed.get(&unsent.key).is_none_or(|was| was.soonest.machine != chosen.machine)) {
                let message = format!("{}: {}", unsent.asset, placement::elsewhere_line(short, &chosen.machine, "render"));
                roomless.push(Told::Said { message, name: Some(unsent.asset.clone()) });
            }
            walker.unplanned.remove(&unsent.key);
            walker.missed.remove(&unsent.key);
            walker.placed.insert(unsent.key.clone(), Placed { offers: placement.offers, soonest: chosen });
        }
        // With nobody there who could change it, one ends with why if none of its machines can run it and none will by itself. A machine that
        // isn't known now, or is on its way, may yet.
        let never = |on: &On, offers: &[Offer], waited_for: &HashSet<&String>| match (pictures.iter().find(|picture| picture.on == *on), offers.iter().find(|offer| offer.machine == *on)) {
            (Some(picture), Some(offer)) => {
                let clears = !on.is_local() || api.machines.models_budget().is_some();
                picture.ready_at_ms.is_none() && placement::stays_unable(offer, &picture.frame, clears, waited_for)
            }
            _ => matches!(on, On::Machine(name) if api.machines.not_answering(name).is_some_and(|(_, dropped)| dropped)),
        };
        let ends = |(_, on, offers): &(&Unsent, &Vec<On>, Vec<Offer>), waited_for: &HashSet<&String>| on.iter().all(|on| never(on, offers, waited_for));
        // What one without room reads is no room for another, unless that one ends anyway, or goes on itself.
        let (sure, mut rest): (Vec<_>, Vec<_>) = alone.into_iter().partition(|one| ends(one, &HashSet::new()));
        let mut stuck: HashSet<&String> = walker.unable.keys().filter(|key| !sure.iter().any(|(unsent, ..)| unsent.key == **key)).collect();
        loop {
            let goes: Vec<&String> = (rest.iter().filter(|(unsent, ..)| stuck.contains(&unsent.key)))
                .filter(|one| {
                    let others = stuck.iter().filter(|key| ***key != one.0.key).filter_map(|key| walker.reads.get(*key)).flatten().collect();
                    !ends(one, &others)
                })
                .map(|(unsent, ..)| &unsent.key)
                .collect();
            if goes.is_empty() {
                break;
            }
            stuck.retain(|key| !goes.contains(key));
        }
        let stuck: HashSet<String> = stuck.into_iter().cloned().collect();
        rest.retain(|(unsent, ..)| stuck.contains(&unsent.key));
        for (unsent, ..) in sure.into_iter().chain(rest) {
            let Some(held) = walker.unable.remove(&unsent.key) else { continue };
            let why = format!("{}{}", held.line(), held.ways());
            walker.unquoted.insert(unsent.key.clone(), Unquoted { code: held.offer.unable_code(), why, gave_up: true, silent: vec![] });
            roomless.retain(|told| !matches!(told, Told::Warning { name: Some(name), .. } if *name == unsent.asset));
            rooms = true;
        }
        for unsent in unsent.iter().filter(|unsent| unsent.ready) {
            if let Some(Unquoted { why, gave_up: false, .. }) = walker.unquoted.get(&unsent.key).cloned() {
                walker.placed.remove(&unsent.key);
                unplanned(&mut walker, &dir, &unsent.key, why);
            }
        }
        walker.placed.retain(|key, _| kept(key));
        // It goes as its job is sent, or with it.
        let Walker { missed, graph, .. } = &mut *walker;
        missed.retain(|key, _| graph.id(key).is_some_and(|id| !matches!(graph.jobs[id].state, walker::State::Ended(_))));
        walker.unplanned.retain(|key, _| unsent.iter().any(|unsent| unsent.key == *key));
        walker.foreseen.retain(|key, _| unsent.iter().any(|unsent| unsent.key == *key));
        walker.starts.retain(|key, _| unsent.iter().any(|unsent| unsent.key == *key));
        // A machine holds what a run reads only once it has prepared it: until its job is over, none of it goes (`waited_for`).
        let Walker { reads, graph, .. } = &mut *walker;
        reads.retain(|key, _| graph.id(key).is_some_and(|id| !matches!(graph.jobs[id].state, walker::State::Ended(_))));
        walker.items.retain(|(_, key), _| unsent.iter().any(|unsent| unsent.key == *key));
        walker.foreseeing.retain(|key| unsent.iter().any(|unsent| unsent.key == *key));
        walker.unquoted.retain(|key, _| unsent.iter().any(|unsent| unsent.key == *key));
        walker.waiting.retain(|key| unsent.iter().any(|unsent| unsent.key == *key));
        let Walker { routes, graph, .. } = &mut *walker;
        routes.retain(|key, _| graph.id(key).is_some_and(|id| !matches!(graph.jobs[id].state, walker::State::Ended(_))));
        let before = walker.unable.len();
        walker.unable.retain(|key, _| unsent.iter().any(|unsent| unsent.key == *key));
        rooms |= walker.unable.len() != before;
        drop(walker);
        roomless.into_iter().for_each(|told| self.say(told));
        // The page shows a job waiting for a machine that can run it on its box, from the project's queue.
        if rooms {
            crate::events::project_settled(&self.folder().dir);
        }
        unsent.into_iter().filter(|unsent| if unsent.ready { quoting.contains(&unsent.key) } else { foresee.contains(&unsent.key) }).collect()
    }

    /// Quotes `unquoted` in the walk's work, each once (`plan`), on the machines its render may go to: a ready job's (`Walker::quoting`)
    /// and a waiting job's (`Walker::foreseeing`) alike, its package read with nothing done on any machine for it (cl-1115: quoting a
    /// box installed its local code on this computer though its project renders on a rental alone). The plan after each places it, and
    /// its call makes its code ready where it goes.
    fn quote_later<'a>(&'a self, unquoted: Vec<Unsent>, work: &mut FuturesUnordered<BoxFuture<'a, Done>>) {
        // What each box's render would send, which its function's needs rules read (cl-1103): the project as each render was asked
        // with it, read once.
        let mut read: HashMap<String, Option<Arc<Asking>>> = HashMap::new();
        for unsent in unquoted {
            {
                let mut walker = self.project.walker.lock().expect("walker lock");
                let going = if unsent.ready { &mut walker.quoting } else { &mut walker.foreseeing };
                going.insert(unsent.key.clone());
            }
            let route = self.project.walker.lock().expect("walker lock").routes.get(&unsent.key).cloned();
            let asking = match route {
                Some(plan) => Asking::routed(self.folder(), &unsent.ask, &unsent.asset, &plan).map(Arc::new),
                None => read.entry(unsent.ask.clone()).or_insert_with(|| Asking::asked(self.folder(), &unsent.ask).map(Arc::new)).clone(),
            };
            work.push(async move {
                let (key, hub, with) = (&unsent.key, &unsent.target.hub, &unsent.with);
                let asked = asking.as_deref().map(|asking| (asking, unsent.asset.as_str()));
                let quotable = match self.may_go(&unsent.ask, &unsent.target) {
                    Ok(on) => self.quotable(key.clone(), on, hub, with, unsent.made.clone(), asked, &unsent.rewriter).await.map(|job| {
                        // What it needs is all there only once it's ready.
                        placement::Job { priority: unsent.priority, named: !unsent.target.any, refused: job.refused.clone().filter(|_| unsent.ready), ..job }
                    }),
                    Err(why) => Err(Unquoted { code: UNQUOTED, why: why.into_message(), gave_up: false, silent: vec![] }),
                };
                match unsent.ready {
                    true => Done::Quoted { key: unsent.key, quotable },
                    false => Done::Foreseen { key: unsent.key, quotable },
                }
            }.boxed());
        }
    }

    /// Why the package `call` is bound for won't make it, asked with all that will be sent but the words of a rewrite, and of one made in
    /// several goes with the first. None: it makes it, or the request can't be bound yet.
    fn refused_as_bound(&self, call: &binder::Call<'_>, package: &Package, function: &str, lock: &Lock) -> Option<v1::Reason> {
        let whole = binder::bind(call).ok()?.payload;
        let request = Value::Object(crate::runs::goes::of(call.callable, &whole, &[], false).map_or(whole, |goes| goes.go(false).0));
        let clips = self.clips.lock().expect("clips lock").clone();
        let files: Vec<v1::InputFile> = tools::files_in(&request, self.folder(), lock, &clips).into_iter()
            .map(|(field, path, digest)| v1::InputFile { field, digest, media_type: media_type(&path).to_owned(), ..Default::default() })
            .collect();
        placement::request_refused(&package.name, function, "", &request, &files)
    }

    /// Of `on`, where job `job` goes, as the last plan placed it (`pick`).
    async fn chosen(&self, job: &str, on: &[On], package: &Package, renderer: &Renderer, asset_name: &str) -> Result<(On, Option<Offer>), Error> {
        let (placed, quotable) = {
            let walker = self.project.walker.lock().expect("walker lock");
            (walker.placed.get(job).cloned(), walker.quotables.get(job).cloned())
        };
        let planned = placed.as_ref().map(|placed| placed.soonest.clone()).filter(|offer| on.contains(&offer.machine));
        let offers: Vec<Offer> = placed.map(|placed| placed.offers).unwrap_or_default().into_iter().filter(|offer| on.contains(&offer.machine)).collect();
        let (chosen, offer, said) = pick(&self.host.api(), on, &offers, planned.as_ref(), quotable.as_ref(), Some(package), &renderer.function).await?;
        if let Some(message) = said {
            self.say(Told::Warning { message, name: Some(asset_name.to_owned()) });
        }
        Ok((chosen, offer))
    }

    /// Counts what job `key` of an encrypted project needs for its files (`placement::Job::files_bytes`) now that `input` names them all:
    /// another box's output, a cut range, an interval edit's `plate` (its digest and where it is). Whether that's too much for a machine its plan counted on: then it's
    /// planned again, with this count.
    fn outgrows(&self, key: &str, package: &Package, function: &str, input: &Map<String, Value>, plate: Option<(String, PathBuf)>) -> bool {
        let encrypted = |job: &placement::Job| job.scope.as_ref().is_some_and(|scope| !scope.storage.ordinary);
        if !self.project.walker.lock().expect("walker lock").quotables.get(key).is_some_and(encrypted) {
            return false;
        }
        let Ok(lock) = self.folder().lock() else { return false };
        let mut clips = self.clips.lock().expect("clips lock").clone();
        clips.extend(plate);
        let input = Value::Object(input.clone());
        let files = tools::files_in(&input, self.folder(), &lock, &clips);
        // One that isn't on this computer is as long as the project says.
        let length = |path: &FsPath, digest: &str| std::fs::metadata(path).map_or_else(|_| lock.files.get(digest).map_or(0, |file| file.length), |file| file.len());
        let bytes = files_bytes(package, function, &input, files.iter().map(|(_, path, digest)| (media_type(path), length(path, digest))));
        let mut walker = self.project.walker.lock().expect("walker lock");
        let Some(job) = walker.quotables.get_mut(key) else { return false };
        job.files_bytes = bytes;
        let api = self.host.api();
        let room = |on: &On| api.machines.frame(&on.to_string()).and_then(|frame| frame.files_memory_bytes);
        walker.placed.get(key).is_some_and(|placed| placed.offers.iter().any(|offer| offer.fits && room(&offer.machine).is_some_and(|room| bytes > room)))
    }

    /// Whether job `key` waits for room for `rewriting`, its prompt's rewrite, which was just refused for want of it: by the plan's own
    /// quote, which it's then held by until a machine has it (`placement::rewrite_without_room`).
    async fn rewrite_waits(&self, key: &str, target: &Target, mode: &EnhancerMode, rewriting: Option<crate::enhance::Rewriting>) -> bool {
        let Some(rewriting) = rewriting else { return false };
        let api = self.host.api();
        let hub = crate::runs::hub(&api, &target.hub);
        let Some((package, models)) = rewriter_models(&self.host, &hub, &self.folder().dir, &rewriting, None).await else { return false };
        let function = rewriting.target.rsplit('/').next().unwrap_or_default();
        let rewriter = match (&rewriting.mode, models.first()) {
            (::api::canonical_prompt::EnhancerMode::Qwen4, Some(model)) => crate::display_label::human_model_label("", &model.model, None),
            _ => rewriting.label,
        };
        let named = package.estimated(function);
        let rewrite = placement::Job { key: format!("{key}-rewrite"), target: named.clone(), function: named, models, ..Default::default() };
        let rewrite = placement::Rewrite { mode: mode.clone(), rewriter, job: Arc::new(rewrite) };
        let mut job = match self.project.walker.lock().expect("walker lock").quotables.get(key) {
            Some(job) => match self.wider(target) {
                Ok(on) => placement::Job { on, rewrite: Some(rewrite), ..job.clone() },
                Err(_) => return false,
            },
            None => return false,
        };
        // Its rental may have ended since it was sent there.
        job.on.retain(|on| !matches!(on, On::Machine(name) if api.machines.ended_here(name)));
        let now = now_ms();
        let pictures: Vec<_> = placement::pictures(&api, &placement::machines_of(std::slice::from_ref(&job)), false, now).await.into_iter().flatten().collect();
        if placement::rewrite_without_room(&job, &pictures, now).is_empty() {
            return false;
        }
        let mut walker = self.project.walker.lock().expect("walker lock");
        // One that isn't planned would only have its turn again and again.
        let planned = walker.placed.contains_key(key);
        let Some(quoted) = walker.quotables.get_mut(key).filter(|_| planned) else { return false };
        quoted.rewrite = job.rewrite.take();
        true
    }

    /// Takes in what was asked since: said once, and what can't be read ends there.
    async fn joined(&self, first: &mut Option<Error>) -> Result<(), Error> {
        let walk = self.folder().walk_now()?;
        let new = {
            let walker = self.project.walker.lock().expect("walker lock");
            walk.walk.asks.iter().any(|ask| !walker.joined.contains(&ask.id)) || !walker.greet.is_empty() || !walker.unread.is_empty()
        };
        if !new {
            return Ok(());
        }
        self.project.join(&self.folder().lock()?);
        let (greet, unread, placeless) = {
            let mut walker = self.project.walker.lock().expect("walker lock");
            (std::mem::take(&mut walker.greet), std::mem::take(&mut walker.unread), std::mem::take(&mut walker.placeless))
        };
        for ask in walk.walk.asks.iter().filter(|ask| greet.contains(&ask.id)) {
            self.asked_of(ask);
            let warnings = {
                let walker = self.project.walker.lock().expect("walker lock");
                walker.readings.get(&ask.digest).map(|reading| reading.doc.clone())
            };
            for warning in warnings.iter().flat_map(|doc| &doc.warnings) {
                self.say(Told::Warning { message: warning.message.clone(), name: warning.name.clone() });
            }
        }
        placeless.iter().for_each(|(key, name)| self.no_place(key, name, first));
        for (ask, error) in unread {
            self.failed(error, first);
            self.finish(&ask).await?;
        }
        Ok(())
    }

    /// The asks with nothing left, done.
    async fn finish_asks(&self) -> Result<(), Error> {
        let walk = self.folder().walk_now()?;
        for ask in &walk.walk.asks {
            let done = {
                let walker = self.project.walker.lock().expect("walker lock");
                walker.joined.contains(&ask.id) && !walker.graph.owes(&ask.id)
            };
            if done && !walk.pending.values().any(|pending| pending.ask == ask.id) {
                self.finish(&ask.id).await?;
            }
        }
        Ok(())
    }

    /// The asset names the project holds now, read again only when it changed. None: it doesn't read, so nothing is known gone.
    fn names_now(&self, held: &mut Option<(String, Arc<HashSet<String>>)>) -> Option<Arc<HashSet<String>>> {
        let stamp = self.folder().seq().to_string();
        if held.as_ref().is_none_or(|(was, _)| *was != stamp) {
            let names = self.folder().reading_boxes(written::Written::names).ok()?;
            *held = Some((stamp, Arc::new(names)));
        }
        held.as_ref().map(|(_, names)| names.clone())
    }

    /// Whether `name` is deleted from the file: a rename isn't, and what still says it is the new name's.
    fn gone(&self, name: &str) -> bool {
        let key = name_key(name);
        let names = {
            let mut walker = self.project.walker.lock().expect("walker lock");
            self.names_now(&mut walker.names)
        };
        names.is_some_and(|names| !names.contains(&key)) && !self.folder().walk_now().is_ok_and(|walk| walk.walk.renames.iter().any(|(from, _)| name_key(from) == key))
    }

    /// `gone`, in the act that lists what run `key` made of `name`. Refused if its box was renamed since `name` was read, as a sync can: it lands again,
    /// by its new name, never in a box that took the old one.
    fn gone_since(&self, key: &str, name: &str) -> Result<bool, Error> {
        let walk = self.folder().walk_now()?;
        let pending = walk.pending.get(key);
        // Its own box, whatever that's called since: a new one of its name isn't it.
        if let Some(pending) = pending.filter(|pending| !pending.box_id.is_empty()) {
            let Some(called) = self.folder().reading_boxes(|written| written.name_of(&pending.box_id).map(str::to_owned))? else { return Ok(true) };
            if name_key(&called) == name_key(name) {
                return Ok(false);
            }
            self.folder().update_walk(|walk| if let Some(pending) = walk.pending.get_mut(key) { pending.asset.clone_from(&called) })?;
            return Err(Error::new(Kind::Conflict, RENAMED, format!("{name} is {called} now.")));
        }
        match pending {
            Some(pending) if name_key(&pending.asset) != name_key(name) => Err(Error::new(Kind::Conflict, RENAMED, format!("{name} was renamed to {} meanwhile.", pending.asset))),
            _ => Ok(self.gone(name)),
        }
    }

    /// `version`, made under `key` of box `name`, which was deleted meanwhile, kept with that box for Undo; whether it could be. Refused if the box is back: it lands again.
    fn keep_deleted(&self, key: &str, name: &str, kind: &str, version: &Version, away: impl Fn(&mut Lock)) -> Result<bool, Error> {
        self.folder().act(|| {
            if !self.gone_since(key, name)? {
                return Err(Error::new(Kind::Conflict, RENAMED, format!("{name} is back.")));
            }
            let id = self.folder().walk_now()?.pending.get(key).map(|pending| pending.box_id.clone()).unwrap_or_default();
            // An older Cozy sent it, and nothing says which box it was.
            if id.is_empty() {
                return Ok(false);
            }
            self.folder().update_lock(|lock| {
                away(lock);
                lock.list_deleted(name, &id, kind, version.clone());
            })?;
            Ok(true)
        })
    }

    /// What job `key`'s box is called now: it was `name` as its turn began, and a rename since, a sync's too, has moved the job.
    fn called(&self, key: &str, name: &str) -> String {
        let walker = self.project.walker.lock().expect("walker lock");
        walker.graph.id(key).map_or_else(|| name.to_owned(), |id| walker.graph.jobs[id].asset.clone())
    }

    /// What the file no longer has stops: what waits isn't made, and a run is canceled, so billing stops, and lands nothing. What reads it says so at
    /// its turn. Whether anything left, so that those can have it. Each wake, as a job being sent has a run to cancel only once it's sent.
    fn deletions(&self) -> Result<bool, Error> {
        let look = || -> Result<HashSet<String>, Error> {
            let mut gone: HashSet<String> = {
                let mut walker = self.project.walker.lock().expect("walker lock");
                let Walker { graph, names, .. } = &mut *walker;
                let Some(names) = self.names_now(names) else { return Ok(HashSet::new()) };
                graph.open_names().filter(|name| !names.contains(*name)).cloned().collect()
            };
            if !gone.is_empty() {
                let lock = self.folder().lock()?;
                gone.retain(|name| !lock.walk.renames.iter().any(|(from, _)| name_key(from) == *name));
            }
            Ok(gone)
        };
        // A rename tells the walk its name before it's saved: one under way is over once this has the writer's turn.
        let gone = if look()?.is_empty() { return Ok(false) } else { self.folder().act(look)? };
        if gone.is_empty() {
            return Ok(false);
        }
        let (dropped, _) = stop_jobs(&self.host.api(), &self.project, &|name, _| gone.contains(&name_key(name)), &deleted_why)?;
        for name in &dropped {
            self.say(Told::Said { message: deleted_why(name), name: Some(name.clone()) });
        }
        Ok(!dropped.is_empty())
    }

    /// A job's asset was deleted, and it ended with nothing made: its row, and a line, say so.
    fn deleted(&self, job: &str, name: &str) {
        self.deleted_as(job, name, deleted_why(name));
    }

    fn deleted_as(&self, job: &str, name: &str, why: String) {
        self.say(Told::Said { message: why.clone(), name: Some(name.to_owned()) });
        keep_job(
            self.folder(),
            self.project.jobs.ended(Job {
                id: job.to_owned(),
                asset: name.to_owned(),
                state: JobState::Canceled,
                why: Some(why),
                ..Job::default()
            }),
        );
    }

    /// The ready jobs, as many as there is room for, each given its turn; whether there were any.
    async fn turns<'a>(&'a self, work: &mut FuturesUnordered<BoxFuture<'a, Done>>, first: &mut Option<Error>) -> Result<bool, Error> {
        // A render joins the walk on its own task. What it brings during this round has its turn in the next, with a plan that knows it (cl-1788).
        self.released()?;
        let holds = |walker: &Walker| walker.unable.len() + walker.waiting.len() + walker.asked.len();
        let (mut ready, held_before): (HashSet<usize>, usize) = {
            let walker = self.project.walker.lock().expect("walker lock");
            (walker.graph.ready(usize::MAX).into_iter().collect(), holds(&walker))
        };
        if ready.is_empty() {
            return Ok(false);
        }
        // Their quotes wait for their packages' installs off this turn: each has its turn once its quote is in (owner, cl-973). A
        // waiting job's is read statically meanwhile, so its machine fetches ahead (cl-905).
        let unquoted = self.plan(true).await;
        // Of those the plan looked at, some may wait for a machine from now on: the next round looks past them.
        let further = {
            let walker = self.project.walker.lock().expect("walker lock");
            ready.retain(|id| !walker.past.contains(id));
            !walker.past.is_empty() && holds(&walker) > held_before
        };
        self.quote_later(unquoted, work);
        let held = self.folder().lock()?;
        self.measuring(&held);
        self.measure()?;
        let lock = Arc::new(self.folder().lock()?);
        let mut asks: HashMap<String, Arc<Ask>> = HashMap::new();
        let (mut acts, mut waits) = (vec![], vec![]);
        // The machines where only rewrites made ahead are before a render, which would follow each other there: each takes the next one now.
        let planned: HashSet<String> = self.project.walker.lock().expect("walker lock").placed.values().map(|placed| placed.soonest.machine.to_string()).collect();
        let mut ahead: HashSet<String> = planned.into_iter().filter(|machine| self.host.api().machines.only_ahead(machine)).collect();
        {
            let mut walker = self.project.walker.lock().expect("walker lock");
            let Walker { graph, readings, names, placed, quoting, waiting, unable, asked, .. } = &mut *walker;
            let stuck = |key: &String| waiting.contains(key) || unable.contains_key(key) || asked.contains_key(key);
            // One given its turn before, on its way there, is that one; so is one that may go nowhere else, though its quote is still being read.
            for (id, job) in graph.jobs.iter().enumerate() {
                if ahead.is_empty() { break; }
                match job.state {
                    walker::State::Going => { placed.get(&job.key).map(|placed| ahead.remove(&placed.soonest.machine.to_string())); }
                    walker::State::Waiting if ready.contains(&id) && job.kind == JobKind::Take && !stuck(&job.key) => {
                        let ask = lock.walk.asks.iter().find(|ask| ask.id == job.ask);
                        if let Some([On::Machine(only)]) = ask.map(|ask| ask.goes(&job.key).on.as_slice()) { ahead.remove(only); }
                    }
                    _ => {}
                }
            }
            let names = self.names_now(names);
            for id in graph.take_ready(&ready) {
                let (key, ask_id, node, kind, asset) = {
                    let job = &graph.jobs[id];
                    (job.key.clone(), job.ask.clone(), job.node, job.kind, job.asset.clone())
                };
                if !asks.contains_key(&ask_id)
                    && let Some(ask) = lock.walk.asks.iter().find(|ask| ask.id == ask_id)
                {
                    asks.insert(ask_id.clone(), Arc::new(ask.clone()));
                }
                let Some(ask) = asks.get(&ask_id).cloned() else {
                    crate::private_io::warn_of(&self.folder().dir, "a box's render is gone from the walk, so it isn't made", || format!("{asset}: {ask_id}"));
                    graph.end(id, End::Dropped);
                    continue;
                };
                let Some(reading) = readings.get_mut(&ask.digest) else {
                    crate::private_io::warn_of(&self.folder().dir, "a render's text is no longer held, so it isn't made", || asset.to_string());
                    graph.end(id, End::Dropped);
                    continue;
                };
                // Read with tags it didn't know: a package has been read since.
                if !reading.doc.knows_tags_of(&lock)
                    && let Ok(doc) = self.folder().asked(&ask).and_then(|written| Doc::asked(self.folder(), &written))
                {
                    *reading = AskedText::new(doc);
                    graph.read_again(|job_ask| lock.walk.asks.iter().any(|other| other.id == job_ask && other.digest == ask.digest), &reading.nodes);
                }
                let gone = |name: &str| names.as_ref().is_some_and(|names| !names.contains(&name_key(name)));
                // With several machines it stays here while its planned machine has no GPU for it, or is still on its way (a rental
                // booting, whose boot counts as its preparation: no wait past it), so nothing commits early to the wrong queue or to a
                // machine that may never serve; it is placed again as their Status moves, or once that machine serves or ends. Behind
                // rewrites made ahead alone, one goes at a time (`ahead`, cl-1855).
                let mut held_for = |soonest: &Offer| soonest.ready_at_ms.is_some()
                    || (soonest.waits_ms(now_ms()) != Some(0) && (quoting.contains(&key) || stuck(&key) || !soonest.fits || !ahead.remove(&soonest.machine.to_string())));
                if ask.goes(&key).on.len() > 1 && !matches!(kind, JobKind::Free) && placed.get(&key).is_some_and(|placed| held_for(&placed.soonest)) {
                    acts.push(Act::Held { id });
                    continue;
                }
                let turn = graph.turn(id, &mut Now { reading, lock: &lock });
                let noun = if reading.nodes[node].video { "take" } else { "version" };
                let row_of = |reading: &mut AskedText| {
                    reading.ensure(node, &lock);
                    reading.done[node].clone()
                };
                match turn {
                    Turn::Wait => waits.push((key, asset)),
                    Turn::Unread { read } => {
                        let standing = row_of(reading);
                        let doc = reading.doc.clone();
                        let stand = reading.cone(node, &lock);
                        let why = match gone(&reading.nodes[read].name) && !stand[read].files.is_some() {
                            true => format!("{} was deleted", reading.nodes[read].name),
                            false => unread(&doc, &stand, &ask, node),
                        };
                        let message = format!("{asset}: {}.", inner(&why));
                        let kind = doc.assets[node].kind.clone();
                        acts.push(Act::Unread { id, ask, key, asset, kind, inputs: standing.inputs, message });
                    }
                    Turn::Go => {
                        graph.go(id);
                        let doc = reading.doc.clone();
                        let stand = Arc::new(reading.cone(node, &lock));
                        let standing = &stand[node];
                        match kind {
                            // Asked for by name with nothing it reads ever made: it fails and says why, or the press does nothing at all.
                            JobKind::Free if standing.inputs.is_none() => {
                                let message = format!("{asset}: {}.", unread(&doc, &stand, &ask, node));
                                let kind = doc.assets[node].kind.clone();
                                acts.push(Act::Unread { id, ask, key, asset, kind, inputs: None, message });
                            }
                            JobKind::Free if doc.makes(node) => acts.push(Act::Tool { id, ask, doc, stand, lock: lock.clone(), i: node }),
                            JobKind::Free => {
                                let number = standing.version();
                                acts.push(Act::Stands { id, key, asset, noun, number });
                            }
                            JobKind::Take => {
                                let take = ask.takes.iter().find(|take| take.key == key).cloned();
                                let next = Next { i: node, key: key.clone(), take };
                                acts.push(Act::Send { id, key, ask, doc, stand, lock: lock.clone(), next });
                            }
                        }
                    }
                }
            }
        }
        // What can start now goes without a job whose quote is being read: that one goes once it's in, with what's ready then (owner,
        // cl-973). One whose quote couldn't be had after every attempt fails now.
        let told: Vec<Told> = {
            let mut walker = self.project.walker.lock().expect("walker lock");
            // One that another machine takes now needn't wait for a word on what it would download here.
            let Walker { asked, placed, .. } = &mut *walker;
            asked.retain(|key, asked| asked.beside || placed.get(key).is_none_or(|placed| placed.soonest.machine.is_local()));
            for act in &mut acts {
                if let Act::Send { id, key, .. } = act
                    && walker.quoting.contains(key.as_str())
                {
                    let id = *id;
                    *act = Act::Quoting { id };
                } else if let Act::Send { id, key, .. } = act
                    && (walker.waiting.contains(key.as_str()) || walker.unable.contains_key(key.as_str()) || walker.asked.contains_key(key.as_str()))
                {
                    let id = *id;
                    *act = Act::Held { id };
                } else if let Act::Send { id, key, ask, doc, stand, next, .. } = act
                    && let Some(Unquoted { code, why, gave_up: true, silent }) = walker.unquoted.get(key.as_str())
                {
                    let asset = doc.assets[next.i].name.clone();
                    let message = format!("{asset}: {}.", inner(why));
                    *act = Act::Unquoted {
                        id: *id,
                        ask: ask.clone(),
                        key: key.clone(),
                        kind: doc.assets[next.i].kind.clone(),
                        inputs: stand[next.i].inputs.clone(),
                        asset,
                        code,
                        message,
                        silent: silent.clone(),
                    };
                }
            }
            let held = acts.iter().filter_map(|act| match act {
                Act::Held { id } => Some(&*walker.graph.jobs[*id].asset),
                _ => None,
            });
            chat_hold::let_go(&self.project, waits.iter().map(|(_, asset)| &**asset).chain(held));
            // What none of its machines can run was said before this one was asked for (cl-1676).
            waits.iter().flat_map(|(key, asset)| walker.held_back(key).into_iter().filter(move |(job, _)| job.key != *key).map(move |(job, line)| Told::Warning {
                message: format!("{asset} waits for {}: {line} {}", job.asset, elsewhere(&job.asset)),
                name: Some(asset.clone()),
            })).collect()
        };
        told.into_iter().for_each(|told| self.say(told));
        // Only what moved counts: a job held for a machine that isn't free yet waits for the next wake, not for another turn now, which
        // would come round again at once, forever, with nothing it sent ever followed.
        let moved = acts.iter().any(|act| !matches!(act, Act::Held { .. } | Act::Quoting { .. }));
        self.project.walker.lock().expect("walker lock").held = acts.iter().any(|act| matches!(act, Act::Held { .. }));
        // What goes to one machine goes together, as its quote packed it (cl-816).
        let mut together = HashMap::new();
        for act in acts {
            self.act(act, &mut together, work, first)?;
        }
        Ok(moved || further)
    }

    fn act<'a>(&'a self, act: Act, together: &mut HashMap<String, Arc<host::Together>>, work: &mut FuturesUnordered<BoxFuture<'a, Done>>, first: &mut Option<Error>) -> Result<(), Error> {
        let end = |id: usize, how: End| self.project.walker.lock().expect("walker lock").graph.end(id, how);
        match act {
            Act::Stands { id, key, asset, noun, number } => {
                self.folder().update_lock(|lock| {
                    lock.unneeded(&key);
                    lock.leaves(&key, Left::Stands);
                })?;
                match number {
                    Some(number) => self.stands(&key, &asset, noun, number, jobs::STANDS.into()),
                    None => keep_job(
                        self.folder(),
                        self.project.jobs.ended(Job {
                            id: key,
                            asset,
                            state: JobState::Done,
                            noun: noun.into(),
                            why: Some("nothing to do".into()),
                            ..Job::default()
                        }),
                    ),
                }
                end(id, End::Stands);
            }
            Act::Unread { id, ask, key, asset, kind, inputs, message } => {
                let error = Error::new(Kind::NotFound, "file_missing", message);
                self.keep_question(&ask, &key, &asset, inputs.as_deref(), &error)?;
                match self.sending(&ask.id, &ask.goes(&key).on).is_ok_and(|on| on.is_empty()) {
                    true => self.not_sent(&ask.id, &key, &asset),
                    false => self.failed_of(Some(&key), &asset, &kind, inputs, None, error, first),
                }
                end(id, End::Failed);
            }
            Act::Unquoted { id, ask, key, asset, kind, inputs, code, message, silent } => {
                let mut error = Error::new(Kind::Unavailable, code, message);
                if let Some(first) = silent.first() {
                    error = error.remedy(format!("Check what {first} is doing, end it and rent another machine, or render on other machines.")).next(format!("cozy machine show {first}"));
                }
                self.keep_question(&ask, &key, &asset, inputs.as_deref(), &error)?;
                match self.sending(&ask.id, &ask.goes(&key).on).is_ok_and(|on| on.is_empty()) {
                    true => self.not_sent(&ask.id, &key, &asset),
                    false => self.failed_of(Some(&key), &asset, &kind, inputs, None, error, first),
                }
                end(id, End::Failed);
            }
            Act::Held { id } | Act::Quoting { id } => {
                self.project.walker.lock().expect("walker lock").graph.put_back(id);
            }
            Act::Send { id, key, ask, doc, stand, lock, next } => {
                let (name, kind, inputs) = (doc.assets[next.i].name.clone(), doc.assets[next.i].kind.clone(), stand[next.i].inputs.clone());
                // Where its quote sent it, else its one machine.
                let target = next.take.as_ref().map_or(&ask.target, |take| &take.target);
                let goes = match (self.project.walker.lock().expect("walker lock").placed.get(&key), target.on.as_slice()) {
                    (Some(placed), _) => placed.soonest.machine.clone(),
                    (None, [only]) => only.clone(),
                    _ => On::Any,
                };
                let member = together.entry(goes.to_string()).or_insert_with(|| self.host.together(&self.project, goes)).member();
                work.push(async move {
                    let result = self.send(&ask, &doc, &stand, &lock, next, member).await;
                    Done::Sent { id, key, ask, name, kind, inputs, result }
                }.boxed());
            }
            Act::Tool { id, ask, doc, stand, lock, i } => {
                let (name, kind, inputs) = (doc.assets[i].name.clone(), doc.assets[i].kind.clone(), stand[i].inputs.clone());
                work.push(async move {
                    let result = self.tool(&ask, &doc, &stand, &lock, i).await;
                    Done::Made { id, ask: ask.id.clone(), name, kind, inputs, result }
                }.boxed());
            }
        }
        Ok(())
    }

    /// Takes in what ended: what reads it can have its turn.
    fn done<'a>(&'a self, done: Done, work: &mut FuturesUnordered<BoxFuture<'a, Done>>, followed: &mut HashSet<String>, first: &mut Option<Error>) -> Result<(), Error> {
        self.in_place()?;
        let ended = |id: usize, how: End, name: &str| {
            let mut walker = self.project.walker.lock().expect("walker lock");
            walker.graph.end(id, how);
            walker.moved(name);
        };
        match done {
            Done::Ahead => {}
            // Quoted: the next plan places it, and it has its turn. Not: that plan asks again, and says why.
            Done::Quoted { key, quotable } => {
                let mut walker = self.project.walker.lock().expect("walker lock");
                walker.quoting.remove(&key);
                match quotable {
                    Ok(job) => drop(walker.quotables.insert(key, job)),
                    Err(unquoted) => drop(walker.unquoted.insert(key, unquoted)),
                }
            }
            // Read: the next plan places it, and its machine fetches ahead; one its turn read already stands. Not: it isn't asked again
            // while it waits, and its turn reads it as any.
            Done::Foreseen { key, quotable } => match quotable {
                Ok(job) => {
                    self.project.walker.lock().expect("walker lock").quotables.entry(key).or_insert(job);
                }
                Err(Unquoted { why, .. }) => crate::private_io::diagnose(&self.folder().dir, || format!("{key} isn't fetched ahead: {why}")),
            },
            Done::Sent { id, key, ask, name, kind, inputs, result } => {
                // Refresh from the live job table: a rename during `.await` moves `jobs[id].asset`
                // while a new box claiming the old name drops `lock.walk.renames`.
                let name = self.project.walker.lock().expect("walker lock").graph.jobs.get(id).map_or(name, |job| job.asset.clone());
                match result {
                    Ok(()) => {
                        let mut walker = self.project.walker.lock().expect("walker lock");
                        if walker.again.remove(&key) {
                            walker.graph.put_back(id);
                            return Ok(());
                        }
                        let canceled = walker.graph.jobs[id].canceled;
                        drop(walker);
                        // No run came of it: it stands, it had no adapter, or it was canceled while being sent, as `stop_jobs` said.
                        if !self.folder().walk_now()?.pending.iter().any(|(sent, pending)| pending.job_of(sent) == key) {
                            ended(id, End::Done, &name);
                            match self.gone(&name) {
                                true => self.deleted(&key, &name),
                                false if canceled => {}
                                false => keep_job(self.folder(), self.project.jobs.ended_if_open(&key, &name)),
                            }
                        }
                    }
                    // Its machine went as it was sent (a pod releasing itself that second, cl-920): placed again, never failed.
                    Err(error) if GONE.contains(&error.code.as_str()) && self.place_again(&key) => {
                        self.say(Told::Said { message: format!("{name}: {}. Cozy is sending it to another machine.", inner(&error.message)), name: Some(name.clone()) });
                        // Asked again as it was: what it picks up from, and its seed.
                        let take = ask.takes.iter().find(|take| take.key == key).map(|take| Take { asset: name.clone(), ..take.clone() });
                        self.folder().update_walk(|walk| {
                            if let (Some(mine), Some(take)) = (walk.walk.asks.iter_mut().find(|mine| mine.id == ask.id), &take)
                                && !mine.takes.iter().any(|held| held.key == key)
                            {
                                mine.takes.push(take.clone());
                            }
                        })?;
                        // Listed first, so a cancel from here on takes it off again, and one before is found here.
                        if !self.project.walker.lock().expect("walker lock").graph.put_back(id) {
                            self.folder().update_walk(|walk| walk.leaves(&key, Left::Canceled))?;
                        }
                    }
                    // Cozy exits, which says nothing of the render: it's still owed.
                    Err(error) if error.code == STOPPING => return Err(error),
                    Err(error) => {
                        self.keep_question(&ask, &key, &name, inputs.as_deref(), &error)?;
                        self.send_failed(ask.goes(&key), &name, &error)?;
                        self.failed_of(Some(&key), &name, &kind, inputs, None, error, first);
                        ended(id, End::Failed, &name);
                    }
                }
            }
            Done::Made { id, ask, name, kind, inputs, result } => {
                let (job, name) = {
                    let walker = self.project.walker.lock().expect("walker lock");
                    (walker.graph.jobs[id].key.clone(), walker.graph.jobs.get(id).map_or(name, |held| held.asset.clone()))
                };
                // Each other take of it that its render asked is made with this one.
                let same: Vec<String> = self.folder().walk_now()?.walk.asks.iter().filter(|mine| mine.id == ask).flat_map(|mine| &mine.takes)
                    .filter(|take| name_key(&take.asset) == name_key(&name) && (take.key != job || result.is_ok())).map(|take| take.key.clone()).collect();
                self.folder().update_walk(|walk| same.iter().for_each(|key| walk.leaves(key, if *key == job { Left::Made } else { Left::Stands })))?;
                match result {
                    Err(error) if error.code == STOPPING => return Err(error),
                    Ok(()) => {
                        ended(id, End::Done, &name);
                        keep_job(self.folder(), self.project.jobs.ended_if_open(&job, &name));
                    }
                    Err(error) => {
                        self.failed_of(Some(&job), &name, &kind, inputs, None, error, first);
                        self.tried(&ask, &name)?;
                        ended(id, End::Failed, &name);
                    }
                }
            }
            Done::Arrived { name, result } => {
                if let Err(error) = result {
                    match &name {
                        Some(name) => {
                            self.project.walker.lock().expect("walker lock").moved(name);
                            self.failed_of(None, name, "", None, None, error, first);
                        }
                        None => self.failed(error, first),
                    }
                }
            }
            Done::Landed { job, mut landed } => {
                let failed = landed.landed.as_ref().is_ok_and(Result::is_err) || landed.short.is_some();
                let live = {
                    let mut walker = self.project.walker.lock().expect("walker lock");
                    walker.sent.remove(&job);
                    walker.left.remove(&job);
                    walker.graph.id(&job).and_then(|id| walker.graph.jobs.get(id)).map(|held| held.asset.clone())
                };
                if live.is_some() {
                    landed.name.clone_from(&live);
                }
                let mut asset = landed.name.clone();
                if let Some((id, mut version)) = self.landed(&job, landed, followed, first)? {
                    if let (Some(current), Some(coming)) = (&live, &mut version) {
                        coming.name.clone_from(current);
                    }
                    let name = live.or_else(|| version.as_ref().map(|coming| coming.name.clone())).or_else(|| asset.clone());
                    if name.is_some() {
                        asset.clone_from(&name);
                    }
                    work.push(async move { Done::Arrived { name, result: self.arrived_owed(&id, version).await } }.boxed());
                }
                // Owed again (`refused`): it has another turn, unless it was canceled since.
                if self.folder().walk_now()?.walk.asks.iter().any(|ask| ask.takes.iter().any(|take| take.key == job)) {
                    let (back, placeless) = {
                        let mut walker = self.project.walker.lock().expect("walker lock");
                        let id = walker.graph.id(&job);
                        (id.is_some_and(|id| walker.graph.put_back(id)), id.map(|id| &walker.graph.jobs[id]).filter(|job| job.node == usize::MAX && !job.canceled).map(|job| job.asset.clone()))
                    };
                    match placeless {
                        Some(name) => self.no_place(&job, &name, first),
                        None if !back => self.folder().update_walk(|walk| walk.leaves(&job, Left::Canceled))?,
                        None => {}
                    }
                    return Ok(());
                }
                // Its next call, if its operation has one, goes on under its own key.
                let goes_on = self.folder().walk_now()?.pending.iter().any(|(sent, pending)| pending.job_of(sent) == job);
                if !goes_on {
                    let id = self.project.walker.lock().expect("walker lock").graph.id(&job);
                    if let Some(id) = id {
                        ended(id, if failed { End::Failed } else { End::Done }, asset.as_deref().unwrap_or_default());
                    }
                }
            }
        }
        // A chat may be told of what just landed or failed.
        chat_work::go_on(&self.host.api(), &self.project);
        Ok(())
    }

    /// A followed run came to its end: it is followed no more, and what failed is said as its asset's and kept on it.
    fn landed(&self, job: &str, landed: Followed, followed: &mut HashSet<String>, first: &mut Option<Error>) -> Result<Option<(RunId, Option<Coming>)>, Error> {
        followed.remove(&landed.key);
        match landed.landed? {
            Ok(behind) => {
                if let (Some(name), Some(short)) = (&landed.name, landed.short) {
                    self.failed_of(None, name, "", landed.inputs, landed.run, short, first);
                }
                Ok(behind)
            }
            Err(error) => {
                match &landed.name {
                    Some(name) => self.failed_of(Some(job), name, "", landed.inputs, landed.run, error, first),
                    None => self.failed(error, first),
                }
                Ok(None)
            }
        }
    }

    /// Refused once the project's folder isn't where it's open, before anything fails for that: the walk stops, and what it owes goes on
    /// where the folder opens next.
    fn in_place(&self) -> Result<(), Error> {
        if self.project.in_place() { return Ok(()); }
        let (root, api) = (&self.project.root, self.host.api());
        left(&api, &self.project.id, Some(&RunOwner::of(&self.project, &api.calcifer)));
        Err(Error::new(Kind::Conflict, "project_moved", format!("{} isn't in {} any more. Its render goes on once you open it where it is now.", folder_name(root), root.parent().unwrap_or(root).display())))
    }

    /// Whether job `key`, whose machine went as it was sent, is placed again: a few times, then it fails as sent.
    fn place_again(&self, key: &str) -> bool {
        let mut replaced = self.replaced.lock().expect("replaced lock");
        let times = replaced.entry(key.to_owned()).or_default();
        *times += 1;
        *times <= PLACED_AGAIN
    }

    /// `name` could not be sent: when that is its machines' doing, not its own, it counts as what they failed.
    fn send_failed(&self, target: &Target, name: &str, error: &Error) -> Result<(), Error> {
        self.missed.lock().expect("missed lock").names.insert(name.to_owned());
        if error.kind != Kind::Unavailable {
            return Ok(());
        }
        let code = error.cause.as_deref().unwrap_or(&error.code);
        let why = error.message.strip_prefix(name).unwrap_or(&error.message);
        // Why a prompt couldn't be rewritten stands under its headline (cl-1799): two reasons aren't the same failure.
        let under = error.remedy.as_deref().filter(|_| error.code == UNSENT).map(|under| format!("{why} {under}"));
        for on in &target.on {
            if let On::Machine(machine) = on {
                self.fault(machine, code, under.as_deref().unwrap_or(why))?;
            }
        }
        Ok(())
    }

    /// Measure before taking the admission lock. An ask can join meanwhile,
    /// so check what is owed again before closing the walk under the lock.
    fn over(&self, first: &mut Option<Error>, following: &tokio::task::JoinHandle<()>) -> Result<bool, Error> {
        let owes = |walk: &folder::WalkFile| !walk.walk.asks.is_empty() || !walk.pending.is_empty();
        if owes(&self.folder().walk_now()?) {
            return Ok(false);
        }
        self.measure_at_end();
        // The gate, then `walking`, then the writer: its read first, so its end's writes are granted beside it. Refused (a lock closing
        // the project), it goes on, its writes refused at once.
        let _read = vault::read_gate_blocking(&self.project.root).ok();
        let mut walking = self.project.walking.lock().expect("walking lock");
        let walk = self.folder().walk_now()?;
        if owes(&walk) {
            return Ok(false);
        }
        if !walk.walk.renames.is_empty() {
            self.folder().update_lock(|lock| {
                for (from, to) in std::mem::take(&mut lock.walk.renames) {
                    // Still under its old name: a rename an older Calcifer left for this moment.
                    if lock.assets.contains_key(&name_key(&from)) && lock.asset(&to).is_none_or(|held| !held.has_versions()) {
                        renamed(lock, &from, &to);
                        if lock.asset(&to).is_some_and(|held| held.versions.iter().any(|version| !version.clips.is_empty())) {
                            film_renamed(self.folder(), &from, &to);
                        }
                    }
                }
            })?;
        }
        self.folder().update_walk(|walk| {
            walk.walk.runs.clear();
            walk.walk.landing.clear();
        })?;
        *self.project.walker.lock().expect("walker lock") = Walker::default();
        self.folder().drop_snapshots();
        self.end(&mut walking, first.take().map(|error| self.last_word(error)), following);
        Ok(true)
    }

    /// What failed, of no one asset: said now; what does not read it goes on.
    fn failed(&self, error: Error, first: &mut Option<Error>) {
        self.missed.lock().expect("missed lock").failed += 1;
        self.project.unsent.lock().expect("unsent lock").push(error.clone());
        self.say(Told::Failed { error: error.clone(), name: None, run: None, take: None });
        first.get_or_insert(error);
    }

    /// What failed of `name`, by `run` if it is of one: said now, kept for whoever reads it later, never sent again this walk; what does not read
    /// it goes on. Canceling is said, and isn't a failure of the asset. Its take is gone with it: nothing of a failed take is kept (cl-1070).
    /// One that was just being sent as its project locks ends as the others do that the lock ends (`cancelled`).
    /// `key`: the take that ends with it; none for what had left the walk before.
    #[allow(clippy::too_many_arguments)]
    fn failed_of(&self, key: Option<&str>, name: &str, kind: &str, inputs: Option<String>, run: Option<u64>, error: Error, first: &mut Option<Error>) {
        if error.code == "project_locked" && vault::hidden(&self.project.root) {
            let why = Some(format!("{name}: {BY_LOCK}"));
            // A folder that's locked by now has let go of it already (`cancelled`).
            if let Some(key) = key { let _ = self.folder().update_walk(|walk| walk.leaves(key, Left::Canceled)); }
            return keep_job(self.folder(), self.project.jobs.ended(Job { id: key.unwrap_or_default().to_owned(), asset: name.to_owned(), state: JobState::Canceled, why, ..Job::default() }));
        }
        {
            let mut missed = self.missed.lock().expect("missed lock");
            missed.failed += 1;
            missed.names.insert(name.to_owned());
        }
        self.keep_failed(key, name, kind, inputs, run, &error);
        self.say(Told::Failed { error: error.clone(), name: Some(name.to_owned()), run, take: key.map(str::to_owned) });
        first.get_or_insert(error);
    }

    /// Take `key` leaves the walk, and box `name` says why, in one write. A cancel isn't a failure of the box.
    fn keep_failed(&self, key: Option<&str>, name: &str, kind: &str, inputs: Option<String>, run: Option<u64>, error: &Error) {
        let kept = self.folder().act(|| {
            // A box deleted meanwhile gets no new row, which would stand in the way of its undo.
            let gone = self.gone(name);
            self.folder().update_lock(|lock| {
                let failed = Failed { inputs: inputs.clone(), error: error.clone(), run };
                match key {
                    Some(key) if error.code == CANCELED => lock.leaves(key, Left::Canceled),
                    Some(key) if lock.fails(key, kind, failed.clone(), |_| !gone) => {}
                    _ if gone || error.code == CANCELED => {}
                    // It had left before: its version is listed, say.
                    _ => {
                        let upscale = key.and_then(|key| Some((lock.asset(name)?.upscale(key)?.upscale_of.as_ref()?.take.clone(), key)));
                        lock.failed(name, kind, upscale, failed);
                    }
                }
            })?;
            draft_takes::settle(self.folder())
        });
        if let Err(error) = kept {
            crate::private_io::warn_of(&self.folder().dir, "that a box failed isn't kept", || format!("{name}: {error}"));
        }
    }

    /// A render of `name` whose words have no such box (cl-1833): it can't be made, and its box says so.
    fn no_place(&self, key: &str, name: &str, first: &mut Option<Error>) {
        let error = Error::new(Kind::Unavailable, "render_placeless", "Cozy no longer finds this box in what this render was asked with, so it wasn't made.").remedy("Press Render again.");
        self.failed_of(Some(key), name, "", None, None, error, first);
    }

    /// Take `key` of render `ask` ended with `error` before it had a run: a chat's is listed as a failed run's is, so its question stays
    /// and can be asked again. One that a lock has just kept in line stays there alone (`chat_line::locked`).
    fn keep_question(&self, ask: &Ask, key: &str, name: &str, inputs: Option<&str>, error: &Error) -> Result<(), Error> {
        let Some(take) = ask.takes.iter().find(|take| take.key == key) else { return Ok(()) };
        let (Some(next), Some(doc)) = (&take.chat, self.project.read_for(ask)) else { return Ok(()) };
        let Some(i) = doc.find(&take.asset) else { return Ok(()) };
        let fields = doc.authoring_fields(i);
        let turn = chat::Turn { after: next.after.clone(), prompt: fields.get(&next.field).cloned().unwrap_or_default(), field: chat::other(&next.field), pasted: next.pasted.clone(), returned: next.returned.clone(), at: next.at.clone(), again: next.again, ..Default::default() };
        if vault::hidden(&self.project.root) && chat_line::is_kept(&self.project, name, &turn)? {
            return Ok(());
        }
        let version = Version {
            id: key.to_owned(),
            number: take.number,
            created_at_ms: take.created_at_ms.or_else(|| Some(now_ms())),
            inputs: inputs.unwrap_or_default().to_owned(),
            tool: Some(doc.target(i)),
            turn: Some(turn),
            text: doc.text(i, false),
            fields: Some(fields),
            failure: Some(error.clone()),
            ..Default::default()
        };
        self.folder().act(|| match self.gone(name) {
            true => Ok(()),
            false => self.folder().update_lock(|lock| {
                let number = lock.number_for(name, &doc.assets[i].kind, &version);
                let held = lock.asset_mut(name, &doc.assets[i].kind);
                held.numbered = held.numbered.max(number);
                held.list(Version { number, ..version.clone() });
            }),
        })
    }

    /// Take `key` of render `ask` isn't sent, as no machine it could go to takes it.
    fn unsent(&self, ask: &Ask, key: &str, name: &str) -> Result<(), Error> {
        self.keep_question(ask, key, name, None, &self.why_not_sent(&ask.id))?;
        self.not_sent(&ask.id, key, name);
        Ok(())
    }

    /// Each current cut at the walk's end, what a render ends on, its film back at the root if someone moved it.
    async fn say_cuts(&self, doc: &Doc, stand: &[Standing]) -> Result<(), Error> {
        let lock = self.folder().lock()?;
        for i in (0..doc.assets.len()).filter(|&i| doc.tool(i) == Some(Tool::Cut)) {
            self.say_cut(doc, stand, &lock, i).await;
        }
        Ok(())
    }

    /// Cut `i` stands, as it did: its film back at the root if someone moved it, and said, once a walk.
    async fn say_cut(&self, doc: &Doc, stand: &[Standing], lock: &Lock, i: usize) {
        let name = cut_name(&doc.assets[i].name);
        let Some(file) = stand[i].files.as_ref().and_then(|files| files.get("video")).and_then(|sha256| lock.files.get(sha256)) else { return };
        self.film_follows(doc, stand, lock, i).await;
        if !self.cut.lock().expect("cut lock").insert(name.clone()) {
            return;
        }
        let row = cut_row(doc, self.folder(), lock, stand, i);
        self.say(Told::Cut { name: doc.assets[i].name.clone(), cut: name, frames: row.frames.unwrap_or(file.frames), fps: row.fps, retimed: row.retimed, took_s: 0.0, unchanged: true, without: row.without });
    }

    /// A standing cut's `.otio`, written again from its pieces; one that can't be says so and the walk goes on.
    async fn timeline_again(&self, asset: &format::Asset, standing: &Standing, lock: &Lock, name: &str) {
        let canvas = Canvas::of(&asset.inputs, &mut vec![]);
        let (mut pieces, _) = tools::pieces(&asset.inputs, &standing.reads, self.folder(), lock);
        if let Some(version) = standing.version().and_then(|number| lock.asset(&asset.name)?.version(number)) {
            pieces.retain(|piece| !version.without.iter().any(|left| name_key(&left.piece) == name_key(&piece.asset)));
        }
        tools::past_end(&mut pieces, canvas.fps);
        let project = self.project.clone();
        let cut = name.to_owned();
        let written = async {
            let (_, ffprobe) = self.host.ffmpeg().await?;
            let access = vault::admit_work(&project).await?;
            tokio::task::spawn_blocking(move || {
                // Held by this blocking task now: its own reads of the project (a tool it starts) are granted beside it.
                let _access = access.here();
                tools::timeline(&ffprobe, &project.folder, &pieces, &canvas, &cut)
            }).await.map_err(|e| unfinished(&e, "edit_cut"))?
        }.await;
        if let Err(error) = written {
            self.say(Told::Warning { message: format!("{name}'s timeline file is gone, and Cozy couldn't write it again: {}.", inner(&error.message)), name: None });
        }
    }

    /// Sends `next` under its key: a new version of its asset on its target's machines, recorded as pending together with what
    /// it settles of the walk, before the run is sent; one that fails is settled all the same.
    /// `member`: its place among the runs this turn sends to the machine its quote chose, which go together.
    async fn send(&self, ask: &Ask, doc: &Doc, stand: &[Standing], lock: &Lock, next: Next, member: host::Member) -> Result<(), Error> {
        let i = next.i;
        let asset = &doc.assets[i];
        let name = asset.name.clone();
        let key = next.key.clone();
        let (mut target, approve) = match &next.take {
            None => (ask.target.clone(), false),
            Some(take) => (take.target.clone(), take.approve),
        };
        if let [On::New(_)] = target.on.as_slice() {
            match self.rented(ask, &name, next.take.as_ref().map(|take| take.key.as_str())).await? {
                Some(machine) => target.on = vec![On::Machine(machine)],
                None => return Ok(()),
            }
        }
        target.on = self.goes_to(&ask.id, &target).await?;
        if target.on.is_empty() {
            return self.unsent(ask, &key, &name);
        }
        // A picture kept of a take is looked for in the new one first, and then this is read again.
        let owed = kept::owed(doc, lock, stand, i);
        // A shot after a cut is written from what the one before it showed.
        // Words that go as they are need nothing of it.
        let as_written = || asset.skips_rewrite() || crate::toolbox::installed_tool(&self.host.api(), &doc.target(i)).is_some_and(|tool| {
            asset.typed().get(format::PROMPT).and_then(Value::as_str).is_some_and(|words| ::api::guides::written_in_form(&tool.package, &timeline_plan::without(words, &timeline_plan::LINKS)))
        });
        let before = Some(kept::unseen(doc, lock, stand, i)).filter(|before| !before.is_empty() && !as_written()).unwrap_or_default();
        if !owed.is_empty() || !before.is_empty() {
            member.leave();
            let priority = next.take.as_ref().map(folder::Take::priority).unwrap_or_default();
            let looked = async {
                self.finds_again(&key, &name, &owed, &target, priority).await?;
                self.looks_over(&key, &name, &before, &target, priority).await
            };
            return match looked.await {
                Err(error) if error.code == CANCELED => self.folder().update_walk(|walk| walk.leaves(&key, Left::Canceled)).map(drop),
                Err(error) if error.code != UNMADE => Err(error),
                _ => {
                    if self.folder().walk_now()?.walk.asks.iter().any(|ask| ask.takes.iter().any(|take| take.key == key)) {
                        self.project.walker.lock().expect("walker lock").again.insert(key.clone());
                    }
                    Ok(())
                }
            };
        }
        let target_shot = next.take.as_ref().and_then(|take| take.target_video_shot());
        // One that picks up from a take is that take going on, whatever its box has planned.
        if next.take.as_ref().is_none_or(|take| take.pickup.is_none()) && video_timeline::uses_timeline_executor(asset.video_timeline.as_ref(), target_shot) {
            member.leave();
            let ran = self
                .run_video_timeline(ask, doc, stand, lock, next, target, approve)
                .await;
            return match ran {
                Err(error) if error.code == CANCELED => {
                    let _ = self.folder().update_walk(|walk| walk.leaves(&key, Left::Canceled));
                    Ok(())
                }
                // No machine took a shot of it: it's still owed, and has its turn again. Else its box is gone, or says already why it isn't made.
                Err(error) if error.code == UNMADE => {
                    if self.folder().walk_now()?.walk.asks.iter().any(|ask| ask.takes.iter().any(|take| take.key == key)) {
                        self.project.walker.lock().expect("walker lock").again.insert(key.clone());
                    }
                    Ok(())
                }
                other => other,
            };
        }
        let standing = &stand[i];
        let noun = noun(doc, lock, i);
        let sent = async {
            let _inputs = standing.inputs.clone().ok_or_else(|| cannot(&name, "something it reads isn't ready yet".into()))?;
            for read in &standing.reads {
                // One a machine keeps isn't missing: it's fetched, or what binds the call names the machine.
                let gone = read.files.iter().any(|(role, sha256)| {
                    role.as_str() != format::CLEANED && lock.files.get(sha256).is_none_or(|file| self.folder().missing(file))
                });
                if gone {
                    let its = &doc.assets[read.asset].name;
                    let of = read.number.map_or_else(|| its.clone(), |number| format!("{its}.{number}"));
                    let what = match doc.assets[read.asset].kind.as_str() {
                        "image" => "picture",
                        "video" => "video",
                        "audio" => "sound",
                        _ => "file",
                    };
                    // A take named by its number, or approved, stays what's read though a newer one is made.
                    let again = match stand[read.asset].state {
                        _ if !doc.makes(read.asset) => format!("Add {its}'s {what} again"),
                        _ if read.number.is_some() => format!("Render {its} again and use the new one in {name}"),
                        Stand::Pinned { .. } => format!("Render {its} again and approve the new one"),
                        _ => format!("Render {its} again"),
                    };
                    return Err(cannot(&name, format!("{of}'s {what} isn't on this computer"))
                        .remedy(format!("{again}, take {of} out of {name}, or bring the file back from a computer that still has it.")));
                }
            }
            if let Some(why) = doc.assets[i].refusal() {
                return Err(why);
            }
            let with = doc.target(i);
            let is_auto = api::calcifer::tool::is_auto(&with);
            let mut auto_plan: Option<crate::router::AutoRoutePlan> = None;
            let mut auto_original_prompt = String::new();
            let effective_with = if is_auto {
                let raw_inputs = doc.inputs_of(i);
                let original_prompt = vlm_routes::original_prompt_of(&raw_inputs).ok_or_else(|| {
                    Error::new(
                        Kind::Validation,
                        "auto_prompt_empty",
                        format!("{name}: write a prompt before rendering with cozy/auto."),
                    )
                })?;
                let chosen = self.project.walker.lock().expect("walker lock").routes.get(&key).cloned();
                let Some(plan) = chosen else {
                    return Box::pin(self.asks_auto(ask, doc, stand, lock, i, &key, &target, &member, original_prompt)).await;
                };
                let routed_tool = plan.tool.clone();
                auto_original_prompt = original_prompt;
                auto_plan = Some(plan);
                routed_tool
            } else {
                with.clone()
            };
            // Read for the machine its plan sends it to: its code is made ready there, never first on another of its machines (cl-1115).
            let planned = member.on().filter(|on| target.on.contains(on)).map_or_else(|| target.on.clone(), |on| vec![on]);
            let package = self.again(|| self.host.package(&target.hub, &effective_with, &self.folder().dir, &planned, &key, Some(&member))).await?;
            if let Some(moved) = &package.moved {
                self.say(match moved.level {
                    api::calcifer::NoteLevel::Warning => Told::Warning { message: moved.message.clone(), name: None },
                    api::calcifer::NoteLevel::Info => Told::Said { message: moved.message.clone(), name: None },
                });
            }
            // What it outputs says what `defaults` fill, and so its key: planned again knowing that.
            // Never record a concrete routed tool's tags/makes under multi-kind `cozy/auto`.
            let first = || self.project.walker.lock().expect("walker lock").declared.insert(key.clone());
            if !is_auto && read_tags(doc, self.folder(), lock, i, &package, self.host.installed(&package.name), first) {
                self.project.walker.lock().expect("walker lock").again.insert(key.clone());
                return Ok(());
            }
            if let Some(why) = doc.bare_self_error(i, &package.reserved()) {
                return Err(Error::new(Kind::Validation, "input_missing", why).remedy(format!("Write <self.1> to name a fixed version, or edit {name}'s text.")));
            }
            let Some(maker) = package.maker()? else {
                let said = no_function(&name, &package.name);
                self.keep_failed(Some(&key), &name, &asset.kind, None, None, &Error::new(Kind::Validation, "no_function", said.clone()).remedy("Choose another tool for it."));
                self.say(Told::Warning { message: said, name: None });
                return Ok(());
            };
            let maker_named = format!("{}/{}", package.name, maker.function);
            crate::runs::check_native_servable(
                &package.name,
                &maker_named,
                package.document(),
                package.is_wasm || package.has_wasm_artifact,
                false,
            )?;
            let now = self.folder().lock()?;
            let explicit_seed = next.take.as_ref().and_then(|take| take.seed);
            let pickup = next.take.as_ref().and_then(|take| take.pickup.clone());
            let base_fields = doc.inputs_of(i);
            // Words go into the prompt here, and a part of a video is cut here, so both have to be here first.
            let mentions = graph::mentions_in(&Value::Object(base_fields.clone()));
            let parts: BTreeSet<usize> = mentions.iter().filter(|inner| graph::mention(inner).is_some_and(|mention| mention.span.is_some())).filter_map(|inner| doc.mentioned(i, inner)).map(|(j, _)| j).collect();
            let (mut gone, mut came) = (BTreeSet::new(), false);
            let mut reads: Vec<(Option<usize>, String)> = vec![];
            for read in &standing.reads {
                reads.extend(read.files.values().map(|sha256| (Some(read.asset), sha256.clone())));
            }
            reads.extend(pickup.iter().flat_map(|pickup| self.take_files(doc, lock, stand, &pickup.take)).map(|sha256| (None, sha256)));
            for (read, sha256) in reads {
                let Some(file) = lock.files.get(&sha256) else { continue };
                match (self.reach(file, &target.on).await, read) {
                    (Reach::Gone, _) => drop(gone.insert(sha256)),
                    (Reach::Fetch | Reach::There(_), Some(read)) if file.media() == Some(format::TEXT) || file.media() == Some("video") && parts.contains(&read) => {
                        self.fetching(&key, &name, &doc.assets[read].name, &sha256, &file.machine, Some(&member)).await?;
                        came |= file.media() == Some("video");
                    }
                    _ => {}
                }
            }
            let measured = match came {
                true => {
                    self.host.ffmpeg().await?;
                    let mut lock = self.folder().lock()?;
                    self.folder().measure(&mut lock)?;
                    Some(lock)
                }
                false => None,
            };
            let lock = measured.as_ref().unwrap_or(lock);
            let unknown = || Error::new(Kind::NotFound, "callable_unknown", format!("{} has no function called {}.", package.name, maker.function));
            let callable = package.callable(&maker.function).ok_or_else(unknown)?;
            // Its words may say what it goes on from: the end of that box's take. Then its expansion was written for that.
            let picked_here = pickup.is_some();
            let pickup = pickup.or_else(|| {
                let (j, version) = doc.picks_up(i, &callable)?;
                let number = version.or_else(|| stand[j].version()).or_else(|| Some(lock.asset(&doc.assets[j].name)?.latest_succeeded()?.number))?;
                let files = doc.version_files(j, number, lock)?;
                let file = lock.files.get(folder::main_of(&files)?)?;
                Some(api::calcifer::project::Pickup { take: format!("<{}.{number}>", doc.assets[j].name), out_frame: u32::try_from(file.frames).ok().filter(|frames| *frames > 0)? })
            });
            if let Some((j, _)) = doc.picks_up(i, &callable).filter(|_| pickup.is_none()) {
                let of = &doc.assets[j].name;
                return Err(Error::new(Kind::Validation, "pickup_no_take", format!("{name} goes on from {of}, and there's no video of it to go on from.")).remedy(format!("Render {of} first, or take <pickup:{of}> out.")));
            }
            let fields = match &auto_plan {
                Some(plan) => build_auto_effective_fields(
                    &base_fields,
                    &callable,
                    plan,
                    &auto_original_prompt,
                ),
                None => doc.inputs_for(i, &callable),
            };
            let (reserved, title) = (package.reserved(), package.title());
            // What its package won't make ends here, before its prompt is rewritten, a machine chosen or anything downloaded (cr-760).
            let as_typed = binder::Call {
                name: &name, tool: &effective_with, package: &package.name, title: &title, callable: &callable, fields: &fields, reserved: &reserved,
                doc, own: Some(i), lock, stand, gone: &gone, pickup: pickup.as_ref(), inline: &[], enhanced: None,
            };
            // Not a chat that goes on from an answer: its question may be empty, and what it goes on from isn't there yet.
            let goes_on = next.take.as_ref().and_then(|take| take.chat.as_ref()).is_some_and(|chat| chat.after.is_some());
            if !goes_on && let Some(why) = self.refused_as_bound(&as_typed, &package, &maker.function, lock) {
                return Err(Error::new(Kind::Validation, "invalid_request", why.message));
            }
            // A checkpoint that was chosen is never left for another one: what it can't make with it is said, and nothing is sent.
            let lacks = {
                let walker = self.project.walker.lock().expect("walker lock");
                let models = walker.quotables.get(&key).map(|job| job.models.as_slice()).unwrap_or_default();
                models.iter().find(|model| !model.lacks.is_empty()).map(|model| (model.model.clone(), model.lacks.join(" and ")))
            };
            if let Some((model, parts)) = lacks {
                return Err(Error::new(Kind::Validation, "model_choice_unloadable", format!("{name}: {model} has no {parts}, which this needs.")).remedy("Choose another checkpoint under Models & LoRAs, or take this one off."));
            }
            // Two-layer memoized prompt enhancement (cl-1454 Phase 1B, cl-1629):
            // Owner decision (2026-12-25): prompt enhancement is ON by default for all image/video
            // nodes including `cozy/auto` (after routing resolves the concrete target tool),
            // controlled by global Settings (`qwen4` / `official` falling back to `qwen4` / `off`)
            // and per-node `rewriter: off` / `--no-enhance`.
            let take_no_enhance = next.take.as_ref().is_some_and(|t| t.no_enhance);
            let take_rewriter = next.take.as_ref().and_then(|t| t.rewriter.as_deref());
            let api = self.host.api();
            let enhancer_mode = rewriter_of(next.take.as_ref(), asset, &api.machines.prompt_enhancer());
            let chosen_rewriter = (take_no_enhance || take_rewriter.is_some() || asset.rewriter.is_some()).then(|| enhancer_mode.to_string());
            let auto_models = auto_plan.as_ref().and_then(|p| p.models_override.as_ref());
            let model_key = if is_auto {
                format::model_key(&effective_with, auto_models.or_else(|| asset.made.get("models")))
            } else {
                asset
                    .active_model_key()
                    .unwrap_or_else(|| format::model_key(&effective_with, asset.made.get("models")))
            };
            let enhance_made = if let Some(models_val) = auto_models {
                let mut m = asset.made.clone();
                m.insert("models".to_owned(), models_val.clone());
                Some(m)
            } else {
                None
            };
            let mut active_enhanced: Option<format::EnhancedPrompt> = None;
            let mut enhance_note: Option<String> = None;
            // Until it's sent, as it waits for the others' rewrites too.
            let mut _rewriting = None;
            // Longer than its model makes in one go: its words are divided over them as it's sent, not rewritten.
            let (long, mut divide) = (crate::runs::goes::count(&callable, &fields) > 1, false);
            let explicit_fields = ::api::param_inference::collect_explicit_fields(&fields);
            if enhancer_mode != ::api::canonical_prompt::EnhancerMode::Off
                && binder::primary_prompt_field(&callable).is_some()
                && callable.allows_prompt_enhancement()
                && !crate::enhance::is_non_enhanced_package(&package.name)
            {
                let iface = package.interface();
                let effective_mode = crate::enhance::effective_enhancer_mode(
                    &enhancer_mode,
                    &package.name,
                    Some(&iface),
                    &maker.function,
                );
                let eligible = ::api::builtins::find(&package.name).is_some()
                    || iface.prompt_guide.is_some()
                    || take_rewriter.is_some();
                divide = long;
                if eligible && !long {
                    let pickup_adds_inferable = picked_here
                        && callable.request.fields.iter().any(|f| {
                            f.is_inferable()
                                && f.when().is_some_and(|w| w.field == "pickup")
                                && !::api::param_inference::is_param_locked(
                                    &callable,
                                    &f.name,
                                    &explicit_fields,
                                )
                        });
                    // A rewriter named for this render alone writes, and the assistant's isn't sent.
                    let goes = |ep: &format::EnhancedPrompt| ep.goes_with(&effective_mode) && (take_rewriter.is_none() || ep.by() == api::calcifer::project::WrittenBy::Rewriter);
                    let cached_ep = if pickup_adds_inferable {
                        None
                    } else if is_auto {
                        asset
                            .enhanced
                            .get(&model_key)
                            .filter(|ep| {
                                ep.active
                                    && !ep.is_empty()
                                    && format::basis_holds(ep.basis.as_deref(), standing.basis.as_deref())
                                    && goes(ep)
                                    && ::api::param_inference::still_fits(&callable, ep.inferred_params.keys(), &explicit_fields)
                            })
                    } else {
                        doc.enhanced_in_force(i, stand)
                            .filter(|ep| {
                                goes(ep)
                                    && ::api::param_inference::still_fits(&callable, ep.inferred_params.keys(), &explicit_fields)
                            })
                    };
                    if let Some(ep) = cached_ep.filter(|ep| binder::finds_chosen(&binder::Call { enhanced: Some(ep), ..as_typed })) {
                        active_enhanced = Some(ep.clone());
                    } else {
                        let raw_call = binder::Call {
                            name: &name,
                            tool: &effective_with,
                            package: &package.name,
                            title: &title,
                            callable: &callable,
                            fields: &fields,
                            reserved: &reserved,
                            doc,
                            own: Some(i),
                            lock,
                            stand,
                            gone: &gone,
                            pickup: pickup.as_ref(),
                            inline: &[],
                            enhanced: None,
                        };
                        let existing_pinned: Vec<String> = asset
                            .enhanced
                            .get(&model_key)
                            .map(|ep| ep.pinned_references.clone())
                            .unwrap_or_default();
                        if let Ok(Some((bundle, canonical))) =
                            crate::enhance::compile_project_bundle(&raw_call, &existing_pinned)
                        {
                            let cancel = Some(vlm_routes::project_cancel_signal(&api, &self.project.root));
                            let prompt_inputs =
                                crate::enhance::prompt_inputs_with_pickup(&fields, pickup.is_some());
                            let prompt = || crate::enhance::PromptFor {
                                package: &package.name,
                                entrypoint: &maker.function,
                                model_target: &model_key,
                                callable: &callable,
                                interface: Some(&iface),
                                made: enhance_made.as_ref().unwrap_or(&asset.made),
                                canonical: &canonical,
                                bundle: Some(&bundle),
                                pinned_references: &existing_pinned,
                                explicit_inputs: prompt_inputs.as_ref(),
                                explicit_fields: Some(&explicit_fields),
                                mode: enhancer_mode.clone(),
                            };
                            let (in_line, is_in_line) = tokio::sync::oneshot::channel();
                            let place = crate::enhance::Place {
                                project: Some(self.project.id.clone()),
                                on: self.rewrites_on(&key, &target.on),
                                hub: target.hub.clone(),
                                downloads: self.may_download(&key, true),
                                cancel,
                                in_line: Some(in_line),
                                box_label: Some(crate::enhance::BoxLabel {
                                    box_id: self.folder().reading_boxes(|written| written.get(&name).map(|held| draft_takes::slot(held, next.take.as_ref().and_then(|take| Some(take.draft.as_ref()?.id.as_str())))))?.unwrap_or_else(|| asset.id.clone()),
                                    box_name: name.clone(),
                                    generation: None,
                                }),
                                ..Default::default()
                            };
                            let mut rewrite = Box::pin(api.enhancer.enhance(&api, prompt(), place, false, false));
                            let outcome = tokio::select! {
                                biased;
                                made_before = &mut rewrite => made_before,
                                // What's ready goes in line after it, so that its model needn't be loaded between two renders, and doesn't wait until it's made.
                                _ = is_in_line => {
                                    member.awaits_rewrite();
                                    _rewriting = Some(OnTheWay::new(&self.project.rewriting, &key));
                                    self.sync();
                                    crate::events::project_settled(&self.folder().dir);
                                    rewrite.await
                                }
                            };
                            match outcome {
                                Ok(crate::enhance::EnhanceOutcome::Enhanced(res)) => {
                                    let ep = res.to_crdt_entry(standing.basis.clone());
                                    if !pickup_adds_inferable && next.take.as_ref().is_none_or(|take| take.with.is_none()) {
                                        let _ = match next.take.as_ref().and_then(|take| take.draft.as_ref()) {
                                            Some(drafted) => draft_takes::keep_rewrite(self.folder(), &name, drafted, &model_key, standing.basis.as_deref(), ep.clone()),
                                            None => vlm_routes::persist_enhanced_prompt(
                                                self.folder(),
                                                &name,
                                                &model_key,
                                                standing.basis.as_deref(),
                                                ep.clone(),
                                            ),
                                        };
                                    }
                                    active_enhanced = Some(ep);
                                }
                                // No room for its rewriter: it waits for that as for its own model's, not sent as it was typed.
                                // Its rewriter would download something large here: its person is asked, as for its own models.
                                Ok(crate::enhance::EnhanceOutcome::Skipped { unagreed: Some(why), .. }) => {
                                    if self.asks_nobody(&key) {
                                        return Err(why);
                                    }
                                    let bytes = crate::vlm::unagreed(&why).unwrap_or_default();
                                    self.waits_for_word(&key, &name, bytes, &prompt().rewriting().map(|rewriting| rewriting.reads()).into_iter().collect::<Vec<_>>(), true)?;
                                    self.project.walker.lock().expect("walker lock").again.insert(key.clone());
                                    return Ok(());
                                }
                                Ok(crate::enhance::EnhanceOutcome::Skipped { note, no_room: true, unsent, .. }) => {
                                    let waits = self.rewrite_waits(&key, &target, &enhancer_mode, prompt().rewriting()).await;
                                    if let Some(mut unsent) = unsent {
                                        // Why, and what can be done, stands under it.
                                        unsent.remedy = Some(std::mem::replace(&mut unsent.message, "The prompt couldn't be rewritten.".into()));
                                        return Err(unsent);
                                    }
                                    if waits {
                                        self.project.walker.lock().expect("walker lock").again.insert(key.clone());
                                        return Ok(());
                                    }
                                    enhance_note = Some(note);
                                }
                                Ok(crate::enhance::EnhanceOutcome::Skipped { note, .. }) => {
                                    enhance_note = Some(note);
                                }
                                Ok(crate::enhance::EnhanceOutcome::Unwritten(error)) => return Err(error),
                                Ok(crate::enhance::EnhanceOutcome::Canceled { note }) => {
                                    enhance_note = Some(note);
                                }
                                Ok(crate::enhance::EnhanceOutcome::Off) => {}
                                // Cut off by Calcifer's stop: the take stays in the queue, for the next one to send (cl-1628).
                                Err(_) => std::future::pending().await,
                            }
                        }
                    }
                }
            }
            let inputs = doc.key_with_enhanced(i, &standing.reads, active_enhanced.as_ref());
            // Canceled meanwhile: not sent. `submit` asks again as it records its run on its way, in the same write a cancel makes.
            let stands = |owed: &folder::Owed| owed.asks.iter().find(|mine| mine.id == ask.id).is_some_and(|mine| match &next.take {
                Some(take) => mine.takes.iter().any(|still| still.key == take.key),
                None => !mine.sent.contains(&name_key(&self.called(&key, &name))),
            });
            let refused = next.take.as_ref().and_then(|take| take.chat.as_ref()?.refused.clone());
            // One key is one run: a question its model refused is asked again under another, and so is what found no room on its machine.
            let mut under = if refused.is_some() { format!("{key}-2") } else { key.clone() };
            if let Some(times @ 1..) = next.take.as_ref().map(|take| take.roomless) {
                under = format!("{under}-room-{times}");
            }
            let chat = chat::prompt_of(&callable.request);
            let picks_up = pickup.is_some();
            // A chat goes on from an answer by its words, no frame of it.
            let (pickup, answered) = if chat.is_some() { (None, pickup) } else { (pickup, None) };
            // What its person didn't write is told apart from what they did.
            let pasted = next.take.as_ref().and_then(|take| take.chat.as_ref()).map_or(&[][..], |asked| &asked.pasted);
            let marked = chat.and_then(|prompt| Some((prompt, chat::marked(&self.project.id, doc, i, prompt, pasted, &reserved)?)));
            let mut fields = std::borrow::Cow::Borrowed(&fields);
            if active_enhanced.is_none() {
                fields = std::borrow::Cow::Owned(doc.told_fields(i, fields.into_owned()));
            }
            if let Some((prompt, marked)) = &marked {
                fields.to_mut().insert((*prompt).to_owned(), marked.text.clone().into());
            }
            let call = binder::Call { name: &name, tool: &effective_with, package: &package.name, title: &title, callable: &callable, fields: &fields, reserved: &reserved, doc, own: Some(i), lock, stand, gone: &gone, pickup: pickup.as_ref(), inline: &[], enhanced: active_enhanced.as_ref() };
            let mut bound = binder::bind(&call)?;
            let inferred_params = std::mem::take(&mut bound.inferred_params);
            let selected_references = std::mem::take(&mut bound.selected_references);
            let omitted_references = std::mem::take(&mut bound.omitted_references);
            let prompt = AskedPrompt {
                typed: (active_enhanced.as_ref())
                    .and_then(|_| binder::bind(&binder::Call { enhanced: None, ..call }).ok())
                    .map(|typed| crate::enhance::typed_words(&typed.payload, &bound.payload))
                    .map(|mut typed| {
                        // What it comes after is spelled out for its model, and kept as it stands in the box.
                        let as_typed = fields.get(format::PROMPT).and_then(Value::as_str).filter(|words| graph::mentions(words).into_iter().filter_map(graph::mention).any(|read| read.comes_after()));
                        if let (Some(words), Some(held)) = (as_typed, typed.get_mut(format::PROMPT)) {
                            *held = words.to_owned();
                        }
                        typed
                    })
                    .unwrap_or_default(),
                rewriter: chosen_rewriter,
                inferred_params: inferred_params.clone(),
                selected_references: selected_references.clone(),
                omitted_references: omitted_references.clone(),
                shot: None,
                with: take_with::kept(doc, i, next.take.as_ref(), &model_key, active_enhanced.as_ref()),
                draft: draft_takes::asked_of(doc, i, next.take.as_ref()),
            };
            self.cut(&mut bound, lock).await.map_err(|why| cannot(&name, why))?;
            let (mut input, mut warnings, unused) = (bound.payload, bound.warnings, bound.unused);
            if let Some((prompt, marked)) = &marked {
                marked.say(prompt, &mut input);
            }
            let turn = match chat {
                Some(prompt) => {
                    let asked = next.take.as_ref().and_then(|take| take.chat.as_ref());
                    let after = match (&answered, asked.and_then(|asked| asked.after.as_deref())) {
                        // Its tool wasn't known here to be a chat's when it was asked.
                        (Some(answered), None) => Some(chat::answer(&now, &name, &answered.take)?.id.as_str()),
                        (_, after) => after,
                    };
                    let returned = asked.map_or(&[][..], |asked| &asked.returned);
                    let landed = after.map(|after| chat_work::landed(&self.project, &now, &name, after, asked.is_some_and(|asked| asked.asks))).transpose()?.unwrap_or_default();
                    let (mut turn, view) = chat::turn(self.folder(), &now, &name, prompt, &input, after, returned, !landed.takes.is_empty())?;
                    let came = landed.told(turn.asks());
                    (turn.landed, turn.stopped) = (landed.takes, landed.stopped);
                    turn.again = asked.is_some_and(|asked| asked.again);
                    turn.at = asked.and_then(|asked| asked.at.clone());
                    turn.pasted = pasted.to_vec();
                    turn.functions = functions::offered(&mut input, &maker.accepts, turn.asks(), doc.assets[i].id == assistant::ID);
                    let looks = turn.at.as_ref().map(|at| assistant::looking(self.folder(), at)).transpose()?.unwrap_or_default();
                    let told = [looks, came].into_iter().filter(|part| !part.is_empty()).collect::<Vec<_>>().join("\n");
                    if !told.is_empty() {
                        turn.told = told;
                        input.insert(prompt.to_owned(), turn.question());
                    }
                    // A range cut for this question is a file of the project's from here, as later turns send it again.
                    for file in turn.files().filter(|file| !now.files.contains_key(*file)) {
                        let clip = self.clips.lock().expect("clips lock").get(file).cloned();
                        clip.map(|clip| self.folder().keep(&clip)).transpose()?;
                    }
                    let how = chat_fit::How::Question { waited: asked.is_some_and(|asked| asked.waited), member: &member };
                    let asking = chat_fit::Asking { key: &key, name: &name, doc, i, stand, lock: &now, target: &target, stands: &stands, how };
                    let view = self.fitted(&asking, &package, prompt, &input, refused, &mut turn, view).await?;
                    if view.cut {
                        warnings.push(format!("{name}: an earlier answer was deleted, so the model doesn't see what came before it."));
                    }
                    if !view.messages.is_empty() {
                        input.insert(chat::MESSAGES.into(), Value::Array(view.messages));
                    }
                    Some(turn)
                }
                None => None,
            };
            // The box's own seed, or its tool's.
            let own_seed = input.get("seed").and_then(Value::as_u64);
            if let Some(seed) = explicit_seed {
                if maker.accepts.contains("seed") {
                    input.insert("seed".into(), json!(seed));
                } else {
                    warnings.push(format!("{name}: {} takes no seed, so --seed {seed} was ignored.", package.name));
                }
            }
            let seed = input.get("seed").and_then(Value::as_u64);
            warnings.dedup();
            // A function with no seed has one result per inputs, as has an asset that names one.
            let fixed = input.contains_key("seed");
            let seeded = !fixed && maker.accepts.contains("seed");
            let holds = now
                .made_of(&name, &inputs, seed, own_seed)
                .map(|version| version.number);
            let going = now
                .pending
                .values()
                .any(|pending| name_key(&pending.asset) == name_key(&name) && pending.version.inputs == inputs && pending.version.seed.or(own_seed) == seed && !pending.version.goes_on());
            // A person's question is answered each time it's asked, though the answer may be the same.
            let questioned = next.take.as_ref().and_then(|take| take.chat.as_ref()).is_some_and(|chat| chat.waited);
            if !seeded && !picks_up && !questioned && (holds.is_some() || going) {
                // A fixed seed is the box's (or its tool's), never the package's.
                let why = if fixed { "its seed is fixed".to_owned() } else { format!("{} takes no seed", package.name) };
                match holds {
                    Some(number) => self.stands(&key, &name, noun, number, format!("{why}, so the same inputs always give the same result")),
                    None => {
                        let reason = if fixed {
                            format!("{why}, so one take is already being made (set `seed: null` or pass `--seed A,B,C` for multiple takes)")
                        } else {
                            format!("{why}, so one take is already being made")
                        };
                        self.say(Told::Said { message: format!("{name}: {reason}"), name: Some(name.clone()) });
                        keep_job(
                            self.folder(),
                            self.project.jobs.ended(Job {
                                id: key.clone(),
                                asset: name.clone(),
                                state: JobState::Done,
                                noun: noun.into(),
                                why: Some(reason),
                                ..Job::default()
                            }),
                        );
                    }
                }
                return self.folder().update_lock(|lock| {
                    lock.unneeded(&key);
                    lock.leaves(&key, Left::Stands);
                });
            }
            let now = self.folder().lock()?;
            let mine = now.walk.asks.iter().find(|mine| mine.id == ask.id);
            if !stands(&now.walk) {
                return Ok(());
            }
            // Renamed or another take landed meanwhile: what this read says what was, so its turn comes again.
            // Checked before side effects (draft seed, warnings, clearing failed) so a retry starts cleanly.
            if mine.is_some_and(|mine| mine.digest != ask.digest) {
                self.project.walker.lock().expect("walker lock").again.insert(key.clone());
                return Ok(());
            }
            if self.outgrows(&key, &package, &maker.function, &input, None) {
                self.project.walker.lock().expect("walker lock").again.insert(key.clone());
                return Ok(());
            }
            // Its machines stopped while it was on its way.
            let mut send_target = target.clone();
            send_target.on = self.goes_to(&ask.id, &send_target).await?;
            if send_target.on.is_empty() {
                return self.unsent(ask, &key, &name);
            }
            warnings.iter().for_each(|message| self.say(Told::Warning { message: message.clone(), name: None }));
            if let Some(note) = enhance_note {
                self.say(Told::Said {
                    message: format!("{name}: {note}"),
                    name: Some(name.clone()),
                });
            }
            // What it can't use is struck through on its box, and said once here: a note, not a warning.
            unused.iter().for_each(|unused| self.say(Told::Said { message: unused.line(&name), name: Some(name.clone()) }));
            let (effective_made, routed_provenance) = match auto_plan {
                Some(plan) => {
                    let mut made = Map::new();
                    if let Some(models_val) = plan.models_override {
                        made.insert("models".to_owned(), models_val);
                    }
                    if let Some(lora_val) = plan.lora_override {
                        made.insert("lora".to_owned(), lora_val);
                    }
                    (Some(made), Some(plan.provenance))
                }
                None => (None, None),
            };
            let mut version_fields = doc.authoring_fields(i);
            if let Some(look) = next.take.as_ref().and_then(|take| take.character_look.as_deref()) {
                // For Retry. This belongs to the project's version, never the model request.
                version_fields.insert("character_look".into(), json!(look));
            }
            if let Some(ref ep) = active_enhanced
                && !model_key.is_empty()
            {
                let mut enhanced_map = asset.enhanced.clone();
                enhanced_map.insert(model_key.clone(), ep.clone());
                version_fields.insert(
                    format::ENHANCED.to_owned(),
                    format::enhanced_to_value(&enhanced_map),
                );
            }
            let version_text = doc.text(i, false);
            // Its id is its take's, from the render that asked it (cl-945).
            let mut number = next.take.as_ref().map_or(0, |take| take.number);
            // An upscale is numbered as it lands, and not among the takes.
            let upscale_of = next.take.as_ref().and_then(|take| Some(folder::UpscaleOf { take: take.upscales()?.to_owned(), ..Default::default() }));
            if number == 0 && upscale_of.is_none() {
                // Asked of an older build, which numbered a take as it was sent (cl-1573).
                self.folder().update_lock(|lock| number = lock.number(&name, &asset.kind))?;
            }
            let created_at_ms = next.take.as_ref().and_then(|take| take.created_at_ms).or_else(|| Some(now_ms()));
            let mut version = Version { id: key.clone(), number, created_at_ms, inputs: inputs.clone(), warnings, text: version_text.filter(|_| upscale_of.is_none()), upscale_of, fields: Some(version_fields), with: next.take.as_ref().and_then(|take| Some(take.with.as_ref()?.tool.clone())), routed: routed_provenance, inferred_params, selected_references, omitted_references, ..Default::default() };
            if let Some(seed) = explicit_seed.filter(|_| maker.accepts.contains("seed")) {
                version.seed = Some(seed);
            } else if seeded {
                // Consume it once so `-n N` never hands the same failed seed to multiple concurrent takes.
                let mut tried = None;
                if now.seed_again(&name, &inputs).is_some() {
                    let _ = self.folder().update_lock(|lock| {
                        tried = lock.seed_again(&name, &inputs);
                        if let Some(held) = lock.assets.get_mut(&name_key(&name)).filter(|_| tried.is_some()) {
                            held.tried = None;
                        }
                    });
                }
                // Else the seed its draft was predicted with (cl-1123): the request its machine made ready is the one it is sent, and
                // that item stays listed for it, whatever the box is guessed as before it is sent.
                version.seed = Some(tried.unwrap_or_else(|| {
                    if version.with.is_some() { return new_seed() }
                    self.host.api().machines.lists.taking(&self.folder().dir.to_string_lossy(), &name);
                    self.project.take_draft_seed(&name)
                }));
            }
            version.pickup = pickup;
            version.turn = turn;
            let words = (asset.kind == format::TEXT).then(|| api::calcifer::tool::text_field(&callable).map(str::to_owned)).flatten();
            let pending = Pending { job: key.clone(), kind: asset.kind.clone(), ask: ask.id.clone(), asset: name.clone(), version, run: 0, take: next.take.clone().map(|take| Box::new(folder::Take { number, ..take })), words, target: send_target, stopped: false, box_id: asset.id.clone() };
            // What failed of the box isn't mended by an upscale.
            if pending.version.upscale_of.is_none() && now.asset(&name).is_some_and(|held| held.failed.is_some()) {
                self.folder().update_lock(|lock| {
                    if let Some(held) = lock.assets.get_mut(&name_key(&name)) {
                        held.failed = None;
                    }
                })?;
            }
            let made_for_submit = effective_made.as_ref().unwrap_or(&asset.made);
            self.submit(&under, input, prompt, &package, asset, made_for_submit, pending, &stands, member, &unused, divide).await
        };
        let sent = tokio::select! {
            sent = sent => sent,
            // What it waited for ends with it, as its prompt's rewrite does: nothing sent, nothing failed.
            () = self.canceled(&key) => return Ok(()),
        };
        match &sent {
            // The summary it waited for saw the stop first. A lock ends the runs before it cancels what else goes on: caught by that, the question
            // ends as anything does that's just being sent (`failed_of`), whatever hides the project by now.
            Err(error) if error.code == chat_fit::STOPPED => {
                return if vault::hidden(&self.project.root) { Err(Error::new(Kind::Conflict, "project_locked", BY_LOCK)) } else { Ok(()) };
            }
            // What it asked on its way, its prompt's rewrite or Auto's choice, came back from a machine that ended (cl-1799): it's still owed,
            // has its turn again, and the next plan says what it waits for. As often as a new rental never comes, else a few times.
            Err(error) if error.code == UNSENT && (error.metadata.is_some() || self.place_again(&key)) => {
                let mut walker = self.project.walker.lock().expect("walker lock");
                if let Some(missed) = error.metadata.clone().and_then(|missed| serde_json::from_value(missed).ok()) {
                    walker.missed.insert(key.clone(), missed);
                }
                walker.again.insert(key.clone());
                return Ok(());
            }
            // It's owed until its box says why it isn't made (`Done::Sent`).
            _ => {}
        }
        sent
    }

    /// Job `key`'s cancel is saved, and no run of it is on its way: one that is ends as `submit` has it.
    async fn canceled(&self, key: &str) {
        loop {
            let told = self.project.canceled.notified();
            let stopped = self.project.walker.lock().expect("walker lock").graph.job(key).is_some_and(|job| job.stopped);
            if stopped && !self.on_the_way.lock().expect("on the way lock").contains(key) {
                return;
            }
            told.await;
        }
    }

    /// Whether this walk sends anywhere but this computer's own machine, which needs no network.
    fn elsewhere(&self) -> bool {
        let Ok(lock) = self.folder().lock() else { return false };
        let on = lock.walk.asks.iter().map(|ask| &ask.target).chain(lock.pending.values().map(|pending| &pending.target));
        on.flat_map(|target| &target.on).any(|on| !matches!(on, On::Machine(name) if name.eq_ignore_ascii_case("local")))
    }

    /// `what` job `key` reads, `sha256`, from `machine`, here, which its row says meanwhile. This computer with no network says nothing of
    /// whether it can be had: that waits for the network. Err: why it can't.
    async fn brought(&self, key: &str, what: &str, sha256: &str, machine: &str) -> Result<(), String> {
        struct Shown<'a>(&'a Project, &'a str);
        impl Drop for Shown<'_> {
            fn drop(&mut self) { self.0.fetching.lock().expect("fetching lock").remove(self.1); }
        }
        let tells = || {
            self.sync();
            crate::events::project_settled(&self.folder().dir);
        };
        self.project.fetching.lock().expect("fetching lock").insert(key.to_owned(), format!("{what} from {machine}"));
        let shown = Shown(&self.project, key);
        tells();
        let brought = loop {
            match self.host.fetch(&self.folder().dir, sha256, machine).await {
                Err(_) if !vault::closes(&self.project).await && self.elsewhere() && !self.host.online().await => tokio::time::sleep(OFFLINE).await,
                fetched => break fetched,
            }
        };
        drop(shown);
        tells();
        brought
    }

    /// [`Self::brought`] for box `name`, which can't render without it. A lock says nothing of whether it can be had.
    /// What comes may take minutes: the others it would go with (`member`) go without it.
    async fn fetching(&self, key: &str, name: &str, what: &str, sha256: &str, machine: &str, member: Option<&host::Member>) -> Result<(), Error> {
        if let Some(member) = member { member.leave(); }
        // The rental it goes to isn't idle as the file begins to come, nor as long as more of it comes. Never while nothing does: it's paid for.
        let keeps = async {
            let Some(On::Machine(goes)) = member.map(|member| &member.goes) else { return std::future::pending().await };
            let mut most = 0;
            loop {
                self.host.keeps(goes).await;
                loop {
                    tokio::time::sleep(KEEPS).await;
                    let now = self.host.come(&self.folder().dir, sha256, machine).await;
                    if now > most {
                        most = now;
                        break;
                    }
                }
            }
        };
        let brought = tokio::select! {
            brought = self.brought(key, what, sha256, machine) => brought,
            never = keeps => never,
        };
        let Err(why) = brought else { return Ok(()) };
        vault::still_open(&self.project).await?;
        Err(cannot(name, format!("couldn't download {what} from {machine}: {}", inner(&why))))
    }

    /// The files of the take a pickup names, `<shot_1.3>`.
    fn take_files(&self, doc: &Doc, lock: &Lock, stand: &[Standing], take: &str) -> Vec<String> {
        let Some(mention) = graph::mentions(take).first().and_then(|inner| graph::mention(inner)) else { return vec![] };
        let Some(j) = doc.find(mention.name) else { return vec![] };
        let files = match mention.version {
            Some(number) => doc.version_files(j, number, lock),
            None => stand[j].files.clone(),
        };
        files.into_iter().flat_map(|files| files.into_values()).collect()
    }

    /// Each range `bound` names cut on this computer with cozy's ffmpeg, and named in its payload by the clip's hash.
    async fn cut(&self, bound: &mut binder::Bound, lock: &Lock) -> Result<(), String> {
        if bound.cuts.is_empty() {
            return Ok(());
        }
        let home = self.host.home();
        let scope = crate::private_io::of_path(&self.project.folder.dir).map_err(|e| e.into_message())?;
        let dir = crate::private_io::clips(scope.as_ref()).map_err(|e| e.into_message())?.to_path_buf();
        let clips = crate::runs::clip::Clips { dir, home: home.clone() };
        let mut cut = vec![];
        for range in &bound.cuts {
            let file = lock.files.get(&range.source).ok_or_else(|| format!("{} isn't one of this project's files", folder::prefix_of(&range.source)))?;
            let Some(path) = self.folder().path(&file.path).filter(|_| self.folder().file_exists(&file.path)) else {
                return Err(format!("to cut a range of {}, Cozy needs it on this computer and measured. Open the project in the browser to download it", folder::prefix_of(&range.source)));
            };
            if file.fps <= 0.0 {
                return Err(format!("to cut a range of {}, Cozy needs it on this computer and measured. Open the project in the browser to download it", folder::prefix_of(&range.source)));
            }
            let mut notes = vec![];
            let ffmpeg = clips.ffmpeg().await.map_err(|e| e.into_message())?;
            let access = vault::admit_work(&self.project).await.map_err(|e| e.into_message())?;
            let made = clips.cut(&range.range.to_string(), &path, range.range, file.fps, &mut notes, ffmpeg, access).await.map_err(|e| e.into_message())?;
            notes.into_iter().filter(|note| note.level == api::calcifer::NoteLevel::Warning).for_each(|note| self.say(Told::Warning { message: note.message, name: None }));
            let clip = made.clip.clone();
            let access = vault::admit_work(&self.project).await.map_err(|e| e.into_message())?;
            let sha256 = tokio::task::spawn_blocking(move || {
                // Held by this blocking task now: its own reads of the project (a tool it starts) are granted beside it.
                let _access = access.here();
                folder::hash(&clip)
            }).await.map_err(|e| e.to_string())?.map_err(|e| e.into_message())?;
            self.clips.lock().expect("clips lock").insert(sha256.clone(), made.clip);
            cut.push(sha256);
        }
        let mut payload = Value::Object(std::mem::take(&mut bound.payload));
        binder::cuts_filled(&mut payload, &bound.cut_slots, &cut);
        bound.payload = payload.as_object().cloned().unwrap_or_default();
        Ok(())
    }

    /// Where a run going `on` can read `file` from.
    async fn reach(&self, file: &folder::File, on: &[On]) -> Reach {
        if !file.stays() || self.folder().file_exists(&file.path) {
            return Reach::Here;
        }
        if let Some(machine) = self.host.holding(&self.project.located(), &file.sha256, file.length, on).await {
            return Reach::There(machine);
        }
        match self.host.fetchable(&self.folder().dir, &file.sha256, &file.machine).await {
            true => Reach::Fetch,
            false => Reach::Gone,
        }
    }

    /// The films that `shots` show, on this computer. One that isn't is fetched. One that can't be isn't made and paid again unasked: a sync may still
    /// bring it.
    async fn films_here(&self, key: &str, name: &str, timeline: &strassen_media::timeline::Timeline, shots: &BTreeSet<String>, target: &Target) -> Result<(), Error> {
        let lock = self.folder().lock()?;
        for shot in timeline.shots.iter().filter(|shot| shots.contains(&shot.id)) {
            let Some(take) = &shot.take else { continue };
            let gone = || cannot(name, format!("the film of {} isn't on this computer. Sync the project, or render that shot again", shot.label.as_deref().unwrap_or(&shot.id)));
            let file = lock.files.get(&take.video_sha256).ok_or_else(gone)?;
            match self.reach(file, &target.on).await {
                Reach::Here => {}
                Reach::Fetch | Reach::There(_) => self.fetching(key, name, folder::prefix_of(&take.video_sha256), &take.video_sha256, &file.machine, None).await?,
                Reach::Gone => return Err(gone()),
            }
        }
        Ok(())
    }

    /// Multi-shot DAG wave executor for canonical `video_timeline` v2 (and upgraded v1 timelines).
    /// Runs independent shots concurrently within each topological wave, plays the films that were made for
    /// what a shot says, cascades downstream on single-shot regeneration, and assembles the final multi-track
    /// composite MP4 on CPU (`cl-1845`). Each film is listed as it lands, so a restart goes on with what's missing.
    #[allow(clippy::too_many_arguments)]
    async fn run_video_timeline(
        &self,
        ask: &Ask,
        doc: &Doc,
        stand: &[Standing],
        lock: &Lock,
        next: Next,
        target: Target,
        approve: bool,
    ) -> Result<(), Error> {
        let i = next.i;
        let asset = &doc.assets[i];
        let name = asset.name.clone();
        let key = next.key.clone();
        let target_shot = next
            .take
            .as_ref()
            .and_then(|take| take.target_video_shot())
            .map(str::to_owned);
        let raw_timeline = asset
            .video_timeline
            .as_ref()
            .ok_or_else(|| cannot(&name, "Missing saved video timeline.".into()))?;
        let mut timeline = video_timeline::parse(raw_timeline)?
            .ok_or_else(|| cannot(&name, "Missing saved video timeline.".into()))?;
        let goes = video_timeline::h3_goes();
        // Shots of it that were on their way as Cozy stopped: it has its turn once they've landed.
        if self.folder().walk_now()?.pending.values().any(|sent| sent.version.of_shot.as_ref().is_some_and(|of| of.asked == key)) {
            return Ok(());
        }
        // One render of a box's timeline at a time: the next finds the films of this one, and pays for none of them again.
        let turn = self.project.timelines.lock().expect("timelines lock").entry(asset.id.clone()).or_default().clone();
        let _turn = tokio::select! {
            turn = turn.lock_owned() => turn,
            () = self.canceled(&key) => return Err(Error::new(Kind::Validation, CANCELED, "The timeline render was canceled.")),
        };
        // Those that another render of it had on their way as Cozy stopped.
        let mut edits = crate::events::edits();
        while self.folder().walk_now()?.pending.values().any(|sent| sent.version.of_shot.is_some() && sent.box_id == asset.id) {
            tokio::select! {
                _ = edits.changed() => {}
                () = self.canceled(&key) => return Err(Error::new(Kind::Validation, CANCELED, "The timeline render was canceled.")),
            }
        }
        let lock = &self.folder().lock()?;
        let schedule = timeline.schedule().map_err(|cycle| {
            cannot(
                &name,
                format!(
                    "Cyclic shot dependency: {}.",
                    cycle.cycle_shots.join(" -> ")
                ),
            )
        })?;
        let explicit_seed = next.take.as_ref().and_then(|t| t.seed);
        let one = match &target_shot {
            Some(req_id) => Some(
                video_timeline::resolve_target_shot(&timeline, req_id)
                    .ok_or_else(|| cannot(&name, format!("Timeline has no shot `{req_id}`.")))?
                    .id
                    .clone(),
            ),
            None => None,
        };
        // Made anew for this very take already, before a restart: it stands.
        let made = |shot: &String| {
            lock.asset(&name).is_some_and(|held| held.films_of(shot).iter().any(|film| film.of_shot.as_ref().is_some_and(|of| of.asked == key)))
        };
        let mut forced: BTreeSet<String> = one.iter().filter(|shot| !made(shot)).cloned().collect();
        let base_fields = doc.inputs_of(i);
        // A seed asked for the whole video is every shot's; asked for one shot, the others keep the films they have.
        let films_seed = explicit_seed.filter(|_| one.is_none());
        let now = video_timeline::shots_now(&timeline, &schedule.order, doc, lock, stand, i, &forced, films_seed);
        now.put_in(&mut timeline);
        // Of one shot: it, and what it can't be made without. Of the video: all it shows.
        let assembly = match &one {
            Some(shot) => timeline.compile_shots(&goes, &now.to_make_one(&timeline, shot)),
            None => timeline.compile_assembly(&goes),
        }
        .map_err(|e| cannot(&name, e.to_string()))?;

        // Ensure all locally required edit sources and audio tracks are present locally.
        let mut local_needed: BTreeSet<String> = BTreeSet::new();
        for es in &assembly.edit_sources {
            local_needed.insert(es.sha256.clone());
        }
        for lane in &assembly.audio_lanes {
            for clip in &lane.clips {
                local_needed.insert(clip.sha256.clone());
            }
        }
        for clip in timeline.audio_tracks.iter().filter(|a| a.feed_to_model) {
            local_needed.insert(clip.sha256.clone());
        }
        for sha256 in &local_needed {
            let Some(file) = lock.files.get(sha256) else { continue };
            match self.reach(file, &target.on).await {
                Reach::Here => {}
                Reach::Fetch | Reach::There(_) => {
                    self.fetching(&key, &name, folder::prefix_of(sha256), sha256, &file.machine, None)
                        .await?;
                }
                Reach::Gone => {
                    return Err(cannot(
                        &name,
                        format!(
                            "{} was only on {}, and Cozy can't get it from there",
                            folder::prefix_of(sha256),
                            file.machine
                        ),
                    ));
                }
            }
        }

        let required_set: BTreeSet<String> = assembly.required_shots.iter().cloned().collect();

        let reads: BTreeSet<String> = required_set.iter().flat_map(|shot| timeline.upstream_edges(shot)).map(|edge| edge.from_shot).chain(required_set.iter().cloned()).collect();
        self.films_here(&key, &name, &timeline, &reads, &target).await?;

        let prepared_assembly = {
            let access = vault::admit_work(&self.project).await?;
            tokio::task::block_in_place(|| {
                let _read = access.here();
                video_timeline::prepare_assembly(self.folder(), &assembly)
            })?
        };

        let priority = next.take.as_ref().map(|t| t.priority()).unwrap_or_default();
        let mut all_warnings: Vec<String> = prepared_assembly.warnings.clone();

        for wave in &schedule.waves {
            if self
                .project
                .walker
                .lock()
                .expect("walker lock")
                .graph
                .job(&key)
                .is_some_and(|job| job.stopped)
            {
                return Err(Error::new(
                    Kind::Validation,
                    CANCELED,
                    "The timeline render was canceled.",
                ));
            }
            let cur_lock = self.folder().lock()?;
            let now = video_timeline::shots_now(&timeline, &schedule.order, doc, &cur_lock, stand, i, &forced, films_seed);
            now.put_in(&mut timeline);
            let stale_in_wave: Vec<String> =
                wave.iter().filter(|id| required_set.contains(*id) && if one.is_some() { forced.contains(*id) || !now.shows.contains_key(*id) } else { !now.plays.contains_key(*id) }).cloned().collect();
            if stale_in_wave.is_empty() {
                continue;
            }

            let mut wave_futs = FuturesUnordered::new();
            for shot_id in stale_in_wave {
                let shot = timeline
                    .shot(&shot_id)
                    .cloned()
                    .ok_or_else(|| cannot(&name, format!("Missing shot `{shot_id}`.")))?;
                let frame_plan = *assembly
                    .shot_plans
                    .get(&shot.id)
                    .ok_or_else(|| cannot(&name, format!("Missing frame plan for `{}`.", shot.id)))?;
                let says = now.says.get(&shot.id).cloned().unwrap_or_default();
                let (last_seq, prior_seed) = {
                    let films = cur_lock.asset(&name).map(|held| held.films_of(&shot.id)).unwrap_or_default();
                    (films.first().and_then(|film| film.of_shot.as_ref()).map_or(0, |of| of.seq), films.first().and_then(|film| film.seed))
                };
                let shot_key = new_key();
                let shot_seed = if let Some(s) = explicit_seed.or(shot.seed).or_else(|| base_fields.get("seed").and_then(Value::as_u64)) {
                    Some(s)
                } else {
                    // Always one that's written down: without it nobody could make the film again.
                    let mut drawn = self.project.take_draft_seed(&format!("{name}:{}", shot.id));
                    if prior_seed == Some(drawn) {
                        drawn = drawn.wrapping_add(1);
                    }
                    Some(drawn)
                };

                let timeline_snap = timeline.clone();
                let lock_snap = cur_lock.clone();
                let target_clone = target.clone();
                let name_clone = name.clone();
                let key_clone = key.clone();
                let base_fields_ref = &base_fields;
                let assembly_ref = &assembly;
                let prepared_ref = &prepared_assembly;
                let ask_id = ask.id.clone();

                wave_futs.push(async move {
                    // Only take the `continue_from` latent fast-path when the upstream take's
                    // latents are local or already held on a target machine (`Reach::Here |
                    // Reach::There(_)`). If its rental terminated (`Reach::Gone`) or lives on a
                    // different rental (`Reach::Fetch`), suppress latents so `resolve_pickup_handoff`
                    // falls back cleanly to local video pickup (`pickup.take.file`).
                    let allow_pickup_latents = match shot
                        .continue_from
                        .as_ref()
                        .and_then(|cf| timeline_snap.shot(&cf.shot_id))
                        .and_then(|up| up.take.as_ref())
                        .and_then(|take| take.latents_sha256.as_deref())
                        .and_then(|sha| lock_snap.files.get(sha))
                    {
                        Some(lat_file) => matches!(
                            self.reach(lat_file, &target_clone.on).await,
                            Reach::Here | Reach::There(_)
                        ),
                        None => false,
                    };

                    let (cutouts, unfound) = self.cut_out(&key_clone, &name_clone, &timeline_snap, &shot, &target_clone, priority).await?;
                    let prep = {
                        let access = vault::admit_work(&self.project).await?;
                        let _row = self.films(&name_clone, &format!("preparing shot {}", shot.id));
                        tokio::task::block_in_place(|| {
                            let _read = access.here();
                            video_timeline::prepare_shot_inputs(
                                self.folder(),
                                &timeline_snap,
                                assembly_ref,
                                prepared_ref,
                                &shot,
                                frame_plan,
                                base_fields_ref,
                                doc,
                                &lock_snap,
                                stand,
                                shot_seed,
                                allow_pickup_latents,
                                &cutouts,
                            )
                        })?
                    };

                    let package = self
                        .again(|| {
                            self.host.package(
                                &target_clone.hub,
                                prep.tool,
                                &self.folder().dir,
                                &target_clone.on,
                                &key_clone,
                                None,
                            )
                        })
                        .await?;
                    let maker = package
                        .maker()?
                        .ok_or_else(|| cannot(&name_clone, "H3 tool has no function to run".into()))?;
                    let callable = package
                        .callable(&maker.function)
                        .ok_or_else(|| cannot(&name_clone, format!("{} has no {}", package.name, maker.function)))?;
                    let reserved = package.reserved();
                    let title = package.title();
                    let gone = BTreeSet::new();
                    let call = binder::Call {
                        name: &name_clone,
                        tool: prep.tool,
                        package: &package.name,
                        title: &title,
                        callable: &callable,
                        fields: &prep.fields,
                        reserved: &reserved,
                        doc,
                        own: Some(i),
                        lock: &lock_snap,
                        stand,
                        gone: &gone,
                        pickup: None,
                        inline: &prep.inline,
                        enhanced: None,
                    };
                    let mut bound = binder::bind(&call).map_err(|mut why| {
                        if why.code == binder::BROKEN {
                            why.message = why.message.replacen(&name_clone, &format!("{name_clone}, {}", shot.called()), 1);
                        }
                        why
                    })?;
                    self.cut(&mut bound, &lock_snap)
                        .await
                        .map_err(|why| cannot(&name_clone, why))?;

                    let mut payload = bound.payload;
                    let mut shot_warnings = prep.warnings;
                    shot_warnings.extend(unfound);
                    shot_warnings.extend(bound.warnings);

                    // Stamp `voice_owner` from `ShotRef::Mention` onto bound audio references.
                    if !prep.mention_voice_owners.is_empty()
                        && let Some(refs) = payload
                            .get_mut("prompt")
                            .and_then(Value::as_object_mut)
                            .and_then(|obj| obj.get_mut("references"))
                            .and_then(Value::as_array_mut)
                    {
                        for entry in refs {
                            if entry.get("type").and_then(Value::as_str) == Some("audio")
                                && let Some(ref_key) = entry.get("key").and_then(Value::as_str)
                                && let Some(owner) = prep.mention_voice_owners.get(&graph::name_key(
                                    graph::mention(ref_key).map_or(ref_key, |m| m.name),
                                ))
                            {
                                entry["voice_owner"] = json!(owner);
                            }
                        }
                    }

                    // Append Reference Tray / sliced audio entries into `prompt.references`.
                    if !prep.extra_prompt_refs.is_empty() {
                        let prompt_val = payload
                            .entry("prompt".to_owned())
                            .or_insert_with(|| json!({ "text": "", "references": [] }));
                        match prompt_val {
                            Value::String(text) => {
                                let t = std::mem::take(text);
                                *prompt_val = json!({ "text": t, "references": prep.extra_prompt_refs });
                            }
                            Value::Object(obj) => {
                                let refs = obj
                                    .entry("references".to_owned())
                                    .or_insert_with(|| json!([]));
                                if let Some(arr) = refs.as_array_mut() {
                                    for more in prep.extra_prompt_refs {
                                        // One the words name is bound already: this says the rest of it.
                                        match arr.iter_mut().find(|held| held["key"] == more["key"]).and_then(Value::as_object_mut) {
                                            Some(held) => held.extend(more.as_object().cloned().unwrap_or_default()),
                                            None => arr.push(more),
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    if let Some(kfs) = prep.keyframes_payload
                        && maker.accepts.contains("keyframes")
                    {
                        payload.insert("keyframes".into(), Value::Array(kfs));
                    }
                    if let Some(ff) = prep.first_frame
                        && maker.accepts.contains("first_frame")
                    {
                        payload.insert("first_frame".into(), json!(ff));
                    }
                    if let Some(lf) = prep.last_frame
                        && maker.accepts.contains("last_frame")
                    {
                        payload.insert("last_frame".into(), json!(lf));
                    }
                    let expected_offset = if let Some(handoff) = prep.pickup_handoff {
                        payload.insert("pickup".into(), handoff.wire_pickup);
                        handoff.expected_content_offset
                    } else {
                        0
                    };
                    let used_seed = payload.get("seed").and_then(Value::as_u64).or(shot_seed);
                    if let Some(seed) = used_seed
                        && maker.accepts.contains("seed")
                    {
                        payload.insert("seed".into(), json!(seed));
                    }
                    let carried_for_latents = payload
                        .get("carried_frames")
                        .and_then(Value::as_u64)
                        .and_then(|v| u32::try_from(v).ok())
                        .unwrap_or(22);

                    let Ready { mut submit, offer } = self
                        .ready(
                            &shot_key,
                            &key_clone,
                            payload,
                            &package,
                            &name_clone,
                            &asset.made,
                            &target_clone,
                            priority,
                            &prep.extra_clips,
                            None,
                        )
                        .await?;
                    submit.prompt = AskedPrompt {
                        rewriter: Some("off".into()),
                        shot: Some(shot.id.clone()),
                        ..Default::default()
                    };

                    // Keep `_on_the_way` held on `shot_key` (distinct from `key`) so `Walk::run`
                    // does not spawn a competing `follow()`, while `walk.pending` still exposes
                    // the active run to `stop_jobs` and status observers.
                    let _on_the_way = OnTheWay::new(&self.on_the_way, &shot_key);
                    let mut shot_fields = doc.authoring_fields(i);
                    shot_fields.insert("video_shot".into(), json!(shot.id));
                    let of_shot = folder::OfShot {
                        shot: shot.id.clone(),
                        made_for: BTreeMap::from([(says.key(), says)]),
                        seq: last_seq + 1,
                        frames: shot.frames,
                        holds: frame_plan.new_model_frames,
                        offset: expected_offset,
                        carry: carried_for_latents,
                        asked: key_clone.clone(),
                    };
                    let pending = Pending {
                        job: key_clone.clone(),
                        kind: asset.kind.clone(),
                        ask: ask_id.clone(),
                        asset: name_clone.clone(),
                        version: Version {
                            id: shot_key.clone(),
                            number: 0,
                            created_at_ms: Some(now_ms()),
                            of_shot: Some(of_shot),
                            seed: used_seed,
                            tool: Some(maker.target()),
                            fields: Some(shot_fields),
                            request: submit.spec.payload.as_ref().and_then(|payload| serde_json::from_str(payload.get()).ok()),
                            ..Default::default()
                        },
                        run: 0,
                        take: None,
                        words: None,
                        target: target_clone.clone(),
                        stopped: false,
                        box_id: asset.id.clone(),
                    };
                    self.folder().note_walk(|walk| {
                        walk.sends_shot(&shot_key, pending);
                    })?;

                    let run = match self.send_run(&shot_key, submit).await {
                        Ok(run) => run,
                        Err(error) => {
                            let _ = self.folder().update_walk(|walk| {
                                walk.over(&shot_key);
                            });
                            return Err(error);
                        }
                    };
                    if let Some(offer) = &offer {
                        self.host.placed(&self.project.id, &run.id, &offer.placed());
                    }
                    let mut canceled_while_sending = false;
                    self.folder().note_walk(|walk| match walk.pending.contains_key(&shot_key) {
                        true => walk.sent_as(&shot_key, run.number),
                        false => canceled_while_sending = true,
                    })?;
                    if canceled_while_sending {
                        let _ = self.host.api().calcifer.cancel(&run.id);
                        return Err(Error::new(
                            Kind::Validation,
                            CANCELED,
                            "The timeline render was canceled.",
                        ));
                    }
                    self.host.api().calcifer.noted();
                    self.sync();
                    crate::events::project_settled(&self.folder().dir);

                    let ended = tokio::select! {
                        waited = self.host.wait(&run.id) => waited?,
                        () = self.canceled(&key_clone) => {
                            let _ = self.host.api().calcifer.cancel(&run.id);
                            let _ = self.folder().update_walk(|walk| {
                                walk.over(&shot_key);
                            });
                            return Err(Error::new(
                                Kind::Validation,
                                CANCELED,
                                "The timeline render was canceled.",
                            ));
                        }
                    };
                    // As every take lands: its film is listed in the write that takes it off the walk.
                    match self.land_owed(&shot_key, &ended).await {
                        Ok(Some(coming)) => self.arrived_owed(&run.id, Some(coming)).await?,
                        Ok(None) if self.folder().reading_lock(|lock| lock.asset(&name_clone).is_none_or(|held| held.films.iter().all(|film| film.id != shot_key)))? => {
                            return Err(Error::new(Kind::Unavailable, UNMADE, "A shot of it wasn't made."));
                        }
                        Ok(None) => {}
                        Err(error) => {
                            self.folder().update_walk(|walk| walk.over(&shot_key))?;
                            return Err(error);
                        }
                    }
                    Ok::<_, Error>((shot.id, shot_warnings))
                });
            }

            let mut wave_error: Option<Error> = None;
            while let Some(res) = wave_futs.next().await {
                match res {
                    Ok((shot_id, warnings)) => {
                        all_warnings.extend(warnings);
                        forced.remove(&shot_id);
                    }
                    // Why one can't be made comes before that another wasn't sent: that would only ask for both again.
                    Err(err) => match &wave_error {
                        Some(first) if first.code != UNMADE => {}
                        _ => wave_error = Some(err),
                    },
                }
            }
            if let Some(err) = wave_error {
                return Err(err);
            }
        }

        // Assemble the final multi-track composite movie on CPU.
        let latest_lock = self.folder().lock()?;
        let now = video_timeline::shots_now(&timeline, &schedule.order, doc, &latest_lock, stand, i, &forced, films_seed);
        now.put_in(&mut timeline);
        let whole = match &one {
            None => Some((assembly, prepared_assembly)),
            // One shot alone: the video is put together again if nothing of it is missing.
            Some(_) => match timeline.compile_assembly(&goes).ok().filter(|whole| whole.required_shots.iter().all(|shot| now.plays.contains_key(shot))) {
                Some(whole) => {
                    self.films_here(&key, &name, &timeline, &whole.required_shots.iter().cloned().collect(), &target).await?;
                    let access = vault::admit_work(&self.project).await?;
                    let prepared = tokio::task::block_in_place(|| {
                        let _read = access.here();
                        video_timeline::prepare_assembly(self.folder(), &whole)
                    })?;
                    Some((whole, prepared))
                }
                None => None,
            },
        };
        let Some((assembly, prepared_assembly)) = whole else {
            self.say(Told::Said { message: format!("{name}: the shot is made. The video is put together once all of its shots are."), name: Some(name.clone()) });
            // Written down before it leaves the walk: whoever follows it finds it in one or the other. So below.
            keep_job(self.folder(), self.project.jobs.ended(Job { id: key.clone(), asset: name.clone(), state: JobState::Done, noun: "shot".into(), why: Some("the shot is made".into()), ..Job::default() }));
            return self.folder().update_lock(|lock| {
                lock.unneeded(&key);
                lock.leaves(&key, Left::Made);
            });
        };
        let mut shot_media = BTreeMap::new();
        for shot_id in &assembly.required_shots {
            let Some(shot) = timeline.shot(shot_id) else {
                continue;
            };
            let Some(take) = &shot.take else {
                return Err(cannot(
                    &name,
                    format!("Shot `{}` has no rendered take for assembly.", shot.id),
                ));
            };
            let path = latest_lock
                .files
                .get(&take.video_sha256)
                .filter(|f| self.folder().file_exists(&f.path))
                .and_then(|f| self.folder().path(&f.path))
                .ok_or_else(|| {
                    cannot(
                        &name,
                        format!("Shot `{}` video is not available locally for assembly.", shot.id),
                    )
                })?;
            shot_media.insert(
                shot.id.clone(),
                strassen_media::timeline::ShotMedia {
                    path,
                    content_offset_frames: take.content_offset_frames,
                },
            );
        }

        let films: Vec<&str> = assembly.required_shots.iter().filter_map(|shot| Some(timeline.shot(shot)?.take.as_ref()?.take_id.as_str())).collect();
        let inputs_key = format::digest(&json!([doc.key_with_enhanced(i, &stand[i].reads, None), asset.video_timeline, films]));
        // The same films in the same order are the video there is.
        if let Some(take) = latest_lock.asset(&name).and_then(folder::Asset::latest_succeeded).filter(|take| take.inputs == inputs_key) {
            self.say(Told::Said { message: format!("{name}: nothing has changed since its last take, so there's nothing to make."), name: Some(name.clone()) });
            self.stands(&key, &name, "take", take.number, "nothing to do".into());
            return self.folder().update_lock(|lock| {
                lock.unneeded(&key);
                lock.leaves(&key, Left::Stands);
            });
        }

        let composite_sha = {
            let access = vault::admit_work(&self.project).await?;
            let _row = self.films(&name, "assembling multi-track video timeline");
            tokio::task::block_in_place(|| {
                let _read = access.here();
                video_timeline::assemble_timeline(self.folder(), &prepared_assembly, &shot_media)
            })?
        };

        all_warnings.dedup();
        for message in &all_warnings {
            self.say(Told::Warning {
                message: message.clone(),
                name: None,
            });
        }

        let mut version_fields = doc.authoring_fields(i);
        if let Some(shot_id) = &target_shot {
            version_fields.insert("video_shot".into(), json!(shot_id));
            version_fields.insert("video_span".into(), json!(shot_id));
        }
        version_fields.insert(format::VIDEO_TIMELINE.into(), json!(asset.video_timeline));
        let mut number = next.take.as_ref().map_or(0, |take| take.number);
        if number == 0 {
            self.folder()
                .update_lock(|lock| number = lock.number(&name, &asset.kind))?;
        }
        let created_at_ms = next
            .take
            .as_ref()
            .and_then(|take| take.created_at_ms)
            .or_else(|| Some(now_ms()));
        let mut version = Version {
            id: key.clone(),
            number,
            created_at_ms,
            inputs: inputs_key,
            warnings: all_warnings,
            text: doc.text(i, false),
            fields: Some(version_fields),
            // What was made for it now: a film from before cost nothing this time.
            execution_ms: latest_lock.asset(&name).into_iter().flat_map(|held| &held.films).filter(|film| film.of_shot.as_ref().is_some_and(|of| of.asked == key)).map(|film| film.execution_ms).sum(),
            ..Default::default()
        };
        version.files.insert("video".to_owned(), composite_sha.clone());

        if self
            .project
            .walker
            .lock()
            .expect("walker lock")
            .graph
            .job(&key)
            .is_some_and(|job| job.stopped)
        {
            return Err(Error::new(
                Kind::Validation,
                CANCELED,
                "The timeline render was canceled during assembly.",
            ));
        }
        let recorded = self.record(
            None,
            &name,
            &asset.kind,
            version,
            "take",
            approve,
            |lock, _, _| lock.leaves(&key, Left::Made),
        )?;
        if let Some(num) = recorded {
            self.select_read(&ask.id, &key, &name, num, &composite_sha)?;
        }
        Ok(())
    }

    /// `payload` to the function `package` names, for box `name` and job `job`, as an ordinary run to be sent under `key` to one of
    /// `target`'s machines: everything it reads is where it can be read from. The asset's `models` and `lora`, `made`, go on top, as
    /// `cozy run --input` takes them. `waited`: someone waits for its words.
    #[allow(clippy::too_many_arguments)]
    async fn ready(&self, key: &str, job: &str, mut payload: Map<String, Value>, package: &Package, name: &str, made: &Map<String, Value>, target: &Target, priority: v1::Priority, extra_clips: &[(String, PathBuf)], member: Option<&host::Member>) -> Result<Ready, Error> {
        let renderer = package.maker()?.ok_or_else(|| cannot(name, "its tool has no function to run".into()))?;
        let (on, hub, name) = (target.on.clone(), target.hub.clone(), name.to_owned());
        let named = |e: Error| {
            let message = format!("{name}: {}", e.message);
            e.with_message(message)
        };
        for field in ["models", "lora"] {
            if let Some(value) = made.get(field) {
                payload.insert(field.into(), value.clone());
            }
        }
        let called = renderer.target();
        let mut choices = Choices::new(&called, &renderer.function, &renderer.slots, renderer.call_slots());
        choices.take(&mut payload).map_err(named)?;
        let mut warnings = match choices.dropped.is_empty() {
            true => vec![],
            false => vec![Warning {
                code: "request_fields_ignored".into(),
                message: format!("{name}: Cozy ignored {}, which this tool doesn't use.", choices.dropped.join(", ")),
            }],
        };
        warnings.extend(choices.replaced.iter().map(|replaced| Warning {
            code: "model_slot_replaced".into(),
            message: format!("{name}: {replaced}"),
        }));
        let models = choices::wire(&choices.into_choices()).map_err(named)?;
        if let Some(callable) = package.callable(&renderer.function) {
            let chosen = choices::only_for(&callable, format::slots_chosen(made, &callable));
            let unused = chosen.iter().filter_map(|choice| choice.unused(&payload));
            warnings.extend(unused.map(|unused| Warning { code: "model_choice_unused".into(), message: format!("{name}: {unused}") }));
        }
        let payload = Value::Object(payload);
        let lock = self.folder().lock()?;
        let (mut inputs, mut staged, mut held, mut holder) = (vec![], vec![], vec![], None);
        let mut clips = self.clips.lock().expect("clips lock").clone();
        // Stage caller-owned ephemeral files (edit plates, audio slices, extracted timeline frames).
        for (digest, path) in extra_clips {
            clips.insert(digest.clone(), path.clone());
        }
        for (field, path, digest) in tools::files_in(&payload, self.folder(), &lock, &clips) {
            // What stays on a machine: read there by its hash, else fetched now that a run needs it.
            let mut on_machine = false;
            let Some(file) = lock.files.get(&digest) else {
                let length = std::fs::metadata(&path).map_err(|e| Error::new(Kind::Unavailable, "project_io", format!("Cozy couldn't read {}: {e}.", path.display())))?.len();
                inputs.push(v1::InputFile { field: field.clone(), digest: digest.clone(), length, media_type: media_type(&path).to_owned(), order: order_of(&field) });
                staged.push(StagedInput { path, digest: digest.parse().map_err(|why: &str| Error::new(Kind::Internal, "digest", why))?, length });
                continue;
            };
            let of = lock.assets.values().find(|asset| asset.versions.iter().any(|version| version.files.values().any(|sha256| *sha256 == digest)));
            let what = of.map_or(field.as_str(), |asset| asset.name.as_str());
            match self.reach(file, holder.as_ref().map_or(on.as_slice(), std::slice::from_ref)).await {
                Reach::Here => {}
                Reach::There(machine) => {
                    self.say(Told::Said { message: format!("{name}: {field} is already on {machine}, so it renders there."), name: Some(name.clone()) });
                    holder = Some(machine);
                    on_machine = true;
                }
                Reach::Fetch => {
                    let began = std::time::Instant::now();
                    let fetched = self.fetching(job, &name, what, &digest, &file.machine, member).await;
                    crate::private_io::diagnose(&self.folder().dir, || format!("{key} waited {} ms for {field} from {}", began.elapsed().as_millis(), file.machine));
                    fetched?;
                }
                Reach::Gone => return Err(cannot(&name, format!("{what} was only on {}, and Cozy can't get it from there", file.machine))),
            }
            let length = match on_machine {
                true => file.length,
                false => {
                    std::fs::metadata(&path)
                        .map_err(|e| Error::new(Kind::Unavailable, "project_io", format!("Cozy couldn't read {}: {e}.", path.display())).next("cozy open"))?
                        .len()
                }
            };
            let (order, media_type) = (order_of(&field), media_type(&path).to_owned());
            inputs.push(v1::InputFile { field, digest: digest.clone(), length, media_type, order });
            let digest: Digest = digest.parse().map_err(|why: &str| Error::new(Kind::Internal, "digest", why))?;
            match on_machine {
                true => held.push(digest),
                false => staged.push(StagedInput { path, digest, length }),
            }
        }
        // Where it finishes soonest, as its machines quoted, which has its weights coming; a machine holding a file it reads, else.
        let (soonest, mut offer) = self.chosen(job, &on, package, &renderer, &name).await.map_err(named)?;
        let placed = match holder {
            Some(holder) if holder != soonest => {
                let placed = self.project.walker.lock().expect("walker lock").placed.get(job).cloned();
                offer = placed.and_then(|placed| placed.offers.into_iter().find(|offer| offer.machine == holder));
                holder
            }
            _ => soonest,
        };
        let source = v1::Source::Release(self.release_source(&hub, &renderer, &mut staged).map_err(named)?);
        let calls = self.host.releases_called(&hub, &renderer, &placed, &mut staged, |callee, staged| self.release_source(&hub, callee, staged)).await.map_err(named)?;
        let mut spec = v1::RunSpec {
            kind: v1::RunKind::Call,
            source: Some(source),
            entrypoint: renderer.function.clone(),
            payload: Some(v1::Json::parse(payload.to_string()).expect("a payload is JSON")),
            inputs,
            models,
            priority,
            downloads: self.may_download(job, false),
            ..Default::default()
        };
        // The request its machine was told it may get, if it was (cl-1123): it names that item, which made it ready.
        spec.predicted = match &placed {
            On::Machine(machine) => self.host.api().machines.lists.predicted(machine, &self.folder().dir.to_string_lossy(), &name, key, &spec),
            _ => None,
        };
        spec.calls = calls;
        let submit = SubmitRun { project: Some(self.project.id.clone()),
            on: placed,
            hub,
            kind: RunKind::Call,
            target: renderer.target(),
            spec,
            inputs: staged,
            held,
            out: Some(landing(&self.project.root)),
            warnings,
            agreed: None,
            stays: package.callable(&renderer.function).map(|callable| api::calcifer::tool::stays(&callable)).unwrap_or_default(),
            placed: target.any,
            prompt: AskedPrompt::default(),
            goes: None,
        };
        Ok(Ready { submit, offer })
    }

    /// Sends `input` to the function `package` names on one of the pending's machines (`ready`), as an ordinary run under `key`, recorded as
    /// pending in the write that takes it off what's asked (`WalkFile::sends`), before it is sent. Its seed goes on top.
    #[allow(clippy::too_many_arguments)]
    async fn submit(&self, key: &str, mut payload: Map<String, Value>, prompt: AskedPrompt, package: &Package, asset: &format::Asset, made: &Map<String, Value>, mut pending: Pending, stands: &impl Fn(&folder::Owed) -> bool, member: host::Member, unused: &[Unused], divide: bool) -> Result<(), Error> {
        let renderer = package.maker()?.ok_or_else(|| cannot(&asset.name, "its tool has no function to run".into()))?;
        let name = asset.name.clone();
        if let Some(seed) = pending.version.seed.filter(|_| renderer.accepts.contains("seed")) {
            payload.insert("seed".into(), json!(seed));
        }
        pending.version.tool = Some(renderer.target());
        let job = pending.job_of(key).to_owned();
        let priority = pending.take.as_ref().map(|take| take.priority()).unwrap_or_default();
        let Ready { mut submit, offer } = self.ready(key, &job, payload, package, &name, made, &pending.target, priority, &[], Some(&member)).await?;
        submit.prompt = prompt;
        let whole = submit.spec.payload.as_ref().and_then(|payload| serde_json::from_str::<Map<String, Value>>(payload.get()).ok());
        let mut called = package.callable(&renderer.function).zip(whole);
        if let Some((callable, whole)) = called.as_mut().filter(|(callable, whole)| crate::runs::goes::picks_up(callable, whole)) {
            crate::runs::goes::heard_on_in(&self.host.api().calcifer, Some(&self.project.id), callable, whole);
            submit.spec.payload = Some(crate::runs::bind::json_object(whole));
        }
        // A chat's request has the whole conversation in it, which its turns hold already.
        pending.version.request = called.as_ref().filter(|_| pending.version.turn.is_none()).map(|(_, whole)| whole.clone());
        if let Some(mut goes) = called.and_then(|(callable, whole)| crate::runs::goes::of(&callable, &whole, &submit.spec.inputs, divide)) {
            if let Some(divided) = divided_already(asset, &goes) { goes.divided(divided); }
            let (payload, files, _) = goes.go(false);
            (submit.spec.payload, submit.spec.inputs) = (Some(crate::runs::bind::json_object(&payload)), files);
            self.say(Told::Said { message: format!("{name}: made in {} segments, one after the other.", goes.count()), name: Some(name.clone()) });
            submit.goes = Some(Box::new(goes));
        }
        submit.warnings.extend(unused.iter().map(|unused| Warning { code: api::calcifer::MENTION_UNUSED.into(), message: unused.line(&name) }));
        // Sent here alone, which asks nothing (cl-1066): said once, as the box's render goes (cl-897).
        if submit.on.is_local() && pending.target.on.len() == 1
            && let Some(line) = fit::told_here(&self.host.api(), &pending.target.hub, package, &renderer.function, made)
        {
            self.say(Told::Said { message: format!("{name}: {line}"), name: Some(name.clone()) });
        }
        // By its job's key too, which a stop looks for.
        let _on_the_way = [key, &job].map(|key| OnTheWay::new(&self.on_the_way, key));
        // Canceled while it was made ready: nothing is sent.
        let mut stopped = false;
        self.folder().note_walk(|walk| match stands(&walk.walk) {
            true => {
                pending.asset = self.called(&job, &name);
                pending.take.iter_mut().for_each(|take| take.asset.clone_from(&pending.asset));
                walk.sends(key, pending.clone());
            }
            false => stopped = true,
        })?;
        if stopped {
            return Ok(());
        }
        // With the others, unless it left them to wait for something of its own.
        let sent = match member.on().as_ref() == Some(&submit.on) {
            true => match member.submit(key, submit.clone()).await {
                // Its batch never reached Calcifer's record, or met a moment's outage: sent alone, under the same key, as often as that takes.
                Err(e) if e.transient() || e.code == host::UNSENT => {
                    crate::private_io::warn_of(&self.folder().dir, &format!("a run is sent alone, as its batch wasn't ({})", e.code), || format!("{name}: {}", e.message));
                    self.send_run(key, submit).await
                }
                sent => sent,
            },
            false => {
                drop(member);
                self.send_run(key, submit).await
            }
        };
        let run = match sent {
            Ok(run) => run,
            Err(error) => {
                // Refused as the project stopped, which is no failure of it: the walk ends here, and the next start owes it (`owe_unsent`).
                if self.project.is_stopped() {
                    return std::future::pending().await;
                }
                // Not sent: owed as it was, until its box says why. What can't be owed again is ended there too.
                self.folder().update_walk(|walk| _ = walk.owe_again(key))?;
                return Err(error);
            }
        };
        crate::private_io::diagnose(&self.folder().dir, || format!("{key} ({name}) sent to {}: run {}", run.machine.as_deref().unwrap_or("-"), run.number));
        #[cfg(test)]
        drop(self.host.api().calcifer.unnoted.lock().await);
        // Kept before it's noted: from then on it can come back, and its box says what became of its machine (`Machines::never_came`).
        if let Some(offer) = &offer {
            self.host.placed(&self.project.id, &run.id, &offer.placed());
        }
        // Lost with this computer's power, it is noted again at the next start (`owe_unsent`).
        self.folder().note_walk(|walk| match walk.pending.contains_key(key) {
            true => walk.sent_as(key, run.number),
            // Canceled while its run was being made (`stop_jobs`): it ends at its machine, and nothing of it lands.
            false => stopped = true,
        })?;
        if stopped {
            self.host.api().calcifer.cancel(&run.id).map_err(|e| Error::new(Kind::Internal, "run_cancel", e.to_string()))?;
            return Ok(());
        }
        if let Some(offer) = offer {
            self.host.quoted(&run.id, offer.quoted());
            self.project.walker.lock().expect("walker lock").sent.insert(job, offer);
        }
        self.host.api().calcifer.noted();
        self.sync();
        crate::events::project_settled(&self.folder().dir);
        Ok(())
    }

    /// Whether `error` is the project refusing a write it may take later: a run is paid for and its bytes are here, so what's landing
    /// stays owed in `.runs/walk.json`, says so, and nothing runs again. A folder that's gone isn't that.
    fn held_up(&self, error: &Error) -> bool {
        if !matches!(error.code.as_str(), "file_held" | "project_io" | folder::DISK_FAILED) || !self.folder().dir.is_dir() {
            return false;
        }
        if self.folder().unsaved().is_none() {
            self.say(Told::Warning { message: not_saved(&error.message), name: None });
            self.folder().set_unsaved(Some(error.message.clone()));
            crate::events::project_settled(&self.folder().dir);
        }
        true
    }

    /// The project took what was held up.
    fn taken(&self) {
        if self.folder().unsaved().is_some() {
            self.folder().set_unsaved(None);
            crate::events::project_settled(&self.folder().dir);
        }
    }

    /// `land`, however long the project takes to take it. Each try waits on the project's turn and SQLite's lock off the async workers,
    /// which answer every read meanwhile (cl-837).
    async fn land_owed(&self, key: &str, run: &Run) -> Result<Option<Coming>, Error> {
        loop {
            match tokio::task::block_in_place(|| self.land(key, run)) {
                Err(error) if self.held_up(&error) => self.until_free().await,
                Err(error) if error.code == RENAMED => {}
                done => {
                    self.taken();
                    return done;
                }
            }
        }
    }

    /// Run `id`'s files, once they're all here, onto its version, however long the project takes to take that.
    async fn arrived_owed(&self, id: &RunId, version: Option<Coming>) -> Result<(), Error> {
        let run = self.host.wait(id).await?;
        loop {
            match tokio::task::block_in_place(|| self.arrived(&run, version.clone())) {
                Err(error) if self.held_up(&error) => self.until_free().await,
                done => {
                    self.taken();
                    return done;
                }
            }
        }
    }

    /// What has arrived already, from the walk's own record each turn (xs-199): a run whose version's files were on their way, once its
    /// record says each landed or failed, arrives now, however the follow-up waiting on it fares. A project that won't take the write now
    /// is asked again next turn.
    fn arrivals(&self, first: &mut Option<Error>) -> Result<(), Error> {
        let walk = self.folder().walk_now()?;
        for (number, coming) in &walk.walk.runs {
            let Some(coming) = coming else { continue };
            if walk.pending.values().any(|pending| pending.run == *number) || self.project.walker.lock().expect("walker lock").arrived.contains(number) {
                continue;
            }
            let Some(run) = self.host.numbered(*number) else { continue };
            if !matches!(run.status, RunStatus::Completed | RunStatus::Failed | RunStatus::Canceled) || run.output.iter().any(|output| output.owed()) {
                continue;
            }
            match tokio::task::block_in_place(|| self.arrived(&run, Some(coming.clone()))) {
                Err(error) if self.held_up(&error) => {}
                Err(error) => {
                    self.taken();
                    self.project.walker.lock().expect("walker lock").moved(&coming.name);
                    self.failed_of(None, &coming.name, "", None, None, error, first);
                }
                Ok(()) => self.taken(),
            }
            chat_work::go_on(&self.host.api(), &self.project);
        }
        Ok(())
    }

    /// Back once project.db takes a write again: asked each `HELD_UP` with no wait on its lock, so no try sits in SQLite's wait
    /// with the project's turn while another program holds it, and a write of anyone's goes first.
    async fn until_free(&self) {
        loop {
            tokio::time::sleep(HELD_UP).await;
            if self.folder().held_elsewhere() == Some(false) {
                return;
            }
        }
    }

    /// Follows the run sent under `key` to its end and lands it, its pending entry gone however it ends, and kept while the project
    /// won't take it (`owed`).
    async fn follow(&self, key: String) -> Followed {
        let owed = self.folder().walk_now().ok().and_then(|walk| walk.pending.get(&key).map(|pending| (pending.asset.clone(), pending.version.inputs.clone(), pending.run)));
        let (mut name, mut inputs, mut run_number) = match owed {
            Some((name, inputs, run)) => (Some(name), Some(inputs), Some(run)),
            None => (None, None, None),
        };
        let (mut short, mut unsent) = (None, false);
        let landed = async {
            // Noted as sent, and no run of it was recorded: it never was.
            let Some(run) = self.host.sent(&key)? else { return { unsent = true; Ok(None) } };
            let walk = self.folder().walk_now()?;
            let pending = walk.pending.get(&key);
            let interval = pending.is_some_and(|pending| pending.interval().is_some());
            // It may call functions, and be asked on with what they said.
            let chat = pending.filter(|pending| pending.version.turn.as_ref().is_some_and(|turn| !turn.functions.is_empty())).map(|pending| name_key(&pending.asset));
            // A generated interval is intermediate footage. Only the locally assembled
            // movie may become a take or be used by a downstream request.
            let ended = match chat {
                _ if interval => self.host.wait(&run.id).await?,
                Some(chat) => chat_hold::ended(&self.host, &self.project, &chat, &run.id).await?,
                None => self.host.ended(&run.id).await?,
            };
            // Stopped by a person, it's as long as they wanted.
            if let Some(why) = ended.warnings.iter().find(|warning| warning.code == api::calcifer::goes::SHORT).filter(|_| !ended.cancel_requested) {
                short = Some((why.message.clone(), ended.name.clone()));
            }
            // Listed now, on any machine: until its bytes are here (`arrived_owed`) its take is pending, its file absent and unsized, never
            // done (Paul, 11-12). What reads it goes now, on its machine, and the walk isn't over until the bytes are here.
            Ok(Some((run.id, self.land_owed(&key, &ended).await?)))
        }
        .await;
        // Refresh after awaiting: a rename during execution updates `walk.pending`,
        // while a new box claiming the old name drops `lock.walk.renames`.
        if let Some(pending) = self.folder().walk_now().ok().and_then(|walk| walk.pending.get(&key).cloned()) {
            (name, inputs, run_number) = (Some(pending.asset), Some(pending.version.inputs), Some(pending.run));
        }
        let landed = match landed {
            // Its version is listed, so it was made, or that says why it wasn't.
            Ok(_) if unsent && self.folder().lock().is_ok_and(|lock| lock.lists(&key)) => self.folder().update_walk(|walk| walk.over(&key)).map(|()| Ok(None)),
            Ok(_) if unsent => {
                let mut again = false;
                self.folder().update_walk(|walk| again = walk.owe_again(&key)).map(|()| if again { Ok(None) } else { Err(lost_sight()) })
            }
            // Its version is listed, it's owed again, or its box is gone.
            Ok(landed) => self.folder().update_walk(|walk| walk.over(&key)).map(|()| Ok(landed)),
            // It stays until its box says why (`landed`).
            Err(error) => Ok(Err(error)),
        };
        crate::events::project_settled(&self.folder().dir);
        chat_line::go_on(&self.host.api(), &self.project);
        let short = short.map(|(why, run)| Error::new(Kind::Unavailable, api::calcifer::goes::SHORT, format!("{}: {why} Retry makes the whole shot again.", name.as_deref().unwrap_or_default())).next(format!("cozy run retry {run}")));
        Followed { key, name, inputs, run: run_number.filter(|run| *run > 0), landed, short }
    }

    /// Run `run` has nothing more on its way here. What landed after its version was listed is that version's, no loose file of the
    /// project's. One of its files that never came means no version: there's nothing of it to see, and a render makes it again.
    fn arrived(&self, run: &Run, version: Option<Coming>) -> Result<(), Error> {
        // Its row says its box's name now, if a rename came meanwhile.
        let mut walk = self.folder().walk_now()?;
        let version = walk.walk.runs.remove(&run.number).flatten().or(version);
        // Once: the walk's own look (`arrivals`) and the follow-up that waited for it both get here.
        if version.is_some() && self.project.walker.lock().expect("walker lock").arrived.contains(&run.number) {
            return Ok(());
        }
        let folder = self.folder();
        if run.result.as_ref().and_then(api::calcifer::goes::Shot::of).is_some() {
            let film = run.output.iter().find(|output| output.name == "video").and_then(|output| output.sha256.as_ref()).map(ToString::to_string);
            folder.only_film(&run.id, film.as_deref(), vec![])?;
        }
        let lost = run.output.iter().find(|output| !output.stays && output.export_error.is_some());
        let lost_err = version.as_ref().zip(lost).map(|(coming, output)| {
            let said = format!("{}: run {} made its file, but Cozy couldn't download it: {}.", coming.name, run.number, inner(&output.export_error.clone().unwrap_or_default()));
            Error::new(Kind::Unavailable, "version_unsaved", said).next(format!("cozy run watch {}", run.number))
        });
        // Of a version that may be in what's unread of the walk: its files stay listed as the run's.
        let unread = version.is_none() && !walk.unread.is_empty();
        // One write, the project first: killed between, what never came is gone and a restart hears of this run again, which changes nothing.
        // So it waits for no disk.
        folder.soon(|| folder.update_lock(|lock| {
            lock.runs.retain(|row| unread || row.run != run.number);
            lock.walk.runs.remove(&run.number);
            lock.walk.landing.retain(|row| row.run != run.number);
            if let (Some(coming), Some(err)) = (&version, &lost_err)
                && lock.asset(&coming.name).is_some()
            {
                let held = lock.asset_mut(&coming.name, "");
                if let Some(existing) = held.versions.iter_mut().find(|version| version.id == coming.id) {
                    existing.files.clear();
                    existing.metadata.clear();
                    existing.failure = Some(err.clone());
                } else {
                    held.discarded.retain(|version| version.id != coming.id);
                    held.films.retain(|film| film.id != coming.id);
                }
            }
        }))?;
        let Some(Coming { name, number, take, .. }) = version else { return Ok(()) };
        self.project.walker.lock().expect("walker lock").arrived.insert(run.number);
        let jobs = self.project.jobs.arrived(&name, number, lost.is_none());
        let Some(err) = lost_err else {
            for job in jobs {
                keep_job(self.folder(), Some(job));
            }
            return Ok(());
        };
        // A shot's film was never counted as a take.
        if number > folder::FILMS { return Err(err) }
        let mut tally = self.tally.lock().expect("tally lock");
        match take {
            true => tally.takes = tally.takes.saturating_sub(1),
            false => tally.versions = tally.versions.saturating_sub(1),
        }
        for job in jobs {
            keep_job(
                self.folder(),
                Some(Job {
                    state: JobState::Failed,
                    number: Some(number),
                    path: None,
                    why: None,
                    error: Some(err.clone()),
                    ..job
                }),
            );
        }
        Err(err)
    }

    /// Whether chat question `key`, whose `run` its model refused as longer than it can hold, is owed again, once: its next turn sums up the
    /// older messages (`chat_fit`).
    fn refused(&self, key: &str, run: &Run) -> Result<bool, Error> {
        let Some(room) = run.reason.as_ref().and_then(|reason| Room::refused(&reason.code, &reason.message)) else { return Ok(false) };
        let mut again = false;
        self.folder().update_walk(|walk| {
            let owed: BTreeSet<&String> = walk.walk.asks.iter().map(|ask| &ask.id).collect();
            let Some(pending) = walk.pending.get_mut(key).filter(|pending| !pending.stopped && pending.version.goes_on() && owed.contains(&pending.ask)) else { return };
            let Some(next) = pending.take.as_mut().and_then(|take| take.chat.as_mut()).filter(|next| next.refused.is_none()) else { return };
            next.refused = Some((room, pending.version.turn.as_ref().and_then(|turn| turn.summed.clone())));
            again = walk.owe_again(key);
        })?;
        Ok(again)
    }

    /// Whether take `key`, whose `run` its machine refused as its disk has no room for the models, is owed again (cl-1762): its quote had
    /// counted less than the machine says now, so it waits for that much room as any other take without room does. So is one that no machine
    /// took (`taken_back`): its box says what became of the rental it was to go to.
    fn roomless(&self, key: &str, run: &Run) -> Result<bool, Error> {
        let Some(reason) = run.reason.as_ref().filter(|reason| run.started_at_ms.is_none() || reason.code == crate::vlm::UNAGREED) else { return Ok(false) };
        let Some(job) = self.folder().walk_now()?.pending.get(key).map(|pending| pending.job_of(key).to_owned()) else { return Ok(false) };
        if reason.code == UNSENT {
            let missed = self.host.api().machines.never_came(run);
            let mut walker = self.project.walker.lock().expect("walker lock");
            match missed { Some(missed) => walker.missed.insert(job, missed), None => walker.missed.remove(&job) };
        } else if reason.code == crate::vlm::UNAGREED {
            // Another person's computer, or another of theirs, is agreed to there: its run says how.
            if run.machine.as_deref().is_some_and(|machine| machine != "local") {
                return Ok(false);
            }
            if self.asks_nobody(&job) {
                return Ok(false);
            }
            let name = self.folder().walk_now()?.pending.get(key).map(|pending| pending.asset.clone()).unwrap_or_default();
            let api = self.host.api();
            let frame = api.machines.frame("local");
            let mut foreseen = {
                let walker = self.project.walker.lock().expect("walker lock");
                walker.quotables.get(&job).zip(frame).map(|(quoted, frame)| placement::brings(quoted, &frame)).unwrap_or_default()
            };
            // More than that comes: what its run takes from elsewhere, whose size no plan knows.
            if foreseen.iter().map(|(_, bytes)| bytes).sum::<u64>() / 100 * 101 < reason.needs_bytes {
                let sent = api.calcifer.with_run_store(run.id.as_str(), |store| store.run(run.id.as_str())).ok().flatten();
                let models = sent.map(|sent| sent.spec.models).unwrap_or_default();
                let sources = models.into_iter().flat_map(|choice| std::iter::once(choice.source).chain(choice.adapters.into_iter().map(|adapter| adapter.source)));
                foreseen.splice(0..0, sources.filter(|source| !source.is_empty()).map(|source| (source, 0)));
            }
            let models: Vec<String> = foreseen.iter().map(|(model, _)| match model.starts_with("civitai://") {
                true => "a model from Civitai".to_owned(),
                false => crate::display_label::human_model_label("", model, None),
            }).collect();
            self.waits_for_word(&job, &name, reason.needs_bytes, &models, false)?;
        } else {
            let needs = reason.needs_bytes;
            let Some(frame) = run.machine.as_deref().filter(|_| needs > 0).and_then(|machine| self.host.api().machines.frame(machine)) else { return Ok(false) };
            match self.project.walker.lock().expect("walker lock").quotables.get_mut(&job) {
                Some(quoted) => quoted.disk = Some(v1::DiskNeeds { worker_id: frame.node.worker_id, models_bytes: frame.node.models_bytes, bytes: needs }),
                // Without its quote it would only be sent there again.
                None => return Ok(false),
            }
        }
        let mut again = false;
        self.folder().update_walk(|walk| {
            let owed: BTreeSet<&String> = walk.walk.asks.iter().map(|ask| &ask.id).collect();
            let Some(pending) = walk.pending.get_mut(key).filter(|pending| !pending.stopped && owed.contains(&pending.ask)) else { return };
            let take = match pending.version.of_shot {
                Some(_) => walk.walk.asks.iter_mut().flat_map(|ask| &mut ask.takes).find(|take| take.key == pending.job),
                None => pending.take.as_deref_mut(),
            };
            let Some(take) = take else { return };
            take.roomless += 1;
            again = walk.owe_again(key);
        })?;
        Ok(again)
    }

    /// The run sent under `key`, once it ended on its machine, into the project: its outputs listed as its asset's newest version in
    /// the lock, kept as files once they land, and read on its machine by their hashes until then. A run that did not complete is
    /// no version, with its reason, and is never run again this walk. What it listed, if its files are on their way.
    fn land(&self, key: &str, run: &Run) -> Result<Option<Coming>, Error> {
        let folder = self.folder();
        let Some(mut pending) = folder.walk_now()?.pending.get(key).cloned() else { return Ok(None) };
        let name = pending.asset.clone();
        // Nothing lands under a name that's gone: a later asset of that name would inherit it. What it made is kept with the deleted box.
        let gone = self.gone_since(key, &name)?;
        if gone && (run.status != RunStatus::Completed || pending.interval().is_some()) {
            self.deleted(pending.job_of(key), &name);
            return Ok(None);
        }
        // As its run names it: a built-in in the version its machine ran (cl-1615).
        pending.version.tool.iter_mut().for_each(|tool| tool.clone_from(&run.target));
        // A chat's answer that ends partway stays as far as it got, so the chat can go on from it: stopped, or failed with its reason beside it.
        let partway = pending.version.turn.as_ref().and(pending.words.as_deref()).zip(run.result.as_ref()).and_then(|(field, result)| api::calcifer::tool::text_in(result, field));
        let stopped = run.status == RunStatus::Canceled && partway.is_some();
        if run.status != RunStatus::Completed && !stopped {
            // Canceled because its machine stopped: not sent, as far as anyone paid for it.
            if run.status == RunStatus::Canceled && run.started_at_ms.is_none() && run.machine.as_deref().is_some_and(|machine| self.stopped.lock().expect("stopped lock").contains_key(machine)) {
                // A shot leaves alone: its video is still asked for, and its other shots may be running.
                match pending.version.of_shot {
                    Some(_) => folder.update_walk(|walk| walk.over(key))?,
                    None => self.not_sent(&pending.ask, pending.job_of(key), &name),
                }
                return Ok(None);
            }
            if self.refused(key, run)? || self.roomless(key, run)? {
                return Ok(None);
            }
            self.missed.lock().expect("missed lock").names.insert(name.clone());
            // Its machine shut down under it (cl-1085): said as that, which Retry renders again elsewhere. Not the machine's fault.
            let lost = run.status == RunStatus::Failed && run.reason.as_ref().is_some_and(|reason| reason.code == api::calcifer::MACHINE_LOST);
            let err = failed_run_error(&name, run, lost, pending.version.of_shot.is_some());
            // Made again with what it asked, its seed too; and its number stays taken, so the next try is the next.
            let tried = pending.version.seed.filter(|_| pending.version.upscale_of.is_none()).map(|seed| Tried { inputs: pending.version.inputs.clone(), seed });
            let words = partway.map(|words| folder.keep_words(&words)).transpose()?;
            let failed_version = (run.status == RunStatus::Failed && pending.version.number > 0).then(|| {
                let mut version = pending.version.clone();
                version.files = words.clone().map(|sha256| (format::TEXT.to_owned(), sha256)).into_iter().collect();
                version.metadata.clear();
                version.run = Some(run.number);
                version.run_id = Some(run.id.clone());
                version.execution_ms += run.execution_ms.unwrap_or(0);
                version.failure = Some(err.clone());
                version
            });
            let remains = folder.act(|| {
                // A delete can stage its cancellation while its commit waits on SQLite.
                // Readers still see the old name then. Recheck under the same project
                // transaction as the mutation, so a late canceled result cannot create an
                // empty live row that hides the deleted asset's retained versions from undo.
                if self.gone_since(key, &name)? {
                    return Ok(false);
                }
                folder.update_lock(|lock| {
                    let number = failed_version.as_ref().map_or(pending.version.number, |version| lock.number_for(&name, &pending.kind, version));
                    let held = lock.asset_mut(&name, &pending.kind);
                    held.numbered = held.numbered.max(number);
                    if tried.is_some() {
                        held.tried.clone_from(&tried);
                    }
                    if let Some(version) = failed_version.clone() {
                        held.list(Version { number, ..version });
                    }
                    if let (RunStatus::Canceled, true, Some(answer)) = (run.status, run.cancel_requested, pending.version.turn.as_ref().and_then(|turn| turn.after.as_ref())) {
                        chat_work::stopped_after(lock, &name, answer);
                    }
                })?;
                Ok(true)
            })?;
            if !remains {
                self.deleted(pending.job_of(key), &name);
                return Ok(None);
            }
            if let (Some(machine), Some(reason), RunStatus::Failed, false) = (&run.machine, &run.reason, run.status, lost) {
                self.fault(machine, &reason.code, &reason.message)?;
            }
            return Err(err);
        }
        let mut version = pending.version.clone();
        version.run = Some(run.number);
        version.run_id = Some(run.id.clone());
        version.turn.iter_mut().for_each(|turn| turn.answered(run));
        let calls = version.turn.as_ref().is_some_and(|turn| !turn.calls.is_empty());
        version.seams = run.result.as_ref().and_then(|result| result.get("seams")?.as_array())
            .filter(|rows| !rows.is_empty())
            .and_then(|rows| rows.iter().map(|row| u32::try_from(row.as_u64()?).ok()).collect());
        version.shot = run.result.as_ref().and_then(api::calcifer::goes::Shot::of);
        version.execution_ms += run.execution_ms.unwrap_or(0);
        for said in said_by(run) {
            let message = format!("{name}: {said}");
            if !self.project.jobs.warned(&name, &said) {
                self.say(Told::Warning { message: said, name: Some(name.clone()) });
            }
            if !version.warnings.contains(&message) {
                version.warnings.push(message);
            }
        }
        // Every file the run saved, by its output's name (a list's items as `<name>-<n>`).
        let (mut saved, mut stayed, mut coming, mut away) = (Files::new(), Files::new(), false, vec![]);
        let mut metadata = folder::Metadata::new();
        let interval = pending.interval();
        if let Some(span) = interval {
            if pending.stopped || run.cancel_requested {
                return Err(Error::new(Kind::Validation, CANCELED, "The interval render was canceled before assembly."));
            }
            let draft = version.fields.as_ref().and_then(|fields| fields.get(format::VIDEO_TIMELINE))
                .ok_or_else(|| Error::new(Kind::Validation, "video_span", "Missing frozen source timeline."))?;
            let _access = vault::admit_work_blocking(&self.project)?.here();
            let video = run.output.iter().find(|file| file.name == "video" && file.index <= 1).and_then(|file| file.path.as_ref());
            let video = video.map(|path| vault::resolve_path(path)).transpose()?.filter(|file| file.is_file())
                .ok_or_else(|| Error::new(Kind::Unavailable, "video_span", "The generated interval was not delivered locally."))?;
            let row = self.films(&name, "putting the new part into the film");
            let digest = video_timeline::finish_interval(folder, draft, span, video)?;
            drop(row);
            (version.seams, version.shot) = (None, None);
            saved.insert("video".to_owned(), digest);
        }
        for output in run.output.iter().filter(|_| interval.is_none()) {
            // The first of a list goes by its name, so a reader that takes one takes it.
            let file = match output.index {
                0 | 1 => output.name.clone(),
                n => format!("{}-{n}", output.name),
            };
            match declared(run.result.as_ref(), &output.name, output.index) {
                Ok(said) if said.is_empty() => {}
                Ok(said) => {
                    metadata.insert(file.clone(), said);
                }
                Err(why) => version.warnings.push(format!("{name}: Cozy left off {file}'s metadata because it {why}.")),
            }
            // What stays on its machine is listed with who holds it, and no file.
            if output.stays && output.path.as_ref().is_none_or(|path| !path.is_file()) {
                if let (Some(sha256), Some(machine)) = (&output.sha256, &run.machine) {
                    away.push((sha256.to_string(), machine.clone(), output.length, crate::outputs::file_name(run.number, &output.name, output.index, &output.media_type), false));
                    stayed.insert(file, sha256.to_string());
                }
                continue;
            }
            let sha256 = match output.path.as_ref().filter(|path| path.is_file()) {
                Some(path) => folder.keep(path)?,
                // No file at its path: on its way here, or landed already where its path only names it (an encrypted project's storage). Listed
                // by its hash either way, as its machine holds it, and `arrived_owed` takes it from there: whatever reads it needn't wait.
                None if !output.is_checkpoint() && !output.stays && output.export_error.is_none() && output.media_type != api::tree::MEDIA => {
                    let (Some(sha256), Some(machine)) = (&output.sha256, &run.machine) else { continue };
                    let name = crate::outputs::file_name(run.number, &output.name, output.index, &output.media_type);
                    away.push((sha256.to_string(), machine.clone(), output.length, name, true));
                    coming = true;
                    sha256.to_string()
                }
                None => continue,
            };
            saved.insert(file, sha256);
        }
        // A box of words keeps what its tool answered as its version's file, as a picture is kept (xs-204).
        let words = pending.words.as_deref().zip(run.result.as_ref()).and_then(|(field, result)| api::calcifer::tool::text_in(result, field));
        // An answer that only calls functions says nothing, and is one all the same.
        if let Some(words) = words.or_else(|| calls.then(String::new)) {
            saved.insert(format::TEXT.to_owned(), folder.keep_words(&words)?);
            if let Some(why) = pending.version.turn.as_ref().and_then(|_| chat::cut_short(run)) {
                metadata.insert(format::TEXT.to_owned(), Map::from_iter([(chat::CUT_SHORT.to_owned(), why.into())]));
            }
        }
        if saved.is_empty() && version.files.is_empty() {
            if gone {
                self.deleted(pending.job_of(key), &name);
                return Ok(None);
            }
            let said = format!("{name}: run {} finished without saving a file.", run.number);
            let err = Error::new(Kind::Unavailable, "version_unsaved", said).next(format!("cozy run watch {}", run.number));
            if version.number > 0 {
                let mut failed_version = version.clone();
                failed_version.files.clear();
                failed_version.metadata.clear();
                failed_version.failure = Some(err.clone());
                let listed = folder.act(|| {
                    if self.gone_since(key, &name)? {
                        return Ok(());
                    }
                    folder.update_lock(|lock| {
                        let number = lock.number_for(&name, &pending.kind, &failed_version);
                        let held = lock.asset_mut(&name, &pending.kind);
                        held.numbered = held.numbered.max(number);
                        held.list(Version { number, ..failed_version.clone() });
                    })
                });
                if let Err(error) = listed && error.code == RENAMED {
                    return Err(error);
                }
            }
            return Err(err);
        }
        saved.append(&mut stayed);
        version.files.extend(saved.clone());
        metadata.retain(|file, _| saved.contains_key(file));
        version.metadata.extend(metadata);
        if pending.take.as_ref().and_then(|take| take.character_look.as_deref()) == Some("default")
            && let Some(description) = run.result.as_ref().and_then(|v| v.get("description")?.as_str())
        {
            version.metadata.entry("body".into()).or_default().insert("description".into(), json!(description));
        }
        // On its way, its version is listed: a restart follows it from here.
        let (id, take) = (version.id.clone(), version.files.contains_key("video"));
        let on_its_way = |number| coming.then(|| Coming { name: name.clone(), id: id.clone(), number, take });
        // What its answer calls of Cozy's own is done from here, unless someone stopped it, by the time it's listed.
        let calls = version.turn.as_ref().is_some_and(|turn| turn.undone().is_some());
        let list_away = |lock: &mut Lock, listed: &mut Version, sent: Option<&Pending>| {
            let number = listed.number;
            match &mut listed.turn {
                Some(turn) if calls && (stopped || run.cancel_requested || sent.is_some_and(|sent| sent.stopped)) => turn.halted(chat_work::STOPPED.0, chat_work::STOPPED.1),
                Some(_) if calls => drop(lock.walk.works.insert(id.clone(), chat_work::Work::of(&pending, run))),
                _ => {}
            }
            if !calls && !stopped && !run.cancel_requested && chat_work::rests(lock, &name, listed) {
                lock.walk.works.insert(id.clone(), chat_work::Work::resting(&pending, run));
            }
            if let Some(sum) = chat_fit::Sum::due(lock, &pending, listed, run) {
                lock.walk.sums.insert(id.clone(), sum);
            }
            away.iter().for_each(|(sha256, machine, length, name, coming)| lock.away(sha256, machine, *length, name, *coming));
            if let (Some(row), Some(coming)) = (lock.walk.runs.get_mut(&run.number), on_its_way(number)) {
                *row = Some(coming);
            }
        };
        let kind = pending.kind.clone();
        let noun = if take { "take" } else { "version" };
        let mut late = version.clone();
        if let Some(turn) = late.turn.as_mut().filter(|_| calls) {
            turn.halted(chat_work::STOPPED.0, chat_work::STOPPED.1);
        }
        // An answer stopped partway is no one's choice: it's neither approved nor what the rest of its render reads. Nor is a shot that
        // ended before all of it was made.
        let stopped = stopped || version.stopped();
        let film = version.is_beside();
        let selected = (!stopped && !film && format::KINDS.contains(&kind.as_str())).then(|| version.main().cloned()).flatten();
        let recorded = match film {
            true => self.keep_film(key, &name, &kind, version, list_away)?,
            false => self.record(Some(key), &name, &kind, version, noun, pending.approve() && !stopped && !run.cancel_requested, list_away)?,
        };
        let Some(number) = recorded else {
            let kept = self.keep_deleted(key, &name, &pending.kind, &late, |lock| away.iter().for_each(|(sha256, machine, length, name, coming)| lock.away(sha256, machine, *length, name, *coming)))?;
            let why = if kept { format!("{name} was deleted. What was finished by then comes back with it if you undo that") } else { deleted_why(&name) };
            self.deleted_as(pending.job_of(key), &name, why);
            return Ok(None);
        };
        // Its take can have been deleted for good meanwhile: then it's on its way out with its file (`Lock::settle_upscales`).
        if film && self.folder().reading_lock(|lock| lock.asset(&name).is_none_or(|held| held.on_record().all(|version| version.id != id)))? {
            purge::due(&self.project.id, now_ms());
        }
        if coming && !film {
            keep_job(self.folder(), self.project.jobs.why(&name, number, "its file is on its way here".into()));
        }
        if let Some(sha256) = selected {
            self.select_read(&pending.ask, pending.job_of(key), &name, number, &sha256)?;
        }
        if let Some(turn) = &pending.version.turn {
            turn.landed.iter().try_for_each(|take| self.folder().untrack_job(take))?;
            chat_work::go_on(&self.host.api(), &self.project);
        }
        chat_fit::go_on(&self.host.api(), &self.project);
        Ok(on_its_way(number))
    }

    /// `select_asked` for render `ask`, whose take `job` this is, and for each that joined it to read it.
    fn select_read(&self, ask: &str, job: &str, name: &str, number: u32, sha256: &str) -> Result<(), Error> {
        for mine in self.folder().walk_now()?.walk.asks {
            if mine.id == ask || mine.takes.iter().any(|take| take.reads.contains(job)) {
                self.select_asked(&mine.id, name, number, sha256)?;
            }
        }
        Ok(())
    }

    /// An initially empty source gains the media this render made. A completed
    /// selected source stays the ask's input snapshot.
    fn select_asked(&self, ask: &str, name: &str, number: u32, sha256: &str) -> Result<(), Error> {
        let walk = self.folder().walk_now()?;
        let Some(mine) = walk.walk.asks.iter().find(|mine| mine.id == ask) else { return Ok(()) };
        let mut written = self.folder().asked(mine)?;
        let doc = Doc::asked(self.folder(), &written)?;
        if doc.find(name).is_some_and(|i| doc.assets[i].pin.is_some()) {
            return Ok(());
        }
        written.selected(name, number, sha256)?;
        let (digest, snapshot) = written.snapshot();
        self.folder().keep_snapshot(&digest, &snapshot)?;
        let doc = Doc::asked(self.folder(), &written)?;
        self.project.walker.lock().expect("walker lock").readings.entry(digest.clone()).or_insert_with(|| AskedText::new(doc));
        self.folder().update_walk(|walk| {
            for mine in walk.walk.asks.iter_mut().filter(|mine| mine.id == ask) {
                mine.digest.clone_from(&digest);
            }
        })
    }

    /// The frame of `video` at `at` seconds, half a frame early so one at its end is its last frame, kept as a file of the
    /// project. One past its end is its last, which is said.
    async fn frame(&self, name: &str, video: &FsPath, at: Option<f64>) -> Result<String, Error> {
        let (ffmpeg, _) = self.host.ffmpeg().await?;
        let (dir, path) = (self.folder().dir.clone(), video.to_owned());
        let early = at.map(|at| (at - 1.0 / 48.0).max(0.0));
        let access = vault::admit_work(&self.project).await?;
        // The abandoned result must drop its temporary frame before releasing the view.
        let (grabbed, access) = tokio::task::spawn_blocking(move || {
            // Held by this blocking task now: its own reads of the project (a tool it starts) are granted beside it.
            let access = access.here();
            (tools::frame(&ffmpeg, &path, early, None, (&dir, ".tmp")), access)
        }).await.map_err(|e| unfinished(&e, "frame"))?;
        // This task's from here on: what it asks of the project is granted beside it.
        let _access = access.here();
        let (frame, past) = grabbed?;
        if let (true, Some(at)) = (past, at) {
            self.say(Told::Warning { message: format!("{name}: the video ends before {at:.2}s, so Cozy used its last frame instead."), name: None });
        }
        self.folder().keep(frame.path())
    }

    /// Makes tool `i` here, from what it reads now, and lists what it made. A frame keeps one version, free to make again, and its pinned one. A cut keeps
    /// every one with new bytes, as anything else does: the same pieces coming out the same make none.
    async fn tool(&self, ask: &Ask, doc: &Doc, stand: &[Standing], lock: &Lock, i: usize) -> Result<(), Error> {
        let asset = &doc.assets[i];
        let name = asset.name.clone();
        let standing = &stand[i];
        let Some(inputs) = standing.inputs.clone() else { return Ok(()) };
        let take = ask.takes.iter().find(|take| name_key(&take.asset) == name_key(&doc.assets[i].name));
        let id = take.map(|take| take.key.clone()).unwrap_or_default();
        let created_at_ms = take.and_then(|take| take.created_at_ms).or_else(|| Some(now_ms()));
        let mut version = Version { id, created_at_ms, inputs, fields: Some(doc.authoring_fields(i)), ..Default::default() };
        match doc.tool(i).expect("a tool") {
            Tool::Cut => {
                // Once a walk: what it cuts stands, or says why not.
                self.tried(&ask.id, &name)?;
                let cut = match self.cut_tool(&version.id, doc, asset, standing, &ask.target, &version.inputs).await {
                    Err(error) if error.code == CANCELED => return Ok(()),
                    cut => cut?,
                };
                let Some((files, without)) = cut else {
                    self.say_cut(doc, stand, &self.folder().lock()?, i).await;
                    return Ok(());
                };
                version.without = without;
                version.clips = tools::clips(&asset.inputs, &standing.reads);
                for clip in &mut version.clips {
                    let name = graph::mentions(&clip.clip).first().map(|name| name_key(name));
                    let read = standing.reads.iter().find(|read| Some(name_key(&read.name)) == name);
                    clip.sha256 = read.and_then(|read| folder::main_of(&read.files).cloned());
                }
                version.fps = Canvas::of(&asset.inputs, &mut vec![]).fps;
                // Only the version it shows, cut again the same, makes none; the same as an older one lands as its newest (cl-1310).
                let now = self.folder().lock()?;
                let shown = standing.version().and_then(|number| now.asset(&name)?.version(number));
                let again = shown.is_some_and(|old| old.inputs == version.inputs && old.main() == folder::main_of(&files));
                if again {
                    return Ok(());
                }
                version.files = files;
            }
            Tool::Frame => {
                let Some(read) = standing.reads.first() else { return Ok(()) };
                let file = folder::main_of(&read.files).and_then(|sha256| lock.files.get(sha256));
                let Some(file) = file else { return Err(cannot(&name, format!("{} has no file", read.name))) };
                if file.stays() && !self.folder().file_exists(&file.path) {
                    tokio::select! {
                        fetched = self.fetching(&version.id, &name, &doc.assets[read.asset].name, &file.sha256, &file.machine, None) => fetched?,
                        () = self.canceled(&version.id) => return Ok(()),
                    }
                }
                let at = asset.inputs.get("at").and_then(Value::as_f64);
                let Some(path) = self.folder().path(&file.path) else {
                    return Err(cannot(&name, format!("{} has an invalid file path", read.name)));
                };
                let frame = self.frame(&name, &path, at).await?;
                version.files = Files::from([("image".to_owned(), frame)]);
            }
        }
        let selected = version.main().cloned();
        let approve = ask.takes.iter().any(|take| name_key(&take.asset) == name_key(&name) && take.approve);
        let job = version.id.clone();
        let (name, number) = self.record_free(&name, &asset.kind, version, noun(doc, lock, i), approve)?;
        if let Some(sha256) = selected {
            self.select_read(&ask.id, &job, &name, number, &sha256)?;
        }
        Ok(())
    }

    /// `name` is tried this walk: it is not tried again until the next.
    fn tried(&self, ask: &str, name: &str) -> Result<(), Error> {
        let key = name_key(name);
        self.folder().update_walk(|walk| {
            for mine in walk.walk.asks.iter_mut().filter(|mine| mine.id == ask) {
                mine.sent.insert(key.clone());
            }
        })
    }

    /// Cuts `asset`'s pieces, its film and timeline at the root, and what it went without. A piece not here is fetched from the machine
    /// that keeps it, or the Hub. One that can't be had, has no version yet, or that ffprobe or ffmpeg can't take is left out, warned of
    /// and said with the film (Paul: "it'd generate the edit without them", "why would it ever fail the cut?"), and the film before it
    /// stays a version. None: the same edit stands, or no clip can be used, so there is no new version and the film that stands stays. Err is
    /// what isn't a clip's doing: ffmpeg that can't be had, or a full disk.
    async fn cut_tool(&self, key: &str, doc: &Doc, asset: &format::Asset, standing: &Standing, target: &Target, inputs: &str) -> Result<Option<(Files, Vec<folder::Without>)>, Error> {
        let folder = self.folder();
        let mut said = vec![];
        let canvas = Canvas::of(&asset.inputs, &mut said);
        // ffprobe first, as this may be its first need here, then every file measured.
        let (ffmpeg, ffprobe) = self.host.ffmpeg().await?;
        let lock = folder.lock()?;
        let (pieces, _) = tools::pieces(&asset.inputs, &standing.reads, folder, &lock);
        let name = cut_name(&asset.name);
        let on = target.on.iter().map(ToString::to_string).collect::<Vec<_>>().join(",");
        let mut without = tokio::select! {
            without = self.bring_pieces(key, asset, &pieces, &lock, target, &ffprobe, &on) => without?,
            () = self.canceled(key) => return Err(Error::new(Kind::Validation, CANCELED, format!("{name} was canceled."))),
        };
        let mut lock = folder.lock()?;
        folder.measure(&mut lock)?;
        let (mut pieces, skips) = tools::pieces(&asset.inputs, &standing.reads, folder, &lock);
        pieces.retain(|piece| !without.iter().any(|left| name_key(&left.piece) == name_key(&piece.asset)));
        for piece in skips {
            let (why, said) = match doc.find(&piece) {
                Some(_) => ("no version yet", format!("which has no version yet. {}", render_first(&piece, &on))),
                None => ("no longer in the project", "which is no longer in the project.".to_owned()),
            };
            self.say(Told::Warning { message: format!("{name} was cut without {piece}, {said}"), name: None });
            without.push(folder::Without { piece, why: why.into(), absent: false });
        }
        // The same edit, with everything it took here and its film right, isn't cut again: shown, it stands (cl-910); an older version's
        // film and timeline land again as its newest, by hash (cl-1310).
        if without.is_empty() {
            if shown_cut(folder, &lock, asset, standing, inputs).is_some() {
                return Ok(None);
            }
            if let Some(held) = same_cut(folder, &lock, asset, &standing.reads, inputs) {
                // Said as any cut is, so its job names its film at the root.
                let sha256 = held.files.get("video");
                let newest = lock.asset(&asset.name).and_then(folder::Asset::latest_succeeded).and_then(|v| v.files.get("video"));
                let frames = sha256.and_then(|sha256| lock.files.get(sha256)).map_or(0, |film| film.frames);
                let retimed = tools::measure(&pieces, canvas.fps).map(|cut| cut.retimed).unwrap_or_default();
                self.cut.lock().expect("cut lock").insert(name.clone());
                self.say(Told::Cut { name: asset.name.clone(), cut: name, frames, fps: canvas.fps, retimed, took_s: 0.0, unchanged: newest == sha256, without: vec![] });
                return Ok(Some((held.files.clone(), vec![])));
            }
        }
        self.leave_out(&name, &on, tools::unreadable(&ffprobe, &pieces)?, &mut without);
        pieces.retain(|piece| piece.still || piece.shape.is_some());
        said.extend(tools::past_end(&mut pieces, canvas.fps));
        said.iter().for_each(|message| self.say(Told::Warning { message: message.clone(), name: None }));
        let (project, cutting, began) = (self.project.clone(), self.project.cutting.clone(), Instant::now());
        let scope = crate::private_io::of_path(&self.project.folder.dir)?;
        let cache = crate::private_io::cache(scope.as_ref(), self.host.cache().join("cuts"), "cuts")?;
        let cutting_name = name.clone();
        let fps = canvas.fps;
        let (rendering, rendered) = (self.project.rendering.clone(), asset.name.clone());
        let access = vault::admit_work(&self.project).await?;
        rendering.lock().expect("rendering lock").insert(rendered.clone(), 0.0);
        crate::events::project_settled(&folder.dir);
        let row = self.films(&asset.name, "");
        // Gone with this walk, and the cut with it: the one that takes its place cuts the same film.
        let walk = Arc::new(());
        let walking = Arc::downgrade(&walk);
        let cutting_result = tokio::task::spawn_blocking(move || {
            // Held by this blocking task now: its own reads of the project (a tool it starts) are granted beside it.
            let _access = access.here();
            // `ok` first: a poisoned lock's error holds the lock itself.
            let _held = cutting.try_lock().ok().unwrap_or_else(|| {
                row.stage("waiting for another video");
                cutting.lock().expect("cutting lock")
            });
            row.begins();
            let dir = project.folder.dir.clone();
            // Each twentieth, so a page shows it moving and reads the project a few times, however long the film.
            let told = move |done: f64| -> bool {
                let mut now = rendering.lock().expect("rendering lock");
                if now.get(&rendered).is_none_or(|was| done - was >= 0.05) {
                    now.insert(rendered.clone(), done.min(1.0));
                    drop(now);
                    row.share(done);
                    crate::events::project_settled(&dir);
                }
                walking.strong_count() > 0
            };
            tools::cut_around(&ffmpeg, &ffprobe, &project.folder, pieces, &canvas, &cutting_name, &cache, &told)
        })
        .await;
        drop(walk);
        // Its cut ended: a transition waiting on it looks again.
        vault::work_ended(&self.project.root);
        self.project.rendering.lock().expect("rendering lock").remove(&asset.name);
        crate::events::project_settled(&folder.dir);
        let (made, left) = cutting_result.map_err(|e| unfinished(&e, "edit_cut"))?.map_err(|e| e.next("cozy open"))?;
        self.leave_out(&name, &on, left, &mut without);
        let Some((made, part)) = made else {
            let stands = if folder.dir.join(&name).is_file() { " The current film stays." } else { "" };
            self.say(Told::Warning { message: format!("Cozy couldn't cut {name} because none of its clips can be used, so there's no new version.{stands}"), name: None });
            return Ok(None);
        };
        let now = folder.lock()?;
        let held = now.asset(&asset.name);
        let before = held.and_then(folder::Asset::latest_succeeded).and_then(|v| v.files.get("video").cloned());
        let sha256 = folder.take(&part)?;
        let path = folder.lock()?.files.get(&sha256).and_then(|file| folder.path(&file.path));
        let mut film = folder.dir.join(&name);
        if let Some(path) = path {
            // The version is in `files/`: a film at the root that can't be replaced costs it nothing.
            if let Err(e) = tools::publish(&path, &film) {
                self.film_stays(&name, &e);
                film = path;
            }
        }
        // The timeline it's the film of, kept with it: a version chosen later brings its own.
        let timeline = folder.keep(&folder.dir.join(&name).with_extension("otio"))?;
        // What the film is, not what its pieces add up to.
        let frames = folder.film_frames(&film).unwrap_or(made.frames);
        if frames.abs_diff(made.frames) > 1 + standing.reads.len() as u64 {
            self.say(Told::Warning { message: format!("{name} has {frames} frames, but its pieces add up to {}.", made.frames), name: None });
        }
        let (retimed, took_s) = (made.retimed, began.elapsed().as_secs_f64());
        self.cut.lock().expect("cut lock").insert(name.clone());
        let said = without.iter().map(folder::Without::said).collect();
        self.say(Told::Cut { name: asset.name.clone(), cut: name, frames, fps, retimed, took_s, unchanged: before.as_ref() == Some(&sha256), without: said });
        Ok(Some((Files::from([("video".to_owned(), sha256), ("timeline".to_owned(), timeline)]), without)))
    }

    /// Each clip a cut goes without, warned of with what was said of it, and recorded.
    fn leave_out(&self, name: &str, on: &str, left: Vec<tools::LeftOut>, without: &mut Vec<folder::Without>) {
        for tools::LeftOut { asset: piece, why, answer } in left {
            if without.iter().any(|held| name_key(&held.piece) == name_key(&piece)) {
                continue;
            }
            self.say(Told::Warning { message: format!("{name} was cut without {piece}: {}. {}", inner(&answer), render_first(&piece, on)), name: None });
            without.push(folder::Without { piece, why, absent: false });
        }
    }

    /// Box `name`'s film is worked on by this computer's own ffmpeg, a row in its queue until what this returns is dropped (cl-1761).
    fn films(&self, name: &str, stage: &str) -> crate::doing::Listed<Arc<crate::Calcifer>> {
        let row = crate::doing::Listed::of(self.host.api().calcifer.clone(), "local", Some(&self.project.located()), api::calcifer::OperationKind::Edit, name, 0);
        row.stage(stage);
        row
    }

    /// Said once of a film at the root that couldn't be replaced: its version stands, and `film_follows` puts it there the next time it can.
    fn film_stays(&self, name: &str, error: &std::io::Error) {
        if !self.stays.lock().expect("stays lock").insert(name.to_owned()) {
            return;
        }
        let message = match platform::durable::held(error) {
            true => format!("{name} is open in another program, so Cozy couldn't update it. Close it, and the next render will."),
            false => format!("Cozy couldn't update {name}: {error}."),
        };
        self.say(Told::Warning { message, name: None });
    }

    /// The film and timeline at the root as asset `i`'s state has them: a version chosen, a memo gone back to, one deleted, or one
    /// still linked into `files/` by a cozy before this.
    async fn film_follows(&self, doc: &Doc, stand: &[Standing], lock: &Lock, i: usize) {
        let Some(files) = stand[i].files.as_ref() else { return };
        let Some(file) = files.get("video").and_then(|sha256| lock.files.get(sha256)) else { return };
        let Some(from) = self.folder().path(&file.path) else { return };
        let at = self.folder().dir.join(cut_name(&doc.assets[i].name));
        if !self.folder().file_exists(&file.path) {
            return;
        }
        if self.stays.lock().expect("stays lock").contains(&cut_name(&doc.assets[i].name)) {
            return;
        }
        let same = !tools::shares_bytes(&at) && tokio::task::block_in_place(|| folder::hash(&at)).is_ok_and(|got| got == file.sha256);
        if !same {
            if let Err(e) = tools::publish(&from, &at) {
                self.film_stays(&cut_name(&doc.assets[i].name), &e);
            }
        }
        let timeline = at.with_extension("otio");
        match files.get("timeline").and_then(|sha256| lock.files.get(sha256)) {
            Some(kept) if !same || !timeline.is_file() => {
                if let Some(kept_path) = self.folder().path(&kept.path)
                    && let Err(e) = tools::publish(&kept_path, &timeline)
                {
                    self.say(Told::Warning { message: format!("Cozy couldn't update {}: {e}.", timeline.display()), name: None });
                }
            }
            None if !timeline.is_file() => self.timeline_again(&doc.assets[i], &stand[i], lock, &cut_name(&doc.assets[i].name)).await,
            _ => {}
        }
    }

    /// Each of `pieces` not on this computer, or whose bytes aren't its hash, fetched: from the machine that keeps it while that lives, else
    /// the Hub. What can't be had, warned of with what to run, is what the cut goes without; one whose bytes changed says what ffprobe says of it.
    #[allow(clippy::too_many_arguments)]
    async fn bring_pieces(&self, key: &str, asset: &format::Asset, pieces: &[tools::Piece], lock: &Lock, target: &Target, ffprobe: &FsPath, on: &str) -> Result<Vec<folder::Without>, Error> {
        let (mut without, mut seen) = (vec![], BTreeSet::new());
        for piece in pieces.iter().filter(|piece| seen.insert(name_key(&piece.asset))) {
            let Some(file) = lock.files.get(&piece.digest) else { continue };
            // A file is named for its bytes, and a cut reads them all anyway.
            let here = piece.path.is_file();
            let (path, digest) = (piece.path.clone(), piece.digest.clone());
            let changed = if here {
                let access = vault::admit_work(&self.project).await?;
                tokio::task::spawn_blocking(move || {
                    // Held by this blocking task now: its own reads of the project (a tool it starts) are granted beside it.
                let _access = access.here();
                    folder::hash(&path).is_ok_and(|got| got != digest)
                }).await.unwrap_or(false)
            } else {
                false
            };
            if here && !changed {
                continue;
            }
            let why = if changed { "its bytes changed" } else { "not on this computer" };
            let which = if changed { "changed on disk" } else { "isn't on this computer" };
            self.say(Told::Said { message: format!("{}: downloading {}, which {which}.", asset.name, piece.asset), name: Some(asset.name.clone()) });
            let mut tried = None;
            if file.stays() && self.host.fetchable(&self.folder().dir, &file.sha256, &file.machine).await {
                tried = Some(self.brought(key, &piece.asset, &file.sha256, &file.machine).await);
            }
            if matches!(tried, Some(Err(_))) { vault::still_open(&self.project).await?; }
            // The Hub may have what its machine can't hand over now. Why it can't is what's said.
            let brought = match tried {
                Some(Ok(())) => Ok(()),
                tried => self.host.pull_one(&self.project, &target.hub, file.clone(), &piece.asset).await.map_err(|hub| tried.and_then(Result::err).unwrap_or(hub)),
            };
            let Err(reason) = brought else { continue };
            vault::still_open(&self.project).await?;
            let answer = changed.then(|| tools::unread(ffprobe, &piece.path)).flatten().map_or(String::new(), |answer| format!(" ({answer})"));
            let piece = piece.asset.clone();
            let render = if on.is_empty() { format!("Render {piece} again") } else { format!("Render {piece} on {on} again") };
            self.say(Told::Warning { message: format!("{} was cut without {piece}, which {which}{answer}, and Cozy couldn't download it: {}. {render}, or open the project in the browser to download its files.", cut_name(&asset.name), inner(&reason.to_string())), name: None });
            without.push(folder::Without { piece, why: why.into(), absent: !here });
        }
        Ok(without)
    }

    /// Lists the built-in tool's next version, retaining its earlier media states, approved only when `approve` (cl-908). Its box's name now, and
    /// the number it took, if it had none.
    fn record_free(&self, name: &str, kind: &str, mut version: Version, noun: &str, approve: bool) -> Result<(String, u32), Error> {
        let (name, number) = self.folder().act(|| {
            let (name, mut number) = (self.called(&version.id, name), version.number);
            self.folder().update_lock(|lock| {
                if number == 0 {
                    number = lock.number(&name, kind);
                }
                let held = lock.asset_mut(&name, kind);
                held.versions.push(Version { number, ..version.clone() });
                held.versions.sort_by_key(|version| version.number);
                held.failed = None;
            })?;
            if approve && let Some(sha256) = version.main() {
                self.folder().edit(|written| written.selected_version(&name, number, (!version.id.is_empty()).then_some(version.id.as_str()), sha256))?;
            }
            if let Some(drafted) = draft_takes::of_take(self.folder(), &version.id)? {
                draft_takes::landed(self.folder(), &name, &version.id, &drafted)?;
            }
            Ok((name, number))
        })?;
        version.number = number;
        unseen::landed(&self.project, &name, number);
        self.say_landed(&name, &version, noun, number)?;
        Ok((name, number))
    }

    /// Lists `version`, the film of one of `name`'s shots, in the write that takes it off the walk. It's no take of the box: nothing is approved, read
    /// or counted for it. Its number; None: its box was deleted.
    fn keep_film(&self, key: &str, name: &str, kind: &str, version: Version, settle: impl Fn(&mut Lock, &mut Version, Option<&Pending>)) -> Result<Option<u32>, Error> {
        let number = std::cell::Cell::new(0);
        let listed = self.folder().act(|| {
            if self.gone_since(key, name)? {
                return Ok(false);
            }
            self.folder().update_lock(|lock| {
                let sent = lock.lands(key);
                let mut film = version.clone();
                film.number = lock.number_for(name, kind, &version);
                settle(lock, &mut film, sent.as_ref());
                number.set(film.number);
                lock.asset_mut(name, kind).list(film);
            })?;
            Ok(true)
        })?;
        Ok(listed.then(|| number.get()))
    }

    /// Lists `version` as its asset's newest (dropping the pending run under `key` in the same write), and says it landed. Only
    /// `approve` (`--approve`) approves it: a new take never changes what's approved, and a box with none approved stays so (cl-908). The
    /// number it took. None: its box was deleted, which a new row would keep from being undone.
    #[allow(clippy::too_many_arguments)]
    fn record(&self, key: Option<&str>, name: &str, kind: &str, mut version: Version, noun: &str, approve: bool, settle: impl Fn(&mut Lock, &mut Version, Option<&Pending>)) -> Result<Option<u32>, Error> {
        let number = std::cell::Cell::new(version.number);
        let version_id = std::cell::RefCell::new(None::<String>);
        let listed = self.folder().act(|| {
            // Under the transaction a delete commits in, as `land` checks a failed run's.
            if key.map_or_else(|| Ok(self.gone(name)), |key| self.gone_since(key, name))? {
                return Ok(false);
            }
            if version.fields.as_ref().is_some_and(|fields| fields.contains_key("video_span") || fields.contains_key("video_shot"))
                && let Some(key) = key
                && self.folder().walk_now()?.pending.get(key).is_none_or(|pending| pending.stopped)
            {
                return Err(Error::new(Kind::Validation, CANCELED, "The interval render was canceled during assembly."));
            }
            // One that no machine makes is in its ask alone, and leaves it here.
            let (mut character_look, mut drafted) = (None, draft_takes::of_take(self.folder(), &version.id)?);
            self.folder().update_lock(|lock| {
                let sent = key.and_then(|key| lock.lands(key));
                drafted = sent.as_ref().and_then(|p| p.take.as_ref()?.draft.clone()).or(drafted.take());
                character_look = sent.as_ref().and_then(|p| p.take.as_ref()?.character_look.clone());
                let given = lock.number_for(name, kind, &version);
                let mut listed = version.clone();
                listed.number = given;
                settle(lock, &mut listed, sent.as_ref());
                number.set(given);
                let held = lock.asset_mut(name, kind);
                held.numbered = held.numbered.max(given);
                held.list(listed);
                *version_id.borrow_mut() = held.version(given).filter(|v| !v.id.is_empty()).map(|v| v.id.clone());
                held.tried = None;
                held.failed = None;
            })?;
            if let Some(look) = character_look {
                self.folder().edit(|written| character::attach(written, name, &look, &version))?;
            } else if approve && let Some(sha256) = version.main() {
                self.folder().edit(|written| written.selected_version(name, number.get(), version_id.borrow().as_deref(), sha256))?;
            }
            if let Some(drafted) = drafted {
                draft_takes::landed(self.folder(), name, &version.id, &drafted)?;
            }
            Ok(true)
        })?;
        if !listed {
            return Ok(None);
        }
        version.number = number.get();
        {
            let mut tally = self.tally.lock().expect("tally lock");
            match noun {
                "take" => tally.takes += 1,
                _ => tally.versions += 1,
            }
            tally.execution_ms += version.execution_ms;
        }
        unseen::landed(&self.project, name, number.get());
        self.say_landed(name, &version, noun, number.get())?;
        Ok(Some(number.get()))
    }

    fn say_landed(&self, name: &str, version: &Version, noun: &str, number: u32) -> Result<(), Error> {
        let lock = self.folder().lock()?;
        let path = main_path(&lock, &version.files).unwrap_or_default();
        let execution_ms = (version.execution_ms > 0).then_some(version.execution_ms);
        self.say(Told::Landed { take: version.id.clone(), name: name.into(), noun: noun.into(), number, path, execution_ms });
        if let Some(pickup) = &version.pickup {
            self.say(Told::Said { message: pickup.said(name, number), name: Some(name.to_owned()) });
            keep_job(self.folder(), self.project.jobs.why(name, number, format!("picks up {} at frame {}", pickup.take, pickup.out_frame)));
        }
        Ok(())
    }
}

fn keep_job(folder: &Folder, job: Option<Job>) {
    if let Some(job) = job
        && let Err(error) = folder.keep_action_job(&job)
    {
        warn!("keeping render action job {}: {}", job.id, error.code);
    }
}

/// Why `name` can't render, as `{name}: {why}.`, the shape the page strips its box's name from.
fn cannot(name: &str, why: String) -> Error {
    Error::new(Kind::NotFound, "file_missing", format!("{name}: {}.", inner(&why)))
}

/// The tools with no state whose reads have settled: those nothing that's on its way goes into.
/// Why asset `i` can't read what it reads, in one line: the first read with nothing to read. Nothing renders it on `i`'s behalf (cl-1192).
fn unread(doc: &Doc, stand: &[Standing], ask: &Ask, i: usize) -> String {
    let Some(&j) = doc.upstream[i].iter().find(|&&j| stand[j].files.is_none()) else { return "something it reads isn't ready yet".into() };
    let name = &doc.assets[j].name;
    match doc.assets[j].kind.as_str() {
        _ if ask.sent.contains(&name_key(name)) => format!("{name} failed in this render"),
        _ if doc.assets[j].hollow => format!("{name} has nothing to make"),
        "image" => format!("Render {name} first: it has no picture yet"),
        "video" => format!("Render {name} first: it has no video yet"),
        "audio" => format!("Render {name} first: it has no sound yet"),
        _ => format!("Render {name} first: it has nothing yet"),
    }
}

/// Whether `key` is one `new_key` makes: what a take's id is, whoever made it.
fn is_key(key: &str) -> bool {
    key.strip_prefix("project-").is_some_and(|hex| hex.len() == 32 && hex.bytes().all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')))
}

/// Every take id the project holds: asked, sent, and landed as a version.
fn takes_held(lock: &Lock) -> HashSet<&str> {
    let asked = lock.walk.asks.iter().flat_map(|ask| &ask.takes).map(|take| take.key.as_str());
    let sent = lock.pending.iter().map(|(key, pending)| pending.job_of(key));
    let landed = lock.assets.values().flat_map(|held| held.on_record()).map(|version| version.id.as_str());
    asked.chain(sent).chain(landed).filter(|id| !id.is_empty()).collect()
}

/// A fresh idempotency key: one key names one run forever.
fn new_key() -> String {
    let mut key = [0u8; 16];
    getrandom::fill(&mut key).expect("the OS has randomness");
    format!("project-{}", hex::encode(key))
}

/// This Calcifer's id, from its home's `dir`, which binds what a walk owes to it. Before any project is read.
pub(crate) fn bind_calcifer(dir: &FsPath) -> Result<(), Error> {
    folder::bind_calcifer(dir)
}

/// A fresh seed, recorded on its version.
fn new_seed() -> u64 {
    let mut seed = [0u8; 4];
    getrandom::fill(&mut seed).expect("the OS has randomness");
    u64::from(u32::from_le_bytes(seed) >> 1)
}

/// What a run's function said of its result (its `warnings`, and what it warned of on the way), and its machine's.
fn said_by(run: &Run) -> Vec<String> {
    let warned = run.adjustments.iter().filter(|said| said.kind == "warn" && said.source == "handler").map(|said| said.reason.clone());
    let result = run.result.as_ref().and_then(|result| result["warnings"].as_array()).into_iter().flatten();
    let result = result.filter_map(|said| said.as_str().map(str::to_owned));
    run.warnings.iter().map(|warning| warning.message.clone()).chain(result).chain(warned).collect()
}

fn find(doc: &Doc, name: &str) -> Result<usize, Error> {
    doc.find(name).ok_or_else(|| {
        Error::new(Kind::NotFound, "asset_unknown", format!("There's no box called {name} in this project.")).next("cozy status")
    })
}

/// Of `on`, where a job goes (cl-816): the soonest finish its machines quoted (`offers`), a rental before this computer on a tie, and not
/// this computer when it has no GPU for `function` (`fit`) and no quote of its own runs says it ends it first (Paul, 11-05: a rented GPU
/// is for using), nor when its GPU draws the screen, which a render makes lag (cl-897). With no quote that fits, the first of `on`
/// that can take it, else, unless they were named, where a job naming none goes, as that quotes `job`, said (`placement::takes`).
async fn pick(api: &Arc<Api>, on: &[On], offers: &[Offer], planned: Option<&Offer>, job: Option<&placement::Job>, package: Option<&Package>, function: &str) -> Result<(On, Option<Offer>, Option<String>), Error> {
    let now = now_ms();
    let Some(soonest) = planned.filter(|offer| offer.fits).or_else(|| placement::soonest(offers, now)) else {
        let (taken, said) = placement::takes(api, on, offers, job).await?;
        return Ok((taken, None, said));
    };
    let chosen = well_placed(api, offers, soonest, package, function, now);
    Ok((chosen.machine.clone(), Some(chosen), None))
}

/// `soonest` of `offers`, unless it's this computer and it has no GPU for `function` or draws the screen meanwhile (`pick`): then the
/// soonest elsewhere, if any. Tiny fast jobs (<= 5 s compute, fitting comfortably in local VRAM) are exempt from `draws_screen` when
/// every remote offer finishes > 15 s later.
fn well_placed(api: &Arc<Api>, offers: &[Offer], soonest: &Offer, package: Option<&Package>, function: &str, now: i64) -> Offer {
    if !soonest.machine.is_local() {
        return soonest.clone();
    }
    let others: Vec<Offer> = offers.iter().filter(|offer| !offer.machine.is_local()).cloned().collect();
    let best_remote = placement::soonest(&others, now);
    let no_gpu = soonest.basis != v1::Basis::Measured && package.is_some_and(|package| fit::no_gpu_for(api, package, function));
    match should_prefer_remote_over_local(soonest, best_remote, fit::draws_screen(api), no_gpu) {
        true => best_remote.unwrap_or(soonest).clone(),
        false => soonest.clone(),
    }
}

const TINY_LOCAL_RUN_MS: i64 = 5_000;
const REMOTE_DELAY_OVER_LOCAL_MS: i64 = 15_000;

fn should_prefer_remote_over_local(
    local: &Offer,
    best_remote: Option<&Offer>,
    draws_screen: bool,
    no_gpu: bool,
) -> bool {
    let Some(remote) = best_remote else { return false };
    if no_gpu {
        return true;
    }
    if !draws_screen {
        return false;
    }
    let tiny_and_fast = match (local.start_at_ms, local.finish_at_ms) {
        (Some(start), Some(finish)) => finish.saturating_sub(start) <= TINY_LOCAL_RUN_MS,
        _ => false,
    };
    let remote_much_slower = match (local.finish_at_ms, remote.finish_at_ms) {
        (Some(local_fin), Some(remote_fin)) => remote_fin > local_fin.saturating_add(REMOTE_DELAY_OVER_LOCAL_MS),
        (Some(_), None) => true,
        _ => false,
    };
    !(tiny_and_fast && remote_much_slower)
}

/// A run's models as it chose them (`--model`), as a box names them: what it fetches and is timed by (cl-1279: a row is of a model).
fn chosen_models(chosen: &[v1::ModelChoice]) -> Map<String, Value> {
    let slot = |choice: &v1::ModelChoice| choice.parameter.rsplit(".models.").next().unwrap_or(&choice.parameter).to_owned();
    let written = |choice: &v1::ModelChoice| if choice.release.is_empty() { choice.model.clone() } else { format!("{}@{}", choice.model, choice.release) };
    let models: Map<String, Value> = chosen.iter().filter(|choice| !choice.model.is_empty()).map(|choice| (slot(choice), serde_json::json!({ "ref": written(choice) }))).collect();
    Map::from_iter([("models".to_owned(), Value::Object(models))])
}

/// Whether `row`, which none of its machines can run any more, goes back to whoever asked for it, as `UNSENT` (cl-1799): a render to its
/// walk (`Walk::roomless`), and what a render asks on its way too, its prompt's rewrite or Auto's choice (`Walk::send`). Its box says why
/// it waits and what can be done, as if it had never been sent. One that has made part of a long shot waits here, and goes on from there.
pub(crate) fn taken_back(api: &Api, row: &crate::store::RunRow) -> bool {
    let made = || api.calcifer.prompt(row).map_or(true, |prompt| prompt.goes.is_some_and(|goes| !goes.made.is_empty()));
    if row.started_at_ms.is_some() || made() {
        return false;
    }
    // Let go before the project's own locks are taken.
    let awaited = crate::machines::lock(&api.calcifer.awaited).contains_key(&row.id);
    let project = || api.projects.now_open().into_iter().find(|project| project.id == row.owner).filter(|project| *project.walking.lock().expect("walking lock"));
    let sent = |walk: folder::WalkFile| walk.pending.values().any(|pending| pending.run == row.number && !pending.stopped);
    awaited || project().is_some_and(|project| project.folder.walk_now().is_ok_and(sent))
}

/// Why a run ends that goes back to whoever asked for it (`taken_back`).
pub(crate) const UNSENT: &str = "render_unsent";

/// Where a job of Calcifer's queue may go (cl-1132): via `placement::candidates`.
pub(crate) fn queue_set(api: &Arc<Api>, row: &crate::store::RunRow) -> Result<Vec<On>, Error> {
    let project = row.project_root.is_some().then_some(row.owner.as_str());
    Ok(crate::placement::candidates(api, &crate::placement::Work::for_project(project))?.machines)
}

/// Why a job of Calcifer's queue went nowhere (`queued_on`): it waits for what can change, none of its machines can run it as they are, or
/// no machine will ever take it.
pub(crate) enum Unplaced {
    Waits(String),
    Unable(String),
    Never(v1::Reason),
}

/// Where a job of Calcifer's queue goes now (cl-1132, Paul 11-17: "it gives that queue of jobs to a machine. If that machine dies or
/// disappears, it re-assigns that queued job to another machine"): of `set`, the soonest finish, as a render's job goes (`pick`). Never
/// one that quoted no finish: a machine that doesn't answer is no candidate until it does. Else why none can take it now, or the
/// refusal no machine's answer will change (cl-1244).
pub(crate) async fn queued_on(api: &Arc<Api>, set: &[On], row: &crate::store::RunRow) -> Result<Offer, Unplaced> {
    let hub = row.hub.as_ref().map_or_else(|| api.machines.hubs.default_origin(), ToString::to_string);
    let function = row.spec.entrypoint.as_str();
    let payload: Value = row.spec.payload.as_ref().and_then(|payload| serde_json::from_str(payload.get()).ok()).unwrap_or_default();
    let made = chosen_models(&row.spec.models);
    let (read, named, models, gpu) = match &row.spec.source {
        Some(v1::Source::Release(release)) => {
            // Read as a quote reads it: nothing started, moved or updated on the first of `set` (cl-1115).
            let first = set.first().cloned().unwrap_or_else(|| On::Machine("local".into()));
            let read = Host::new(api).read_published(&hub, &release.name(), &first).await.ok();
            // What its request waits for, by its function's needs rules on its payload (cl-1103).
            let models = match &read {
                Some(read) => fit::checkpoints(api, &hub, read, function, &made, Some(&payload), None).await,
                None => vec![],
            };
            let gpu = read.as_ref().and_then(|read| api::interface::Interface::parse(read.document()).ok()).is_some_and(|interface| {
                interface.callables.iter().find(|callable| callable.name == function).is_some_and(|callable| interface.needs_gpu(callable))
            });
            (read, release.function(function), models, gpu)
        }
        _ => (None, row.target.clone(), vec![], false),
    };
    let cost = match read.as_ref() {
        Some(read) => {
            let admitted = read.admitted().clone();
            let function = function.to_owned();
            let payload = payload.clone();
            let staged = api.calcifer.run_input_root(row).ok();
            tokio::task::spawn_blocking(move || {
                let shape = |digest: &str| shape_of(&staged.as_ref()?.join(digest.trim_start_matches("sha256:")));
                Arc::new(admitted.cost(&function, &payload, &::needs::pictures(&payload, &shape)))
            }).await.ok()
        }
        None => None,
    };
    let job = placement::Job {
        key: row.id.to_string(),
        target: row.target.clone(),
        function: named,
        models,
        size: cost.as_ref().map_or_else(|| v1::JobSize::of(&payload), |cost| cost.size.clone()),
        goes: 1,
        gpus: row.spec.gpus,
        files_bytes: match (&read, row.project_root.as_deref().is_some_and(vault::encrypted)) {
            (Some(read), true) => files_bytes(read, function, &payload, row.spec.inputs.iter().map(|input| (input.media_type.as_str(), input.length))),
            _ => 0,
        },
        disk: None,
        gpu,
        priority: row.spec.priority,
        on: set.to_vec(),
        named: false,
        scope: None,
        source: None,
        cost,
        preferred_machines: vec![],
        // `runs::prepare` asked its package before this.
        refused: None,
        rewrite: None,
        divider: None,
        here: vec![],
    };
    let (offers, said) = Box::pin(placement::offers(api, std::slice::from_ref(&job), true)).await;
    let offers = offers.into_iter().next().unwrap_or_default();
    let now = now_ms();
    match placement::soonest(&offers, now) {
        Some(soonest) => Ok(well_placed(api, &offers, soonest, read.as_ref(), function, now)),
        // None of its machines can run it (cl-1175, cl-1279): why, with the rental.
        None if !offers.is_empty() && offers.iter().all(Offer::unable) => Err(Unplaced::Unable(placement::unable(&offers).map(|held| placement::unable_line(held, "run")).unwrap_or_default())),
        None => {
            // Every machine that answered refuses the request itself (`origin: request`): the same answer for good, so it fails with it.
            let request: Vec<&v1::Reason> = offers.iter().filter_map(|offer| offer.refusal.as_ref().filter(|reason| reason.origin == "request")).collect();
            if !request.is_empty() && request.len() == offers.len() {
                return Err(Unplaced::Never(request[0].clone()));
            }
            let why: Vec<String> = offers.iter().map(|offer| placement::said(offer, now)).chain(said).collect();
            Err(Unplaced::Waits(match why.is_empty() {
                true => "waiting for a machine that can take it".into(),
                false => format!("waiting for a machine that can take it: {}", why.join("; ")),
            }))
        }
    }
}

/// Where `cozy run` of `read`'s `function` goes among `set` (`named`: its person named them; Paul, 11-06): as a render's job does (`pick`), each machine asked once, for `count`
/// copies of it as if sent at once, each quoted what its needs rules say `request` (its bound payload) needs (cl-1103), and in an
/// encrypted project what its `files` and outputs take where they're kept in memory (`Job::files_bytes`). Also each copy's
/// offers, a line for each machine that didn't answer, and whether a model was counted: one the Hub gives no size of in time is left
/// out of a quote, as if it were there.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_on(api: &Arc<Api>, set: &[On], named: bool, hub: &str, read: &Package, function: &str, request: Option<&Value>, chosen: &[v1::ModelChoice], cost: Option<Arc<::needs::Cost>>, goes: u32, gpus: u32, gpu: bool, files: Option<&[v1::InputFile]>, priority: v1::Priority, count: u32, update: bool, preferred_machines: &[String]) -> (Result<(On, Option<String>), Error>, Vec<Vec<Offer>>, Vec<String>, bool) {
    // Its models, for placement, and what its needs rules say `request` needs (cl-1103), as the release the run resolved says them.
    let made = chosen_models(chosen);
    let models = fit::checkpoints(api, hub, read, function, &made, request, None).await;
    let target = read.estimated(function);
    let size = cost.as_ref().map(|cost| cost.size.clone()).unwrap_or_default();
    let files_bytes = files.map_or(0, |files| files_bytes(read, function, request.unwrap_or(&Value::Null), files.iter().map(|file| (file.media_type.as_str(), file.length))));
    let jobs: Vec<placement::Job> = (0..count.max(1))
        .map(|copy| placement::Job { key: copy.to_string(), target: target.clone(), function: target.clone(), models: models.clone(), size: size.clone(), goes, gpus, files_bytes, disk: None, gpu, priority, on: set.to_vec(), named, scope: None, source: None, cost: cost.clone(), preferred_machines: preferred_machines.to_vec(), refused: None, rewrite: None, divider: None, here: vec![] })
        .collect();
    let (offers, said) = placement::offers(api, &jobs, update).await;
    let chosen = pick(api, set, offers.first().map_or(&[][..], Vec::as_slice), None, jobs.first(), Some(read), function).await;
    (chosen.map(|(chosen, _, fell_back)| (chosen, fell_back)), offers, said, !models.is_empty())
}

/// What a run of `read`'s `function`, as `run_on` has it, says before it downloads something large to this computer, its prompt's `rewriter`
/// counted, where models have less than Cozy needs (cl-1762). Refused as long as nobody has said how much they may take. None: nothing to say.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn downloads_here(api: &Arc<Api>, hub: &str, dir: &FsPath, read: &Package, function: &str, request: Option<&Value>, chosen: &[v1::ModelChoice], rewriter: Option<&crate::enhance::Rewriting>) -> Result<Option<String>, Error> {
    let within = api.machines.models_budget();
    if within.is_some_and(|within| within >= ::api::room::ENOUGH) {
        return Ok(None);
    }
    let here = On::Machine("local".into());
    let picture = loop {
        match placement::pictures(api, std::slice::from_ref(&here), false, now_ms()).await.remove(0) {
            Ok(picture) => break picture,
            // It says so once it serves.
            Err(_) if api.machines.local_runs() && api.machines.frame("local").is_some_and(|frame| frame.booting.is_some()) => tokio::time::sleep(std::time::Duration::from_millis(200)).await,
            Err(_) => return Ok(None),
        }
    };
    let mut reads = fit::checkpoints(api, hub, read, function, &chosen_models(chosen), request, Some(&picture.frame)).await;
    if let Some(rewriter) = rewriter {
        reads.extend(rewriter_models(&Host::new(api), hub, dir, rewriter, Some(&picture.frame)).await.map(|(_, models)| models).unwrap_or_default());
    }
    let job = placement::Job { function: read.estimated(function), here: reads, on: vec![here], ..Default::default() };
    let Some(asks) = placement::asks(&job, &picture, within, &HashSet::new()) else { return Ok(None) };
    let said = format!("{} {}", asks.line, asks.detail);
    match &asks.budget {
        _ if asks.short_bytes > 0 => Err(Error::new(Kind::Capacity, "machine_disk_full", said).remedy(format!("Free {} more, or run it on a rental.", ::api::room::bytes(asks.short_bytes))).next("cozy machine rent")),
        Some(budget) => Err(Error::new(Kind::Conflict, NO_BUDGET, said).remedy("Agree to that, or to another figure, and run it again.").next(::api::room::sets(budget))),
        None => Ok(Some(said)),
    }
}

/// The machines the project `named` pins its runs to (cl-873), excluding ended ones. It's opened as for any request if nothing has it
/// open, and one that can't be read is an error: no machines would mean any.
/// Fallback and encrypted-project peer exclusion live solely in `placement::candidates`.
pub(crate) fn pinned_machines(api: &Arc<Api>, named: &str) -> Result<Vec<String>, Error> {
    // One moved while it's open is read as it's open: what lies where it was isn't it.
    let open = api.projects.open.lock().expect("projects lock").get(named).and_then(Weak::upgrade);
    let project = match open.filter(|open| !open.in_place()) {
        Some(moved) => moved,
        None => api.projects.get(api, named).map_err(|refused| refused.0)?,
    };
    chosen(api, &project.folder)
}

/// A project's machines (cl-873), each by its name now, without those that ended or are no machines here (cl-920): a rental chosen
/// under its order's handle is chosen under its Hub's name for the host (cl-1106), as its runs follow it (cl-1089), and a machine that
/// ends leaves every project's list, kept so at its next read. So does this computer where it renders nothing itself, as in a project
/// copied from one that does.
pub(crate) fn chosen(api: &Api, folder: &Folder) -> Result<Vec<String>, Error> {
    let kept = folder.machines()?;
    let mut live: Vec<String> = vec![];
    for name in kept.iter().map(|name| api.calcifer.machine_name_now(name)) {
        let here = name != "local" || platform::Os::CURRENT.local_inference();
        if here && !api.machines.ended_here(&name) && !live.contains(&name) {
            live.push(name);
        }
    }
    let keep = || if live.is_empty() { folder.end_machines(&kept) } else { folder.set_machines(&live) };
    if live != kept
        && let Err(e) = keep()
    {
        crate::private_io::warn_of(&folder.dir, &format!("its machines keep their old names ({})", e.code), || e.message.clone());
    }
    Ok(live)
}

/// Its renders' machines, each by its name now (cl-1106): what was asked of a rental by its order's handle goes to its Hub's name for the
/// host, as its runs do (cl-1089). True: some were renamed.
fn renders_follow(api: &Api, folder: &Folder) -> Result<bool, Error> {
    let now = |on: &On| match on {
        On::Machine(name) => On::Machine(api.calcifer.machine_name_now(name)),
        other => other.clone(),
    };
    let stale = |on: &[On]| on.iter().any(|one| now(one) != *one);
    let walk = folder.walk_now()?;
    if !walk.walk.asks.iter().any(|ask| stale(&ask.target.on) || ask.takes.iter().any(|take| stale(&take.target.on)))
        && !walk.pending.values().any(|pending| stale(&pending.target.on))
    {
        return Ok(false);
    }
    let follow = |on: &mut Vec<On>| {
        let mut kept: Vec<On> = vec![];
        for one in on.iter().map(now) {
            if !kept.contains(&one) {
                kept.push(one);
            }
        }
        *on = kept;
    };
    folder.update_walk(|walk| {
        for ask in &mut walk.walk.asks {
            follow(&mut ask.target.on);
            ask.takes.iter_mut().for_each(|take| follow(&mut take.target.on));
        }
        walk.pending.values_mut().for_each(|pending| follow(&mut pending.target.on));
    })?;
    Ok(true)
}

/// Where a file stands in its list: its place in the innermost list holding it, as Runtime orders it (`references.1.file` is 1).
pub(crate) fn order_of(field: &str) -> u32 {
    field.rsplit('.').find_map(|part| part.parse().ok()).unwrap_or(0)
}

fn media_type(path: &FsPath) -> &'static str {
    let extension = path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    match extension.as_str() {
        "otio" => "application/json",
        extension => folder::media_of(extension).map_or("application/octet-stream", |(media, _)| media),
    }
}

/// Builds the project-level `Error` for a failed or canceled run while keeping the stable
/// top-level `code` (`version_failed`, `machine_lost`, or `version_canceled`), preserving the
/// run's typed failure code in `cause`, and attaching structured run/machine diagnostics in
/// `metadata` for UI and CLI reporting.
fn failed_run_error(name: &str, run: &Run, lost: bool, shot: bool) -> Error {
    let said = match (&run.reason, run.status) {
        (Some(reason), RunStatus::Canceled) => format!("{name}: the run was canceled. {}", reason.message),
        (Some(reason), _) => format!("{name}: {}", reason.message),
        (None, RunStatus::Canceled) => format!("{name}: the run was canceled."),
        (None, _) => format!("{name}: the run failed."),
    };
    let code = match run.status {
        RunStatus::Canceled => CANCELED,
        _ if lost => api::calcifer::MACHINE_LOST,
        _ => "version_failed",
    };
    // A shot is made again by its video, which has the films that did come.
    let retry = lost.then(|| if shot { format!("cozy render {name}") } else { format!("cozy run retry {}", run.name) });
    let next = retry
        .into_iter()
        .chain(run.reason.iter().flat_map(|reason| reason.next.iter().cloned()))
        .chain([format!("cozy run watch {}", run.number)]);
    let mut error = next.fold(Error::new(Kind::Unavailable, code, said), Error::next);
    if let Some(reason) = &run.reason {
        if !reason.code.is_empty() && reason.code != code {
            error = error.cause(reason.code.clone());
        }
    }
    let mut meta = Map::new();
    if !run.name.is_empty() {
        meta.insert("run".into(), json!(run.name));
    } else if run.number > 0 {
        meta.insert("run".into(), json!(run.number));
    }
    if let Some(machine) = &run.machine {
        if !machine.is_empty() {
            meta.insert("machine".into(), json!(machine));
        }
    }
    if let Some(reason) = &run.reason {
        if !reason.origin.is_empty() {
            meta.insert("origin".into(), json!(reason.origin));
        }
        if !reason.detail.is_empty() {
            meta.insert("detail".into(), json!(reason.detail));
        }
    }
    if !meta.is_empty() {
        error = error.with_metadata(Some(Value::Object(meta)));
    }
    error
}

#[cfg(test)]
mod audit_tests {
    use super::*;

    pub(super) fn sample_run(status: RunStatus, reason: Option<v1::Reason>) -> Run {
        let mut run: Run = serde_json::from_value(json!({
            "id": "run_00000000000000000000000001",
            "number": 42,
            "name": "calm-river",
            "hub": "https://tensorhub.test",
            "on": "pluto",
            "kind": "call",
            "target": "org/pkg/fn",
            "status": "failed",
            "created_at_ms": 0
        }))
        .unwrap();
        run.status = status;
        run.machine = Some("pluto".into());
        run.reason = reason;
        run
    }

    #[test]
    fn failed_run_error_preserves_typed_cause_and_diagnostics() {
        let run = sample_run(
            RunStatus::Failed,
            Some(v1::Reason {
                code: "missing_weights".into(),
                message: "minimax-h3-fl2va execution failed: TensorFS object 0d9637ef is absent".into(),
                origin: "runtime".into(),
                detail: "traceback line 1".into(),
                next: vec![],
                ..Default::default()
            }),
        );
        let err = failed_run_error("shot_1", &run, false, false);
        assert_eq!(err.code, "version_failed");
        assert_eq!(err.cause.as_deref(), Some("missing_weights"));
        assert!(!err.transient());
        assert_eq!(err.message, "shot_1: minimax-h3-fl2va execution failed: TensorFS object 0d9637ef is absent");
        let meta = err.metadata.as_ref().and_then(Value::as_object).expect("diagnostic metadata");
        assert_eq!(meta.get("run").and_then(Value::as_str), Some("calm-river"));
        assert_eq!(meta.get("machine").and_then(Value::as_str), Some("pluto"));
        assert_eq!(meta.get("origin").and_then(Value::as_str), Some("runtime"));
        assert_eq!(meta.get("detail").and_then(Value::as_str), Some("traceback line 1"));
    }

    #[test]
    fn failed_run_error_preserves_oom_cause_and_machine_lost_contract() {
        let oom_run = sample_run(
            RunStatus::Failed,
            Some(v1::Reason {
                code: "device_out_of_memory".into(),
                message: "cuMemAlloc_v2 failed: CUDA_ERROR_OUT_OF_MEMORY".into(),
                origin: "runtime".into(),
                detail: String::new(),
                next: vec![],
                ..Default::default()
            }),
        );
        let oom_err = failed_run_error("shot_2", &oom_run, false, false);
        assert_eq!(oom_err.code, "version_failed");
        assert_eq!(oom_err.cause.as_deref(), Some("device_out_of_memory"));

        let lost_run = sample_run(
            RunStatus::Failed,
            Some(v1::Reason {
                code: api::calcifer::MACHINE_LOST.into(),
                message: "pluto shut down under the run".into(),
                origin: "machine".into(),
                detail: String::new(),
                next: vec![],
                ..Default::default()
            }),
        );
        let lost_err = failed_run_error("shot_3", &lost_run, true, false);
        assert_eq!(lost_err.code, api::calcifer::MACHINE_LOST);
        assert_eq!(lost_err.cause, None);
        assert!(lost_err.next.iter().any(|cmd| cmd == "cozy run retry calm-river"));

        let canceled_run = sample_run(
            RunStatus::Canceled,
            Some(v1::Reason {
                code: "preparation_canceled".into(),
                message: "Stopped by user.".into(),
                origin: "request".into(),
                detail: String::new(),
                next: vec![],
                ..Default::default()
            }),
        );
        let canceled_err = failed_run_error("shot_4", &canceled_run, false, false);
        assert_eq!(canceled_err.code, CANCELED);
        assert_eq!(canceled_err.cause.as_deref(), Some("preparation_canceled"));
    }

    #[test]
    fn failed_run_error_without_reason_omits_cause() {
        let run = sample_run(RunStatus::Failed, None);
        let err = failed_run_error("shot_5", &run, false, false);
        assert_eq!(err.code, "version_failed");
        assert_eq!(err.cause, None);
        assert_eq!(err.message, "shot_5: the run failed.");
    }

    #[test]
    fn declared_ignores_null_metadata_without_warning() {
        let result = serde_json::json!({
            "image": {
                "path": "out.png",
                "metadata": null
            }
        });
        assert_eq!(declared(Some(&result), "image", 0).unwrap(), Map::new());
    }

    #[test]
    fn main_file_bounds_text_reads_to_words_max_and_rejects_symlinks() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join(db::DB);
        db::create(&db_path, &db::Stored::default(), &[], &[]).unwrap();
        db::set_identity(&mut db::open(&db_path).unwrap(), &db_path, "audit-main-file", "Audit Main File", None).unwrap();
        let folder = Folder::at(dir.path());

        // Write a text file larger than WORDS_MAX (64 KiB + 4096 bytes).
        let big = "a".repeat(WORDS_MAX + 4096);
        let sha256 = folder.keep_words(&big).unwrap();
        let lock = folder.lock().unwrap();
        let version = folder::Version {
            number: 1,
            files: Files::from([(format::TEXT.to_owned(), sha256)]),
            ..Default::default()
        };
        let main = main_file(&folder, &lock, &version).expect("main_file");
        assert_eq!(main.text.as_deref().map(str::len), Some(WORDS_MAX));

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let secret = dir.path().join("outside.txt");
            std::fs::write(&secret, b"secret-content").unwrap();
            let fake_hex = "d".repeat(64);
            let link_rel = format!("{}/{fake_hex}.txt", folder::FILES);
            let link_at = dir.path().join(&link_rel);
            symlink(&secret, &link_at).unwrap();
            let mut lock = Lock::default();
            let fake_sha = format!("sha256:{fake_hex}");
            lock.files.insert(
                fake_sha.clone(),
                folder::File { sha256: fake_sha.clone(), path: link_rel, here: true, ..Default::default() },
            );
            let version = folder::Version {
                number: 1,
                files: Files::from([(format::TEXT.to_owned(), fake_sha)]),
                ..Default::default()
            };
            let main = main_file(&folder, &lock, &version).expect("main_file");
            assert!(main.text.is_none(), "main_file must not read through a symlink");
        }
    }

    #[test]
    fn should_prefer_remote_over_local_allows_tiny_fast_jobs_when_remotes_are_busy() {
        let mk_offer = |machine: &str, start: i64, finish: i64| Offer {
            machine: On::Machine(machine.into()),
            fits: true,
            refusal: None,
            short_bytes: 0,
            roomless: None,
            width: 1,
            start_at_ms: Some(start),
            finish_at_ms: Some(finish),
            prepare_ms: 0,
            queue_position: 0,
            load: 0,
            serving_gpus: 1,
            busy_gpus: 0,
            basis: v1::Basis::Measured,
            warm: false,
            fetch_bytes: 0,
            quoted_at_ms: 1_000,
            size: v1::JobSize::default(),
            formula_ms: None,
            ready_at_ms: None,
            colocation_hits: 0,
        };

        let local_tiny = mk_offer("local", 1_000, 2_000); // 1s compute
        let remote_busy = mk_offer("keena", 200_000, 201_000);
        let remote_soon = mk_offer("keena", 4_000, 5_000);
        let local_long = mk_offer("local", 1_000, 31_000); // 30s compute

        // Tiny fast job on display-driving local allowed when remote is busy > 15s later.
        assert!(!should_prefer_remote_over_local(&local_tiny, Some(&remote_busy), true, false));
        // Tiny job still goes to remote if remote is also fast (within 15s).
        assert!(should_prefer_remote_over_local(&local_tiny, Some(&remote_soon), true, false));
        // Long render on display-driving local still goes to remote.
        assert!(should_prefer_remote_over_local(&local_long, Some(&remote_busy), true, false));
        // With no GPU here, always elsewhere.
        assert!(should_prefer_remote_over_local(&local_tiny, Some(&remote_busy), false, true));
    }
}
