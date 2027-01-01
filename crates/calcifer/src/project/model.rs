//! A project as `project.db` says, worked out once per revision of it, so a read of it or of one asset costs what the answer costs, and what
//! changed since streams were last told, by asset, so a client reads only that.
use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
    sync::Arc,
    time::Instant,
};

use api::{
    calcifer::StreamEvent,
    error::{Error, Kind},
    calcifer::project::{Asset as Row, Cut, DirectorNow, Drafts, EnhancingNow, MessageNow, Standing as RowStanding, State as ProjectState, SumNow, TakeNow, WorkNow},
};

use super::{
    Project, Reading, board_of, cut_row,
    folder::{Folder, Lock, WalkFile},
    format::{Doc, Standing, State as Stand, Tool},
    binder::Broken,
    graph::name_key,
    kept_files, known_packages, making_now, next_steps, orphans, queue, revision, row, takes_now, unmade,
    draft_takes,
    unseen::{self, Unseen},
    written::Boxed,
};
use crate::api::Api;
use tracing::info;

/// More assets than this changing at once is told as "read it whole".
const MOST_TOLD: usize = 256;

pub(super) struct Model {
    rev: String,
    heard: u64,
    pub doc: Doc,
    pub lock: Lock,
    /// All `GET /v1/projects/{id}` says but its assets and what's going this moment.
    head: ProjectState,
    /// In the doc's order, so an asset's index in it is its index here.
    rows: Vec<Row>,
    /// What each asset's render is refused for, as its row says once what's being made meanwhile is left out of it (`overlaid`).
    broken: Vec<Vec<Broken>>,
    pub stand: Vec<Standing>,
    /// Each box's id, by its name key: what's unseen of it is kept by that.
    ids: HashMap<String, String>,
}

/// What streams were last told of a project.
#[derive(Clone)]
pub(super) struct Told {
    model: Arc<Model>,
    going: Going,
    queue: Vec<api::calcifer::project::Queued>,
    busy: bool,
    unseen: Unseen,
}

impl Told {
    pub(super) fn now(project: &Project, model: Arc<Model>) -> Self {
        let busy = *project.walking.lock().expect("walking lock");
        let walk = project.folder.walk_now().unwrap_or_default();
        let unseen = project.unseen.lock().expect("unseen lock").clone();
        Self { model, going: Going::now(project, &walk), queue: queue(project, &walk), busy, unseen }
    }

    fn messages_of(&self, row: &Row) -> Option<&Vec<MessageNow>> {
        self.model.ids.get(&name_key(&row.name)).and_then(|id| self.going.messages.get(id))
    }

    fn enhancing_of(&self, row: &Row) -> Option<&EnhancingNow> {
        enhancing_in(row, &self.going, &self.model.ids)
    }

    /// What of `row` hasn't been looked at, as this was told.
    fn unseen_of(&self, row: &Row) -> Vec<u32> {
        unseen_in(row, self.model.ids.get(&name_key(&row.name)).and_then(|id| self.unseen.get(id)))
    }
}

/// What's going this moment on each asset: it moves in the walk's file, and no revision with it.
#[derive(Clone)]
struct Going {
    rendering: BTreeMap<String, f64>,
    making: HashMap<String, Vec<u64>>,
    takes: HashMap<String, Vec<TakeNow>>,
    work: HashMap<String, Vec<WorkNow>>,
    sums: HashMap<String, Vec<SumNow>>,
    /// By the box's id.
    messages: HashMap<String, Vec<MessageNow>>,
    /// Active speculative prompt enhancements, by `draft_takes::slot` (`cl-1855`).
    enhancing: HashMap<String, EnhancingNow>,
    /// Whose Director Chat waits for a person's word, by box id.
    asks: std::collections::BTreeSet<String>,
}

impl Going {
    fn now(project: &Project, walk: &WalkFile) -> Self {
        let rendering = project.rendering.lock().expect("rendering lock").clone();
        Self {
            rendering,
            making: making_now(walk),
            takes: takes_now(project, walk),
            work: super::chat_work::works_now(walk),
            sums: super::chat_fit::sums_now(project, walk),
            messages: super::chat_line::messages_now(walk),
            enhancing: project.enhancer.enhancing_for_project(&project.id),
            asks: project.director_asks.lock().unwrap_or_else(std::sync::PoisonError::into_inner).keys().cloned().collect(),
        }
    }

    /// Whether asset `name` has the same going on `other`.
    fn same(&self, other: &Self, name: &str) -> bool {
        let key = name_key(name);
        self.rendering.get(name) == other.rendering.get(name) && self.making.get(&key) == other.making.get(&key) && self.takes.get(&key) == other.takes.get(&key) && self.work.get(&key) == other.work.get(&key) && self.sums.get(&key) == other.sums.get(&key)
    }
}

/// Each asset of which something is asked or made now, by name key.
pub(super) fn making(project: &Project, walk: &WalkFile) -> std::collections::BTreeSet<String> {
    making_now(walk).into_keys().chain(takes_now(project, walk).into_iter().filter(|(_, takes)| any_take(takes)).map(|(name, _)| name)).collect()
}

/// Whether one of `takes` gives its asset a take. An upscale belongs to a take that's there, and gives nobody one to wait for.
fn any_take(takes: &[TakeNow]) -> bool { takes.iter().any(|take| take.upscale_of.is_none()) }

/// What `broken` a render of its box would be refused for this moment.
fn refused_now(broken: &[Broken], going: &Going) -> Option<String> {
    let made = |of: &String| {
        let key = name_key(of);
        going.making.contains_key(&key) || going.takes.get(&key).is_some_and(|takes| any_take(takes))
    };
    let now: Vec<Broken> = broken.iter().filter(|one| !one.empty.as_ref().is_some_and(made)).cloned().collect();
    (!now.is_empty()).then(|| Broken::said(&now))
}

/// Of `numbers`, those `row` still has.
fn unseen_in(row: &Row, numbers: Option<&std::collections::BTreeSet<u32>>) -> Vec<u32> {
    numbers.into_iter().flatten().copied().filter(|number| row.prefixes.iter().any(|held| held.number == *number)).collect()
}

/// `project`'s model as its files are this moment. One read at a time, and any other waits and takes it.
pub(super) async fn of(api: &Arc<Api>, project: &Arc<Project>) -> Result<Arc<Model>, Error> {
    let access = Arc::new(super::vault::admit_root(&project.root).await?);
    project.require_view()?;
    let asked = Instant::now();
    let mut held = project.model.lock().await;
    project.require_view()?;
    let wait_ms = asked.elapsed().as_secs_f64() * 1000.0;
    let rev = revision(&project.folder.dir);
    let heard = api.projects.heard_changes.load(std::sync::atomic::Ordering::Relaxed);
    if let Some(model) = held.as_ref().filter(|model| model.rev == rev && model.heard == heard) {
        project.require_view()?;
        return Ok(model.clone());
    }
    let (reading_api, read, reading, prev, began) = (api.clone(), project.clone(), access.clone(), held.clone(), Instant::now());
    let answer = tokio::task::spawn_blocking(move || {
        // Dropping a canceled request's JoinHandle cannot stop a blocking worker.
        // Its own clone keeps the mounted view leased until this read ends.
        let _reading = reading;
        // Held by this blocking task now: its own reads of the project (a tool it starts) are granted beside it.
        let _here = _reading.share();
        read.require_view()?;
        read_model(&reading_api, &read, rev, heard, prev.as_deref(), true)
    }).await;
    let model = Arc::new(answer.map_err(|why| Error::new(Kind::Internal, "project_read", why.to_string()))??);
    let read_ms = began.elapsed().as_secs_f64() * 1000.0;
    if wait_ms + read_ms >= 5.0 {
        info!(phase = "project_read", wait_ms, read_ms);
    }
    project.require_view()?;
    // Measurements from older builds lack display geometry or corrected audio timing.
    // Refresh them after the first read so an existing project needn't wait to open.
    if model.lock.files.values().any(|file| file.here && match file.field() {
        "video" => file.fps > 0.0 && file.display_aspect.is_none(),
        "audio" => file.duration_ms > 0 && !file.audio_measured,
        _ => false,
    }) {
        super::measure_soon(api, project);
    }
    *held = Some(model.clone());
    Ok(model)
}

/// `learns`: whether what its installed packages declare is looked up first, and the project read once more if there's anything new.
fn read_model(api: &Arc<Api>, project: &Project, rev: String, heard: u64, prev: Option<&Model>, learns: bool) -> Result<Model, Error> {
    let folder = &project.folder;
    // From before it's read: a draft written meanwhile is later.
    let read_at = draft_takes::rev();
    let revs = project.draft_revs.lock().expect("drafts lock").clone();
    // All of one revision: a take that lands meanwhile is in none of it.
    let super::folder::NodeSnapshot { written, heads, seq, lock, walk, .. } = folder.node_snapshot()?;
    let lock = Lock { pending: walk.pending.clone(), walk: walk.walk.clone(), ..Lock::clone(&lock) };
    let etags: HashMap<String, String> = written.boxes.iter().map(|held| (name_key(&held.name), held.etag())).collect();
    let box_ids: HashMap<String, String> = written.boxes.iter().map(|held| (name_key(&held.name), held.id.clone())).collect();
    let ids: HashMap<String, String> = written.boxes.iter().map(|held| (name_key(&held.name), unseen::id_of(held))).collect();
    let doc = Doc::of(folder, &written, &lock)?;
    if learns && super::workflows::learns(api, folder, &doc) {
        return read_model(api, project, rev, heard, prev, false);
    }
    let heads = (*heads).clone();
    let stand = doc.stand(&lock);
    let mut warnings = Vec::from_iter(folder.unread_said(&lock)?);
    warnings.extend(doc.warnings.iter().cloned());
    warnings.extend(folder.crdt_conflicts()?.into_iter().map(api::calcifer::project::Warning::of_project));
    warnings.extend(doc.said_of_known(&lock));
    let known = known_packages(api, &doc, &folder.dir);
    warnings.extend(unmade(&doc, &known, &lock));
    for (i, standing) in stand.iter().enumerate() {
        let held = lock.asset(&doc.assets[i].name);
        let made = standing.version().and_then(|number| held?.version(number));
        warnings.extend(made.into_iter().flat_map(|made| made.warnings.iter().map(|message| api::calcifer::project::Warning::of(&doc.assets[i].name, message.clone()))));
    }
    warnings.dedup();
    let mut missing = vec![];
    let reading = Reading { doc: &doc, folder, lock: &lock, stand: &stand, known: &known };
    // Reuse unchanged asset rows from the previous cached Model so single-asset updates
    // (take landings, prompt edits) don't re-run binder/needs/row assembly for every untouched box.
    let reuse = prev.filter(|prev| {
        prev.heard == heard
            && prev.doc.assets.len() == doc.assets.len()
            && prev.lock.reserved == lock.reserved
            && prev.lock.makes == lock.makes
            && prev.lock.workflows == lock.workflows
            && prev.doc.assets.iter().zip(doc.assets.iter()).all(|(a, b)| a.name == b.name)
    });
    let changed_assets: Vec<bool> = match reuse {
        Some(prev) => {
            let changed_files: std::collections::HashSet<&str> = lock
                .files
                .iter()
                .filter(|(k, v)| prev.lock.files.get(k.as_str()) != Some(*v))
                .map(|(k, _)| k.as_str())
                .chain(prev.lock.files.keys().filter(|k| !lock.files.contains_key(k.as_str())).map(String::as_str))
                .collect();
            (0..doc.assets.len())
                .map(|i| {
                    if doc.tool(i) == Some(Tool::Cut)
                        || prev.doc.assets[i] != doc.assets[i]
                        || prev.stand[i] != stand[i]
                        || prev.lock.asset(&doc.assets[i].name) != lock.asset(&doc.assets[i].name)
                        || prev.rows[i].etag.as_deref() != etags.get(&name_key(&doc.assets[i].name)).map(String::as_str)
                        || prev.rows[i].id != box_ids.get(&name_key(&doc.assets[i].name)).map(String::as_str).unwrap_or("")
                        || lock.asset(&doc.assets[i].name).is_some_and(|held| held.versions.iter().any(|v| !v.clips.is_empty()))
                    {
                        return true;
                    }
                    if changed_files.is_empty() {
                        return false;
                    }
                    let stand_hit = stand[i]
                        .files
                        .as_ref()
                        .is_some_and(|files| files.values().any(|sha| changed_files.contains(sha.as_str())))
                        || stand[i]
                            .reads
                            .iter()
                            .any(|read| read.files.values().any(|sha| changed_files.contains(sha.as_str())));
                    let versions_hit = lock.asset(&doc.assets[i].name).is_some_and(|held| {
                        held.on_record()
                            .any(|v| v.files.values().any(|sha| changed_files.contains(sha.as_str())))
                    });
                    stand_hit || versions_hit
                })
                .collect()
        }
        None => vec![],
    };
    let directed = folder.director_boxes()?;
    let (mut rows, broken): (Vec<Row>, Vec<Vec<Broken>>) = (0..doc.assets.len())
        .map(|i| {
            let (mut row, broken) = if let Some(prev) = reuse
                && !changed_assets[i]
                && !doc.upstream[i].iter().any(|&u| changed_assets[u])
                && !doc.assets[i].reads.iter().any(|r| changed_assets[r.asset])
                && !doc.assets[i].inlined.iter().any(|&u| changed_assets[u])
            {
                (prev.rows[i].clone(), prev.broken[i].clone())
            } else {
                let (mut row, broken) = row(&reading, i);
                if row.id.is_empty() {
                    row.id = box_ids.get(&name_key(&row.name)).cloned().unwrap_or_default();
                }
                row.etag = etags.get(&name_key(&row.name)).cloned();
                (row, broken)
            };
            row.assistant = row.id == super::assistant::ID;
            row.full = super::vlm_routes::full_text(api, &doc, i, &stand);
            row.director = directed.contains(&row.id).then_some(DirectorNow::Begun);
            if stand[i].state == Stand::Missing && doc.makes(i) {
                missing.push(row.name.clone());
            }
            (row, broken)
        })
        .unzip();
    let boxes: HashMap<&str, &Boxed> = written.boxes.iter().map(|held| (held.id.as_str(), held)).collect();
    let was: HashMap<&str, &Drafts> = prev.into_iter().flat_map(|prev| &prev.rows).filter_map(|row| Some((row.id.as_str(), row.drafts.as_ref()?))).collect();
    for row in &mut rows {
        let Some(held) = boxes.get(row.id.as_str()) else { continue };
        row.drafts = draft_takes::row(held, was.get(row.id.as_str()).copied(), revs.get(&unseen::id_of(held)).copied(), read_at);
    }
    let cuts = cuts_of(&doc, folder, &lock, &stand);
    let gone = folder.gone(&lock, lock.assets.values().flat_map(super::folder::Asset::seen))?;
    let absent = lock.files.values().filter(|file| folder.missing(file) && !gone.contains(&file.sha256)).count() as u64;
    let orphans = orphans(&doc, folder, &lock);
    let kept = kept_files(&doc, &lock);
    let run_files = lock.runs.iter().filter(|row| !kept.contains(&row.sha256)).count() as u64;
    let next = next_steps(&orphans, absent, !missing.is_empty());
    let failed: std::collections::BTreeSet<&str> = rows.iter().filter_map(|row| Some(row.failure.as_ref()?.message.as_str())).collect();
    warnings.retain(|warning| !failed.contains(warning.message.as_str()));
    let notes = rows.iter().flat_map(|row| row.unused.iter().map(|unused| api::calcifer::project::Warning::of(&row.name, unused.line(&row.name)))).collect();
    let head = ProjectState { covered: None, id: project.id.clone(), code: project.code.clone(), key: project.key(), path: folder.dir.clone(), assets: vec![], heads, seq, queue: vec![], missing, orphans, busy: false, absent, deleted_files: gone.into_iter().collect(), run_files, cuts, warnings, notes, next, board: None, unsent: vec![], machines: vec![], appearance: None };
    Ok(Model { rev, heard, doc, lock, head, rows, broken, stand, ids })
}

fn cuts_of(doc: &Doc, folder: &Folder, lock: &Lock, stand: &[Standing]) -> Vec<Cut> {
    (0..doc.assets.len()).filter(|&i| doc.tool(i) == Some(Tool::Cut)).map(|i| cut_row(doc, folder, lock, stand, i)).collect()
}

/// The rewrite that's made of what `row`'s box says: its open draft's, else that of its own words.
fn enhancing_in<'a>(row: &Row, going: &'a Going, ids: &HashMap<String, String>) -> Option<&'a EnhancingNow> {
    let id = ids.get(&name_key(&row.name))?;
    let open = row.drafts.as_ref().and_then(|drafts| drafts.takes.iter().find(|draft| draft.active));
    open.and_then(|open| going.enhancing.get(&super::draft_takes::slot_of(id, &open.id))).or_else(|| going.enhancing.get(id))
}

/// A row with what's going this moment on it, and what of it this person hasn't looked at. A render moves in the walk's file, which this is
/// never read again for.
fn overlaid(row: &mut Row, broken: &[Broken], key: &str, going: &Going, ids: &HashMap<String, String>, unseen: &Unseen) {
    row.unseen = unseen_in(row, ids.get(&name_key(&row.name)).and_then(|id| unseen.get(id)));
    row.work = going.work.get(&name_key(&row.name)).cloned().unwrap_or_default();
    row.sums = going.sums.get(&name_key(&row.name)).cloned().unwrap_or_default();
    row.messages = ids.get(&name_key(&row.name)).and_then(|id| going.messages.get(id)).cloned().unwrap_or_default();
    row.enhancing = enhancing_in(row, going, ids).cloned();
    row.rendering = going.rendering.get(&row.name).copied();
    if let Some(refused) = refused_now(broken, going) {
        row.runs.get_or_insert_default().refused = Some(refused);
    }
    if going.asks.contains(&row.id) {
        row.director = Some(DirectorNow::Asks);
    }
    if row.rendering.is_some() {
        row.standing = RowStanding::Making;
    }
    // Sent and its run not numbered yet, as while it binds, installs or fetches weights, it's being made all the same (cl-945).
    if let Some(takes) = going.takes.get(&name_key(&row.name)) {
        let (upscales, takes): (Vec<TakeNow>, Vec<TakeNow>) = takes.iter().cloned().partition(|take| take.upscale_of.is_some());
        for take in &mut row.prefixes {
            take.upscaling = upscales.iter().filter(|upscale| upscale.upscale_of.as_ref() == Some(&take.id)).cloned().collect();
        }
        row.takes.clone_from(&takes);
        if takes.iter().any(|take| !take.queued) {
            row.standing = RowStanding::Making;
        }
    }
    if let Some(runs) = going.making.get(&name_key(&row.name)) {
        row.making.clone_from(runs);
        row.standing = RowStanding::Making;
        row.failure = None;
        row.status = match runs.as_slice() {
            [run] => format!("rendering (run {})", ::api::calcifer::project::run_label(key, *run)),
            runs => format!("rendering (runs {})", runs.iter().map(|run| ::api::calcifer::project::run_label(key, *run)).collect::<Vec<_>>().join(", ")),
        };
    }
}

impl Model {
    /// `GET /v1/projects/{id}`, with or without its assets.
    pub(super) fn state(&self, project: &Project, assets: bool) -> ProjectState {
        let mut state = self.head.clone();
        // As it is this moment: it moves no revision, so the model worked out once per revision can't hold it (cl-837).
        let unsaid = project.unsaid.lock().expect("unsaid lock").as_deref().map(super::lock_unsaid);
        let refused = project.folder.refusal().map(|error| format!("{} {}", error.message, error.remedy.as_deref().unwrap_or_default()));
        if let Some(why) = unsaid.or(refused).or_else(|| project.folder.unsaved().map(|why| super::not_saved(&why))) {
            state.warnings.insert(0, api::calcifer::project::Warning::of_project(why));
        }
        state.busy = *project.walking.lock().expect("walking lock");
        state.key = project.key();
        match project.folder.machines() {
            Ok(machines) => state.machines = machines,
            Err(e) => state.warnings.insert(0, api::calcifer::project::Warning::of_project(e.into_message())),
        }
        state.board = board_of(project);
        let walk = project.folder.walk_now().unwrap_or_default();
        state.queue = queue(project, &walk);
        // A film at the root is a person's as much as ours, and no revision of the project's files says it moved.
        state.cuts = cuts_of(&self.doc, &project.folder, &self.lock, &self.stand);
        if assets {
            let going = Going::now(project, &walk);
            let unseen = project.unseen.lock().expect("unseen lock");
            state.assets = self.rows.clone();
            let key = project.key();
            state.assets.iter_mut().zip(&self.broken).for_each(|(row, broken)| overlaid(row, broken, &key, &going, &self.ids, &unseen));
        }
        state
    }

    /// Asset `i` of the doc, as it stands this moment.
    /// The project document's heads it was read at.
    pub(super) fn heads(&self) -> Vec<String> {
        self.head.heads.clone()
    }

    pub(super) fn seq(&self) -> u64 {
        self.head.seq
    }

    pub(super) fn row(&self, project: &Project, i: usize) -> Row {
        self.rows_of(project, &[i]).remove(0)
    }

    /// Assets `is` of the doc, as they stand this moment, read together.
    pub(super) fn rows_of(&self, project: &Project, is: &[usize]) -> Vec<Row> {
        let walk = project.folder.walk_now().unwrap_or_default();
        let (key, going, unseen) = (project.key(), Going::now(project, &walk), project.unseen.lock().expect("unseen lock"));
        is.iter().map(|&i| {
            let mut row = self.rows[i].clone();
            overlaid(&mut row, &self.broken[i], &key, &going, &self.ids, &unseen);
            row
        }).collect()
    }
}

/// `project.changed`, for the project in `dir`: what changed since streams were last told, by asset (with rows inline, cl-1142/cl-1360);
/// `project.gone` once its folder is. Anything it can't say by asset, as a file that doesn't read, it says as `whole: true`.
pub(crate) async fn told(api: &Arc<Api>, id: String, dir: &Path, settled: bool) -> StreamEvent {
    let rev = match settled {
        // A new text, though neither file changed, so a client that keeps the last hears it.
        true => format!("{}+{}", revision(dir), crate::store::now_ms()),
        false => revision(dir),
    };
    // Its folder gone, that's all there is to tell: nothing of it reads (cl-980).
    if let Some(path) = super::gone(api, &id) {
        return StreamEvent::ProjectGone { id, path: path.to_string_lossy().into_owned() };
    }
    let project = api.projects.open_now(&id);
    let whole = |id, rev| StreamEvent::ProjectChanged {
        id,
        rev,
        cursor: None,
        assets: None,
        rows: None,
        heads: vec![],
        seq: None,
        gone: vec![],
        head: false,
        state: None,
        canvas: None,
        canvas_seq: None,
        runs: vec![],
        thumbs: vec![],
        whole: true,
    };
    let Some(project) = project else { return whole(id, rev) };
    let Ok(model) = of(api, &project).await else {
        *project.told.lock().expect("told lock") = None;
        return whole(id, rev);
    };
    let now = Told::now(&project, model);
    let was = project.told.lock().expect("told lock").replace(now.clone());
    let Some(was) = was else { return whole(id, rev) };
    let (assets, gone) = changed(&was, &now);
    let (from, to) = (&was.model.head, &now.model.head);
    // Told with no file moved, it's what the head says that moved, even if it went there and back since the last telling and a reader saw it there.
    let head = settled || was.busy != now.busy || was.queue != now.queue || (&from.missing, &from.orphans, &from.absent, &from.deleted_files, &from.run_files, &from.cuts, &from.warnings, &from.notes, &from.next) != (&to.missing, &to.orphans, &to.absent, &to.deleted_files, &to.run_files, &to.cuts, &to.warnings, &to.notes, &to.next);
    if assets.len() + gone.len() > MOST_TOLD {
        return whole(id, rev);
    }
    let indices: Vec<usize> = assets
        .iter()
        .filter_map(|name| now.model.doc.find(name))
        .collect();
    let rows = now.model.rows_of(&project, &indices);
    let (heads, seq) = (now.model.heads(), Some(now.model.seq()));
    let state = head.then(|| {
        let mut s = now.model.state(&project, false);
        s.machines = super::chosen(api, &project.folder).unwrap_or_default();
        s.appearance = project.folder.appearance();
        s.unsent = project.unsent.lock().expect("unsent lock").clone();
        Box::new(s)
    });
    StreamEvent::ProjectChanged {
        id,
        rev,
        cursor: None,
        assets: Some(assets),
        rows: Some(rows),
        heads,
        seq,
        gone,
        head,
        state,
        canvas: None,
        canvas_seq: None,
        runs: vec![],
        thumbs: vec![],
        whole: false,
    }
}

/// Builds a single replay `project.changed` event for `id` covering all assets, tombstones, head,
/// canvas rows, runs, and thumbs that changed since the client's cursor (cl-1360).
#[allow(clippy::too_many_arguments)]
pub(crate) async fn replay_event(
    api: &Arc<Api>,
    id: &str,
    asset_names: Vec<String>,
    gone: Vec<String>,
    head: bool,
    canvas: Option<(u64, BTreeMap<String, Option<api::calcifer::project::Card>>)>,
    runs: Vec<api::calcifer::Run>,
    thumbs: Vec<String>,
    cursor: api::calcifer::ProjectEventCursor,
) -> StreamEvent {
    let whole_event = || StreamEvent::ProjectChanged {
        id: id.to_owned(),
        rev: String::new(),
        assets: None,
        rows: None,
        heads: vec![],
        seq: None,
        gone: vec![],
        head: false,
        state: None,
        canvas: None,
        canvas_seq: None,
        runs: vec![],
        thumbs: vec![],
        whole: true,
        cursor: Some(cursor.clone()),
    };
    if asset_names.len() + gone.len() > MOST_TOLD {
        return whole_event();
    }
    let Some(project) = api.projects.open_now(id) else {
        return whole_event();
    };
    let Ok(model) = of(api, &project).await else {
        return whole_event();
    };
    let mut found_indices = Vec::with_capacity(asset_names.len());
    let mut kept_names = Vec::with_capacity(asset_names.len());
    for name in asset_names {
        if let Some(i) = model.doc.find(&name) {
            found_indices.push(i);
            kept_names.push(name);
        }
    }
    let rows = model.rows_of(&project, &found_indices);
    let (heads, seq) = (model.heads(), Some(model.seq()));
    let state = head.then(|| {
        let mut s = model.state(&project, false);
        s.machines = super::chosen(api, &project.folder).unwrap_or_default();
        s.appearance = project.folder.appearance();
        s.unsent = project.unsent.lock().expect("unsent lock").clone();
        s.covered = Some(cursor.clone());
        Box::new(s)
    });
    let (canvas_seq, canvas_cards) = match canvas {
        Some((seq, cards)) if !cards.is_empty() => (Some(seq), Some(cards)),
        _ => (None, None),
    };
    StreamEvent::ProjectChanged {
        id: id.to_owned(),
        rev: model.rev.clone(),
        assets: Some(kept_names),
        rows: Some(rows),
        heads,
        seq,
        gone,
        head,
        state,
        canvas: canvas_cards,
        canvas_seq,
        runs,
        thumbs,
        whole: false,
        cursor: Some(cursor),
    }
}

/// No one's listening to `id`: whoever next does reads it whole.
pub(crate) fn forget(api: &Arc<Api>, id: &str) {
    if let Some(project) = api.projects.open_now(id) {
        *project.told.lock().expect("told lock") = None;
    }
}

/// The assets whose row is another now, and those gone. It takes what each costs to compare, once per change, whatever a client then reads.
fn changed(was: &Told, now: &Told) -> (Vec<String>, Vec<String>) {
    let before: HashMap<&str, &Row> = was.model.rows.iter().map(|row| (row.name.as_str(), row)).collect();
    let after: std::collections::HashSet<&str> = now.model.rows.iter().map(|row| row.name.as_str()).collect();
    let moved = |row: &&Row| before.get(row.name.as_str()).is_none_or(|old| old != row) || !was.going.same(&now.going, &row.name)
        || before.get(row.name.as_str()).is_some_and(|old| was.unseen_of(old) != now.unseen_of(row) || was.messages_of(old) != now.messages_of(row) || was.enhancing_of(old) != now.enhancing_of(row) || was.going.asks.contains(&old.id) != now.going.asks.contains(&row.id));
    let refused: HashMap<&str, Option<String>> = was.model.rows.iter().zip(&was.model.broken).map(|(row, broken)| (row.name.as_str(), refused_now(broken, &was.going))).collect();
    let assets = now.model.rows.iter().zip(&now.model.broken)
        .filter(|(row, broken)| moved(row) || refused.get(row.name.as_str()).is_some_and(|was| *was != refused_now(broken, &now.going)))
        .map(|(row, _)| row.name.clone()).collect();
    let gone = was.model.rows.iter().filter(|row| !after.contains(row.name.as_str())).map(|row| row.name.clone()).collect();
    (assets, gone)
}
