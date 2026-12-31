//! Where a job goes (cl-816, Paul 11-07): its machine owns its GPU width, and Calcifer only sends it where it finishes soonest. Calcifer
//! quotes every machine itself (cl-967, Paul 11-12) from the Status it pushes (`Picture`), with the estimator the machine packs its own
//! queue by (`api::estimate::quote`): the jobs a machine may take packed with its queue as if all were sent there now; each job goes to
//! the soonest finish of those that can run it at all, on a tie one measured before one not and a rental before this computer (Paul,
//! 11-05). A machine whose finish is unknown (nothing measured times it there) never competes with one whose finish is known; with no
//! machine known, the one that starts soonest (cl-1279, 11-19). Only a machine on this cozy's minor is quoted (`Machines::current`). A
//! quote reserves nothing: two clients that pick one machine are settled by its queue. This computer's `local`, which stops after 15 idle minutes, starts to be quoted, so its finish counts
//! its start (cl-894). A rental on its way is quoted as it will picture itself once it serves (`coming`, cl-915): a job may wait for one
//! that finishes it sooner than any machine up now.
use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, LazyLock, Mutex},
};

use api::{
    room,
    calcifer::{MachineEstimate, On, project::{Asks, Budget, Removable}},
    canonical_prompt::EnhancerMode,
    error::{Error, Kind},
    estimate::References,
    hub::cards,
    machine::{self as v1, Basis, JobSize},
};

use crate::{
    api::Api,
    store::now_ms,
    update::{rc_version, same_minor},
};

/// Within this share of the soonest finish (or a second), two machines finish together.
const TIE: f64 = 0.02;

/// What is being placed by [`candidates`]: its project (if any), any explicitly named `--on`
/// targets, and whether it falls back from them (`fallback`: never an unnamed peer).
#[derive(Clone, Debug, Default)]
pub(crate) struct Work<'a> {
    pub project: Option<&'a str>,
    pub named: &'a [On],
    pub fallback: bool,
}

impl<'a> Work<'a> {
    pub(crate) fn for_project(project: Option<&'a str>) -> Self {
        Self {
            project,
            ..Default::default()
        }
    }

    pub(crate) fn named(project: Option<&'a str>, named: &'a [On]) -> Self {
        Self {
            project,
            named,
            ..Default::default()
        }
    }

    pub(crate) fn fallback(project: Option<&'a str>) -> Self {
        Self {
            project,
            fallback: true,
            ..Default::default()
        }
    }
}

/// The single authoritative candidate set produced by [`candidates`], carrying any warnings
/// emitted when a named or pinned machine was skipped for an encrypted project.
#[derive(Clone, Debug)]
pub(crate) struct Candidates {
    pub encrypted: bool,
    pub machines: Vec<On>,
    pub warnings: Vec<String>,
}

/// Proof token that a target machine was vetted by [`placement`] for a project's encryption
/// policy. Its inner constructor is private to `placement`, so `private_io::execution_link`
/// cannot be reached for new project work without passing through the single rule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Placed {
    machine: String,
}

impl Placed {
    pub(crate) fn machine(&self) -> &str {
        &self.machine
    }
}

/// Warning line emitted when a peer machine is skipped for an encrypted project.
pub(crate) fn encrypted_peer_warning(peer_name: &str) -> String {
    format!("{peer_name} is someone else's computer, so this encrypted project's work stays on yours.")
}

/// Refusal emitted when an encrypted project names/pins only peer(s) and no machine of the
/// user's own can run the work.
fn encrypted_peer_refusal(skipped: &[String]) -> Error {
    let names = skipped.join(", ");
    Error::new(
        Kind::Forbidden,
        "encrypted_project_peer_forbidden",
        format!(
            "{names} is someone else's computer, so this encrypted project's work stays on yours — no machine of yours is available right now; run it on a new rental with `--on new:<card>`."
        ),
    )
    .next("cozy run … --on new:<card>")
    .next("cozy machine rent")
}

/// Why no work of an encrypted project goes to machine `row`, and what to do. A machine that isn't its owner's own computer keeps such a
/// project's files only in memory, and that may leave it, or its Cozy is too old to say. None: it stays there, or nobody knows yet.
pub(crate) fn may_leave_ram(row: &crate::store::MachineRow, frame: &v1::StatusFrame) -> Option<(String, String)> {
    let rental = row.kind == api::calcifer::MachineKind::Rental && frame.node.phase == v1::NodePhase::Ready;
    if frame.files_memory_bytes.is_none() && !rental { return None; }
    match frame.swap {
        Some(swap) if swap.stays_in_ram() => None,
        Some(_) => Some(("may write its memory to its disk".into(), "End it and rent another, or use it for other projects.".into())),
        None => Some(("runs an older Cozy, which can't say whether its memory stays off its disk".into(), format!("Update it with `cozy machine update {}`.", row.name))),
    }
}

/// Refusal of an encrypted project's work whose person named only machines it doesn't go to: `why`, each of them, and `others`, the
/// person's own machines that could take it. It never goes there unasked.
fn named_refusal(peers: bool, why: &[String], others: &[On]) -> Error {
    let (kind, code) = if peers { (Kind::Forbidden, "encrypted_project_peer_forbidden") } else { (Kind::Unavailable, "machine_swaps") };
    let names: Vec<String> = others.iter().map(ToString::to_string).collect();
    let refused = Error::new(kind, code, why.join(" "))
        .remedy(format!("Nothing was sent. Run it on {} instead, or on a new machine with `--on new:<card>`.", names.join(" or ")));
    names.iter().take(2).fold(refused, |refused, name| refused.next(format!("… --on {name}")))
}

/// Refusal when `why`, each of the machines that could take an encrypted project's work is one whose memory may leave it.
fn swaps_refusal(why: &[String]) -> Error {
    Error::new(Kind::Unavailable, "machine_swaps", why.join(" ")).remedy("Rent another machine with `--on new:<card>`.").next("cozy machine rent")
}

/// Verifies that `machine` is allowed to run new work for the project at `project_root`, yielding
/// a [`Placed`] token required by `private_io::execution_link` and `ComputeMachine::submit_batch`.
/// Refuses `Trust::Peer` for encrypted projects (and fails closed if the store cannot be read).
pub(crate) fn verify_project_machine(
    store: &crate::store::Store,
    project_id: &str,
    project_root: &std::path::Path,
    machine: &str,
) -> Result<Placed, Error> {
    if project_id.is_empty() || !project_root.is_absolute() {
        return Err(Error::new(
            Kind::Conflict,
            "private_storage_unavailable",
            "This project isn't open right now. Open it, then try again.",
        ));
    }
    let logical = crate::project::vault::logical(project_root);
    if crate::project::vault::encrypted(&logical) {
        let trusted_own = match store.machine(machine) {
            Ok(Some(row)) => !row.trust.is_peer(),
            Ok(None) => true,
            Err(_) => false,
        };
        if !trusted_own {
            return Err(encrypted_peer_refusal(&[machine.to_owned()]));
        }
    }
    Ok(Placed {
        machine: machine.to_owned(),
    })
}

/// Mints a [`Placed`] token for non-project maintenance runs (no project encryption policy applies).
pub(crate) fn verify_maintenance_machine(machine: &str) -> Placed {
    Placed {
        machine: machine.to_owned(),
    }
}

/// The ONE producer of candidate machine sets for every placement path (runs, renders,
/// fallback, queue, Responses, auto-BiRefNet, prefetch, VLM asks).
///
/// Order:
/// 1. Account's live machines (skipping migrated peers that still need pairing).
/// 2. Encrypted-project rule: if `work.project` is encrypted, `Trust::Peer` machines are
///    never eligible (whatever their tier — `vault_peer` holds ciphertext only, never plaintext).
///    Fails closed (returns an error) if `work.project` cannot be resolved. Nor is a machine whose memory can go to a disk (`may_leave_ram`).
/// 3. Named (`work.named`) or project-pinned (`project::machines_of`) machines, the pinned ones without those that are gone
///    (`Machines::gone`): if a peer, or one whose memory may leave it, is
///    named or pinned for an encrypted project, it is skipped with one warning; if nothing remains, named ones are refused, saying
///    what else could take it, and pinned ones fall back to the user's own machines (or refuse, when none can run).
/// 4. Fallback (`work.fallback`): never includes a peer it didn't name (`cl-1066`).
pub(crate) fn candidates(api: &Arc<Api>, work: &Work<'_>) -> Result<Candidates, Error> {
    let encrypted = match work.project {
        Some(named) => {
            let root = crate::project::named(api, named)?;
            crate::project::vault::encrypted(&root)
        }
        None => false,
    };
    let here = platform::Os::CURRENT.local_inference();
    let store = api.calcifer.store();
    let rows = store.live_machines().unwrap_or_default();
    let eligible: Vec<(&crate::store::MachineRow, api::calcifer::Machine)> = rows
        .iter()
        .filter(|row| {
            row.state != api::calcifer::MachineState::Ended
                && (here || row.kind != api::calcifer::MachineKind::Local)
                && !api.machines.peer_needs_pairing(row)
        })
        .filter_map(|row| api.machines.picture(row).ok().map(|m| (row, m)))
        .collect();
    let left_out: std::collections::BTreeMap<&str, String> = eligible
        .iter()
        .filter(|(row, _)| encrypted && !row.trust.is_peer())
        .filter_map(|(row, _)| {
            let (why, what) = may_leave_ram(row, &api.machines.frame(&row.name)?)?;
            Some((row.name.as_str(), format!("{} {why}, so an encrypted project's work doesn't go there. {what}", row.name)))
        })
        .collect();
    let own_rows: Vec<api::calcifer::Machine> = eligible
        .iter()
        .filter(|(row, _)| !row.trust.is_peer() && !left_out.contains_key(row.name.as_str()))
        .map(|(_, m)| m.clone())
        .collect();
    let own_pool = api::calcifer::render_set(&own_rows);
    let usable_own_pool: Vec<On> = own_pool
        .iter()
        .filter(|on| !on.is_local() || here)
        .cloned()
        .collect();
    let full_pool = if encrypted || work.fallback {
        own_pool.clone()
    } else {
        let all: Vec<api::calcifer::Machine> = eligible.into_iter().map(|(_, m)| m).collect();
        api::calcifer::render_set(&all)
    };

    let normalize = |list: &[On]| -> Vec<On> {
        list.iter()
            .map(|on| match on {
                On::Machine(name) => On::Machine(api.calcifer.machine_name_now(name)),
                other => other.clone(),
            })
            .collect()
    };

    let requested: Vec<On> = if work.fallback {
        vec![]
    } else if !work.named.is_empty() {
        normalize(work.named)
    } else if let Some(project) = work.project {
        let pinned: Vec<On> = crate::project::pinned_machines(api, project)?.into_iter().map(On::Machine).collect();
        // One that is ending still answers, so it would be quoted and picked, but it takes no new run (cl-1578).
        let mut live = normalize(&pinned);
        live.retain(|on| !matches!(on, On::Machine(name) if api.machines.gone(name).is_some()));
        if live.is_empty() && !pinned.is_empty() {
            // Every pinned machine is gone: fall back to own pool (never an unnamed peer, cl-1066).
            return Ok(Candidates {
                machines: usable_own_pool,
                warnings: vec!["No machine this project chose is there any more, so this goes to another of yours.".into()],
                encrypted,
            });
        }
        live
    } else {
        vec![]
    };

    let mut warnings = Vec::new();
    let machines = if requested.is_empty() {
        // Said if this computer is all that's left and has no GPU: the machine a person pays for has one.
        if full_pool.iter().all(On::is_local) && api.machines.frame("local").is_none_or(|frame| frame.gpus.is_empty()) {
            warnings.extend(left_out.into_values());
        }
        if full_pool.is_empty() && !warnings.is_empty() {
            return Err(swaps_refusal(&warnings));
        }
        full_pool
    } else if encrypted {
        let mut kept = Vec::with_capacity(requested.len());
        let mut skipped = Vec::new();
        for on in requested {
            match &on {
                On::Machine(name)
                    if store
                        .machine(name)
                        .map_or(true, |row| row.is_some_and(|row| row.trust.is_peer())) =>
                {
                    if !skipped.iter().any(|s| s == name) {
                        skipped.push(name.clone());
                        warnings.push(encrypted_peer_warning(name));
                    }
                }
                On::Machine(name) if left_out.contains_key(name.as_str()) => {
                    let why = &left_out[name.as_str()];
                    if !warnings.contains(why) { warnings.push(why.clone()); }
                }
                _ => kept.push(on),
            }
        }
        if kept.is_empty() {
            if usable_own_pool.is_empty() {
                return Err(if skipped.is_empty() { swaps_refusal(&warnings) } else { encrypted_peer_refusal(&skipped) });
            }
            // A machine named with `--on` is binding; the project's own choice is a preference, and the warnings say it was passed over.
            if !work.named.is_empty() {
                return Err(named_refusal(!skipped.is_empty(), &warnings, &usable_own_pool));
            }
            usable_own_pool
        } else {
            kept
        }
    } else {
        requested
    };

    Ok(Candidates {
        encrypted,
        machines,
        warnings,
    })
}

/// One job to place.
#[derive(Clone, Debug, Default)]
pub(crate) struct Job {
    pub key: String,
    /// As its run's record names its target, for eta's history: `org/pkg/fn@release`, `local/pkg/fn`.
    pub target: String,
    /// As a machine's estimate names it: `org/pkg/fn@release`, or `sha256:<manifest hex>/fn` for local code.
    pub function: String,
    pub models: Vec<v1::ModelRef>,
    pub size: JobSize,
    /// How many goes it's made in, one after the other, each of `size`; 0 or 1: one.
    pub goes: u32,
    /// The user's GPU count; 0: the machine chooses.
    pub gpus: u32,
    /// About what its files take where a machine keeps them in memory (`api::output_capacity::files`). 0: its project isn't encrypted.
    pub files_bytes: u64,
    /// What a machine that refused it for its disk said it takes there.
    pub disk: Option<v1::DiskNeeds>,
    /// It builds a model on a GPU, itself or a call it makes (`Interface::needs_gpu`): a machine with none takes it only on a time
    /// that stands on something (`api::estimate::quote`).
    pub gpu: bool,
    /// As its run will ask: a question's quote knows that it pauses a render.
    pub priority: v1::Priority,
    /// The machines it may go to.
    pub on: Vec<On>,
    /// Its person named them (`--on`): with none that can take it, it's refused, never sent to another.
    pub named: bool,
    /// Its project's scope: its history (`prior`) and what `local` holds of it (`scoped_picture`) are read in its project alone. None:
    /// no project, or a locked one, read machine-wide only.
    pub scope: Option<crate::private_io::Scope>,
    /// Local code's folder (a packages checkout's, or a project's `./dir`): its `benchmarks.json` is its benchmarks until it's published.
    pub source: Option<std::path::PathBuf>,
    /// Its request as its function's estimate reads it (cl-1286): its size, and its cost on each machine (`formula`). None: no request.
    pub cost: Option<Arc<::needs::Cost>>,
    /// Machines already holding remote artifact inputs referenced by this job (`REMOTE_ARTIFACTS_V1`).
    pub preferred_machines: Vec<String>,
    /// Why its package won't do it (`request_refused`): on every machine, so none is offered (cr-760).
    pub refused: Option<v1::Reason>,
    /// Its prompt's rewrite, once that was refused for want of room (`rewrite_without_room`).
    pub rewrite: Option<Rewrite>,
    /// What divides its words over its `goes`, on its own machine before the first (`goes::DIVIDER`): its name, and the models it reads.
    /// None: it's made in one, or the words are divided already.
    pub divider: Option<Arc<(String, Vec<v1::ModelRef>)>>,
    /// What its render downloads to this computer if nothing of it is there: its own models as the Hub gives them to its GPU, and beside them
    /// what rewrites its prompt or divides its words. Empty: it doesn't go here, nobody was to be asked, or that couldn't be read.
    pub here: Vec<v1::ModelRef>,
}

/// A render's rewrite of its prompt, as its machines are quoted it.
#[derive(Clone, Debug)]
pub(crate) struct Rewrite {
    /// What was to rewrite it then: in Settings that can change while the render waits.
    pub mode: EnhancerMode,
    /// That model's or function's name.
    pub rewriter: String,
    pub job: Arc<Job>,
}

/// When one machine would run one job, on this computer's clock.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Offer {
    pub machine: On,
    pub fits: bool,
    pub refusal: Option<v1::Reason>,
    /// Its disk lacks this much for its weights, after all its store could free (cl-1175): it can't run it there.
    pub short_bytes: u64,
    /// That disk, for one it's short on.
    pub roomless: Option<Arc<Roomless>>,
    pub width: u32,
    /// When it would start and finish there. None: unknown, as its time there is, or that of a run it waits for.
    pub start_at_ms: Option<i64>,
    pub finish_at_ms: Option<i64>,
    pub prepare_ms: u64,
    pub queue_position: u32,
    /// The runs its machine holds now, running or waiting, every client's (and those already sent to one on its way): of machines
    /// that finish it together, the one holding fewest takes it (cl-1224).
    pub load: u32,
    /// Contiguous GPUs in service on this machine (`frame.serving_gpus`).
    pub serving_gpus: u32,
    /// GPU slots currently busy (running + queued + ahead), for multi-GPU load normalization.
    pub busy_gpus: u32,
    pub basis: Basis,
    /// Its time is its function's warm one there (cl-967).
    pub warm: bool,
    /// Its weights' bytes it downloads there first (cl-967).
    pub fetch_bytes: u64,
    /// When it was quoted.
    pub quoted_at_ms: i64,
    /// Its request's size, and its time on one GPU there by its function's own formula (cl-1286).
    pub size: JobSize,
    pub formula_ms: Option<f64>,
    /// When its machine should serve, for one on its way (cl-915); none for one that serves.
    pub ready_at_ms: Option<i64>,
    /// Number of referenced remote artifacts already held on this `REMOTE_ARTIFACTS_V1`-capable machine.
    pub colocation_hits: u32,
}

/// `models` as a person can remove them: least recently used first, and last those Cozy never removes by itself (`api::builtins::stays`).
pub(crate) fn removable<'a>(models: impl Iterator<Item = &'a v1::Model>) -> Vec<Removable> {
    let mut models: Vec<Removable> = models
        .map(|model| Removable { model: model.model.clone(), label: crate::display_label::human_model_label("", &model.model, None), bytes: model.unique_bytes, size: room::bytes(model.unique_bytes), used_ms: model.used_ms })
        .collect();
    models.sort_by_key(|model| (api::builtins::stays(&model.model), model.used_ms, std::cmp::Reverse(model.bytes)));
    // Two of one name go by their repositories': FLUX.3 Klein, and the one it was distilled from.
    let labels: Vec<String> = models.iter().map(|model| model.label.clone()).collect();
    for model in models.iter_mut().filter(|model| labels.iter().filter(|label| **label == model.label).count() > 1) {
        model.label = model.model.rsplit('/').next().unwrap_or(&model.model).to_owned();
    }
    models
}

/// A disk without room for a job's weights: what it holds, and what a person can remove from it (cl-1762).
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Roomless {
    pub total: u64,
    /// Cozy clears old models by itself on a person's own computer, and leaves 50 GB free there.
    pub disk: room::Disk,
    /// The most that models may take there and what they take, where it's that which has no room for them and not the disk.
    pub budget: Option<(u64, u64)>,
    /// What it lacks.
    pub short: u64,
    /// What the job's weights take, and those of what goes before it.
    pub needs: u64,
    /// It would fit but for the downloads under way.
    pub waits: bool,
    /// Least recently used first, and last those Cozy never removes by itself (`api::builtins::stays`).
    pub models: Vec<Removable>,
    /// What each model has that Cozy doesn't clear now, as something uses it.
    pub used: Vec<(String, u64)>,
    /// Those here that aren't offered as the job needs them itself, by their labels.
    pub own: Vec<String>,
    /// The job's prompt rewriter by its name, where it's that which has no room and not a model of its own.
    pub rewriter: Option<String>,
    /// The same rewriter where it's here and not offered (`keeping`): without a rewrite it could be removed.
    pub kept: Option<String>,
    /// What divides the job's words over its goes, where that's among the models it needs (`divided_on`).
    pub divider: Option<String>,
}

impl Roomless {
    /// `frame`'s disk, `short` for a job that reads `reads`, whose own weights take `needs`. None: its machine doesn't say what its disk is
    /// like.
    fn of(frame: &v1::StatusFrame, reads: &[v1::ModelRef], needs: u64, short: u64) -> Option<Roomless> {
        let disk = &api::estimate::disk_for(frame, reads).filter(|disk| disk.reserve_bytes > 0)?;
        let alone = disk.lacks(needs);
        let taken = short.saturating_sub(alone);
        // Its budget is said only once the disk itself has the room.
        let tight = disk.tight_budget();
        let without = (room::KEPT_FREE + needs + taken).saturating_sub(disk.free_bytes + disk.reclaimable_bytes);
        let budget = tight.filter(|_| without == 0).map(|most| (most, (most + disk.reserve_bytes).saturating_sub(disk.free_bytes)));
        let (short, leaves) = if tight.is_some() && budget.is_none() { (without, room::KEPT_FREE) } else { (short, disk.reserve_bytes) };
        let mut held = Roomless {
            total: disk.total_bytes,
            disk: room::Disk { free: disk.free_bytes, clears: disk.reclaimable_bytes, taken, leaves },
            budget, short,
            needs, waits: alone == 0, models: vec![], used: vec![], own: vec![], rewriter: None, kept: None, divider: None,
        };
        if held.never() {
            return Some(held);
        }
        // One that frees less than a twentieth of what's lacking, often only its header, helps nobody; one that's just coming is wanted.
        let coming = |name: &str| frame.activity.iter().any(|one| one.kind == "download" && one.subject.eq_ignore_ascii_case(name));
        let goes = |model: &&v1::Model| model.unique_bytes > short / 20 && !model.model.starts_with("local/") && !coming(&model.model);
        // What makes way within a budget by itself is counted as gone already: removing it helps nobody.
        let helps = |model: &&v1::Model| budget.is_none() || model.checkpoints.iter().all(|held| held.going_bytes == 0);
        held.models = removable(frame.models.iter().filter(goes).filter(helps));
        let going = |model: &v1::Model| model.checkpoints.iter().map(|held| held.going_bytes).sum::<u64>();
        held.used = frame.models.iter().filter(goes).map(|model| (model.model.clone(), model.unique_bytes.saturating_sub(going(model)))).collect();
        held.keep(reads.iter().map(|read| read.model.as_str()));
        Some(held)
    }

    /// `models` aren't offered: the job needs them itself.
    fn keep<'a>(&mut self, models: impl Iterator<Item = &'a str>) {
        for name in models {
            if let Some(at) = self.models.iter().position(|model| model.model.eq_ignore_ascii_case(name)) {
                self.own.push(self.models.remove(at).label);
            }
        }
    }

    /// Whether the room comes by itself: other downloads take it now, or models that Cozy clears `here` once nothing uses them, but for those
    /// `waited_for`, which others without room read. `clears`: Cozy clears there what was used lately.
    pub(crate) fn comes(&self, here: bool, clears: bool, waited_for: &HashSet<&String>) -> bool {
        let goes = |name: &String| self.models.iter().any(|model| model.model == *name) && !(here && api::builtins::stays(name)) && !waited_for.contains(name);
        self.waits || clears && self.used.iter().filter(|(name, _)| goes(name)).map(|(_, bytes)| bytes).sum::<u64>() >= self.short
    }

    /// The budget that would have the room.
    pub(crate) fn raises(&self) -> Option<Budget> {
        self.budget.filter(|_| !self.waits).map(|(most, take)| room::budget(most + self.short, 0, self.disk.free, take))
    }

    /// The rewriter that sending the prompt as it was written would do without: it has no room, or it's all that's left to remove.
    pub(crate) fn spared(&self) -> Option<String> {
        self.rewriter.clone().or_else(|| self.kept.clone().filter(|_| self.models.is_empty() && !self.never()))
    }

    /// Even empty it couldn't hold them.
    pub(crate) fn never(&self) -> bool {
        self.budget.is_none() && self.total < self.disk.leaves.saturating_add(self.needs)
    }
}

/// The code of a job whose machine's disk has no room for its models.
const DISK_FULL: &str = "machine_disk_full";

impl Offer {
    /// Its machine has no GPU, or none that Cozy can use, and nothing measured says its job runs without one (`api::estimate::NO_GPU`,
    /// cl-1279).
    pub(crate) fn no_gpu(&self) -> bool {
        self.gpu_unusable() || self.refusal.as_ref().is_some_and(|reason| reason.code == api::estimate::NO_GPU)
    }

    /// Its machine has a GPU that Cozy can't use, as with too old a driver (`api::estimate::GPU_UNUSABLE`).
    pub(crate) fn gpu_unusable(&self) -> bool {
        self.refusal.as_ref().is_some_and(|reason| reason.code == api::estimate::GPU_UNUSABLE)
    }

    /// Its machine has fewer GPUs in service than explicitly requested (`api::estimate::INSUFFICIENT_GPUS`).
    pub(crate) fn insufficient_gpus(&self) -> bool {
        self.refusal.as_ref().is_some_and(|reason| reason.code == api::estimate::INSUFFICIENT_GPUS)
    }

    /// Its project is encrypted, and its machine has too little memory for its files (`api::estimate::MEMORY_SMALL`, cl-1585).
    pub(crate) fn memory_small(&self) -> bool {
        self.refusal.as_ref().is_some_and(|reason| reason.code == api::estimate::MEMORY_SMALL)
    }

    /// Its machine can't run it, by what that machine has (cl-1279, Paul 11-18: "why are you trying to place jobs on a machine that
    /// cannot run them?"): no room on its disk for its weights (cl-1175), no GPU, fewer GPUs than requested, or too little memory for
    /// its files. Nothing of it is ever sent there.
    pub(crate) fn unable(&self) -> bool {
        self.short_bytes > 0 || self.no_gpu() || self.insufficient_gpus() || self.memory_small()
    }

    /// The code of a refusal that says `unable_line`.
    pub(crate) fn unable_code(&self) -> &'static str {
        match () {
            _ if self.gpu_unusable() => "machine_gpu_unusable",
            _ if self.no_gpu() => "machine_no_gpu",
            _ if self.insufficient_gpus() => api::estimate::INSUFFICIENT_GPUS,
            _ if self.memory_small() => api::estimate::MEMORY_SMALL,
            _ => DISK_FULL,
        }
    }

    /// What it needs that its machine hasn't, on its box: `Needs <this>`.
    pub(crate) fn needs(&self) -> &'static str {
        match () {
            _ if self.memory_small() => "more memory",
            _ if self.insufficient_gpus() => "more GPUs",
            _ if self.gpu_unusable() => "a working GPU",
            _ => "a GPU",
        }
    }

    /// What a job held for a machine on its way says (cl-915): `waits for pluto, ready in about 2 min`. None for one that serves.
    pub(crate) fn waits_for(&self, now: i64) -> Option<String> {
        let at = self.ready_at_ms?;
        Some(format!("waits for {}, ready {}", self.machine, within(at - now)))
    }

    /// How long past its preparation it waits for GPUs, from `now`. None: unknown.
    pub(crate) fn waits_ms(&self, now: i64) -> Option<i64> {
        self.start_at_ms.map(|start| (start - now - self.prepare_ms as i64).max(0))
    }

    /// As `POST /v1/run-estimates` answers it, from `now`: one that can't run there has no times.
    pub(crate) fn shown(&self, now: i64) -> MachineEstimate {
        let from = |at: Option<i64>| at.filter(|_| self.fits).map(|at| (at - now).max(0) as u64);
        MachineEstimate {
            machine: self.machine.to_string(),
            job: 0,
            fits: self.fits,
            refusal: self.refusal.clone(),
            width: self.width,
            start_ms: from(self.start_at_ms),
            finish_ms: from(self.finish_at_ms),
            prepare_ms: self.prepare_ms,
            queue_position: self.queue_position,
            basis: self.basis,
            ready_ms: self.ready_at_ms.map(|at| (at - now).max(0) as u64),
            size: self.size.values.clone(),
            formula_ms: self.formula_ms.map(|ms| ms.round() as u64),
        }
    }

    /// What eta's clock takes of it once its run is sent.
    /// It as its run's record keeps it (`Run::placed`).
    pub(crate) fn placed(&self) -> api::calcifer::Placed {
        api::calcifer::Placed {
            machine: self.machine.to_string(),
            quoted_at_ms: self.quoted_at_ms,
            finish_at_ms: self.finish_at_ms,
            basis: self.basis,
            warm: self.warm,
            prepare_ms: self.prepare_ms,
            fetch_bytes: self.fetch_bytes,
            size: self.size.values.clone(),
            formula_ms: self.formula_ms.map(|ms| ms.round() as u64),
        }
    }

    pub(crate) fn quoted(&self) -> crate::eta::Quoted {
        let at = |ms: Option<i64>| ms.map(|ms| ms as f64);
        crate::eta::Quoted { start_at: at(self.start_at_ms), finish_at: at(self.finish_at_ms), basis: self.basis, size: self.size.clone() }
    }
}

/// What Calcifer quotes a machine by: its last Status, or for one on its way the one it will push once it serves.
#[derive(Clone, Debug)]
pub(crate) struct Picture {
    pub on: On,
    /// Its machine's name, for its runs' history.
    pub name: String,
    pub frame: v1::StatusFrame,
    /// When it should serve, for one on its way (cl-915); none for one that serves.
    pub ready_at_ms: Option<i64>,
    /// What waits there that its frame doesn't list yet, as jobs ahead of any asked: every run sent to one on its way.
    pub ahead: Vec<v1::EstimateJob>,
    /// The most urgent it runs anything of this computer's (`most_urgent`).
    pub most: v1::Priority,
    /// The benchmarks its quotes stand on where a function's runs don't (cl-1024): those of every job quoted with it (`benched`).
    pub references: Arc<References>,
}

/// The benchmarks a quote of `named` functions stands on (cl-1024): each one's release's (`org/pkg/fn@release`), as its kept card has
/// them, else its package's newest kept release's (a root queued on a machine names no release; a built-in's is Cozy's, which the Hub
/// has no card of). Read here, never asked: a card is kept when its release is first read.
pub(crate) fn references(hubs: &crate::rentals::Hubs, named: &[String]) -> References {
    let (root, hub) = (hubs.home().root(), hubs.default_origin());
    let mut references = References::default();
    for target in named.iter().filter(|target| !target.starts_with("sha256:")) {
        let (path, release) = target.split_once('@').map_or((target.as_str(), None), |(path, release)| (path, Some(release)));
        let Some((package, _)) = path.rsplit_once('/').filter(|(package, _)| package.contains('/')) else { continue };
        let release = release.filter(|_| !api::builtins::is_builtin(package)).map(str::to_owned).or_else(|| tensorfs::format::newest_by(cards::kept_releases(root, &hub, package), |r| r));
        if let Some(card) = release.and_then(|release| cards::kept(root, &hub, package, &release)) {
            references.add(package, &card.benchmarks());
        }
    }
    for (package, rows) in kept_benchmarks(root, &hub) {
        references.add_fleet(&package, &rows);
    }
    references
}

/// The benchmarks a package's source holds, its `benchmarks.json` (what `cozy package publish` attaches): a release's rows before it is
/// one. None there, or one that doesn't read (said): none.
pub(crate) fn source_benchmarks(dir: &std::path::Path) -> Vec<api::estimate::Benchmark> {
    let Ok(text) = std::fs::read(dir.join(crate::hub::author::BENCHMARKS)) else { return vec![] };
    serde_json::from_slice(&text)
        .inspect_err(|e| tracing::warn!("a package's {} doesn't read, so its source has no benchmarks: {e}", crate::hub::author::BENCHMARKS))
        .unwrap_or_default()
}

/// The benchmarks `jobs` are timed by where no run of theirs is (cl-1024): a published release's from the Hub (`references`), local code's
/// from its source (`source_benchmarks`), by the function a machine's estimate names (`sha256:<manifest>/fn`): rows travel with the
/// package, in its source before it is published, on the Hub after. And those of `named`, functions queued or ahead elsewhere.
pub(crate) fn references_for<'j>(api: &Api, jobs: impl IntoIterator<Item = &'j Job>, mut named: Vec<String>) -> References {
    let mut sourced = vec![];
    for job in jobs {
        named.push(job.target.clone());
        if let Some(dir) = &job.source {
            sourced.push((job.function.clone(), source_benchmarks(dir)));
        }
    }
    named.sort();
    named.dedup();
    let mut references = references(&api.machines.hubs, &named);
    for (function, rows) in sourced {
        if let Some((code, _)) = function.split('@').next().and_then(|path| path.rsplit_once('/')) {
            references.add(code, &rows);
        }
    }
    references
}

/// Every package's benchmarks at its newest release this computer keeps a card of (th-377): how cards compare across functions
/// (`References::ratio`). A card never changes, so each is read once.
fn kept_benchmarks(root: &std::path::Path, hub: &str) -> Vec<(String, Vec<api::estimate::Benchmark>)> {
    type Read = HashMap<(String, String), (String, Vec<api::estimate::Benchmark>)>;
    static READ: LazyLock<Mutex<Read>> = LazyLock::new(Default::default);
    let mut read = READ.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    (cards::kept_packages(root, hub).into_iter())
        .filter_map(|package| {
            let newest = tensorfs::format::newest_by(cards::kept_releases(root, hub, &package), |r| r)?;
            let key = (hub.to_owned(), package.clone());
            if read.get(&key).is_none_or(|(release, _)| *release != newest) {
                let rows = cards::kept(root, hub, &package, &newest).map(|card| card.benchmarks()).unwrap_or_default();
                read.insert(key.clone(), (newest, rows));
            }
            Some((package, read[&key].1.clone())).filter(|(_, rows)| !rows.is_empty())
        })
        .collect()
}

/// Each of `pictures` with what its quotes stand on: the benchmarks of `jobs` and of each function queued or ahead on any of them
/// (`references_for`), and each run of this computer's going on one, its time left as its clock says it (cl-1073, Paul 11-16: runs went
/// to a busy machine while a faster one sat idle, each run going there counted seconds from done while it fetched its weights).
pub(crate) fn benched<'j, 'p>(api: &Api, jobs: impl IntoIterator<Item = &'j Job>, pictures: impl IntoIterator<Item = &'p mut Picture>) {
    let jobs: Vec<&Job> = jobs.into_iter().collect();
    let mut pictures: Vec<&mut Picture> = pictures.into_iter().collect();
    let mut named: Vec<String> = vec![];
    for picture in &pictures {
        named.extend(picture.frame.queue.iter().flatten().map(|root| root.function.clone()));
        named.extend(picture.ahead.iter().map(|job| job.function.clone()));
    }
    let asked: Vec<String> = jobs.iter().map(|job| job.function.clone()).chain(pictures.iter().flat_map(|picture| picture.ahead.iter().map(|job| job.function.clone()))).collect();
    let mut references = references_for(api, jobs.iter().copied(), named);
    for root in pictures.iter().flat_map(|picture| picture.frame.queue.iter().flatten()).filter(|root| root.running && !root.run.is_empty()) {
        if let Some(left) = api.calcifer.left_there(crate::store::calcifer_id(&root.run)) {
            references.left.insert(root.run.clone(), left);
        }
    }
    // What each of them timed, with its card: a function one machine timed isn't a minute on another (cl-1107, the user-flow: lillie
    // was quoted 60 s for H3's generate on no timing, chocola having just timed it at 247 s). Local code is known by its install.
    for picture in &pictures {
        let card = picture.frame.gpus.first().map(|gpu| gpu.name.clone()).unwrap_or_default();
        for timed in picture.frame.times.iter().flatten().filter(|timed| !card.is_empty() && !timed.runs.is_empty()) {
            references.timed.entry(timed.function.clone()).or_default().push((card.clone(), timed.runs.clone()));
        }
        for function in &asked {
            if let Some(name) = api::estimate::timed_name(&picture.frame, function) {
                references.timed_as.entry(function.clone()).or_insert(name);
            }
        }
    }
    let references = Arc::new(references);
    pictures.iter_mut().for_each(|picture| picture.references = references.clone());
}

/// How long `frame`'s machine stays busy with the runs it holds (`api::estimate::busy_ms`, cl-1107), timed as its quotes time them:
/// with the benchmarks of what it never ran and this computer's clocks of its runs there.
pub(crate) fn busy_ms(machines: &crate::machines::Machines, frame: &v1::StatusFrame) -> Option<u64> {
    let queue = frame.queue.as_deref().unwrap_or_default();
    if queue.is_empty() {
        return None;
    }
    let named: Vec<String> = queue.iter().map(|root| root.function.clone()).filter(|function| !function.is_empty()).collect();
    let mut references = references(&machines.hubs, &named);
    for root in queue.iter().filter(|root| root.running && !root.run.is_empty()) {
        if let Some(left) = machines.calcifer.left_there(crate::store::calcifer_id(&root.run)) {
            references.left.insert(root.run.clone(), left);
        }
    }
    api::estimate::busy_ms(frame, now_ms(), &references)
}

/// The machines of `jobs`, each named once, in the order they name them.
pub(crate) fn machines_of(jobs: &[Job]) -> Vec<On> {
    let mut machines: Vec<On> = vec![];
    for on in jobs.iter().flat_map(|job| &job.on).filter(|on| matches!(on, On::Machine(_))) {
        if !machines.contains(on) {
            machines.push(on.clone());
        }
    }
    machines
}

/// Each of `machines` pictured, or why it can't be. `update`: work is going now, so a machine on another minor is updated to this
/// one (it is pictured once it is); else it is only said.
pub(crate) async fn pictures(api: &Arc<Api>, machines: &[On], update: bool, now: i64) -> Vec<Result<Picture, String>> {
    futures_util::future::join_all(machines.iter().map(|on| async move {
        // One on its way is pictured as it will be once it serves.
        match on {
            On::Machine(name) => match api.machines.coming(name, now) {
                Some(coming) => Ok(crate::coming::picture(api, &coming).await),
                None => picture(api, on, update).await,
            },
            _ => Err("it isn't rented yet".into()),
        }
    }))
    .await
}

/// This computer's runs of a job's function at one GPU on a machine, else on others of its kind (`prior`): what it is timed by where
/// that machine's frame times none of it.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Prior {
    pub runs: Vec<v1::TimedRun>,
    /// How many of them are that machine's own (a project's, which its frame never times, cl-1047): its quote is Measured. 0: runs
    /// elsewhere.
    pub own: u32,
}

/// The runs like `job` this computer has on `picture`'s machine, else on its card: what it is timed by where its frame times none of it,
/// scaled to its size as the machine's own runs are (`api::estimate::time`). In its project's scope (`Job::scope`), whose runs here only
/// it keeps (cl-1047).
pub(crate) async fn prior(api: &Arc<Api>, picture: &Picture, job: &Job) -> Prior {
    let timed = async {
        match &picture.ready_at_ms {
            Some(_) => match api.machines.coming(&picture.name, now_ms()) {
                Some(coming) => Prior { runs: api.calcifer.card_runs(&job.target, &coming.way.card), own: 0 },
                None => Prior::default(),
            },
            None => {
                let (runs, own) = api.calcifer.prior_runs(&job.target, &picture.name);
                Prior { runs, own }
            }
        }
    };
    crate::private_io::context(job.scope.clone().or_else(crate::private_io::current), timed).await
}

/// `picture` as `scope`'s project sees it (cl-1047): `local` with the installs its project's runs made in that project's own worker area,
/// which the machine's frame never lists, so a job of its local code isn't quoted an install it has. Any other machine, one on its way, or
/// no scope: as it is.
pub(crate) async fn scoped_picture(api: &Arc<Api>, picture: &Picture, scope: Option<&crate::private_io::Scope>) -> Picture {
    let mut scoped = picture.clone();
    let Some(scope) = scope.filter(|_| picture.ready_at_ms.is_none() && picture.name.eq_ignore_ascii_case("local")) else { return scoped };
    for held in api.machines.project_holds(scope.clone()).await {
        if !scoped.frame.environments.iter().any(|listed| listed.installation == held.installation) {
            scoped.frame.environments.push(held);
        }
    }
    scoped
}

/// `job` as the estimator asks it, with its `prior` there.
pub(crate) fn asked(job: &Job, prior: Prior) -> v1::EstimateJob {
    v1::EstimateJob {
        key: job.key.clone(),
        function: job.function.clone(),
        models: job.models.clone(),
        size: job.size.clone(),
        gpus: job.gpus,
        gpu: job.gpu,
        priority: job.priority,
        files_bytes: job.files_bytes,
        disk: job.disk.clone(),
        prior: prior.runs,
        prior_runs: prior.own,
        ..Default::default()
    }
}

/// The machine `picture` pictures as an estimate reads it (`needs::Card`), for a job of `models`: its first GPU and the memory a run
/// may use of it, as its quote reads them (`api::estimate::Machine`); the GPUs side by side in service; with none, its host's memory;
/// and what the job runs there (`runs_of`). A machine says nothing of its CPU.
pub(crate) fn card(picture: &Picture, models: &[v1::ModelRef]) -> ::needs::Card {
    let frame = &picture.frame;
    let runs = api::estimate::runs_of(models);
    ::needs::Card {
        gpu: frame.gpus.first().map(|gpu| gpu.name.clone()).unwrap_or_default(),
        gpus: frame.serving_gpus,
        memory_bytes: if frame.gpus.is_empty() { frame.node.memory_bytes } else { api::estimate::card_memory(frame) },
        lane: runs.lane.to_owned(),
        model: runs.model.to_owned(),
        picked: runs.picked,
        ..Default::default()
    }
}

/// `ask` timed on `picture`'s machine by its function's own formula (`cost`, cl-1286), where it declares one that gives a time there;
/// else the quote's own default times it, as `Cost::on`'s does. And that formula's time there at each size its runs ran (on this
/// machine, on the caller's others, and this computer's: `prior`), which they are scaled to its size by, as its rows are (`Shape`).
pub(crate) fn formula(ask: &mut v1::EstimateJob, cost: Option<&::needs::Cost>, picture: &Picture) {
    let Some(cost) = cost.filter(|cost| cost.timed()) else { return };
    let card = card(picture, &ask.models);
    let estimated = cost.on(&ask.function, &card, &picture.references);
    (ask.formula_ms, ask.formula_basis) = match estimated.declared {
        true => (estimated.ms, Some(estimated.basis)),
        false => (None, None),
    };
    ask.formula_at = vec![];
    if ask.formula_ms.is_none() {
        return;
    }
    let timed_as = api::estimate::timed_as(&picture.frame, &ask.function, &picture.references);
    let here = picture.frame.times.iter().flatten().filter(|timed| !timed_as.is_empty() && timed.function == timed_as);
    let away = picture.references.timed.get(&timed_as).into_iter().flatten().map(|(_, runs)| runs);
    let sizes = here.flat_map(|timed| &timed.runs).chain(away.flatten()).chain(&ask.prior).map(|run| &run.size);
    ask.formula_at = cost.formula_at(&ask.function, &card, &picture.references, sizes);
}

/// When `picture`'s machine would run each of `jobs` were they all sent there now, after its queue and what is ahead of it there; one on
/// its way begins none before it serves. None is more urgent than the machine will run it. On this computer's clock.
pub(crate) fn quote(picture: &Picture, jobs: &[v1::EstimateJob], now: i64) -> Vec<Offer> {
    let ready = picture.ready_at_ms.map_or(0, |at| (at - now).max(0) as u64);
    let asks: Vec<v1::EstimateJob> = (picture.ahead.iter().chain(jobs))
        .map(|job| v1::EstimateJob { after_ms: job.after_ms.max(ready), priority: job.priority.min(picture.most), ..job.clone() })
        .collect();
    let quotes = api::estimate::quote(&picture.frame, now, &asks, &picture.references);
    let load = (picture.frame.queue.as_ref().map_or(0, Vec::len) + picture.ahead.len()) as u32;
    let serving_gpus = picture.frame.serving_gpus;
    let queue_busy_gpus: u32 = picture
        .frame
        .queue
        .as_deref()
        .unwrap_or_default()
        .iter()
        .map(|root| {
            if root.width > 0 {
                root.width
            } else {
                root.widths.first().copied().unwrap_or(0)
            }
        })
        .fold(0u32, u32::saturating_add);
    let ahead_busy_gpus: u32 = picture
        .ahead
        .iter()
        .map(|job| if job.gpus > 0 { job.gpus } else { u32::from(job.gpu) })
        .fold(0u32, u32::saturating_add);
    let busy_gpus = queue_busy_gpus.saturating_add(ahead_busy_gpus);
    let at = |ms: u64| now + ms as i64;
    (quotes.into_iter().skip(picture.ahead.len()).take(jobs.len()).zip(jobs))
        .map(|(quote, job)| Offer {
            machine: picture.on.clone(),
            fits: quote.fits,
            refusal: quote.refusal,
            short_bytes: quote.short_bytes,
            roomless: Some(quote.short_bytes).filter(|short| *short > 0).and_then(|short| Roomless::of(&picture.frame, &job.models, quote.fetch_bytes, short)).map(Arc::new),
            width: quote.width,
            start_at_ms: quote.start_ms.map(at),
            finish_at_ms: quote.finish_ms.map(at),
            prepare_ms: quote.prepare_ms,
            queue_position: quote.queue_position,
            load,
            serving_gpus,
            busy_gpus,
            basis: quote.basis,
            warm: quote.warm,
            fetch_bytes: quote.fetch_bytes,
            quoted_at_ms: now,
            ready_at_ms: picture.ready_at_ms,
            size: job.size.clone(),
            formula_ms: job.formula_ms,
            colocation_hits: 0,
        })
        .collect()
}

/// Each job's offers, one from each of its machines that could be pictured, in the order the jobs name them; and a line for each machine
/// that couldn't. Each machine is quoted once, for every job that may go to it. `update`: as `pictures`.
pub(crate) async fn offers(api: &Arc<Api>, jobs: &[Job], update: bool) -> (Vec<Vec<Offer>>, Vec<String>) {
    let now = now_ms();
    let machines = machines_of(jobs);
    let mut pictured = pictures(api, &machines, update, now).await;
    benched(api, jobs, pictured.iter_mut().flatten());
    offered(api, jobs, &machines, &pictured, now).await
}

/// `offers` from what each machine last said, for a quote that changes nothing (cl-1004: an estimate shown before a render): a stopped
/// `local` isn't started, a machine on another minor isn't updated, and none is asked; one on its way as it will picture itself. `local`
/// as the jobs' project sees it (`scoped_picture`).
pub(crate) async fn offers_now(api: &Arc<Api>, jobs: &[Job]) -> (Vec<Vec<Offer>>, Vec<Result<Picture, String>>) {
    let now = now_ms();
    let machines = machines_of(jobs);
    let scope = jobs.iter().find_map(|job| job.scope.clone());
    let mut pictured = vec![];
    for on in &machines {
        pictured.push(match on {
            On::Machine(name) => match api.machines.coming(name, now) {
                Some(coming) => Ok(crate::coming::picture(api, &coming).await),
                None => match last_picture(api, on, name) {
                    Ok(picture) => Ok(scoped_picture(api, &picture, scope.as_ref()).await),
                    unpictured => unpictured,
                },
            },
            _ => Err("it isn't rented yet".into()),
        });
    }
    benched(api, jobs, pictured.iter_mut().flatten());
    let (offers, _) = offered(api, jobs, &machines, &pictured, now).await;
    (offers, pictured)
}

/// `on` as its last Status pictured it, however long ago; none for one that never said, or is broken.
fn last_picture(api: &Arc<Api>, on: &On, name: &str) -> Result<Picture, String> {
    let frame = api.machines.frame(name).filter(whole).ok_or("it hasn't reported what it has yet")?;
    if let Some(broken) = &frame.broken {
        return Err(format!("it's broken: {}", broken.message));
    }
    let most = most_urgent(api.calcifer.store(), name);
    Ok(Picture { on: on.clone(), name: name.to_owned(), frame: linked(api, name, frame), ready_at_ms: None, ahead: vec![], most, references: Arc::default() })
}

/// Whether `frame` is its machine's whole picture: Engine answers its status while it starts with its identity and boot step alone
/// (`booting`), no GPUs, queue or installs (cl-1107, the user-flow: cibo, starting at 01:38:15 and again at 01:46:46 for an update, was
/// quoted from that as a machine with no GPU and nothing held, a minute of work, and took request 3, then request 4's move).
fn whole(frame: &v1::StatusFrame) -> bool {
    frame.booting.is_none() && frame.node.phase.is_known()
}

/// `frame` with the link its machine would download at where it hasn't measured one: what this account's rentals beside it measured
/// (`Machines::link_guess`), else the estimator's flat default.
pub(crate) fn linked(api: &Arc<Api>, name: &str, mut frame: v1::StatusFrame) -> v1::StatusFrame {
    if frame.link_bytes_per_s <= 0.0
        && let Some(guess) = api.machines.link_guess(name)
    {
        frame.link_bytes_per_s = guess;
    }
    frame
}

/// The most urgent a run of this computer's can be on `machine`: someone else's computer runs it as `Normal` (cl-1607), unless it's
/// joined as the owner's own (`--tier vault`).
fn most_urgent(store: &crate::store::Store, machine: &str) -> v1::Priority {
    let guest = |row: crate::store::MachineRow| row.trust.is_peer() && row.tier != Some(v1::PeerTier::VaultPeer);
    if store.machine(machine).ok().flatten().is_some_and(guest) { v1::Priority::Normal } else { v1::Priority::Interactive }
}

/// Why the built-in `package` won't do `request`, as `function`'s worker would say it once everything is downloaded (cr-760).
pub(crate) fn request_refused(package: &str, function: &str, attention_kernel: &str, request: &serde_json::Value, files: &[v1::InputFile]) -> Option<v1::Reason> {
    let message = cozy_runtime::request_refused(package, function, attention_kernel, request, files)?;
    Some(v1::Reason { code: "invalid_request".into(), message, origin: "request".into(), ..Default::default() })
}

/// None of `offers` takes a job that its package refused, and nothing would be downloaded for it.
pub(crate) fn refuse(offers: &mut [Offer], refused: Option<&v1::Reason>) {
    for offer in offers.iter_mut().filter(|_| refused.is_some()) {
        (offer.fits, offer.refusal) = (false, refused.cloned());
        (offer.start_at_ms, offer.finish_at_ms, offer.fetch_bytes, offer.short_bytes, offer.roomless) = (None, None, 0, 0, None);
    }
}

/// Each job quoted on each of `machines` as `pictured`.
async fn offered(api: &Arc<Api>, jobs: &[Job], machines: &[On], pictured: &[Result<Picture, String>], now: i64) -> (Vec<Vec<Offer>>, Vec<String>) {
    // What each job's function read of its models on any of them (cl-967).
    let frames: Vec<&v1::StatusFrame> = pictured.iter().filter_map(|pictured| pictured.as_ref().ok()).map(|picture| &picture.frame).collect();
    let frames = &frames;
    let asked = machines.iter().zip(pictured).map(|(on, pictured)| async move {
        let mine: Vec<usize> = (0..jobs.len()).filter(|&at| jobs[at].on.contains(on)).collect();
        let answer = match pictured {
            Ok(picture) => {
                let mut asks = vec![];
                for &at in &mine {
                    let mut ask = asked(&jobs[at], prior(api, picture, &jobs[at]).await);
                    formula(&mut ask, jobs[at].cost.as_deref(), picture);
                    api::estimate::learn_reads(frames, &mut ask);
                    asks.push(ask);
                }
                let supports_remote = picture.frame.node.has_capability(v1::node_cap::REMOTE_ARTIFACTS_V1);
                let mut quotes = quote(picture, &asks, now);
                for (&at, offer) in mine.iter().zip(&mut quotes) {
                    if let (2.., Some(start), Some(finish)) = (jobs[at].goes, offer.start_at_ms, offer.finish_at_ms) {
                        offer.finish_at_ms = Some(start + (finish - start) * i64::from(jobs[at].goes));
                    }
                }
                if supports_remote {
                    for (&at, offer) in mine.iter().zip(&mut quotes) {
                        offer.colocation_hits = jobs[at]
                            .preferred_machines
                            .iter()
                            .filter(|name| name.eq_ignore_ascii_case(&picture.name))
                            .count() as u32;
                    }
                }
                Ok(quotes)
            }
            Err(why) => Err(why.clone()),
        };
        (on, mine, answer)
    });
    let mut offers = vec![vec![]; jobs.len()];
    let mut said = vec![];
    for (on, mine, answer) in futures_util::future::join_all(asked).await {
        match answer {
            Ok(quotes) => mine.into_iter().zip(quotes).for_each(|(at, offer)| offers[at].push(offer)),
            Err(why) => said.push(format!("{on} didn't say when it could finish: {why}")),
        }
    }
    for (job, offers) in jobs.iter().zip(&mut offers) {
        offers.sort_by_key(|offer| job.on.iter().position(|on| *on == offer.machine));
        refuse(offers, job.refused.as_ref());
    }
    (offers, said)
}

/// The soonest finish of `offers` that can run there at all (release owner, 11-09: one that can't has no finish); of those within a tie
/// of it, a machine that serves before one on its way, one on its own measured runs before one that isn't, a rental before this
/// computer, one with the model warm in VRAM or already cached on disk before a cold download, one with free GPUs and the lowest
/// GPU-normalized load (every client's, cl-1224), then the sooner: never the first listed for being first (cl-1073).
/// A finish unknown never competes with a known one (Paul, 11-19: no made-up number): only where no machine's finish is known, the
/// soonest start of those, tied as finishes are (fit, free soonest, rentals before local), else the first that can run it.
pub(crate) fn soonest(offers: &[Offer], now: i64) -> Option<&Offer> {
    let fits = || offers.iter().filter(|offer| offer.fits);
    let timed: Vec<&Offer> = fits().filter(|offer| offer.finish_at_ms.is_some()).collect();
    let (pool, when): (Vec<&Offer>, fn(&Offer) -> Option<i64>) = match timed.is_empty() {
        false => (timed, |offer| offer.finish_at_ms),
        true => (fits().collect(), |offer| offer.start_at_ms),
    };
    let max_hits = pool.iter().map(|offer| offer.colocation_hits).max().unwrap_or(0);
    let pool: Vec<&Offer> = if max_hits > 0 {
        pool.into_iter().filter(|offer| offer.colocation_hits == max_hits).collect()
    } else {
        pool
    };
    let rank = |offer: &&Offer| {
        let gpus = offer.serving_gpus;
        let effective_busy = if offer.busy_gpus > 0 { offer.busy_gpus } else { offer.load };
        let saturated = gpus == 0 || effective_busy >= gpus;
        let load_per_gpu_milli = u64::from(effective_busy).saturating_mul(1000) / u64::from(gpus.max(1));
        let free_gpus = gpus.saturating_sub(effective_busy);
        (
            offer.ready_at_ms.is_some(),
            offer.basis != Basis::Measured,
            offer.machine.is_local(),
            !offer.warm,
            offer.fetch_bytes > 0,
            saturated,
            load_per_gpu_milli,
            std::cmp::Reverse(free_gpus),
            offer.fetch_bytes,
            offer.load,
        )
    };
    let Some(first) = pool.iter().filter_map(|offer| when(offer)).min() else { return pool.into_iter().min_by_key(rank) };
    let tie = (((first - now).max(0) as f64 * TIE) as i64).max(1000);
    pool.into_iter().filter(|offer| when(offer).is_some_and(|at| at <= first + tie)).min_by_key(|offer| (rank(offer), when(offer)))
}

/// Where a job goes that no machine of `on` quoted a finish for. A run named to one place goes there, which refuses it as it does;
/// of several machines, the first, a rental before this computer, that can take a run at all (one booting or updating waits there).
/// With none of them, where a run naming none would go, said once, unless its person named them (`Job::named`): the soonest of those to
/// finish `job` as each quotes it, so never one that can't run it (cl-1279). Refused only when nothing it may go to can take it.
pub(crate) async fn takes(api: &Arc<Api>, on: &[On], offers: &[Offer], job: Option<&Job>) -> Result<(On, Option<String>), Error> {
    // One that can't run it is never sent it (cl-1175, cl-1279): nothing of it would start to download there.
    let unable = |machine: &On| offers.iter().any(|offer| offer.unable() && offer.machine == *machine);
    let kept: Vec<On> = on.iter().filter(|machine| !unable(machine)).cloned().collect();
    if let (true, Some(refused)) = (kept.is_empty(), cant(offers).filter(|_| !on.is_empty())) {
        return Err(refused);
    }
    let on = kept.as_slice();
    let names: Vec<&str> = on.iter().filter_map(|on| match on {
        On::Machine(name) => Some(name.as_str()),
        _ => None,
    }).collect();
    if on.len() < 2 || names.len() < on.len() {
        return Ok((on.iter().find(|machine| !machine.is_local()).or(on.first()).cloned().unwrap_or(On::Any), None));
    }
    let mut why = vec![];
    for name in names.iter().filter(|name| **name != "local").chain(names.iter().filter(|name| **name == "local")) {
        let machine = On::Machine((*name).to_owned());
        match offers.iter().find(|offer| offer.machine == machine) {
            Some(offer) => why.push(format!("{name} can't run it ({})", offer.refusal.as_ref().map_or("no reason given", |reason| reason.message.as_str()))),
            None => match api.machines.reach(name).await {
                Ok(_) => return Ok((machine, None)),
                Err(e) => why.push(e.into_message()),
            },
        }
    }
    let said = format!("None of {} can take this run: {}.", names.join(", "), why.join("; "));
    // Where a render naming none goes, this computer and this account's rentals alone, never a rental it would buy.
    let project = job.and_then(|j| j.scope.as_ref().map(|s| s.storage.project_id.as_str()));
    let fallback = candidates(api, &Work::fallback(project))
        .map(|c| c.machines)
        .unwrap_or_else(|_| vec![On::Machine("local".into())]);
    let others: Vec<On> = fallback
        .into_iter()
        .filter(|other| !on.contains(other) && matches!(other, On::Machine(_)))
        .collect();
    if let (Some(job), false) = (job.filter(|job| !job.named), others.is_empty()) {
        let (quoted, _) = Box::pin(self::offers(api, std::slice::from_ref(&Job { on: others, ..job.clone() }), false)).await;
        if let Some(offer) = quoted.first().and_then(|quoted| soonest(quoted, now_ms())) {
            return Ok((offer.machine.clone(), Some(format!("{said} It goes to {}.", offer.machine))));
        }
    }
    Err(Error::new(Kind::Unavailable, "machines_unavailable", said).remedy("Bring one of them back, or pick other machines.").next("cozy machine ls"))
}

/// `on` as its last Status pictures it, read once if none came yet.
async fn picture(api: &Arc<Api>, on: &On, update: bool) -> Result<Picture, String> {
    let On::Machine(text) = on else { return Err("it isn't rented yet".into()) };
    let machines = &api.machines;
    // Stopped, it starts now: what that takes is in its finish, counted from its answer.
    if text == "local" {
        machines.local_up().await.map_err(|e| e.into_message())?;
    }
    let (row, link) = machines.linked(text).map_err(|e| e.into_message())?;
    if let Some(broken) = machines.broken(&row.name) {
        return Err(format!("it isn't working ({})", broken.message));
    }
    // Its Status as its open stream says it; with none open (it stopped answering, or never did), what it answers now, or no quote: one
    // that doesn't answer isn't a candidate, never placed on what it said before, until it answers again (xs-199).
    let frame = match machines.live_frame(&row.name) {
        Some(frame) => frame,
        None => machines.status_read(&row.name, &link).await?,
    };
    if !whole(&frame) {
        return Err("it's starting".into());
    }
    if let Some(broken) = &frame.broken {
        return Err(format!("it isn't working ({})", broken.message));
    }
    // Any version takes work (cl-1069); one on an older minor this computer may move is updated first, and placed once it's done.
    let own = api::release();
    if update
        && !same_minor(&frame.node.version, own)
        && !rc_version()
        && let Some(run) = machines.current(&row.name).await.map_err(|e| e.into_message())?.update()
    {
        return Err(format!("it's updating to cozy {own} first (run {})", run.name));
    }
    let frame = linked(api, &row.name, frame);
    let most = most_urgent(api.calcifer.store(), &row.name);
    Ok(Picture { on: on.clone(), name: row.name, frame, ready_at_ms: None, ahead: vec![], most, references: Arc::default() })
}

/// An offer in a line of the log: `stand-c finishes in 480 s (Measured, warm)`, `pluto finishes in 390 s (None; 120 s preparing,
/// 12.0 GiB to fetch), ready in 210 s`, `local can't: does_not_fit`. Preparing: its install, download and load.
pub(crate) fn said(offer: &Offer, now: i64) -> String {
    if offer.short_bytes > 0 {
        return format!("{} has no room for its models ({} short)", offer.machine, crate::bytes(offer.short_bytes as f64));
    }
    if !offer.fits {
        return format!("{} can't run it ({})", offer.machine, offer.refusal.as_ref().map_or("no reason given", |reason| reason.message.as_str()));
    }
    let ready = offer.ready_at_ms.map(|at| format!(", ready in {} s", (at - now).max(0) / 1000)).unwrap_or_default();
    let warm = if offer.warm { ", warm" } else { "" };
    let fetch = match offer.fetch_bytes {
        0 => String::new(),
        bytes => format!(", at least {} to download", crate::bytes(bytes as f64)),
    };
    let preparing = match offer.prepare_ms / 1000 {
        0 => String::new(),
        s => format!("; {s} s preparing{fetch}"),
    };
    match (offer.finish_at_ms, offer.start_at_ms) {
        (Some(finish), _) => format!("{} finishes in {} s ({:?}{warm}{preparing}){ready}", offer.machine, (finish - now).max(0) / 1000, offer.basis),
        (None, Some(start)) => format!("{} starts in {} s, its time unknown ({:?}{warm}{preparing}){ready}", offer.machine, (start - now).max(0) / 1000, offer.basis),
        (None, None) => format!("{}: when unknown, after a run untimed ({:?}{warm}{preparing}){ready}", offer.machine, offer.basis),
    }
}

/// How soon, for people: `in under a minute`, `in about 2 min`, `in about 1.5 h`.
pub(crate) fn within(ms: i64) -> String {
    let seconds = ms.max(0) as f64 / 1e3;
    match seconds {
        s if s < 45.0 => "in under a minute".into(),
        s if s < 90.0 * 60.0 => format!("in about {}m", (s / 60.0).round().max(1.0)),
        s => format!("in about {:.1}h", s / 3600.0),
    }
}

/// The machine of `offers` whose disk has no room for a job's weights (cl-1175): this computer's first, else the one shortest of
/// room. None: each has room.
pub(crate) fn roomless(offers: &[Offer]) -> Option<&Offer> {
    offers.iter().filter(|offer| offer.short_bytes > 0).min_by_key(|offer| (!offer.machine.is_local(), offer.short_bytes))
}

/// What a job none of whose machines has room for its weights says (cl-1175, Paul 11-17: "warn them and stop them from trying to
/// download models they cannot fit, instead telling them to free up disc-space or run on another machine + rent another machine"),
/// once: what they take and what room there is, why no more, that freeing it lets it run there, and a rental.
pub(crate) fn no_room_line(offer: &Offer, verb: &str) -> String {
    let (why, detail) = no_room_why(offer);
    [why, detail, no_room_ways(offer, verb)].into_iter().filter(|said| !said.is_empty()).collect::<Vec<_>>().join(" ")
}

/// What `offer`'s job takes on its machine's disk and what room there is for it (cl-1762); and why there's no more: what is free, and what
/// Cozy leaves free.
pub(crate) fn no_room_why(offer: &Offer) -> (String, String) {
    let here = if offer.machine.is_local() { "this computer".to_owned() } else { offer.machine.to_string() };
    let Some(disk) = offer.roomless.as_deref() else {
        return (format!("There's {} too little disk space for this on {here}.", room::bytes(offer.short_bytes)), String::new());
    };
    let needed = match (&disk.rewriter, &disk.divider) {
        (Some(rewriter), _) => room::rewriter(rewriter, disk.needs),
        (_, Some(divider)) => room::divided(divider, disk.needs),
        _ => room::models(disk.needs),
    };
    if let Some((budget, take)) = disk.budget.filter(|_| !disk.waits) {
        let what = match (&disk.rewriter, &disk.divider) {
            (Some(rewriter), _) => format!("{rewriter}, which rewrites the prompt,"),
            (_, Some(divider)) => format!("This, with {divider},"),
            _ => "This".to_owned(),
        };
        return room::over_budget(&what, disk.needs, disk.short, budget, take, disk.disk.free);
    }
    let (why, detail) = match (disk.never(), disk.waits) {
        (true, _) => room::never(&needed, &here, disk.total, disk.disk.leaves),
        (_, true) => disk.disk.waits(&needed),
        _ => disk.disk.lacks(&needed, &here),
    };
    let undivided = disk.divider.as_deref().map(|divider| format!(" {}", room::undivided(divider))).unwrap_or_default();
    (why, detail + &undivided)
}

/// What can be done for `offer`'s job, but for the models to remove (`removals`).
pub(crate) fn no_room_ways(offer: &Offer, verb: &str) -> String {
    let there = if offer.machine.is_local() { "here" } else { "there" };
    let disk = offer.roomless.as_deref();
    if disk.is_some_and(Roomless::never) {
        return format!("It {verb}s on a rental.");
    }
    if disk.is_some_and(|disk| disk.waits) {
        return format!("It goes on after them if there's enough left, or {verb} it on a new rental.");
    }
    let own = match disk.filter(|disk| disk.models.is_empty() && !disk.own.is_empty()) {
        Some(disk) => format!("The models here are ones it needs itself ({}). ", disk.own.join(", ")),
        None => String::new(),
    };
    let short = disk.map_or(offer.short_bytes, |disk| disk.short);
    match disk.and_then(Roomless::raises) {
        Some(budget) => format!("{own}Let them use {} and it {verb}s {there}, or {verb} it on a new rental.", room::bytes(budget.offered_bytes)),
        None => format!("{own}Free {} more and it {verb}s {there}, or {verb} it on a new rental.", room::bytes(short)),
    }
}

/// `offer`, whose job needs its prompt's `rewriters` as well: they aren't offered for removal.
pub(crate) fn keeping(offer: &Offer, rewriters: &[String]) -> Offer {
    let mut offer = offer.clone();
    if let Some(disk) = offer.roomless.as_mut().map(Arc::make_mut) {
        let before = disk.own.len();
        disk.keep(rewriters.iter().map(String::as_str));
        disk.kept = disk.own.get(before).cloned();
    }
    offer
}

/// The models to remove for `offer`'s job, as few of the least recently used as make its room, else all there are; as commands.
pub(crate) fn removals(offer: &Offer) -> Vec<(String, &Removable)> {
    let on = if offer.machine.is_local() { String::new() } else { format!(" --on {}", offer.machine) };
    let (mut lacks, mut models) = (offer.short_bytes, vec![]);
    for model in offer.roomless.iter().flat_map(|disk| &disk.models) {
        if lacks == 0 {
            break;
        }
        lacks = lacks.saturating_sub(model.bytes);
        models.push((format!("cozy model uninstall {}{on}", model.model), model));
    }
    models
}

/// Both ways out for a render that waits for room, as a terminal takes them (cl-1762).
pub(crate) fn ways_out(offer: &Offer, now: i64) -> String {
    let removals: Vec<String> = removals(offer).into_iter().map(|(command, model)| format!("`{command}` ({}{})", model.size, unused(model.used_ms, now))).collect();
    let free = if removals.is_empty() { String::new() } else { format!(" To free some: {}.", removals.join(", ")) };
    let raise = offer.roomless.as_deref().and_then(Roomless::raises).map(|budget| format!(" To let them use more: `{}`.", room::sets(&budget)));
    format!("{free}{} To rent a machine for it: `cozy machine rent`.", raise.unwrap_or_default())
}

/// `, unused for 21 days`; nothing for a use that isn't known.
fn unused(used_ms: i64, now: i64) -> String {
    match (used_ms, (now - used_ms) / 3_600_000) {
        (0, _) => String::new(),
        (_, hours) if hours >= 48 => format!(", unused for {} days", hours / 24),
        (_, hours) if hours >= 2 => format!(", unused for {hours} hours"),
        _ => ", used within the last two hours".into(),
    }
}

/// The machine of `offers` that can't run a job (`Offer::unable`): this computer's first, else the one shortest of room. One that has no GPU
/// at all only if there's no other: it says nothing of why the one that has one can't. None: each can.
pub(crate) fn unable(offers: &[Offer]) -> Option<&Offer> {
    let bare = |offer: &Offer| offer.no_gpu() && !offer.gpu_unusable();
    offers.iter().filter(|offer| offer.unable()).min_by_key(|offer| (bare(offer), !offer.machine.is_local(), offer.short_bytes))
}

/// Whether `code` is a refusal of `cant`: no machine can run it as it is now.
pub(crate) fn cant_run(code: &str) -> bool {
    matches!(code, "machine_disk_full" | "machine_no_gpu" | "machine_gpu_unusable" | api::estimate::INSUFFICIENT_GPUS | api::estimate::MEMORY_SMALL)
}

/// Why `job`'s prompt can't be rewritten on any of its machines for want of room, though it could be made there: it waits as one whose own
/// models have none. Those aren't offered for removal, as it needs them right after. Each machine's offer, `roomless` says which it waits
/// with. Empty: it can, or nothing says it can't.
pub(crate) fn rewrite_without_room(job: &Job, pictures: &[Picture], now: i64) -> Vec<Offer> {
    let Some(rewrite) = job.rewrite.as_ref() else { return vec![] };
    let on = pictures.iter().filter(|picture| job.on.contains(&picture.on));
    let mut offers: Vec<Offer> = on.flat_map(|picture| quote(picture, &[asked(&rewrite.job, Prior::default())], now)).collect();
    if roomless(&offers).is_none() || !offers.iter().all(Offer::unable) {
        return vec![];
    }
    for disk in offers.iter_mut().filter_map(|offer| offer.roomless.as_mut()).map(Arc::make_mut) {
        disk.keep(job.models.iter().map(|read| read.model.as_str()));
        disk.rewriter = Some(rewrite.rewriter.clone());
    }
    offers
}

/// Whether the machine of `offer`, which can't run its job, won't later by itself: it's no matter of its disk, or nothing runs or downloads
/// there (`frame`) and no room comes (`Roomless::comes`).
pub(crate) fn stays_unable(offer: &Offer, frame: &v1::StatusFrame, clears: bool, waited_for: &HashSet<&String>) -> bool {
    let busy = frame.queue.as_ref().is_some_and(|queue| !queue.is_empty()) || !frame.runs.is_empty() || !frame.activity.is_empty();
    let comes = busy || offer.roomless.as_ref().is_some_and(|disk| disk.comes(offer.machine.is_local(), clears, waited_for));
    offer.unable() && (offer.unable_code() != DISK_FULL || !comes)
}

/// What a person is asked before `job`, whose render goes to their own computer as `picture` has it: how much Cozy's models may take of it
/// (`within`, none set yet), or, with less than Cozy needs, whether it may download. What is `coming` already isn't counted. None: nothing
/// large comes, or the disk isn't known.
pub(crate) fn asks(job: &Job, picture: &Picture, within: Option<u64>, coming: &HashSet<String>) -> Option<Asks> {
    let disk = picture.frame.disk.as_ref().filter(|_| within.is_none_or(|within| within < room::ENOUGH))?;
    let each: Vec<(String, u64)> = brings(job, &picture.frame).into_iter().filter(|(model, _)| !coming.contains(model)).collect();
    let bytes = each.iter().map(|(_, bytes)| bytes).sum();
    let models: Vec<String> = each.iter().map(|(model, _)| crate::display_label::human_model_label("", model, None)).collect();
    (bytes >= room::LARGE).then(|| room::asks(bytes, &models, disk.models_bytes, disk.free_bytes, disk.reclaimable_bytes, within))
}

/// What `job`'s render downloads first to this computer, whose `frame` it is: each model that isn't there whole, and its bytes, the
/// largest first.
pub(crate) fn brings(job: &Job, frame: &v1::StatusFrame) -> Vec<(String, u64)> {
    let all = Job { models: if job.here.is_empty() { job.models.clone() } else { job.here.clone() }, ..job.clone() };
    let mut asked = asked(&all, Prior::default());
    api::estimate::learn_reads(&[frame], &mut asked);
    let mut each: Vec<(String, u64)> = vec![];
    for (model, bytes) in asked.models.iter().zip(api::estimate::brings(frame, &asked)).filter(|(_, bytes)| *bytes > 0) {
        match each.iter_mut().find(|(name, _)| *name == model.model) {
            Some((_, sum)) => *sum += bytes,
            None => each.push((model.model.clone(), bytes)),
        }
    }
    each.sort_by_key(|(_, bytes)| std::cmp::Reverse(*bytes));
    each
}

/// Those of `job`'s machines that have room for what divides its words beside its own models, as its run needs both there. None has: why,
/// each machine's offer.
pub(crate) fn divided_on(job: &Job, (divider, models): &(String, Vec<v1::ModelRef>), pictures: &[Picture], now: i64) -> (Vec<Offer>, Vec<On>) {
    let both = Job { models: [&job.models[..], &models[..]].concat(), ..job.clone() };
    let on = pictures.iter().filter(|picture| job.on.contains(&picture.on));
    let mut short: Vec<Offer> = on.flat_map(|picture| quote(picture, &[asked(&both, Prior::default())], now)).filter(|offer| offer.short_bytes > 0).collect();
    let roomy: Vec<On> = job.on.iter().filter(|on| !short.iter().any(|offer| offer.machine == **on)).cloned().collect();
    short.iter_mut().filter_map(|offer| offer.roomless.as_mut()).for_each(|disk| Arc::make_mut(disk).divider = Some(divider.clone()));
    (if roomy.is_empty() { short } else { vec![] }, roomy)
}

/// What a job says that only a machine with no GPU could take, where nothing measured says it runs without one (cl-1279), once: why,
/// and a rental. For a GPU that Cozy can't use, why alone: a new driver costs nothing.
fn no_gpu_line(offer: &Offer, verb: &str) -> String {
    let why = no_gpu_why(offer);
    if offer.gpu_unusable() { format!("{why}.") } else { format!("{why}: {verb} it on a new rental.") }
}

pub(crate) fn no_gpu_why(offer: &Offer) -> String {
    refused_line(offer, "has no GPU, and this needs one")
}

/// Why a rewrite made ahead isn't sent to `on`, by its quote (none: the machine gave none, or the Hub didn't say how large its model is):
/// nobody pressed anything yet, and that model can be 37 GB.
pub(crate) fn not_ahead(on: &On, offer: Option<&Offer>) -> Option<String> {
    let why = match offer.map(|offer| offer.fetch_bytes) {
        Some(0) => return None,
        Some(bytes) => format!("has to download {} for it first", crate::bytes(bytes as f64)),
        None => "may not have the model for it".to_owned(),
    };
    let here = if on.is_local() { "This computer".to_owned() } else { on.to_string() };
    Some(format!("{here} {why}; prompt enhancement will run when you press Render."))
}

/// What a machine's refusal says of it (`it has 1 GPU in service, …`), with its name.
fn refused_line(offer: &Offer, otherwise: &str) -> String {
    let here = if offer.machine.is_local() { "This computer".to_owned() } else { offer.machine.to_string() };
    let said = offer.refusal.as_ref().map(|reason| reason.message.as_str()).filter(|message| !message.is_empty()).unwrap_or(otherwise);
    format!("{here} {}", said.strip_prefix("it ").unwrap_or(said))
}

/// What a job says that asked for more GPUs than a machine has in service.
pub(crate) fn insufficient_gpus_line(offer: &Offer, verb: &str) -> String {
    format!("{}: lower --gpus, or {verb} it on a machine with more GPUs.", refused_line(offer, "has fewer GPUs in service than requested"))
}

/// What a job of an encrypted project says whose files a machine has too little memory for.
fn memory_small_line(offer: &Offer, verb: &str) -> String {
    format!("{}: {verb} it on a machine with more memory.", refused_line(offer, "has too little memory for an encrypted project's files"))
}

/// What a job none of whose machines can run it says, once (`Offer::unable`): `no_gpu_line`, `insufficient_gpus_line`,
/// `memory_small_line`, else `no_room_line`.
pub(crate) fn unable_line(offer: &Offer, verb: &str) -> String {
    if offer.no_gpu() {
        no_gpu_line(offer, verb)
    } else if offer.insufficient_gpus() {
        insufficient_gpus_line(offer, verb)
    } else if offer.memory_small() {
        memory_small_line(offer, verb)
    } else {
        no_room_line(offer, verb)
    }
}

/// `unable_line` as a refusal, for what isn't held to wait: nothing of it downloaded anywhere. None: each of `offers` can run it.
pub(crate) fn cant(offers: &[Offer]) -> Option<Error> {
    let offer = unable(offers)?;
    Some(if offer.gpu_unusable() {
        Error::new(Kind::Unavailable, "machine_gpu_unusable", no_gpu_line(offer, "run")).remedy("After a driver update, restart the computer.")
            .next(format!("cozy machine show {}", offer.machine))
    } else if offer.no_gpu() {
        Error::new(Kind::Unavailable, "machine_no_gpu", no_gpu_line(offer, "run")).remedy("Run it on a machine with a GPU, or rent one with --on new:<card>.")
            .next("cozy machine rent")
    } else if offer.insufficient_gpus() {
        Error::new(Kind::Unavailable, api::estimate::INSUFFICIENT_GPUS, insufficient_gpus_line(offer, "run"))
            .remedy("Lower --gpus, pick a machine with more GPUs, or rent one with --on new:<card> --gpus N.")
            .next("cozy machine rent")
    } else if offer.memory_small() {
        Error::new(Kind::Unavailable, api::estimate::MEMORY_SMALL, memory_small_line(offer, "run"))
            .remedy("Run it on this computer, or on a machine with more memory.")
    } else {
        let remedy = match offer.roomless.as_ref().is_some_and(|disk| disk.never()) {
            true => "Rent a machine with --on new:<card>.",
            false => "Free up disk space, or rent a machine with --on new:<card>.",
        };
        let refused = Error::new(Kind::Unavailable, "machine_disk_full", no_room_line(offer, "run")).remedy(remedy);
        removals(offer).into_iter().fold(refused, |refused, (command, _)| refused.next(command)).next("cozy machine rent")
    })
}

/// A job placed on `to` because `short`'s disk has no room for its weights, in a line (cl-1175).
pub(crate) fn elsewhere_line(short: &Offer, to: &On, verb: &str) -> String {
    let lacks = crate::bytes(short.short_bytes as f64);
    match short.machine.is_local() {
        true => format!("This computer's disk is {lacks} short for its models, so it {verb}s on {to}."),
        false => format!("{}'s disk is {lacks} short for its models, so it {verb}s on {to}.", short.machine),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn offer(machine: &str) -> Offer {
        Offer {
            machine: On::Machine(machine.into()),
            fits: true,
            refusal: None,
            short_bytes: 0,
            roomless: None,
            width: 1,
            start_at_ms: Some(1_000),
            finish_at_ms: Some(11_000),
            prepare_ms: 0,
            queue_position: 0,
            load: 0,
            serving_gpus: 1,
            busy_gpus: 0,
            basis: Basis::Measured,
            warm: false,
            fetch_bytes: 0,
            quoted_at_ms: 1_000,
            size: JobSize::default(),
            formula_ms: None,
            ready_at_ms: None,
            colocation_hits: 0,
        }
    }

    /// What a render without room says, and what it offers to remove: least recently used first, those that stay last, none it
    /// reads or that's only there; and a disk that could never hold its models, once and clearly (cl-1762).
    #[test]
    fn a_render_without_room_says_what_can_go() {
        const GB: u64 = 1_000_000_000;
        const DAY: i64 = 86_400_000;
        let model = |name: &str, gb: u64, used: i64| v1::Model { model: name.into(), unique_bytes: gb * GB, used_ms: used, ..Default::default() };
        let said = |total: u64, needs: u64, keeps: &[String], here: &[v1::Model]| {
            let frame = v1::StatusFrame {
                disk: Some(v1::Disk { total_bytes: total * GB, free_bytes: 34 * GB, reserve_bytes: 50 * GB, ..Default::default() }),
                models: here.to_vec(),
                ..Default::default()
            };
            let reads = [v1::ModelRef { model: "org/base".into(), ..Default::default() }];
            let offer = Offer { short_bytes: 38 * GB, roomless: Roomless::of(&frame, &reads, needs * GB, 38 * GB).map(Arc::new), ..offer("local") };
            let offer = keeping(&offer, keeps);
            let models: Vec<String> = offer.roomless.iter().flat_map(|disk| &disk.models).map(|model| model.model.clone()).collect();
            let spared = offer.roomless.iter().find_map(|disk| disk.spared());
            (format!("{}{}", no_room_line(&offer, "render"), ways_out(&offer, 30 * DAY)), models.join(" "), spared)
        };
        let here = [model("org/new", 40, 30 * DAY), model("org/base", 60, DAY), model("local/mine", 60, DAY), model("org/old", 30, 9 * DAY), model("org/older", 5, 2 * DAY), model("openuncensored/qwen4-35b-a3b-uncensored", 37, DAY)];
        assert_eq!(said(500, 22, &[], &here), (
            "This needs 22 GB of models, and this computer has no more room. 34 GB is free, and Cozy leaves 50 GB free. Free 38 GB more \
             and it renders here, or render it on a new rental. To free some: `cozy model uninstall org/older` (5 GB, unused for 28 days), \
             `cozy model uninstall org/old` (30 GB, unused for 21 days), `cozy model uninstall org/new` (40 GB, used within the last two \
             hours). To rent a machine for it: `cozy machine rent`.".into(),
            "org/older org/old org/new openuncensored/qwen4-35b-a3b-uncensored".into(),
            None,
        ));
        assert_eq!(said(500, 22, &["org/new".into()], &here).2, None, "others can go first");
        // Its rewriter is needed right after: with only that left, it says so, and the prompt can go as it was written.
        assert_eq!(said(500, 22, &["org/new".into()], &here[..2]), (
            "This needs 22 GB of models, and this computer has no more room. 34 GB is free, and Cozy leaves 50 GB free. The models here are \
             ones it needs itself (Base, New). Free 38 GB more and it renders here, or render it on a new rental. To rent a machine for it: \
             `cozy machine rent`.".into(),
            String::new(),
            Some("New".into()),
        ));
        assert_eq!(said(64, 22, &[], &here), (
            "This needs 22 GB of models, too much for the disk of this computer. It has 64 GB in all, and Cozy leaves 50 GB of it free. It \
             renders on a rental. To rent a machine for it: `cozy machine rent`.".into(),
            String::new(),
            None,
        ));
        // It would fit alone.
        let ahead = v1::StatusFrame { disk: Some(v1::Disk { total_bytes: 120 * GB, free_bytes: 90 * GB, reserve_bytes: 50 * GB, ..Default::default() }), ..Default::default() };
        let offer = Offer { short_bytes: 33 * GB, roomless: Roomless::of(&ahead, &[], 36 * GB, 33 * GB).map(Arc::new), ..offer("local") };
        assert_eq!(no_room_line(&offer, "render"), "This needs 36 GB of models, and other downloads are taking the space. 90 GB is free, and Cozy \
             leaves 50 GB free. It goes on after them if there's enough left, or render it on a new rental.");
        // It wouldn't fit after them either, and what is just coming isn't offered.
        let disk = v1::Disk { total_bytes: 500 * GB, free_bytes: 68 * GB, reclaimable_bytes: 3 * GB, reserve_bytes: 50 * GB, ..Default::default() };
        let coming = v1::Operation { kind: "download".into(), subject: "org/old".into(), ..Default::default() };
        let both = v1::StatusFrame { disk: Some(disk), models: here.to_vec(), activity: vec![coming], ..Default::default() };
        let roomless = Roomless::of(&both, &[], 24 * GB, 8 * GB).unwrap();
        assert!(roomless.models.iter().all(|model| model.model != "org/old"));
        let offer = Offer { short_bytes: 8 * GB, roomless: Some(Arc::new(roomless)), ..offer };
        assert_eq!(no_room_why(&offer), ("This needs 24 GB of models, and this computer has room for 16 GB.".into(), "68 GB is free, 3 GB more can \
             be cleared, other downloads take 5 GB, and Cozy leaves 50 GB free.".into()));
        // It's the budget that has no room, not the disk: what would, one click away. Where the disk hasn't either, that's said first.
        let within = |free: u64| {
            let disk = v1::Disk { total_bytes: 500 * GB, free_bytes: free * GB, reserve_bytes: (free + 45 - 60) * GB, budget_bytes: 60 * GB, ..Default::default() };
            let frame = v1::StatusFrame { disk: Some(disk), ..Default::default() };
            let offer = Offer { short_bytes: 28 * GB, roomless: Roomless::of(&frame, &[], 43 * GB, 28 * GB).map(Arc::new), ..super::tests::offer("local") };
            (no_room_line(&offer, "render"), offer.roomless.as_ref().and_then(|disk| disk.raises()).map(|budget| budget.offered_bytes / GB))
        };
        assert_eq!(within(240), ("This needs 28 GB more than the 60 GB that Cozy's models may use here. They take 45 GB now. 240 GB is free. Let them use \
             90 GB and it renders here, or render it on a new rental.".into(), Some(90)));
        assert_eq!(within(80), ("This needs 43 GB of models, and this computer has room for 30 GB. 80 GB is free, and Cozy leaves 50 GB free. Free 13 GB \
             more and it renders here, or render it on a new rental.".into(), None));
        // What Cozy clears within a budget by itself is counted as gone, so only what it keeps is offered.
        let held = |model: &str, going_bytes: u64| v1::Model {
            model: model.into(), unique_bytes: 9 * GB, checkpoints: vec![v1::Checkpoint { held_bytes: 9 * GB, going_bytes, ..Default::default() }], ..Default::default()
        };
        let disk = v1::Disk { total_bytes: 500 * GB, free_bytes: 240 * GB, reserve_bytes: 225 * GB, budget_bytes: 60 * GB, ..Default::default() };
        let frame = v1::StatusFrame { disk: Some(disk), models: vec![held("org/goes", 9 * GB), held("org/stays", 0)], ..Default::default() };
        let offered = Roomless::of(&frame, &[], 43 * GB, 28 * GB).unwrap().models;
        assert_eq!(offered.iter().map(|model| model.model.as_str()).collect::<Vec<_>>(), ["org/stays"]);
    }

    /// A fast machine in a ten-minute video against a slow idle one (cl-1607).
    #[test]
    fn a_question_goes_to_a_busy_machine_only_if_it_pauses_there() {
        let picture = |name: &str, answer_ms: f64, most: v1::Priority| Picture {
            on: On::Machine(name.into()),
            name: name.into(),
            frame: v1::StatusFrame {
                node: v1::NodeStatus { phase: v1::NodePhase::Ready, ..Default::default() },
                serving_gpus: 1,
                gpus: vec![v1::Gpu { name: "RTX 4090".into(), memory_bytes: 24 << 30, ..Default::default() }],
                environments: vec![v1::Environment {
                    package: "org/chat".into(),
                    release: "1.0.0".into(),
                    functions: vec![v1::HeldFunction { entrypoint: "write".into(), timed_as: "org/chat/write".into(), widths: vec![1] }],
                    ..Default::default()
                }],
                times: Some(
                    [("org/chat/write", answer_ms), ("org/video/generate", 600_000.0)]
                        .map(|(function, ms)| v1::Timed {
                            function: function.into(),
                            runs: vec![v1::TimedRun { width: 1, ms, ..Default::default() }],
                            ..Default::default()
                        })
                        .into(),
                ),
                ..Default::default()
            },
            ready_at_ms: None,
            ahead: vec![],
            most,
            references: Arc::default(),
        };
        let goes_to = |most: v1::Priority| {
            let mut busy = picture("busy", 2_000.0, most);
            busy.frame.gpus[0].tier2_yield_eta_ms = Some(1_200);
            busy.frame.queue = Some(vec![v1::Queued {
                run: "video".into(),
                function: "org/video/generate".into(),
                widths: vec![1],
                running: true,
                width: 1,
                gpu_at_unix_ms: 1_000,
                ..Default::default()
            }]);
            let question = crate::plan::Job {
                ask: v1::EstimateJob { key: "0".into(), function: "org/chat/write@1.0.0".into(), gpu: true, priority: v1::Priority::Interactive, ..Default::default() },
                priors: vec![],
                machines: vec![0, 1],
                needs: vec![],
                after_at_ms: None,
                after_untimed: false,
                stay: None,
                cost: None,
            };
            let placed = crate::plan::plan(&[busy, picture("idle", 20_000.0, v1::Priority::Interactive)], &[question], 1_000);
            placed[0].chosen.as_ref().map(|(_, offer)| offer.machine.to_string())
        };
        assert_eq!(goes_to(v1::Priority::Interactive).as_deref(), Some("busy"));
        assert_eq!(goes_to(v1::Priority::Normal).as_deref(), Some("idle"));
    }

    #[test]
    fn soonest_normalizes_load_by_serving_gpus_on_tie() {
        // 1-GPU pod `gremmy` (1/1 saturated) vs 8-GPU pod `omega` (1/8 busy) and 2-GPU `zodd` (1/2 busy).
        let mut gremmy = offer("gremmy");
        gremmy.serving_gpus = 1;
        gremmy.load = 1;
        gremmy.busy_gpus = 1;

        let mut zodd = offer("zodd");
        zodd.serving_gpus = 2;
        zodd.load = 1;
        zodd.busy_gpus = 1;

        let mut omega = offer("omega");
        omega.serving_gpus = 8;
        omega.load = 1;
        omega.busy_gpus = 1;

        let all_offers = [gremmy.clone(), zodd.clone(), omega];
        let picked = soonest(&all_offers, 1_000).expect("picked");
        assert_eq!(picked.machine, On::Machine("omega".into()));

        let two_offers = [gremmy, zodd];
        let picked_two = soonest(&two_offers, 1_000).expect("picked");
        assert_eq!(picked_two.machine, On::Machine("zodd".into()));
    }

    #[test]
    fn soonest_prefers_warm_and_cached_and_more_free_gpus_over_alphabetical_order() {
        // Warm pod beats alphabetically earlier cold pod within tie window.
        let cold_alpha = offer("alpha");
        let mut warm_zodd = offer("zodd");
        warm_zodd.warm = true;
        let warm_offers = [cold_alpha.clone(), warm_zodd];
        let picked = soonest(&warm_offers, 1_000).expect("picked");
        assert_eq!(picked.machine, On::Machine("zodd".into()));

        // On-disk (fetch_bytes == 0) beats downloading pod on untimed/tie quote.
        let mut needs_download = offer("alpha");
        needs_download.fetch_bytes = 20 << 30;
        let cached = offer("zodd");
        let cached_offers = [needs_download, cached];
        let picked_cached = soonest(&cached_offers, 1_000).expect("picked");
        assert_eq!(picked_cached.machine, On::Machine("zodd".into()));

        // Between equally idle cold pods, multi-GPU pod beats alphabetically earlier 1-GPU pod.
        let mut idle_2 = offer("zodd");
        idle_2.serving_gpus = 2;
        let wide_offers = [cold_alpha, idle_2];
        let picked_wide = soonest(&wide_offers, 1_000).expect("picked");
        assert_eq!(picked_wide.machine, On::Machine("zodd".into()));
    }

    #[test]
    fn insufficient_gpus_is_unable_and_produces_actionable_refusal() {
        let mut refused = offer("keena");
        refused.fits = false;
        refused.refusal = Some(v1::Reason {
            code: api::estimate::INSUFFICIENT_GPUS.into(),
            message: "it has 1 GPU in service, and this run asked for 4 GPUs".into(),
            origin: "machine".into(),
            ..Default::default()
        });
        assert!(refused.insufficient_gpus());
        assert!(refused.unable());
        let line = unable_line(&refused, "run");
        assert!(line.contains("keena has 1 GPU in service, and this run asked for 4 GPUs"));
        assert!(line.contains("lower --gpus"));
        let err = cant(&[refused]).expect("cant error");
        assert_eq!(err.code, api::estimate::INSUFFICIENT_GPUS);
    }

    /// cr-760: no machine is offered for it, nothing would be downloaded, and it doesn't wait for another machine.
    #[test]
    fn a_job_that_its_package_wont_do_is_refused_by_every_offer() {
        let no = v1::Reason { code: "invalid_request".into(), message: "up to 12 seconds".into(), origin: "request".into(), ..Default::default() };
        let mut offers = [Offer { fetch_bytes: 38 << 30, ..offer("keena") }, Offer { short_bytes: 5 << 30, fits: false, ..offer("zodd") }];
        refuse(&mut offers, None);
        assert!(offers[0].fits && offers[0].fetch_bytes > 0);
        refuse(&mut offers, Some(&no));
        for offer in &offers {
            assert_eq!((offer.fits, offer.fetch_bytes, offer.refusal.as_ref(), offer.unable()), (false, 0, Some(&no), false), "{}", offer.machine);
        }
        assert!(soonest(&offers, 0).is_none() && cant(&offers).is_none());
    }

    /// cl-1585: said as its machine says it, with what to do, and never as a disk that lacks 0 bytes.
    #[test]
    fn an_encrypted_projects_job_says_which_machine_has_too_little_memory() {
        let frame = v1::StatusFrame { files_memory_bytes: Some(64 << 20), ..Default::default() };
        let ask = v1::EstimateJob { function: "org/pkg/generate@1.0.0".into(), files_bytes: 512 << 20, ..Default::default() };
        let quote = api::estimate::quote(&frame, 1_000, &[ask], &Default::default()).remove(0);
        let small = Offer { fits: quote.fits, refusal: quote.refusal, ..offer("keena") };
        assert_eq!(unable(&[offer("zodd"), small.clone()]).map(|held| held.needs()), Some("more memory"));
        assert_eq!(unable_line(&small, "render"), "keena has room for 67 MB of an encrypted project's files, which it keeps only in memory, and this run needs up to 537 MB: render it on a machine with more memory.");
        assert_eq!(cant(&[small]).unwrap().code, "machine_memory_small");
    }

    #[test]
    fn soonest_prefers_machine_colocated_with_remote_artifact_when_it_fits() {
        let mut fast_other = offer("alpha");
        fast_other.finish_at_ms = Some(8_000);
        fast_other.colocation_hits = 0;

        let mut colocated = offer("beta");
        colocated.finish_at_ms = Some(12_000);
        colocated.colocation_hits = 1;

        let offers = [fast_other.clone(), colocated.clone()];
        let picked = soonest(&offers, 1_000).expect("picked");
        assert_eq!(picked.machine, On::Machine("beta".into()));

        // If the colocated machine cannot fit the downstream model, placement falls back to `alpha`.
        colocated.fits = false;
        let fallback_offers = [fast_other, colocated];
        let fallback = soonest(&fallback_offers, 1_000).expect("fallback");
        assert_eq!(fallback.machine, On::Machine("alpha".into()));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn encrypted_project_never_placed_on_peers_across_all_paths() {
        let dir = tempfile::tempdir().unwrap();
        let home = platform::paths::Home::under(&dir.path().join("cozy"));
        home.open().unwrap();
        std::fs::create_dir_all(home.calcifer()).unwrap();
        let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
        let config = api::config::Config {
            hub_url: api::config::Origin::parse("http://127.0.0.1:9").unwrap(),
            ..Default::default()
        };
        let machines = crate::machines::Machines::start(calcifer.clone(), home.clone(), dir.path(), &config);
        let api = crate::api::Api::new(calcifer.clone(), machines, "placement-test");

        // Seed Ready `local`, Ready `peer-compute` (Compute), and Ready `peer-vault` (VaultPeer).
        let link_compute = home.link_key(&[1u8; 32]);
        let link_vault = home.link_key(&[2u8; 32]);
        std::fs::create_dir_all(home.links_dir()).unwrap();
        std::fs::write(&link_compute, b"test").unwrap();
        std::fs::write(&link_vault, b"test").unwrap();

        calcifer
            .put_machine(&crate::store::MachineRow {
                name: "local".into(),
                kind: api::calcifer::MachineKind::Local,
                trust: crate::store::Trust::Own,
                hub: String::new(),
                rental_id: None,
                endpoint: Some(crate::store::Endpoint {
                    worker_id: "sha256:0000000000000000000000000000000000000000000000000000000000000000".into(),
                    address: "in-process://local".into(),
                    addresses: vec![],
                    pin: [0u8; 32],
                }),
                key: home.owner_key(),
                state: api::calcifer::MachineState::Ready,
                served: true,
                reason: None,
                tier: None,
            })
            .unwrap();
        for (name, pin, key, tier) in [
            ("peer-compute", [1u8; 32], link_compute, api::machine::PeerTier::Compute),
            ("peer-vault", [2u8; 32], link_vault, api::machine::PeerTier::VaultPeer),
        ] {
            calcifer
                .put_machine(&crate::store::MachineRow {
                    name: name.into(),
                    kind: api::calcifer::MachineKind::Peer,
                    trust: crate::store::Trust::Peer,
                    hub: String::new(),
                    rental_id: None,
                    endpoint: Some(crate::store::Endpoint {
                        worker_id: api::ids::Digest::from_bytes(pin).to_string(),
                        address: "127.0.0.1:9443".into(),
                        addresses: vec!["127.0.0.1:9443".into()],
                        pin,
                    }),
                    key,
                    state: api::calcifer::MachineState::Ready,
                    served: true,
                    reason: None,
                    tier: Some(tier),
                })
                .unwrap();
        }

        // A question is quoted as urgent as its engine will run it.
        let most = ["local", "peer-vault", "peer-compute"].map(|name| most_urgent(calcifer.store(), name));
        assert_eq!(most, [v1::Priority::Interactive, v1::Priority::Interactive, v1::Priority::Normal]);

        let _serial = crate::project::vault::locking_tests::VAULT_TEST_SERIAL.lock().await;
        let vault = crate::project::vault::locking_tests::open_test_vault(&api, dir.path(), "enc-proj", "one");
        let enc_dir = vault.root.clone();
        let enc_str = enc_dir.to_string_lossy().to_string();
        let plain_dir = dir.path().join("plain-proj");
        std::fs::create_dir_all(&plain_dir).unwrap();
        crate::project::made_new(&api, &plain_dir, "Plain", false).unwrap();
        let plain_str = plain_dir.to_string_lossy().to_string();

        // 1. Naming no machine, an encrypted project never gets a peer, and any other project does.
        let peers = [On::Machine("peer-compute".into()), On::Machine("peer-vault".into())];
        let unnamed = candidates(&api, &Work::for_project(Some(&enc_str))).unwrap().machines;
        assert!(!unnamed.iter().any(|on| peers.contains(on)), "{unnamed:?}");
        let unnamed = candidates(&api, &Work::for_project(Some(&plain_str))).unwrap().machines;
        assert!(peers.iter().all(|peer| unnamed.contains(peer)), "{unnamed:?}");

        // 2. Named `--on peer-compute` and `--on peer-vault` on encrypted project: refused, and `local` offered where it can render.
        for peer in ["peer-compute", "peer-vault"] {
            let named = [On::Machine(peer.into())];
            let res = candidates(&api, &Work::named(Some(&enc_str), &named));
            if !platform::Os::CURRENT.local_inference() {
                let err = res.unwrap_err();
                assert_eq!(err.code, "encrypted_project_peer_forbidden");
                assert!(err.message.contains("--on new:<card>"), "{}", err.message);
                continue;
            }
            let err = res.unwrap_err();
            assert_eq!((err.code.as_str(), err.message.as_str()), ("encrypted_project_peer_forbidden", encrypted_peer_warning(peer).as_str()));
            assert!(err.remedy.as_ref().is_some_and(|remedy| remedy.contains("Run it on local")));
        }

        // 3. cl-1585: nor does it get one of its own machines whose memory can go to a disk, or that doesn't say. Any other project does.
        use v1::Swap::{Disk, Off, Unknown, Zram};
        let rental = On::Machine("rental".into());
        calcifer.put_machine(&crate::store::MachineRow { name: "rental".into(), kind: api::calcifer::MachineKind::Rental, rental_id: Some("r-1".into()), ..calcifer.store().machine("local").unwrap().unwrap() }).unwrap();
        for (swap, goes) in [(Some(Off), true), (Some(Zram), true), (Some(Disk), false), (Some(Unknown), false), (None, false)] {
            api.machines.record_test_frame("rental", v1::StatusFrame { files_memory_bytes: Some(1 << 30), swap, ..Default::default() });
            let engine_before_both = v1::StatusFrame { node: v1::NodeStatus { phase: v1::NodePhase::Ready, ..Default::default() }, ..Default::default() };
            let row = calcifer.store().machine("rental").unwrap().unwrap();
            assert!(may_leave_ram(&row, &engine_before_both).is_some() && may_leave_ram(&row, &Default::default()).is_none(), "it's still starting");
            let named = std::slice::from_ref(&rental);
            let got = candidates(&api, &Work::for_project(Some(&enc_str))).unwrap();
            assert_eq!(got.machines.contains(&rental), goes, "{swap:?}");
            // Said without being named too, as only this computer is left.
            assert_eq!(got.warnings.iter().filter(|said| said.starts_with("rental ")).count(), usize::from(!goes), "{swap:?}: {:?}", got.warnings);
            assert_eq!(got.warnings.iter().any(|said| said.contains("`cozy machine update rental`")), swap.is_none(), "{swap:?}: {:?}", got.warnings);
            // Named, it's that one or none; beside one that can take it, that one.
            match candidates(&api, &Work::named(Some(&enc_str), named)) {
                Ok(got) => assert_eq!((goes, got.machines), (true, named.to_vec()), "{swap:?}"),
                Err(e) => assert!(!goes && e.code == "machine_swaps" && e.message.starts_with("rental "), "{swap:?}: {e:?}"),
            }
            if platform::Os::CURRENT.local_inference() {
                let both = [rental.clone(), On::Machine("local".into())];
                assert_eq!(candidates(&api, &Work::named(Some(&enc_str), &both)).unwrap().machines, both[usize::from(!goes)..], "{swap:?}");
            }
            assert!(candidates(&api, &Work::named(Some(&plain_str), named)).unwrap().machines.contains(&rental));
        }

        // 4. `verify_project_machine` refuses both peers for encrypted project, allows `local`.
        assert!(verify_project_machine(calcifer.store(), "enc-id", &enc_dir, "peer-compute").is_err());
        assert!(verify_project_machine(calcifer.store(), "enc-id", &enc_dir, "peer-vault").is_err());
        assert!(verify_project_machine(calcifer.store(), "enc-id", &enc_dir, "local").is_ok());
        assert!(verify_project_machine(calcifer.store(), "plain-id", &plain_dir, "peer-compute").is_ok());
    }
}
