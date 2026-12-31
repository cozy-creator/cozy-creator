//! Published packages and their models, prepared from a Hub by name (th-245) and reused:
//! held installations and anonymous model resolutions avoid Hub reads. Capability-backed model
//! reads verify their current root authority before reusing local bytes. Every package runs
//! natively via Strassen (`gpu-worker`) with zero Python and zero `uv`.
use crate::{
    stored,
    gpu_service::{Plan, Pool, ModelGrant},
    hub::{self, Catalog},
    journal::{Installation, Preparation},
    objects::Refused,
    plans,
    service::Service,
};
use ::api::hub::release::{self, Checked, Release};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fs::{self, File, OpenOptions},
    io::{self, Read as _, Write as _},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use crate::{
    held_models::Pulled,
    origin::{self, Machine},
    stop::Stop,
    storage::{self, Store},
};
use tensorfs::sha256;
use tensorfs::{
    err::{Code, Refusal},
    fetch::{Hardware, Landed, Progress as Counted, Wanted},
    format::{Dtype, Header, ObjectRef},
    store::retention::Hold,
};

/// Headers made from a request's own sources, each with the source it named.
pub(crate) type Imported = BTreeMap<String, String>;

pub(crate) struct Prepared {
    pub installation: Installation,
    pub plan: Option<Plan>,
    /// Why the Hub passed over a better lane for the run, held with its resolution.
    pub warnings: Vec<String>,
    /// The checkpoints made from the sources its request names (`hf://`, `civitai://`), each header's source.
    pub imported: Imported,
    /// Its plan's checkpoints, open from the moment each resolved: the store keeps them until whoever takes these (the run's
    /// fetch, then its executor) holds them (tfs-302: a model resolved for a run was evicted before its fetch held it).
    pub held: Vec<tensorfs::store::Checkpoint>,
    /// Store holds pinning every prepared checkpoint continuously across handoff to `Fetch`.
    pub holds: Vec<Arc<Hold>>,
}

pub(crate) type Module = Box<dyn Fn() -> io::Result<Option<crate::ephemeral::Part>> + Send + Sync>;

pub(crate) struct Request {
    /// The run this prepares for: a run waiting on its install is told so by this id.
    pub run: String,
    /// The run's Hub: a release and a Hub-named model need it; held code and models do not.
    pub source: Option<hub::Source>,
    pub package: String,
    /// Empty: the newest this signer holds, else the Hub's newest. Whether a held one was yanked
    /// is its controller's to know: Calcifer names a release.
    pub release: String,
    /// The release digest its files must have (a project's lock, Calcifer's kept card; xs-196); empty: none.
    pub digest: String,
    /// Unpublished code this machine already holds, in place of the release.
    pub installed: Option<Installation>,
    /// The account an unpublished package's org-relative model names belong to.
    pub owner: String,
    /// Provider tokens for source models (memory only).
    pub providers: Providers,
    pub entrypoint: String,
    pub choices: Vec<stored::ModelChoice>,
    /// 0 selects the widest supported machine group; otherwise exactly this many GPUs.
    pub gpus: u32,
    /// The main model's lane; empty lets the Hub pick for the hardware.
    pub lane: String,
    /// Its place in this machine's install and download lines (`origin::priority`): its run's.
    pub order: u64,
    /// The release's install card as its controller sent it (cl-1127): installed from in place of the Hub's plan.
    pub card: Option<Vec<u8>>,
    /// Opens the `.wasm` module that was sent with `card`, if one was.
    pub module: Option<Module>,
    /// The request payload (`Value::Null` when none, e.g. warm sets) used to evaluate `needs`
    /// predicates on `on_demand` model slots so unneeded slots skip Hub resolution and warnings.
    pub input: Value,
}

impl Request {
    /// The run's Hub, for `what`: refused when the run carries no Hub access.
    fn hub(&self, what: &str) -> Result<&hub::Source, Failure> {
        let absent = || ("hub_access_absent", format!("This run uses {what}, and the computer that sent it isn't signed in to the Hub. Sign in to the Hub there, then run it again."));
        self.source.as_ref().ok_or_else(absent)
    }

    /// The built-in it names: this Cozy's own runs, whatever release or card was sent. None for a `.wasm` package.
    fn builtin(&self) -> Option<&'static api::builtins::BuiltinPackage> {
        let wasm = self.card.as_deref().is_some_and(|card| card_wasm_sha256(card).is_some());
        api::builtins::find(&self.package).filter(|_| !wasm)
    }

    /// Its Hub's origin key; empty without one.
    fn origin(&self) -> String {
        self.source.as_ref().and_then(|source| hub::origin_key(&source.origin)).unwrap_or_default()
    }
}

/// A Hub checkpoint as a run names it (th-245): `model` at `release` (empty: the newest) in
/// `lane` (empty: the Hub's pick for the hardware), or by hash (`tree` and no release): a checkpoint,
/// or a bare header (no tree). Resolved, it carries the release, lane and checkpoint the Hub named,
/// that checkpoint's header (the checkpoint's id on this machine), and why a better lane was passed
/// over.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Named {
    pub model: String,
    pub release: String,
    pub lane: String,
    /// The checkpoint; a run's hash names one before it resolves (its length 0 when unsaid).
    pub tree: Option<ObjectRef>,
    /// The checkpoint's cozytensors header, once resolved.
    pub header: Option<ObjectRef>,
    pub reasons: Vec<String>,
}

impl Named {
    pub(crate) fn tree(&self) -> Result<&ObjectRef, Failure> {
        self.tree.as_ref().ok_or_else(|| unresolved(self))
    }

    pub(crate) fn header(&self) -> Result<&ObjectRef, Failure> {
        self.header.as_ref().ok_or_else(|| unresolved(self))
    }

    /// `model@release lane`, or `model@sha256:… lane` for a checkpoint by hash.
    fn shown(&self) -> String {
        let at = match (&self.release, &self.tree) {
            (release, _) if !release.is_empty() => release.clone(),
            (_, Some(tree)) => tree.id(),
            _ => "newest".into(),
        };
        format!("{}@{at} {}", self.model, self.lane).trim_end().to_owned()
    }
}

fn unresolved(named: &Named) -> Failure {
    ("model_resolution_failed", format!("{} is not resolved", named.shown()))
}

/// The caller's provider tokens; empty reads public sources anonymously.
#[derive(Clone, Default)]
pub(crate) struct Providers {
    pub huggingface: String,
    pub civitai: String,
}

/// The tokens are never printed.
impl std::fmt::Debug for Providers {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Providers").finish_non_exhaustive()
    }
}


/// Where a preparation's stage and bytes are reported as they change.
pub(crate) type Observer = Box<dyn Fn(&str, u64, u64) + Send + Sync>;
/// How far a job's run's readers read another run, by its caller's id (`others::read_by`).
pub(crate) type Reads = Box<dyn Fn(&str) -> crate::others::Read + Send + Sync>;

/// How far the readers of `sender`'s run in this scope read another run: what the words its job says name (cl-1217, cl-1223).
pub(crate) fn reads_of(engine: &Arc<crate::execution::Engine>, sender: &str) -> Option<Reads> {
    let (engine, sender, project) = (engine.clone(), sender.to_owned(), crate::private_io::current());
    Some(Box::new(move |id: &str| crate::others::read_by(&engine, &sender, project.as_ref(), id)))
}

/// Where a preparation says the install it waits on: its item's id in the machine's list and its package, then none.
pub(crate) type Installs = Box<dyn Fn(Option<(&str, &str)>) + Send + Sync>;

/// Run `run` told the installs it waits on (`Engine::observe_install`); none for no run.
pub(crate) fn installs_of(engine: &Arc<crate::execution::Engine>, run: &str) -> Option<Installs> {
    let (engine, run) = (engine.clone(), run.to_owned());
    (!run.is_empty()).then(|| {
        Box::new(move |install: Option<(&str, &str)>| {
            if let Err(error) = engine.observe_install(&run, install) {
                crate::private_io::failed(&engine, &run, "the install it waits on was not shown", &error);
            }
        }) as Installs
    })
}

/// How long a resolve's read of a checkpoint's structure goes before its run says what it waits behind (cl-1185).
const SAY_AHEAD: std::time::Duration = std::time::Duration::from_secs(3);

#[derive(Default)]
pub(crate) struct Job {
    /// The stage its byte counts are reported under.
    pub(crate) stage: Mutex<String>,
    pub(crate) observer: Option<Observer>,
    /// Its run's stop: a cancel ends its downloads and installs.
    pub(crate) stop: Option<Stop>,
    /// Its run, and how that run is told what it waits for (`Engine::waiting`).
    pub(crate) caller: crate::execution::RunName,
    pub(crate) waiting: Option<Box<dyn Fn(Option<String>) + Send + Sync>>,
    /// How far its run's own readers read run `id` (a caller's id): what it waits behind names no other project's run (cl-1217).
    pub(crate) reads: Option<Reads>,
    /// How its run is told the machine's install it waits on while another job builds it (`Engine::observe_install`): the item's
    /// id and its package; none once it no longer waits.
    pub(crate) installs: Option<Installs>,
    /// What the machine lists it doing now for its run (`activity`), which its stages move.
    pub(crate) within: Mutex<Option<crate::activity::Waiting>>,
    /// Its run's place in this machine's install and download lines (`origin::priority`).
    pub(crate) order: u64,
    /// Makes room for a model that comes for its run from elsewhere, or for an adapter, if it may come (`Service::room_for`).
    pub(crate) imports: Option<Box<dyn Fn(crate::reclaim::Coming) -> Result<(), String> + Send + Sync>>,
    /// The checkpoints its resolutions landed, open until its preparation's plan holds them (`Prepared::held`).
    pub(crate) held: Mutex<Vec<tensorfs::store::Checkpoint>>,
}
impl Job {
    /// What ends its waits: its run's stop, or `machine`'s for what is read ahead of a call, which has none.
    fn ends<'a>(&'a self, machine: &'a Machine) -> &'a Stop {
        self.stop.as_ref().unwrap_or(machine.ended())
    }

    fn set(&self, stage: String, moved: u64, total: u64) {
        if let Some(observe) = &self.observer {
            observe(&stage, moved, total);
        }
        if let Some(within) = &*self.within.lock().unwrap() {
            within.moved(&stage, moved, total);
        }
        *self.stage.lock().unwrap() = stage;
    }
    /// Its stages move the machine's `kind` of `subject` for its run until what this answers drops. One another job moves keeps
    /// that job's stage until this one's moves it.
    pub(crate) fn within(&self, kind: crate::activity::Kind, subject: &str) -> Within<'_> {
        let wait = crate::activity::wait(kind, subject, self.caller.sent_as());
        wait.joins(&self.stage.lock().unwrap());
        Within(self, self.within.lock().unwrap().replace(wait))
    }
    /// Its run waits on the machine's install of `package`, which another job builds, until what this answers drops (cl-1218): it is
    /// one of the jobs that install lists, once however many wait, and its run says it waits on it, with no stage of its own.
    pub(crate) fn awaits(&self, package: &str) -> Awaited<'_> {
        let wait = crate::activity::wait(crate::activity::Kind::Install, package, self.caller.sent_as());
        if let Some(tell) = &self.installs {
            tell(Some((wait.shown(), package)));
        }
        Awaited(self, wait)
    }
    pub(crate) fn waiting(&self, reason: Option<String>) {
        if let Some(waiting) = &self.waiting {
            waiting(reason);
        }
    }
    pub(crate) fn reads(&self, id: &str) -> crate::others::Read {
        self.reads.as_ref().map_or(crate::others::Read::No, |reads| reads(id))
    }
    pub(crate) fn stage(&self, stage: String) {
        self.set(stage, 0, 0);
    }
    fn bytes(&self, moved: u64, total: u64) {
        let stage = self.stage.lock().unwrap().clone();
        if let Some(observe) = &self.observer {
            observe(&stage, moved, total);
        }
        if let Some(within) = &*self.within.lock().unwrap() {
            within.moved(&stage, moved, total);
        }
    }
}

/// A job waiting on an install another job builds, until this drops.
pub(crate) struct Awaited<'a>(&'a Job, #[allow(dead_code)] crate::activity::Waiting);
impl Drop for Awaited<'_> {
    fn drop(&mut self) {
        if let Some(tell) = &self.0.installs {
            tell(None);
        }
    }
}

/// A job within one operation, until this drops: then within what it was before.
pub(crate) struct Within<'a>(&'a Job, Option<crate::activity::Waiting>);
impl Drop for Within<'_> {
    fn drop(&mut self) {
        *self.0.within.lock().unwrap() = self.1.take();
    }
}

pub(crate) type Failure = (&'static str, String);

/// What a model is made from: a source a run names, or a file written to this machine
/// (`object://sha256:<hex>/<name>`), the only way a local file reaches it.
#[derive(Clone, Copy)]
pub(crate) enum ModelSource<'a> {
    Named(&'a str),
    Written { file: &'a Path, object: &'a str },
}

/// A source a run names: `hf://`, `civitai://`, an https URL, or a file written to this machine
/// (`object://`, `input://`). A path on the machine is refused: no request reads a machine's files.
pub(crate) fn named_source(source: &str) -> Result<(), Failure> {
    let local = !source.trim().is_empty() && matches!(tensorfs::hf_remote::parse(source), Ok(tensorfs::hf_remote::Spec::Local(_)));
    if local && !source.starts_with("object://") && !source.starts_with("input://") {
        return Err(("local_model_path_refused", format!(
            "{source:?} is a path on the machine, and a run never names a machine's file as a model: \
             upload the file (`cozy model upload <file> <name>`), which sends its bytes as an object:// input")));
    }
    Ok(())
}

/// A preparation its run's cancel stopped.
pub(crate) const CANCELED: &str = "preparation_canceled";
fn canceled() -> Failure {
    (CANCELED, "The run was canceled while it was getting ready.".into())
}

/// A lookup the network could not answer for now: no name resolution, a link refused, reset or
/// silent, the Hub's 5xx. A definite answer (absent, private, refused, malformed) is never this.
pub(crate) const UNREACHABLE: &str = "hub_unreachable";
/// On a person's own computer, a model that isn't here and [`UNREACHABLE`]: an answer, not waited on. A slot the call may never read
/// stays unbound for it, until the next plan.
pub(crate) const NEEDS_CONNECTION: &str = "model_needs_connection";
/// A model of a run that came without a sign-in isn't here ([`hub::Local::Signs`]): the run waits for one.
pub(crate) const NEEDS_SIGN_IN: &str = "model_needs_sign_in";

/// `prepare` asked again while the network leaves it unanswered ([`UNREACHABLE`]), by the one retry rule
/// (`tensorfs::fetch::Backoff`): its cancel ends the wait, and the run watchs each attempt and why. Nothing has executed, so
/// asking again re-executes nothing, and what an earlier ask resolved is held. A hint (no run to
/// stop) is asked once, and so is one that no connection came about for, `offline`: what's missing then is said at once.
pub(crate) fn patiently<T>(engine: &crate::execution::Engine, job: &Job, offline: impl Fn() -> bool, mut prepare: impl FnMut() -> Result<T, Failure>) -> Result<T, Failure> {
    let Some(stop) = &job.stop else { return prepare() };
    let mut backoff = tensorfs::fetch::Backoff::call();
    loop {
        let why = match prepare() {
            Err((UNREACHABLE, why)) if !offline() => why,
            answered => return answered,
        };
        let Some((wait, said)) = backoff.again(&format!("can't connect: {why}"), false, None) else {
            let spent = backoff.spent(&format!("Couldn't connect ({why})"));
            return Err((UNREACHABLE, format!("{spent}. Nothing else is wrong with this run, so run it again once the connection is back.")));
        };
        let run = job.caller.to_string();
        tracing::warn!(%run, "can't connect, asked again in {:.0} s{}", wait.as_secs_f64(), crate::private_io::openly(engine, &run, format_args!(": {why}")));
        job.stage(said.clone());
        job.waiting(Some(said));
        if !stop.sleep(wait) {
            job.waiting(None);
            return Err(canceled());
        }
        // Asked again: what it does now is what it shows.
        job.waiting(None);
    }
}

/// Deduplication key for background `name-refresh` threads: `(vault_scope, private_project_id, name)`.
type RefreshKey = (Option<String>, Option<String>, String);

/// Prepares and caches published native generations and their models from a Hub.
pub(crate) struct Publisher {
    machine: Arc<Machine>,
    store: Arc<Store>,
    /// One maker per source: a second asker waits, then finds it held (runs 5393/5394).
    making: crate::one_per::OnePer<String>,
    /// The run preparing each native generation identity, which a second run waits for.
    building: Mutex<HashMap<String, String>>,
    /// The held names being read again at their Hub (`resolve`), keyed per scope so distinct
    /// vault or private-workspace scopes never suppress each other's refresh.
    refreshing: Arc<Mutex<BTreeSet<RefreshKey>>>,
}

/// How long a held answer stands (a name the Hub resolved, a preparation made of such answers)
/// before the run that uses it has it read again, in the background: a publish, yank or new lane
/// reaches this machine within it, and a warm run never waits on the Hub (minimal-submit-path).
const FRESH: Duration = Duration::from_secs(10 * 60);

/// The rule the Hub's held answers were asked under: one moved asks again.
const RESOLVE: &str = "resolve-v2";

/// What a capability's reads resolved to (`Publisher::resolve`), by it and the name and hardware asked, and when: kept `ASKED_FOR`.
type AnswerSlot = Arc<Mutex<Option<(Instant, Answer)>>>;
static ASKED: std::sync::LazyLock<Mutex<HashMap<String, AnswerSlot>>> = std::sync::LazyLock::new(Mutex::default);
const ASKED_FOR: Duration = Duration::from_secs(300);

fn keep_answer(slot: &AnswerSlot) -> bool {
    // Every caller holds an Arc while asking, including calls that release the slot lock
    // during the Hub request. An unshared empty slot is a failed or abandoned request.
    Arc::strong_count(slot) > 1
        || slot.try_lock().map_or(true, |answer| answer.as_ref().is_some_and(|(at, _)| at.elapsed() < ASKED_FOR))
}

/// A name as its Hub resolved it, with the hardware it was asked for. Free VRAM moves, and the first answer stands while it
/// does, so one chat keeps its lane, until free VRAM would pick another (`dated`).
#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct Answer {
    release: String,
    lane: String,
    #[serde(rename = "commit")]
    checkpoint: ObjectRef,
    header: ObjectRef,
    reasons: Vec<String>,
    hardware: Hardware,
}
impl Answer {
    fn ask(machine: &Machine, source: &hub::Source, named: &Named, hardware: &Hardware) -> Result<Self, Failure> {
        let r = origin::resolve(machine, source, &named.model, &named.release, &named.lane, hardware)
            .map_err(|e| not_there(source, named, e))?;
        Ok(Self { release: r.release, lane: r.lane, checkpoint: r.checkpoint, header: r.header, reasons: r.reasons, hardware: hardware.clone() })
    }
    /// Free VRAM would pick another lane now: it lowered this one and more is free, or this one no longer fits.
    fn dated(&self, store: &Store, hardware: &Hardware) -> bool {
        let (Some(then), Some(now)) = (self.hardware.free_vram, hardware.free_vram) else {
            return false;
        };
        /// Other programs take and give back less than this all the time.
        const NEWS: u64 = 256 << 20;
        // Asked with 0, which a Hub reads as a size not given.
        if then == 0 {
            return true;
        }
        if now.abs_diff(then) < NEWS {
            return false;
        }
        (now > then && lowered(&self.reasons)) || (now < then && gpu_bytes(store, &self.header.id()).is_none_or(|needs| needs > now))
    }
}

/// The lane held still runs without its Hub.
fn stays(held: Answer, hardware: &Hardware, (code, _): Failure) -> Answer {
    tracing::warn!(code, "a model stays in {}, though {:?} bytes are free", held.lane, hardware.free_vram);
    held
}

/// An identity's builder, forgotten however the build ends.
struct Building<'a>(&'a Mutex<HashMap<String, String>>, String);
impl Drop for Building<'_> {
    fn drop(&mut self) {
        self.0.lock().unwrap().remove(&self.1);
    }
}

impl Publisher {
    pub(crate) fn new(machine: Arc<Machine>) -> Arc<Self> {
        Arc::new(Self {
            store: machine.store().clone(),
            machine,
            making: Default::default(),
            building: Mutex::new(HashMap::new()),
            refreshing: Arc::default(),
        })
    }

    /// One run's preparation on the calling thread, reported through `observe`: a held
    /// installation and resolution answer at once; one the network leaves unanswered waits for it
    /// (`patiently`).
    pub(crate) fn prepare_now(
        &self,
        service: &Arc<Service>,
        actor: &str,
        request: &Request,
        observe: Option<Observer>,
        stop: Option<&Stop>,
    ) -> Result<Prepared, Failure> {
        for choice in &request.choices {
            for adapter in &choice.adapters {
                adapter.refuse_retired_scale()?;
            }
        }
        if let Ok(Some(prepared)) = self.held(service, actor, request) {
            return Ok(prepared);
        }
        let engine = service.engine.clone();
        let run = request.run.clone();
        let job = Job {
            observer: observe,
            stop: stop.cloned(),
            order: request.order,
            caller: service.engine.run_name(&run),
            installs: installs_of(&service.engine, &run),
            imports: Some(self.imports(service, &run)),
            waiting: (!run.is_empty()).then(|| {
                Box::new(move |reason| {
                    if let Err(error) = engine.waiting(&run, reason) {
                        crate::private_io::failed(&engine, &run, "its waiting reason was not shown", &error);
                    }
                }) as Box<dyn Fn(Option<String>) + Send + Sync>
            }),
            reads: reads_of(&service.engine, actor),
            ..Default::default()
        };
        // A disk that can't hold it says what fills it and what would.
        let mut prepared = patiently(&service.engine, &job, || request.source.as_ref().is_some_and(|source| self.offline(source)), || self.work(service, actor, request, &job)).map_err(|(code, why)| match code {
            "machine_disk_full" => (code, crate::reclaim::advised(&why, &self.store, 0)),
            _ => (code, why),
        })?;
        // Its plan's checkpoints held before what its resolutions landed lets go.
        if let (Some(plan), Some(gpu)) = (&prepared.plan, service.pool()) {
            prepared.holds = gpu.hold_plan(plan).map_err(io_failure)?;
            prepared.held = gpu.hold(plan).map_err(io_failure)?;
        }
        Ok(prepared)
    }

    /// A slot's model made from its provider source (TensorFS `source_model`), kept as the
    /// local model named by the source and its profiles.
    fn source_grant(
        &self,
        installation: &Installation,
        (path, slot): (&str, &Value),
        choice: &stored::ModelChoice,
        providers: &Providers,
        kept: (&crate::execution::Engine, &str, bool),
        job: &Job,
    ) -> Result<ModelGrant, Failure> {
        if !choice.model.is_empty() || choice.manifest.is_some() {
            return Err((
                "model_override_invalid",
                format!("{path} names a source and a catalog checkpoint"),
            ));
        }
        // A package's own model, pinned to one commit, can't have moved: once it's here, nobody is asked for it, whoever runs it.
        let own = slot["default"].as_str() == Some(choice.source.as_str()) && one_commit(&choice.source);
        let kept = (kept.0, kept.1, kept.2 || own);
        let import = crate::activity::Import::new(&choice.source, job.caller.sent_as());
        let only_held = crate::ahead::only_held(&self.store, job.caller.sent_as());
        let made = self.make(ModelSource::Named(&choice.source), choice, providers, kept, Some(&Loads::of(slot, &choice.components)), only_held, job.imports.as_deref(), job.ends(&self.machine), &|stage, moved, total| {
            import.moved(stage, moved, total);
            job.set(format!("{stage} for {path}"), moved, total)
        })?;
        drop(import);
        job.stage(format!("{} for {path}", made.format));
        let tree = storage::local(&self.store, &made.model)
            .ok()
            .flatten()
            .map(|local| local.tree.id());
        Ok(ModelGrant {
            package: installation.package.clone(),
            slot: path.to_string(),
            model: made.model,
            release: String::new(),
            lane: String::new(),
            manifest: made.header.id(),
            tree,
            components: self.components(&made.header.id())?,
            adapted: None,
        })
    }

    /// Refuses a checkpoint (its model, release and lane; its header `read`) that its worker would refuse to open, so that it's said
    /// before its weights are downloaded; and names the lanes of its release that run.
    fn runnable(&self, source: Option<&hub::Source>, (model, release, lane): (&str, &str, &str), read: &Header) -> Result<(), Failure> {
        let Err(why) = tensorfs::ExecLayout::validate_header(read) else { return Ok(()) };
        let published = source.zip(model.split_once('/').filter(|(org, _)| *org != "local"))
            .and_then(|(source, (org, name))| Catalog::new(source, self.machine.ended()).ok()?.model(org, name).ok())
            .and_then(|card| card.releases.into_iter().find(|published| published.version == release));
        let foreign = tensorfs::ExecLayout::foreign(read);
        let why = match foreign.is_empty() {
            true => format!("{why}."),
            false => tensorfs::ExecLayout::cant_run(&foreign, read.components().len()),
        };
        Err(cant_run(&called(model, release, lane), &why, &instead(published.as_ref(), lane)))
    }

    /// The component names a held checkpoint's header declares.
    fn components(&self, header: &str) -> Result<Vec<String>, Failure> {
        let checkpoint = storage::checkpoint(&self.store, header).map_err(|e| ("checkpoint_absent", format!("{header}: {e}")))?;
        Ok(checkpoint.header().components().iter().map(|c| c.name.clone()).collect())
    }

    /// A slot's model this machine's store holds, by its header or its tree.
    fn held_grant(&self, installation: &Installation, path: &str, reference: &stored::Ref) -> Result<ModelGrant, Failure> {
        let named = format!("sha256:{}", sha256::hex(&reference.digest));
        let absent = |_| ("checkpoint_absent", format!("{path} names checkpoint {named}, which this machine does not hold: run what made it on this machine, or name a model of the Hub's"));
        let checkpoint = storage::checkpoint(&self.store, &named).map_err(absent)?;
        let tree = storage::held(&self.store, &named)
            .ok()
            .filter(|obj| self.store.tree(obj).is_ok())
            .map(|obj| obj.id());
        Ok(ModelGrant {
            package: installation.package.clone(),
            slot: path.to_string(),
            model: String::new(),
            release: String::new(),
            lane: String::new(),
            components: checkpoint.header().components().iter().map(|c| c.name.clone()).collect(),
            manifest: checkpoint.id().id(),
            tree,
            adapted: None,
        })
    }

    /// A checkpoint held here, named by its header: a Hub checkpoint pulled by hash is the request's
    /// only as `checkpoint` serves it. A nonempty version can be private too. Local headers
    /// made here have no Hub provenance and keep their local-custody path.
    pub(crate) fn held_for(&self, service: &Service, source: Option<&hub::Source>, header: &ObjectRef, order: u64, caller: &str) -> Result<(), Failure> {
        let Some(pulled) = Pulled::of(&self.store, header).map_err(io_failure)? else {
            return Ok(());
        };
        let named = Named { model: pulled.model, lane: pulled.lane, tree: Some(pulled.tree), ..Named::default() };
        match source {
            Some(source) => self.checkpoint(service, source, named, order, caller).map(drop),
            None => Err(("model_resolution_failed", format!("Checkpoint {} is unavailable without Hub access. Sign in with cozy login <email> on the computer that sent this run", named.shown()))),
        }
    }

    /// The store models are made and held in.
    pub(crate) fn store(&self) -> &Arc<Store> {
        &self.store
    }

    /// The machine's downloader.
    pub(crate) fn machine(&self) -> &Arc<Machine> {
        &self.machine
    }

    /// Whatever is here of `models`, by any release and lane, stays until `job`'s plan holds what it reads.
    fn hold_all(&self, models: impl Iterator<Item = String>, job: &Job) {
        let here = models.filter(|name| !name.is_empty()).filter_map(|name| self.store.get_ref(&name).ok().flatten());
        let held: Vec<_> = here.flat_map(|model| model.releases.into_iter().flat_map(|release| release.lanes.into_values()).chain(model.checkpoints)).filter_map(|tree| storage::checkpoint(&self.store, &tree.id()).ok()).collect();
        job.held.lock().unwrap().extend(held);
    }

    /// `Job::imports` of run `run`.
    fn imports(&self, service: &Arc<Service>, run: &str) -> Box<dyn Fn(crate::reclaim::Coming) -> Result<(), String> + Send + Sync> {
        let (store, service, run) = (self.store.clone(), service.clone(), run.to_owned());
        // A rental's store makes room for each of its files as it comes.
        Box::new(move |coming| if store.models_leave() > 0 { service.room_for(&run, coming) } else { Ok(()) })
    }

    /// A provider source or a written file made into a local model (`make_source`), as a run's refusal.
    pub(crate) fn make_source(
        &self,
        source: ModelSource<'_>,
        choice: &stored::ModelChoice,
        providers: &Providers,
        engine: &crate::execution::Engine,
        stop: &Stop,
        progress: &(dyn Fn(&str, u64, u64) + Sync),
    ) -> Result<Made, Refused> {
        self.make(source, choice, providers, (engine, "", false), None, false, None, stop, progress)
            .map_err(|(code, message)| Refused { code, message, locked: None })
    }

    /// A provider source or a written file made into a local model as `choice` asks (`make_source`), one maker per source; `to_run`: for a
    /// run's slot, so one that can't run is refused before its weights are downloaded. `only_held`: one that isn't here yet isn't made.
    /// `kept`: for which caller, and whether what a provider's source was made into before serves without asking its site, as it does a run
    /// of this computer's owner: a revision that moved comes with the next install. That's kept with the model, for every project. What an
    /// encrypted project asked for stays in its own records.
    #[allow(clippy::too_many_arguments)]
    fn make(&self, source: ModelSource<'_>, choice: &stored::ModelChoice, providers: &Providers,
        (engine, caller, serves): (&crate::execution::Engine, &str, bool), to_run: Option<&Loads>, only_held: bool, imports: Option<&(dyn Fn(crate::reclaim::Coming) -> Result<(), String> + Send + Sync)>, stop: &Stop, progress: &(dyn Fn(&str, u64, u64) + Sync),
    ) -> Result<Made, Failure> {
        let _inventory = crate::held_models::ModelChange;
        let (source, written) = match source {
            ModelSource::Named(named) if named.starts_with("object://") || named.starts_with("input://") => {
                return Err(("invalid_request", format!("{named} is a written file, which only a model upload makes into a model")));
            }
            ModelSource::Named(named) => named_source(named).map(|()| (named.to_owned(), None))?,
            ModelSource::Written { file, object } => (file.display().to_string(), Some(object)),
        };
        let source = source.as_str();
        crate::private_io::check_model_source(source).map_err(|error| ("private_model_import_unsupported", error.to_string()))?;
        let mut sorted = choice.profiles.clone();
        sorted.sort();
        let key = json!([source, sorted, choice.trained_on, choice.archs]).to_string();
        self.making.at(&key, || {
            let asked = sha256::hex_digest(format!("source-v1 {key}").as_bytes());
            let encrypted = crate::sealed_vault::in_project() || crate::private_io::current().is_some_and(|project| !project.ordinary);
            if serves {
                let own = if encrypted { engine.named(caller, &asked).map_err(io_failure)?.map(|(model, _)| model) } else { None };
                let model = own.map_or_else(|| crate::held_models::asked_for(&self.store, &asked), |own| Ok(Some(own))).map_err(io_failure)?;
                let held = model.map(|model| storage::local(&self.store, &model).map(|local| (model, local))).transpose().map_err(io_failure)?;
                if let Some((model, Some(local))) = held {
                    if crate::access::whole(&self.store, &local.header.id(), &[]) {
                        return Ok(made(&self.store, model, local.header, choice, source.to_owned(), vec![]));
                    }
                }
            }
            let made = make_source(&self.store, (source, written), choice, providers, to_run, only_held, imports, stop, progress)?;
            if written.is_none() {
                match encrypted {
                    true => engine.keep_named(caller, &asked, made.model.clone()),
                    false => crate::held_models::keep_asked(&self.store, &made.model, &asked),
                }.map_err(io_failure)?;
            }
            Ok(made)
        })
    }

    /// `named` from its Hub into the store, its ref recording the pull: its tree and header (now: a
    /// resolution reads them), then the `components` given (all when `None`, none when empty) at
    /// `order`, its run's place in the machine's download line. Answers the bytes that came from
    /// the Hub and from the datacenter volume, and those the store held already (`local`, as the
    /// components' walk found them). Whatever is here moves nothing.
    /// From a Hub with grants (xs-210) it fetches what one grant lists, in its order (`granted`: the remote whose grant
    /// resolved it; else one of its commit's components, or its structure).
    #[allow(clippy::too_many_arguments)]
    fn pull(&self, source: &hub::Source, named: &Named, granted: Option<origin::Remote>, components: Option<&[String]>, order: u64, stop: Option<&Stop>,
        room: Option<&dyn Fn(crate::reclaim::Coming) -> Result<(), String>>, bytes: &(dyn Fn(u64, u64) + Sync)) -> Result<(Landed, tensorfs::store::Checkpoint), Failure> {
        let _inventory = crate::held_models::ModelChange;
        let header = named.header()?;
        let remote = match granted {
            Some(remote) => remote,
            None => {
                let structure = components == Some(&[]);
                let grant_components = match components {
                    Some(names) if !names.is_empty() => storage::grant_components(&self.store, header, names),
                    _ => Vec::new(),
                };
                let want = named.tree.as_ref().map(|tree| Wanted::Commit { tree: tree.clone(), components: grant_components, structure });
                origin::remote(&self.machine, source, want).map_err(|e| unsigned(source, refused("model_download_failed", e.clone()), &e))?
            }
        };
        let stop = stop.cloned().unwrap_or_default();
        let failed = |e: Refusal| match (stop.is_cancelled(), e.code) {
            (true, _) => canceled(),
            // Room was asked for before, and another download has taken it since (cl-1762).
            (false, Code::CAPACITY_EXHAUSTED) => ("machine_disk_full", crate::reclaim::advised(&refused("", e).1, &self.store, 0)),
            (false, _) => unsigned(source, refused("model_download_failed", e.clone()), &e),
        };
        let (started, subject) = (Instant::now(), named.shown());
        let failed = |e: Refusal| {
            storage::transport(&self.store, "pull-failed", &subject, &format!("origin={}: {e}", source.origin));
            failed(e)
        };
        // The grant's list, unless all it would bring is here (nothing asked); none from a Hub without grants.
        let listing = match self.pulled_whole(named, components) {
            true => None,
            false => self.machine.listing(&remote, &stop).map_err(failed)?,
        };
        if let (Some(listing), Some(tree)) = (listing, &named.tree) {
            let refuse = |detail: String| failed(Refusal { code: Code::REF_NOT_FOUND, detail });
            // Its tree and header first: the checkpoint held while the rest lands, its room known before.
            let (first, rest): (Vec<_>, Vec<_>) = listing.objects.iter().partition(|listed| matches!(listed.kind.as_str(), "tree" | "header"));
            let first: Vec<ObjectRef> = first.into_iter().map(|listed| listed.object.clone()).collect();
            if let Some(unlisted) = [tree, header].into_iter().find(|object| !first.contains(object)) {
                return Err(refuse(format!("{} is not in the Hub's grant for {}", unlisted.id(), tree.id())));
            }
            let structure = self.machine.objects(&remote, &first, origin::priority::metadata(order), &stop).map_err(failed)?;
            let pulled = Pulled { model: named.model.clone(), release: named.release.clone(), lane: named.lane.clone(), tree: tree.clone() };
            pulled.record(&self.store, source.names(), source.local != hub::Local::Asked).map_err(io_failure)?;
            let held = self.store.at_checkpoint(tree).map_err(|e| io_failure(storage::io_error(e)))?;
            let logged = |landed: &Landed| {
                let (fetched, reused, seconds) = (landed.origin + landed.volume, landed.local, started.elapsed().as_secs_f64());
                let detail = format!("header={} tree={} objects={} fetched={fetched} reused={reused} seconds={seconds:.1} origin={} granted",
                    header.id(), tree.id(), listing.objects.len(), source.origin);
                storage::transport(&self.store, "pull", &subject, &detail);
            };
            if components == Some(&[]) {
                let mut structure = structure;
                if let Some(index_obj) = held.repo_files().get(tensorfs::TABLE_INDEX_PATH).cloned() {
                    if !self.store.holds(&index_obj) {
                        let fetched = if listing.objects.iter().any(|l| l.object == index_obj) {
                            self.machine.objects(&remote, std::slice::from_ref(&index_obj), origin::priority::metadata(order), &stop)
                        } else {
                            let want = Wanted::Commit { tree: tree.clone(), components: Vec::new(), structure: false };
                            match origin::remote(&self.machine, source, Some(want)) {
                                Ok(commit_remote) => self.machine.objects(&commit_remote, std::slice::from_ref(&index_obj), origin::priority::metadata(order), &stop),
                                Err(e) => Err(e),
                            }
                        };
                        match fetched {
                            Ok(extra) => {
                                structure.origin += extra.origin;
                                structure.volume += extra.volume;
                                structure.local += extra.local;
                            }
                            Err(e) if stop.is_cancelled() => return Err(failed(e)),
                            Err(e) => {
                                tracing::warn!(
                                    tree = %tree.id(),
                                    error = %e,
                                    "optional {} side-file table index not fetched during structure pull; falling back to full component weights",
                                    tensorfs::TABLE_INDEX_PATH,
                                );
                            }
                        }
                    }
                }
                logged(&structure);
                return Ok((structure, held));
            }
            // The loader reads its tensors from the header: a chunk it reads that the grant doesn't list fails it now.
            // If `components` was partial and the header was not yet local before `listing`, expand companion weightless
            // asset components (`tokenizer`, `processor`, `scheduler`, etc.) once and re-request the grant.
            let mut rest_refs: Vec<ObjectRef> = rest.into_iter().map(|listed| listed.object.clone()).collect();
            let mut active_remote = remote;
            let mut active_listing = listing;
            let check_unlisted = |objects: &[tensorfs::fetch::Listed]| {
                let listed: std::collections::HashSet<&str> =
                    objects.iter().map(|listed| listed.object.sha256.as_str()).collect();
                storage::chunks(&held, components.unwrap_or(&[]))
                    .into_iter()
                    .find(|o| !listed.contains(o.sha256.as_str()))
            };
            if check_unlisted(&active_listing.objects).is_some() {
                let expanded = components
                    .filter(|names| !names.is_empty())
                    .map(|names| tensorfs::store::wanted_components(held.header(), names))
                    .filter(|expanded| Some(expanded.as_slice()) != components);
                if let Some(grant_components) = expanded {
                    let want = Wanted::Commit { tree: tree.clone(), components: grant_components, structure: false };
                    active_remote = origin::remote(&self.machine, source, Some(want))
                        .map_err(|e| unsigned(source, refused("model_download_failed", e.clone()), &e))?;
                    if let Some(rel) = self.machine.listing(&active_remote, &stop).map_err(failed)? {
                        active_listing = rel;
                        rest_refs = active_listing
                            .objects
                            .iter()
                            .filter(|listed| !matches!(listed.kind.as_str(), "tree" | "header"))
                            .map(|listed| listed.object.clone())
                            .collect();
                    }
                }
                if let Some(still_unlisted) = check_unlisted(&active_listing.objects) {
                    return Err(refuse(format!("{} is not in the Hub's grant for {}", still_unlisted.id(), tree.id())));
                }
            }
            let lacks = self.machine.lacks(&rest_refs).map_err(failed)?;
            let absent: u64 = lacks.iter().map(|o| o.length).sum();
            if let Some(room) = room {
                room(crate::reclaim::Coming::of(&self.store, &lacks)).map_err(roomless)?;
            }
            let order = origin::priority::with_absent(order, absent);
            let progress = Arc::new(Counted::default());
            let landed = origin::watched(&progress, bytes, || {
                self.machine.all(vec![(active_remote.clone(), rest_refs, order)], progress.clone(), &|| {}, &stop)
            });
            let landed = landed.map_err(failed)?;
            let logged_final = |landed: &Landed| {
                let (fetched, reused, seconds) = (landed.origin + landed.volume, landed.local, started.elapsed().as_secs_f64());
                let detail = format!("header={} tree={} objects={} fetched={fetched} reused={reused} seconds={seconds:.1} origin={} granted",
                    header.id(), tree.id(), active_listing.objects.len(), source.origin);
                storage::transport(&self.store, "pull", &subject, &detail);
            };
            logged_final(&landed);
            return Ok((Landed { origin: structure.origin + landed.origin, volume: structure.volume + landed.volume, local: landed.local }, held));
        }
        let mut structure = self.machine.pull(&remote, header, Some(&[]), order, None, &stop).map_err(failed)?;
        // A header by hash is recorded under a tree naming it alone.
        let tree = match &named.tree {
            Some(tree) => {
                let landed = self.machine.objects(&remote, std::slice::from_ref(tree), origin::priority::metadata(order), &stop).map_err(failed)?;
                (structure.landed.origin, structure.landed.volume) = (structure.landed.origin + landed.origin, structure.landed.volume + landed.volume);
                structure.landed.local += landed.local;
                tree.clone()
            }
            None => storage::tree_of(&self.store, header).map_err(io_failure)?,
        };
        let logged = |pulled: &tensorfs::fetch::Pulled| {
            let (fetched, reused) = (pulled.landed.origin + pulled.landed.volume, pulled.landed.local);
            let seconds = started.elapsed().as_secs_f64();
            let detail = format!("header={} tree={} objects={} fetched={fetched} reused={reused} seconds={seconds:.1} origin={}",
                header.id(), tree.id(), pulled.objects, source.origin);
            storage::transport(&self.store, "pull", &subject, &detail);
        };
        let pulled = Pulled { model: named.model.clone(), release: named.release.clone(), lane: named.lane.clone(), tree: tree.clone() };
        pulled.record(&self.store, source.names(), source.local != hub::Local::Asked).map_err(io_failure)?;
        // Held open while it lands: the store never evicts a checkpoint a pull is fetching.
        let held = self.store.at_checkpoint(&tree).map_err(|e| io_failure(storage::io_error(e)))?;
        if components == Some(&[]) {
            if let Some(index_obj) = held.repo_files().get(tensorfs::TABLE_INDEX_PATH).cloned() {
                if !self.store.holds(&index_obj) {
                    match self.machine.objects(&remote, std::slice::from_ref(&index_obj), origin::priority::metadata(order), &stop) {
                        Ok(extra) => {
                            structure.landed.origin += extra.origin;
                            structure.landed.volume += extra.volume;
                            structure.landed.local += extra.local;
                        }
                        Err(e) if stop.is_cancelled() => return Err(failed(e)),
                        Err(e) => {
                            tracing::warn!(
                                tree = %tree.id(),
                                error = %e,
                                "optional {} side-file table index not fetched during structure pull; falling back to full component weights",
                                tensorfs::TABLE_INDEX_PATH,
                            );
                        }
                    }
                }
            }
            logged(&structure);
            return Ok((structure.landed, held));
        }
        // Room for all it lacks first, the machine's own way: one object's at a time freed only a bake or a LoRA, never an
        // idle executor's models, and parallel admissions took it before the next (derived-disk 43857521603).
        let chunks = storage::chunks(&held, components.unwrap_or(&[]));
        let lacks = self.machine.lacks(&chunks).map_err(failed)?;
        let absent: u64 = lacks.iter().map(|o| o.length).sum();
        if let Some(room) = room {
            room(crate::reclaim::Coming::of(&self.store, &lacks)).map_err(roomless)?;
        }
        // Re-band class-0 queued-root pulls (e.g. small LoRA adapters during resolve) by their exact
        // missing bytes so a tiny LoRA never HOL-blocks behind a multi-GiB download (Owner decision 2026-12-13).
        let order = origin::priority::with_absent(order, absent);
        let progress = Arc::new(Counted::default());
        let pulled = origin::watched(&progress, bytes, || {
            self.machine.pull(&remote, header, components, order, Some(progress.clone()), &stop)
        });
        let pulled = pulled.map_err(failed)?;
        logged(&pulled);
        let landed = pulled.landed;
        Ok((Landed { origin: structure.landed.origin + landed.origin, volume: structure.landed.volume + landed.volume, local: landed.local }, held))
    }

    /// Whether all a pull of `named` would bring is here: its header and tree, and the chunks of `components` (all when
    /// `None`, none when empty).
    fn pulled_whole(&self, named: &Named, components: Option<&[String]>) -> bool {
        let Ok(header) = named.header() else { return false };
        let structure = self.store.holds(header) && named.tree.as_ref().is_none_or(|tree| self.store.holds(tree));
        structure && (components == Some(&[]) || crate::access::whole(&self.store, &header.id(), components.unwrap_or(&[]))
            && self.machine.still(&header.id(), components.unwrap_or(&[])))
    }

    /// `named` downloaded whole at `order`, as a request's weights are: what a caller asked for
    /// whole (an adapter).
    fn ensure(&self, source: &hub::Source, named: &Named, order: u64, stop: Option<&Stop>, room: Option<&dyn Fn(crate::reclaim::Coming) -> Result<(), String>>,
        bytes: &(dyn Fn(u64, u64) + Sync)) -> Result<Landed, Failure> {
        self.pull(source, named, None, None, order, stop, room, bytes).map(|(landed, _)| landed)
    }

    /// A Hub checkpoint's header, landed at once and held by `job` (`Job::held`): which of its chunks come, and when, its calls
    /// direct (`access`). A held header asks the Hub nothing.
    fn structure(&self, source: &hub::Source, named: &Named, granted: Option<origin::Remote>, job: &Job) -> Result<(), Failure> {
        let said = format!("resolving {}", named.shown());
        job.stage(said.clone());
        // One that waits says what it waits behind, another run's download or install, not a bare "Finding the model" (cl-1185:
        // PRO6-37 said that for 31 s). It goes ahead of every run's weights (`priority::metadata`), so this is rare.
        let (done, waited) = std::sync::mpsc::channel::<()>();
        let vault_scope = crate::sealed_vault::current_scope();
        let private = crate::private_io::current();
        std::thread::scope(|scope| {
            scope.spawn(move || {
                crate::sealed_vault::within_optional_scope(vault_scope, || {
                    crate::private_io::within(private, || {
                        if waited.recv_timeout(SAY_AHEAD) != Err(std::sync::mpsc::RecvTimeoutError::Timeout) {
                            return;
                        }
                        if let Some(ahead) = crate::activity::ahead_of(job.caller.sent_as(), |id| job.reads(id)) {
                            job.waiting(Some(format!("waiting for {ahead}, then {said}")));
                            let _ = waited.recv();
                            job.waiting(None);
                        }
                    })
                })
            });
            // Its header held by `job` until its preparation's plan holds it (tfs-302).
            let pulled = self.pull(source, named, granted, Some(&[]), job.order, job.stop.as_ref(), None, &|_, _| ())
                .map(|(_, held)| job.held.lock().unwrap().push(held));
            drop(done);
            pulled
        })
    }

    /// The checkpoint `named` is: one by hash as given, a name as the Hub resolves its release and
    /// lane (or, with no lane, `hardware`); then that checkpoint's header. Anonymous answers are
    /// journaled per GPUs; an answer older than `FRESH` is read again behind it (`refresh`). For this computer's owner what's here
    /// serves (`taken`).
    /// A capability's frozen roots are checked at the origin before local bytes are reused.
    /// `kept`: a list item's (`ahead::item`), whose capability's answer is kept a while for it (`ASKED`); a call's is asked fresh,
    /// with the free VRAM its last was asked with while that answer isn't `dated`.
    pub(crate) fn resolve(&self, service: &Service, source: &hub::Source, named: Named, hardware: &Hardware, order: u64, caller: &str) -> Result<Named, Failure> {
        self.taken(service, source, named, hardware, order, caller, &|named, hardware| Answer::ask(&self.machine, source, named, hardware))
    }

    /// [`Publisher::resolve`], the Hub asked by `ask`. For the run of a person's own computer that's only what isn't whole here, and what's
    /// here of it serves if the Hub gives nothing: the part that's missing may be one its call never reads.
    #[allow(clippy::too_many_arguments)]
    fn taken(&self, service: &Service, source: &hub::Source, named: Named, hardware: &Hardware, order: u64, caller: &str,
        ask: &dyn Fn(&Named, &Hardware) -> Result<Answer, Failure>) -> Result<Named, Failure> {
        if !self.serves(Some(source)) {
            return self.resolve_by(service, source, named, hardware, order, caller, ask);
        }
        match self.kept(source, &named, hardware, true) {
            Some(held) => Ok(held),
            None if source.local == hub::Local::Signs => Err(missing_here(&named)),
            None => self.resolve_by(service, source, named.clone(), hardware, order, caller, ask)
                .or_else(|failure| self.kept(source, &named, hardware, false).ok_or(failure)),
        }
    }

    /// Whether the models and LoRAs that `choices` name for a run's calls are here. Nobody sends a call again, so its run waits for the
    /// sign-in that one of them may need.
    fn here_for_calls<'a>(&self, source: &hub::Source, choices: impl Iterator<Item = &'a stored::ModelChoice>, hardware: &Hardware) -> Result<(), Failure> {
        if source.local != hub::Local::Signs {
            return Ok(());
        }
        for choice in choices {
            let by_hash = |hash: &str| (!hash.is_empty()).then(|| ObjectRef { sha256: hash.trim_start_matches("sha256:").into(), length: 0 });
            let loras = choice.adapters.iter().filter(|lora| lora.source.is_empty()).map(|lora| (vec![], Named {
                model: lora.model.clone(), release: lora.release.clone(), lane: lora.lane.clone(), tree: by_hash(&lora.manifest), ..Named::default()
            }));
            let model = choice.source.is_empty().then(|| choose(choice, &choice.parameter).ok()).flatten().map(|model| (choice.components.clone(), model));
            for (components, named) in model.into_iter().chain(loras).filter(|(_, named)| !named.model.is_empty() && !named.model.starts_with("local/")) {
                if self.kept(source, &named, &Hardware { components, ..hardware.clone() }, true).is_none() {
                    return Err(missing_here(&named));
                }
            }
        }
        Ok(())
    }

    /// [`Publisher::resolve`] at the Hub, asked by `ask` when no held answer serves.
    fn resolve_by(&self, service: &Service, source: &hub::Source, named: Named, hardware: &Hardware, order: u64, caller: &str,
        ask: &dyn Fn(&Named, &Hardware) -> Result<Answer, Failure>) -> Result<Named, Failure> {
        let missing = |failure: Failure| match failure {
            (UNREACHABLE, why) => self.missing(source, &named, why),
            failure => failure,
        };
        if named.tree.is_some() {
            return self.checkpoint(service, source, named.clone(), order, caller).map_err(missing);
        }
        // The release that's asked for is the one of its series that serves now: said in the answer, so a kept one asks nothing.
        let ask = |named: &Named, hardware: &Hardware| {
            let (forwarded, said) = forward(source, named.clone(), self.machine.own(), self.machine.ended())?;
            let mut answer = ask(&forwarded, hardware)?;
            answer.reasons.splice(0..0, said);
            Ok(answer)
        };
        let answer = if let Some(capability) = &source.capability {
            // An account's earlier read does not authorize this capability's frozen root set: what this one read is kept a while for it
            // alone, asked once however many plans want it at once (cl-1123: a list item's slots resolve while its code installs, and
            // its plan after reads them here).
            let key = json!([RESOLVE, capability.identity(), named.model, named.release, named.lane, hardware.gpus, hardware.plain,
                hardware.components, hardware.free_vram.is_some()]).to_string();
            let slot = {
                let mut held = ASKED.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                // One being asked stays; one older than it is kept for goes.
                held.retain(|_, slot| keep_answer(slot));
                held.entry(key).or_default().clone()
            };
            let mut asked = slot.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let held = asked.as_ref().filter(|(at, _)| at.elapsed() < ASKED_FOR).map(|(_, answer)| answer.clone());
            let steady = held.as_ref().filter(|answer| !answer.dated(&self.store, hardware)).cloned();
            match (steady, held) {
                // A call's may read less by now, so the Hub is asked again: with the same free VRAM, or a chat would change lanes.
                (steady, _) if !crate::ahead::hidden(caller) => {
                    drop(asked);
                    let answer = ask(&named, steady.as_ref().map_or(hardware, |answer| &answer.hardware)).map_err(missing)?;
                    *slot.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some((Instant::now(), answer.clone()));
                    answer
                }
                (Some(answer), _) => answer,
                (None, held) => match (ask(&named, hardware), held) {
                    (Ok(answer), _) => {
                        *asked = Some((Instant::now(), answer.clone()));
                        answer
                    }
                    (Err(failure), Some(answer)) => stays(answer, hardware, failure),
                    (Err(failure), None) => return Err(missing(failure)),
                },
            }
        } else {
            let origin = crate::held_models::hub_key(source.names());
            // Only anonymous reads fill it. v5 held lanes free memory lowered (cl-1076); a 4-bit floor's answer, which
            // memory still picks, and a slot's that reads only some components (xs-191) are each their own.
            let key = json!([RESOLVE, origin, named.model, named.release, named.lane, hardware.gpus, hardware.plain,
                hardware.components, hardware.free_vram.is_some()]);
            let name = key.to_string();
            let held = service.engine.named(caller, &name).map_err(io_failure)?;
            let held = held.and_then(|(answer, read)| Some((serde_json::from_str::<Answer>(&answer).ok()?, read)));
            // With none of its file here the Hub is asked for it anyway, and one from before its conversion is no answer any more.
            let here = held.as_ref().and_then(|(answer, _)| storage::structure(&self.store, &answer.header.id()).ok());
            let old = here.as_ref().is_some_and(|(_, read)| old(read));
            let dated = here.is_none() || old || held.as_ref().is_some_and(|(answer, _)| answer.dated(&self.store, hardware));
            match held {
                Some((answer, read)) if !dated && !(stale(read) && crate::ahead::hidden(caller)) => {
                    if stale(read) {
                        self.refresh(service, source, &named, name, answer.hardware.clone());
                    }
                    answer
                }
                held => match (ask(&named, hardware), held) {
                    (Ok(answer), _) => {
                        let kept = serde_json::to_string(&answer).map_err(|e| io_failure(io::Error::other(e)))?;
                        service.engine.keep_named(caller, &name, kept).map_err(io_failure)?;
                        answer
                    }
                    (Err((code, why)), Some(_)) if old => {
                        return Err((code, format!("This copy of {} is from before its conversion on the Hub, and the new one couldn't be fetched: {why}", named.model)));
                    }
                    (Err(failure), Some((answer, _))) => stays(answer, hardware, failure),
                    (Err(failure), None) => return Err(missing(failure)),
                },
            }
        };
        Ok(Named { release: answer.release, lane: answer.lane, tree: Some(answer.checkpoint), header: Some(answer.header), reasons: answer.reasons, ..named })
    }

    /// `named` as this machine holds it, whoever may read it at its Hub (written nowhere another's run reads): by hash, else of its series the
    /// newest release with a lane that `source`'s Hub gave and that serves, `whole` if that's asked, and of these lanes the first in the Hub's order that fits free memory,
    /// else the smallest.
    fn kept(&self, source: &hub::Source, named: &Named, hardware: &Hardware, whole: bool) -> Option<Named> {
        let here = |header: &ObjectRef| !whole || crate::access::whole(&self.store, &header.id(), &hardware.components);
        if let Some(tree) = &named.tree {
            let object = storage::held(&self.store, &tree.sha256).ok()?;
            let (tree, lane, header) = match storage::tree_or_header(&self.store, &object).ok()? {
                Some(checkpoint) => (Some(object), checkpoint.lane.clone(), checkpoint.header().ok()?.1.clone()),
                None => (None, named.lane.clone(), object),
            };
            return here(&header).then(|| Named { tree, lane, header: Some(header), ..named.clone() });
        }
        let model = self.store.get_ref(&named.model).ok()??;
        let names = crate::held_models::names(&model, source.names());
        let versions = || names.iter().map(|(release, ..)| release.as_str()).filter(|release| !release.is_empty()).collect::<BTreeSet<_>>();
        let series = |held: &&str| *held == named.release || api::release::newest_fix(&named.release, [*held]).is_some();
        let releases = match named.release.is_empty() {
            // One that's in no release comes after those that are.
            true => api::release::candidates(versions()).into_iter().chain([""]).collect(),
            false => tensorfs::format::newest_first(versions().into_iter().filter(series), |held| held),
        };
        releases.into_iter().find_map(|release| {
            let serve = names.iter().filter(|(held, ..)| held == release).filter_map(|(_, lane, tree)| {
                let lane = match lane { Some(lane) => lane.clone(), None => self.store.tree(tree).ok()?.lane };
                if !named.lane.is_empty() && lane != named.lane {
                    return None;
                }
                let header = self.store.tree(tree).ok()?.header().ok()?.1.clone();
                let read = storage::structure(&self.store, &header.id()).ok()?.1;
                let plain = read.tensors().all(|(_, tensor)| matches!(tensor.body, tensorfs::format::Body::Data(_)));
                if old(&read) || (hardware.plain && !plain) || !here(&header) {
                    return None;
                }
                let profile = crate::precision::Profile::of(&read);
                let fits = hardware.free_vram.is_none_or(|free| profile.gpu_bytes <= free);
                let place = if fits { profile.place() } else { (0, false, profile.gpu_bytes) };
                let narrow = named.lane.is_empty() && (1..8).contains(&profile.bits);
                let reasons = narrow.then(|| format!("{}-bit, the version on this computer", profile.bits)).into_iter().collect();
                Some(((!fits, place), Named { release: release.into(), lane, tree: Some(tree.clone()), header: Some(header), reasons, ..named.clone() }))
            });
            serve.min_by_key(|(rank, _)| *rank).map(|(_, best)| best)
        })
    }

    /// Whether what's on this computer serves the run that reads `source`: it's a person's own, and its owner's run.
    fn serves(&self, source: Option<&hub::Source>) -> bool {
        self.machine.own() && source.is_some_and(|source| source.local != hub::Local::Asked)
    }

    /// On a person's own computer, whether no connection to `source`'s Hub came about just now. One that's reached but busy is waited for.
    fn offline(&self, source: &hub::Source) -> bool {
        self.machine.own() && tensorfs::fetch::just_unreached(source.origin.trim_end_matches('/'))
    }

    /// Why a run can't have `named`, which its Hub doesn't answer for, as `why` says.
    fn missing(&self, source: &hub::Source, named: &Named, why: String) -> Failure {
        if !self.offline(source) {
            return (UNREACHABLE, why);
        }
        tracing::warn!("a model needs its Hub, and no connection came about");
        (NEEDS_CONNECTION, format!("Cozy can't reach the Hub to download {}. Connect to the internet, then run it again.", named.shown()))
    }

    /// Reads held name `name` again at its Hub on a thread of its own, once at a time. An answer
    /// that moved is kept and moves this machine's catalog: the preparations made under the old
    /// one are made again. A Hub that does not answer leaves the held answer standing.
    fn refresh(&self, service: &Service, source: &hub::Source, named: &Named, name: String, hardware: Hardware) {
        let vault_scope = crate::sealed_vault::current_scope();
        let private = crate::private_io::current();
        let key: RefreshKey = (
            vault_scope.clone(),
            private.as_ref().map(|p| p.project_id.clone()),
            name.clone(),
        );
        if !self.refreshing.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(key.clone()) {
            return;
        }
        let (machine, engine, refreshing) = (self.machine.clone(), service.engine.clone(), self.refreshing.clone());
        let (mut source, named, done, unspawned) = (source.clone(), named.clone(), key.clone(), key);
        source.capability = None;
        let read = move || -> Result<(), String> {
            let (named, said) = forward(&source, named, machine.own(), machine.ended()).map_err(|(_, why)| why)?;
            let mut answer = Answer::ask(&machine, &source, &named, &hardware).map_err(|(_, why)| why)?;
            answer.reasons.splice(0..0, said);
            if answer.release.is_empty() {
                return Err("it has no release now, and its reader's own answer is not every reader's".into());
            }
            let kept = serde_json::to_string(&answer).map_err(|e| e.to_string())?;
            if engine.rename(&name, &kept).map_err(|e| e.to_string())? {
                tracing::info!(lane = %answer.lane, "a held model name resolves anew");
            }
            Ok(())
        };
        let spawned = std::thread::Builder::new().name("name-refresh".into()).spawn(move || {
            struct ClearRefreshing(Arc<Mutex<BTreeSet<RefreshKey>>>, Option<RefreshKey>);
            impl Drop for ClearRefreshing {
                fn drop(&mut self) {
                    if let Some(key) = self.1.take() {
                        self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).remove(&key);
                    }
                }
            }
            let _clear = ClearRefreshing(refreshing, Some(done.clone()));
            crate::sealed_vault::within_optional_scope(vault_scope, || {
                crate::private_io::within(private, || {
                    if read().is_err() {
                        tracing::info!("a held model name stands: reading it again failed");
                    }
                })
            });
        });
        if let Err(error) = spawned {
            tracing::warn!("a held model name is not read again: {error}");
            self.refreshing.lock().unwrap_or_else(std::sync::PoisonError::into_inner).remove(&unspawned);
        }
    }

    /// A checkpoint (or a bare header) named by its hash, with what a hash alone does not say: its
    /// length and format; a checkpoint resolves to its header and lane. A hash may name a private
    /// checkpoint, so only a prior anonymous read serves an anonymous request from the journal.
    /// A capability checks its current frozen root authority at the origin before held bytes are reused.
    pub(crate) fn checkpoint(&self, service: &Service, source: &hub::Source, named: Named, order: u64, caller: &str) -> Result<Named, Failure> {
        #[derive(serde::Deserialize, serde::Serialize)]
        struct Held {
            tree: Option<ObjectRef>,
            lane: String,
            header: ObjectRef,
            /// The accounts the Hub served it to here; [`PUBLIC`] once it served it to no sign-in.
            readers: BTreeSet<String>,
        }
        let tree = named.tree()?.clone();
        let key = json!(["commit-v1", crate::held_models::hub_key(source.names()), named.model, tree.id()]).to_string();
        let held: Option<Held> = service.engine.named(caller, &key).map_err(io_failure)?
            .and_then(|(held, _)| serde_json::from_str(&held).ok());
        let reader = match &source.capability {
            Some(capability) => capability.account(self.machine.ended()),
            None => Some(PUBLIC.to_string()),
        };
        let served = |held: &Held| source.capability.is_none() && held.readers.contains(PUBLIC);
        if let Some(held) = held.as_ref().filter(|held| served(held)) {
            return Ok(Named { tree: held.tree.clone(), lane: held.lane.clone(), header: Some(held.header.clone()), ..named });
        }
        tracing::info!("a commit asked of the Hub as the request's own reader");
        let failed = |e: Refusal| private(source, &named, refused("model_resolution_failed", e.clone()), &e);
        let object = origin::object(&self.machine, source, &tree.sha256).map_err(failed)?;
        let mut held = match held {
            Some(held) => held,
            None => {
                let remote = origin::remote(&self.machine, source, None).map_err(failed)?;
                self.machine.objects(&remote, std::slice::from_ref(&object), order, &Stop::default()).map_err(failed)?;
                match storage::tree_or_header(&self.store, &object).map_err(|e| ("model_resolution_failed", e.to_string()))? {
                    Some(checkpoint) => {
                        let header = checkpoint.header().map_err(|e| ("model_resolution_failed", format!("{}: {e}", object.id())))?.1.clone();
                        Held { tree: Some(object), lane: checkpoint.lane, header, readers: BTreeSet::new() }
                    }
                    None => Held { tree: None, lane: named.lane.clone(), header: object, readers: BTreeSet::new() },
                }
            }
        };
        // A capability whose account cannot be read now (refused since) is served, not recorded.
        if let Some(reader) = reader {
            held.readers.insert(reader);
            let answer = serde_json::to_string(&held).map_err(|e| io_failure(io::Error::other(e)))?;
            service.engine.keep_named(caller, &key, answer).map_err(io_failure)?;
        }
        Ok(Named { tree: held.tree, lane: held.lane, header: Some(held.header), ..named })
    }

    /// A Hub checkpoint resolved (`resolve`) and downloaded into the store at `order` (a warm run's
    /// model choice: `cozy model install`): whole, or its header and tree alone (`structure`: a
    /// composition's base, whose components stay the Hub's). `room` is asked for the bytes absent
    /// before any is fetched, as a run's weights are (`Service::room_for`). Answers what the Hub
    /// named and its bytes by where they came from (`pull`). `warn` hears of one that can't run, before its weights come.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn download(
        &self,
        service: &Service,
        source: &hub::Source,
        named: Named,
        hardware: &Hardware,
        structure: bool,
        order: u64,
        stop: Option<&Stop>,
        room: &dyn Fn(crate::reclaim::Coming) -> Result<(), String>,
        warn: &dyn Fn(&str),
        bytes: &(dyn Fn(u64, u64) + Sync),
    ) -> Result<(Named, Landed), Refused> {
        let failed = |(code, message)| Refused { code, message, locked: None };
        // One Hub call (xs-210): a grant resolves it and lists what comes, unless its answer is held (then one of its commit).
        let granted = Mutex::new(None);
        let ask = |named: &Named, hardware: &Hardware| self.granted(source, named, hardware, structure, stop, &granted);
        let named = self.resolve_by(service, source, named, hardware, order, "", &ask).map_err(failed)?;
        // Held payload bytes move nothing; resolve already checked capability-backed authority.
        let components = structure.then_some(&[][..]);
        let granted = granted.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner);
        // Asked for room, it has the header.
        let room = |coming: crate::reclaim::Coming| {
            let read = named.header().ok().and_then(|header| storage::structure(&self.store, &header.id()).ok());
            let runs = read.map_or(Ok(()), |(header, read)| match old(&read) {
                true => Err(("model_outdated", outdated(&read, &header.id(), &named.model))),
                false => self.runnable(Some(source), (&named.model, &named.release, &named.lane), &read),
            });
            if let Err((_, why)) = runs {
                warn(&why);
            }
            room(coming)
        };
        let (moved, held) = self.pull(source, &named, granted, components, order, stop, Some(&room), bytes).map_err(failed)?;
        if tensorfs_tools::family::Facts::of(held.header()).is_some_and(|facts| facts.lora) {
            if self.recommended(source, &named.model, true).is_err() {
                tracing::warn!("a LoRA's recommended strength wasn't read with its download");
            }
        }
        Ok((named, moved))
    }

    /// The strength that the card of the LoRA `model` recommends, else 1, kept with it. `anew`: whatever was read a while ago.
    fn recommended(&self, source: &hub::Source, model: &str, anew: bool) -> Result<f64, String> {
        let strength = release_strength(source, model, anew, self.machine.ended())?.unwrap_or(1.0);
        crate::held_models::keep_strength(&self.store, source.names(), model, strength).map_err(|error| error.to_string())?;
        Ok(strength)
    }

    /// `named` as one grant of its Hub resolves it, `hardware`'s (with `structure`, a grant of its tree and header alone),
    /// the grant's remote kept in `kept` for the pull that follows (xs-210); a Hub without grants is asked to resolve it.
    fn granted(&self, source: &hub::Source, named: &Named, hardware: &Hardware, structure: bool, stop: Option<&Stop>,
        kept: &Mutex<Option<origin::Remote>>) -> Result<Answer, Failure> {
        let some = |text: &str| (!text.is_empty()).then(|| text.to_owned());
        let want = Wanted::Model { name: named.model.clone(), release: some(&named.release), lane: some(&named.lane),
            hardware: hardware.clone(), structure };
        let failed = |e: Refusal| not_there(source, named, e);
        let remote = origin::remote(&self.machine, source, Some(want)).map_err(failed)?;
        let listing = self.machine.listing(&remote, &stop.cloned().unwrap_or_default()).map_err(failed)?;
        let Some(resolved) = listing.and_then(|listing| listing.resolved.clone()) else {
            return Answer::ask(&self.machine, source, named, hardware);
        };
        *kept.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(remote);
        Ok(Answer { release: resolved.release, lane: resolved.lane, checkpoint: resolved.checkpoint, header: resolved.header,
            reasons: resolved.reasons, hardware: hardware.clone() })
    }

    /// The installation a request names. An unnamed release is the newest this signer holds, so
    /// a machine holding one asks the Hub nothing.
    /// The installation the request's alias names for this signer, unless the run pinned a release digest other than the one its
    /// files were checked against (xs-196): then none, and the release is read again at its Hub, which must have the pinned files.
    fn held_by_alias(&self, service: &Service, actor: &str, request: &Request) -> io::Result<Option<Installation>> {
        let builtin = request.builtin();
        let card = match builtin {
            Some(builtin) => Some(own_card(builtin)),
            None => request.card.as_deref().and_then(|bytes| Card::sent(bytes, &request.digest).ok()),
        };
        if card.as_ref().is_some_and(|card| card.module.is_some()) {
            return Ok(None);
        }
        let iface_ref = card
            .as_ref()
            .map(|c| &c.interface)
            .unwrap_or(&Value::Null);
        let Ok(expected_native) = crate::native_executor::NativeDiscovery::from_env()
            .select_for_manifest_entrypoint(&request.package, iface_ref, &request.entrypoint)
        else {
            return Ok(None);
        };
        let alias = self.alias(service, actor, request, &expected_native)?;
        let held = service.engine.installation(actor, &alias)?;
        let matches_request = |held: &Installation| {
            let kept = service.catalog.directory(&held.generation).ok().and_then(|at| kept_card(&at));
            let pinned_ok = request.installed.is_some()
                || request.digest.is_empty()
                || kept.as_ref().is_some_and(|card| card.digest == request.digest);
            let card_ok = card.as_ref().is_none_or(|card| kept.as_ref().is_some_and(|kept| kept.interface == card.interface));
            pinned_ok && card_ok && (builtin.is_none() || held.release == api::release())
        };
        Ok(held.filter(matches_request))
    }

    fn alias(
        &self,
        service: &Service,
        actor: &str,
        request: &Request,
        expected_native: &crate::native_executor::NativeExecutor,
    ) -> io::Result<String> {
        if let Some(installed) = &request.installed {
            return Ok(installed.alias.clone());
        }
        if request.release.is_empty() && request.builtin().is_none() {
            let origin = request.origin();
            let held = service.engine.installations(actor)?;
            if let Some(newest) = select_unpinned_installation(
                &held,
                &request.package,
                &origin,
                Some(expected_native),
                &service.catalog,
            ) {
                return Ok(newest.alias.clone());
            }
        }
        Ok(self.native_release_alias(request, &request.release, expected_native))
    }

    /// An earlier generation of this release here, which kept its card beside it (`CARD`).
    fn earlier(&self, service: &Service, actor: &str, request: &Request, release: &str) -> Option<PathBuf> {
        let origin = request.origin();
        service.engine.installations(actor).ok()?.into_iter()
            .filter(|i| i.package == request.package && i.release == release && i.hub == origin)
            .filter_map(|i| service.catalog.directory(&i.generation).ok())
            .find(|dir| dir.join(CARD).is_file())
    }

    /// The installation alias of `release` when executed by a native Rust binary (`gpu-worker`):
    /// keyed by native executor binary. A built-in's has no release: a newer Cozy goes on with it.
    fn native_release_alias(
        &self,
        request: &Request,
        release: &str,
        native: &crate::native_executor::NativeExecutor,
    ) -> String {
        let release = if request.builtin().is_some() { "" } else { release };
        native_release_alias_for(&request.origin(), &request.package, release, native)
    }

    /// A held resolution's key: the request, under the machine's GPUs as the lane rule reads
    /// them (`gpus`), never a card's name, and the machine's catalog as it read its names
    /// (`refresh`). A plan is this commit's work, so another commit makes its own, from the answers and files held.
    fn resolution_key(installation: &Installation, request: &Request, gpus: &str, catalog: u64) -> io::Result<String> {
        let alias = &installation.alias;
        let origin = request.origin();
        let package = request.installed.as_ref().map(|i| i.package.as_str()).unwrap_or(&request.package);
        let capability = request.source.as_ref().is_some_and(|source| source.capability.is_some());
        let skipped: Vec<String> = serde_json::from_slice::<Value>(&installation.interface)
            .ok()
            .map(|iface| unneeded_slots(&iface, &request.entrypoint, &request.input).into_iter().collect())
            .unwrap_or_default();
        let mut key = json!({"cozy":api::version(),"installation":alias,"package":package,"hub":origin,"owner":request.owner,"capability":capability,"catalog":catalog,"entrypoint":request.entrypoint,"choices":request.choices,"row":gpus,"gpus":request.gpus,"lane":request.lane});
        if !skipped.is_empty() {
            key["skipped"] = json!(skipped);
        }
        Ok(format!("hub-{}", sha256::hex_digest(key.to_string().as_bytes())))
    }

    /// The held installation and model plan, with no Hub read, or None.
    fn held(
        &self,
        service: &Service,
        actor: &str,
        request: &Request,
    ) -> io::Result<Option<Prepared>> {
        if request
            .choices
            .iter()
            .flat_map(|choice| choice.adapters.iter())
            .any(|adapter| adapter.retired_scale.is_some())
        {
            return Ok(None);
        }
        let held = match &request.installed {
            Some(installed) => Some(installed.clone()),
            None => match self.held_by_alias(service, actor, request) {
                Ok(held) => held,
                Err(error) => {
                    tracing::warn!(
                        error = crate::private_io::kind(&error),
                        "treating unreadable cached installation as cache miss"
                    );
                    return Ok(None);
                }
            },
        };
        let Some(installation) = held else {
            return Ok(None);
        };
        if service.catalog.resolve(&installation.generation).is_err() {
            return Ok(None);
        }
        if !declares_models(&installation, &request.entrypoint) {
            return Ok(Some(Prepared {
                installation,
                plan: None,
                warnings: vec![],
                imported: Imported::new(),
                held: vec![],
                holds: vec![],
            }));
        }
        // A prepared plan's account does not prove this capability may read its model roots.
        if request.source.as_ref().is_some_and(|source| source.capability.is_some()) {
            return Ok(None);
        }
        // An alias may now name another tree, or be gone. Resolve its current local metadata
        // before building a plan; the raw request key cannot prove a cached header is current.
        if local_aliases(&installation, request)? {
            return Ok(None);
        }
        let Some(gpu) = service.pool() else {
            return Ok(None);
        };
        let catalog = service.engine.read_journal(|j| j.catalog())?;
        let multi_gpu_group = plan_supports_multi_gpu_group(
            service,
            &gpu,
            &installation,
            &request.entrypoint,
            request.gpus,
            None,
        );
        let key = Self::resolution_key(&installation, request, &machine_row(&gpu, multi_gpu_group), catalog)?;
        let Some(id) = service.engine.planned(|at| plans::resolution(at, actor, &key))? else {
            return Ok(None);
        };
        let Some(preparation) = (match service.engine.preparation(actor, &id) {
            Ok(preparation) => preparation,
            Err(error) => {
                tracing::warn!(
                    error = crate::private_io::kind(&error),
                    "treating unreadable cached preparation as cache miss"
                );
                return Ok(None);
            }
        }) else {
            return Ok(None);
        };
        let plan = match gpu.plan(&preparation) {
            Ok(plan) => plan,
            Err(error) => {
                tracing::warn!(
                    error = crate::private_io::kind(&error),
                    "treating unreadable cached model plan as cache miss"
                );
                return Ok(None);
            }
        };
        if plan.generation != installation.generation || plan.unbound.values().any(|(code, _)| code == NEEDS_CONNECTION) {
            return Ok(None);
        }
        // Its structure may have been reclaimed since; then the model resolves again. Held from here (tfs-302). An
        // object reclaimed is fetched again by whatever reads it.
        let Ok(holds) = gpu.hold_plan(&plan) else {
            return Ok(None);
        };
        let Ok(held) = gpu.hold(&plan) else {
            return Ok(None);
        };
        // Made longer ago than `FRESH`, it is made again, reading its names again behind it, by a
        // run that reaches their Hub; one that reaches none keeps it.
        let said = service.engine.planned(|at| plans::named(at, &warnings_key(&key)))?;
        let said = match said {
            Some((said, made)) if !stale(made) || request.source.is_none() => serde_json::from_str(&said).ok(),
            None if request.source.is_none() => Some(Said::default()),
            _ => None,
        };
        let Some(Said { warnings, needs, imported }) = said else {
            return Ok(None);
        };
        // Free memory lowered a lane, or no longer holds the one it picked: `resolve_by` says which serves now.
        let short = needs.is_some_and(|needs| gpu.free_vram(plan.degree).is_some_and(|free| needs > free));
        if lowered(&warnings) || short {
            return Ok(None);
        }
        Ok(Some(Prepared {
            installation,
            plan: Some(plan),
            warnings,
            imported,
            held,
            holds,
        }))
    }

    fn work(
        &self,
        service: &Arc<Service>,
        actor: &str,
        request: &Request,
        job: &Job,
    ) -> Result<Prepared, Failure> {
        let held = match &request.installed {
            Some(installed) => Some(installed.clone()),
            None => match self.held_by_alias(service, actor, request) {
                Ok(held) => held,
                Err(error) => {
                    tracing::warn!(
                        error = crate::private_io::kind(&error),
                        "treating unreadable cached installation as cache miss"
                    );
                    None
                }
            },
        };
        let installation = match held {
            Some(held) if service.catalog.resolve(&held.generation).is_ok() => held,
            _ if request.installed.is_some() => {
                return Err((
                    "release_root_installation_absent",
                    "This package is not installed on the machine yet. Retry the run to install it.".into(),
                ))
            }
            _ => self.install(service, actor, request, job)?,
        };
        if !declares_models(&installation, &request.entrypoint) {
            return Ok(Prepared {
                installation,
                plan: None,
                warnings: vec![],
                imported: Imported::new(),
                held: vec![],
                holds: vec![],
            });
        }
        let gpu = service.pool().ok_or((
            "capability_unavailable",
            "This machine is not configured to run models.".to_string(),
        ))?;
        let (plan, warnings, imported) = self.model(service, &gpu, actor, &installation, request, job)?;
        Ok(Prepared {
            installation,
            plan: Some(plan),
            warnings,
            imported,
            held: vec![],
            holds: vec![],
        })
    }

    /// The request's release installed for this signer: its card and locked requirements as an
    /// earlier installation of it kept them, else read at its Hub by name (th-245); the Hub's
    /// newest release when it names none. An installation of that release this signer holds
    /// already is the answer.
    fn install(
        &self,
        service: &Service,
        actor: &str,
        request: &Request,
        job: &Job,
    ) -> Result<Installation, Failure> {
        let (release, card) = self.release_card(service, actor, request)?;
        // Read the card first so Hub-published or controller-pushed `.wasm` releases route straight
        // to `install_wasm` without requiring the native Strassen runtime.
        if card.module.is_some() {
            return self.install_wasm(service, actor, request, &release, card, job);
        }
        let native = crate::native_executor::NativeDiscovery::from_env()
            .select_for_manifest_entrypoint(&request.package, &card.interface, &request.entrypoint)
            .map_err(|refusal| (refusal.code, refusal.detail))?;
        self.install_native(service, actor, request, &release, card, native, job)
    }

    /// Install a `.wasm` package generation from a controller-pushed object (`request.module`)
    /// or Hub download URL, verifying `\0asm` magic, 32 MiB cap, and exact SHA-256 before binding
    /// `NativeExecutor::InProcessWasm` (for weightless packages) or `NativeExecutor::StrassenWasm`.
    fn install_wasm(
        &self,
        service: &Service,
        actor: &str,
        request: &Request,
        release: &str,
        card: Card,
        job: &Job,
    ) -> Result<Installation, Failure> {
        const MAX_WASM_BYTES: usize = 32 * 1024 * 1024;
        const MODULE: &str = "module.wasm";
        let module = card.module.as_ref().ok_or((
            "wasm_artifact_required",
            format!("{}@{release} carries no .wasm artifact", request.package),
        ))?;
        let expected_sha = module.sha256.clone();
        // What decides its sandbox is its checked manifest alone.
        let interface = api::interface::Interface::parse(&card.interface)
            .map_err(|why| ("custom_kernel_manifest_invalid", format!("{}@{release}: {why}", request.package)))?;
        let uses_custom_gpu_kernels = interface.trust_tier().requires_isolated_gpu_worker()
            || api::interface::uses_custom_gpu_kernels(&card.interface);
        let weightless = !uses_custom_gpu_kernels && is_weightless_wasm_interface(&card.interface);
        let origin = request.origin();
        let (identity, native) = if weightless {
            let id_doc = json!({
                "native": "engine-wasm-in-process",
                "package": request.package,
                "release": release,
                "interface": card.interface,
                "wasm_sha256": expected_sha,
                "hub": origin,
            });
            let identity = sha256::hex_digest(id_doc.to_string().as_bytes())[..32].to_string();
            let native = crate::native_executor::NativeExecutor::InProcessWasm {
                wasm_module: MODULE.into(),
                wasm_sha256: expected_sha.clone(),
            };
            (identity, native)
        } else {
            let runtime = crate::native_executor::NativeDiscovery::from_env()
                .select_runtime_for_wasm(&request.package)
                .map_err(|refusal| (refusal.code, refusal.detail))?;
            let mut id_doc = json!({
                "native": if uses_custom_gpu_kernels {
                    "cozy-wasm-gpu-worker"
                } else {
                    "cozy-runtime-wasm"
                },
                "binary": runtime.binary,
                "package": request.package,
                "release": release,
                "interface": card.interface,
                "wasm_sha256": expected_sha,
                "hub": origin,
            });
            if runtime.multi_call {
                id_doc["multi_call"] = json!(true);
            }
            if uses_custom_gpu_kernels {
                id_doc["uses_custom_gpu_kernels"] = json!(true);
            }
            let identity = sha256::hex_digest(id_doc.to_string().as_bytes())[..32].to_string();
            let native = crate::native_executor::NativeExecutor::StrassenWasm {
                binary: runtime.binary,
                multi_call: runtime.multi_call,
                wasm_module: MODULE.into(),
                wasm_sha256: expected_sha.clone(),
                uses_custom_gpu_kernels,
            };
            (identity, native)
        };
        let alias = self.native_release_alias(request, release, &native);
        if let Some(held) = service.engine.installation(actor, &alias).map_err(io_failure)? {
            let same = service.catalog.directory(&held.generation).ok().and_then(|at| kept_card(&at)).is_some_and(|kept| kept.digest == card.digest);
            if same && service.catalog.resolve(&held.generation).is_ok() {
                return Ok(held);
            }
        }

        let sent = request.module.as_ref().map(|module| module()).transpose().map_err(io_failure)?.flatten();
        let wasm_bytes = if let Some(sent) = sent {
            let mut buf = Vec::new();
            sent.take((MAX_WASM_BYTES as u64) + 1).read_to_end(&mut buf).map_err(io_failure)?;
            buf
        } else if !card.url.trim().is_empty() {
            fits_this_cozy(&request.package, release, &card.interface)?;
            let url = card.url.clone();
            let download = self.machine.block(job.ends(&self.machine), async move {
                let mut buf = Vec::new();
                let mut sink = |at: u64, chunk: &[u8]| -> Result<(), tensorfs::err::Refusal> {
                    if (at as usize).saturating_add(chunk.len()) > MAX_WASM_BYTES {
                        return Err(tensorfs::err::Refusal {
                            code: tensorfs::err::Code::SIZE_CAP,
                            detail: "wasm artifact exceeds 32 MiB limit".into(),
                        });
                    }
                    buf.truncate(at as usize);
                    buf.extend_from_slice(chunk);
                    Ok(())
                };
                tensorfs::fetch::get_pinned_trusting(&url, None, &mut sink).await?;
                Ok(buf)
            });
            download.map_err(|e| ("wasm_download_failed", format!("downloading {}: {e}", card.url)))?
        } else {
            return Err((
                "wasm_object_missing",
                format!(
                    "{}@{release} .wasm object sha256:{expected_sha} was not pushed to this machine",
                    request.package
                ),
            ));
        };

        if wasm_bytes.len() < 8 || wasm_bytes.len() > MAX_WASM_BYTES || &wasm_bytes[..4] != b"\0asm" {
            return Err((
                "wasm_module_invalid",
                format!(
                    "{}@{release} .wasm artifact failed WebAssembly magic/size validation ({} bytes)",
                    request.package,
                    wasm_bytes.len()
                ),
            ));
        }
        let actual_sha = sha256::hex_digest(&wasm_bytes);
        if actual_sha != expected_sha {
            return Err((
                "wasm_sha256_mismatch",
                format!(
                    "{}@{release} .wasm digest mismatch: expected {expected_sha}, got {actual_sha}",
                    request.package
                ),
            ));
        }

        let source_digest = if card.digest.is_empty() {
            format!("sha256:{expected_sha}")
        } else {
            card.digest.clone()
        };
        job.stage(format!("preparing {} {release} (wasm)", request.package));
        let locks = service.catalog.root().join(".locks");
        fs::create_dir_all(&locks).map_err(io_failure)?;
        let lock = File::create(locks.join(format!("{identity}.lock"))).map_err(io_failure)?;
        lock.lock().map_err(io_failure)?;
        let packages = service.engine.packages_root(service.catalog.root(), &request.package).map_err(io_failure)?;
        let gen_dir = packages.join(&identity);
        if !installed_whole(&gen_dir, &identity) {
            if gen_dir.exists() {
                fs::remove_dir_all(&gen_dir).map_err(io_failure)?;
            }
            // Below the folder it's in, so that a project that has gone meanwhile stays gone.
            platform::durable::create_dir_below(packages.parent().unwrap_or(&packages), &gen_dir).map_err(io_failure)?;
            hold_generation(&gen_dir)?;
            let mut module = File::create(gen_dir.join(MODULE)).map_err(io_failure)?;
            module.write_all(&wasm_bytes).and_then(|()| module.sync_all()).map_err(io_failure)?;
            let application = api::interface::application(&card.interface).ok_or((
                "package_prepare_interface_invalid",
                "The package metadata is missing its application name.".to_string(),
            ))?;
            let record = json!({
                "identity": identity,
                "package": request.package,
                "version": release,
                "application": application,
                "native_executor": native,
                "dependencies": [
                    {"name": native.kind_str(), "version": env!("CARGO_PKG_VERSION")},
                    {"name": "tensorfs", "version": tensorfs::VERSION},
                ],
                "interface": card.interface,
                "environment": identity,
                "source_digest": source_digest,
            });
            publish_generation(&gen_dir, &record)?;
        }
        keep_card(&gen_dir, &card);
        let held = service.catalog.resolve(&identity).map_err(io_failure)?;
        service.installed(&held);
        let installed = service
            .engine
            .bind_installation(Installation {
                actor: actor.into(),
                alias,
                generation: identity,
                package: request.package.clone(),
                release: release.to_owned(),
                interface: serde_json::to_vec(&held.record.interface)
                    .map_err(|e| io_failure(io::Error::other(e)))?,
                hub: origin,
                manifest: String::new(),
            })
            .map_err(io_failure)?;
        service.keep_installed(&installed.generation);
        Ok(installed)
    }

    /// Zero-`uv`, zero-Python installation fast path for packages served by native Rust executors
    /// (`gpu-worker`). Skips PyTorch base installation, wheel downloads, `uv venv`,
    /// `uv sync`, and Python runtime description completely.
    #[allow(clippy::too_many_arguments)]
    fn install_native(
        &self,
        service: &Service,
        actor: &str,
        request: &Request,
        release: &str,
        card: Card,
        native: crate::native_executor::NativeExecutor,
        job: &Job,
    ) -> Result<Installation, Failure> {
        let builtin = request.builtin().is_some();
        let alias = self.native_release_alias(request, release, &native);
        if let Some(held) = service.engine.installation(actor, &alias).map_err(io_failure)? {
            let kept = kept_card(&service.catalog.root().join(&held.generation));
            let pinned = request.digest.is_empty()
                || kept.as_ref().is_some_and(|held_card| held_card.digest == request.digest);
            let card_matches = (request.card.is_none() && !builtin)
                || kept.as_ref().is_some_and(|held_card| held_card.interface == card.interface);
            if service.catalog.resolve(&held.generation).is_ok() && pinned && card_matches && held.release == release {
                return Ok(held);
            }
        }
        if !builtin { fits_this_cozy(&request.package, release, &card.interface)?; }
        let normalized_interface = execution_interface(&request.package, &card.interface, Some(&native))?;
        let mut id_doc = json!({
            "native": native.kind_str(),
            "binary": native.binary(),
            "package": request.package,
            "release": if builtin { "" } else { release },
            "interface": normalized_interface,
            "digest": card.digest,
            "hub": request.origin(),
        });
        if native.is_multi_call() {
            id_doc["multi_call"] = json!(true);
        }
        let identity = sha256::hex_digest(id_doc.to_string().as_bytes())[..32].to_string();
        let source_digest = match card.digest.is_empty() {
            true => format!(
                "sha256:{}",
                sha256::hex_digest(normalized_interface.to_string().as_bytes())
            ),
            false => card.digest.clone(),
        };
        job.stage(format!(
            "preparing {} {release} (native {})",
            request.package,
            native.kind_str()
        ));
        self.native_generation(
            service.catalog.root(),
            &identity,
            &request.package,
            release,
            &normalized_interface,
            &source_digest,
            &native,
            job,
        )?;
        keep_card(&service.catalog.root().join(&identity), &card);
        let held = service.catalog.resolve(&identity).map_err(io_failure)?;
        service.installed(&held);
        let installed = service
            .engine
            .bind_installation(Installation {
                actor: actor.into(),
                alias,
                generation: identity,
                package: request.package.clone(),
                release: release.to_owned(),
                interface: serde_json::to_vec(&held.record.interface)
                    .map_err(|e| io_failure(io::Error::other(e)))?,
                hub: request.origin(),
                manifest: String::new(),
            })
            .map_err(io_failure)?;
        service.keep_installed(&installed.generation);
        let unsettled = service
            .engine
            .read_journal(|j| j.unsettled_generations())
            .map_err(io_failure)?;
        let earlier = |i: &Installation| {
            i.package == installed.package
                && (builtin || i.release == installed.release)
                && i.hub == installed.hub
                && i.alias != installed.alias
                && !unsettled.contains(&i.generation)
        };
        match service.uninstall(actor, earlier) {
            Ok((gone, bytes, _)) if !gone.is_empty() => tracing::info!(
                "a package's installation replaced {} earlier one(s), {} freed",
                gone.len(),
                crate::reclaim::size(bytes)
            ),
            Ok(_) => {}
            Err(error) => tracing::warn!("a package's earlier installations stay: {}", crate::private_io::kind(&error)),
        }
        Ok(installed)
    }

    #[allow(clippy::too_many_arguments)]
    fn native_generation(
        &self,
        generations: &Path,
        identity: &str,
        package: &str,
        release: &str,
        interface: &Value,
        source_digest: &str,
        native: &crate::native_executor::NativeExecutor,
        job: &Job,
    ) -> Result<(), Failure> {
        let locks = generations.join(".locks");
        fs::create_dir_all(&locks).map_err(io_failure)?;
        let lock = File::create(locks.join(format!("{identity}.lock"))).map_err(io_failure)?;
        if lock.try_lock().is_err() {
            let holder = self.building.lock().unwrap().get(identity).cloned();
            job.waiting(Some(match crate::others::Others::of(holder.as_deref(), |id| job.reads(id)).said("and") {
                Some(run) => format!("waiting for {run} to prepare {package} {release}"),
                None => format!("waiting for another render to prepare {package} {release}"),
            }));
            let _awaited = job.awaits(package);
            lock.lock().map_err(io_failure)?;
        }
        self.building.lock().unwrap().insert(identity.into(), job.caller.sent_as().to_owned());
        let _building = Building(&self.building, identity.into());
        publish_native_generation(generations, identity, package, release, interface, source_digest, native)
    }

    /// The release a request means (the Hub's newest when it names none) and its card; a built-in's are this Cozy's.
    fn release_card(&self, service: &Service, actor: &str, request: &Request) -> Result<(String, Card), Failure> {
        if let Some(builtin) = request.builtin() {
            return Ok((api::release().to_owned(), own_card(builtin)));
        }
        let (org, name) = request.package.split_once('/').ok_or(("release_root_invalid", "Package name must be in `org/name` format.".to_string()))?;
        let catalog = || -> Result<Catalog, Failure> {
            let source = request.hub("a release")?;
            Catalog::new(source, self.machine.ended()).map_err(|e| ("catalog_read_failed", e.0))
        };
        let release = match request.release.is_empty() {
            true => newest_release(&catalog()?, org, name)?,
            false => request.release.clone(),
        };
        let card = self.card(service, actor, request, &release, &catalog)?;
        Ok((release, card))
    }

    /// `release`'s card: as an earlier generation kept it beside itself, else read at its Hub.
    fn card(&self, service: &Service, actor: &str, request: &Request, release: &str, catalog: &dyn Fn() -> Result<Catalog, Failure>) -> Result<Card, Failure> {
        let earlier = self.earlier(service, actor, request, release);
        let kept = earlier.as_deref().and_then(kept_card);
        // One checked against other files than the run pinned is read again at its Hub, which must have the pinned ones (xs-196).
        let pinned = |card: &Card| request.digest.is_empty() || card.digest == request.digest;
        // Its controller's, which holds it (cl-1127): no Hub read, the Hub up or down.
        if let Some(sent) = &request.card {
            let invalid = |why: String| ("release_card_invalid", format!("Invalid package metadata for {} {release}: {why}", request.package));
            return Card::sent(sent, &request.digest).map_err(invalid);
        }
        match kept.filter(pinned) {
            Some(card) => Ok(card),
            None => hub_card(&catalog()?, &request.package, release, &request.digest),
        }
    }

    /// The installation of the request's release this signer holds, its generation here; none: one installs.
    pub(crate) fn held_installation(&self, service: &Service, actor: &str, request: &Request) -> io::Result<Option<Installation>> {
        let held = self.held_by_alias(service, actor, request)?;
        Ok(held.filter(|held| service.catalog.resolve(&held.generation).is_ok()))
    }

    /// The installation the request's release will be, before its generation is published (cl-966): its card is its static
    /// reading, the interface its installation holds.
    pub(crate) fn reading(&self, service: &Service, actor: &str, request: &Request) -> Result<Installation, Failure> {
        let (release, card) = self.release_card(service, actor, request)?;
        let native = card.module.is_none().then(|| {
            crate::native_executor::NativeDiscovery::from_env()
                .select_for_manifest_entrypoint(&request.package, &card.interface, &request.entrypoint).ok()
        }).flatten();
        let raw_interface = execution_interface(&request.package, &card.interface, native.as_ref())?;
        let interface = serde_json::to_vec(&raw_interface).map_err(|e| io_failure(io::Error::other(e)))?;
        Ok(Installation { actor: actor.into(), package: request.package.clone(), release, interface, hub: request.origin(), ..Default::default() })
    }

    /// The run's plan and its precision warnings, its slots resolved (`grants`) and the plan journaled
    /// for its installation. One made ahead isn't kept: its call is planned in its own project.
    fn model(
        &self,
        service: &Service,
        gpu: &Pool,
        actor: &str,
        installation: &Installation,
        request: &Request,
        job: &Job,
    ) -> Result<(Plan, Vec<String>, Imported), Failure> {
        // Read before its names: one read anew meanwhile moves it, and this plan stays under the old.
        let catalog = service.engine.read_journal(|j| j.catalog()).map_err(io_failure)?;
        let Granted { grants, warnings: said, needs, unbound, choices, imported } = self.grants(service, gpu, installation, request, job)?;
        let warnings: Vec<String> = gpu.problems().into_iter().chain(said).collect();
        job.stage(match request.package.is_empty() {
            true => "preparing the plan".to_owned(),
            false => format!("preparing the plan for {}", request.package),
        });
        let native_executor = installation_native_executor(service, installation);
        let multi_gpu_group = plan_supports_multi_gpu_group(
            service,
            gpu,
            installation,
            &request.entrypoint,
            request.gpus,
            native_executor.as_ref(),
        );
        let plan = gpu
            .prepare_root(
                installation,
                &request.entrypoint,
                &choices,
                &grants,
                unbound,
                request.gpus,
                multi_gpu_group,
                native_executor.as_ref(),
            )
            .map_err(|e| ("model_preparation_failed", e.to_string()))?;
        if crate::ahead::hidden(job.caller.sent_as()) {
            return Ok((plan, warnings, imported));
        }
        service
            .engine
            .bind_preparation(Preparation {
                actor: actor.into(),
                id: plan.id.clone(),
                installation: installation.alias.clone(),
                document: serde_json::to_vec(&plan).map_err(|e| io_failure(io::Error::other(e)))?,
            })
            .map_err(io_failure)?;
        // One that left a slot unbound due to a resolution failure is made again by the next run:
        // a model published since binds then. The slots this request doesn't need are keyed in
        // `resolution_key` and may be cached.
        if plan.unbound.values().all(|(code, _)| code == ON_DEMAND_UNNEEDED_CODE) {
            let key = Self::resolution_key(installation, request, &machine_row(gpu, multi_gpu_group), catalog).map_err(io_failure)?;
            let said = json!(Said { warnings: warnings.clone(), needs, imported: imported.clone() }).to_string();
            service
                .engine
                .plan_with(|at| {
                    plans::bind_resolution(at, actor, &key, &installation.package, &plan.id)?;
                    plans::bind_named(at, &warnings_key(&key), &said)
                })
                .map_err(io_failure)?;
        }
        Ok((plan, warnings, imported))
    }

    /// The plan of a call of `request`'s function, from its installation's interface alone: each slot resolved and its structure
    /// landed, nothing journaled, so its environment need not be built yet (cl-966). None: it loads no model.
    pub(crate) fn predicted(&self, service: &Arc<Service>, request: &Request, observe: Option<Observer>, stop: Option<&Stop>) -> Result<Option<Plan>, Failure> {
        let installation = request.installed.as_ref().ok_or(("release_root_installation_absent", "This package is not installed on the machine yet.".to_string()))?;
        if !declares_models(installation, &request.entrypoint) {
            return Ok(None);
        }
        let gpu = service.pool().ok_or(("capability_unavailable", "This machine is not configured to run models.".to_string()))?;
        let job = Job { observer: observe, stop: stop.cloned(), order: request.order, caller: service.engine.run_name(&request.run), imports: Some(self.imports(service, &request.run)), ..Default::default() };
        let Granted { grants, unbound, choices, .. } = self.grants(service, &gpu, installation, request, &job)?;
        let native_executor = installation_native_executor(service, installation);
        let multi_gpu_group = plan_supports_multi_gpu_group(
            service,
            &gpu,
            installation,
            &request.entrypoint,
            request.gpus,
            native_executor.as_ref(),
        );
        let plan = gpu
            .prepare_root(
                installation,
                &request.entrypoint,
                &choices,
                &grants,
                unbound,
                request.gpus,
                multi_gpu_group,
                native_executor.as_ref(),
            )
            .map_err(|e| ("model_preparation_failed", e.to_string()))?;
        Ok(Some(plan))
    }

    /// Each model slot of the request's function resolved, all at once (cl-966): its choice, else its declared default (also
    /// under a choice of adapters alone); a Hub one exact as its choice names it (th-241), else in the first lane of the rule's
    /// order its release publishes (`precision`), its checkpoint's structure landed. The request's GPU count chooses the group
    /// independently of the weight lane; 0 uses the widest group every slot supports on the machine. A slot with neither is
    /// refused; an on-demand slot that does not bind is `unbound` instead (xs-186). An installation not built yet (no
    /// generation: its static reading) has its adapter views checked once it is.
    fn grants(&self, service: &Service, gpu: &Pool, installation: &Installation, request: &Request, job: &Job) -> Result<Granted, Failure> {
        let interface: Value = serde_json::from_slice(&installation.interface).map_err(|_| {
            (
                "package_prepare_interface_invalid",
                "The cached package metadata on this machine is corrupted. Retry the run to refresh it.".to_string(),
            )
        })?;
        let slots = model_slots(&interface, &request.entrypoint)?
            .filter(|slots| !slots.is_empty())
            .ok_or((
                "package_prepare_interface_invalid",
                "This entrypoint does not declare any model slots in its package metadata.".to_string(),
            ))?;
        // The GPUs the call runs on (none for `accelerator=False`): what its models resolve for.
        let entry = api::interface::entrypoint(&interface, &request.entrypoint).cloned().unwrap_or_default();
        let multi_gpu_group = gpu.width() > 1
            && gpu.degree_capped_quiet(&entry, request.gpus, true) > 1
            && installation_supports_multi_gpu_group(service, gpu, installation);
        let degree = gpu.degree_capped(&entry, request.gpus, multi_gpu_group);
        let hardware = gpu.hardware(degree);
        let unneeded = unneeded_slots(&interface, &request.entrypoint, &request.input);
        // Only a sandboxed package's calls are runs of their own; a native one's functions run in its process.
        let native = matches!(
            installation_native_executor(service, installation),
            Some(crate::native_executor::NativeExecutor::Strassen(_) | crate::native_executor::NativeExecutor::StrassenMultiCall(_)),
        );
        let choices = root_choices((&installation.package, native), &entry, &slots, &unneeded, &request.choices)?;
        let slots = bound_slots(&slots, &unneeded);
        if let Some(source) = &request.source {
            let root = api::interface::name(&entry).unwrap_or_default();
            let a_calls = |choice: &&stored::ModelChoice| slot_named(&installation.package, &entry, &choice.parameter).split_once(".models.").is_some_and(|(function, _)| function != root);
            self.here_for_calls(source, request.choices.iter().filter(a_calls), &hardware)?;
        }
        let mut granted = Granted::default();
        for param in unneeded {
            let why = format!("{param} is not needed by this request");
            granted.unbound.insert(param, (ON_DEMAND_UNNEEDED_CODE.to_owned(), why));
        }
        let mains = main_models(&slots);
        // One slot's grant, its Hub checkpoint, its warnings, and optional free VRAM ceiling.
        let pick = |slot: &Value| -> Result<(ModelGrant, Option<(Named, Option<origin::Remote>)>, Vec<String>, Option<u64>), Failure> {
            let path = slot.get("path").and_then(Value::as_str).unwrap_or_default().to_string();
            job.stage(format!("choosing the model for {path}"));
            let choice = &slot_choice(slot, &choices).ok_or_else(|| choice_absent(&path, &installation.package))?;
            if !choice.source.is_empty() {
                return Ok((self.source_grant(installation, (&path, slot), choice, &request.providers, (&service.engine, job.caller.sent_as(), self.serves(request.source.as_ref())), job)?, None, vec![], None));
            }
            if let (Some(reference), true) = (
                choice.manifest.as_ref().filter(|m| m.digest.len() == 32),
                choice.model.is_empty(),
            ) {
                // A model passed by value (a ModelArtifact a run here produced): held here.
                let grant = self.held_grant(installation, &path, reference)?;
                let header = storage::held(&self.store, &sha256::hex(&reference.digest)).map_err(io_failure)?;
                if !self.serves(request.source.as_ref()) {
                    self.held_for(service, request.source.as_ref(), &header, job.order, job.caller.sent_as())?;
                }
                return Ok((grant, None, vec![], None));
            }
            if choice.model.starts_with("local/") && choice.manifest.is_none() {
                let local = held_local(&self.store, &choice.model)?;
                let header = local.header.id();
                return Ok((ModelGrant {
                    package: installation.package.clone(), slot: path, model: choice.model.clone(),
                    release: String::new(), lane: local.lane,
                    components: self.components(&header)?, manifest: header,
                    tree: Some(local.tree.id()), adapted: None,
                }, None, vec![], None));
            }
            let mut named = choose(choice, &path)?;
            // The run's lane is its main model's; another slot's is its choice's or its own.
            if !request.lane.is_empty() && mains.contains(&slot) {
                named.lane = request.lane.clone();
            }
            // A class that takes no encoded leaves, or raw weights read as data, takes plain lanes only; a lane fits on the
            // components the slot reads (xs-191: a `vae` slot sized as its whole checkpoint). Free memory lowers only a
            // 4-bit floor's lane: H3's int8 on a 5090 was served nvfp4 for not fitting its free bytes (cl-1076).
            let plain = slot["encoded_leaves"] != "accept" || slot["weights"] == true;
            let free_vram = (slot["min_bits"] == 4 && named.lane.is_empty()).then(|| gpu.free_vram(degree)).flatten();
            let chosen_components = if !choice.components.is_empty() {
                choice.components.clone()
            } else {
                slot_components(slot)
            };
            let hardware = tensorfs::fetch::Hardware { plain, components: chosen_components, free_vram, ..hardware.clone() };
            let source = request.hub(&format!("the model for {path}"))?;
            // What it waits on shows: the Hub's grant of the run's reads, each attempt it doesn't answer (cl-1189), then the Hub's answer.
            let began = std::time::Instant::now();
            if let Some(capability) = &source.capability {
                capability.granted(job.ends(&self.machine), &|said| job.stage(said));
            }
            let granted = began.elapsed();
            job.stage(format!("resolving {}", named.shown()));
            // One Hub call (xs-210): a grant resolves it and lists its tree and header, unless its answer is held.
            let granted_remote = Mutex::new(None);
            let ask = |named: &Named, hardware: &Hardware| self.granted(source, named, hardware, true, job.stop.as_ref(), &granted_remote);
            let named = self.taken(service, source, named, &hardware, job.order, job.caller.sent_as(), &ask)?;
            let granted_remote = granted_remote.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner);
            if crate::ahead::hidden(job.caller.sent_as()) {
                tracing::info!("run {}: the Hub granted a model's reads in {} ms, resolved it in {} ms", job.caller, granted.as_millis(), (began.elapsed() - granted).as_millis());
            }
            let warnings = named.reasons.iter().map(|why| format!("{}: {why}", named.model)).collect();
            if let Some(free) = free_vram {
                let of = crate::private_io::openly(&service.engine, &request.run, format_args!(". {path}: {}. {}", named.model, named.reasons.join("; ")));
                tracing::info!("run {}: a model runs in {} with {:.1} GB free{of}", job.caller, named.lane, free as f64 / 1e9);
            }
            let grant = ModelGrant {
                package: installation.package.clone(),
                slot: path,
                model: named.model.clone(),
                release: named.release.clone(),
                lane: named.lane.clone(),
                manifest: named.header()?.id(),
                tree: named.tree.as_ref().map(ObjectRef::id),
                components: vec![],
                adapted: None,
            };
            Ok((grant, (!named.model.starts_with("local/")).then_some((named, granted_remote)), warnings, free_vram))
        };
        // One slot bound: its grant, its checkpoint's structure landed (what of it comes, and when,
        // its calls direct), its components and its adapters; and its warnings.
        let bind = |slot: &Value| -> Result<(ModelGrant, Vec<String>, Option<u64>, Imported), Failure> {
            let (mut grant, named, mut warnings, free_vram) = pick(slot)?;
            let mut imported: Imported = slot_choice(slot, &choices).filter(|choice| !choice.source.is_empty())
                .map(|choice| (grant.manifest.clone(), choice.source)).into_iter().collect();
            // Only a Hub names a checkpoint here (`pick` refused it without the run's access).
            if let Some((named, granted)) = named {
                let began = std::time::Instant::now();
                self.structure(request.hub("a Hub model")?, &named, granted, job)?;
                if crate::ahead::hidden(job.caller.sent_as()) {
                    tracing::info!("run {}: a model's structure landed in {} ms", job.caller, began.elapsed().as_millis());
                }
            }
            let (header, read) = storage::structure(&self.store, &grant.manifest)
                .map_err(|e| ("checkpoint_absent", format!("{}: {e}", grant.manifest)))?;
            if old(&read) && !holds_lora(slot) {
                return Err(("model_outdated", outdated(&read, &header.id(), &grant.model)));
            }
            // A model made from its source is called by that, as its person wrote it.
            let (source, named) = match imported.get(&grant.manifest) {
                Some(source) => (None, (tensorfs::fetch::shown(source), "", "")),
                None => (request.source.as_ref(), (grant.model.as_str(), grant.release.as_str(), grant.lane.as_str())),
            };
            Loads::of(slot, &slot_choice(slot, &choices).map(|choice| choice.components).unwrap_or_default()).check(named, &read)?;
            self.runnable(source, named, &read)?;
            if let Some(free) = free_vram.filter(|_| !warnings.is_empty()) {
                filter_cpu_resident_fit_warnings(&mut warnings, &crate::precision::Profile::of(&read), free);
            }
            if grant.components.is_empty() && !grant.model.is_empty() {
                grant.components = read.components().iter().map(|c| c.name.clone()).collect();
            }
            if let Some(choice) = find_slot_choice(slot, &choices, |c| !c.adapters.is_empty()) {
                // An adapter resolves for the run's hardware: `--lane` is the main model's.
                let resolve = |source: &hub::Source, named| self.resolve(service, source, named, &hardware, job.order, job.caller.sent_as());
                // It adapts a component this call runs (`components=`; none declared: any).
                let runs = find_slot_choice(slot, &choices, |c| !c.components.is_empty())
                    .map(|c| c.components.clone())
                    .unwrap_or_else(|| slot_components(slot));
                if !installation.generation.is_empty() {
                    // Native Strassen/LLM executors always support composed adapter views.
                }
                let (said, made) = apply_adapters(self, service, request.source.as_ref(), &resolve, choice, &mut grant, &runs, &request.providers, job)?;
                warnings.extend(said);
                imported.extend(made);
            }
            let needs = free_vram.and_then(|_| gpu_bytes(&self.store, &grant.manifest));
            Ok((grant, warnings, needs, imported))
        };
        // A LoRA, or a model from elsewhere, makes room as its slot is bound: what's here for another slot mustn't go for it.
        if self.store.models_leave() > 0 {
            self.hold_all(slots.iter().filter_map(|slot| slot_choice(slot, &choices)).map(|choice| choice.model), job);
        }
        // Each slot on a thread of its own: a cold call's names and headers come in one round, not one after another.
        // Each thread works in the run's project, as this one does.
        let private = crate::private_io::current();
        let vault_scope = crate::sealed_vault::current_scope();
        let bound: Vec<_> = std::thread::scope(|scope| {
            let each: Vec<_> = slots.iter().map(|slot| scope.spawn(|| {
                crate::sealed_vault::within_optional_scope(vault_scope.clone(), || {
                    crate::private_io::within(private.clone(), || bind(slot))
                })
            })).collect();
            each.into_iter().map(|slot| slot.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))).collect()
        });
        // No plan is made of reads its stop may have cut: a slot would be left out, or an older answer stand in (`forward`, `stays`).
        if job.ends(&self.machine).is_cancelled() {
            return Err(canceled());
        }
        for (slot, bound) in slots.iter().zip(bound) {
            match bound {
                Ok((grant, said, needs, imported)) => {
                    granted.grants.push(grant);
                    granted.imported.extend(imported);
                    granted.warnings.extend(said);
                    granted.needs = granted.needs.max(needs);
                }
                // A slot the call may never read: a definite answer why it did not bind fails the
                // call only when its function reads it. A Hub that doesn't answer is waited for
                // (`patiently`), and a cancel ends the plan.
                Err(failure) if may_stay_unbound(slot, &mains) && !matches!(failure.0, CANCELED | UNREACHABLE | NEEDS_SIGN_IN | crate::ahead::COMES_WITH_RENDER) => {
                    let (parameter, refusal) = unbound_slot(slot, &choices, failure);
                    let why = crate::private_io::openly(&service.engine, &request.run, format_args!(": {parameter}: {}", refusal.1));
                    tracing::info!(run = %job.caller, code = refusal.0, "an on-demand slot is unbound{why}");
                    granted.unbound.insert(parameter, refusal);
                }
                Err(failure) => return Err(failure),
            }
        }
        granted.choices = choices;
        Ok(granted)
    }
}

/// Unbound reason code of a slot whose `needs` rule is false for the request (`unneeded_slots`).
const ON_DEMAND_UNNEEDED_CODE: &str = "on_demand_unneeded";

/// The slots of `entrypoint` a call with `input` never reads: their `needs` rule is false, and they are on demand, raw
/// weights (H3 `edit` has a LoRA for each kind of edit) or a child's a native parent promoted (H3 `generate` runs one of
/// two trunks). `Value::Null` rules out none.
fn unneeded_slots(interface: &Value, entrypoint: &str, input: &Value) -> BTreeSet<String> {
    let Some(entry) = api::interface::entrypoint(interface, entrypoint).filter(|_| !input.is_null()) else {
        return BTreeSet::new();
    };
    let ruled = needs::answers(entry, input);
    api::interface::models(entry)
        .iter()
        .filter(|slot| slot["on_demand"] == true || !crate::gpu_service::constructed(slot) || promoted_slot(slot))
        .filter_map(api::interface::slot_param)
        .filter(|param| ruled.unneeded.contains(*param))
        .map(str::to_owned)
        .collect()
}

/// The unneeded slots a prepared plan left out, read back from why it did.
pub(crate) fn left_unneeded(unbound: &BTreeMap<String, (String, String)>) -> BTreeSet<String> {
    unbound.iter().filter(|(_, (code, _))| code == ON_DEMAND_UNNEEDED_CODE).map(|(slot, _)| slot.clone()).collect()
}

/// The slots a call binds, in order. An unneeded slot constructed up front gives its place to the needed sibling
/// that shares its model: the main model is the first marked one of these that always loads (`main_models`).
pub(crate) fn bound_slots(slots: &[Value], unneeded: &BTreeSet<String>) -> Vec<Value> {
    let needed = |slot: &Value| api::interface::slot_param(slot).is_none_or(|param| !unneeded.contains(param));
    let mut bound: Vec<Value> = vec![];
    for slot in slots {
        let slot = if needed(slot) {
            slot.clone()
        } else if slot["on_demand"] == true {
            continue;
        } else {
            let Some(mut sibling) = slots.iter().find(|s| needed(s) && s["canonical_path"].is_string() && s["canonical_path"] == slot["path"]).cloned() else {
                continue;
            };
            sibling.as_object_mut().map(|sibling| sibling.remove("on_demand"));
            sibling
        };
        if !bound.iter().any(|held| held["path"] == slot["path"]) {
            bound.push(slot);
        }
    }
    bound
}

/// A function's model slots resolved (`Publisher::grants`): each bound one's grant, the on-demand ones that did not bind by
/// parameter with why, their warnings, the most VRAM one whose lane free VRAM picked needs, and what was imported for them.
#[derive(Default)]
struct Granted {
    choices: Vec<stored::ModelChoice>,
    grants: Vec<ModelGrant>,
    warnings: Vec<String>,
    needs: Option<u64>,
    unbound: BTreeMap<String, (String, String)>,
    imported: Imported,
}

/// A named release as the newest of its series (xs-183): a model republished complete as a patch
/// serves whatever names the old release, as cargo's `^` and PEP 440's `~=` read a version. The
/// series is the release's prefix (`0.1` of `0.1.0`), and a prerelease is taken only for one. Its
/// public releases are read at most once a minute; unread, the release stands, but on a person's `own` computer a Hub that can't be
/// reached isn't asked the next thing. `stop` ends the read.
fn forward(source: &hub::Source, named: Named, own: bool, stop: &Stop) -> Result<(Named, Option<String>), Failure> {
    static READ: Mutex<BTreeMap<(String, String), (Instant, Vec<String>)>> = Mutex::new(BTreeMap::new());
    let Some((org, name)) = named.model.split_once('/').filter(|_| !named.release.is_empty() && !named.model.starts_with("local/")) else {
        return Ok((named, None));
    };
    let key = (source.names().to_owned(), named.model.clone());
    let held = READ.lock().unwrap().get(&key).filter(|(at, _)| at.elapsed() < Duration::from_secs(60)).map(|(_, r)| r.clone());
    let releases = match held {
        Some(releases) => releases,
        None => {
            let card = match hub::Catalog::new(source, stop).map(|catalog| catalog.at_once(own).model(org, name)) {
                Ok(Ok(card)) => card,
                Ok(Err(::api::hub::Error::Unreached(why))) if own => return Err((UNREACHABLE, why)),
                _ => return Ok((named, None)),
            };
            let releases: Vec<String> = card.releases.into_iter().map(|r| r.version).collect();
            READ.lock().unwrap().insert(key, (Instant::now(), releases.clone()));
            releases
        }
    };
    Ok(match api::release::newest_fix(&named.release, releases.iter().map(String::as_str)).map(str::to_owned) {
        Some(newer) => {
            let said = format!("{} resolves to {newer}, its newest fix", named.release);
            (Named { release: newer, ..named }, Some(said))
        }
        None => (named, None),
    })
}

fn holds_lora(slot: &Value) -> bool {
    api::choices::holds_lora(api::interface::slot_param(slot).unwrap_or_default(), slot["class"].as_str().unwrap_or_default())
}

/// A call's main model, the one a run's `--lane` names (owner, 10-22), of the slots it binds. Its LoRAs and auxiliary models
/// take their own choice's lane, else the Hub's pick.
fn main_models(slots: &[Value]) -> Vec<&Value> {
    let built = slots.iter().filter(|slot| crate::gpu_service::constructed(slot) && !holds_lora(slot));
    api::choices::main_slots(built.map(|slot| (slot, slot["primary"] == true, slot["on_demand"] != true)))
}

/// Whether a plan goes on without `slot` when it does not bind: the call may never read an on-demand one, unless it's the
/// call's one main model.
fn may_stay_unbound(slot: &Value, mains: &[&Value]) -> bool {
    slot["on_demand"] == true && mains != [slot]
}

/// The components a slot reads (`components=`); none declared: all of them.
fn slot_components(slot: &Value) -> Vec<String> {
    (slot["components"].as_array())
        .map(|names| names.iter().filter_map(|n| n.as_str().map(str::to_owned)).collect())
        .unwrap_or_default()
}

/// What a slot says it loads (its `archs`), and the model it takes when none is chosen.
struct Loads {
    archs: tensorfs_tools::import::Archs,
    default: String,
}

impl Loads {
    /// `chosen`: the only components its model is to give, if any are named. A slot that says nothing readable rules nothing out.
    fn of(slot: &Value, chosen: &[String]) -> Self {
        let mut archs: tensorfs_tools::import::Archs = serde_json::from_value(slot["archs"].clone()).unwrap_or_default();
        if let ([part], Some(any)) = (chosen, archs.get("*").cloned()) {
            archs.remove("*");
            archs.entry(part.clone()).or_insert(any);
        }
        archs.retain(|component, _| component == "*" || chosen.is_empty() || chosen.contains(component));
        Self { archs, default: slot["default"].as_str().unwrap_or_default().to_owned() }
    }

    /// Refuses a checkpoint (its model, release and lane; its header `read`) of an architecture its slot doesn't load.
    fn check(&self, (model, release, lane): (&str, &str, &str), read: &Header) -> Result<(), Failure> {
        use tensorfs_tools::import;
        let parts = read.components().iter().filter(|part| !part.tensors.is_empty());
        let parts = parts.filter_map(|part| {
            let arch = read.component_arch(&part.name)?;
            let readable = import::experts_readable(arch, part.tensors.iter().map(|t| t.key.as_str()));
            Some(import::LoadPart { name: &part.name, arch, readable })
        });
        let why = import::cant_load(&self.archs, &parts.collect::<Vec<_>>(), " Install it again from its original files.");
        why.map_or(Ok(()), |why| Err(self.refusal(&called(model, release, lane), &why)))
    }

    fn refusal(&self, named: &str, why: &str) -> Failure {
        let instead = match self.default.is_empty() || named.starts_with(&self.default) {
            true => String::new(),
            false => format!(" Take {} instead", self.default),
        };
        ("model_arch_unsupported", format!("{named} can't run: {why}{instead}"))
    }
}

/// What a checkpoint is called: its model, release and lane, those it has.
fn called(model: &str, release: &str, lane: &str) -> String {
    let mut named = if model.is_empty() { "this checkpoint".to_owned() } else { model.to_owned() };
    if !release.is_empty() {
        named = format!("{named}@{release}");
    }
    if !lane.is_empty() {
        named = format!("{named} in {lane}");
    }
    named
}

/// What a prepared plan's resolution said, journaled beside it (`Granted`).
#[derive(Default, serde::Serialize, serde::Deserialize)]
struct Said {
    warnings: Vec<String>,
    needs: Option<u64>,
    #[serde(default)]
    imported: Imported,
}

/// What a checkpoint held here keeps on the GPU, by its header or tree.
fn gpu_bytes(store: &Store, id: &str) -> Option<u64> {
    let (_, header) = storage::structure(store, id).ok()?;
    Some(crate::precision::Profile::of(&header).gpu_bytes)
}

/// The refusal of the model `named` so.
fn cant_run(named: &str, why: &str, instead: &str) -> Failure {
    ("model_encoding_unsupported", format!("{named} can't run: {why} {instead}"))
}

/// What to run instead of the lane `refused`, of the release it is `published` in.
fn instead(published: Option<&api::hub::types::ModelRelease>, refused: &str) -> String {
    let Some(published) = published else {
        return "Take the model in another precision; of GGUF files, Q8_0, Q6_K, Q5_K, Q4_K, Q4_0 and Q4_1 run".into();
    };
    let computes = |kind: &String| !matches!(Dtype::parse(kind), Dtype::Other(_)) || tensorfs::ExecLayout::computes(kind);
    let others = published.lanes.iter().filter(|(name, lane)| *name != refused && lane.kinds.iter().all(computes));
    let lanes: Vec<&str> = others.map(|(name, _)| name.as_str()).collect();
    match lanes.is_empty() {
        true => "No other lane of this release runs either".into(),
        false => format!("The lanes of this release that run: {}", lanes.join(", ")),
    }
}

/// Whether free memory passed a better lane over, in the Hub's words (its `cozytensors.Select`).
fn lowered(reasons: &[String]) -> bool {
    reasons.iter().any(|why| why.contains(" free on "))
}

/// Whether a held answer read at `read_ms` is older than `FRESH`.
fn stale(read_ms: i64) -> bool {
    crate::machine::lifecycle::now_ms() - read_ms >= FRESH.as_millis() as i64
}

/// The machine's GPUs as a held resolution is keyed by: how many, what they run, and whether
/// multi-GPU gang scheduling is active for this plan (separating legacy single-lane cached
/// `degree=1` plans from multi-lane `gpu-worker` Ulysses gang plans).
fn machine_row(gpu: &Pool, multi_gpu_group: bool) -> String {
    if multi_gpu_group {
        format!("{}x{:?}:mg=1", gpu.width(), gpu.gpus(gpu.width() as u32))
    } else {
        format!("{}x{:?}", gpu.width(), gpu.gpus(gpu.width() as u32))
    }
}

/// Drop false-positive Hub VRAM-fit warnings (`"no lane of ... fits ... free ..."`) when the
/// resolved checkpoint carries CPU-resident PLE / Engram tables (`profile.gpu_bytes < profile.bytes`)
/// and its actual GPU-resident weights (`profile.gpu_bytes`) fit within `free_vram`.
fn filter_cpu_resident_fit_warnings(
    warnings: &mut Vec<String>,
    profile: &crate::precision::Profile,
    free_vram: u64,
) {
    if profile.gpu_bytes < profile.bytes && profile.gpu_bytes <= free_vram {
        warnings.retain(|w| !is_hub_vram_fit_warning(w));
    }
}

fn is_hub_vram_fit_warning(warning: &str) -> bool {
    warning.contains("no lane of ") && warning.contains(" fits ") && warning.contains(" free ")
}

/// Where a held resolution's precision warnings are journaled.
fn warnings_key(resolution: &str) -> String {
    json!(["warnings", resolution]).to_string()
}

/// A Hub model slot's checkpoint as its choice names it (th-245): by hash, else `model` at
/// `release` in the choice's lane; no lane is the Hub's pick (`resolve`).
pub(crate) fn choose(choice: &stored::ModelChoice, path: &str) -> Result<Named, Failure> {
    if choice.model.is_empty() {
        return Err(("model_choice_absent", format!("Choose a model for {path}")));
    }
    let tree = choice.manifest.as_ref().map(|m| ObjectRef { sha256: sha256::hex(&m.digest), length: m.length });
    Ok(Named { model: choice.model.clone(), release: choice.release.clone(), lane: choice.lane.clone(), tree, ..Named::default() })
}

/// A provider source made into a local model.
#[derive(Clone, Debug)]
pub(crate) struct Made {
    /// `local/source-<hash>`, named by the source's pinned spelling and converter.
    pub model: String,
    pub header: ObjectRef,
    /// The pinned source the provider resolved, or a written file's object.
    pub resolved: String,
    pub profiles: Vec<String>,
    /// How TensorFS read the source's layout, and what it verified it as: `detected h3.lora
    /// (musubi-tuner); LoRA of minimax-h3 transformer, trained on transformer_ref (…)`.
    pub format: String,
    /// The words its provider says a LoRA's prompt uses (Civitai's trainedWords, a Hugging Face card's instance_prompt).
    pub trigger: Vec<String>,
}

/// The providers as `providers`' tokens open them, until `stop`.
fn provider_access(providers: &Providers, stop: &Stop) -> tensorfs_tools::import::Access {
    let bearer = |token: &str| if token.is_empty() { String::new() } else { format!("bearer {token}") };
    let (cancelled, cancel_notify) = stop.flag();
    tensorfs_tools::import::Access {
        huggingface_token: bearer(&providers.huggingface),
        civitai_token: bearer(&providers.civitai),
        cancelled: Some(cancelled),
        cancel_notify: Some(cancel_notify),
        ..Default::default()
    }
}

/// Refuses a caller whose `providers` don't open `source`'s weights: it reads their first byte. An import held here says nothing
/// of who may have it, and a listing little: Civitai lists what it won't serve, and a URL isn't asked at all.
pub(crate) fn served(source: &str, providers: &Providers, stop: &Stop) -> Result<(), Failure> {
    use tensorfs_tools::import::remote;
    let access = provider_access(providers, stop);
    let read = || {
        let spec = remote::parse(source)?;
        if matches!(spec, remote::Spec::Local(_)) {
            return Ok(()); // a file its caller wrote here (`Runs::written`)
        }
        let listed = remote::list(&spec, &access)?;
        // A provider opens a model as a whole, and its largest file is its weights.
        let weights = listed.members.iter().filter(|m| !listed.exact || listed.root.is_empty() || m.path == listed.root).max_by_key(|m| m.length);
        let weights = weights.ok_or_else(|| Refusal { code: Code::MISSING_TENSOR, detail: format!("{} holds no file", tensorfs::fetch::shown(source)) })?;
        remote::read_range(weights, 0, 1, &access).map(drop)
    };
    read().map_err(|error| match stop.is_cancelled() {
        true => canceled(),
        false => refused("model_source_failed", error),
    })
}

/// The local `model` that a source was made into, `header` its checkpoint.
fn made(store: &Store, model: String, header: ObjectRef, choice: &stored::ModelChoice, resolved: String, trigger: Vec<String>) -> Made {
    let read = store.read(&header).ok().and_then(|bytes| tensorfs::format::Header::from_cbor(&bytes).ok());
    let format = (read.as_ref()).and_then(|h| tensorfs_tools::import::SourceFormat::read(&h.metadata)).map(|f| f.to_string()).unwrap_or_default();
    let family = read.and_then(|h| tensorfs_tools::family::summary(&h.metadata));
    let format = family.map_or(format.clone(), |f| format!("{format}; {f}"));
    Made { model, format, header, resolved, profiles: choice.profiles.clone(), trigger }
}

fn missing_here(named: &Named) -> Failure {
    (NEEDS_SIGN_IN, format!("{} isn't whole on this computer", named.shown()))
}

fn comes_with_render() -> Failure {
    (crate::ahead::COMES_WITH_RENDER, crate::ahead::COMES_WITH_RENDER_SAID.to_owned())
}

/// `source` imported into a local model as `choice` asks (normalized at ingest, design §6), or the one already
/// made from its pinned spelling in the same format by the same converter tables: a moving revision is read again,
/// a pinned one is reused. A `written` file is pinned by its object, its digest and name: its path
/// is this machine's alone.
#[allow(clippy::too_many_arguments)]
fn make_source(
    store: &Store,
    (source, written): (&str, Option<&str>),
    choice: &stored::ModelChoice,
    providers: &Providers,
    to_run: Option<&Loads>,
    only_held: bool,
    imports: Option<&(dyn Fn(crate::reclaim::Coming) -> Result<(), String> + Send + Sync)>,
    stop: &Stop,
    progress: &(dyn Fn(&str, u64, u64) + Sync),
) -> Result<Made, Failure> {
    let access = provider_access(providers, stop);
    let failed = |e: Refusal| match stop.is_cancelled() {
        true => canceled(),
        false => refused("model_source_failed", e),
    };
    let [converter] = match choice.profiles.as_slice() {
        [] => [None],
        [one] => [Some(one.as_str())],
        _ => return Err(("model_source_failed", "Multiple conversion tables matched this model source; expected exactly one.".into())),
    };
    let listed = tensorfs_tools::import::remote::parse(source)
        .and_then(|spec| tensorfs_tools::import::remote::list(&spec, &access))
        .map_err(failed)?;
    let pinned = written.unwrap_or(&listed.pinned);
    // A provider's source by its name; a file written here is a person's own, so its name stays out of the log.
    let named = if written.is_some() { "a-written-file" } else { tensorfs::fetch::shown(source) };
    let tables = tensorfs_tools::import::tables_digest();
    let families = tensorfs_tools::family::families_digest();
    let identity = json!(["cozy.machine-source-model/1", tensorfs::format::HEADER_FORMAT_V2, pinned, converter, tables, families, choice.trained_on, choice.archs]);
    let identity = serde_json_canonicalizer::to_vec(&identity)
        .map_err(|e| io_failure(io::Error::other(e)))?;
    let name = format!("source-{}", &sha256::hex_digest(&identity)[..40]);
    let made = |header: ObjectRef| made(store, format!("local/{name}"), header, choice, pinned.to_owned(), listed.trigger.clone());
    let held = crate::storage::local(store, &format!("local/{name}")).map_err(io_failure)?;
    if let Some(local) = held.filter(|local| store.holds(&local.header)) {
        crate::storage::transport(store, "import", named, &format!("header={} reused", local.header.id()));
        return Ok(made(local.header));
    }
    if only_held {
        return Err(comes_with_render());
    }
    if let Some(may) = imports {
        use tensorfs_tools::import::remote;
        let read = |member: &remote::Member| remote::Scope::new(&access, None).read_small(member);
        let taken = remote::parse(source).and_then(|spec| remote::list(&spec, &access)).and_then(|listed| remote::select(listed, None, remote::Files::All, &read)).map_err(failed)?;
        let far = taken.iter().filter(|member| matches!(member.at, remote::At::Remote { .. }));
        // One whose provider doesn't say how long it is may be of any length.
        let objects = far.map(|member| (format!("{pinned}/{}", member.path), member.length.unwrap_or(::api::room::LARGE))).collect();
        may(crate::reclaim::Coming { objects, cut: 0 }).map_err(roomless)?;
    }
    // What the import downloaded, for its transport line.
    let downloaded = std::sync::atomic::AtomicU64::new(0);
    let counted = |stage: &str, done: u64, total: u64| {
        if stage == "downloading" {
            downloaded.fetch_max(total, std::sync::atomic::Ordering::Relaxed);
        }
        progress(stage, done, total)
    };
    let request = tensorfs_tools::import::Request {
        sources: &[source.to_string()],
        converter,
        source_variant: None,
        trained_on: Some(choice.trained_on.as_str()).filter(|on| !on.is_empty()),
        to_run: to_run.map(|slot| &slot.archs),
        archs: &choice.archs,
        access: &access,
        tmp: &store.root().join("tmp"),
        progress: &counted,
        // The stop wakes the import itself (`access`).
        stop: None,
    };
    let started = Instant::now();
    let (header, files) = tensorfs_tools::import::into_store(store, &request, Some(&name)).map_err(|e| {
        // Of a written file only the code: the error's text calls it by its name.
        let why = match written { Some(_) => e.code.as_str().to_owned(), None => e.to_string().replace(source, named) };
        crate::storage::transport(store, "import-failed", named, &why);
        match (e.code, to_run) {
            (tensorfs::err::Code::ARCH_CANT_RUN, Some(slot)) => slot.refusal(tensorfs::fetch::shown(source), &e.detail),
            (tensorfs::err::Code::ENCODING_CANT_RUN, _) => cant_run(tensorfs::fetch::shown(source), &e.detail, &instead(None, "")),
            _ => failed(e),
        }
    })?;
    let closure = store.closure(&header).unwrap_or_default();
    let detail = format!(
        "header={} objects={} bytes={} downloaded={} seconds={:.1}",
        header.id(),
        closure.len(),
        closure.iter().map(|o| o.length).sum::<u64>(),
        downloaded.load(std::sync::atomic::Ordering::Relaxed),
        started.elapsed().as_secs_f64()
    );
    crate::storage::transport(store, "import", named, &detail);
    crate::storage::set_local(store, &name, &header, &files, "").map_err(io_failure)?;
    Ok(made(header))
}

/// Whether a checkpoint is one that no run loads any more, in `cozytensors/1`. A LoRA in it still goes onto a model.
pub(crate) fn old(read: &Header) -> bool {
    !read.is_v2() && !tensorfs_tools::family::Facts::of(read).is_some_and(|facts| facts.lora)
}

/// Why nothing runs or is made from `model`, whose header `read` (its `id`) is `cozytensors/1`, and what to do about it: its owner
/// imports it again; a Hub model is converted there.
pub(crate) fn outdated(read: &Header, id: &str, model: &str) -> String {
    let Some(name) = model.strip_prefix("local/").or(Some(model).filter(|m| m.is_empty())) else {
        // A project can hold a checkpoint from before its model was converted.
        return format!("This copy of {model} is from before its conversion on the Hub. Choose {model} again, by its name. If you \
            read this again then, it's still being converted, and this works once that's done.");
    };
    let noun = if tensorfs_tools::family::Facts::of(read).is_some_and(|facts| facts.lora) { "lora" } else { "model" };
    let source = read.metadata.get("source").and_then(|source| source.as_str());
    match name {
        "" => format!("The checkpoint {} was made by an earlier version of Cozy. Make it again, then run this again.", id),
        // Made for the run that named its source, which imports it again by itself.
        made if made.starts_with("source-") => format!("{} is in the format of an earlier version of Cozy. Run this again with its source. If that is a \
            .cozytensors file, use what the file was made from.", source.unwrap_or(model)),
        _ => format!("{model} was imported by an earlier version of Cozy. Import it again, then run this again: cozy {noun} install {} {model}",
            source.unwrap_or("<its source>")),
    }
}

/// Why `reclaim` lets a run's models not come.
fn roomless(why: String) -> Failure {
    let (code, said) = crate::access::code_of(&why);
    (code, said.to_owned())
}

/// The reader a request with no sign-in reads as: public content only.
const PUBLIC: &str = "*";

/// `failure`, reading `source` under no signer's capability: a private model reads as absent
/// there, so the reason names the sign-in that reads it (a pod's shell, a laptop not logged in).
fn unsigned(source: &hub::Source, failure: Failure, refusal: &tensorfs::err::Refusal) -> Failure {
    use tensorfs::err::Code;
    let absent = matches!(refusal.code, Code::REF_NOT_FOUND | Code::REPOSITORY_ABSENT | Code::CREDENTIAL_REQUIRED);
    match source.capability.is_none() && absent {
        true => (failure.0, format!("{}; this run carried no sign-in, and a private model reads only under one: `cozy login <email>` on the computer that sent it", failure.1)),
        false => failure,
    }
}

/// Why its Hub didn't resolve `named`, for a person: a model or release it doesn't have is said by its name (cl-1849). To who isn't signed in,
/// a private one reads as absent too. Where a lane was asked for, that may be what's missing, and the Hub's own words say which.
fn not_there(source: &hub::Source, named: &Named, refusal: tensorfs::err::Refusal) -> Failure {
    use tensorfs::err::Code;
    if !named.lane.is_empty() || !matches!(refusal.code, Code::REF_NOT_FOUND | Code::REPOSITORY_ABSENT) {
        return unsigned(source, refused("model_resolution_failed", refusal.clone()), &refusal);
    }
    let what = match named.release.as_str() {
        "" => format!("model {}", named.model),
        release => format!("release {release} of {}", named.model),
    };
    let private = match source.capability.is_none() {
        true => " If it's private, sign in first on the computer that sent this run: `cozy login <email>`.",
        false => "",
    };
    ("model_resolution_failed", format!("There's no {what} on the Hub.{private}"))
}

/// `failure` of `named`, a checkpoint by hash, read with no sign-in: it is private (or absent).
fn private(source: &hub::Source, named: &Named, failure: Failure, refusal: &tensorfs::err::Refusal) -> Failure {
    use tensorfs::err::Code;
    // An origin that only said "not now" said nothing about who may read it, nor does this machine's disk.
    let silent = failure.0 == UNREACHABLE || matches!(refusal.code, Code::ORIGIN_REFUSED | Code::CAPACITY_EXHAUSTED | Code::DISK_FAILED);
    match source.capability.is_none() && !silent {
        true => (failure.0, format!("Checkpoint {} is unavailable without a sign-in. Run cozy login <email> on the computer that sent this run ({refusal})", named.shown())),
        false => unsigned(source, failure, refusal),
    }
}

/// A TensorFS refusal as a run's reason; a download the disk cannot fit is its own, and one the
/// network left unanswered (TensorFS's `network` kind) is [`UNREACHABLE`].
fn refused(code: &'static str, refusal: tensorfs::err::Refusal) -> Failure {
    match refusal.code {
        tensorfs::err::Code::CAPACITY_EXHAUSTED => ("machine_disk_full", format!("This machine's disk is full ({}).", refusal.detail)),
        tensorfs::err::Code::DISK_FAILED => ("machine_disk_failed", format!("This machine's disk failed ({}).", refusal.detail)),
        // The run's capability was refused (expired); without one a private object is absent.
        tensorfs::err::Code::CREDENTIAL_REQUIRED => ("hub_credential_refused", refusal.detail),
        // A provider's own answer to a token it wants, or one it refused.
        tensorfs::err::Code::PERMISSION_DENIED => (code, format!("The model's source refused the download ({refusal}). A gated or private model needs your \
            Hugging Face or Civitai token on the computer that sent the render: set HF_TOKEN or CIVITAI_TOKEN there, or huggingface_token or civitai_token in Cozy's config.")),
        _ if tensorfs::Failure::from(refusal.clone()).kind == tensorfs::Kind::Network => (UNREACHABLE, refusal.to_string()),
        _ => (code, refusal.to_string()),
    }
}

/// A local model (`local/<name>`) as this machine holds it. Absent, the reason says that
/// a `local/` name lives on the machine that runs it, and how to put it there.
fn held_local(store: &Store, model: &str) -> Result<storage::Local, Failure> {
    let held = storage::local(store, model).map_err(io_failure)?.filter(|local| store.holds(&local.header));
    held.ok_or_else(|| ("checkpoint_absent", format!(
        "This machine doesn't have the model {model}. A local/ model lives on the machine that runs it, so download it to this \
         machine as {model} first.")))
}

/// Sorted, deduplicated component names declared on a model slot (empty means whole checkpoint).
fn slot_components_key(slot: &Value) -> Vec<String> {
    let mut comps: Vec<String> = slot
        .get("components")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|c| c.as_str().map(str::to_owned))
        .collect();
    comps.sort();
    comps.dedup();
    comps
}

/// Union `incoming`'s declared `components` into `existing` (if either omits `components` or is
/// empty, the whole checkpoint is needed so `components` is cleared).
fn merge_slot_components(existing: &mut Value, incoming: &Value) {
    let Some(existing_obj) = existing.as_object_mut() else {
        return;
    };
    let incoming_comps: Vec<String> = incoming
        .get("components")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|c| c.as_str().map(str::to_owned))
        .collect();
    if incoming_comps.is_empty() {
        existing_obj.remove("components");
        return;
    }
    let Some(existing_arr) = existing_obj
        .get_mut("components")
        .and_then(Value::as_array_mut)
    else {
        return;
    };
    if existing_arr.is_empty() {
        return;
    }
    for comp in incoming_comps {
        if !existing_arr.iter().any(|v| v.as_str() == Some(comp.as_str())) {
            existing_arr.push(Value::String(comp));
        }
    }
}

/// Combine two CEL `needs` rules when identical `(param, default, components)` slots from two
/// callees deduplicate into one promoted slot. Returns `None` when unconditional (either rule is
/// `None` or the combined expression exceeds CEL's 1024-byte rule budget).
fn combine_needs_rules(existing: Option<&str>, incoming: Option<&str>) -> Option<String> {
    const MAX_COMBINED_RULE: usize = 1024;
    let (Some(a), Some(b)) = (existing, incoming) else {
        return None;
    };
    let (a, b) = (a.trim(), b.trim());
    if a == b {
        return Some(a.to_owned());
    }
    let combined = format!("({a}) || ({b})");
    (combined.len() <= MAX_COMBINED_RULE).then_some(combined)
}

/// Promote transitive same-package GPU child model slots onto CPU-orchestrated parent entrypoints
/// (`accelerator: false` with non-empty `calls` to internal GPU tasks — e.g.
/// `_/moss-image/generate` / `image` -> `text_to_image`, `_/minimax-h3/upscale` -> `regenerate_shot`,
/// `_/minimax-h3/generate` / `edit` -> `fl2va_segment` / `ref2va_segment`) when publishing a native
/// Strassen (`gpu-worker`) generation.
///
/// In Python, these CPU parents ran Python orchestration code that invoked internal GPU children
/// via `ChildCall` RPC. In Strassen zero-Python, `gpu-worker` executes the full pipeline
/// directly on GPU, so Engine must resolve and bind the child GPU models onto the parent's `Load`
/// command and allocate a GPU for it.
///
/// CPU parents that already declare optional / `weights: true` slots (like `_/moss-image/generate`'s
/// `edit_lora`, `pose`, `depth`, `canny`, `lineart`, `sketch` or `_/minimax-h3/edit`'s edit LoRA
/// slots) preserve all parent slot declarations untouched and merge missing child GPU slots
/// alongside them. GPU entrypoints that already declare `models`, internal entrypoints, and
/// `quantize` are left untouched. The primary callee's slots preserve their original `on_demand`
/// flags; secondary callees' additional slots are marked `on_demand: true` so plain T2I does not
/// eagerly download optional edit/controlnet/upscaler weights. Direct callees' CEL `needs` rules
/// are preserved on promoted slots so `Plan::needs` waits on the active callee's exact component
/// subset without downloading unused secondary trunks.
pub(crate) fn promote_native_parent_entrypoint_models(package: &str, interface: &Value) -> Value {
    let mut normalized = interface.clone();
    let entries_key = if interface.get("functions").and_then(Value::as_array).is_some() {
        "functions"
    } else if interface.get("entrypoints").and_then(Value::as_array).is_some() {
        "entrypoints"
    } else {
        return normalized;
    };
    let Some(entries_snapshot) = interface.get(entries_key).and_then(Value::as_array) else {
        return normalized;
    };
    let by_name: BTreeMap<String, Value> = entries_snapshot
        .iter()
        .filter_map(|e| Some((api::interface::name(e)?.to_owned(), e.clone())))
        .collect();

    let normalize_pkg_short = |raw: &str| -> String {
        raw.rsplit('/')
            .next()
            .unwrap_or(raw)
            .to_ascii_lowercase()
            .replace('_', "-")
    };
    let pkg_short = normalize_pkg_short(package);
    let parent_family = interface
        .get("family")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| api::builtins::find(package).map(|b| b.spec.family));
    let mut external_packages: BTreeMap<String, BTreeMap<String, Value>> = BTreeMap::new();

    let callee_priority = |parent_name: &str, callee_fn: &str| -> u8 {
        let p = parent_name.to_ascii_lowercase();
        let c = callee_fn.to_ascii_lowercase();
        if p.contains("upscale") || p.contains("regenerate") {
            if c.contains("regenerate") {
                0
            } else if c.contains("upscal") {
                1
            } else {
                2
            }
        } else if matches!(
            c.as_str(),
            "text_to_image"
                | "t2i"
                | "fl2va_segment"
                | "fl2va"
                | "generate_inner"
                | "render_segment"
                | "render"
                | "base"
        ) {
            0
        } else if c.contains("edit")
            || c.contains("control")
            || c.contains("inpaint")
            || c.contains("upscal")
            || c.contains("regenerate")
            || c.contains("ref2va")
            || c.contains("upsampl")
            || c.contains("caption")
            || c.contains("lora")
            || c.contains("depth")
            || c.contains("pose")
            || c.contains("canny")
            || c.contains("scribble")
            || c.contains("lineart")
        {
            2
        } else {
            1
        }
    };

    let Some(entries_mut) = normalized
        .get_mut(entries_key)
        .and_then(Value::as_array_mut)
    else {
        return normalized;
    };

    for entry in entries_mut.iter_mut() {
        let Some(parent_name) = api::interface::name(entry).map(str::to_owned) else {
            continue;
        };
        if api::interface::internal(entry)
            || parent_name == api::interface::RECIPES
            || entry.get("ephemeral").and_then(Value::as_bool) == Some(true)
        {
            continue;
        }
        let existing_models = api::interface::models(entry).to_vec();
        let has_calls = entry
            .get("calls")
            .and_then(Value::as_array)
            .is_some_and(|c| !c.is_empty());
        let is_cpu = api::interface::cpu(entry);
        // A weightless orchestrator runs its declared public operations as real
        // child requests. Hoisting the children's models here would turn that
        // parent into a GPU job and load all of their weights twice. Legacy
        // wrappers over internal segments still require slot promotion.
        if is_cpu && existing_models.is_empty() && has_calls
            && api::builtins::find(package)
                .is_some_and(|b| !crate::calls::declared_children(b, Some(&parent_name)).is_empty())
        {
            continue;
        }
        // Promote onto CPU-orchestrated parents (`accelerator: false`) with `calls` even when they
        // already declare optional/`weights: true` slots (e.g. `_/moss-image/generate`,
        // `_/moss-image/image`, `_/minimax-h3/edit`), as well as any non-internal parent with no
        // declared `models`.
        if !existing_models.is_empty() && !(is_cpu && has_calls) {
            continue;
        }

        // Collect GPU callees transitively from `calls` (same-package AND cross-package built-in
        // callees like `orbit` -> `minimax-h3::ref2va_segment`, cycle-safe via `visited`).
        // Direct calls preserve their CEL `needs` rule (which references the parent's request
        // schema); statically disabled direct calls (`needs: "false"`) are skipped.
        let mut collected: Vec<(String, Vec<Value>, Option<String>)> = Vec::new();
        let mut visited: HashSet<(String, String)> =
            HashSet::from([(pkg_short.clone(), parent_name.clone())]);
        let mut queue: std::collections::VecDeque<(String, Value, bool)> =
            std::collections::VecDeque::new();
        queue.push_back((pkg_short.clone(), entry.clone(), true));

        while let Some((cur_pkg_short, cur, is_direct)) = queue.pop_front() {
            let Some(calls) = cur.get("calls").and_then(Value::as_array) else {
                continue;
            };
            for call in calls {
                let call_pkg = call.get("package").and_then(Value::as_str).unwrap_or_default();
                let call_fn = call.get("function").and_then(Value::as_str).unwrap_or_default();
                if call_fn.is_empty() {
                    continue;
                }
                let target_pkg_short = if call_pkg.is_empty() {
                    cur_pkg_short.clone()
                } else {
                    normalize_pkg_short(call_pkg)
                };
                let is_root_pkg = target_pkg_short == pkg_short;
                let callee_entry: Option<Value> = if is_root_pkg {
                    by_name.get(call_fn).cloned()
                } else {
                    if !external_packages.contains_key(&target_pkg_short) {
                        if let Some(builtin) = api::builtins::find(call_pkg) {
                            // Only promote cross-package built-in GPU slots when the callee shares
                            // the parent's model family (e.g. `orbit` -> `minimax-h3`, both
                            // `family: "minimax-h3"`). Weightless cross-family orchestrators (e.g.
                            // `_/prompt-enhancer` calling `_/qwen4/ask`) run deviceless on CPU and
                            // invoke their children via `Engine::calls`.
                            let same_family = parent_family
                                .is_some_and(|pf| pf.eq_ignore_ascii_case(builtin.spec.family));
                            if same_family {
                                let iface = builtin.interface_value();
                                let map: BTreeMap<String, Value> = api::interface::entrypoints(&iface)
                                    .filter_map(|e| Some((api::interface::name(e)?.to_owned(), e.clone())))
                                    .collect();
                                external_packages.insert(target_pkg_short.clone(), map);
                            } else {
                                external_packages.insert(target_pkg_short.clone(), BTreeMap::new());
                            }
                        } else {
                            external_packages.insert(target_pkg_short.clone(), BTreeMap::new());
                        }
                    }
                    external_packages
                        .get(&target_pkg_short)
                        .and_then(|m| m.get(call_fn))
                        .cloned()
                };
                if !is_root_pkg && callee_entry.is_none() {
                    continue;
                }
                let declared_needs = call.get("needs").and_then(Value::as_str).map(str::trim);
                if declared_needs == Some("false") {
                    continue;
                }
                let raw_needs = if is_direct && is_root_pkg {
                    declared_needs
                } else {
                    None
                };
                let call_needs = raw_needs
                    .filter(|rule| !rule.is_empty() && *rule != "true")
                    .map(str::to_owned);
                if !visited.insert((target_pkg_short.clone(), call_fn.to_owned())) {
                    continue;
                }
                let callee_has_calls = callee_entry.as_ref().is_some_and(|ce| {
                    ce.get("calls")
                        .and_then(Value::as_array)
                        .is_some_and(|c| !c.is_empty())
                });
                let call_is_cpu =
                    call.get("accelerator").and_then(Value::as_bool) == Some(false);
                if call_is_cpu || callee_entry.as_ref().is_some_and(api::interface::cpu) {
                    // Traverse intermediate CPU orchestrators that themselves call GPU tasks
                    // (e.g. `orbit` -> `minimax-h3::render_shot` -> `ref2va_segment`).
                    if callee_has_calls {
                        if let Some(ce) = callee_entry {
                            queue.push_back((target_pkg_short, ce, false));
                        }
                    }
                    continue;
                }
                let entry_models = callee_entry
                    .as_ref()
                    .map(|ce| api::interface::models(ce).to_vec())
                    .unwrap_or_default();
                let call_models = call
                    .get("models")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                let slots = if !entry_models.is_empty() {
                    entry_models
                } else {
                    call_models
                };
                if !slots.is_empty() {
                    collected.push((call_fn.to_owned(), slots, call_needs));
                } else if callee_has_calls {
                    if let Some(ce) = callee_entry {
                        queue.push_back((target_pkg_short, ce, false));
                    }
                }
            }
        }

        // Legacy interface fallback (matching `api::interface::Interface::needs_gpu`):
        // an `accelerator: false` parent with no `calls` array in a package whose internal GPU
        // entrypoints declare models.
        if collected.is_empty() && is_cpu && !has_calls {
            for other in entries_snapshot {
                let Some(other_name) = api::interface::name(other) else {
                    continue;
                };
                if !api::interface::internal(other) || api::interface::cpu(other) {
                    continue;
                }
                let slots = api::interface::models(other);
                if !slots.is_empty() {
                    collected.push((other_name.to_owned(), slots.to_vec(), None));
                }
            }
        }

        if collected.is_empty() {
            continue;
        }

        collected.sort_by_key(|(callee_fn, _, _)| callee_priority(&parent_name, callee_fn));

        let existing_count = existing_models.len();
        let mut promoted: Vec<Value> = existing_models;
        let mut used_params: HashSet<String> = HashSet::new();
        let mut seen_parent_param_default: HashSet<(String, String)> = HashSet::new();
        let mut promoted_by_exact: HashMap<(String, String, Vec<String>), usize> = HashMap::new();
        let mut promoted_unconditional: HashMap<(String, String), usize> = HashMap::new();
        let mut promoted_canonical: HashMap<(String, String), (String, String)> = HashMap::new();

        // Seed existing parent slot parameter names & defaults so promoted child slots never
        // clobber parent declarations.
        for existing in &promoted {
            let orig_path = existing
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let raw_param = orig_path
                .rsplit_once(".models.")
                .map(|(_, p)| p)
                .or_else(|| orig_path.rsplit('.').next())
                .unwrap_or_default();
            if !raw_param.is_empty() && !raw_param.contains('.') {
                used_params.insert(raw_param.to_owned());
                let default_str = existing
                    .get("default")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                seen_parent_param_default.insert((raw_param.to_owned(), default_str));
            }
        }

        for (callee_idx, (callee_fn, slots, call_needs)) in collected.into_iter().enumerate() {
            let is_primary_callee = callee_idx == 0;
            for mut slot in slots {
                let Some(slot_obj) = slot.as_object_mut() else {
                    continue;
                };
                let orig_path = slot_obj
                    .get("path")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                let raw_param = orig_path
                    .rsplit_once(".models.")
                    .map(|(_, p)| p)
                    .or_else(|| orig_path.rsplit('.').next())
                    .unwrap_or_default()
                    .to_owned();
                if raw_param.is_empty() || raw_param.contains('.') {
                    continue;
                }
                let default_str = slot_obj
                    .get("default")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                if seen_parent_param_default.contains(&(raw_param.clone(), default_str.clone())) {
                    continue;
                }
                let comp_key = slot_components_key(&Value::Object(slot_obj.clone()));
                if let Some(&idx) =
                    promoted_by_exact.get(&(raw_param.clone(), default_str.clone(), comp_key.clone()))
                {
                    let existing_needs = promoted[idx]
                        .get("needs")
                        .and_then(Value::as_str)
                        .map(str::to_owned);
                    let combined =
                        combine_needs_rules(existing_needs.as_deref(), call_needs.as_deref());
                    if let Some(obj) = promoted[idx].as_object_mut() {
                        match combined {
                            Some(rule) => {
                                obj.insert("needs".into(), Value::String(rule));
                            }
                            None => {
                                obj.remove("needs");
                                promoted_unconditional
                                    .entry((raw_param.clone(), default_str.clone()))
                                    .or_insert(idx);
                            }
                        }
                    }
                    push_promoted_source_path(&mut promoted[idx], &orig_path);
                    continue;
                }
                if call_needs.is_none() {
                    if let Some(&idx) =
                        promoted_unconditional.get(&(raw_param.clone(), default_str.clone()))
                    {
                        merge_slot_components(&mut promoted[idx], &slot);
                        push_promoted_source_path(&mut promoted[idx], &orig_path);
                        let merged_key = slot_components_key(&promoted[idx]);
                        promoted_by_exact.insert((raw_param, default_str, merged_key), idx);
                        continue;
                    }
                }
                let param = if !used_params.contains(&raw_param) {
                    raw_param.clone()
                } else {
                    let disambiguated = api::interface::child_param(&callee_fn, &raw_param);
                    if used_params.contains(&disambiguated) {
                        continue;
                    }
                    disambiguated
                };
                used_params.insert(param.clone());
                let promoted_path = format!("{parent_name}.models.{param}");
                slot_obj.insert("path".into(), Value::String(promoted_path.clone()));
                if slot_obj.contains_key("slot") {
                    slot_obj.insert("slot".into(), Value::String(param.clone()));
                }
                if slot_obj.contains_key("param") {
                    slot_obj.insert("param".into(), Value::String(param.clone()));
                }
                if !orig_path.is_empty() {
                    slot_obj.insert("source_path".into(), Value::String(orig_path));
                }
                if !default_str.is_empty() {
                    if let Some((canonical_path, canonical_param)) =
                        promoted_canonical.get(&(raw_param.clone(), default_str.clone()))
                    {
                        if canonical_param != &param {
                            slot_obj.insert(
                                "canonical_path".into(),
                                Value::String(canonical_path.clone()),
                            );
                            slot_obj.insert(
                                "canonical_param".into(),
                                Value::String(canonical_param.clone()),
                            );
                        }
                    } else {
                        promoted_canonical.insert(
                            (raw_param.clone(), default_str.clone()),
                            (promoted_path, param.clone()),
                        );
                    }
                }
                if slot_obj
                    .get("class")
                    .and_then(Value::as_str)
                    .is_none_or(str::is_empty)
                {
                    slot_obj.insert("class".into(), Value::String("Model".into()));
                }
                match &call_needs {
                    Some(rule) => {
                        slot_obj.insert("needs".into(), Value::String(rule.clone()));
                    }
                    None => {
                        slot_obj.remove("needs");
                    }
                }
                if !is_primary_callee {
                    slot_obj.insert("on_demand".into(), Value::Bool(true));
                }
                let idx = promoted.len();
                promoted.push(slot);
                promoted_by_exact.insert((raw_param.clone(), default_str.clone(), comp_key), idx);
                if call_needs.is_none() {
                    promoted_unconditional.insert((raw_param, default_str), idx);
                }
            }
        }

        if promoted.len() > existing_count {
            if let Some(entry_obj) = entry.as_object_mut() {
                entry_obj.insert("models".into(), Value::Array(promoted));
                if entry_obj.get("accelerator").and_then(Value::as_bool) == Some(false) {
                    entry_obj.remove("accelerator");
                }
            }
        }
    }

    normalized
}

fn push_promoted_source_path(slot: &mut Value, orig_path: &str) {
    if orig_path.is_empty() {
        return;
    }
    let Some(obj) = slot.as_object_mut() else {
        return;
    };
    let mut paths: Vec<Value> = match obj.get("source_paths").and_then(Value::as_array) {
        Some(existing) => existing.clone(),
        None => obj
            .get("source_path")
            .and_then(Value::as_str)
            .filter(|p| !p.is_empty())
            .map(|p| vec![Value::String(p.to_owned())])
            .unwrap_or_default(),
    };
    if !paths.iter().any(|v| v.as_str() == Some(orig_path)) {
        paths.push(Value::String(orig_path.to_owned()));
    }
    obj.insert("source_paths".into(), Value::Array(paths));
}

/// Whether `slot` is a child's that its native parent binds and runs itself (`promote_native_parent_entrypoint_models`).
fn promoted_slot(slot: &Value) -> bool {
    slot["source_path"].is_string()
}

/// The slot a choice's `parameter` names, without the package it may stand behind: `entry`'s own `package`, or that of a
/// child it calls (`_/minimax-h3/ref2va_segment.models.base_model` of `orbit`).
fn slot_named<'a>(package: &str, entry: &Value, parameter: &'a str) -> &'a str {
    let Some((named, path)) = parameter.rsplit_once('/') else { return parameter };
    let builtin = |package: &str| api::builtins::find(package).map(|builtin| builtin.package);
    let called = path.split_once(".models.").is_some_and(|(function, _)| {
        entry["calls"].as_array().into_iter().flatten().any(|call| {
            call["function"] == function && builtin(named).is_some() && builtin(call["package"].as_str().unwrap_or_default()) == builtin(named)
        })
    });
    if named == package || called { path } else { parameter }
}

/// Whether `name` is `slot`'s own: bare, by path, or by that of a child slot it was promoted from.
fn names_slot(root: &str, slot: &Value, name: &str) -> bool {
    api::interface::slot_param(slot) == Some(name)
        || api::interface::full_slot_path(root, slot).is_ok_and(|path| path == name)
        || slot_source_paths(slot).contains(&name)
}

/// Whether `choice` is for a slot of `entry` itself, not of a function it calls.
pub(crate) fn names_root(package: &str, entry: &Value, choice: &stored::ModelChoice) -> bool {
    let root = api::interface::name(entry).unwrap_or_default();
    let name = slot_named(package, entry, &choice.parameter);
    api::interface::models(entry).iter().any(|slot| names_slot(root, slot, name))
}

/// The run's choices as one for each slot `entry` binds, under that slot's path: those naming the slot, else those naming
/// the sibling it shares a model with. A model and a LoRA list may come from two choices, never two that differ. Whatever
/// reaches no slot this request reads is refused by name; a sandboxed package's calls take the choices addressed to them.
fn root_choices(
    (package, native): (&str, bool), entry: &Value, slots: &[Value], unneeded: &BTreeSet<String>, choices: &[stored::ModelChoice],
) -> Result<Vec<stored::ModelChoice>, Failure> {
    let root = api::interface::name(entry).unwrap_or_default();
    let named: Vec<_> = choices.iter().map(|choice| (slot_named(package, entry, &choice.parameter), choice)).collect();
    let sibling = |slot: &Value, name: &str| slot["canonical_path"] == name || slot["canonical_param"] == name;
    let model_of = |choice: &stored::ModelChoice| {
        stored::ModelChoice { parameter: String::new(), adapters: vec![], components: vec![], ..choice.clone() }
    };
    let bound = bound_slots(slots, unneeded);
    let mut own = Vec::<stored::ModelChoice>::new();
    for slot in &bound {
        let picked = |wanted: fn(&stored::ModelChoice) -> bool| {
            let by = |names: &dyn Fn(&str) -> bool| named.iter().filter(|(name, c)| names(name) && wanted(c)).map(|(_, c)| *c).collect::<Vec<_>>();
            let exact = by(&|name| names_slot(root, slot, name));
            if exact.is_empty() { by(&|name| sibling(slot, name)) } else { exact }
        };
        let (models, adapted, parts) = (picked(model_override), picked(|c| !c.adapters.is_empty()), picked(|c| !c.components.is_empty()));
        let path = slot["path"].as_str().unwrap_or_default();
        if models.iter().any(|c| model_of(c) != model_of(models[0]))
            || adapted.iter().any(|c| c.adapters != adapted[0].adapters)
            || parts.iter().any(|c| c.components != parts[0].components)
        {
            return Err(("model_choice_conflict", format!("Different choices address one model slot, {path}. Keep one of them.")));
        }
        let Some(first) = models.first().or(adapted.first()).or(parts.first()) else { continue };
        own.push(stored::ModelChoice {
            parameter: path.into(),
            adapters: adapted.first().map(|c| c.adapters.clone()).unwrap_or_default(),
            components: parts.first().map(|c| c.components.clone()).unwrap_or_default(),
            ..(*first).clone()
        });
    }
    for (name, choice) in named {
        let reached: Vec<_> = slots.iter().filter(|slot| names_slot(root, slot, name) || sibling(slot, name)).collect();
        // The package's own on-demand slot, which this request leaves out.
        if reached.iter().any(|slot| !promoted_slot(slot) && !bound.contains(slot)) {
            continue;
        }
        if reached.is_empty() {
            match name.split_once(".models.") {
                Some((function, _)) if function != root && native => {}
                Some((function, _)) if function != root => continue,
                _ => return Err(("model_choice_unused", format!("Unknown model slot '{}': this entrypoint does not declare that model.", choice.parameter))),
            }
        }
        let model = (model_override(choice) && !own.iter().any(|c| model_of(c) == model_of(choice))).then_some(("model", &choice.source, &choice.model));
        let adapter = choice.adapters.iter().find(|adapter| !own.iter().any(|c| c.adapters.contains(adapter))).map(|a| ("LoRA", &a.source, &a.model));
        if let Some((kind, source, model)) = model.or(adapter) {
            let what = if source.is_empty() { model } else { source };
            let reads: Vec<_> = bound.iter().filter_map(api::interface::slot_param).collect();
            return Err(("model_choice_unused", format!(
                "This {root} request would not use the {kind} {what} chosen for {}: it reads {}. Remove that choice, or address one of those.", choice.parameter, reads.join(", "),
            )));
        }
    }
    Ok(own)
}

/// All child slot paths represented by a promoted native parent slot (its primary
/// `source_path` plus any deduplicated sibling `source_paths`).
pub(crate) fn slot_source_paths(slot: &Value) -> Vec<&str> {
    let mut out = Vec::new();
    if let Some(primary) = slot.get("source_path").and_then(Value::as_str) {
        if !primary.is_empty() {
            out.push(primary);
        }
    }
    if let Some(extra) = slot.get("source_paths").and_then(Value::as_array) {
        for item in extra {
            if let Some(path) = item.as_str() {
                if !path.is_empty() && !out.contains(&path) {
                    out.push(path);
                }
            }
        }
    }
    out
}

/// A hold a generation keeps while a run may read it (`catalog`).
fn hold_generation(dir: &Path) -> Result<(), Failure> {
    File::create(dir.join(".hold")).map(drop).map_err(io_failure)
}

/// The generation at `dir` published: its record written last, by rename, so only a whole
/// generation ever resolves (`catalog`).
pub(crate) fn publish_generation(dir: &Path, record: &Value) -> Result<(), Failure> {
    fs::write(dir.join(INTERFACE), record["interface"].to_string()).map_err(io_failure)?;
    let staged = dir.join(".generation.json.new");
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&staged)
        .map_err(io_failure)?;
    file.write_all(record.to_string().as_bytes())
        .and_then(|_| file.sync_all())
        .map_err(io_failure)?;
    fs::rename(&staged, dir.join("generation.json")).map_err(io_failure)?;
    platform::durable::sync_dir(dir)
        .and_then(|()| platform::durable::sync_dir(dir.parent().unwrap_or(dir)))
        .map_err(|error| io_failure(error.into()))
}

/// Write an atomic zero-`uv`, zero-Python generation directory for a native Rust executor
/// (`gpu-worker`). Only the atomic `generation.json` rename makes it resolvable by
/// [`crate::catalog::Catalog::resolve`].
pub(crate) fn publish_native_generation(
    generations: &Path,
    identity: &str,
    package: &str,
    release: &str,
    interface: &Value,
    source_digest: &str,
    native: &crate::native_executor::NativeExecutor,
) -> Result<(), Failure> {
    let dir = generations.join(identity);
    if installed_whole(&dir, identity) {
        return Ok(());
    }
    if dir.exists() {
        fs::remove_dir_all(&dir).map_err(io_failure)?;
    }
    fs::create_dir_all(&dir).map_err(io_failure)?;
    hold_generation(&dir)?;
    // Both files from one: what's installed is what the release beside it says.
    let module = native.wasm_module().map(|(_, sha256)| release::Module { sha256: sha256.to_owned(), length: 0 });
    let card = Card::of(Release::own(interface, module.as_ref()), "").map_err(|why| ("package_prepare_interface_invalid", why))?;
    let effective_interface = execution_interface(package, &card.interface, Some(native))?;
    let application = api::interface::application(&effective_interface).ok_or((
        "package_prepare_interface_invalid",
        "The package metadata is missing its application name.".to_string(),
    ))?;
    let record = json!({
        "identity": identity,
        "package": package,
        "version": release,
        "application": application,
        "native_executor": native,
        "dependencies": [
            {"name": native.kind_str(), "version": env!("CARGO_PKG_VERSION")},
            {"name": "tensorfs", "version": tensorfs::VERSION},
        ],
        "interface": effective_interface,
        "environment": identity,
        "source_digest": source_digest,
    });
    publish_generation(&dir, &record)?;
    keep_card(&dir, &card);
    Ok(())
}

/// A slot's caller adapters applied to its resolved base: each adapter downloaded, then one
/// adapter view composed (`adapter::compose`) over the components the call `runs`; the grant
/// then names the view, whose base chunks come with the call's other weights.
#[allow(clippy::too_many_arguments)]
fn apply_adapters(
    publisher: &Publisher,
    service: &Service,
    source: Option<&hub::Source>,
    resolve: &dyn Fn(&hub::Source, Named) -> Result<Named, Failure>,
    choice: &stored::ModelChoice,
    grant: &mut ModelGrant,
    runs: &[String],
    providers: &Providers,
    job: &Job,
) -> Result<(Vec<String>, Imported), Failure> {
    if choice.adapters.is_empty() {
        return Ok((vec![], Imported::new()));
    }
    let store = &publisher.store;
    job.stage(format!("preparing model adapters for {}", grant.slot));
    let object = |header: &str| {
        storage::held(store, header).map_err(|e| ("model_download_failed", format!("checkpoint {header} is not held: {e}")))
    };
    let (mut selections, mut names, mut unread, mut imported) = (vec![], vec![], vec![], Imported::new());
    for adapter in &choice.adapters {
        adapter.refuse_retired_scale()?;
        let mut name = if adapter.source.is_empty() { adapter.model.clone() } else { adapter.source.clone() };
        // The Hub model whose card says its recommended strength: a named one's, or a held one's as it was pulled.
        let mut carded = (adapter.source.is_empty() && !adapter.model.starts_with("local/")).then(|| adapter.model.clone());
        let mut downloads = false;
        let header = if adapter.source.is_empty() && adapter.model.starts_with("local/") {
            // One this machine holds by name (`cozy model install … local/<name>`).
            held_local(store, &adapter.model)?.header.id()
        } else if adapter.source.is_empty() && adapter.model.is_empty() && !adapter.manifest.is_empty() {
            // A caller's own LoRA slot handed to its call (`Weights.ref`, cl-1281): the checkpoint this machine holds, by its header,
            // named as it was pulled.
            let held = object(&adapter.manifest)?;
            let pulled = Pulled::of(store, &held).ok().flatten();
            name = pulled.as_ref().map_or_else(|| adapter.manifest.clone(), |pulled| format!("{}@{}", pulled.model, pulled.release));
            carded = pulled.map(|pulled| pulled.model);
            held.id()
        } else if adapter.source.is_empty() {
            // By name, resolved at the Hub, or the owner's by hash (th-245).
            if adapter.model.is_empty() {
                return Err(("adapter_absent", format!("A LoRA adapter selected for '{}' is missing its model name.", grant.slot)));
            }
            let tree = (!adapter.manifest.is_empty())
                .then(|| ObjectRef { sha256: adapter.manifest.trim_start_matches("sha256:").into(), length: 0 });
            let source = source.ok_or_else(|| ("hub_access_absent",
                format!("an adapter of {} names a Hub model, and this run carries no Hub access: `cozy login <email>` on the computer that sent it, then run it again", grant.slot)))?;
            let named = resolve(source, Named {
                model: adapter.model.clone(),
                release: adapter.release.clone(),
                lane: adapter.lane.clone(),
                tree,
                ..Named::default()
            })?;
            // An adapter is small and its view composes from all of it (its α are read): it comes whole. A list item's comes while it
            // plans, ahead of Render, and stops when its list drops it before it is in line (`ahead::admit`, cl-1281).
            if crate::ahead::only_held(store, job.caller.sent_as()) && !publisher.pulled_whole(&named, None) {
                return Err(comes_with_render());
            }
            downloads = !publisher.pulled_whole(&named, None);
            let _download = job.within(crate::activity::Kind::Download, &adapter.model);
            let room = job.imports.as_deref().map(|may| may as &dyn Fn(crate::reclaim::Coming) -> Result<(), String>);
            publisher.ensure(source, &named, job.order, job.stop.as_ref(), room, &|d, t| job.bytes(d, t))?;
            named.header()?.id()
        } else {
            // A provider-source LoRA (civitai://, hf://) is made here, normalized at ingest.
            let import = crate::activity::Import::new(&adapter.source, job.caller.sent_as());
            let asked = stored::ModelChoice { profiles: adapter.profiles.clone(), ..Default::default() };
            let made = publisher.make(ModelSource::Named(&adapter.source), &asked, providers, (&service.engine, job.caller.sent_as(), publisher.serves(source)), None, crate::ahead::only_held(store, job.caller.sent_as()), job.imports.as_deref(), job.ends(&publisher.machine), &|stage, moved, total| {
                import.moved(stage, moved, total);
                job.set(format!("{stage} for an adapter of {}", grant.slot), moved, total)
            })?;
            drop(import);
            job.stage(format!("{} for an adapter of {}", made.format, grant.slot));
            imported.insert(made.header.id(), adapter.source.clone());
            made.header.id()
        };
        // Given none (a call's `Lora(ref)`), its release's recommended strength, else 1 (cl-1281; Calcifer fills a request's).
        let strength = if adapter.strength.is_empty() {
            // Read with its download and kept with it: its card isn't asked for again beside a run of this computer's owner.
            let recommended = |(model, source): (String, &hub::Source)| match crate::held_models::strength(store, source.names(), &model) {
                Some(strength) if publisher.serves(Some(source)) => Ok(strength),
                None if publisher.serves(Some(source)) && !downloads => Err("it isn't kept with it; `cozy lora install` reads it".to_owned()),
                _ => publisher.recommended(source, &model, false),
            };
            match carded.zip(source).map(recommended) {
                Some(Ok(strength)) => strength,
                Some(Err(why)) => {
                    unread.push(format!("{name}: its recommended strength isn't known ({why}), so it ran at 1"));
                    1.0
                }
                None => 1.0,
            }
        } else {
            adapter.strength.parse::<f64>().map_err(|_| {
                (
                    "model_override_invalid",
                    format!("adapter strength {:?} is not a decimal", adapter.strength),
                )
            })?
        };
        names.push(name);
        selections.push(crate::adapter::Selection {
            checkpoint: object(&header)?,
            component: adapter.component.clone(),
            source_component: adapter.source_component.clone(),
            strength,
            runs: runs.to_vec(),
        });
    }
    // The view reads the base's own chunks, from this store. Those of the components its call reads come with the call's other
    // weights, in its one download line from the base's Hub (`access::hub_pull`), never pulled here first: H3's turbo LoRA
    // waited behind its LoRA'd base's pull (cl-1077). One the base lacks is `prepare_root`'s to refuse, by name.
    let base = object(&grant.manifest)?;
    // The view is composed by reference and kept in memory, never written; Load sends its bytes.
    let composed = crate::adapter::compose(store, &base, &selections).map_err(|e| ("model_adapter_refused", e.to_string()))?;
    // The run's record names the base model and what each LoRA adapts (`Plan::models`).
    let adapters = (names.iter().zip(&selections).zip(&composed.adapted).zip(&composed.layers))
        .map(|(((name, selection), components), layers)| crate::gpu_service::Applied {
            model: name.clone(),
            strength: selection.strength,
            components: components.clone(),
            layers: *layers,
        })
        .collect();
    let warnings = (names.iter().zip(&composed.warnings))
        .flat_map(|(named, said)| said.iter().map(move |w| format!("{named}: {w}")))
        .chain(unread)
        .collect();
    let base = std::mem::replace(&mut grant.model, composed.name);
    grant.adapted = Some(crate::gpu_service::Adapted { model: base, adapters });
    grant.manifest = composed.checkpoint.id().id();
    Ok((warnings, imported))
}

/// A LoRA's recommended strength, as its Hub card says (none: unread, or none set), kept 10 minutes: its owner can change it.
/// A pull records no card (`held_models::Pulled`: model, release, lane, tree), so this is the one read of it. Ok(None): the card names
/// none. A failed read is kept the same 10 minutes (Err: why), so a run in them asks the Hub once and its notes say why it ran at 1;
/// one `stop` ended isn't.
fn release_strength(source: &hub::Source, model: &str, anew: bool, stop: &Stop) -> Result<Option<f64>, String> {
    type Read = (Instant, Result<Option<f64>, String>);
    static READ: std::sync::LazyLock<Mutex<HashMap<String, Read>>> = std::sync::LazyLock::new(Default::default);
    let key = format!("{} {model}", source.names());
    if let Some((_, strength)) = READ.lock().unwrap().get(&key).filter(|(at, _)| !anew && at.elapsed() < Duration::from_secs(600)) {
        return strength.clone();
    }
    let read = (|| {
        let (org, name) = model.split_once('/').ok_or_else(|| format!("{model} names no org"))?;
        let card = hub::Catalog::new(source, stop).map_err(|e| e.0)?.model(org, name).map_err(|e| e.to_string())?;
        Ok(card.model.strength.filter(|strength| strength.is_finite()))
    })();
    if !stop.is_cancelled() {
        READ.lock().unwrap().insert(key, (Instant::now(), read.clone()));
    }
    read
}

/// A catalog read the Hub answered 404 to is the thing named absent there; any other failure
/// is the read's, naming what it read and the Hub's whole answer (run 14446 said only "internal:
/// unexpected internal failure").
/// The Hub's own 404 names an absence; one without its envelope (`http_404`: a tunnel or proxy
/// in front of it) names nothing (tfs-101). No answer, or the Hub's 5xx, is [`UNREACHABLE`].
fn absent(refusal: ::api::hub::Error, code: &'static str, read: &str, named: impl FnOnce() -> String) -> Failure {
    let failed = if refusal.retry() { UNREACHABLE } else { "catalog_read_failed" };
    let why = match refusal {
        ::api::hub::Error::Hub { status: 404, code: hub, .. } if !hub.starts_with("http_") => return (code, named()),
        ::api::hub::Error::Hub { status, code, message, remedy, .. } => match remedy.is_empty() {
            true => format!("the Hub answered {status} {code}: {message}"),
            false => format!("the Hub answered {status} {code}: {message} ({remedy})"),
        },
        other => other.to_string(),
    };
    (failed, format!("reading {read}: {why}"))
}

/// What installing a release reads of it, once it's checked (`::api::hub::release`).
struct Card {
    interface: Value,
    /// Empty: a built-in's.
    digest: String,
    module: Option<release::Module>,
    /// Where its Hub has the module.
    url: String,
    /// None: a built-in's, which is this Cozy's.
    release: Option<Release>,
}

impl Card {
    /// `release`, held to `pinned` (empty: to nothing). Every package that a machine takes, keeps or loads comes through here.
    fn of(release: Release, pinned: &str) -> Result<Self, String> {
        let Checked { digest, interface, module } = release.check(pinned)?;
        Ok(Self { interface, digest, module, url: String::new(), release: Some(release) })
    }

    fn sent(bytes: &[u8], pinned: &str) -> Result<Self, String> {
        Self::of(serde_json::from_slice(bytes).map_err(|e| e.to_string())?, pinned)
    }
}

/// The card of a built-in as this Cozy has it, its release left out: a newer one whose functions didn't change goes on with what was
/// prepared for it.
fn own_card(builtin: &api::builtins::BuiltinPackage) -> Card {
    let mut interface = builtin.interface_value();
    interface.as_object_mut().expect("a manifest is an object").remove("release");
    Card { interface, digest: String::new(), module: None, url: String::new(), release: None }
}

const CARD: &str = "release.json";
/// A package's interface, for its workers.
pub(crate) const INTERFACE: &str = "interface.json";
/// All that an installation is, the file that makes it one last.
pub(crate) const INSTALLED: [&str; 4] = ["module.wasm", CARD, INTERFACE, "generation.json"];

/// The module's SHA-256 (hex) that the install card `bytes` names, if it's of a `.wasm` package.
pub(crate) fn card_wasm_sha256(bytes: &[u8]) -> Option<String> {
    Some(Card::sent(bytes, "").ok()?.module?.sha256)
}

/// The interface that the install card `bytes` names.
pub(crate) fn card_interface(bytes: &[u8]) -> Option<Value> {
    Some(Card::sent(bytes, "").ok()?.interface)
}

/// The objects of the install card `digest` its controller wrote here (cl-1127), it and the module it names, which a run takes custody of: one not written is refused, as a
/// local source's is.
pub(crate) fn card_objects(objects: &crate::objects::Objects, actor: &str, digest: &str) -> Result<Vec<ObjectRef>, Refused> {
    let unwritten = |what: &str| Refused { code: "release_card_incomplete", message: format!("{what} of the release's install card was not written to this machine"), locked: None };
    let card_bytes = objects.read(actor, digest)?.ok_or_else(|| unwritten("the card"))?;
    let length = card_bytes.len() as u64;
    let card = Card::sent(&card_bytes, "")
        .map_err(|e| Refused { code: "release_card_invalid", message: format!("the release's install card: {e}"), locked: None })?;
    let mut held = vec![ObjectRef { sha256: digest.trim_start_matches("sha256:").to_owned(), length }];
    if let Some(module) = card.module {
        let stat = objects.stat(actor, &format!("sha256:{}", module.sha256))?.ok_or_else(|| unwritten("module.wasm"))?;
        held.push(ObjectRef { sha256: module.sha256, length: stat.length });
    }
    Ok(held)
}

/// The card kept beside the environment at `generation`, if it's still what its digest says.
fn kept_card(generation: &Path) -> Option<Card> {
    Card::sent(&fs::read(generation.join(CARD)).ok()?, "").ok()
}

/// Writes the installation `identity` as a project kept it (`Service::keep_installed`), unless it's there.
pub(crate) fn put_back(catalog: &crate::catalog::Catalog, identity: &str, files: &[(String, Vec<u8>)]) -> io::Result<()> {
    let locks = catalog.root().join(".locks");
    fs::create_dir_all(&locks)?;
    let lock = File::create(locks.join(format!("{identity}.lock")))?;
    lock.lock()?;
    if catalog.resolve(identity).is_ok() {
        return Ok(());
    }
    let at = catalog.root().join(identity);
    if at.exists() {
        fs::remove_dir_all(&at)?;
    }
    fs::create_dir_all(&at)?;
    hold_generation(&at).map_err(|(_, why)| io::Error::other(why))?;
    for name in INSTALLED {
        if let Some((_, bytes)) = files.iter().find(|(kept, _)| kept == name) {
            fs::write(at.join(name), bytes)?;
        }
    }
    Ok(())
}

/// The digest of the checked release in `generation`.
pub(crate) fn release_digest(generation: &Path) -> Option<String> {
    Some(kept_card(generation)?.digest)
}

/// Whether what `record` in `generation` runs is what the checked release beside it says: its module, and its interface, also as its workers
/// read it. Nothing else is loaded (`Catalog::resolve`), and an installation from before is written anew. A built-in's code is this Cozy's
/// own, so its interface isn't worked out again each time it's looked up.
pub(crate) fn as_released(generation: &Path, record: &crate::catalog::Generation) -> bool {
    let Some(card) = kept_card(generation) else { return false };
    let native = record.native_executor.as_ref();
    let module = native.and_then(|native| native.wasm_module()).map(|(_, sha256)| sha256.to_owned());
    let interface = record.builtin()
        || record.interface == card.interface
        || execution_interface(&record.package, &card.interface, native).is_ok_and(|interface| interface == record.interface);
    let for_workers = match fs::read(generation.join(INTERFACE)) {
        Ok(bytes) => serde_json::from_slice::<Value>(&bytes).is_ok_and(|written| written == record.interface),
        // `HeldGeneration::interface_file` writes it from the record.
        Err(error) => error.kind() == io::ErrorKind::NotFound,
    };
    module == card.module.map(|module| module.sha256) && interface && for_workers
}

/// The installation `identity` in `generation` is whole and as released, so it stays as it is.
fn installed_whole(generation: &Path, identity: &str) -> bool {
    crate::catalog::Generation::read(generation, identity).is_ok_and(|record| as_released(generation, &record))
}

/// `release`'s install plan, read at its Hub and held to `pinned`, a release digest (empty: none; `xs-196`, `xs-247`).
fn hub_card(catalog: &Catalog, package: &str, release: &str, pinned: &str) -> Result<Card, Failure> {
    let (org, name) = package.split_once('/').unwrap_or_default();
    let read = format!("the install plan of {package}@{release} at {}", catalog.origin());
    let plan = catalog.install_plan(org, name, release).map_err(|e| absent(e, "release_absent", &read, || {
        format!("{package} has no release {release} at {}: browse packages with `cozy package ls {package}`", catalog.origin())
    }))?;
    if plan.release != release {
        return Err(("catalog_read_failed", format!("The Hub returned metadata for a different release than requested ({package}@{release}).")));
    }
    let (taken, url) = plan.taken();
    let card = Card::of(taken, pinned).map_err(|why| {
        ("release_changed", format!("{package}@{release} at {} isn't the release this run was pinned to: {why}. A published release never changes, so nothing of it is used", catalog.origin()))
    })?;
    release::of(&card.interface, package, release)
        .map_err(|why| ("release_changed", format!("{package}@{release} at {} isn't what the Hub gave: {why}", catalog.origin())))?;
    Ok(Card { url, ..card })
}

/// `card` kept beside the environment at `generation` for the release's later environments.
/// A cache, written by rename and never synced: one lost is installed again.
fn keep_card(generation: &Path, card: &Card) {
    let staged = generation.join(format!(".{CARD}.{}", crate::uuid::simple()));
    let release = card.release.clone().unwrap_or_else(|| Release::own(&card.interface, None));
    let kept = serde_json::to_vec(&release).map_err(io::Error::other)
        .and_then(|bytes| fs::write(&staged, bytes))
        .and_then(|()| fs::rename(&staged, generation.join(CARD)));
    if let Err(error) = kept {
        tracing::warn!("a package's release card isn't kept: {}", crate::private_io::kind(&error));
    }
}

/// The newest release of `org/name` at the Hub (a run naming none), by the one version ordering
/// (`newest_by`): the newest final release, else the newest pre-release; yanked ones never.
fn newest_release(catalog: &Catalog, org: &str, name: &str) -> Result<String, Failure> {
    let card = catalog
        .package(org, name)
        .map_err(|e| absent(e, "package_absent", &format!("the releases of {org}/{name} at {}", catalog.origin()),
            || format!("{org}/{name} is not published at {}: `cozy package ls {name}` lists what you can see", catalog.origin())))?;
    let open = card.releases.iter().filter(|row| row.yanked != Some(true) && row.yanked_at.as_deref().is_none_or(str::is_empty));
    tensorfs::format::newest_by(open, |row| row.release.as_str())
        .map(|row| row.release.clone())
        .ok_or(("release_absent", format!("{org}/{name} has no release that is not yanked: browse packages with `cozy package ls {org}/{name}`")))
}

/// One file named by its digest, into this machine's store: a download that stops moving
/// fails on its measured stillness, `ledger`'s stop ends it, and what landed stays for the
/// next ask. Answers the blob's path.
pub(crate) fn io_failure(error: io::Error) -> Failure {
    match error.kind() {
        io::ErrorKind::StorageFull | io::ErrorKind::QuotaExceeded => ("machine_disk_full", format!("This machine's disk is full ({error}).")),
        _ => ("release_root_preparation_failed", error.to_string()),
    }
}

/// A slot's declared default as a choice (its `default`: `[org/]model@release`, a local
/// model `local/<name>`, its newest, or a source such as `hf://…`, made here as if a run named it): what a run that names no model for the slot gets, in its
/// declared `lane`, else the Hub's pick. A model with no org is first-party, the root's (xs-071).
pub(crate) fn default_choice(slot: &Value, path: &str) -> Option<stored::ModelChoice> {
    let default = slot.get("default")?.as_str()?;
    let lane = slot.get("lane").and_then(Value::as_str).unwrap_or_default().into();
    if default.contains("://") {
        return Some(stored::ModelChoice { parameter: path.into(), source: default.into(), lane, ..Default::default() });
    }
    let (model, release) = match default.split_once('@') {
        Some(named) => named,
        None => (default.starts_with("local/").then_some(default)?, ""),
    };
    let model = match model.contains('/') {
        true => model.into(),
        false => format!("{}/{model}", api::names::ROOT),
    };
    Some(stored::ModelChoice { parameter: path.into(), model, release: release.into(), lane, ..Default::default() })
}

/// Whether `source` names one commit of a repository at Hugging Face.
fn one_commit(source: &str) -> bool {
    let revision = source.strip_prefix("hf://").and_then(|rest| rest.split_once('@')).and_then(|(_, rest)| rest.split('/').next());
    revision.is_some_and(|revision| revision.len() == 40 && revision.bytes().all(|b| b.is_ascii_hexdigit()))
}

fn find_slot_choice_for<'a>(
    slot: &Value,
    source_path: Option<&str>,
    choices: &'a [stored::ModelChoice],
    mut predicate: impl FnMut(&stored::ModelChoice) -> bool,
) -> Option<&'a stored::ModelChoice> {
    let path = slot["path"].as_str().unwrap_or_default();
    let parameter = path.rsplit('.').next().unwrap_or_default();
    if let Some(specific) = choices.iter().find(|c| {
        (c.parameter == path
            || c.parameter == parameter
            || source_path.is_some_and(|sp| c.parameter == sp))
            && predicate(c)
    }) {
        return Some(specific);
    }
    let canonical_path = slot.get("canonical_path").and_then(Value::as_str);
    let canonical_param = slot.get("canonical_param").and_then(Value::as_str);
    if canonical_path.is_some() || canonical_param.is_some() {
        return choices.iter().find(|c| {
            (canonical_path.is_some_and(|cp| c.parameter == cp)
                || canonical_param.is_some_and(|cp| c.parameter == cp))
                && predicate(c)
        });
    }
    None
}

/// Match a run's `ModelChoice` for `slot`, preferring exact `path` / `parameter` / `source_path`
/// matches and falling back to `canonical_path` / `canonical_param` only on disambiguated promoted
/// sibling slots sharing the same `(raw_param, default)` checkpoint.
fn find_slot_choice<'a>(
    slot: &Value,
    choices: &'a [stored::ModelChoice],
    predicate: impl FnMut(&stored::ModelChoice) -> bool,
) -> Option<&'a stored::ModelChoice> {
    find_slot_choice_for(slot, slot.get("source_path").and_then(Value::as_str), choices, predicate)
}

pub(crate) fn model_override(choice: &stored::ModelChoice) -> bool {
    !choice.model.is_empty() || choice.manifest.is_some() || !choice.source.is_empty()
}

/// Explicit overrides for a native parent slot projected back onto `target_source_path`.
/// As in `grants`, model and adapter overrides resolve separately, including canonical aliases.
/// An unselected slot keeps its child default.
pub(crate) fn promoted_choice(
    slot: &Value,
    target_source_path: &str,
    choices: &[stored::ModelChoice],
) -> Option<stored::ModelChoice> {
    let model = find_slot_choice_for(slot, Some(target_source_path), choices, model_override);
    let adapters = find_slot_choice_for(slot, Some(target_source_path), choices, |c| !c.adapters.is_empty());
    let mut choice = model.or(adapters)?.clone();
    if let Some(with) = adapters {
        choice.adapters.clone_from(&with.adapters);
    }
    Some(choice)
}

/// The model a run's `slot` takes: the run's choice for it, else its declared default.
fn slot_choice(slot: &Value, choices: &[stored::ModelChoice]) -> Option<stored::ModelChoice> {
    let path = slot["path"].as_str().unwrap_or_default();
    let asked = find_slot_choice(slot, choices, model_override);
    asked.cloned().or_else(|| default_choice(slot, path))
}

/// An on-demand slot that did not bind, by its parameter, and what a call reading it fails with
/// (xs-186): `failure`'s code, and one line naming the slot, the model it takes and why.
fn unbound_slot(slot: &Value, choices: &[stored::ModelChoice], (code, why): Failure) -> (String, (String, String)) {
    let parameter = slot["path"].as_str().unwrap_or_default().rsplit('.').next().unwrap_or_default().to_owned();
    let model = slot_choice(slot, choices).map(|choice| {
        if !choice.source.is_empty() {
            choice.source
        } else if choice.model.is_empty() {
            choice.manifest.map(|by| format!("sha256:{}", sha256::hex(&by.digest))).unwrap_or_default()
        } else if choice.release.is_empty() {
            choice.model
        } else {
            format!("{}@{}", choice.model, choice.release)
        }
    });
    let said = match model.filter(|model| !model.is_empty()) {
        Some(model) => format!("{parameter}: {model}: {why}"),
        None => format!("{parameter}: {why}"),
    };
    (parameter, (code.to_owned(), said))
}

fn local_aliases(installation: &Installation, request: &Request) -> io::Result<bool> {
    let interface: Value = serde_json::from_slice(&installation.interface).map_err(io::Error::other)?;
    let slots = model_slots(&interface, &request.entrypoint).map_err(|(_, reason)| io::Error::other(reason))?.unwrap_or_default();
    let local = |choice: &stored::ModelChoice| {
        (choice.source.is_empty() && choice.manifest.is_none() && choice.model.starts_with("local/"))
            || choice.adapters.iter().any(|adapter| adapter.source.is_empty() && adapter.model.starts_with("local/"))
    };
    Ok(request.choices.iter().any(local) || slots.iter().filter_map(|slot| default_choice(slot, "")).any(|choice| local(&choice)))
}

/// A slot with neither a choice nor a declared default.
pub(crate) fn choice_absent(path: &str, package: &str) -> Failure {
    let parameter = path.rsplit('.').next().unwrap_or(path);
    ("model_choice_absent", format!("the run names no model for {path}, and {package} declares no default for it: add `model.{parameter}=<org/model>` to `cozy run`"))
}

fn execution_interface(package: &str, raw: &Value, native: Option<&crate::native_executor::NativeExecutor>) -> Result<Value, Failure> {
    use crate::native_executor::NativeExecutor;
    let mut interface = raw.clone();
    api::interface::normalize_functions(&mut interface).map_err(|why| ("package_prepare_interface_invalid", why))?;
    if matches!(native, Some(NativeExecutor::Strassen(_) | NativeExecutor::StrassenMultiCall(_))) {
        interface = promote_native_parent_entrypoint_models(package, &interface);
        api::builtins::stamp_interface_schema_hashes(&mut interface);
    }
    Ok(interface)
}

fn model_slots(interface: &Value, entrypoint: &str) -> Result<Option<Vec<Value>>, Failure> {
    let Some(entry) = api::interface::entrypoint(interface, entrypoint) else { return Ok(None); };
    let entry = api::interface::normalized_function(entry).map_err(|why| ("package_prepare_interface_invalid", why))?;
    Ok(entry["models"].is_array().then(|| api::interface::models(&entry).to_vec()))
}

pub(crate) fn declares_models(installation: &Installation, entrypoint: &str) -> bool {
    serde_json::from_slice(&installation.interface)
        .ok()
        .and_then(|i: Value| model_slots(&i, entrypoint).ok().flatten())
        .is_some_and(|m| !m.is_empty())
}

/// Whether `installation`'s executor supports multi-GPU distributed follower groups (`degree > 1`).
fn installation_native_executor(
    service: &Service,
    installation: &Installation,
) -> Option<crate::native_executor::NativeExecutor> {
    if !installation.generation.is_empty() {
        if let Ok(record) = service.catalog.record(&installation.generation) {
            return record.native_executor;
        }
    }
    let iface = serde_json::from_slice::<Value>(&installation.interface).unwrap_or(Value::Null);
    crate::native_executor::NativeDiscovery::from_env()
        .select_for_manifest(&installation.package, &iface)
        .ok()
}

fn plan_supports_multi_gpu_group(
    service: &Service,
    gpu: &Pool,
    installation: &Installation,
    entrypoint: &str,
    gpus: u32,
    native_executor: Option<&crate::native_executor::NativeExecutor>,
) -> bool {
    if gpu.width() <= 1 {
        return false;
    }
    let could_use_multi_gpu = serde_json::from_slice::<Value>(&installation.interface)
        .ok()
        .and_then(|iface| api::interface::entrypoint(&iface, entrypoint).cloned())
        .is_some_and(|entry| gpu.degree_capped_quiet(&entry, gpus, true) > 1);
    if !could_use_multi_gpu {
        return false;
    }
    native_executor.map_or_else(
        || installation_supports_multi_gpu_group(service, gpu, installation),
        |native| gpu.supports_multi_gpu_for_native(Some(native)),
    )
}

fn installation_supports_multi_gpu_group(
    service: &Service,
    gpu: &Pool,
    installation: &Installation,
) -> bool {
    if !installation.generation.is_empty() {
        if let Ok(record) = service.catalog.record(&installation.generation) {
            return gpu.supports_multi_gpu_for(&record);
        }
    }
    let iface = serde_json::from_slice::<Value>(&installation.interface).unwrap_or(Value::Null);
    match crate::native_executor::NativeDiscovery::from_env()
        .select_for_manifest(&installation.package, &iface)
    {
        Ok(native) => gpu.supports_multi_gpu_for_native(Some(&native)),
        Err(_) => true,
    }
}

/// Whether this machine's cozy is one that `package`'s `release` says it needs: asked as it's installed here from the Hub, never of what's here
/// already or what its controller sends, which installed it.
fn fits_this_cozy(package: &str, release: &str, interface: &Value) -> Result<(), Failure> {
    match api::interface::lacked_cozy(interface) {
        None => Ok(()),
        Some(cozy) => Err(("cozy_version_incompatible", format!("{}. Update Cozy, then install it again.", api::interface::uninstallable(package, release, &cozy)))),
    }
}

/// Installation alias for a native Rust executor (`gpu-worker`) at `(origin, package, release)`.
/// Versioned as `native-v1:` so stale cached native installations are invalidated for both pinned
/// and unpinned requests.
fn is_weightless_wasm_interface(interface: &Value) -> bool {
    api::interface::entrypoints(interface).all(|ep| {
        let explicit_accel = ep
            .get("accelerator")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let has_constructed_models = api::interface::models(ep)
            .iter()
            .any(crate::gpu_service::constructed);
        !explicit_accel && !has_constructed_models
    })
}

fn native_release_alias_for(
    origin: &str,
    package: &str,
    release: &str,
    native: &crate::native_executor::NativeExecutor,
) -> String {
    let mode_suffix = if native.is_multi_call() {
        ":multi_call"
    } else {
        ""
    };
    let key = match native.wasm_module() {
        Some((_, sha)) => format!(
            "{origin}\0{package}\0{release}\0native-v1:{}:{}{mode_suffix}:wasm:{sha}",
            native.kind_str(),
            native.binary().display()
        ),
        None => format!(
            "{origin}\0{package}\0{release}\0native-v1:{}:{}{mode_suffix}",
            native.kind_str(),
            native.binary().display()
        ),
    };
    format!("hub-{}", &sha256::hex_digest(key.as_bytes())[..32])
}

/// Pick the newest cached installation for an unpinned request (`request.release.is_empty()`),
/// filtering out installations whose executor differs OR whose native alias does not match the
/// current `native-v1:` schema.
fn select_unpinned_installation<'a>(
    held: &'a [Installation],
    package: &str,
    origin: &str,
    expected_native: Option<&crate::native_executor::NativeExecutor>,
    catalog: &crate::catalog::Catalog,
) -> Option<&'a Installation> {
    let ours = held.iter().filter(|i| {
        i.package == package
            && (i.hub.is_empty() || i.hub == origin)
            && expected_native.is_none_or(|native| {
                i.alias == native_release_alias_for(origin, package, &i.release, native)
            })
            && catalog
                .record(&i.generation)
                .ok()
                .is_some_and(|rec| rec.native_executor.as_ref() == expected_native)
    });
    tensorfs::format::newest_by(ours, |i| i.release.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_executor::NativeExecutor;

    #[test]
    fn a_default_from_outside_the_hub_is_made_like_one_that_a_run_names() {
        let of = |default: &str| default_choice(&json!({"default": default}), "segment.models.model").unwrap();
        let open = of("hf://Someone/model@0123abc/weights.safetensors");
        assert_eq!((open.source.as_str(), open.model.as_str(), open.release.as_str()), ("hf://Someone/model@0123abc/weights.safetensors", "", ""));
        let commit = "0123456789".repeat(4);
        assert!(one_commit(&format!("hf://Someone/model@{commit}/weights.safetensors")) && one_commit(&format!("hf://Someone/model@{commit}")));
        assert!(!["hf://Someone/model@main/weights.safetensors", "hf://Someone/model/weights.safetensors", "https://a.example/@0123"].into_iter().any(one_commit));
        let hub = of("someone/model@1.0.0");
        assert_eq!((hub.source.as_str(), hub.model.as_str(), hub.release.as_str()), ("", "someone/model", "1.0.0"));
    }

    /// Models fill their budget, as they do after a while. For a LoRA, or a model from elsewhere, the one unused longest goes too (cl-1762).
    #[cfg(target_os = "linux")]
    #[test]
    fn a_new_lora_makes_room_like_any_other_model() {
        const SIZE: u64 = 3 << 30;
        let dir = tempfile::tempdir().unwrap();
        if crate::reclaim::measure(dir.path()).unwrap().available < 12 << 30 {
            return; // Too small a disk for it.
        }
        let store = crate::storage::open(&dir.path().join("store")).unwrap();
        // As large as it says, though nothing is written.
        let weights = ObjectRef { length: SIZE, ..ObjectRef::of(b"weights") };
        let path = store.path(&weights).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        rustix::fs::fallocate(std::fs::File::create(&path).unwrap(), rustix::fs::FallocateFlags::empty(), 0, SIZE).unwrap();
        let header = tensorfs::format::Header::new(vec![weights.clone()], None, vec![], Default::default()).unwrap();
        let header = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let tree = store.put_tree(&tensorfs::format::Tree::of("bf16", header.clone(), &Default::default()).unwrap()).unwrap();
        store.update_ref("org/old", |_| {
            let mut model = tensorfs::format::Model::new("org/old");
            model.set_lane("1.0.0", "bf16", tree.clone());
            Some(model)
        }).unwrap();
        store.used(&header.sha256, [&header, &weights, &tree]).unwrap();
        let hour_ago = std::fs::FileTimes::new().set_modified(std::time::SystemTime::now() - std::time::Duration::from_secs(3600));
        [&header, &tree].iter().map(|object| store.root().join("uses").join(&object.sha256)).filter(|record| record.exists())
            .for_each(|record| platform::durable::set_times(&record, hour_ago).unwrap());
        store.share_disk(1, std::time::Duration::MAX, |_| false);
        store.set_budget(Some(SIZE + SIZE / 2));
        let service = Service::open(&dir.path().join("engine"), &dir.path().join("generations"), 1, store.clone()).unwrap();
        let publisher = Publisher::new(crate::origin::Machine::new(store.clone(), None).unwrap());
        service.configure_publisher(publisher.clone());
        let invocation = crate::journal::Invocation { package: "_/demo".into(), entrypoint: "generate".into(), downloads: api::machine::Allowed::any(), ..Default::default() };
        let run = crate::journal::Accepting { id: "run", digest: "run", invocation, objects: &[], spec: b"{}" };
        let run = service.engine.accept_runs("u", vec![run], false).unwrap().remove(0).unwrap().0.id;
        let lora = |bytes: u64| publisher.imports(&service, &run)(crate::reclaim::Coming { objects: [("a look".to_owned(), bytes)].into(), cut: 0 });
        let refused = lora(2 * SIZE).unwrap_err();
        assert!(refused.starts_with("machine_disk_full: ") && store.holds(&weights), "{refused}");
        assert_eq!(service.engine.get(&run).unwrap().needs.map(|account| (account.needs, account.refused)), Some((2 * SIZE, true)));
        // Not what the same run reads.
        let job = Job::default();
        publisher.hold_all(["org/old".to_owned()].into_iter(), &job);
        assert!(lora(SIZE).is_err() && store.holds(&weights));
        drop(job);
        assert_eq!((lora(SIZE), store.holds(&weights)), (Ok(()), false));
    }

    #[test]
    fn a_model_the_hub_doesnt_have_is_said_by_its_name() {
        let source = hub::Source { origin: "https://hub.example".into(), ca_der: None, capability: None, local: Default::default(), known_as: String::new() };
        let absent = Refusal { code: tensorfs::err::Code::REF_NOT_FOUND, detail: "POST https://hub.example/v1/models/grants: not_found: no release".into() };
        let said = |release: &str, lane: &str| {
            let named = Named { model: "acme/big".into(), release: release.into(), lane: lane.into(), tree: None, header: None, reasons: vec![] };
            not_there(&source, &named, absent.clone()).1
        };
        let private = " If it's private, sign in first on the computer that sent this run: `cozy login <email>`.";
        assert_eq!(said("", ""), format!("There's no model acme/big on the Hub.{private}"));
        assert_eq!(said("0.1.2", ""), format!("There's no release 0.1.2 of acme/big on the Hub.{private}"));
        assert!(said("0.1.2", "fp8").contains("not_found"));
    }

    #[test]
    fn a_part_the_person_names_goes_by_its_own_list() {
        let slot = json!({"archs": {"*": ["acme.a/1"], "vae": ["acme.b/1"]}});
        let loads = |part: &str| Loads::of(&slot, &[part.to_owned()]).archs;
        assert_eq!(loads("vae"), BTreeMap::from([("vae".to_owned(), vec!["acme.b/1".to_owned()])]));
        assert_eq!(loads("model"), BTreeMap::from([("model".to_owned(), vec!["acme.a/1".to_owned()])]));
    }

    #[test]
    fn cr445_review_failed_requests_leave_no_empty_slots() {
        let slot = AnswerSlot::default();
        let asking = Arc::clone(&slot);
        assert!(keep_answer(&slot));
        drop(asking);
        assert!(!keep_answer(&slot));
    }

    #[test]
    fn unpinned_native_lookup_ignores_stale_aliases_and_matches_native_v1() {
        let dir = tempfile::tempdir().unwrap();
        let fake_bin = dir.path().join("gpu-worker");
        fs::write(&fake_bin, b"#!/bin/sh\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&fake_bin, fs::Permissions::from_mode(0o755)).unwrap();
        }
        let native = NativeExecutor::Strassen(fake_bin);
        let origin = "https://tensorhub.com";
        let package = "_/moss-image";
        let interface = json!({
            "format": "cozy.package.interface/1",
            "application": "moss_image:app",
            "entrypoints": [{ "name": "generate", "models": [] }]
        });

        let gen_v1 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let gen_v2 = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        let gen_v3 = "cccccccccccccccccccccccccccccccc";
        let gen_v4 = "dddddddddddddddddddddddddddddddd";
        publish_native_generation(dir.path(), gen_v1, package, "0.14.0", &interface, "sha256:v1", &native).unwrap();
        publish_native_generation(dir.path(), gen_v2, package, "0.14.0", &interface, "sha256:v2", &native).unwrap();
        publish_native_generation(dir.path(), gen_v3, package, "0.14.0", &interface, "sha256:v3", &native).unwrap();
        publish_native_generation(dir.path(), gen_v4, package, "0.14.0", &interface, "sha256:v4", &native).unwrap();
        let catalog = crate::catalog::Catalog::new(dir.path()).unwrap();

        // Pre-fix `native:`, `native-v2:`, and `native-v3:` aliases MUST all be ignored.
        let stale_v1_key = format!(
            "{origin}\0{package}\00.14.0\0native:{}:{}",
            native.kind_str(),
            native.binary().display()
        );
        let stale_v2_key = format!(
            "{origin}\0{package}\00.14.0\0native-v2:{}:{}",
            native.kind_str(),
            native.binary().display()
        );
        let stale_v3_key = format!(
            "{origin}\0{package}\00.14.0\0native-v3:{}:{}",
            native.kind_str(),
            native.binary().display()
        );
        let stale_v1_alias = format!("hub-{}", &sha256::hex_digest(stale_v1_key.as_bytes())[..32]);
        let stale_v2_alias = format!("hub-{}", &sha256::hex_digest(stale_v2_key.as_bytes())[..32]);
        let stale_v3_alias = format!("hub-{}", &sha256::hex_digest(stale_v3_key.as_bytes())[..32]);
        let current_alias = native_release_alias_for(origin, package, "0.14.0", &native);
        assert_ne!(stale_v1_alias, current_alias);
        assert_ne!(stale_v2_alias, current_alias);
        assert_ne!(stale_v3_alias, current_alias);

        let stale_v1_install = Installation {
            actor: "a".into(),
            alias: stale_v1_alias,
            generation: gen_v1.into(),
            package: package.into(),
            release: "0.14.0".into(),
            interface: vec![],
            hub: origin.into(),
            manifest: String::new(),
        };
        let stale_v2_install = Installation {
            alias: stale_v2_alias,
            generation: gen_v2.into(),
            ..stale_v1_install.clone()
        };
        let stale_v3_install = Installation {
            alias: stale_v3_alias,
            generation: gen_v3.into(),
            ..stale_v1_install.clone()
        };
        assert!(
            select_unpinned_installation(
                &[stale_v1_install.clone(), stale_v2_install.clone(), stale_v3_install.clone()],
                package,
                origin,
                Some(&native),
                &catalog
            )
            .is_none(),
            "stale pre-fix native:, native-v2:, and native-v3: installations must be ignored on unpinned lookup"
        );

        let current_install = Installation {
            alias: current_alias.clone(),
            generation: gen_v4.into(),
            ..stale_v1_install.clone()
        };
        let held = [stale_v1_install, stale_v2_install, stale_v3_install, current_install];
        let picked = select_unpinned_installation(
            &held,
            package,
            origin,
            Some(&native),
            &catalog,
        )
        .expect("current native-v1: installation must match unpinned lookup");
        assert_eq!(picked.alias, current_alias);
        assert_eq!(picked.generation, gen_v4);
    }

    #[test]
    fn wasm_card_objects_and_strassen_wasm_generation_roundtrip() {
        use crate::native_executor::NativeExecutor;

        let dir = tempfile::tempdir().unwrap();
        let store = Arc::new(crate::storage::Store::shared(&dir.path().join("store")).unwrap());
        let engine = crate::execution::Engine::open(&dir.path().join("engine"), store).unwrap();
        let objects = crate::objects::Objects::new(engine);

        let wasm_bytes = b"\0asm\x01\x00\x00\x00\x01\x04\x01\x60\x00\x00".to_vec();
        let wasm_sha = sha256::hex_digest(&wasm_bytes);
        let iface = json!({
            "format": "cozy.package.interface/1",
            "application": "acme_filter:app",
            "entrypoints": [{
                "name": "invert",
                "tool": true,
                "accelerator": false,
                "callable": { "module": "acme_filter", "export": "invert" },
                "request": { "type": "object", "properties": {} },
                "result": { "type": "object", "properties": { "text": { "type": "string" } } },
                "models": []
            }]
        });
        let module = release::Module { sha256: wasm_sha.clone(), length: wasm_bytes.len() as u64 };
        let card_bytes = serde_json::to_vec(&Release::own(&iface, Some(&module))).unwrap();
        let card_sha = sha256::hex_digest(&card_bytes);
        let card_digest = format!("sha256:{card_sha}");

        // Without module.wasm pushed, card_objects refuses with release_card_incomplete.
        objects.carried("actor", &card_digest, &card_bytes).unwrap();
        let err = card_objects(&objects, "actor", &card_digest).unwrap_err();
        assert_eq!(err.code, "release_card_incomplete");

        // Once module.wasm is pushed, card_objects retains both card and module.wasm.
        objects
            .carried("actor", &format!("sha256:{wasm_sha}"), &wasm_bytes)
            .unwrap();
        let retained = card_objects(&objects, "actor", &card_digest).unwrap();
        assert_eq!(retained.len(), 2);
        assert_eq!(card_wasm_sha256(&card_bytes).as_deref(), Some(wasm_sha.as_str()));

        // StrassenWasm alias changes when wasm_sha256 changes, and Catalog::resolve verifies module.wasm.
        let bin = dir.path().join("gpu-worker");
        fs::write(&bin, b"#!/bin/sh\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).unwrap();
        }
        let gen_root = dir.path().join("generations");
        let id = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let gen_dir = gen_root.join(id);
        let wasm_file = gen_dir.join("module.wasm");
        let native_a = NativeExecutor::StrassenWasm {
            binary: bin.clone(),
            multi_call: false,
            wasm_module: wasm_file.clone(),
            wasm_sha256: wasm_sha.clone(),
            uses_custom_gpu_kernels: false,
        };
        let native_b = NativeExecutor::StrassenWasm {
            binary: bin,
            multi_call: false,
            wasm_module: wasm_file.clone(),
            wasm_sha256: "b".repeat(64),
            uses_custom_gpu_kernels: false,
        };
        assert_ne!(
            native_release_alias_for("", "acme/filter", "0.1.0", &native_a),
            native_release_alias_for("", "acme/filter", "0.1.0", &native_b)
        );
        publish_native_generation(&gen_root, id, "acme/filter", "0.1.0", &iface, &format!("sha256:{wasm_sha}"), &native_a)
            .unwrap();
        let catalog = crate::catalog::Catalog::new(&gen_root).unwrap();
        // Missing module.wasm must be rejected by Catalog::resolve.
        assert!(catalog.resolve(id).is_err());
        // Once module.wasm is written into the generation directory, Catalog::resolve succeeds.
        fs::write(&wasm_file, &wasm_bytes).unwrap();
        let held = catalog.resolve(id).expect("StrassenWasm generation must resolve");
        assert!(held.record.native_executor.as_ref().unwrap().is_wasm());
        assert_eq!(
            held.record.native_executor.as_ref().unwrap().wasm_module().unwrap().1,
            wasm_sha
        );
    }

    #[test]
    fn native_release_alias_distinguishes_standalone_and_multi_call_executors() {
        use crate::native_executor::NativeExecutor;

        let dir = tempfile::tempdir().unwrap();
        let bin = dir.path().join("cozy");
        fs::write(&bin, b"#!/bin/sh\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).unwrap();
        }
        let origin = "https://tensorhub.com";
        let pkg = "_/minimax-h3";
        let rel = "0.17.0";

        let standalone = NativeExecutor::Strassen(bin.clone());
        let multi_call = NativeExecutor::StrassenMultiCall(bin.clone());
        assert_ne!(
            native_release_alias_for(origin, pkg, rel, &standalone),
            native_release_alias_for(origin, pkg, rel, &multi_call),
            "Strassen and StrassenMultiCall must produce distinct release aliases"
        );

        let wasm_standalone = NativeExecutor::StrassenWasm {
            binary: bin.clone(),
            multi_call: false,
            wasm_module: dir.path().join("module.wasm"),
            wasm_sha256: "a".repeat(64),
            uses_custom_gpu_kernels: false,
        };
        let wasm_multi_call = NativeExecutor::StrassenWasm {
            binary: bin.clone(),
            multi_call: true,
            wasm_module: dir.path().join("module.wasm"),
            wasm_sha256: "a".repeat(64),
            uses_custom_gpu_kernels: false,
        };
        let wasm_custom_gpu = NativeExecutor::StrassenWasm {
            binary: bin.clone(),
            multi_call: true,
            wasm_module: dir.path().join("module.wasm"),
            wasm_sha256: "a".repeat(64),
            uses_custom_gpu_kernels: true,
        };
        assert_ne!(
            native_release_alias_for(origin, "acme/filter", "0.1.0", &wasm_standalone),
            native_release_alias_for(origin, "acme/filter", "0.1.0", &wasm_multi_call),
            "StrassenWasm multi_call=false and multi_call=true must produce distinct release aliases"
        );
        assert_ne!(
            native_release_alias_for(origin, "acme/filter", "0.1.0", &wasm_multi_call),
            native_release_alias_for(origin, "acme/filter", "0.1.0", &wasm_custom_gpu),
            "pure-Strassen and custom-GPU-kernel .wasm packages must produce distinct release aliases"
        );

        // `publish_native_generation` must promote parent GPU entrypoints for `StrassenMultiCall`
        // identically to standalone `Strassen` and round-trip cleanly through `Catalog::resolve`.
        let h3_builtin =
            api::builtins::find_by_application("h3:app").expect("minimax-h3 builtin present");
        let gens_dir = dir.path().join("gens");
        let gen_id = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        publish_native_generation(
            &gens_dir,
            gen_id,
            pkg,
            rel,
            &h3_builtin.interface_value(),
            "sha256:h3-multicall",
            &multi_call,
        )
        .unwrap();
        let catalog = crate::catalog::Catalog::new(&gens_dir).unwrap();
        let held = catalog.resolve(gen_id).expect("StrassenMultiCall generation must resolve");
        assert_eq!(held.record.native_executor.as_ref(), Some(&multi_call));
        let upscale = api::interface::entrypoint(&held.record.interface, "upscale").unwrap();
        assert!(
            !api::interface::cpu(upscale),
            "StrassenMultiCall must promote parent entrypoint models to GPU"
        );
    }

    #[test]
    fn minimax_h3_keeps_its_application_after_engine_promotes_real_child_models() {
        let package = "_/minimax-h3";
        let doc = api::builtins::find(package).unwrap().interface_value();
        let native = NativeExecutor::Strassen("gpu-worker".into());
        assert_eq!(api::interface::application(&doc), Some("h3:app"));
        let promoted = execution_interface(package, &doc, Some(&native)).unwrap();
        for function in ["generate", "edit"] {
            let entry = api::interface::entrypoint(&promoted, function).unwrap();
            let slots = api::interface::models(entry);
            assert!(slots.iter().any(|s| s["slot"] == "base_model" && s["source_path"].is_string()));
        }
        assert_eq!(api::interface::application(&promoted), Some("h3:app"));
    }

    #[test]
    fn promoted_minimax_h3_generate_preserves_ref2va_components_and_needs_selectivity() {
        use crate::gpu_service::{Plan, PlanSlot};

        let h3_builtin =
            api::builtins::find_by_application("h3:app").expect("minimax-h3 builtin present");
        let promoted =
            promote_native_parent_entrypoint_models("_/minimax-h3", &h3_builtin.interface_value());

        // Every promoted CEL `needs` rule must validate cleanly against the parent's request schema.
        let faults = needs::faults(&promoted);
        assert!(faults.is_empty(), "promoted minimax-h3 interface has invalid needs rules: {faults:?}");

        let generate = api::interface::entrypoint(&promoted, "generate").unwrap();
        assert!(!api::interface::cpu(generate));
        let slots = api::interface::models(generate);

        // Build a real `Plan` matching `generate`'s promoted slots (same checkpoint shas as real H3).
        let h3_sha = "11".repeat(32);
        let te_sha = "22".repeat(32);
        let turbo_sha = "33".repeat(32);
        let plan_slots: Vec<PlanSlot> = slots
            .iter()
            .map(|slot| {
                let path = slot["path"].as_str().unwrap().to_owned();
                let param = path.rsplit('.').next().unwrap().to_owned();
                let default = slot["default"].as_str().unwrap_or_default();
                let snapshot = if default.contains("qwen3-vl") {
                    te_sha.clone()
                } else if default.contains("turbo-lora") {
                    turbo_sha.clone()
                } else {
                    h3_sha.clone()
                };
                let components: Vec<String> = slot["components"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect();
                let on_demand = slot["on_demand"].as_bool() == Some(true);
                PlanSlot {
                    binding: executor_api::Binding {
                        application: "h3:app".into(),
                        model_binding_path: path,
                        model_parameter_name: param,
                        components,
                        snapshot,
                        ..Default::default()
                    },
                    lane: "bf16".into(),
                    precision: "bf16".into(),
                    selected_encoded_bytes: 1024,
                    on_demand,
                    adapted: None,
                    view: None,
                }
            })
            .collect();
        let plan = Plan {
            id: "plan-h3-test".into(),
            construction: "gpu-h3-test".into(),
            executor: "env-h3-test".into(),
            executor_binary: None,
            installation: "inst-h3".into(),
            generation: "gen-h3".into(),
            entrypoint: "generate".into(),
            slots: plan_slots,
            sources: vec![],
            unbound: BTreeMap::new(),
            degree: 1,
        };

        let comps_for = |selected: &crate::access::Selected, sha: &str| -> Vec<String> {
            selected
                .iter()
                .find(|(s, _)| s == sha)
                .map(|(_, c)| c.clone())
                .unwrap_or_default()
        };

        // 1. Ref2VA request (`prompt.references` non-empty, no pickup) -> `ref2va_segment` active,
        //    `fl2va_segment` inactive. `plan.needs(&wants)` (fed into `Fetch::ahead` before GPU
        //    dispatch!) MUST include `transformer_ref` and `ref2va_turbo`, and MUST NOT force
        //    downloading the 21 GB FL2VA `transformer` or `fl2va_turbo`.
        let ref2va_req = json!({
            "prompt": {
                "text": "hero walks into frame",
                "references": [{ "id": "ref_1", "type": "image" }]
            },
            "duration_s": 5.0
        });
        let ref2va_answers = needs::answers(generate, &ref2va_req);
        assert!(ref2va_answers.unanswered.is_empty(), "unanswered: {:?}", ref2va_answers.unanswered);
        let ref2va_wants = needs::wants(&promoted, &[], "generate", &ref2va_answers);
        let ref2va_needs = plan.needs(&ref2va_wants);
        let h3_ref_comps = comps_for(&ref2va_needs.needed, &h3_sha);
        let te_ref_comps = comps_for(&ref2va_needs.needed, &te_sha);
        let turbo_ref_comps = comps_for(&ref2va_needs.needed, &turbo_sha);
        assert!(h3_ref_comps.contains(&"transformer_ref".to_string()), "got {h3_ref_comps:?}");
        assert!(h3_ref_comps.contains(&"vae".to_string()), "got {h3_ref_comps:?}");
        assert!(h3_ref_comps.contains(&"audio_vae".to_string()), "got {h3_ref_comps:?}");
        assert!(!h3_ref_comps.contains(&"transformer".to_string()), "ref2va-only must not pull fl2va transformer: {h3_ref_comps:?}");
        assert_eq!(te_ref_comps, vec!["text_encoder".to_string()]);
        assert_eq!(turbo_ref_comps, vec!["ref2va_turbo".to_string()]);

        // 2. Plain FL2VA-only request (empty `prompt.references`, no pickup) -> MUST pull
        //    `transformer` + `fl2va_turbo` and MUST NOT pull 21 GB `transformer_ref` or `ref2va_turbo`.
        let fl2va_req = json!({
            "prompt": {
                "text": "waves on a beach",
                "references": []
            },
            "duration_s": 5.0
        });
        let fl2va_answers = needs::answers(generate, &fl2va_req);
        assert!(fl2va_answers.unanswered.is_empty(), "unanswered: {:?}", fl2va_answers.unanswered);
        let fl2va_wants = needs::wants(&promoted, &[], "generate", &fl2va_answers);
        let fl2va_needs = plan.needs(&fl2va_wants);
        let h3_fl_comps = comps_for(&fl2va_needs.needed, &h3_sha);
        let te_fl_comps = comps_for(&fl2va_needs.needed, &te_sha);
        let turbo_fl_comps = comps_for(&fl2va_needs.needed, &turbo_sha);
        assert!(h3_fl_comps.contains(&"transformer".to_string()), "got {h3_fl_comps:?}");
        assert!(h3_fl_comps.contains(&"vae".to_string()), "got {h3_fl_comps:?}");
        assert!(h3_fl_comps.contains(&"audio_vae".to_string()), "got {h3_fl_comps:?}");
        assert!(!h3_fl_comps.contains(&"transformer_ref".to_string()), "fl2va-only must not pull transformer_ref: {h3_fl_comps:?}");
        assert_eq!(te_fl_comps, vec!["text_encoder".to_string()]);
        assert_eq!(turbo_fl_comps, vec!["fl2va_turbo".to_string()]);

        // 3. Pickup continuation request (empty `prompt.references`, `pickup != null`) ->
        //    `ref2va_segment` active, `fl2va_segment` inactive: MUST pull `transformer_ref` +
        //    `ref2va_turbo` and skip the 21 GB FL2VA `transformer`.
        let pickup_req = json!({
            "prompt": {
                "text": "continue the walk down the beach",
                "references": []
            },
            "duration_s": 10.0,
            "pickup": {
                "take": { "video": "take_1" },
                "out_frame": 124
            }
        });
        let pickup_answers = needs::answers(generate, &pickup_req);
        assert!(pickup_answers.unanswered.is_empty(), "unanswered: {:?}", pickup_answers.unanswered);
        let pickup_wants = needs::wants(&promoted, &[], "generate", &pickup_answers);
        let pickup_needs = plan.needs(&pickup_wants);
        let h3_pickup_comps = comps_for(&pickup_needs.needed, &h3_sha);
        let te_pickup_comps = comps_for(&pickup_needs.needed, &te_sha);
        let turbo_pickup_comps = comps_for(&pickup_needs.needed, &turbo_sha);
        assert!(h3_pickup_comps.contains(&"transformer_ref".to_string()), "got {h3_pickup_comps:?}");
        assert!(h3_pickup_comps.contains(&"vae".to_string()), "got {h3_pickup_comps:?}");
        assert!(h3_pickup_comps.contains(&"audio_vae".to_string()), "got {h3_pickup_comps:?}");
        assert!(!h3_pickup_comps.contains(&"transformer".to_string()), "pickup ref2va must not pull fl2va transformer: {h3_pickup_comps:?}");
        assert_eq!(te_pickup_comps, vec!["text_encoder".to_string()]);
        assert_eq!(turbo_pickup_comps, vec!["ref2va_turbo".to_string()]);

        // 4. Pictures at moments of their own are Ref2VA's as well, also with no reference, and one that stands at the start.
        for at_s in [0.0, 2.5] {
            let request = json!({"prompt": {"text": "a walk", "references": []}, "duration_s": 5.0, "keyframes": [{"image": "sha256:aa", "at_s": at_s}]});
            let answers = needs::answers(generate, &request);
            assert!(answers.unanswered.is_empty(), "unanswered: {:?}", answers.unanswered);
            let needed = plan.needs(&needs::wants(&promoted, &[], "generate", &answers)).needed;
            let h3 = comps_for(&needed, &h3_sha);
            assert!(h3.contains(&"transformer_ref".to_string()) && !h3.contains(&"transformer".to_string()), "{at_s}: {h3:?}");
            assert_eq!(comps_for(&needed, &turbo_sha), ["ref2va_turbo"]);
        }
    }

    #[test]
    fn canonical_slot_overrides_propagate_model_and_lora_to_ref2va_siblings_without_leaking() {
        let h3_builtin =
            api::builtins::find_by_application("h3:app").expect("minimax-h3 builtin present");
        let promoted =
            promote_native_parent_entrypoint_models("_/minimax-h3", &h3_builtin.interface_value());
        let generate = api::interface::entrypoint(&promoted, "generate").unwrap();
        let slots = api::interface::models(generate);

        let base_slot = slots
            .iter()
            .find(|s| s["path"] == "generate.models.base_model")
            .expect("base_model slot");
        let ref_base_slot = slots
            .iter()
            .find(|s| s["path"] == "generate.models.ref2va_segment_base_model")
            .expect("ref2va_segment_base_model slot");
        let ref_turbo_slot = slots
            .iter()
            .find(|s| s["path"] == "generate.models.ref2va_segment_turbo_lora")
            .expect("ref2va_segment_turbo_lora slot");

        assert!(base_slot.get("canonical_param").is_none());
        assert_eq!(ref_base_slot["canonical_param"], "base_model");
        assert_eq!(ref_base_slot["canonical_path"], "generate.models.base_model");
        assert_eq!(ref_turbo_slot["canonical_param"], "turbo_lora");
        assert_eq!(ref_turbo_slot["canonical_path"], "generate.models.turbo_lora");

        // 1. Bare `--model base_model=<custom>` + `--lora` propagates to `ref2va_segment_base_model`.
        let lora = stored::DownloadAdapterRef {
            model: "alice/custom-h3-lora".into(),
            release: "0.1.0".into(),
            ..Default::default()
        };
        let bare_override = vec![stored::ModelChoice {
            parameter: "base_model".into(),
            model: "alice/custom-h3".into(),
            release: "0.2.0".into(),
            adapters: vec![lora.clone()],
            ..Default::default()
        }];
        let chosen_ref = slot_choice(ref_base_slot, &bare_override).expect("ref base choice");
        assert_eq!(chosen_ref.model, "alice/custom-h3");
        assert_eq!(chosen_ref.release, "0.2.0");
        let chosen_adapters = find_slot_choice(ref_base_slot, &bare_override, |c| !c.adapters.is_empty())
            .expect("ref base lora choice");
        assert_eq!(chosen_adapters.adapters.len(), 1);
        assert_eq!(chosen_adapters.adapters[0].model, "alice/custom-h3-lora");

        // 2. Explicit `--model ref2va_segment_base_model=<specific>` wins over bare `base_model`.
        let specific_override = vec![
            stored::ModelChoice {
                parameter: "base_model".into(),
                model: "alice/custom-fl2va".into(),
                release: "0.2.0".into(),
                ..Default::default()
            },
            stored::ModelChoice {
                parameter: "ref2va_segment_base_model".into(),
                model: "alice/custom-ref2va".into(),
                release: "0.3.0".into(),
                ..Default::default()
            },
        ];
        assert_eq!(
            slot_choice(base_slot, &specific_override).unwrap().model,
            "alice/custom-fl2va"
        );
        assert_eq!(
            slot_choice(ref_base_slot, &specific_override).unwrap().model,
            "alice/custom-ref2va"
        );

        // 3. Unrelated disambiguated slots with DIFFERENT defaults MUST NOT inherit bare overrides.
        let distinct_defaults = json!({
            "format": "cozy.package.interface/1",
            "application": "demo:app",
            "entrypoints": [
                {
                    "name": "generate",
                    "accelerator": false,
                    "models": [],
                    "calls": [
                        { "package": "_/demo", "function": "text_to_image", "needs": "true" },
                        { "package": "_/demo", "function": "edit", "needs": "request.edit" }
                    ]
                },
                {
                    "name": "text_to_image",
                    "internal": true,
                    "models": [
                        { "path": "text_to_image.models.model", "class": "Model", "default": "org/base-t2i@1.0.0", "components": ["transformer"] }
                    ]
                },
                {
                    "name": "edit",
                    "internal": true,
                    "models": [
                        { "path": "edit.models.model", "class": "Model", "default": "org/different-edit@1.0.0", "components": ["transformer"] }
                    ]
                }
            ]
        });
        let promoted_demo = promote_native_parent_entrypoint_models("_/demo", &distinct_defaults);
        let demo_slots = api::interface::models(
            api::interface::entrypoint(&promoted_demo, "generate").unwrap(),
        );
        let edit_slot = demo_slots
            .iter()
            .find(|s| s["path"] == "generate.models.edit_model")
            .expect("disambiguated edit_model slot");
        assert!(
            edit_slot.get("canonical_param").is_none() && edit_slot.get("canonical_path").is_none(),
            "unrelated slot with different default must not get canonical alias: {edit_slot:?}"
        );
        let bare_model = vec![stored::ModelChoice {
            parameter: "model".into(),
            model: "alice/custom-t2i".into(),
            release: "0.1.0".into(),
            ..Default::default()
        }];
        assert_eq!(
            slot_choice(edit_slot, &bare_model).unwrap().model,
            "org/different-edit",
            "unrelated slot with different default must keep its own default"
        );
    }

    #[test]
    fn promoted_orbit_binds_minimax_h3_ref2va_base_checkpoint_and_orb360_lora() {
        use crate::gpu_service::{Plan, PlanSlot, PlanSource, constructed};

        let orbit_builtin =
            api::builtins::find_by_application("orbit:app").expect("orbit builtin present");
        let promoted =
            promote_native_parent_entrypoint_models("_/orbit", &orbit_builtin.interface_value());

        // Every promoted CEL `needs` rule must validate cleanly against `orbit`'s request schema.
        let faults = needs::faults(&promoted);
        assert!(
            faults.is_empty(),
            "promoted orbit interface has invalid needs rules: {faults:?}"
        );

        let orbit_ep = api::interface::entrypoint(&promoted, "orbit").expect("orbit entrypoint");
        assert!(
            !api::interface::cpu(orbit_ep),
            "orbit must be promoted from accelerator:false to a GPU entrypoint"
        );

        let slots = api::interface::models(orbit_ep);
        let lora_slot = slots
            .iter()
            .find(|s| s["path"] == "orbit.models.lora")
            .expect("orbit.models.lora must be preserved");
        assert_eq!(lora_slot["default"], "matlowai/orb360@0.1.1");
        assert_eq!(lora_slot["weights"], true);
        assert!(!constructed(lora_slot));

        let base_slot = slots
            .iter()
            .find(|s| s["path"] == "orbit.models.base_model")
            .expect("orbit must promote minimax-h3 base_model checkpoint slot");
        assert_eq!(base_slot["default"], "minimaxai/minimax-h3@1.0.0-rc.8");
        assert!(constructed(base_slot));
        let base_comps: Vec<&str> = base_slot["components"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert!(base_comps.contains(&"transformer_ref"), "got {base_comps:?}");
        assert!(base_comps.contains(&"vae"), "got {base_comps:?}");
        assert!(base_comps.contains(&"audio_vae"), "got {base_comps:?}");
        assert!(
            !base_comps.contains(&"transformer"),
            "orbit must not pull unused 21 GB fl2va transformer: {base_comps:?}"
        );

        let te_slot = slots
            .iter()
            .find(|s| s["path"] == "orbit.models.text_encoder")
            .expect("orbit must promote minimax-h3 text_encoder slot");
        assert!(constructed(te_slot));
        assert!(
            te_slot["default"]
                .as_str()
                .is_some_and(|d| d.contains("qwen3-vl"))
        );

        let turbo_slot = slots
            .iter()
            .find(|s| s["path"] == "orbit.models.turbo_lora")
            .expect("orbit must promote minimax-h3 turbo_lora slot");
        assert!(constructed(turbo_slot));
        let turbo_comps: Vec<&str> = turbo_slot["components"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert_eq!(turbo_comps, vec!["ref2va_turbo"]);

        // Construct a real `Plan` mirroring Engine's `Command::Load` construction: `plan.slots`
        // (sent in `Load.models`) MUST be non-empty (binding base H3 + TE + turbo LoRA) and
        // `plan.sources` + `plan.needs` MUST include `matlowai/orb360@0.1.1`.
        let h3_sha = "11".repeat(32);
        let te_sha = "22".repeat(32);
        let turbo_sha = "33".repeat(32);
        let orb360_sha = "44".repeat(32);

        let plan_slots: Vec<PlanSlot> = slots
            .iter()
            .filter(|s| constructed(s))
            .map(|slot| {
                let path = slot["path"].as_str().unwrap().to_owned();
                let param = path.rsplit('.').next().unwrap().to_owned();
                let default = slot["default"].as_str().unwrap_or_default();
                let snapshot = if default.contains("qwen3-vl") {
                    te_sha.clone()
                } else if default.contains("turbo-lora") {
                    turbo_sha.clone()
                } else {
                    h3_sha.clone()
                };
                let components: Vec<String> = slot["components"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect();
                PlanSlot {
                    binding: executor_api::Binding {
                        application: "orbit:app".into(),
                        model_binding_path: path,
                        model_parameter_name: param,
                        components,
                        snapshot,
                        ..Default::default()
                    },
                    lane: "bf16".into(),
                    precision: "bf16".into(),
                    selected_encoded_bytes: 1024,
                    on_demand: slot["on_demand"].as_bool() == Some(true),
                    adapted: None,
                    view: None,
                }
            })
            .collect();
        assert_eq!(
            plan_slots.len(),
            3,
            "orbit Load command must bind base_model, text_encoder, and turbo_lora"
        );
        assert!(
            plan_slots
                .iter()
                .all(|s| !s.binding.snapshot.is_empty()),
            "every Load binding must carry a checkpoint snapshot"
        );

        let plan = Plan {
            id: "plan-orbit-test".into(),
            construction: "gpu-orbit-test".into(),
            executor: "env-orbit-test".into(),
            executor_binary: None,
            installation: "inst-orbit".into(),
            generation: "gen-orbit".into(),
            entrypoint: "orbit".into(),
            slots: plan_slots,
            sources: vec![PlanSource {
                parameter: "lora".into(),
                model: "matlowai/orb360".into(),
                release: "0.1.1".into(),
                lane: "bf16".into(),
                precision: "bf16".into(),
                manifest: orb360_sha.clone(),
                length: 1024,
                components: vec![],
                strength: None,
            }],
            unbound: BTreeMap::new(),
            degree: 1,
        };

        let orbit_req = json!({
            "prompt": {
                "text": "Spin slowly around <hero>",
                "references": [{ "id": "hero", "type": "image" }]
            }
        });
        let answers = needs::answers(orbit_ep, &orbit_req);
        let wants = needs::wants(&promoted, &[], "orbit", &answers);
        let needed = plan.needs(&wants);
        let has_manifest = |sha: &str| needed.needed.iter().any(|(m, _)| m == sha);
        assert!(has_manifest(&h3_sha), "orbit must need minimax-h3 base checkpoint");
        assert!(has_manifest(&te_sha), "orbit must need qwen3-vl text encoder");
        assert!(has_manifest(&turbo_sha), "orbit must need ref2va turbo lora");
        assert!(has_manifest(&orb360_sha), "orbit must need matlowai/orb360 lora");

        // Transitive statically disabled `needs: "false"` call MUST be skipped (P2-2).
        let transitive_disabled = json!({
            "format": "cozy.package.interface/1",
            "application": "demo:app",
            "entrypoints": [
                {
                    "name": "outer",
                    "accelerator": false,
                    "models": [],
                    "calls": [
                        { "package": "_/demo", "function": "middle", "accelerator": false }
                    ]
                },
                {
                    "name": "middle",
                    "accelerator": false,
                    "internal": true,
                    "models": [],
                    "calls": [
                        { "package": "_/demo", "function": "disabled_gpu", "needs": "false" },
                        { "package": "_/demo", "function": "enabled_gpu", "needs": "true" }
                    ]
                },
                {
                    "name": "disabled_gpu",
                    "internal": true,
                    "models": [
                        { "path": "disabled_gpu.models.unused", "class": "Model", "default": "org/unused@1.0.0", "components": ["model"] }
                    ]
                },
                {
                    "name": "enabled_gpu",
                    "internal": true,
                    "models": [
                        { "path": "enabled_gpu.models.active", "class": "Model", "default": "org/active@1.0.0", "components": ["model"] }
                    ]
                }
            ]
        });
        let promoted_tr = promote_native_parent_entrypoint_models("_/demo", &transitive_disabled);
        let outer_slots = api::interface::models(
            api::interface::entrypoint(&promoted_tr, "outer").unwrap(),
        );
        assert!(outer_slots.iter().any(|s| s["path"] == "outer.models.active"));
        assert!(
            !outer_slots.iter().any(|s| s["path"] == "outer.models.unused"),
            "transitive needs:\"false\" slot must be skipped: {outer_slots:?}"
        );

        // Weightless cross-family orchestrator `_/prompt-enhancer/enhance` MUST stay deviceless
        // (`accelerator: false`, `models: []`) so it holds 0 GPU lease while calling `_/qwen4/ask`.
        let pe_builtin =
            api::builtins::find("_/prompt-enhancer").expect("prompt-enhancer builtin present");
        let pe_promoted = promote_native_parent_entrypoint_models(
            "_/prompt-enhancer",
            &pe_builtin.interface_value(),
        );
        let pe_ep = api::interface::entrypoint(&pe_promoted, "enhance")
            .expect("enhance entrypoint present");
        assert!(
            api::interface::cpu(pe_ep),
            "prompt-enhancer/enhance must stay accelerator:false (0 GPU lease)"
        );
        assert!(
            api::interface::models(pe_ep).is_empty(),
            "prompt-enhancer/enhance must not promote child LLM slots onto itself: {:?}",
            api::interface::models(pe_ep)
        );
    }

    /// cl-1546: a machine runs its own built-ins, whatever number is asked, and goes on after an update with what it prepared.
    #[cfg(unix)]
    #[test]
    fn a_built_in_is_the_machines_own_and_an_update_keeps_what_was_prepared() {
        let dir = tempfile::tempdir().unwrap();
        let store = storage::open(&dir.path().join("store")).unwrap();
        let service = Service::open(&dir.path().join("service"), &dir.path().join("gens"), 1, store.clone()).unwrap();
        let publisher = Publisher::new(Machine::new(store, None).unwrap());
        let runtime = crate::gpu_service::test_helpers::write_mock_gpu_worker(dir.path(), "gpu-worker", 1);
        let native = || NativeExecutor::Strassen(runtime.clone());
        let request = |release: &str, card: Option<Value>| Request {
            run: String::new(), source: None, package: "_/flux.3-klein".into(), release: release.into(), digest: "sha256:of-its-controller".into(),
            installed: None, owner: String::new(), providers: Default::default(), entrypoint: "image".into(), choices: vec![], gpus: 1,
            lane: String::new(), order: 0, card: card.map(|card| card.to_string().into_bytes()), module: None, input: Value::Null,
        };

        // No Hub: an old number, none, and the card another Cozy sent all mean the one here.
        let sent = serde_json::to_value(Release::own(&json!({"format": "cozy.package/1", "functions": []}), None)).unwrap();
        for asked in [request("0.13.2", None), request("", None), request("9.9.9", Some(sent))] {
            let (release, card) = publisher.release_card(&service, "actor", &asked).unwrap();
            assert_eq!(release, api::release());
            assert!(api::interface::entrypoint(&card.interface, "image").is_some());
        }
        assert_eq!(publisher.release_card(&service, "actor", &Request { package: "acme/blur".into(), ..request("0.13.2", None) }).err().unwrap().0, "hub_access_absent");

        let builtin = api::builtins::find("_/flux.3-klein").unwrap();
        let install = |release: &str, card: Card| {
            let asked = Request { digest: String::new(), ..request(release, None) };
            publisher.install_native(&service, "actor", &asked, release, card, native(), &Job::default()).unwrap()
        };
        let before = install("0.29.0", own_card(builtin));
        let prepared = Preparation { actor: "actor".into(), id: "plan".into(), installation: before.alias.clone(), document: b"{}".to_vec() };
        service.engine.bind_preparation(prepared).unwrap();
        let after = install(api::release(), own_card(builtin));
        assert_eq!((&after.alias, &after.generation, after.release.as_str()), (&before.alias, &before.generation, api::release()));
        assert_eq!(service.engine.installations("actor").unwrap().len(), 1);
        assert_eq!(service.engine.planned(|at| plans::all(at, "actor", &after.alias)).unwrap().len(), 1);

        // Functions that changed are another generation.
        let mut changed = own_card(builtin);
        changed.interface["functions"][0]["description"] = "another".into();
        assert_ne!(install("0.31.0", changed).generation, after.generation);
    }

    #[cfg(unix)]
    #[test]
    fn plan_supports_multi_gpu_group_gates_malformed_entries_and_machine_row_separates_cache() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Arc::new(Store::shared(dir.path().join("store")).expect("store"));
        let service = Service::open(
            &dir.path().join("service"),
            &dir.path().join("gens"),
            2,
            store.clone(),
        )
        .expect("service");
        let cfg_2gpu: crate::gpu_service::GpuConfig =
            serde_json::from_value(json!({ "devices": "0,1" })).expect("2-gpu config");
        let pool_2gpu = Pool::new(&dir.path().join("pool-2gpu"), cfg_2gpu, store.clone()).expect("pool 2gpu");
        let cfg_1gpu: crate::gpu_service::GpuConfig =
            serde_json::from_value(json!({ "devices": "0" })).expect("1-gpu config");
        let pool_1gpu = Pool::new(&dir.path().join("pool-1gpu"), cfg_1gpu, store).expect("pool 1gpu");

        let multi_bin =
            crate::gpu_service::test_helpers::write_mock_gpu_worker(dir.path(), "mock-multi", 1);
        let legacy_bin =
            crate::gpu_service::test_helpers::write_mock_gpu_worker(dir.path(), "mock-legacy", 0);
        let multi_native = crate::native_executor::NativeExecutor::Strassen(multi_bin.clone());
        let legacy_native = crate::native_executor::NativeExecutor::Strassen(legacy_bin.clone());

        let ulysses_interface = serde_json::to_vec(&json!({
            "format": "cozy.package.interface/1",
            "application": "demo:app",
            "entrypoints": [
                {
                    "name": "generate",
                    "models": [
                        {
                            "path": "generate.models.base",
                            "class": "UlyssesModel",
                            "sequence_parallel": { "degrees": [2, 4] }
                        }
                    ]
                },
                {
                    "name": "single",
                    "models": [
                        { "path": "single.models.base", "class": "SingleModel" }
                    ]
                }
            ]
        }))
        .unwrap();

        let valid_inst = Installation {
            actor: "actor".into(),
            alias: "hub-demo".into(),
            package: "_/demo".into(),
            release: "0.1.0".into(),
            interface: ulysses_interface,
            ..Default::default()
        };
        let corrupt_inst = Installation {
            interface: b"{not valid json".to_vec(),
            ..valid_inst.clone()
        };

        // Malformed interface, missing entrypoint, 1-GPU pool, and single-GPU-only entrypoint
        // MUST all return `false`. (Shape A multi-lane NodeDaemon was removed under Option B /
        // Owner decision D2 2026-12-18; capability probing uses Option B per-GPU worker Hello.)
        assert!(!plan_supports_multi_gpu_group(&service, &pool_2gpu, &corrupt_inst, "generate", 2, Some(&multi_native)));
        assert!(!plan_supports_multi_gpu_group(&service, &pool_2gpu, &valid_inst, "missing_ep", 2, Some(&multi_native)));
        assert!(!plan_supports_multi_gpu_group(&service, &pool_1gpu, &valid_inst, "generate", 2, Some(&multi_native)));
        assert!(!plan_supports_multi_gpu_group(&service, &pool_2gpu, &valid_inst, "single", 2, Some(&multi_native)));

        // Static JSON `sequence_parallel.degrees` claims are no longer trusted: even on a 2-GPU
        // pool with an Option B worker binary, `plan_supports_multi_gpu_group` MUST return `false`.
        assert!(!plan_supports_multi_gpu_group(&service, &pool_2gpu, &valid_inst, "generate", 2, Some(&multi_native)));

        // Direct capability probe distinguishes Option B multi-GPU worker vs legacy binary.
        assert!(pool_2gpu.supports_multi_gpu_for_native(Some(&multi_native)));
        assert!(!pool_2gpu.supports_multi_gpu_for_native(Some(&legacy_native)));

        // `machine_row(gpu, true)` vs `machine_row(gpu, false)` must produce distinct cache keys
        // so stale `degree=1` resolutions never shadow multi-lane Ulysses plans.
        let row_single = machine_row(&pool_2gpu, false);
        let row_multi = machine_row(&pool_2gpu, true);
        assert_ne!(row_single, row_multi);
        assert!(row_multi.ends_with(":mg=1"));
        assert!(!row_single.ends_with(":mg=1"));
        let mut req = Request {
            run: String::new(),
            source: None,
            package: "_/demo".into(),
            release: String::new(),
            digest: String::new(),
            installed: None,
            owner: String::new(),
            providers: Providers::default(),
            entrypoint: "generate".into(),
            choices: Vec::new(),
            gpus: 2,
            lane: String::new(),
            order: 0,
            card: None,
            module: None,
            input: Value::Null,
        };
        let key_single = Publisher::resolution_key(&valid_inst, &req, &row_single, 1).unwrap();
        let key_multi = Publisher::resolution_key(&valid_inst, &req, &row_multi, 1).unwrap();
        assert_ne!(key_single, key_multi);

        // Whatever else a choice says is another plan's, too.
        let mut key = |change: fn(&mut stored::ModelChoice)| {
            let mut choice = stored::ModelChoice { model: "acme/demo".into(), adapters: vec![Default::default()], ..Default::default() };
            change(&mut choice);
            req.choices = vec![choice];
            Publisher::resolution_key(&valid_inst, &req, &row_single, 1).unwrap()
        };
        let changes: [fn(&mut stored::ModelChoice); 5] = [
            |_| {}, |c| c.components = vec!["vae".into()], |c| c.archs = [("*".into(), "acme/demo/1".into())].into(),
            |c| c.trained_on = "transformer".into(), |c| c.adapters[0].profiles = vec!["bf16".into()],
        ];
        assert_eq!(changes.map(&mut key).into_iter().collect::<BTreeSet<_>>().len(), changes.len());
        assert_eq!(key(|_| {}), key(|_| {}));

        pool_2gpu.stop().expect("stop 2gpu pool");
        pool_1gpu.stop().expect("stop 1gpu pool");
    }

    #[test]
    fn filter_cpu_resident_fit_warnings_suppresses_false_positive_for_ple_models_that_fit() {
        const GIB: u64 = 1 << 30;
        let fit_warn = "openuncensored/qwen4-35b-a3b-uncensored: no lane of openuncensored/qwen4-35b-a3b-uncensored@0.2.0 fits 31.4 GiB free on sm120; served q4_k_m, first for 4 bits, 34.4 GiB, streaming the rest".to_string();
        let other_warn = "openuncensored/qwen4-35b-a3b-uncensored: mirror fallback".to_string();

        // 1. Qwen4 with ~21 GiB GPU weights + ~13 GiB CPU PLE on 31.4 GiB free GPU: suppress fit
        //    warning while preserving unrelated warnings.
        let ple_profile = crate::precision::Profile {
            bits: 4,
            family: "q4_k".into(),
            bytes: 34 * GIB,
            gpu_bytes: 21 * GIB,
            kinds: vec!["ggml.q4_k".into()],
        };
        let mut warnings = vec![fit_warn.clone(), other_warn.clone()];
        filter_cpu_resident_fit_warnings(&mut warnings, &ple_profile, 31 * GIB);
        assert_eq!(warnings, vec![other_warn.clone()]);

        // 2. Same PLE model on a 16 GiB GPU where GPU-resident weights truly exceed free VRAM:
        //    keep the warning!
        let mut tight = vec![fit_warn.clone()];
        filter_cpu_resident_fit_warnings(&mut tight, &ple_profile, 16 * GIB);
        assert_eq!(tight, vec![fit_warn.clone()]);

        // 3. Non-PLE model (`gpu_bytes == bytes`): keep the warning untouched.
        let non_ple = crate::precision::Profile {
            bits: 4,
            family: "q4_k".into(),
            bytes: 34 * GIB,
            gpu_bytes: 34 * GIB,
            kinds: vec!["ggml.q4_k".into()],
        };
        let mut kept = vec![fit_warn.clone()];
        filter_cpu_resident_fit_warnings(&mut kept, &non_ple, 35 * GIB);
        assert_eq!(kept, vec![fit_warn]);
    }

    #[test]
    fn manifest_normalization_preserves_missing_defaults_explicit_overrides_and_skips() {
        for mut slot in [json!({"slot":"aux"}), json!({"path":"generate.models.aux"})] {
            slot["needs"] = json!("false");
            slot["on_demand"] = json!(true);
            let doc = json!({"functions":[{"name":"generate","models":[slot]}]});
            let slots = model_slots(&doc, "generate").unwrap().unwrap();
            assert!(slot_choice(&slots[0], &[]).is_none());
            let selected = stored::ModelChoice {
                parameter: "generate.models.aux".into(),
                model: "local/chosen".into(),
                ..Default::default()
            };
            assert_eq!(slot_choice(&slots[0], &[selected]).unwrap().model, "local/chosen");
            assert!(unneeded_slots(&doc, "generate", &json!({})).contains("aux"));
        }
    }

    #[test]
    fn a_runs_lane_goes_to_the_model_that_makes_its_output() {
        for builtin in api::builtins::all() {
            let interface = promote_native_parent_entrypoint_models(builtin.package, &builtin.interface_value());
            for name in api::interface::entrypoints(&interface).filter_map(api::interface::name) {
                let Ok(Some(slots)) = model_slots(&interface, name) else { continue };
                if name == "quantize" || slots.is_empty() {
                    continue;
                }
                let named = |input: Value| -> Vec<(String, String)> {
                    let bound = bound_slots(&slots, &unneeded_slots(&interface, name, &input));
                    let text = |value: &Value| value.as_str().unwrap_or_default().to_owned();
                    main_models(&bound).into_iter().map(|slot| (api::interface::slot_param(slot).unwrap().to_owned(), text(&slot["default"]))).collect()
                };
                let tool = format!("{}/{name}", builtin.package);
                for input in [json!({}), json!({"turbo": true}), json!({"turbo": false})] {
                    let mains = named(input.clone());
                    let [(slot, model)] = mains.as_slice() else { panic!("{tool} {input}: {mains:?}") };
                    assert!(!api::model_ref::is_auxiliary_slot(slot), "{tool} {input}: --lane names {slot}");
                    if tool == "_/flux.3-klein/image" {
                        let base = input["turbo"] == false;
                        assert_eq!(model.contains("flux-3-klein-base@"), base, "{tool} {input}: {model}");
                    }
                }
                let default = &named(json!({}))[0].0;
                let card = api::builtins::tools().into_iter().find(|card| tool.ends_with(&format!("/{}", card.id)));
                if let Some(shown) = card.and_then(|card| card.model) {
                    assert_eq!(api::model_ref::slot_leaf(&shown.slot), default, "{tool}: its card names another main model");
                }
                // A warm-up says nothing of the request: both of Klein's come in the lane.
                let warm = named(Value::Null);
                assert_eq!(warm.len(), if tool == "_/flux.3-klein/image" { 2 } else { 1 }, "{tool}: {warm:?}");
            }
        }
    }

    /// So `--lane fp8`, which Klein doesn't publish, ends the run with the Hub's reason.
    #[test]
    fn a_plan_never_goes_on_without_its_main_model() {
        let left_out = |package: &str, input: Value| -> Vec<String> {
            let interface = api::builtins::find(package).unwrap().interface_value();
            let slots = model_slots(&interface, "image").unwrap().unwrap();
            let bound = bound_slots(&slots, &unneeded_slots(&interface, "image", &input));
            let mains = main_models(&bound);
            let spared = bound.iter().filter(|slot| may_stay_unbound(slot, &mains));
            spared.map(|slot| api::interface::slot_param(slot).unwrap().to_owned()).collect()
        };
        for turbo in [true, false] {
            assert!(left_out("flux.3-klein", json!({"turbo": turbo})).is_empty(), "turbo {turbo}");
        }
        assert_eq!(left_out("qwen-image-2", json!({"turbo": true})), ["turbo_lora"]);
        // A warm-up may read either of Klein's, so one that isn't there leaves the other.
        assert_eq!(left_out("flux.3-klein", Value::Null), ["full", "model", "expander"]);
    }

    #[test]
    fn a_lora_is_never_the_main_model() {
        let slot = |name: &str, class: &str, more: Value| {
            let mut slot = json!({"slot": name, "path": format!("generate.models.{name}"), "class": class});
            slot.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
            slot
        };
        let lora = slot("speed_lora", "SpeedLoRA", json!({"primary": true}));
        let encoder = slot("text_encoder", "Encoder", json!({}));
        let needed = slot("model", "Flora", json!({"primary": true, "on_demand": true}));
        assert_eq!(main_models(&[lora.clone(), encoder.clone(), needed.clone()]), [&needed]);
        let unmarked = slot("model", "Flora", json!({}));
        assert_eq!(main_models(&[lora, unmarked.clone(), encoder]), [&unmarked]);
    }

    #[test]
    fn a_lane_that_cant_run_names_those_that_do() {
        let published = |lanes: Value| -> api::hub::types::ModelRelease { serde_json::from_value(json!({"version": "1.0", "lanes": lanes})).unwrap() };
        let lane = |kinds: &[&str]| json!({"header": {"sha256": "0".repeat(64), "length": 1}, "kinds": kinds});
        let some = published(json!({"bf16": lane(&["BF16", "F32"]), "q3_k": lane(&["F32", "ggml.q3_k"]), "q8_0": lane(&["F32", "ggml.q8_0"])}));
        assert_eq!(instead(Some(&some), "q3_k"), "The lanes of this release that run: bf16, q8_0");
        // Refused for its parameters, which the card doesn't show.
        assert_eq!(instead(Some(&some), "q8_0"), "The lanes of this release that run: bf16");
        assert_eq!(instead(Some(&published(json!({"q3_k": lane(&["ggml.q3_k"])}))), "q3_k"), "No other lane of this release runs either");
    }

    #[test]
    fn unneeded_slots_are_the_enhancers_a_render_never_runs() {
        let h3 = api::builtins::find("minimax-h3-image").expect("minimax-h3-image builtin");
        let h3_iface = h3.interface_value();

        // A render never needs the enhancer slot (the Enhance step runs it, not the render).
        let skipped_default = unneeded_slots(&h3_iface, "generate", &json!({}));
        assert!(
            skipped_default.contains("expander"),
            "minimax-h3-image render must skip the on-demand expander: {skipped_default:?}"
        );

        // `Value::Null` (e.g. warm sets with no request input) skips nothing.
        assert!(unneeded_slots(&h3_iface, "generate", &Value::Null).is_empty());

        // Qwen-Image 2.1 default requests skip both `expander_t2i` and `expander_i2i` on-demand slots.
        let qwen = api::builtins::find("qwen-image-2").expect("qwen-image-2 builtin");
        let qwen_iface = qwen.interface_value();
        for ep in ["generate", "generate_turbo", "image"] {
            let skipped = unneeded_slots(&qwen_iface, ep, &json!({}));
            assert!(
                skipped.contains("expander_t2i") && skipped.contains("expander_i2i"),
                "qwen-image-2/{ep} default request must skip expander_t2i and expander_i2i: {skipped:?}"
            );
        }
    }

    /// What a Hub or a controller hands over is held to the digest that the run names, and what's installed to its own.
    #[test]
    fn a_package_is_what_its_digest_says_wherever_it_comes_from() {
        let manifest = |export: &str| json!({"format": "cozy.package/1", "package": "acme/demo", "release": "0.2.0", "functions": [{"name": "run", "export": export}]});
        let module = release::Module { sha256: "a".repeat(64), length: 4096 };
        let (genuine, other) = (Release::own(&manifest("run"), Some(&module)), Release::own(&manifest("else"), Some(&module)));
        let digest = genuine.check("").unwrap().digest;
        // TensorHub's `DownloadPlan`.
        let answer = |release: &Release| -> ::api::hub::types::PackageInstallPlan {
            let files: Vec<Value> = release.files.iter().map(|file| {
                json!({"path": file.path, "digest": file.digest, "length": file.length, "media_type": "", "url": format!("https://cdn.example/{}", file.path)})
            }).collect();
            serde_json::from_value(json!({"release": "0.2.0", "release_digest": digest, "manifest": serde_json::from_str::<Value>(&release.manifest).unwrap(), "files": files})).unwrap()
        };
        let (taken, url) = answer(&genuine).taken();
        assert_eq!((Card::of(taken, &digest).unwrap().module, url.as_str()), (Some(module), "https://cdn.example/module.wasm"));
        let mixed = Release { files: genuine.files.clone(), manifest: other.manifest.clone() };
        let none = Release { files: vec![], manifest: genuine.manifest.clone() };
        for release in [&other, &mixed, &none] {
            assert!(Card::of(answer(release).taken().0, &digest).is_err());
            assert!(Card::sent(&serde_json::to_vec(release).unwrap(), &digest).is_err());
        }

        // As it's kept beside what's installed: one that was changed, or kept before there was a list, isn't loaded.
        let dir = tempfile::tempdir().unwrap();
        for (kept, fits) in [(serde_json::to_vec(&genuine).unwrap(), true), (serde_json::to_vec(&mixed).unwrap(), false), (json!({"interface": manifest("run"), "digest": digest}).to_string().into_bytes(), false)] {
            fs::write(dir.path().join(CARD), kept).unwrap();
            assert_eq!(kept_card(dir.path()).is_some(), fits);
        }

        // What's installed runs only as the release beside it says, and is written anew otherwise.
        let native = |sha256: &str| crate::native_executor::NativeExecutor::InProcessWasm { wasm_module: "module.wasm".into(), wasm_sha256: sha256.repeat(64) };
        let (root, identity) = (dir.path().join("generations"), "0".repeat(32));
        let at = root.join(&identity);
        let installs = || publish_native_generation(&root, &identity, "acme/demo", "0.2.0", &manifest("run"), "", &native("a")).unwrap();
        let catalog = crate::catalog::Catalog::new(&root).unwrap();
        let changes: [(&str, &dyn Fn(String) -> String); 5] = [
            ("generation.json", &|text| text.replace(&"a".repeat(64), &"b".repeat(64))),
            ("generation.json", &|text| text.replace("\"run\"", "\"else\"")),
            (INTERFACE, &|text| text.replace("\"run\"", "\"else\"")),
            (CARD, &|_| serde_json::to_string(&other).unwrap()),
            (CARD, &|_| "{}".into()),
        ];
        for (file, change) in changes {
            installs();
            fs::write(at.join("module.wasm"), b"\0asm").unwrap();
            assert!(catalog.resolve(&identity).is_ok());
            fs::write(at.join(file), change(fs::read_to_string(at.join(file)).unwrap())).unwrap();
            assert!(catalog.resolve(&identity).is_err(), "{file}");
            installs();
            assert!(installed_whole(&at, &identity) && !at.join("module.wasm").exists(), "{file} isn't written anew");
        }
    }

    /// What a computer holds serves its owner's run: whoever may read it, and with nobody asked. Another's run is the Hub's to answer.
    #[test]
    fn what_a_computer_holds_serves_its_owner_without_the_hub() {
        let dir = tempfile::tempdir().unwrap();
        let store = storage::open(&dir.path().join("store")).unwrap();
        let service = Service::open(&dir.path().join("service"), &dir.path().join("gens"), 1, store.clone()).unwrap();
        let publisher = Publisher::new(Machine::with(store.clone(), None, true).unwrap());
        let held = |release: &str, lane: &str, scheme: Dtype, here: bool| {
            use tensorfs::format::{Body, ClassRef, Component, Location, Tensor};
            let weights = format!("{release} {lane}, ").repeat(512).into_bytes()[..4096].to_vec();
            let chunk = if here { store.put_bytes(&weights).unwrap() } else { ObjectRef::of(&weights) };
            let tensor = Tensor { key: "w.weight".into(), dtype: scheme, shape: vec![64, 32], body: Body::Data(Location { chunk: 0, offset: 0, length: 4096 }) };
            let part = Component { name: "model".into(), class: ClassRef::new("test", "1", "Weights"), tensors: vec![tensor], ..Default::default() };
            let part = tensorfs::format::ComponentV2 { component: part, arch: "test.model/1".into(), groups: [(0, tensorfs::format::GroupMeta { kind: tensorfs::format::GroupKind::PinnedShared, aligned_bytes: 4096 })].into(), tensor_groups: vec![0] };
            let header = tensorfs::format::Header::new_v2(vec![chunk], None, vec![part], Default::default()).unwrap();
            let header = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
            let tree = store.put_tree(&tensorfs::format::Tree::of(lane, header, &Default::default()).unwrap()).unwrap();
            crate::held_models::Pulled { model: "acme/demo".into(), release: release.into(), lane: lane.into(), tree: tree.clone() }.record(&store, "https://nobody-holds-this.invalid", true).unwrap();
            tree
        };
        let source = |local| hub::Source { origin: "https://nobody-holds-this.invalid".into(), ca_der: None, capability: None, local, known_as: String::new() };
        let ask_as = |local, model: &str, release: &str, lane: &str| {
            let named = Named { model: model.into(), release: release.into(), lane: lane.into(), ..Named::default() };
            publisher.resolve(&service, &source(local), named, &Hardware::default(), 0, "").map(|named| (named.release, named.tree.unwrap()))
        };
        let ask = |release: &str, lane: &str| ask_as(hub::Local::Signs, "acme/demo", release, lane);
        let code = |asked: Result<(String, ObjectRef), Failure>| asked.unwrap_err().0;

        let first = held("1.0.1", "bf16", Dtype::BF16, true);
        assert_eq!(ask("1.0.0", "").unwrap(), ("1.0.1".into(), first.clone()), "the newest of its series");
        let plain = held("1.0.2", "fp16", Dtype::F16, true);
        assert_eq!(ask("1.0.0", "").unwrap(), ("1.0.2".into(), plain), "a newer one at once");
        let wide = held("1.0.2", "bf16", Dtype::BF16, true);
        assert_eq!(ask("1.0.0", "").unwrap(), ("1.0.2".into(), wide.clone()), "the Hub's order of lanes");
        let part = held("1.0.3", "bf16", Dtype::BF16, false);
        assert_eq!((ask("1.0.0", "").unwrap().1, ask("", "").unwrap().1), (wide.clone(), wide.clone()), "one that isn't whole waits for its download");
        assert_eq!([code(ask("1.0.3", "")), code(ask("1.0.0", "int8")), code(ask("2.0.0", ""))], [NEEDS_SIGN_IN; 3], "its sender signs in for what's missing");
        // Signed out, or refused by its Hub, it takes the part that's here; its call may read no other.
        assert_eq!(ask_as(hub::Local::Serves, "acme/demo", "1.0.3", "").unwrap().1, part);
        assert_eq!(code(ask_as(hub::Local::Serves, "acme/other", "1.0.0", "")), NEEDS_CONNECTION);
        let by_hash = |local, tree: &ObjectRef| {
            let named = Named { model: "acme/demo".into(), tree: Some(tree.clone()), ..Named::default() };
            publisher.resolve(&service, &source(local), named, &Hardware::default(), 0, "").map(|named| (named.release, named.tree.unwrap()))
        };
        assert_eq!(by_hash(hub::Local::Signs, &first).unwrap().1, first);
        // What a run's calls take is looked for before it starts: a LoRA too, also where no model is named.
        let lora = |model: &str| stored::DownloadAdapterRef { model: model.into(), release: "1.0.0".into(), ..Default::default() };
        let calls = |local, choice: stored::ModelChoice| publisher.here_for_calls(&source(local), [choice].iter(), &Hardware::default()).map_err(|(code, _)| code);
        let with = |model: &str, adapters| stored::ModelChoice { parameter: "other.models.base".into(), model: model.into(), adapters, ..Default::default() };
        assert_eq!(calls(hub::Local::Signs, with("acme/demo", vec![lora("acme/demo")])), Ok(()));
        for missing in [with("acme/other", vec![]), with("", vec![lora("acme/look")]), with("acme/demo", vec![lora("acme/look")])] {
            assert_eq!(calls(hub::Local::Signs, missing.clone()), Err(NEEDS_SIGN_IN));
            assert_eq!(calls(hub::Local::Asked, missing), Ok(()), "another's run brings its own access");
        }
        // Another's run, after the owner's as before it.
        for asked in [ask_as(hub::Local::Asked, "acme/demo", "1.0.0", ""), ask_as(hub::Local::Asked, "acme/demo", "", ""), by_hash(hub::Local::Asked, &first)] {
            assert_eq!(code(asked), NEEDS_CONNECTION);
        }
        // Pulled before a Hub's names were kept: a later fix of the release that's named serves all the same, signed in or not.
        store.update_ref("acme/demo", |model| model.map(|mut model| { model.hubs.clear(); model })).unwrap();
        for local in [hub::Local::Signs, hub::Local::Serves] {
            assert_eq!(ask_as(local, "acme/demo", "1.0.0", "").unwrap(), ("1.0.2".into(), wide.clone()));
        }
    }

    /// Two Hubs that have a model of the same name: each one's names stay its own, in whichever order they were pulled, by whom, and with
    /// neither of them there any more. What's from before that was kept serves its owner.
    #[test]
    fn a_name_means_what_its_own_hub_has() {
        use tensorfs::{format::{Body, ClassRef, Component, ComponentV2, GroupKind, GroupMeta, Location, Model, Tensor, Tree}, store::StoreWriter};
        let make = |store: &tensorfs::store::Store, what: &str| {
            let weights = store.put_bytes(&what.repeat(4096).into_bytes()[..4096]).unwrap();
            let tensor = Tensor { key: "w.weight".into(), dtype: Dtype::BF16, shape: vec![64, 32], body: Body::Data(Location { chunk: 0, offset: 0, length: 4096 }) };
            let part = Component { name: "model".into(), class: ClassRef::new("test", "1", "Weights"), tensors: vec![tensor], ..Default::default() };
            let groups = [(0, GroupMeta { kind: GroupKind::PinnedShared, aligned_bytes: 4096 })].into();
            let part = ComponentV2 { component: part, arch: "test.model/1".into(), groups, tensor_groups: vec![0] };
            let header = store.put_bytes(&Header::new_v2(vec![weights], None, vec![part], Default::default()).unwrap().to_cbor().unwrap()).unwrap();
            store.put_tree(&Tree::of("bf16", header, &Default::default()).unwrap()).unwrap()
        };
        let hub = |releases: &[(&str, &str)]| {
            let dir = tempfile::tempdir().unwrap();
            let mut writer = StoreWriter::open_exclusive(dir.path()).unwrap();
            writer.complete_reconciliation(&Default::default(), &Default::default()).unwrap();
            let mut model = Model::new("acme/demo");
            let trees: Vec<ObjectRef> = releases.iter().map(|(release, what)| {
                let tree = make(writer.store(), what);
                model.set_lane(release, "bf16", tree.clone());
                model.add_checkpoint(tree.clone());
                tree
            }).collect();
            writer.store().update_ref("acme/demo", |_| Some(model.clone())).unwrap();
            (dir, trees)
        };
        let ((ours, our), (other, their)) = (hub(&[("1.0.0", "ours")]), hub(&[("1.0.0", "theirs"), ("1.0.99", "theirs too")]));
        for (at, order) in [["other", "ours"], ["ours", "other"]].into_iter().enumerate() {
            let dir = tempfile::tempdir().unwrap();
            let store = storage::open(&dir.path().join("store")).unwrap();
            let service = Service::open(&dir.path().join("service"), &dir.path().join("gens"), 1, store.clone()).unwrap();
            let publisher = Publisher::new(Machine::with(store.clone(), None, true).unwrap());
            let source = |hub: &tempfile::TempDir, local| hub::Source { origin: hub.path().to_string_lossy().into_owned(), ca_der: None, capability: None, local, known_as: String::new() };
            let (own, guest) = (source(&ours, hub::Local::Serves), source(&other, hub::Local::Asked));
            let named = |release: &str| Named { model: "acme/demo".into(), release: release.into(), lane: "bf16".into(), ..Named::default() };
            for hub in order {
                let (source, releases): (_, &[&str]) = if hub == "ours" { (&own, &["1.0.0"]) } else { (&guest, &["1.0.0", "1.0.99"]) };
                for release in releases {
                    publisher.download(&service, source, named(release), &Hardware::default(), false, 0, None, &|_| Ok(()), &|_| (), &|_, _| ()).unwrap_or_else(|refused| panic!("{}", refused.message));
                }
            }
            // Nobody is asked: `Signs` would wait for what isn't here.
            let own = hub::Source { local: hub::Local::Signs, ..own };
            let kept = |source: &hub::Source, release: &str| publisher.kept(source, &named(release), &Hardware::default(), true).map(|held| (held.release, held.tree.unwrap()));
            for release in ["", "1.0.0"] {
                assert_eq!(kept(&own, release), Some(("1.0.0".into(), our[0].clone())), "{at}: {release:?}");
                assert_eq!(kept(&guest, release), Some(("1.0.99".into(), their[1].clone())), "{at}: {release:?}");
            }
            assert_eq!(kept(&own, "1.0.99"), None);
            crate::held_models::keep_strength(&store, &own.origin, "acme/demo", 0.6).unwrap();
            crate::held_models::keep_strength(&store, &guest.origin, "acme/demo", 9.0).unwrap();
            assert_eq!([&own, &guest].map(|source| crate::held_models::strength(&store, &source.origin, "acme/demo")), [Some(0.6), Some(9.0)]);
            // From before: its owner's under any Hub's name, also once another has the same or something else under it.
            store.update_ref("acme/demo", |_| { let mut model = Model::new("acme/demo"); model.set_lane("1.0.0", "bf16", our[0].clone()); Some(model) }).unwrap();
            let before = |tree: &ObjectRef, release: &str, hub: &hub::Source, owner| {
                crate::held_models::Pulled { model: "acme/demo".into(), release: release.into(), lane: "bf16".into(), tree: tree.clone() }.record(&store, &hub.origin, owner).unwrap();
                assert_eq!(kept(&own, "1.0.0"), Some(("1.0.0".into(), our[0].clone())), "{at}: {release}");
            };
            assert_eq!(kept(&own, "1.0.0"), Some(("1.0.0".into(), our[0].clone())));
            before(&our[0], "1.0.0", &guest, false);
            before(&our[0], "1.0.98", &guest, false);
            before(&their[0], "1.0.0", &guest, false);
        }
    }

    #[test]
    fn name_refresh_propagates_encrypted_vault_scope_and_isolates_scopes() {
        use tensorfs::format::{Header, Model, Tree};
        use tensorfs::store::StoreWriter;

        let dir = tempfile::tempdir().unwrap();
        let hub_dir = tempfile::tempdir().unwrap();
        let mut hub_writer = StoreWriter::open_exclusive(hub_dir.path()).unwrap();
        hub_writer
            .complete_reconciliation(&Default::default(), &Default::default())
            .unwrap();
        let hub_store = hub_writer.store().clone();

        let put_checkpoint = |payload: &[u8]| -> (ObjectRef, ObjectRef) {
            let weights = hub_store.put_bytes(payload).unwrap();
            let header = Header::new(vec![weights], None, vec![], Default::default()).unwrap();
            let header_ref = hub_store.put_bytes(&header.to_cbor().unwrap()).unwrap();
            let tree_ref = hub_store
                .put_tree(&Tree::of("bf16", header_ref.clone(), &Default::default()).unwrap())
                .unwrap();
            (tree_ref, header_ref)
        };
        let set_hub_ref = |tree: &ObjectRef| {
            hub_store
                .update_ref("acme/demo", |_| {
                    let mut model = Model::new("acme/demo");
                    model.set_lane("1.0", "bf16", tree.clone());
                    model.add_checkpoint(tree.clone());
                    Some(model)
                })
                .unwrap();
        };

        let (old_tree, old_header) = put_checkpoint(b"pre-migration-v1-weights");
        let (new_tree, new_header) = put_checkpoint(b"post-migration-v2-weights");
        let (third_tree, _third_header) = put_checkpoint(b"v3-weights-while-locked");
        set_hub_ref(&new_tree);

        let local_store = storage::open(&dir.path().join("store")).unwrap();
        let service = Service::open_with_options(
            &dir.path().join("service"),
            &dir.path().join("gens"),
            1,
            local_store.clone(),
            false,
            api::config::EncryptObjects::Ephemeral,
            false,
            crate::sealed_vault::no_swap,
            false,
        )
        .unwrap();
        let publisher = Publisher::new(Machine::new(local_store, None).unwrap());

        let vault = service.engine.sealed_vault().expect("sealed vault enabled");
        let scope_a = "project:refresh-alpha";
        let scope_b = "project:refresh-beta";
        vault.unlock_scope(scope_a, [0x11; 32], "actor-a").unwrap();
        vault.unlock_scope(scope_b, [0x22; 32], "actor-b").unwrap();

        let source = hub::Source {
            origin: hub_dir.path().to_string_lossy().into_owned(),
            ca_der: None,
            capability: None,
            local: Default::default(),
            known_as: String::new(),
        };
        let named = Named {
            model: "acme/demo".into(),
            release: "1.0".into(),
            lane: "bf16".into(),
            ..Named::default()
        };
        let hardware = Hardware::default();
        let origin = crate::held_models::hub_key(source.names());
        let name = json!([
            RESOLVE,
            origin,
            named.model,
            named.release,
            named.lane,
            hardware.gpus,
            hardware.plain,
            hardware.components,
            hardware.free_vram.is_some()
        ])
        .to_string();

        let old_answer = Answer {
            release: "1.0".into(),
            lane: "bf16".into(),
            checkpoint: old_tree.clone(),
            header: old_header.clone(),
            reasons: vec![],
            hardware: hardware.clone(),
        };
        let old_kept = serde_json::to_string(&old_answer).unwrap();

        for scope in [scope_a, scope_b] {
            crate::sealed_vault::within_scope(scope.into(), || {
                service
                    .engine
                    .plan_with(|at| plans::bind_named(at, &name, &old_kept))
                    .unwrap();
                assert_eq!(service.engine.read_journal(|j| j.catalog()).unwrap(), 0);
            });
        }

        let wait_key_cleared = |key: &RefreshKey| {
            let deadline = Instant::now() + Duration::from_secs(10);
            while publisher
                .refreshing
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .contains(key)
            {
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for name-refresh {key:?} to finish"
                );
                std::thread::sleep(Duration::from_millis(10));
            }
        };

        // 1. Refresh inside `scope_a` must propagate `Cozy-Project-Scope` into `"name-refresh"`,
        //    update `scope_a`'s encrypted journal to the new SHA, and bump `scope_a`'s catalog.
        let key_a: RefreshKey = (Some(scope_a.into()), None, name.clone());
        crate::sealed_vault::within_scope(scope_a.into(), || {
            publisher.refresh(&service, &source, &named, name.clone(), hardware.clone());
        });
        wait_key_cleared(&key_a);

        crate::sealed_vault::within_scope(scope_a.into(), || {
            let (raw, _) = service
                .engine
                .planned(|at| plans::named(at, &name))
                .unwrap()
                .expect("scope_a held name present");
            let updated: Answer = serde_json::from_str(&raw).unwrap();
            assert_eq!(updated.checkpoint, new_tree, "scope_a must refresh to new checkpoint");
            assert_eq!(updated.header, new_header, "scope_a must refresh to new header");
            assert_eq!(
                service.engine.read_journal(|j| j.catalog()).unwrap(),
                1,
                "scope_a catalog must advance when held model SHA moves"
            );
            let resolved = publisher
                .resolve(&service, &source, named.clone(), &hardware, 0, "")
                .unwrap();
            assert_eq!(resolved.tree.as_ref(), Some(&new_tree));
            assert_eq!(resolved.header.as_ref(), Some(&new_header));
        });

        // 2. Strict cross-scope isolation: `scope_a`'s refresh must NOT touch `scope_b`.
        crate::sealed_vault::within_scope(scope_b.into(), || {
            let (raw, _) = service
                .engine
                .planned(|at| plans::named(at, &name))
                .unwrap()
                .expect("scope_b held name present");
            let still_old: Answer = serde_json::from_str(&raw).unwrap();
            assert_eq!(still_old.checkpoint, old_tree, "scope_b must remain isolated from scope_a");
            assert_eq!(service.engine.read_journal(|j| j.catalog()).unwrap(), 0);
        });

        // 3. Per-scope deduplication: an in-flight refresh in `scope_a` must NOT suppress
        //    refreshing the same model name in `scope_b`.
        publisher
            .refreshing
            .lock()
            .unwrap()
            .insert(key_a.clone());
        let key_b: RefreshKey = (Some(scope_b.into()), None, name.clone());
        crate::sealed_vault::within_scope(scope_b.into(), || {
            publisher.refresh(&service, &source, &named, name.clone(), hardware.clone());
        });
        wait_key_cleared(&key_b);
        publisher.refreshing.lock().unwrap().remove(&key_a);

        crate::sealed_vault::within_scope(scope_b.into(), || {
            let (raw, _) = service
                .engine
                .planned(|at| plans::named(at, &name))
                .unwrap()
                .expect("scope_b held name present");
            let updated: Answer = serde_json::from_str(&raw).unwrap();
            assert_eq!(updated.checkpoint, new_tree, "scope_b must refresh independently");
            assert_eq!(service.engine.read_journal(|j| j.catalog()).unwrap(), 1);
        });

        // 4. Fail-closed on locked scope: if a scope locks before `"name-refresh"` commits, the
        //    refresh fails cleanly without panicking, bypassing the lock, or mutating other scopes.
        assert!(vault.lock_scope(scope_b).unwrap());
        set_hub_ref(&third_tree);
        crate::sealed_vault::within_scope(scope_b.into(), || {
            publisher.refresh(&service, &source, &named, name.clone(), hardware.clone());
        });
        wait_key_cleared(&key_b);
        assert!(vault.is_scope_locked(scope_b));

        vault.unlock_scope(scope_b, [0x22; 32], "actor-b").unwrap();
        crate::sealed_vault::within_scope(scope_b.into(), || {
            let (raw, _) = service
                .engine
                .planned(|at| plans::named(at, &name))
                .unwrap()
                .expect("scope_b held name preserved across lock");
            let held: Answer = serde_json::from_str(&raw).unwrap();
            assert_eq!(held.checkpoint, new_tree, "locked scope must reject background refresh writes");
            assert_eq!(service.engine.read_journal(|j| j.catalog()).unwrap(), 1);
        });
        crate::sealed_vault::within_scope(scope_a.into(), || {
            let (raw, _) = service
                .engine
                .planned(|at| plans::named(at, &name))
                .unwrap()
                .expect("scope_a untouched");
            let held: Answer = serde_json::from_str(&raw).unwrap();
            assert_eq!(held.checkpoint, new_tree);
            assert_eq!(service.engine.read_journal(|j| j.catalog()).unwrap(), 1);
        });

        service.stop().unwrap();
    }
}
