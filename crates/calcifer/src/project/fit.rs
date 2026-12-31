//! Whether this computer would render a tool poorly, said before a render on it alone (`POST /v1/projects/{id}/fit`): no GPU for a
//! function that loads a model on one, a GPU that local code's weights fill more than three quarters of (its models' releases, with a
//! checkpoint on its box in place of its model's; a published package's weights aren't known here: cl-1586), a GPU that also draws the
//! screen, which a render makes lag (cl-796), or its runs here far slower than on a rented card (cl-897). Its runs here and on rented
//! cards say how long it takes each. Nothing is asked: a render here says it as it goes (cl-1066, Paul: render here).
//! Each box named also gets its typical inference time where a render of it would go now (cl-1004, Paul 11-15: "before the user pushes
//! 'render' we should display to them some sort of estimated time"), by the estimator placement uses, and what a card for rent takes
//! where it is far faster, by its release's benchmarks. The person picks the card they rent (cl-1548).
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    path::Path as FsPath,
    sync::{Arc, LazyLock, Mutex},
    time::{Duration, Instant},
};

use axum::{
    Json,
    body::Bytes,
    extract::{Path, State, rejection::BytesRejection},
};
use api::{
    calcifer::On,
    estimate::References,
    interface::{Interface, Slot},
    machine::{Basis, JobSize},
    model_ref::ModelRef,
    calcifer::project::{BoxEstimate, Fit, FitAsk, Faster, ToolFit},
    calcifer::tool,
};
use serde_json::{Map, Value};

use super::{Doc, find, host::Host};
use crate::{
    api::{Api, Refusal, parse},
    placement,
    runs::target,
    store::now_ms,
    toolbox::HUB_LATE,
};

/// What the Hub said is kept this long: a release's weights never change, the price of a card to rent does.
const KEPT: Duration = Duration::from_secs(600);
/// Slow here: more than this many times a rented card's time, and more than `LONGER_S` longer.
const SLOWER: f64 = 3.0;
const LONGER_S: f64 = 60.0;
/// A box's estimate waits this long for its package and its models' cards, from a Hub that may be late: else it has none.
const ESTIMATED: Duration = Duration::from_secs(20);

static OFFERS: LazyLock<Mutex<HashMap<String, (Instant, Vec<Offer>)>>> = LazyLock::new(Mutex::default);
/// What a run of each function last asked about reads, by its Hub and name (`checkpoints`).
static READS: LazyLock<Mutex<HashMap<String, u64>>> = LazyLock::new(Mutex::default);
static SIZED: LazyLock<Mutex<HashMap<String, (Instant, Option<Lane>)>>> = LazyLock::new(Mutex::default);

/// A checkpoint as a Hub card lists it in one lane.
#[derive(Clone, Debug)]
struct Lane {
    /// Its lane's name where it is the one asked or pinned (cl-1279: what its function's benchmark rows are read at); empty for the
    /// smallest, taken for its size alone.
    name: String,
    /// `sha256:<hex>` of its tree.
    checkpoint: String,
    /// Its whole closure.
    bytes: u64,
    /// Its header, what its components' chunks are read from (cl-1071).
    header: Option<::api::hub::types::ObjectRef>,
}

/// A card for rent, by its name as `card` says it, and what one of it costs an hour.
#[derive(Clone, Debug)]
struct Offer {
    card: String,
    usd_micros_per_hour: i64,
}

/// What one tool asks of a machine.
struct Need {
    tool: String,
    label: String,
    /// Its weights'; 0: unknown.
    bytes: u64,
    /// What it takes here, in seconds, by its runs here.
    took_s: Option<f64>,
    /// What it takes on a rented card, in seconds, and the card.
    away: Option<(String, f64)>,
}

/// `POST /v1/projects/{id}/fit`: what a render of `names` here would do poorly.
pub(super) async fn fit(State(api): State<Arc<Api>>, Path(id): Path<String>, body: Result<Bytes, BytesRejection>) -> Result<Json<Fit>, Refusal> {
    let asked: FitAsk = parse(&body?)?;
    Ok(Json(judged(&api, &id, &asked).await?))
}

async fn judged(api: &Arc<Api>, id: &str, asked: &FitAsk) -> Result<Fit, Refusal> {
    // Its runs, which its times here stand on, are its project's own (xs-160): read in its storage.
    let folder = api.projects.get(api, id)?.folder.dir.clone();
    let scope = crate::private_io::of_path(&folder).map_err(Refusal)?;
    crate::private_io::context(scope, judged_in(api, id, asked)).await
}

async fn judged_in(api: &Arc<Api>, id: &str, asked: &FitAsk) -> Result<Fit, Refusal> {
    let project = api.projects.get(api, id)?;
    let mut written = project.folder.written().map_err(Refusal)?;
    if let Some(with) = &asked.with {
        super::take_with::put(api, &project.folder, &asked.names, with, &mut written).await.map_err(Refusal)?;
    }
    if let Some(draft) = &asked.draft {
        super::draft_takes::ask(&mut written, &asked.names, draft).map_err(Refusal)?;
    }
    let (targets, boxes, dir) = {
        let doc = super::workflows::asked(api, &project.folder, &written).map_err(Refusal)?;
        let mut targets: BTreeMap<String, Vec<(String, String, Map<String, Value>)>> = BTreeMap::new();
        let mut boxes = vec![];
        for i in rendered(&doc, asked) {
            let asset = &doc.assets[i];
            let tool = asset.tool.clone().unwrap_or_else(|| asset.target.clone());
            targets.entry(asset.target.clone()).or_default().push((tool, asset.name.clone(), asset.made.clone()));
            boxes.push(Boxed { name: asset.name.clone(), with: doc.target(i), made: asset.made.clone(), media: doc.media_read(i) });
        }
        (targets, boxes, project.folder.dir.clone())
    };
    let hub = api.machines.hubs.default_origin();
    // What each box's render would send, which its function's needs rules read (cl-1103).
    let asking = (!boxes.is_empty()).then(|| super::Asking::of_written(api, &project.folder, written)).flatten();
    let estimating = estimates(api, &project.id, &dir, &hub, boxes, asking.as_ref());
    // A machine that hasn't said what it has can't be judged: nothing is said of it.
    let Some(gpus) = gpus(api) else { return Ok(Fit { estimates: estimating.await, ..Fit::default() }) };
    let largest = gpus.iter().map(|gpu| gpu.1).max();
    let display = gpus.iter().any(|gpu| gpu.2);
    let unusable = api.machines.frame("local").filter(|_| gpus.is_empty()).map(|frame| frame.node.gpu_problems.clone()).unwrap_or_default();
    let judging = targets.into_iter().map(|(target, assets)| {
        let (api, hub, dir) = (api.clone(), hub.clone(), dir.clone());
        async move {
            let mut need: Option<Need> = None;
            for (tool, _, made) in &assets {
                let Some(one) = need_of(&api, &hub, &dir, &target, tool, made).await else { return None };
                if need.as_ref().is_none_or(|had| one.bytes > had.bytes) {
                    need = Some(one);
                }
            }
            Some((need?, assets.into_iter().map(|(_, name, _)| name).collect::<Vec<_>>()))
        }
    });
    let (needs, estimates) = futures_util::future::join(futures_util::future::join_all(judging), estimating).await;
    let mut fit = Fit { estimates, ..Fit::default() };
    for (need, names) in needs.into_iter().flatten() {
        let line = match unusable.is_empty() {
            true => said(&need, largest, display),
            false => Some(format!("This computer can't use its GPU: {}.", unusable.join("; "))),
        };
        let Some(line) = line else { continue };
        fit.tools.push(ToolFit { tool: need.tool, label: need.label, names, line, bytes: need.bytes });
    }
    Ok(fit)
}

/// A box asked about: its name, tool, fields and how many pictures and videos they read.
struct Boxed {
    name: String,
    with: String,
    made: Map<String, Value>,
    media: u32,
}

/// Each of `boxes`, where a render of it would go now and how long it runs there (cl-1004): its machines as a render naming none has
/// them (`runs::unnamed_set`), each quoted by what it last said, nothing started, updated or rented, and the soonest finish chosen as
/// placement chooses it (`placement::soonest`).
async fn estimates(api: &Arc<Api>, project: &str, dir: &FsPath, hub: &str, boxes: Vec<Boxed>, asking: Option<&super::Asking>) -> Vec<BoxEstimate> {
    if boxes.is_empty() {
        return vec![];
    }
    let Ok(placed) = crate::placement::candidates(api, &crate::placement::Work::for_project(Some(project))) else { return vec![] };
    let on = placed.machines;
    // Each boxed: joined inline, every box's estimate sat in the poll's frames (a release `/fit` measured up to 1.8 of its 2 MiB).
    let each = boxes.into_iter().map(|asked| Box::pin(estimate(api, dir, hub, asked, on.clone(), asking)));
    futures_util::future::join_all(each).await.into_iter().flatten().collect()
}

/// How long a render of `shot` of box `name`'s timeline runs on `machine`, as a box's is estimated. None: nothing says.
pub(super) async fn shot_ms(api: &Arc<Api>, project: &super::Project, name: &str, shot: &str, machine: &str) -> Option<u64> {
    let dir = &project.folder.dir;
    crate::private_io::context(crate::private_io::of_path(dir).ok()?, async {
        let asking = super::Asking::of_shot(&project.folder, name, shot)?;
        let i = asking.doc.find(name)?;
        let asked = Boxed { name: name.to_owned(), with: asking.doc.target(i), made: asking.doc.assets[i].made.clone(), media: asking.doc.media_read(i) };
        let hub = api.machines.hubs.default_origin();
        timed(api, dir, &hub, asked, vec![On::Machine(machine.to_owned())], Some(&asking)).await?.run_ms
    }).await
}

/// A box's render where it would go now.
struct Timed {
    job: placement::Job,
    chosen: placement::Offer,
    gpu: String,
    run_ms: Option<u64>,
}

async fn estimate(api: &Arc<Api>, dir: &FsPath, hub: &str, asked: Boxed, on: Vec<On>, asking: Option<&super::Asking>) -> Option<BoxEstimate> {
    let name = asked.name.clone();
    let Timed { job, chosen, gpu, run_ms } = timed(api, dir, hub, asked, on, asking).await?;
    let faster = faster(api, hub, &job, &chosen, &gpu, run_ms).await;
    Some(BoxEstimate { name, machine: chosen.machine.to_string(), card: card(&gpu), run_ms, basis: chosen.basis, faster })
}

async fn timed(api: &Arc<Api>, dir: &FsPath, hub: &str, asked: Boxed, on: Vec<On>, asking: Option<&super::Asking>) -> Option<Timed> {
    let Boxed { name, with, made, media } = asked;
    let host = Host::new(api);
    let read = super::job_of(&host, dir, name.clone(), on, hub, &with, made, asking.map(|asking| (asking, name.as_str())));
    let mut job = tokio::time::timeout(ESTIMATED, read).await.ok()?.ok()?;
    job.size.refs = Some(media);
    let (offers, pictured) = placement::offers_now(api, std::slice::from_ref(&job)).await;
    let offers = offers.first()?;
    let chosen = match placement::soonest(offers, now_ms()) {
        Some(chosen) => chosen.clone(),
        // Nothing fits only because no machine has a GPU (`no_gpu`, cl-1279): the box is still answered, on the first of them, with no
        // time, so its `faster` says what a rented card would do (Slow here).
        None if !offers.is_empty() && offers.iter().all(placement::Offer::no_gpu) => placement::Offer { basis: Basis::None, ..offers[0].clone() },
        None => return None,
    };
    let gpu = (pictured.iter().flatten())
        .find(|picture| picture.on == chosen.machine)
        .and_then(|picture| picture.frame.gpus.first())
        .map(|gpu| gpu.name.clone())
        .unwrap_or_default();
    let run_ms = match (chosen.start_at_ms, chosen.finish_at_ms) {
        (Some(start), Some(finish)) if chosen.basis != Basis::None => Some((finish - start).max(0) as u64),
        _ => None,
    };
    // A run on no GPU isn't timed, so a function that needs none has no time to wait for (cl-1822).
    if run_ms.is_none() && !job.gpu {
        return None;
    }
    Some(Timed { job, chosen, gpu, run_ms })
}

/// What a rented card takes (`compared`) when the machine of `on`, whose `gpu` (empty: none) takes `run_ms` (none: unknown), runs `job` far slower,
/// or has no GPU for a job that loads a model on one: its time there, and in a line both times and what that card costs an hour. None: a project's
/// own code, or no measured card qualifies.
async fn faster(api: &Arc<Api>, hub: &str, job: &placement::Job, on: &placement::Offer, gpu: &str, run_ms: Option<u64>) -> Option<Faster> {
    // A packages checkout's first-party package from source (`_/pkg/fn`) is timed by its source's benchmarks; a project's own code
    // (`local/pkg/fn`), by nothing.
    if job.target.starts_with("local/") {
        return None;
    }
    let cpu = gpu.is_empty() && job.gpu;
    if !cpu && run_ms.is_none() {
        return None;
    }
    // As fast as this, no card for rent is said, so none is asked for.
    if run_ms.is_some_and(|ms| ms as f64 <= LONGER_S * 1e3) && !cpu {
        return None;
    }
    let offers = offers(api, hub).await;
    let here = run_ms.map(|ms| ms as f64).filter(|_| !cpu);
    let references = crate::placement::references_for(api, [job], vec![]);
    let (offer, away) = compared(&references, &job.function, &job.size, api::estimate::runs_of(&job.models), &offers, here)?;
    let there = format!("a rented {} at {}/h, {} a render", offer.card, ::api::calcifer::usd_an_hour(offer.usd_micros_per_hour), about(away / 1e3));
    let line = match (cpu, on.machine.is_local()) {
        (true, _) => format!("{}. On {there}.", placement::no_gpu_why(on)),
        (false, true) => format!("On this computer's {} this takes {}; on {there}.", card(gpu), about(here? / 1e3)),
        (false, false) => format!("On {}'s {} this takes {}; on {there}.", on.machine, card(gpu), about(here? / 1e3)),
    };
    Some(Faster { run_ms: away as u64, line })
}

/// What a render of `asked` makes, as the render reads it. Nothing Calcifer makes itself needs a machine,
/// and `cozy/auto` chooses its concrete tool at render time.
fn rendered(doc: &Doc, asked: &FitAsk) -> Vec<usize> {
    asked
        .names
        .iter()
        .filter_map(|name| find(doc, name).ok())
        .filter(|&i| doc.makes(i) && doc.assets[i].refused.is_none() && doc.tool(i).is_none() && !tool::is_auto(&doc.target(i)))
        .collect()
}

/// This computer's GPUs as its machine last said: each one's name, the memory it may use, and whether it draws a screen. None: it hasn't
/// said.
fn gpus(api: &Api) -> Option<Vec<(String, u64, bool)>> {
    let frame = api.machines.frame("local")?;
    let usable = |gpu: &api::machine::Gpu| match gpu.memory_limit_bytes {
        0 => gpu.memory_bytes,
        limit => limit.min(gpu.memory_bytes),
    };
    Some(frame.gpus.iter().map(|gpu| (gpu.name.clone(), usable(gpu), gpu.display)).collect())
}

/// Whether a GPU of this computer draws its screen now: a render here makes it lag (cl-796).
pub(super) fn draws_screen(api: &Api) -> bool {
    gpus(api).is_some_and(|gpus| gpus.iter().any(|gpu| gpu.2))
}

/// How it would go here, or None when well enough: why first, then how long here against a rented card, then the screen.
fn said(need: &Need, largest: Option<u64>, display: bool) -> Option<String> {
    let slow = need.took_s.zip(need.away.as_ref()).is_some_and(|(here, (_, away))| here > SLOWER * away && here - away > LONGER_S);
    let label = &need.label;
    let mut line = match largest {
        None => format!("This computer has no GPU, and {label} needs one."),
        Some(largest) if need.bytes > 0 && need.bytes * 4 > largest * 3 => {
            format!("This computer's GPU has {}, and {label} needs about {}, so it would run slowly here.", gb(largest), gb(need.bytes * 4 / 3))
        }
        Some(_) if slow => format!("{label} runs slowly on this computer's GPU."),
        Some(_) if display => format!("This computer's GPU also draws your screen, so {label} will slow your screen while it runs."),
        Some(_) => return None,
    };
    match (need.took_s, &need.away) {
        (Some(here), Some((card, away))) if here > *away => line.push_str(&format!(" It takes {} here vs {} on a rented {card}.", about(here), about(*away))),
        (Some(here), _) => line.push_str(&format!(" It took {} here last time.", about(here))),
        _ => {}
    }
    if display && largest.is_some() && !line.contains("your screen") {
        line.push_str(" It will slow your screen while it runs.");
    }
    Some(line)
}

/// A card as a person names it, from its driver's name: `RTX 4090`.
pub(crate) fn card(model: &str) -> String {
    model.trim_start_matches("NVIDIA ").trim_start_matches("GeForce ").to_owned()
}

/// What a rented card takes for `target` (`org/pkg/fn@release`, local code `pkg/fn`) like `made`, in seconds, and the card: the one of
/// `offers` it is `compared` to against `took_s` here (cl-1024); for local code, the fastest card it ran on away from here. None:
/// nothing qualifies.
fn away(api: &Api, target: &str, made: &Map<String, Value>, offers: &[Offer], took_s: Option<f64>) -> Option<(String, f64)> {
    if !target.contains('@') {
        let ran = api.calcifer.away_ms(target, made).into_iter().map(|(gpu, ms)| (card(&gpu), ms / 1e3));
        return ran.min_by(|a, b| a.1.total_cmp(&b.1));
    }
    let references = crate::placement::references(&api.machines.hubs, &[target.to_owned()]);
    let (offer, ms) = compared(&references, target, &size_of(made), Default::default(), offers, took_s.map(|s| s * 1e3))?;
    Some((offer.card, ms / 1e3))
}

/// What this computer's GPU typically takes for `target` like `made`, in seconds, where it hasn't run it (cl-1004). None: no GPU, or
/// nothing says.
fn typical_here(api: &Api, target: &str, made: &Map<String, Value>) -> Option<f64> {
    let gpu = gpus(api)?.into_iter().next()?.0;
    api.calcifer.typical_ms(target, &gpu, &size_of(made)).map(|(ms, _)| ms / 1e3)
}

fn size_of(made: &Map<String, Value>) -> JobSize {
    JobSize::of(&Value::Object(made.clone()))
}

/// As a card's memory is sold: a GB is 2^30 bytes.
fn gb(bytes: u64) -> String {
    format!("{} GB", (bytes as f64 / (1u64 << 30) as f64).round().max(1.0))
}

/// `about 22 min on rensuke`.
pub(crate) fn takes(machine: &On, ms: i64) -> String { format!("{} on {machine}", about(ms as f64 / 1e3)) }

fn about(seconds: f64) -> String {
    match seconds {
        s if s < 90.0 => format!("about {} s", s.round().max(1.0)),
        s if s < 90.0 * 60.0 => format!("about {} min", (s / 60.0).round()),
        s => format!("about {:.1} h", s / 3600.0),
    }
}

/// What `target`, a box's tool as its file writes it, asks of a machine, with what's on the box in place of its models. None: nothing
/// says it loads a model on a GPU, or it can't be read.
async fn need_of(api: &Arc<Api>, hub: &str, dir: &FsPath, target: &str, tool: &str, made: &Map<String, Value>) -> Option<Need> {
    let local = On::Machine("local".into());
    let described = target::describe(api, hub, target, None, Some(dir), &local);
    let found = tokio::time::timeout(HUB_LATE, described).await.ok()?.ok()?;
    let function = found.function.clone()?;
    let local_code = found.release_from.local();
    let weights = Weights::of(&found.interface, &function, made)?;
    let bytes = match local_code {
        true => weights.weighed(api, hub).await,
        false => 0,
    };
    let interface = Interface::parse(&found.interface).ok()?;
    let label = tool::tools_of(&found.package, &found.release, &interface, &found.summary).into_iter().find(|tool| tool.function == function).map_or_else(|| function.clone(), |tool| tool.package_title);
    let measured = match local_code {
        true => format!("{}/{function}", found.package),
        false => format!("{}/{function}@", found.package),
    };
    let base = measured.trim_end_matches('@');
    let full = match local_code {
        true => base.to_owned(),
        false => format!("{base}@{}", found.release),
    };
    let took_s = (api.calcifer.here_ms(base, made).map(|ms| ms / 1e3))
        .or_else(|| Host::new(api).last_took(&measured, "local"))
        .or_else(|| typical_here(api, &full, made));
    let offers = match took_s.is_some_and(|took| took > LONGER_S) {
        true => offers(api, hub).await,
        false => offers_now(hub),
    };
    let away = away(api, &full, made, &offers, took_s);
    Some(Need { tool: tool.to_owned(), label, bytes, took_s, away })
}

/// Whether this computer has no GPU for `function` of `package`, which loads a model on one, as its machine last said.
pub(super) fn no_gpu_for(api: &Api, package: &super::Package, function: &str) -> bool {
    gpus(api).is_some_and(|gpus| gpus.is_empty()) && Weights::of(package.document(), function, &Map::new()).is_some()
}

/// What a walk's job sent here alone says first, as `here_now`.
pub(super) fn told_here(api: &Api, hub: &str, package: &super::Package, function: &str, made: &Map<String, Value>) -> Option<String> {
    let interface = Interface::parse(package.document()).ok()?;
    here_now(api, hub, &package.name, Some(package.release.as_str()), function, &interface, &package.summary, made)
}

/// What a run of `function` of `package@release` here says first when this computer would run it poorly, by what's known here without
/// asking anyone, as `fit` says it: for `cozy run` and a walk's job sent here, which ask no one (cl-897). None on a computer with no GPU,
/// which `cozy run` says itself.
#[allow(clippy::too_many_arguments)]
pub(crate) fn here_now(api: &Api, hub: &str, package: &str, release: Option<&str>, function: &str, interface: &Interface, summary: &str, made: &Map<String, Value>) -> Option<String> {
    let gpus = gpus(api).filter(|gpus| !gpus.is_empty())?;
    let weights = Weights::of_interface(interface, function, made)?;
    let base = format!("{package}/{function}");
    let (bytes, full) = match release {
        None => (weights.weighed_now(hub), base.clone()),
        Some(release) => (0, format!("{base}@{release}")),
    };
    let label = tool::tools_of(package, release.unwrap_or_default(), interface, summary).into_iter().find(|tool| tool.function == function).map_or_else(|| base.clone(), |tool| tool.package_title);
    let took_s = api.calcifer.here_ms(&base, made).map(|ms| ms / 1e3).or_else(|| typical_here(api, &full, made));
    let need = Need {
        tool: base.clone(),
        label,
        bytes,
        took_s,
        away: away(api, &full, made, &offers_now(hub), took_s),
    };
    said(&need, gpus.iter().map(|gpu| gpu.1).max(), gpus.iter().any(|gpu| gpu.2))
}

/// The model slots a function loads on a GPU, its own and those of what it calls (cl-1281); and what's on its box in their place.
struct Weights {
    slots: Vec<Slot>,
    /// A checkpoint on the box, by the parameter it takes the place of.
    on_box: BTreeMap<String, String>,
}

impl Weights {
    /// None: nothing says it loads a model on a GPU.
    fn of(document: &Value, function: &str, made: &Map<String, Value>) -> Option<Self> {
        Self::of_interface(&Interface::parse(document).ok()?, function, made)
    }

    fn of_interface(interface: &Interface, function: &str, made: &Map<String, Value>) -> Option<Self> {
        let callable = interface.callables.iter().find(|callable| callable.name == function)?;
        if !interface.gpu(callable) {
            return None;
        }
        Self::read(interface, function, made)
    }

    /// The weights `function` reads, whatever runs it: a CPU function's raw `Weights` (Runtime 0.47: raw weights select no GPU) download
    /// before it runs all the same, so a machine without them is quoted that download (cl-1047). None: it reads none.
    fn read(interface: &Interface, function: &str, made: &Map<String, Value>) -> Option<Self> {
        let callable = interface.callables.iter().find(|callable| callable.name == function)?;
        let slots: Vec<Slot> = callable.models.iter().chain(interface.call_slots(callable)).cloned().collect();
        if slots.is_empty() {
            return None;
        }
        Some(Self { slots, on_box: on_box(made) })
    }

    fn param(slot: &Slot) -> &str {
        slot.path.rsplit(".models.").next().unwrap_or_default()
    }

    /// What each slot loads: the checkpoint on its box in its place, else its own.
    fn written<'a>(&'a self, slot: &'a Slot) -> Option<&'a String> {
        self.on_box.get(Self::param(slot)).or(slot.default.as_ref())
    }

    /// Local code's weights' bytes, by its models' cards, asked of the Hub where they aren't kept (0: unknown).
    async fn weighed(&self, api: &Api, hub: &str) -> u64 {
        for slot in &self.slots {
            if let Some(written) = self.written(slot) {
                checkpoint(api, hub, written, slot.lane.as_deref()).await;
            }
        }
        self.weighed_now(hub)
    }

    /// The same, as what's kept here says: an orchestrator is as big as the biggest function it calls.
    fn weighed_now(&self, hub: &str) -> u64 {
        let mut groups: BTreeMap<&str, u64> = BTreeMap::new();
        for slot in &self.slots {
            let bytes = self.written(slot).and_then(|written| sized_now(hub, written, slot.lane.as_deref())).unwrap_or(0);
            *groups.entry(slot.path.split(".models.").next().unwrap_or_default()).or_default() += bytes;
        }
        groups.into_values().max().unwrap_or(0)
    }
}

/// What a model card last said of a checkpoint's bytes, however long ago.
fn sized_now(hub: &str, written: &str, lane: Option<&str>) -> Option<u64> {
    SIZED.lock().expect("sized lock").get(&format!("{hub}\n{written}\n{}", lane.unwrap_or_default())).and_then(|(_, held)| held.as_ref().map(|lane| lane.bytes))
}

/// The cards `hub` rents with one GPU and what each costs, as its public list says, kept a while; what it said last when it doesn't answer.
async fn offers(api: &Api, hub: &str) -> Vec<Offer> {
    if let Some((_, held)) = OFFERS.lock().expect("offers lock").get(hub).filter(|(at, _)| at.elapsed() < KEPT) {
        return held.clone();
    }
    let listed = match tokio::time::timeout(HUB_LATE, api.machines.rental_skus(hub)).await {
        Ok(Ok(listed)) => listed.rental_skus,
        // Rentals are paused: no card is for rent.
        Ok(Err(refused)) if refused.code == "rental.paused" => vec![],
        _ => return offers_now(hub),
    };
    let offers: Vec<Offer> = (listed.iter())
        .filter_map(|sku| {
            let one = sku.widths.iter().find(|width| width.accelerator_count == 1)?;
            Some(Offer { card: card(&sku.accelerator_model), usd_micros_per_hour: one.price_usd_micros_per_hour })
        })
        .collect();
    OFFERS.lock().expect("offers lock").insert(hub.to_owned(), (Instant::now(), offers.clone()));
    offers
}

/// What `hub`'s list last said, however long ago, asking no one.
fn offers_now(hub: &str) -> Vec<Offer> {
    OFFERS.lock().expect("offers lock").get(hub).map(|(_, held)| held.clone()).unwrap_or_default()
}

/// The card of `offers` that `function` (as a machine's estimate names it) is compared to: of those its benchmarks (its release's, or its
/// source's) measured (`References::measured`, never a scaled guess) that run it in under a third of `here_ms` and a minute sooner (with
/// no GPU here, `None`: any), the cheapest a render (its price times its time there); of those as cheap, the faster. And its time there, ms.
fn compared(references: &References, function: &str, size: &JobSize, runs: api::estimate::Runs, offers: &[Offer], here_ms: Option<f64>) -> Option<(Offer, f64)> {
    let cost = |(offer, ms): &(&Offer, f64)| offer.usd_micros_per_hour as f64 * ms;
    (offers.iter())
        .filter_map(|offer| Some((offer, references.measured(function, &offer.card, size, runs)?.0)))
        .filter(|(_, ms)| here_ms.is_none_or(|here| here > SLOWER * ms && here - ms > LONGER_S * 1e3))
        .min_by(|a, b| cost(a).total_cmp(&cost(b)).then(a.1.total_cmp(&b.1)))
        .map(|(offer, ms)| (offer.clone(), ms))
}

/// The repository (`org/name`) a slot's choice names, as a machine names what it downloads; empty for any other choice.
fn repository(written: &str) -> String {
    match ModelRef::parse(written) {
        Ok(ModelRef::Hub { model, .. } | ModelRef::Checkpoint { model, .. }) => model.to_string(),
        _ => String::new(),
    }
}

/// `written` as this computer holds it and its run takes it: the newest of its release's series, in `lane` if that's named.
async fn here(api: &Api, written: &str, lane: Option<&str>) -> Option<Lane> {
    let (model, release, checkpoint) = match ModelRef::parse(written).ok()? {
        ModelRef::Hub { model, release } => (model, release, None),
        ModelRef::Checkpoint { model, checkpoint } => (model, None, Some(checkpoint.to_string())),
        _ => return None,
    };
    let held = api.machines.models_here().await.into_iter().find(|held| held.model == model.to_string())?.checkpoints;
    let held: Vec<_> = held.into_iter().filter(|held| held.held_bytes > 0 && lane.is_none_or(|lane| held.lane == lane)).collect();
    let releases = || held.iter().map(|held| held.release.as_str()).filter(|release| !release.is_empty());
    let release = match &release {
        Some(release) => api::release::newest_fix(release, releases()).unwrap_or(release),
        None => api::release::newest(releases()).unwrap_or_default(),
    };
    let taken = held.iter().filter(|held| checkpoint.as_ref().map_or(held.release == release, |checkpoint| held.tree == *checkpoint));
    let held = taken.min_by_key(|held| (held.complete != Some(true), held.bytes))?;
    let header = ::api::hub::types::ObjectRef { sha256: held.manifest.trim_start_matches("sha256:").to_owned(), ..Default::default() };
    Some(Lane { name: lane.unwrap_or_default().to_owned(), checkpoint: held.tree.clone(), bytes: held.bytes, header: Some(header) })
}

/// The checkpoint, bytes and header of a checkpoint in `lane`, else its least. On a person's only machine it's the one that's here, and
/// its Hub isn't asked (cr-798). Else it's as the Hub's card says, kept a while. None: neither says.
async fn checkpoint(api: &Api, hub: &str, written: &str, lane: Option<&str>) -> Option<Lane> {
    if api.machines.only_here() && let Some(held) = here(api, written, lane).await {
        return Some(held);
    }
    if let Some(held) = listed(api, hub, written, lane).await {
        return Some(held);
    }
    here(api, written, lane).await
}

/// The same as the Hub's card says it.
async fn listed(api: &Api, hub: &str, written: &str, lane: Option<&str>) -> Option<Lane> {
    let key = format!("{hub}\n{written}\n{}", lane.unwrap_or_default());
    if let Some((_, held)) = SIZED.lock().expect("sized lock").get(&key).filter(|(at, _)| at.elapsed() < KEPT) {
        return held.clone();
    }
    let (model_id, release, checkpoint) = match ModelRef::parse(written).ok()? {
        ModelRef::Hub { model: model_id, release } => (model_id, release, None),
        ModelRef::Checkpoint { model: model_id, checkpoint } => (model_id, None, Some(checkpoint.to_string())),
        _ => return None,
    };
    let reader = api.machines.hubs.reader(hub).ok()?;
    let card = tokio::time::timeout(HUB_LATE, reader.get_model(&model_id.org, &model_id.name)).await.ok()?.ok()?;
    api.machines.hubs.model_tags.record_card(hub, &card);
    let found = match (&checkpoint, &release) {
        (Some(checkpoint), _) => (card.releases.iter().flat_map(|release| release.lanes.iter()))
            .find(|(_, held)| &held.checkpoint == checkpoint)
            .map(|(name, held)| (name.clone(), held.checkpoint.clone(), held.bytes, held.header.clone()))
            .or_else(|| card.checkpoints.iter().find(|held| &held.id == checkpoint).map(|held| (String::new(), held.id.clone(), held.bytes, held.header.clone()))),
        (None, release) => {
            // A named release as its machine resolves it, its newest fix (cl-1281: H3 edit's `style_transfer@0.1.0` was quoted as
            // 0.1.0, which no machine pulls, while its machine held the 0.1.1 it resolves to, 692,932,748 B to fetch for none).
            let release = match release {
                Some(version) => {
                    let version = crate::hub::checkpoints::newest_fix(version, &card);
                    card.releases.iter().find(|held| held.version == version)
                }
                None => api::release::newest_listed(&card.releases, |held| &held.version),
            };
            release
                .and_then(|release| {
                    let asked = lane.and_then(|lane| Some((lane.to_owned(), release.lanes.get(lane)?)));
                    asked.or_else(|| release.lanes.values().filter(|held| held.bytes > 0).min_by_key(|held| held.bytes).map(|held| (String::new(), held)))
                })
                .map(|(name, held)| (name, held.checkpoint.clone(), held.bytes, held.header.clone()))
        }
    };
    let found = (found.filter(|(_, _, bytes, _)| *bytes > 0))
        .map(|(name, checkpoint, bytes, header)| Lane { name, checkpoint, bytes: bytes as u64, header: Some(header).filter(|header| !header.sha256.is_empty()) });
    SIZED.lock().expect("sized lock").insert(key, (Instant::now(), found.clone()));
    found
}

/// What a machine is to the Hub that gives it a model's lane (`headers::lane_for`), by its status: its first GPU's compute capability;
/// none: its CPU.
fn hardware_of(frame: &api::machine::StatusFrame) -> tensorfs::fetch::Hardware {
    let family = frame.gpus.first().map(|gpu| gpu.family.clone()).filter(|family| !family.is_empty());
    let capability = |family: String| match family.strip_prefix("sm").filter(|digits| digits.len() > 1) {
        Some(digits) => format!("{}.{}", &digits[..digits.len() - 1], &digits[digits.len() - 1..]),
        None => family,
    };
    tensorfs::fetch::Hardware { gpus: family.map(capability).into_iter().collect(), ..Default::default() }
}

/// Whether `components` of model `written` (none: all of it) are on the machine whose status is `frame`, in any of its releases and lanes.
fn whole(frame: &api::machine::StatusFrame, written: &str, components: &[String]) -> bool {
    let named = repository(written);
    let mut held = frame.models.iter().filter(|model| model.model.eq_ignore_ascii_case(&named)).flat_map(|model| &model.checkpoints);
    held.any(|held| {
        let all = held.complete == Some(true) || held.bytes > 0 && held.held_bytes >= held.bytes;
        all || !components.is_empty() && api::machine::parts(&held.components, components).is_some_and(|(_, missing, _)| missing == 0)
    })
}

/// The lane of `written` that a machine like `hardware` gets for a slot that reads `components`, kept a while. None: the Hub doesn't say, or
/// it names a checkpoint, which is one lane.
async fn given(api: &Api, hub: &str, written: &str, components: &[String], hardware: &tensorfs::fetch::Hardware) -> Option<String> {
    static GIVEN: LazyLock<Mutex<HashMap<String, (Instant, String)>>> = LazyLock::new(Mutex::default);
    let ModelRef::Hub { model, release } = ModelRef::parse(written).ok()? else { return None };
    let key = format!("{hub}\n{written}\n{}\n{}", components.join(" "), hardware.gpus.join(" "));
    if let Some((_, lane)) = GIVEN.lock().expect("given lock").get(&key).filter(|(at, _)| at.elapsed() < KEPT) {
        return Some(lane.clone());
    }
    let hardware = tensorfs::fetch::Hardware { components: components.to_vec(), ..hardware.clone() };
    let release = release.map(|release| release.to_string());
    let lane = tokio::time::timeout(HUB_LATE, crate::hub::headers::lane_for(api, hub, &model, release.as_deref(), &hardware)).await.ok()??;
    GIVEN.lock().expect("given lock").insert(key, (Instant::now(), lane.clone()));
    Some(lane)
}

/// The Hub's word on model `written` of `bytes`, for a test that asks no Hub.
#[cfg(test)]
pub(super) fn weighs(hub: &str, written: &str, bytes: u64) {
    let lane = Lane { name: String::new(), checkpoint: format!("sha256:{written}"), bytes, header: None };
    SIZED.lock().unwrap().insert(format!("{hub}\n{written}\n"), (Instant::now(), Some(lane)));
}

/// What `function` of `package` waits for before it starts, as its machine fetches it (cl-1071, cl-1103): what it wants of its models by
/// its needs rules for `request` (`super::wants`, the walk its machine makes; none: no rule answers), each slot by its Hub card's lane
/// checkpoint with `made`'s choices and, whole, each LoRA `made` puts on it (`loras_of`, cl-1281), resolved as its machine resolves
/// them (`needs::resolved`: of the functions it may call that no rule answers, what they all read), a built-in package's functions that
/// it calls included (`super::called`), and the bytes of the chunks its components read, each object once across checkpoints (a
/// fine-tune composed of a base's parts shares them). A header that can't be read counts its checkpoint whole. A machine's estimate
/// counts the fetch of what it lacks of these (cl-816, cl-1047): exactly the call's needs less what it has. Its extras are no part of
/// it, as no call waits for them; what the Hub doesn't say in time is left out. A slot that names no lane counts its model's least. With
/// `here`, only what that machine lacks: the Hub is asked for nothing that's there whole, and gives the lane that machine gets, which can be
/// twice as large (cl-1762).
pub(super) async fn checkpoints(api: &Api, hub: &str, package: &super::Package, function: &str, made: &Map<String, Value>, request: Option<&Value>, here: Option<&api::machine::StatusFrame>) -> Vec<api::machine::ModelRef> {
    let called = Arc::new(super::called(package, function));
    let wanted = match request {
        Some(req) => {
            let package_owned = package.clone();
            let function_owned = function.to_owned();
            let (req_owned, called) = (req.clone(), called.clone());
            tokio::task::spawn_blocking(move || super::wants(&package_owned, &called, &function_owned, Some(&req_owned)))
                .await
                .unwrap_or_default()
        }
        None => super::wants(package, &called, function, None),
    };
    held(api, hub, package, &called, function, made, request, wanted, here).await
}

/// How much a run of `function` of `package` read when it was last quoted (none: it wasn't yet).
pub(super) fn last_reads(hub: &str, package: &str, function: &str) -> Option<u64> {
    READS.lock().expect("reads lock").get(&format!("{hub}\n{package}/{function}")).copied().filter(|bytes| *bytes > 0)
}

/// Whether all that `function` of `package` reads for `request`, with `made`'s choices, is on the machine whose status is `frame`. Asks no one.
pub(super) fn all_on(package: &super::Package, function: &str, made: &Map<String, Value>, request: &Value, frame: &api::machine::StatusFrame) -> bool {
    let Ok(interface) = Interface::parse(package.document()) else { return false };
    let called = super::called(package, function);
    let theirs = parsed(&called);
    let (slots, on_box, loras) = (slots_of(&interface, &theirs), on_box(made), loras_of(&interface, function, made));
    let wanted = super::wants(package, &called, function, Some(request));
    let on_it = |path: &String| {
        let Some(slot) = slots.get(path) else { return true };
        let Some(written) = on_box.get(Weights::param(slot)).or(slot.default.as_ref()) else { return true };
        let (model, components) = api::model_ref::components(written);
        whole(frame, model, &if components.is_empty() { slot.fetched_components() } else { components })
            && loras.get(path).into_iter().flatten().all(|lora| whole(frame, lora, &[]))
    };
    wanted.needed.iter().all(on_it) && (wanted.either.is_empty() || wanted.either.iter().any(|slots| slots.iter().all(on_it)))
}

/// The packages `called`, each by its name.
fn parsed(called: &[(String, Arc<Value>)]) -> Vec<(&String, Interface)> {
    called.iter().filter_map(|(name, document)| Some((name, Interface::parse(document).ok()?))).collect()
}

/// The checkpoints a box's `models` puts in a function's slots, by their names.
fn on_box(made: &Map<String, Value>) -> BTreeMap<String, String> {
    (made.get("models").and_then(Value::as_object).into_iter().flatten())
        .filter_map(|(param, slot)| Some((param.clone(), slot["ref"].as_str()?.to_owned())))
        .collect()
}

/// Every slot of a package, by its path: a function's own, and those of the functions it calls, another package's behind its name.
fn slots_of<'a>(interface: &'a Interface, theirs: &'a [(&String, Interface)]) -> HashMap<String, &'a Slot> {
    let mut slots: HashMap<String, &Slot> = (interface.callables.iter())
        .flat_map(|callable| callable.models.iter().chain(interface.call_slots(callable)))
        .map(|slot| (slot.path.clone(), slot))
        .collect();
    for (name, theirs) in theirs {
        slots.extend(theirs.callables.iter().flat_map(|callable| &callable.models).map(|slot| (format!("{name}/{}", slot.path), slot)));
    }
    slots
}

/// Reads ahead what a quote of any request of `function` reads of the Hub (its slots' cards and headers, whatever its rules say), so
/// an edit's quote reads none (cl-1123: 44068453992's I2I edit read them on its way, 0.7 s).
pub(super) async fn read_ahead(api: &Api, hub: &str, package: &super::Package, function: &str, made: &Map<String, Value>) {
    let called = super::called(package, function);
    let mut wanted = super::wants(package, &called, function, None);
    wanted.needed.extend(wanted.either.drain(..).flatten().chain(wanted.extras.drain(..).flat_map(|(_, slots)| slots)));
    held(api, hub, package, &called, function, made, None, wanted, None).await;
}

/// The LoRAs a box's `models` and `lora` (`made`) put on each slot of `function`, by the slot's path: bound as its render binds them
/// (`api::choices`, the one binder), each as written. One that doesn't bind is its render's to refuse.
fn loras_of(interface: &Interface, function: &str, made: &Map<String, Value>) -> HashMap<String, Vec<String>> {
    let Some(callable) = interface.callables.iter().find(|callable| callable.name == function) else { return HashMap::new() };
    let mut given: Map<String, Value> = (["models", "lora"].iter())
        .filter_map(|field| Some(((*field).to_owned(), made.get(*field).filter(|value| !value.is_null())?.clone())))
        .collect();
    let mut choices = api::choices::Choices::new("", function, &callable.models, interface.call_slots(callable));
    if choices.take(&mut given).is_err() {
        return HashMap::new();
    }
    (choices.into_choices().into_iter())
        .filter(|choice| !choice.adapters.is_empty())
        .map(|choice| {
            let path = match choice.slot.contains(".models.") {
                true => choice.slot,
                false => format!("{function}.models.{}", choice.slot),
            };
            (path, choice.adapters.into_iter().map(|lora| lora.reference).collect())
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
async fn held(api: &Api, hub: &str, package: &super::Package, called: &[(String, Arc<Value>)], function: &str, made: &Map<String, Value>, request: Option<&Value>, wanted: ::needs::Wants, here: Option<&api::machine::StatusFrame>) -> Vec<api::machine::ModelRef> {
    let Ok(interface) = Interface::parse(package.document()) else { return vec![] };
    let theirs = parsed(called);
    let (slots, on_box) = (slots_of(&interface, &theirs), on_box(made));
    // What a function that has no model of its own is told to have another package's function read (`prompt-enhancer`'s `checkpoint`).
    let told = request.and_then(|request| request["checkpoint"].as_str()).map(str::trim).filter(|told| !told.is_empty() && interface.callables.iter().any(|callable| callable.name == function && callable.models.is_empty())).map(str::to_owned);
    // Each slot it may wait for, by its card's checkpoint, with the slot's choice and components: the cards read together, as are the
    // headers below (cl-1123: read one after another, a package's first guess in a fresh project took up to 2.75 s, 44199938129).
    let mut asked: Vec<(&str, &Slot, &String, Option<String>, bool)> = vec![];
    for path in wanted.needed.iter().chain(wanted.either.iter().flatten()) {
        let Some(slot) = slots.get(path.as_str()).filter(|_| !asked.iter().any(|(held, ..)| *held == path.as_str())) else { continue };
        let param = Weights::param(slot);
        let told = told.as_ref().filter(|_| path.contains('/'));
        let Some(written) = on_box.get(param).or(told).or(slot.default.as_ref()) else { continue };
        let picked = slot.default.as_deref().map(repository) != Some(repository(written));
        asked.push((path.as_str(), *slot, written, slot.lane.clone(), picked));
    }
    // Each LoRA the box puts on one of those slots, by its card too.
    let loras = loras_of(&interface, function, made);
    let mut stacked: Vec<&String> = asked.iter().flat_map(|(path, ..)| loras.get(*path).into_iter().flatten()).collect();
    stacked.sort_unstable();
    stacked.dedup();
    if let Some(here) = here {
        asked.retain(|(_, slot, written, ..)| {
            let (model, components) = api::model_ref::components(written);
            !whole(here, model, &if components.is_empty() { slot.fetched_components() } else { components })
        });
        stacked.retain(|written| !whole(here, written, &[]));
    }
    let hardware = here.map(hardware_of);
    let hardware = hardware.as_ref();
    let (cards, lora_cards) = crate::stages::stage("cards", futures_util::future::join(
        futures_util::future::join_all(asked.iter().map(|(_, slot, written, lane, _)| async move {
            let (written, chosen) = api::model_ref::components(written);
            let theirs = match hardware.filter(|_| lane.is_none()) {
                Some(hardware) => given(api, hub, written, if chosen.is_empty() { &slot.components } else { &chosen }, hardware).await,
                None => None,
            };
            checkpoint(api, hub, written, theirs.as_deref().or(lane.as_deref())).await
        })),
        futures_util::future::join_all(stacked.iter().map(|written| checkpoint(api, hub, written, None))),
    ))
    .await;
    let all_said = request.is_some() && here.is_none() && cards.iter().chain(&lora_cards).all(Option::is_some);
    let held: HashMap<&str, (Lane, String, Vec<String>, bool)> = (asked.into_iter().zip(cards))
        .filter_map(|((path, slot, written, _, picked), card)| {
            let (model, components) = api::model_ref::components(written);
            Some((path, (card?, model.to_owned(), if components.is_empty() { slot.fetched_components() } else { components }, picked)))
        })
        .collect();
    let stacked: HashMap<&String, Lane> = stacked.into_iter().zip(lora_cards).filter_map(|(written, card)| Some((written, card?))).collect();
    let resolved = ::needs::resolved(&wanted, |path| {
        let (lane, _, components, _) = held.get(path)?;
        let on_it = loras.get(path).into_iter().flatten().filter_map(|written| stacked.get(written)).map(|lane| (lane.checkpoint.clone(), vec![]));
        Some(std::iter::once((lane.checkpoint.clone(), components.clone())).chain(on_it).collect())
    });
    // A box's LoRA is no slot's pick: the call is timed by its slot's model (`runs_of`, the largest).
    let lanes: Vec<(&Lane, &String, Vec<String>, bool)> = (resolved.needed.into_iter())
        .filter_map(|(checkpoint, components)| {
            let slot = held.values().find(|(lane, ..)| lane.checkpoint == checkpoint).map(|(lane, written, _, picked)| (lane, written, *picked));
            let lora = || stacked.iter().find(|(_, lane)| lane.checkpoint == checkpoint).map(|(written, lane)| (lane, *written, false));
            slot.or_else(lora).map(|(lane, written, picked)| (lane, written, components, picked))
        })
        .collect();
    let headers = crate::stages::stage("headers", futures_util::future::join_all(lanes.iter().map(|(lane, _, components, picked)| async move {
        let Some(header) = &lane.header else { return (None, vec![]) };
        let chunks = crate::hub::headers::wanted(api, hub, header, components).await;
        let lacks = if chunks.is_none() && *picked { crate::hub::headers::lacks(api, hub, header, components).await } else { vec![] };
        (chunks, lacks)
    })))
    .await;
    let mut counted: HashSet<String> = HashSet::new();
    let mut models = vec![];
    for ((lane, written, components, picked), (chunks, lacks)) in lanes.into_iter().zip(headers) {
        let checkpoint = lane.checkpoint.clone();
        let bytes = match chunks {
            Some(chunks) => chunks.iter().filter(|chunk| counted.insert(chunk.sha256.clone())).map(|chunk| chunk.length).sum(),
            None => lane.bytes,
        };
        models.push(api::machine::ModelRef { checkpoint, bytes, model: repository(written), reads: 0, components, lane: lane.name.clone(), picked, lacks });
    }
    if all_said {
        let bytes = models.iter().map(|model| model.bytes).sum();
        READS.lock().expect("reads lock").insert(format!("{hub}\n{}/{function}", package.name), bytes);
    }
    models
}

#[cfg(test)]
mod tests {
    use api::estimate::Benchmark;
    use serde_json::json;

    use super::*;

    /// The Hub is asked for a card's lane by its compute capability, which a machine's status names as its family.
    #[test]
    fn a_machine_is_asked_for_by_its_gpus_compute_capability() {
        let of = |family: &str| {
            let gpus = vec![api::machine::Gpu { family: family.into(), ..Default::default() }];
            hardware_of(&api::machine::StatusFrame { gpus, ..Default::default() }).gpus
        };
        assert_eq!((of("sm89"), of("sm120"), of("apple9"), of("")), (vec!["8.9".to_owned()], vec!["12.0".into()], vec!["apple9".into()], vec![]));
    }

    /// Two boxes that nothing has timed: the one that runs a model says so, the one of a package that needs no GPU says nothing (cl-1822).
    #[test]
    fn only_a_box_that_needs_a_gpu_says_its_time_is_unknown() {
        crate::project::plain_tests::deep(async {
            let root = tempfile::tempdir().unwrap();
            let api = crate::project::migrate_tests::build_test_api(root.path());
            let film = root.path().join("film");
            std::fs::create_dir_all(&film).unwrap();
            crate::project::made_new(&api, &film, "Film", false).unwrap();
            let film = api.projects.open(&api, &film).unwrap().id.clone();
            let hub = api.machines.hubs.default_origin();
            weighs(&hub, "ideogram-ai/ideogram-4-6-dev@0.1.0", 1);
            weighs(&hub, "qwen/qwen3-vl-8b-instruct@0.1.1", 1);
            crate::project::files_room_tests::rental(&api, "card", 1, Some(1 << 40));
            let words = json!([{"name": "words", "type": "str", "wire": "required"}]);
            let tell = json!({"name": "tell", "accelerator": false, "tool": {"label": "Tell"}, "request": {"fields": words}, "result": {"fields": [{"name": "words", "type": "str"}]}, "models": []});
            api.packages.install(crate::packages_store::InstallInput {
                package: "journeys/ends".into(),
                version: "0.1.0".into(),
                summary: "Answers its request".into(),
                wasm_bytes: wat::parse_str(include_str!("../../../cozy-journeys/src/journeys/echo.wat")).unwrap(),
                expected_sha256: None,
                interface_doc: json!({"format": "cozy.package/1", "package": "journeys/ends", "release": "0.1.0", "functions": [tell]}),
                wit_version: None,
                signature: None,
                origin: None,
            }).unwrap();
            let nodes = json!({"nodes": {
                "line": {"kind": "text", "journeys/ends/tell": {"words": "A lighthouse at dusk"}},
                "picture": {"kind": "image", "ideogram-4-6/image": {"prompt": "A lighthouse at dusk"}},
            }});
            let applied = crate::project::apply::apply(State(api.clone()), Path(film.clone()), Ok(Bytes::from(nodes.to_string()))).await.unwrap().0;
            assert!(applied.errors.is_empty() && applied.conflicts.is_empty(), "{applied:?}");
            let fit = judged(&api, &film, &FitAsk { names: vec!["line".into(), "picture".into()], with: None, draft: None }).await.map_err(|refused| refused.0.into_message()).unwrap();
            let said: Vec<_> = fit.estimates.iter().map(|one| (one.name.as_str(), one.machine.as_str(), one.run_ms)).collect();
            assert_eq!(said, [("picture", "card", None)]);
            api.down().await.unwrap();
        });
    }

    /// MiniMax-H3 has a formula beside its seconds and steps, so a benchmark that names only seconds says what a rented card takes:
    /// whoever waits 745 s for a shot hears of one that needs 230 (cl-1808).
    #[test]
    fn a_shot_is_compared_by_benchmarks_that_lack_its_steps() {
        let h3 = api::builtins::find("minimax-h3").unwrap().interface_value();
        let size = needs::Cost::of(api::interface::entrypoint(&h3, "generate").unwrap(), &json!({"duration_s": 15.0, "turbo": true}), &needs::Pictures::new()).size;
        assert_eq!(size.get("steps"), Some(8.0));
        let mut references = References::default();
        let request = JobSize { values: [("seconds".to_owned(), 15.0)].into(), ..Default::default() };
        references.add("minimax-h3", &[Benchmark { function: "generate".into(), gpu: "NVIDIA GeForce RTX 5090".into(), gpus: 1, warm_ms: 230_000, request, ..Default::default() }]);
        let offers = [Offer { card: "RTX 5090".into(), usd_micros_per_hour: 1_500_000 }];
        let (offer, ms) = compared(&references, "minimax-h3/generate", &size, Default::default(), &offers, Some(745_000.0)).unwrap();
        assert_eq!((offer.card.as_str(), ms), ("RTX 5090", 230_000.0));
    }
}
