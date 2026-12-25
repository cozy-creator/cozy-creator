//! Whether this computer would render a tool poorly, said before a render on it alone (`POST /v1/projects/{id}/fit`): no GPU for a
//! function that loads a model on one, a GPU smaller than what it has there at one time (`hub::sizes`, what the Hub places a run by,
//! cl-1548), a GPU that also draws the screen, which a render makes lag (cl-796), or its runs here far slower than on a rented card
//! (cl-897). Its runs here and on rented cards say how long it takes each. Nothing is asked: a render here says it as it goes (cl-1066,
//! Paul: render here; "Slow here" offers a rental).
//! Each box named also gets its typical inference time where a render of it would go now (cl-1004, Paul 11-15: "before the user pushes
//! 'render' we should display to them some sort of estimated time"), by the estimator placement uses, and the tool's recommended GPU
//! when renting it would be far faster.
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
    calcifer::project::{BoxEstimate, Fit, FitAsk, Faster, RentFor, ToolFit},
    calcifer::tool,
};
use serde_json::{Map, Value};

use super::{Doc, Package, find, host::Host};
use crate::{
    api::{Api, Refusal, parse},
    hub::sizes::{self, Models},
    placement,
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

static WEIGHED: LazyLock<Mutex<HashMap<String, (Instant, Option<Arc<Weighed>>)>>> = LazyLock::new(Mutex::default);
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

/// What a call of a function needs of a card, and where the Hub places it.
#[derive(Default)]
struct Weighed {
    /// The least memory a card needs to hold what it has there at one time.
    bytes: u64,
    /// The lane each parameter's model loads in on the pick.
    lanes: BTreeMap<String, String>,
    pick: Option<RentFor>,
    /// Each machine of one GPU the Hub rents that holds it, its card as `card` says it, with its price: what's recommended instead is
    /// one of these (`recommended`).
    offers: Vec<RentFor>,
    /// Each card that holds it on one GPU, by its name as `RentFor::card` says it, and the Hub's speed for it there.
    speeds: BTreeMap<String, f64>,
}

/// What one tool asks of a machine.
struct Need {
    tool: String,
    label: String,
    bytes: u64,
    pick: Option<RentFor>,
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
    let (targets, boxes, dir) = {
        let doc = Doc::load(&project.folder).map_err(Refusal)?;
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
    let asking = (!boxes.is_empty()).then(|| super::Asking::of(&project.folder)).flatten();
    let estimating = estimates(api, &project.id, &dir, &hub, boxes, asking.as_ref());
    // A machine that hasn't said what it has can't be judged: nothing is said of it.
    let Some(gpus) = gpus(api) else { return Ok(Fit { estimates: estimating.await, ..Fit::default() }) };
    let largest = gpus.iter().map(|gpu| gpu.1).max();
    let display = gpus.iter().any(|gpu| gpu.2);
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
    let mut picks = vec![];
    for (need, names) in needs.into_iter().flatten() {
        let Some(line) = said(&need, largest, display) else { continue };
        picks.extend(need.pick.clone());
        fit.tools.push(ToolFit { tool: need.tool, label: need.label, names, line, bytes: need.bytes });
    }
    // The GPU for all of them: the biggest of the Hub's picks.
    let them = if fit.tools.len() == 1 { "it" } else { "them" };
    fit.rent = picks.into_iter().reduce(|best, pick| if pick.vram_gb > best.vram_gb { pick } else { best }).map(|pick| RentFor {
        line: format!("A rented {} runs {them} for ${:.2}/h.", pick.card, pick.usd_micros_per_hour as f64 / 1e6),
        ..pick
    });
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

async fn estimate(api: &Arc<Api>, dir: &FsPath, hub: &str, asked: Boxed, on: Vec<On>, asking: Option<&super::Asking>) -> Option<BoxEstimate> {
    let Boxed { name, with, made, media } = asked;
    let host = Host::new(api);
    let models = on_box(&made);
    let read = super::job_and_package(&host, dir, name.clone(), on, hub, &with, made, asking.map(|asking| (asking, name.as_str())));
    let (mut job, package) = tokio::time::timeout(ESTIMATED, read).await.ok()?.ok()?;
    job.size.refs = Some(media);
    let (offers, pictured) = placement::offers_now(api, std::slice::from_ref(&job)).await;
    let offers = offers.first()?;
    let chosen = match placement::soonest(offers, now_ms()) {
        Some(chosen) => chosen.clone(),
        // Nothing fits only because no machine has a GPU (`no_gpu`, cl-1279): the box is still answered, on the first of them, with no
        // time, so its `faster` says what a rented card would do (Slow here, Render on a new rental).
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
    let faster = faster(api, hub, &job, &package, models, &chosen.machine, &gpu, run_ms).await;
    Some(BoxEstimate { name, machine: chosen.machine.to_string(), card: card(&gpu), run_ms, basis: chosen.basis, faster })
}

/// The card to rent instead when `machine`, whose `gpu` (empty: none) takes `run_ms` (none: unknown), runs `job` far slower than a rented
/// one would (`recommended`), or has no GPU for a job that loads a model on one: its time there, both times and its cost a render in a
/// line, and the rent. None: no measured card qualifies.
#[allow(clippy::too_many_arguments)]
async fn faster(api: &Arc<Api>, hub: &str, job: &placement::Job, package: &Package, models: Models, machine: &On, gpu: &str, run_ms: Option<u64>) -> Option<Faster> {
    let (path, _) = job.target.split_once('@').unwrap_or((&job.target, ""));
    let (_, function) = path.rsplit_once('/')?;
    let cpu = gpu.is_empty() && job.gpu;
    if !cpu && run_ms.is_none() {
        return None;
    }
    let placed = weighed(api, hub, package, function, models).await?;
    let here = run_ms.map(|ms| ms as f64).filter(|_| !cpu);
    let references = crate::placement::references_for(api, [job], vec![]);
    let (rent, away) = recommended(&references, &job.function, &job.size, api::estimate::runs_of(&job.models), &placed.offers, here)?;
    let there = format!("a rented {}, {} and {} a render", rent.card, about(away / 1e3), per_render(rent.usd_micros_per_hour, away));
    let line = match (cpu, machine.is_local()) {
        (true, true) => format!("This computer has no GPU, so this would run on its CPU, slowly. On {there}."),
        (true, false) => format!("{machine} has no GPU, so this would run on its CPU, slowly. On {there}."),
        (false, true) => format!("On this computer's {} this takes {}; on {there}.", card(gpu), about(here? / 1e3)),
        (false, false) => format!("On {machine}'s {} this takes {}; on {there}.", card(gpu), about(here? / 1e3)),
    };
    let rent = RentFor { line: format!("A rented {} runs it for ${:.2}/h.", rent.card, rent.usd_micros_per_hour as f64 / 1e6), ..rent };
    Some(Faster { run_ms: away as u64, line, rent })
}

/// What a render of `asked` makes, as the render reads it. Nothing Calcifer makes itself needs a machine,
/// and `cozy/auto` chooses its concrete tool at render time.
fn rendered(doc: &Doc, asked: &FitAsk) -> Vec<usize> {
    asked
        .names
        .iter()
        .filter_map(|name| find(doc, name).ok())
        .filter(|&i| doc.makes(i) && doc.tool(i).is_none() && !tool::is_auto(&doc.target(i)))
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
        None => format!("This computer has no GPU, so {label} would run on its CPU, slowly."),
        Some(largest) if need.bytes > largest => {
            format!("This computer's GPU has {}, and {label} needs about {}, so it would run slowly here.", gb(largest), gb(need.bytes))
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

/// What a rented card takes for `target` (`org/pkg/fn@release`, local code `pkg/fn`) like `made`, in seconds, and the card: the one
/// `recommended` against `took_s` here (cl-1024); with no placement, the fastest card it ran on away from here. None:
/// nothing qualifies.
fn away(api: &Api, target: &str, made: &Map<String, Value>, placed: Option<&Weighed>, took_s: Option<f64>) -> Option<(String, f64)> {
    let Some(placed) = placed else {
        let base = target.split('@').next().unwrap_or(target);
        let ran = api.calcifer.away_ms(base, made).into_iter().map(|(gpu, ms)| (card(&gpu), ms / 1e3));
        return ran.min_by(|a, b| a.1.total_cmp(&b.1));
    };
    let references = crate::placement::references(&api.machines.hubs, &[target.to_owned()]);
    let (rent, ms) = recommended(&references, target, &size_of(made), Default::default(), &placed.offers, took_s.map(|s| s * 1e3))?;
    Some((rent.card, ms / 1e3))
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
    let host = Host::new(api);
    let local = [On::Machine("local".into())];
    let package = tokio::time::timeout(HUB_LATE, host.foreseen(hub, target, dir, &local)).await.ok()?.ok()?;
    let function = package.maker().ok()??.function;
    let interface = package.interface();
    if !loads(&interface, &function) {
        return None;
    }
    let weighed = weighed(api, hub, &package, &function, on_box(made)).await;
    let label = tool::tools_of(&package.name, &package.release, &interface, &package.summary).into_iter().find(|tool| tool.function == function).map_or_else(|| function.clone(), |tool| tool.package_title);
    let base = format!("{}/{function}", package.name);
    let full = package.estimated(&function);
    let took_s = (api.calcifer.here_ms(&base, made).map(|ms| ms / 1e3))
        .or_else(|| host.last_took(&format!("{base}@"), "local"))
        .or_else(|| typical_here(api, &full, made));
    let away = away(api, &full, made, weighed.as_deref(), took_s);
    let (bytes, pick) = weighed.map_or((0, None), |weighed| (weighed.bytes, weighed.pick.clone()));
    Some(Need { tool: tool.to_owned(), label, bytes, pick, took_s, away })
}

/// Whether this computer would run `function` of `package` poorly, by what's known here without asking anyone: its sizes as they were
/// last read (a render on it alone asks `fit` first), and what this computer's machine said it has.
pub(super) fn poorly_now(api: &Api, hub: &str, package: &super::Package, function: &str, made: &Map<String, Value>) -> bool {
    let Some(gpus) = gpus(api) else { return false };
    if !loads(&package.interface(), function) {
        return false;
    }
    let bytes = weighed_now(hub, &package.name, &package.release, function, &on_box(made)).map_or(0, |weighed| weighed.bytes);
    let largest = gpus.iter().map(|gpu| gpu.1).max();
    largest.is_none_or(|largest| bytes > largest)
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
    if !loads(interface, function) {
        return None;
    }
    let release = release.unwrap_or_default();
    let base = format!("{package}/{function}");
    let full = format!("{base}@{release}");
    let placed = weighed_now(hub, package, release, function, &on_box(made));
    let label = tool::tools_of(package, release, interface, summary).into_iter().find(|tool| tool.function == function).map_or_else(|| base.clone(), |tool| tool.package_title);
    let took_s = api.calcifer.here_ms(&base, made).map(|ms| ms / 1e3).or_else(|| typical_here(api, &full, made));
    let need = Need {
        tool: base.clone(),
        label,
        bytes: placed.as_ref().map_or(0, |placed| placed.bytes),
        pick: placed.as_ref().and_then(|placed| placed.pick.clone()),
        took_s,
        away: away(api, &full, made, placed.as_deref(), took_s),
    };
    said(&need, gpus.iter().map(|gpu| gpu.1).max(), gpus.iter().any(|gpu| gpu.2))
}

/// Whether `function` loads a model on a GPU, or calls one that does (cl-1281).
fn loads(interface: &Interface, function: &str) -> bool {
    (interface.callables.iter().find(|callable| callable.name == function))
        .is_some_and(|callable| interface.gpu(callable) && !(callable.models.is_empty() && interface.call_slots(callable).is_empty()))
}

/// What's on a box in place of its tool's models.
pub(super) fn on_box(made: &Map<String, Value>) -> Models {
    (made.get("models").and_then(Value::as_object).into_iter().flatten())
        .filter_map(|(param, slot)| Some((param.clone(), (slot["ref"].as_str()?.to_owned(), String::new()))))
        .collect()
}

fn key(hub: &str, package: &str, release: &str, function: &str, models: &Models) -> String {
    format!("{hub}\n{package}@{release}/{function}\n{models:?}")
}

/// What was last said of a call of `package@release`'s `function` with `models` in place of its own, however long ago.
fn weighed_now(hub: &str, package: &str, release: &str, function: &str, models: &Models) -> Option<Arc<Weighed>> {
    WEIGHED.lock().expect("weighed lock").get(&key(hub, package, release, function, models)).and_then(|(_, held)| held.clone())
}

/// The Hub's last word on each card's speed for `target` (`org/pkg/fn@release`), however long ago: what `estimate::References` scales
/// another card's time by (cl-1004). None: it hasn't said.
pub(crate) fn speeds_now(hub: &str, target: &str) -> Option<BTreeMap<String, f64>> {
    let (path, release) = target.split_once('@')?;
    let (package, function) = path.rsplit_once('/')?;
    weighed_now(hub, package, release, function, &Models::new()).map(|weighed| weighed.speeds.clone()).filter(|speeds| !speeds.is_empty())
}

/// The Hub's speed of each card that holds a run of `target` (`org/pkg/fn@release`) on one GPU, by its card's name as `card` says it:
/// another card's time scaled by them is this one's (cl-897, cl-913). Empty: the Hub didn't say.
pub(crate) async fn speeds(api: &Arc<Api>, hub: &str, target: &str) -> BTreeMap<String, f64> {
    if let Some(known) = speeds_now(hub, target) {
        return known;
    }
    let read = Host::new(api).read_published(hub, target, &On::Machine("local".into())).await;
    let Ok(package) = read else { return BTreeMap::new() };
    let Some(function) = package.maker().ok().flatten().map(|maker| maker.function) else { return BTreeMap::new() };
    weighed(api, hub, &package, &function, Models::new()).await.map(|weighed| weighed.speeds.clone()).unwrap_or_default()
}

/// What a call of `function` with `models` in place of its own needs of a card, and where the Hub places it, kept a while. None: its
/// sizes can't be read in time.
async fn weighed(api: &Api, hub: &str, package: &Package, function: &str, models: Models) -> Option<Arc<Weighed>> {
    let key = key(hub, &package.name, &package.release, function, &models);
    if let Some((_, held)) = WEIGHED.lock().expect("weighed lock").get(&key).filter(|(at, _)| at.elapsed() < KEPT) {
        return held.clone();
    }
    let call = sizes::Call { package, function, request: None, models, lane: "", gpus: 0 };
    let read = async {
        let sized = sizes::sized(api, hub, &call).await?;
        let placement = match api.machines.hubs.reader(hub) {
            Ok(reader) => reader.place_rental(&sized.needs).await.ok(),
            Err(_) => None,
        };
        Ok::<_, api::error::Error>((sized, placement.unwrap_or_default()))
    };
    let (sized, placement) = match tokio::time::timeout(HUB_LATE, read).await.ok()? {
        Ok(read) => read,
        Err(why) => {
            tracing::debug!("{}/{function}: {}", package.name, why.message);
            WEIGHED.lock().expect("weighed lock").insert(key, (Instant::now(), None));
            return None;
        }
    };
    let lanes = placement.machines.first().map(|machine| machine.lanes.as_slice()).unwrap_or_default();
    let alone = || placement.machines.iter().filter(|machine| machine.accelerator_count <= 1);
    let weighed = Arc::new(Weighed {
        bytes: sizes::least(&sized.needs),
        lanes: sized.loads.into_iter().filter_map(|(param, model)| Some((param, lanes.get(model).filter(|lane| !lane.is_empty())?.clone()))).collect(),
        pick: placement.machines.first().map(rent_for),
        offers: alone().map(rent_for).collect(),
        speeds: (alone().filter_map(|machine| Some((card(&machine.accelerator_model), machine.speed?))))
            .fold(BTreeMap::new(), |mut speeds, (card, speed)| {
                speeds.entry(card).or_insert(speed);
                speeds
            }),
    });
    WEIGHED.lock().expect("weighed lock").insert(key, (Instant::now(), Some(weighed.clone())));
    Some(weighed)
}

fn rent_for(machine: &::api::hub::types::RentalPlacementMachine) -> RentFor {
    RentFor {
        sku: machine.name.clone(),
        gpus: machine.accelerator_count.max(1) as u32,
        card: card(&machine.accelerator_model),
        vram_gb: machine.vram_gb,
        usd_micros_per_hour: machine.price_usd_micros_per_hour,
        line: String::new(),
    }
}

/// The card to rent for `function` (as a machine's estimate names it) instead (cl-1024, Paul 11-15: "the cheapest card whose benchmark
/// is meaningfully faster"): of `offers`, the cards the Hub rents that hold it on one GPU, those its benchmarks (its release's, or its
/// source's) measured (`References::measured`, never a speed-scaled guess) that run it in under a third of `here_ms` and a minute sooner
/// (with no GPU here, `None`: any), the cheapest a render (its price times its time there); of those as cheap, the faster. And its time
/// there, ms.
fn recommended(references: &References, function: &str, size: &JobSize, runs: api::estimate::Runs, offers: &[RentFor], here_ms: Option<f64>) -> Option<(RentFor, f64)> {
    let cost = |(offer, ms): &(&RentFor, f64)| offer.usd_micros_per_hour as f64 * ms;
    (offers.iter())
        .filter_map(|offer| Some((offer, references.measured(function, &offer.card, size, runs)?.0)))
        .filter(|(_, ms)| here_ms.is_none_or(|here| here > SLOWER * ms && here - ms > LONGER_S * 1e3))
        .min_by(|a, b| cost(a).total_cmp(&cost(b)).then(a.1.total_cmp(&b.1)))
        .map(|(offer, ms)| (offer.clone(), ms))
}

/// A render's cost at `usd_micros_per_hour` for `ms`, as a person reads it: `about $0.08`, `under $0.01`.
fn per_render(usd_micros_per_hour: i64, ms: f64) -> String {
    match usd_micros_per_hour as f64 * ms / 3.6e6 / 1e6 {
        usd if usd < 0.01 => "under $0.01".into(),
        usd => format!("about ${usd:.2}"),
    }
}

/// The repository (`org/name`) a slot's choice names, as a machine names what it downloads; empty for any other choice.
fn repository(written: &str) -> String {
    match ModelRef::parse(written) {
        Ok(ModelRef::Hub { model, .. } | ModelRef::Checkpoint { model, .. }) => model.to_string(),
        _ => String::new(),
    }
}

/// The checkpoint, bytes and header of a Hub model in `lane`, else its least, by its card, kept a while. None: the Hub doesn't say.
async fn checkpoint(api: &Api, hub: &str, written: &str, lane: Option<&str>) -> Option<Lane> {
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
    api.model_tags.record_card(hub, &card);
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

/// What `function` of `package` waits for before it starts, as its machine fetches it (cl-1071, cl-1103): what it wants of its models by
/// its needs rules for `request` (`super::wants`, the walk its machine makes; none: no rule answers), each slot by its Hub card's lane
/// checkpoint with `made`'s choices and, whole, each LoRA `made` puts on it (`loras_of`, cl-1281), resolved as its machine resolves
/// them (`needs::resolved`: of the functions it may call that no rule answers, what they all read), and the bytes of the chunks its
/// components read, each object once across checkpoints (a
/// fine-tune composed of a base's parts shares them). A header that can't be read counts its checkpoint whole. A machine's estimate
/// counts the fetch of what it lacks of these (cl-816, cl-1047): exactly the call's needs less what it has. Its extras are no part of
/// it, as no call waits for them; what the Hub doesn't say in time is left out.
pub(super) async fn checkpoints(api: &Api, hub: &str, package: &super::Package, function: &str, made: &Map<String, Value>, request: Option<&Value>) -> Vec<api::machine::ModelRef> {
    let wanted = super::wanted(package, function, request).await;
    held(api, hub, package, function, made, wanted).await
}

/// Reads ahead what a quote of any request of `function` reads of the Hub (its slots' cards and headers, whatever its rules say), so
/// an edit's quote reads none (cl-1123: 44068453992's I2I edit read them on its way, 0.7 s).
pub(super) async fn read_ahead(api: &Api, hub: &str, package: &super::Package, function: &str, made: &Map<String, Value>) {
    let mut wanted = super::wants(package, function, None);
    wanted.needed.extend(wanted.either.drain(..).flatten().chain(wanted.extras.drain(..).flat_map(|(_, slots)| slots)));
    held(api, hub, package, function, made, wanted).await;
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

async fn held(api: &Api, hub: &str, package: &super::Package, function: &str, made: &Map<String, Value>, wanted: ::needs::Wants) -> Vec<api::machine::ModelRef> {
    let Ok(interface) = Interface::parse(package.document()) else { return vec![] };
    let models = on_box(made);
    let mut on_box: BTreeMap<String, String> = models.iter().map(|(param, (written, _))| (param.clone(), written.clone())).collect();
    if let Some(builtin) = package.builtin_override
        && let Some(callable) = interface.callables.iter().find(|c| c.name == function)
    {
        let mut overrides = Vec::new();
        crate::runs::apply_builtin_default_overrides(builtin, function, &callable.models, &mut overrides);
        for choice in overrides {
            if let Some(reference) = choice.reference {
                on_box.entry(choice.slot).or_insert(reference);
            }
        }
    }
    let weighed = weighed(api, hub, package, function, models).await;
    // Every slot of the package, by its path: a function's own, and those of the functions it calls.
    let slots: HashMap<&str, &Slot> = (interface.callables.iter())
        .flat_map(|callable| callable.models.iter().chain(interface.call_slots(callable)))
        .map(|slot| (slot.path.as_str(), slot))
        .collect();
    // Each slot it may wait for, by its card's checkpoint, with the slot's choice and components: the cards read together, as are the
    // headers below (cl-1123: read one after another, a package's first guess in a fresh project took up to 2.75 s, 44199938129).
    let mut asked: Vec<(&str, &Slot, &String, Option<String>, bool)> = vec![];
    for path in wanted.needed.iter().chain(wanted.either.iter().flatten()) {
        let Some(slot) = slots.get(path.as_str()).filter(|_| !asked.iter().any(|(held, ..)| *held == path.as_str())) else { continue };
        let param = slot.param.as_str();
        let Some(written) = on_box.get(param).or(slot.default.as_ref()) else { continue };
        let picked = slot.default.as_deref().map(repository) != Some(repository(written));
        let lane = weighed.as_ref().and_then(|weighed| weighed.lanes.get(param).cloned()).or_else(|| slot.lane.clone());
        asked.push((path.as_str(), *slot, written, lane, picked));
    }
    // Each LoRA the box puts on one of those slots, by its card too.
    let loras = loras_of(&interface, function, made);
    let mut stacked: Vec<&String> = asked.iter().flat_map(|(path, ..)| loras.get(*path).into_iter().flatten()).collect();
    stacked.sort_unstable();
    stacked.dedup();
    let (cards, lora_cards) = crate::stages::stage("cards", futures_util::future::join(
        futures_util::future::join_all(asked.iter().map(|(_, _, written, lane, _)| checkpoint(api, hub, written, lane.as_deref()))),
        futures_util::future::join_all(stacked.iter().map(|written| checkpoint(api, hub, written, None))),
    ))
    .await;
    let held: HashMap<&str, (Lane, String, Vec<String>, bool)> = (asked.into_iter().zip(cards))
        .filter_map(|((path, slot, written, _, picked), card)| Some((path, (card?, written.clone(), slot.fetched_components(), picked))))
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
    let headers = crate::stages::stage("headers", futures_util::future::join_all(lanes.iter().map(|(lane, _, components, _)| async move {
        match &lane.header {
            Some(header) => crate::hub::headers::wanted(api, hub, header, components).await,
            None => None,
        }
    })))
    .await;
    let mut counted: HashSet<String> = HashSet::new();
    let mut models = vec![];
    for ((lane, written, components, picked), chunks) in lanes.into_iter().zip(headers) {
        let checkpoint = lane.checkpoint.clone();
        let bytes = match chunks {
            Some(chunks) => chunks.iter().filter(|chunk| counted.insert(chunk.sha256.clone())).map(|chunk| chunk.length).sum(),
            None => lane.bytes,
        };
        models.push(api::machine::ModelRef { checkpoint, bytes, model: repository(written), reads: 0, components, lane: lane.name.clone(), picked });
    }
    models
}
