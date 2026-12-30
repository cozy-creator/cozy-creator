//! What a caller expects to send this machine (cl-967, Paul 11-12): its upcoming jobs, nearest first (`PUT /v1/upcoming`), and what
//! to have ready with no job yet (`PUT /v1/prepare`): its guesses, as a browser fetches the page a person is still typing the
//! address of (cl-1104, Paul 11-16). Each item is a request the caller predicts (cl-1123; Paul, 11-17: "the remote machine only needs
//! to worry about what it's told, what a request MAY look like, to ensure it's ready for it"), made ready by the machine's own warm
//! run of it: planned as that request's call would be (its function's needs rules on its payload, its lane for these GPUs, this
//! store), its code installed, what it needs downloaded, behind every run in the machine's lines, a prepare behind every upcoming job
//! and every run's guesses (`origin::priority`), a prepare list's items in the list's order, whichever was listed first (`place`,
//! cl-1278). A list is the caller's whole one: what it drops is canceled. Their ids are kept out
//! of every listing; their readiness shows in Status (`readiness`), their downloads as any, under these ids. A call later sent as
//! the same request (`RunSpec::predicted`, its identity the item's) is that request (`adopts`).
//!
//! A prepare item is no job (cl-1104): it never holds a rental or starts its idle clock again (`journal::Invocation::background`),
//! its download ends for a run's need that has to make room (`make_way`), and
//! what only it brought is the first the store drops (`brought`). A guess that changes is a set difference over the store's objects
//! (Paul: "I switch to another checkpoint, then cancel the parts of that download which are not needed, and start downloading the
//! new checkpoint instead"): a dropped item's run goes on until what replaced it is in the download line (`lined`), where an object
//! two want is one download, so what both read never stops; then it ends, and what only it wanted with it. What landed stays.
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Condvar, LazyLock, Mutex, MutexGuard, PoisonError, Weak,
    },
    time::{Duration, Instant},
};

use api::{error::Error, machine as v1};

use crate::{
    access::{Fetch, Needs},
    api::auth::VerifiedActor,
    execution::RunName,
    origin::priority,
    runs::Runs,
    stop::Stop,
};

/// The prefixes of the ids an upcoming job's and a prepare item's runs take.
pub(crate) const UPCOMING: &str = "cozy:upcoming:";
pub(crate) const PREPARE: &str = "cozy:prepare:";

/// A caller and a list's prefix.
type List = (String, &'static str);

/// Each caller's latest lists' run ids: what its Status says of them.
static LISTED: LazyLock<Mutex<HashMap<List, Vec<String>>>> = LazyLock::new(Mutex::default);

/// Items a list dropped whose runs go on until those that replaced them are in the download line or ended (`lined`).
static HANDED: LazyLock<Mutex<Vec<Handed>>> = LazyLock::new(Mutex::default);

struct Handed {
    /// Which `put` it is.
    put: u64,
    actor: VerifiedActor,
    dropped: Vec<String>,
    /// The items new with the list that dropped them, not yet in line.
    waiting: Vec<String>,
    vault_scope: Option<String>,
    private: Option<v1::LocalPrivateStorage>,
}

/// The listed items whose runs have what they read in the download line (`lined`): a dropped one that isn't holds nothing a
/// replacement could share there yet, so it ends at once (cl-1281: a swapped LoRA's item, still fetching its LoRA while it planned,
/// went on 16.5 s until its replacement's own LoRA had landed, and its 1.83 GB landed for nothing, 44394166400).
static LINED: LazyLock<Mutex<std::collections::HashSet<String>>> = LazyLock::new(Mutex::default);

/// The guesses downloading now, each with its run's stop (`downloading`).
static DOWNLOADING: LazyLock<(Mutex<Vec<(u64, Stop)>>, Condvar)> = LazyLock::new(Default::default);

/// How long a run's need waits for the guesses it ended to let go of what they held.
const LET_GO: Duration = Duration::from_secs(5);

/// What each prepare item's run needs here, by its caller's id (`needs`): what its Status weighs it by once it ended (`standing`).
static NEEDS: LazyLock<Mutex<HashMap<String, Vec<crate::journal::FunctionRead>>>> = LazyLock::new(Mutex::default);

/// Each listed item's request, by its run's id: its identity as a call of it would have it (`runs::identity`).
static PREDICTED: LazyLock<Mutex<HashMap<String, String>>> = LazyLock::new(Mutex::default);

/// What each listed item's identity is of (`runs::identity_value`), by its run's id: to say what a call naming it differs in.
static IDENTIFIED: LazyLock<Mutex<HashMap<String, serde_json::Value>>> = LazyLock::new(Mutex::default);

/// Items the lists dropped, and when: a render of one is sent as its list drops it (the render takes its box's draft seed, so the box
/// is guessed anew), and may reach this machine after the list does. Its request is kept `ADOPTABLE` for that call to adopt.
static DROPPED: LazyLock<Mutex<HashMap<String, Instant>>> = LazyLock::new(Mutex::default);

/// What one start of a machine keeps of its callers' lists in memory, beside this module's.
#[derive(Default)]
pub(crate) struct Lists {
    /// The listed items, by their run's id.
    items: Mutex<HashMap<String, Listed>>,
    /// What planning these read, by whose it is (`Listed::shares`) and its name, and when (`plans::named`).
    names: Mutex<HashMap<(Shares, String), (String, i64)>>,
    /// What their functions read, by function and checkpoint (`Journal::function_reads`).
    reads: Mutex<BTreeMap<(String, String), crate::journal::FunctionRead>>,
}

/// The items that use each other's answers: those of a space that are `connected`, or those that aren't.
type Shares = (Option<String>, bool);

#[derive(Clone)]
struct Listed {
    actor: VerifiedActor,
    space: Option<String>,
    /// It's kept only while its caller lists it and follows this machine (`v1::Predicted::connected`): once that's over, its run ends.
    connected: bool,
    /// `v1::Predicted::soon`.
    soon: bool,
}

impl Listed {
    fn shares(&self) -> Shares { (self.space.clone(), self.connected) }
}

impl Lists {
    /// Whether what run `id`'s function reads is noted nowhere: an item's that is kept only while its caller is connected, or that no
    /// list has any more.
    pub(crate) fn unwritten(&self, id: &str) -> bool {
        hidden(id) && lock(&self.items).get(id).is_none_or(|item| item.connected)
    }

    /// Whether what `id` is of is read into RAM on a shared computer too.
    pub(crate) fn soon(&self, id: &str) -> bool { lock(&self.items).get(id).is_some_and(|item| item.soon) }

    pub(crate) fn named(&self, id: &str, name: &str) -> Option<(String, i64)> {
        let shares = lock(&self.items).get(id)?.shares();
        lock(&self.names).get(&(shares, name.to_owned())).cloned()
    }

    pub(crate) fn keep_named(&self, id: &str, name: &str, named: &str) {
        let items = lock(&self.items);
        let Some(item) = items.get(id) else { return };
        lock(&self.names).insert((item.shares(), name.to_owned()), (named.to_owned(), crate::machine::lifecycle::now_ms()));
    }

    pub(crate) fn record_reads(&self, function: &str, reads: &[crate::journal::FunctionRead]) {
        lock(&self.reads).extend(reads.iter().map(|read| ((function.to_owned(), read.checkpoint.clone()), read.clone())));
    }

    /// A run has written what `function` `reads`, with what these read in it (`Runs::record_reads`).
    pub(crate) fn wrote_reads(&self, function: &str, reads: &[crate::journal::FunctionRead]) {
        let mut held = lock(&self.reads);
        for read in reads { held.remove(&(function.to_owned(), read.checkpoint.clone())); }
    }

    /// How many of the Hub's answers are held for `connected` items, or for the others.
    #[cfg(test)]
    pub(crate) fn answers(&self, connected: bool) -> usize {
        lock(&self.names).keys().filter(|((_, of), _)| *of == connected).count()
    }

    /// `written`, and what these read.
    pub(crate) fn with_reads(&self, written: Vec<(String, crate::journal::FunctionRead)>) -> Vec<(String, crate::journal::FunctionRead)> {
        let mut all: BTreeMap<(String, String), _> = written.into_iter().map(|(function, read)| ((function, read.checkpoint.clone()), read)).collect();
        all.extend(lock(&self.reads).clone());
        all.into_iter().map(|((function, _), read)| (function, read)).collect()
    }
}

/// Held by the one list being admitted (`admit`).
static ADMITTING: Mutex<()> = Mutex::new(());

/// How long a dropped item's request may still be adopted.
const ADOPTABLE: Duration = Duration::from_secs(120);

/// Each listed item's extras still coming once its needs landed (`extras`), by its run's id: a list that drops it ends them.
static EXTRAS: LazyLock<Mutex<HashMap<String, (RunName, Stop)>>> = LazyLock::new(Mutex::default);

/// Each prepare item's place in the download line, by its run's id (`origin::priority::prepare`): the smaller goes first, and a
/// list's items stand in the list's order (`placed`). By its run's acceptance, an edited box's new item went behind every box
/// guessed before it, and its Render waited 100 s for 11 GB not yet begun (cl-1278, pod-session 44338350009).
static PLACES: LazyLock<Mutex<HashMap<String, u64>>> = LazyLock::new(Mutex::default);

/// What each prepare item's run has in the download line, by its run's id (`lines`): each fetch and what it lined, to line again
/// where a list moves the item ahead (`again`).
static FETCHES: LazyLock<Mutex<HashMap<String, Vec<(Weak<Fetch>, Needs)>>>> = LazyLock::new(Mutex::default);

/// Prepare item `id`'s place in the download line; the last, for one no list names.
pub(crate) fn place(id: &str) -> u64 {
    lock(&PLACES).get(id).copied().unwrap_or(priority::LAST)
}

/// Run `caller` is about to line `reads` under `fetch` (`Fetch::lined`): kept for a prepare item, whose place may move.
pub(crate) fn lines(caller: &str, fetch: &Arc<Fetch>, reads: &Needs) {
    if guess(caller) {
        lock(&FETCHES).entry(caller.to_owned()).or_default().push((Arc::downgrade(fetch), reads.clone()));
    }
}

/// A prepare list's items (`ids`, in its order) placed in the download line; those whose place it changed. The downloader moves an
/// object ahead and never back (`tensorfs::fetch`: wanted twice, it takes the more urgent order), so the list is placed from its
/// last item up: each stays where it is while that is ahead of the one after it, else goes one ahead of that one.
fn placed(ids: &[String]) -> Vec<String> {
    let mut places = lock(&PLACES);
    let (mut next, mut moved) = (priority::LAST + 1, vec![]);
    for id in ids.iter().rev() {
        let at = places.get(id).copied().filter(|at| *at < next).unwrap_or(next.saturating_sub(1));
        if places.insert(id.clone(), at) != Some(at) {
            moved.push(id.clone());
        }
        next = at;
    }
    moved
}

/// Prepare item `id` moved ahead in the download line: what its run lined is lined at its new place too, each object taking the
/// more urgent of its orders, so nothing of it stops or starts again. One whose run lined nothing yet lines there when it does.
fn again(runs: &Runs, actor: VerifiedActor, id: &str) {
    let lined: Vec<(Arc<Fetch>, Needs)> = (lock(&FETCHES).get(id).into_iter().flatten()).filter_map(|(fetch, reads)| Some((fetch.upgrade()?, reads.clone()))).collect();
    if lined.is_empty() {
        return;
    }
    let free = crate::reclaim::for_models(runs.publisher.store()).map_or(0, |disk| disk.free());
    let at = place(id);
    for (fetch, reads) in lined {
        let wanted = fetch.lined(&reads, &|rank| priority::prepare(at, false, rank), &|rank| priority::prepare(at, true, rank), free);
        if let Err(error) = wanted.and_then(|lined| fetch.hint(lined, None)) {
            tracing::warn!("{} wasn't moved ahead in the download line: {error}", item(runs, actor, id));
        }
    }
    tracing::info!("{} moved ahead in the download line", item(runs, actor, id));
}

/// Each list's newest put, by caller and list (`put`): an older one its admission hasn't reached is never admitted.
static PUTS: LazyLock<Mutex<HashMap<List, u64>>> = LazyLock::new(Mutex::default);

/// Listed items not yet admitted, by their run's id, and why its admission refused one (`admit`): their Status until their runs say.
static PLANNING: LazyLock<Mutex<HashMap<String, Option<String>>>> = LazyLock::new(Mutex::default);

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The run ids of `actor`'s latest lists.
pub(crate) fn listed(actor: &str) -> Vec<String> {
    let listed = lock(&LISTED);
    listed.iter().filter(|((owner, _), _)| owner == actor).flat_map(|(_, ids)| ids.clone()).collect()
}

/// Where `actor`'s item `id` stands among its lists: upcoming jobs before guesses, each list in its order. None: no list names it.
pub(crate) fn rank(actor: &str, id: &str) -> Option<(usize, usize)> {
    let listed = lock(&LISTED);
    [UPCOMING, PREPARE].into_iter().enumerate()
        .find_map(|(class, prefix)| Some((class, listed.get(&(actor.to_owned(), prefix))?.iter().position(|listed| listed == id)?)))
}

/// Whether a run `actor` sends naming list item `key` (`RunSpec::predicted`, cl-1123) is the request that item predicted, its identity
/// (`digest`) the item's, as the log says it. One that isn't: the fields of what it is (`asked`) that differ, by name, the payload's by
/// its own (no value is said), so the two can be made one.
pub(crate) fn adopts(runs: &Runs, actor: VerifiedActor, key: &str, digest: &str, asked: Option<serde_json::Value>) -> String {
    let predicted = [UPCOMING, PREPARE].iter().map(|prefix| format!("{prefix}{key}")).find_map(|id| lock(&PREDICTED).get(&id).cloned().map(|held| (id, held)));
    let Some((id, predicted)) = predicted else { return "names a predicted request that no list holds now".to_owned() };
    let item = item(runs, actor, &id);
    if !predicted.is_empty() && predicted == digest {
        return format!("is the request {item} predicted, and takes what it made ready");
    }
    let held = lock(&IDENTIFIED).get(&id).cloned();
    let fields = match (held.as_ref().and_then(serde_json::Value::as_object), asked.as_ref().and_then(serde_json::Value::as_object)) {
        (Some(held), Some(sent)) => differing(held, sent),
        _ => return format!("names {item}, but isn't the request it predicted"),
    };
    format!("names {item}, but isn't the request it predicted: {fields:?} differ")
}

fn differing(held: &serde_json::Map<String, serde_json::Value>, sent: &serde_json::Map<String, serde_json::Value>) -> Vec<String> {
    let keys = |a: &serde_json::Map<String, serde_json::Value>, b: &serde_json::Map<String, serde_json::Value>| -> std::collections::BTreeSet<String> {
        a.keys().chain(b.keys()).cloned().collect()
    };
    let mut fields = vec![];
    for name in keys(held, sent).into_iter().filter(|name| held.get(name) != sent.get(name)) {
        match (held.get(&name).and_then(serde_json::Value::as_object), sent.get(&name).and_then(serde_json::Value::as_object)) {
            (Some(a), Some(b)) if name == "payload" => {
                fields.extend(keys(a, b).into_iter().filter(|field| a.get(field) != b.get(field)).map(|field| format!("payload.{field}")));
            }
            _ => fields.push(name),
        }
    }
    fields
}

/// `actor`'s list item `id` as the log names it: by its run's number here, or, without a run, by nothing. Its id is made from its request.
fn item(runs: &Runs, actor: VerifiedActor, id: &str) -> String {
    let run = runs.service.engine.get_public(Some(&crate::runs::actor_id(actor)), id);
    run.map_or_else(|_| "a list item".to_owned(), |run| format!("list item {}", run.id))
}

/// Run `caller`'s needs (Y) landed (`Runs::download`): a list item is `ready` from here, its extras (Z) still coming behind
/// (cl-1123). Its run returns now, and its load is registered as it does (`gpu_service::Pool::predict`, from `Runs::prepare`).
pub(crate) fn landed(caller: &RunName) {
    if hidden(caller.sent_as()) {
        tracing::info!("run {caller}: what it needs is here");
    }
}

/// What ends run `caller`'s extras once its needs landed: for a list item, its list dropping it; for any other run, nothing but their
/// landing or a need that has to make room.
pub(crate) fn extras(caller: &RunName) -> Stop {
    let stop = Stop::default();
    if hidden(caller.sent_as()) {
        lock(&EXTRAS).insert(caller.sent_as().to_owned(), (caller.clone(), stop.clone()));
    }
    stop
}

/// No list is admitted while this is held.
#[cfg(test)]
pub(crate) fn admits_none() -> std::sync::MutexGuard<'static, ()> {
    lock(&ADMITTING)
}

/// `actor`'s prepare list, as if put.
#[cfg(test)]
pub(crate) fn lists(actor: &str, ids: &[&str]) {
    lock(&LISTED).insert((actor.to_owned(), PREPARE), ids.iter().map(|id| (*id).to_owned()).collect());
}

/// Whether list item `id`'s request is held here.
#[cfg(test)]
pub(crate) fn remembers(id: &str) -> bool {
    lock(&PREDICTED).contains_key(id) || lock(&IDENTIFIED).contains_key(id)
}

/// A run of a list item's (an upcoming job's, a guess's): one the machine makes ready, and loads (cl-1123); never listed.
pub(crate) fn hidden(id: &str) -> bool {
    id.starts_with(UPCOMING) || id.starts_with(PREPARE)
}

/// A run of a prepare list's, by its caller's id: a guess, no job.
pub(crate) fn guess(id: &str) -> bool {
    id.starts_with(PREPARE)
}

/// The code and words of a guess that stops where it would download a model.
pub(crate) const COMES_WITH_RENDER: &str = "comes_with_render";
pub(crate) const COMES_WITH_RENDER_SAID: &str = "Its models download with its render.";

/// Whether `caller` may only read models that are here: a guess on a person's own computer, whose disk fills only with what that person
/// asked for (cl-1762); and where they're asked first, what is made ready for a render too, as its yes comes with the render.
pub(crate) fn only_held(store: &crate::storage::Store, caller: &str) -> bool {
    guess(caller) && store.models_leave() > 0 || hidden(caller) && crate::reclaim::asks_first(store)
}

/// A list put, answered at once (cl-1123: 44082666492's took 1.27 s, most of an edit's way to its first byte): what it names and drops
/// is noted now, and its items are admitted behind the answer (`admit`), `planning` in Status until they are.
pub(crate) fn put(
    runs: &Arc<Runs>,
    actor: VerifiedActor,
    prefix: &'static str,
    items: Vec<v1::Predicted>,
    admission: crate::machine::lifecycle::Admission,
) -> Result<(), Error> {
    let (mut identities, mut values, mut marked) = (vec![], vec![], vec![]);
    let requests: Vec<v1::RunRequest> = (items.into_iter())
        .map(|v1::Predicted { key, spec, interface: _, connected: while_connected, soon }| {
            let id = format!("{prefix}{key}");
            marked.push((id.clone(), Listed { actor, space: crate::sealed_vault::current_scope(), connected: while_connected, soon }));
            identities.push((id.clone(), crate::runs::identity(spec.clone()).unwrap_or_default()));
            values.extend(crate::runs::identity_value(spec.clone()).map(|value| (id.clone(), value)));
            // Its Hub's transport for TensorFS too, as a run's spec carries it.
            let tensorfs = spec.tensorfs.clone().or_else(|| {
                (spec.hub.as_ref().filter(|hub| !hub.origin.is_empty()))
                    .map(|hub| v1::TensorFSOptions { endpoint: hub.origin.clone(), ca_der: hub.ca_der.clone(), ..Default::default() })
            });
            // The request, made ready and never run: its payload kept, which its function's rules read as its call's; its files are
            // its call's to bring, as nothing here reads them.
            let spec = v1::RunSpec { kind: v1::RunKind::Warm, inputs: vec![], predicted: None, tensorfs, ..spec };
            v1::RunRequest { id, spec }
        })
        .collect();
    let ids: Vec<String> = requests.iter().map(|request| request.id.clone()).collect();
    let list = (crate::runs::actor_id(actor), prefix);
    {
        // In one step for `unfollowed` and `unlisted`.
        let mut items = lock(&runs.service.engine.lists.items);
        lock(&LISTED).insert(list.clone(), ids.clone());
        items.extend(marked.iter().cloned());
        lock(&PREDICTED).extend(identities);
        lock(&IDENTIFIED).extend(values);
    }
    // A prepare list's order is its items' order in the download line (cl-1278).
    let moved = if prefix == PREPARE { placed(&ids) } else { vec![] };
    unlisted(runs, &list.0);
    {
        let mut planning = lock(&PLANNING);
        for id in &ids {
            planning.entry(id.clone()).or_insert(None);
        }
    }
    let put = {
        let mut puts = lock(&PUTS);
        let put = puts.entry(list.clone()).or_default();
        *put += 1;
        *put
    };
    let runs = runs.clone();
    let vault_scope = crate::sealed_vault::current_scope();
    let private = crate::private_io::current();
    std::thread::Builder::new()
        .name(format!("list-{}", prefix.trim_end_matches(':').rsplit(':').next().unwrap_or(prefix)))
        .spawn(move || {
            crate::sealed_vault::within_optional_scope(vault_scope, || {
                crate::private_io::within(private, || {
                    admit(&runs, actor, list, put, requests, ids, marked, moved, admission);
                    unfollowed(&runs);
                })
            })
        })
        .map_err(|error| Error::internal("list_unadmitted", error.to_string()))?;
    Ok(())
}

/// `actor`'s lists changed: what no list names any more loads no more (cl-1123), and is weighed and kept no more.
fn unlisted(runs: &Runs, actor: &str) {
    if let Some(pool) = runs.service.pool() {
        pool.unlist(actor);
    }
    // What no list names now is adoptable a while yet (`DROPPED`).
    let named: Vec<String> = {
        let items = lock(&runs.service.engine.lists.items);
        let named = lock(&LISTED).values().flatten().cloned().collect::<Vec<_>>();
        let (mut dropped, mut predicted, now) = (lock(&DROPPED), lock(&PREDICTED), Instant::now());
        for id in predicted.keys().filter(|id| !named.contains(id) && !items.get(*id).is_some_and(|item| item.connected)) {
            dropped.entry(id.clone()).or_insert(now);
        }
        dropped.retain(|id, at| !named.contains(id) && at.elapsed() < ADOPTABLE);
        predicted.retain(|id, _| named.contains(id) || dropped.contains_key(id));
        lock(&IDENTIFIED).retain(|id, _| named.contains(id) || dropped.contains_key(id));
        named
    };
    lock(&NEEDS).retain(|id, _| named.contains(id));
    lock(&PLACES).retain(|id, _| named.contains(id));
    lock(&FETCHES).retain(|id, lined| {
        lined.retain(|(fetch, _)| fetch.strong_count() > 0);
        named.contains(id)
    });
    lock(&EXTRAS).retain(|id, (run, stop)| {
        let named = named.contains(id);
        if !named {
            stop.cancel();
            tracing::info!("list item {run} dropped: its extras stop downloading");
        }
        named
    });
    lock(&PLANNING).retain(|id, _| named.contains(id));
    // The models it was made ready with may go for others now.
    crate::reclaim::ask_reclaimable();
}

/// The items kept only while their caller follows this machine go once it doesn't: off their lists, and what prepares one stops.
pub(crate) fn unfollowed(runs: &Runs) {
    let vault = runs.service.engine.sealed_vault();
    let (mut gone, mut ends, mut off) = (HashMap::<String, Vec<String>>::new(), vec![], 0);
    {
        let items = lock(&runs.service.engine.lists.items);
        for (id, item) in items.iter().filter(|(_, item)| item.connected) {
            let actor = crate::runs::actor_id(item.actor);
            if vault.is_some_and(|vault| !vault.follows(&actor)) {
                gone.entry(actor).or_default().push(id.clone());
                ends.push((id.clone(), item.actor, item.space.clone()));
            }
        }
        for ((actor, _), listed) in lock(&LISTED).iter_mut() {
            off += listed.len();
            listed.retain(|id| gone.get(actor).is_none_or(|ids| !ids.contains(id)));
            off -= listed.len();
        }
    }
    for (actor, ids) in &gone {
        lock(&HANDED).iter_mut().for_each(|handed| handed.dropped.retain(|id| !ids.contains(id)));
        unlisted(runs, actor);
    }
    if off > 0 {
        tracing::info!("{off} list items dropped: their computers are gone");
    }
    for (id, actor, vault_scope) in ends {
        crate::sealed_vault::within_optional_scope(vault_scope, || {
            if going(runs, actor).contains(&id) {
                if let Err(error) = runs.cancel(actor, &id) {
                    tracing::warn!("a list item nobody waits for wasn't canceled: {}", error.code);
                }
            }
        });
    }
    forget(runs);
}

/// `actor`'s items in this space whose runs haven't ended.
pub(crate) fn going(runs: &Runs, actor: VerifiedActor) -> Vec<String> {
    let (actor, scope) = (crate::runs::actor_id(actor), crate::sealed_vault::current_scope());
    let items = runs.service.engine.items().into_iter();
    items.filter(|item| !item.over && item.actor == actor && item.run.scope == scope).map(|item| item.id).collect()
}

/// Items on no list any more whose runs have ended are forgotten.
fn forget(runs: &Runs) {
    let engine = &runs.service.engine;
    // One listed again meanwhile isn't forgotten: `put` waits for these.
    let mut items = lock(&engine.lists.items);
    let listed = lock(&LISTED);
    let mut kept: HashSet<(String, String)> = listed.iter().flat_map(|((actor, _), ids)| ids.iter().map(|id| (actor.clone(), id.clone()))).collect();
    kept.extend(lock(&HANDED).iter().flat_map(|handed| {
        let actor = crate::runs::actor_id(handed.actor);
        handed.dropped.iter().map(move |id| (actor.clone(), id.clone())).collect::<Vec<_>>()
    }));
    for item in engine.items() {
        let named = (item.actor, item.id);
        if !(item.over && !kept.contains(&named) && engine.forget_item(&item.run)) {
            kept.insert(named);
        }
    }
    // One being admitted has its mark before it has a run; its list comes here once it's through.
    if ADMITTING.try_lock().is_ok() {
        items.retain(|id, item| kept.contains(&(crate::runs::actor_id(item.actor), id.clone())));
        lock(&engine.lists.names).retain(|(shares, _), _| items.values().any(|item| item.shares() == *shares));
    }
}

/// List put `put`'s items admitted, one put at a time, unless a newer put of its list came since (which admits its own, and drops
/// what this one would have). Its admission holds the machine's release meanwhile. Those it `moved` in the download line are
/// lined where they stand now first, whatever came since.
#[allow(clippy::too_many_arguments)]
fn admit(runs: &Arc<Runs>, actor: VerifiedActor, list: List, put: u64, requests: Vec<v1::RunRequest>, ids: Vec<String>, marked: Vec<(String, Listed)>, moved: Vec<String>, admission: crate::machine::lifecycle::Admission) {
    let _one = lock(&ADMITTING);
    // `forget` may have taken them since.
    lock(&runs.service.engine.lists.items).extend(marked);
    moved.iter().for_each(|id| again(runs, actor, id));
    if lock(&PUTS).get(&list) != Some(&put) {
        return;
    }
    let began = std::time::Instant::now();
    let prefix = list.1;
    let dropped = going(runs, actor).into_iter().filter(|id| id.starts_with(prefix) && !ids.contains(id));
    // One not in line yet ends now; the rest wait for what replaced them (`settle`).
    let (dropped, unlined): (Vec<String>, Vec<String>) = {
        let lined = lock(&LINED);
        dropped.partition(|id| lined.contains(id))
    };
    for id in &unlined {
        match runs.cancel(actor, id) {
            Ok(run) => tracing::info!("list item {} dropped before it was in line: its run ends, and what it was fetching stops", run.number),
            Err(error) => tracing::warn!("{}, dropped, wasn't canceled: {}", item(runs, actor, id), error.code),
        }
    }
    // Noted before any is admitted: one in line at once is heard.
    static HANDOVERS: AtomicU64 = AtomicU64::new(0);
    let handover = HANDOVERS.fetch_add(1, Ordering::Relaxed);
    lock(&HANDED).push(Handed {
        put: handover,
        actor,
        dropped,
        waiting: ids.clone(),
        vault_scope: crate::sealed_vault::current_scope(),
        private: crate::private_io::current(),
    });
    let specs: Vec<v1::RunSpec> = requests.iter().map(|request| request.spec.clone()).collect();
    let admitted = runs.accept(actor, requests);
    drop(admission);
    // Only an item new now takes over what a dropped one fetched: any other is in line already, or never will be.
    let new: Vec<&String> = match &admitted {
        Ok(admitted) => ids.iter().zip(admitted).filter(|(_, admitted)| matches!(admitted, Ok((true, _)))).map(|(id, _)| id).collect(),
        Err(_) => vec![],
    };
    settle(runs, |handed| {
        if let Some(handed) = handed.iter_mut().find(|handed| handed.put == handover) {
            handed.waiting.retain(|id| new.contains(&id));
        }
    });
    // An item whose run made it ready before (before a restart, or before its list last named it) is planned again, so the
    // machine loads it as one sent now (cl-1123).
    if let (Ok(admitted), Some(pool)) = (&admitted, runs.service.pool()) {
        let signer = crate::runs::actor_id(actor);
        for ((id, spec), admitted) in ids.iter().zip(specs).zip(admitted) {
            if let Ok((false, state)) = admitted {
                if state.state == "succeeded" && pool.plans_again(&signer, id, runs.service.engine.lists.soon(id)) {
                    runs.replan(actor, state.number.to_string(), spec);
                }
            }
        }
    }
    let mut planning = lock(&PLANNING);
    let refused = |planning: &mut HashMap<String, Option<String>>, id: &String, error: &Error| {
        tracing::warn!("a list item won't be ready ahead: {}", error.code);
        if let Some(held) = planning.get_mut(id) {
            *held = Some(error.message.clone());
        }
    };
    match admitted {
        Ok(admitted) => {
            for (id, admitted) in ids.iter().zip(admitted) {
                match admitted {
                    Ok(_) => drop(planning.remove(id)),
                    Err(error) => refused(&mut *planning, id, &error),
                }
            }
        }
        Err(error) => ids.iter().for_each(|id| refused(&mut *planning, id, &error)),
    }
    drop(planning);
    tracing::info!("{prefix} list: {} items admitted in {} ms", ids.len(), began.elapsed().as_millis());
}

/// To `states` (the runs of `listed`), each listed item not yet admitted, `planning`; one its admission refused, failed and why.
pub(crate) fn planning(listed: &[String], states: &mut Vec<v1::RunState>) {
    let planning = lock(&PLANNING);
    let unrun: Vec<&String> = listed.iter().filter(|id| !states.iter().any(|state| &state.id == *id)).collect();
    for id in unrun {
        let Some(refused) = planning.get(id) else { continue };
        let (state, stage) = match refused {
            Some(_) => ("failed", "refused"),
            None => ("queued", "planning"),
        };
        let readiness = v1::Readiness { stage: stage.to_owned(), reason: refused.clone().unwrap_or_default(), ..Default::default() };
        states.push(v1::RunState { id: id.clone(), state: state.to_owned(), readiness: Some(readiness), ..Default::default() });
    }
}

/// The run its caller names `id` has what it reads in the download line, or ended: what a list dropped for it and its like ends now.
pub(crate) fn lined(runs: &Runs, id: &str) {
    if hidden(id) {
        lock(&LINED).insert(id.to_owned());
        settle(runs, |handed| handed.iter_mut().for_each(|handed| handed.waiting.retain(|waiting| waiting != id)));
    }
}

/// The run its caller names `id` ended (made ready, failed or canceled): it holds nothing in the download line now (`LINED`), and what
/// a list dropped for it ends.
pub(crate) fn ended(runs: &Runs, id: &str) {
    if hidden(id) {
        lock(&LINED).remove(id);
        settle(runs, |handed| handed.iter_mut().for_each(|handed| handed.waiting.retain(|waiting| waiting != id)));
        forget(runs);
    }
}

/// `change` made to what is handed over, then each handover nothing new is still to line for ends what it dropped.
fn settle(runs: &Runs, change: impl FnOnce(&mut Vec<Handed>)) {
    let done: Vec<Handed> = {
        let mut handed = lock(&HANDED);
        change(&mut handed);
        let (done, waiting): (Vec<Handed>, Vec<Handed>) = std::mem::take(&mut *handed).into_iter().partition(|handed| handed.waiting.is_empty());
        *handed = waiting;
        done
    };
    for Handed { actor, dropped, vault_scope, private, .. } in done.into_iter().filter(|handed| !handed.dropped.is_empty()) {
        crate::sealed_vault::within_optional_scope(vault_scope, || {
            crate::private_io::within(private, || {
                // One that ended meanwhile is left as it ended.
                let live = going(runs, actor);
                for id in &dropped {
                    lock(&LINED).remove(id);
                    if !live.contains(id) {
                        tracing::info!("{} dropped: its run had ended", item(runs, actor, id));
                        continue;
                    }
                    match runs.cancel(actor, id) {
                        Ok(run) => tracing::info!("list item {} dropped: its run ends, and what only it wanted stops downloading", run.number),
                        Err(error) => tracing::warn!("{}, dropped, wasn't canceled: {}", item(runs, actor, id), error.code),
                    }
                }
            })
        });
    }
}

/// A guess's download, for as long as this is held: a run's need that has to make room ends it (`make_way`).
pub(crate) struct Downloading(u64);

/// The guess whose run `stop` ends downloads now.
pub(crate) fn downloading(stop: &Stop) -> Downloading {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    lock(&DOWNLOADING.0).push((id, stop.clone()));
    Downloading(id)
}

impl Drop for Downloading {
    fn drop(&mut self) {
        lock(&DOWNLOADING.0).retain(|(id, _)| *id != self.0);
        DOWNLOADING.1.notify_all();
    }
}

/// A run's need has to make room: every guess downloading ends, and this returns once each has let go of the checkpoints it held
/// (or `LET_GO` passed), so the store may drop what they brought. A guess never keeps a run's bytes off the disk.
pub(crate) fn make_way() {
    let downloading = lock(&DOWNLOADING.0);
    let ended: Vec<u64> = downloading.iter().map(|(id, _)| *id).collect();
    if ended.is_empty() {
        return;
    }
    let stops: Vec<Stop> = downloading.iter().map(|(_, stop)| stop.clone()).collect();
    drop(downloading);
    stops.iter().for_each(Stop::cancel);
    tracing::info!("{} guesses' downloads ended for a run that needs their room", stops.len());
    let held = |downloading: &mut Vec<(u64, Stop)>| downloading.iter().any(|(id, _)| ended.contains(id));
    drop(DOWNLOADING.1.wait_timeout_while(lock(&DOWNLOADING.0), LET_GO, held).unwrap_or_else(PoisonError::into_inner));
}

/// Run `caller` lines what it needs (`needed`): for a prepare item, what its Status weighs it by (`standing`).
pub(crate) fn needs(store: &crate::storage::Store, caller: &str, needed: &crate::access::Selected) {
    if guess(caller) {
        let reads = crate::access::reads(store, needed);
        lock(&NEEDS).insert(caller.to_owned(), reads);
    }
}

/// The list items' runs `states` as their caller's Status says them. A prepare item whose run succeeded, was ended for a run's room
/// (`make_way`) or failed for want of room on the disk, but lacks some of what it needs here now, is `evicted` (cl-1104): no longer
/// ready, and sent again under a new key its machine fetches it anew. So is one that would have to download on a person's own computer,
/// which waits for its render (`only_held`). `waiting` says why not yet: a run here goes first (`busy`), or
/// what it lacks doesn't fit on the disk past its reserve, as a guess never makes room. Empty: it may come again now. One that failed
/// keeps its `reason`, and its caller counts each try.
pub(crate) fn standing(store: &crate::storage::Store, busy: bool, mut states: Vec<v1::RunState>) -> Vec<v1::RunState> {
    // Read off the lock: what a list put or a guess's planning takes waits on no disk (cl-1202).
    let needs = lock(&NEEDS).clone();
    let free = || crate::reclaim::for_models(store).map_or(u64::MAX, |disk| disk.free());
    let lost = |state: &v1::RunState| match state.state.as_str() {
        "succeeded" | "canceled" => true,
        "failed" => state.reason.as_ref().is_some_and(|reason| [COMES_WITH_RENDER, "machine_disk_full"].contains(&reason.code.as_str())),
        _ => false,
    };
    for state in states.iter_mut().filter(|state| (guess(&state.id) || only_held(store, &state.id)) && lost(state)) {
        let missing = needs.get(&state.id).map(|reads| reads.iter().map(|read| crate::access::missing(store, read)).sum::<u64>());
        if only_held(store, &state.id) {
            let refused = state.reason.as_ref().is_some_and(|reason| reason.code == COMES_WITH_RENDER);
            state.waiting = match missing {
                Some(0) if refused => String::new(),
                Some(0) => continue,
                // What its plan reads first isn't among its needs yet: a LoRA, or a model of a provider's.
                None if !refused => continue,
                _ => v1::ITS_RENDER.to_owned(),
            };
            (state.state, state.reason) = ("evicted".to_owned(), None);
            continue;
        }
        let Some(missing) = missing else { continue };
        if missing == 0 {
            continue;
        }
        state.waiting = match (busy, free()) {
            (true, _) => "the runs here go first".to_owned(),
            (false, free) if missing > free => format!("room on the disk for {}", crate::reclaim::size(missing)),
            _ => String::new(),
        };
        state.state = "evicted".to_owned();
    }
    states
}

/// The items `states` as their caller `actor` reads them: one whose run made it ready (its weights here) says how far the load
/// step took it (`gpu_service::Pool::readiness`, cl-1123).
pub(crate) fn readiness(pool: Option<&crate::gpu_service::Pool>, actor: &str, mut states: Vec<v1::RunState>) -> Vec<v1::RunState> {
    for state in states.iter_mut().filter(|state| state.state == "succeeded") {
        state.readiness = pool.and_then(|pool| pool.readiness(actor, &state.id));
    }
    states
}

/// Each list item's readiness up to `ready` (cl-1123), from its run's state (`standing`) and what `activity` lists under its id:
/// `planning` until its request is planned (`planning` before it is admitted), `installing` while its code installs, `downloading`
/// while what it needs comes (bytes), `ready` once its run made it ready, `evicted` once that went. One the load step says more of
/// keeps that; one that failed or was canceled says so in its state.
pub(crate) fn progress(states: &mut [v1::RunState], activity: &[v1::Operation]) {
    let planned = lock(&NEEDS);
    for state in states.iter_mut().filter(|state| state.readiness.is_none()) {
        let id = state.id.clone();
        let under = |kind: &str| activity.iter().filter(|op| op.kind == kind && op.runs.iter().any(|run| *run == id)).collect::<Vec<&v1::Operation>>();
        let downloads = under("download");
        let (stage, done, total) = match state.state.as_str() {
            "succeeded" => ("ready", 0, 0),
            "evicted" => ("evicted", 0, 0),
            "failed" | "canceled" => continue,
            _ if !downloads.is_empty() => ("downloading", downloads.iter().map(|op| op.bytes_done).sum(), downloads.iter().map(|op| op.bytes_total).sum()),
            _ if !under("install").is_empty() => ("installing", 0, 0),
            _ if !planned.contains_key(&id) => ("planning", 0, 0),
            _ => ("installing", 0, 0),
        };
        state.readiness = Some(v1::Readiness { stage: stage.to_owned(), done, total, ..Default::default() });
    }
}

/// `selected`'s checkpoints (header, components) came for a guess when nothing of them was here (`guessed`), or a call reads them
/// now: what only a guess brought is the first the store drops on a short disk (`tensorfs::store::Store::guess`).
pub(crate) fn brought(store: &crate::storage::Store, selected: &[(String, Vec<String>)], guessed: bool) {
    for (header, _) in selected {
        let digest = header.trim_start_matches("sha256:");
        if guessed {
            let held = crate::storage::checkpoint(store, header).is_ok_and(|checkpoint| crate::storage::chunks(&checkpoint, &[]).iter().any(|object| store.placed(object)));
            if held {
                continue;
            }
        }
        // One named by no digest (a folder's) is no guess's.
        if let (Err(error), true) = (store.guess(digest, guessed), guessed) {
            tracing::warn!("{header}: that a guess brought it wasn't noted: {error}");
        }
    }
}
