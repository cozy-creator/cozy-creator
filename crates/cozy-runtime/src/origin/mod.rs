//! Where the machine's checkpoints come from, and the one downloader that brings them
//! (TensorFS's `Fetcher`, design §5): tiers local store → datacenter volume → origin, whole-object
//! GETs, every object verified as the store admits it. Engine's threads are synchronous; each
//! call here blocks on the fetch runtime and ends early when its [`Stop`] is cancelled.
//!
//! - [`hub`]: TensorFS's distribution `Endpoint` at the run's Hub, under its request's capability.
mod hub;

use std::{
    collections::HashMap,
    future::Future,
    io,
    path::Path,
    sync::{Arc, Mutex, atomic::{AtomicBool, Ordering}},
    time::{Duration, SystemTime},
};

use tensorfs::{
    err::{refuse, Code, Refusal, Result},
    fetch::{Client, Config, Fetcher, Landed, Listing, Origin, Progress, Pulled, SourcePolicy, VolumeOrigin, Want},
    format::{Header, ObjectRef, Tree},
    store::Store,
};

pub(crate) use hub::{object, remote, resolve};

use crate::stop::Stop;

/// How long the datacenter volume keeps what nobody reads.
const VOLUME_TTL: Duration = Duration::from_secs(7 * 24 * 60 * 60);

/// The machine's one download line, smaller first (cl-905; Owner decision 2026-12-13): what a
/// reader is blocked on, then software/metadata, then started calls sharing a GPU with an ancestor,
/// then queued runs ordered Shortest-Remaining-Download-First (SRDF) by quantized remaining-bytes
/// band with FIFO tie-breaking and wall-clock anti-starvation aging, then what jobs waiting on
/// another's output will read, then guesses, then what a caller's prepare list names in that list's
/// order, then warm sets. Everything after a run's needs is background
/// (`tensorfs::fetch::BACKGROUND`): none of it starts, and what is in flight gives way, while a need
/// is under way (cl-1101).
pub(crate) mod priority {
    use std::time::Duration;

    // A run's needs are class 0; `ahead` (class 1) is the first background order.
    const _: () = assert!(2 + (1 << 62) == tensorfs::fetch::BACKGROUND);
    /// What a started call's function reads now and isn't here yet (`ModelNeed`): before every weight (cl-966).
    pub(crate) const EMERGENCY: u64 = tensorfs::fetch::EMERGENCY;
    /// Software, no job's weights: the machine's update, a package's files as it installs. Weights yield to it (cl-1007).
    pub(crate) const SOFTWARE: u64 = tensorfs::fetch::SOFTWARE;
    /// The run a call sharing a GPU an ancestor holds is ordered as (`runs::call_order`): ahead of
    /// every queued root, whose order is its acceptance, from 1.
    pub(crate) const STARTED: u64 = 0;

    /// Bits allocated to `run_seq` within each SRDF size band in class 0 (~134M runs).
    const SEQ_BITS: u32 = 27;
    const SEQ_MAX: u64 = (1 << SEQ_BITS) - 1;
    /// Highest SRDF size band (`> 8 GiB`); fits in the top 3 bits of class 0's 30-bit job field
    /// while staying strictly below `BACKGROUND` even for `rank == u32::MAX`.
    pub(crate) const SIZE_BAND_MAX: u64 = 4;
    /// Wall-clock interval per anti-starvation band promotion (Owner decision 2026-12-13):
    /// a Band-4 download (`> 8 GiB`) promotes one band every 15 s and reaches Band 0 after 60 s
    /// (matching `queue::DEFAULT_MAX_STARVE_AGE`), strictly outranking every younger download.
    pub(crate) const AGE_STEP: Duration = Duration::from_secs(15);

    const BAND_0_MAX: u64 = 64 << 20;   // 64 MiB
    const BAND_1_MAX: u64 = 512 << 20;  // 512 MiB
    const BAND_2_MAX: u64 = 2 << 30;    // 2 GiB
    const BAND_3_MAX: u64 = 8 << 30;    // 8 GiB

    const _: () = assert!(((SIZE_BAND_MAX << SEQ_BITS) | SEQ_MAX) < (1 << 30) - 1);

    fn at(class: u64, run: u64, rank: u32) -> u64 {
        2 + (class << 62 | run.min((1 << 30) - 1) << 32 | u64::from(rank))
    }

    /// Quantized SRDF size band for a queued run's remaining missing bytes (Owner decision 2026-12-13):
    /// - Band 0: `0..=64 MiB` (tiny deltas like SDXL's 1.5 MiB, LoRAs, tokenizers)
    /// - Band 1: `(64 MiB)..=512 MiB` (VAEs, CLIP, small encoders)
    /// - Band 2: `(512 MiB)..=2 GiB` (medium components / small models)
    /// - Band 3: `(2 GiB)..=8 GiB` (large transformers / encoders)
    /// - Band 4: `> 8 GiB` (giant checkpoints like moss-image's 9.2 GiB text encoder)
    pub(crate) fn size_band(absent_bytes: u64) -> u64 {
        match absent_bytes {
            0..=BAND_0_MAX => 0,
            ..=BAND_1_MAX => 1,
            ..=BAND_2_MAX => 2,
            ..=BAND_3_MAX => 3,
            _ => SIZE_BAND_MAX,
        }
    }

    /// Effective SRDF band after waiting `waited` wall-clock time while still needing
    /// `remaining_bytes` (out of `initial_absent_bytes`): takes the more urgent (smaller) of
    /// the current remaining-bytes band (true SRDF) and the time-aged band (strict starvation cap).
    pub(crate) fn effective_band(initial_absent_bytes: u64, remaining_bytes: u64, waited: Duration) -> u64 {
        let aged = size_band(initial_absent_bytes).saturating_sub(waited.as_secs() / AGE_STEP.as_secs());
        size_band(remaining_bytes).min(aged)
    }

    /// Class-0 download order for `run` placed in explicit SRDF `band` (`0..=SIZE_BAND_MAX`),
    /// `rank` within the run. `STARTED` (`0`) always stays strictly ahead of every queued root.
    pub(crate) fn next_band(run: u64, band: u64, rank: u32) -> u64 {
        if run == STARTED {
            return at(0, STARTED, rank);
        }
        let band = band.min(SIZE_BAND_MAX);
        let slot = (band << SEQ_BITS) | run.clamp(1, SEQ_MAX);
        at(0, slot, rank)
    }

    /// Shortest-Remaining-Download-First (SRDF) class-0 download order (Owner decision 2026-12-13):
    /// `STARTED` (`0`) first, then queued root runs ordered by `size_band(absent_bytes)` with FIFO
    /// `run` acceptance tie-break and `rank` (smallest component) within the run.
    pub(crate) fn next_sized(run: u64, absent_bytes: u64, rank: u32) -> u64 {
        next_band(run, size_band(absent_bytes), rank)
    }

    /// SRDF class-0 order with remaining-bytes + wall-clock anti-starvation aging.
    #[cfg(test)]
    pub(crate) fn next_sized_aged(
        run: u64,
        initial_absent_bytes: u64,
        remaining_bytes: u64,
        waited: Duration,
        rank: u32,
    ) -> u64 {
        next_band(run, effective_band(initial_absent_bytes, remaining_bytes, waited), rank)
    }

    /// Next for `run` when download size is unknown (e.g. unsized warm pull or resolve metadata):
    /// `STARTED` stays first; queued roots default to `SIZE_BAND_MAX` so small SRDF inference runs
    /// can preempt unsized pulls while preserving FIFO order among unsized callers.
    pub(crate) fn next(run: u64, rank: u32) -> u64 {
        next_band(run, SIZE_BAND_MAX, rank)
    }

    /// Re-bands a class-0 queued-root `order` using its exact `absent_bytes` (e.g. a small LoRA
    /// adapter pulled during `Publisher::pull` under an unsized `job.order`), while leaving
    /// `EMERGENCY`, `SOFTWARE`, `STARTED`, and background orders (`>= BACKGROUND`: `ahead`,
    /// `guess`, `prepare`, `BEHIND`) completely untouched (Owner decision 2026-12-13).
    pub(crate) fn with_absent(order: u64, absent_bytes: u64) -> u64 {
        if order <= SOFTWARE || order >= tensorfs::fetch::BACKGROUND {
            return order;
        }
        let inner = order - 2;
        let slot = inner >> 32;
        if slot == STARTED {
            return order;
        }
        let rank = inner as u32;
        let seq = (slot & SEQ_MAX).max(1);
        next_sized(seq, absent_bytes, rank)
    }
    /// What a job waiting on another's output reads, fetched ahead by `run` (a project's warm run):
    /// behind every run's, as that job's own run will be when it is sent.
    pub(crate) fn ahead(run: u64, rank: u32) -> u64 {
        at(1, run, rank)
    }
    /// What `run` may read (an orchestrator's internal functions'): after every sure need.
    pub(crate) fn guess(run: u64, rank: u32) -> u64 {
        at(2, run, rank)
    }
    /// What a caller expects demand for here with no job yet (`PUT /v1/prepare`, cl-967): after every guess, at its item's `place`
    /// in the line (`ahead::place`, cl-1278: its list's order), `rank` within it. What an item may read (`extra`) goes behind what
    /// every item needs.
    pub(crate) fn prepare(place: u64, extra: bool, rank: u32) -> u64 {
        at(3, u64::from(extra) << 29 | place.min(LAST), rank)
    }
    /// The last place in line a prepare item takes.
    pub(crate) const LAST: u64 = (1 << 29) - 1;
    /// Kept for later (a warm set's `downloaded`).
    pub(crate) const BEHIND: u64 = u64::MAX;
    /// What a resolve or a plan reads of a checkpoint at `order` (its header and structure, a few KiB): a run's goes ahead of every
    /// run's weights, as software does, so a cold run's resolve never waits behind another run's download (cl-1185, PRO6-37's 29 s
    /// behind 52 GB of H3). A background order's (fetched ahead, a guess, a prepare, kept) stays in its band: it never jumps a run.
    pub(crate) fn metadata(order: u64) -> u64 {
        match order < tensorfs::fetch::BACKGROUND {
            true => order.min(SOFTWARE),
            false => order,
        }
    }
    /// Whether `order` is a caller's guess's (`prepare`, or kept for later): no run's, so it gives way to every run's (cl-1104).
    pub(crate) fn prefetch(order: u64) -> bool {
        order.saturating_sub(2) >> 62 == 3
    }
}

/// A checkpoint's origin, with the CAs its hosts may present beyond the public roots (a PEM
/// bundle).
#[derive(Clone)]
pub(crate) struct Remote {
    pub origin: Arc<dyn Origin>,
    pub trust: Option<Arc<Vec<u8>>>,
}

/// A fetcher per trust: the roots beyond the public ones.
type Key = Option<Arc<Vec<u8>>>;

/// Task cancellation or panic must wake a queued owner too, rather than leaving it waiting
/// forever for an ordinary result callback. This owns no work beyond the existing fetch.
struct FetchCompletion<F: FnOnce(&Result<Landed>)>(Option<F>);
impl<F: FnOnce(&Result<Landed>)> Drop for FetchCompletion<F> {
    fn drop(&mut self) {
        if let Some(settled) = self.0.take() {
            settled(&Err(Refusal {
                code: Code::IO_FAILED,
                detail: "source fetch task ended before reporting completion".into(),
            }));
        }
    }
}

/// What a folder of shared models has of some objects (`Machine::lent`).
#[derive(Default)]
pub(crate) struct Lent {
    /// As good as here.
    pub lent: Vec<ObjectRef>,
    /// Still to come from their origin.
    pub coming: Vec<ObjectRef>,
    /// The folder can't be looked at now.
    pub unknown: bool,
}

/// The machine's downloader: one `Fetcher` per trust (in practice one).
pub(crate) struct Machine {
    store: Arc<Store>,
    runtime: Arc<tokio::runtime::Runtime>,
    volume: Option<VolumeOrigin>,
    fetchers: Mutex<Vec<(Key, Arc<Fetcher>)>>,
    near: Mutex<Near>,
    /// The shared folder of models wasn't there when it was last looked at: Status has it looked at again (`look_again`).
    away: AtomicBool,
    /// It isn't there or doesn't answer, as last seen and said in the log.
    gone: AtomicBool,
    ended: Stop,
    /// A person's own computer, which may have no network: what can't be reached isn't waited for.
    own: bool,
}

/// What the datacenter volume holds of what was asked (cl-1282): objects by sha256 (`Machine::near`) and headers by id
/// (`Machine::header`), None while being looked at. Each as when first looked at since the store last evicted: what the store
/// evicts may be on the volume by now, written there from here.
#[derive(Default)]
struct Near {
    since: Option<SystemTime>,
    objects: HashMap<String, Option<bool>>,
    headers: HashMap<String, Option<Option<Arc<(ObjectRef, Header)>>>>,
    asked: (Vec<ObjectRef>, Vec<String>),
    looking: bool,
}

/// Checkpoint `id`'s header as `volume` holds it: `id` names it, or a tree that names it. None: given up on; Some(None): not there.
async fn drive_header(volume: &VolumeOrigin, id: &str) -> Option<Option<Arc<(ObjectRef, Header)>>> {
    let Some(bytes) = volume.document(id.strip_prefix("sha256:").unwrap_or(id)).await? else { return Some(None) };
    let named = Tree::from_json(&bytes).ok().and_then(|tree| tree.header().ok().map(|(_, header)| header.clone()));
    let (header, bytes) = match named {
        Some(header) => match volume.document(&header.sha256).await? {
            Some(bytes) => (header, bytes),
            None => return Some(None),
        },
        None => (ObjectRef::of(&bytes), bytes),
    };
    Some(Header::from_cbor(&bytes).ok().map(|parsed| Arc::new((header, parsed))))
}

impl Machine {
    /// Fetches into `store`, reading the datacenter volume mounted at `volume` first.
    pub(crate) fn new(store: Arc<Store>, volume: Option<&Path>) -> io::Result<Arc<Machine>> {
        Self::with(store, volume, false)
    }

    /// `new`, on a person's own computer when it's `own`.
    pub(crate) fn with(store: Arc<Store>, volume: Option<&Path>, own: bool) -> io::Result<Arc<Machine>> {
        Self::over(store, volume.and_then(|path| VolumeOrigin::mounted(path, VOLUME_TTL)), own)
    }

    /// As `layout` says: reading first the folder of models others keep (`machine.base_store`), else the datacenter volume.
    pub(crate) fn of_layout(store: Arc<Store>, layout: &crate::machine::grant::Layout, own: bool) -> io::Result<Arc<Machine>> {
        let Some(base) = &layout.base_store else { return Self::with(store, layout.cache.as_deref(), own) };
        let machine = Self::over(store, Some(VolumeOrigin::shared(base)), own)?;
        machine.away.store(true, Ordering::Release);
        machine.look_again();
        Ok(machine)
    }

    fn over(store: Arc<Store>, volume: Option<VolumeOrigin>, own: bool) -> io::Result<Arc<Machine>> {
        let runtime = tensorfs::fetch::runtime().map_err(io::Error::other)?;
        Ok(Arc::new(Machine { store, runtime, volume, fetchers: Mutex::default(), near: Mutex::default(), away: AtomicBool::default(), gone: AtomicBool::default(), ended: Stop::default(), own }))
    }

    /// The folder of models that others keep, when it reads one.
    pub(crate) fn shared(&self) -> Option<&VolumeOrigin> {
        self.volume.as_ref().filter(|volume| volume.is_shared())
    }

    /// Looks, behind its caller, whether the shared folder is there again once it wasn't, and takes its names then (`name_shared`).
    pub(crate) fn look_again(self: &Arc<Self>) {
        let Some(volume) = self.shared().filter(|_| self.away.swap(false, Ordering::AcqRel)).cloned() else { return };
        let (machine, ended) = (self.clone(), self.ended.clone());
        self.runtime.spawn(async move {
            let look = async {
                if let Some(why) = volume.gone().await {
                    machine.away.store(true, Ordering::Release);
                    if !machine.gone.swap(true, Ordering::AcqRel) {
                        tracing::warn!("{why}");
                        machine.forget();
                    }
                    return;
                }
                machine.gone.store(false, Ordering::Release);
                machine.name_shared(&volume).await;
                machine.forget();
            };
            tokio::select! {
                () = look => {}
                () = ended.cancelled() => {}
            }
        });
    }

    /// What was seen of the volume counts no more: the shared folder went, or came. Status asks again.
    fn forget(&self) {
        let mut near = self.near.lock().unwrap();
        *near = Near { looking: near.looking, asked: std::mem::take(&mut near.asked), ..Near::default() };
        drop(near);
        crate::held_models::changed();
        crate::activity::status_changed();
    }

    /// Names each model of the shared folder in the store, as a pull does, with its commit and header, which are copied once their bytes
    /// are seen to be right. Then it's a model like any other here, all of whose weights are still to be linked. What's
    /// named here already stays as it is, and a `local/` name is its folder's owner's.
    async fn name_shared(&self, volume: &VolumeOrigin) {
        for model in volume.models().await.unwrap_or_default().iter().filter(|model| !crate::storage::is_local(&model.name)) {
            for (pulled, hub) in crate::held_models::Pulled::each(model) {
                if pulled.taken(&self.store) {
                    continue;
                }
                let whole = async {
                    let commit = volume.document(&pulled.tree.sha256).await??;
                    let named = Tree::from_json(&commit).ok()?.header().ok()?.1.sha256.clone();
                    let header = volume.document(&named).await??;
                    Header::from_cbor(&header).ok()?;
                    Some((commit, header))
                };
                let Some((commit, header)) = whole.await else {
                    tracing::warn!("{} {} {}: its record in the folder of shared models can't be read, so it's left out", pulled.model, pulled.release, pulled.lane);
                    continue;
                };
                let store = self.store.clone();
                let named = tokio::task::spawn_blocking(move || {
                    for bytes in [&header, &commit] {
                        store.put_bytes(bytes).map_err(crate::storage::io_error)?;
                    }
                    pulled.record(&store, &hub, false)?;
                    // Named already, it had lost these files, and with them the record that keeps them.
                    let all = store.closure(&pulled.tree).map_err(crate::storage::io_error)?;
                    store.used(&pulled.tree.sha256, &all).map_err(crate::storage::io_error)
                });
                if let Err(error) = named.await.map_err(io::Error::other).flatten() {
                    tracing::warn!("a shared model wasn't named here: {error}");
                }
            }
        }
    }

    /// Of `objects`, none of them a file of the store's own, what the shared folder has, as `near` has seen it: nothing waits here.
    pub(crate) fn lent(self: &Arc<Self>, objects: Vec<ObjectRef>) -> Lent {
        let Some(volume) = self.shared().filter(|volume| volume.lends() && !objects.is_empty()) else { return Lent { coming: objects, ..Default::default() } };
        if self.gone.load(Ordering::Acquire) || !volume.answering() {
            // Nobody knows what of it the folder has, and nothing of it is downloaded meanwhile (`to_come`).
            return Lent { lent: objects, coming: vec![], unknown: true };
        }
        self.near(&objects);
        let near = self.near.lock().unwrap();
        let (lent, coming) = objects.into_iter().partition(|object| near.objects.get(&object.sha256) == Some(&Some(true)));
        Lent { lent, coming, unknown: false }
    }

    /// Whether the shared folder can be looked at now for those of `objects` that are links into it. Refused after the one look that's
    /// given up on, not at every link.
    pub(crate) fn answers(&self, objects: &[ObjectRef]) -> Result<()> {
        let Some(volume) = self.shared().filter(|_| objects.iter().any(|object| self.store.is_link(&object.sha256))).cloned() else { return Ok(()) };
        let answered = self.block(&Stop::default(), async move {
            match volume.gone().await {
                Some(why) => refuse(Code::IO_FAILED, why),
                None => Ok(()),
            }
        });
        if answered.is_err() {
            self.away.store(true, Ordering::Release);
        }
        answered
    }

    /// Of `objects`, those the store lacks whose bytes come (`to_come`), a link looked at where its file is.
    pub(crate) fn lacks(&self, objects: &[ObjectRef]) -> Result<Vec<ObjectRef>> {
        self.answers(objects)?;
        self.to_come(objects.iter().filter(|object| !self.store.holds(object)).cloned().collect())
    }

    /// Whether what of `components` of `header` is linked from the shared folder still fits its files there.
    pub(crate) fn still(&self, header: &str, components: &[String]) -> bool {
        self.linked(header, components, |objects| self.answers(objects).is_ok() && objects.iter().all(|object| self.store.holds(object)))
    }

    /// Whether what of `components` of `header` is linked from the shared folder can be looked at there now.
    pub(crate) fn reaches(&self, header: &str, components: &[String]) -> bool {
        self.linked(header, components, |objects| self.answers(objects).is_ok())
    }

    /// What `asks` says of the objects of `components` of `header`; without a shared folder, true.
    fn linked(&self, header: &str, components: &[String], asks: impl Fn(&[ObjectRef]) -> bool) -> bool {
        self.shared().is_none() || crate::storage::checkpoint(&self.store, header)
            .is_ok_and(|checkpoint| asks(&crate::storage::chunks_for_checkpoint(&self.store, &checkpoint, components).objects))
    }

    /// Of `absent`, objects the store lacks, those whose bytes come, taking room on the disk: all but what the shared folder has and is
    /// linked. It's looked at now, for a run that's prepared; refused while it isn't there, as what it has isn't downloaded instead.
    pub(crate) fn to_come(&self, absent: Vec<ObjectRef>) -> Result<Vec<ObjectRef>> {
        let Some(volume) = self.shared().filter(|_| !absent.is_empty()).cloned() else { return Ok(absent) };
        let coming = self.block(&Stop::default(), async move {
            let held = match volume.gone().await {
                None => volume.holds(&absent).await,
                Some(why) => return refuse(Code::IO_FAILED, why),
            };
            let Some(held) = held else { return refuse(Code::IO_FAILED, volume.gone().await.unwrap_or_default()) };
            Ok(absent.into_iter().zip(held).filter(|(object, held)| !(*held && volume.links(object))).map(|(object, _)| object).collect())
        });
        if coming.is_err() {
            self.away.store(true, Ordering::Release);
        }
        coming
    }

    /// The machine stops: every wait on a Hub or a download ends now, and any begun later at once.
    pub(crate) fn end(&self) {
        self.ended.cancel();
    }

    pub(crate) fn ended(&self) -> &Stop {
        &self.ended
    }

    pub(crate) fn own(&self) -> bool {
        self.own
    }

    pub(crate) fn store(&self) -> &Arc<Store> {
        &self.store
    }

    /// The client objects of a remote with this trust are fetched over (for an `Endpoint`).
    pub(crate) fn client(&self, trust: Option<&Arc<Vec<u8>>>) -> Result<Client> {
        Ok(self.fetcher(&trust.cloned())?.client().clone())
    }

    fn fetcher(&self, key: &Key) -> Result<Arc<Fetcher>> {
        let mut fetchers = self.fetchers.lock().unwrap();
        if let Some((_, fetcher)) = fetchers.iter().find(|(k, _)| k == key) {
            return Ok(fetcher.clone());
        }
        // Every object is held to its digest: no host vouches for anything, addresses are
        // still checked, at every hop (a local one only at an origin this computer declared).
        let policy = SourcePolicy { any_host: true, max_redirects: 8, ..Default::default() };
        let client = match key {
            Some(pem) => Client::with_roots(policy, pem)?,
            None => Client::new(policy),
        };
        let _entered = self.runtime.enter();
        let store = self.store.clone();
        let fetcher = Arc::new(Fetcher::new(store, client, self.volume.clone(), Config::default()));
        // A stopped download's last files land after its run has ended: hundreds of them behind a busy disk, minutes later (cl-1908).
        fetcher.on_late(|| {
            crate::held_models::changed();
            crate::reclaim::ask_reclaimable();
        });
        fetchers.push((key.clone(), fetcher.clone()));
        Ok(fetcher)
    }

    /// The bytes every fetcher received from its origin, and the time any of them was arriving.
    pub(crate) fn received(&self) -> (u64, Duration) {
        self.fetchers.lock().unwrap().iter().map(|(_, fetcher)| fetcher.stats()).fold(
            (0, Duration::ZERO),
            |(bytes, time), stats| (bytes + stats.received, time + stats.receiving),
        )
    }

    /// The bytes every fetcher read off the datacenter volume into the store, and the time any of them was coming. None: no volume.
    pub(crate) fn volume_read(&self) -> Option<(u64, Duration)> {
        self.volume.as_ref()?;
        Some(self.fetchers.lock().unwrap().iter().map(|(_, fetcher)| fetcher.stats()).fold(
            (0, Duration::ZERO),
            |(bytes, time), stats| (bytes + stats.volume_read, time + stats.volume_reading),
        ))
    }

    /// Of `absent`, objects the store lacks, the bytes the datacenter volume holds (cl-1282): a fetch reads them there, not from
    /// their origin. Answered from what it has looked at; the rest is looked at behind this answer (`look`). Nothing waits on the
    /// volume here.
    pub(crate) fn near(self: &Arc<Self>, absent: &[ObjectRef]) -> u64 {
        let Some(mut near) = self.looked() else { return 0 };
        let bytes = absent.iter().filter(|object| near.objects.get(&object.sha256) == Some(&Some(true))).map(|object| object.length).sum();
        for object in absent {
            if !near.objects.contains_key(&object.sha256) {
                near.objects.insert(object.sha256.clone(), None);
                near.asked.0.push(object.clone());
            }
        }
        self.look(near);
        bytes
    }

    /// Checkpoint `id`'s header, gone from the store, as the datacenter volume holds it (cl-1282): what the volume holds of a
    /// checkpoint a function read here can then be said after a restart. Looked at behind, as `near`.
    pub(crate) fn header(self: &Arc<Self>, id: &str) -> Option<Arc<(ObjectRef, Header)>> {
        let mut near = self.looked()?;
        let known = match near.headers.get(id) {
            Some(known) => known.clone().flatten(),
            None => {
                near.headers.insert(id.to_owned(), None);
                near.asked.1.push(id.to_owned());
                None
            }
        };
        self.look(near);
        known
    }

    /// What the volume was seen to hold, none of it from before the store last evicted. None: no volume answers.
    fn looked(&self) -> Option<std::sync::MutexGuard<'_, Near>> {
        self.volume.as_ref().filter(|volume| volume.answering())?;
        let mut near = self.near.lock().unwrap();
        let evicted = self.store.evicted_at();
        if near.since != evicted {
            *near = Near { since: evicted, looking: near.looking, ..Near::default() };
        }
        Some(near)
    }

    /// What was asked, looked at on the volume until nothing is, then Status told once. A look given up on forgets what it asked.
    fn look(self: &Arc<Self>, mut near: std::sync::MutexGuard<'_, Near>) {
        let Some(volume) = self.volume.clone() else { return };
        if near.looking || (near.asked.0.is_empty() && near.asked.1.is_empty()) {
            return;
        }
        near.looking = true;
        drop(near);
        let machine = self.clone();
        self.runtime.spawn(async move {
            loop {
                let (objects, ids) = {
                    let mut near = machine.near.lock().unwrap();
                    if near.asked.0.is_empty() && near.asked.1.is_empty() {
                        near.looking = false;
                        break;
                    }
                    std::mem::take(&mut near.asked)
                };
                let held = volume.holds(&objects).await;
                let mut headers = vec![];
                for id in ids.iter().filter(|_| held.is_some()) {
                    headers.push(drive_header(&volume, id).await);
                }
                if volume.gone().await.is_some() {
                    machine.away.store(true, Ordering::Release);
                }
                let mut near = machine.near.lock().unwrap();
                let gone = held.is_none() || headers.len() < ids.len() || headers.iter().any(Option::is_none);
                near.objects.extend(objects.into_iter().map(|object| object.sha256).zip(held.unwrap_or_default().into_iter().map(Some)));
                near.headers.extend(ids.into_iter().zip(headers).filter_map(|(id, header)| Some((id, Some(header?)))));
                if gone {
                    near.objects.retain(|_, held| held.is_some());
                    near.headers.retain(|_, header| header.is_some());
                    (near.asked, near.looking) = (Default::default(), false);
                    break;
                }
            }
            crate::held_models::changed();
            crate::activity::status_changed();
        });
    }

    fn of(&self, remote: &Remote) -> Result<Arc<Fetcher>> {
        self.fetcher(&remote.trust)
    }

    /// Each of `objects`' download from `remote` as it stands (`Fetching`); None for one with no
    /// task open.
    pub(crate) fn fetching(&self, remote: &Remote, objects: &[ObjectRef]) -> Vec<Option<tensorfs::fetch::Fetching>> {
        self.of(remote).map_or_else(|_| vec![None; objects.len()], |fetcher| fetcher.fetching(objects))
    }

    /// Raises any open download tasks for `objects` from `remote` to `priority` when more urgent
    /// (smaller), without spawning new tasks or altering waiter counts (SRDF aging / promotion).
    pub(crate) fn promote(&self, remote: &Remote, objects: &[ObjectRef], priority: u64) {
        if objects.is_empty() {
            return;
        }
        if let Ok(fetcher) = self.of(remote) {
            fetcher.promote(objects, priority);
        }
    }

    /// What one ask of `remote` lists for its download (a Hub's grant: the commit it resolved and every object, in order);
    /// None from an origin that locates each object itself.
    pub(crate) fn listing(&self, remote: &Remote, stop: &Stop) -> Result<Option<Arc<Listing>>> {
        let origin = remote.origin.clone();
        self.block(stop, async move { origin.listing().await })
    }

    /// Runs `work` on the fetch runtime and waits for it, for `stop`, or for the machine's (`end`).
    pub(crate) fn block<T: Send + 'static>(&self, stop: &Stop, work: impl Future<Output = Result<T>> + Send + 'static) -> Result<T> {
        let (sent, answer) = std::sync::mpsc::channel();
        let (stop, ended) = (stop.clone(), self.ended.clone());
        self.runtime.spawn(async move {
            let answered = tokio::select! {
                answered = work => answered,
                () = stop.cancelled() => refuse(Code::TRANSFER_FAILED, "stopped"),
                () = ended.cancelled() => refuse(Code::TRANSFER_FAILED, "the machine is stopping"),
            };
            let _ = sent.send(answered);
        });
        answer.recv().unwrap_or_else(|_| refuse(Code::TRANSFER_FAILED, "the fetch runtime ended"))
    }

    /// The cozytensors whose header is `header`, the `components` given (all when `None`): its
    /// header, then the chunks and assets the components read (the store refuses what its
    /// disk cannot take).
    pub(crate) fn pull(
        &self,
        remote: &Remote,
        header: &ObjectRef,
        components: Option<&[String]>,
        priority: u64,
        progress: Option<Arc<Progress>>,
        stop: &Stop,
    ) -> Result<Pulled> {
        let (fetcher, origin) = (self.of(remote)?, remote.origin.clone());
        let (header, components) = (header.clone(), components.map(<[String]>::to_vec));
        self.block(stop, async move {
            let want = |components| Want { components, priority, progress: progress.as_deref(), model: true };
            // Its structure is what a resolve reads: ahead of the weights in line (`priority::metadata`).
            let shape = Want { components: Some(&[]), priority: priority::metadata(priority), progress: progress.as_deref(), model: false };
            let structure = fetcher.pull_header(&origin, &header, &shape).await?;
            if components.as_deref() == Some(&[]) {
                return Ok(structure);
            }
            let mut pulled = fetcher.pull_header(&origin, &header, &want(components.as_deref())).await?;
            (pulled.landed.origin, pulled.landed.volume) =
                (pulled.landed.origin + structure.landed.origin, pulled.landed.volume + structure.landed.volume);
            Ok(pulled)
        })
    }

    /// Every one of `wants` (objects from a remote, at an order) here, fetched when absent, all in
    /// line at once: the downloader takes them by their orders. Their bytes count into `progress`.
    /// `lined` hears once each absent one is in the downloader's line, before any is waited for.
    pub(crate) fn all(&self, wants: Vec<(Remote, Vec<ObjectRef>, u64)>, progress: Arc<Progress>, lined: &dyn Fn(), stop: &Stop) -> Result<Landed> {
        let wants = (wants.into_iter())
            .map(|(remote, objects, priority)| Ok((self.of(&remote)?, remote.origin, objects, priority)))
            .collect::<Result<Vec<_>>>()?;
        let mut all = Box::pin(async move {
            let lines: Vec<Want> = wants.iter().map(|(.., priority)| Want { components: None, priority: *priority, progress: Some(progress.as_ref()), model: true }).collect();
            let each = wants.iter().zip(&lines).map(|((fetcher, origin, objects, _), want)| fetcher.objects(origin, objects, want));
            let mut landed = Landed::default();
            for one in futures_util::future::try_join_all(each).await? {
                (landed.origin, landed.volume, landed.local) = (landed.origin + one.origin, landed.volume + one.volume, landed.local + one.local);
            }
            Ok::<_, Refusal>(landed)
        });
        let first = self.line(all.as_mut());
        lined();
        match first {
            std::task::Poll::Ready(landed) => landed,
            std::task::Poll::Pending => self.block(stop, all),
        }
    }

    /// `wanted` polled once, here: a fetch wants each of its absent objects at its first poll (`Fetcher::objects`), so they are
    /// in the downloader's line when this returns, and a want that takes over another's objects never finds one unwanted in
    /// between (cl-1104, `ahead::put`). What it waits on from here is woken on the runtime it is then given to.
    fn line<T>(&self, wanted: std::pin::Pin<&mut (impl Future<Output = T> + ?Sized)>) -> std::task::Poll<T> {
        let _entered = self.runtime.enter();
        wanted.poll(&mut std::task::Context::from_waker(std::task::Waker::noop()))
    }

    /// Each of `objects` here, fetched from `remote` when absent: records, code, the machine's own release. A model's are `weights`.
    pub(crate) fn objects(&self, remote: &Remote, objects: &[ObjectRef], priority: u64, stop: &Stop) -> Result<Landed> {
        self.fetch(remote, objects, priority, false, stop)
    }

    /// `objects` of a model, which leave its room on the disk (`Store::models_leave`).
    pub(crate) fn weights(&self, remote: &Remote, objects: &[ObjectRef], priority: u64, stop: &Stop) -> Result<Landed> {
        self.fetch(remote, objects, priority, true, stop)
    }

    fn fetch(&self, remote: &Remote, objects: &[ObjectRef], priority: u64, model: bool, stop: &Stop) -> Result<Landed> {
        let (fetcher, origin) = (self.of(remote)?, remote.origin.clone());
        let objects = objects.to_vec();
        self.block(stop, async move {
            fetcher.objects(&origin, &objects, &Want { priority, model, ..Want::default() }).await
        })
    }

    /// Wants a model's `objects` at `priority` until the returned handle is aborted or they land.
    pub(crate) fn want(&self, remote: &Remote, objects: Vec<ObjectRef>, priority: u64) -> Result<tokio::task::JoinHandle<Result<Landed>>> {
        self.want_observed(remote, objects, priority, |_| {})
    }

    /// The same downloader, with one completion notification to the existing dispatch loop.
    pub(crate) fn want_observed(
        &self, remote: &Remote, objects: Vec<ObjectRef>, priority: u64,
        settled: impl FnOnce(&Result<Landed>) + Send + 'static,
    ) -> Result<tokio::task::JoinHandle<Result<Landed>>> {
        let (fetcher, origin) = (self.of(remote)?, remote.origin.clone());
        let completion = FetchCompletion(Some(settled));
        let mut wanted = Box::pin(async move {
            let mut completion = completion;
            let result = fetcher.objects(&origin, &objects, &Want { priority, model: true, ..Want::default() }).await;
            if let Some(settled) = completion.0.take() { settled(&result); }
            result
        });
        Ok(match self.line(wanted.as_mut()) {
            std::task::Poll::Ready(result) => self.runtime.spawn(async move { result }),
            std::task::Poll::Pending => self.runtime.spawn(wanted),
        })
    }
}

/// Runs `work`, telling `report` the bytes `progress` has of its total every quarter second
/// meanwhile, and once more at the end. Its end wakes the reporter: a download of what is all here
/// returned up to 250 ms late, behind its sleep (cl-1318: 290 ms of a predicted load's way to its GPU).
pub(crate) fn watched<T>(progress: &Progress, report: &(dyn Fn(u64, u64) + Sync), work: impl FnOnce() -> T) -> T {
    use std::sync::atomic::Ordering::Relaxed;
    let done = Stop::default();
    let vault_scope = crate::sealed_vault::current_scope();
    let private = crate::private_io::current();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            crate::sealed_vault::within_optional_scope(vault_scope, || {
                crate::private_io::within(private, || loop {
                    report(progress.done(), progress.total.load(Relaxed));
                    if !done.sleep(Duration::from_millis(250)) {
                        report(progress.done(), progress.total.load(Relaxed));
                        return;
                    }
                })
            })
        });
        let answer = work();
        done.cancel();
        answer
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    #[test]
    fn priority_global_hierarchy_invariants() {
        // Owner decision (2026-12-13): preserve strict global ordering across all classes:
        // EMERGENCY < SOFTWARE < STARTED < next_sized(small) < next_sized(large) < ahead < guess < prepare < BEHIND
        let p_emergency = priority::EMERGENCY;
        let p_software = priority::SOFTWARE;
        let p_started_big = priority::next_sized(priority::STARTED, 10 * GIB, 0);
        let p_started_unsized = priority::next(priority::STARTED, 0);
        let p_small = priority::next_sized(102, 1536 * 1024, 0); // 1.5 MiB
        let p_medium = priority::next_sized(101, 200 * MIB, 0);
        let p_large = priority::next_sized(101, 9_878_424_780, 0); // 9.2 GiB
        let p_unsized = priority::next(101, 0);
        let p_max_class0 = priority::next_sized(u64::MAX, u64::MAX, u32::MAX);
        let p_ahead = priority::ahead(1, 0);
        let p_guess = priority::guess(1, 0);
        let p_prepare_need = priority::prepare(0, false, 0);
        let p_prepare_extra = priority::prepare(0, true, 0);
        let p_behind = priority::BEHIND;

        assert_eq!(p_started_big, p_started_unsized);
        assert!(p_emergency < p_software);
        assert!(p_software < p_started_big);
        assert!(p_started_big < p_small);
        assert!(p_small < p_medium);
        assert!(p_medium < p_large);
        assert_eq!(p_large, p_unsized, "unsized queued run defaults to SIZE_BAND_MAX");
        assert!(p_large < p_max_class0);
        assert!(p_max_class0 < tensorfs::fetch::BACKGROUND, "class-0 must never overflow into BACKGROUND even at max seq/rank");
        assert_eq!(p_ahead, tensorfs::fetch::BACKGROUND + (1u64 << 32));
        assert!(p_max_class0 < p_ahead);
        assert!(p_ahead < p_guess);
        assert!(p_guess < p_prepare_need);
        assert!(p_prepare_need < p_prepare_extra);
        assert!(p_prepare_extra < p_behind);
        // A list's item, numbered in memory, comes after every run of the journal's.
        let (run, item) = (crate::run_table::turn(812), crate::run_table::turn(crate::run_table::FIRST_EPHEMERAL_CHILD_ID + 3));
        assert!(priority::ahead(run, u32::MAX) < priority::ahead(item, 0) && priority::ahead(item, u32::MAX) < p_guess);
        assert!(priority::guess(run, u32::MAX) < priority::guess(item, 0) && priority::guess(item, u32::MAX) < p_prepare_need);

        // Metadata / prefetch helpers stay intact across all SRDF bands.
        for band in 0..=priority::SIZE_BAND_MAX {
            let order = priority::next_band(101, band, 0);
            assert_eq!(priority::metadata(order), priority::SOFTWARE);
            assert!(!priority::prefetch(order));
        }
        assert_eq!(priority::metadata(p_ahead), p_ahead);
        assert!(!priority::prefetch(p_ahead));
        assert!(priority::prefetch(p_prepare_need));
        assert!(priority::prefetch(p_prepare_extra));
    }

    #[test]
    fn mercurius_srdf_small_sdxl_preempts_large_moss_while_started_wins_both() {
        // Forensic scenario on mercurius (Owner decision 2026-12-13):
        // Job #101 (moss-image) needs 9.2 GiB; Job #102 (sdxl) arrives later needing only 1.5 MiB.
        let moss_bytes = 9 * GIB + 205 * MIB; // ~9.2 GiB
        let sdxl_bytes = 1_572_864; // 1.5 MiB

        let p_started = priority::next_sized(priority::STARTED, moss_bytes, 0);
        let p_sdxl = priority::next_sized(102, sdxl_bytes, 0);
        let p_moss = priority::next_sized(101, moss_bytes, 0);

        assert!(p_started < p_sdxl, "STARTED child call (seq=0) must outrank queued SDXL");
        assert!(p_sdxl < p_moss, "1.5 MiB SDXL (seq=102) must strictly outrank 9.2 GiB moss-image (seq=101)");
        // Verify high 32-bit `job(priority)` strictly differs so `tensorfs::fetch::Slots::outranked`
        // immediately preempts in-flight moss-image ranges on the next frame boundary!
        assert!((p_started >> 32) < (p_sdxl >> 32));
        assert!((p_sdxl >> 32) < (p_moss >> 32));
    }

    #[test]
    fn size_band_boundaries_and_fifo_tie_breaking() {
        assert_eq!(priority::size_band(0), 0);
        assert_eq!(priority::size_band(1_572_864), 0);
        assert_eq!(priority::size_band(64 * MIB), 0);
        assert_eq!(priority::size_band(64 * MIB + 1), 1);
        assert_eq!(priority::size_band(512 * MIB), 1);
        assert_eq!(priority::size_band(512 * MIB + 1), 2);
        assert_eq!(priority::size_band(2 * GIB), 2);
        assert_eq!(priority::size_band(2 * GIB + 1), 3);
        assert_eq!(priority::size_band(8 * GIB), 3);
        assert_eq!(priority::size_band(8 * GIB + 1), 4);
        assert_eq!(priority::size_band(u64::MAX), 4);

        // Same band preserves FIFO by run_seq.
        let earlier = priority::next_sized(101, 20 * MIB, 0);
        let later = priority::next_sized(102, 1 * MIB, 0);
        assert!(earlier < later, "within Band 0, earlier seq=101 must beat later seq=102");

        // Same run preserves component rank order and keeps the same high-32-bit job id.
        let r0 = priority::next_sized(101, 9 * GIB, 0);
        let r1 = priority::next_sized(101, 9 * GIB, 1);
        assert!(r0 < r1);
        assert_eq!(r0 >> 32, r1 >> 32, "components of the same run share one Fetcher job id");
    }

    #[test]
    fn anti_starvation_aging_and_remaining_bytes_promotion() {
        let moss_bytes = 9 * GIB + 205 * MIB; // Band 4
        let sdxl_bytes = 1_572_864; // Band 0

        // Wall-clock aging steps: 4 -> 3 -> 2 -> 1 -> 0 at 0s, 15s, 30s, 45s, 60s even with 0 bytes downloaded.
        assert_eq!(priority::effective_band(moss_bytes, moss_bytes, Duration::from_secs(0)), 4);
        assert_eq!(priority::effective_band(moss_bytes, moss_bytes, Duration::from_secs(14)), 4);
        assert_eq!(priority::effective_band(moss_bytes, moss_bytes, Duration::from_secs(15)), 3);
        assert_eq!(priority::effective_band(moss_bytes, moss_bytes, Duration::from_secs(30)), 2);
        assert_eq!(priority::effective_band(moss_bytes, moss_bytes, Duration::from_secs(45)), 1);
        assert_eq!(priority::effective_band(moss_bytes, moss_bytes, Duration::from_secs(60)), 0);
        assert_eq!(priority::effective_band(moss_bytes, moss_bytes, Duration::from_secs(300)), 0);

        // After 60s waiting, moss-image (seq=101) reaches Band 0 and STRICTLY beats newly arriving tiny SDXL (seq=102, seq=150).
        let p_moss_aged = priority::next_sized_aged(101, moss_bytes, moss_bytes, Duration::from_secs(60), 0);
        let p_sdxl_new = priority::next_sized(102, sdxl_bytes, 0);
        let p_started = priority::next_sized(priority::STARTED, moss_bytes, 0);
        assert!(p_started < p_moss_aged, "aged large run must still yield to STARTED child call");
        assert!(p_moss_aged < p_sdxl_new, "aged Band-4 run (seq=101 after 60s) must beat younger Band-0 arrival (seq=102)");
        assert!((p_moss_aged >> 32) < (p_sdxl_new >> 32));

        // True SRDF remaining-bytes promotion: if moss-image drained down to 40 MiB remaining after only 10s,
        // it immediately promotes to Band 0 and finishes ahead of younger Band-0 arrivals.
        assert_eq!(priority::effective_band(moss_bytes, 40 * MIB, Duration::from_secs(10)), 0);
        let p_moss_almost_done = priority::next_sized_aged(101, moss_bytes, 40 * MIB, Duration::from_secs(10), 0);
        assert!(p_moss_almost_done < p_sdxl_new);
    }

    #[test]
    fn with_absent_re_bands_queued_roots_for_small_loras_without_touching_special_or_background_orders() {
        let moss_bytes = 9 * GIB + 205 * MIB; // 9.2 GiB -> Band 4
        let lora_bytes = 20 * MIB;            // 20 MiB -> Band 0

        // Unsized job order from Runs::asker (defaults to Band 4) re-bands to Band 0 for a 20 MiB LoRA,
        // preserving run_seq and rank, and strictly outranking an earlier 9.2 GiB Band-4 run.
        let unsized_102 = priority::next(102, 3);
        let rebanded_lora = priority::with_absent(unsized_102, lora_bytes);
        let moss_101 = priority::next_sized(101, moss_bytes, 0);
        assert_eq!(rebanded_lora, priority::next_sized(102, lora_bytes, 3));
        assert!(rebanded_lora < moss_101, "20 MiB LoRA on run 102 must outrank 9.2 GiB run 101");
        assert!((rebanded_lora >> 32) < (moss_101 >> 32));

        // Special & background orders MUST remain untouched.
        assert_eq!(priority::with_absent(priority::EMERGENCY, lora_bytes), priority::EMERGENCY);
        assert_eq!(priority::with_absent(priority::SOFTWARE, lora_bytes), priority::SOFTWARE);
        let started = priority::next(priority::STARTED, 2);
        assert_eq!(priority::with_absent(started, lora_bytes), started);
        assert_eq!(priority::with_absent(started, moss_bytes), started);
        let ahead = priority::ahead(102, 0);
        assert_eq!(priority::with_absent(ahead, lora_bytes), ahead);
        let guess = priority::guess(102, 0);
        assert_eq!(priority::with_absent(guess, lora_bytes), guess);
        let prepare = priority::prepare(5, false, 0);
        assert_eq!(priority::with_absent(prepare, lora_bytes), prepare);
        assert_eq!(priority::with_absent(priority::BEHIND, lora_bytes), priority::BEHIND);
    }

    /// Where models leave more free than there is, no way to a model's bytes asks its origin for any, whoever wants them and whatever a
    /// quote said of them (cl-1762); a record, code and the machine's own release still come.
    #[test]
    fn no_way_to_a_models_bytes_passes_its_floor() {
        use tensorfs::{fetch::{Boxed, Location}, format::{Body, Component, Dtype, Location as At, Tensor}};
        struct Folder(std::path::PathBuf, Arc<Mutex<Vec<String>>>);
        impl Origin for Folder {
            fn locate<'a>(&'a self, objects: &'a [ObjectRef]) -> Boxed<'a, Result<Vec<Location>>> {
                self.1.lock().unwrap().extend(objects.iter().map(|object| object.sha256.clone()));
                Box::pin(async move { Ok(objects.iter().map(|object| Location::File(self.0.join(&object.sha256))).collect()) })
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let store = Arc::new(Store::shared(dir.path().join("store")).unwrap());
        store.share_disk(crate::reclaim::measure(dir.path()).unwrap().available + GIB, Duration::ZERO, |_| false);
        let put = |bytes: &[u8]| {
            let object = ObjectRef::of(bytes);
            std::fs::write(dir.path().join(&object.sha256), bytes).unwrap();
            object
        };
        let (weights, code) = (put(&[7; 4096]), put(b"code"));
        let weight = Tensor { key: "weight".into(), dtype: Dtype::BF16, shape: vec![2048], body: Body::Data(At { chunk: 0, offset: 0, length: weights.length }) };
        let whole = Component { name: "transformer".into(), tensors: vec![weight], ..Default::default() };
        let header = put(&Header::new(vec![weights.clone()], None, vec![whole], Default::default()).unwrap().to_cbor().unwrap());
        let asked = Arc::<Mutex<Vec<String>>>::default();
        let remote = Remote { origin: Arc::new(Folder(dir.path().into(), asked.clone())), trust: None };
        let machine = Machine::new(store.clone(), None).unwrap();
        let (stop, one) = (Stop::default(), vec![weights.clone()]);
        let ways = [
            machine.weights(&remote, &one, priority::EMERGENCY, &stop),
            machine.all(vec![(remote.clone(), one.clone(), 0)], Arc::default(), &|| {}, &stop),
            machine.runtime.block_on(machine.want(&remote, one, 0).unwrap()).unwrap(),
            machine.pull(&remote, &header, None, 0, None, &stop).map(|pulled| pulled.landed),
        ];
        for way in ways {
            assert_eq!(way.unwrap_err().code, Code::CAPACITY_EXHAUSTED);
        }
        machine.objects(&remote, std::slice::from_ref(&code), 0, &stop).unwrap();
        assert_eq!(*asked.lock().unwrap(), [header.sha256, code.sha256]);
        assert!(!store.holds(&weights));
    }

    #[test]
    fn machine_srdf_small_run_completes_ahead_of_large_run_end_to_end() {
        use std::path::PathBuf;
        use tensorfs::fetch::{Boxed, Location};

        // Level-triggered `watch` channels prevent lost wakeups and let us release exactly one of
        // the 8 occupied initial slots first so `sdxl-0` and `moss-8..11` strictly compete for that
        // single slot (proving queue priority rather than 1-file-vs-4-files concurrency timing).
        struct MultiGateOrigin {
            files: HashMap<String, PathBuf>,
            gated_index: HashMap<String, usize>,
            entered_tx: tokio::sync::watch::Sender<usize>,
            release_rx: tokio::sync::watch::Receiver<usize>,
            located: Arc<Mutex<Vec<String>>>,
        }

        impl Origin for MultiGateOrigin {
            fn locate<'a>(&'a self, objects: &'a [ObjectRef]) -> Boxed<'a, Result<Vec<Location>>> {
                let objects = objects.to_vec();
                Box::pin(async move {
                    let mut out = Vec::with_capacity(objects.len());
                    for obj in &objects {
                        self.located.lock().unwrap().push(obj.sha256.clone());
                        if let Some(&idx) = self.gated_index.get(&obj.sha256) {
                            self.entered_tx.send_modify(|n| *n += 1);
                            let mut rx = self.release_rx.clone();
                            let _ = rx.wait_for(|&released| released > idx).await;
                        }
                        out.push(Location::File(self.files[&obj.sha256].clone()));
                    }
                    Ok(out)
                })
            }
        }

        let tmp = tempfile::tempdir().unwrap();
        let store = Arc::new(Store::shared(tmp.path().join("store")).unwrap());
        let blobs = tmp.path().join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();

        let make = |name: &str, fill: u8| {
            let bytes = vec![fill; 4096];
            let path = blobs.join(name);
            std::fs::write(&path, &bytes).unwrap();
            (ObjectRef::of(&bytes), path)
        };
        // Large run #101 has 12 chunks (exceeding Fetcher's initial START=8 slots) so chunks 8..12 stay queued.
        let mut large_objs = Vec::new();
        let mut files = HashMap::new();
        for i in 0..12u8 {
            let (obj, path) = make(&format!("moss-{i}"), i + 1);
            files.insert(obj.sha256.clone(), path);
            large_objs.push(obj);
        }
        let (small_obj, small_path) = make("sdxl-0", 0xEE);
        files.insert(small_obj.sha256.clone(), small_path);

        let gated_index: HashMap<String, usize> = large_objs[..8]
            .iter()
            .enumerate()
            .map(|(i, o)| (o.sha256.clone(), i))
            .collect();
        let (entered_tx, mut entered_rx) = tokio::sync::watch::channel(0usize);
        let (release_tx, release_rx) = tokio::sync::watch::channel(0usize);
        let located = Arc::new(Mutex::new(Vec::<String>::new()));
        let remote = Remote {
            origin: Arc::new(MultiGateOrigin {
                files,
                gated_index,
                entered_tx,
                release_rx,
                located: Arc::clone(&located),
            }),
            trust: None,
        };

        let machine = Machine::new(store, None).unwrap();
        let finished = Arc::new(Mutex::new(Vec::<&'static str>::new()));

        let p_moss = priority::next_sized(101, 9 * GIB + 205 * MIB, 0);
        let p_sdxl = priority::next_sized(102, 1_572_864, 0);

        let f_large = Arc::clone(&finished);
        let large_handle = machine.want_observed(&remote, large_objs.clone(), p_moss, move |res| {
            assert!(res.is_ok());
            f_large.lock().unwrap().push("moss_101");
        }).unwrap();

        // Wait via level-triggered watch until all 8 initial slots are occupied by moss-0..7.
        machine.runtime.block_on(async {
            let _ = entered_rx.wait_for(|&n| n >= 8).await;
        });

        let f_small = Arc::clone(&finished);
        let small_handle = machine.want_observed(&remote, vec![small_obj.clone()], p_sdxl, move |res| {
            assert!(res.is_ok());
            f_small.lock().unwrap().push("sdxl_102");
        }).unwrap();

        // Release ONLY slot 0 (moss-0) while moss-1..7 remain paused: sdxl_102 (Band 0) MUST take
        // that single freed slot ahead of moss-8..11 (Band 4) and finish BEFORE moss-1..7 unblock!
        release_tx.send_replace(1);
        machine.runtime.block_on(async {
            small_handle.await.unwrap().unwrap();
        });

        {
            let order = located.lock().unwrap();
            assert_eq!(
                order.get(8).map(String::as_str),
                Some(small_obj.sha256.as_str()),
                "sdxl-0 must be located immediately after the 8 gated moss chunks, before moss-8..11"
            );
        }

        // Now release remaining moss chunks and confirm moss_101 finishes cleanly.
        release_tx.send_replace(8);
        machine.runtime.block_on(async {
            large_handle.await.unwrap().unwrap();
        });

        assert_eq!(
            *finished.lock().unwrap(),
            vec!["sdxl_102", "moss_101"],
            "1.5 MiB sdxl_102 must finish ahead of 9.2 GiB moss_101 through Machine"
        );
    }
}
