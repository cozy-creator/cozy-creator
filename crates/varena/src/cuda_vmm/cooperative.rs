//! This process's part in sharing a GPU: a row in its ledger, one donor thread, and the sample of
//! foreign pressure. All of it is advisory: a table that cannot open or a peer that dies costs
//! donations, never an allocation.
use crate::cuda;
#[cfg(target_os = "linux")]
use crate::{Device, Error, Result, cache_owner, working};
#[cfg(target_os = "linux")]
use crate::ledger::{Donor, Look, Recovery, Row, Table};
use nvml_wrapper::{Nvml, enums::device::UsedGpuMemory};
use std::collections::BTreeMap;
#[cfg(target_os = "linux")]
use std::collections::BTreeSet;
#[cfg(target_os = "linux")]
use std::os::unix::fs::MetadataExt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
#[cfg(target_os = "linux")]
use std::time::{Duration, Instant};

/// How long an ask waits on peers that have stopped answering.
#[cfg(target_os = "linux")]
const PEER_WAIT: Duration = Duration::from_secs(2);
/// How long a donor waits on its own cache owners, which may need a GIL someone holds.
#[cfg(target_os = "linux")]
const OWNER_WAIT: Duration = Duration::from_secs(1);
/// A foreign process crossing this is a program starting: all idle memory goes back to it.
#[cfg(target_os = "linux")]
const NEW_PROCESS: u64 = 256 << 20;
/// Linux UAPI nsfs.h: only in the initial PID namespace are NVML's pids ours.
#[cfg(target_os = "linux")]
const PID_NS_INIT_INO: u64 = 0xefff_fffc;

#[cfg(target_os = "linux")]
struct Service {
    table: Table,
    row: Row,
}

#[cfg(target_os = "linux")]
static SERVICES: Mutex<BTreeMap<i32, Arc<Service>>> = Mutex::new(BTreeMap::new());
#[cfg(target_os = "linux")]
static JOINING: Mutex<()> = Mutex::new(());
static NEXT_EXTERNAL_DONOR_ID: AtomicU64 = AtomicU64::new(1);
static EXTERNAL_DONORS: Mutex<BTreeMap<i32, Vec<(u64, Arc<dyn ExternalVramDonor>)>>> =
    Mutex::new(BTreeMap::new());

/// External GPU memory held by a child/companion process (such as a `cozy-llama` text encoder
/// sidecar) owned by this process outside `varena`'s VMM allocations.
pub trait ExternalVramDonor: Send + Sync + 'static {
    /// Current `(held_bytes, idle_bytes)` on the registered device. `idle_bytes` must be `0`
    /// while a request is actively using the companion so peers never evict it mid-call.
    fn holdings(&self) -> (u64, u64);

    /// Reclaim idle external GPU memory to help satisfy `wanted_bytes`, returning the bytes freed
    /// once the companion has exited and released its VRAM.
    fn reclaim(&self, wanted_bytes: u64) -> u64;
}

/// RAII handle unregistering an [`ExternalVramDonor`] on drop.
#[must_use]
pub struct ExternalVramDonorGuard {
    device: i32,
    id: u64,
}

impl Drop for ExternalVramDonorGuard {
    fn drop(&mut self) {
        let mut map = EXTERNAL_DONORS
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if let Some(list) = map.get_mut(&self.device) {
            list.retain(|(id, _)| *id != self.id);
            if list.is_empty() {
                map.remove(&self.device);
            }
        }
        drop(map);
        #[cfg(target_os = "linux")]
        if let Some(service) = service(self.device) {
            service.table.poke(service.row);
        }
    }
}

pub(crate) fn register_external_vram_donor(
    device: i32,
    donor: Arc<dyn ExternalVramDonor>,
) -> ExternalVramDonorGuard {
    let id = NEXT_EXTERNAL_DONOR_ID.fetch_add(1, Ordering::Relaxed);
    EXTERNAL_DONORS
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .entry(device)
        .or_default()
        .push((id, donor));
    #[cfg(target_os = "linux")]
    if let Some(service) = service(device) {
        service.table.poke(service.row);
    }
    ExternalVramDonorGuard { device, id }
}

fn external_donors(device: i32) -> Vec<Arc<dyn ExternalVramDonor>> {
    EXTERNAL_DONORS
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .get(&device)
        .map(|list| list.iter().map(|(_, donor)| Arc::clone(donor)).collect())
        .unwrap_or_default()
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn external_holdings(device: i32) -> (u64, u64) {
    let mut held = 0u64;
    let mut idle = 0u64;
    for donor in external_donors(device) {
        let (h, i) = donor.holdings();
        held = held.saturating_add(h);
        idle = idle.saturating_add(i.min(h));
    }
    (held, idle)
}

pub(crate) fn reclaim_external(device: i32, wanted: u64) -> u64 {
    if wanted == 0 {
        return 0;
    }
    let mut freed = 0u64;
    for donor in external_donors(device) {
        if freed >= wanted {
            break;
        }
        freed = freed.saturating_add(donor.reclaim(wanted - freed));
    }
    freed
}

/// GPU memory currently held by OS process `pid` on `device`, as reported by NVML.
pub(crate) fn nvml_process_used_bytes(device: i32, pid: u32) -> Option<u64> {
    if pid == 0 {
        return None;
    }
    let uuid = cuda::device_uuid(device).ok()?;
    let nvml = NVML.get_or_init(|| Nvml::init().ok()).as_ref()?;
    let gpu = nvml_device(nvml, &uuid)?;
    let mut max_bytes: Option<u64> = None;
    for process in gpu
        .running_compute_processes()
        .ok()?
        .into_iter()
        .chain(gpu.running_graphics_processes().ok()?)
    {
        if process.pid == pid
            && let UsedGpuMemory::Used(bytes) = process.used_gpu_memory
        {
            max_bytes = Some(max_bytes.map_or(bytes, |prev| prev.max(bytes)));
        }
    }
    max_bytes
}

/// A claimed row until its donor stops serving it. Dropped, the row goes, so no peer waits on it.
#[cfg(target_os = "linux")]
struct Serving(i32, Arc<Service>);

#[cfg(target_os = "linux")]
impl Drop for Serving {
    fn drop(&mut self) {
        SERVICES.lock().unwrap_or_else(|error| error.into_inner()).remove(&self.0);
        self.1.table.leave(self.1.row);
    }
}

#[cfg(target_os = "linux")]
fn service(device: i32) -> Option<Arc<Service>> {
    SERVICES.lock().unwrap_or_else(|error| error.into_inner()).get(&device).cloned()
}

/// Take this process's row on `device`, open its context and start its donor. Idempotent: the
/// first caller's `shared` holds. Dedicated (`shared` false) only means not yielding to foreign
/// programs: every participant donates to every other in both modes.
#[cfg(target_os = "linux")]
pub(crate) fn join(device: i32, shared: bool) -> Result<()> {
    let _joining = JOINING.lock().unwrap_or_else(|error| error.into_inner());
    if working::cooperation_bound(device)? {
        return Ok(());
    }
    // The row comes first: coming up can itself be refused for memory, and then we ask.
    let uuid = cuda::device_uuid(device)?;
    let serving = match Table::open(&uuid).map(|table| table.claim().map(|row| Service { table, row })) {
        Ok(Some(service)) => {
            let service = Arc::new(service);
            SERVICES.lock().unwrap_or_else(|error| error.into_inner()).insert(device, Arc::clone(&service));
            Some(Serving(device, service))
        }
        Ok(None) => { eprintln!("varena: GPU {device}'s ledger is full; this process shares no memory"); None }
        Err(error) => { eprintln!("varena: GPU {device} has no ledger: {error}"); None }
    };
    // Once the context is up, about its cost again must be free: Torch's runtime and first stream come
    // next, where a refusal reaches nobody who could give room (run 31653: an idle H3 left under
    // 700 MiB). Short of it, peers are asked for the rest; a refused context asks for what peers can
    // give. The context's cost is measured as it comes up: what was free before it less what is free
    // after. 3 GiB was asked of peers before, on any card.
    let before = card_free(device);
    let mut last = false;
    loop {
        let started = working::initialize(device);
        let short = match &started {
            Err(Error::Cuda { code: 2, .. }) => Some(0),
            Ok(()) => card_free(device).and_then(|free| {
                let context = before.map_or(0, |before| before.saturating_sub(free));
                came_up(device, uuid, context);
                (free < context).then(|| context - free)
            }),
            Err(_) => None,
        };
        match short {
            Some(short) if !last => last = recover(device, short, Instant::now() + PEER_WAIT) == Recovery::Final,
            _ => break started,
        }
    }?;
    came_up(device, uuid, 0);
    // What other programs hold as this process begins: a wait is only ever for what they took since.
    let _ = others_came(device);
    if let Some(serving) = serving {
        let mut donor = Native::new(device, shared, uuid)?;
        std::thread::Builder::new().name(format!("varena-owner-{device}")).spawn(move || {
            let Serving(_, service) = &serving;
            let served = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| service.table.serve(service.row, &mut donor)));
            eprintln!("varena: GPU {device}'s donor ended: {served:?}");
        }).map_err(|error| Error::Unsupported(format!("donor thread: {error}")))?;
    }
    Ok(())
}

/// The allocating thread, after local reclaim failed and with no lock held.
#[cfg(target_os = "linux")]
pub(crate) fn recover(device: i32, bytes: usize, deadline: Instant) -> Recovery {
    match service(device) {
        Some(service) => service.table.recover(service.row, bytes as u64, deadline),
        None => Recovery::Final,
    }
}

/// Whether this process is in a request on `device`; None with no ledger row to say.
#[cfg(target_os = "linux")]
pub(crate) fn in_request(device: i32) -> Option<bool> {
    service(device).map(|service| service.table.running(service.row))
}

#[cfg(target_os = "linux")]
pub(crate) fn peers_idle(device: i32) -> bool {
    service(device).is_some_and(|service| service.table.peers_idle(service.row))
}

#[cfg(target_os = "linux")]
pub(crate) fn ask_idle_peers(device: i32, bytes: usize) -> bool {
    service(device).is_some_and(|service| service.table.ask_idle_peers(service.row, bytes as u64, Instant::now() + PEER_WAIT))
}

/// Snapshot of other live Cozy holders on `device` from its shared ledger (`cr-364`, `RB-6`).
#[cfg(target_os = "linux")]
pub(crate) fn peer_holders(device: i32) -> Vec<crate::ledger::PeerHolder> {
    service(device).map_or_else(Vec::new, |service| service.table.peer_holders(service.row))
}

/// This process's `(row_started_ns, pid)` wait-cycle tie-break identity on `device` (`RB-6`).
#[cfg(target_os = "linux")]
pub(crate) fn own_waiter_key(device: i32) -> (u64, u32) {
    let started_ns = service(device).map_or(0, |service| service.table.row_started_ns(service.row));
    (started_ns, std::process::id())
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn peer_holders(_device: i32) -> Vec<PeerHolderFallback> {
    Vec::new()
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn own_waiter_key(_device: i32) -> (u64, u32) {
    (0, std::process::id())
}

#[cfg(not(target_os = "linux"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PeerHolderFallback {
    pub pid: u32,
    pub held: u64,
    pub idle: u64,
    pub running: bool,
    pub waiting: bool,
    pub started_ns: u64,
}

/// RAII guard marking this process's ledger row as waiting for `bytes` outside its own reclaim
/// levers so peer waiters detect wait cycles immediately (`cr-364`).
pub(crate) struct WaitingGuard {
    #[cfg(target_os = "linux")]
    device: i32,
}

impl WaitingGuard {
    pub(crate) fn enter(device: i32, bytes: usize) -> Self {
        #[cfg(target_os = "linux")]
        if let Some(service) = service(device) {
            service.table.set_waiting(service.row, (bytes as u64).max(1));
        }
        #[cfg(not(target_os = "linux"))]
        let _ = (device, bytes);
        Self {
            #[cfg(target_os = "linux")]
            device,
        }
    }
}

impl Drop for WaitingGuard {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if let Some(service) = service(self.device) {
            service.table.set_waiting(service.row, 0);
        }
    }
}

/// Ensure at least `needed_bytes` of VRAM are free on `device` by reclaiming local external
/// donors (such as an idle `cozy-llama` sidecar registered via [`register_external_vram_donor`])
/// and asking idle cross-process peers on Linux before a non-`varena` GPU allocation (`cuMemAlloc_v2`,
/// `cuMemCreate`, or spawning an external CUDA child) fails with OOM.
pub(crate) fn ensure_free_from_idle_peers(device: i32, needed_bytes: u64) -> bool {
    let mut reclaimed_any = false;
    for _ in 0..8 {
        let Some(free) = card_free(device) else {
            // Even when NVML is unavailable, still ask local external donors once.
            return reclaimed_any || reclaim_external(device, needed_bytes) > 0;
        };
        if (free as u64) >= needed_bytes {
            break;
        }
        let short = needed_bytes - free as u64;
        let gave_external = reclaim_external(device, short) > 0;
        #[cfg(target_os = "linux")]
        let gave_peers = if gave_external {
            false
        } else {
            ask_idle_peers(device, short as usize)
        };
        #[cfg(not(target_os = "linux"))]
        let gave_peers = false;
        if !gave_external && !gave_peers {
            break;
        }
        reclaimed_any = true;
    }
    reclaimed_any
}

/// A request began or ended on `device`. `work` names the code path it runs, its function and the
/// inputs it gave (None for a Start's or a Load's construction), and an ending one says whether it
/// `completed`. A beginning one makes the
/// driver's room now, from what is idle and finished: a library's first use (a cuFFT plan, a cuDNN
/// engine's code) may come before the request maps anything (var-040).
#[cfg(target_os = "linux")]
pub(crate) fn request_boundary(device: i32, begin: bool, work: Option<&str>, completed: bool) {
    if let Some(service) = service(device) {
        if begin { service.table.request_begin(service.row) } else { service.table.request_end(service.row) }
    }
    let work = work.map(|name| fnv(name.bytes()));
    let (room, own) = expect(device, if begin { Boundary::Begin(work) } else { Boundary::End(work, completed) });
    if begin && let Ok(gpu) = crate::gpu(device) {
        gpu.driver_room_began(room, own);
        let _ = crate::reclaim::free_for_driver(device, room);
    }
}

/// What a process on each GPU is expected to hold outside its books, as read when it came up.
#[cfg(target_os = "linux")]
#[derive(Clone)]
struct Expected {
    uuid: [u8; 16],
    /// Its context's measured cost (`join`): 0 where NVML could not read the card.
    context: usize,
    /// The model set its latest plan runs (`plan_seen`): what it learns under and reads back.
    set: Option<u64>,
    /// The code path of each request running here, and what this process held outside its books as it began.
    running: Vec<(u64, usize)>,
    /// Paths a request completed in this process: their libraries and kernels are loaded here.
    ran: BTreeSet<u64>,
}

#[cfg(target_os = "linux")]
static EXPECTED: Mutex<BTreeMap<i32, Expected>> = Mutex::new(BTreeMap::new());

#[cfg(target_os = "linux")]
#[derive(Clone, Copy)]
enum Boundary {
    None,
    Begin(Option<u64>),
    End(Option<u64>, bool),
}

/// This process is up on `device`, as `expected` read it the first time.
#[cfg(target_os = "linux")]
fn came_up(device: i32, uuid: [u8; 16], context: usize) {
    EXPECTED.lock().unwrap_or_else(|error| error.into_inner()).entry(device)
        .or_insert(Expected { uuid, context, set: None, running: Vec::new(), ran: BTreeSet::new() });
    expect(device, Boundary::None);
}

/// A plan running model set `set` became active on `device`: its learned figure now applies.
/// When a running request's learned first-run growth exceeds `context` (its begin ran before
/// `set` was known), make that room now (`free_for_driver`).
#[cfg(target_os = "linux")]
pub(crate) fn plan_seen(device: i32, set: u64) {
    let (running, context) = {
        let mut table = EXPECTED.lock().unwrap_or_else(|error| error.into_inner());
        let Some(expected) = table.get_mut(&device) else { return };
        if expected.set.replace(set) == Some(set) {
            return;
        }
        (!expected.running.is_empty(), expected.context)
    };
    let (room, _) = expect(device, Boundary::None);
    if running && room > context {
        let _ = crate::reclaim::free_for_driver(device, room);
    }
}

/// FNV-1a, as a plan's model set is.
#[cfg(target_os = "linux")]
fn fnv(bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3))
}

/// One code path of one model set: what its first run grew is learned under it.
#[cfg(target_os = "linux")]
fn first_key(set: u64, work: u64) -> u64 {
    fnv(set.to_le_bytes().into_iter().chain(work.to_le_bytes()))
}

/// The driver's room every map leaves on `device` (`Device::driver_room`), and what this process holds
/// outside its books now, measured (by NVML, else read from the card). The room is the larger of two:
/// - The most a process running this model set on this card held outside its books (learned on this
///   machine, kept across boots), less what this process holds there now. A set this card never ran
///   keeps its context's measured cost: a library's first use loads its code as the driver's own
///   allocation, which what the process holds says nothing of (s16: a cold H3 on a full 4090 with no
///   room failed cuDNN's first audio conv). Learned across every model set, a process inherited
///   another's growth. A fixed 800 MiB was left before, 10-13% of an 8 GB card.
/// - For a request running a code path (a function and the inputs it gave) no request completed in
///   this process: what that path's first completed run grew outside its books on this card, else the
///   context's cost. The same set runs other paths, whose libraries are not loaded yet: an LTX-2.5
///   retake after a text-to-video in one process began with room 0, its learned figure already held,
///   and its first cuFFT plan was refused on a full 4090 (var-040).
/// At a request's end, what this process holds joins what its set learned; a completed one's growth, if
/// it was its path's first here, joins what that path learned. A failed one teaches no growth:
/// one that ended early would teach too little. Read as the process comes up, as a plan becomes active
/// and at each request's boundaries.
#[cfg(target_os = "linux")]
fn expect(device: i32, boundary: Boundary) -> (usize, usize) {
    let Ok(gpu) = crate::gpu(device) else { return (0, 0) };
    // Where NVML can't name this process (a container's nested PID namespace), what it holds outside its
    // books is read from the card: its context, and what lies outside its books now past the least it
    // did. Unread, a 4090's room stood at its context's 391 MiB under an 8 GiB cap for every request,
    // and a prompt LM streamed 20% more a token.
    let measured = split(device).map(|(ours, _)| (ours as usize).saturating_sub(gpu.owned()));
    let floor = gpu.outside_floor.load(Ordering::Acquire);
    let grown = if floor == usize::MAX { 0 } else { gpu.outside.load(Ordering::Acquire).saturating_sub(floor) };
    let (uuid, context, set, own, first, learned) = {
        let mut table = EXPECTED.lock().unwrap_or_else(|error| error.into_inner());
        let Some(expected) = table.get_mut(&device) else { return (0, 0) };
        let own = measured.unwrap_or(expected.context + grown);
        let mut learned = None;
        match boundary {
            Boundary::None => {}
            Boundary::Begin(work) => expected.running.extend(work.map(|work| (work, own))),
            Boundary::End(work, completed) => {
                let ended = work.and_then(|work| expected.running.iter().position(|(running, _)| *running == work));
                if let Some((work, began)) = ended.map(|at| expected.running.swap_remove(at))
                    && completed && expected.ran.insert(work)
                {
                    learned = Some((work, own.saturating_sub(began)));
                }
            }
        }
        let first: Vec<u64> = expected.running.iter().map(|(work, _)| *work)
            .filter(|work| !expected.ran.contains(work)).collect();
        (expected.uuid, expected.context, expected.set, own, first, learned)
    };
    if let Boundary::End(..) = boundary && let Some(set) = set {
        let _ = crate::ledger::held_out_of_books(&uuid, set, own as u64);
        // Never record 0-byte growth: another path in this process may have already loaded the shared
        // library, and writing "0" would suppress cold-process room when this path runs first.
        if let Some((work, growth)) = learned && growth > 0 {
            let _ = crate::ledger::grew_first(&uuid, first_key(set, work), growth as u64);
        }
    }
    let most = set.and_then(|set| crate::ledger::out_of_books(&uuid, set));
    let held = most.map_or(context, |most| (most as usize).saturating_sub(own));
    let loading = first.iter()
        .map(|work| set.and_then(|set| crate::ledger::first_growth(&uuid, first_key(set, *work))).map_or(context, |grew| grew as usize))
        .max().unwrap_or(0);
    let room = held.max(loading);
    gpu.expect_driver(room, measured.unwrap_or(0), context, most.map_or(0, |most| most as usize));
    (room, own)
}

fn nvml_device<'a>(nvml: &'a Nvml, b: &[u8; 16]) -> Option<nvml_wrapper::Device<'a>> {
    let name = format!("{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
    nvml.device_by_uuid(format!("GPU-{name}")).or_else(|_| nvml.device_by_uuid(format!("MIG-{name}"))).ok()
}

static NVML: std::sync::OnceLock<Option<Nvml>> = std::sync::OnceLock::new();

/// The card's free bytes as NVML reads them, which needs no context of ours. None where it can't.
pub(crate) fn card_free(device: i32) -> Option<usize> {
    let uuid = cuda::device_uuid(device).ok()?;
    let nvml = NVML.get_or_init(|| Nvml::init().ok()).as_ref()?;
    Some(nvml_device(nvml, &uuid)?.memory_info().ok()?.free as usize)
}
/// Each device's least memory other programs held, NVML's, from this process's start.
static OTHERS: Mutex<BTreeMap<i32, u64>> = Mutex::new(BTreeMap::new());

/// The card's memory by process, NVML's: this process's and every other's. None unless NVML lists this
/// process under its own pid (in its own PID namespace, as recent drivers translate a container's too).
fn split(device: i32) -> Option<(u64, u64)> {
    let uuid = cuda::device_uuid(device).ok()?;
    let nvml = NVML.get_or_init(|| Nvml::init().ok()).as_ref()?;
    let gpu = nvml_device(nvml, &uuid)?;
    let mut rows = BTreeMap::<u32, u64>::new();
    for process in gpu.running_compute_processes().ok()?.into_iter().chain(gpu.running_graphics_processes().ok()?) {
        let UsedGpuMemory::Used(bytes) = process.used_gpu_memory else { return None };
        let value = rows.entry(process.pid).or_default();
        *value = (*value).max(bytes); // Compute and graphics can report the same process.
    }
    let me = std::process::id();
    let ours = *rows.get(&me)?;
    Some((ours, rows.iter().filter(|(pid, _)| **pid != me).map(|(_, bytes)| *bytes).sum()))
}

/// What other programs took on `device` since this process began, which a wait may get back. This
/// process's own memory beyond its pages (its context, modules, libraries' workspaces) is outside
/// them too and never comes back: NVML splits the card by process where it lists this one, else only
/// peers' ledger rows are known to be another's (var-019: a capped executor waited 300 s for 155 MB
/// that was its own, run 47309).
pub(crate) fn others_came(device: i32) -> usize {
    if let Some((_, others)) = split(device) {
        let mut floors = OTHERS.lock().unwrap_or_else(|error| error.into_inner());
        let floor = floors.entry(device).or_insert(others);
        *floor = (*floor).min(others);
        return others.saturating_sub(*floor) as usize;
    }
    #[cfg(target_os = "linux")]
    {
        service(device).map_or(0, |service| service.table.held_elsewhere_bytes(service.row) as usize)
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}

/// What the driver keeps of this card: NVML counts it and CUDA's total leaves it out (378 MiB of a
/// 12 GiB 3060). Zero when NVML can't say.
pub(crate) fn driver_reservation(device: i32, cuda_total: usize) -> usize {
    let measured = (|| {
        let uuid = cuda::device_uuid(device).ok()?;
        let nvml = NVML.get_or_init(|| Nvml::init().ok()).as_ref()?;
        let total = nvml_device(nvml, &uuid)?.memory_info().ok()?.total as usize;
        total.checked_sub(cuda_total)
    })();
    measured.unwrap_or(0)
}

#[cfg(target_os = "linux")]
struct Native {
    device: i32,
    shared: bool,
    gpu: &'static Device,
    idle: u64,
    asked: bool,
    /// Ticks in a row the card has been short: each asks twice the last.
    short: u32,
    /// The card's use that no row holds, at the last tick.
    foreign: u64,
    nvml: Option<Nvml>,
    uuid: [u8; 16],
    previous: Option<BTreeMap<u32, u64>>,
}

#[cfg(target_os = "linux")]
impl Native {
    fn new(device: i32, shared: bool, uuid: [u8; 16]) -> Result<Self> {
        let host_pids = shared && std::fs::metadata("/proc/self/ns/pid").is_ok_and(|ns| ns.ino() == PID_NS_INIT_INO);
        Ok(Self {
            device,
            shared,
            gpu: crate::gpu(device)?,
            idle: 0,
            asked: false,
            short: 0,
            foreign: 0,
            nvml: if host_pids { Nvml::init().ok() } else { None },
            uuid,
            previous: None,
        })
    }

    fn count_idle(&mut self) -> Result<u64> {
        let mut idle = working::peer::idle_bytes(self.device)?;
        for entry in self.gpu.lock()?.entries.values() {
            let in_use = entry.uses.pins() != 0 || entry.uses.state() == crate::Contents::Loading
                || !self.gpu.joined(entry.uses.unjoined.load(Ordering::Acquire));
            if entry.handle.is_some() && !in_use {
                idle += entry.bytes as u64;
            }
        }
        Ok(idle)
    }

    /// Whether a foreign process just crossed `NEW_PROCESS`. Unknown in a PID namespace.
    fn new_foreign_process(&mut self, table: &Table) -> bool {
        let Some(rows) = self.processes() else {
            self.previous = None;
            return false;
        };
        let peers = table.pids();
        let foreign: BTreeMap<u32, u64> = rows.into_iter().filter(|(pid, _)| !peers.contains(pid)).collect();
        let crossed = self.previous.as_ref().is_some_and(|previous| foreign.iter().any(|(pid, bytes)|
            *bytes >= NEW_PROCESS && previous.get(pid).copied().unwrap_or(0) < NEW_PROCESS));
        self.previous = Some(foreign);
        crossed
    }

    fn processes(&self) -> Option<BTreeMap<u32, u64>> {
        let nvml = self.nvml.as_ref()?;
        let device = nvml_device(nvml, &self.uuid)?;
        let mut rows = BTreeMap::<u32, u64>::new();
        for process in device.running_compute_processes().ok()?.into_iter().chain(device.running_graphics_processes().ok()?) {
            let UsedGpuMemory::Used(bytes) = process.used_gpu_memory else { return None };
            let value = rows.entry(process.pid).or_default();
            *value = (*value).max(bytes); // Compute and graphics can report the same process.
        }
        Some(rows)
    }
}

#[cfg(target_os = "linux")]
impl Donor for Native {
    fn holdings(&mut self) -> (u64, u64) {
        let (ext_held, ext_idle) = external_holdings(self.device);
        let held = (self.gpu.owned() as u64).saturating_add(ext_held);
        // A momentary refusal keeps the last varena idle count: zero would read as nothing left to ask for.
        self.idle = self.count_idle().unwrap_or(self.idle);
        (held, self.idle.saturating_add(ext_idle))
    }

    fn trim(&mut self, bytes: u64) -> u64 {
        let wanted = bytes as usize;
        let released = || self.gpu.released.load(Ordering::Acquire);
        let since = released();
        // A capture or a replay refuses this: the asker comes back while idle memory remains.
        let _ = crate::reclaim_completed(self.device, wanted);
        if released() - since < bytes && cache_owner::requestable(self.device).is_ok_and(|owners| owners != 0) {
            // Only its owners can shrink a cache. Their worker runs them, so a GIL never blocks this thread.
            let key = cache_owner::next_generation().map(|generation| cache_owner::RequestKey { generation });
            if let Ok(Ok(Some(request))) = key.map(|key| cache_owner::request_shrink(self.device, key, wanted)) {
                let _ = request.wait_release(since, Instant::now() + OWNER_WAIT);
            }
        }
        if released() - since < bytes {
            let _ = crate::reclaim::release_high(self.device, wanted);
        }
        let mut total_released = released() - since;
        if total_released < bytes && !in_request(self.device).unwrap_or(false) {
            total_released = total_released.saturating_add(reclaim_external(
                self.device,
                bytes - total_released,
            ));
        }
        total_released
    }

    /// Design §4.6: `free < H` gives back up to `2H - free`, wherever a foreign program or this
    /// card's own fill put it, and speculation regrows at a pass boundary only once `2H` is free.
    /// Sampled only on a shared card with idle bytes: the driver tells no one of another program's use.
    fn tick(&mut self, table: &Table, row: Row, idle: u64) -> Look {
        // Right after a give its taker may not have taken it yet: the next look comes as soon.
        let gave = std::mem::take(&mut self.asked);
        if gave {
            table.stop_asking(row);
        }
        if !self.shared || idle == 0 {
            return Look::Nothing;
        }
        let sample = crate::gate(self.device).and_then(|gate| {
            gate.not_capturing()?;
            working::peer::memory_info(self.device)
        });
        let Ok((free, total)) = sample else { return Look::Sample };
        let (free, total) = (free as u64, total as u64);
        let reserve = (total / 16).max(512 << 20);
        // Short only for memory that isn't ours: a process filling its own weights asks for itself.
        let foreign = (total - free).saturating_sub(table.held());
        let grew = foreign > std::mem::replace(&mut self.foreign, foreign);
        let want = if self.new_foreign_process(table) {
            total
        } else if free < reserve && grew {
            // A shortage that outlasts a give is met in a few ticks, not one gigabyte a tick.
            escalated_shortfall(reserve, free, total, self.short)
        } else {
            0
        };
        let _ = working::peer::pressure(self.device, want != 0, want == 0 && free >= 2 * reserve);
        self.short = if want != 0 { self.short + 1 } else if gave { self.short } else { 0 };
        if want != 0 {
            table.ask(row, want);
            self.asked = true;
        }
        if want != 0 || gave { Look::Short } else { Look::Sample }
    }
}

#[cfg(target_os = "linux")]
fn escalated_shortfall(reserve: u64, free: u64, total: u64, short: u32) -> u64 {
    let base = reserve.saturating_mul(2).saturating_sub(free);
    let scaled = if short >= 64 || base > (u64::MAX >> short) {
        u64::MAX
    } else {
        base << short
    };
    scaled.min(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    #[test]
    fn escalated_shortfall_saturates_without_overflow_for_small_vram() {
        let total = 512u64 << 20; // < 1 GiB
        let reserve = (total / 16).max(512 << 20);
        for short in 0..=80 {
            let want = escalated_shortfall(reserve, 0, total, short);
            assert_eq!(want, total);
        }
        let normal_total = 24u64 << 30;
        let normal_reserve = normal_total / 16;
        assert_eq!(
            escalated_shortfall(normal_reserve, normal_reserve / 2, normal_total, 0),
            normal_reserve * 2 - normal_reserve / 2
        );
        assert_eq!(
            escalated_shortfall(normal_reserve, normal_reserve / 2, normal_total, 64),
            normal_total
        );
    }

    #[test]
    fn external_vram_donor_reports_holdings_reclaims_and_unregisters_on_drop() {
        use std::sync::atomic::AtomicBool;

        struct FakeDonor {
            bytes: AtomicU64,
            busy: AtomicBool,
        }
        impl ExternalVramDonor for FakeDonor {
            fn holdings(&self) -> (u64, u64) {
                let held = self.bytes.load(Ordering::Acquire);
                let idle = if self.busy.load(Ordering::Acquire) { 0 } else { held };
                (held, idle)
            }
            fn reclaim(&self, wanted: u64) -> u64 {
                if wanted == 0 || self.busy.load(Ordering::Acquire) {
                    return 0;
                }
                self.bytes.swap(0, Ordering::AcqRel)
            }
        }

        // Use a dedicated synthetic device ordinal so parallel tests never collide.
        let dev = 9876;
        let donor = Arc::new(FakeDonor {
            bytes: AtomicU64::new(30 << 30),
            busy: AtomicBool::new(true),
        });
        let guard = register_external_vram_donor(dev, donor.clone());
        // Busy donor reports held bytes but 0 idle and refuses reclaim.
        assert_eq!(external_holdings(dev), (30 << 30, 0));
        assert_eq!(reclaim_external(dev, 8 << 30), 0);
        assert_eq!(donor.bytes.load(Ordering::Acquire), 30 << 30);

        // Once idle, donor reports full idle bytes and releases them on reclaim.
        donor.busy.store(false, Ordering::Release);
        assert_eq!(external_holdings(dev), (30 << 30, 30 << 30));
        assert_eq!(reclaim_external(dev, 8 << 30), 30 << 30);
        assert_eq!(external_holdings(dev), (0, 0));

        // Re-arm and verify `ensure_free_from_idle_peers` also reclaims local external donors
        // on Linux (including when NVML is unavailable for a synthetic ordinal).
        donor.bytes.store(12 << 30, Ordering::Release);
        assert!(ensure_free_from_idle_peers(dev, 8 << 30));
        assert_eq!(external_holdings(dev), (0, 0));

        // Re-arm and drop guard: must unregister cleanly.
        donor.bytes.store(12 << 30, Ordering::Release);
        drop(guard);
        assert_eq!(external_holdings(dev), (0, 0));
    }
}
