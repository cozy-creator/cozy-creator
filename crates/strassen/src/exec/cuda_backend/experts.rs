//! A layer's experts in page-locked RAM or in the model's file, and their slots on the card.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

use super::*;
use crate::cuda_ffi::{HostStep, InitProof, LockedPieces, PinnedCounter, RamToLock, StreamHandle, UninitByteSlice};
use crate::ShortAt;
use crate::exec::expert_slots::{self, MOST_LACKED, SMALL_TABLE};
use crate::exec::{cancel, dma_stage::READERS, executor::short_of_ram};

/// Blocks the copy kernel runs on, as in SGLang.
pub(super) const COPY_BLOCKS: i32 = 256;

/// All experts of a layer, a slot's stride apart. The budget for page-locked RAM counts them until they are dropped,
/// which is when their slots leave the card, unless the layer gets another number of them or is streamed for now.
pub(super) struct HostExperts {
    lie: Lie,
    experts: usize,
    stride: u64,
}

enum Lie {
    /// In page-locked RAM.
    Locked(PinnedHostBuf),
    /// In the model's file, of which RAM holds nothing that other programs couldn't have.
    InFile(Arc<InFile>),
}

/// Threads that read, for as long as experts lie in the file: a step would start as many for every layer.
struct Readers {
    at_work: Arc<(Mutex<Reading>, Condvar, Condvar)>,
    one: Mutex<()>,
}

type Job = Arc<dyn Fn(usize) + Send + Sync>;

#[derive(Default)]
struct Reading {
    job: Option<Job>,
    next: usize,
    of: usize,
    left: usize,
    over: bool,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Readers {
    fn start() -> std::io::Result<Self> {
        let at_work = Arc::new((Mutex::new(Reading::default()), Condvar::new(), Condvar::new()));
        let readers = Self { at_work, one: Mutex::new(()) };
        for _ in 1..READERS {
            let at_work = Arc::clone(&readers.at_work);
            std::thread::Builder::new().name("expert-reader".into()).spawn(move || Self::read(&at_work, true))?;
        }
        Ok(readers)
    }

    /// Does what is to do. `stay`: and waits for more until all is over.
    fn read((reading, more, done): &(Mutex<Reading>, Condvar, Condvar), stay: bool) {
        let mut now = lock(reading);
        while !now.over {
            if let Some(job) = now.job.clone().filter(|_| now.next < now.of) {
                let at = now.next;
                now.next += 1;
                drop(now);
                // Whoever waits for it waits for all, so a panic mustn't take one away. The job tells of it by what it leaves out.
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job(at)));
                now = lock(reading);
                now.left -= 1;
                if now.left == 0 {
                    now.job = None;
                    done.notify_all();
                }
            } else if stay {
                now = more.wait(now).unwrap_or_else(PoisonError::into_inner);
            } else {
                return;
            }
        }
    }

    /// Runs `job` for 0 to `of`, on this thread too.
    fn run(&self, of: usize, job: Job) {
        let _one = lock(&self.one);
        let (reading, more, done) = &*self.at_work;
        *lock(reading) = Reading { job: Some(job), next: 0, of, left: of, over: false };
        more.notify_all();
        Self::read(&self.at_work, false);
        let mut now = lock(reading);
        while now.left > 0 {
            now = done.wait(now).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

impl Drop for Readers {
    fn drop(&mut self) {
        lock(&self.at_work.0).over = true;
        self.at_work.1.notify_all();
    }
}

/// The way from the file to the card: a few pieces of page-locked RAM, each for an expert. All layers of an engine share it, as they run
/// one after another on one stream.
pub(super) struct FileWay {
    pieces: LockedPieces,
    readers: Readers,
}

impl FileWay {
    /// The one there is, or another in its place if it hasn't room for experts of `stride` bytes.
    pub(super) fn of<'a>(way: &'a mut Option<Arc<Self>>, cuda: &CudaEngineInner, stride: usize) -> Result<&'a Arc<Self>, ExecError> {
        if way.as_ref().is_none_or(|way| !way.pieces.have_room_for(stride)) {
            *way = None;
            room_in_ram(MOST_LACKED * stride)?;
            let budget = varena::global_pinned_host_budget();
            let pieces = LockedPieces::new(cuda.driver_arc(), MOST_LACKED, stride, budget);
            let pieces = pieces.map_err(|e| map_strassen_err("the way of experts from the file", 0, e))?;
            let pieces = pieces.ok_or_else(|| no_ram(MOST_LACKED * stride))?;
            *way = Some(Arc::new(Self { pieces, readers: Readers::start().map_err(|e| refused(e.to_string()))? }));
        }
        Ok(way.as_ref().expect("made above"))
    }
}

/// Of each part of the experts, an expert's bytes and where the part lies.
type Files = Vec<(usize, Vec<(Arc<std::fs::File>, u64, usize)>)>;

struct InFile {
    parts: Files,
    /// An expert's bytes in a slot. Layers differ in it, and the copy kernel wants the pieces as far apart as the slots.
    stride: usize,
    way: Arc<FileWay>,
    /// Something couldn't be read. The run it was for finds that at its end, and nothing more is read until then.
    failed: Arc<AtomicBool>,
}

impl InFile {
    /// `None` if they aren't all plain in files, as adapted ones or those of an encrypted store.
    fn files(parts: Vec<(LoadedWeightBytes, usize)>) -> Option<Files> {
        let spans = |data| match data {
            LoadedWeightBytes::Spans { spans, adapters: None, .. } => Some(spans),
            _ => None,
        };
        let file = |span| match span {
            WeightSpan::FileSlice { file, offset, length } => Some((file, offset, length)),
            _ => None,
        };
        parts.into_iter().map(|(data, len)| Some((len, spans(data)?.into_iter().map(file).collect::<Option<Vec<_>>>()?))).collect()
    }

    /// Where `expert` lies: a file, the offset there, the offset in its slot, the bytes.
    fn each(parts: &Files, expert: usize, mut to: impl FnMut(&std::fs::File, u64, usize, usize) -> std::io::Result<()>) -> std::io::Result<()> {
        let mut slot = 0;
        for (len, files) in parts {
            let (mut at, mut left) = (expert * len, *len);
            for (file, offset, length) in files {
                if at >= *length {
                    at -= length;
                    continue;
                }
                let n = left.min(length - at);
                to(file, offset + at as u64, slot + len - left, n)?;
                (at, left) = (0, left - n);
                if left == 0 {
                    break;
                }
            }
            if left > 0 {
                return Err(std::io::ErrorKind::UnexpectedEof.into());
            }
            slot += len;
        }
        Ok(())
    }

    /// Reads up to [`MOST_LACKED`] `experts` into the first pieces, one behind the other.
    fn read(self: &Arc<Self>, experts: Vec<usize>) {
        if experts.is_empty() || self.failed.load(Ordering::Acquire) {
            return;
        }
        // All of them first, so that the disk has them in one go.
        for &expert in &experts {
            let _ = Self::each(&self.parts, expert, |file, offset, _, n| {
                platform::durable::will_need(file, offset, n as u64);
                Ok(())
            });
        }
        self.way.pieces.lay_out(self.stride);
        let (this, of) = (Arc::clone(self), experts.len());
        let done = Arc::new(AtomicU32::new(0));
        let read = Arc::clone(&done);
        self.way.readers.run(of, Arc::new(move |i| {
            let one = this.way.pieces.fill(i, |piece| {
                Self::each(&this.parts, experts[i], |file, offset, at, n| cozytensors::direct::read_file_exact_at(file, &mut piece[at..][..n], offset))
            });
            match one {
                Ok(()) => drop(read.fetch_add(1, Ordering::AcqRel)),
                Err(err) => tracing::warn!("an expert can't be read from the model's file: {err}"),
            }
        }));
        if done.load(Ordering::Acquire) as usize != of {
            self.failed.store(true, Ordering::Release);
        }
    }
}

/// What belongs to a layer's room on the card.
pub(super) struct SlotRoom {
    all: Arc<HostExperts>,
    slots: usize,
    /// What a captured step does on the host if the experts lie in the file. With the room it goes only after the graphs that name it.
    from_file: Option<HostStep>,
    /// Steps that found too few slots, and how many of them have been reported.
    without_slot: PinnedCounter,
    reported: AtomicU32,
}

impl HostExperts {
    /// What they take of RAM.
    pub(super) fn bytes(&self) -> u64 {
        if self.are_in_file() { 0 } else { self.stride * self.experts as u64 }
    }

    pub(super) fn are_in_file(&self) -> bool {
        matches!(self.lie, Lie::InFile(_))
    }

    /// Whether some couldn't be read since this was last asked.
    fn failed(&self) -> bool {
        matches!(&self.lie, Lie::InFile(file) if file.failed.swap(false, Ordering::AcqRel))
    }
}

fn refused(detail: String) -> ExecError {
    ExecError::Backend { context: "experts in RAM".into(), detail }
}

fn read_at(from: &LoadedWeightBytes, at: usize, dst: UninitByteSlice<'_>) -> Result<InitProof, ExecError> {
    let len = dst.len();
    let spans = match from {
        LoadedWeightBytes::ReadonlyArc(a) => return Ok(dst.copy_from(&(**a).as_ref()[at..][..len])),
        LoadedWeightBytes::Spans { adapters: Some(a), .. } => {
            return Err(refused(format!("{} is adapted, which only the card can do", a.name())));
        }
        LoadedWeightBytes::Spans { spans, .. } => spans,
    };
    let (mut at, mut left, mut done) = (at, dst, InitProof::empty());
    for span in spans {
        if at >= span.len() {
            at -= span.len();
            continue;
        }
        let n = left.len().min(span.len() - at);
        let (now, rest) = left.split_at(n);
        let read = match span {
            WeightSpan::FileSlice { file, offset, .. } => {
                now.read_exact_at(file, offset + at as u64).map_err(|e| refused(e.to_string()))?
            }
            WeightSpan::Inline(bytes) => now.copy_from(&bytes[at..][..n]),
            WeightSpan::Nvfp4Scales(_) | WeightSpan::ZeroPad(_) => return Err(refused("not one packed tensor".into())),
        };
        (at, left, done) = (0, rest, done.combine(read));
    }
    if left.is_empty() { Ok(done) } else { Err(refused("the file ends early".into())) }
}

/// Reads the experts from `first` on, as many as `left` holds with `stride` bytes for each. `parts` have a length for each
/// expert.
fn read_from(
    first: usize,
    parts: &[(LoadedWeightBytes, usize)],
    stride: usize,
    mut left: UninitByteSlice<'_>,
) -> Result<InitProof, ExecError> {
    let mut done = InitProof::empty();
    for expert in first..first + left.len() / stride {
        cancel::check()?;
        let (mut slot, rest) = left.split_at(stride);
        for (data, len) in parts {
            let (part, after) = slot.split_at(*len);
            done = done.combine(read_at(data, expert * len, part)?);
            slot = after;
        }
        done = done.combine(slot.zero());
        left = rest;
    }
    Ok(done)
}

/// [`read_from`] the first one, by several threads.
fn fill(parts: &[(LoadedWeightBytes, usize)], stride: usize, all: UninitByteSlice<'_>) -> Result<InitProof, ExecError> {
    let each = (all.len() / stride).div_ceil(READERS);
    std::thread::scope(|threads| {
        let (mut readers, mut left, mut first) = (Vec::new(), all, 0);
        while !left.is_empty() {
            let bytes = (each * stride).min(left.len());
            let (now, rest) = left.split_at(bytes);
            let read = cancel::carried(move || read_from(first, parts, stride, now));
            let reader = std::thread::Builder::new().name("expert-reader".into()).spawn_scoped(threads, read);
            readers.push(reader.map_err(|e| refused(e.to_string()))?);
            (left, first) = (rest, first + each);
        }
        readers.into_iter().try_fold(InitProof::empty(), |done, reader| {
            let read = reader.join().unwrap_or_else(|_| Err(refused("a reader panicked".into())))?;
            Ok(done.combine(read))
        })
    })
}

/// Whether `bytes` of experts fit in page-locked RAM, asked before the first is read. Idle models make way for them.
pub(super) fn room_in_ram(bytes: usize) -> Result<(), ExecError> {
    let ram = varena::global_pinned_host_budget();
    if bytes == 0 || ram.or_from_idle(bytes, || ram.try_reserve_live_for_alloc(bytes)).is_some() {
        Ok(())
    } else {
        Err(no_ram(bytes))
    }
}

fn no_ram(bytes: usize) -> ExecError {
    let left = varena::ledger::host::admission(&varena::ledger::host::budget());
    ExecError::OutOfPinnedRam { context: "a mixture's experts".into(), short: refused_by(ShortAt::Experts, bytes, left, varena::global_pinned_host_budget()) }
}

/// What refused: the RAM that the machine has `left` now, which is asked first, or else `budget`'s limit.
pub(super) fn refused_by(at: ShortAt, bytes: usize, left: i64, budget: &varena::PinnedHostBudget) -> Shortage {
    let short = short_of_ram(at, bytes, budget);
    match u64::try_from(left).unwrap_or(0) {
        left if left < bytes as u64 => Shortage { free: short.free.map(|free| free.min(left)), limit: None, ..short },
        _ => short,
    }
}

/// Page-locked RAM for all experts of a layer, with `parts` in it, or zeros if there are none. It is filled before it is
/// locked: locking RAM that nothing has touched takes far longer.
fn in_locked_ram(
    cuda: &CudaEngineInner,
    slots: &ExpertSlots,
    experts: usize,
    parts: &[(LoadedWeightBytes, usize)],
) -> Result<HostExperts, ExecError> {
    let stride = slots.stride as usize;
    let bytes = stride * experts;
    let mut ram = RamToLock::try_alloc(bytes, varena::global_pinned_host_budget()).ok_or_else(|| no_ram(bytes))?;
    let filled = fill(parts, stride, ram.as_uninit())?;
    let buf = ram.lock(cuda.driver_arc(), filled).map_err(|e| map_strassen_err(&slots.room.key, bytes as u64, e))?;
    Ok(HostExperts { lie: Lie::Locked(buf), experts, stride: slots.stride })
}

/// Reads all experts of a layer into page-locked RAM, or finds out where they lie if there's a `way` from the file.
pub(super) fn read(
    cuda: &CudaEngineInner,
    slots: &ExpertSlots,
    weights: &MoeExpertWeights,
    experts: usize,
    way: Option<&Arc<FileWay>>,
    source: impl Fn(&WeightRef) -> Result<LoadedWeightBytes, ExecError>,
) -> Result<HostExperts, ExecError> {
    let parts = parts(weights, experts, source)?;
    let Some(way) = way else { return in_locked_ram(cuda, slots, experts, &parts) };
    let parts = InFile::files(parts).ok_or_else(|| refused("they aren't plain in a file".into()))?;
    let file = InFile { parts, stride: slots.stride as usize, way: Arc::clone(way), failed: Arc::default() };
    Ok(HostExperts { lie: Lie::InFile(Arc::new(file)), experts, stride: slots.stride })
}

/// What there is of each part of the experts, and an expert's bytes in it.
fn parts(
    weights: &MoeExpertWeights,
    experts: usize,
    source: impl Fn(&WeightRef) -> Result<LoadedWeightBytes, ExecError>,
) -> Result<Vec<(LoadedWeightBytes, usize)>, ExecError> {
    let mut parts = Vec::new();
    for w in weights.parts() {
        let data = source(w)?;
        if data.len() as u64 != w.bytes {
            return Err(ExecError::ByteLengthMismatch {
                context: format!("experts '{}'", w.key),
                expected: w.bytes as usize,
                actual: data.len(),
            });
        }
        parts.push((data, w.bytes as usize / experts));
    }
    Ok(parts)
}

/// Copies all experts of a layer from the card, where `held` has their parts, into page-locked RAM.
fn copy_from_card(
    cuda: &CudaEngineInner,
    slots: &ExpertSlots,
    experts: usize,
    held: &[CuDevicePtr],
) -> Result<HostExperts, ExecError> {
    let err = |e| map_strassen_err(&slots.room.key, slots.stride * experts as u64, e);
    cuda.bind_thread_context().map_err(err)?;
    let mut all = in_locked_ram(cuda, slots, experts, &[])?;
    let parts: Vec<_> = held.iter().zip(slots.parts).map(|(&at, len)| (at, len as usize)).collect();
    let Lie::Locked(buf) = &mut all.lie else { return Err(refused("not in RAM".into())) };
    buf.copy_rows_from_device(experts, slots.stride as usize, &parts, cuda.compute_stream()).map_err(err)?;
    Ok(all)
}

/// Makes room on the card for a layer's slots, all empty. Returns the bytes too.
pub(super) fn make_room(
    cuda: &CudaEngineInner,
    slots: &ExpertSlots,
    all: Arc<HostExperts>,
) -> Result<(PinnedWeightBuf, u64), ExecError> {
    let stream = cuda.compute_stream();
    let err = |e| map_strassen_err(&slots.room.key, slots.room.bytes, e);
    let (end, tail) = (slots.room.bytes as usize, GGML_WEIGHT_TAIL_BYTES as usize);
    let room = DeviceBuf::alloc_on_stream(cuda.driver_arc(), cuda.device(), end + tail, stream).map_err(err)?;
    let at = room.ptr_at(end).map_err(err)?;
    cuda.driver_arc().memset_d8_on_stream(at, 0, tail, stream).map_err(err)?;
    let mut held = PinnedWeightBuf::owned(Arc::new(room), None, false, None, None, None, false);
    let without_slot = PinnedCounter::new(cuda.driver_arc()).map_err(err)?;
    let from_file = match &all.lie {
        Lie::Locked(_) => None,
        Lie::InFile(file) => {
            let (file, experts) = (Arc::clone(file), all.experts);
            let work = Box::new(move |table: &[i32], small: &mut [i32]| {
                let read = std::panic::AssertUnwindSafe(|| file.read(expert_slots::lacked(table, experts, small)));
                if std::panic::catch_unwind(read).is_err() {
                    file.failed.store(true, Ordering::Release);
                }
            });
            let step = HostStep::new(cuda.driver_arc(), cuda.device(), stream, slots.first() as usize / 4, SMALL_TABLE, work);
            Some(step.map_err(err)?)
        }
    };
    held.experts = Some(SlotRoom { all, slots: slots.count, from_file, without_slot, reported: AtomicU32::new(0) });
    empty(&held, stream)?;
    Ok((held, (end + tail) as u64))
}

/// The layers whose experts are in page-locked RAM, by the key of their up projection.
pub(super) fn in_ram(state: &CudaExecState) -> impl Iterator<Item = ((&str, &str), &HostExperts)> {
    let for_slots = state.pinned.iter().filter_map(|(room, held)| {
        let (layer, _) = room.1.split_once(ROOM)?;
        Some(((&*room.0, layer), &*held.experts.as_ref()?.all))
    });
    state.experts_in_ram.iter().map(|(key, all)| ((&*key.0, &*key.1), &**all)).chain(for_slots).filter(|(_, all)| !all.are_in_file())
}

/// Whether one of the weights on the card is a layer's slots.
pub(super) fn has_slots(pinned: &PinnedWeightCache<PinnedWeightBuf>) -> bool {
    pinned.iter().any(|(_, held)| held.experts.is_some())
}

/// Whether a plan's weights are those of a model that has slots, on the card or in this plan.
pub(super) fn beside_slots(pinned: &PinnedWeightCache<PinnedWeightBuf>, plan: &BTreeMap<WeightKey, WeightRef>) -> bool {
    let held = pinned.iter().filter(|(_, held)| held.experts.is_some()).map(|(key, _)| key);
    held.chain(plan.keys().filter(|key| key.1.contains(ROOM))).any(|room| plan.keys().any(|key| key.0 == room.0))
}

/// Empties the table of a layer's slots, if `held` is one.
pub(super) fn empty(held: &PinnedWeightBuf, stream: StreamHandle) -> Result<(), ExecError> {
    let Some(x) = &held.experts else { return Ok(()) };
    let table = SlotTable::empty(x.slots, x.all.experts).to_bytes();
    held.buf.upload_at_sync(0, &table, stream).map_err(|e| map_strassen_err("empty expert slots", 0, e))
}

/// Begins a run; if the last one stopped early, every table is emptied first.
pub(super) fn begin_run(
    cuda: &CudaEngineInner,
    mark: &mut RunMark,
    pinned: &PinnedWeightCache<PinnedWeightBuf>,
) -> Result<(), ExecError> {
    if mark.begin() {
        for (_, held) in pinned.iter() {
            empty(held, cuda.compute_stream())?;
            if let Some(room) = &held.experts {
                // That run may have ended before it was asked for.
                room.all.failed();
            }
        }
    }
    Ok(())
}

/// Ends a run that did all it was to do, unless a step found too few slots: it computed with a wrong expert.
pub(super) fn finish_run(
    cuda: &CudaEngineInner,
    mark: &mut RunMark,
    pinned: &PinnedWeightCache<PinnedWeightBuf>,
) -> Result<(), ExecError> {
    let rooms: Vec<_> = pinned.iter().filter_map(|(key, held)| Some((key, held.experts.as_ref()?))).collect();
    if !rooms.is_empty() {
        cuda.sync_compute_stream().map_err(|e| map_strassen_err("experts in slots", 0, e))?;
    }
    let mut short = None;
    // Every layer is asked, or the next run would end for what this one met.
    if rooms.iter().filter(|(_, x)| x.all.failed()).count() > 0 {
        // The step computed with other experts than it picked, and the run doesn't count as done, so all tables are emptied.
        return Err(refused("some couldn't be read from the model's file".into()));
    }
    for (key, x) in rooms {
        let steps = x.without_slot.get();
        if x.reported.swap(steps, Ordering::Relaxed) != steps {
            short = Some((key, x.slots));
        }
    }
    if let Some((key, slots)) = short {
        let detail = format!("a step picked more experts than the {slots} slots hold");
        return Err(ExecError::Backend { context: key.1.clone(), detail });
    }
    mark.finish();
    Ok(())
}

/// The slots of the layer that is running.
pub(super) struct Slots<'a> {
    of: &'a ExpertSlots,
    held: &'a PinnedWeightBuf,
    room: &'a SlotRoom,
}

impl<'a> Slots<'a> {
    pub(super) fn of(state: &'a CudaExecState, slots: Option<&'a ExpertSlots>) -> Result<Option<Self>, ExecError> {
        let Some(of) = slots else { return Ok(None) };
        let held = state.pinned.get(&of.room.scoped_cache_key());
        let found = held.and_then(|held| Some(Self { of, held, room: held.experts.as_ref()? }));
        found.map(Some).ok_or_else(|| ExecError::MissingWeight { slot: of.room.slot.clone(), key: of.room.key.clone() })
    }

    pub(super) fn count(&self) -> usize {
        self.of.count
    }

    pub(super) fn stride(&self) -> u64 {
        self.of.stride
    }

    /// The first slot's gate, up or down.
    pub(super) fn part(&self, part: usize) -> CuDevicePtr {
        self.held.ptr() + self.of.first() + self.of.parts[..part].iter().sum::<u64>()
    }

    /// Puts the experts `ids` names on the card and changes the ids to slots, on the card's own time.
    pub(super) fn bring(
        &self,
        cuda: &CudaEngineInner,
        ids: CuDevicePtr,
        tokens: usize,
        top_k: usize,
        stream: StreamHandle,
    ) -> Result<(), ExecError> {
        let (table, experts) = (self.held.ptr(), self.room.all.experts as i32);
        let err = |e| map_strassen_err(&self.of.room.key, 0, e);
        cuda.ops()
            .moe_expert_assign(ids, table, &self.room.without_slot, tokens as i32, top_k as i32, experts, experts, stream)
            .map_err(err)?;
        #[cfg(test)]
        tests::stop_before_a_copy()?;
        let (from, table, experts) = match (&self.room.all.lie, &self.room.from_file) {
            (Lie::Locked(buf), _) => (buf, table, experts),
            (Lie::InFile(file), Some(step)) => (file.way.pieces.buf(), step.queue(table).map_err(err)?, MOST_LACKED as i32),
            (Lie::InFile(_), None) => return Err(refused("no way from the file".into())),
        };
        cuda.ops().moe_expert_fill(from, self.part(0), table, self.of.stride, experts, COPY_BLOCKS, stream).map_err(err)
    }

    pub(super) fn table(&self, stream: StreamHandle) -> Result<SlotTable, ExecError> {
        let mut bytes = vec![0; self.of.first() as usize];
        let read = self.held.buf.download_at_sync(0, &mut bytes, stream);
        read.map_err(|e| map_strassen_err(&self.of.room.key, 0, e))?;
        Ok(SlotTable::from_bytes(&bytes, self.room.all.experts))
    }

    pub(super) fn set_table(&self, table: &SlotTable, stream: StreamHandle) -> Result<(), ExecError> {
        let write = self.held.buf.upload_at_sync(0, &table.to_bytes(), stream);
        write.map_err(|e| map_strassen_err(&self.of.room.key, 0, e))
    }

    /// Puts each of the experts into its slot.
    pub(super) fn copy(&self, cuda: &CudaEngineInner, placed: &[(usize, usize)], stream: StreamHandle) -> Result<(), ExecError> {
        let stride = self.of.stride as usize;
        let err = |e| map_strassen_err(&self.of.room.key, stride as u64, e);
        let copy = |from: &PinnedHostBuf, at: usize, slot: usize| {
            #[cfg(test)]
            tests::stop_before_a_copy()?;
            let to = self.of.first() as usize + slot * stride;
            self.held.buf.upload_at_from_pinned_async(to, from, at * stride, stride, stream).map_err(err)
        };
        let file = match &self.room.all.lie {
            Lie::Locked(buf) => return placed.iter().try_for_each(|&(expert, slot)| copy(buf, expert, slot)),
            Lie::InFile(file) => file,
        };
        for some in placed.chunks(MOST_LACKED) {
            // The card may still copy what was in the pieces before.
            cuda.sync_compute_stream().map_err(err)?;
            cancel::check()?;
            file.read(some.iter().map(|&(expert, _)| expert).collect());
            some.iter().enumerate().try_for_each(|(at, &(_, slot))| copy(file.way.pieces.buf(), at, slot))?;
        }
        Ok(())
    }
}

impl LiveExecBackend {
    /// Whether the experts of `layers` lie plain in files.
    pub(super) fn experts_are_in_files(&self, layers: &[ExpertLayer]) -> bool {
        // A captured step is of eight tokens at most, and has a piece for each expert that they can pick.
        if layers.iter().any(|layer| 8 * layer.top_k > MOST_LACKED) {
            return false;
        }
        let load = |w: &WeightRef| load_weight_for_dma_ref(&self.host_weights, self.weight_source.as_deref(), w);
        layers.iter().all(|layer| parts(&layer.weights, layer.experts, load).is_ok_and(|parts| InFile::files(parts).is_some()))
    }

    /// Without any slots left on the card, the way from the file goes as well.
    pub(super) fn leave_file_way(&mut self) {
        let Some(state) = self.cuda_state.as_mut().filter(|state| !has_slots(&state.pinned)) else { return };
        state.experts_in_ram.retain(|_, all| !all.are_in_file());
        self.expert_file_way = None;
    }

    /// Holds the way from the file ready. False if there is no RAM even for that.
    pub(crate) fn hold_file_way(&mut self, layers: &[ExpertLayer]) -> bool {
        let stride = layers.iter().map(|layer| layer.slots.stride as usize).max().unwrap_or(0);
        let err = |e| map_strassen_err("experts from the file", 0, e);
        let held = self.engine.cuda_inner().map_err(err).and_then(|cuda| {
            cuda.bind_thread_context().map_err(err)?;
            FileWay::of(&mut self.expert_file_way, cuda, stride).map(drop)
        });
        held.inspect_err(|err| tracing::warn!("experts can't be read from the file: {err}")).is_ok()
    }

    /// The bytes of RAM that have yet to be page-locked for the experts of `layers`.
    pub(super) fn ram_missing_for(&self, layers: &[ExpertLayer]) -> u64 {
        layers.iter().filter(|layer| !self.has_experts_in_ram(layer)).map(ExpertLayer::bytes_in_ram).sum()
    }

    /// Takes experts off the card where `layers` keeps them in another way: in that many slots, or all on the card. What
    /// new slots need is kept in RAM, copied from the card if it isn't there yet. While layers are streamed instead, those
    /// in RAM stay there for when they come back, but only if as much again is free: streaming wants the files in RAM.
    /// Nothing had to leave for want of memory, so it isn't counted as evicted.
    pub(crate) fn keep_experts<'a>(
        &mut self,
        layers: impl Iterator<Item = (&'a MoeExpertWeights, usize, Option<&'a ExpertSlots>)>,
    ) {
        let ram = if self.experts_streamed { self.ram_for_experts() } else { 0 };
        let Some(state) = self.cuda_state.as_mut() else { return };
        let stay = ram / 2 > in_ram(state).map(|(_, all)| all.bytes()).sum::<u64>();
        let mut leave = BTreeSet::new();
        let rooms = state.pinned.iter().filter_map(|(room, held)| Some((room, held.experts.as_ref()?)));
        let rooms: Vec<_> = rooms.collect();
        // What lies otherwise than it should now has to be read another time, also into as many slots.
        let in_file = self.experts_in_file;
        state.experts_in_ram.retain(|_, all| all.are_in_file() == in_file);
        for (weights, experts, slots) in layers {
            let as_it_should = |held: &PinnedWeightBuf| held.experts.as_ref().is_some_and(|room| room.all.are_in_file() == in_file);
            if slots.is_some_and(|s| state.pinned.get(&s.room.scoped_cache_key()).is_some_and(as_it_should)) {
                continue;
            }
            let key = weights.up_proj.scoped_cache_key();
            let of_layer = |room: &WeightKey| room.0 == key.0 && room.1.split_once(ROOM).is_some_and(|(of, _)| of == key.1);
            let other = rooms.iter().find(|(room, _)| of_layer(room));
            leave.extend(other.map(|&(room, _)| room.clone()));
            if let Some((_, held)) = other.filter(|(_, held)| held.all.are_in_file() == in_file) {
                state.experts_in_ram.insert(key.clone(), Arc::clone(&held.all));
            }
            let Some(slots) = slots else {
                if !stay {
                    state.experts_in_ram.remove(&key);
                }
                continue;
            };
            let on_card: Vec<_> = weights.parts().map(WeightRef::scoped_cache_key).collect();
            let held: Option<Vec<_>> = on_card.iter().map(|part| state.pinned.get(part).map(|held| held.ptr())).collect();
            if let Some(held) = held.filter(|_| !in_file && !state.experts_in_ram.contains_key(&key)) {
                let cuda = self.engine.cuda_inner().map_err(|e| map_strassen_err("experts in RAM", 0, e));
                match cuda.and_then(|cuda| copy_from_card(cuda, slots, experts, &held)) {
                    Ok(all) => drop(state.experts_in_ram.insert(key, Arc::new(all))),
                    Err(err) => tracing::warn!("experts have to be read from the file again: {err}"),
                }
            }
            leave.extend(on_card.into_iter().filter(|part| state.pinned.contains_key(part)));
        }
        // The next slots need it again.
        let way = self.expert_file_way.take().filter(|_| in_file);
        if !leave.is_empty() {
            self.evict_pinned(|pinned| pinned.evict_where(|key| leave.contains(key)));
        }
        self.expert_file_way = way;
    }

    /// For each layer with slots: its key, the experts copied in and picked since its slots were last empty, and an
    /// expert's bytes.
    pub fn expert_copies(&self) -> Result<Vec<(String, u32, u32, u64)>, ExecError> {
        let Some(state) = &self.cuda_state else { return Ok(Vec::new()) };
        let cuda = self.engine.cuda_inner().map_err(|e| map_strassen_err("expert_copies", 0, e))?;
        cuda.bind_thread_context().map_err(|e| map_strassen_err("expert_copies", 0, e))?;
        let layers = state.pinned.iter().filter_map(|(key, held)| Some((key, held, held.experts.as_ref()?)));
        let counts = layers.map(|(key, held, x)| {
            let mut bytes = vec![0; SlotTable::empty(x.slots, x.all.experts).to_bytes().len()];
            let read = held.buf.download_at_sync(0, &mut bytes, cuda.compute_stream());
            read.map_err(|e| map_strassen_err("expert_copies", 0, e))?;
            let (copied, picked) = SlotTable::from_bytes(&bytes, x.all.experts).copied_and_picked();
            Ok((key.1.clone(), copied, picked, x.all.stride))
        });
        counts.collect()
    }
}

#[cfg(test)]
mod tests;
