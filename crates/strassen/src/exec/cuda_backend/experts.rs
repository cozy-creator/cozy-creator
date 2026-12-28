//! A layer's experts in page-locked RAM, and their slots on the card.

use std::sync::atomic::{AtomicU32, Ordering};

use super::*;
use crate::cuda_ffi::{InitProof, PinnedCounter, RamToLock, StreamHandle, UninitByteSlice};
use crate::ShortAt;
use crate::exec::{cancel, dma_stage::READERS, executor::short_of_ram};

/// Blocks the copy kernel runs on, as in SGLang.
pub(super) const COPY_BLOCKS: i32 = 256;

/// All experts of a layer, a slot's stride apart. The budget for page-locked RAM counts them until they are dropped,
/// which is when their slots leave the card, unless the layer gets another number of them or is streamed for now.
pub(super) struct HostExperts {
    buf: PinnedHostBuf,
    experts: usize,
    stride: u64,
    /// The layer's weights, and an expert's bytes of each. In every slot they lie one behind the other.
    parts: Vec<(WeightKey, usize)>,
}

/// A layer whose experts go into RAM with its first copy to the card, as it's streamed and there's room for them.
pub(super) struct ToRead {
    weights: MoeExpertWeights,
    slots: ExpertSlots,
    experts: usize,
}

/// What belongs to a layer's room on the card.
pub(super) struct SlotRoom {
    all: Arc<HostExperts>,
    slots: usize,
    /// Steps that found too few slots, and how many of them have been reported.
    without_slot: PinnedCounter,
    reported: AtomicU32,
}

impl ToRead {
    pub(super) fn of(layer: &ExpertLayer) -> Self {
        Self { weights: layer.weights.clone(), slots: layer.slots.clone(), experts: layer.experts }
    }

    /// The weight slot of its model.
    pub(super) fn slot(&self) -> &String {
        &self.weights.up_proj.slot
    }
}

impl HostExperts {
    pub(super) fn bytes(&self) -> u64 {
        self.stride * self.experts as u64
    }

    /// Where the first expert's piece of `weight` lies, and its bytes.
    fn part(&self, weight: &WeightKey) -> Option<(usize, usize)> {
        let before = self.parts.iter().take_while(|(key, _)| key != weight).map(|(_, bytes)| bytes).sum();
        self.parts.iter().find(|(key, _)| key == weight).map(|&(_, bytes)| (before, bytes))
    }
}

/// Starts to copy all of `weight` to `at` in `dst` from the experts in RAM, for a layer that is streamed. The card puts it together
/// itself, from a piece of each expert (cr-767). False if the experts of its layer aren't there.
pub(super) fn stream_from_ram(
    cuda: &CudaEngineInner,
    in_ram: &BTreeMap<WeightKey, Arc<HostExperts>>,
    copies: &mut LockedCopies,
    weight: &WeightRef,
    dst: &DeviceBuf,
    at: usize,
) -> Result<bool, ExecError> {
    if in_ram.is_empty() {
        return Ok(false);
    }
    let key = weight.scoped_cache_key();
    let Some((all, (from, bytes))) = in_ram.values().find_map(|all| Some((all, all.part(&key)?))) else { return Ok(false) };
    if weight.bytes != (bytes * all.experts) as u64 {
        return Err(refused(format!("'{}' has {} bytes, not those of {} experts in RAM", weight.key, weight.bytes, all.experts)));
    }
    let copy = |stream| all.buf.copy_rows_to_device_async(all.experts, all.stride as usize, from, bytes, dst, at, stream);
    copies.start_with(cuda, Arc::clone(all) as _, weight.bytes as usize, copy)?;
    Ok(true)
}

/// Reads the experts that `weight` is of into RAM, if its layer waits for that.
pub(super) fn read_first(
    cuda: &CudaEngineInner,
    to_read: &mut Vec<ToRead>,
    in_ram: &mut BTreeMap<WeightKey, Arc<HostExperts>>,
    weight: &WeightRef,
    source: impl Fn(&WeightRef) -> Result<LoadedWeightBytes, ExecError>,
) -> Result<(), ExecError> {
    if to_read.is_empty() {
        return Ok(());
    }
    let key = weight.scoped_cache_key();
    let Some(at) = to_read.iter().position(|layer| layer.weights.parts().any(|part| part.scoped_cache_key() == key)) else { return Ok(()) };
    let ToRead { weights, slots, experts } = to_read.swap_remove(at);
    match read(cuda, &slots, &weights, experts, source) {
        Ok(all) => _ = in_ram.insert(weights.up_proj.scoped_cache_key(), Arc::new(all)),
        // Others took the RAM meanwhile. Then the layers are streamed from their files.
        Err(err @ ExecError::OutOfPinnedRam { .. }) => {
            tracing::info!("the experts of layers that are streamed stay in their files: {err}");
            to_read.clear();
        }
        Err(err) => return Err(err),
    }
    Ok(())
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
            WeightSpan::ZeroPad(_) => return Err(refused("not one packed tensor".into())),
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
    ExecError::OutOfPinnedRam { context: "a mixture's experts".into(), short: refused_by(bytes, left, varena::global_pinned_host_budget()) }
}

/// What refused: the RAM that the machine has `left` now, which is asked first, or else `budget`'s limit.
fn refused_by(bytes: usize, left: i64, budget: &varena::PinnedHostBudget) -> Shortage {
    let short = short_of_ram(ShortAt::Experts, bytes, budget);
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
    weights: &MoeExpertWeights,
    experts: usize,
    parts: &[(LoadedWeightBytes, usize)],
) -> Result<HostExperts, ExecError> {
    let stride = slots.stride as usize;
    let bytes = stride * experts;
    let mut ram = RamToLock::try_alloc(bytes, varena::global_pinned_host_budget()).ok_or_else(|| no_ram(bytes))?;
    let filled = fill(parts, stride, ram.as_uninit())?;
    let buf = ram.lock(cuda.driver_arc(), filled).map_err(|e| map_strassen_err(&slots.room.key, bytes as u64, e))?;
    let parts = weights.parts().map(|w| (w.scoped_cache_key(), w.bytes as usize / experts)).collect();
    Ok(HostExperts { buf, experts, stride: slots.stride, parts })
}

/// Reads all experts of a layer into page-locked RAM.
pub(super) fn read(
    cuda: &CudaEngineInner,
    slots: &ExpertSlots,
    weights: &MoeExpertWeights,
    experts: usize,
    source: impl Fn(&WeightRef) -> Result<LoadedWeightBytes, ExecError>,
) -> Result<HostExperts, ExecError> {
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
    in_locked_ram(cuda, slots, weights, experts, &parts)
}

/// Copies all experts of a layer from the card, where `held` has their parts, into page-locked RAM.
fn copy_from_card(
    cuda: &CudaEngineInner,
    slots: &ExpertSlots,
    weights: &MoeExpertWeights,
    experts: usize,
    held: &[CuDevicePtr],
) -> Result<HostExperts, ExecError> {
    let err = |e| map_strassen_err(&slots.room.key, slots.stride * experts as u64, e);
    cuda.bind_thread_context().map_err(err)?;
    let mut all = in_locked_ram(cuda, slots, weights, experts, &[])?;
    let parts: Vec<_> = held.iter().zip(slots.parts).map(|(&at, len)| (at, len as usize)).collect();
    all.buf.copy_rows_from_device(experts, slots.stride as usize, &parts, cuda.compute_stream()).map_err(err)?;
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
    held.experts = Some(SlotRoom { all, slots: slots.count, without_slot, reported: AtomicU32::new(0) });
    empty(&held, stream)?;
    Ok((held, (end + tail) as u64))
}

/// The layers whose experts are in RAM, by the key of their up projection.
pub(super) fn in_ram(state: &CudaExecState) -> impl Iterator<Item = ((&str, &str), &HostExperts)> {
    let for_slots = state.pinned.iter().filter_map(|(room, held)| {
        let (layer, _) = room.1.split_once(ROOM)?;
        Some(((&*room.0, layer), &*held.experts.as_ref()?.all))
    });
    state.experts_in_ram.iter().map(|(key, all)| ((&*key.0, &*key.1), &**all)).chain(for_slots)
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
        cuda.ops()
            .moe_expert_fill(&self.room.all.buf, self.part(0), table, self.of.stride, experts, COPY_BLOCKS, stream)
            .map_err(err)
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

    pub(super) fn copy(&self, expert: usize, slot: usize, stream: StreamHandle) -> Result<(), ExecError> {
        #[cfg(test)]
        tests::stop_before_a_copy()?;
        let stride = self.of.stride as usize;
        let to = self.of.first() as usize + slot * stride;
        let copy = self.held.buf.upload_at_from_pinned_async(to, &self.room.all.buf, expert * stride, stride, stream);
        copy.map_err(|e| map_strassen_err(&self.of.room.key, stride as u64, e))
    }
}

impl LiveExecBackend {
    /// The bytes of RAM that have yet to be page-locked for the experts of `layers`.
    pub(super) fn ram_missing_for(&self, layers: &[ExpertLayer]) -> u64 {
        layers.iter().filter(|layer| !self.has_experts_in_ram(layer)).map(ExpertLayer::bytes_in_ram).sum()
    }

    /// Takes experts off the card where `layers` keeps them in another way: in that many slots, or all on the card. What
    /// new slots need is kept in RAM, copied from the card if it isn't there yet. While layers are streamed instead, those
    /// in RAM stay there: the layers are copied from them, and they're there when the slots come back (cr-767).
    /// Nothing had to leave for want of memory, so it isn't counted as evicted.
    pub(crate) fn keep_experts<'a>(
        &mut self,
        layers: impl Iterator<Item = (&'a MoeExpertWeights, usize, Option<&'a ExpertSlots>)>,
    ) {
        let stay = self.experts_streamed;
        let Some(state) = self.cuda_state.as_mut() else { return };
        state.experts_to_read.clear();
        let mut leave = BTreeSet::new();
        let rooms = state.pinned.iter().filter_map(|(room, held)| Some((room, held.experts.as_ref()?)));
        let rooms: Vec<_> = rooms.collect();
        for (weights, experts, slots) in layers {
            if slots.is_some_and(|s| state.pinned.contains_key(&s.room.scoped_cache_key())) {
                continue;
            }
            let key = weights.up_proj.scoped_cache_key();
            let of_layer = |room: &WeightKey| room.0 == key.0 && room.1.split_once(ROOM).is_some_and(|(of, _)| of == key.1);
            let other = rooms.iter().find(|(room, _)| of_layer(room));
            leave.extend(other.map(|&(room, _)| room.clone()));
            if let Some((_, held)) = other {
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
            if let Some(held) = held.filter(|_| !state.experts_in_ram.contains_key(&key)) {
                let cuda = self.engine.cuda_inner().map_err(|e| map_strassen_err("experts in RAM", 0, e));
                match cuda.and_then(|cuda| copy_from_card(cuda, slots, weights, experts, &held)) {
                    Ok(all) => drop(state.experts_in_ram.insert(key, Arc::new(all))),
                    Err(err) => tracing::warn!("experts have to be read from the file again: {err}"),
                }
            }
            leave.extend(on_card.into_iter().filter(|part| state.pinned.contains_key(part)));
        }
        if !leave.is_empty() {
            self.evict_pinned(|pinned| pinned.evict_where(|key| leave.contains(key)));
        }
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
