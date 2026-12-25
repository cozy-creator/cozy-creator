//! A layer's experts in page-locked RAM, and their slots on the card.

use std::sync::atomic::{AtomicU32, Ordering};

use super::*;
use crate::cuda_ffi::{InitProof, PinnedCounter, RamToLock, StreamHandle, UninitByteSlice};
use crate::exec::{cancel, dma_stage::READERS};

/// Blocks the copy kernel runs on, as in SGLang.
pub(super) const COPY_BLOCKS: i32 = 256;

/// All experts of a layer, a slot's stride apart. The budget for page-locked RAM counts them until they are dropped,
/// which is when their slots leave the card.
pub(super) struct HostExperts {
    buf: PinnedHostBuf,
    slots: usize,
    experts: usize,
    stride: u64,
    /// Steps that found too few slots, and how many of them have been reported.
    without_slot: PinnedCounter,
    reported: AtomicU32,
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

/// Whether `bytes` of experts fit in page-locked RAM, asked before the first is read. Idle page-locked weights go first.
pub(super) fn make_way_in_ram(bytes: usize) -> Result<(), ExecError> {
    let budget = crate::raw_weights::global_pinned_host_budget();
    let fits = || budget.try_reserve_live_for_alloc(bytes).is_some();
    for short in [bytes.saturating_sub(budget.remaining_bytes()), bytes] {
        if bytes == 0 || fits() {
            return Ok(());
        }
        crate::raw_weights::evict_pinned_host_slabs_to_fit(short);
    }
    if fits() { Ok(()) } else { Err(no_ram(bytes)) }
}

fn no_ram(bytes: usize) -> ExecError {
    let budget = crate::raw_weights::global_pinned_host_budget();
    let (used, limit) = (budget.used_bytes(), budget.limit_bytes());
    refused(format!("the experts need {bytes} bytes of page-locked RAM; {used} of {limit} are in use"))
}

/// Reads all experts of a layer into page-locked RAM, and makes room for its slots, all empty. Returns the bytes on the
/// card too.
pub(super) fn load(
    cuda: &CudaEngineInner,
    slots: &ExpertSlots,
    weights: &MoeExpertWeights,
    experts: usize,
    source: impl Fn(&WeightRef) -> Result<LoadedWeightBytes, ExecError>,
) -> Result<(PinnedWeightBuf, u64), ExecError> {
    let name = slots.room.key.as_str();
    let mut parts = Vec::new();
    for w in [weights.gate_proj.as_ref(), Some(&weights.up_proj), Some(&weights.down_proj)].into_iter().flatten() {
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
    let stride = slots.stride as usize;
    let bytes = stride * experts;
    let budget = crate::raw_weights::global_pinned_host_budget();
    let mut ram = RamToLock::try_alloc(bytes, budget).ok_or_else(|| no_ram(bytes))?;
    let filled = fill(&parts, stride, ram.as_uninit())?;
    let buf = ram.lock(cuda.driver_arc(), filled).map_err(|e| map_strassen_err(name, bytes as u64, e))?;

    let stream = cuda.compute_stream();
    let err = |e| map_strassen_err(name, slots.room.bytes, e);
    let (end, tail) = (slots.room.bytes as usize, GGML_WEIGHT_TAIL_BYTES as usize);
    let room = DeviceBuf::alloc_on_stream(cuda.driver_arc(), cuda.device(), end + tail, stream).map_err(err)?;
    let at = room.ptr_at(end).map_err(err)?;
    cuda.driver_arc().memset_d8_on_stream(at, 0, tail, stream).map_err(err)?;
    let mut held = PinnedWeightBuf::owned(Arc::new(room), None, false, None, None, None, false);
    let without_slot = PinnedCounter::new(cuda.driver_arc()).map_err(err)?;
    let (slots, stride) = (slots.count, slots.stride);
    held.experts = Some(HostExperts { buf, slots, experts, stride, without_slot, reported: AtomicU32::new(0) });
    empty(&held, stream)?;
    Ok((held, (end + tail) as u64))
}

/// Empties the table of a layer's slots, if `held` is one.
pub(super) fn empty(held: &PinnedWeightBuf, stream: StreamHandle) -> Result<(), ExecError> {
    let Some(x) = &held.experts else { return Ok(()) };
    let table = SlotTable::empty(x.slots, x.experts).to_bytes();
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
    all: &'a HostExperts,
}

impl<'a> Slots<'a> {
    pub(super) fn of(state: &'a CudaExecState, slots: Option<&'a ExpertSlots>) -> Result<Option<Self>, ExecError> {
        let Some(of) = slots else { return Ok(None) };
        let held = state.pinned.get(&of.room.scoped_cache_key());
        let found = held.and_then(|held| Some(Self { of, held, all: held.experts.as_ref()? }));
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
        let (table, experts) = (self.held.ptr(), self.all.experts as i32);
        let err = |e| map_strassen_err(&self.of.room.key, 0, e);
        cuda.ops()
            .moe_expert_assign(ids, table, &self.all.without_slot, tokens as i32, top_k as i32, experts, experts, stream)
            .map_err(err)?;
        #[cfg(test)]
        tests::stop_before_a_copy()?;
        cuda.ops()
            .moe_expert_fill(&self.all.buf, self.part(0), table, self.of.stride, experts, COPY_BLOCKS, stream)
            .map_err(err)
    }

    pub(super) fn table(&self, stream: StreamHandle) -> Result<SlotTable, ExecError> {
        let mut bytes = vec![0; self.of.first() as usize];
        let read = self.held.buf.download_at_sync(0, &mut bytes, stream);
        read.map_err(|e| map_strassen_err(&self.of.room.key, 0, e))?;
        Ok(SlotTable::from_bytes(&bytes, self.all.experts))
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
        let copy = self.held.buf.upload_at_from_pinned_async(to, &self.all.buf, expert * stride, stride, stream);
        copy.map_err(|e| map_strassen_err(&self.of.room.key, stride as u64, e))
    }
}

impl LiveExecBackend {
    /// Takes the graph's layers off the card, and out of RAM, where they have another number of slots.
    pub(super) fn drop_other_expert_rooms(&mut self, graph: &OpGraph) {
        let wanted: BTreeSet<WeightKey> = graph.expert_rooms().into_keys().collect();
        let weights = |key: &WeightKey| Some((key.0.clone(), key.1.split_once(ROOM)?.0.to_owned()));
        let layers: BTreeSet<_> = wanted.iter().filter_map(weights).collect();
        let other = |key: &WeightKey| !wanted.contains(key) && weights(key).is_some_and(|w| layers.contains(&w));
        if !layers.is_empty() && self.cuda_state.as_ref().is_some_and(|state| state.pinned.keys_any(|k| other(k))) {
            self.evict_pinned(|pinned| pinned.evict_where(other));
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
            let mut bytes = vec![0; SlotTable::empty(x.slots, x.experts).to_bytes().len()];
            let read = held.buf.download_at_sync(0, &mut bytes, cuda.compute_stream());
            read.map_err(|e| map_strassen_err("expert_copies", 0, e))?;
            let (copied, picked) = SlotTable::from_bytes(&bytes, x.experts).copied_and_picked();
            Ok((key.1.clone(), copied, picked, x.stride))
        });
        counts.collect()
    }
}

#[cfg(test)]
mod tests;
