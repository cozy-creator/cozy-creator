//! One completion mechanism. A free, unpin or replay stamps (stream, sequence) with no driver
//! call. Outside capture, `poll` records one event per dirty stream and queries them in order.
use crate::{Result, cuda::Driver};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Complete once each stream finishes its sequence. Internal IDs survive raw-handle reuse.
pub(crate) type Waits = Vec<(u64, u64)>;

// A stream that outruns its queries stays dirty; its stamps seal as older events finish.
const SEALED_MAX: usize = 4;

struct Stream {
    raw: u64,
    next: u64,
    done: u64,
    dirty: bool,
    sealed: VecDeque<(usize, u64)>,
}

/// Events are pooled and never destroyed, so a waiter outside every lock holds a valid handle.
/// Events actively awaited outside locks are leased in `waiting` so they cannot be recycled and
/// re-recorded on another stream while `cuEventSynchronize` is in flight.
#[derive(Default)]
pub(crate) struct Fences {
    ids: BTreeMap<u64, u64>,
    streams: BTreeMap<u64, Stream>,
    last_id: u64,
    idle: Vec<usize>,
    /// Active `wait_outside` leases keyed by event handle: `(waiter_count, released_by_stream)`.
    waiting: BTreeMap<usize, (usize, bool)>,
    /// Non-default `CUstream` handles already proven via `cuStreamGetCtx` to belong to this
    /// device's primary CUDA context; cleared on [`Self::retire`] so recycled addresses re-check.
    validated: BTreeSet<u64>,
}

fn release_event(
    waiting: &mut BTreeMap<usize, (usize, bool)>,
    idle: &mut Vec<usize>,
    event: usize,
) {
    if let Some(entry) = waiting.get_mut(&event) {
        entry.1 = true;
    } else {
        idle.push(event);
    }
}

impl Fences {
    /// Whether `raw` is a legacy default stream (`0`/`1`) or has already passed `cuStreamGetCtx`
    /// validation on this device since its last retirement.
    pub(crate) fn is_validated(&self, raw: u64) -> bool {
        raw <= 1 || self.validated.contains(&raw)
    }

    /// Record that non-default stream `raw` passed `cuStreamGetCtx` validation on this device.
    pub(crate) fn mark_validated(&mut self, raw: u64) {
        if raw > 1 {
            self.validated.insert(raw);
        }
    }

    /// All work submitted to `raw` so far finishes by this stamp.
    pub(crate) fn stamp(&mut self, raw: u64, waits: &mut Waits) {
        let id = *self.ids.entry(raw).or_insert_with(|| {
            self.last_id += 1;
            self.last_id
        });
        let stream = self.streams.entry(id).or_insert_with(|| Stream {
            raw,
            next: 1,
            done: 0,
            dirty: false,
            sealed: VecDeque::new(),
        });
        stream.dirty = true;
        let next = stream.next;
        // Metadata may outlive many streams: drop what is already settled.
        waits.retain(|(held, sequence)| *held != id
            && self.streams.get(held).is_some_and(|stream| stream.done < *sequence));
        waits.push((id, next));
    }

    /// As known at the last poll. A retired stream has drained, so it completes everything.
    pub(crate) fn complete(&self, waits: &[(u64, u64)]) -> bool {
        waits
            .iter()
            .all(|(id, sequence)| self.streams.get(id).is_none_or(|stream| stream.done >= *sequence))
    }

    /// Caller holds the device gate with no capture active, inside this device's context.
    pub(crate) fn poll(&mut self, driver: &Driver) -> Result<()> {
        self.poll_with(
            || driver.create_event(),
            |event, stream| driver.record(event, stream),
            |event| driver.query(event),
        )
    }

    fn poll_with(
        &mut self,
        mut create_event: impl FnMut() -> Result<usize>,
        mut record: impl FnMut(usize, usize) -> Result<()>,
        mut query: impl FnMut(usize) -> Result<bool>,
    ) -> Result<()> {
        for stream in self.streams.values_mut() {
            if stream.dirty && stream.sealed.len() < SEALED_MAX {
                let event = match self.idle.pop() {
                    Some(event) => event,
                    None => create_event()?,
                };
                if let Err(error) = record(event, stream.raw as usize) {
                    self.idle.push(event);
                    return Err(error);
                }
                stream.sealed.push_back((event, stream.next));
                stream.next += 1;
                stream.dirty = false;
            }
            while let Some(&(event, sequence)) = stream.sealed.front() {
                if !query(event)? {
                    break;
                }
                stream.done = sequence;
                stream.sealed.pop_front();
                release_event(&mut self.waiting, &mut self.idle, event);
            }
        }
        Ok(())
    }

    /// Records `raw`'s stamps now, while its owner holds it: a public client may destroy a stream as
    /// soon as its work is done, and an event recorded on it later crashes the driver.
    pub(crate) fn seal(&mut self, driver: &Driver, raw: u64) -> Result<()> {
        self.seal_with(
            raw,
            || driver.create_event(),
            |event, stream| driver.record(event, stream),
            |event| driver.query(event),
        )
    }

    fn seal_with(
        &mut self,
        raw: u64,
        mut create_event: impl FnMut() -> Result<usize>,
        mut record: impl FnMut(usize, usize) -> Result<()>,
        mut query: impl FnMut(usize) -> Result<bool>,
    ) -> Result<()> {
        let Some(&id) = self.ids.get(&raw) else {
            return Ok(());
        };
        let Some(stream) = self.streams.get_mut(&id) else {
            return Ok(());
        };
        // Drain completed events first so repeated `seal` calls reuse pooled handles instead of
        // growing `stream.sealed` and allocating `CUevent` handles without bound.
        while let Some(&(event, sequence)) = stream.sealed.front() {
            if !query(event)? {
                break;
            }
            stream.done = sequence;
            stream.sealed.pop_front();
            release_event(&mut self.waiting, &mut self.idle, event);
        }
        if !stream.dirty {
            return Ok(());
        }
        let event = match self.idle.pop() {
            Some(event) => event,
            None => create_event()?,
        };
        if let Err(error) = record(event, stream.raw as usize) {
            self.idle.push(event);
            return Err(error);
        }
        stream.sealed.push_back((event, stream.next));
        stream.next += 1;
        stream.dirty = false;
        Ok(())
    }

    /// Collect events to wait on before these waits can complete and lease each returned event so
    /// neither `poll`, `seal`, nor `retire` can recycle and re-record it while the caller waits
    /// outside locks. Every pushed handle MUST be returned via [`Self::end_wait`].
    /// If a stamp is not sealed yet the newest event stands in: the caller polls and comes back,
    /// having made progress.
    pub(crate) fn begin_wait(&mut self, waits: &[(u64, u64)], events: &mut Vec<usize>) {
        for (id, sequence) in waits {
            let Some(stream) = self.streams.get(id).filter(|stream| stream.done < *sequence) else {
                continue;
            };
            let covering = stream.sealed.iter().find(|(_, sealed)| sealed >= sequence);
            if let Some(&(event, _)) = covering.or(stream.sealed.back())
                && !events.contains(&event)
            {
                events.push(event);
                self.waiting.entry(event).or_insert((0, false)).0 += 1;
            }
        }
    }

    /// Release wait leases acquired by [`Self::begin_wait`]. Any event whose stream finished or
    /// retired while leased returns to `idle` once its last waiter releases it.
    pub(crate) fn end_wait(&mut self, events: &[usize]) {
        for &event in events {
            if let std::collections::btree_map::Entry::Occupied(mut entry) = self.waiting.entry(event) {
                entry.get_mut().0 -= 1;
                if entry.get().0 == 0 {
                    let (_, returned) = entry.remove();
                    if returned {
                        self.idle.push(event);
                    }
                }
            }
        }
    }

    /// The stream's owner proved it drained and will destroy it next.
    pub(crate) fn retire(&mut self, raw: u64) {
        self.validated.remove(&raw);
        if let Some(id) = self.ids.remove(&raw)
            && let Some(stream) = self.streams.remove(&id)
        {
            for (event, _) in stream.sealed {
                release_event(&mut self.waiting, &mut self.idle, event);
            }
        }
    }

    pub(crate) fn handles(&self) -> usize {
        self.idle.len()
            + self.streams.values().map(|stream| stream.sealed.len()).sum::<usize>()
            + self.waiting.values().filter(|(_, returned)| *returned).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leased_wait_event_is_not_recycled_until_all_waiters_finish() {
        let mut fences = Fences::default();
        let mut next_event = 100usize;
        let mut waits_a = Waits::new();
        fences.stamp(1, &mut waits_a);
        // Poll seals stream 1 with event 100 (still pending).
        fences
            .poll_with(
                || {
                    let e = next_event;
                    next_event += 1;
                    Ok(e)
                },
                |_, _| Ok(()),
                |_| Ok(false),
            )
            .unwrap();
        assert_eq!(fences.handles(), 1);

        // Two concurrent waiters lease event 100 before dropping locks.
        let mut waiter1 = Vec::new();
        let mut waiter2 = Vec::new();
        fences.begin_wait(&waits_a, &mut waiter1);
        fences.begin_wait(&waits_a, &mut waiter2);
        assert_eq!(waiter1, vec![100]);
        assert_eq!(waiter2, vec![100]);

        // Stream 1 completes while waiter1 & waiter2 are still outside locks!
        fences
            .poll_with(|| unreachable!(), |_, _| unreachable!(), |_| Ok(true))
            .unwrap();
        assert!(fences.complete(&waits_a));
        assert!(fences.idle.is_empty(), "leased event 100 must NOT enter idle pool");
        assert_eq!(fences.handles(), 1);

        // A new stamp on stream 2 MUST allocate a fresh event (101), NEVER reuse 100!
        let mut waits_b = Waits::new();
        fences.stamp(2, &mut waits_b);
        let mut recorded = Vec::new();
        fences
            .poll_with(
                || {
                    let e = next_event;
                    next_event += 1;
                    Ok(e)
                },
                |ev, st| {
                    recorded.push((ev, st));
                    Ok(())
                },
                |_| Ok(false),
            )
            .unwrap();
        assert_eq!(recorded, vec![(101, 2)]);
        assert_eq!(fences.handles(), 2);

        // Releasing waiter1 still keeps event 100 out of idle until waiter2 also finishes.
        fences.end_wait(&waiter1);
        assert!(fences.idle.is_empty());
        fences.end_wait(&waiter2);
        assert_eq!(fences.idle, vec![100]);
        assert_eq!(fences.handles(), 2);

        // Retiring stream 2 while leased also defers recycling until end_wait.
        let mut waiter3 = Vec::new();
        fences.begin_wait(&waits_b, &mut waiter3);
        assert_eq!(waiter3, vec![101]);
        fences.retire(2);
        assert_eq!(fences.idle, vec![100]);
        assert_eq!(fences.handles(), 2);
        fences.end_wait(&waiter3);
        assert_eq!(fences.idle, vec![100, 101]);
        assert_eq!(fences.handles(), 2);
    }

    #[test]
    fn seal_drains_completed_events_so_handles_stay_bounded() {
        let mut fences = Fences::default();
        let mut created = 0usize;
        let mut waits = Waits::new();
        for _ in 0..64 {
            fences.stamp(7, &mut waits);
            fences
                .seal_with(
                    7,
                    || {
                        created += 1;
                        Ok(created)
                    },
                    |_, _| Ok(()),
                    |_| Ok(true),
                )
                .unwrap();
        }
        assert_eq!(created, 1, "completed events must be drained and reused across repeated seals");
        assert_eq!(fences.handles(), 1);
    }

    #[test]
    fn stream_validation_cache_clears_on_retire() {
        let mut fences = Fences::default();
        assert!(fences.is_validated(0));
        assert!(fences.is_validated(1));
        assert!(!fences.is_validated(0x1000));
        fences.mark_validated(0x1000);
        assert!(fences.is_validated(0x1000));
        fences.retire(0x1000);
        assert!(
            !fences.is_validated(0x1000),
            "retiring a stream must clear its validation cache entry so recycled handles re-verify"
        );
    }
}
