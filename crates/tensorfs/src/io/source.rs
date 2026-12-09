//! Owned byte sources for placement. TensorFS keeps verified descriptors and checkpoint
//! source context, then runs every transfer through the same host/device read engine.

use std::collections::HashMap;
use std::fs::File;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{AcqRel, Relaxed}};
use std::sync::{Arc, Mutex};

pub use super::{ItemSource, ObjectRange};
use super::{Copy, Dst, FillDestination, Issued, ReadControl, ReadOpts, ReadStats, Src};
use crate::failure::{Failure, Kind};
use crate::format::ObjectRef;

/// `len` bytes from `source`, placed at `offset`; `part_end` marks a part's last item.
#[derive(Debug, Clone)]
pub struct Item {
    pub offset: u64,
    pub len: u64,
    pub source: ItemSource,
    pub part_end: bool,
}

/// One destination's items, each at its offset less `origin`.
#[derive(Clone, Copy, Debug)]
pub struct Placement<'a> {
    pub items: &'a [Item],
    pub origin: u64,
    pub dst: Dst,
}

/// Bytes read so far, by path: cached, direct, buffered and inline.
#[derive(Debug, Default)]
pub struct IoTally {
    pub cached_bytes: AtomicU64,
    pub direct_bytes: AtomicU64,
    pub buffered_bytes: AtomicU64,
    pub inline_bytes: AtomicU64,
    pub direct_refused: AtomicU64,
}

/// How a read goes: only `Cache` may use O_DIRECT; `Buffered` tallies its cached bytes as buffered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Cache,
    Buffered,
    Cached,
}

/// A placement read's failure: a bad item or source, or the engine's read error.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Source(#[from] Failure),
    #[error(transparent)]
    Read(#[from] super::Error),
}
/// A source read's outcome.
pub type Result<T> = std::result::Result<T, Error>;

// The plan owns every file/inline source that a borrowed engine copy refers to.
enum OwnedSource {
    Zero,
    File(Arc<File>, u64),
    Inline(Arc<[u8]>),
}
struct OwnedCopy {
    src: OwnedSource,
    dst: Dst,
}
impl OwnedCopy {
    fn borrowed(&self) -> Copy<'_> {
        Copy {
            src: match &self.src {
                OwnedSource::Zero => Src::Zero,
                OwnedSource::File(file, offset) => Src::File(file, *offset),
                OwnedSource::Inline(bytes) => Src::Host(bytes.as_ptr()),
            },
            dst: self.dst,
        }
    }
}
struct ReadPlan {
    copies: Vec<OwnedCopy>,
    placement: Vec<usize>,
    inline: u64,
    bytes: u64,
}

fn invalid(detail: impl Into<String>) -> Error {
    Failure {
        kind: Kind::Invalid,
        detail: detail.into(),
    }
    .into()
}

/// The verified objects placements read from: open files, or a checkpoint's chunks opened on read.
pub struct Source {
    view: Option<super::view::View>,
    /// What the source's views borrow from (a `tensorfs::Checkpoint`), kept alive with it.
    _owner: Option<Box<dyn std::any::Any + Send + Sync>>,
    files: Mutex<HashMap<String, Arc<File>>>,
    direct_io: bool,
}

impl Source {
    pub fn files(files: Vec<(ObjectRef, File)>, direct_io: bool, _plane: usize) -> Source {
        Source {
            view: None,
            _owner: None,
            files: Mutex::new(
                files
                    .into_iter()
                    .map(|(o, f)| (o.sha256, Arc::new(f)))
                    .collect(),
            ),
            direct_io,
        }
    }

    /// Retain metadata and the source context (`owner`, kept alive with it). No chunk opens or
    /// downloads until a read.
    pub fn checkpoint(view: &super::view::View, direct_io: bool, owner: impl std::any::Any + Send + Sync) -> Source {
        let mut source = Self::files(Vec::new(), direct_io, 0);
        source.view = Some(view.clone());
        source._owner = Some(Box::new(owner));
        source
    }

    fn load(&self, objects: &[ObjectRef]) -> Result<()> {
        if let Some(view) = &self.view {
            let missing = {
                let files = self.files.lock().unwrap();
                objects
                    .iter()
                    .filter(|o| !files.contains_key(&o.sha256))
                    .cloned()
                    .collect::<Vec<_>>()
            };
            if !missing.is_empty() {
                let opened = view.files_for(&missing)?;
                self.files
                    .lock()
                    .unwrap()
                    .extend(opened.into_iter().map(|(o, f)| (o.sha256, Arc::new(f))));
            }
        }
        Ok(())
    }

    fn file(&self, object: &ObjectRef) -> Result<Arc<File>> {
        if let Some(file) = self.files.lock().unwrap().get(&object.sha256).cloned() {
            return Ok(file);
        }
        Err(invalid(format!(
            "{}: source has no verified file",
            object.sha256
        )))
    }

    pub fn resident(&self, obj: &ObjectRef, _tally: &IoTally) -> Result<bool> {
        self.load(std::slice::from_ref(obj))?;
        let file = self.file(obj)?;
        Ok(platform::durable::cached(&file, 0, obj.length).unwrap_or(false))
    }

    /// Transfer a placement range. Uncovered padding is zeroed through the same engine.
    ///
    /// # Safety
    /// As [`Source::read_placements`].
    pub unsafe fn read_items(
        &self,
        items: &[Item],
        origin: u64,
        dst: Dst,
        threads: usize,
        mode: Mode,
        tally: &IoTally,
    ) -> Result<ReadStats> {
        // SAFETY: inherited from caller.
        unsafe {
            self.read_placements(&[Placement { items, origin, dst }], threads, mode, tally, None)
        }
    }

    /// Transfer many placement ranges in one engine read, so it pipelines across all of them.
    /// Uncovered padding is zeroed through the same engine. `issued` hears of each device
    /// placement (its index and the engine's streams) once all its copies are issued, before
    /// the read returns.
    ///
    /// # Safety
    /// Each `dst` is exclusively writable for its length; its selected item ranges lie inside it.
    /// On CUDA error, retain device destination owners until `super::drain` proves completion.
    /// Inline host bytes use owned engine staging and are not borrowed by pending GPU work.
    pub unsafe fn read_placements(
        &self,
        placements: &[Placement],
        threads: usize,
        mode: Mode,
        tally: &IoTally,
        issued: Option<Issued>,
    ) -> Result<ReadStats> {
        // SAFETY: identical source/destination contract; ordinary reads are not canceled.
        unsafe { self.read_placements_with(placements, threads, mode, tally, issued, None, None, None) }
    }

    /// The same bounded read with cooperative cancellation between pieces.
    /// Already submitted copies are joined before an ordinary cancellation is returned.
    ///
    /// # Safety
    /// The destination and owner requirements are exactly `read_placements`'s.
    /// Host destinations are read on TensorFS threads and stop between pieces.
    pub unsafe fn read_placements_cancelable(
        &self,
        placements: &[Placement],
        threads: usize,
        mode: Mode,
        tally: &IoTally,
        cancel: &ReadControl,
    ) -> Result<ReadStats> {
        // SAFETY: identical checked read contract, with no issue observer.
        unsafe { self.read_placements_with(placements, threads, mode, tally, None, Some(cancel), None, None) }
    }

    /// The same checked cancelable read, with an optional issue-time observer.
    /// `issued` is notification only, not a completion or successful-read certificate.
    /// The callback must not block or re-enter the engine.
    ///
    /// # Safety
    /// Exactly the source/destination contract of [`Source::read_placements_cancelable`].
    pub unsafe fn read_placements_cancelable_observed(
        &self,
        placements: &[Placement],
        threads: usize,
        mode: Mode,
        tally: &IoTally,
        cancel: &ReadControl,
        issued: Option<Issued>,
    ) -> Result<ReadStats> {
        // SAFETY: the caller retains the same sources and destinations through checked completion.
        unsafe { self.read_placements_with(placements, threads, mode, tally, issued, Some(cancel), None, None) }
    }

    /// Transfer placements with an injected `cache_budget` and optional [`FillDestination`] backend
    /// (such as `tensorfs_cuda::CudaFill` for GPU destinations).
    ///
    /// # Safety
    /// Exactly the source/destination contract of [`Source::read_placements`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn read_placements_with(
        &self,
        placements: &[Placement],
        threads: usize,
        mode: Mode,
        tally: &IoTally,
        issued: Option<Issued>,
        cancel: Option<&ReadControl>,
        cache_budget: Option<u64>,
        destination: Option<&dyn FillDestination>,
    ) -> Result<ReadStats> {
        // SAFETY: the caller retains the same sources and destinations through checked completion.
        unsafe { self.read_controlled(placements, threads, mode, tally, issued, cancel, cache_budget, destination) }
    }

    fn plan_placements(&self, placements: &[Placement<'_>]) -> Result<ReadPlan> {
        {
            let wanted = placements
                .iter()
                .flat_map(|p| p.items)
                .filter_map(|item| match &item.source {
                    ItemSource::Object(range) => {
                        Some((range.obj.sha256.clone(), range.obj.clone()))
                    }
                    ItemSource::Inline(_) => None,
                })
                .collect::<std::collections::BTreeMap<_, _>>()
                .into_values()
                .collect::<Vec<_>>();
            self.load(&wanted)?;
        }
        let mut files = HashMap::new();
        for item in placements.iter().flat_map(|p| p.items) {
            if let ItemSource::Object(range) = &item.source {
                files
                    .entry(range.obj.sha256.clone())
                    .or_insert(self.file(&range.obj)?);
            }
        }
        let mut copies = Vec::new();
        // Each copy's placement.
        let mut of = Vec::new();
        let mut inline = 0;
        for (p, &Placement { items, origin, dst }) in placements.iter().enumerate() {
            // Each placement's copies in destination order, gaps included, so contiguous runs
            // merge (`coalesce`).
            let mut ordered: Vec<(u64, OwnedCopy)> = Vec::with_capacity(items.len() + 1);
            let mut intervals = Vec::with_capacity(items.len());
            for item in items {
                if let ItemSource::Object(range) = &item.source {
                    if range.len != item.len
                        || range
                            .off
                            .checked_add(range.len)
                            .is_none_or(|n| n > range.obj.length)
                    {
                        return Err(invalid("object range exceeds its verified source"));
                    }
                }
                let start = item
                    .offset
                    .checked_sub(origin)
                    .ok_or_else(|| invalid("item begins before destination"))?;
                let end = start
                    .checked_add(item.len)
                    .ok_or_else(|| invalid("item range overflows"))?;
                if end > dst.len() as u64 {
                    return Err(invalid("item exceeds destination"));
                }
                intervals.push((start, end));
                let src = match &item.source {
                    ItemSource::Object(range) => OwnedSource::File(Arc::clone(&files[&range.obj.sha256]), range.off),
                    ItemSource::Inline(bytes) => {
                        if bytes.len() as u64 != item.len {
                            return Err(invalid("inline length differs from item"));
                        }
                        inline += item.len;
                        OwnedSource::Inline(Arc::clone(bytes))
                    }
                };
                ordered.push((start, OwnedCopy {
                    src,
                    dst: dst.slice(start as usize, item.len as usize),
                }));
            }
            intervals.sort_unstable();
            let mut cursor = 0;
            for (start, end) in intervals {
                if start == end {
                    continue;
                }
                if start < cursor {
                    return Err(invalid("placement items overlap"));
                }
                if start > cursor {
                    ordered.push((cursor, OwnedCopy {
                        src: OwnedSource::Zero,
                        dst: dst.slice(cursor as usize, (start - cursor) as usize),
                    }));
                }
                cursor = end;
            }
            if cursor < dst.len() as u64 {
                ordered.push((cursor, OwnedCopy {
                    src: OwnedSource::Zero,
                    dst: dst.slice(cursor as usize, dst.len() - cursor as usize),
                }));
            }
            ordered.sort_by_key(|(at, _)| *at);
            of.resize(of.len() + ordered.len(), p);
            copies.extend(ordered.into_iter().map(|(_, c)| c));
        }
        Ok(ReadPlan {
            copies,
            placement: of,
            inline,
            bytes: placements.iter().flat_map(|p| p.items).map(|item| item.len).sum(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn read_controlled(
        &self,
        placements: &[Placement],
        threads: usize,
        mode: Mode,
        tally: &IoTally,
        issued: Option<Issued>,
        cancel: Option<&ReadControl>,
        cache_budget: Option<u64>,
        destination: Option<&dyn FillDestination>,
    ) -> Result<ReadStats> {
        let plan = self.plan_placements(placements)?;
        let copies = plan.copies.iter().map(OwnedCopy::borrowed).collect();
        let of = &plan.placement;
        let (copies, firsts) = super::coalesce(copies);
        // Each run's placements, and the runs each placement waits for.
        let runs: Vec<Vec<usize>> = (0..firsts.len())
            .map(|r| {
                let mut ps = of[firsts[r]..firsts.get(r + 1).copied().unwrap_or(of.len())].to_vec();
                ps.dedup();
                ps
            })
            .collect();
        let left: Vec<AtomicUsize> = (0..placements.len()).map(|_| AtomicUsize::new(0)).collect();
        runs.iter().flatten().for_each(|&p| _ = left[p].fetch_add(1, Relaxed));
        let run_issued = |r: usize, streams: &[usize]| {
            for &p in &runs[r] {
                if left[p].fetch_sub(1, AcqRel) == 1 {
                    issued.expect("only asked with a listener")(p, streams);
                }
            }
        };
        let opts = ReadOpts {
            threads,
            direct: self.direct_io && mode == Mode::Cache,
            cache_budget,
            ..ReadOpts::default()
        };
        // SAFETY: item ranges and destination bounds checked above; caller supplies exclusivity.
        let mut stats = unsafe {
            super::read_with(
                &copies,
                &opts,
                true,
                issued.map(|_| &run_issued as Issued),
                cancel,
                destination,
            )
        }?;
        stats.bytes = plan.bytes;
        tally.direct_bytes.fetch_add(stats.direct, Relaxed);
        tally.inline_bytes.fetch_add(plan.inline, Relaxed);
        if mode == Mode::Buffered {
            tally.buffered_bytes.fetch_add(stats.cached, Relaxed);
        } else {
            tally.cached_bytes.fetch_add(stats.cached, Relaxed);
        }
        Ok(stats)
    }
}
