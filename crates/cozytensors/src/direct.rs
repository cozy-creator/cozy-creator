//! Unified direct-to-staging weight reader (`tfs-315`, Run:ai Model Streamer pattern).
//!
//! `DirectReader` reads offset-sorted file spans in parallel via safe `pread`
//! (`FileExt::read_exact_at` on Unix, optional Linux `O_DIRECT` with automatic buffered fallback
//! for unaligned buffers/files/filesystems), overlays bounded inline patches (`<= 8 MiB`), and
//! hands filled staging windows to a backend-agnostic [`DeviceTransferSink`] (zero CUDA deps).

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::format::{self, is_digest, Error as FormatError, Header};
use crate::sha256::{hex as sha256_hex, Sha256};

/// Maximum physical transfer window size (64 MiB, `cozytensors/1` spec §10).
/// Logical groups (`group_id`) may exceed this size and stream cleanly across `1..N` windows.
pub const MAX_TRANSFER_WINDOW_BYTES: usize = 64 << 20;

/// Mandatory alignment for each file offset and the start of each logical part.
pub const ALIGN_4K: u64 = format::ALIGN;

/// Maximum cumulative bytes permitted across all [`InlinePatch`] entries in one [`DirectPlan`].
pub const MAX_INLINE_PATCH_BYTES: usize = 8 << 20;

/// Default parallel I/O worker threads per streaming window.
pub const DEFAULT_IO_THREADS: usize = 4;

/// Default bounded staging window size (16 MiB).
pub const DEFAULT_WINDOW_BYTES: usize = 16 << 20;

/// One contiguous byte range copied from a chunk file into a destination region.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirectSpan {
    /// Index into the caller's chunk file table (e.g. `Header::chunks`).
    pub chunk: usize,
    /// Byte offset inside `chunk` (must be a multiple of [`ALIGN_4K`]).
    pub file_offset: u64,
    /// Byte offset inside the destination region. Only a continuation at byte zero
    /// of the next chunk can start between [`ALIGN_4K`] boundaries.
    pub region_offset: u64,
    /// Byte count to read (`> 0`).
    pub len: u64,
}

/// One small inline byte patch applied directly into the destination region (e.g., synthesized
/// scales or precomputed constants). Cumulative patch bytes per [`DirectPlan`] must be
/// `<= MAX_INLINE_PATCH_BYTES` (8 MiB).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InlinePatch {
    /// Byte offset inside the destination region.
    pub region_offset: u64,
    /// Inline payload bytes (`!bytes.is_empty()`).
    pub bytes: Vec<u8>,
}

/// Validated transfer plan describing how to materialize a contiguous region of `region_len` bytes
/// from sorted, non-overlapping chunk spans plus bounded inline patches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirectPlan {
    /// Total byte length of the target region.
    pub region_len: u64,
    /// Lowercase 64-hex-digit SHA-256 content identity for this region.
    pub content_sha: String,
    /// Sorted by `region_offset`, non-overlapping, with 4 KiB-aligned part starts.
    pub spans: Vec<DirectSpan>,
    /// Sorted by `region_offset`, non-overlapping inline patches (total `<= 8 MiB`), disjoint from `spans`.
    pub patches: Vec<InlinePatch>,
}

impl DirectPlan {
    /// Sort `spans` and `patches` by `region_offset` and validate all invariants.
    pub fn sort_and_validate(&mut self) -> format::Result<()> {
        self.spans.sort_by_key(|s| (s.region_offset, s.chunk, s.file_offset));
        self.patches.sort_by_key(|p| p.region_offset);
        self.validate()
    }

    /// Validate all structural invariants of this plan:
    /// - `content_sha` is 64 lowercase hex digits
    /// - Every [`DirectSpan`] has `len > 0`, 4 KiB-aligned `file_offset`, fits within
    ///   `region_len`, and is strictly sorted & non-overlapping in `region_offset`.
    ///   Region offsets are aligned except for adjacent continuations across chunks.
    /// - Every [`InlinePatch`] is non-empty, fits within `region_len`, is sorted &
    ///   non-overlapping, disjoint from all `spans`, and cumulative patch bytes `<= 8 MiB`
    pub fn validate(&self) -> format::Result<()> {
        if !is_digest(&self.content_sha) {
            return Err(FormatError::Invalid(format!(
                "DirectPlan content_sha {:?} is not 64 lowercase hex digits",
                self.content_sha
            )));
        }

        let mut prev_span_end = 0u64;
        for (i, span) in self.spans.iter().enumerate() {
            if span.len == 0 {
                return Err(FormatError::Invalid(format!(
                    "DirectPlan span[{i}] has zero length"
                )));
            }
            if !span.file_offset.is_multiple_of(ALIGN_4K) {
                return Err(FormatError::Invalid(format!(
                    "DirectPlan span[{i}] file_offset {} is not 4 KiB aligned",
                    span.file_offset
                )));
            }
            if span.file_offset.checked_add(span.len).is_none() {
                return Err(FormatError::Invalid(format!(
                    "DirectPlan span[{i}] file_offset + len overflows"
                )));
            }
            // A location that crosses a chunk boundary resumes at byte zero of
            // the next chunk, immediately after the prior bytes (spec §4).
            let continuation = i > 0
                && span.region_offset == prev_span_end
                && span.file_offset == 0
                && self.spans[i - 1].chunk.checked_add(1) == Some(span.chunk);
            if !span.region_offset.is_multiple_of(ALIGN_4K) && !continuation {
                return Err(FormatError::Invalid(format!(
                    "DirectPlan span[{i}] region_offset {} is neither 4 KiB aligned nor a continuation",
                    span.region_offset
                )));
            }
            let end = span.region_offset.checked_add(span.len).ok_or_else(|| {
                FormatError::Invalid(format!("DirectPlan span[{i}] region_offset + len overflows"))
            })?;
            if end > self.region_len {
                return Err(FormatError::Invalid(format!(
                    "DirectPlan span[{i}] range {}..{} exceeds region_len {}",
                    span.region_offset, end, self.region_len
                )));
            }
            if i > 0 && span.region_offset < prev_span_end {
                return Err(FormatError::Invalid(format!(
                    "DirectPlan span[{i}] at {} overlaps or is unsorted after previous end {prev_span_end}",
                    span.region_offset
                )));
            }
            prev_span_end = end;
        }

        let mut prev_patch_end = 0u64;
        let mut total_patch_bytes = 0usize;
        for (i, patch) in self.patches.iter().enumerate() {
            if patch.bytes.is_empty() {
                return Err(FormatError::Invalid(format!(
                    "DirectPlan patch[{i}] is empty"
                )));
            }
            total_patch_bytes = total_patch_bytes
                .checked_add(patch.bytes.len())
                .ok_or_else(|| FormatError::Invalid("DirectPlan patch bytes overflow".into()))?;
            if total_patch_bytes > MAX_INLINE_PATCH_BYTES {
                return Err(FormatError::Invalid(format!(
                    "DirectPlan inline patches total {total_patch_bytes} bytes, exceeding cap of {MAX_INLINE_PATCH_BYTES} bytes (8 MiB)"
                )));
            }
            let patch_len = patch.bytes.len() as u64;
            let end = patch.region_offset.checked_add(patch_len).ok_or_else(|| {
                FormatError::Invalid(format!("DirectPlan patch[{i}] region_offset + len overflows"))
            })?;
            if end > self.region_len {
                return Err(FormatError::Invalid(format!(
                    "DirectPlan patch[{i}] range {}..{} exceeds region_len {}",
                    patch.region_offset, end, self.region_len
                )));
            }
            if i > 0 && patch.region_offset < prev_patch_end {
                return Err(FormatError::Invalid(format!(
                    "DirectPlan patch[{i}] at {} overlaps or is unsorted after previous end {prev_patch_end}",
                    patch.region_offset
                )));
            }
            prev_patch_end = end;

            // Verify patch is disjoint from all spans (spans are sorted by region_offset).
            let pos = self
                .spans
                .partition_point(|s| s.region_offset + s.len <= patch.region_offset);
            if let Some(span) = self.spans.get(pos) {
                if span.region_offset < end {
                    return Err(FormatError::Invalid(format!(
                        "DirectPlan patch[{i}] range {}..{} overlaps span range {}..{}",
                        patch.region_offset,
                        end,
                        span.region_offset,
                        span.region_offset + span.len
                    )));
                }
            }
        }

        Ok(())
    }

    /// Build a validated [`DirectPlan`] for all tensors in `component` carrying pack-time
    /// logical `group_id` (`tfs-315`, `tfs-316`).
    ///
    /// Each stored part starts on a 4 KiB boundary. Its bytes remain contiguous
    /// across physical chunk and transfer-window boundaries. A read that does
    /// not meet all direct I/O alignment requirements uses buffered I/O.
    pub fn from_logical_group(
        header: &Header,
        component: &str,
        group_id: u32,
    ) -> format::Result<Self> {
        let tensors = header.group_tensors(component, group_id);
        if tensors.is_empty() {
            return Err(FormatError::Invalid(format!(
                "component {component:?} has no tensors for logical group_id={group_id}"
            )));
        }
        let mut spans = Vec::new();
        let mut cursor = 0u64;
        let mut hasher = Sha256::new();
        hasher.update(component.as_bytes());
        hasher.update(b":group:");
        hasher.update(&group_id.to_le_bytes());

        for tensor in tensors {
            hasher.update(tensor.key.as_bytes());
            for (role, loc) in tensor.locations() {
                if loc.length == 0 {
                    continue;
                }
                hasher.update(role.as_bytes());
                for chunk_span in header.spans(&loc) {
                    if !chunk_span.start.is_multiple_of(ALIGN_4K) {
                        return Err(FormatError::Invalid(format!(
                            "group_id={group_id} tensor {:?} span in chunk {} starts at unaligned offset {}",
                            tensor.key, chunk_span.chunk, chunk_span.start
                        )));
                    }
                    let chunk_ref = &header.chunks[chunk_span.chunk];
                    if !cursor.is_multiple_of(ALIGN_4K) {
                        // A previously padded staging layout must not be reused for these bytes.
                        hasher.update(b":continuation:");
                        hasher.update(&cursor.to_le_bytes());
                    }
                    hasher.update(chunk_ref.sha256.as_bytes());
                    hasher.update(&chunk_span.start.to_le_bytes());
                    hasher.update(&chunk_span.length.to_le_bytes());
                    spans.push(DirectSpan {
                        chunk: chunk_span.chunk,
                        file_offset: chunk_span.start,
                        region_offset: cursor,
                        len: chunk_span.length,
                    });
                    cursor = cursor.checked_add(chunk_span.length).ok_or_else(|| {
                        FormatError::Invalid("DirectPlan logical group region length overflows".into())
                    })?;
                }
                // Pad once per location, including the last part, never between its spans.
                cursor = cursor.checked_next_multiple_of(ALIGN_4K).ok_or_else(|| {
                    FormatError::Invalid("DirectPlan logical group alignment overflows".into())
                })?;
            }
        }
        let plan = Self {
            region_len: cursor,
            content_sha: sha256_hex(&hasher.finish()),
            spans,
            patches: Vec::new(),
        };
        plan.validate()?;
        Ok(plan)
    }
}

/// Caller-supplied bounded host staging buffer for one streaming window.
pub struct StagingSlot<'a> {
    /// Opaque slot identifier passed back to [`DeviceTransferSink::submit_window`].
    pub slot_id: usize,
    /// Mutable staging slice to populate with window bytes.
    pub buf: &'a mut [u8],
}

/// Backend-agnostic sink receiving populated host staging windows (zero CUDA deps in `cozytensors`).
///
/// GPU executors (e.g. `strassen` + `varena`) implement this over a ring of pinned host buffers
/// and asynchronous H2D copy streams. Pure-CPU callers can use [`HostSliceSink`].
pub trait DeviceTransferSink {
    /// Acquire the next bounded staging slot with capacity `>= min(max_bytes, slot_capacity)`.
    fn acquire_staging_slot(&mut self, max_bytes: usize) -> io::Result<StagingSlot<'_>>;

    /// Submit `len` populated bytes in `slot_id` targeting `region_offset` in the destination region.
    fn submit_window(&mut self, slot_id: usize, region_offset: u64, len: usize) -> io::Result<()>;

    /// Wait for all submitted windows to finish transferring and surface any asynchronous errors.
    fn finish(&mut self) -> io::Result<()>;
}

/// Pure-CPU [`DeviceTransferSink`] copying streamed windows into a caller-owned host slice.
pub struct HostSliceSink<'a> {
    dst: &'a mut [u8],
    staging: Vec<u8>,
}

impl<'a> HostSliceSink<'a> {
    /// Create a host sink targeting `dst` with a bounded intermediate staging window of `window_bytes`.
    pub fn new(dst: &'a mut [u8], window_bytes: usize) -> Self {
        let cap = window_bytes.max(ALIGN_4K as usize).min(dst.len().max(1));
        Self {
            dst,
            staging: vec![0u8; cap],
        }
    }
}

impl DeviceTransferSink for HostSliceSink<'_> {
    fn acquire_staging_slot(&mut self, max_bytes: usize) -> io::Result<StagingSlot<'_>> {
        let len = max_bytes.min(self.staging.len());
        Ok(StagingSlot {
            slot_id: 0,
            buf: &mut self.staging[..len],
        })
    }

    fn submit_window(&mut self, slot_id: usize, region_offset: u64, len: usize) -> io::Result<()> {
        if slot_id != 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "unknown slot_id"));
        }
        let start = usize::try_from(region_offset)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "region_offset overflows"))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "window end overflows"))?;
        if end > self.dst.len() || len > self.staging.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "submitted window out of bounds",
            ));
        }
        self.dst[start..end].copy_from_slice(&self.staging[..len]);
        Ok(())
    }

    fn finish(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Configuration for [`DirectReader`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectReaderConfig {
    /// Maximum worker threads reading chunk spans in parallel per window (`>= 1`).
    pub threads: usize,
    /// Target maximum staging window size in bytes (rounded down to 4 KiB, `>= 4 KiB`).
    pub window_bytes: usize,
    /// Attempt Linux `O_DIRECT` when offset, length, and staging pointer are 4 KiB-aligned,
    /// automatically falling back to buffered `pread` when unaligned or unsupported.
    pub direct_io: bool,
}

impl Default for DirectReaderConfig {
    fn default() -> Self {
        Self {
            threads: DEFAULT_IO_THREADS,
            window_bytes: DEFAULT_WINDOW_BYTES,
            direct_io: true,
        }
    }
}

/// Telemetry returned after [`DirectReader::stream_into`] completes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DirectReadStats {
    pub bytes_from_disk: u64,
    pub bytes_from_patches: u64,
    pub direct_io_bytes: u64,
    pub buffered_io_bytes: u64,
    pub windows_submitted: usize,
}

/// One chunk opened for positioned reads: buffered handle always present, plus an optional
/// Linux `O_DIRECT` handle when the filesystem accepts `O_DIRECT`.
struct OpenedChunk {
    buffered: File,
    #[cfg(target_os = "linux")]
    direct: Option<File>,
}

impl OpenedChunk {
    fn open(path: &Path, direct_io: bool) -> io::Result<Self> {
        let buffered = File::open(path)?;
        #[cfg(target_os = "linux")]
        let direct = if direct_io {
            use std::os::unix::fs::OpenOptionsExt;
            OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_DIRECT)
                .open(path)
                .ok()
        } else {
            None
        };
        #[cfg(not(target_os = "linux"))]
        let _ = direct_io;
        Ok(Self {
            buffered,
            #[cfg(target_os = "linux")]
            direct,
        })
    }

    fn read_exact_at(
        &self,
        buf: &mut [u8],
        file_offset: u64,
        direct_counter: &AtomicU64,
        buffered_counter: &AtomicU64,
    ) -> io::Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        #[cfg(target_os = "linux")]
        if let Some(direct_file) = &self.direct {
            let align = ALIGN_4K as usize;
            let aligned = file_offset.is_multiple_of(ALIGN_4K)
                && buf.len().is_multiple_of(align)
                && (buf.as_ptr() as usize).is_multiple_of(align);
            if aligned {
                match read_file_exact_at(direct_file, buf, file_offset) {
                    Ok(()) => {
                        direct_counter.fetch_add(buf.len() as u64, Ordering::Relaxed);
                        return Ok(());
                    }
                    Err(err) if err.raw_os_error() == Some(libc::EINVAL) => {
                        // Filesystem or block-device alignment stricter than 4 KiB: fall back safely.
                    }
                    Err(err) => return Err(err),
                }
            }
        }
        let _ = direct_counter;
        read_file_exact_at(&self.buffered, buf, file_offset)?;
        buffered_counter.fetch_add(buf.len() as u64, Ordering::Relaxed);
        Ok(())
    }
}

/// Safe positioned exact read (`pread` on Unix, `seek_read` loop on Windows) handling `EINTR`
/// and short reads with zero `unsafe`.
pub fn read_file_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        while !buf.is_empty() {
            match file.read_at(buf, offset) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!("unexpected EOF reading at file offset {offset}"),
                    ));
                }
                Ok(n) => {
                    offset = offset.checked_add(n as u64).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidInput, "file offset overflow")
                    })?;
                    buf = &mut buf[n..];
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        while !buf.is_empty() {
            match file.seek_read(buf, offset) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!("unexpected EOF reading at file offset {offset}"),
                    ));
                }
                Ok(n) => {
                    offset = offset.checked_add(n as u64).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidInput, "file offset overflow")
                    })?;
                    buf = &mut buf[n..];
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }
}

/// Read-only direct streaming engine: validates a [`DirectPlan`], opens referenced chunk files
/// once, reads offset-sorted spans in parallel into bounded staging windows, overlays inline
/// patches, and submits each window to a [`DeviceTransferSink`].
#[derive(Debug, Clone)]
pub struct DirectReader {
    config: DirectReaderConfig,
}

impl Default for DirectReader {
    fn default() -> Self {
        Self::new(DirectReaderConfig::default())
    }
}

impl DirectReader {
    pub fn new(config: DirectReaderConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> DirectReaderConfig {
        self.config
    }

    /// Stream `plan` from chunk file paths resolved via `chunk_path` into `sink`.
    pub fn stream_into<F, S>(
        &self,
        plan: &DirectPlan,
        chunk_path: F,
        sink: &mut S,
    ) -> io::Result<DirectReadStats>
    where
        F: FnMut(usize) -> io::Result<PathBuf>,
        S: DeviceTransferSink + ?Sized,
    {
        self.stream_range_into(plan, 0, plan.region_len, chunk_path, sink)
    }

    /// Stream only the sub-range `[range_start, range_end)` of `plan` (for example, one or more
    /// `<= 64 MiB` physical transfer windows of a `> 64 MiB` logical group) into `sink`,
    /// opening only chunks intersecting that range.
    ///
    /// Preserves all [`DirectPlan`] invariants, error propagation, and `sink.finish()` retirement
    /// fence semantics.
    pub fn stream_range_into<F, S>(
        &self,
        plan: &DirectPlan,
        range_start: u64,
        range_end: u64,
        mut chunk_path: F,
        sink: &mut S,
    ) -> io::Result<DirectReadStats>
    where
        F: FnMut(usize) -> io::Result<PathBuf>,
        S: DeviceTransferSink + ?Sized,
    {
        plan.validate()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;

        if range_start > range_end || range_end > plan.region_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "stream range {range_start}..{range_end} out of bounds for region_len {}",
                    plan.region_len
                ),
            ));
        }

        if range_start == range_end || (plan.spans.is_empty() && plan.patches.is_empty()) {
            sink.finish()?;
            return Ok(DirectReadStats::default());
        }

        // Open each chunk intersecting `[range_start, range_end)` once.
        let mut chunks: BTreeMap<usize, OpenedChunk> = BTreeMap::new();
        for span in &plan.spans {
            let span_end = span.region_offset + span.len;
            if span_end <= range_start || span.region_offset >= range_end {
                continue;
            }
            if let std::collections::btree_map::Entry::Vacant(entry) = chunks.entry(span.chunk) {
                let path = chunk_path(span.chunk)?;
                entry.insert(OpenedChunk::open(&path, self.config.direct_io)?);
            }
        }

        let window_cap = self
            .config
            .window_bytes
            .clamp(ALIGN_4K as usize, MAX_TRANSFER_WINDOW_BYTES)
            & !((ALIGN_4K as usize) - 1);
        let threads = self.config.threads.max(1);

        let direct_bytes = AtomicU64::new(0);
        let buffered_bytes = AtomicU64::new(0);
        let mut stats = DirectReadStats::default();

        let mut cursor = range_start;
        while cursor < range_end {
            let remaining = usize::try_from(range_end - cursor).unwrap_or(usize::MAX);
            let ask = remaining.min(window_cap);

            let (slot_id, window_len) = {
                let slot = sink.acquire_staging_slot(ask)?;
                if slot.buf.is_empty() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "DeviceTransferSink returned an empty staging slot",
                    ));
                }
                let window_len = slot.buf.len().min(remaining);
                let window_end = cursor + window_len as u64;
                let window_buf = &mut slot.buf[..window_len];

                // Zero gaps between spans/patches so padding bytes in the region are deterministic.
                window_buf.fill(0);

                // Collect sub-slices of spans intersecting `[cursor, window_end)`.
                let mut tasks = collect_window_span_tasks(plan, cursor, window_end, window_buf);
                let disk_bytes_this_window: u64 =
                    tasks.iter().map(|t| t.dst.len() as u64).sum();

                // Execute reads sorted by `(chunk, file_offset)` across up to `threads` workers.
                tasks.sort_by_key(|t| (t.chunk, t.file_offset));
                execute_span_tasks(
                    &chunks,
                    tasks,
                    threads,
                    &direct_bytes,
                    &buffered_bytes,
                )?;
                stats.bytes_from_disk += disk_bytes_this_window;

                // Overlay any inline patches intersecting `[cursor, window_end)`.
                stats.bytes_from_patches +=
                    apply_window_patches(plan, cursor, window_end, window_buf);

                (slot.slot_id, window_len)
            };

            sink.submit_window(slot_id, cursor, window_len)?;
            stats.windows_submitted += 1;
            cursor += window_len as u64;
        }

        sink.finish()?;
        stats.direct_io_bytes = direct_bytes.load(Ordering::Relaxed);
        stats.buffered_io_bytes = buffered_bytes.load(Ordering::Relaxed);
        Ok(stats)
    }

    /// Convenience helper: materialize `plan` directly into a caller-owned host buffer `dst`.
    pub fn read_into_host<F>(
        &self,
        plan: &DirectPlan,
        chunk_path: F,
        dst: &mut [u8],
    ) -> io::Result<DirectReadStats>
    where
        F: FnMut(usize) -> io::Result<PathBuf>,
    {
        if dst.len() as u64 != plan.region_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "destination length {} does not match DirectPlan region_len {}",
                    dst.len(),
                    plan.region_len
                ),
            ));
        }
        let mut sink = HostSliceSink::new(dst, self.config.window_bytes);
        self.stream_into(plan, chunk_path, &mut sink)
    }
}

struct SpanReadTask<'a> {
    chunk: usize,
    file_offset: u64,
    dst: &'a mut [u8],
}

/// Partition `window_buf` into disjoint mutable slices matching every [`DirectSpan`] overlapping
/// `[window_start, window_end)` without any `unsafe`.
fn collect_window_span_tasks<'a>(
    plan: &DirectPlan,
    window_start: u64,
    window_end: u64,
    mut window_buf: &'a mut [u8],
) -> Vec<SpanReadTask<'a>> {
    let mut tasks = Vec::new();
    let mut buf_region_pos = window_start;

    let first = plan
        .spans
        .partition_point(|s| s.region_offset + s.len <= window_start);

    for span in &plan.spans[first..] {
        if span.region_offset >= window_end {
            break;
        }
        let seg_start = span.region_offset.max(window_start);
        let seg_end = (span.region_offset + span.len).min(window_end);
        if seg_start >= seg_end {
            continue;
        }
        let skip = (seg_start - buf_region_pos) as usize;
        let seg_len = (seg_end - seg_start) as usize;
        let (_, after_skip) = window_buf.split_at_mut(skip);
        let (seg_buf, rest) = after_skip.split_at_mut(seg_len);
        window_buf = rest;
        buf_region_pos = seg_end;

        let file_offset = span.file_offset + (seg_start - span.region_offset);
        tasks.push(SpanReadTask {
            chunk: span.chunk,
            file_offset,
            dst: seg_buf,
        });
    }
    tasks
}

fn execute_span_tasks(
    chunks: &BTreeMap<usize, OpenedChunk>,
    tasks: Vec<SpanReadTask<'_>>,
    threads: usize,
    direct_bytes: &AtomicU64,
    buffered_bytes: &AtomicU64,
) -> io::Result<()> {
    if tasks.is_empty() {
        return Ok(());
    }
    if threads <= 1 || tasks.len() == 1 {
        for task in tasks {
            let chunk = &chunks[&task.chunk];
            chunk.read_exact_at(task.dst, task.file_offset, direct_bytes, buffered_bytes)?;
        }
        return Ok(());
    }

    let worker_count = threads.min(tasks.len());
    let per_worker = tasks.len().div_ceil(worker_count);
    let mut iter = tasks.into_iter();
    let mut buckets: Vec<Vec<SpanReadTask<'_>>> = Vec::with_capacity(worker_count);
    for _ in 0..worker_count {
        let bucket: Vec<_> = iter.by_ref().take(per_worker).collect();
        if !bucket.is_empty() {
            buckets.push(bucket);
        }
    }

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(buckets.len());
        for bucket in buckets {
            handles.push(scope.spawn(move || -> io::Result<()> {
                for task in bucket {
                    let chunk = &chunks[&task.chunk];
                    chunk.read_exact_at(
                        task.dst,
                        task.file_offset,
                        direct_bytes,
                        buffered_bytes,
                    )?;
                }
                Ok(())
            }));
        }
        let mut first_err: Option<io::Error> = None;
        for handle in handles {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(err)) if first_err.is_none() => first_err = Some(err),
                Ok(Err(_)) => {}
                Err(_) if first_err.is_none() => {
                    first_err = Some(io::Error::other("DirectReader worker panicked"));
                }
                Err(_) => {}
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    })
}

fn apply_window_patches(
    plan: &DirectPlan,
    window_start: u64,
    window_end: u64,
    window_buf: &mut [u8],
) -> u64 {
    let mut written = 0u64;
    let first = plan
        .patches
        .partition_point(|p| p.region_offset + p.bytes.len() as u64 <= window_start);
    for patch in &plan.patches[first..] {
        if patch.region_offset >= window_end {
            break;
        }
        let patch_end = patch.region_offset + patch.bytes.len() as u64;
        let seg_start = patch.region_offset.max(window_start);
        let seg_end = patch_end.min(window_end);
        if seg_start >= seg_end {
            continue;
        }
        let src_start = (seg_start - patch.region_offset) as usize;
        let dst_start = (seg_start - window_start) as usize;
        let len = (seg_end - seg_start) as usize;
        window_buf[dst_start..dst_start + len]
            .copy_from_slice(&patch.bytes[src_start..src_start + len]);
        written += len as u64;
    }
    written
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sha256::hex_digest;

    fn valid_sha() -> String {
        hex_digest(b"direct-plan-fixture")
    }

    // Same logical BF16 tensor in an ordinary complete checkpoint and in chunk files.
    // A split may be on either side of a staging-window boundary.
    fn assert_contiguous_split(split: usize, total: usize) {
        use crate::{Body, Checkpoint, Component, Dtype, Header, Location, Metadata, ObjectRef, Tensor};

        let dir = tempfile::tempdir().unwrap();
        let raw: Vec<u8> = (0..total).map(|i| 1 + (i % 254) as u8).collect();
        let chunks = [&raw[..split], &raw[split..]];
        let mut header = Header::new(
            chunks.iter().map(|v| ObjectRef::of(v)).collect(),
            None,
            vec![Component {
                name: "net".into(),
                config: serde_json::Map::from_iter([("rope_theta".into(), 10000.into())]),
                tensors: vec![Tensor {
                    key: "x".into(),
                    dtype: Dtype::BF16,
                    shape: vec![total as u64 / 2],
                    body: Body::Data(Location { chunk: 0, offset: 0, length: total as u64 }),
                }],
                ..Default::default()
            }],
            Metadata::new(),
        ).unwrap();
        header.set_tensor_group_id("net", "x", Some(0)).unwrap();
        let mut bytes = header.to_cbor().unwrap();
        let header = Header::from_cbor(&bytes).unwrap();
        let path = |i: usize| dir.path().join(format!("part-{split}-{i}"));
        for (i, chunk) in chunks.into_iter().enumerate() {
            std::fs::write(path(i), chunk).unwrap();
            bytes.resize(bytes.len().next_multiple_of(4096), 0);
            bytes.extend_from_slice(chunk);
        }
        let complete = dir.path().join("split.cozytensors");
        std::fs::write(&complete, bytes).unwrap();
        let ordinary = Checkpoint::open_file(&complete).unwrap().read("net", "x").unwrap();
        assert_eq!(ordinary, raw);
        let plan = DirectPlan::from_logical_group(&header, "net", 0).unwrap();
        for direct_io in [false, true] {
            let reader = DirectReader::new(DirectReaderConfig { threads: 1, window_bytes: 4096, direct_io });
            let mut dst = vec![0xff; plan.region_len as usize];
            let stats = reader.read_into_host(&plan, |i| Ok(path(i)), &mut dst).unwrap();
            let mismatch = dst[..total].iter().zip(&ordinary).position(|(a, b)| a != b);
            assert_eq!(mismatch, None, "split={split}");
            assert_eq!(plan.spans[1].region_offset, split as u64);
            assert_eq!(plan.region_len, (total as u64).next_multiple_of(ALIGN_4K));
            assert!(dst[total..].iter().all(|&byte| byte == 0));
            assert_eq!(stats.bytes_from_disk, total as u64);
            assert_eq!(stats.direct_io_bytes + stats.buffered_io_bytes, total as u64);
            if !split.is_multiple_of(4096) {
                assert!(stats.buffered_io_bytes > 0);
            }
        }
    }

    #[test]
    fn continuation_after_two_bytes() {
        assert_contiguous_split(2, 4);
    }

    #[test]
    fn continuation_before_window_boundary() {
        assert_contiguous_split(4094, 8192);
    }

    #[test]
    fn continuation_at_window_boundary() {
        assert_contiguous_split(4096, 8192);
    }

    #[test]
    fn continuation_past_window_boundary() {
        assert_contiguous_split(4098, 8192);
    }

    #[test]
    fn only_adjacent_next_chunk_continuations_can_start_unaligned() {
        let mut plan = DirectPlan {
            region_len: 8192,
            content_sha: valid_sha(),
            spans: vec![
                DirectSpan { chunk: 1, file_offset: 4096, region_offset: 0, len: 2 },
                DirectSpan { chunk: 2, file_offset: 0, region_offset: 2, len: 3 },
            ],
            patches: vec![],
        };
        for (chunk, file_offset, region_offset) in [
            (2, 0, 1),    // overlap
            (2, 0, 3),    // gap
            (1, 0, 2),    // same chunk
            (0, 0, 2),    // previous chunk
            (3, 0, 2),    // skipped chunk
            (2, 4096, 2), // not at byte zero
            (2, 1, 2),    // unaligned source
        ] {
            plan.spans[1] = DirectSpan { chunk, file_offset, region_offset, len: 3 };
            assert!(plan.validate().is_err(), "unexpectedly accepted {:?}", plan.spans);
        }
    }

    #[test]
    fn unrepresentable_file_end_and_part_padding_are_refused() {
        use crate::{Body, Component, Dtype, Location, Metadata, ObjectRef, Tensor};

        let plan = DirectPlan {
            region_len: 4096,
            content_sha: valid_sha(),
            spans: vec![DirectSpan {
                chunk: 0,
                file_offset: u64::MAX - 4095,
                region_offset: 0,
                len: 4096,
            }],
            patches: vec![],
        };
        assert!(plan.validate().unwrap_err().to_string().contains("file_offset + len"));

        // An unknown dtype's declared length is authoritative. No payload allocation.
        let mut header = Header::new(
            vec![ObjectRef::new(valid_sha(), u64::MAX).unwrap()],
            None,
            vec![Component {
                name: "net".into(),
                tensors: vec![Tensor {
                    key: "x".into(),
                    dtype: Dtype::parse("future"),
                    shape: vec![1],
                    body: Body::Data(Location { chunk: 0, offset: 0, length: u64::MAX }),
                }],
                ..Default::default()
            }],
            Metadata::new(),
        ).unwrap();
        header.set_tensor_group_id("net", "x", Some(0)).unwrap();
        let err = DirectPlan::from_logical_group(&header, "net", 0).unwrap_err();
        assert!(err.to_string().contains("alignment overflows"));
    }

    #[test]
    fn continuation_stops_at_each_encoded_part_and_tensor_boundary() {
        use crate::{Body, Component, Dtype, Encoding, Location, Metadata, ObjectRef, Part, Tensor};

        let dir = tempfile::tempdir().unwrap();
        let scale = [1.0f32, 2.0].map(f32::to_le_bytes);
        let scale = scale.as_flattened();
        let mut first = vec![0xee; 4096];
        first.extend_from_slice(&[1, 2]);
        let chunks: [&[u8]; 6] = [&first, &[3], &[4, 5, 6], &scale[..3], &scale[3..], &[7, 8]];
        let path = |i: usize| dir.path().join(format!("chunk-{i}"));
        for (i, bytes) in chunks.iter().enumerate() {
            std::fs::write(path(i), bytes).unwrap();
        }
        let mut header = Header::new(
            chunks.iter().map(|v| ObjectRef::of(v)).collect(),
            None,
            vec![Component {
                name: "net".into(),
                tensors: vec![
                    Tensor {
                        key: "x".into(),
                        shape: vec![2, 3],
                        dtype: Dtype::BF16,
                        body: Body::Encoded {
                            encoding: Encoding::fp8_rowwise(),
                            parts: vec![
                                Part {
                                    role: "weight".into(), dtype: Dtype::F8_E4M3, shape: vec![2, 3],
                                    chunk: 0, offset: 4096, length: 6,
                                },
                                Part {
                                    role: "scale".into(), dtype: Dtype::F32, shape: vec![2],
                                    chunk: 3, offset: 0, length: 8,
                                },
                            ],
                        },
                    },
                    Tensor {
                        key: "y".into(),
                        shape: vec![1],
                        dtype: Dtype::BF16,
                        body: Body::Data(Location { chunk: 5, offset: 0, length: 2 }),
                    },
                ],
                ..Default::default()
            }],
            Metadata::new(),
        ).unwrap();
        for key in ["x", "y"] {
            header.set_tensor_group_id("net", key, Some(3)).unwrap();
        }
        let plan = DirectPlan::from_logical_group(&header, "net", 3).unwrap();
        assert_eq!(plan.region_len, 3 * ALIGN_4K);
        let offsets: Vec<_> = plan.spans.iter().map(|s| s.region_offset).collect();
        assert_eq!(offsets, [0, 2, 3, 4096, 4099, 8192]);
        let reader = DirectReader::new(DirectReaderConfig { threads: 3, window_bytes: 4096, direct_io: true });
        let mut dst = vec![0xff; plan.region_len as usize];
        let stats = reader.read_into_host(&plan, |i| Ok(path(i)), &mut dst).unwrap();
        assert_eq!((stats.bytes_from_disk, stats.buffered_io_bytes), (16, 16));
        let mut expected = vec![0u8; 12288];
        expected[..6].copy_from_slice(&[1, 2, 3, 4, 5, 6]);
        expected[4096..4104].copy_from_slice(scale);
        expected[8192..8194].copy_from_slice(&[7, 8]);
        assert_eq!(dst, expected);

        // The tail alone must remain readable without opening earlier chunks.
        let mut tail = [0xFF; 7];
        let mut sink = HostSliceSink::new(&mut tail, 4096);
        reader.stream_range_into(&plan, 3, 6, |i| {
            assert_eq!(i, 2);
            Ok(path(i))
        }, &mut sink).unwrap();
        assert_eq!(tail, [0xFF, 0xFF, 0xFF, 4, 5, 6, 0xFF]);
    }

    #[test]
    fn direct_plan_validation_rejects_bad_alignment_overlap_and_patch_cap() {
        // 1. Unaligned file_offset
        let unaligned_file = DirectPlan {
            region_len: 16384,
            content_sha: valid_sha(),
            spans: vec![DirectSpan {
                chunk: 0,
                file_offset: 128,
                region_offset: 0,
                len: 4096,
            }],
            patches: vec![],
        };
        assert!(unaligned_file.validate().is_err());

        // 2. Unaligned region_offset
        let unaligned_region = DirectPlan {
            region_len: 16384,
            content_sha: valid_sha(),
            spans: vec![DirectSpan {
                chunk: 0,
                file_offset: 0,
                region_offset: 256,
                len: 4096,
            }],
            patches: vec![],
        };
        assert!(unaligned_region.validate().is_err());

        // 3. Overlapping spans
        let overlapping_spans = DirectPlan {
            region_len: 16384,
            content_sha: valid_sha(),
            spans: vec![
                DirectSpan {
                    chunk: 0,
                    file_offset: 0,
                    region_offset: 0,
                    len: 8192,
                },
                DirectSpan {
                    chunk: 0,
                    file_offset: 8192,
                    region_offset: 4096,
                    len: 4096,
                },
            ],
            patches: vec![],
        };
        assert!(overlapping_spans.validate().is_err());

        // 4. Patch overlapping a span
        let patch_overlaps_span = DirectPlan {
            region_len: 16384,
            content_sha: valid_sha(),
            spans: vec![DirectSpan {
                chunk: 0,
                file_offset: 0,
                region_offset: 0,
                len: 4096,
            }],
            patches: vec![InlinePatch {
                region_offset: 4092,
                bytes: vec![1, 2, 3, 4, 5, 6, 7, 8],
            }],
        };
        assert!(patch_overlaps_span.validate().is_err());

        // 5. Inline patches exceeding 8 MiB cap
        let over_cap = DirectPlan {
            region_len: (MAX_INLINE_PATCH_BYTES as u64) + 16384,
            content_sha: valid_sha(),
            spans: vec![],
            patches: vec![
                InlinePatch {
                    region_offset: 0,
                    bytes: vec![0xAA; MAX_INLINE_PATCH_BYTES],
                },
                InlinePatch {
                    region_offset: MAX_INLINE_PATCH_BYTES as u64,
                    bytes: vec![0xBB; 1],
                },
            ],
        };
        let err = over_cap.validate().unwrap_err();
        assert!(err.to_string().contains("8 MiB"), "unexpected error: {err}");

        // 6. Bad content_sha
        let bad_sha = DirectPlan {
            region_len: 4096,
            content_sha: "not-a-sha".into(),
            spans: vec![],
            patches: vec![],
        };
        assert!(bad_sha.validate().is_err());
    }

    #[test]
    fn direct_reader_streams_multi_span_and_inline_patches_across_windows() {
        let dir = tempfile::tempdir().unwrap();
        let chunk0_path = dir.path().join("chunk0.bin");
        let chunk1_path = dir.path().join("chunk1.bin");

        let chunk0: Vec<u8> = (0..(16 * 1024)).map(|i| ((i * 7 + 3) % 251) as u8).collect();
        let chunk1: Vec<u8> = (0..(12 * 1024)).map(|i| ((i * 13 + 11) % 241) as u8).collect();
        std::fs::write(&chunk0_path, &chunk0).unwrap();
        std::fs::write(&chunk1_path, &chunk1).unwrap();

        let patch_a = vec![0xDE, 0xAD, 0xBE, 0xEF, 0x11, 0x22, 0x33, 0x44];
        let patch_b = vec![0x55; 600]; // spans across a 4 KiB window boundary below!

        let region_len = 24 * 1024;
        let plan = DirectPlan {
            region_len,
            content_sha: valid_sha(),
            spans: vec![
                DirectSpan {
                    chunk: 0,
                    file_offset: 4096,
                    region_offset: 0,
                    len: 6000, // unaligned length -> exercises buffered fallback cleanly
                },
                DirectSpan {
                    chunk: 1,
                    file_offset: 0,
                    region_offset: 8192,
                    len: 8192,
                },
                DirectSpan {
                    chunk: 0,
                    file_offset: 8192,
                    region_offset: 16384,
                    len: 4096,
                },
            ],
            patches: vec![
                InlinePatch {
                    region_offset: 6100,
                    bytes: patch_a.clone(),
                },
                InlinePatch {
                    region_offset: 20480 - 100, // crosses the 20480 window boundary if window=4096!
                    bytes: vec![0x77; 100],
                },
                InlinePatch {
                    region_offset: 20480,
                    bytes: patch_b.clone(),
                },
            ],
        };
        // Note: span[2] ends at 16384 + 4096 = 20480, so place the crossing patch at 20480..21080
        // and test crossing a 4 KiB boundary at 20480+3900 = 24380? Wait: span[2] ends at 20480,
        // so [20480-100..20480) would overlap span[2]! Let's verify overlap rejection first,
        // then test a valid non-overlapping crossing patch!
        assert!(plan.validate().is_err());

        let valid_plan = DirectPlan {
            region_len: 28 * 1024,
            content_sha: valid_sha(),
            spans: vec![
                DirectSpan {
                    chunk: 0,
                    file_offset: 4096,
                    region_offset: 0,
                    len: 6000,
                },
                DirectSpan {
                    chunk: 1,
                    file_offset: 0,
                    region_offset: 8192,
                    len: 8192,
                },
                DirectSpan {
                    chunk: 0,
                    file_offset: 8192,
                    region_offset: 16384,
                    len: 4096,
                },
            ],
            patches: vec![
                InlinePatch {
                    region_offset: 6100,
                    bytes: patch_a.clone(),
                },
                // Crosses the 24 KiB window boundary (24576) when window_bytes = 4096!
                InlinePatch {
                    region_offset: 24576 - 200,
                    bytes: patch_b.clone(),
                },
            ],
        };
        valid_plan.validate().unwrap();

        let reader = DirectReader::new(DirectReaderConfig {
            threads: 3,
            window_bytes: 4096,
            direct_io: true,
        });
        let mut dst = vec![0xFFu8; valid_plan.region_len as usize];
        let paths = [chunk0_path, chunk1_path];
        let stats = reader
            .read_into_host(&valid_plan, |idx| Ok(paths[idx].clone()), &mut dst)
            .unwrap();

        assert_eq!(stats.bytes_from_disk, 6000 + 8192 + 4096);
        assert_eq!(stats.bytes_from_patches, (patch_a.len() + patch_b.len()) as u64);
        assert_eq!(stats.windows_submitted, 7); // 28 KiB / 4 KiB
        assert_eq!(
            stats.direct_io_bytes + stats.buffered_io_bytes,
            stats.bytes_from_disk
        );

        let mut expected = vec![0u8; valid_plan.region_len as usize];
        expected[0..6000].copy_from_slice(&chunk0[4096..4096 + 6000]);
        expected[6100..6100 + patch_a.len()].copy_from_slice(&patch_a);
        expected[8192..16384].copy_from_slice(&chunk1[0..8192]);
        expected[16384..20480].copy_from_slice(&chunk0[8192..12288]);
        expected[24576 - 200..24576 - 200 + patch_b.len()].copy_from_slice(&patch_b);
        assert_eq!(dst, expected);
    }

    #[test]
    fn logical_group_streams_across_multiple_chunks_and_transfer_windows() {
        use crate::format::{Body, ClassRef, Component, Dtype, Location, Metadata, ObjectRef, Tensor};

        let dir = tempfile::tempdir().unwrap();
        let c0: Vec<u8> = (0..(16 * 1024)).map(|i| ((i * 5 + 1) % 251) as u8).collect();
        let c1: Vec<u8> = (0..(12 * 1024)).map(|i| ((i * 11 + 7) % 241) as u8).collect();
        let c0_ref = ObjectRef::of(&c0);
        let c1_ref = ObjectRef::of(&c1);
        let c0_path = dir.path().join("c0.bin");
        let c1_path = dir.path().join("c1.bin");
        std::fs::write(&c0_path, &c0).unwrap();
        std::fs::write(&c1_path, &c1).unwrap();

        let mut header = Header::new(
            vec![c0_ref, c1_ref],
            None,
            vec![Component {
                name: "transformer".into(),
                class: ClassRef::new("cozy", "1", "DiT"),
                tensors: vec![
                    // Tensor spans across chunk 0 (offset 4096..16384 = 12 KiB) + chunk 1 (0..8192 = 8 KiB) = 20 KiB.
                    Tensor {
                        key: "block.0.qkv".into(),
                        dtype: Dtype::U8,
                        shape: vec![20 * 1024],
                        body: Body::Data(Location {
                            chunk: 0,
                            offset: 4096,
                            length: 20 * 1024,
                        }),
                    },
                    Tensor {
                        key: "block.0.norm".into(),
                        dtype: Dtype::U8,
                        shape: vec![4096],
                        body: Body::Data(Location {
                            chunk: 1,
                            offset: 8192,
                            length: 4096,
                        }),
                    },
                ],
                ..Default::default()
            }],
            Metadata::new(),
        )
        .unwrap();
        header
            .set_tensor_group_id("transformer", "block.0.qkv", Some(42))
            .unwrap();
        header
            .set_tensor_group_id("transformer", "block.0.norm", Some(42))
            .unwrap();

        let plan = DirectPlan::from_logical_group(&header, "transformer", 42).unwrap();
        assert_eq!(plan.region_len, 24 * 1024);
        assert_eq!(plan.spans.len(), 3);

        let reader = DirectReader::new(DirectReaderConfig {
            threads: 2,
            window_bytes: 8192,
            direct_io: false,
        });
        let paths = [c0_path, c1_path];
        let mut dst = vec![0u8; 24 * 1024];
        {
            let mut sink = HostSliceSink::new(&mut dst, 8192);
            // Stream first half [0..12288) then second half [12288..24576) separately.
            let s1 = reader
                .stream_range_into(&plan, 0, 12288, |i| Ok(paths[i].clone()), &mut sink)
                .unwrap();
            assert_eq!(s1.bytes_from_disk, 12288);
            let s2 = reader
                .stream_range_into(&plan, 12288, 24576, |i| Ok(paths[i].clone()), &mut sink)
                .unwrap();
            assert_eq!(s2.bytes_from_disk, 12288);
        }
        let mut expected = Vec::with_capacity(24 * 1024);
        expected.extend_from_slice(&c0[4096..16384]);
        expected.extend_from_slice(&c1[0..8192]);
        expected.extend_from_slice(&c1[8192..12288]);
        assert_eq!(dst, expected);
    }
}
