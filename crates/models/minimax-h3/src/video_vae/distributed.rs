//! Crate-private distributed temporal-window slicing, seam crossfade assembly, background CPU
//! tile-stitching pipeline, bounded `<= 64 MiB` ragged P2P gather, and Ulysses broadcast packets
//! for MiniMax-H3's `CausalTemporalDecodePlan` (`#5564`).

use std::sync::mpsc::{Receiver, SyncSender};
use std::thread::JoinHandle;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use strassen::prelude::*;
use strassen_media::tiling::{
    Rgb8FrameChunk, TileGridPlan, blend_f32, slice_axis_f32,
};
use strassen_model::{BinaryPacketReader, BinaryPacketWriter, ModelError, Result as ModelResult};

use crate::video_io::stitch_host_tiles;

use crate::video_vae::tiling::{
    H3SpatialDecodePlan, TemporalDecodePlan, denormalize_ncthw_to_rgb8_frames,
};
use crate::{MinimaxH3Error, Result};

/// Upper bound on per-transfer host/device staging bytes during multi-GPU temporal Video VAE
/// gather (`64 MiB`), keeping rank-0 GPU receive buffer and host RAM tightly bounded up to 4K.
const H3_VAE_GATHER_CHUNK_BYTES: usize = 64 * 1024 * 1024;

#[inline]
fn h3_invalid_op(op: &str, err: impl std::fmt::Display) -> AuthorError {
    AuthorError::InvalidOp {
        op: op.to_owned(),
        detail: err.to_string(),
    }
}

// ============================================================================
// Temporal Window Partition & Exact Per-Rank Layout
// ============================================================================

/// Contiguous slice of H3 temporal decode windows `[window_start, window_end)` owned by `rank`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct H3TemporalWindowSlice {
    pub(crate) rank: usize,
    pub(crate) window_start: usize,
    pub(crate) window_end: usize,
}

impl H3TemporalWindowSlice {
    #[inline]
    pub(crate) const fn all(num_windows: usize) -> Self {
        Self {
            rank: 0,
            window_start: 0,
            window_end: num_windows,
        }
    }

    #[inline]
    pub(crate) const fn len(&self) -> usize {
        self.window_end.saturating_sub(self.window_start)
    }

    #[inline]
    pub(crate) const fn is_empty(&self) -> bool {
        self.window_start >= self.window_end
    }
}

/// Deterministic contiguous partition of `0..num_windows` across `world_size` ranks.
///
/// Interior temporal overlap cross-fades run locally in parallel on each rank so only
/// `min(num_windows, world_size) - 1` seams cross inter-rank collectives. When
/// `num_windows > world_size` with a remainder, rank 0 receives `base` windows and ranks
/// `1..=rem` receive `base + 1` so rank 0 finishes first and streams immediately to MP4.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct H3TemporalWindowPlan {
    pub(crate) num_windows: usize,
    pub(crate) world_size: usize,
    pub(crate) slices: Vec<H3TemporalWindowSlice>,
}

impl H3TemporalWindowPlan {
    pub(crate) fn build(num_windows: usize, world_size: usize) -> Self {
        let w = world_size.max(1);
        let (base, rem) = (num_windows / w, num_windows % w);
        let mut slices = Vec::with_capacity(w);
        let mut cursor = 0usize;
        for rank in 0..w {
            let count = if base == 0 {
                usize::from(rank < rem)
            } else if rem > 0 && rank >= 1 && rank <= rem {
                base + 1
            } else {
                base
            };
            slices.push(H3TemporalWindowSlice {
                rank,
                window_start: cursor,
                window_end: cursor + count,
            });
            cursor += count;
        }
        debug_assert_eq!(cursor, num_windows);
        Self {
            num_windows,
            world_size: w,
            slices,
        }
    }

    #[inline]
    pub(crate) fn active_ranks(&self) -> usize {
        self.num_windows.min(self.world_size)
    }

    #[inline]
    pub(crate) fn slice_for_rank(&self, rank: usize) -> H3TemporalWindowSlice {
        self.slices.get(rank).copied().unwrap_or(H3TemporalWindowSlice {
            rank,
            window_start: self.num_windows,
            window_end: self.num_windows,
        })
    }
}

/// Exact deterministic frame and byte layout produced by one rank's [`H3TemporalWindowSlice`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct H3SliceFrameLayout {
    pub(crate) head_f32_frames: usize,
    pub(crate) rgb8_frames: usize,
    pub(crate) tail_f32_frames: usize,
    pub(crate) head_f32_bytes: usize,
    pub(crate) rgb8_bytes: usize,
    pub(crate) tail_f32_bytes: usize,
}

#[inline]
fn window_frame_geometry(plan: &TemporalDecodePlan) -> (usize, usize, bool) {
    let win_lat = plan.windows.first().map_or(0, |w| w.latent_len());
    let clip_t = win_lat.saturating_mul(plan.temporal_ratio);
    let trimmed0_len = plan
        .chunk_num_frames
        .min(clip_t)
        .saturating_sub(plan.frame_pre_padding);
    let trimmed1_len = if plan.token_drop > 0 {
        let f_start = plan.chunk_num_frames;
        let f_end = f_start.saturating_add(plan.chunk_num_frames).min(clip_t);
        f_end
            .saturating_sub(f_start)
            .saturating_sub(plan.frame_pre_padding)
    } else {
        0
    };
    (trimmed0_len, trimmed1_len, plan.token_drop > 0 && trimmed1_len > 0)
}

impl H3SliceFrameLayout {
    pub(crate) fn compute(
        plan: &TemporalDecodePlan,
        pix_h: usize,
        pix_w: usize,
        out_channels: usize,
        slice: &H3TemporalWindowSlice,
    ) -> Result<Self> {
        let (trimmed0_len, trimmed1_len, has_overlap_sub) = window_frame_geometry(plan);
        let f32_frame_bytes = out_channels
            .checked_mul(pix_h)
            .and_then(|v| v.checked_mul(pix_w))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| MinimaxH3Error::Geometry("f32 frame byte size overflow".into()))?;
        let rgb8_frame_bytes = pix_h
            .checked_mul(pix_w)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| MinimaxH3Error::Geometry("rgb8 frame byte size overflow".into()))?;

        let (mut head_f32_frames, mut rgb8_frames, mut tail_f32_frames) = (0, 0, 0);
        if !slice.is_empty() && trimmed0_len > 0 {
            for w in slice.window_start..slice.window_end {
                let rem = plan
                    .output_frames
                    .saturating_sub(w.saturating_mul(trimmed0_len));
                let keep0 = trimmed0_len.min(rem);
                if slice.rank > 0
                    && w == slice.window_start
                    && has_overlap_sub
                    && plan.frame_overlap > 0
                {
                    if rem > 0 {
                        head_f32_frames = plan.frame_overlap.min(trimmed0_len);
                        rgb8_frames += keep0.saturating_sub(head_f32_frames);
                    }
                } else {
                    rgb8_frames += keep0;
                }
            }
            if has_overlap_sub {
                if slice.window_end == plan.windows.len() {
                    let tail_rem = plan
                        .output_frames
                        .saturating_sub(plan.windows.len().saturating_mul(trimmed0_len));
                    rgb8_frames += trimmed1_len.min(tail_rem);
                } else if plan.frame_overlap > 0
                    && plan.output_frames > slice.window_end.saturating_mul(trimmed0_len)
                {
                    tail_f32_frames = trimmed1_len;
                }
            }
        }
        let head_f32_bytes = head_f32_frames
            .checked_mul(f32_frame_bytes)
            .ok_or_else(|| MinimaxH3Error::Geometry("head_f32 byte size overflow".into()))?;
        let rgb8_bytes = rgb8_frames
            .checked_mul(rgb8_frame_bytes)
            .ok_or_else(|| MinimaxH3Error::Geometry("rgb8 byte size overflow".into()))?;
        let tail_f32_bytes = tail_f32_frames
            .checked_mul(f32_frame_bytes)
            .ok_or_else(|| MinimaxH3Error::Geometry("tail_f32 byte size overflow".into()))?;

        Ok(Self {
            head_f32_frames,
            rgb8_frames,
            tail_f32_frames,
            head_f32_bytes,
            rgb8_bytes,
            tail_f32_bytes,
        })
    }
}

// ============================================================================
// Seam Crossfade Assembler & Background Tile-Stitch Pipeline
// ============================================================================

fn emit_ncthw_f32_to_rgb8_chunk(
    piece: (Vec<f32>, Vec<usize>),
    rem: usize,
) -> Result<Option<Rgb8FrameChunk>> {
    if rem == 0 {
        return Ok(None);
    }
    let pt = piece.1[2];
    let take = pt.min(rem);
    let ready = if take == pt {
        piece
    } else {
        slice_axis_f32(&piece.0, &piece.1, 2, 0, take)?
    };
    let (t, h, w) = (ready.1[2], ready.1[3], ready.1[4]);
    let data = denormalize_ncthw_to_rgb8_frames(&ready.0, t, h, w)?;
    Ok(Some(Rgb8FrameChunk {
        num_frames: t,
        height: h,
        width: w,
        data,
    }))
}

fn blend_seam_head_to_rgb8(
    plan: &TemporalDecodePlan,
    prev_overlap: (Vec<f32>, Vec<usize>),
    head_f32: &[f32],
    head_sh: &[usize],
    emitted_frames: usize,
) -> Result<Option<Rgb8FrameChunk>> {
    let blended = blend_f32(
        &prev_overlap.0,
        &prev_overlap.1,
        head_f32,
        head_sh,
        plan.frame_overlap,
        -3,
    )?;
    let rem = plan.output_frames.saturating_sub(emitted_frames);
    emit_ncthw_f32_to_rgb8_chunk(blended, rem)
}

pub(crate) struct H3SliceFinish {
    pub(crate) head_f32: Option<(Vec<f32>, Vec<usize>)>,
    pub(crate) tail_chunks: Vec<Rgb8FrameChunk>,
    pub(crate) tail_f32: Option<(Vec<f32>, Vec<usize>)>,
}

/// Stateful per-rank streaming assembler for H3's `CausalTemporalDecodePlan` windows.
pub(crate) struct H3WindowSliceAssembler {
    plan: TemporalDecodePlan,
    slice: H3TemporalWindowSlice,
    next_window_idx: usize,
    trimmed0_len: usize,
    has_overlap_sub: bool,
    prev_overlap: Option<(Vec<f32>, Vec<usize>)>,
    head_f32: Option<(Vec<f32>, Vec<usize>)>,
}

impl H3WindowSliceAssembler {
    pub(crate) fn new(plan: TemporalDecodePlan, slice: H3TemporalWindowSlice) -> Self {
        let (trimmed0_len, _, has_overlap_sub) = window_frame_geometry(&plan);
        Self {
            plan,
            slice,
            next_window_idx: slice.window_start,
            trimmed0_len,
            has_overlap_sub,
            prev_overlap: None,
            head_f32: None,
        }
    }

    pub(crate) fn push_clip(
        &mut self,
        clip: Vec<f32>,
        clip_sh: Vec<usize>,
    ) -> Result<Vec<Rgb8FrameChunk>> {
        if self.next_window_idx >= self.slice.window_end {
            return Err(MinimaxH3Error::Geometry(format!(
                "H3WindowSliceAssembler rank {} received extra clip past window_end {}",
                self.slice.rank, self.slice.window_end
            )));
        }
        let w = self.next_window_idx;
        self.next_window_idx += 1;
        let num_sub = usize::from(self.plan.token_drop > 0) + 1;
        let clip_t = clip_sh[2];
        let mut chunks = Vec::new();
        for j in 0..num_sub {
            let f_start = j * self.plan.chunk_num_frames;
            let raw_len = (f_start + self.plan.chunk_num_frames)
                .min(clip_t)
                .saturating_sub(f_start);
            if raw_len <= self.plan.frame_pre_padding {
                continue;
            }
            let trimmed = slice_axis_f32(
                &clip,
                &clip_sh,
                2,
                f_start + self.plan.frame_pre_padding,
                raw_len - self.plan.frame_pre_padding,
            )?;
            if j == 0 {
                let rem = self
                    .plan
                    .output_frames
                    .saturating_sub(w.saturating_mul(self.trimmed0_len));
                let is_follower_first = self.slice.rank > 0 && w == self.slice.window_start;
                if is_follower_first && self.has_overlap_sub && self.plan.frame_overlap > 0 {
                    if rem > 0 {
                        // Preserve full untruncated `frame_overlap` frames in `f32` so rank 0's
                        // `blend_f32` uses identical `linear_blend_weights(extent)` to `W = 1`.
                        let head_len = self.plan.frame_overlap.min(trimmed.1[2]);
                        let head = if head_len == trimmed.1[2] {
                            trimmed.clone()
                        } else {
                            slice_axis_f32(&trimmed.0, &trimmed.1, 2, 0, head_len)?
                        };
                        self.head_f32 = Some(head);
                        let mid_len = trimmed.1[2].min(rem).saturating_sub(head_len);
                        if mid_len > 0 {
                            let mid =
                                slice_axis_f32(&trimmed.0, &trimmed.1, 2, head_len, mid_len)?;
                            if let Some(ch) = emit_ncthw_f32_to_rgb8_chunk(mid, mid_len)? {
                                chunks.push(ch);
                            }
                        }
                    }
                } else {
                    let piece = match self.prev_overlap.take() {
                        Some((ov_buf, ov_sh)) => blend_f32(
                            &ov_buf,
                            &ov_sh,
                            &trimmed.0,
                            &trimmed.1,
                            self.plan.frame_overlap,
                            -3,
                        )?,
                        None => trimmed,
                    };
                    if let Some(ch) = emit_ncthw_f32_to_rgb8_chunk(piece, rem)? {
                        chunks.push(ch);
                    }
                }
            } else {
                self.prev_overlap = Some(trimmed);
            }
        }
        Ok(chunks)
    }

    pub(crate) fn finish(mut self) -> Result<H3SliceFinish> {
        if self.next_window_idx != self.slice.window_end {
            return Err(MinimaxH3Error::Geometry(format!(
                "H3WindowSliceAssembler rank {} finished at window {} != expected {}",
                self.slice.rank, self.next_window_idx, self.slice.window_end
            )));
        }
        let mut tail_chunks = Vec::new();
        let mut tail_f32 = None;
        if let Some(ov) = self.prev_overlap.take() {
            if self.slice.window_end == self.plan.windows.len() {
                let rem = self
                    .plan
                    .output_frames
                    .saturating_sub(self.plan.windows.len().saturating_mul(self.trimmed0_len));
                if let Some(ch) = emit_ncthw_f32_to_rgb8_chunk(ov, rem)? {
                    tail_chunks.push(ch);
                }
            } else if self.has_overlap_sub
                && self.plan.frame_overlap > 0
                && self.plan.output_frames
                    > self.slice.window_end.saturating_mul(self.trimmed0_len)
            {
                tail_f32 = Some(ov);
            }
        }
        Ok(H3SliceFinish {
            head_f32: self.head_f32.take(),
            tail_chunks,
            tail_f32,
        })
    }
}

pub(crate) struct H3SliceStitchOutput {
    pub(crate) emitted_rgb8_frames: usize,
    pub(crate) head_f32: Option<(Vec<f32>, Vec<usize>)>,
    pub(crate) tail_f32: Option<(Vec<f32>, Vec<usize>)>,
    pub(crate) stitch_ms: f64,
    pub(crate) rgb8_ms: f64,
}

enum SliceWorkerOut {
    Window {
        chunks: Vec<Rgb8FrameChunk>,
        stitch_ms: f64,
        rgb8_ms: f64,
    },
    Finished {
        finish: H3SliceFinish,
        rgb8_ms: f64,
    },
}

/// RAII `Drop`-safe background CPU Rayon tile-stitch + seam-blend + RGB8 conversion pipeline.
pub(crate) struct H3SliceStitchPipeline {
    tx_in: Option<SyncSender<HostTensor>>,
    rx_out: Option<Receiver<Result<SliceWorkerOut>>>,
    worker: Option<JoinHandle<()>>,
    emitted_rgb8_frames: usize,
    head_f32: Option<(Vec<f32>, Vec<usize>)>,
    tail_f32: Option<(Vec<f32>, Vec<usize>)>,
    stitch_ms: f64,
    rgb8_ms: f64,
}

impl Drop for H3SliceStitchPipeline {
    fn drop(&mut self) {
        drop(self.tx_in.take());
        drop(self.rx_out.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl H3SliceStitchPipeline {
    pub(crate) fn spawn(
        plan: TemporalDecodePlan,
        slice: H3TemporalWindowSlice,
        grid: &TileGridPlan,
    ) -> Self {
        let (num_rows, num_cols) = (grid.num_rows(), grid.num_cols());
        let (y_overlaps, x_overlaps) = (grid.y.overlaps.clone(), grid.x.overlaps.clone());
        let (tx_in, rx_in) = std::sync::mpsc::sync_channel::<HostTensor>(1);
        let (tx_out, rx_out) = std::sync::mpsc::sync_channel::<Result<SliceWorkerOut>>(2);

        let worker = std::thread::spawn(move || {
            let mut assembler = H3WindowSliceAssembler::new(plan, slice);
            while let Ok(out_h) = rx_in.recv() {
                let res = (|| -> Result<SliceWorkerOut> {
                    let t_st = Instant::now();
                    let (clip, clip_sh) =
                        stitch_host_tiles(&out_h, num_rows, num_cols, &y_overlaps, &x_overlaps)?;
                    let stitch_ms = t_st.elapsed().as_secs_f64() * 1000.0;
                    let t_rgb = Instant::now();
                    let chunks = assembler.push_clip(clip, clip_sh)?;
                    Ok(SliceWorkerOut::Window {
                        chunks,
                        stitch_ms,
                        rgb8_ms: t_rgb.elapsed().as_secs_f64() * 1000.0,
                    })
                })();
                let failed = res.is_err();
                if tx_out.send(res).is_err() || failed {
                    return;
                }
            }
            let fin_res = (|| -> Result<SliceWorkerOut> {
                let t_rgb = Instant::now();
                let finish = assembler.finish()?;
                Ok(SliceWorkerOut::Finished {
                    finish,
                    rgb8_ms: t_rgb.elapsed().as_secs_f64() * 1000.0,
                })
            })();
            let _ = tx_out.send(fin_res);
        });

        Self {
            tx_in: Some(tx_in),
            rx_out: Some(rx_out),
            worker: Some(worker),
            emitted_rgb8_frames: 0,
            head_f32: None,
            tail_f32: None,
            stitch_ms: 0.0,
            rgb8_ms: 0.0,
        }
    }

    fn apply_item(
        &mut self,
        item: Result<SliceWorkerOut>,
        on_frames: &mut impl FnMut(Rgb8FrameChunk) -> Result<()>,
    ) -> Result<()> {
        match item? {
            SliceWorkerOut::Window {
                chunks,
                stitch_ms,
                rgb8_ms,
            } => {
                self.stitch_ms += stitch_ms;
                self.rgb8_ms += rgb8_ms;
                for ch in chunks {
                    self.emitted_rgb8_frames += ch.num_frames;
                    on_frames(ch)?;
                }
            }
            SliceWorkerOut::Finished { finish, rgb8_ms } => {
                self.rgb8_ms += rgb8_ms;
                self.head_f32 = finish.head_f32;
                self.tail_f32 = finish.tail_f32;
                for ch in finish.tail_chunks {
                    self.emitted_rgb8_frames += ch.num_frames;
                    on_frames(ch)?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn drain_ready(
        &mut self,
        on_frames: &mut impl FnMut(Rgb8FrameChunk) -> Result<()>,
    ) -> Result<()> {
        loop {
            let next = self.rx_out.as_ref().and_then(|rx| rx.try_recv().ok());
            match next {
                Some(item) => self.apply_item(item, on_frames)?,
                None => return Ok(()),
            }
        }
    }

    pub(crate) fn submit(
        &mut self,
        out_h: HostTensor,
        on_frames: &mut impl FnMut(Rgb8FrameChunk) -> Result<()>,
    ) -> Result<()> {
        if let Some(ref tx) = self.tx_in
            && tx.send(out_h).is_ok()
        {
            return Ok(());
        }
        self.drain_ready(on_frames)?;
        Err(MinimaxH3Error::Runtime(
            "H3 background tile stitch worker exited unexpectedly".into(),
        ))
    }

    pub(crate) fn finish(
        mut self,
        on_frames: &mut impl FnMut(Rgb8FrameChunk) -> Result<()>,
    ) -> Result<H3SliceStitchOutput> {
        drop(self.tx_in.take());
        let mut first_err: Option<MinimaxH3Error> = None;
        if let Some(rx) = self.rx_out.take() {
            for item in rx {
                if first_err.is_some() {
                    continue;
                }
                if let Err(e) = self.apply_item(item, on_frames) {
                    first_err = Some(e);
                }
            }
        }
        let join_res = self.worker.take().map(JoinHandle::join);
        if let Some(err) = first_err {
            return Err(err);
        }
        if matches!(join_res, Some(Err(_))) {
            return Err(MinimaxH3Error::Runtime(
                "H3 background tile stitch worker panicked".into(),
            ));
        }
        Ok(H3SliceStitchOutput {
            emitted_rgb8_frames: self.emitted_rgb8_frames,
            head_f32: self.head_f32.take(),
            tail_f32: self.tail_f32.take(),
            stitch_ms: self.stitch_ms,
            rgb8_ms: self.rgb8_ms,
        })
    }
}

// ============================================================================
// Bounded `<= 64 MiB` Multi-GPU Follower Send & Rank-0 Gather
// ============================================================================

/// Decoded payload produced by one follower rank (`rank > 0`) for its contiguous temporal slice.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct H3FollowerSlicePayload {
    pub(crate) head_f32: Vec<f32>,
    pub(crate) rgb8: Vec<u8>,
    pub(crate) rgb8_frames: usize,
    pub(crate) tail_f32: Vec<f32>,
}

impl H3FollowerSlicePayload {
    fn validate_layout(&self, layout: &H3SliceFrameLayout, rank: usize) -> Result<()> {
        if self.head_f32.len().saturating_mul(4) != layout.head_f32_bytes
            || self.rgb8_frames != layout.rgb8_frames
            || self.rgb8.len() != layout.rgb8_bytes
            || self.tail_f32.len().saturating_mul(4) != layout.tail_f32_bytes
        {
            return Err(MinimaxH3Error::Geometry(format!(
                "H3 follower rank {rank} slice layout mismatch: got ({}B, {}f/{}B, {}B), expected ({}B, {}f/{}B, {}B)",
                self.head_f32.len() * 4,
                self.rgb8_frames,
                self.rgb8.len(),
                self.tail_f32.len() * 4,
                layout.head_f32_bytes,
                layout.rgb8_frames,
                layout.rgb8_bytes,
                layout.tail_f32_bytes,
            )));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_assembled(
        plan: &TemporalDecodePlan,
        slice: &H3TemporalWindowSlice,
        pix_h: usize,
        pix_w: usize,
        out_channels: usize,
        head_f32: Option<(Vec<f32>, Vec<usize>)>,
        tail_f32: Option<(Vec<f32>, Vec<usize>)>,
        rgb8: Vec<u8>,
        rgb8_frames: usize,
    ) -> Result<Self> {
        let layout = H3SliceFrameLayout::compute(plan, pix_h, pix_w, out_channels, slice)?;
        let out = Self {
            head_f32: head_f32.map_or_else(Vec::new, |(b, _)| b),
            rgb8,
            rgb8_frames,
            tail_f32: tail_f32.map_or_else(Vec::new, |(b, _)| b),
        };
        out.validate_layout(&layout, slice.rank)?;
        Ok(out)
    }
}

fn gather_chunk_from_peer(
    req: &mut Request<'_>,
    world_size: usize,
    peer: usize,
    local_bytes: &[u8],
    chunk_bytes: usize,
) -> AuthorResult<Option<Vec<u8>>> {
    req.check_cancelled()?;
    let mut counts = vec![0usize; world_size];
    counts[peer] = chunk_bytes;
    req.distributed().gather_bytes_ragged(local_bytes, &counts)
}

fn send_f32_chunks(
    req: &mut Request<'_>,
    world_size: usize,
    rank: usize,
    vals: &[f32],
    scratch: &mut Vec<u8>,
) -> AuthorResult<()> {
    let elems_per_chunk = (H3_VAE_GATHER_CHUNK_BYTES / 4).max(1);
    let mut sent = 0usize;
    while sent < vals.len() {
        let take = (vals.len() - sent).min(elems_per_chunk);
        scratch.clear();
        scratch.reserve(take * 4);
        for &v in &vals[sent..sent + take] {
            scratch.extend_from_slice(&v.to_le_bytes());
        }
        let _ = gather_chunk_from_peer(req, world_size, rank, scratch, scratch.len())?;
        sent += take;
    }
    Ok(())
}

fn recv_f32_chunks(
    req: &mut Request<'_>,
    world_size: usize,
    peer: usize,
    total_elems: usize,
    label: &str,
) -> AuthorResult<Vec<f32>> {
    let elems_per_chunk = (H3_VAE_GATHER_CHUNK_BYTES / 4).max(1);
    let mut out = Vec::with_capacity(total_elems);
    let mut recvd = 0usize;
    while recvd < total_elems {
        let take = (total_elems - recvd).min(elems_per_chunk);
        let chunk_bytes = take * 4;
        let raw = gather_chunk_from_peer(req, world_size, peer, &[], chunk_bytes)?.ok_or_else(
            || {
                h3_invalid_op(
                    "h3_vae_gather",
                    format!("rank 0 missing {label} gather payload from peer {peer}"),
                )
            },
        )?;
        if raw.len() != chunk_bytes {
            return Err(h3_invalid_op(
                "h3_vae_gather",
                format!(
                    "rank 0 received {} {label} bytes from peer {peer}, expected {chunk_bytes}",
                    raw.len()
                ),
            ));
        }
        for b in raw.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(*b));
        }
        recvd += take;
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn send_h3_video_follower_slice(
    req: &mut Request<'_>,
    plan: &TemporalDecodePlan,
    win_plan: &H3TemporalWindowPlan,
    pix_h: usize,
    pix_w: usize,
    out_channels: usize,
    payload: &H3FollowerSlicePayload,
) -> AuthorResult<()> {
    let rank_cfg = req.distributed().rank();
    if !rank_cfg.is_distributed() || rank_cfg.rank == 0 {
        return Ok(());
    }
    if win_plan.world_size != rank_cfg.world_size {
        return Err(h3_invalid_op(
            "send_h3_video_follower_slice",
            format!(
                "H3TemporalWindowPlan world_size {} != active Ulysses world_size {}",
                win_plan.world_size, rank_cfg.world_size
            ),
        ));
    }
    let slice = win_plan.slice_for_rank(rank_cfg.rank);
    if slice.is_empty() {
        return Ok(());
    }
    let layout = H3SliceFrameLayout::compute(plan, pix_h, pix_w, out_channels, &slice)
        .map_err(|e| e.into_author_error("send_h3_video_follower_slice"))?;
    payload
        .validate_layout(&layout, rank_cfg.rank)
        .map_err(|e| e.into_author_error("send_h3_video_follower_slice"))?;

    let mut scratch = Vec::new();
    send_f32_chunks(req, rank_cfg.world_size, rank_cfg.rank, &payload.head_f32, &mut scratch)?;
    let frame_bytes = pix_h.saturating_mul(pix_w).saturating_mul(3).max(1);
    let frames_per_chunk = (H3_VAE_GATHER_CHUNK_BYTES / frame_bytes).max(1);
    let mut sent_frames = 0usize;
    while sent_frames < layout.rgb8_frames {
        let take_frames = (layout.rgb8_frames - sent_frames).min(frames_per_chunk);
        let lo = sent_frames * frame_bytes;
        let hi = lo + take_frames * frame_bytes;
        let _ = gather_chunk_from_peer(
            req,
            rank_cfg.world_size,
            rank_cfg.rank,
            &payload.rgb8[lo..hi],
            hi - lo,
        )?;
        sent_frames += take_frames;
    }
    send_f32_chunks(req, rank_cfg.world_size, rank_cfg.rank, &payload.tail_f32, &mut scratch)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gather_and_emit_h3_video_follower_slices(
    req: &mut Request<'_>,
    plan: &TemporalDecodePlan,
    win_plan: &H3TemporalWindowPlan,
    pix_h: usize,
    pix_w: usize,
    out_channels: usize,
    emitted_so_far: usize,
    mut prev_overlap: Option<(Vec<f32>, Vec<usize>)>,
    mut on_frames: impl FnMut(Rgb8FrameChunk) -> Result<()>,
) -> AuthorResult<usize> {
    let rank_cfg = req.distributed().rank();
    if !rank_cfg.is_distributed() || rank_cfg.rank != 0 {
        return Err(h3_invalid_op(
            "gather_h3_video_slices",
            "must be called on distributed rank 0",
        ));
    }
    if win_plan.world_size != rank_cfg.world_size {
        return Err(h3_invalid_op(
            "gather_h3_video_slices",
            format!(
                "H3TemporalWindowPlan world_size {} != active Ulysses world_size {}",
                win_plan.world_size, rank_cfg.world_size
            ),
        ));
    }

    let mut emitted_frames = emitted_so_far;
    let (mut gather_ms, mut blend_ms) = (0.0_f64, 0.0_f64);
    let frame_bytes = pix_h.saturating_mul(pix_w).saturating_mul(3).max(1);
    let frames_per_chunk = (H3_VAE_GATHER_CHUNK_BYTES / frame_bytes).max(1);

    for peer in 1..win_plan.active_ranks() {
        let layout = H3SliceFrameLayout::compute(
            plan,
            pix_h,
            pix_w,
            out_channels,
            &win_plan.slice_for_rank(peer),
        )
        .map_err(|e| e.into_author_error("gather_h3_video_slices"))?;

        if layout.head_f32_frames > 0 {
            let t_g = Instant::now();
            let head_f32 = recv_f32_chunks(
                req,
                rank_cfg.world_size,
                peer,
                layout.head_f32_bytes / 4,
                "head_f32",
            )?;
            gather_ms += t_g.elapsed().as_secs_f64() * 1000.0;
            let t_b = Instant::now();
            let prev = prev_overlap.take().ok_or_else(|| {
                h3_invalid_op(
                    "gather_h3_video_slices",
                    format!("rank 0 missing preceding temporal overlap before peer {peer}"),
                )
            })?;
            let head_sh = [1, out_channels, layout.head_f32_frames, pix_h, pix_w];
            if let Some(ch) =
                blend_seam_head_to_rgb8(plan, prev, &head_f32, &head_sh, emitted_frames)
                    .map_err(|e| e.into_author_error("blend_h3_seam_head"))?
            {
                emitted_frames += ch.num_frames;
                on_frames(ch).map_err(|e| e.into_author_error("h3_vit_video_gather"))?;
            }
            blend_ms += t_b.elapsed().as_secs_f64() * 1000.0;
        }

        let mut recvd_frames = 0usize;
        while recvd_frames < layout.rgb8_frames {
            let take_frames = (layout.rgb8_frames - recvd_frames).min(frames_per_chunk);
            let chunk_bytes = take_frames * frame_bytes;
            let t_g = Instant::now();
            let raw = gather_chunk_from_peer(req, rank_cfg.world_size, peer, &[], chunk_bytes)?
                .ok_or_else(|| {
                    h3_invalid_op(
                        "gather_h3_video_slices",
                        format!("rank 0 missing RGB8 gather payload from peer {peer}"),
                    )
                })?;
            gather_ms += t_g.elapsed().as_secs_f64() * 1000.0;
            if raw.len() != chunk_bytes {
                return Err(h3_invalid_op(
                    "gather_h3_video_slices",
                    format!(
                        "rank 0 received {} RGB8 bytes from peer {peer}, expected {chunk_bytes}",
                        raw.len()
                    ),
                ));
            }
            emitted_frames += take_frames;
            on_frames(Rgb8FrameChunk {
                num_frames: take_frames,
                height: pix_h,
                width: pix_w,
                data: raw,
            })
            .map_err(|e| e.into_author_error("h3_vit_video_gather"))?;
            recvd_frames += take_frames;
        }

        if layout.tail_f32_frames > 0 {
            let t_g = Instant::now();
            let tail_f32 = recv_f32_chunks(
                req,
                rank_cfg.world_size,
                peer,
                layout.tail_f32_bytes / 4,
                "tail_f32",
            )?;
            gather_ms += t_g.elapsed().as_secs_f64() * 1000.0;
            prev_overlap = Some((
                tail_f32,
                vec![1, out_channels, layout.tail_f32_frames, pix_h, pix_w],
            ));
        }
    }

    if let Some(ov) = prev_overlap.take() {
        let rem = plan.output_frames.saturating_sub(emitted_frames);
        if let Some(ch) = emit_ncthw_f32_to_rgb8_chunk(ov, rem)
            .map_err(|e| e.into_author_error("emit_h3_temporal_tail"))?
        {
            emitted_frames += ch.num_frames;
            on_frames(ch).map_err(|e| e.into_author_error("h3_vit_video_gather"))?;
        }
    }

    tracing::info!(
        world_size = win_plan.world_size,
        active_ranks = win_plan.active_ranks(),
        total_frames = emitted_frames,
        gather_ms = format_args!("{gather_ms:.2}"),
        blend_ms = format_args!("{blend_ms:.2}"),
        "H3ViTDecoder multi-GPU temporal gather + cross-fade complete"
    );
    Ok(emitted_frames)
}

// ============================================================================
// Private Ulysses Broadcast Packets for H3 Distributed Video VAE Decode
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum H3VaeControl {
    Skip,
    Probe,
}

impl H3VaeControl {
    pub(crate) fn pack(self) -> ModelResult<Vec<u8>> {
        Ok(BinaryPacketWriter::new(&self)?.finish())
    }

    pub(crate) fn unpack(raw: &[u8]) -> ModelResult<Self> {
        let (ctrl, r) = BinaryPacketReader::open::<Self>(raw)?;
        r.finish()?;
        Ok(ctrl)
    }
}

#[derive(Serialize, Deserialize)]
struct H3VaeDecodeMeta {
    proceed: bool,
    shape: [usize; 5],
    act_dtype_tag: u8,
    spatial_plan: H3SpatialDecodePlan,
}

pub(crate) struct H3VaeDecodePacket {
    pub(crate) shape: [usize; 5],
    pub(crate) act_dtype: DType,
    pub(crate) spatial_plan: H3SpatialDecodePlan,
    pub(crate) z_denorm_bytes: Vec<u8>,
}

impl H3VaeDecodePacket {
    pub(crate) fn pack_skip() -> ModelResult<Vec<u8>> {
        Ok(BinaryPacketWriter::new(&H3VaeDecodeMeta {
            proceed: false,
            shape: [0; 5],
            act_dtype_tag: 0,
            spatial_plan: H3SpatialDecodePlan::Untiled,
        })?
        .finish())
    }

    pub(crate) fn pack(
        shape: [usize; 5],
        act_dtype: DType,
        spatial_plan: H3SpatialDecodePlan,
        z_denorm_bytes: &[u8],
    ) -> ModelResult<Vec<u8>> {
        let act_dtype_tag = match act_dtype {
            DType::F32 => 0,
            DType::Fp16 => 1,
            DType::Bf16 => 2,
            other => {
                return Err(ModelError::Execution(format!(
                    "unsupported H3 Video VAE broadcast dtype {other:?}"
                )));
            }
        };
        let mut w = BinaryPacketWriter::new(&H3VaeDecodeMeta {
            proceed: true,
            shape,
            act_dtype_tag,
            spatial_plan,
        })?;
        w.push_bytes(z_denorm_bytes);
        Ok(w.finish())
    }

    pub(crate) fn unpack(raw: &[u8]) -> ModelResult<Option<Self>> {
        let (meta, mut r) = BinaryPacketReader::open::<H3VaeDecodeMeta>(raw)?;
        if !meta.proceed {
            r.finish()?;
            return Ok(None);
        }
        let act_dtype = match meta.act_dtype_tag {
            0 => DType::F32,
            1 => DType::Fp16,
            2 => DType::Bf16,
            other => {
                return Err(ModelError::Execution(format!(
                    "invalid H3 Video VAE broadcast dtype tag {other}"
                )));
            }
        };
        let z_denorm_bytes = r.next_bytes()?.to_vec();
        r.finish()?;
        Ok(Some(Self {
            shape: meta.shape,
            act_dtype,
            spatial_plan: meta.spatial_plan,
            z_denorm_bytes,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temporal_window_plan_covers_all_degrees_and_ragged_tails() {
        for &num_windows in &[1usize, 2, 7, 14, 21] {
            for &w in &[1usize, 2, 4, 7, 8] {
                let part = H3TemporalWindowPlan::build(num_windows, w);
                assert_eq!((part.num_windows, part.world_size, part.slices.len()), (num_windows, w, w));
                let active = part.active_ranks();
                assert_eq!(active, num_windows.min(w));

                let mut seen = Vec::with_capacity(num_windows);
                let mut active_lens = Vec::new();
                for (r, sl) in part.slices.iter().enumerate() {
                    assert_eq!(sl.rank, r);
                    assert!(sl.window_start <= sl.window_end);
                    if r < active {
                        assert!(!sl.is_empty(), "active rank {r} empty for N={num_windows}, W={w}");
                        active_lens.push(sl.len());
                    } else {
                        assert!(sl.is_empty(), "idle rank {r} non-empty for N={num_windows}, W={w}");
                    }
                    seen.extend(sl.window_start..sl.window_end);
                }
                assert_eq!(seen, (0..num_windows).collect::<Vec<_>>());
                let max_len = active_lens.iter().copied().max().unwrap_or(0);
                let min_len = active_lens.iter().copied().min().unwrap_or(0);
                assert_eq!(max_len, num_windows.div_ceil(w));
                assert!(max_len - min_len <= 1);
                if num_windows > w && !num_windows.is_multiple_of(w) {
                    assert_eq!(part.slices[0].len(), num_windows / w);
                }
            }
        }
        let lens = |n, w| {
            H3TemporalWindowPlan::build(n, w)
                .slices
                .into_iter()
                .map(|s| s.len())
                .collect::<Vec<_>>()
        };
        assert_eq!(lens(7, 4), vec![1, 2, 2, 2]);
        assert_eq!(lens(7, 8), vec![1, 1, 1, 1, 1, 1, 1, 0]);
        assert_eq!(lens(14, 4), vec![3, 4, 4, 3]);
        assert_eq!(lens(21, 8), vec![2, 3, 3, 3, 3, 3, 2, 2]);
    }

    #[test]
    fn window_slice_assembler_is_bit_exact_vs_single_gpu() {
        let (pix_h, pix_w) = (4usize, 6usize);
        let mut plans: Vec<TemporalDecodePlan> = [2usize, 7, 8, 33, 37, 72, 107]
            .into_iter()
            .map(|n| TemporalDecodePlan::canonical(n).unwrap())
            .collect();
        plans.push(TemporalDecodePlan::with_params(35, 17, 4, 0).unwrap());
        let mut tight = TemporalDecodePlan::canonical(7).unwrap();
        tight.0.output_frames = 20;
        plans.push(tight);

        for plan in &plans {
            let clips: Vec<(Vec<f32>, Vec<usize>)> = plan
                .windows
                .iter()
                .enumerate()
                .map(|(w_idx, win)| {
                    let clip_t = win.latent_len() * plan.temporal_ratio;
                    let mut data = Vec::with_capacity(3 * clip_t * pix_h * pix_w);
                    for c in 0..3 {
                        for t in 0..clip_t {
                            for y in 0..pix_h {
                                for x in 0..pix_w {
                                    let phase =
                                        (w_idx * 97 + c * 31 + t * 17 + y * 7 + x * 3) as f32;
                                    data.push((phase * 0.137).sin() * 2.2);
                                }
                            }
                        }
                    }
                    (data, vec![1, 3, clip_t, pix_h, pix_w])
                })
                .collect();

            let mut ref_asm =
                H3WindowSliceAssembler::new(plan.clone(), H3TemporalWindowSlice::all(plan.windows.len()));
            let (mut ref_frames, mut ref_rgb8) = (0usize, Vec::new());
            for (clip, sh) in &clips {
                for ch in ref_asm.push_clip(clip.clone(), sh.clone()).unwrap() {
                    ref_frames += ch.num_frames;
                    ref_rgb8.extend_from_slice(&ch.data);
                }
            }
            let ref_fin = ref_asm.finish().unwrap();
            assert!(ref_fin.head_f32.is_none() && ref_fin.tail_f32.is_none());
            for ch in ref_fin.tail_chunks {
                ref_frames += ch.num_frames;
                ref_rgb8.extend_from_slice(&ch.data);
            }
            assert_eq!(
                (ref_frames, ref_rgb8.len()),
                (plan.output_frames, plan.output_frames * pix_h * pix_w * 3)
            );

            for &w in &[1usize, 2, 4, 7, 8] {
                let part = H3TemporalWindowPlan::build(plan.windows.len(), w);
                let (mut out_rgb8, mut emitted) = (Vec::new(), 0usize);
                let r0 = part.slice_for_rank(0);
                let mut r0_asm = H3WindowSliceAssembler::new(plan.clone(), r0);
                for (clip, sh) in &clips[r0.window_start..r0.window_end] {
                    for ch in r0_asm.push_clip(clip.clone(), sh.clone()).unwrap() {
                        emitted += ch.num_frames;
                        out_rgb8.extend_from_slice(&ch.data);
                    }
                }
                let r0_fin = r0_asm.finish().unwrap();
                assert!(r0_fin.head_f32.is_none());
                for ch in r0_fin.tail_chunks {
                    emitted += ch.num_frames;
                    out_rgb8.extend_from_slice(&ch.data);
                }
                let mut prev_overlap = r0_fin.tail_f32;

                for peer in 1..w {
                    let sl = part.slice_for_rank(peer);
                    let layout = H3SliceFrameLayout::compute(plan, pix_h, pix_w, 3, &sl).unwrap();
                    if sl.is_empty() {
                        assert_eq!(
                            (layout.head_f32_bytes, layout.rgb8_bytes, layout.tail_f32_bytes),
                            (0, 0, 0)
                        );
                        continue;
                    }
                    let mut asm = H3WindowSliceAssembler::new(plan.clone(), sl);
                    let (mut peer_rgb8, mut peer_rgb8_frames) =
                        (Vec::with_capacity(layout.rgb8_bytes), 0usize);
                    for (clip, sh) in &clips[sl.window_start..sl.window_end] {
                        for ch in asm.push_clip(clip.clone(), sh.clone()).unwrap() {
                            peer_rgb8_frames += ch.num_frames;
                            peer_rgb8.extend_from_slice(&ch.data);
                        }
                    }
                    let fin = asm.finish().unwrap();
                    for ch in fin.tail_chunks {
                        peer_rgb8_frames += ch.num_frames;
                        peer_rgb8.extend_from_slice(&ch.data);
                    }
                    let payload = H3FollowerSlicePayload::from_assembled(
                        plan,
                        &sl,
                        pix_h,
                        pix_w,
                        3,
                        fin.head_f32,
                        fin.tail_f32,
                        peer_rgb8,
                        peer_rgb8_frames,
                    )
                    .unwrap();
                    if layout.head_f32_frames > 0 {
                        let head_sh = [1, 3, layout.head_f32_frames, pix_h, pix_w];
                        let prev = prev_overlap.take().expect("preceding overlap present");
                        if let Some(ch) =
                            blend_seam_head_to_rgb8(plan, prev, &payload.head_f32, &head_sh, emitted)
                                .unwrap()
                        {
                            emitted += ch.num_frames;
                            out_rgb8.extend_from_slice(&ch.data);
                        }
                    }
                    emitted += layout.rgb8_frames;
                    out_rgb8.extend_from_slice(&payload.rgb8);
                    if layout.tail_f32_frames > 0 {
                        prev_overlap = Some((
                            payload.tail_f32,
                            vec![1, 3, layout.tail_f32_frames, pix_h, pix_w],
                        ));
                    }
                }
                assert!(prev_overlap.is_none());
                assert_eq!(emitted, ref_frames);
                assert_eq!(out_rgb8, ref_rgb8);
            }
        }
    }
}
