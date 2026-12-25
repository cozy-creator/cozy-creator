//! Compile the two editable rows into a single ordered delivery. Child requests and
//! editable spans have different boundaries. A source hole is never a request to generate.
use super::{Rate, Source, Timeline};
use crate::{FrameGrid, MediaError, Result};
use serde::Serialize;

// Contract of H3's public generate/pickup and edit entrypoints. The shared
// frame grid accounts for the extra five VAE frames in every valid length.
const GRID: FrameGrid = FrameGrid::new(17, 5, 124, 362);
const FPS: u32 = 24;
const CARRY: u32 = 22;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Keep,
    Edit,
    Generate,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Window {
    pub kind: Kind,
    pub start: u32,
    pub end: u32,
    pub source_start: Option<u32>,
    pub source_end: Option<u32>,
    /// Index of the original Generate span. Keep has no paid work.
    pub span: Option<usize>,
    /// Index of an earlier generated window to use as the pickup take, if any.
    pub predecessor: Option<usize>,
    /// Half-open interval to deliver from this window's result (source for Keep).
    /// H3 returns a joined pickup, so result_start is also its pickup.out_frame.
    pub result_start: u32,
    pub result_end: u32,
    /// Only set on Generate. Edit infers its exact length from the selected plate.
    pub duration_s: Option<u32>,
    pub carried_frames: u32,
    pub padded_frames: u32,
    pub model_frames: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Plan {
    pub fps: Rate,
    pub frames: u32,
    pub source: Option<Source>,
    pub windows: Vec<Window>,
}

impl Source {
    fn interval(&self, start: u32, end: u32) -> Result<Option<(u32, u32)>> {
        let stop = self.at + (self.end - self.start);
        if end <= self.at || start >= stop {
            Ok(None)
        } else if start < self.at || end > stop {
            Err(MediaError::Config("Split the Generate span at the source boundary.".into()))
        } else {
            Ok(Some((self.start + (start - self.at), self.start + (end - self.at))))
        }
    }
}

impl Timeline {
    /// Validate the whole delivery, including unsupported handoffs, before the first job.
    pub fn plan(&self) -> Result<Plan> {
        let spans = self.ordered()?;
        if !self.generate.is_empty()
            && u64::from(self.fps.num) != u64::from(self.fps.den) * u64::from(FPS)
        {
            return Err(MediaError::Config("H3 generation requires a 24 fps timeline.".into()));
        }
        let mut plan = Plan {
            fps: self.fps,
            frames: self.frames,
            source: self.source.clone(),
            windows: Vec::new(),
        };
        let interval =
            |start, end| self.source.as_ref().map(|s| s.interval(start, end)).unwrap_or(Ok(None));
        let mut cursor = 0;
        for (i, span) in spans {
            if span.prompt.trim().is_empty() {
                return Err(MediaError::Config(format!(
                    "Generate span {} needs a prompt.",
                    span.id
                )));
            }
            plan.keep(cursor, span.start)?;
            let continues = span.start > 0 && !span.cut;
            if let Some((a, b)) = interval(span.start, span.end)? {
                if continues || span.end - span.start > GRID.max_frames {
                    return Err(MediaError::Config(format!(
                        "Edit {} needs a hard cut and at most {} source frames. H3 edit has no pickup input.",
                        span.id, GRID.max_frames
                    )));
                }
                let count = b - a;
                let model_frames = GRID.align_clamped(count);
                plan.push(Window {
                    kind: Kind::Edit,
                    start: span.start,
                    end: span.end,
                    source_start: Some(a),
                    source_end: Some(b),
                    span: Some(i),
                    predecessor: None,
                    result_start: 0,
                    result_end: count,
                    duration_s: None,
                    carried_frames: 0,
                    padded_frames: model_frames - count,
                    model_frames,
                })?;
            } else {
                plan.generate(i, span.start, span.end, continues)?;
            }
            cursor = span.end;
        }
        plan.keep(cursor, self.frames)?;
        Ok(plan)
    }
}

impl Plan {
    fn push(&mut self, window: Window) -> Result<()> {
        // Assembly uses one decoder per window. Bound both descriptor pressure
        // and the work implied by an untrusted multi-billion-frame span.
        if self.windows.len() >= 64 {
            return Err(MediaError::Config("Render at most 64 windows at a time.".into()));
        }
        self.windows.push(window);
        Ok(())
    }

    fn keep(&mut self, start: u32, end: u32) -> Result<()> {
        if start == end {
            return Ok(());
        }
        let Some((a, b)) =
            self.source.as_ref().map(|s| s.interval(start, end)).transpose()?.flatten()
        else {
            return Err(MediaError::Config(format!(
                "Frames [{start}, {end}) have no source or generation."
            )));
        };
        self.push(Window {
            kind: Kind::Keep,
            start,
            end,
            source_start: Some(a),
            source_end: Some(b),
            span: None,
            predecessor: None,
            result_start: a,
            result_end: b,
            duration_s: None,
            carried_frames: 0,
            padded_frames: 0,
            model_frames: 0,
        })
    }

    fn generate(&mut self, span: usize, mut start: u32, end: u32, mut pickup: bool) -> Result<()> {
        while start < end {
            let (predecessor, carried_frames, result_start) = if pickup {
                let prev = self.windows.last()
                    .filter(|w| w.kind == Kind::Generate && w.result_end >= CARRY)
                    .ok_or_else(|| MediaError::Config(format!(
                        "Continuation at frame {start} needs {CARRY} generated frames in this shot. Add a hard cut."
                    )))?;
                (Some(self.windows.len() - 1), CARRY, prev.result_end)
            } else {
                (None, 0, 0)
            };
            let max = GRID.max_frames - carried_frames;
            let remaining = end - start;
            // Leave enough for a useful final pickup instead of a one-frame last call.
            let count = if remaining > max {
                max.min(remaining - (sample_frames(5, CARRY) - CARRY))
            } else {
                remaining
            };
            let (duration_s, model_frames) = (5..=15)
                .map(|seconds| (seconds, sample_frames(seconds, carried_frames)))
                .find(|&(_, frames)| frames >= count + carried_frames)
                .ok_or_else(|| MediaError::Geometry("No H3 duration fits the window.".into()))?;
            self.push(Window {
                kind: Kind::Generate,
                start,
                end: start + count,
                source_start: None,
                source_end: None,
                span: Some(span),
                predecessor,
                result_start,
                result_end: result_start + count,
                duration_s: Some(duration_s),
                carried_frames,
                padded_frames: model_frames - count - carried_frames,
                model_frames,
            })?;
            start += count;
            pickup = true;
        }
        Ok(())
    }
}

fn sample_frames(seconds: u32, carry: u32) -> u32 {
    if carry == 0 {
        GRID.align_clamped(seconds * FPS)
    } else {
        // The public pickup route rounds the new frames to the nearest whole
        // chunk, capped by the available frame budget after the carried head.
        let chunks = (seconds * FPS + GRID.stride / 2) / GRID.stride;
        (carry + chunks * GRID.stride).min(GRID.max_frames)
    }
}
