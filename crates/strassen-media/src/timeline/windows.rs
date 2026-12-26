//! Compile the two editable rows into a single ordered delivery. Child requests and
//! editable spans have different boundaries. A source hole is never a request to generate.
use super::{Rate, Source, Timeline};
use crate::{FrameGrid, MediaError, Result};
use serde::Serialize;

/// What a model makes in one go, and how the next go goes on from it. A model's package says it (`cl-1580`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Goes {
    pub fps: u32,
    /// The frames of one go, those carried into it included.
    pub grid: FrameGrid,
    /// How many frames of the go before are carried into the next.
    pub carries: u32,
}

impl Goes {
    /// None: with these numbers some shot would have a go its model can't make.
    pub fn new(fps: u32, grid: FrameGrid, carries: u32) -> Option<Self> {
        let goes = Self { fps, grid, carries };
        // More than any model makes, and a bound for what's tried below.
        const MOST: u32 = 1 << 14;
        let adds = grid.max_frames.checked_sub(carries).is_some_and(|adds| adds >= grid.stride);
        if fps == 0 || grid.stride == 0 || grid.offset > grid.max_frames || grid.max_frames > MOST || !adds {
            return None;
        }
        // Longer shots repeat what shots of up to three goes have.
        let made = |frames: u32| {
            let ends = goes.ends(frames, false);
            let starts = std::iter::once(0).chain(ends.iter().copied());
            starts.zip(&ends).enumerate().all(|(n, (start, &end))| {
                let made = (if n > 0 { carries } else { 0 }) + (end - start).next_multiple_of(if n > 0 { grid.stride } else { 1 });
                (grid.min_frames..=grid.max_frames).contains(&made) && made % grid.stride == grid.offset % grid.stride
            })
        };
        (grid.max_frames + 1..=3 * grid.max_frames).all(made).then_some(goes)
    }

    /// The frames one go adds to what it goes on from: whole steps of the grid.
    const fn most_added(&self) -> u32 {
        (self.grid.max_frames - self.carries) / self.grid.stride * self.grid.stride
    }

    /// Where each go of a shot of `frames` ends: as few as fit, about as long as each other, and all but the last where the
    /// model can end one, so that the next takes over exactly what it left. `continues`: the first goes on from something too.
    /// It's the same on every card.
    pub fn ends(&self, frames: u32, continues: bool) -> Vec<u32> {
        let (step, added) = (self.grid.stride, self.most_added());
        let (offset, most) = if continues { (0, added) } else { (self.grid.offset, self.grid.max_frames) };
        let count = 1 + frames.saturating_sub(most).div_ceil(added);
        let mut ends = Vec::with_capacity(count as usize);
        let mut end = 0;
        for left in (2..=count).rev() {
            let (offset, most) = if end == 0 { (offset, most) } else { (0, added) };
            let rest = frames - end;
            let least = rest.saturating_sub((left - 1) * added).saturating_sub(offset).div_ceil(step);
            let even = (rest / left).saturating_sub(offset).saturating_add(step / 2) / step;
            end += even.max(least).min((most - offset) / step) * step + offset;
            ends.push(end);
        }
        ends.push(frames);
        ends
    }
}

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
    pub fn plan(&self, goes: &Goes) -> Result<Plan> {
        let spans = self.ordered()?;
        if !self.generate.is_empty()
            && u64::from(self.fps.num) != u64::from(self.fps.den) * u64::from(goes.fps)
        {
            return Err(MediaError::Config(format!("This model needs a timeline of {} fps.", goes.fps)));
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
                if continues || span.end - span.start > goes.grid.max_frames {
                    return Err(MediaError::Config(format!(
                        "Edit {} needs a hard cut and at most {} source frames. An edit can't go on from another one.",
                        span.id, goes.grid.max_frames
                    )));
                }
                let count = b - a;
                let model_frames = goes.grid.align_clamped(count);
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
                    carried_frames: 0,
                    padded_frames: model_frames - count,
                    model_frames,
                })?;
            } else {
                plan.generate(goes, i, span.start, span.end, continues)?;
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
            carried_frames: 0,
            padded_frames: 0,
            model_frames: 0,
        })
    }

    fn generate(&mut self, goes: &Goes, span: usize, start: u32, end: u32, continues: bool) -> Result<()> {
        let mut from = 0;
        for to in goes.ends(end - start, continues) {
            let (predecessor, carried_frames, result_start) = if continues || from > 0 {
                let prev = self.windows.last()
                    .filter(|w| w.kind == Kind::Generate && w.result_end >= goes.carries)
                    .ok_or_else(|| MediaError::Config(format!(
                        "Continuation at frame {} needs {} generated frames in this shot. Add a hard cut.",
                        start + from, goes.carries
                    )))?;
                (Some(self.windows.len() - 1), goes.carries, prev.result_end)
            } else {
                (None, 0, 0)
            };
            let count = to - from;
            let model_frames = goes.grid.align_clamped(carried_frames + count);
            self.push(Window {
                kind: Kind::Generate,
                start: start + from,
                end: start + to,
                source_start: None,
                source_end: None,
                span: Some(span),
                predecessor,
                result_start,
                result_end: result_start + count,
                carried_frames,
                padded_frames: model_frames - count - carried_frames,
                model_frames,
            })?;
            from = to;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const H3: Goes = Goes { fps: 24, grid: FrameGrid::new(17, 5, 124, 362), carries: 22 };

    #[test]
    fn numbers_a_model_cant_work_with_make_no_goes() {
        let goes = |least: u32, most: u32, carries: u32| Goes::new(24, FrameGrid::new(17, 5, least, most), carries);
        assert_eq!(goes(124, 362, 22), Some(H3));
        // Not where the model can end a go; a go shorter than it makes; nothing left to add.
        assert_eq!((goes(124, 362, 24), goes(209, 362, 22), goes(5, 22, 22), goes(5, 22, 5)), (None, None, None, Some(Goes { fps: 24, grid: FrameGrid::new(17, 5, 5, 22), carries: 5 })));
        assert_eq!((Goes::new(0, H3.grid, 22), Goes::new(24, FrameGrid::new(0, 5, 124, 362), 22)), (None, None));
        assert_eq!((goes(124, u32::MAX, 22), goes(124, 362, u32::MAX)), (None, None));
    }

    #[test]
    fn a_shot_is_cut_into_as_few_goes_as_fit_each_ending_where_the_model_can() {
        assert_eq!(H3.ends(360, false), [360]);
        assert_eq!(H3.ends(1440, false), [294, 583, 872, 1161, 1440]);
        for grid in [H3, Goes { fps: 25, grid: FrameGrid::new(8, 1, 97, 257), carries: 25 }] {
            for (frames, continues) in (1..4000).flat_map(|frames| [(frames, false), (frames, true)]) {
                let ends = grid.ends(frames, continues);
                assert_eq!(ends.last(), Some(&frames));
                let first = if continues { grid.most_added() } else { grid.grid.max_frames };
                assert_eq!(ends.len() as u32, 1 + frames.saturating_sub(first).div_ceil(grid.most_added()));
                let mut from = 0;
                for (n, &to) in ends.iter().enumerate() {
                    let carried = if continues || n > 0 { grid.carries } else { 0 };
                    let made = carried + to - from;
                    assert!(to > from && made <= grid.grid.max_frames, "{frames} {continues}: {ends:?}");
                    assert!(n + 1 == ends.len() || made == grid.grid.align_clamped(made), "{frames} {continues}: {ends:?}");
                    from = to;
                }
            }
        }
    }
}
