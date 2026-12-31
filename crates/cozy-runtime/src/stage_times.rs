//! How long a run was in each stage it showed and how long each step of a loop took, by this machine's clock: a run's
//! `attribution`, from which Calcifer says what the next run like it takes. A runtime only says that a stage begins and a step is done.
use executor_api::Frame;
use serde::Serialize;
use std::collections::BTreeMap;

/// How many steps of a stage keep their own time. Those after them are only in its count and its whole.
const KEPT: usize = 256;

#[derive(Debug, Default, Serialize)]
pub(crate) struct StageTimes {
    stages: BTreeMap<String, Track>,
    steps: BTreeMap<String, Track>,
    #[serde(skip)]
    now: Option<Now>,
}

/// The stage it's in, and the last step it did there.
#[derive(Debug)]
struct Now {
    stage: String,
    since: u64,
    step: u64,
    stepped: u64,
}

/// Every time in one stage, or each of its steps.
#[derive(Debug, Default, Serialize)]
struct Track {
    count: u64,
    total_ms: f64,
    started_unix_ms: u64,
    ended_unix_ms: u64,
    first_ms: f64,
    last_ms: f64,
    /// Each step's end and time.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    series: Vec<(u64, f64)>,
}

impl Track {
    fn add(&mut self, ended: u64, ms: f64) {
        if self.count == 0 {
            (self.started_unix_ms, self.first_ms) = (ended.saturating_sub(ms as u64), ms);
        }
        self.count += 1;
        self.total_ms += ms;
        (self.ended_unix_ms, self.last_ms) = (ended, ms);
    }
}

impl StageTimes {
    /// A progress frame of `stage`, come at `at` (Unix ms).
    pub(crate) fn saw(&mut self, stage: &str, frame: &Frame, at: u64) {
        if self.now.as_ref().is_none_or(|now| now.stage != stage) {
            self.leave(at);
            self.now = Some(Now { stage: stage.to_owned(), since: at, step: 0, stepped: at });
        }
        let Some(now) = &mut self.now else { return };
        // Bytes, tokens and slices are no steps, nor is a stage that only says it's done (1 of 1).
        let Some(position) = frame.position.filter(|_| frame.unit.is_empty() && frame.total.is_some_and(|total| total > 1)) else { return };
        if position == 0 || position == now.step {
            return;
        }
        let ms = frame.step_ms.filter(|ms| ms.is_finite() && *ms > 0.0).unwrap_or(at.saturating_sub(now.stepped) as f64);
        (now.step, now.stepped) = (position, at);
        let track = self.steps.entry(stage.to_owned()).or_default();
        track.add(at, ms);
        if track.series.len() < KEPT {
            track.series.push((at, ms));
        }
    }

    /// It stops at `at` until it goes on, in the stage it's in or another. The time between is in none.
    pub(crate) fn pause(&mut self, at: u64) {
        self.leave(at);
    }

    fn leave(&mut self, at: u64) {
        if let Some(now) = self.now.take() {
            self.stages.entry(now.stage).or_default().add(at, at.saturating_sub(now.since) as f64);
        }
    }

    /// The run ended at `at`, and its last stage with it. None: it showed no stage.
    pub(crate) fn ended(&mut self, at: u64) -> Option<serde_json::Value> {
        self.leave(at);
        (!self.stages.is_empty()).then(|| serde_json::json!(self))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stages_and_the_steps_of_a_loop_are_timed_and_other_counts_are_none() {
        let mut times = StageTimes::default();
        let frame = |position: u64, total: u64, unit: &str, ms: f64| Frame { position: Some(position), total: Some(total), unit: unit.into(), step_ms: Some(ms), ..Frame::default() };
        times.saw("encoding", &Frame::default(), 1_000);
        times.saw("denoising", &Frame::default(), 3_000);
        for (step, at, ms) in [(1, 5_000, 2_000.0), (2, 6_000, 1_000.0), (2, 6_100, 1_000.0), (3, 7_000, 0.0)] {
            times.saw("denoising", &frame(step, 3, "", ms), at);
        }
        times.saw("decoding", &frame(5, 90, "slices", 10.0), 7_200);
        times.saw("decoding", &frame(1, 1, "", 700.0), 7_900);
        times.saw("encoding", &Frame::default(), 8_000);
        let out = times.ended(8_500).unwrap();
        assert_eq!(out["stages"]["encoding"], serde_json::json!({"count": 2, "total_ms": 2_500.0, "started_unix_ms": 1_000, "ended_unix_ms": 8_500, "first_ms": 2_000.0, "last_ms": 500.0}));
        assert_eq!((out["stages"]["denoising"]["total_ms"].as_f64(), out["stages"]["decoding"]["total_ms"].as_f64()), (Some(4_200.0), Some(800.0)));
        assert_eq!(out["steps"]["denoising"]["series"], serde_json::json!([[5_000, 2_000.0], [6_000, 1_000.0], [7_000, 1_000.0]]));
        assert_eq!((out["steps"].as_object().unwrap().len(), out["steps"]["denoising"]["count"].as_u64()), (1, Some(3)));
        assert_eq!(StageTimes::default().ended(1), None);
    }

    /// A render that others' runs paused for a minute: the next one like it isn't said to take that minute too.
    #[test]
    fn a_pause_is_in_no_stage_and_in_no_step() {
        let mut times = StageTimes::default();
        let step = |step: u64, ms: f64| Frame { position: Some(step), total: Some(4), step_ms: Some(ms), ..Frame::default() };
        times.saw("denoising", &Frame::default(), 1_000);
        times.saw("denoising", &step(1, 0.0), 2_000);
        times.saw("denoising", &step(2, 0.0), 3_000);
        times.pause(3_100);
        times.saw("loading", &Frame::default(), 63_100);
        times.saw("denoising", &Frame::default(), 63_600);
        times.saw("denoising", &step(3, 0.0), 64_600);
        times.saw("denoising", &step(4, 0.0), 65_600);
        let out = times.ended(65_700).unwrap();
        assert_eq!((out["stages"]["denoising"]["total_ms"].as_f64(), out["stages"]["loading"]["total_ms"].as_f64()), (Some(4_200.0), Some(500.0)));
        assert_eq!(out["steps"]["denoising"]["series"], serde_json::json!([[2_000, 1_000.0], [3_000, 1_000.0], [64_600, 1_000.0], [65_600, 1_000.0]]));
    }
}
