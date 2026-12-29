//! A run's time left (CALCIFER-API.md "Time left"), the whole job's: until its results are here. Before it runs, a prior: what the
//! runs like it took, phase by phase, on this machine, else on others of its GPU (cl-921, as cl-913's bar), else its machine's quote.
//! As it runs, that prior blended with its own steps: a stage's first step carries its warm-up and
//! is never its pace once a later one is in; the median of its latest steps is, weighed more with each one. Phases it hasn't reached
//! come from the prior; what Engine says before the prior's first stage (its executor starting, its models loading) is that prior's
//! lead. Its results' bytes, as its runs' were, come here at its machine's measured rate. What's shown eases to a new estimate over a
//! second or two: it never jumps. With no prior and no step of its own, it says so.
//! Times are milliseconds on its machine's clock, which this computer's `now` is read on by the least lag seen of its reports. A run
//! sent on its machine's quote (cl-816) waits at least until that quote's finish, and with no runs like it here, the quote is its prior.

use std::collections::BTreeMap;

use api::{
    calcifer::{EtaBasis, Progress},
    machine::{Basis, InputFile, JobSize, Outcome, RunSpec, TimedRun},
};
use serde::Deserialize;
use serde_json::{Map, Value};

/// The size variable a function's step takes in proportion to, where it declares one (`EstimateSpec::size`): attention over a picture's
/// tokens takes the square of them, so three times the pixels can take seven times as long.
const WORK: &str = "work";
/// How many of the newest runs like it a prior stands on.
const RECENT: usize = 5;
/// A run within this share of another's megapixels is its size.
const SAME_SIZE: f64 = 0.15;
/// What a prior weighs against a run's own steps, in steps: from this machine, from another of its GPU.
const MACHINE_WEIGHT: f64 = 3.0;
const GPU_WEIGHT: f64 = 2.0;
/// How long a shown time takes to ease most of the way to a new estimate, in ms.
const EASE_MS: f64 = 1000.0;

/// What one finished run took, phase by phase.
#[derive(Clone, Debug, Default)]
pub(crate) struct Took {
    pub machine: String,
    pub gpu: String,
    pub megapixels: Option<f64>,
    /// The GPUs it ran on, as its executor said: 1 when it didn't.
    pub width: u32,
    /// From its start to its first stage: its executor's start and its models' load.
    pub lead_ms: f64,
    /// Its stages in the order they began, none of them a `host ·` span inside another.
    pub stages: Vec<StageTook>,
    /// From its last stage's end to its own: its outputs encoded and sent.
    pub tail_ms: f64,
    /// Its size as its machine kept it (its function's own variables, cl-1286), else as `JobSize::of` reads its input: what a quote
    /// scales it from (`like`).
    pub size: JobSize,
    pub asked: Asked,
    /// Effective per-GPU VRAM cap in bytes under which this run executed (`0`: uncapped, `cl-1452`).
    pub memory_limit_bytes: u64,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct StageTook {
    pub name: String,
    pub ms: f64,
    pub steps: Option<Steps>,
}

/// A stage that steps: how many, its first's time and its steady pace.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Steps {
    pub count: u64,
    pub first_ms: f64,
    pub steady_ms: f64,
}

impl Steps {
    fn ms(self, count: u64) -> f64 {
        self.first_ms + count.saturating_sub(1) as f64 * self.steady_ms
    }
}

/// The part of a run's measurements this reads (`attribution`), each span by its wall bounds.
#[derive(Deserialize, Default)]
struct Measured {
    #[serde(default)]
    attribution: Attribution,
    #[serde(default)]
    size: JobSize,
    #[serde(default)]
    memory_limit_bytes: u64,
}

#[derive(Deserialize, Default)]
struct Attribution {
    #[serde(default)]
    stages: BTreeMap<String, Span>,
    #[serde(default)]
    steps: BTreeMap<String, Track>,
}

#[derive(Deserialize)]
struct Span {
    started_unix_ms: f64,
    ended_unix_ms: f64,
    total_ms: f64,
}

#[derive(Deserialize)]
struct Track {
    #[serde(default)]
    series: Vec<(f64, f64)>,
    #[serde(default)]
    count: u64,
    #[serde(default)]
    first_ms: f64,
    #[serde(default)]
    total_ms: f64,
}

impl Took {
    /// A completed run's phases, by its machine's start (ms) and how it ended there. One that waited for its calls has none, as they
    /// hold the waits: it's timed as a whole, without them (cl-1822). So is a `.wasm` package's, which has no `measurements`.
    pub(crate) fn of(machine: &str, started_at_ms: i64, outcome: &Outcome, megapixels: Option<f64>) -> Option<Self> {
        let own_ms = outcome.execution_ms.saturating_sub(outcome.waited_ms);
        if started_at_ms <= 0 || own_ms == 0 {
            return None;
        }
        let measured: Measured = outcome.measurements.as_ref().map_or(Ok(Measured::default()), |own| serde_json::from_str(own.get())).ok()?;
        let (started, end) = (started_at_ms as f64, started_at_ms as f64 + own_ms as f64);
        let attribution = if outcome.waited_ms == 0 { measured.attribution } else { Attribution::default() };
        let mut spans: Vec<(&String, &Span)> = attribution.stages.iter().filter(|(name, _)| !name.starts_with("host · ")).collect();
        spans.sort_by(|a, b| a.1.started_unix_ms.total_cmp(&b.1.started_unix_ms));
        let stages: Vec<StageTook> = spans
            .iter()
            .map(|(name, span)| StageTook { name: (*name).clone(), ms: span.total_ms.max(0.0), steps: attribution.steps.get(*name).and_then(steps_of) })
            .collect();
        let (lead_ms, tail_ms) = match (spans.first(), spans.iter().map(|(_, span)| span.ended_unix_ms).reduce(f64::max)) {
            (Some((_, first)), Some(last)) => ((first.started_unix_ms - started).clamp(0.0, end - started), (end - last).max(0.0)),
            _ => (end - started, 0.0),
        };
        Some(Took {
            machine: machine.into(),
            gpu: outcome.gpu.clone(),
            megapixels,
            width: crate::store::outcome_gpu_width(outcome).unwrap_or(1),
            lead_ms,
            stages,
            tail_ms,
            size: measured.size,
            asked: Asked::default(),
            memory_limit_bytes: measured.memory_limit_bytes,
        })
    }

    pub(crate) fn total_ms(&self) -> f64 {
        self.lead_ms + self.stages.iter().map(|stage| stage.ms).sum::<f64>() + self.tail_ms
    }

    /// Its `work` in place of its megapixels, for a run whose own is known; none where its function declared none, or where it's timed as
    /// a whole, of which nothing scales.
    pub(crate) fn by_work(self) -> Option<Self> {
        let work = work(&self.size).filter(|_| !self.stages.is_empty())?;
        Some(Took { megapixels: Some(work), ..self })
    }

    /// As it would have been at `megapixels`: its steps and what follows them scale with the picture, what comes before doesn't.
    fn at(&self, megapixels: Option<f64>) -> (Self, bool) {
        let (Some(want), Some(had)) = (megapixels, self.megapixels.filter(|mp| *mp > 0.0)) else { return (self.clone(), false) };
        if (want / had - 1.0).abs() <= SAME_SIZE {
            return (self.clone(), false);
        }
        let ratio = want / had;
        let mut scaled = self.clone();
        let from = scaled.stages.iter().position(|stage| stage.steps.is_some()).unwrap_or(scaled.stages.len());
        for stage in &mut scaled.stages[from..] {
            stage.ms *= ratio;
            if let Some(steps) = &mut stage.steps {
                (steps.first_ms, steps.steady_ms) = (steps.first_ms * ratio, steps.steady_ms * ratio);
            }
        }
        scaled.megapixels = Some(want);
        (scaled, true)
    }
}

/// What a step of a run of `size` takes, where its function says.
pub(crate) fn work(size: &JobSize) -> Option<f64> {
    size.get(WORK).filter(|work| *work > 0.0)
}

/// What a run is asked.
#[derive(Clone, Debug, Default)]
pub(crate) struct Asked {
    pub input: Map<String, Value>,
    /// The files it reads: a video or a sound by its digest, as its length is the run's, any other as one more. None: whoever asks doesn't
    /// know.
    pub files: Option<Vec<String>>,
}

impl Asked {
    pub(crate) fn of(spec: &RunSpec) -> Self {
        let one = |file: &InputFile| match file.media_type.split('/').next() {
            Some("video" | "audio") => file.digest.clone(),
            _ => String::new(),
        };
        let mut files: Vec<String> = spec.inputs.iter().map(one).collect();
        files.sort();
        Asked { input: spec.payload.as_ref().and_then(|payload| serde_json::from_str(payload.get()).ok()).unwrap_or_default(), files: Some(files) }
    }

    /// Whether `ran` asked for as much, and so times this: for the same in all but its words, its seed and which pictures it reads (cr-627).
    /// Each function names its own sizes (`duration_s`, `to`, `resolution`, `turbo`), so a run that differs in any other field times
    /// nothing, and its machine's quote does.
    pub(crate) fn as_much(&self, ran: &Asked) -> bool {
        self.files.as_ref().zip(ran.files.as_ref()).is_none_or(|(want, had)| want == had) && sizes(&self.input) == sizes(&ran.input)
    }

    /// The same, but for its pixels and its steps where this names them, as `Prior` scales its time by those. One it doesn't name is its
    /// function's own. `pixels`: whether it's known how many `ran` made.
    pub(crate) fn scales(&self, ran: &Asked, pixels: bool) -> bool {
        let (mut want, mut had) = (self.clone(), ran.clone());
        let named = |names: &[&str]| names.iter().all(|name| self.input.contains_key(*name));
        let mut free = vec![];
        if pixels && (named(&["megapixels"]) || named(&["width", "height"])) {
            free.extend(["megapixels", "width", "height", "aspect_ratio"]);
        }
        if named(&["steps"]) {
            free.push("steps");
        }
        for name in free {
            want.input.remove(name);
            had.input.remove(name);
        }
        want.as_much(&had)
    }
}

/// `input` without its words, its seed and which files it reads. A choice is one word (`1080p`, `16:9`), and a number is one however it's
/// written.
fn sizes(input: &Map<String, Value>) -> Map<String, Value> {
    fn size(value: &Value) -> Value {
        match value {
            Value::Object(map) => Value::Object(sizes(map)),
            Value::Array(items) => items.iter().map(size).collect(),
            Value::String(text) if text.contains(char::is_whitespace) || text.starts_with("sha256:") => Value::Null,
            Value::Number(number) => number.as_f64().into(),
            other => other.clone(),
        }
    }
    let words = |name: &str, value: &Value| value.is_string() && matches!(name, "prompt" | "negative_prompt" | "text" | "content" | "key");
    input.iter().filter(|(name, value)| *name != "seed" && !words(name, value)).map(|(name, value)| (name.clone(), size(value))).collect()
}

fn steps_of(track: &Track) -> Option<Steps> {
    let count = track.count.max(track.series.len() as u64);
    if count == 0 {
        return None;
    }
    let after: Vec<f64> = track.series.iter().skip(1).map(|(_, ms)| *ms).collect();
    let first_ms = track.series.first().map_or(track.first_ms, |(_, ms)| *ms);
    let steady_ms = match median(&after) {
        Some(steady) => steady,
        None if count > 1 => (track.total_ms - first_ms) / (count - 1) as f64,
        None => first_ms,
    };
    Some(Steps { count, first_ms, steady_ms })
}

fn median(values: &[f64]) -> Option<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    (n > 0).then(|| if n % 2 == 1 { sorted[n / 2] } else { (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0 })
}

/// What a run like these takes, phase by phase: each the median of the newest runs'.
#[derive(Clone, Debug)]
pub(crate) struct Prior {
    pub basis: EtaBasis,
    pub runs: usize,
    pub lead_ms: f64,
    pub stages: Vec<StageTook>,
    pub tail_ms: f64,
    /// How much it is trusted, 0 to 1, before anything of the run is seen.
    pub confidence: f64,
    /// What it weighs against the run's own steps, in steps.
    weight: f64,
}

impl Prior {
    /// The runs like it, newest first: the newest of this machine's; with none, of other machines of its GPU. Of one size, those of the
    /// run's own (`megapixels`), else all of them scaled to it.
    pub(crate) fn of(history: &[Took], machine: &str, gpu: &str, megapixels: Option<f64>) -> Option<Self> {
        let here: Vec<&Took> = history.iter().filter(|took| took.machine == machine).take(RECENT).collect();
        let (basis, like, weight, trust) = match here.is_empty() {
            false => (EtaBasis::Machine, here, MACHINE_WEIGHT, 0.8),
            true if !gpu.is_empty() => {
                let same: Vec<&Took> = history.iter().filter(|took| took.gpu == gpu).take(RECENT).collect();
                (EtaBasis::Gpu, same, GPU_WEIGHT, 0.6)
            }
            true => return None,
        };
        if like.is_empty() {
            return None;
        }
        let sized: Vec<&Took> = match megapixels {
            Some(want) => like.iter().copied().filter(|took| took.megapixels.is_some_and(|had| (want / had - 1.0).abs() <= SAME_SIZE)).collect(),
            None => vec![],
        };
        let chosen: Vec<(Took, bool)> = if sized.is_empty() { like.iter().map(|took| took.at(megapixels)).collect() } else { sized.iter().map(|took| ((*took).clone(), false)).collect() };
        let scaled = chosen.iter().any(|(_, scaled)| *scaled);
        // Those timed as the newest is, by phases or as a whole: a whole run is all lead, and beside it the lead of another says nothing.
        let whole = chosen[0].0.stages.is_empty();
        let tooks: Vec<&Took> = chosen.iter().map(|(took, _)| took).filter(|took| took.stages.is_empty() == whole).collect();
        let of = |pick: &dyn Fn(&Took) -> Option<f64>| median(&tooks.iter().filter_map(|took| pick(took)).collect::<Vec<_>>());
        let newest = tooks[0];
        let stages = newest
            .stages
            .iter()
            .map(|stage| {
                let named = |took: &Took| took.stages.iter().find(|s| s.name == stage.name).cloned();
                let steps = stage.steps.map(|newest| Steps {
                    count: newest.count,
                    first_ms: of(&|took| named(took)?.steps.map(|s| s.first_ms)).unwrap_or(newest.first_ms),
                    steady_ms: of(&|took| named(took)?.steps.map(|s| s.steady_ms)).unwrap_or(newest.steady_ms),
                });
                StageTook { name: stage.name.clone(), ms: of(&|took| Some(named(took)?.ms)).unwrap_or(stage.ms), steps }
            })
            .collect();
        // Runs that disagree are trusted less: the spread of their totals about their median.
        let totals: Vec<f64> = tooks.iter().map(|took| took.total_ms()).collect();
        let middle = median(&totals).unwrap_or(0.0);
        let spread = median(&totals.iter().map(|total| (total - middle).abs()).collect::<Vec<_>>()).unwrap_or(0.0) / middle.max(1.0);
        let (weight, trust) = if scaled { (weight / 2.0, trust * 0.8) } else { (weight, trust) };
        Some(Prior {
            basis,
            runs: tooks.len(),
            lead_ms: of(&|took| Some(took.lead_ms)).unwrap_or(0.0),
            stages,
            tail_ms: of(&|took| Some(took.tail_ms)).unwrap_or(0.0),
            confidence: trust * (1.0 - spread.min(0.5)),
            weight,
        })
    }

    /// A whole run's time and nothing of its phases: its machine's quote, standing on `basis`.
    fn whole(ms: f64, basis: EtaBasis) -> Self {
        let confidence = if basis == EtaBasis::Machine { 0.6 } else { 0.4 };
        Prior { basis, runs: 0, lead_ms: ms, stages: vec![], tail_ms: 0.0, confidence, weight: GPU_WEIGHT }
    }

    /// As asked for `steps` steps, where its input says: the stage that steps longest takes that many. What another counts is its own,
    /// such as the clips of a reference video.
    pub(crate) fn with_steps(mut self, steps: Option<u64>) -> Self {
        let longest = self.stages.iter_mut().filter_map(|stage| stage.steps.as_mut()).max_by(|a, b| a.ms(a.count).total_cmp(&b.ms(b.count)));
        if let (Some(longest), Some(steps)) = (longest, steps.filter(|n| *n > 0)) {
            longest.count = steps;
        }
        self
    }

    fn stage_ms(&self, at: usize) -> f64 {
        let stage = &self.stages[at];
        stage.steps.map_or(stage.ms, |steps| steps.ms(steps.count))
    }

    /// The whole run, from its start.
    pub(crate) fn total_ms(&self) -> f64 {
        self.lead_ms + (0..self.stages.len()).map(|at| self.stage_ms(at)).sum::<f64>() + self.tail_ms
    }

    /// What follows stage `after` (none: all of them), to its end.
    fn rest_ms(&self, after: Option<usize>) -> f64 {
        let from = after.map_or(0, |at| at + 1);
        (from..self.stages.len()).map(|at| self.stage_ms(at)).sum::<f64>() + self.tail_ms
    }
}

/// The runs that time a run on one GPU of `machine` where it ran none of them itself (`EstimateJob::prior`), newest first, each its size
/// and its whole time, which a quote scales to the size asked as the machine's own runs (`api::estimate::time`): at one width,
/// `machine`'s, else other machines' of its GPU. And how many of `machine`'s own they are (cl-1047): those it took by `machine`'s name,
/// every one on `gpu`, the card it has now (a run's record names its machine and GPU, nothing more: a rental's name is used again, and
/// `local` changes card or moves with its project's folder). 0: other machines' of its GPU, or any of its own on another card. None:
/// none.
pub(crate) fn like(history: &[Took], machine: &str, gpu: &str) -> Option<(Vec<TimedRun>, u32)> {
    let one = || history.iter().filter(|took| took.width <= 1);
    let mine: Vec<&Took> = one().filter(|took| took.machine == machine).take(api::estimate::HISTORY).collect();
    let (runs, here) = match mine.is_empty() {
        false => {
            let here = if mine.iter().all(|took| took.gpu == gpu) { mine.len() as u32 } else { 0 };
            (mine, here)
        }
        true if !gpu.is_empty() => (one().filter(|took| took.gpu == gpu).take(api::estimate::HISTORY).collect(), 0),
        true => return None,
    };
    let timed = runs.iter().map(|took| TimedRun { width: 1, size: took.size.clone(), ms: took.total_ms(), load_ms: 0.0, cold: false }).collect::<Vec<_>>();
    (!timed.is_empty()).then_some((timed, here))
}

/// What a run's machine quoted as it was sent (cl-816), on this computer's clock: when it would start and finish, and what that
/// stands on. Either unknown where nothing measured times it there.
#[derive(Clone, Debug)]
pub(crate) struct Quoted {
    pub start_at: Option<f64>,
    pub finish_at: Option<f64>,
    pub basis: Basis,
    pub size: JobSize,
}

/// An estimate of what a run has left.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Estimate {
    pub left_ms: f64,
    pub confidence: f64,
    pub basis: EtaBasis,
}

/// A running run's own steps in the stage it steps in.
#[derive(Clone, Debug, Default)]
struct Stepping {
    stage: String,
    completed: u64,
    total: u64,
    /// When its latest step ended (its stage's start before one did).
    last_at: f64,
    /// Its steps after the first, as seen here, the latest few.
    own: Vec<f64>,
    /// Its machine's steady pace, when it says.
    steady_ms: f64,
    /// Its first step's time: its pace while it has no other, warm-up and all.
    first_ms: f64,
}

/// A run in parts its stage's scope counts up front (`Segment 2 of 3 / denoise`): how many, the one it is in and since when, and what
/// each before it took.
#[derive(Clone, Debug, Default)]
struct Parts {
    of: u64,
    at: u64,
    since: f64,
    took: Vec<f64>,
}

/// What Calcifer follows of one run to say its time left.
#[derive(Clone, Debug, Default)]
pub(crate) struct Clock {
    prior: Option<Prior>,
    /// When its execution began.
    started: Option<f64>,
    /// The stage it's in: its name, where the prior has it, and since when.
    stage: Option<(String, Option<usize>, f64)>,
    /// The furthest of the prior's stages it has reached.
    passed: Option<usize>,
    steps: Option<Stepping>,
    /// The download it waits on before it starts: ms left at its rate.
    fetching_ms: Option<f64>,
    /// It waits for GPUs another run or its machine's own work holds, and its machine can't say for how long (cl-1247).
    gpus_untimed: bool,
    /// Others have its GPUs until its next report, for as long as they take (cl-1707).
    paused: bool,
    /// What was last shown, and when.
    shown: Option<(f64, f64)>,
    /// How far this computer's clock is ahead of its machine's, as the least lag of a report seen.
    ahead: Option<f64>,
    /// Its machine's quote: it waits until at least its finish.
    quoted: Option<Quoted>,
    /// Its parts, once a scope counts them.
    parts: Option<Parts>,
    /// Its results coming here once it ends, at its machine's rate.
    result_ms: f64,
    /// Bytes it moves now at a known rate, its own stage's or a segment's in it (`… / loading model`), on its machine's clock: when, and
    /// what they had left then. Its time left is at least that.
    moving: Option<(f64, f64)>,
    /// Since when it only waits for its calls' downloads (`Progress::waiting_on`), on its machine's clock: nothing of its own time passes.
    waits_since: Option<f64>,
}

impl Clock {
    pub(crate) fn new(prior: Option<Prior>) -> Self {
        Self { prior, ..Self::default() }
    }

    /// What its machine quoted: with no runs like it here, its run's time is the prior, unless that stands on nothing (unknown).
    pub(crate) fn quoted(&mut self, quoted: Quoted) {
        let basis = match quoted.basis {
            Basis::Measured => Some(EtaBasis::Machine),
            Basis::Prior | Basis::Reference => Some(EtaBasis::Gpu),
            Basis::Scaled => Some(EtaBasis::Card),
            Basis::None | Basis::Unknown => None,
        };
        if let (None, Some(basis), Some(start), Some(finish)) = (&self.prior, basis, quoted.start_at, quoted.finish_at) {
            self.prior = Some(Prior::whole((finish - start).max(0.0), basis));
        }
        self.quoted = Some(quoted);
    }

    /// What `progress`, reported at `at` with its rate worked out here, has left of the bytes it moves; none moving at a known rate,
    /// nothing.
    pub(crate) fn moving(&mut self, progress: &Progress, at: f64) {
        self.moving = (progress.bytes_per_s.filter(|rate| *rate >= 1.0))
            .filter(|_| progress.bytes_total > progress.bytes_done)
            .map(|rate| (at, (progress.bytes_total - progress.bytes_done) as f64 / rate * 1000.0));
    }

    /// It waits on downloads with `ms` left `here`, on this computer's clock (cl-1205); none: nobody knows. That comes before all it has
    /// left itself.
    pub(crate) fn waits(&mut self, here: f64, ms: Option<f64>) {
        self.moving = ms.map(|ms| (here - self.ahead.unwrap_or(0.0), ms));
        if self.started.is_none() {
            self.fetching_ms = ms.or(self.fetching_ms);
        }
    }

    /// It stood still for `ms`, and goes on from where it was.
    fn stood(&mut self, ms: f64) {
        let since = [self.started.as_mut(), self.stage.as_mut().map(|(_, _, since)| since), self.steps.as_mut().map(|steps| &mut steps.last_at), self.parts.as_mut().map(|parts| &mut parts.since)];
        since.into_iter().flatten().for_each(|since| *since += ms);
    }

    /// It waits for GPUs, `timed` when its machine can say for how long (cl-1247). Nothing of it moves, so while it can't, its time
    /// left isn't known: never the 0 s of a first phase it has outrun by waiting. A timed wait is counted as before.
    pub(crate) fn waits_for_gpus(&mut self, timed: bool) {
        self.gpus_untimed = !timed;
    }

    /// Its GPUs are its own, or it waits for them no more.
    pub(crate) fn has_gpus(&mut self) {
        self.gpus_untimed = false;
    }

    /// Whether its time left isn't known only because it waits for GPUs its machine can't time, or is paused.
    fn gpus_unknown(&self) -> bool {
        self.gpus_untimed || self.paused
    }

    /// Whether what it waits for is all that keeps its time left from being known: that, or a download nobody has timed yet.
    pub(crate) fn wait_unknown(&self) -> bool {
        self.gpus_unknown() || self.waits_since.is_some() && self.prior.is_some()
    }

    /// Its results take `ms` to come here once it ends.
    pub(crate) fn result(&mut self, ms: f64) {
        self.result_ms = ms.max(0.0);
    }

    /// It is back in its machine's line: its execution begins anew.
    pub(crate) fn again(&mut self) {
        let Self { prior, quoted, ahead, result_ms, .. } = std::mem::take(self);
        *self = Self { prior, quoted, ahead, result_ms, ..Self::default() };
    }

    /// Its execution began at `at`.
    pub(crate) fn started(&mut self, at: f64) {
        self.started.get_or_insert(at);
    }

    /// A progress report its machine made at `at`, received here at `received`.
    pub(crate) fn observe(&mut self, progress: &Progress, at: f64, received: f64) {
        self.ahead = Some(self.ahead.map_or(received - at, |ahead| ahead.min(received - at)));
        // A stage of its executor's says it began, if its machine never did. A stage within a part is its own stage there. A segment
        // that passes inside a stage (a model paged in each step, a kernel compiling) is that stage still: it never starts it again.
        let (stage, passing) = steady(&progress.stage);
        let own = stage.rsplit(" / ").next().unwrap_or(stage);
        // It's where it was, and goes on from there (cl-1707).
        self.paused = own == "paused";
        if self.paused {
            return;
        }
        if self.started.is_none() && self.prior.as_ref().is_some_and(|prior| prior.stages.iter().any(|stage| stage.name == own)) {
            self.started = Some(at);
        }
        if self.started.is_none() {
            self.fetching_ms = (progress.bytes_per_s.filter(|rate| *rate >= 1.0))
                .map(|rate| progress.bytes_total.saturating_sub(progress.bytes_done) as f64 / rate * 1000.0);
            return;
        }
        // While its calls' downloads come it's where it was, and goes on from there (cl-1832).
        if !progress.waiting_on.is_empty() {
            self.waits_since.get_or_insert(at);
            return;
        }
        if let Some(since) = self.waits_since.take() {
            self.stood((at - since).max(0.0));
        }
        if progress.stage.is_empty() {
            return;
        }
        // A part after the first: the one before it took from its first report to this one's.
        if let Some((at_part, of)) = progress.part() {
            let parts = self.parts.get_or_insert(Parts { of, at: at_part, since: at, took: vec![] });
            if at_part > parts.at {
                parts.took.push(at - parts.since);
                (parts.at, parts.since) = (at_part, at);
            }
            parts.of = parts.of.max(of);
        }
        if self.stage.as_ref().is_none_or(|(name, ..)| name != stage) {
            let found = self.prior.as_ref().and_then(|prior| prior.stages.iter().position(|stage| stage.name == own));
            // A stage it enters again, or one the prior has before where it got, is where it is: it never goes back.
            let index = found.filter(|at| self.passed.is_none_or(|passed| *at >= passed));
            if index.is_some() {
                self.passed = index;
            }
            self.stage = Some((stage.to_owned(), index, at));
        }
        // A decode's tokens or a stage's slices are no steps: that stage is timed whole, as one that counts nothing; nor is what a
        // passing segment counts.
        if passing || progress.total == 0 || !progress.unit.is_empty() {
            return;
        }
        let steps = self.steps.get_or_insert_with(Stepping::default);
        if steps.stage != progress.stage {
            *steps = Stepping { stage: progress.stage.clone(), last_at: at, ..Stepping::default() };
        }
        if progress.completed != steps.completed {
            // Its first step's time, as its machine timed it, else from when its stage began (pod run 46947: no number until step 2).
            if steps.first_ms == 0.0 && progress.completed >= 1 {
                let entered = self.stage.as_ref().map_or(at, |(_, _, since)| *since);
                steps.first_ms = match progress.step_ms > 0.0 {
                    true => progress.step_ms,
                    false => (at - entered).max(0.0) / progress.completed as f64,
                };
            }
            if progress.completed >= 2 && progress.step_ms > 0.0 {
                steps.own.push(progress.step_ms);
                if steps.own.len() > RECENT {
                    steps.own.remove(0);
                }
            }
            (steps.completed, steps.last_at) = (progress.completed, at);
        }
        (steps.total, steps.steady_ms) = (progress.total, progress.step_steady_ms);
    }

    /// What it has left at `now` (this computer's), as best known: never less than the bytes it moves now have left at their rate,
    /// which alone, with nothing else known, are its time left at least (`bytes`, cl-921); none with no basis. While it only waits for
    /// downloads, theirs and then its own; none as long as nobody knows theirs.
    pub(crate) fn estimate(&self, here: f64) -> Option<Estimate> {
        let now = here - self.ahead.unwrap_or(0.0);
        // Bytes still moving have a time left, even one they've all but used up (e2e 43175004564: the last 0.1 s of a download said none).
        let floor = self.moving.map(|(at, ms)| (ms - (now - at)).max(0.0) + self.result_ms);
        if self.waits_since.is_some() {
            let download = floor?;
            return match self.estimated(here) {
                Some(own) => Some(Estimate { left_ms: own.left_ms + download - self.result_ms, ..own }),
                None => Some(Estimate { left_ms: download, confidence: 0.2, basis: EtaBasis::Bytes }),
            };
        }
        match (self.estimated(here), floor) {
            (Some(estimate), Some(floor)) if estimate.left_ms < floor => Some(Estimate { left_ms: floor, ..estimate }),
            (None, Some(floor)) => Some(Estimate { left_ms: floor, confidence: 0.2, basis: EtaBasis::Bytes }),
            (estimate, _) => estimate,
        }
    }

    /// What it has left on its machine at `here` (cl-1073): `estimate` but its results' way here, which holds none of its GPUs; and
    /// whether that is only the weights it moves now, its compute not yet begun.
    pub(crate) fn left_there(&self, here: f64) -> Option<api::estimate::Left> {
        let estimate = self.estimate(here)?;
        Some(api::estimate::Left { ms: (estimate.left_ms - self.result_ms).max(0.0), weights_only: estimate.basis == EtaBasis::Bytes })
    }

    /// What it has left at `now` (this computer's) by what ran before it and its own steps; none with no basis.
    fn estimated(&self, here: f64) -> Option<Estimate> {
        let now = self.waits_since.unwrap_or(here - self.ahead.unwrap_or(0.0));
        let prior = self.prior.as_ref();
        // In parts, once one has ended: those left each as long as those that took, what's left of this one, then its tail. The whole
        // render, never one part's.
        if let Some(parts) = &self.parts
            && let Some(each) = median(&parts.took)
        {
            let current = (each - (now - parts.since)).max(0.0);
            let left = parts.of.saturating_sub(parts.at) as f64 * each + current + prior.map_or(0.0, |prior| prior.tail_ms) + self.result_ms;
            let done = (parts.at - 1) as f64 / parts.of.max(1) as f64;
            let basis = prior.map_or(EtaBasis::Steps, |prior| prior.basis);
            return Some(Estimate { left_ms: left, confidence: (0.5 + 0.5 * done).min(0.95), basis });
        }
        let whole = prior.filter(|prior| prior.stages.is_empty());
        // What's left of the phase it's in, and how well that phase keeps to what was expected of it.
        let ((current, fit), rest) = match (self.started, &self.stage, whole) {
            (None, ..) => {
                let queued = self.quoted.as_ref().and_then(|quoted| quoted.finish_at).map_or(0.0, |finish| finish - here);
                let fetching = self.fetching_ms.unwrap_or(0.0);
                ((fetching, 1.0), (prior?.total_ms()).max(queued - fetching))
            }
            // The whole run's time alone: what's left of it, or what its own steps say once they say more.
            (Some(started), stage, Some(whole)) => {
                let counted = left_of(whole.lead_ms, now - started);
                let stepped = stage.as_ref().and_then(|(name, _, at)| {
                    let steps = self.steps.as_ref().filter(|steps| steps.stage == *name && steps.total > 0)?;
                    self.steps_left(steps, None, *at, now)
                });
                match stepped {
                    Some((left, _)) if left > counted.0 => ((left, counted.1), 0.0),
                    _ => (counted, 0.0),
                }
            }
            (Some(started), None, None) => (left_of(prior?.lead_ms, now - started), prior?.rest_ms(None)),
            // What Engine or the Runtime says before the prior's first stage (its executor starting, its models loading): its lead.
            (Some(started), Some((name, None, _)), None)
                if self.passed.is_none() && !self.steps.as_ref().is_some_and(|steps| steps.stage == *name && steps.total > 0) =>
            {
                (left_of(prior?.lead_ms, now - started), prior?.rest_ms(None))
            }
            (Some(_), Some((name, index, at)), None) => {
                let stepping = self.steps.as_ref().filter(|steps| steps.stage == *name && steps.total > 0);
                let current = match (stepping, index) {
                    (Some(steps), _) => self.steps_left(steps, *index, *at, now)?,
                    (None, Some(index)) => left_of(prior?.stage_ms(*index), now - at),
                    // A stage the prior doesn't know: nothing is known of it.
                    (None, None) => {
                        prior?;
                        (0.0, 1.0)
                    }
                };
                (current, prior.map_or(0.0, |prior| prior.rest_ms(index.or(self.passed))))
            }
        };
        // In its first part with nothing like it before, those after it as long as this one will have taken by the end of the stage it's
        // in. A prior's stages already hold all of its parts.
        let others = (self.parts.as_ref().filter(|_| prior.is_none()))
            .map_or(0.0, |parts| parts.of.saturating_sub(parts.at) as f64 * ((now - parts.since).max(0.0) + current));
        let left = current + rest + others + self.result_ms;
        let basis = prior.map_or(EtaBasis::Steps, |prior| prior.basis);
        // As trusted as what it stands on, less while a phase runs past what was expected, and more with each step of its own.
        let trust = prior.map_or(0.3, |prior| prior.confidence) * fit;
        let weight = prior.map_or(MACHINE_WEIGHT, |prior| prior.weight);
        let seen = self.steps.as_ref().map_or(0.0, |steps| steps.completed.saturating_sub(1) as f64);
        let own = seen / (weight + seen).max(1.0);
        Some(Estimate { left_ms: left.max(0.0), confidence: (trust + (1.0 - trust) * own).clamp(0.0, 1.0), basis })
    }

    /// What its stepping stage has left: its current step and those after it, at a pace that is the prior's at first and its own
    /// more with each step; its first step's alone only with no prior and no other step.
    fn steps_left(&self, steps: &Stepping, index: Option<usize>, entered: f64, now: f64) -> Option<(f64, f64)> {
        if steps.completed >= steps.total {
            return Some((0.0, 1.0));
        }
        let before = index.and_then(|at| self.prior.as_ref()?.stages[at].steps);
        let weight = self.prior.as_ref().map_or(0.0, |prior| prior.weight);
        let seen = steps.completed.saturating_sub(1) as f64;
        let own = Some(steps.steady_ms).filter(|ms| *ms > 0.0).or_else(|| median(&steps.own));
        let pace = match (before, own) {
            (Some(before), Some(own)) if seen >= 1.0 => (weight * before.steady_ms + seen * own) / (weight + seen),
            (Some(before), _) => before.steady_ms,
            (None, Some(own)) if seen >= 1.0 => own,
            // Nothing like it before and one step of its own: that step's pace, warm-up and all, until another says more. A sampler
            // that computes its first step before its stage begins counts it there at once: that says no pace (cl-1823).
            (None, _) if steps.first_ms >= 1.0 => steps.first_ms,
            _ => return None,
        };
        let (current, fit) = match steps.completed {
            0 => left_of(before?.first_ms, now - entered),
            _ => left_of(pace, now - steps.last_at),
        };
        Some((current + (steps.total - steps.completed - 1) as f64 * pace, fit))
    }

    /// What to show at `now`, in seconds: the estimate, eased from what was shown when it moved a lot; nothing while it waits for
    /// GPUs its machine can't time (cl-1247: "17s of 17s" through such a wait) or is paused. A quote of its machine (`left_there`) is unchanged.
    pub(crate) fn shown(&mut self, now: f64) -> Option<(i64, f64, EtaBasis)> {
        if self.gpus_unknown() {
            self.shown = None;
            return None;
        }
        let Some(estimate) = self.estimate(now) else {
            self.shown = None;
            return None;
        };
        let next = match self.shown {
            None => estimate.left_ms,
            Some((was, at)) => {
                let since = (now - at).max(0.0);
                let counted = (was - since).max(0.0);
                let gap = estimate.left_ms - counted;
                match gap.abs() <= (0.1 * counted).max(2000.0) {
                    true => estimate.left_ms,
                    false => counted + gap * (1.0 - (-since / EASE_MS).exp()),
                }
            }
        };
        self.shown = Some((next, now));
        Some(((next / 1000.0).round() as i64, (estimate.confidence * 100.0).round() / 100.0, estimate.basis))
    }
}

/// What the Runtime says inside a stage while it passes (cl-921, cozy-runtime #2144): `denoise / loading transformer`.
const PASSING: [&str; 7] = ["loading ", "compiling ", "waiting for ", "capturing graphs", "checking ", "opening ", "constructing "];

/// `stage` without a passing segment, and whether it had one: the stage it is in.
fn steady(stage: &str) -> (&str, bool) {
    match stage.rsplit_once(" / ") {
        Some((within, last)) if PASSING.iter().any(|segment| last.starts_with(segment)) => (within, true),
        _ => (stage, false),
    }
}

/// A phase expected to take `expected` that has run `ran`: what's left of it, none once it overran, and how well it keeps to it (1:
/// within it; past it, `expected` over `ran`).
fn left_of(expected: f64, ran: f64) -> (f64, f64) {
    let ran = ran.max(0.0);
    ((expected - ran).max(0.0), if ran > expected { expected / ran } else { 1.0 })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A run on `gpus` GPUs as its machine said it ended, after `execution_ms`.
    fn ended(gpus: u32, execution_ms: u64, measured: &Value) -> Outcome {
        let measurements = api::machine::Json::parse(&measured.to_string()).ok();
        Outcome { status: "succeeded".into(), gpu: "RTX 4090".into(), gpu_width: Some(gpus), execution_ms, measurements, ..Default::default() }
    }

    /// SeedVR2 on one photo three times, as an RTX 4090 reported it. The kernels of a warm run have nothing new to say, so its `execution`
    /// is null: it counts all the same, and with as many GPUs as it had (cl-1828).
    #[test]
    fn a_warm_run_times_the_next() {
        let first = serde_json::json!({ "execution": { "degree": 1, "gpus": [{ "gpu": 0 }] } });
        let warm = serde_json::json!({ "execution": null });
        let took = |gpus, ms, measured: &Value| Took::of("here", 1_000, &ended(gpus, ms, measured), None).unwrap();
        let ran = [took(1, 7_082, &warm), took(4, 2_100, &warm), took(1, 7_114, &warm), took(1, 9_734, &first)];
        let (runs, own) = like(&ran, "here", "RTX 4090").unwrap();
        assert_eq!((runs.iter().map(|run| run.ms).collect::<Vec<_>>(), own), (vec![7_082.0, 7_114.0, 9_734.0], 3));
    }

    /// Ideogram's first run on a machine, as an RTX 4090 reported it: "sampling" begins with its first step done (cl-1823).
    #[test]
    fn a_first_step_done_as_its_stage_begins_says_no_time_left() {
        let mut clock = Clock::new(None);
        clock.started(0.0);
        let mut left = |stage: &str, completed, total, step_ms, at| {
            let step_steady_ms = if completed > 1 { step_ms } else { 0.0 };
            clock.observe(&Progress { stage: stage.into(), completed, total, step_ms, step_steady_ms, ..Default::default() }, at, at);
            clock.shown(at).map(|(seconds, ..)| seconds)
        };
        assert_eq!(left("denoising", 0, 0, 0.0, 3_145.0), None);
        assert_eq!(left("sampling", 0, 0, 0.0, 6_500.0), None);
        assert_eq!(left("sampling", 1, 12, 0.02364, 6_500.0), None);
        // It took 25 s from here, 2 of them after its steps.
        assert_eq!(left("sampling", 2, 12, 2_221.4, 8_721.0), Some(22));
        assert_eq!(left("sampling", 3, 12, 2_221.1, 10_942.0), Some(20));
        assert_eq!(left("sampling", 12, 12, 2_228.3, 30_969.0), Some(0));
    }

    /// `character/find_in_video` by its record: of 54 s it waits 38 for Qwen4's download, 2 s after its start. Meanwhile its own 14 s stand
    /// still and the download's come before them, as its machine says them anew (cl-1832).
    #[test]
    fn a_run_stands_still_while_it_only_waits_for_a_download() {
        let phase = StageTook { name: "Looking".into(), ms: 13_000.0, steps: None };
        let (whole, phases) = (Took { machine: "here".into(), width: 1, lead_ms: 14_000.0, ..Default::default() }, Took { machine: "here".into(), width: 1, lead_ms: 1_000.0, stages: vec![phase], ..Default::default() });
        let report = |stage: &str, on: &[&str]| Progress { stage: stage.into(), waiting_on: on.iter().map(|on| (*on).into()).collect(), ..Default::default() };
        for ran in [whole, phases] {
            let mut clock = Clock::new(Prior::of(&[ran], "here", "", None));
            clock.started(0.0);
            clock.observe(&report("Looking", &[]), 1_000.0, 1_000.0);
            let left = |clock: &Clock, at| clock.estimate(at).map(|estimate| estimate.left_ms);
            assert_eq!(left(&clock, 2_000.0), Some(12_000.0));
            clock.observe(&report("waiting for qwen4 to download", &["download qwen4"]), 2_000.0, 2_000.0);
            clock.waits(2_000.0, None);
            assert_eq!((clock.shown(3_000.0), clock.wait_unknown()), (None, true));
            clock.waits(5_000.0, Some(20_000.0));
            assert_eq!(left(&clock, 6_000.0), Some(31_000.0));
            clock.waits(25_000.0, Some(15_000.0));
            assert_eq!(left(&clock, 25_000.0), Some(27_000.0));
            clock.observe(&report("Looking", &[]), 40_000.0, 40_000.0);
            clock.moving(&report("Looking", &[]), 40_000.0);
            assert_eq!((left(&clock, 40_000.0), left(&clock, 47_000.0)), (Some(12_000.0), Some(5_000.0)));
        }
        // Nothing like it has run: at least the download's.
        let mut first = Clock::new(None);
        first.started(0.0);
        first.observe(&report("waiting for qwen4 to download", &["download qwen4"]), 2_000.0, 2_000.0);
        first.waits(2_000.0, Some(38_000.0));
        let least = first.estimate(3_000.0).unwrap();
        assert_eq!((least.left_ms, least.basis), (37_000.0, EtaBasis::Bytes));
    }

    #[test]
    fn a_paused_run_keeps_the_pace_of_its_steps() {
        let mut clock = Clock::new(None);
        clock.started(0.0);
        let mut step = |stage: &str, completed, step_ms, at| {
            clock.observe(&Progress { stage: stage.into(), completed, total: 8, step_ms, ..Default::default() }, at, at);
            clock.shown(at).map(|(seconds, ..)| seconds)
        };
        for completed in 1..=4 {
            step("denoising", completed, 1_000.0, completed as f64 * 1_000.0);
        }
        assert_eq!(step("paused", 4, 0.0, 4_000.0), None, "nobody knows how long the others take");
        // The step after it is slow: its model came back to the GPU.
        assert_eq!(step("denoising", 5, 9_000.0, 30_000.0), Some(3));
    }

    #[test]
    fn only_steps_say_how_long_a_run_nothing_is_known_of_still_takes() {
        let left = |unit: &str| {
            let mut clock = Clock::new(None);
            clock.started(0.0);
            for completed in 1..=100 {
                let at = completed as f64 * 100.0;
                clock.observe(&Progress { stage: "encoding".into(), completed, total: 1_000, unit: unit.into(), step_ms: 100.0, ..Default::default() }, at, at);
            }
            clock.shown(10_000.0).map(|(seconds, ..)| seconds)
        };
        assert_eq!(left(""), Some(90));
        // 90 s would be this stage's alone, with others to come.
        assert_eq!(left("slices"), None);
    }

    #[test]
    fn a_run_is_timed_by_those_that_asked_for_as_much() {
        let file = |kind: &str, digest: &str| InputFile { media_type: kind.into(), digest: format!("sha256:{digest}"), ..Default::default() };
        let asked = |input: Value, files: &[InputFile]| Asked::of(&RunSpec { payload: Some(api::machine::Json::parse(input.to_string()).unwrap()), inputs: files.to_vec(), ..Default::default() });
        let (cat, dogs, clip, longer) = (file("image/png", "cat"), file("image/webp", "dogs"), file("video/mp4", "clip"), file("video/mp4", "longer"));
        let words = |text: &str, key: &str| serde_json::json!({ "text": text, "references": [{ "key": key, "type": "image", "role": "edit", "file": format!("sha256:{key}") }] });
        let ran = asked(serde_json::json!({ "prompt": words("a cat", "cat"), "duration_s": 5, "megapixels": 1, "aspect_ratio": "1:1", "steps": 8, "seed": 7 }), &[cat.clone()]);
        let with = |change: Value, files: &[InputFile]| {
            let mut input = serde_json::json!({ "prompt": words("two dogs run", "dogs"), "duration_s": 5.0, "megapixels": 1.0, "aspect_ratio": "1:1", "steps": 8 });
            for (name, value) in change.as_object().unwrap() {
                match value.is_null() {
                    true => drop(input.as_object_mut().unwrap().remove(name)),
                    false => input[name] = value.clone(),
                }
            }
            let asked = asked(input, files);
            (asked.as_much(&ran), asked.scales(&ran, true), asked.scales(&ran, false))
        };
        assert_eq!(with(serde_json::json!({}), &[dogs.clone()]), (true, true, true));
        // Its pixels and steps scale its time, where it names them, and the pixels only where it's known how many the other made.
        assert_eq!(with(serde_json::json!({ "megapixels": 4, "aspect_ratio": "16:9" }), &[dogs.clone()]), (false, true, false));
        assert_eq!(with(serde_json::json!({ "steps": 30 }), &[dogs.clone()]), (false, true, true));
        assert_eq!(with(serde_json::json!({ "megapixels": null }), &[dogs.clone()]), (false, false, false));
        assert_eq!(with(serde_json::json!({ "steps": null }), &[dogs.clone()]), (false, false, false));
        // Whatever else is another: a longer video, a size by any other name, a switch, one more picture to read.
        for other in [serde_json::json!({ "duration_s": 15 }), serde_json::json!({ "to": "2160p" }), serde_json::json!({ "turbo": true })] {
            assert_eq!(with(other, &[dogs.clone()]), (false, false, false));
        }
        assert_eq!(with(serde_json::json!({}), &[dogs.clone(), cat]), (false, false, false));
        // A video that it reads may be longer than the other's.
        let edits = |files: &[InputFile]| asked(serde_json::json!({ "to": "1080p" }), files);
        assert!(edits(&[clip.clone()]).as_much(&edits(&[clip.clone()])) && !edits(&[longer]).as_much(&edits(&[clip])));
    }

    /// A video made with three reference clips, asked for again with twice the steps: the clips stay three (cr-627).
    #[test]
    fn the_asked_steps_are_the_samplers_and_no_other_stages() {
        let measured = serde_json::json!({ "attribution": {
            "stages": {
                "encoding references": { "started_unix_ms": 1_000.0, "ended_unix_ms": 13_000.0, "total_ms": 12_000.0 },
                "denoising": { "started_unix_ms": 13_000.0, "ended_unix_ms": 33_000.0, "total_ms": 20_000.0 }
            },
            "steps": {
                "encoding references": { "count": 3, "series": [[5_000.0, 4_000.0], [9_000.0, 4_000.0], [13_000.0, 4_000.0]] },
                "denoising": { "count": 20, "first_ms": 1_000.0, "total_ms": 20_000.0 }
            }
        } });
        let took = Took::of("here", 1_000, &ended(1, 32_000, &measured), None).unwrap();
        let of = |steps| Prior::of(&[took.clone()], "here", "", None).unwrap().with_steps(steps).total_ms();
        assert_eq!((of(None), of(Some(40))), (32_000.0, 52_000.0));
    }

    /// `character/find_in_video` before and after its waits were taken off: three runs by their phases, with 94 ms before the first, and one
    /// as a whole. The next goes by those timed as the newest is.
    #[test]
    fn a_run_timed_as_a_whole_doesnt_mix_with_phases() {
        let phase = StageTook { name: "Looking through the video".into(), ms: 53_794.0, steps: None };
        let phases = Took { machine: "here".into(), width: 1, lead_ms: 94.0, stages: vec![phase], ..Default::default() };
        let whole = Took { lead_ms: 14_000.0, stages: vec![], ..phases.clone() };
        let next = |ran: &[&Took]| {
            let ran: Vec<Took> = ran.iter().map(|took| (*took).clone()).collect();
            let prior = Prior::of(&ran, "here", "", None).unwrap();
            (prior.total_ms(), prior.runs)
        };
        assert_eq!(next(&[&whole, &phases, &phases, &phases]), (14_000.0, 1));
        assert_eq!(next(&[&phases, &whole, &whole]), (53_888.0, 1));
    }

    /// Ideogram's edit at 4 megapixels (35.6 s) times its edit of a 12 megapixel photo, which took 237.5 s.
    #[test]
    fn a_run_is_timed_by_what_a_step_of_it_takes() {
        let measured = serde_json::json!({ "size": { "steps": 12, "work": 38.2 }, "attribution": {
            "stages": {
                "encoding prompt": { "started_unix_ms": 1_000.0, "ended_unix_ms": 1_546.0, "total_ms": 546.0 },
                "denoising": { "started_unix_ms": 1_546.0, "ended_unix_ms": 4_356.0, "total_ms": 2_810.0 },
                "sampling": { "started_unix_ms": 4_356.0, "ended_unix_ms": 34_906.0, "total_ms": 30_550.0 },
                "decoding": { "started_unix_ms": 34_906.0, "ended_unix_ms": 36_561.0, "total_ms": 1_655.0 }
            },
            "steps": { "sampling": { "count": 12, "first_ms": 0.03, "total_ms": 30_550.0 } }
        } });
        let took = Took::of("here", 1_000, &ended(1, 35_634, &measured), Some(4.2)).unwrap().by_work().unwrap();
        let photo = Prior::of(&[took], "here", "", Some(259.5)).unwrap().total_ms();
        assert!((photo / 237_500.0 - 1.0).abs() < 0.1, "{photo}");
        assert!(Took::default().by_work().is_none());
    }

    #[test]
    fn uncapped_history_does_not_seed_6gib_capped_prior_across_steps_and_decode() {
        const CAP_6G: u64 = 6 << 30;
        let uncapped_json = serde_json::json!({
            "execution": { "degree": 1 },
            "attribution": {
                "stages": {
                    "denoising": { "started_unix_ms": 2000.0, "ended_unix_ms": 10000.0, "total_ms": 8000.0 },
                    "decoding": { "started_unix_ms": 10000.0, "ended_unix_ms": 12000.0, "total_ms": 2000.0 }
                },
                "steps": {
                    "denoising": { "count": 40, "first_ms": 400.0, "total_ms": 8000.0, "series": [[1.0, 400.0], [2.0, 200.0], [3.0, 200.0]] }
                }
            }
        });
        let capped_json = serde_json::json!({
            "memory_limit_bytes": CAP_6G,
            "execution": { "degree": 1 },
            "attribution": {
                "stages": {
                    "denoising": { "started_unix_ms": 20000.0, "ended_unix_ms": 200000.0, "total_ms": 180000.0 },
                    "decoding": { "started_unix_ms": 200000.0, "ended_unix_ms": 205000.0, "total_ms": 5000.0 }
                },
                "steps": {
                    "denoising": { "count": 40, "first_ms": 5000.0, "total_ms": 180000.0, "series": [[1.0, 5000.0], [2.0, 4500.0], [3.0, 4500.0]] }
                }
            }
        });

        let uncapped = Took::of("pod-1", 1_000, &ended(1, 11_000, &uncapped_json), Some(1.0)).unwrap();
        assert_eq!(uncapped.memory_limit_bytes, 0);

        // Before any 6 GiB run completes, filtering history for 6 GiB yields no prior -> Clock uses live steps (`EtaBasis::Steps`).
        let history_before = vec![uncapped.clone()];
        let filtered_6g: Vec<Took> = history_before.iter().filter(|t| t.memory_limit_bytes == CAP_6G).cloned().collect();
        assert!(Prior::of(&filtered_6g, "pod-1", "RTX 4090", Some(1.0)).is_none());

        let mut clock = Clock::new(None);
        clock.started(1_000.0);
        // Step 1/40 at 4.5s/step -> ~175.5s left on Steps basis, never uncapped Machine basis.
        let p1 = Progress { stage: "denoising".into(), completed: 1, total: 40, stage_fraction: Some(0.025), step_ms: 4500.0, ..Default::default() };
        clock.observe(&p1, 20_500.0, 20_500.0);
        let e1 = clock.estimate(20_500.0).unwrap();
        assert_eq!(e1.basis, EtaBasis::Steps);
        assert!((e1.left_ms - 39.0 * 4500.0).abs() < 1.0);

        // Step 20/40 at 4.5s steady -> ~90s left on Steps basis.
        let p20 = Progress { stage: "denoising".into(), completed: 20, total: 40, stage_fraction: Some(0.5), step_ms: 4500.0, step_steady_ms: 4500.0, ..Default::default() };
        clock.observe(&p20, 106_000.0, 106_000.0);
        let e20 = clock.estimate(106_000.0).unwrap();
        assert_eq!(e20.basis, EtaBasis::Steps);
        assert!((e20.left_ms - 20.0 * 4500.0).abs() < 1.0);

        // Step 40/40 and decoding without prior: 0ms stepping left, no uncapped machine basis.
        let p40 = Progress { stage: "denoising".into(), completed: 40, total: 40, stage_fraction: Some(1.0), step_ms: 4500.0, step_steady_ms: 4500.0, ..Default::default() };
        clock.observe(&p40, 196_000.0, 196_000.0);
        assert_eq!(clock.estimate(196_000.0).unwrap().left_ms, 0.0);

        // After the 6 GiB run completes, warm 6 GiB runs get the 6 GiB Machine prior while uncapped remains isolated.
        let capped = Took::of("pod-1", 1_000, &ended(1, 204_000, &capped_json), Some(1.0)).unwrap();
        assert_eq!(capped.memory_limit_bytes, CAP_6G);
        let history_after = vec![capped, uncapped];
        let warm_6g: Vec<Took> = history_after.iter().filter(|t| t.memory_limit_bytes == CAP_6G).cloned().collect();
        let prior_6g = Prior::of(&warm_6g, "pod-1", "RTX 4090", Some(1.0)).unwrap();
        assert_eq!(prior_6g.basis, EtaBasis::Machine);
        assert!(prior_6g.total_ms() > 150_000.0);
        let warm_uncapped: Vec<Took> = history_after.iter().filter(|t| t.memory_limit_bytes == 0).cloned().collect();
        let prior_uncapped = Prior::of(&warm_uncapped, "pod-1", "RTX 4090", Some(1.0)).unwrap();
        assert!(prior_uncapped.total_ms() < 20_000.0);
    }
}
