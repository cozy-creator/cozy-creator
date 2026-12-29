//! What each stage of a run took before and after a change (cr-686), from what the engine itself timed: the lines of `cozy run --json`, or
//! the record of `cozy run show <run> --full --json`.
//!
//! Repeats of one run on a warm machine differ by about 1 %. Reading models in is another matter: a machine's first run does it inside its
//! stages, and even a warm one can have its text encoder to read in again for a new prompt. That takes seconds, and is no slowness.
use std::{collections::BTreeMap, fmt::Write as _, fs, path::{Path, PathBuf}};

use serde_json::Value;

use super::runners::show_run;
use crate::{EvalError, Result};

/// A run looks like a first one if its card was as good as empty, or if it took longer than this to its first stage. Neither sign is sure:
/// a full card can hold another model, and some first runs were quicker. So they only speak against a run, never for it.
const EMPTY_CARD_BYTES: f64 = 2e9;
const QUICK_S: f64 = 0.45;
/// So many warm runs on each side show small differences too.
const ENOUGH: usize = 3;

const LOADING: &str = "loading";
const DOWNLOADING: &str = "downloading";

/// One finished run, in seconds.
#[derive(Debug, Default)]
struct Took {
    /// What it was, on what: runs that differ in one of these say nothing about a change. Only what its file says.
    of: BTreeMap<&'static str, String>,
    /// From the request to its start, and how much of that was a download, if its file says so.
    waited: f64,
    downloaded: Option<f64>,
    machine: Option<String>,
    /// When it ran, in ms.
    at: std::ops::Range<f64>,
    looks_first: bool,
    /// Only a record says it.
    empty_card: Option<bool>,
    /// In their order.
    stages: Vec<Stage>,
    ran: f64,
}

#[derive(Debug, Default)]
struct Stage {
    name: String,
    secs: f64,
    steps: Vec<f64>,
    /// How many steps it was to have.
    of: usize,
}

impl Stage {
    /// Its steps, if it had several and all are there: every sixth log lacks the line of one.
    fn all_steps(&self) -> Option<&[f64]> {
        (self.of > 1 && !self.steps.is_empty() && self.steps.len() % self.of == 0).then_some(&self.steps)
    }
}

/// A stage as the engine named it: when it began (ms), how long it was, and its steps.
struct Span {
    from: f64,
    stage: Stage,
}

/// The stage's name without its models, and one name for what's no work of the model's own.
fn plain(stage: &str) -> &str {
    let stage = stage.split(" (").next().unwrap_or(stage);
    let begins = |words: &[&str]| words.iter().any(|word| stage.starts_with(word));
    match stage {
        _ if begins(&["downloading "]) || stage.ends_with(" to download") => DOWNLOADING,
        _ if begins(&["loading", "preparing", "resolving ", "choosing ", "waiting ", "starting the executor"]) => LOADING,
        "encoding the outputs" | "saving the outputs" => "saving the outputs",
        _ => stage,
    }
}

fn ms(of: &Value, key: &str) -> Option<f64> {
    of[key].as_f64()
}

impl Took {
    /// From a file, or if there's none of that name, a run that `cozy` knows.
    fn read(cozy_bin: &Path, run: &Path) -> Result<Self> {
        let took = if run.exists() {
            let text = String::from_utf8_lossy(&fs::read(run)?).into_owned();
            match serde_json::from_str::<Value>(&text) {
                Ok(run) if run["measurements"].is_object() => Self::of_record(&run),
                _ => Self::of_events(&text),
            }
        } else {
            Self::of_record(&show_run(cozy_bin, &run.to_string_lossy(), None)?)
        };
        took.ok_or_else(|| {
            EvalError::Config(format!(
                "{} has no stages of a finished run. This takes a run's name such as SE-5, or a file with the lines that `cozy run --json` prints or the record from `cozy run show <run> --full --json`. Some records lack the stages, such as those of qwen4/ask and of older engines: there only the printed lines have them",
                run.display()
            ))
        })
    }

    /// From the lines a run printed. Others between them are skipped.
    fn of_events(text: &str) -> Option<Self> {
        let events: Vec<Value> = text.lines().filter_map(|line| serde_json::from_str(line.trim()).ok()).collect();
        let run = &events.iter().rfind(|event| event["type"] == "run.completed")?["run"];
        let started = ms(run, "started_at_ms")?;
        let entered: Vec<(&str, f64)> = events
            .iter()
            .filter(|event| event["type"] == "run.log" && event["level"] == "stage")
            .filter_map(|event| Some((event["text"].as_str()?, ms(event, "at_ms")?)))
            .collect();
        let (before, mut after): (Vec<_>, Vec<_>) = entered.into_iter().partition(|(_, at)| *at < started);
        // A download says anew what's left of it, also with an older time.
        let mut downloaded = 0.0;
        for waits in before.chunk_by(|a, b| (plain(a.0) == DOWNLOADING) == (plain(b.0) == DOWNLOADING)).filter(|waits| plain(waits[0].0) == DOWNLOADING) {
            let from = waits.iter().map(|(_, at)| *at).fold(started, f64::min);
            let last = waits.iter().map(|(_, at)| *at).fold(from, f64::max);
            let to = before.iter().map(|(_, at)| *at).filter(|at| *at > last).fold(started, f64::min);
            downloaded += (to - from) / 1000.0;
        }
        // Each step is said several times, always with the same time.
        let mut steps: BTreeMap<&str, (usize, BTreeMap<u64, f64>)> = BTreeMap::new();
        for progress in events.iter().filter(|event| event["type"] == "run.progress").map(|event| &event["progress"]) {
            if let (Some(stage), Some(1..), Some(total @ 2..), Some(took), Some(at)) =
                (progress["stage"].as_str(), progress["completed"].as_u64(), progress["total"].as_u64(), ms(progress, "step_ms"), progress["at_ms"].as_u64())
            {
                let (of, took_at) = steps.entry(stage).or_default();
                *of = (*of).max(total as usize);
                took_at.insert(at, took / 1000.0);
            }
        }
        // A stage can be said again, and later than the next one.
        after.sort_by(|a, b| a.1.total_cmp(&b.1));
        let end = started + ms(run, "execution_ms")?;
        let ends: Vec<f64> = after.iter().skip(1).map(|(_, at)| *at).chain([end]).collect();
        let spans = after.iter().zip(ends).map(|((name, from), to)| {
            let (of, steps) = steps.remove(name).unwrap_or_default();
            Span { from: *from, stage: Stage { name: (*name).to_owned(), secs: (to - from).max(0.0) / 1000.0, steps: steps.into_values().collect(), of } }
        });
        Self::of(run, spans.collect(), Some(downloaded))
    }

    /// From its record. That doesn't say how long it waited for a download.
    fn of_record(run: &Value) -> Option<Self> {
        let measured = &run["measurements"];
        let (stages, steps) = (measured["attribution"]["stages"].as_object()?, &measured["attribution"]["steps"]);
        let mut spans: Vec<Span> = stages
            .iter()
            .filter_map(|(name, stage)| {
                let series = steps[name]["series"].as_array().into_iter().flatten().filter_map(|step| Some(step[1].as_f64()? / 1000.0));
                let of = steps[name]["count"].as_u64().unwrap_or_default() as usize;
                Some(Span { from: ms(stage, "started_unix_ms")?, stage: Stage { name: name.clone(), secs: ms(stage, "total_ms")? / 1000.0, steps: series.collect(), of } })
            })
            .collect();
        spans.sort_by(|a, b| a.from.total_cmp(&b.from));
        let mut took = Self::of(run, spans, (measured["weights"]["needs"].as_u64() == Some(0)).then_some(0.0))?;
        let mut asked = run["request"]["input"].clone();
        if let Some(asked) = asked.as_object_mut() {
            asked.remove("seed");
            took.of.insert("what was asked", Value::Object(asked.clone()).to_string());
        }
        if let Some(held) = ms(&measured["memory"]["driver"][0], "before_bytes") {
            took.looks_first |= held < EMPTY_CARD_BYTES;
            took.empty_card = Some(held < EMPTY_CARD_BYTES);
        }
        for (what, value) in [("the card's power limit", &measured["memory"]["driver"][0]["power_limit_w"]), ("the memory limit", &measured["memory_limit_bytes"])] {
            if !value.is_null() {
                took.of.insert(what, value.to_string());
            }
        }
        Some(took)
    }

    fn of(run: &Value, spans: Vec<Span>, downloaded: Option<f64>) -> Option<Self> {
        let (created, started, ran) = (ms(run, "created_at_ms")?, ms(run, "started_at_ms")?, ms(run, "execution_ms")? / 1000.0);
        let real = |span: &Span| ![LOADING, DOWNLOADING].contains(&plain(&span.stage.name));
        let first = spans.iter().position(real)?;
        let fetching: f64 = spans[..first].iter().filter(|span| plain(&span.stage.name) == DOWNLOADING).map(|span| span.stage.secs).sum();
        let lead = ((spans[first].from - started) / 1000.0 - fetching).max(0.0);
        let mut stages = vec![Stage { name: LOADING.to_owned(), secs: lead, ..Stage::default() }];
        for (nth, span) in spans.into_iter().enumerate() {
            let name = plain(&span.stage.name);
            // What was loaded before the first stage is in `lead`.
            if name == LOADING && nth < first {
                continue;
            }
            let at = stages.iter().position(|stage| stage.name == name).unwrap_or_else(|| {
                stages.push(Stage { name: name.to_owned(), ..Stage::default() });
                stages.len() - 1
            });
            stages[at].secs += span.stage.secs;
            stages[at].steps.extend(span.stage.steps);
            stages[at].of = stages[at].of.max(span.stage.of);
        }
        let steps: Vec<String> = stages.iter().filter(|stage| stage.of > 1).map(|stage| format!("{} {}", stage.name, stage.of)).collect();
        let outputs = run["output"].as_array().into_iter().flatten();
        let sizes: Vec<String> = outputs.filter_map(|output| Some(format!("{} × {}", output["width"].as_u64()?, output["height"].as_u64()?))).collect();
        let mut of = BTreeMap::from([("the function", run["target"].as_str()?.split('@').next()?.to_owned())]);
        of.extend(run["gpu"].as_str().map(|gpu| ("the GPU", gpu.to_owned())));
        of.extend(run["gpu_width"].as_u64().map(|gpus| ("how many GPUs", gpus.to_string())));
        of.extend((!steps.is_empty()).then(|| ("the number of steps", steps.join(", "))));
        of.extend((!sizes.is_empty()).then(|| ("the picture's size", sizes.join(", "))));
        Some(Self { of, waited: ((started - created) / 1000.0).max(0.0), downloaded, machine: run["machine"].as_str().map(str::to_owned), at: started..started + ran * 1000.0, looks_first: lead > QUICK_S, empty_card: None, stages, ran })
    }

    fn stage(&self, name: &str) -> Option<&Stage> {
        self.stages.iter().find(|stage| stage.name == name)
    }

    /// Without what it loaded and downloaded.
    fn work(&self) -> f64 {
        self.ran - [LOADING, DOWNLOADING].iter().filter_map(|name| self.stage(name)).map(|stage| stage.secs).sum::<f64>()
    }
}

/// What a run had in place when it began.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Warmth {
    LooksFirst,
    Unknown,
    /// Another run given for its side ran before it, the same function on the same machine.
    Warm,
}

/// The runs of one program, of those it was given only the warmest.
struct Side {
    runs: Vec<Took>,
    warmth: Warmth,
    left_out: usize,
}

impl Side {
    fn read(cozy_bin: &Path, runs: &[PathBuf]) -> Result<Self> {
        let runs = runs.iter().map(|run| Took::read(cozy_bin, run)).collect::<Result<Vec<_>>>()?;
        Ok(Self::of(runs))
    }

    fn of(runs: Vec<Took>) -> Self {
        let follows = |run: &Took| runs.iter().any(|other| other.machine == run.machine && other.of.get("the function") == run.of.get("the function") && other.at.end <= run.at.start);
        let warmth: Vec<Warmth> = runs
            .iter()
            .map(|run| {
                // Its machine can have been restarted since the one before it.
                if follows(run) && !run.empty_card.unwrap_or(run.looks_first) {
                    Warmth::Warm
                } else if run.looks_first {
                    Warmth::LooksFirst
                } else {
                    Warmth::Unknown
                }
            })
            .collect();
        let (all, warmest) = (runs.len(), warmth.iter().copied().max().unwrap_or(Warmth::Unknown));
        let runs: Vec<Took> = runs.into_iter().zip(warmth).filter(|(_, warmth)| *warmth == warmest).map(|(run, _)| run).collect();
        Self { left_out: all - runs.len(), warmth: warmest, runs }
    }

    fn said(&self) -> String {
        let how = match self.warmth {
            Warmth::LooksFirst => "not warm by the look of it",
            Warmth::Unknown => "not known to be warm",
            Warmth::Warm => "warm",
        };
        format!("{} {}, {how}", self.runs.len(), if self.runs.len() == 1 { "run" } else { "runs" })
    }

    fn each(&self, of: impl Fn(&Took) -> Option<f64>) -> Vec<f64> {
        self.runs.iter().filter_map(of).collect()
    }

    /// What its runs were, where all that say it say the same.
    fn was(&self, what: &str) -> Option<Vec<&String>> {
        let mut said: Vec<&String> = self.runs.iter().filter_map(|run| run.of.get(what)).collect();
        said.sort();
        said.dedup();
        (!said.is_empty()).then_some(said)
    }
}

/// How much a time may be off before it says something.
#[derive(Clone, Copy)]
enum Judged {
    Never,
    /// Only from [`ENOUGH`] warm runs a side, as a model may be read in again there: the first stage, the first step, the whole.
    Often,
    /// Not where a first run reads its models in.
    Work,
    /// Also in a first run: the steps after its first.
    Steps,
}

struct Row {
    name: String,
    before: Vec<f64>,
    after: Vec<f64>,
    judged: Judged,
}

fn median(of: &[f64]) -> Option<f64> {
    let mut all = of.to_vec();
    all.sort_by(f64::total_cmp);
    let half = all.len() / 2;
    let upper = *all.get(half)?;
    Some(if all.len() % 2 == 0 { (all[half - 1] + upper) / 2.0 } else { upper })
}

impl Row {
    /// Whether `after` is clearly slower (`Some(true)`) or faster than `before`.
    fn verdict(&self, before: &Side, after: &Side) -> Option<bool> {
        let (was, is) = (median(&self.before)?, median(&self.after)?);
        let (less, by, slower) = (was.min(is), (is - was).abs(), is > was);
        let (longer, shorter) = if slower { (after, before) } else { (before, after) };
        let enough = self.before.len().min(self.after.len()) >= ENOUGH && before.warmth.min(after.warmth) == Warmth::Warm;
        let clear = match self.judged {
            Judged::Never => false,
            Judged::Often if !enough => false,
            // The models it read in may be all that made it longer.
            Judged::Work if longer.warmth < shorter.warmth => false,
            Judged::Work if longer.warmth == Warmth::LooksFirst => by > less * 0.25 + 3.0,
            Judged::Work if longer.warmth == Warmth::Unknown => by > less * 0.25 + 1.5,
            _ if enough => by > less * 0.05 && by > 0.3,
            _ => by > less * 0.1 + 0.5,
        };
        clear.then_some(slower)
    }
}

fn rows(before: &Side, after: &Side) -> Vec<Row> {
    let mut names: Vec<&str> = vec![];
    for stage in before.runs.iter().chain(&after.runs).flat_map(|run| &run.stages) {
        if !names.contains(&stage.name.as_str()) {
            names.push(&stage.name);
        }
    }
    names.sort_by_key(|name| *name == "saving the outputs");
    let first: Vec<&str> = before.runs.iter().chain(&after.runs).filter_map(|run| run.stages.iter().find(|stage| ![LOADING, DOWNLOADING].contains(&stage.name.as_str()))).map(|stage| stage.name.as_str()).collect();
    let row = |name: &str, judged: Judged, of: &dyn Fn(&Took) -> Option<f64>| Row { name: name.to_owned(), before: before.each(of), after: after.each(of), judged };
    let mut rows = vec![
        row("before its start", Judged::Never, &|run| Some(run.waited)),
        row("  of it a download", Judged::Never, &|run| run.downloaded),
    ];
    for name in names {
        let judged = if [LOADING, DOWNLOADING].contains(&name) { Judged::Never } else if first.contains(&name) { Judged::Often } else { Judged::Work };
        rows.push(row(name, judged, &|run| Some(run.stage(name).map_or(0.0, |stage| stage.secs))));
        let steps = |side: &Side| side.runs.iter().find_map(|run| run.stage(name)?.all_steps()).map(<[f64]>::len);
        if let (Some(was), Some(is)) = (steps(before), steps(after)) {
            rows.push(row("  its first step", Judged::Often, &|run| run.stage(name)?.all_steps()?.first().copied()));
            let more = match (was - 1, is - 1) {
                (was, is) if was != is => format!("  its {was} and {is} more steps"),
                (1, _) => "  its second step".to_owned(),
                (more, _) => format!("  its {more} more steps"),
            };
            rows.push(row(&more, Judged::Steps, &|run| Some(run.stage(name)?.all_steps()?[1..].iter().sum())));
        }
    }
    rows.push(row("the run without loading", Judged::Often, &|run| Some(run.work())));
    rows.push(row("from request to end", Judged::Never, &|run| Some(run.waited + run.ran)));
    rows
}

/// The stages of the runs in `before` beside those in `after`, in words.
pub fn compare_stages(cozy_bin: &Path, before: &[PathBuf], after: &[PathBuf]) -> Result<String> {
    Ok(said(&Side::read(cozy_bin, before)?, &Side::read(cozy_bin, after)?))
}

fn said(before: &Side, after: &Side) -> String {
    let mut out = String::new();
    let what = |side: &Side, what: &str| side.was(what).map(|said| said.into_iter().cloned().collect::<Vec<_>>().join(" and ")).unwrap_or_default();
    let _ = writeln!(out, "{} on {}\nbefore: {}; after: {}\n", what(before, "the function"), what(before, "the GPU"), before.said(), after.said());
    let kinds: std::collections::BTreeSet<&str> = before.runs.iter().chain(&after.runs).flat_map(|run| run.of.keys().copied()).collect();
    let differ: Vec<&str> = kinds.into_iter().filter(|kind| matches!((before.was(kind), after.was(kind)), (Some(was), Some(is)) if was != is || was.len() > 1)).collect();
    let secs = |secs: Option<f64>| secs.map_or_else(|| "-".to_owned(), |secs| if secs < 9.995 { format!("{secs:.2} s") } else { format!("{secs:.1} s") });
    let (mut slower, mut faster) = (vec![], vec![]);
    let _ = writeln!(out, "{:<32}{:>10}{:>10}{:>20}", "", "before", "after", "difference");
    let mut of = String::new();
    for row in rows(before, after) {
        let (was, is) = (median(&row.before), median(&row.after));
        let by = match (was, is) {
            (Some(was), Some(is)) if was > 0.1 => format!("{:+.2} s {:+5.0} %", is - was, (is / was - 1.0) * 100.0),
            (Some(was), Some(is)) => format!("{:+.2} s        ", is - was),
            _ => String::new(),
        };
        let verdict = row.verdict(before, after).filter(|_| differ.is_empty());
        let mark = verdict.map_or("", |slower| if slower { "  slower" } else { "  faster" });
        let _ = writeln!(out, "{}", format!("{:<32}{:>10}{:>10}{by:>20}{mark}", row.name, secs(was), secs(is)).trim_end());
        let name = match row.name.strip_prefix("  ") {
            Some(part) => format!("{of} ({part})"),
            None => row.name.clone(),
        };
        if !row.name.starts_with("  ") {
            of = row.name;
        }
        match verdict {
            Some(true) => slower.push(name),
            Some(false) => faster.push(name),
            None => {}
        }
    }
    out.push('\n');
    if !differ.is_empty() {
        let _ = writeln!(out, "No verdict: the runs differ in {}.", differ.join(", "));
        return out;
    }
    for (word, names) in [("Slower", &slower), ("Faster", &faster)] {
        if !names.is_empty() {
            let _ = writeln!(out, "{word}: {}.", names.join(", "));
        }
    }
    if slower.is_empty() && faster.is_empty() {
        let _ = writeln!(out, "No stage is clearly slower or faster.");
    }
    if before.was("what was asked").is_none() || after.was("what was asked").is_none() {
        out.push_str("Printed lines don't say what was asked, nor a limit on the card's power or memory. This holds only if they were the same.\n");
    }
    let left_out = before.left_out + after.left_out;
    if left_out > 0 {
        let _ = writeln!(out, "Left out: {left_out} that may have had models to load.");
    }
    let unjudged = "and not the first stage, the first step or the whole, where a model may have been read in again";
    let more = format!("For more give as many runs on one side as on the other: two, or {} for 5 % and under a memory limit, where the second isn't settled yet.", ENOUGH + 1);
    if before.warmth.min(after.warmth) < Warmth::Warm {
        let _ = writeln!(out, "A run is warm if another one given for its side ran before it on its machine. Without that a stage is judged beyond 25 % and 1.5 s (3 s if it looks like a first run), the steps after the first beyond 10 % and 0.5 s, no longer time on the side that's less warm, {unjudged}. {more}");
    } else if before.runs.len().min(after.runs.len()) < ENOUGH {
        let _ = writeln!(out, "With fewer than {ENOUGH} warm runs a side only differences beyond 10 % and half a second are judged, {unjudged}. {more}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// What `cozy run --json` prints of a run: requested at 0, started and ended at those seconds, in each stage from its second on.
    fn printed(gpu: &str, started: f64, ended: f64, stages: &[(f64, &str)], steps: &[(&str, &[f64])]) -> String {
        printed_at(0.0, gpu, started, ended, stages, steps)
    }

    fn printed_at(hour: f64, gpu: &str, started: f64, ended: f64, stages: &[(f64, &str)], steps: &[(&str, &[f64])]) -> String {
        let at = |secs: f64| 1_798_318_674_000.0 + ((hour * 3600.0 + secs) * 1000.0).round();
        let mut lines = vec!["  sending to takane".to_owned()];
        lines.extend(stages.iter().map(|(from, stage)| json!({"type": "run.log", "level": "stage", "at_ms": at(*from), "text": stage}).to_string()));
        for (stage, took) in steps {
            // Each step is said several times.
            lines.extend(took.iter().enumerate().flat_map(|(nth, secs)| {
                vec![json!({"type": "run.progress", "progress": {"stage": stage, "completed": nth + 1, "total": took.len(), "step_ms": secs * 1000.0, "at_ms": nth}}).to_string(); 2]
            }));
        }
        let run = json!({"target": "_/flux.3-klein/upscale@0.30.0-dev", "gpu": gpu, "machine": "takane", "created_at_ms": at(0.0), "started_at_ms": at(started), "execution_ms": (ended - started) * 1000.0,
            "output": [{"width": 1760, "height": 2368}]});
        lines.push(json!({"type": "run.completed", "run": run}).to_string());
        lines.join("\n")
    }

    fn side(runs: &[String]) -> Side {
        Side::of(runs.iter().map(|run| Took::of_events(run).unwrap()).collect())
    }

    /// Of Klein's upscale of 26 December: the first run had to wait 26 s for a download and loaded its models, the second had them.
    #[test]
    fn a_slower_decoder_shows_and_a_download_is_told_apart() {
        let before = [printed("RTX PRO 4500", 29.7, 39.24, &[(2.3, "preparing"), (3.62, "waiting for flux-3-klein and its text encoder to download"), (22.63, "waiting for flux-3-klein to download"),
            (3.62, "waiting for flux-3-klein and its text encoder to download"), (29.82, "preparing the plan for _/flux.3-klein"), (30.61, "loading flux-3-klein (11.0GB) on GPU 0"), (31.05, "encoding prompt"),
            (34.45, "denoising"), (37.6, "decoding"), (39.17, "saving the outputs")], &[])];
        let after = [printed("RTX PRO 4500", 0.61, 22.44, &[(0.65, "loading flux-3-klein (11.0GB) on GPU 0"), (0.89, "encoding prompt"), (3.74, "denoising"), (17.9, "decoding"), (22.42, "encoding the outputs")], &[])];
        let (before, after) = (side(&before), side(&after));
        assert!((before.runs[0].downloaded.unwrap() - 26.08).abs() < 0.01, "{:?}", before.runs[0]);
        assert_eq!((before.warmth, after.warmth, after.runs[0].downloaded), (Warmth::LooksFirst, Warmth::Unknown, Some(0.0)));
        let said = said(&before, &after);
        assert!(said.contains("Slower: denoising, decoding.") && !said.contains("Faster:"), "{said}");
    }

    /// H3 on one machine with one program, its first run after each start: the text encoder took 3.8 and 9.9 s, the decoder 11.8 and 9.7 s,
    /// and on another card two pictures 2.3 and 5.0 s.
    #[test]
    fn what_first_runs_differ_in_is_no_verdict() {
        let first = |hour: f64, prompt: f64, pictures: f64, decoder: f64| {
            let (steps, a, b, c) = ([20.1, 6.9, 6.9, 6.9], 3.5 + prompt, 3.5 + prompt + pictures, 3.5 + prompt + pictures + 68.0);
            printed_at(hour, "RTX 5090", 0.0, c + decoder, &[(0.1, "loading minimax-h3 (61.3GB) on GPU 0"), (3.5, "encoding prompt"), (a, "encoding reference images"), (b, "denoising"), (c, "decoding")], &[("denoising", &steps)])
        };
        let (before, after) = (side(&[first(0.0, 3.8, 2.3, 11.8)]), side(&[first(1.0, 9.9, 5.0, 9.7)]));
        let text = said(&before, &after);
        assert!(text.contains("No stage is clearly slower or faster.") && text.contains("its 3 more steps"), "{text}");
        // Two programs tried in turn, their machine restarted for each: the second runs are first runs too.
        let (twice, others) = ([0.0, 2.0].map(|hour| first(hour, 3.8, 2.3, 11.8)), [1.0, 3.0].map(|hour| first(hour, 9.9, 5.0, 9.7)));
        let text = said(&side(&twice), &side(&others));
        assert!(text.contains("No stage is clearly slower or faster.") && text.contains("before: 2 runs, not warm by the look of it"), "{text}");
        // A decoder that takes half as long again shows even so.
        let text = said(&before, &side(&[first(1.0, 3.8, 2.3, 18.8)]));
        assert!(text.contains("Slower: decoding."), "{text}");
    }

    /// Logs of H3 at 15 s on 26 December: 624.0 against 626.2 s from one run a side. The first says "denoising" twice.
    #[test]
    fn a_stage_said_twice_and_a_step_that_isnt_said_are_no_difference() {
        let steps = [91.6, 90.9, 91.0, 91.0, 50.3, 50.1, 50.0, 50.0];
        let h3 = |stages: &[(f64, &str)], steps: &[f64], ended: f64| side(&[printed("RTX PRO 4500", 0.0, ended, stages, &[("denoising", steps)])]);
        let before = h3(&[(0.2, "encoding prompt"), (4.0, "denoising"), (568.9, "decoding"), (518.9, "denoising")], &steps, 623.5);
        assert_eq!(before.runs[0].stage("denoising").unwrap().steps, steps);
        assert!((before.runs[0].stage("denoising").unwrap().secs - 564.9).abs() < 0.01);
        let after = h3(&[(0.2, "encoding prompt"), (4.0, "denoising"), (570.7, "decoding")], &steps, 625.5);
        let text = said(&before, &after);
        assert!(text.contains("No stage is clearly slower or faster.") && text.contains("its 7 more steps"), "{text}");

        let text = said(&before, &h3(&[(0.2, "encoding prompt"), (4.0, "denoising"), (570.7, "decoding")], &[50.0; 30], 625.5));
        assert!(text.contains("  its 7 and 29 more steps") && text.contains("No verdict: the runs differ in the number of steps."), "{text}");

        let mut lacks = printed("RTX PRO 4500", 0.0, 625.5, &[(0.2, "encoding prompt"), (4.0, "denoising"), (570.7, "decoding")], &[("denoising", &steps)]);
        lacks = lacks.lines().filter(|line| !line.contains(r#""completed":3,"#)).collect::<Vec<_>>().join("\n");
        let text = said(&before, &side(&[lacks]));
        assert!(text.contains("No stage is clearly slower or faster.") && !text.contains("more steps"), "{text}");
    }

    /// H3 on a warm RTX 5090: 0.15 s for a prompt it has just had, 3.5 s for a new one, as its text encoder is read in again.
    #[test]
    fn a_text_encoder_read_in_again_is_no_slowness() {
        let after_prompt = |prompt: f64| side(&[printed("RTX 5090", 0.0, 60.2 + prompt, &[(0.2, "encoding prompt"), (0.2 + prompt, "denoising"), (52.2 + prompt, "decoding")], &[])]);
        let text = said(&after_prompt(0.15), &after_prompt(3.5));
        assert!(text.contains("No stage is clearly slower or faster."), "{text}");
    }

    #[test]
    fn three_warm_runs_a_side_show_a_small_difference() {
        let warm = |hour: f64, sampling: f64| printed_at(hour, "RTX 4090", 0.0, 1.1 + sampling + 1.1, &[(0.05, "encoding prompt (qwen)"), (1.1, "sampling"), (1.1 + sampling, "decoding")], &[]);
        let four = |by: f64| side(&[warm(0.0, 40.0), warm(1.0, 23.9 + by), warm(2.0, 24.0 + by), warm(3.0, 23.8 + by)]);
        let before = four(0.0);
        assert_eq!((before.runs.len(), before.left_out, before.warmth), (3, 1, Warmth::Warm));
        assert!(said(&before, &four(0.2)).contains("No stage is clearly slower or faster."));
        assert!(said(&before, &four(1.6)).contains("Slower: sampling, the run without loading."));
        // One run a side can't tell that.
        assert!(said(&side(&[warm(0.0, 23.9)]), &side(&[warm(0.0, 25.5)])).contains("No stage is clearly"));
        let other = side(&[printed("RTX 5090", 0.0, 15.0, &[(0.05, "encoding prompt"), (1.1, "sampling"), (14.0, "decoding")], &[])]);
        assert!(said(&before, &other).contains("No verdict: the runs differ in the GPU."));
    }

    /// Klein on a card that was full of another model: it was in its first stage at once, and loaded its own in the second.
    #[test]
    fn a_run_nothing_ran_before_is_never_slower_than_a_warm_one() {
        let klein = |hour: f64, denoising: f64| printed_at(hour, "RTX 4090", 0.0, 1.2 + denoising, &[(0.03, "encoding prompt"), (0.1, "denoising"), (0.1 + denoising, "sampling")], &[]);
        let before = side(&[klein(0.0, 4.0), klein(1.0, 0.16)]);
        assert_eq!((before.warmth, before.runs.len()), (Warmth::Warm, 1));
        let after = side(&[klein(5.0, 6.2)]);
        assert_eq!(after.warmth, Warmth::Unknown);
        let text = said(&before, &after);
        assert!(text.contains("No stage is clearly slower or faster.") && text.contains("after: 1 run, not known to be warm"), "{text}");
        // Loading can't be what makes a warm run the longer one.
        assert!(said(&side(&[klein(5.0, 0.16)]), &side(&[klein(0.0, 6.2), klein(1.0, 6.2)])).contains("Slower: denoising."));
    }

    #[test]
    fn a_stage_that_only_one_side_has_counts() {
        let before = side(&[printed("RTX 4090", 0.0, 30.0, &[(0.05, "encoding prompt"), (1.0, "denoising"), (29.0, "decoding")], &[])]);
        let after = side(&[printed("RTX 4090", 0.0, 50.0, &[(0.05, "encoding prompt"), (1.0, "denoising"), (29.0, "decoding"), (30.0, "sharpening")], &[])]);
        assert!(said(&before, &after).contains("Slower: sharpening."));
        assert!(said(&after, &before).contains("Faster: sharpening."));
    }

    /// `cozy` here is a script that knows two runs.
    #[test]
    fn a_run_is_read_by_its_name() {
        let dir = tempfile::tempdir().unwrap();
        for (name, decoding) in [("SE-5", 1_100), ("SE-6", 9_100)] {
            let stage = |from: u64, took: u64| json!({"started_unix_ms": 1_000 + from, "total_ms": took});
            let run = json!({"target": "_/flux.3-klein/image@0.30.0-dev", "created_at_ms": 900, "started_at_ms": 1_000, "execution_ms": 1_100 + decoding, "request": {"input": {"prompt": "a heron"}},
                "measurements": {"attribution": {"stages": {"encoding prompt": stage(100, 1_000), "decoding": stage(1_100, decoding)}, "steps": {}}}});
            fs::write(dir.path().join(name), run.to_string()).unwrap();
        }
        // Of a run that didn't complete it prints the record all the same, and ends with 1.
        let canceled = json!({"status": "canceled", "reason": {"code": "canceled", "message": "Stopped by its owner."}, "request": {"input": {"prompt": "a heron"}}});
        fs::write(dir.path().join("canceled"), canceled.to_string()).unwrap();
        let script = format!("#!/bin/sh\ncd '{}'; [ \"$3\" = SE-8 ] && cat canceled && exit 1\n[ \"$1 $2 $4 $5\" = 'run show --full --json' ] && cat \"$3\" 2>/dev/null && exit\necho '{{\"error\": {{\"code\": \"run_not_found\", \"message\": \"No run is called that.\"}}}}'; exit 4\n", dir.path().display());
        fs::write(dir.path().join("cozy.sh"), script).unwrap();
        let cozy = dir.path().join("cozy");
        // `install` writes it, so no process forked here meanwhile holds it open.
        assert!(std::process::Command::new("install").args(["-m", "755"]).arg(dir.path().join("cozy.sh")).arg(&cozy).status().unwrap().success());

        let compare = |before: PathBuf, after: &str| compare_stages(&cozy, &[before], &[after.into()]);
        let text = compare("SE-5".into(), "SE-6").unwrap();
        assert!(text.contains("Slower: decoding.") && !text.contains("Printed lines") && !text.contains("heron"), "{text}");
        // A file beside a name.
        assert!(compare(dir.path().join("SE-5"), "SE-6").unwrap().contains("Slower: decoding."));
        let missing = compare("SE-5".into(), "SE-7").unwrap_err().to_string();
        assert!(missing.ends_with("cozy run show SE-7: No run is called that."), "{missing}");
        let canceled = compare("SE-5".into(), "SE-8").unwrap_err().to_string();
        assert!(canceled.ends_with("cozy run show SE-8: canceled: Stopped by its owner."), "{canceled}");
    }

    /// The record has the same as the lines, and also what was asked and the card's power limit.
    #[test]
    fn a_runs_record_reads_like_its_lines() {
        let record = |watts: u64, seed: u64| {
            let stage = |from: u64, took: u64| json!({"started_unix_ms": 1_000 + from, "total_ms": took});
            json!({"target": "_/flux.3-klein/image@0.30.0-dev", "gpu": "RTX 4090", "created_at_ms": 900, "started_at_ms": 1_000, "execution_ms": 6_200,
                "request": {"input": {"prompt": "a heron", "seed": seed}},
                "measurements": {"weights": {"needs": 0}, "memory": {"driver": [{"power_limit_w": watts}]}, "attribution": {
                    "stages": {"decoding": stage(5_100, 1_100), "encoding prompt": stage(100, 1_000), "sampling": stage(1_100, 4_000)},
                    "steps": {"sampling": {"count": 3, "series": [[3_100, 1_000.0], [4_600, 1_500.0], [6_100, 1_500.0]]}}}}})
        };
        let took = Took::of_record(&record(450, 1)).unwrap();
        assert_eq!(took.stages.iter().map(|stage| (stage.name.as_str(), stage.secs)).collect::<Vec<_>>(), [(LOADING, 0.1), ("encoding prompt", 1.0), ("sampling", 4.0), ("decoding", 1.1)]);
        assert_eq!((took.looks_first, took.stage("sampling").unwrap().steps.clone(), took.downloaded), (false, vec![1.0, 1.5, 1.5], Some(0.0)));
        for (held, empty) in [(1.0e9, true), (20.4e9, false)] {
            let mut run = record(450, 1);
            run["measurements"]["memory"]["driver"][0]["before_bytes"] = json!(held);
            let took = Took::of_record(&run).unwrap();
            assert_eq!((took.empty_card, took.looks_first), (Some(empty), empty));
        }
        let one = |watts, seed| Side::of(vec![Took::of_record(&record(watts, seed)).unwrap()]);
        let text = said(&one(450, 1), &one(450, 2));
        assert!(text.contains("No stage is clearly") && !text.contains("Printed lines"), "{text}");
        assert!(said(&one(450, 1), &one(350, 1)).contains("No verdict: the runs differ in the card's power limit."));
    }
}
