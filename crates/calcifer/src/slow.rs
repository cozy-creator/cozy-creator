//! A run far slower than its function is known to take on its card and lane says so, naming the likely cause (cl-913). What it's
//! known to take, its bar: this machine's runs of it, else runs on other machines of its card, else its release's benchmarks (cl-1024:
//! of its card, else another's scaled to it as their benchmarks compare; local code's: its source's, cl-1161); at its lane and size (megapixels and steps as its time left reads them, and frames, tokens and media
//! duration asked), never from a run itself slow or slowed (a GPU held back for heat or a host's power limit, a Runtime without its
//! kernels). A run whose bar has stages is timed from its first one, so what comes before is no slowness, and what a run spends downloading weights is never counted. Loading a model is: it's in the stages, and the runs of a bar mostly loaded theirs too (`counts`). Far is 1.4× the bar and 20 s more: said once, as soon as its
//! time so far is and a cause is known (`tick`), else at its end with what its record measured.
use ::api::{
    calcifer::{EtaBasis, Kind, Status, Warning},
    machine as v1,
};
use serde_json::{Map, Value};

use crate::{Calcifer, RunId, eta, lock, project::fit, store::{self, RunJournal}};

const SLOW_RUN: &str = "slow_run";
const SLOWER: f64 = 1.4;
const LONGER_MS: f64 = 20_000.0;
/// A GPU busy this long in a call, held back for heat or at its host's power limit more than this share of it, was slowed
/// (`platform::gpu`'s `LOADED_MS`, `HOT_SHARE`).
const LOADED_MS: u64 = 20_000;
const HOT: f32 = 0.5;
/// What a run says that makes it no bar for others, and that its box says.
const SLOWED: [&str; 3] = [SLOW_RUN, "gpu_throttled", "runtime_without_kernels"];
/// What a run says whose result this computer's disk refused.
pub(crate) const UNSTORED: &str = "output_unstored";
pub(crate) const ON_BOX: [&str; 4] = [SLOW_RUN, "gpu_throttled", "runtime_without_kernels", UNSTORED];

/// What a run of its function is known to take on its card and lane.
#[derive(Clone, Debug)]
pub(crate) struct Bar {
    total_ms: f64,
    /// Of `total_ms`, before its first stage; none: its runs have no stages of their own (an orchestrator's).
    lead_ms: Option<f64>,
    /// Its stages' names: a run timed from its first stage is timed from entering one.
    stages: Vec<String>,
    /// The GPUs its runs ran on, the most of them.
    width: u32,
    /// What it stands on, in words.
    basis: String,
    /// What its runs asked beyond megapixels and steps, each unit's median.
    extent: Extent,
}

impl Bar {
    /// What it allows a run asking `extent`, timed from its first stage (`staged`), else from its start: what follows its load
    /// scales with what is asked.
    fn ms(&self, staged: bool, extent: &Extent) -> f64 {
        let scale = extent.ratio(&self.extent);
        match (staged, self.lead_ms) {
            (true, Some(lead)) => (self.total_ms - lead) * scale,
            (false, Some(lead)) => lead + (self.total_ms - lead) * scale,
            (_, None) => self.total_ms * scale,
        }
    }
}

/// What a run asks beyond megapixels and steps, as its input says: `frames`, `tokens`, and its media's seconds (every `duration`
/// in it, summed: a shot's beats).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Extent {
    frames: Option<f64>,
    tokens: Option<f64>,
    duration: Option<f64>,
}

impl Extent {
    fn of(input: &Map<String, Value>) -> Self {
        fn durations(value: &Value) -> f64 {
            match value {
                Value::Object(map) => map.iter().map(|(key, value)| match (key.as_str(), value.as_f64()) {
                    ("duration", Some(seconds)) => seconds.max(0.0),
                    _ => durations(value),
                }).sum(),
                Value::Array(items) => items.iter().map(durations).sum(),
                _ => 0.0,
            }
        }
        let number = |key: &str| input.get(key).and_then(Value::as_f64).filter(|n| *n > 0.0);
        let duration = durations(&Value::Object(input.clone()));
        Extent { frames: number("frames"), tokens: number("tokens"), duration: (duration > 0.0).then_some(duration) }
    }

    /// Each unit's median of `extents`.
    fn median(extents: &[Extent]) -> Self {
        let of = |pick: fn(&Extent) -> Option<f64>| {
            let mut values: Vec<f64> = extents.iter().filter_map(pick).collect();
            values.sort_by(f64::total_cmp);
            values.get(values.len() / 2).copied()
        };
        Extent { frames: of(|e| e.frames), tokens: of(|e| e.tokens), duration: of(|e| e.duration) }
    }

    /// How much more it asks than `other`: the product of each unit both know.
    fn ratio(&self, other: &Extent) -> f64 {
        [(self.frames, other.frames), (self.tokens, other.tokens), (self.duration, other.duration)]
            .into_iter()
            .filter_map(|(a, b)| Some(a? / b.filter(|b| *b > 0.0)?))
            .product()
    }
}

/// What a run spent downloading weights at or after `from_ms`, on its machine's clock: each `downloading …` or `saving …` stage it
/// entered (`entered`, each name's first), up to the next it entered, else `to_ms`. A first run on a fresh machine is no slower for it.
fn downloading_ms(entered: &[(String, i64)], from_ms: i64, to_ms: i64) -> f64 {
    let mut entered: Vec<&(String, i64)> = entered.iter().collect();
    entered.sort_by_key(|(_, at)| *at);
    let fetching = |stage: &str| (stage.starts_with("downloading ") || stage.starts_with("saving ")) && stage != crate::outputs::ARRIVING;
    (entered.iter().enumerate())
        .filter(|(_, (stage, at))| *at >= from_ms && fetching(stage))
        .map(|(i, (_, at))| (entered.get(i + 1).map_or(to_ms, |(_, next)| *next).min(to_ms) - at).max(0) as f64)
        .sum()
}

/// Whether an ended run's phases count here: its record says how its kernels ran. A warm run's says nothing of them, nor does one's that
/// only calls others. Beside those, a run that loads its models anew would look slow, as the load is in its stages (cl-1828).
fn counts(outcome: &v1::Outcome) -> bool {
    let measured: Option<Value> = outcome.measurements.as_ref().and_then(|own| serde_json::from_str(own.get()).ok());
    measured.is_some_and(|own| own.get("execution").is_none_or(|execution| !execution.is_null()))
}

/// How many times its bar `took_ms` is, when far past it.
fn far(took_ms: f64, bar_ms: f64) -> Option<f64> {
    (bar_ms > 0.0 && took_ms > SLOWER * bar_ms && took_ms - bar_ms > LONGER_MS).then(|| took_ms / bar_ms)
}

fn input(row: &store::RunRow) -> Map<String, Value> {
    row.spec.payload.as_ref().and_then(|payload| serde_json::from_str(payload.get()).ok()).unwrap_or_default()
}

fn minutes(ms: f64) -> String {
    ::api::calcifer::clock(ms as i64)
}

impl Calcifer {
    /// `row`'s bar on `machine`, from what ran before it. None: nothing like it ran, or it is no call.
    pub(crate) fn bar(&self, row: &store::RunRow, machine: &str) -> Option<Bar> {
        if row.kind != Kind::Call {
            return None;
        }
        let base = row.target.split('@').next()?;
        let filter = store::RunFilter { status: Some(Status::Completed), target: Some(base.to_owned()), limit: 60, ..Default::default() };
        let (rows, ..) = self.row_store(row).and_then(|store| store.runs(&filter)).ok()?;
        let asked = eta::Asked::of(&row.spec);
        let (like, extents): (Vec<eta::Took>, Vec<Extent>) = (rows.iter())
            .filter(|other| other.id != row.id && other.target.split('@').next() == Some(base) && other.spec.lane == row.spec.lane)
            .filter(|other| !other.warnings.iter().any(|warning| SLOWED.contains(&warning.code.as_str())))
            .filter(|other| asked.as_much(&eta::Asked::of(&other.spec)))
            .filter_map(|other| {
                let outcome = other.outcome.as_ref().filter(|outcome| counts(outcome))?;
                let took = eta::Took::of(other.machine.as_deref()?, other.started_at_ms?, outcome, None)?;
                Some((took, Extent::of(&input(other))))
            })
            .unzip();
        let extent_of = |pick: &dyn Fn(&eta::Took) -> bool| Extent::median(&like.iter().zip(&extents).filter(|(took, _)| pick(took)).map(|(_, extent)| *extent).collect::<Vec<_>>());
        let gpu = self.gpu_of(machine);
        let card = fit::card(&gpu);
        // This machine's, else its card's on other machines.
        if let Some(prior) = eta::Prior::of(&like, machine, &gpu, None) {
            let (basis, of, extent): (String, Vec<&eta::Took>, Extent) = match prior.basis {
                EtaBasis::Machine => (format!("{machine}'s last {} runs", prior.runs), like.iter().filter(|took| took.machine == machine).collect(), extent_of(&|took| took.machine == machine)),
                _ => (format!("{} runs on other {card} machines", prior.runs), like.iter().filter(|took| took.gpu == gpu).collect(), extent_of(&|took| took.gpu == gpu)),
            };
            return Some(Self::barred(prior, &of, basis, 1.0, extent));
        }
        // Its release's benchmark (cl-1024): of its card, else another's scaled to it (estimated); at what it asks. Local code names no
        // release: its source's benchmarks, as placement's quotes take them (cl-1161).
        let machines = self.machines()?;
        let (references, whose) = (crate::placement::references(&machines.hubs, std::slice::from_ref(&row.target)), "its release's");
        let size = v1::JobSize::of(&Value::Object(asked.input.clone()));
        let warm_ms = references.time(&row.target, &gpu, &size, ::api::estimate::Runs { lane: &row.spec.lane, ..Default::default() })?.ms;
        // Timed from its start, load and all: a cold run is held to the cold time where the benchmark has one.
        let (total_ms, basis) = match references.measured(&row.target, &gpu, &size, ::api::estimate::Runs { lane: &row.spec.lane, ..Default::default() }) {
            Some((_, bench)) => (warm_ms * bench.cold_ms.map_or(1.0, |cold| cold as f64 / bench.warm_ms.max(1) as f64).max(1.0), format!("{whose} benchmark of an {card}")),
            None => (warm_ms, format!("an estimate from {whose} benchmarks on other cards, scaled to an {card}")),
        };
        Some(Bar { total_ms, lead_ms: None, stages: vec![], width: 1, basis, extent: Extent::of(&asked.input) })
    }

    fn barred(prior: eta::Prior, of: &[&eta::Took], basis: String, scale: f64, extent: Extent) -> Bar {
        let mut widths: Vec<u32> = of.iter().map(|took| took.width).collect();
        widths.sort_unstable();
        Bar {
            total_ms: prior.total_ms() * scale,
            lead_ms: (!prior.stages.is_empty()).then_some(prior.lead_ms * scale),
            stages: prior.stages.iter().map(|stage| stage.name.clone()).collect(),
            width: widths.get(widths.len() / 2).copied().unwrap_or(1),
            basis,
            extent,
        }
    }

    /// Its bar, worked out once as its machine is followed.
    pub(crate) fn set_bar(&self, row: &store::RunRow, machine: &str) {
        if lock(&self.live).get(&row.id).is_some_and(|live| live.barred) {
            return;
        }
        let bar = self.bar(row, machine);
        let mut live = lock(&self.live);
        let live = live.entry(row.id.clone()).or_default();
        (live.bar, live.barred) = (bar, true);
    }

    /// A stage it entered, on its machine's clock, each name's first: the first of its bar's starts its staged time.
    pub(crate) fn staged(&self, id: &RunId, stage: &str, at_ms: i64) {
        let mut live = lock(&self.live);
        let entered = &mut live.entry(id.clone()).or_default().entered;
        if entered.len() < 64 && !entered.iter().any(|(named, _)| named == stage) {
            entered.push((stage.to_owned(), at_ms));
        }
    }

    /// As it runs: far past its bar already, it says so now.
    pub(crate) fn slow_so_far(&self, id: &RunId) {
        let (bar, since, width, entered) = {
            let live = lock(&self.live);
            let Some(live) = live.get(id).filter(|live| !live.slow_said) else { return };
            let Some(bar) = live.bar.clone() else { return };
            let first = live.entered.iter().find(|(stage, _)| bar.stages.contains(stage)).map(|(_, at)| *at);
            (bar, first, live.width, live.entered.clone())
        };
        let Ok(Some(row)) = self.with_run_store(id.as_str(), |store| store.run(id.as_str())) else { return };
        let (staged, since) = match (bar.lead_ms, since, row.started_at_ms) {
            (Some(_), Some(since), _) => (true, since),
            (None, _, Some(started)) => (false, started),
            _ => return,
        };
        let now = store::now_ms();
        let took = (now - since) as f64 - downloading_ms(&entered, since, now);
        let allowed = bar.ms(staged, &Extent::of(&input(&row)));
        let Some(times) = far(took, allowed) else { return };
        // As it runs, only with a cause known: what its input doesn't say of its size, its end does.
        let machine = row.machine.clone().unwrap_or_default();
        let causes = self.causes(&row, &machine, None, width, &bar);
        if causes.is_empty() {
            return;
        }
        let message = format!(
            "Run {} has been running for {}, {times:.1}× the {} that {} usually takes here (based on {}){}",
            self.run_name(&row),
            minutes(took),
            minutes(allowed),
            row.target.split('@').next().unwrap_or_default(),
            bar.basis,
            likely(&causes)
        );
        self.say_slow(id, message, !crate::project::vault::nameable(&row.out_dir));
    }

    /// As it ends with `outcome`, before it settles (what lands of it carries its warnings): far past its bar, it says so with what
    /// its record measured.
    pub(crate) fn slow_at_end(&self, id: &RunId, outcome: &v1::Outcome) {
        if outcome.status != "succeeded" || lock(&self.live).get(id).is_some_and(|live| live.slow_said) {
            return;
        }
        let Some(bar) = lock(&self.live).get(id).and_then(|live| live.bar.clone()) else { return };
        let Ok(Some(row)) = self.with_run_store(id.as_str(), |store| store.run(id.as_str())) else { return };
        let (Some(machine), Some(started)) = (row.machine.clone(), row.started_at_ms) else { return };
        let took = counts(outcome).then(|| eta::Took::of(&machine, started, outcome, None)).flatten();
        let (staged, took_ms) = match (&took, bar.lead_ms) {
            (Some(took), Some(_)) if !took.stages.is_empty() => (true, took.total_ms() - took.lead_ms),
            _ => (false, outcome.execution_ms.saturating_sub(outcome.waited_ms) as f64),
        };
        // Less what it spent downloading weights in that time: timed from its first stage, what came before is out already.
        let entered = lock(&self.live).get(id).map(|live| live.entered.clone()).unwrap_or_default();
        let from = match (staged, &took) {
            (true, Some(took)) => entered.iter().filter(|(stage, _)| took.stages.iter().any(|own| own.name == *stage)).map(|(_, at)| *at).min().unwrap_or(i64::MIN),
            _ => i64::MIN,
        };
        let last = entered.iter().map(|(_, at)| *at).max().unwrap_or(i64::MIN);
        let took_ms = took_ms - downloading_ms(&entered, from, last);
        let allowed = bar.ms(staged, &Extent::of(&input(&row)));
        let Some(times) = far(took_ms, allowed) else { return };
        let width = lock(&self.live).get(id).map_or(0, |live| live.width);
        let causes = self.causes(&row, &machine, Some(outcome), width, &bar);
        let message = format!(
            "Run {} took {}, {times:.1}× the {} that {} usually takes here (based on {}){}",
            self.run_name(&row),
            minutes(took_ms),
            minutes(allowed),
            row.target.split('@').next().unwrap_or_default(),
            bar.basis,
            likely(&causes)
        );
        self.say_slow(id, message, !crate::project::vault::nameable(&row.out_dir));
    }

    /// Said on the run's own record; logged too unless it's an encrypted project's, whose runs no log outside it names (cl-1060).
    fn say_slow(&self, id: &RunId, message: String, private: bool) {
        if let Some(live) = lock(&self.live).get_mut(id) {
            live.slow_said = true;
        }
        if !private { tracing::warn!(run = %id, "{message}"); }
        let warning = Warning { code: SLOW_RUN.into(), message };
        match self.with_run_store(id.as_str(), |store| store.warn(id.as_str(), &warning)) {
            Ok(events) => self.publish(id, events),
            Err(error) if !private => tracing::warn!(run = %id, "{SLOW_RUN} not kept: {error}"),
            Err(error) => tracing::warn!("{SLOW_RUN} not kept: {error}"),
        }
    }

    /// What likely made `row` slow, by its own warnings, its machine's word now, and once it ended (`ended`) what its record
    /// measured: heat or a host's power limit, a Runtime without its kernels, kernels still building, another degree than its bar's.
    fn causes(&self, row: &store::RunRow, machine: &str, ended: Option<&v1::Outcome>, width: u32, bar: &Bar) -> Vec<String> {
        let mut causes: Vec<String> = vec![];
        let codes: Vec<&str> = row.warnings.iter().map(|warning| warning.code.as_str()).collect();
        let frame = self.machines().and_then(|machines| machines.frame(machine));
        // Each slowed GPU, its share, and the power limit and default it was held to (none: heat).
        let mut hot: Vec<(u32, f32, Option<(u64, u64)>)> = (frame.iter())
            .flat_map(|frame| frame.node.heat.iter().map(|hot| (hot.gpu, hot.share, (hot.power_limit_w > 0).then_some((hot.power_limit_w.into(), hot.power_default_w.into())))))
            .collect();
        let mut without = codes.contains(&"runtime_without_kernels");
        let mut degree = width;
        let mut building = 0u64;
        let mut compiled = 0usize;
        if let Some(outcome) = ended {
            // Its own measurements and its calls', which its log holds by now.
            let own: Option<Value> = outcome.measurements.as_ref().and_then(|measured| serde_json::from_str(measured.get()).ok());
            let calls = self.row_store(row).and_then(|store| store.detail(row)).map(|run| run.calls).unwrap_or_default();
            let measured: Vec<&Value> = own.iter().chain(calls.iter().filter_map(|call| call.measurements.as_ref())).collect();
            for measurements in measured {
                for gpu in measurements["memory"]["driver"].as_array().into_iter().flatten() {
                    let (index, loaded) = (gpu["gpu"].as_u64().unwrap_or(0) as u32, gpu["busy_ms"].as_u64().unwrap_or(0) >= LOADED_MS);
                    let share = |field: &str| gpu[field].as_f64().unwrap_or(0.0) as f32;
                    if loaded && share("heat_share") > HOT {
                        hot.push((index, share("heat_share"), None));
                    } else if loaded && share("capped_share") > HOT {
                        let watts = |field: &str| gpu[field].as_u64().unwrap_or(0);
                        hot.push((index, share("capped_share"), Some((watts("power_limit_w"), watts("power_default_w")))));
                    }
                }
                for observed in measurements["observations"].as_array().into_iter().flatten() {
                    match observed["name"].as_str().unwrap_or_default() {
                        "gemm.fallback" if observed.to_string().contains("carries no kernels") || observed.to_string().contains("kernels do not load") => without = true,
                        "attention.sol.calls" => building += observed["fields"]["dense_building"].as_u64().unwrap_or(0),
                        _ => {}
                    }
                }
                let execution = &measurements["execution"];
                degree = degree.max(execution["degree"].as_u64().unwrap_or(0) as u32);
                compiled += (execution["gpus"].as_array().into_iter().flatten())
                    .flat_map(|gpu| gpu["kernels"].as_array().into_iter().flatten())
                    .filter(|kernel| kernel["source"] == "compiled")
                    .count();
            }
        }
        hot.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.total_cmp(&a.1)));
        hot.dedup_by_key(|(gpu, ..)| *gpu);
        for (gpu, share, power) in hot {
            causes.push(match power {
                None => format!("GPU {gpu} slowed down from heat {:.0}% of the time", share * 100.0),
                Some((limit, default)) => format!("GPU {gpu} held to {limit} W of its {default} W by its host {:.0}% of the time", share * 100.0),
            });
        }
        if codes.contains(&"gpu_throttled") && causes.is_empty() {
            causes.push("a GPU slowed down from heat or a power limit its host set".into());
        }
        if without {
            causes.push(format!("{machine} ran without native GPU kernels"));
        }
        if building > 0 {
            causes.push(format!("Sol attention ran dense in {building} calls while its kernel was building"));
        }
        if compiled > 0 {
            causes.push(format!("{compiled} kernels compiled during the run"));
        }
        if degree > 0 && degree != bar.width {
            causes.push(format!("it ran on {degree} GPUs, but the runs it's compared with used {}", bar.width));
        }
        causes
    }
}

const NO_CAUSE: &str = "Cozy found no cause in its record.";

/// Whether a run's warning is shown to a person: not that it was slow for no known cause, which nobody can act on (cl-1828). Its record
/// keeps that all the same, so that no later run is held to it, and Calcifer's log says it.
pub(crate) fn told(warning: &Warning) -> bool {
    warning.code != SLOW_RUN || !warning.message.ends_with(NO_CAUSE)
}

fn likely(causes: &[String]) -> String {
    match causes {
        [] => format!(". {NO_CAUSE}"),
        causes => format!(". Likely cause: {}.", causes.join("; ")),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::api::follow_tests::accept_test_run;

    /// SeedVR2 on one photo three times: the next is compared with the first, which loaded its model, and not with the warm ones.
    #[tokio::test]
    async fn a_run_is_compared_with_those_that_loaded_their_model() {
        let dir = tempfile::tempdir().unwrap();
        let calcifer = Calcifer::open(dir.path()).unwrap();
        let store = calcifer.maintenance_store();
        for (byte, execution_ms, execution) in [(1, 9_734, json!({"degree": 1})), (2, 7_114, Value::Null), (3, 7_082, Value::Null)] {
            let id = accept_test_run(&calcifer, dir.path(), byte, &format!("k-{byte}"));
            let began = v1::RunState { id: id.to_string(), number: 1, state: "running".into(), started_at_ms: store::now_ms() as u64, ..Default::default() };
            store.accept(id.as_str(), "pod-test", &began).unwrap();
            let measurements = v1::Json::parse(&json!({ "execution": execution }).to_string()).ok();
            store.settle(id.as_str(), &v1::Outcome { status: "succeeded".into(), execution_ms, measurements, ..Default::default() }, 1).unwrap();
        }
        let next = accept_test_run(&calcifer, dir.path(), 4, "k-next");
        let bar = calcifer.bar(&store.run(next.as_str()).unwrap().unwrap(), "pod-test").unwrap();
        assert_eq!(bar.total_ms, 9_734.0);
    }

    /// Runs six times as long as the one before them. The first two for no known cause: nobody is told, but the record keeps it, so the
    /// second isn't held to the first. The third ran on two GPUs, and is told so.
    #[tokio::test]
    async fn a_slow_run_is_told_only_with_a_cause_and_marked_either_way() {
        let dir = tempfile::tempdir().unwrap();
        let calcifer = Calcifer::open(dir.path()).unwrap();
        let store = calcifer.maintenance_store();
        for (byte, execution_ms, degree, marked, shown) in [(1, 10_000, 1, false, false), (2, 60_000, 1, true, false), (3, 60_000, 1, true, false), (4, 60_000, 2, true, true)] {
            let id = accept_test_run(&calcifer, dir.path(), byte, &format!("k-{byte}"));
            let began = v1::RunState { id: id.to_string(), number: 1, state: "running".into(), started_at_ms: store::now_ms() as u64, ..Default::default() };
            store.accept(id.as_str(), "pod-test", &began).unwrap();
            calcifer.set_bar(&store.run(id.as_str()).unwrap().unwrap(), "pod-test");
            let measurements = v1::Json::parse(&json!({ "execution": { "degree": degree } }).to_string()).ok();
            let outcome = v1::Outcome { status: "succeeded".into(), execution_ms, measurements, ..Default::default() };
            calcifer.slow_at_end(&id, &outcome);
            store.settle(id.as_str(), &outcome, 1).unwrap();
            let row = store.run(id.as_str()).unwrap().unwrap();
            let slow = |warnings: &[Warning]| warnings.iter().any(|warning| warning.code == SLOW_RUN);
            assert_eq!((slow(&row.warnings), slow(&calcifer.record(&row).unwrap().warnings)), (marked, shown), "run {byte}: {:?}", row.warnings);
        }
    }
}
