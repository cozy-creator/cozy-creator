//! Release benchmarks, cross-card scaling references, card-name matching, and log-space
//! size-exponent regression.
use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};

use crate::machine::{self as v1, Basis, JobSize, TimedRun};

use super::{median, quote::time};

/// A width's speed-up over one GPU measured on real pods for a function, a card and the link between its GPUs (cr-268): how a root
/// that wide is timed before its machine has timed both widths itself. Each row names its proof.
struct Known {
    /// `package/function`, the package without its org.
    function: &'static str,
    /// Part of the card's name as NVML gives it.
    card: &'static str,
    nvlink: bool,
    width: u32,
    /// Its time on one GPU over its time at `width`.
    speedup: f64,
}

// Native Strassen scaling is learned from measured `TimedRun` history, release benchmarks, and
// `Scaling::for_interconnect` priors; stale Python-era `rc/0.24.0`–`rc/0.25.0` rows were retired
// (`cr-396` UL-9).
const KNOWN: &[Known] = &[];

/// The widths `KNOWN` proves for `function` on `card` (`nvlink`), with their speed-ups.
pub(super) fn known(function: &str, card: &str, nvlink: bool) -> Vec<(u32, f64)> {
    KNOWN
        .iter()
        .filter(|row| {
            (function == row.function || function.ends_with(&format!("/{}", row.function)))
                && card.contains(row.card)
                && nvlink == row.nvlink
        })
        .map(|row| (row.width, row.speedup))
        .collect()
}

/// One of a release's benchmarks (cl-1024, Paul 11-15: "for estimates … use package-author benchmarks + our own benchmarks as
/// authoritative"): its publisher's measurement of one of its functions on a GPU, the request it ran and how long it took. A release
/// declares them when it is published, the Hub serves them with it, and they never change. What a machine that never ran the function
/// is quoted by, and what a package page lists. One row is one measurement. A CPU row (`gpus` 0; cl-1279, Paul 11-18: "for workloads
/// that can run without a GPU") is its measurement on no GPU: what a machine without one is quoted by.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Benchmark {
    /// A callable of the release.
    pub function: String,
    /// As its driver names it: `NVIDIA GeForce RTX 4090`. Empty in a CPU row.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub gpu: String,
    /// 0: a CPU row.
    pub gpus: u32,
    /// A CPU row's processor as its OS names it, its physical cores, and the threads the run used.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub cpu: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cores: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub threads: Option<u32>,
    pub request: JobSize,
    /// The lane it ran at, as its run's record says (`int8-convrot`; a CPU row's, the CPU's); empty: the card's default lane. Its
    /// main slot's model (`org/name@release`) where that isn't the slot's default; empty: the default (`at`).
    #[serde(skip_serializing_if = "String::is_empty")]
    pub lane: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub model: String,
    /// A warm run's time: the model loaded, its plan compiled.
    pub warm_ms: u64,
    /// The function's first call on a fresh executor, its load included.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cold_ms: Option<u64>,
    /// Its first step, and a step once steady.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub step1_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub steady_step_ms: Option<u64>,
    /// Its card's memory.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vram_bytes: Option<u64>,
    /// The memory budget it was measured under; none: the card wasn't limited. A budgeted row is no time of the function on its card
    /// (`References::add`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub budget_bytes: Option<u64>,
    /// The most it held on its card, and of its host's memory (a CPU row's memory).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_device_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_host_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ran_on: Option<BenchmarkRanOn>,
    /// Where it was measured, such as a gate run.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub note: String,
}

/// The software a benchmark ran on.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BenchmarkRanOn {
    #[serde(skip_serializing_if = "String::is_empty")]
    pub cozy: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub runtime: String,
}

/// What a quote stands on past a machine's own picture: the benchmarks of what it never ran (cl-1024), each function's release's rows
/// and the Hub's per-card speeds, which scale a row to a card none measured; and the caller's clocks of its runs going there (cl-1073).
/// Calcifer's; a machine packing its own queue has none.
#[derive(Clone, Debug, Default)]
pub struct References {
    /// By function as `package/function` (no org, no release): its release's rows.
    pub rows: HashMap<String, Vec<Benchmark>>,
    /// By function, as `rows`: its rows measured under a memory budget (`Benchmark::budget_bytes`), which time it only on a card its
    /// peak doesn't fit (`memory_bound`).
    pub budgeted: HashMap<String, Vec<Benchmark>>,
    /// By function, as `rows`: each card the Hub sells for it, as the Hub names it, and its speed at its lane. A time on one card
    /// times its speed over another's is the other's.
    pub speeds: HashMap<String, BTreeMap<String, f64>>,
    /// By function, as `rows`: every kept package's newest rows (th-377), which say how cards compare (`ratio`).
    pub fleet: HashMap<String, Vec<Benchmark>>,
    /// By a running root's caller id (`Queued::run`): its time left there, as its caller's clock says it.
    pub left: HashMap<String, Left>,
    /// By function as machines time it (`Timed::function`): each of the caller's machines' runs of it, with that machine's card
    /// (cl-1107): what a machine that never ran it is timed by, as is on its card, else scaled to it (`elsewhere`).
    pub timed: HashMap<String, Vec<(String, Vec<TimedRun>)>>,
    /// A function as a job names it (`EstimateJob::function`) to its name as machines time it, by one that holds its code.
    pub timed_as: HashMap<String, String>,
}

/// A running root's time left on its machine as its caller's clock says it (cl-1073): from its steps, its weights moving and the runs
/// like it, where a machine's picture has only its function's time and its executor's start, which comes before its download and load.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Left {
    pub ms: f64,
    /// The clock knows only its weights still coming: its compute, not begun, comes after them.
    pub weights_only: bool,
}

/// The row a function's time on a card stands on (`References::estimate`): that row, how much longer the card takes than the row's
/// card (`scale`: 1 on its own card, and on no GPU), its time at the size asked, and what that stands on.
#[derive(Clone, Copy, Debug)]
pub struct Pick<'r> {
    pub row: &'r Benchmark,
    pub scale: f64,
    pub ms: f64,
    pub basis: Basis,
}

/// `[org/]package/function[@release]` as `References` keys it: `package/function`.
pub fn reference_key(function: &str) -> String {
    let path = function.split('@').next().unwrap_or_default();
    let mut parts = path.rsplitn(3, '/');
    match (parts.next(), parts.next()) {
        (Some(callable), Some(package)) => format!("{package}/{callable}"),
        _ => path.to_owned(),
    }
}

impl References {
    /// A release's rows of each of its functions (`package` as `[org/]name`), beside those held: one measured under a memory budget
    /// (`Benchmark::budget_bytes`) apart, as it times the function squeezed, never on a card it fits.
    pub fn add(&mut self, package: &str, rows: &[Benchmark]) {
        let name = package.rsplit('/').next().unwrap_or(package);
        for row in rows {
            let to = if row.budget_bytes.is_some() { &mut self.budgeted } else { &mut self.rows };
            let held = to.entry(format!("{name}/{}", row.function)).or_default();
            if !held.contains(row) {
                held.push(row.clone());
            }
        }
    }

    /// A package's rows (`package` as `[org/]name`) for comparing cards only (`fleet`), unbudgeted as `add`'s.
    pub fn add_fleet(&mut self, package: &str, rows: &[Benchmark]) {
        let name = package.rsplit('/').next().unwrap_or(package);
        for row in rows.iter().filter(|row| row.budget_bytes.is_none()) {
            self.fleet.entry(format!("{name}/{}", row.function)).or_default().push(row.clone());
        }
    }

    /// `function`'s per-card speeds as its Hub sells cards for it.
    pub fn add_speeds(&mut self, function: &str, speeds: BTreeMap<String, f64>) {
        self.speeds.entry(reference_key(function)).or_default().extend(speeds);
    }

    pub(super) fn of(&self, function: &str) -> &[Benchmark] {
        self.rows.get(&reference_key(function)).map_or(&[], Vec::as_slice)
    }

    /// How `function` scales with its size on one GPU of `gpu` at what the call `runs` (`Shape`): its own formula's `times` where it
    /// declares one, else each unit by the exponents its rows of that card (`at`) give it, as `measured` scales them.
    pub fn shape(&self, function: &str, gpu: &str, runs: Runs, formula: Vec<(JobSize, f64)>) -> Shape {
        let card = at(self.of(function).iter().filter(|row| row.gpus == 1 && is_card(gpu, &row.gpu)), runs);
        Shape { formula, k: fitted(&card, self.of(function), WARM) }
    }

    /// `function`'s peak on one GPU of `gpu` at `size`, by its rows of that card that measured it, else any card's, at `lane`, scaled
    /// as its time is (`nearest`). None: no row measured it.
    pub fn peak(&self, function: &str, gpu: &str, size: &JobSize, runs: Runs) -> Option<f64> {
        let measured = || self.of(function).iter().filter(|row| row.gpus == 1 && row.peak_device_bytes.is_some());
        let card = at(measured().filter(|row| is_card(gpu, &row.gpu)), runs);
        let rows = if card.is_empty() { at(measured(), runs) } else { card };
        nearest(rows, self.of(function), size, PEAK).map(|(_, bytes)| bytes)
    }

    /// `function`'s time at `size` on one GPU of `gpu` whose `memory` its peak there exceeds (`peak`): by its rows measured under the
    /// largest budget at or below `memory` (the coordinator, 11-18: "so a 6 GB card isn't quoted at a 24 GB card's speed"), else the
    /// smallest (a card under every budget is at least as squeezed), of that card (`Basis::Reference`), else another's scaled to it
    /// (`Basis::Scaled`). None: it fits, or nothing measured it so. Never a refusal: every model runs in 6 GB (Paul 11-18).
    pub fn memory_bound(&self, function: &str, gpu: &str, memory: u64, size: &JobSize, runs: Runs) -> Option<Pick<'_>> {
        if memory == 0 || self.peak(function, gpu, size, runs)? <= memory as f64 {
            return None;
        }
        let rows = self.budgeted.get(&reference_key(function))?;
        let budgets = || rows.iter().filter(|row| row.gpus == 1).filter_map(|row| row.budget_bytes);
        let budget = budgets().filter(|budget| *budget <= memory).max().or_else(|| budgets().min())?;
        let under = || rows.iter().filter(|row| row.gpus == 1 && row.budget_bytes == Some(budget));
        let card = at(under().filter(|row| is_card(gpu, &row.gpu)), runs);
        if let Some((row, ms)) = nearest(card, rows, size, WARM) {
            return Some(Pick { row, scale: 1.0, ms, basis: Basis::Reference });
        }
        let (row, ms) = nearest(at(under(), runs), rows, size, WARM)?;
        let scale = self.ratio(&row.gpu, gpu).map_or(1.0, |(ratio, _)| ratio);
        Some(Pick { row, scale, ms: ms * scale, basis: Basis::Scaled })
    }

    /// `function`'s time on one GPU of `gpu` at `size`, by its rows of that card of what the call `runs` (`at`) at their sizes (`nearest`);
    /// and the row most like `size`. None: no such row.
    pub fn measured(&self, function: &str, gpu: &str, size: &JobSize, runs: Runs) -> Option<(f64, &Benchmark)> {
        nearest(at(self.of(function).iter().filter(|row| row.gpus == 1 && is_card(gpu, &row.gpu)), runs), self.of(function), size, WARM).map(|(row, ms)| (ms, row))
    }

    /// `function`'s time with no GPU at `size`, by its CPU rows (cl-1279); a first call's (`warm` false) as much longer as its nearest
    /// row's cold time is than its warm one. None: it has none, so nothing says it runs without a GPU. Never a card's time scaled:
    /// nothing relates a CPU to one (BiRefNet runs 20-40 times slower on one, Qwen Image 2 1,000-1,500 times).
    pub fn cpu(&self, function: &str, size: &JobSize, warm: bool, runs: Runs) -> Option<Pick<'_>> {
        let (row, ms) = nearest(at(self.of(function).iter().filter(|row| row.gpus == 0), runs), self.of(function), size, WARM)?;
        let cold = row.cold_ms.filter(|_| !warm).map_or(1.0, |cold| cold as f64 / row.warm_ms.max(1) as f64);
        Some(Pick { row, scale: 1.0, ms: ms * cold.max(1.0), basis: Basis::Reference })
    }

    /// `function`'s time on one GPU of `gpu` at `size`: `measured` (`Basis::Reference`), else `scaled` (`Basis::Scaled`).
    pub fn time(&self, function: &str, gpu: &str, size: &JobSize, runs: Runs) -> Option<Pick<'_>> {
        match self.measured(function, gpu, size, runs) {
            Some((ms, row)) => Some(Pick { row, scale: 1.0, ms, basis: Basis::Reference }),
            None => self.scaled(function, gpu, size, runs),
        }
    }

    /// The platform's estimate of `function`'s compute at `size` on one GPU of `card` (no GPU: empty) with `memory` to use (0: unknown),
    /// at `lane`, from its table alone; a card as the Hub offers it as much as a machine's. Its CPU rows with no GPU (`cpu`); else its
    /// budgeted rows where its peak exceeds `memory` (`memory_bound`), else `time`. None: nothing in its table says (cl-1279: a machine
    /// with no GPU then isn't quoted a function that builds a model). The one row picker: a package's own formula reads the row this
    /// picks (`needs::Cost`, cl-1286), and a function with none is timed by it.
    pub fn estimate(&self, function: &str, card: &str, memory: u64, size: &JobSize, runs: Runs, warm: bool) -> Option<Pick<'_>> {
        match card.is_empty() {
            true => self.cpu(function, size, warm, runs),
            false => self.memory_bound(function, card, memory, size, runs).or_else(|| self.time(function, card, size, runs)),
        }
    }

    /// `function`'s time on one GPU of `gpu` at `size` where no row measured that card (Paul 11-15: "a rough guess"): its rows of
    /// other cards, each scaled by `ratio`, their median, standing on the row whose time scaled is nearest it; with no card related
    /// so, the row of the card nearest this in the Hub's spec speeds, scaled by them. A guess: never what a rental is recommended by.
    /// None: no row, or nothing relates this card to one.
    pub fn scaled(&self, function: &str, gpu: &str, size: &JobSize, runs: Runs) -> Option<Pick<'_>> {
        if gpu.is_empty() {
            return None;
        }
        let mut cards: Vec<&str> = self.of(function).iter().filter(|row| row.gpus == 1).map(|row| row.gpu.as_str()).collect();
        cards.sort_unstable();
        cards.dedup();
        let at = |card: &str| self.measured(function, card, size, runs);
        let related: Vec<(f64, &Benchmark, f64)> = cards
            .iter()
            .filter_map(|card| Some((at(card)?, self.ratio(card, gpu)?.0)))
            .map(|((ms, row), ratio)| (ms, row, ratio))
            .collect();
        if !related.is_empty() {
            let ms = median(&related.iter().map(|(at, _, ratio)| at * ratio).collect::<Vec<_>>());
            let (at, row, ratio) = *related.iter().min_by(|a, b| (a.0 * a.2 - ms).abs().total_cmp(&(b.0 * b.2 - ms).abs()))?;
            return Some(Pick { row, scale: if at > 0.0 { ms / at } else { ratio }, ms, basis: Basis::Scaled });
        }
        let speeds = self.speeds.get(&reference_key(function))?;
        let speed = |card: &str| speeds.iter().find(|(sold, _)| is_card(card, sold)).map(|(_, speed)| *speed).filter(|speed| *speed > 0.0);
        let to = speed(gpu)?;
        (cards.into_iter())
            .filter_map(|card| {
                let from = speed(card)?;
                let (ms, row) = at(card)?;
                Some(((from / to).ln().abs(), Pick { row, scale: from / to, ms: ms * from / to, basis: Basis::Scaled }))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, pick)| pick)
    }

    /// How much longer a run takes on `to` than on `from` (Paul 11-15: "if a 4090 is usually 20% slower than a 5090, then we go with
    /// that"): the median, over the functions with one-GPU rows on both (`rows`, else `fleet`), of `to`'s time over `from`'s at `from`'s
    /// request and lane; and how many functions that is. None: they share none.
    pub fn ratio(&self, from: &str, to: &str) -> Option<(f64, usize)> {
        let mut functions: HashMap<&String, &Vec<Benchmark>> = self.fleet.iter().collect();
        functions.extend(&self.rows);
        let ratios: Vec<f64> = (functions.into_values())
            .filter_map(|rows| {
                let row = rows.iter().find(|row| row.gpus == 1 && row.warm_ms > 0 && is_card(from, &row.gpu))?;
                let at = nearest(
                    rows.iter()
                        .filter(|other| other.gpus == 1 && other.lane == row.lane && other.model == row.model && is_card(to, &other.gpu))
                        .collect(),
                    rows,
                    &row.request,
                    WARM,
                )?
                .1;
                Some(at / row.warm_ms as f64)
            })
            .collect();
        (!ratios.is_empty()).then(|| (median(&ratios), ratios.len()))
    }

    /// `function`'s time on one GPU of `card` at `size` by the caller's machines' runs of it (cl-1107, the user-flow: lillie was
    /// quoted a minute for H3's generate while chocola had just timed it at 247 s): the median of theirs on this card (`same`), else on
    /// others, each scaled to it (`factor`), as is where nothing relates the two. GPUs only: a machine without one has no class to
    /// compare by. Each machine's runs scaled to `size` by `shape`, as its own are. None: none ran it so.
    pub fn elsewhere(&self, function: &str, card: &str, size: &JobSize, shape: &Shape, warm: bool, same: bool) -> Option<f64> {
        if card.is_empty() {
            return None;
        }
        let times: Vec<f64> = (self.timed.get(function)?.iter())
            .filter(|(other, _)| !other.is_empty() && same_card(other, card) == same)
            .filter_map(|(other, runs)| {
                let scaled = if same { 1.0 } else { self.factor(other, card, function).unwrap_or(1.0) };
                Some(time(runs, size, shape, None, warm).one_ms? * scaled)
            })
            .collect();
        (!times.is_empty()).then(|| median(&times))
    }

    /// How much longer a run takes on `to` than on `from`: as their benchmarks compare them (`ratio`), else the Hub's speeds of the two
    /// for `function`, else the median of every function's it holds. None: nothing relates them.
    pub fn factor(&self, from: &str, to: &str, function: &str) -> Option<f64> {
        if let Some((ratio, _)) = self.ratio(from, to) {
            return Some(ratio);
        }
        let speed = |speeds: &BTreeMap<String, f64>, card: &str| -> Option<f64> {
            speeds.iter().find(|(sold, _)| is_card(card, sold)).map(|(_, speed)| *speed).filter(|speed| *speed > 0.0)
        };
        let of = |speeds: &BTreeMap<String, f64>| -> Option<f64> { Some(speed(speeds, from)? / speed(speeds, to)?) };
        if let Some(own) = self.speeds.get(&reference_key(function)).and_then(|speeds| of(speeds)) {
            return Some(own);
        }
        let all: Vec<f64> = self.speeds.values().filter_map(|speeds| of(speeds)).collect();
        (!all.is_empty()).then(|| median(&all))
    }

    /// How `function` goes faster with GPUs on `gpu`, by its rows of that card at one GPU and the widest more: that width and its
    /// speed-up, at the size the two share. None: no such pair.
    pub(super) fn speedup(&self, function: &str, gpu: &str, runs: Runs) -> Option<(u32, f64)> {
        let rows = at(self.of(function).iter().filter(|row| is_card(gpu, &row.gpu)), runs);
        (rows.iter().filter(|wide| wide.gpus > 1))
            .filter_map(|wide| {
                let one = rows.iter().find(|one| one.gpus == 1 && one.request == wide.request)?;
                Some((wide.gpus, one.warm_ms as f64 / wide.warm_ms.max(1) as f64))
            })
            .max_by_key(|(width, _)| *width)
    }
}

/// A card's name as words: lower case, the vendor's words and punctuation aside (`NVIDIA GeForce RTX 4090`, `rtx-4090`: `rtx 4090`).
fn words(card: &str) -> Vec<String> {
    let lower = card.to_ascii_lowercase();
    let spaced: String = lower.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { ' ' }).collect();
    spaced.split_whitespace().filter(|word| !matches!(*word, "nvidia" | "geforce")).map(str::to_owned).collect()
}

/// Whether `gpu`, as its driver or a Hub names it, is the card `card` names: its words begin with the card's, and what follows them
/// names no other model of it (`RTX 4070 Ti` is no `RTX 4070`; `H100 80GB HBM3 SXM` is an `H100 80GB HBM3`).
pub fn is_card(gpu: &str, card: &str) -> bool {
    let (gpu, card) = (words(gpu), words(card));
    !card.is_empty()
        && gpu.starts_with(&card)
        && !gpu.get(card.len()).is_some_and(|next| matches!(next.as_str(), "ti" | "super" | "d" | "laptop" | "mobile" | "max"))
}

/// What a call runs that its rows are read by (cl-1279): its main model's lane and model (`org/name`), each empty when unknown, and
/// whether that model is its slot's default, whose rows name no model.
#[derive(Clone, Copy, Debug, Default)]
pub struct Runs<'a> {
    pub lane: &'a str,
    pub model: &'a str,
    pub picked: bool,
}

/// What a job of `models` runs: its largest model's lane and model.
pub fn runs_of(models: &[v1::ModelRef]) -> Runs<'_> {
    let main = models.iter().max_by_key(|model| model.bytes);
    Runs {
        lane: main.map_or("", |model| model.lane.as_str()),
        model: main.map_or("", |model| model.model.as_str()),
        picked: main.is_some_and(|model| model.picked),
    }
}

/// Of `rows`, those of the model `runs` names (the coordinator, 11-18, Paul: "how long will X workload take with model Y on GPU G"), a
/// row naming none being its slot's default's; then of its lane ("each card will also use be using its optimal lane"), a row naming
/// none being the card's default lane's, which a run takes when none is pinned. Never another model's or lane's. A model unknown (its
/// card unread) is its slot's default, so another model's row never times it; a lane unknown, any.
fn at<'r>(rows: impl Iterator<Item = &'r Benchmark>, runs: Runs) -> Vec<&'r Benchmark> {
    let model = |row: &Benchmark| match row.model.split('@').next().unwrap_or_default() {
        "" => !runs.picked,
        named => !runs.model.is_empty() && named == runs.model,
    };
    let lane = |row: &Benchmark| row.lane.is_empty() || row.lane == runs.lane;
    rows.filter(|row| model(row)).filter(|row| runs.lane.is_empty() || lane(row)).collect()
}

/// Whether two machines' cards, as their drivers name them, are one card.
fn same_card(a: &str, b: &str) -> bool {
    a == b || (is_card(a, b) && is_card(b, a))
}

/// Of `rows`, the one most like `size` with a `value`: the fewest switches apart (a variable 0 on one side only: Qwen Image 2's rewrite
/// off or on), then the nearest pictures read, then the nearest size; and that value at `size`, each unit
/// scaled by its own exponent (`exponents`): as `rows` measure it where they vary in it, else as all the function's rows (`of`)
/// do, each card, lane, count of pictures and memory budget on its own (Paul 11-18: "we should be able to have more than one [variable]").
fn nearest<'r>(rows: Vec<&'r Benchmark>, of: &[Benchmark], size: &JobSize, read: Read) -> Option<(&'r Benchmark, f64)> {
    let Read { value, units } = read;
    let rows: Vec<&Benchmark> = rows.into_iter().filter(|row| value(row).is_some()).collect();
    let refs = size.refs.unwrap_or(0);
    let unlike = |row: &Benchmark| (switched(size, &row.request), row.request.refs.unwrap_or(0).abs_diff(refs), size.ratio(&row.request).ln().abs());
    let row = *rows.iter().min_by(|a, b| {
        let (a, b) = (unlike(a), unlike(b));
        a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.total_cmp(&b.2))
    })?;
    Some((row, scaled(&units(size), &units(&row.request), value(row)?, &fitted(&rows, of, read))))
}

/// How many of `size`'s variables are 0 where `other` has them above 0, or the other way: switches apart.
pub(super) fn switched(size: &JobSize, other: &JobSize) -> usize {
    (size.values.iter()).filter(|(name, n)| other.get(name).is_some_and(|m| (**n == 0.0) != (m == 0.0))).count()
}

/// Each unit's exponent (`exponents`) by which `nearest` scales a value of `rows`: as `rows` measure it where they vary in it, else as
/// all the function's rows (`of`) do, each card, lane, model, count of pictures and memory budget a group of its own.
fn fitted(rows: &[&Benchmark], of: &[Benchmark], read: Read) -> BTreeMap<String, f64> {
    let timed = |rows: &[&Benchmark]| rows.iter().filter_map(|row| Some(((read.units)(&row.request), (read.value)(row)?))).collect::<Vec<_>>();
    let mut groups: BTreeMap<(&str, u32, &str, &str, u32, Option<u64>), Vec<&Benchmark>> = BTreeMap::new();
    for other in of {
        let group = (other.gpu.as_str(), other.gpus, other.lane.as_str(), other.model.as_str(), other.request.refs.unwrap_or(0), other.budget_bytes);
        groups.entry(group).or_default().push(other);
    }
    let mut k = exponents(&groups.values().map(|group| timed(group)).collect::<Vec<_>>());
    k.extend(exponents(&[timed(rows)]));
    k
}

/// How a function's time on one card grows with its size (cl-1286): what its past runs there are scaled by to the size asked, as its
/// rows are. By its own formula's times where it declares one (`EstimateJob::formula_at`, a size to its time there; Qwen Image 2's box:
/// its rewrite and its picture added, which no product of powers is); else each unit to the exponent its rows give it (`fitted`),
/// in proportion where they give none.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Shape {
    pub formula: Vec<(JobSize, f64)>,
    pub k: BTreeMap<String, f64>,
}

impl Shape {
    /// How much longer a run of size `to` takes than one of `from`.
    pub fn ratio(&self, to: &JobSize, from: &JobSize) -> f64 {
        let at = |size: &JobSize| self.formula.iter().find(|(at, _)| at.values == size.values).map(|(_, ms)| *ms).filter(|ms| *ms > 0.0);
        match (at(to), at(from)) {
            (Some(to), Some(from)) => to / from,
            _ => scaled(&units(to), &units(from), 1.0, &self.k),
        }
    }
}

/// What `nearest` reads of a row, and by which of its units it scales.
#[derive(Clone, Copy)]
struct Read {
    value: fn(&Benchmark) -> Option<f64>,
    units: fn(&JobSize) -> Vec<(String, f64)>,
}

/// A row's warm time, by every unit; its peak on its card by what is resident and live, never its steps (the reviewer, 11-18: a
/// Turbo row asked at 40 steps was quoted five times the memory).
const WARM: Read = Read { value: |row| Some(row.warm_ms as f64), units };
const PEAK: Read = Read {
    value: |row| row.peak_device_bytes.map(|bytes| bytes as f64),
    units: |size| units(size).into_iter().filter(|(name, _)| name != "steps").collect(),
};

/// `size`'s variables by name, those above 0: a switch off scales nothing.
fn units(size: &JobSize) -> Vec<(String, f64)> {
    size.values.iter().filter(|(_, n)| **n > 0.0).map(|(name, n)| (name.clone(), *n)).collect()
}

/// A value measured at `from` (named units), at `at`: times each unit both know, asked over measured, to its exponent in `k` (1 where
/// `k` has none: in proportion). At `from` itself, `value`.
pub fn scaled(at: &[(String, f64)], from: &[(String, f64)], value: f64, k: &BTreeMap<String, f64>) -> f64 {
    let each = at
        .iter()
        .filter_map(|(name, to)| Some((to / from.iter().find(|(had, _)| had == name)?.1).powf(k.get(name).copied().unwrap_or(1.0))));
    value * each.product::<f64>()
}

/// How a value grows with each unit, from measurements of it, (named units, value) each, in groups that may differ by more than their
/// units (cards, lanes): each unit's exponent, the least-squares fit in log space of the rows' values on their units, each group
/// centred on its own mean; one no row has with the others, alone. Never below 0: more of a unit never takes less. A unit no group
/// varies in has none.
pub fn exponents(groups: &[Vec<(Vec<(String, f64)>, f64)>]) -> BTreeMap<String, f64> {
    let logged = |units: &[(String, f64)], names: &[&String]| {
        names
            .iter()
            .map(|name| Some(units.iter().find(|(had, _)| had == *name)?.1.ln()))
            .collect::<Option<Vec<f64>>>()
    };
    // Each group's rows with every one of `names`, as differences from the group's mean in log space.
    let centred = |names: &[&String]| -> Vec<(Vec<f64>, f64)> {
        let mut rows = vec![];
        for group in groups {
            let had: Vec<(Vec<f64>, f64)> = group
                .iter()
                .filter(|(_, value)| *value > 0.0)
                .filter_map(|(units, value)| Some((logged(units, names)?, value.ln())))
                .collect();
            if had.len() < 2 {
                continue;
            }
            let n = had.len() as f64;
            let mean: Vec<f64> = (0..names.len()).map(|i| had.iter().map(|(x, _)| x[i]).sum::<f64>() / n).collect();
            let mean_y = had.iter().map(|(_, y)| y).sum::<f64>() / n;
            rows.extend(had.into_iter().map(|(x, y)| (x.iter().zip(&mean).map(|(x, m)| x - m).collect(), y - mean_y)));
        }
        rows
    };
    let mut names: Vec<&String> = groups.iter().flatten().flat_map(|(units, _)| units.iter().map(|(name, _)| name)).collect();
    names.sort();
    names.dedup();
    names.retain(|name| centred(&[*name]).iter().any(|(x, _)| x[0].abs() > 1e-9));
    let mut k: BTreeMap<String, f64> = solve(&centred(&names), names.len())
        .map(|k| names.iter().map(|name| (*name).clone()).zip(k).collect())
        .unwrap_or_default();
    let alone: Vec<&String> = names.iter().copied().filter(|name| !k.contains_key(*name)).collect();
    for name in alone {
        if let Some([one]) = solve(&centred(&[name]), 1).as_deref() {
            k.insert(name.clone(), *one);
        }
    }
    k.values_mut().for_each(|k| *k = k.max(0.0));
    k
}

/// The least-squares `k` of `rows` (x, y): y ≈ Σ kᵢ xᵢ, by its normal equations. None: they don't fix every kᵢ.
fn solve(rows: &[(Vec<f64>, f64)], n: usize) -> Option<Vec<f64>> {
    let mut a: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| rows.iter().map(|(x, _)| x[i] * x[j]).sum())
                .chain([rows.iter().map(|(x, y)| x[i] * y).sum()])
                .collect()
        })
        .collect();
    for col in 0..n {
        let pivot = (col..n).max_by(|&p, &q| a[p][col].abs().total_cmp(&a[q][col].abs()))?;
        if a[pivot][col].abs() < 1e-9 {
            return None;
        }
        a.swap(col, pivot);
        for row in (0..n).filter(|row| *row != col) {
            let factor = a[row][col] / a[col][col];
            for c in col..=n {
                a[row][c] -= factor * a[col][c];
            }
        }
    }
    Some((0..n).map(|i| a[i][n] / a[i][i]).collect())
}
