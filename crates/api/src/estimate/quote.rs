//! Machine timing, weight download line, VRAM/Host-RAM residency accounting, and end-to-end
//! `quote` / `busy_ms` calculation.
use std::collections::{BTreeMap, HashMap, HashSet};

use crate::machine::{self as v1, Basis, EstimateJob, JobSize, Queued, Quote, StatusFrame, TimedRun};

use super::{
    INSTALL_MS, LINK, median, unheld_widths,
    benchmarks::{References, Runs, Shape, known, runs_of, switched},
    pack::{
        GpuPlanState, Job, MAX_COALESCE_BATCH, MAX_INTERACTIVE_CONSECUTIVE, PlanQueueJob,
        PlanTopology, Scaling, pack, plan_queue,
    },
    width::estimate_workload_tokens,
};

/// Why a machine with no GPU isn't quoted for a function that builds a model (`quote`): a `Quote::refusal`'s code.
pub const NO_GPU: &str = "no_gpu";
/// The same where the machine has one that Cozy can't use: its driver is too old, say.
pub const GPU_UNUSABLE: &str = "gpu_unusable";
/// Why a machine with fewer GPUs in service than explicitly requested isn't quoted (`quote`): a `Quote::refusal`'s code.
pub const INSUFFICIENT_GPUS: &str = "insufficient_gpus";
/// Why a machine isn't quoted that has too little memory for the files of an encrypted project's run (`quote`): a `Quote::refusal`'s code.
pub const MEMORY_SMALL: &str = "machine_memory_small";
/// Effective PCIe Host-RAM -> GPU-VRAM reload bandwidth (bytes per ms, ~16 GB/s) charged when a
/// model is demoted to `"host"` rather than resident in GPU VRAM (`"gpu"`, `#4474`).
pub const PCIE_HOST_RELOAD_BYTES_PER_MS: f64 = 16_000_000.0;
/// Fallback fraction of cold `load_ms` charged for `"host"`-resident models whose byte size is
/// unknown, ensuring VRAM-warm (`"gpu"`) pods strictly outrank host-RAM (`"host"`) pods.
const HOST_RELOAD_FALLBACK_SHARE: f64 = 0.25;
/// Minimum PCIe reload penalty (ms) for a `"host"`-resident model when `load_ms == 0.0`, so
/// truly VRAM-warm (`"gpu"`) machines always strictly beat `"host"` machines.
const HOST_RELOAD_MIN_MS: f64 = 500.0;

/// The runs a time stands on, newest first, and of them those at one width.
pub const HISTORY: usize = 40;
const RECENT: usize = 5;
/// Within this share of a run's size, it is that size.
const SAME_SIZE: f64 = 0.15;
/// A running root past its time has at least this share of it left.
const OVERRUN: f64 = 0.1;

/// A function's time on a machine: its compute on one GPU (none: unknown, `Basis::None`), how it scales, its load onto the GPUs, and
/// what they stand on.
#[derive(Clone, Debug)]
pub struct Time {
    pub one_ms: Option<f64>,
    pub scaling: Scaling,
    pub load_ms: f64,
    pub basis: Basis,
}

impl Time {
    /// Its whole time at `width`.
    pub fn at(&self, width: u32) -> Option<f64> {
        self.one_ms.map(|ms| ms * self.scaling.at(width))
    }
}

/// From its newest runs' compute (`runs`, newest first) at `size`: those of its switches (a variable 0 on one side only) where any are,
/// as `nearest` picks rows; each scaled to `size` by its function's `shape`, as its rows are (cl-1286: a 210-word prompt after a 9-word
/// run was quoted 23 times as long, its rewrite growing about 2.4 times). And the median load of those that loaded. Until two widths
/// ran it scales as `known` says (a `KNOWN` speed-up), else as `Scaling::PRIOR`. `warm`: the machine holds its model with its plan
/// compiled, so its warm runs time it; else its cold one (its first call there, its plan compiling). With only one kind, that one: a
/// cold time alone is the conservative quote. No runs, or none that times this size (`JobSize::timed_by`): unknown.
pub fn time(runs: &[TimedRun], size: &JobSize, shape: &Shape, known: Option<Scaling>, warm: bool) -> Time {
    let runs: Vec<TimedRun> = runs.iter().filter(|run| size.timed_by(&run.size)).cloned().collect();
    let (cold, hot): (Vec<TimedRun>, Vec<TimedRun>) = runs.iter().cloned().partition(|run| run.cold);
    let runs: &[TimedRun] = match (warm, hot.is_empty(), cold.is_empty()) {
        (true, false, _) => &hot,
        (false, _, false) => &cold,
        _ => &runs,
    };
    let prior = known.unwrap_or(Scaling::PRIOR);
    let Some(fewest) = runs.iter().map(|run| switched(size, &run.size)).min() else {
        return Time { one_ms: None, scaling: prior, load_ms: 0.0, basis: Basis::None };
    };
    let runs: Vec<&TimedRun> = runs.iter().filter(|run| switched(size, &run.size) == fewest).collect();
    let factor = |run: &TimedRun| shape.ratio(size, &run.size);
    let same: Vec<&&TimedRun> = runs.iter().filter(|run| (factor(run) - 1.0).abs() <= SAME_SIZE).collect();
    let like: Vec<(u32, f64)> = match same.is_empty() {
        false => same.iter().map(|run| (run.width.max(1), run.ms)).collect(),
        true => runs.iter().map(|run| (run.width.max(1), run.ms * factor(run))).collect(),
    };
    let mut by_width: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
    for (width, ms) in like {
        let each = by_width.entry(width).or_default();
        if each.len() < RECENT {
            each.push(ms);
        }
    }
    let medians: Vec<(u32, f64)> = by_width.iter().map(|(width, ms)| (*width, median(ms))).collect();
    let scaling = match (medians.first(), medians.last()) {
        (Some(a), Some(b)) if a.0 != b.0 => Scaling::of(*a, *b),
        _ => prior,
    };
    let (width, ms) = by_width
        .iter()
        .max_by_key(|(width, ms)| (ms.len(), std::cmp::Reverse(**width)))
        .map(|(w, ms)| (*w, median(ms)))
        .expect("a run");
    let loads: Vec<f64> = runs.iter().map(|run| run.load_ms).filter(|ms| *ms > 0.0).take(RECENT).collect();
    let load_ms = if loads.is_empty() { 0.0 } else { median(&loads) };
    Time { one_ms: Some(ms / scaling.at(width)), scaling, load_ms, basis: Basis::Measured }
}

/// What a machine's jobs are timed and packed by: its GPUs, link, card and runs, and the benchmarks of what it never ran.
pub struct Machine<'r> {
    /// The most GPUs side by side in service.
    pub gpus: usize,
    /// Bytes a millisecond its weights arrive at.
    pub link: f64,
    /// Bytes a millisecond its weights come off its NFS drive at; 0: it has none, or has measured none.
    pub drive: f64,
    pub card: String,
    /// The most of its card's memory a run may use; 0: unknown.
    pub memory: u64,
    pub nvlink: bool,
    /// Probed GPU-to-GPU interconnect topology (`None` falls back to `InterconnectClass::from_nvlink`).
    pub interconnect: Option<v1::InterconnectClass>,
    /// Each function's newest runs there.
    pub times: HashMap<String, Vec<TimedRun>>,
    /// Its clock now, Unix ms.
    pub now_ms: i64,
    /// What a function none of whose runs it knows is timed by (cl-1024); none: a minute.
    pub references: Option<&'r References>,
    /// Each function as it times it (`Timed::function`) to the name a job gives it where the two differ: local code's
    /// `sha256:<manifest>/fn`, which its benchmarks are under, by the installs it lists.
    pub named: HashMap<String, String>,
}

/// Weights a machine has yet to land (cl-1282): all of them, and of them those its NFS drive holds, which it reads from there
/// and not from their origin.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fetch {
    pub bytes: u64,
    pub drive: u64,
}

impl Fetch {
    pub fn of(bytes: u64, drive: u64) -> Self {
        Fetch { bytes, drive: drive.min(bytes) }
    }

    /// No more than `most` bytes of it, its drive's share of them kept.
    fn at_most(self, most: u64) -> Self {
        match self.bytes > most {
            true => Fetch { bytes: most, drive: (u128::from(self.drive) * u128::from(most) / u128::from(self.bytes)) as u64 },
            false => self,
        }
    }
}

impl std::iter::Sum for Fetch {
    fn sum<I: Iterator<Item = Fetch>>(each: I) -> Self {
        each.fold(Fetch::default(), |all, one| Fetch { bytes: all.bytes + one.bytes, drive: all.drive + one.drive })
    }
}

/// How long `fetch` takes to land on a machine whose weights arrive at `link` and come off its NFS drive at `drive` (bytes a
/// millisecond; 0: none measured, read as fast as its link): each tier's bytes at its own rate (cl-1282).
pub fn fetch_ms(fetch: Fetch, link: f64, drive: f64) -> f64 {
    let drive = if drive > 0.0 { drive } else { link };
    (fetch.bytes - fetch.drive) as f64 / link + fetch.drive as f64 / drive
}

/// The most of `frame`'s first GPU's memory a run may use: its limit, where it has one. 0: no GPU.
pub fn card_memory(frame: &StatusFrame) -> u64 {
    frame.gpus.first().map_or(0, |gpu| match gpu.memory_limit_bytes {
        0 => gpu.memory_bytes,
        limit => limit.min(gpu.memory_bytes),
    })
}

/// The download line: when it ends, ms from now, and when each repository in it lands.
#[derive(Clone, Debug, Default)]
pub struct Line {
    pub end_ms: f64,
    pub lands: HashMap<String, f64>,
}

impl Line {
    /// What of `models` takes `ms` to land (`Machine::fetch_ms`) fetched after what is in the line, from `from` at the soonest; and
    /// those already in it waited for: when the last of them lands.
    fn fetch(&mut self, models: &[String], ms: f64, from: f64) -> f64 {
        let mut end = models.iter().filter_map(|model| self.lands.get(model).copied()).fold(0.0, f64::max);
        if ms > 0.0 {
            self.end_ms = self.end_ms.max(from) + ms;
            end = end.max(self.end_ms);
        }
        for model in models.iter().filter(|model| !model.is_empty()) {
            let at = self.lands.entry(model.clone()).or_insert(end);
            *at = at.max(end);
        }
        end
    }
}

impl<'r> Machine<'r> {
    /// As `frame` pictures it, at `now_ms` on its clock, what it never ran timed by `references`.
    pub fn of(frame: &StatusFrame, now_ms: i64, references: &'r References) -> Self {
        let times = frame.times.iter().flatten().map(|timed| (timed.function.clone(), timed.runs.clone())).collect();
        Machine {
            gpus: frame.serving_gpus as usize,
            link: match frame.link_bytes_per_s > 0.0 {
                true => frame.link_bytes_per_s / 1e3,
                false => LINK,
            },
            drive: frame.drive_bytes_per_s.unwrap_or(0.0) / 1e3,
            card: frame.gpus.first().map(|gpu| gpu.name.clone()).unwrap_or_default(),
            memory: card_memory(frame),
            nvlink: frame.nvlink,
            interconnect: frame.interconnect,
            times,
            now_ms,
            references: Some(references),
            named: (frame.environments.iter())
                .filter(|installed| installed.manifest.starts_with("sha256:"))
                .flat_map(|installed| {
                    (installed.functions.iter())
                        .filter(|held| !held.timed_as.is_empty())
                        .map(move |held| (held.timed_as.clone(), format!("{}/{}", installed.manifest, held.entrypoint)))
                })
                .collect(),
        }
    }

    pub fn interconnect_class(&self) -> v1::InterconnectClass {
        self.interconnect.unwrap_or_else(|| v1::InterconnectClass::from_nvlink(self.nvlink))
    }

    /// How long `fetch` takes to land here (`fetch_ms`).
    pub fn fetch_ms(&self, fetch: Fetch) -> f64 {
        fetch_ms(fetch, self.link, self.drive)
    }

    /// The widths `KNOWN` or its benchmarks of this card at more GPUs prove for `function` (`named`, as a job names it), with
    /// their speed-ups.
    fn proven(&self, function: &str, named: &str, runs: Runs) -> Vec<(u32, f64)> {
        let mut proven = known(function, &self.card, self.nvlink);
        let names = [function, named];
        let benched = self.references.and_then(|references| {
            names.iter().filter(|name| !name.is_empty()).find_map(|name| references.speedup(name, &self.card, runs))
        });
        proven.extend(benched);
        proven
    }

    /// The widths a function whose install isn't here runs at, no count asked (cl-1107, the user-flow: cibo, 2× RTX 4090 not holding
    /// H3's code yet, was quoted its generate on one GPU, 335 s, where its install runs it on both, 196 s): one GPU, and each width
    /// more that `proven` shows on this card, up to its GPUs. None on a machine without GPUs.
    fn unheld(&self, function: &str, named: &str, runs: Runs) -> Vec<u32> {
        let mut widths = unheld_widths(self.gpus, 0);
        if !widths.is_empty() {
            widths.extend(
                self.proven(function, named, runs)
                    .into_iter()
                    .map(|(width, _)| width)
                    .filter(|width| *width as usize <= self.gpus),
            );
            widths.sort_unstable();
            widths.dedup();
        }
        widths
    }

    /// How `function` (as machines time it; `named` as the job names it) scales with its size here (`References::shape`): by `formula`,
    /// its own formula's times here at the sizes its runs ran, else by the exponents of its rows of this card.
    pub fn shape(&self, function: &str, named: &str, slot: Runs, formula: Vec<(JobSize, f64)>) -> Shape {
        let rows = |name: &&&str| self.references.is_some_and(|references| !name.is_empty() && !references.of(name).is_empty());
        match ([function, named].iter().find(rows), self.references) {
            (Some(name), Some(references)) => references.shape(name, &self.card, slot, formula),
            _ => Shape { formula, k: BTreeMap::new() },
        }
    }

    /// `function` (as machines time it; `named` as the job names it) timed here, else by the caller's runs of it (`prior`: on this
    /// machine, else on its card), else by the caller's other machines' runs of it on this card, else by its release's benchmark of this
    /// card, else by those runs on another card scaled to this one, else by its benchmark of another card scaled (`References`); every
    /// run scaled to `size` by `shape`; scaling as its benchmarks at more GPUs on this card say, else as `KNOWN` says for this card and
    /// link, until two widths ran here; and `widths`, every one its function declares (cl-1073: never narrowed). Its table is read at
    /// what `slot` runs (`References::estimate`); a machine with no GPU has no other machines' runs to go by, so past its own runs and
    /// the caller's, its CPU rows alone. With none of them its time is unknown.
    #[allow(clippy::too_many_arguments)]
    pub fn timed(
        &self,
        function: &str,
        named: &str,
        size: &JobSize,
        slot: Runs,
        shape: &Shape,
        prior: &[TimedRun],
        widths: Vec<u32>,
        warm: bool,
    ) -> (Time, Vec<u32>) {
        let known = self.proven(function, named, slot);
        let scaling = known
            .iter()
            .max_by_key(|(width, _)| *width)
            .map(|(width, speedup)| Scaling::of((1, *speedup), (*width, 1.0)))
            .or_else(|| Some(Scaling::for_interconnect(self.interconnect_class())));
        let runs = self.times.get(function).map_or(&[][..], Vec::as_slice);
        let mut time = time(runs, size, shape, scaling, warm);
        if time.basis == Basis::None {
            time = Time { basis: Basis::Prior, ..self::time(prior, size, shape, scaling, warm) };
            if time.one_ms.is_none() {
                time.basis = Basis::None;
            }
        }
        if time.basis == Basis::None
            && let Some(references) = self.references
        {
            // A release's rows are its package's (`org/pkg/fn`), local code's its manifest's (`sha256:<hex>/fn`): the job's name.
            let names = [function, named];
            // Runs before tables: the caller's machines' on this card; then the function's estimate; then their runs on another card.
            let benched = (names.iter().filter(|name| !name.is_empty()))
                .find_map(|name| references.estimate(name, &self.card, self.memory, size, slot, warm))
                .map(|pick| (pick.ms, pick.basis));
            let found = (references.elsewhere(function, &self.card, size, shape, warm, true).map(|ms| (ms, Basis::Prior)))
                .or(benched)
                .or_else(|| references.elsewhere(function, &self.card, size, shape, warm, false).map(|ms| (ms, Basis::Scaled)));
            if let Some((ms, basis)) = found {
                time = Time { one_ms: Some(ms), basis, ..time };
            }
        }
        (time, widths)
    }

    /// `queue` as `pack` sees it, in its order, and the download line it leaves: each waiting root's weights after those of the
    /// roots ahead of it.
    pub fn queue(&self, queue: &[Queued]) -> (Vec<Job>, Line) {
        let mut line = Line::default();
        // A root after another of its function here runs warm.
        let mut seen: HashSet<&str> = HashSet::new();
        let jobs = (queue.iter())
            .map(|root| {
                let warm = !root.function.is_empty() && !seen.insert(&root.function);
                // Timed as a job of it is (cl-1107, the user-flow: chocola's quote counted each H3 run ahead a minute, `None`, as its
                // install names local code, not by the `sha256:` name its benchmarks are under, while the job asked was timed 230 s).
                let named = self.named.get(&root.function).map_or("", String::as_str);
                let shape = self.shape(&root.function, named, Runs::default(), vec![]);
                let size = JobSize { declared: root.sized, ..root.size.clone() };
                let (time, widths) = self.timed(&root.function, named, &size, Runs::default(), &shape, &[], root.widths.clone(), warm);
                let mut job = Job { widths, one_ms: time.one_ms, scaling: time.scaling, ready_ms: Some(0.0), running: None };
                match root.running && !root.gpu_waits {
                    // On its GPUs: what it has left there, counted from when it took them (cl-1107); from its executor's start on a
                    // machine that doesn't say, where a root still fetching its weights counts all but done (cl-1073): its caller's
                    // clock says more.
                    true => {
                        let whole = job.ms(root.width);
                        let ran = match root.gpu_at_unix_ms.max(0) {
                            0 => match root.started_at_unix_ms {
                                0 => 0.0,
                                started => (self.now_ms - started).max(0) as f64,
                            },
                            took => (self.now_ms - took).max(0) as f64,
                        };
                        let clock = self.references.filter(|_| !root.run.is_empty()).and_then(|references| references.left.get(&root.run));
                        let left = match clock {
                            Some(left) if left.weights_only => whole.map(|whole| left.ms + whole),
                            Some(left) if left.ms > 0.0 => Some(left.ms),
                            _ => whole.map(|whole| (whole - ran).max(whole * OVERRUN)),
                        };
                        job.running = Some((root.width, left));
                    }
                    // Queued, or on its CPU alone while its GPU work waits (an orchestrator whose call waits for its weights or a GPU;
                    // cl-1107, the user-flow: chocola's quote left 47 s for 425 s of runs ahead, each started minutes before it had
                    // the GPU): all of it, once its weights are here, at the width it took, or, choosing, at the one its GPUs take as
                    // its first call goes (cl-1187).
                    false => {
                        if root.running && root.width > 0 && !root.chooses {
                            job.widths = vec![root.width];
                        }
                        job.ready_ms = Some(line.fetch(&root.models, self.fetch_ms(Fetch::of(root.bytes_left, root.drive_left)), 0.0));
                    }
                }
                job
            })
            .collect();
        (jobs, line)
    }
}

fn invalid(function: &str) -> v1::Reason {
    let message = format!("{function:?} is not org/package/function[@release] or sha256:<hex>/function");
    v1::Reason { code: "invalid_function".into(), message, origin: "request".into(), ..Default::default() }
}

/// `function` as `EstimateJob::function` names it: its code (`sha256:<hex>`, or a release's package), release (empty: any) and
/// callable.
fn named(function: &str) -> Option<(&str, &str, &str)> {
    if function.starts_with("sha256:") {
        let (code, entrypoint) = function.split_once('/').filter(|(code, e)| code.len() == 71 && !e.is_empty())?;
        return Some((code, "", entrypoint));
    }
    let (path, release) = function.split_once('@').unwrap_or((function, ""));
    match path.rsplit_once('/') {
        Some((package, entrypoint)) if package.contains('/') && !entrypoint.is_empty() => Some((package, release, entrypoint)),
        _ => None,
    }
}

/// The installation of `frame` holding code as a job names it: local code by its manifest's digest, a release by its package and
/// its release when one is named, else any release of it, whose widths and times are about its own. A built-in is the machine's own.
fn installed<'f>(frame: &'f StatusFrame, code: &str, release: &str) -> (Option<&'f v1::Environment>, bool) {
    let find = |held: &dyn Fn(&v1::Environment) -> bool| frame.environments.iter().rev().find(|e| held(e));
    if code.starts_with("sha256:") {
        let found = find(&|e| e.manifest == code);
        return (found, found.is_some());
    }
    match find(&|e| e.package == code && (release.is_empty() || e.release == release || crate::builtins::is_builtin(code))) {
        Some(found) => (Some(found), true),
        None => (find(&|e| e.package == code), false),
    }
}

/// The checkpoint of `model` that `frame`'s store holds: the one the job names, else the one of its repository this machine pulled,
/// the most of it held: the lane it chose for its card, which a run of it there reads again (cl-967: a job named one lane of its model,
/// the machine held another, and every quote there counted the named one's whole download).
fn held<'f>(frame: &'f StatusFrame, model: &v1::ModelRef) -> Option<&'f v1::Checkpoint> {
    let all = || frame.models.iter().flat_map(|m| m.checkpoints.iter().map(move |c| (m, c)));
    let named = all().find(|(_, c)| c.tree == model.checkpoint || c.manifest == model.checkpoint);
    let pulled = || all().filter(|(m, c)| !model.model.is_empty() && m.model == model.model && c.role != "lora").max_by_key(|(_, c)| c.held_bytes);
    named.or_else(pulled).map(|(_, c)| c)
}

/// `frame`'s disk for a job that reads `models`: what of those may go for a download makes no room for this one, which holds them as it
/// asks for the room. Counted, it was sent, refused and sent again without end (cl-1762).
pub fn disk_for(frame: &StatusFrame, models: &[v1::ModelRef]) -> Option<v1::Disk> {
    let own: BTreeMap<&str, u64> = models.iter().filter_map(|model| held(frame, model)).map(|held| (held.manifest.as_str(), held.going_bytes)).collect();
    let disk = frame.disk.as_ref()?;
    Some(v1::Disk { reclaimable_bytes: disk.reclaimable_bytes.saturating_sub(own.values().sum()), ..disk.clone() })
}

/// The bytes of `model` `frame`'s store lacks: of a checkpoint held in part, what the components the call reads lack, where its machine
/// says that (cl-1763), else what all of it lacks, no more than the call fetches of it; else all the call fetches of it (`ModelRef::bytes`).
fn absent(frame: &StatusFrame, model: &v1::ModelRef) -> Fetch {
    match held(frame, model) {
        // What the checkpoint lacks here, no more than the call fetches of it (cl-1071: its components, its objects no other slot reads).
        Some(checkpoint) if checkpoint.bytes > 0 => {
            if let Some((_, missing, drive)) = Some(&model.components).filter(|asked| !asked.is_empty()).and_then(|asked| v1::parts(&checkpoint.components, asked)) {
                return Fetch::of(missing, drive);
            }
            Fetch::of(checkpoint.bytes.saturating_sub(checkpoint.held_bytes), checkpoint.drive_bytes).at_most(model.bytes)
        }
        _ => Fetch::of(model.bytes, 0),
    }
}

/// The bytes of `model` a job of `function` fetches on `frame`'s machine (cl-967): none while an idle executor holds it loaded; else,
/// of what its function's newest run here read of it, those not here now; else what its held checkpoint lacks, no more than a run of
/// the function read of it elsewhere (`ModelRef::reads`). A lane's closure holds components a function never reads: counted whole,
/// a machine that ran it was quoted their download every time.
fn fetches(frame: &StatusFrame, function: &str, model: &v1::ModelRef) -> Fetch {
    let header = header(frame, model);
    if frame.node.resident.iter().any(|resident| resident.checkpoints.contains(&header)) {
        return Fetch::default();
    }
    let timed = frame.times.iter().flatten().find(|timed| !function.is_empty() && timed.function == function);
    let reads = timed.map_or(&[][..], |timed| timed.reads.as_slice());
    let here = (reads.iter().find(|read| read.checkpoint == header)).or_else(|| reads.iter().find(|read| !model.model.is_empty() && read.model == model.model));
    // Of what its runs here read of the checkpoint, what this slot reads (cl-1104: another box of the function reads other parts).
    match (here.map(|read| read.of(&model.components)), model.reads) {
        (Some(Some((_, missing, drive))), _) => Fetch::of(missing, drive),
        // A part no run of it here read: what its held checkpoint lacks, no more than the slot reads.
        (Some(None), _) | (None, 0) => absent(frame, model),
        (None, reads) => absent(frame, model).at_most(reads),
    }
}

/// What each of `job`'s models has to download on `frame`'s machine before a run of it, in their order: together its quote's `fetch_bytes`.
pub fn brings(frame: &StatusFrame, job: &EstimateJob) -> Vec<u64> {
    job.models.iter().map(|model| fetches(frame, &job.function, model).bytes).collect()
}

/// The bytes of `model` its machine still has to find room for on its disk before a call of it runs (cl-1175): none while an idle executor
/// holds it loaded; else what its held checkpoint lacks (`absent`), whatever a run of it read, but for what is being downloaded of it
/// already, as one fetched ahead is, which no queue lists (cl-1762).
fn lands(frame: &StatusFrame, model: &v1::ModelRef) -> u64 {
    let header = header(frame, model);
    if frame.node.resident.iter().any(|resident| resident.checkpoints.contains(&header)) {
        return 0;
    }
    let same = |operation: &&v1::Operation| operation.kind == "download" && !model.model.is_empty() && operation.subject.eq_ignore_ascii_case(&model.model);
    let under_way: u64 = frame.activity.iter().filter(same).map(|operation| operation.bytes_total).sum();
    absent(frame, model).bytes.saturating_sub(under_way)
}

/// Each of `job`'s models' `reads` not known yet (cl-967): the most a run of its function read of it on any of `frames`' machines.
/// Local code's function is known by its package only where it is installed: its machine's own reads count it.
pub fn learn_reads(frames: &[&StatusFrame], job: &mut EstimateJob) {
    let Some((code, _, entrypoint)) = named(&job.function).filter(|(code, ..)| !code.starts_with("sha256:")) else { return };
    let function = format!("{code}/{entrypoint}");
    for model in job.models.iter_mut().filter(|model| model.reads == 0 && !model.model.is_empty()) {
        model.reads = (frames.iter().flat_map(|frame| frame.times.iter().flatten()))
            .filter(|timed| timed.function == function)
            .flat_map(|timed| &timed.reads)
            .filter(|read| read.model == model.model)
            .filter_map(|read| read.of(&model.components).map(|(bytes, ..)| bytes))
            .max()
            .unwrap_or(0);
    }
}

/// `model`'s header as an executor that loaded it names it.
fn header(frame: &StatusFrame, model: &v1::ModelRef) -> String {
    held(frame, model).map_or(model.checkpoint.clone(), |c| c.manifest.clone())
}

/// True when `resident` represents GPU-VRAM residency (`level == "gpu"`).
fn is_gpu_level(level: &str) -> bool {
    level.eq_ignore_ascii_case("gpu")
}

/// True when `resident` represents Host-RAM residency (`level == "host"` or `"ram"`).
fn is_host_level(level: &str) -> bool {
    level.eq_ignore_ascii_case("host") || level.eq_ignore_ascii_case("ram")
}

/// Physical GPU indices on `frame` where ANY of `models` is warm in GPU VRAM (`level == "gpu"`).
fn gpu_warm_gpus(frame: &StatusFrame, models: &[v1::ModelRef]) -> HashSet<u32> {
    if models.is_empty() {
        return HashSet::new();
    }
    let wanted: HashSet<String> = models.iter().map(|m| header(frame, m)).collect();
    let mut gpus = HashSet::new();
    for r in frame.node.resident.iter().filter(|r| is_gpu_level(&r.level)) {
        if r.checkpoints.iter().any(|c| wanted.contains(c)) {
            if r.gpus.is_empty() {
                gpus.insert(0);
            } else {
                gpus.extend(r.gpus.iter().copied());
            }
        }
    }
    gpus
}

/// Physical GPU indices on `frame` where EVERY model in `models` is resident in GPU VRAM
/// (`level == "gpu"`, `#4474`).
fn gpu_resident_gpus(frame: &StatusFrame, models: &[v1::ModelRef]) -> HashSet<u32> {
    if models.is_empty() {
        return HashSet::new();
    }
    let headers: Vec<String> = models.iter().map(|m| header(frame, m)).collect();
    let mut by_gpu: HashMap<u32, HashSet<&str>> = HashMap::new();
    for r in frame.node.resident.iter().filter(|r| is_gpu_level(&r.level)) {
        let gpu_list: &[u32] = if r.gpus.is_empty() { &[0] } else { &r.gpus };
        for &g in gpu_list {
            let set = by_gpu.entry(g).or_default();
            for ckpt in &r.checkpoints {
                set.insert(ckpt.as_str());
            }
        }
    }
    by_gpu
        .into_iter()
        .filter(|(_, held)| headers.iter().all(|h| held.contains(h.as_str())))
        .map(|(g, _)| g)
        .collect()
}

/// Whether EVERY model in `models` is resident in Host RAM (`level == "host"`/`"ram"`, or also
/// `"gpu"` when `allow_gpu` is true).
fn host_resident(frame: &StatusFrame, models: &[v1::ModelRef], allow_gpu: bool) -> bool {
    if models.is_empty() {
        return false;
    }
    let loaded: HashSet<&String> = frame
        .node
        .resident
        .iter()
        .filter(|r| is_host_level(&r.level) || (allow_gpu && is_gpu_level(&r.level)))
        .flat_map(|r| &r.checkpoints)
        .collect();
    models.iter().all(|model| loaded.contains(&header(frame, model)))
}

/// Estimated PCIe reload penalty (ms) to restore `"host"`-resident `models` back into GPU VRAM
/// (always strictly `> 0` so VRAM-warm `"gpu"` machines outrank Host-RAM `"host"` machines, while
/// remaining faster than cold NVMe `cold_load_ms`, `#4474`).
fn host_reload_ms(frame: &StatusFrame, models: &[v1::ModelRef], cold_load_ms: f64) -> f64 {
    let total_bytes: u64 = models
        .iter()
        .map(|m| {
            held(frame, m)
                .map(|c| c.bytes)
                .filter(|&b| b > 0)
                .unwrap_or_else(|| m.bytes.max(m.reads))
        })
        .fold(0u64, u64::saturating_add);
    let raw = if total_bytes > 0 {
        (total_bytes as f64 / PCIE_HOST_RELOAD_BYTES_PER_MS).max(HOST_RELOAD_MIN_MS)
    } else {
        (cold_load_ms * HOST_RELOAD_FALLBACK_SHARE).max(HOST_RELOAD_MIN_MS)
    };
    if cold_load_ms > 0.0 {
        raw.min(cold_load_ms * 0.9).max(HOST_RELOAD_MIN_MS.min(cold_load_ms))
    } else {
        raw
    }
}

fn refused(code: &str, message: String) -> Option<v1::Reason> {
    Some(v1::Reason { code: code.into(), message, origin: "machine".into(), ..Default::default() })
}

/// When each of `jobs` would run on the machine `frame` pictures, were they all sent there now (`now_ms` on its clock), after its
/// queue: each one's install after those ahead of it, its absent weights' download after those ahead of it, then their load,
/// unless an idle executor holds them or a run of the same function goes before it there; packed on its GPUs as its scheduler packs
/// them.
pub fn quote(frame: &StatusFrame, now_ms: i64, jobs: &[EstimateJob], references: &References) -> Vec<Quote> {
    // An update going here waits for every root it holds to end, then installs, and nothing asked is sent before it has (cl-1073:
    // chartreux, so, held a run 20 minutes it was quoted to finish in 209 s): what is asked starts after both, on the machine as it
    // then is. Its preparation is its own: it waits that long for the machine first.
    if frame.update.as_ref().is_some_and(|update| !matches!(update.state.as_str(), "succeeded" | "failed" | "canceled")) {
        let machine = Machine::of(frame, now_ms, references);
        let (held, _) = machine.queue(frame.queue.as_deref().unwrap_or_default());
        // Unknown while any root it holds is untimed: so then is what is asked.
        let Some(drained) = pack(machine.gpus, &held).iter().try_fold(0.0, |end: f64, place| Some(end.max(place.finish_ms?))) else {
            let asks: Vec<EstimateJob> = jobs.iter().map(|job| EstimateJob { after_untimed: true, ..job.clone() }).collect();
            let after = StatusFrame { queue: None, update: None, ..frame.clone() };
            return quote(&after, now_ms, &asks, references);
        };
        let drained = (drained + INSTALL_MS) as u64;
        let after = StatusFrame { queue: None, update: None, ..frame.clone() };
        let asks: Vec<EstimateJob> = jobs.iter().map(|job| EstimateJob { after_ms: job.after_ms.saturating_sub(drained), ..job.clone() }).collect();
        return (quote(&after, now_ms, &asks, references).into_iter())
            .map(|mut quote| {
                if quote.fits {
                    (quote.start_ms, quote.finish_ms) = (quote.start_ms.map(|ms| ms + drained), quote.finish_ms.map(|ms| ms + drained));
                }
                quote
            })
            .collect();
    }
    let machine = Machine::of(frame, now_ms, references);
    let queue = frame.queue.as_deref().unwrap_or_default();
    let (mut packed, mut line) = machine.queue(queue);
    let mut plan_jobs: Vec<PlanQueueJob> = packed
        .drain(..)
        .enumerate()
        .map(|(idx, job)| {
            let q = queue.get(idx);
            let function = q.map(|r| r.function.clone()).unwrap_or_default();
            let tokens = q
                .map(|r| estimate_workload_tokens(&r.function, &r.size))
                .unwrap_or(0);
            let priority = q.map(|r| r.priority).unwrap_or_default();
            PlanQueueJob {
                job,
                priority,
                model_key: (!function.is_empty()).then_some(function),
                workload_tokens: tokens,
            }
        })
        .collect();
    let mut running_slots: usize = 0;
    let mut running_by_fn: HashMap<String, usize> = HashMap::new();
    let mut running_by_model: HashMap<String, usize> = HashMap::new();
    for root in queue.iter().filter(|root| root.running && !root.gpu_waits) {
        let w = (root.width as usize).max(1);
        running_slots = running_slots.saturating_add(w).min(machine.gpus);
        if !root.function.is_empty() {
            *running_by_fn.entry(root.function.clone()).or_insert(0) += w;
        }
        for model in &root.models {
            *running_by_model.entry(model.clone()).or_insert(0) += w;
        }
    }
    let mut assigned_idle_slots: usize = 0;
    let mut assigned_vram_by_fn: HashMap<String, usize> = HashMap::new();
    let mut warm: HashSet<String> = queue.iter().map(|root| root.function.clone()).filter(|function| !function.is_empty()).collect();
    // What its queue still brings onto its disk.
    let mut coming: u64 = queue.iter().map(|root| root.bytes_left).sum();
    let lost = frame.gpus.iter().any(|gpu| !gpu.out_of_service.is_empty());
    // Each code's install, once, after those ahead of it.
    let (mut installs, mut installing) = (0.0, HashMap::<&str, f64>::new());
    let mut asked: Vec<(Option<usize>, Quote)> = vec![];
    for job in jobs {
        let mut quote = Quote { key: job.key.clone(), ..Default::default() };
        let Some((code, release, entrypoint)) = named(&job.function) else {
            quote.refusal = Some(invalid(&job.function));
            asked.push((None, quote));
            continue;
        };
        let (installation, held) = installed(frame, code, release);
        let held_function = installation.and_then(|i| i.functions.iter().find(|f| f.entrypoint == entrypoint));
        let function = match held_function {
            Some(held) => held.timed_as.clone(),
            None if code.starts_with("sha256:") => String::new(),
            None => format!("{code}/{entrypoint}"),
        };
        // As machines time it: as its install here names it, else as another machine's of its code does (cl-1107).
        let timed_as = timed_as(frame, &job.function, references);
        let widths = match (job.gpus, held_function) {
            (0, Some(held)) => held.widths.iter().map(|width| (*width).min(machine.gpus as u32)).filter(|width| *width > 0).collect(),
            (0, None) => machine.unheld(&timed_as, &job.function, runs_of(&job.models)),
            _ => unheld_widths(machine.gpus, job.gpus),
        };
        // Warm: distinguish VRAM-resident (`level == "gpu"`) from Host-RAM (`level == "host"`) and
        // check per-GPU residency on multi-GPU pods so a cold idle sibling GPU is not misquoted as
        // VRAM-warm because a busy GPU holds the model (`#4474`).
        let vram_gpus = gpu_resident_gpus(frame, &job.models);
        let any_vram_gpus = gpu_warm_gpus(frame, &job.models);
        let idle_gpus = machine.gpus.saturating_sub(running_slots.saturating_add(assigned_idle_slots));
        let same_running = running_by_fn
            .get(&function)
            .copied()
            .unwrap_or(0)
            .max(
                job.models
                    .iter()
                    .filter_map(|m| running_by_model.get(&m.model).copied())
                    .max()
                    .unwrap_or(0),
            );
        let assigned_same = assigned_vram_by_fn.get(&function).copied().unwrap_or(0);
        let claimed_same = same_running.saturating_add(assigned_same);
        let multi_gpu_idle_sibling = machine.gpus > 1 && idle_gpus > 0;
        let vram_hit = if multi_gpu_idle_sibling {
            !job.models.is_empty() && vram_gpus.len() > claimed_same
        } else {
            (!function.is_empty() && warm.contains(&function)) || !vram_gpus.is_empty()
        };
        let hot = !function.is_empty()
            && if multi_gpu_idle_sibling {
                any_vram_gpus.len() > claimed_same
            } else {
                warm.contains(&function) || !any_vram_gpus.is_empty()
            };
        // Its runs scale as its formula does where it declares one (cl-1286): its times at the size asked and at its runs' sizes.
        let formula: Vec<(JobSize, f64)> = job.formula_ms.map(|ms| (job.size.clone(), ms)).into_iter().chain(job.formula_at.iter().cloned()).collect();
        let shape = machine.shape(&timed_as, &job.function, runs_of(&job.models), formula);
        let (time, widths) = machine.timed(&timed_as, &job.function, &job.size, runs_of(&job.models), &shape, &job.prior, widths, hot);
        // Its function's own formula over its rows (cl-1286), where no run of it here or on this card times it.
        let time = match (job.formula_ms, job.formula_basis) {
            (Some(ms), Some(basis)) if !matches!(time.basis, Basis::Measured | Basis::Prior) => Time { one_ms: Some(ms), basis, ..time },
            _ => time,
        };
        // This machine's own runs, which its frame doesn't time (a project's, cl-1047), measure it all the same.
        quote.basis = match (time.basis, job.prior_runs) {
            (Basis::Prior, 1..) => Basis::Measured,
            (basis, _) => basis,
        };
        quote.warm = hot && machine.times.get(&function).is_some_and(|runs| runs.iter().any(|run| !run.cold));
        // GPUs out of service (cl-935) leave too few for it: another machine runs it.
        let wanted = (job.gpus as usize).max(usize::from(job.gpu));
        if lost && wanted > machine.gpus {
            quote.refusal = refused("gpu_lost", format!("of this machine's GPUs, {} side by side are in service, and it needs {wanted}", machine.gpus));
            asked.push((None, quote));
            continue;
        }
        // Explicit `--gpus N` exceeding this machine's in-service GPU count cannot silently
        // downgrade to a narrower machine. Judge once the machine has reported its GPU count.
        let known_gpus = frame.booting.is_none() && (frame.node.phase.is_known() || !frame.gpus.is_empty() || frame.serving_gpus > 0);
        if job.gpus > 0 && known_gpus && (job.gpus as usize) > machine.gpus {
            let have = match machine.gpus {
                0 => "no GPUs in service".to_owned(),
                1 => "1 GPU in service".to_owned(),
                n => format!("{n} GPUs in service"),
            };
            let need = if job.gpus == 1 { "1 GPU".to_owned() } else { format!("{} GPUs", job.gpus) };
            quote.refusal = refused(INSUFFICIENT_GPUS, format!("it has {have}, and this run asked for {need}"));
            asked.push((None, quote));
            continue;
        }
        // A machine that says it has no GPU takes one that builds a model only on a time measured without one (cl-1279, Paul 11-18:
        // "why are you trying to place jobs on a machine that cannot run them?"; CPU rows are "for workloads that can run without a
        // GPU"): its own runs of it, or its CPU row. Never a minute assumed. One that hasn't said what it has isn't judged so.
        let gpuless = frame.gpus.is_empty() && frame.booting.is_none() && frame.node.phase.is_known();
        if job.gpu && gpuless && !matches!(quote.basis, Basis::Measured | Basis::Reference) {
            quote.refusal = match frame.node.gpu_problems.is_empty() {
                true => refused(NO_GPU, "it has no GPU, and this needs one".into()),
                false => refused(GPU_UNUSABLE, format!("it can't use its GPU: {}", frame.node.gpu_problems.join("; "))),
            };
            asked.push((None, quote));
            continue;
        }
        if let Some(room) = frame.files_memory_bytes.filter(|room| job.files_bytes > *room) {
            let size = |bytes: u64| if bytes < 1_000_000_000 { format!("{:.0} MB", bytes as f64 / 1e6) } else { format!("{:.1} GB", bytes as f64 / 1e9) };
            let said = format!("it has room for {} of an encrypted project's files, which it keeps only in memory, and this run needs up to {}", size(room), size(job.files_bytes));
            quote.refusal = refused(MEMORY_SMALL, said);
            asked.push((None, quote));
            continue;
        }
        // What a run ahead brings is not fetched twice. Its weights where the disk has no room for them beside what comes ahead of
        // them, after all the store could free (cl-1175, Paul 11-17: "stop them from trying to download models they cannot fit"): never
        // sent there, so none of them starts to download. Judged by what the machine lands before the run, never by what a run read.
        let coming_here = |model: &&v1::ModelRef| !line.lands.contains_key(&model.model);
        let lands: u64 = job.models.iter().filter(coming_here).map(|model| lands(frame, model)).sum();
        // What it said itself they take, as long as it holds no more than then: a hundredth more is what it read to say so.
        let told = job.disk.as_ref().filter(|told| told.worker_id == frame.node.worker_id && frame.node.models_bytes <= told.models_bytes + told.bytes / 100);
        let lands = told.map_or(lands, |told| lands.max(told.bytes));
        // One that brings nothing is short of nothing, however little is free.
        let lacks = |bytes| disk_for(frame, &job.models).map_or(0, |disk| disk.lacks(bytes));
        let short = if lands > 0 { lacks(lands.saturating_add(coming)) } else { 0 };
        if short > 0 {
            (quote.short_bytes, quote.fetch_bytes) = (short, lands);
            quote.refusal = refused("machine_disk_full", "its disk has no room for its models".into());
            asked.push((None, quote));
            continue;
        }
        coming += lands;
        let new: Fetch = job.models.iter().filter(coming_here).map(|model| fetches(frame, &function, model)).sum();
        quote.fits = true;
        // Its install after those ahead of it; its download after its install, as the machine resolves its weights once it is
        // built, and after those ahead of it.
        let install_end = match held {
            true => 0.0,
            false => *installing.entry(code).or_insert_with(|| {
                installs += INSTALL_MS;
                installs
            }),
        };
        let models: Vec<String> = job.models.iter().map(|model| model.model.clone()).collect();
        quote.fetch_bytes = new.bytes;
        let fetched = line.fetch(&models, machine.fetch_ms(new), install_end);
        let load = if job.models.is_empty() || vram_hit {
            0.0
        } else if host_resident(frame, &job.models, !multi_gpu_idle_sibling) {
            host_reload_ms(frame, &job.models, time.load_ms)
        } else {
            time.load_ms
        };
        if multi_gpu_idle_sibling {
            let take_w = widths.first().copied().unwrap_or(1) as usize;
            assigned_idle_slots = assigned_idle_slots.saturating_add(take_w);
            if vram_hit && !function.is_empty() {
                *assigned_vram_by_fn.entry(function.clone()).or_insert(0) += take_w;
            }
        }
        warm.insert(function.clone());
        let ready = install_end.max(fetched).max(job.after_ms as f64) + load;
        quote.prepare_ms = ready as u64;
        // After work whose end is unknown, its start is too.
        let ready_ms = (!job.after_untimed).then_some(ready);
        plan_jobs.push(PlanQueueJob {
            job: Job { widths, one_ms: time.one_ms, scaling: time.scaling, ready_ms, running: None },
            priority: job.priority,
            model_key: (!function.is_empty()).then_some(function),
            workload_tokens: estimate_workload_tokens(&timed_as, &job.size),
        });
        asked.push((Some(plan_jobs.len() - 1), quote));
    }
    let gpu_states: Vec<GpuPlanState> = if frame.gpus.is_empty() {
        (0..machine.gpus).map(GpuPlanState::idle).collect()
    } else {
        frame
            .gpus
            .iter()
            .enumerate()
            .map(|(i, g)| GpuPlanState {
                ordinal: i,
                free_ms: Some(0.0),
                out_of_service: !g.out_of_service.is_empty(),
                tier1_capable: g.tier1_capable,
                tier2_yield_eta_ms: g.tier2_yield_eta_ms,
                warm_keys: g
                    .residency
                    .as_ref()
                    .map(|r| r.warm_models.clone())
                    .unwrap_or_default(),
            })
            .collect()
    };
    let topology = PlanTopology {
        interconnect: machine.interconnect_class(),
        max_coalesce_batch: MAX_COALESCE_BATCH,
        max_interactive_consecutive: MAX_INTERACTIVE_CONSECUTIVE,
        prior_interactive_overtakes: 0,
        gpu_states_preseeded: false,
    };
    let placed = plan_queue(&plan_jobs, &gpu_states, &topology);
    (asked.into_iter())
        .map(|(at, mut quote)| {
            if let Some(place) = at.map(|at| placed[at].placed) {
                let ms = |at: Option<f64>| at.map(|ms| ms.max(0.0) as u64);
                (quote.width, quote.start_ms, quote.finish_ms) = (place.width, ms(place.start_ms), ms(place.finish_ms));
                quote.queue_position = place.position as u32;
            }
            quote
        })
        .collect()
}

/// How long the machine `frame` pictures stays busy with the roots it holds (cl-1107): when the last of them on its GPUs ends, packed
/// as its quotes pack them, ms from `now_ms`. None: none holds or waits for a GPU there, or one of them is untimed, so that is unknown.
pub fn busy_ms(frame: &StatusFrame, now_ms: i64, references: &References) -> Option<u64> {
    let machine = Machine::of(frame, now_ms, references);
    let (jobs, _) = machine.queue(frame.queue.as_deref().unwrap_or_default());
    let placed = pack(machine.gpus, &jobs);
    let ends: Option<Vec<f64>> = placed.iter().filter(|place| place.width > 0).map(|place| place.finish_ms).collect();
    ends?.into_iter().reduce(f64::max).map(|ms| ms.max(0.0) as u64)
}

/// `function`, as a job names it (`EstimateJob::function`), as machines time it (`Timed::function`): as `frame`'s install of its code
/// names it, else as another of the caller's machines' does (`References::timed_as`, cl-1107), else its code and callable. Empty: local
/// code nothing holds.
pub fn timed_as(frame: &StatusFrame, function: &str, references: &References) -> String {
    let Some((code, release, entrypoint)) = named(function) else { return String::new() };
    let (installation, _) = installed(frame, code, release);
    if let Some(held) = installation.and_then(|i| i.functions.iter().find(|f| f.entrypoint == entrypoint)) {
        return held.timed_as.clone();
    }
    let own = match code.starts_with("sha256:") {
        true => String::new(),
        false => format!("{code}/{entrypoint}"),
    };
    references.timed_as.get(function).cloned().unwrap_or(own)
}

/// `function`, as a job names it (`EstimateJob::function`), as the machine `frame` pictures times it (`Timed::function`): the name
/// its install of that code there gives it. None: it holds none.
pub fn timed_name(frame: &StatusFrame, function: &str) -> Option<String> {
    let (code, release, entrypoint) = named(function)?;
    let (installation, _) = installed(frame, code, release);
    (installation?.functions.iter())
        .find(|held| held.entrypoint == entrypoint)
        .map(|held| held.timed_as.clone())
        .filter(|name| !name.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame_with_gpus(total: u32, serving: u32, out_indices: &[u32]) -> StatusFrame {
        let gpus = (0..total)
            .map(|index| v1::Gpu {
                index,
                name: "NVIDIA H100".into(),
                memory_bytes: 80 << 30,
                out_of_service: if out_indices.contains(&index) {
                    "faulted".into()
                } else {
                    String::new()
                },
                ..Default::default()
            })
            .collect();
        StatusFrame {
            node: v1::NodeStatus { phase: v1::NodePhase::Ready, ..Default::default() },
            gpus,
            serving_gpus: serving,
            ..Default::default()
        }
    }

    fn sample_job(gpus: u32) -> EstimateJob {
        EstimateJob {
            key: "0".into(),
            function: "org/pkg/generate@1.0.0".into(),
            gpus,
            gpu: true,
            ..Default::default()
        }
    }

    #[test]
    fn quote_refuses_explicit_gpus_exceeding_healthy_serving_gpus() {
        let one_gpu = frame_with_gpus(1, 1, &[]);
        let two_gpu = frame_with_gpus(2, 2, &[]);
        let refs = References::default();

        let q1 = quote(&one_gpu, 1_000, &[sample_job(2)], &refs);
        assert_eq!(q1.len(), 1);
        assert!(!q1[0].fits);
        let refusal = q1[0].refusal.as_ref().expect("refusal");
        assert_eq!(refusal.code, INSUFFICIENT_GPUS);
        assert!(refusal.message.contains("1 GPU in service"));
        assert!(refusal.message.contains("2 GPUs"));

        let q2 = quote(&two_gpu, 1_000, &[sample_job(2)], &refs);
        assert_eq!(q2.len(), 1);
        assert!(q2[0].fits);
        assert_eq!(q2[0].width, 2);
    }

    /// cl-1585: only a machine that keeps an encrypted project's files in memory says how much room it has for them.
    /// What waits behind a run knows when it starts, though the machine never ran that function and its only benchmark is from before the
    /// function declared its steps. Not where the size alone says the time (`Queued::sized`).
    #[test]
    fn a_run_ahead_is_timed_by_a_benchmark_that_lacks_a_number() {
        let size = |values: &[(&str, f64)]| JobSize { values: values.iter().map(|(name, n)| ((*name).to_owned(), *n)).collect(), ..Default::default() };
        let mut refs = References::default();
        refs.add("h3", &[super::super::Benchmark { function: "generate".into(), gpu: "NVIDIA H100".into(), gpus: 1, warm_ms: 247_000, request: size(&[("seconds", 15.0)]), ..Default::default() }]);
        let start = |sized| {
            let ahead = Queued { function: "org/h3/generate".into(), size: size(&[("seconds", 15.0), ("steps", 8.0)]), sized, widths: vec![1], ..Default::default() };
            let frame = StatusFrame { queue: Some(vec![ahead]), ..frame_with_gpus(1, 1, &[]) };
            quote(&frame, 1_000, &[sample_job(1)], &refs).remove(0).start_ms
        };
        assert!(start(false).is_some_and(|ms| ms >= 247_000), "{:?}", start(false));
        assert_eq!(start(true), None);
    }

    #[test]
    fn a_machine_with_too_little_memory_for_a_runs_files_is_not_quoted() {
        let refs = References::default();
        let machine = |room| StatusFrame { files_memory_bytes: room, ..frame_with_gpus(1, 1, &[]) };
        let asks = |files_bytes| [EstimateJob { files_bytes, ..sample_job(0) }];
        for (room, files, fits) in [(Some(64 << 20), 512 << 20, false), (Some(0), 1, false), (Some(512 << 20), 512 << 20, true), (Some(0), 0, true), (None, 512 << 20, true)] {
            let quoted = quote(&machine(room), 1_000, &asks(files), &refs).remove(0);
            assert_eq!(quoted.fits, fits, "{room:?} {files}");
            assert_eq!(quoted.refusal.map(|refusal| refusal.code), (!fits).then(|| MEMORY_SMALL.to_owned()));
        }
    }

    /// Under what a disk keeps free, what is missing of that counts too (cl-1762); what brings nothing goes on.
    #[test]
    fn a_disk_under_its_reserve_is_short_of_that_too() {
        let disk = |free_bytes| Some(v1::Disk { total_bytes: 500, free_bytes, reserve_bytes: 50, ..Default::default() });
        let asks = |bytes| [EstimateJob { models: vec![v1::ModelRef { checkpoint: "sha256:a".into(), bytes, model: "org/model".into(), ..Default::default() }], ..sample_job(0) }];
        for (free, bytes, short) in [(80, 22, 0), (72, 22, 0), (71, 22, 1), (34, 22, 38), (34, 0, 0)] {
            let quoted = quote(&StatusFrame { disk: disk(free), ..frame_with_gpus(1, 1, &[]) }, 1_000, &asks(bytes), &References::default()).remove(0);
            assert_eq!((quoted.short_bytes, quoted.fits), (short, short == 0), "{free} {bytes}");
        }
        // What comes ahead of it takes room too, and isn't its own.
        let mut frame = StatusFrame { disk: disk(110), ..frame_with_gpus(1, 1, &[]) };
        frame.queue = Some(vec![v1::Queued { bytes_left: 40, ..Default::default() }]);
        let quoted = quote(&frame, 1_000, &asks(22), &References::default()).remove(0);
        assert_eq!((quoted.short_bytes, quoted.fetch_bytes), (2, 22));
        // Its own model, fetched ahead: that has taken its room and isn't in the list of models yet. Another's is no help.
        for (subject, short) in [("org/model", 0), ("org/other", 18)] {
            let coming = v1::Operation { kind: "download".into(), subject: subject.into(), bytes_done: 15, bytes_total: 22, ..Default::default() };
            let frame = StatusFrame { disk: disk(54), activity: vec![coming], ..frame_with_gpus(1, 1, &[]) };
            assert_eq!(quote(&frame, 1_000, &asks(22), &References::default())[0].short_bytes, short, "{subject}");
        }
        // What may go counts, but not where it's the job's own: it would be refused there, for good.
        let held = v1::Checkpoint { manifest: "sha256:own".into(), tree: "sha256:own".into(), bytes: 30, held_bytes: 30, going_bytes: 30, ..Default::default() };
        let mut frame = StatusFrame { disk: disk(54), models: vec![v1::Model { model: "org/own".into(), checkpoints: vec![held], ..Default::default() }], ..frame_with_gpus(1, 1, &[]) };
        frame.disk.as_mut().unwrap().reclaimable_bytes = 30;
        let mut both = asks(22);
        assert_eq!(quote(&frame, 1_000, &both, &References::default())[0].short_bytes, 0);
        both[0].models.push(v1::ModelRef { checkpoint: "sha256:own".into(), bytes: 30, model: "org/own".into(), ..Default::default() });
        assert_eq!(quote(&frame, 1_000, &both, &References::default())[0].short_bytes, 18);
        // A machine that refused it says what it takes there, until it holds more than then; it says nothing of another machine.
        let told = |worker_id: &str| [EstimateJob { disk: Some(v1::DiskNeeds { worker_id: worker_id.into(), models_bytes: 100, bytes: 30 }), ..asks(22)[0].clone() }];
        for (worker, models_bytes, short) in [("here", 100, 1), ("elsewhere", 100, 0), ("here", 122, 0)] {
            let mut frame = StatusFrame { disk: disk(79), ..frame_with_gpus(1, 1, &[]) };
            (frame.node.worker_id, frame.node.models_bytes) = ("here".into(), models_bytes);
            assert_eq!(quote(&frame, 1_000, &told(worker), &References::default())[0].short_bytes, short, "{worker} {models_bytes}");
        }
    }

    #[test]
    fn quote_preserves_gpu_lost_and_auto_width_and_refuses_cpu_only_explicit_gpus() {
        let refs = References::default();

        // Out-of-service GPU still reports `gpu_lost`.
        let degraded = frame_with_gpus(2, 1, &[1]);
        let q_lost = quote(&degraded, 1_000, &[sample_job(2)], &refs);
        assert!(!q_lost[0].fits);
        assert_eq!(q_lost[0].refusal.as_ref().unwrap().code, "gpu_lost");

        // Auto width (`gpus = 0`) still fits a healthy 1-GPU machine.
        let one_gpu = frame_with_gpus(1, 1, &[]);
        let q_auto = quote(&one_gpu, 1_000, &[sample_job(0)], &refs);
        assert!(q_auto[0].fits);
        assert_eq!(q_auto[0].width, 1);

        // Explicit `--gpus 1` on a ready CPU-only machine refuses cleanly with `insufficient_gpus`.
        let cpu_only = StatusFrame {
            node: v1::NodeStatus { phase: v1::NodePhase::Ready, ..Default::default() },
            ..Default::default()
        };
        let q_cpu = quote(&cpu_only, 1_000, &[sample_job(1)], &refs);
        assert!(!q_cpu[0].fits);
        assert_eq!(q_cpu[0].refusal.as_ref().unwrap().code, INSUFFICIENT_GPUS);

        // Unreported/booting frame is not prematurely judged as 0 GPUs.
        let unknown = StatusFrame::default();
        let q_unknown = quote(&unknown, 1_000, &[sample_job(2)], &refs);
        assert!(q_unknown[0].fits);
    }

    fn base_frame(gpus: u32, model_manifest: &str, load_ms: f64, run_ms: f64) -> StatusFrame {
        StatusFrame {
            node: v1::NodeStatus { phase: v1::NodePhase::Ready, ..Default::default() },
            serving_gpus: gpus,
            gpus: (0..gpus)
                .map(|index| v1::Gpu {
                    index,
                    name: "NVIDIA H100".into(),
                    memory_bytes: 80 << 30,
                    ..Default::default()
                })
                .collect(),
            environments: vec![v1::Environment {
                package: "org/h3".into(),
                release: "1.0.0".into(),
                functions: vec![v1::HeldFunction {
                    entrypoint: "generate".into(),
                    timed_as: "org/h3/generate".into(),
                    widths: vec![1],
                }],
                ..Default::default()
            }],
            models: vec![v1::Model {
                model: "org/h3-weights".into(),
                checkpoints: vec![v1::Checkpoint {
                    manifest: model_manifest.into(),
                    tree: model_manifest.into(),
                    role: "model".into(),
                    complete: Some(true),
                    bytes: 32_000_000_000,
                    held_bytes: 32_000_000_000,
                    ..Default::default()
                }],
                ..Default::default()
            }],
            times: Some(vec![
                v1::Timed {
                    function: "org/h3/generate".into(),
                    runs: vec![TimedRun { width: 1, ms: run_ms, load_ms, cold: false, ..Default::default() }],
                    ..Default::default()
                },
                v1::Timed {
                    function: "org/qwen/generate".into(),
                    runs: vec![TimedRun { width: 1, ms: 150_000.0, load_ms: 8_000.0, cold: false, ..Default::default() }],
                    ..Default::default()
                },
            ]),
            ..Default::default()
        }
    }

    fn h3_job(key: &str, manifest: &str) -> EstimateJob {
        EstimateJob {
            key: key.into(),
            function: "org/h3/generate@1.0.0".into(),
            gpu: true,
            models: vec![v1::ModelRef {
                checkpoint: manifest.into(),
                model: "org/h3-weights".into(),
                bytes: 32_000_000_000,
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    #[test]
    fn quote_distinguishes_gpu_vram_host_ram_and_cold_residency() {
        let manifest = "sha256:h3ckpt";
        let refs = References::default();
        let job = h3_job("0", manifest);

        let mut gpu_pod = base_frame(1, manifest, 12_000.0, 40_000.0);
        gpu_pod.node.resident.push(v1::Resident {
            checkpoints: vec![manifest.into()],
            gpus: vec![0],
            level: "gpu".into(),
        });

        let mut host_pod = base_frame(1, manifest, 12_000.0, 40_000.0);
        host_pod.node.resident.push(v1::Resident {
            checkpoints: vec![manifest.into()],
            gpus: vec![0],
            level: "host".into(),
        });

        let cold_pod = base_frame(1, manifest, 12_000.0, 40_000.0);

        let q_gpu = quote(&gpu_pod, 1_000, std::slice::from_ref(&job), &refs).remove(0);
        let q_host = quote(&host_pod, 1_000, std::slice::from_ref(&job), &refs).remove(0);
        let q_cold = quote(&cold_pod, 1_000, std::slice::from_ref(&job), &refs).remove(0);

        assert!(q_gpu.fits && q_host.fits && q_cold.fits);
        assert!(q_gpu.warm, "level == \"gpu\" must mark quote warm");
        assert!(!q_host.warm, "level == \"host\" must NOT masquerade as VRAM-warm");
        assert!(!q_cold.warm, "cold pod must not be warm");

        assert_eq!(q_gpu.prepare_ms, 0);
        assert_eq!(q_cold.prepare_ms, 12_000);
        assert!(
            q_host.prepare_ms > 0 && q_host.prepare_ms < q_cold.prepare_ms,
            "host-RAM pod must pay PCIe reload penalty strictly between 0 and cold load (got {})",
            q_host.prepare_ms
        );
        assert!(q_gpu.finish_ms < q_host.finish_ms && q_host.finish_ms < q_cold.finish_ms);
    }

    #[test]
    fn quote_respects_per_gpu_residency_on_multi_gpu_pods() {
        let manifest = "sha256:h3ckpt";
        let refs = References::default();
        let job = h3_job("0", manifest);

        // Case 1: 2x H100 where GPU 0 is BUSY running H3 (`resident` only on GPU 0), GPU 1 is idle & cold.
        let mut busy_same = base_frame(2, manifest, 12_000.0, 60_000.0);
        busy_same.node.resident.push(v1::Resident {
            checkpoints: vec![manifest.into()],
            gpus: vec![0],
            level: "gpu".into(),
        });
        busy_same.queue = Some(vec![v1::Queued {
            run: "r-h3".into(),
            function: "org/h3/generate".into(),
            widths: vec![1],
            running: true,
            width: 1,
            gpu_at_unix_ms: 1_000,
            models: vec!["org/h3-weights".into()],
            ..Default::default()
        }]);
        let q_cold_gpu1 = quote(&busy_same, 11_000, std::slice::from_ref(&job), &refs).remove(0);
        assert!(q_cold_gpu1.fits);
        assert!(!q_cold_gpu1.warm, "cold idle GPU 1 must NOT inherit warmth from busy GPU 0");
        assert_eq!(q_cold_gpu1.prepare_ms, 12_000);
        assert_eq!(q_cold_gpu1.start_ms, Some(12_000));

        // Case 2: 2x H100 where GPU 0 is BUSY running Qwen, while idle GPU 1 holds H3 warm in VRAM!
        let mut busy_other = base_frame(2, manifest, 12_000.0, 60_000.0);
        busy_other.node.resident.push(v1::Resident {
            checkpoints: vec![manifest.into()],
            gpus: vec![1],
            level: "gpu".into(),
        });
        busy_other.queue = Some(vec![v1::Queued {
            run: "r-qwen".into(),
            function: "org/qwen/generate".into(),
            widths: vec![1],
            running: true,
            width: 1,
            gpu_at_unix_ms: 1_000,
            models: vec!["org/qwen-weights".into()],
            ..Default::default()
        }]);
        let q_warm_gpu1 = quote(&busy_other, 11_000, std::slice::from_ref(&job), &refs).remove(0);
        assert!(q_warm_gpu1.fits);
        assert!(q_warm_gpu1.warm, "idle GPU 1 holding H3 in VRAM must be quoted warm");
        assert_eq!(q_warm_gpu1.prepare_ms, 0);
        assert_eq!(q_warm_gpu1.start_ms, Some(0));
    }

    #[test]
    fn quote_coalesces_warm_same_model_on_single_gpu_bounded_by_max_batch() {
        let manifest = "sha256:h3ckpt";
        let refs = References::default();
        let job = h3_job("0", manifest);

        // 1x H100 running H3 (30s left) with two 150s Qwen jobs queued behind it:
        // Engine's `Queue::order` coalesces the incoming H3 job immediately after the running H3.
        let mut frame = base_frame(1, manifest, 12_000.0, 40_000.0);
        frame.node.resident.push(v1::Resident {
            checkpoints: vec![manifest.into()],
            gpus: vec![0],
            level: "gpu".into(),
        });
        frame.queue = Some(vec![
            v1::Queued {
                run: "h3-1".into(),
                function: "org/h3/generate".into(),
                widths: vec![1],
                running: true,
                width: 1,
                gpu_at_unix_ms: 1_000,
                ..Default::default()
            },
            v1::Queued {
                run: "qwen-1".into(),
                function: "org/qwen/generate".into(),
                widths: vec![1],
                running: false,
                ..Default::default()
            },
            v1::Queued {
                run: "qwen-2".into(),
                function: "org/qwen/generate".into(),
                widths: vec![1],
                running: false,
                ..Default::default()
            },
        ]);

        // At now_ms = 11_000 (with gpu_at_unix_ms = 1_000), running h3-1 has 30_000ms left.
        let q = quote(&frame, 11_000, std::slice::from_ref(&job), &refs).remove(0);
        assert!(q.fits);
        assert_eq!(q.queue_position, 0, "coalesced H3 job runs ahead of queued Qwen jobs");
        assert_eq!(q.start_ms, Some(30_000));
        assert_eq!(q.finish_ms, Some(70_000));

        // When 4 consecutive H3 jobs already fill MAX_COALESCE_BATCH (1 running + 3 queued),
        // the 5th H3 job must NOT overtake queued Qwen!
        let mut capped = base_frame(1, manifest, 12_000.0, 40_000.0);
        capped.node.resident.push(v1::Resident {
            checkpoints: vec![manifest.into()],
            gpus: vec![0],
            level: "gpu".into(),
        });
        capped.queue = Some(vec![
            v1::Queued {
                run: "h3-1".into(),
                function: "org/h3/generate".into(),
                widths: vec![1],
                running: true,
                width: 1,
                gpu_at_unix_ms: 1_000,
                ..Default::default()
            },
            v1::Queued {
                run: "h3-2".into(),
                function: "org/h3/generate".into(),
                widths: vec![1],
                running: false,
                ..Default::default()
            },
            v1::Queued {
                run: "h3-3".into(),
                function: "org/h3/generate".into(),
                widths: vec![1],
                running: false,
                ..Default::default()
            },
            v1::Queued {
                run: "h3-4".into(),
                function: "org/h3/generate".into(),
                widths: vec![1],
                running: false,
                ..Default::default()
            },
            v1::Queued {
                run: "qwen-1".into(),
                function: "org/qwen/generate".into(),
                widths: vec![1],
                running: false,
                ..Default::default()
            },
        ]);
        let q_capped = quote(&capped, 11_000, std::slice::from_ref(&job), &refs).remove(0);
        assert!(q_capped.fits);
        assert!(
            q_capped.start_ms.unwrap() >= 30_000 + 3 * 40_000 + 150_000,
            "5th H3 job must wait behind qwen-1 once MAX_COALESCE_BATCH=4 is reached (got {:?})",
            q_capped.start_ms
        );
    }

    #[test]
    fn quote_schedules_queued_minimax_h3_shots_latency_first_on_two_gpu_machine() {
        let frame = StatusFrame {
            node: v1::NodeStatus { phase: v1::NodePhase::Ready, ..Default::default() },
            serving_gpus: 2,
            interconnect: Some(v1::InterconnectClass::PcieFast),
            gpus: (0..2)
                .map(|index| v1::Gpu {
                    index,
                    name: "NVIDIA H100 PCIe".into(),
                    memory_bytes: 80 << 30,
                    ..Default::default()
                })
                .collect(),
            environments: vec![v1::Environment {
                package: "cozy-creator/minimax-h3".into(),
                release: "1.0.0".into(),
                functions: vec![v1::HeldFunction {
                    entrypoint: "generate".into(),
                    timed_as: "cozy-creator/minimax-h3/generate".into(),
                    widths: vec![1, 2],
                }],
                ..Default::default()
            }],
            times: Some(vec![v1::Timed {
                function: "cozy-creator/minimax-h3/generate".into(),
                runs: vec![TimedRun {
                    width: 1,
                    ms: 260_000.0,
                    load_ms: 0.0,
                    cold: false,
                    ..Default::default()
                }],
                ..Default::default()
            }]),
            ..Default::default()
        };
        let video_size = JobSize {
            values: BTreeMap::from([
                ("width".into(), 1280.0),
                ("height".into(), 768.0),
                ("duration".into(), 10.0),
            ]),
            ..Default::default()
        };
        let jobs = vec![
            EstimateJob {
                key: "shot-1".into(),
                function: "cozy-creator/minimax-h3/generate@1.0.0".into(),
                gpu: true,
                size: video_size.clone(),
                ..Default::default()
            },
            EstimateJob {
                key: "shot-2".into(),
                function: "cozy-creator/minimax-h3/generate@1.0.0".into(),
                gpu: true,
                size: video_size,
                ..Default::default()
            },
        ];
        let quotes = quote(&frame, 10_000, &jobs, &References::default());
        assert_eq!(quotes.len(), 2);
        assert!(quotes[0].fits && quotes[1].fits);
        assert_eq!(quotes[0].width, 2, "shot-1 must be quoted at width=2 on 2x H100");
        assert_eq!(quotes[0].start_ms, Some(0));
        assert_eq!(quotes[1].width, 2, "shot-2 must be quoted at width=2 latency-first");
        assert_eq!(
            quotes[1].start_ms, quotes[0].finish_ms,
            "shot-2 must queue behind shot-1 instead of splitting 1+1"
        );
    }
}
