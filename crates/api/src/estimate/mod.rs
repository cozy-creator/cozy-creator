//! How a machine lays out its GPU work (cl-816, Paul 11-07), and when a job sent there would run (cl-967, Paul 11-12: "calcifer
//! could compute the quote on its end, if it has sufficient knowledge of each machine"): the one model its scheduler gives each root
//! its width by, and Calcifer quotes every machine by from the state it pushes (`quote`), one on its way included (cl-915). Roots
//! start in the order they are ready, acceptance breaking ties, on the GPUs free soonest; an older root waiting for GPUs keeps them
//! from younger ones. Each takes the declared width that finishes it soonest (cl-1187, Paul 11-17: "if one long job is using a single
//! GPU, and there's another free GPU, then minimax h3 should use that free GPU"): the widest that fits the GPUs free when it is ready,
//! unless the times of both it and the runs holding the others say that waiting for them and running wider ends sooner. With all of
//! its GPUs free it runs at its widest (cl-1073, Paul 11-16: "yes, always use parallelism when possible"). A machine's downloads and
//! installs each go one at a time in job order (Paul 11-12), so a job's weights come after
//! those of the jobs ahead of it. A function none of whose runs it knows is timed by the caller's runs of it, else by its release's
//! benchmarks (`References`, cl-1024); with neither its time is unknown, never a number assumed (cl-1279, 11-19), and so is the start
//! of whatever waits for the GPUs it holds.
use std::cmp::Ordering;

mod benchmarks;
mod pack;
mod quote;
mod width;

pub use benchmarks::{
    Benchmark, BenchmarkRanOn, Left, Pick, References, Runs, Shape, exponents, is_card,
    reference_key, runs_of, scaled,
};
pub use pack::{
    GpuPlanState, Job, MAX_COALESCE_BATCH, MAX_INTERACTIVE_CONSECUTIVE, PlanQueueJob,
    PlanTopology, Placed, PlannedPlacement, Scaling, pack, plan_queue,
};
pub use quote::{
    Fetch, GPU_UNUSABLE, HISTORY, INSUFFICIENT_GPUS, Line, MEMORY_SMALL, Machine, NO_GPU, PCIE_HOST_RELOAD_BYTES_PER_MS, Time,
    brings, busy_ms, card_memory, disk_for, fetch_ms, learn_reads, quote, time, timed_as, timed_name,
};
pub use width::{
    AutoWidthInput, DEFAULT_TE_RECLAIM_PENALTY_MS, TePoolPolicy, estimate_workload_tokens,
    max_auto_width_for_interconnect, min_tokens_for_width, sanitize_ulysses_degrees,
    select_auto_width,
};

/// An install the machine has not timed.
pub const INSTALL_MS: f64 = 120_000.0;
/// Weights' arrival, bytes a millisecond, until the machine has fetched enough to know its link.
pub const LINK: f64 = 100_000.0;

/// A job's preparation before it can start on a machine that holds nothing of it, with nothing ahead: its install, then its
/// weights' download at `link` (bytes a millisecond) and their load onto the GPUs.
pub fn prepare_ms(installed: bool, fetch: u64, link: f64, load_ms: f64) -> f64 {
    let install = if installed { 0.0 } else { INSTALL_MS };
    let load = match fetch {
        0 => 0.0,
        fetch => fetch as f64 / link + load_ms,
    };
    install + load
}

/// The widths a function runs at on `gpus` GPUs when its interface isn't held there: the count asked, else one GPU; none on a machine
/// without GPUs.
pub fn unheld_widths(gpus: usize, asked: u32) -> Vec<u32> {
    match (gpus, asked) {
        (0, _) => vec![],
        (_, 0) => vec![1],
        (held, asked) => vec![asked.min(held as u32)],
    }
}

/// `a` and `b` known, added.
fn plus(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    Some(a? + b?)
}

/// The later of two times, known when both are.
fn later(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    Some(a?.max(b?))
}

/// Two times in order, a known one before an unknown one.
pub fn sooner(a: Option<f64>, b: Option<f64>) -> Ordering {
    match (a, b) {
        (Some(a), Some(b)) => a.total_cmp(&b),
        (a, b) => a.is_none().cmp(&b.is_none()),
    }
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    match n % 2 {
        1 => sorted[n / 2],
        _ => (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0,
    }
}
