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
use std::{
    cmp::Ordering,
    collections::{BTreeMap, HashMap, HashSet},
};

use serde::{Deserialize, Serialize};

use crate::machine::{self as v1, Basis, EstimateJob, JobSize, Queued, Quote, StatusFrame, TimedRun};

/// An install the machine has not timed.
pub const INSTALL_MS: f64 = 120_000.0;
/// Weights' arrival, bytes a millisecond, until the machine has fetched enough to know its link.
pub const LINK: f64 = 100_000.0;
/// Why a machine with no GPU isn't quoted for a function that builds a model (`quote`): a `Quote::refusal`'s code.
pub const NO_GPU: &str = "no_gpu";
/// Why a machine with fewer GPUs in service than explicitly requested isn't quoted (`quote`): a `Quote::refusal`'s code.
pub const INSUFFICIENT_GPUS: &str = "insufficient_gpus";
/// Effective PCIe Host-RAM -> GPU-VRAM reload bandwidth (bytes per ms, ~16 GB/s) charged when a
/// model is demoted to `"host"` rather than resident in GPU VRAM (`"gpu"`, `#4474`).
pub const PCIE_HOST_RELOAD_BYTES_PER_MS: f64 = 16_000_000.0;
/// Fallback fraction of cold `load_ms` charged for `"host"`-resident models whose byte size is
/// unknown, ensuring VRAM-warm (`"gpu"`) pods strictly outrank host-RAM (`"host"`) pods.
const HOST_RELOAD_FALLBACK_SHARE: f64 = 0.25;
/// Minimum PCIe reload penalty (ms) for a `"host"`-resident model when `load_ms == 0.0`, so
/// truly VRAM-warm (`"gpu"`) machines always strictly beat `"host"` machines.
const HOST_RELOAD_MIN_MS: f64 = 500.0;
/// Maximum consecutive same-model jobs coalesced on a single-GPU machine (matching Engine's
/// `Queue::DEFAULT_MAX_COALESCE_BATCH`, `#4474`).
const MAX_COALESCE_BATCH: usize = 4;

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

/// One root's work. A time `None` is unknown: nothing measured relates to it.
#[derive(Clone, Debug)]
pub struct Job {
    /// The widths it runs at, smallest first; none: it holds no GPU.
    pub widths: Vec<u32>,
    /// Its time on one GPU, ms.
    pub one_ms: Option<f64>,
    pub scaling: Scaling,
    /// The soonest it can start, ms from now: when its preparation ends, and what it reads is made.
    pub ready_ms: Option<f64>,
    /// It runs: its width and the ms it has left.
    pub running: Option<(u32, Option<f64>)>,
}

impl Job {
    pub fn ms(&self, width: u32) -> Option<f64> {
        self.one_ms.map(|ms| ms * self.scaling.at(width))
    }
}

/// How a job goes faster with GPUs: the share of it that doesn't.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scaling {
    pub serial: f64,
}

impl Scaling {
    /// Until two widths have run: 2 GPUs near 1.8x, 4 near 3x, about what fast-linked cards do.
    pub const PRIOR: Scaling = Scaling { serial: 0.1 };

    /// Interconnect-calibrated default scaling prior when no measured multi-width runs or
    /// hardware `KNOWN` rows exist yet.
    pub fn for_interconnect(interconnect: v1::InterconnectClass) -> Self {
        match interconnect {
            v1::InterconnectClass::NvSwitchFull => Self { serial: 0.10 },
            v1::InterconnectClass::NvLinkIslands { .. } => Self { serial: 0.16 },
            v1::InterconnectClass::PcieFast => Self { serial: 0.22 },
            v1::InterconnectClass::PcieSlow => Self { serial: 0.32 },
        }
    }

    /// From its times at two widths. Allows `serial > 1.0` so measured multi-GPU slowdowns
    /// are represented honestly instead of clamping to a 1.0 tie (`cr-396` UL-9).
    pub fn of((a, at_a): (u32, f64), (b, at_b): (u32, f64)) -> Self {
        let (a, b, r) = (f64::from(a), f64::from(b), at_a / at_b);
        let under = (1.0 - 1.0 / a) - r * (1.0 - 1.0 / b);
        match under.abs() > f64::EPSILON && a != b {
            true => {
                let s = (r / b - 1.0 / a) / under;
                if s.is_finite() {
                    Scaling { serial: s.clamp(0.0, 4.0) }
                } else {
                    Self::PRIOR
                }
            }
            false => Self::PRIOR,
        }
    }

    pub fn at(self, width: u32) -> f64 {
        self.serial + (1.0 - self.serial) / f64::from(width.max(1))
    }
}

/// Where a job goes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Placed {
    pub width: u32,
    /// When it starts and ends, ms from now. None: unknown, as its own time is, or that of work it waits for.
    pub start_ms: Option<f64>,
    pub finish_ms: Option<f64>,
    /// Waiting jobs that start before it.
    pub position: usize,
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

/// When a GPU is free, ms from now. None: it is held by work of unknown length.
#[derive(Clone, Copy, Debug)]
struct Gpu {
    free_ms: Option<f64>,
}

/// `jobs` on `gpus` GPUs, in their order (running ones first, then by acceptance).
pub fn pack(gpus: usize, jobs: &[Job]) -> Vec<Placed> {
    let mut free = vec![Gpu { free_ms: Some(0.0) }; gpus];
    let mut placed = vec![Placed::default(); jobs.len()];
    for (at, job) in jobs.iter().enumerate() {
        if let Some((width, left)) = job.running {
            let width = width.min(gpus as u32);
            take(&mut free, width, Some(0.0), left);
            placed[at] = Placed { width, start_ms: Some(0.0), finish_ms: left, position: 0 };
        }
    }
    let mut waiting: Vec<usize> = (0..jobs.len()).filter(|&at| jobs[at].running.is_none()).collect();
    waiting.sort_by(|&a, &b| sooner(jobs[a].ready_ms, jobs[b].ready_ms).then(a.cmp(&b)));
    for (position, &at) in waiting.iter().enumerate() {
        placed[at] = Placed { position, ..place(&mut free, &jobs[at]) };
    }
    placed
}

/// Pack `jobs` on `gpus` GPUs, reflecting Engine's bounded warm-coalescing (`Queue::order`) on
/// single-GPU machines (`gpus == 1`) while preserving standard packing on multi-GPU machines
/// (`#4474`).
fn pack_warm_coalescing(
    gpus: usize,
    jobs: &[Job],
    keys: &[Option<String>],
    max_coalesce_batch: usize,
) -> Vec<Placed> {
    if gpus != 1 || jobs.is_empty() {
        return pack(gpus, jobs);
    }
    let mut free = vec![Gpu { free_ms: Some(0.0) }; gpus];
    let mut placed = vec![Placed::default(); jobs.len()];
    let mut active_key: Option<&str> = None;
    let mut active_served: usize = 0;
    for (at, job) in jobs.iter().enumerate() {
        if let Some((width, left)) = job.running {
            let width = width.min(gpus as u32);
            take(&mut free, width, Some(0.0), left);
            placed[at] = Placed { width, start_ms: Some(0.0), finish_ms: left, position: 0 };
            if let Some(k) = keys.get(at).and_then(Option::as_deref) {
                active_key = Some(k);
                active_served = active_served.saturating_add(1);
            }
        }
    }
    let mut remaining: Vec<usize> = (0..jobs.len()).filter(|&at| jobs[at].running.is_none()).collect();
    remaining.sort_by(|&a, &b| sooner(jobs[a].ready_ms, jobs[b].ready_ms).then(a.cmp(&b)));

    let mut position = 0usize;
    while !remaining.is_empty() {
        let gpu_free_ms = free[0].free_ms;
        let is_ready = |idx: usize| match (jobs[idx].ready_ms, gpu_free_ms) {
            (Some(r), Some(f)) => r <= f,
            (Some(_), None) => true,
            _ => false,
        };
        let pick_pos = if let Some(turn_key) = active_key {
            let has_other = remaining
                .iter()
                .any(|&idx| keys.get(idx).and_then(Option::as_deref) != Some(turn_key));
            if !has_other || active_served < max_coalesce_batch {
                remaining.iter().position(|&idx| {
                    keys.get(idx).and_then(Option::as_deref) == Some(turn_key) && is_ready(idx)
                })
            } else {
                // Batch cap reached while another model waits: rotate to the first ready job of
                // another model (even if more same-model jobs sit ahead of it in `remaining`),
                // falling back to `0` only if no other-model job is ready yet.
                remaining.iter().position(|&idx| {
                    keys.get(idx).and_then(Option::as_deref) != Some(turn_key) && is_ready(idx)
                })
            }
        } else {
            None
        };
        let pos = pick_pos.unwrap_or(0);
        let at = remaining.remove(pos);
        placed[at] = Placed { position, ..place(&mut free, &jobs[at]) };
        position += 1;
        let next_key = keys.get(at).and_then(Option::as_deref);
        if next_key.is_some() && next_key == active_key {
            active_served = active_served.saturating_add(1);
        } else {
            active_key = next_key;
            active_served = usize::from(next_key.is_some());
        }
    }
    placed
}

/// `job` on the GPUs of `free` free soonest, at the width `choose` gives it.
fn place(free: &mut [Gpu], job: &Job) -> Placed {
    let Some(width) = choose(free, job) else {
        return Placed { width: 0, start_ms: job.ready_ms, finish_ms: plus(job.ready_ms, job.ms(1)), position: 0 };
    };
    let ms = job.ms(width);
    let start_ms = take(free, width, job.ready_ms, ms);
    Placed { width, start_ms, finish_ms: plus(start_ms, ms), position: 0 }
}

/// The width of `job`'s that ends it soonest on `free` (cl-1187): the widest that fits the GPUs free when it is ready, unless waiting
/// for more and running wider ends sooner, which only its time and those of the jobs holding them can say; with none free, the one
/// that ends soonest, else starts soonest. An exact tie goes narrower (`cr-396` UL-9) so ties or slowdowns never waste extra GPUs.
/// None: it holds no GPU, or none of its widths fits the machine.
fn choose(free: &mut [Gpu], job: &Job) -> Option<u32> {
    free.sort_by(|a, b| sooner(a.free_ms, b.free_ms));
    let fits: Vec<u32> = job.widths.iter().copied().filter(|width| *width > 0 && *width as usize <= free.len()).collect();
    let start = |width: u32| later(job.ready_ms, free[width as usize - 1].free_ms);
    let end = |width: u32| plus(start(width), job.ms(width));
    let soonest = |widths: &mut dyn Iterator<Item = u32>| widths.min_by(|a, b| sooner(end(*a), end(*b)).then(sooner(start(*a), start(*b))).then(a.cmp(b)));
    let idle = free.iter().filter(|gpu| matches!((gpu.free_ms, job.ready_ms), (Some(free), Some(ready)) if free <= ready)).count();
    match fits.iter().copied().filter(|width| *width as usize <= idle).max() {
        Some(now) => soonest(&mut fits.iter().copied().filter(|width| *width == now || *width > now && end(*width).is_some())),
        None => soonest(&mut fits.iter().copied()),
    }
}

/// Default TE reclaim + next-request reload penalty (ms) charged when a multi-GPU gang preempts
/// a dedicated multi-TE GPU (e.g. 34 GiB Qwen3-VL on GPU `N-1`).
pub const DEFAULT_TE_RECLAIM_PENALTY_MS: f64 = 20_000.0;

/// Inputs for deterministic, 100% automatic multi-GPU Ulysses width selection shared verbatim
/// between Calcifer quoting (`api::estimate::quote`) and Engine scheduling (`engine::estimate`).
#[derive(Clone, Debug)]
pub struct AutoWidthInput<'a> {
    /// Truthful supported degrees from `Hello::parallel_capabilities` (e.g. `[1]` or `[1,2,4,7,8]`).
    pub supported_degrees: &'a [u32],
    /// Estimated total packed sequence tokens for this request.
    pub workload_tokens: usize,
    /// Estimated 1-GPU compute time (ms) from measured history or benchmarks.
    pub one_gpu_ms: Option<f64>,
    /// Optional measured scaling override; when `None`, uses `Scaling::for_interconnect`.
    pub scaling: Option<Scaling>,
    /// Probed once at startup via NVML.
    pub interconnect: v1::InterconnectClass,
    /// Total in-service GPUs on this node (`N`).
    pub total_gpus: usize,
    /// Dedicated multi-TE GPUs advertised in `Hello::dedicated_te_gpus` (e.g. `[3]` on 4x, `[7]` on 8x).
    pub dedicated_te_gpus: &'a [i32],
    /// Number of ready/queued GPU jobs (including this job) competing for GPUs right now.
    pub ready_queue_depth: usize,
    /// Estimated TE reclaim + future reload penalty if a dedicated TE GPU is preempted (ms).
    pub te_reclaim_penalty_ms: f64,
    /// Free-time schedule of all GPUs (ms from now; `None` = held by untimed work).
    pub gpu_free_ms: &'a [Option<f64>],
    /// Soonest this job can start (ms from now).
    pub ready_ms: Option<f64>,
    /// Optional model-declared minimum token floor on NVLink (`0` uses global interconnect default).
    pub min_tokens_nvlink: usize,
    /// Optional model-declared minimum token floor on PCIe (`0` uses global interconnect default).
    pub min_tokens_pcie: usize,
}

/// Minimum packed sequence tokens required before Ulysses width `w` is worthwhile on `interconnect`.
pub fn min_tokens_for_width(
    interconnect: v1::InterconnectClass,
    width: u32,
    min_tokens_nvlink: usize,
    min_tokens_pcie: usize,
) -> usize {
    if width <= 1 {
        return 0;
    }
    let base = match interconnect {
        v1::InterconnectClass::NvSwitchFull => match width {
            2 => 10_000,
            3 | 4 => 24_000,
            _ => 40_000,
        },
        v1::InterconnectClass::NvLinkIslands { island_size } => match width {
            2 => 10_000,
            w if w <= island_size => 24_000,
            3 | 4 => 40_000,
            _ => 72_000,
        },
        v1::InterconnectClass::PcieFast => match width {
            2 => 24_000,
            3 | 4 => 48_000,
            _ => 80_000,
        },
        v1::InterconnectClass::PcieSlow => match width {
            2 => 40_000,
            _ => usize::MAX,
        },
    };
    let model_floor = match interconnect {
        v1::InterconnectClass::NvSwitchFull | v1::InterconnectClass::NvLinkIslands { .. } => {
            min_tokens_nvlink
        }
        v1::InterconnectClass::PcieFast | v1::InterconnectClass::PcieSlow => min_tokens_pcie,
    };
    base.max(model_floor)
}

/// Maximum automatic Ulysses width allowed on `interconnect` for a node with `total_gpus`.
pub fn max_auto_width_for_interconnect(
    interconnect: v1::InterconnectClass,
    total_gpus: usize,
) -> u32 {
    let cap = match interconnect {
        v1::InterconnectClass::NvSwitchFull | v1::InterconnectClass::NvLinkIslands { .. } => {
            total_gpus
        }
        v1::InterconnectClass::PcieFast => total_gpus.min(4),
        v1::InterconnectClass::PcieSlow => total_gpus.min(2),
    };
    cap.max(1) as u32
}

/// Estimate total packed attention sequence tokens from canonical function name and [`JobSize`].
pub fn estimate_workload_tokens(function: &str, size: &JobSize) -> usize {
    if let Some(explicit) = size.get("tokens")
        && explicit >= 100.0
    {
        return explicit.round() as usize;
    }
    let mp = size.get("megapixels").or_else(|| {
        let w = size.get("width")?;
        let h = size.get("height")?;
        (w > 0.0 && h > 0.0).then_some((w * h) / 1_000_000.0)
    });
    let lower = function.to_ascii_lowercase();
    if lower.contains("minimax-h3-image") {
        // 32x32 pixel patches -> 1024 tokens / MP; add ~256 text tokens + reference image tokens.
        let target_toks = (mp.unwrap_or(1.0).max(0.25) * 1024.0).round() as usize;
        let refs = size.refs.unwrap_or(0) as usize;
        let per_ref_toks = target_toks.clamp(1024, 4096);
        return target_toks + 256 + refs.saturating_mul(per_ref_toks);
    }
    let video_frames = |default_frames: f64| -> f64 {
        size.get("frames")
            .or_else(|| {
                size.get("seconds")
                    .or_else(|| size.get("duration_s"))
                    .or_else(|| size.get("duration"))
                    .map(|s| (s * 24.0).round() + 1.0)
            })
            .unwrap_or(default_frames)
            .max(1.0)
    };
    if lower.contains("minimax-h3") {
        // 768p default ~0.98 MP, 4x temporal compression + ~25 tok/s audio + text.
        let mp_eff = mp.unwrap_or(0.98).max(0.25);
        let frames = video_frames(121.0);
        let t_lat = ((frames - 1.0).max(0.0) / 4.0).floor() + 1.0;
        let video_toks = (mp_eff * 1024.0 * t_lat).round() as usize;
        let audio_toks = ((frames / 24.0) * 25.0).round() as usize;
        let refs = size.refs.unwrap_or(0) as usize;
        return video_toks + audio_toks + 256 + refs.saturating_mul(1024);
    }
    if lower.contains("ltx-2.5") || lower.contains("ltx25") {
        // 32x32 spatial stride, 8x temporal stride + audio tokens.
        let mp_eff = mp.unwrap_or(1.0).max(0.25);
        let frames = video_frames(121.0);
        let t_lat = ((frames - 1.0).max(0.0) / 8.0).floor() + 1.0;
        let video_toks = (mp_eff * 1024.0 * t_lat).round() as usize;
        let audio_toks = ((frames / 24.0) * 25.0).round() as usize;
        return video_toks + audio_toks;
    }
    if lower.contains("kandinsky-6") {
        // 16x16 spatial patch*VAE stride, 4x temporal stride.
        let mp_eff = mp.unwrap_or(0.5).max(0.25);
        let frames = video_frames(121.0);
        let t_lat = ((frames - 1.0).max(0.0) / 4.0).floor() + 1.0;
        return (mp_eff * 4096.0 * t_lat).round() as usize;
    }
    let mp_eff = mp.unwrap_or(1.0).max(0.25);
    let frames = size.get("frames").unwrap_or(1.0).max(1.0);
    let t_lat = ((frames - 1.0).max(0.0) / 4.0).floor() + 1.0;
    (mp_eff * 1024.0 * t_lat).round() as usize
}

/// Single source of truth for valid Ulysses parallelism degrees on a machine with `max_gpus`
/// in-service GPUs (Owner decision 2026-12-18, `cl-1435`):
/// drops `0`, drops unsupported degree `3` (56/32/28 attention heads do not divide by 3) even
/// against an older runtime binary that still advertises it, clamps to `1..=max_gpus`, and
/// returns sorted, deduplicated degrees.
pub fn sanitize_ulysses_degrees(degrees: &[u32], max_gpus: u32) -> Vec<u32> {
    let mut sanitized: Vec<u32> = degrees
        .iter()
        .copied()
        .filter(|&d| d >= 1 && d <= max_gpus && d != 3)
        .collect();
    sanitized.sort_unstable();
    sanitized.dedup();
    sanitized
}

/// Resolved dedicated-TE GPU protection policy for a single job on a machine (Owner decision
/// 2026-12-18, `cl-1435`).
///
/// Resolved ONCE per job and consumed by every downstream path (candidate filtering, timed
/// scoring, untimed fallback, and [`pack_auto_on_devices`] range placement) so TE rules never
/// diverge across code paths.
///
/// When `compute_pool = total_gpus - dedicated_te_gpus.len()` is NOT a supported Ulysses degree
/// for this job (e.g. a 4-GPU node with `dedicated_te_gpus = [3]`, where `compute_pool = 3` is
/// unsupported), the policy disables TE reservation (`effective_te_gpus = &[]`,
/// `effective_penalty_ms = 0.0`, `compute_pool_cap = None`) so heavy video jobs use all 4 GPUs
/// (`width = 4`) instead of collapsing to `width = 2`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TePoolPolicy<'a> {
    /// Dedicated TE GPU ordinals actively protected for this job (`&[]` when TE protection is
    /// disabled because `compute_pool` is not a supported Ulysses degree).
    pub effective_te_gpus: &'a [i32],
    /// Reclaim/reload penalty (ms) applied if a lane touches `effective_te_gpus` (`0.0` when
    /// disabled).
    pub effective_penalty_ms: f64,
    /// Non-TE compute-pool width cap when `compute_pool` is itself a supported Ulysses degree
    /// (e.g. `Some(7)` on an 8-GPU node with `dedicated_te_gpus = [7]`); `None` otherwise.
    pub compute_pool_cap: Option<u32>,
}

impl<'a> TePoolPolicy<'a> {
    /// Resolve the dedicated-TE policy once for a job given `total_gpus`, interconnect width
    /// ceiling `max_cap`, supported Ulysses degrees, advertised `dedicated_te_gpus`, and
    /// configured `te_reclaim_penalty_ms`.
    pub fn resolve(
        total_gpus: usize,
        max_cap: u32,
        supported_degrees: &[u32],
        dedicated_te_gpus: &'a [i32],
        te_reclaim_penalty_ms: f64,
    ) -> Self {
        let compute_pool = total_gpus
            .saturating_sub(dedicated_te_gpus.len())
            .max(1) as u32;
        let compute_pool_is_supported = !dedicated_te_gpus.is_empty()
            && compute_pool < max_cap
            && compute_pool != 3
            && supported_degrees.contains(&compute_pool);
        if compute_pool_is_supported {
            Self {
                effective_te_gpus: dedicated_te_gpus,
                effective_penalty_ms: te_reclaim_penalty_ms.max(0.0),
                compute_pool_cap: Some(compute_pool),
            }
        } else {
            Self {
                effective_te_gpus: &[],
                effective_penalty_ms: 0.0,
                compute_pool_cap: None,
            }
        }
    }
}

/// Selected contiguous physical GPU range `start..start + width` and timing for placing a job.
struct ContiguousSelection {
    start: usize,
    effective_start_ms: Option<f64>,
    raw_start_ms: Option<f64>,
    touches_te: bool,
}

/// Best feasible contiguous physical GPU range `start..start + width` on `gpu_free` (skipping any
/// out-of-service device), preserving physical GPU ordinals and the resolved [`TePoolPolicy`].
///
/// When `allow_te_overflow` is `false` (used for multi-width compute jobs, `cl-1418`), if any
/// contiguous non-TE range of `width` GPUs exists (not touching `policy.effective_te_gpus` or
/// `out_of_service`), strictly choose the best non-TE contiguous range rather than dropping down
/// to steal an actively protected TE GPU while compute GPUs are busy; protected TE GPUs are only
/// reclaimed when no contiguous non-TE range of `width` exists (e.g. a solo full-node job whose
/// marginal speedup beats `policy.effective_penalty_ms`).
fn best_contiguous_range(
    gpu_free: &[Option<f64>],
    out_of_service: &[bool],
    policy: &TePoolPolicy<'_>,
    ready_ms: Option<f64>,
    width: u32,
    allow_te_overflow: bool,
) -> Option<ContiguousSelection> {
    let count = width as usize;
    if count == 0 || count > gpu_free.len() {
        return None;
    }
    let better = |cand: &ContiguousSelection, cur: &ContiguousSelection| {
        sooner(cand.effective_start_ms, cur.effective_start_ms)
            .then(sooner(cand.raw_start_ms, cur.raw_start_ms))
            .then(cand.touches_te.cmp(&cur.touches_te))
            .then(cand.start.cmp(&cur.start))
            == Ordering::Less
    };
    let mut best_clean: Option<ContiguousSelection> = None;
    let mut best_any: Option<ContiguousSelection> = None;
    for start in 0..=gpu_free.len() - count {
        let range = start..start + count;
        if range
            .clone()
            .any(|d| out_of_service.get(d).copied().unwrap_or(false))
        {
            continue;
        }
        let mut lane_free = Some(0.0);
        for d in range.clone() {
            lane_free = later(lane_free, gpu_free[d]);
        }
        let raw_start = later(ready_ms, lane_free);
        let uses_te = range
            .clone()
            .any(|d| policy.effective_te_gpus.contains(&(d as i32)));
        let effective_cost =
            raw_start.map(|s| s + if uses_te { policy.effective_penalty_ms } else { 0.0 });
        let cand = ContiguousSelection {
            start,
            effective_start_ms: effective_cost,
            raw_start_ms: raw_start,
            touches_te: uses_te,
        };
        if !uses_te && best_clean.as_ref().is_none_or(|cur| better(&cand, cur)) {
            best_clean = Some(ContiguousSelection {
                start: cand.start,
                effective_start_ms: cand.effective_start_ms,
                raw_start_ms: cand.raw_start_ms,
                touches_te: false,
            });
        }
        if best_any.as_ref().is_none_or(|cur| better(&cand, cur)) {
            best_any = Some(cand);
        }
    }
    if !allow_te_overflow {
        if let Some(clean) = best_clean {
            return Some(clean);
        }
    }
    best_any
}

/// Deterministic automatic Ulysses width selector (#4651 §3.3, Owner decision 2026-12-18, cl-1435).
///
/// Enforces:
/// 1. Truthful capability & interconnect-calibrated token-count floor (never slows down small jobs)
///    and single-source-of-truth sanitization via [`sanitize_ulysses_degrees`] (rejecting
///    unsupported degree `3` while keeping degree `7`).
/// 2. Dedicated multi-TE GPU protection resolved once via [`TePoolPolicy::resolve`] whenever
///    `compute_pool = N - dedicated_te_gpus.len()` is itself a supported Ulysses degree (e.g. `7`
///    on `8x` nodes with `dedicated_te_gpus = [7]`, where MiniMax-H3's 56 heads divide cleanly as
///    8 heads/GPU). On `4x` nodes where `compute_pool = 3` is unsupported, `TePoolPolicy` disables
///    TE reservation so heavy video jobs use all 4 GPUs (`width = 4`) instead of collapsing to
///    `width = 2` and wasting half the machine.
/// 3. Latency-first scheduling (Owner decision 2026-12-18): heavy multi-GPU-capable video shots
///    shard across available compute GPUs one shot at a time rather than splitting queued shots
///    concurrently 1+1, while single-GPU jobs and small image workloads below the token floor
///    stay width=1 and run concurrently across free GPUs.
/// 4. Physical contiguous-range placement matching Engine's GPU allocator (never pretends
///    non-contiguous free GPUs such as `{1, 3}` form a free width-2 gang).
pub fn select_auto_width(input: &AutoWidthInput<'_>) -> u32 {
    select_auto_width_with_out(input, &[])
}

fn select_auto_width_with_out(input: &AutoWidthInput<'_>, out_of_service: &[bool]) -> u32 {
    if input.total_gpus == 0 || input.supported_degrees.is_empty() {
        return 0;
    }
    let raw_free: Vec<Option<f64>> = if input.gpu_free_ms.is_empty() {
        vec![Some(0.0); input.total_gpus]
    } else {
        input.gpu_free_ms.to_vec()
    };
    let max_cap = max_auto_width_for_interconnect(input.interconnect, input.total_gpus)
        .min(raw_free.len() as u32);
    let sanitized = sanitize_ulysses_degrees(input.supported_degrees, max_cap);
    let policy = TePoolPolicy::resolve(
        input.total_gpus,
        max_cap,
        &sanitized,
        input.dedicated_te_gpus,
        input.te_reclaim_penalty_ms,
    );
    select_auto_width_with_policy(input, &raw_free, out_of_service, &sanitized, &policy)
}

fn select_auto_width_with_policy(
    input: &AutoWidthInput<'_>,
    raw_free: &[Option<f64>],
    out_of_service: &[bool],
    sanitized_degrees: &[u32],
    policy: &TePoolPolicy<'_>,
) -> u32 {
    let queue_depth = input.ready_queue_depth.max(1);
    let candidates: Vec<u32> = sanitized_degrees
        .iter()
        .copied()
        .filter(|&w| {
            if best_contiguous_range(raw_free, out_of_service, policy, input.ready_ms, w, false)
                .is_none()
            {
                return false;
            }
            if w == 1 {
                return true;
            }
            // Owner decision (2026-12-18): keep full latency-first compute-pool width for heavy
            // video shots instead of dividing by `queue_depth`; under queue pressure, cap to
            // `policy.compute_pool_cap` only when `compute_pool` is a supported degree (e.g. `7`
            // on 8x nodes) so dedicated multi-TE GPUs stay warm without wasting half of a 4x node.
            if let Some(cap) = policy.compute_pool_cap
                && queue_depth >= 2
                && w > cap
            {
                return false;
            }
            let floor = min_tokens_for_width(
                input.interconnect,
                w,
                input.min_tokens_nvlink,
                input.min_tokens_pcie,
            );
            input.workload_tokens >= floor
        })
        .collect();
    if candidates.is_empty() {
        return if best_contiguous_range(raw_free, out_of_service, policy, input.ready_ms, 1, false)
            .is_some()
        {
            1
        } else {
            0
        };
    }
    if candidates.len() == 1 {
        return candidates[0];
    }

    let scaling = input
        .scaling
        .unwrap_or_else(|| Scaling::for_interconnect(input.interconnect));

    // If 1-GPU compute time is known, minimize exact effective finish time (start + run + TE penalty)
    // across feasible contiguous physical ranges.
    if let Some(one_ms) = input.one_gpu_ms {
        let scored: Vec<(u32, Option<f64>, Option<f64>, bool)> = candidates
            .into_iter()
            .map(|w| {
                let Some(sel) =
                    best_contiguous_range(raw_free, out_of_service, policy, input.ready_ms, w, false)
                else {
                    return (w, None, None, false);
                };
                let eff_finish = sel
                    .effective_start_ms
                    .map(|cost| cost + one_ms * scaling.at(w));
                (w, eff_finish, sel.raw_start_ms, sel.touches_te)
            })
            .collect();
        return scored
            .into_iter()
            .min_by(|a, b| {
                sooner(a.1, b.1)
                    .then(sooner(a.2, b.2))
                    // Prefer keeping actively protected TE GPUs untouched on near-ties, then fewer
                    // GPUs so an exact tie or measured slowdown never wastes an extra GPU
                    // (`cr-396` UL-9).
                    .then(a.3.cmp(&b.3))
                    .then(a.0.cmp(&b.0))
            })
            .map(|(w, ..)| w)
            .unwrap_or(1);
    }

    // Untimed fallback: if any contiguous compute range is idle now, pick the widest candidate
    // that fits without blocking behind untimed work (`cl-1187`), obeying `policy`.
    let has_idle_range = |w: u32| -> bool {
        let count = w as usize;
        if count == 0 || count > raw_free.len() {
            return false;
        }
        (0..=raw_free.len() - count).any(|start| {
            (start..start + count).all(|d| {
                !out_of_service.get(d).copied().unwrap_or(false)
                    && !policy.effective_te_gpus.contains(&(d as i32))
                    && matches!((raw_free[d], input.ready_ms), (Some(f), Some(r)) if f <= r)
            })
        })
    };
    let pool = if let Some(cap) = policy.compute_pool_cap {
        let non_te: Vec<u32> = candidates
            .iter()
            .copied()
            .filter(|&w| w <= cap)
            .collect();
        if !non_te.is_empty() {
            non_te
        } else {
            candidates
        }
    } else {
        candidates
    };
    pool.iter()
        .copied()
        .filter(|&w| has_idle_range(w))
        .max()
        .or_else(|| pool.into_iter().max())
        .unwrap_or(1)
}

/// Pack `jobs` on `gpus` GPUs using [`select_auto_width`] for every multi-width job (sharing
/// exact token-floor, interconnect, dedicated-TE, and latency-first scheduling rules between
/// Calcifer quoting and Engine dispatch).
pub fn pack_auto(
    gpus: usize,
    jobs: &[Job],
    workload_tokens: &[usize],
    interconnect: v1::InterconnectClass,
    dedicated_te_gpus: &[i32],
) -> Vec<Placed> {
    pack_auto_on_devices(
        gpus,
        jobs,
        workload_tokens,
        interconnect,
        dedicated_te_gpus,
        None,
        &[],
    )
}

/// Like [`pack_auto`], optionally seeded with the exact physical per-device availability schedule
/// (`initial_device_free`, indexed by envelope GPU ordinal `0..gpus`) and `out_of_service` mask so
/// Engine's scheduler prices real contiguous physical lanes instead of non-contiguous free GPUs.
pub fn pack_auto_on_devices(
    gpus: usize,
    jobs: &[Job],
    workload_tokens: &[usize],
    interconnect: v1::InterconnectClass,
    dedicated_te_gpus: &[i32],
    initial_device_free: Option<&[Option<f64>]>,
    out_of_service: &[bool],
) -> Vec<Placed> {
    if gpus <= 1 || jobs.is_empty() {
        return pack(gpus, jobs);
    }
    let mut free: Vec<Option<f64>> = match initial_device_free {
        Some(schedule) if schedule.len() == gpus => schedule.to_vec(),
        _ => vec![Some(0.0); gpus],
    };
    let max_cap = max_auto_width_for_interconnect(interconnect, gpus).min(free.len() as u32);
    let mut placed = vec![Placed::default(); jobs.len()];
    for (at, job) in jobs.iter().enumerate() {
        if let Some((width, left)) = job.running {
            let width = width.min(gpus as u32);
            if initial_device_free.is_none() && width > 0 {
                let sanitized = sanitize_ulysses_degrees(&job.widths, max_cap);
                let policy = TePoolPolicy::resolve(
                    gpus,
                    max_cap,
                    &sanitized,
                    dedicated_te_gpus,
                    DEFAULT_TE_RECLAIM_PENALTY_MS,
                );
                if let Some(sel) = best_contiguous_range(
                    &free,
                    out_of_service,
                    &policy,
                    Some(0.0),
                    width,
                    false,
                ) {
                    for d in sel.start..sel.start + width as usize {
                        free[d] = left;
                    }
                }
            }
            placed[at] = Placed { width, start_ms: Some(0.0), finish_ms: left, position: 0 };
        }
    }
    let mut waiting: Vec<usize> = (0..jobs.len()).filter(|&at| jobs[at].running.is_none()).collect();
    waiting.sort_by(|&a, &b| sooner(jobs[a].ready_ms, jobs[b].ready_ms).then(a.cmp(&b)));
    for (position, &at) in waiting.iter().enumerate() {
        let job = &jobs[at];
        let sanitized = sanitize_ulysses_degrees(&job.widths, max_cap);
        let policy = TePoolPolicy::resolve(
            gpus,
            max_cap,
            &sanitized,
            dedicated_te_gpus,
            DEFAULT_TE_RECLAIM_PENALTY_MS,
        );
        let (width, allow_te_overflow) = if job.widths.len() > 1 {
            let this_ready = job.ready_ms;
            let ready_depth = waiting[position..]
                .iter()
                .filter(|&&idx| {
                    !jobs[idx].widths.is_empty()
                        && match (jobs[idx].ready_ms, this_ready) {
                            (Some(r), Some(t)) => r <= t + 1_000.0,
                            _ => idx == at,
                        }
                })
                .count()
                .max(1);
            let input = AutoWidthInput {
                supported_degrees: &job.widths,
                workload_tokens: workload_tokens.get(at).copied().unwrap_or(0),
                one_gpu_ms: job.one_ms,
                scaling: Some(job.scaling),
                interconnect,
                total_gpus: gpus,
                dedicated_te_gpus,
                ready_queue_depth: ready_depth,
                te_reclaim_penalty_ms: DEFAULT_TE_RECLAIM_PENALTY_MS,
                gpu_free_ms: &free,
                ready_ms: job.ready_ms,
                min_tokens_nvlink: 0,
                min_tokens_pcie: 0,
            };
            let w = select_auto_width_with_policy(&input, &free, out_of_service, &sanitized, &policy);
            (w, false)
        } else {
            let w = job
                .widths
                .first()
                .copied()
                .filter(|&w| w > 0 && w as usize <= gpus)
                .unwrap_or(0);
            (w, true)
        };
        let place_res = if width == 0 {
            Placed {
                width: 0,
                start_ms: job.ready_ms,
                finish_ms: plus(job.ready_ms, job.ms(1)),
                position,
            }
        } else if let Some(sel) = best_contiguous_range(
            &free,
            out_of_service,
            &policy,
            job.ready_ms,
            width,
            allow_te_overflow,
        ) {
            let ms = job.ms(width);
            let finish_ms = plus(sel.raw_start_ms, ms);
            for d in sel.start..sel.start + width as usize {
                free[d] = finish_ms;
            }
            Placed { width, start_ms: sel.raw_start_ms, finish_ms, position }
        } else {
            Placed {
                width: 0,
                start_ms: job.ready_ms,
                finish_ms: plus(job.ready_ms, job.ms(1)),
                position,
            }
        };
        placed[at] = place_res;
    }
    placed
}

/// Holds the `width` GPUs of `free` free soonest, from `ready` or once they are, for `ms`: when it starts.
fn take(free: &mut [Gpu], width: u32, ready: Option<f64>, ms: Option<f64>) -> Option<f64> {
    let width = (width as usize).min(free.len());
    if width == 0 {
        return ready;
    }
    free.sort_by(|a, b| sooner(a.free_ms, b.free_ms));
    let start = later(ready, free[width - 1].free_ms);
    free.iter_mut().take(width).for_each(|gpu| gpu.free_ms = plus(start, ms));
    start
}

/// The runs a time stands on, newest first, and of them those at one width.
pub const HISTORY: usize = 40;
const RECENT: usize = 5;
/// Within this share of a run's size, it is that size.
const SAME_SIZE: f64 = 0.15;
/// A running root past its time has at least this share of it left.
const OVERRUN: f64 = 0.1;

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
fn known(function: &str, card: &str, nvlink: bool) -> Vec<(u32, f64)> {
    KNOWN.iter()
        .filter(|row| (function == row.function || function.ends_with(&format!("/{}", row.function)))
            && card.contains(row.card) && nvlink == row.nvlink)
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

    fn of(&self, function: &str) -> &[Benchmark] {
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
        let related: Vec<(f64, &Benchmark, f64)> = cards.iter().filter_map(|card| Some((at(card)?, self.ratio(card, gpu)?.0))).map(|((ms, row), ratio)| (ms, row, ratio)).collect();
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
                let at = nearest(rows.iter().filter(|other| other.gpus == 1 && other.lane == row.lane && other.model == row.model && is_card(to, &other.gpu)).collect(), rows, &row.request, WARM)?.1;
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
    fn speedup(&self, function: &str, gpu: &str, runs: Runs) -> Option<(u32, f64)> {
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
    Runs { lane: main.map_or("", |model| model.lane.as_str()), model: main.map_or("", |model| model.model.as_str()), picked: main.is_some_and(|model| model.picked) }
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
fn switched(size: &JobSize, other: &JobSize) -> usize {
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
const PEAK: Read = Read { value: |row| row.peak_device_bytes.map(|bytes| bytes as f64), units: |size| units(size).into_iter().filter(|(name, _)| name != "steps").collect() };

/// `size`'s variables by name, those above 0: a switch off scales nothing.
fn units(size: &JobSize) -> Vec<(String, f64)> {
    size.values.iter().filter(|(_, n)| **n > 0.0).map(|(name, n)| (name.clone(), *n)).collect()
}

/// A value measured at `from` (named units), at `at`: times each unit both know, asked over measured, to its exponent in `k` (1 where
/// `k` has none: in proportion). At `from` itself, `value`.
pub fn scaled(at: &[(String, f64)], from: &[(String, f64)], value: f64, k: &BTreeMap<String, f64>) -> f64 {
    let each = at.iter().filter_map(|(name, to)| Some((to / from.iter().find(|(had, _)| had == name)?.1).powf(k.get(name).copied().unwrap_or(1.0))));
    value * each.product::<f64>()
}

/// How a value grows with each unit, from measurements of it, (named units, value) each, in groups that may differ by more than their
/// units (cards, lanes): each unit's exponent, the least-squares fit in log space of the rows' values on their units, each group
/// centred on its own mean; one no row has with the others, alone. Never below 0: more of a unit never takes less. A unit no group
/// varies in has none.
pub fn exponents(groups: &[Vec<(Vec<(String, f64)>, f64)>]) -> BTreeMap<String, f64> {
    let logged = |units: &[(String, f64)], names: &[&String]| names.iter().map(|name| Some(units.iter().find(|(had, _)| had == *name)?.1.ln())).collect::<Option<Vec<f64>>>();
    // Each group's rows with every one of `names`, as differences from the group's mean in log space.
    let centred = |names: &[&String]| -> Vec<(Vec<f64>, f64)> {
        let mut rows = vec![];
        for group in groups {
            let had: Vec<(Vec<f64>, f64)> = group.iter().filter(|(_, value)| *value > 0.0).filter_map(|(units, value)| Some((logged(units, names)?, value.ln()))).collect();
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
    let mut k: BTreeMap<String, f64> = solve(&centred(&names), names.len()).map(|k| names.iter().map(|name| (*name).clone()).zip(k).collect()).unwrap_or_default();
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
    let mut a: Vec<Vec<f64>> = (0..n).map(|i| (0..n).map(|j| rows.iter().map(|(x, _)| x[i] * x[j]).sum()).chain([rows.iter().map(|(x, y)| x[i] * y).sum()]).collect()).collect();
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
/// cold time alone is the conservative quote. No runs: unknown.
pub fn time(runs: &[TimedRun], size: &JobSize, shape: &Shape, known: Option<Scaling>, warm: bool) -> Time {
    let (cold, hot): (Vec<TimedRun>, Vec<TimedRun>) = runs.iter().cloned().partition(|run| run.cold);
    let runs: &[TimedRun] = match (warm, hot.is_empty(), cold.is_empty()) {
        (true, false, _) => &hot,
        (false, _, false) => &cold,
        _ => runs,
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
    let (width, ms) = by_width.iter().max_by_key(|(width, ms)| (ms.len(), std::cmp::Reverse(**width))).map(|(w, ms)| (*w, median(ms))).expect("a run");
    let loads: Vec<f64> = runs.iter().map(|run| run.load_ms).filter(|ms| *ms > 0.0).take(RECENT).collect();
    let load_ms = if loads.is_empty() { 0.0 } else { median(&loads) };
    Time { one_ms: Some(ms / scaling.at(width)), scaling, load_ms, basis: Basis::Measured }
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
    /// Dedicated multi-TE GPU ordinals reported by `cozy-runtime` (`Hello::dedicated_te_gpus`).
    pub dedicated_te_gpus: Vec<i32>,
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
            dedicated_te_gpus: frame.dedicated_te_gpus.clone(),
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
        let benched = self.references.and_then(|references| names.iter().filter(|name| !name.is_empty()).find_map(|name| references.speedup(name, &self.card, runs)));
        proven.extend(benched);
        proven
    }

    /// The widths a function whose install isn't here runs at, no count asked (cl-1107, the user-flow: cibo, 2× RTX 4090 not holding
    /// H3's code yet, was quoted its generate on one GPU, 335 s, where its install runs it on both, 196 s): one GPU, and each width
    /// more that `proven` shows on this card, up to its GPUs. None on a machine without GPUs.
    fn unheld(&self, function: &str, named: &str, runs: Runs) -> Vec<u32> {
        let mut widths = unheld_widths(self.gpus, 0);
        if !widths.is_empty() {
            widths.extend(self.proven(function, named, runs).into_iter().map(|(width, _)| width).filter(|width| *width as usize <= self.gpus));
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
    pub fn timed(&self, function: &str, named: &str, size: &JobSize, slot: Runs, shape: &Shape, prior: &[TimedRun], widths: Vec<u32>, warm: bool) -> (Time, Vec<u32>) {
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
                let (time, widths) = self.timed(&root.function, named, &root.size, Runs::default(), &shape, &[], root.widths.clone(), warm);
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
/// its release when one is named, else any release of it, whose widths and times are about its own.
fn installed<'f>(frame: &'f StatusFrame, code: &str, release: &str) -> (Option<&'f v1::Environment>, bool) {
    let find = |held: &dyn Fn(&v1::Environment) -> bool| frame.environments.iter().rev().find(|e| held(e));
    if code.starts_with("sha256:") {
        let found = find(&|e| e.manifest == code);
        return (found, found.is_some());
    }
    match find(&|e| e.package == code && (release.is_empty() || e.release == release)) {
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

/// The bytes of `model` `frame`'s store lacks: what its held checkpoint lacks of its closure, no more than the call fetches of it; else all
/// the call fetches of it (`ModelRef::bytes`).
fn absent(frame: &StatusFrame, model: &v1::ModelRef) -> Fetch {
    match held(frame, model) {
        // What the checkpoint lacks here, no more than the call fetches of it (cl-1071: its components, its objects no other slot reads).
        Some(checkpoint) if checkpoint.bytes > 0 => {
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

/// The bytes of `model` its machine lands on its disk before a call of it runs (cl-1175): none while an idle executor holds it loaded; else
/// what its held checkpoint lacks (`absent`), whatever a run of it read.
fn lands(frame: &StatusFrame, model: &v1::ModelRef) -> u64 {
    let header = header(frame, model);
    match frame.node.resident.iter().any(|resident| resident.checkpoints.contains(&header)) {
        true => 0,
        false => absent(frame, model).bytes,
    }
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
    let mut pack_keys: Vec<Option<String>> = queue
        .iter()
        .map(|root| (!root.function.is_empty()).then(|| root.function.clone()))
        .collect();
    let mut pack_tokens: Vec<usize> = queue
        .iter()
        .map(|root| estimate_workload_tokens(&root.function, &root.size))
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
    // What a download may take on its disk, and what its queue still brings into it.
    let room = frame.disk.as_ref().map_or(u64::MAX, v1::Disk::room);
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
            quote.refusal = refused(NO_GPU, "it has no GPU, and nothing measured says this runs without one".into());
            asked.push((None, quote));
            continue;
        }
        // What a run ahead brings is not fetched twice. Its weights where the disk has no room for them beside what comes ahead of
        // them, after all the store could free (cl-1175, Paul 11-17: "stop them from trying to download models they cannot fit"): never
        // sent there, so none of them starts to download. Judged by what the machine lands before the run, never by what a run read.
        let coming_here = |model: &&v1::ModelRef| !line.lands.contains_key(&model.model);
        let lands: u64 = job.models.iter().filter(coming_here).map(|model| lands(frame, model)).sum();
        if lands.saturating_add(coming) > room {
            quote.short_bytes = lands.saturating_add(coming) - room;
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
        packed.push(Job { widths, one_ms: time.one_ms, scaling: time.scaling, ready_ms, running: None });
        pack_tokens.push(estimate_workload_tokens(&timed_as, &job.size));
        pack_keys.push((!function.is_empty()).then_some(function));
        asked.push((Some(packed.len() - 1), quote));
    }
    let placed = if machine.gpus > 1 {
        pack_auto(
            machine.gpus,
            &packed,
            &pack_tokens,
            machine.interconnect_class(),
            &machine.dedicated_te_gpus,
        )
    } else {
        pack_warm_coalescing(machine.gpus, &packed, &pack_keys, MAX_COALESCE_BATCH)
    };
    (asked.into_iter())
        .map(|(at, mut quote)| {
            if let Some(place) = at.map(|at| placed[at]) {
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
    (installation?.functions.iter()).find(|held| held.entrypoint == entrypoint).map(|held| held.timed_as.clone()).filter(|name| !name.is_empty())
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
}

#[cfg(test)]
mod residency_tests {
    use super::*;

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
    fn pack_warm_coalescing_rotates_to_other_model_at_cap_even_when_more_same_model_precede_it() {
        // Queue: [h3-1(running, 30s left), h3-2, h3-3, h3-4, h3-5, qwen-1].
        // After h3-1..h3-4 hit MAX_COALESCE_BATCH = 4, `qwen-1` MUST rotate in ahead of `h3-5`!
        let jobs = vec![
            Job { widths: vec![1], one_ms: Some(40_000.0), scaling: Scaling::PRIOR, ready_ms: Some(0.0), running: Some((1, Some(30_000.0))) },
            Job { widths: vec![1], one_ms: Some(40_000.0), scaling: Scaling::PRIOR, ready_ms: Some(0.0), running: None },
            Job { widths: vec![1], one_ms: Some(40_000.0), scaling: Scaling::PRIOR, ready_ms: Some(0.0), running: None },
            Job { widths: vec![1], one_ms: Some(40_000.0), scaling: Scaling::PRIOR, ready_ms: Some(0.0), running: None },
            Job { widths: vec![1], one_ms: Some(40_000.0), scaling: Scaling::PRIOR, ready_ms: Some(0.0), running: None },
            Job { widths: vec![1], one_ms: Some(150_000.0), scaling: Scaling::PRIOR, ready_ms: Some(0.0), running: None },
        ];
        let keys: Vec<Option<String>> = vec![
            Some("org/h3/generate".into()),
            Some("org/h3/generate".into()),
            Some("org/h3/generate".into()),
            Some("org/h3/generate".into()),
            Some("org/h3/generate".into()),
            Some("org/qwen/generate".into()),
        ];

        let placed = pack_warm_coalescing(1, &jobs, &keys, MAX_COALESCE_BATCH);
        // h3-2, h3-3, h3-4 take waiting positions 0, 1, 2 (finishing at 150s).
        assert_eq!(placed[1].position, 0);
        assert_eq!(placed[2].position, 1);
        assert_eq!(placed[3].position, 2);
        // qwen-1 rotates in at position 3 (start = 150s, finish = 300s), ahead of h3-5!
        assert_eq!(placed[5].position, 3, "qwen-1 must rotate in at MAX_COALESCE_BATCH");
        assert_eq!(placed[5].start_ms, Some(150_000.0));
        // h3-5 runs at position 4 (start = 300s), after qwen-1!
        assert_eq!(placed[4].position, 4, "h3-5 must wait behind qwen-1 after batch cap");
        assert_eq!(placed[4].start_ms, Some(300_000.0));
    }

    #[test]
    fn select_auto_width_enforces_token_floor_te_protection_queue_depth_and_interconnect() {
        // Owner decision (2026-12-18, cl-1435): supported Ulysses degrees drop 3 and keep 7.
        let h3_degrees = [1u32, 2, 4, 7, 8];
        let legacy_with_3 = [1u32, 2, 3, 4, 7, 8];
        let idle4 = [Some(0.0); 4];
        let idle8 = [Some(0.0); 8];

        // 1. minimax-h3-image 4 MP T2I (~4.3k tokens) stays single-GPU (zero All-to-All overhead).
        assert_eq!(
            select_auto_width(&AutoWidthInput {
                supported_degrees: &h3_degrees,
                workload_tokens: 4_352,
                one_gpu_ms: Some(12_000.0),
                scaling: None,
                interconnect: v1::InterconnectClass::NvSwitchFull,
                total_gpus: 4,
                dedicated_te_gpus: &[3],
                ready_queue_depth: 1,
                te_reclaim_penalty_ms: DEFAULT_TE_RECLAIM_PENALTY_MS,
                gpu_free_ms: &idle4,
                ready_ms: Some(0.0),
                min_tokens_nvlink: 10_000,
                min_tokens_pcie: 24_000,
            }),
            1
        );

        // 2. minimax-h3-image 16 MP (16.7k tokens) on 4x H100 NVLink -> auto width = 2.
        assert_eq!(
            select_auto_width(&AutoWidthInput {
                supported_degrees: &h3_degrees,
                workload_tokens: 16_700,
                one_gpu_ms: Some(40_000.0),
                scaling: None,
                interconnect: v1::InterconnectClass::NvSwitchFull,
                total_gpus: 4,
                dedicated_te_gpus: &[3],
                ready_queue_depth: 1,
                te_reclaim_penalty_ms: DEFAULT_TE_RECLAIM_PENALTY_MS,
                gpu_free_ms: &idle4,
                ready_ms: Some(0.0),
                min_tokens_nvlink: 10_000,
                min_tokens_pcie: 24_000,
            }),
            2
        );

        // 3. Owner decision (2026-12-18, cl-1435): Solo 15s (and 5s) H3 Turbo clip on 4x H200/H100
        //    with dedicated TE GPU 3 uses all 4 GPUs (`width = 4`), NEVER 3 and NEVER dropping to 2.
        assert_eq!(
            select_auto_width(&AutoWidthInput {
                supported_degrees: &h3_degrees,
                workload_tokens: 50_000,
                one_gpu_ms: Some(170_000.0),
                scaling: None,
                interconnect: v1::InterconnectClass::NvSwitchFull,
                total_gpus: 4,
                dedicated_te_gpus: &[3],
                ready_queue_depth: 1,
                te_reclaim_penalty_ms: DEFAULT_TE_RECLAIM_PENALTY_MS,
                gpu_free_ms: &idle4,
                ready_ms: Some(0.0),
                min_tokens_nvlink: 10_000,
                min_tokens_pcie: 24_000,
            }),
            4
        );
        assert_eq!(
            select_auto_width(&AutoWidthInput {
                supported_degrees: &h3_degrees,
                workload_tokens: 31_000,
                one_gpu_ms: Some(60_000.0),
                scaling: None,
                interconnect: v1::InterconnectClass::NvSwitchFull,
                total_gpus: 4,
                dedicated_te_gpus: &[3],
                ready_queue_depth: 1,
                te_reclaim_penalty_ms: DEFAULT_TE_RECLAIM_PENALTY_MS,
                gpu_free_ms: &idle4,
                ready_ms: Some(0.0),
                min_tokens_nvlink: 10_000,
                min_tokens_pcie: 24_000,
            }),
            4
        );

        // 4. Heavy 30-step non-turbo H3 solo on 4x H100 -> width = 4.
        assert_eq!(
            select_auto_width(&AutoWidthInput {
                supported_degrees: &h3_degrees,
                workload_tokens: 50_000,
                one_gpu_ms: Some(500_000.0),
                scaling: None,
                interconnect: v1::InterconnectClass::NvSwitchFull,
                total_gpus: 4,
                dedicated_te_gpus: &[3],
                ready_queue_depth: 1,
                te_reclaim_penalty_ms: DEFAULT_TE_RECLAIM_PENALTY_MS,
                gpu_free_ms: &idle4,
                ready_ms: Some(0.0),
                min_tokens_nvlink: 10_000,
                min_tokens_pcie: 24_000,
            }),
            4
        );

        // 5. Solo AND queued 15s H3 clips on 8x H100 with dedicated TE GPU 7 -> width = 7
        //    (56 heads / 7 = 8 heads/GPU; preserves warm dedicated TE GPU 7).
        for depth in [1usize, 4usize] {
            assert_eq!(
                select_auto_width(&AutoWidthInput {
                    supported_degrees: &h3_degrees,
                    workload_tokens: 50_000,
                    one_gpu_ms: Some(170_000.0),
                    scaling: None,
                    interconnect: v1::InterconnectClass::NvSwitchFull,
                    total_gpus: 8,
                    dedicated_te_gpus: &[7],
                    ready_queue_depth: depth,
                    te_reclaim_penalty_ms: DEFAULT_TE_RECLAIM_PENALTY_MS,
                    gpu_free_ms: &idle8,
                    ready_ms: Some(0.0),
                    min_tokens_nvlink: 10_000,
                    min_tokens_pcie: 24_000,
                }),
                7,
                "8x node with dedicated TE GPU 7 must keep 7-GPU Ulysses at depth={depth}"
            );
        }

        // 6. Owner decision (2026-12-18, cl-1435): 4x queued heavy video shots on 4x H100/H200
        //    schedule latency-first across all 4 GPUs (`width = 4`), NEVER 3 and NEVER 2.
        assert_eq!(
            select_auto_width(&AutoWidthInput {
                supported_degrees: &h3_degrees,
                workload_tokens: 50_000,
                one_gpu_ms: Some(170_000.0),
                scaling: None,
                interconnect: v1::InterconnectClass::NvSwitchFull,
                total_gpus: 4,
                dedicated_te_gpus: &[3],
                ready_queue_depth: 4,
                te_reclaim_penalty_ms: DEFAULT_TE_RECLAIM_PENALTY_MS,
                gpu_free_ms: &idle4,
                ready_ms: Some(0.0),
                min_tokens_nvlink: 10_000,
                min_tokens_pcie: 24_000,
            }),
            4
        );

        // 7. 4x RTX 4090 PcieSlow caps auto width at 2 instead of thrashing PCIe.
        assert_eq!(
            select_auto_width(&AutoWidthInput {
                supported_degrees: &h3_degrees,
                workload_tokens: 50_000,
                one_gpu_ms: Some(300_000.0),
                scaling: None,
                interconnect: v1::InterconnectClass::PcieSlow,
                total_gpus: 4,
                dedicated_te_gpus: &[3],
                ready_queue_depth: 1,
                te_reclaim_penalty_ms: DEFAULT_TE_RECLAIM_PENALTY_MS,
                gpu_free_ms: &idle4,
                ready_ms: Some(0.0),
                min_tokens_nvlink: 10_000,
                min_tokens_pcie: 24_000,
            }),
            2
        );

        // 8. Cold untimed 4x H200 (before first TimedRun) picks width = 4 (both solo and queued),
        //    even when a stale runtime advertises degree 3 (defense-in-depth).
        for (degrees, depth) in [(&h3_degrees[..], 1usize), (&h3_degrees[..], 2usize), (&legacy_with_3[..], 1usize), (&legacy_with_3[..], 3usize)] {
            assert_eq!(
                select_auto_width(&AutoWidthInput {
                    supported_degrees: degrees,
                    workload_tokens: 50_000,
                    one_gpu_ms: None,
                    scaling: None,
                    interconnect: v1::InterconnectClass::NvSwitchFull,
                    total_gpus: 4,
                    dedicated_te_gpus: &[3],
                    ready_queue_depth: depth,
                    te_reclaim_penalty_ms: DEFAULT_TE_RECLAIM_PENALTY_MS,
                    gpu_free_ms: &idle4,
                    ready_ms: Some(0.0),
                    min_tokens_nvlink: 10_000,
                    min_tokens_pcie: 24_000,
                }),
                4,
                "4x node must pick width=4 (never 3 or 2) for degrees={degrees:?}, depth={depth}"
            );
        }

        // 9. Defense-in-depth: even on a 3-GPU node with a stale runtime advertising degree 3,
        //    degree 3 is strictly rejected and falls back to width = 2.
        assert_eq!(
            select_auto_width(&AutoWidthInput {
                supported_degrees: &legacy_with_3,
                workload_tokens: 50_000,
                one_gpu_ms: Some(170_000.0),
                scaling: None,
                interconnect: v1::InterconnectClass::NvSwitchFull,
                total_gpus: 3,
                dedicated_te_gpus: &[],
                ready_queue_depth: 1,
                te_reclaim_penalty_ms: DEFAULT_TE_RECLAIM_PENALTY_MS,
                gpu_free_ms: &[Some(0.0); 3],
                ready_ms: Some(0.0),
                min_tokens_nvlink: 10_000,
                min_tokens_pcie: 24_000,
            }),
            2
        );
    }

    #[test]
    fn pack_auto_schedules_queued_video_shots_latency_first_on_two_gpu_nodes() {
        // Owner decision (2026-12-18): 2 queued MiniMax H3 video shots on 2x H100 (both PCIe
        // like `rinslet` and NVLink like `kamiomi`) must run one shot at a time at width=2
        // instead of splitting 1+1.
        for interconnect in [
            v1::InterconnectClass::PcieFast,
            v1::InterconnectClass::NvSwitchFull,
            v1::InterconnectClass::PcieSlow,
        ] {
            let scaling = Scaling::for_interconnect(interconnect);
            let one_ms = 260_000.0;
            let jobs = vec![
                Job {
                    widths: vec![1, 2],
                    one_ms: Some(one_ms),
                    scaling,
                    ready_ms: Some(0.0),
                    running: None,
                },
                Job {
                    widths: vec![1, 2],
                    one_ms: Some(one_ms),
                    scaling,
                    ready_ms: Some(0.0),
                    running: None,
                },
            ];
            let tokens = vec![92_000, 92_000];
            let placed = pack_auto(2, &jobs, &tokens, interconnect, &[]);
            assert_eq!(placed[0].width, 2, "shot 1 must run sharded on both GPUs ({interconnect:?})");
            assert_eq!(placed[0].start_ms, Some(0.0));
            assert_eq!(placed[1].width, 2, "shot 2 must wait and run sharded at width=2 ({interconnect:?})");
            assert_eq!(
                placed[1].start_ms, placed[0].finish_ms,
                "shot 2 must start after shot 1 finishes instead of splitting 1+1 ({interconnect:?})"
            );
            assert!(
                placed[0].finish_ms.unwrap() < one_ms,
                "first shot must finish strictly faster than 1-GPU execution ({interconnect:?})"
            );
        }

        // Cold untimed pod (before any TimedRun is recorded in engine journal): BOTH shot 1 and
        // queued shot 2 keep width=2 so lookahead prepares degree-2, not degree-1.
        let untimed_jobs = vec![
            Job {
                widths: vec![1, 2],
                one_ms: None,
                scaling: Scaling::for_interconnect(v1::InterconnectClass::PcieFast),
                ready_ms: Some(0.0),
                running: None,
            },
            Job {
                widths: vec![1, 2],
                one_ms: None,
                scaling: Scaling::for_interconnect(v1::InterconnectClass::PcieFast),
                ready_ms: Some(0.0),
                running: None,
            },
        ];
        let untimed = pack_auto(
            2,
            &untimed_jobs,
            &[50_000, 50_000],
            v1::InterconnectClass::PcieFast,
            &[],
        );
        assert_eq!(untimed[0].width, 2, "cold untimed shot 1 must take width=2");
        assert_eq!(untimed[1].width, 2, "cold untimed queued shot 2 must plan width=2");

        // cl-1187 preservation: if a long 1-GPU job already holds GPU 0 (200s left) and GPU 1 is
        // idle, a 170s video shot starts immediately on GPU 1 (width=1 finishes at 170s < 293.5s).
        let long_busy_jobs = vec![
            Job {
                widths: vec![1],
                one_ms: Some(250_000.0),
                scaling: Scaling::PRIOR,
                ready_ms: Some(0.0),
                running: Some((1, Some(200_000.0))),
            },
            Job {
                widths: vec![1, 2],
                one_ms: Some(170_000.0),
                scaling: Scaling::for_interconnect(v1::InterconnectClass::NvSwitchFull),
                ready_ms: Some(0.0),
                running: None,
            },
        ];
        let long_busy = pack_auto(
            2,
            &long_busy_jobs,
            &[1_024, 50_000],
            v1::InterconnectClass::NvSwitchFull,
            &[],
        );
        assert_eq!(long_busy[1].width, 1);
        assert_eq!(long_busy[1].start_ms, Some(0.0));

        // Conversely, if GPU 0 has only 5s left, waiting 5s to run at width=2 (98.5s < 170s) wins.
        let short_busy_jobs = vec![
            Job {
                widths: vec![1],
                one_ms: Some(15_000.0),
                scaling: Scaling::PRIOR,
                ready_ms: Some(0.0),
                running: Some((1, Some(5_000.0))),
            },
            Job {
                widths: vec![1, 2],
                one_ms: Some(170_000.0),
                scaling: Scaling::for_interconnect(v1::InterconnectClass::NvSwitchFull),
                ready_ms: Some(0.0),
                running: None,
            },
        ];
        let short_busy = pack_auto(
            2,
            &short_busy_jobs,
            &[1_024, 50_000],
            v1::InterconnectClass::NvSwitchFull,
            &[],
        );
        assert_eq!(short_busy[1].width, 2);
        assert_eq!(short_busy[1].start_ms, Some(5_000.0));
    }

    #[test]
    fn pack_auto_schedules_queued_video_shots_latency_first_on_four_and_eight_gpu_nodes() {
        let scaling = Scaling::for_interconnect(v1::InterconnectClass::NvSwitchFull);
        // Owner decision (2026-12-18, cl-1435): 3-GPU Ulysses is unsupported (`[1, 2, 4, 7, 8]`),
        // so queued heavy H3 video shots on 4x H200/H100 (even with `dedicated_te_gpus = [3]`)
        // run latency-first across all 4 GPUs (`width = 4`), never 3 and never dropping to 2.
        let turbo_jobs = vec![
            Job { widths: vec![1, 2, 4], one_ms: Some(170_000.0), scaling, ready_ms: Some(0.0), running: None },
            Job { widths: vec![1, 2, 4], one_ms: Some(170_000.0), scaling, ready_ms: Some(0.0), running: None },
            Job { widths: vec![1, 2, 4], one_ms: Some(170_000.0), scaling, ready_ms: Some(0.0), running: None },
        ];
        let placed = pack_auto(
            4,
            &turbo_jobs,
            &[50_000, 50_000, 50_000],
            v1::InterconnectClass::NvSwitchFull,
            &[3],
        );
        assert_eq!(placed[0].width, 4);
        assert_eq!(placed[1].width, 4);
        assert_eq!(placed[2].width, 4);
        assert_eq!(placed[0].start_ms, Some(0.0));
        assert_eq!(placed[1].start_ms, placed[0].finish_ms);
        assert_eq!(placed[2].start_ms, placed[1].finish_ms);

        // Heavy 500s non-turbo H3 shots on 4x H100 also run latency-first at width=4 back-to-back.
        let heavy_jobs = vec![
            Job { widths: vec![1, 2, 4], one_ms: Some(500_000.0), scaling, ready_ms: Some(0.0), running: None },
            Job { widths: vec![1, 2, 4], one_ms: Some(500_000.0), scaling, ready_ms: Some(0.0), running: None },
        ];
        let heavy_placed = pack_auto(
            4,
            &heavy_jobs,
            &[60_000, 60_000],
            v1::InterconnectClass::NvSwitchFull,
            &[3],
        );
        assert_eq!(heavy_placed[0].width, 4);
        assert_eq!(heavy_placed[0].start_ms, Some(0.0));
        assert_eq!(heavy_placed[1].width, 4);
        assert_eq!(heavy_placed[1].start_ms, heavy_placed[0].finish_ms);

        // On 8x H100 with dedicated TE GPU 7 (`compute_pool = 7` IS a supported Ulysses degree for
        // 56-head MiniMax-H3), 2 queued heavy video shots run latency-first at width=7 across GPUs
        // 0..7 while a 1-GPU interactive prompt-enhancer (`widths = [1]`) starts immediately at
        // t=0 on dedicated TE GPU 7.
        let mixed_8x = vec![
            Job { widths: vec![1, 2, 4, 7, 8], one_ms: Some(170_000.0), scaling, ready_ms: Some(0.0), running: None },
            Job { widths: vec![1, 2, 4, 7, 8], one_ms: Some(170_000.0), scaling, ready_ms: Some(0.0), running: None },
            Job { widths: vec![1], one_ms: Some(2_000.0), scaling: Scaling::PRIOR, ready_ms: Some(0.0), running: None },
        ];
        let mixed_placed = pack_auto(
            8,
            &mixed_8x,
            &[50_000, 50_000, 512],
            v1::InterconnectClass::NvSwitchFull,
            &[7],
        );
        assert_eq!(mixed_placed[0].width, 7);
        assert_eq!(mixed_placed[1].width, 7);
        assert_eq!(mixed_placed[2].width, 1);
        assert_eq!(
            mixed_placed[2].start_ms,
            Some(0.0),
            "1-GPU interactive job must start immediately on dedicated TE GPU 7 while 7-GPU Ulysses runs on GPUs 0..7"
        );
    }

    #[test]
    fn pack_auto_keeps_small_image_and_single_gpu_jobs_concurrent_on_multi_gpu_nodes() {
        let scaling = Scaling::for_interconnect(v1::InterconnectClass::NvSwitchFull);
        // Two 4 MP minimax-h3-image renders (~4.3k tokens < 10k floor) still stay width=1 and
        // run concurrently 1+1 on a 2x H100.
        let small_imgs = vec![
            Job { widths: vec![1, 2], one_ms: Some(12_000.0), scaling, ready_ms: Some(0.0), running: None },
            Job { widths: vec![1, 2], one_ms: Some(12_000.0), scaling, ready_ms: Some(0.0), running: None },
        ];
        let placed_imgs = pack_auto(
            2,
            &small_imgs,
            &[4_352, 4_352],
            v1::InterconnectClass::NvSwitchFull,
            &[],
        );
        assert_eq!(placed_imgs[0].width, 1);
        assert_eq!(placed_imgs[1].width, 1);
        assert_eq!(placed_imgs[0].start_ms, Some(0.0));
        assert_eq!(placed_imgs[1].start_ms, Some(0.0));

        // Two single-GPU-only models (e.g. qwen-image-2 / flux2 with widths=[1]) run 1+1.
        let single_gpu_jobs = vec![
            Job { widths: vec![1], one_ms: Some(8_000.0), scaling: Scaling::PRIOR, ready_ms: Some(0.0), running: None },
            Job { widths: vec![1], one_ms: Some(8_000.0), scaling: Scaling::PRIOR, ready_ms: Some(0.0), running: None },
        ];
        let placed_single = pack_auto(
            2,
            &single_gpu_jobs,
            &[4_096, 4_096],
            v1::InterconnectClass::PcieFast,
            &[],
        );
        assert_eq!(placed_single[0].width, 1);
        assert_eq!(placed_single[1].width, 1);
        assert_eq!(placed_single[0].start_ms, Some(0.0));
        assert_eq!(placed_single[1].start_ms, Some(0.0));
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
            refs: None,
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

    #[test]
    fn sanitize_ulysses_degrees_and_te_pool_policy_single_source_of_truth() {
        assert_eq!(
            sanitize_ulysses_degrees(&[8, 0, 3, 2, 4, 2, 1, 7, 3], 8),
            vec![1, 2, 4, 7, 8]
        );
        assert_eq!(
            sanitize_ulysses_degrees(&[1, 2, 3, 4, 7, 8], 4),
            vec![1, 2, 4]
        );
        assert_eq!(sanitize_ulysses_degrees(&[0, 3], 4), Vec::<u32>::new());

        // 4-GPU node with dedicated TE GPU 3 -> compute_pool = 3 is unsupported -> policy disables
        // TE reservation across every downstream path.
        let p4 = TePoolPolicy::resolve(4, 4, &[1, 2, 3, 4], &[3], DEFAULT_TE_RECLAIM_PENALTY_MS);
        assert_eq!(
            p4,
            TePoolPolicy {
                effective_te_gpus: &[],
                effective_penalty_ms: 0.0,
                compute_pool_cap: None,
            }
        );

        // 8-GPU node with dedicated TE GPU 7 -> compute_pool = 7 IS supported -> policy protects
        // GPU 7 with penalty and compute-pool cap.
        let p8 = TePoolPolicy::resolve(8, 8, &[1, 2, 4, 7, 8], &[7], DEFAULT_TE_RECLAIM_PENALTY_MS);
        assert_eq!(
            p8,
            TePoolPolicy {
                effective_te_gpus: &[7],
                effective_penalty_ms: DEFAULT_TE_RECLAIM_PENALTY_MS,
                compute_pool_cap: Some(7),
            }
        );
    }

    #[test]
    fn pack_auto_on_devices_four_gpu_with_dedicated_te_keeps_width_four_for_short_and_cold_h3() {
        let scaling = Scaling::for_interconnect(v1::InterconnectClass::NvSwitchFull);
        let idle4 = [Some(0.0); 4];
        let healthy4 = [false; 4];

        // 1. Short 5s H3 clips (one_ms = 60s and 45s, 31k tokens) on 4x node with
        //    `dedicated_te_gpus = [3]` must stay `width = 4` (solo and queued), never collapsing
        //    to `width = 2` via stale TE reclaim penalty.
        for one_ms in [60_000.0, 45_000.0] {
            let short_jobs = vec![
                Job {
                    widths: vec![1, 2, 4],
                    one_ms: Some(one_ms),
                    scaling,
                    ready_ms: Some(0.0),
                    running: None,
                },
                Job {
                    widths: vec![1, 2, 4],
                    one_ms: Some(one_ms),
                    scaling,
                    ready_ms: Some(0.0),
                    running: None,
                },
            ];
            let placed = pack_auto_on_devices(
                4,
                &short_jobs,
                &[31_000, 31_000],
                v1::InterconnectClass::NvSwitchFull,
                &[3],
                Some(&idle4),
                &healthy4,
            );
            assert_eq!(
                placed[0].width, 4,
                "short 5s H3 clip (one_ms={one_ms}) must keep width=4 on 4x with dedicated_te=[3]"
            );
            assert_eq!(placed[0].start_ms, Some(0.0));
            assert_eq!(
                placed[1].width, 4,
                "queued short 5s H3 clip (one_ms={one_ms}) must keep width=4 on 4x with dedicated_te=[3]"
            );
            assert_eq!(placed[1].start_ms, placed[0].finish_ms);
        }

        // 2. Cold untimed H3 clips (one_ms = None) on 4x node with `dedicated_te_gpus = [3]`
        //    (both clean `[1, 2, 4]` and stale runtime `[1, 2, 3, 4]`) must stay `width = 4`,
        //    never collapsing to `width = 2` or selecting unsupported `width = 3`.
        for widths in [vec![1, 2, 4], vec![1, 2, 3, 4]] {
            let cold_jobs = vec![
                Job {
                    widths: widths.clone(),
                    one_ms: None,
                    scaling,
                    ready_ms: Some(0.0),
                    running: None,
                },
                Job {
                    widths: widths.clone(),
                    one_ms: None,
                    scaling,
                    ready_ms: Some(0.0),
                    running: None,
                },
            ];
            let placed = pack_auto_on_devices(
                4,
                &cold_jobs,
                &[50_000, 50_000],
                v1::InterconnectClass::NvSwitchFull,
                &[3],
                Some(&idle4),
                &healthy4,
            );
            assert_eq!(
                placed[0].width, 4,
                "cold untimed H3 clip (widths={widths:?}) must keep width=4 on 4x with dedicated_te=[3]"
            );
            assert_eq!(placed[0].start_ms, Some(0.0));
            assert_eq!(
                placed[1].width, 4,
                "queued cold untimed H3 clip (widths={widths:?}) must keep width=4 on 4x with dedicated_te=[3]"
            );
        }

        // 3. Placement consistency: when GPUs 0..2 are busy for 100s and GPUs 2..4 are idle on a
        //    4x node with `dedicated_te_gpus = [3]`, a 16 MP image (`width = 2`) must start
        //    immediately at t=0 on GPUs 2..4 via the unified disabled `TePoolPolicy` rather than
        //    blocking 100s behind GPUs 0..2 due to stale TE exclusion in `pack_auto_on_devices`.
        let half_busy = [Some(100_000.0), Some(100_000.0), Some(0.0), Some(0.0)];
        let img_job = vec![Job {
            widths: vec![1, 2, 4],
            one_ms: Some(40_000.0),
            scaling,
            ready_ms: Some(0.0),
            running: None,
        }];
        let placed_img = pack_auto_on_devices(
            4,
            &img_job,
            &[16_700],
            v1::InterconnectClass::NvSwitchFull,
            &[3],
            Some(&half_busy),
            &healthy4,
        );
        assert_eq!(placed_img[0].width, 2);
        assert_eq!(
            placed_img[0].start_ms,
            Some(0.0),
            "width-2 job must place immediately on idle GPUs 2..4 when 4x TE policy is disabled"
        );
    }
}
