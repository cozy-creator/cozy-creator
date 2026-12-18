//! GPU queue packing, scaling model, single-GPU warm coalescing, and automatic multi-GPU
//! contiguous-range placement.
use crate::machine as v1;

use super::{
    later, plus, sooner,
    width::{
        AutoWidthInput, DEFAULT_TE_RECLAIM_PENALTY_MS, TePoolPolicy, best_contiguous_range,
        max_auto_width_for_interconnect, sanitize_ulysses_degrees, select_auto_width_with_policy,
    },
};

/// Maximum consecutive same-model jobs coalesced on a single-GPU machine (matching Engine's
/// `Queue::DEFAULT_MAX_COALESCE_BATCH`, `#4474`).
pub(super) const MAX_COALESCE_BATCH: usize = 4;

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
pub(super) fn pack_warm_coalescing(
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

/// Pack `jobs` on `gpus` GPUs using [`super::select_auto_width`] for every multi-width job (sharing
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
        let selection = if job.widths.len() > 1 {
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
            select_auto_width_with_policy(&input, &free, out_of_service, &sanitized, &policy)
        } else {
            job.widths
                .first()
                .copied()
                .filter(|&w| w > 0 && w as usize <= gpus)
                .and_then(|w| {
                    best_contiguous_range(&free, out_of_service, &policy, job.ready_ms, w, true)
                        .map(|sel| (w, sel))
                })
        };
        let place_res = if let Some((width, sel)) = selection {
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

#[cfg(test)]
mod tests {
    use super::*;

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
