//! Standalone multi-GPU Ulysses Sequence Parallelism benchmark & parity CLI (`bench_ulysses`).
//!
//! Runs a real multi-GPU Ulysses DiT block loop (RMSNorm → QKV GEMM sharded by sequence →
//! NCCL All-to-All → Flash SDPA sharded by uneven heads → inverse NCCL All-to-All → O-proj +
//! SwiGLU MLP sharded by sequence) across `1, 2, 4, 7, 8, ...` GPUs using pure Rust + CUDA Driver
//! + cuBLASLt + dynamic `libnccl.so.2` + `libstrassen_kernels_sm*.so` (zero Python, zero PyTorch).
//!
//! Example:
//! ```bash
//! cargo run --release --features cuda --bin bench_ulysses -- \
//!   --gpus 7 --seq-len 32768 --heads 24 --head-dim 128 --hidden 3072 \
//!   --blocks 28 --steps 4 --sidecar ./libstrassen_kernels_sm90.so --json
//! ```

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
#[cfg(not(feature = "cuda"))]
use strassen::internal::dist::UlyssesPlan;
#[cfg(feature = "cuda")]
use strassen::internal::dist::ParityStats;
#[cfg(feature = "cuda")]
use serde::Serialize;

#[derive(Debug, Parser)]
#[command(
    name = "bench_ulysses",
    version,
    about = "Zero-Python multi-GPU Ulysses Sequence Parallelism benchmark & 1-GPU parity verifier"
)]
struct Cli {
    /// Number of GPUs (`1, 2, 4, 7, 8`, or any `P >= 1`). Ignored when `--sweep` is provided.
    #[arg(long, default_value_t = 1)]
    gpus: usize,

    /// Optional comma-separated world-size sweep (e.g. `1,2,4,7,8`) to benchmark scaling efficiency
    /// across multiple GPU counts in one invocation.
    #[arg(long)]
    sweep: Option<String>,

    /// Total sequence length `S` (arbitrary; need not be divisible by `--gpus`).
    #[arg(long = "seq-len", default_value_t = 32768)]
    seq_len: usize,

    /// Total attention head count `H` (arbitrary; supports uneven head sharding e.g. `24` on `7` GPUs).
    #[arg(long, default_value_t = 24)]
    heads: usize,

    /// Per-head dimension `D` (e.g. `128`).
    #[arg(long = "head-dim", default_value_t = 128)]
    head_dim: usize,

    /// Model hidden dimension (e.g. `3072` for FLUX.2 klein-4b / MiniMax-H3, `4096` for LTX-2.5).
    #[arg(long, default_value_t = 3072)]
    hidden: usize,

    /// SwiGLU MLP intermediate dimension (defaults to `3 * hidden`, matching FLUX.2 SwiGLU).
    #[arg(long = "mlp-hidden")]
    mlp_hidden: Option<usize>,

    /// Number of DiT transformer blocks per denoising step.
    #[arg(long, default_value_t = 28)]
    blocks: usize,

    /// Number of timed denoising steps.
    #[arg(long, default_value_t = 4)]
    steps: usize,

    /// Number of untimed warmup steps before measurement.
    #[arg(long, default_value_t = 1)]
    warmup: usize,

    /// Path to precompiled per-SM kernel sidecar (`./libstrassen_kernels_sm{arch}.so`).
    /// Auto-discovered from current directory / `STRASSEN_SIDECAR_PATH` when omitted.
    #[arg(long, value_name = "PATH")]
    sidecar: Option<PathBuf>,

    /// Deterministic PRNG seed for synthetic BF16 weights and input hidden states.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Skip automatic 1-GPU baseline reference run when `--gpus > 1`.
    #[arg(long = "no-verify")]
    no_verify: bool,

    /// Emit machine-readable JSON output.
    #[arg(long)]
    json: bool,
}

#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Serialize)]
struct UlyssesBenchReport {
    world_size: usize,
    devices: Vec<i32>,
    nccl_version: Option<i32>,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    hidden_dim: usize,
    mlp_hidden_dim: usize,
    blocks: usize,
    steps: usize,
    seq_counts: Vec<usize>,
    head_counts: Vec<usize>,
    per_step_ms: f64,
    per_step_gpu_ms: f64,
    all_to_all_comm_ms: f64,
    sdpa_ms: f64,
    compute_ms: f64,
    compute_comm_ratio: f64,
    p2p_tx_bytes_per_step_per_gpu_max: usize,
    p2p_total_bytes_per_step: usize,
    nvlink_effective_gbps_per_gpu: f64,
    nvlink_aggregate_gbps: f64,
    peak_vram_mib_per_gpu: f64,
    tracked_alloc_mib_per_gpu: f64,
    speedup_vs_1gpu: Option<f64>,
    scaling_efficiency_pct: Option<f64>,
    parity_vs_1gpu: Option<ParityStats>,
}

#[cfg(feature = "cuda")]
#[derive(Debug, Serialize)]
struct UlyssesSweepReport<'a> {
    baseline_1gpu_step_ms: Option<f64>,
    runs: &'a [UlyssesBenchReport],
}

fn parse_world_sizes(cli: &Cli) -> Result<Vec<usize>, String> {
    if let Some(raw) = &cli.sweep {
        let mut sizes = Vec::new();
        for tok in raw.split(',') {
            let trimmed = tok.trim();
            if trimmed.is_empty() {
                continue;
            }
            let p: usize = trimmed
                .parse()
                .map_err(|_| format!("invalid world size '{trimmed}' in --sweep"))?;
            if p == 0 {
                return Err("--sweep world sizes must be >= 1".to_owned());
            }
            sizes.push(p);
        }
        if sizes.is_empty() {
            return Err("--sweep must specify at least one GPU count".to_owned());
        }
        Ok(sizes)
    } else {
        if cli.gpus == 0 {
            return Err("--gpus must be >= 1".to_owned());
        }
        Ok(vec![cli.gpus])
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(&cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(not(feature = "cuda"))]
fn run(cli: &Cli) -> Result<(), String> {
    let sizes = parse_world_sizes(cli)?;
    for &p in &sizes {
        let plan = UlyssesPlan::new(p, cli.seq_len, cli.heads, cli.head_dim)
            .map_err(|e| e.to_string())?;
        if !cli.json {
            eprintln!(
                "plan P={p}: seq_counts={:?}, head_counts={:?}, p2p_bytes_per_block={}",
                plan.seq_counts(),
                plan.head_counts(),
                plan.total_attention_p2p_bytes(2),
            );
        }
    }
    Err("bench_ulysses requires building cozy-runtime with `--features cuda`".to_owned())
}

#[cfg(feature = "cuda")]
fn run(cli: &Cli) -> Result<(), String> {
    let world_sizes = parse_world_sizes(cli)?;
    if cli.blocks == 0 || cli.steps == 0 {
        return Err("--blocks and --steps must be >= 1".to_owned());
    }
    let mlp_hidden = cli.mlp_hidden.unwrap_or(cli.hidden * 3);
    if mlp_hidden == 0 {
        return Err("--mlp-hidden must be >= 1".to_owned());
    }

    let driver = strassen::internal::cuda_ffi::CudaDriver::load().map_err(|e| e.to_string())?;
    let available_gpus = driver.device_count().map_err(|e| e.to_string())? as usize;
    let max_requested = world_sizes.iter().copied().max().unwrap_or(1);
    if max_requested > available_gpus {
        return Err(format!(
            "requested {max_requested} GPUs, but CUDA reports only {available_gpus} visible device(s)"
        ));
    }

    let sidecar_path = cuda_bench::resolve_sidecar_path(cli.sidecar.as_deref())?;
    let templates = cuda_bench::SyntheticDitTemplates::build(
        cli.seq_len,
        cli.heads,
        cli.head_dim,
        cli.hidden,
        mlp_hidden,
        cli.blocks,
        cli.seed,
    );

    // Run 1-GPU baseline first when requested or when verifying multi-GPU runs.
    let need_1gpu_baseline =
        world_sizes.contains(&1) || (!cli.no_verify && world_sizes.iter().any(|&p| p > 1));
    let mut baseline: Option<(UlyssesBenchReport, Vec<u8>)> = None;
    if need_1gpu_baseline {
        let (mut rep, out) = cuda_bench::run_world(
            1,
            cli,
            mlp_hidden,
            &sidecar_path,
            &templates,
            None,
        )?;
        rep.speedup_vs_1gpu = Some(1.0);
        rep.scaling_efficiency_pct = Some(100.0);
        baseline = Some((rep, out));
    }

    let mut reports = Vec::with_capacity(world_sizes.len());
    for &p in &world_sizes {
        if p == 1
            && let Some((ref rep, _)) = baseline
        {
            reports.push(rep.clone());
            continue;
        }
        let ref_ctx = baseline
            .as_ref()
            .map(|(rep, out)| (rep.per_step_ms, out.as_slice()));
        let (rep, _out) =
            cuda_bench::run_world(p, cli, mlp_hidden, &sidecar_path, &templates, ref_ctx)?;
        reports.push(rep);
    }

    if cli.json {
        if reports.len() == 1 && cli.sweep.is_none() {
            println!(
                "{}",
                serde_json::to_string_pretty(&reports[0]).map_err(|e| e.to_string())?
            );
        } else {
            let sweep = UlyssesSweepReport {
                baseline_1gpu_step_ms: baseline.as_ref().map(|(r, _)| r.per_step_ms),
                runs: &reports,
            };
            println!(
                "{}",
                serde_json::to_string_pretty(&sweep).map_err(|e| e.to_string())?
            );
        }
    } else {
        print_human_table(&reports);
    }

    // Fail loudly if any parity check discovered non-finite outputs or severe divergence.
    for rep in &reports {
        if let Some(parity) = &rep.parity_vs_1gpu {
            if parity.non_finite_count > 0 {
                return Err(format!(
                    "P={} produced {} non-finite elements vs 1-GPU reference",
                    rep.world_size, parity.non_finite_count
                ));
            }
            if parity.cosine_similarity < 0.999 {
                return Err(format!(
                    "P={} parity check failed: cosine_similarity={:.6} (max_abs_diff={:.6}, l2_rel_err={:.6})",
                    rep.world_size,
                    parity.cosine_similarity,
                    parity.max_abs_diff,
                    parity.l2_rel_err
                ));
            }
        }
    }

    Ok(())
}

#[cfg(feature = "cuda")]
fn print_human_table(reports: &[UlyssesBenchReport]) {
    println!(
        "{:<4} {:<10} {:<10} {:<10} {:<9} {:<11} {:<10} {:<9} {:<11} {:<12}",
        "GPUs",
        "Step(ms)",
        "Comm(ms)",
        "SDPA(ms)",
        "Comp/Comm",
        "NVL/GPU",
        "PeakVRAM",
        "Speedup",
        "ScaleEff%",
        "CosSim"
    );
    for r in reports {
        let speedup = r
            .speedup_vs_1gpu
            .map_or_else(|| "-".to_owned(), |v| format!("{v:.2}x"));
        let eff = r
            .scaling_efficiency_pct
            .map_or_else(|| "-".to_owned(), |v| format!("{v:.1}%"));
        let cos = r
            .parity_vs_1gpu
            .as_ref()
            .map_or_else(|| "ref".to_owned(), |p| format!("{:.6}", p.cosine_similarity));
        let ratio = if r.compute_comm_ratio.is_finite() {
            format!("{:.2}x", r.compute_comm_ratio)
        } else {
            "inf".to_owned()
        };
        println!(
            "{:<4} {:<10.2} {:<10.2} {:<10.2} {:<9} {:<11} {:<10} {:<9} {:<11} {:<12}",
            r.world_size,
            r.per_step_ms,
            r.all_to_all_comm_ms,
            r.sdpa_ms,
            ratio,
            format!("{:.1} GB/s", r.nvlink_effective_gbps_per_gpu),
            format!("{:.0} MiB", r.peak_vram_mib_per_gpu),
            speedup,
            eff,
            cos
        );
        println!(
            "     seq_counts={:?} head_counts={:?} agg_nvlink={:.1} GB/s",
            r.seq_counts, r.head_counts, r.nvlink_aggregate_gbps
        );
        if let Some(p) = &r.parity_vs_1gpu {
            println!(
                "     parity vs 1-GPU: max_abs={:.6} mean_abs={:.6} l2_rel={:.6} cos={:.6} non_finite={}",
                p.max_abs_diff,
                p.mean_abs_diff,
                p.l2_rel_err,
                p.cosine_similarity,
                p.non_finite_count
            );
        }
    }
}

#[cfg(feature = "cuda")]
mod cuda_bench {
    use std::path::{Path, PathBuf};
    use std::sync::Barrier;
    use std::time::Instant;

    use strassen::internal::cuda_ffi::{CublasLt, CudaBlockGraphRuntime, DeviceBuf, StrassenKernelOps};
    use strassen::internal::nccl_ffi::{NcclLib, NcclProcessRankComm};
    use strassen::internal::dist::gpu::UlyssesRankWorkspace;
    use strassen::internal::dist::{ParityStats, UlyssesPlan, f32_to_bf16};

    use super::{Cli, UlyssesBenchReport};

    const MAX_HOST_WEIGHT_TEMPLATES: usize = 4;
    const CUBLAS_WORKSPACE_BYTES: usize = 32 * 1024 * 1024;
    const RMS_NORM_EPS: f32 = 1e-6;

    pub(super) struct BlockTemplateHost {
        norm1_w: Vec<u8>,
        w_q: Vec<u8>,
        w_k: Vec<u8>,
        w_v: Vec<u8>,
        w_o: Vec<u8>,
        norm2_w: Vec<u8>,
        w_gate_up: Vec<u8>,
        w_down: Vec<u8>,
    }

    pub(super) struct SyntheticDitTemplates {
        x_init: Vec<u8>,
        blocks: Vec<BlockTemplateHost>,
    }

    impl SyntheticDitTemplates {
        pub(super) fn build(
            seq_len: usize,
            num_heads: usize,
            head_dim: usize,
            hidden: usize,
            mlp_hidden: usize,
            blocks: usize,
            seed: u64,
        ) -> Self {
            let attn_dim = num_heads * head_dim;
            let mut rng = SplitMix64(seed ^ 0xA5A5_5A5A_1234_5678);
            let x_init = gen_bf16_matrix(&mut rng, seq_len * hidden, 0.25);

            let template_count = blocks.clamp(1, MAX_HOST_WEIGHT_TEMPLATES);
            let mut host_blocks = Vec::with_capacity(template_count);
            // Small Xavier-scaled weights keep activations bounded in O(1) across 28 blocks * 4 steps.
            let qkv_scale = 0.25 / (hidden as f32).sqrt();
            let o_scale = 0.15 / (attn_dim as f32).sqrt();
            let mlp_up_scale = 0.20 / (hidden as f32).sqrt();
            let mlp_down_scale = 0.15 / (mlp_hidden as f32).sqrt();
            let ones_hidden = gen_bf16_const(hidden, 1.0);

            for _ in 0..template_count {
                host_blocks.push(BlockTemplateHost {
                    norm1_w: ones_hidden.clone(),
                    w_q: gen_bf16_matrix(&mut rng, attn_dim * hidden, qkv_scale),
                    w_k: gen_bf16_matrix(&mut rng, attn_dim * hidden, qkv_scale),
                    w_v: gen_bf16_matrix(&mut rng, attn_dim * hidden, qkv_scale),
                    w_o: gen_bf16_matrix(&mut rng, hidden * attn_dim, o_scale),
                    norm2_w: ones_hidden.clone(),
                    w_gate_up: gen_bf16_matrix(&mut rng, 2 * mlp_hidden * hidden, mlp_up_scale),
                    w_down: gen_bf16_matrix(&mut rng, hidden * mlp_hidden, mlp_down_scale),
                });
            }

            Self {
                x_init,
                blocks: host_blocks,
            }
        }
    }

    struct BlockWeightsGpu {
        norm1_w: DeviceBuf,
        w_q: DeviceBuf,
        w_k: DeviceBuf,
        w_v: DeviceBuf,
        w_o: DeviceBuf,
        norm2_w: DeviceBuf,
        w_gate_up: DeviceBuf,
        w_down: DeviceBuf,
    }

    impl BlockWeightsGpu {
        fn upload(
            runtime: &CudaBlockGraphRuntime,
            tmpl: &BlockTemplateHost,
        ) -> strassen::Result<Self> {
            let stream = runtime.compute_stream_handle();
            let up = |bytes: &[u8]| -> strassen::Result<DeviceBuf> {
                let buf = runtime.alloc_buf(bytes.len())?;
                buf.upload_sync(bytes, stream)?;
                Ok(buf)
            };
            Ok(Self {
                norm1_w: up(&tmpl.norm1_w)?,
                w_q: up(&tmpl.w_q)?,
                w_k: up(&tmpl.w_k)?,
                w_v: up(&tmpl.w_v)?,
                w_o: up(&tmpl.w_o)?,
                norm2_w: up(&tmpl.norm2_w)?,
                w_gate_up: up(&tmpl.w_gate_up)?,
                w_down: up(&tmpl.w_down)?,
            })
        }

        fn allocated_bytes(&self) -> usize {
            self.norm1_w.bytes()
                + self.w_q.bytes()
                + self.w_k.bytes()
                + self.w_v.bytes()
                + self.w_o.bytes()
                + self.norm2_w.bytes()
                + self.w_gate_up.bytes()
                + self.w_down.bytes()
        }
    }

    struct RankResult {
        step_wall_ms: f64,
        step_gpu_ms: f64,
        comm_ms: f64,
        sdpa_ms: f64,
        peak_vram_mib: f64,
        tracked_alloc_mib: f64,
        final_x_shard: Vec<u8>,
    }

    pub(super) fn run_world(
        world_size: usize,
        cli: &Cli,
        mlp_hidden: usize,
        sidecar_path: &Path,
        templates: &SyntheticDitTemplates,
        baseline_1gpu: Option<(f64, &[u8])>,
    ) -> Result<(UlyssesBenchReport, Vec<u8>), String> {
        let plan = UlyssesPlan::new(world_size, cli.seq_len, cli.heads, cli.head_dim)
            .map_err(|e| e.to_string())?;
        let devices: Vec<i32> = (0..world_size).map(|i| i as i32).collect();
        let phys_ranks: Vec<u32> = (0..world_size).map(|i| i as u32).collect();

        let (nccl_uid, nccl_version) = if world_size > 1 {
            let lib = NcclLib::load().map_err(|e| e.to_string())?;
            let uid = lib.get_unique_id().map_err(|e| e.to_string())?;
            let version = lib.version().map_err(|e| e.to_string())?;
            (Some(uid), Some(version))
        } else {
            (None, None)
        };
        let kernels = StrassenKernelOps::load(sidecar_path).map_err(|e| e.to_string())?;
        let barrier = Barrier::new(world_size);

        let hidden = cli.hidden;
        let attn_dim = cli.heads * cli.head_dim;
        let scale = 1.0 / (cli.head_dim as f32).sqrt();
        let row_bytes = hidden * 2;

        let rank_results: Vec<Result<RankResult, String>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(world_size);
            for (rank, &dev) in devices.iter().enumerate() {
                let plan_ref = &plan;
                let kernels_ref = &kernels;
                let phys_ranks_ref = &phys_ranks;
                let barrier_ref = &barrier;
                let x_start = plan.seq_offset(rank) * row_bytes;
                let x_len = plan.seq_count(rank) * row_bytes;
                let x_init_slice = &templates.x_init[x_start..x_start + x_len];

                handles.push(scope.spawn(move || -> Result<RankResult, String> {
                    let runtime =
                        CudaBlockGraphRuntime::new_on_device(dev, 0).map_err(|e| e.to_string())?;
                    runtime.make_current().map_err(|e| e.to_string())?;
                    let stream = runtime.compute_stream_handle();
                    let cublas = CublasLt::load(runtime.sm_count().map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
                    let rank_comm = match nccl_uid {
                        Some(uid) => {
                            let c = NcclProcessRankComm::init_rank_with_physical_ranks(
                                1,
                                world_size,
                                rank,
                                dev,
                                phys_ranks_ref.clone(),
                                uid,
                            )
                            .map_err(|e| e.to_string())?;
                            c.warm_connect(Some(stream)).map_err(|e| e.to_string())?;
                            Some(c)
                        }
                        None => None,
                    };
                    let comm = match rank_comm.as_ref() {
                        Some(c) => Some(c.as_rank_comm().map_err(|e| e.to_string())?),
                        None => None,
                    };

                    let s_r = plan_ref.seq_count(rank);
                    let ulysses_ws =
                        UlyssesRankWorkspace::new(&runtime, plan_ref.clone(), rank, 2)
                            .map_err(|e| e.to_string())?;

                    // Allocate & upload all `cli.blocks` distinct GPU weight sets.
                    let mut gpu_blocks = Vec::with_capacity(cli.blocks);
                    let mut tracked_bytes = ulysses_ws.allocated_bytes();
                    for b in 0..cli.blocks {
                        let tmpl = &templates.blocks[b % templates.blocks.len()];
                        let bw =
                            BlockWeightsGpu::upload(&runtime, tmpl).map_err(|e| e.to_string())?;
                        tracked_bytes += bw.allocated_bytes();
                        gpu_blocks.push(bw);
                    }

                    // Sequence-sharded activation buffers for rank `rank`.
                    let x_buf = runtime.alloc_buf(s_r * hidden * 2).map_err(|e| e.to_string())?;
                    let x_norm = runtime.alloc_buf(s_r * hidden * 2).map_err(|e| e.to_string())?;
                    let q_seq = runtime
                        .alloc_buf(s_r * attn_dim * 2)
                        .map_err(|e| e.to_string())?;
                    let k_seq = runtime
                        .alloc_buf(s_r * attn_dim * 2)
                        .map_err(|e| e.to_string())?;
                    let v_seq = runtime
                        .alloc_buf(s_r * attn_dim * 2)
                        .map_err(|e| e.to_string())?;
                    let o_seq = runtime
                        .alloc_buf(s_r * attn_dim * 2)
                        .map_err(|e| e.to_string())?;
                    let sub_out = runtime.alloc_buf(s_r * hidden * 2).map_err(|e| e.to_string())?;
                    let mlp_gu = runtime
                        .alloc_buf(s_r * 2 * mlp_hidden * 2)
                        .map_err(|e| e.to_string())?;
                    let mlp_act = runtime
                        .alloc_buf(s_r * mlp_hidden * 2)
                        .map_err(|e| e.to_string())?;
                    let cublas_ws = runtime
                        .alloc_buf(CUBLAS_WORKSPACE_BYTES)
                        .map_err(|e| e.to_string())?;

                    tracked_bytes += x_buf.bytes()
                        + x_norm.bytes()
                        + q_seq.bytes()
                        + k_seq.bytes()
                        + v_seq.bytes()
                        + o_seq.bytes()
                        + sub_out.bytes()
                        + mlp_gu.bytes()
                        + mlp_act.bytes()
                        + cublas_ws.bytes();

                    // Preallocate GPU timing events (zero allocations inside hot loop).
                    let step_start_ev = runtime.timing_event().map_err(|e| e.to_string())?;
                    let step_end_ev = runtime.timing_event().map_err(|e| e.to_string())?;
                    let mut fwd_start_evs = Vec::with_capacity(cli.blocks);
                    let mut fwd_end_evs = Vec::with_capacity(cli.blocks);
                    let mut sdpa_end_evs = Vec::with_capacity(cli.blocks);
                    let mut inv_end_evs = Vec::with_capacity(cli.blocks);
                    for _ in 0..cli.blocks {
                        fwd_start_evs.push(runtime.timing_event().map_err(|e| e.to_string())?);
                        fwd_end_evs.push(runtime.timing_event().map_err(|e| e.to_string())?);
                        sdpa_end_evs.push(runtime.timing_event().map_err(|e| e.to_string())?);
                        inv_end_evs.push(runtime.timing_event().map_err(|e| e.to_string())?);
                    }

                    let (free_bytes, total_bytes) =
                        runtime.mem_info().map_err(|e| e.to_string())?;
                    let peak_vram_mib =
                        total_bytes.saturating_sub(free_bytes) as f64 / (1024.0 * 1024.0);
                    let tracked_alloc_mib = tracked_bytes as f64 / (1024.0 * 1024.0);

                    let run_one_step = |record_events: bool| -> Result<(), String> {
                        if record_events {
                            step_start_ev.record(stream).map_err(|e| e.to_string())?;
                        }
                        for (b_idx, bw) in gpu_blocks.iter().enumerate() {
                            if s_r > 0 {
                                // 1. RMSNorm + sequence-sharded QKV GEMMs
                                kernels_ref
                                    .rms_norm_bf16(
                                        x_buf.ptr(),
                                        Some(bw.norm1_w.ptr()),
                                        x_norm.ptr(),
                                        s_r as i64,
                                        hidden as i32,
                                        RMS_NORM_EPS,
                                        stream,
                                    )
                                    .map_err(|e| e.to_string())?;
                                cublas
                                    .linear_bf16(
                                        x_norm.ptr(),
                                        bw.w_q.ptr(),
                                        q_seq.ptr(),
                                        s_r,
                                        attn_dim,
                                        hidden,
                                        &cublas_ws,
                                        stream,
                                    )
                                    .map_err(|e| e.to_string())?;
                                cublas
                                    .linear_bf16(
                                        x_norm.ptr(),
                                        bw.w_k.ptr(),
                                        k_seq.ptr(),
                                        s_r,
                                        attn_dim,
                                        hidden,
                                        &cublas_ws,
                                        stream,
                                    )
                                    .map_err(|e| e.to_string())?;
                                cublas
                                    .linear_bf16(
                                        x_norm.ptr(),
                                        bw.w_v.ptr(),
                                        v_seq.ptr(),
                                        s_r,
                                        attn_dim,
                                        hidden,
                                        &cublas_ws,
                                        stream,
                                    )
                                    .map_err(|e| e.to_string())?;
                            }

                            // 2. Forward Ulysses All-to-All (seq -> uneven heads)
                            if record_events {
                                fwd_start_evs[b_idx]
                                    .record(stream)
                                    .map_err(|e| e.to_string())?;
                            }
                            if world_size > 1 {
                                ulysses_ws
                                    .all_to_all_qkv_seq_to_heads(
                                        &runtime,
                                        comm.as_ref(),
                                        q_seq.ptr(),
                                        k_seq.ptr(),
                                        v_seq.ptr(),
                                    )
                                    .map_err(|e| e.to_string())?;
                            }
                            if record_events {
                                fwd_end_evs[b_idx]
                                    .record(stream)
                                    .map_err(|e| e.to_string())?;
                            }

                            // 3. Flash SDPA on this rank's owned heads over full sequence `S`
                            if world_size == 1 {
                                ulysses_ws
                                    .ulysses_flash_sdpa_bf16(
                                        &runtime,
                                        None,
                                        kernels_ref,
                                        q_seq.ptr(),
                                        k_seq.ptr(),
                                        v_seq.ptr(),
                                        o_seq.ptr(),
                                        scale,
                                    )
                                    .map_err(|e| e.to_string())?;
                            } else {
                                ulysses_ws
                                    .flash_sdpa_local_bf16(&runtime, kernels_ref, scale)
                                    .map_err(|e| e.to_string())?;
                            }
                            if record_events {
                                sdpa_end_evs[b_idx]
                                    .record(stream)
                                    .map_err(|e| e.to_string())?;
                            }

                            // 4. Inverse Ulysses All-to-All (heads -> seq)
                            if world_size > 1 {
                                ulysses_ws
                                    .all_to_all_heads_to_seq(
                                        &runtime,
                                        comm.as_ref(),
                                        ulysses_ws.o_heads().ptr(),
                                        o_seq.ptr(),
                                    )
                                    .map_err(|e| e.to_string())?;
                            }
                            if record_events {
                                inv_end_evs[b_idx]
                                    .record(stream)
                                    .map_err(|e| e.to_string())?;
                            }

                            // 5. O-proj + Residual + SwiGLU MLP (sequence-sharded)
                            if s_r > 0 {
                                cublas
                                    .linear_bf16(
                                        o_seq.ptr(),
                                        bw.w_o.ptr(),
                                        sub_out.ptr(),
                                        s_r,
                                        hidden,
                                        attn_dim,
                                        &cublas_ws,
                                        stream,
                                    )
                                    .map_err(|e| e.to_string())?;
                                kernels_ref
                                    .gated_residual_bf16(
                                        x_buf.ptr(),
                                        sub_out.ptr(),
                                        None,
                                        s_r as i64,
                                        hidden as i32,
                                        s_r as i64,
                                        stream,
                                    )
                                    .map_err(|e| e.to_string())?;
                                kernels_ref
                                    .rms_norm_bf16(
                                        x_buf.ptr(),
                                        Some(bw.norm2_w.ptr()),
                                        x_norm.ptr(),
                                        s_r as i64,
                                        hidden as i32,
                                        RMS_NORM_EPS,
                                        stream,
                                    )
                                    .map_err(|e| e.to_string())?;
                                cublas
                                    .linear_bf16(
                                        x_norm.ptr(),
                                        bw.w_gate_up.ptr(),
                                        mlp_gu.ptr(),
                                        s_r,
                                        2 * mlp_hidden,
                                        hidden,
                                        &cublas_ws,
                                        stream,
                                    )
                                    .map_err(|e| e.to_string())?;
                                kernels_ref
                                    .silu_mul_bf16(
                                        mlp_gu.ptr(),
                                        None,
                                        mlp_act.ptr(),
                                        s_r as i64,
                                        mlp_hidden as i32,
                                        (2 * mlp_hidden) as i64,
                                        mlp_hidden as i64,
                                        true,
                                        stream,
                                    )
                                    .map_err(|e| e.to_string())?;
                                cublas
                                    .linear_bf16(
                                        mlp_act.ptr(),
                                        bw.w_down.ptr(),
                                        sub_out.ptr(),
                                        s_r,
                                        hidden,
                                        mlp_hidden,
                                        &cublas_ws,
                                        stream,
                                    )
                                    .map_err(|e| e.to_string())?;
                                kernels_ref
                                    .gated_residual_bf16(
                                        x_buf.ptr(),
                                        sub_out.ptr(),
                                        None,
                                        s_r as i64,
                                        hidden as i32,
                                        s_r as i64,
                                        stream,
                                    )
                                    .map_err(|e| e.to_string())?;
                            }
                        }
                        if record_events {
                            step_end_ev.record(stream).map_err(|e| e.to_string())?;
                        }
                        Ok(())
                    };

                    // Warmup steps (primes cuBLASLt heuristics, NCCL rings/NVLink, and GPU clocks).
                    x_buf
                        .upload_sync(x_init_slice, stream)
                        .map_err(|e| e.to_string())?;
                    for _ in 0..cli.warmup {
                        barrier_ref.wait();
                        run_one_step(false)?;
                        runtime.sync_compute().map_err(|e| e.to_string())?;
                    }

                    // Reset `x_buf` to identical `x_init` so timed output is directly parity-checked
                    // against 1-GPU across `cli.steps` steps!
                    x_buf
                        .upload_sync(x_init_slice, stream)
                        .map_err(|e| e.to_string())?;
                    runtime.sync_compute().map_err(|e| e.to_string())?;

                    let mut total_wall_ms = 0.0_f64;
                    let mut total_gpu_ms = 0.0_f64;
                    let mut total_comm_ms = 0.0_f64;
                    let mut total_sdpa_ms = 0.0_f64;

                    for _ in 0..cli.steps {
                        barrier_ref.wait();
                        let t0 = Instant::now();
                        run_one_step(true)?;
                        runtime.sync_compute().map_err(|e| e.to_string())?;
                        total_wall_ms += t0.elapsed().as_secs_f64() * 1000.0;

                        total_gpu_ms += step_end_ev
                            .elapsed_ms_since(&step_start_ev)
                            .map_err(|e| e.to_string())?
                            as f64;
                        for b_idx in 0..cli.blocks {
                            let fwd_ms = fwd_end_evs[b_idx]
                                .elapsed_ms_since(&fwd_start_evs[b_idx])
                                .map_err(|e| e.to_string())?
                                as f64;
                            let sdpa_ms = sdpa_end_evs[b_idx]
                                .elapsed_ms_since(&fwd_end_evs[b_idx])
                                .map_err(|e| e.to_string())?
                                as f64;
                            let inv_ms = inv_end_evs[b_idx]
                                .elapsed_ms_since(&sdpa_end_evs[b_idx])
                                .map_err(|e| e.to_string())?
                                as f64;
                            total_comm_ms += fwd_ms + inv_ms;
                            total_sdpa_ms += sdpa_ms;
                        }
                    }

                    let mut final_x_shard = vec![0u8; x_len];
                    x_buf
                        .download_sync(&mut final_x_shard, stream)
                        .map_err(|e| e.to_string())?;

                    let steps_f = cli.steps as f64;
                    Ok(RankResult {
                        step_wall_ms: total_wall_ms / steps_f,
                        step_gpu_ms: total_gpu_ms / steps_f,
                        comm_ms: total_comm_ms / steps_f,
                        sdpa_ms: total_sdpa_ms / steps_f,
                        peak_vram_mib,
                        tracked_alloc_mib,
                        final_x_shard,
                    })
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .map_err(|_| "Ulysses benchmark worker thread panicked".to_owned())?
                })
                .collect()
        });

        let mut collected = Vec::with_capacity(world_size);
        for res in rank_results {
            collected.push(res?);
        }

        let per_step_ms = collected
            .iter()
            .map(|r| r.step_wall_ms)
            .fold(0.0_f64, f64::max);
        let per_step_gpu_ms = collected
            .iter()
            .map(|r| r.step_gpu_ms)
            .fold(0.0_f64, f64::max);
        let all_to_all_comm_ms =
            collected.iter().map(|r| r.comm_ms).sum::<f64>() / world_size as f64;
        let sdpa_ms = collected.iter().map(|r| r.sdpa_ms).sum::<f64>() / world_size as f64;
        let compute_ms = (per_step_gpu_ms - all_to_all_comm_ms).max(0.0);
        let compute_comm_ratio = if all_to_all_comm_ms > 0.0 {
            compute_ms / all_to_all_comm_ms
        } else {
            f64::INFINITY
        };

        let p2p_tx_bytes_per_step_per_gpu_max = (0..world_size)
            .map(|r| plan.rank_attention_p2p_tx_bytes(r, 2) * cli.blocks)
            .max()
            .unwrap_or(0);
        let p2p_total_bytes_per_step = plan.total_attention_p2p_bytes(2) * cli.blocks;
        let comm_secs = all_to_all_comm_ms / 1000.0;
        let nvlink_effective_gbps_per_gpu = if comm_secs > 0.0 && world_size > 1 {
            (p2p_tx_bytes_per_step_per_gpu_max as f64 / comm_secs) / 1e9
        } else {
            0.0
        };
        let nvlink_aggregate_gbps = if comm_secs > 0.0 && world_size > 1 {
            (p2p_total_bytes_per_step as f64 / comm_secs) / 1e9
        } else {
            0.0
        };

        let peak_vram_mib_per_gpu = collected
            .iter()
            .map(|r| r.peak_vram_mib)
            .fold(0.0_f64, f64::max);
        let tracked_alloc_mib_per_gpu = collected
            .iter()
            .map(|r| r.tracked_alloc_mib)
            .fold(0.0_f64, f64::max);

        let mut gathered_x = Vec::with_capacity(cli.seq_len * hidden * 2);
        for r in &collected {
            gathered_x.extend_from_slice(&r.final_x_shard);
        }

        let (speedup_vs_1gpu, scaling_efficiency_pct, parity_vs_1gpu) =
            if let Some((base_ms, ref_bytes)) = baseline_1gpu {
                let speedup = if per_step_ms > 0.0 {
                    base_ms / per_step_ms
                } else {
                    0.0
                };
                let eff = (speedup / world_size as f64) * 100.0;
                let parity = ParityStats::compare_bf16_bytes(ref_bytes, &gathered_x)
                    .map_err(|e| e.to_string())?;
                (Some(speedup), Some(eff), Some(parity))
            } else {
                (None, None, None)
            };

        let report = UlyssesBenchReport {
            world_size,
            devices,
            nccl_version,
            seq_len: cli.seq_len,
            num_heads: cli.heads,
            head_dim: cli.head_dim,
            hidden_dim: hidden,
            mlp_hidden_dim: mlp_hidden,
            blocks: cli.blocks,
            steps: cli.steps,
            seq_counts: plan.seq_counts().to_vec(),
            head_counts: plan.head_counts().to_vec(),
            per_step_ms,
            per_step_gpu_ms,
            all_to_all_comm_ms,
            sdpa_ms,
            compute_ms,
            compute_comm_ratio,
            p2p_tx_bytes_per_step_per_gpu_max,
            p2p_total_bytes_per_step,
            nvlink_effective_gbps_per_gpu,
            nvlink_aggregate_gbps,
            peak_vram_mib_per_gpu,
            tracked_alloc_mib_per_gpu,
            speedup_vs_1gpu,
            scaling_efficiency_pct,
            parity_vs_1gpu,
        };

        Ok((report, gathered_x))
    }

    pub(super) fn resolve_sidecar_path(explicit: Option<&Path>) -> Result<PathBuf, String> {
        if let Some(p) = explicit {
            if p.is_file() {
                return Ok(p.to_path_buf());
            }
            return Err(format!("sidecar library not found at {}", p.display()));
        }
        let runtime = CudaBlockGraphRuntime::new_on_device(0, 0).map_err(|e| e.to_string())?;
        let sm = runtime.sm_code().map_err(|e| e.to_string())?;
        let arch = strassen::SmArch::from_sm_code(sm);
        if let Some(arch) = arch
            && let Some(found) = strassen::internal::kernels::discover_sidecar_path(arch)
        {
            return Ok(found);
        }
        let name = arch.map_or_else(
            || {
                if cfg!(target_os = "windows") {
                    format!("strassen_kernels_sm{sm}.dll")
                } else {
                    format!("libstrassen_kernels_sm{sm}.so")
                }
            },
            strassen::SmArch::sidecar_filename,
        );
        for dir in [
            PathBuf::from("."),
            PathBuf::from("target/release"),
            PathBuf::from("crates/strassen/kernels"),
        ] {
            let candidate = dir.join(&name);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
        Err(format!(
            "could not auto-discover {name}; pass `--sidecar ./{name}` explicitly"
        ))
    }

    struct SplitMix64(u64);

    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn next_f32_sym(&mut self) -> f32 {
            let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
            (u - 0.5) * 2.0
        }
    }

    fn gen_bf16_matrix(rng: &mut SplitMix64, elems: usize, scale: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(elems * 2);
        for _ in 0..elems {
            let val = f32_to_bf16(rng.next_f32_sym() * scale);
            out.extend_from_slice(&val.to_le_bytes());
        }
        out
    }

    fn gen_bf16_const(elems: usize, value: f32) -> Vec<u8> {
        let bits = f32_to_bf16(value).to_le_bytes();
        let mut out = Vec::with_capacity(elems * 2);
        for _ in 0..elems {
            out.extend_from_slice(&bits);
        }
        out
    }
}
