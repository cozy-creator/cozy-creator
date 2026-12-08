//! Real end-to-end zero-Python Rust LTX-2.5 22B dual-stream Video+Audio DiT GPU runner.
//!
//! Executes all 48 asymmetric Video (`4096`, `32 × 128`) + Audio (`2048`, `32 × 64`)
//! transformer blocks with:
//! - Video & audio self-attention (`attn1`, `audio_attn1`) with 3D/1D per-head split RoPE,
//! - Video & audio prompt cross-attention (`attn2`, `audio_attn2`) with prompt AdaLN modulation,
//! - Bidirectional cross-modal audio↔video attention (`audio_to_video_attn`, `video_to_audio_attn`)
//!   with 1D temporal split RoPE and 5-parameter scale/shift/gate modulation,
//! - Per-head sigmoid attention gating (`2.0 * sigmoid(to_gate_logits)`),
//! - Per-frame AdaLN modulation (`se-173`) for I2V / Retake without per-token memory blowup,
//! - Video (`16384`, no bias) & audio (`8192`, with bias) GELU-tanh feed-forwards,
//! - Real `tensorfs` `cozytensors` checkpoint loading (`--store`) OR deterministic synthetic BF16
//!   weights (`--synthetic`), over `varena` VMM stable virtual addresses and per-block
//!   `CUgraphExec` capture/replay (`cuGraphLaunch`).
//!
//! Zero Python, zero PyTorch, zero `unsafe` in this module (all FFI stays in `strassen::cuda_ffi`).

use std::path::{Path, PathBuf};

use strassen::tensor::LatentStats;
use strassen::scheduler::f32_to_bf16_bits;
use serde::{Deserialize, Serialize};

use crate::{Ltx25Error, Result};

/// Configuration for a real GPU `bench_ltx25` execution.
#[derive(Debug, Clone)]
pub struct Ltx25BenchConfig {
    /// Real `tensorfs` `.cozytensors` file or model folder (`--store`).
    pub store_path: Option<PathBuf>,
    /// Use deterministic synthetic BF16 weights (`--synthetic`).
    pub synthetic: bool,
    /// Optional directory containing raw input tensors for exact numerical parity (`--load-inputs`).
    pub load_inputs: Option<PathBuf>,
    /// Path to precompiled `libstrassen_kernels_sm{arch}.so` sidecar.
    pub sidecar_path: PathBuf,
    /// CUDA device ordinal (default `0`).
    pub device: i32,
    /// Output pixel width (multiple of `32`).
    pub width: u32,
    /// Output pixel height (multiple of `32`).
    pub height: u32,
    /// Output pixel frame count (`8k + 1`, e.g. `9`, `25`, `49`, `121`).
    pub frames: u32,
    /// Playback frame rate (default `24.0`).
    pub fps: f64,
    /// Text prompt token count (after `LTX2TextConnectors`, default `128`).
    pub text_tokens: u32,
    /// Number of denoising steps (overrides distilled schedule length when `--steps` is set explicitly).
    pub steps: Option<usize>,
    /// Use the 3-step stage-2 refinement sigmas instead of the 8-step stage-1 distilled sigmas.
    pub refine: bool,
    /// Enable image-to-video per-frame modulation (`se-173`: frame 0 held clean + keyframe embedding).
    pub i2v: bool,
    /// Deterministic PRNG seed for synthetic weights / initial latents.
    pub seed: u64,
    /// Optional `varena` VRAM cap in bytes (`--vram-gib`).
    pub vram_limit_bytes: Option<u64>,
    /// Enable `varena` VMM residency & streaming (disable via `--no-varena`).
    pub use_varena: bool,
    /// Enable per-block `CUgraphExec` capture & replay (disable via `--no-graphs`).
    pub use_graphs: bool,
    /// Dump final denoised video latent as raw little-endian `f32` (`--dump-latent`).
    pub dump_latent: Option<PathBuf>,
    /// Dump final denoised audio latent as raw little-endian `f32` (`--dump-audio-latent`).
    pub dump_audio_latent: Option<PathBuf>,
    /// Wall-clock milliseconds elapsed from process entry before `build()` began.
    pub process_init_ms: f64,
}

/// Complete JSON telemetry report emitted by `bench_ltx25`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Ltx25BenchReport {
    pub variant: String,
    pub sm_code: u32,
    pub synthetic_weights: bool,
    pub use_varena: bool,
    pub use_graphs: bool,
    pub i2v_per_frame: bool,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub fps: f64,
    pub video_tokens: usize,
    pub audio_tokens: usize,
    pub text_tokens: usize,
    pub mod_frames: usize,
    pub steps: usize,
    pub blocks: usize,
    pub weight_bytes: u64,
    pub activation_bytes: u64,
    // Requested canonical telemetry fields
    pub process_init_ms: f64,
    pub disk_load_ms: f64,
    pub disk_bytes_read: u64,
    pub disk_gbps: f64,
    pub initial_upload_ms: f64,
    pub graph_capture_ms: f64,
    pub per_step_ms: Vec<f64>,
    pub step0_ms: f64,
    pub steady_step_ms: f64,
    pub mean_block_ms: f64,
    pub h2d_bytes_moved: u64,
    pub h2d_bytes_per_step: Vec<u64>,
    pub evictions: u64,
    pub prefetch_stall_ms: f64,
    pub peak_vram_bytes: u64,
    pub peak_vram_gib: f64,
    pub peak_host_rss_bytes: u64,
    pub non_finite_count: usize,
    pub latent_l2_norm: f64,
    // Extended audio/video diagnostics
    pub total_denoise_ms: f64,
    pub audio_latent_l2_norm: f64,
    pub video_latent_stats: LatentStats,
    pub audio_latent_stats: LatentStats,
    pub dumped_latent_path: Option<String>,
    pub dumped_audio_latent_path: Option<String>,
}

/// Exact Diffusers `Timesteps(num_channels=dim, flip_sin_to_cos=True, downscale_freq_shift=0)`
/// encoding of an already-scaled timestep vector `&[f32]` (e.g. `sigma * 1000.0`), returned as
/// packed little-endian BF16 bytes (`values.len() * dim * 2` bytes).
pub fn ltx25_timesteps_sinusoidal_bf16(scaled_values: &[f32], dim: usize) -> Vec<u8> {
    let half = dim / 2;
    let neg_log_max_period = -(10_000.0_f64.ln());
    let freqs: Vec<f64> = (0..half)
        .map(|i| (neg_log_max_period * (i as f64) / (half as f64)).exp())
        .collect();
    let mut out = Vec::with_capacity(scaled_values.len() * dim * 2);
    for &val in scaled_values {
        let t = f64::from(val);
        // `flip_sin_to_cos = True`: `[cos; sin]`.
        for &w in &freqs {
            out.extend_from_slice(&f32_to_bf16_bits((t * w).cos() as f32).to_le_bytes());
        }
        for &w in &freqs {
            out.extend_from_slice(&f32_to_bf16_bits((t * w).sin() as f32).to_le_bytes());
        }
    }
    out
}

/// Read peak resident set size (`VmHWM`) from `/proc/self/status` in bytes (Linux; `0` elsewhere).
pub fn read_peak_host_rss_bytes() -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("VmHWM:") {
                    let kb = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<u64>().ok())
                        .unwrap_or(0);
                    return kb.saturating_mul(1024);
                }
            }
        }
        0
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}

/// Load a raw tensor file (`f32` little-endian OR `bf16` little-endian, auto-detected from
/// exact byte length) and return little-endian BF16 bytes of length `expected_elems * 2`.
pub fn load_input_tensor_bf16(path: &Path, expected_elems: usize) -> Result<Vec<u8>> {
    let raw = std::fs::read(path)?;
    if raw.len() == expected_elems * 2 {
        return Ok(raw);
    }
    if raw.len() == expected_elems * 4 {
        let mut out = Vec::with_capacity(expected_elems * 2);
        for &[b0, b1, b2, b3] in raw.as_chunks::<4>().0 {
            let v = f32::from_le_bytes([b0, b1, b2, b3]);
            out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        return Ok(out);
    }
    Err(Ltx25Error::Config(format!(
        "input file {} has {} bytes, expected {} (bf16) or {} (f32) for {} elements",
        path.display(),
        raw.len(),
        expected_elems * 2,
        expected_elems * 4,
        expected_elems
    )))
}

#[cfg(feature = "cuda")]
pub mod gpu {
    //! Live CUDA / cuBLASLt / `varena` / per-block `CUgraphExec` LTX-2.5 execution engine.

    use std::fs::File;
    use std::io::Write;
    use std::sync::Arc;
    use std::time::Instant;

    use strassen::cuda_ffi::varena_bridge::{VarenaUploadContext, map_varena_err};
    use strassen::cuda_ffi::{
        CuDevicePtr, CublasLt, CudaBlockGraphRuntime, DeviceBuf, StrassenKernelOps, StreamHandle,
    };
    use strassen::tensor::summarize_bf16_latent;
    use strassen::scheduler::f32_to_bf16_bits;
    use strassen::weights::CheckpointResolver;
    use strassen::weights::varena_bind::{BoundBlockRegion, DEFAULT_PINNED_HOST_BUDGET_BYTES};
    use tensorfs::store::Checkpoint;

    use super::{
        Ltx25BenchConfig, Ltx25BenchReport, load_input_tensor_bf16,
        ltx25_timesteps_sinusoidal_bf16, read_peak_host_rss_bytes,
    };
    use crate::{
        Ltx25Config, Ltx25Error, Ltx25LatentGrid, Ltx25Model, Ltx25ScheduleKind,
        PerFrameModulationPlan, Result, build_audio_rope_tables, build_cross_attn_audio_rope_tables,
        build_cross_attn_video_rope_tables, build_ltx25_schedule, build_video_rope_tables,
    };

    const CUBLAS_WORKSPACE_BYTES: usize = 32 * 1024 * 1024;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

    /// Pre-allocated activation and workspace buffers whose device virtual addresses remain 100%
    /// invariant across all denoising steps so per-block `CUgraphExec` graphs capture once and
    /// replay cleanly.
    struct Ltx25Scratch {
        // Inputs & outputs
        video_latent: DeviceBuf,
        video_pred: DeviceBuf,
        audio_latent: DeviceBuf,
        audio_pred: DeviceBuf,
        text_video_embeds: DeviceBuf,
        text_audio_embeds: DeviceBuf,
        // Persistent block-to-block stream states
        video_hidden: DeviceBuf,
        audio_hidden: DeviceBuf,
        // Normalization & temporary linear outputs
        v_norm: DeviceBuf,
        v_norm2: DeviceBuf,
        v_tmp: DeviceBuf,
        a_norm: DeviceBuf,
        a_norm2: DeviceBuf,
        a_tmp: DeviceBuf,
        text_mod_v: DeviceBuf,
        text_mod_a: DeviceBuf,
        // Aliased Q/K/V/Attn & FFN intermediate buffers
        video_work: DeviceBuf,
        audio_work: DeviceBuf,
        gate_logits: DeviceBuf,
        // Global & per-block modulation scratch (per-frame `se-173` sized!)
        t_sin_v: DeviceBuf,
        t_sin_a: DeviceBuf,
        t_sin_scalar: DeviceBuf,
        temb_tmp_v: DeviceBuf,
        temb_silu_v: DeviceBuf,
        temb_emb_v: DeviceBuf,
        temb_v: DeviceBuf,
        temb_tmp_a: DeviceBuf,
        temb_silu_a: DeviceBuf,
        temb_emb_a: DeviceBuf,
        temb_a: DeviceBuf,
        temb_prompt_v: DeviceBuf,
        temb_prompt_a: DeviceBuf,
        temb_ca_v_ss: DeviceBuf,
        temb_ca_v_gate: DeviceBuf,
        temb_ca_a_ss: DeviceBuf,
        temb_ca_a_gate: DeviceBuf,
        // Per-block param-major `[num_params, frames, dim]` materialized tables
        mod_v: DeviceBuf,
        mod_a: DeviceBuf,
        mod_pv: DeviceBuf,
        mod_pa: DeviceBuf,
        mod_ca_v_ss: DeviceBuf,
        mod_ca_v_gate: DeviceBuf,
        mod_ca_a_ss: DeviceBuf,
        mod_ca_a_gate: DeviceBuf,
        mod_final_v: DeviceBuf,
        mod_final_a: DeviceBuf,
        // Precomputed F32 split-RoPE tables
        v_cos: DeviceBuf,
        v_sin: DeviceBuf,
        a_cos: DeviceBuf,
        a_sin: DeviceBuf,
        ca_v_cos: DeviceBuf,
        ca_v_sin: DeviceBuf,
        ca_a_cos: DeviceBuf,
        ca_a_sin: DeviceBuf,
        // Reusable cuBLASLt workspace
        cublas_ws: DeviceBuf,
    }

    impl Ltx25Scratch {
        fn allocate(
            runtime: &CudaBlockGraphRuntime,
            cfg: &Ltx25Config,
            video_tokens: usize,
            audio_tokens: usize,
            text_tokens: usize,
            mod_frames: usize,
        ) -> Result<Self> {
            let vd = cfg.video_dim() as usize;
            let ad = cfg.audio_dim() as usize;
            let v_ff = cfg.video_ff_dim() as usize;
            let a_ff = cfg.audio_ff_dim() as usize;
            let v_mod = cfg.video_mod_params() as usize;
            let a_mod = cfg.audio_mod_params() as usize;
            let td = cfg.timestep_embed_dim as usize;
            let v_heads = cfg.num_attention_heads as usize;
            let a_heads = cfg.audio_num_attention_heads as usize;
            let max_heads = v_heads.max(a_heads);
            let max_tokens = video_tokens.max(audio_tokens);

            // Size `video_work` to alias:
            //   attn1: [Q_v | K_v | V_v | Attn_v] = 4 * T_v * vd
            //   attn2: [Q_v | Attn_v | K_txt | V_txt] = (2 * T_v + 2 * T_txt) * vd
            //   a2v/v2a: (2 * T_v + 2 * T_a) * ad
            //   ff: T_v * v_ff (which equals 4 * T_v * vd when mlp_ratio=4)
            let v_work_elems = (4 * video_tokens * vd)
                .max((2 * video_tokens + 2 * text_tokens) * vd)
                .max((2 * video_tokens + 2 * audio_tokens) * ad)
                .max(video_tokens * v_ff);
            let a_work_elems = (4 * audio_tokens * ad)
                .max((2 * audio_tokens + 2 * text_tokens) * ad)
                .max(audio_tokens * a_ff);

            Ok(Self {
                video_latent: runtime.alloc_buf(video_tokens * (cfg.in_channels as usize) * 2)?,
                video_pred: runtime.alloc_buf(video_tokens * (cfg.out_channels as usize) * 2)?,
                audio_latent: runtime
                    .alloc_buf(audio_tokens * (cfg.audio_in_channels as usize) * 2)?,
                audio_pred: runtime
                    .alloc_buf(audio_tokens * (cfg.audio_out_channels as usize) * 2)?,
                text_video_embeds: runtime
                    .alloc_buf(text_tokens * (cfg.cross_attention_dim as usize) * 2)?,
                text_audio_embeds: runtime
                    .alloc_buf(text_tokens * (cfg.audio_cross_attention_dim as usize) * 2)?,
                video_hidden: runtime.alloc_buf(video_tokens * vd * 2)?,
                audio_hidden: runtime.alloc_buf(audio_tokens * ad * 2)?,
                v_norm: runtime.alloc_buf(video_tokens * vd * 2)?,
                v_norm2: runtime.alloc_buf(video_tokens * vd * 2)?,
                v_tmp: runtime.alloc_buf(video_tokens * vd * 2)?,
                a_norm: runtime.alloc_buf(audio_tokens * ad * 2)?,
                a_norm2: runtime.alloc_buf(audio_tokens * ad * 2)?,
                a_tmp: runtime.alloc_buf(audio_tokens * ad * 2)?,
                text_mod_v: runtime.alloc_buf(text_tokens * vd * 2)?,
                text_mod_a: runtime.alloc_buf(text_tokens * ad * 2)?,
                video_work: runtime.alloc_buf(v_work_elems * 2)?,
                audio_work: runtime.alloc_buf(a_work_elems * 2)?,
                gate_logits: runtime.alloc_buf(max_tokens * max_heads * 2)?,
                t_sin_v: runtime.alloc_buf(mod_frames * td * 2)?,
                t_sin_a: runtime.alloc_buf(td * 2)?,
                t_sin_scalar: runtime.alloc_buf(td * 2)?,
                temb_tmp_v: runtime.alloc_buf(mod_frames * vd * 2)?,
                temb_silu_v: runtime.alloc_buf(mod_frames * vd * 2)?,
                temb_emb_v: runtime.alloc_buf(mod_frames * vd * 2)?,
                temb_v: runtime.alloc_buf(mod_frames * v_mod * vd * 2)?,
                temb_tmp_a: runtime.alloc_buf(ad * 2)?,
                temb_silu_a: runtime.alloc_buf(ad * 2)?,
                temb_emb_a: runtime.alloc_buf(ad * 2)?,
                temb_a: runtime.alloc_buf(a_mod * ad * 2)?,
                temb_prompt_v: runtime.alloc_buf(2 * vd * 2)?,
                temb_prompt_a: runtime.alloc_buf(2 * ad * 2)?,
                temb_ca_v_ss: runtime.alloc_buf(4 * vd * 2)?,
                temb_ca_v_gate: runtime.alloc_buf(vd * 2)?,
                temb_ca_a_ss: runtime.alloc_buf(4 * ad * 2)?,
                temb_ca_a_gate: runtime.alloc_buf(ad * 2)?,
                mod_v: runtime.alloc_buf(v_mod * mod_frames * vd * 2)?,
                mod_a: runtime.alloc_buf(a_mod * ad * 2)?,
                mod_pv: runtime.alloc_buf(2 * vd * 2)?,
                mod_pa: runtime.alloc_buf(2 * ad * 2)?,
                mod_ca_v_ss: runtime.alloc_buf(4 * vd * 2)?,
                mod_ca_v_gate: runtime.alloc_buf(vd * 2)?,
                mod_ca_a_ss: runtime.alloc_buf(4 * ad * 2)?,
                mod_ca_a_gate: runtime.alloc_buf(ad * 2)?,
                mod_final_v: runtime.alloc_buf(2 * mod_frames * vd * 2)?,
                mod_final_a: runtime.alloc_buf(2 * ad * 2)?,
                v_cos: runtime.alloc_buf(video_tokens * (vd / 2) * 4)?,
                v_sin: runtime.alloc_buf(video_tokens * (vd / 2) * 4)?,
                a_cos: runtime.alloc_buf(audio_tokens * (ad / 2) * 4)?,
                a_sin: runtime.alloc_buf(audio_tokens * (ad / 2) * 4)?,
                ca_v_cos: runtime.alloc_buf(video_tokens * (ad / 2) * 4)?,
                ca_v_sin: runtime.alloc_buf(video_tokens * (ad / 2) * 4)?,
                ca_a_cos: runtime.alloc_buf(audio_tokens * (ad / 2) * 4)?,
                ca_a_sin: runtime.alloc_buf(audio_tokens * (ad / 2) * 4)?,
                cublas_ws: runtime.alloc_buf(CUBLAS_WORKSPACE_BYTES)?,
            })
        }

        fn total_bytes(&self) -> u64 {
            let bufs: [&DeviceBuf; 52] = [
                &self.video_latent,
                &self.video_pred,
                &self.audio_latent,
                &self.audio_pred,
                &self.text_video_embeds,
                &self.text_audio_embeds,
                &self.video_hidden,
                &self.audio_hidden,
                &self.v_norm,
                &self.v_norm2,
                &self.v_tmp,
                &self.a_norm,
                &self.a_norm2,
                &self.a_tmp,
                &self.text_mod_v,
                &self.text_mod_a,
                &self.video_work,
                &self.audio_work,
                &self.gate_logits,
                &self.t_sin_v,
                &self.t_sin_a,
                &self.t_sin_scalar,
                &self.temb_tmp_v,
                &self.temb_silu_v,
                &self.temb_emb_v,
                &self.temb_v,
                &self.temb_tmp_a,
                &self.temb_silu_a,
                &self.temb_emb_a,
                &self.temb_a,
                &self.temb_prompt_v,
                &self.temb_prompt_a,
                &self.temb_ca_v_ss,
                &self.temb_ca_v_gate,
                &self.temb_ca_a_ss,
                &self.temb_ca_a_gate,
                &self.mod_v,
                &self.mod_a,
                &self.mod_pv,
                &self.mod_pa,
                &self.mod_ca_v_ss,
                &self.mod_ca_v_gate,
                &self.mod_ca_a_ss,
                &self.mod_ca_a_gate,
                &self.mod_final_v,
                &self.mod_final_a,
                &self.v_cos,
                &self.v_sin,
                &self.a_cos,
                &self.a_sin,
                &self.ca_v_cos,
                &self.ca_v_sin,
            ];
            let base: u64 = bufs.iter().map(|b| b.bytes() as u64).sum();
            base + (self.ca_a_cos.bytes() + self.ca_a_sin.bytes() + self.cublas_ws.bytes()) as u64
        }
    }

    /// End-to-end zero-Python Rust LTX-2.5 GPU executor (`cuBLASLt` + `libstrassen_kernels_sm*.so`
    /// + `varena` VMM + per-block `CUgraphExec`).
    ///
    /// Drop order invariant: scratch buffers, `varena` weight regions, `CublasLt`, and `ops`
    /// MUST drop before `runtime` releases the primary CUDA context. [`Drop`] destroys all
    /// captured `CUgraphExec` handles first while sidecar fatbins and the primary context are live.
    pub struct Ltx25GpuRunner {
        model: Ltx25Model,
        grid: Ltx25LatentGrid,
        scratch: Ltx25Scratch,
        varena_plan: Option<Arc<strassen::alloc::plan::Plan>>,
        blocks: Vec<BoundBlockRegion>,
        pinned: BoundBlockRegion,
        varena_upload: Option<Arc<VarenaUploadContext>>,
        cublas: CublasLt,
        ops: StrassenKernelOps,
        text_tokens: usize,
        mod_frames: usize,
        rows_per_frame: usize,
        i2v: bool,
        strict_single_slot: bool,
        weight_bytes: u64,
        disk_bytes_read: u64,
        disk_load_ms: f64,
        initial_h2d_bytes: u64,
        initial_upload_ms: f64,
        process_init_ms: f64,
        synthetic: bool,
        use_varena: bool,
        use_graphs: bool,
        varena_device: Option<&'static strassen::alloc::Device>,
        runtime: CudaBlockGraphRuntime,
    }

    impl Drop for Ltx25GpuRunner {
        fn drop(&mut self) {
            if let Some(ref plan) = self.varena_plan {
                let _ = plan.deactivate();
            }
            let _ = self.runtime.sync_compute();
            if let Some(ref upload) = self.varena_upload {
                let _ = upload.sync_copy_stream();
            }
            self.varena_plan = None;
            self.runtime.destroy_block_graphs();
        }
    }

    impl Ltx25GpuRunner {
        /// Construct a live LTX-2.5 GPU runner from either `--store <tensorfs-dir>` or `--synthetic`.
        pub fn build(config: &Ltx25BenchConfig) -> Result<Self> {
            let grid = Ltx25LatentGrid::from_pixels(
                config.frames,
                config.height,
                config.width,
                config.fps,
            )?;
            if !config.synthetic && config.store_path.is_none() {
                return Err(Ltx25Error::Config(
                    "specify either `--store <CHECKPOINT>` or `--synthetic` for `bench_ltx25`"
                        .into(),
                ));
            }

            let t_setup = Instant::now();

            // 1. Resolve LTX-2.5 architecture & weight layout.
            let (checkpoint, model, resolved) = if let Some(ref store_path) = config.store_path {
                let ck = Arc::new(
                    Checkpoint::folder(store_path, None).map_err(strassen::Error::from)?,
                );
                let tf = ck
                    .component("transformer")
                    .map_err(strassen::Error::from)?;
                let model = Ltx25Model::from_component(tf)?;
                let resolved = CheckpointResolver::resolve(ck.header(), &model)?
                    .repack_logical_bf16();
                (Some(ck), model, resolved)
            } else {
                let model = Ltx25Model::ltx25_22b();
                let resolved = CheckpointResolver::synthetic_bf16(&model)?;
                (None, model, resolved)
            };

            let block_count = resolved.blocks.len();

            // 2. Activate `varena` VMM (if enabled) before creating block regions.
            let varena_device = if config.use_varena {
                strassen::alloc::activate(config.device, false).map_err(map_varena_err)?;
                if let Some(limit) = config.vram_limit_bytes {
                    let _ = strassen::alloc::set_limit(config.device, Some(limit as usize))
                        .map_err(map_varena_err)?;
                }
                Some(strassen::alloc::Device::open(config.device).map_err(map_varena_err)?)
            } else {
                None
            };

            // 3. Initialize CUDA Driver runtime, cuBLASLt, and Strassen kernel sidecar.
            let runtime = CudaBlockGraphRuntime::new_on_device(config.device, block_count)?;
            let cublas = CublasLt::load()?;
            let ops = StrassenKernelOps::load(&config.sidecar_path)?;
            // Fail fast if sidecar predates the LTX-2.5 elementwise kernels.
            ops.require_ltx_ops()?;

            let video_tokens = grid.video_tokens();
            let audio_tokens = grid.audio_tokens();
            let text_tokens = config.text_tokens.max(1) as usize;
            let (mod_frames, rows_per_frame) = if config.i2v {
                (grid.latent_frames, grid.tokens_per_frame())
            } else {
                (1, 0)
            };

            // 4. Bind pinned shared weights and per-block regions into `varena` or `DeviceBuf`.
            let set_name = model.variant_name();
            let mut disk_bytes_read = 0u64;
            let mut disk_load_ms = 0.0_f64;
            let mut initial_h2d_bytes = 0u64;

            let (pinned, blocks, varena_upload, varena_plan, strict_single_slot) =
                if let Some(vdev) = varena_device {
                    let upload = Arc::new(VarenaUploadContext::from_runtime(&runtime)?);
                    let mut pinned_budget = DEFAULT_PINNED_HOST_BUDGET_BYTES;
                    let pack_t0 = Instant::now();
                    let pinned = match &checkpoint {
                        Some(ck) => {
                            let (reg, dbytes) = BoundBlockRegion::from_checkpoint_varena(
                                &runtime,
                                vdev,
                                Arc::clone(&upload),
                                ck,
                                &resolved.component,
                                resolved.pinned.clone(),
                                &set_name,
                                &mut pinned_budget,
                            )?;
                            disk_bytes_read = disk_bytes_read.saturating_add(dbytes);
                            reg
                        }
                        None => BoundBlockRegion::from_synthetic_varena(
                            &runtime,
                            vdev,
                            Arc::clone(&upload),
                            resolved.pinned.clone(),
                            config.seed,
                            &set_name,
                        )?,
                    };
                    let mut blocks = Vec::with_capacity(block_count);
                    for (i, layout) in resolved.blocks.iter().enumerate() {
                        let b = match &checkpoint {
                            Some(ck) => {
                                let (reg, dbytes) = BoundBlockRegion::from_checkpoint_varena(
                                    &runtime,
                                    vdev,
                                    Arc::clone(&upload),
                                    ck,
                                    &resolved.component,
                                    layout.clone(),
                                    &set_name,
                                    &mut pinned_budget,
                                )?;
                                disk_bytes_read = disk_bytes_read.saturating_add(dbytes);
                                reg
                            }
                            None => BoundBlockRegion::from_synthetic_varena(
                                &runtime,
                                vdev,
                                Arc::clone(&upload),
                                layout.clone(),
                                config.seed.wrapping_add((i as u64 + 1) * 1009),
                                &set_name,
                            )?,
                        };
                        blocks.push(b);
                    }
                    if checkpoint.is_some() {
                        disk_load_ms = pack_t0.elapsed().as_secs_f64() * 1000.0;
                    }
                    let max_block_bytes = blocks
                        .iter()
                        .map(|b| b.layout.aligned_bytes)
                        .max()
                        .unwrap_or(0);
                    let lookahead_depth = strassen::graph::recommended_varena_lookahead_depth(
                        config.vram_limit_bytes,
                        max_block_bytes,
                    );
                    let strict_single_slot = lookahead_depth <= 1;
                    let plan_regions: Vec<Arc<strassen::alloc::Region>> = blocks
                        .iter()
                        .filter_map(BoundBlockRegion::varena_region)
                        .collect();
                    let plan = if !strict_single_slot && !plan_regions.is_empty() {
                        Some(
                            strassen::alloc::plan::Plan::new(
                                config.device,
                                vec![("denoise".to_owned(), plan_regions)],
                            )
                            .map_err(map_varena_err)?,
                        )
                    } else {
                        None
                    };
                    (pinned, blocks, Some(upload), plan, strict_single_slot)
                } else {
                    let pack_t0 = Instant::now();
                    let pinned = match &checkpoint {
                        Some(ck) => {
                            let (reg, dbytes, h2d) = BoundBlockRegion::from_checkpoint_standalone(
                                &runtime,
                                ck,
                                &resolved.component,
                                resolved.pinned.clone(),
                            )?;
                            disk_bytes_read = disk_bytes_read.saturating_add(dbytes);
                            initial_h2d_bytes = initial_h2d_bytes.saturating_add(h2d);
                            reg
                        }
                        None => {
                            let (reg, h2d) = BoundBlockRegion::from_synthetic_standalone(
                                &runtime,
                                resolved.pinned.clone(),
                                config.seed,
                            )?;
                            initial_h2d_bytes = initial_h2d_bytes.saturating_add(h2d);
                            reg
                        }
                    };
                    let mut blocks = Vec::with_capacity(block_count);
                    for (i, layout) in resolved.blocks.iter().enumerate() {
                        let b = match &checkpoint {
                            Some(ck) => {
                                let (reg, dbytes, h2d) =
                                    BoundBlockRegion::from_checkpoint_standalone(
                                        &runtime,
                                        ck,
                                        &resolved.component,
                                        layout.clone(),
                                    )?;
                                disk_bytes_read = disk_bytes_read.saturating_add(dbytes);
                                initial_h2d_bytes = initial_h2d_bytes.saturating_add(h2d);
                                reg
                            }
                            None => {
                                let (reg, h2d) = BoundBlockRegion::from_synthetic_standalone(
                                    &runtime,
                                    layout.clone(),
                                    config.seed.wrapping_add((i as u64 + 1) * 1009),
                                )?;
                                initial_h2d_bytes = initial_h2d_bytes.saturating_add(h2d);
                                reg
                            }
                        };
                        blocks.push(b);
                    }
                    if checkpoint.is_some() {
                        disk_load_ms = pack_t0.elapsed().as_secs_f64() * 1000.0;
                    }
                    (pinned, blocks, None, None, false)
                };

            // 5. Allocate fixed-VA scratch & upload precomputed 3D/1D split-RoPE tables + initial inputs.
            let scratch = Ltx25Scratch::allocate(
                &runtime,
                &model.config,
                video_tokens,
                audio_tokens,
                text_tokens,
                mod_frames,
            )?;

            let copy_stream = runtime.copy_stream_handle();
            let (v_cos, v_sin) = build_video_rope_tables(
                &model.config,
                grid.latent_frames,
                grid.latent_height,
                grid.latent_width,
                grid.fps,
            );
            upload_f32_slice(&scratch.v_cos, &v_cos, copy_stream)?;
            upload_f32_slice(&scratch.v_sin, &v_sin, copy_stream)?;

            let (a_cos, a_sin) = build_audio_rope_tables(&model.config, grid.audio_latent_frames);
            upload_f32_slice(&scratch.a_cos, &a_cos, copy_stream)?;
            upload_f32_slice(&scratch.a_sin, &a_sin, copy_stream)?;

            let (ca_v_cos, ca_v_sin) = build_cross_attn_video_rope_tables(
                &model.config,
                grid.latent_frames,
                grid.latent_height,
                grid.latent_width,
                grid.fps,
            );
            upload_f32_slice(&scratch.ca_v_cos, &ca_v_cos, copy_stream)?;
            upload_f32_slice(&scratch.ca_v_sin, &ca_v_sin, copy_stream)?;

            let (ca_a_cos, ca_a_sin) =
                build_cross_attn_audio_rope_tables(&model.config, grid.audio_latent_frames);
            upload_f32_slice(&scratch.ca_a_cos, &ca_a_cos, copy_stream)?;
            upload_f32_slice(&scratch.ca_a_sin, &ca_a_sin, copy_stream)?;

            // Load initial inputs from `--load-inputs <dir>` (exact Python parity) or deterministic PRNG.
            let v_elems = video_tokens * (model.config.in_channels as usize);
            let a_elems = audio_tokens * (model.config.audio_in_channels as usize);
            let tv_elems = text_tokens * (model.config.cross_attention_dim as usize);
            let ta_elems = text_tokens * (model.config.audio_cross_attention_dim as usize);

            let (v_bytes, a_bytes, tv_bytes, ta_bytes) = if let Some(ref dir) = config.load_inputs {
                (
                    load_input_tensor_bf16(&dir.join("video_latents.bin"), v_elems)?,
                    load_input_tensor_bf16(&dir.join("audio_latents.bin"), a_elems)?,
                    load_input_tensor_bf16(&dir.join("video_prompt_embeds.bin"), tv_elems)?,
                    load_input_tensor_bf16(&dir.join("audio_prompt_embeds.bin"), ta_elems)?,
                )
            } else {
                (
                    deterministic_bf16_vec(config.seed ^ 0x4c54_5832_0000_0001, v_elems, 0.5),
                    deterministic_bf16_vec(config.seed ^ 0x4c54_5832_0000_0002, a_elems, 0.5),
                    deterministic_bf16_vec(config.seed ^ 0x4c54_5832_0000_0003, tv_elems, 0.1),
                    deterministic_bf16_vec(config.seed ^ 0x4c54_5832_0000_0004, ta_elems, 0.1),
                )
            };

            scratch.video_latent.upload_sync(&v_bytes, copy_stream)?;
            scratch.audio_latent.upload_sync(&a_bytes, copy_stream)?;
            scratch
                .text_video_embeds
                .upload_sync(&tv_bytes, copy_stream)?;
            scratch
                .text_audio_embeds
                .upload_sync(&ta_bytes, copy_stream)?;

            let initial_upload_ms = t_setup.elapsed().as_secs_f64() * 1000.0;

            Ok(Self {
                model,
                grid,
                scratch,
                varena_plan,
                blocks,
                pinned,
                varena_upload,
                cublas,
                ops,
                text_tokens,
                mod_frames,
                rows_per_frame,
                i2v: config.i2v,
                strict_single_slot,
                weight_bytes: resolved.total_stored_bytes,
                disk_bytes_read,
                disk_load_ms,
                initial_h2d_bytes,
                initial_upload_ms,
                process_init_ms: config.process_init_ms,
                synthetic: checkpoint.is_none(),
                use_varena: varena_device.is_some(),
                use_graphs: config.use_graphs,
                varena_device,
                runtime,
            })
        }

        /// Execute the configured LTX-2.5 denoising steps on GPU, capturing per-block
        /// `CUgraphExec` graphs on step 0 and replaying them on steps `1..steps`, returning
        /// full timing, disk/H2D/VMM, VRAM, RSS, and latent parity telemetry.
        pub fn run_benchmark(&mut self, config: &Ltx25BenchConfig) -> Result<Ltx25BenchReport> {
            let sigmas = resolve_sigmas(config)?;
            let sm_code = self.runtime.sm_code()?;
            let num_steps = sigmas.len().saturating_sub(1);

            let mut per_step_ms = Vec::with_capacity(num_steps);
            let mut h2d_bytes_per_step = Vec::with_capacity(num_steps);
            let mut graph_capture_ms = 0.0_f64;
            let mut prefetch_stall_ms = 0.0_f64;
            let mut block_replay_sum_ms = 0.0_f64;
            let mut block_replay_count = 0usize;
            let mut peak_vram_bytes = 0u64;

            let mut block_events = Vec::with_capacity(self.blocks.len());
            for _ in 0..self.blocks.len() {
                block_events.push((self.runtime.timing_event()?, self.runtime.timing_event()?));
            }

            if let Some(ref upload) = self.varena_upload {
                let enable_now = !self.use_graphs;
                upload.set_async_enabled(enable_now);
                upload.set_ahead_enabled(enable_now && !self.strict_single_slot);
            }
            if !self.use_graphs
                && !self.strict_single_slot
                && let Some(ref plan) = self.varena_plan
            {
                plan.activate("denoise").map_err(map_varena_err)?;
            }

            let denoise_start = Instant::now();

            for (step_idx, win) in sigmas.windows(2).enumerate() {
                let sigma_now = win[0];
                let sigma_next = win[1];
                let step_t0 = Instant::now();
                let h2d_before = self.total_h2d_bytes();
                let measure_block = step_idx > 0 || num_steps == 1;
                let sample_per_block_vram = step_idx == 0;

                let mod_plan = if self.i2v {
                    PerFrameModulationPlan::image_to_video(
                        &self.grid,
                        sigma_now,
                        self.model.config.timestep_scale_multiplier,
                    )
                } else {
                    PerFrameModulationPlan::uniform_t2v(
                        sigma_now,
                        self.model.config.timestep_scale_multiplier,
                    )
                };

                // 1. Pinned shared prefix: proj_in, audio_proj_in, keyframe pos emb, global AdaLN embedders.
                self.run_prefix(&mod_plan)?;

                // 2. All 48 dual-stream audio-video transformer blocks with per-block `CUgraphExec`.
                for (block_idx, (ev_start, ev_end)) in block_events.iter().enumerate() {
                    let compute_stream = self.runtime.compute_stream_handle();
                    let pin_t0 = Instant::now();
                    let _pin = self.blocks[block_idx].acquire_pin(compute_stream)?;
                    prefetch_stall_ms += pin_t0.elapsed().as_secs_f64() * 1000.0;

                    if self.use_graphs {
                        if self.runtime.block_graph(block_idx).is_none() {
                            let cap_guard = if self.use_varena {
                                Some(
                                    strassen::alloc::enter_capture(self.runtime.device())
                                        .map_err(map_varena_err)?,
                                )
                            } else {
                                None
                            };
                            let cap_t0 = Instant::now();
                            let block = &self.blocks[block_idx];
                            let cfg = &self.model.config;
                            let cublas = &self.cublas;
                            let ops = &self.ops;
                            let scratch = &self.scratch;
                            let video_tokens = self.grid.video_tokens();
                            let audio_tokens = self.grid.audio_tokens();
                            let text_tokens = self.text_tokens;
                            let mod_frames = self.mod_frames;
                            let rows_per_frame = self.rows_per_frame;
                            self.runtime.capture_block_graph(block_idx, || {
                                record_ltx25_block(
                                    block_idx,
                                    cfg,
                                    block,
                                    scratch,
                                    cublas,
                                    ops,
                                    video_tokens,
                                    audio_tokens,
                                    text_tokens,
                                    mod_frames,
                                    rows_per_frame,
                                    compute_stream,
                                )
                            })?;
                            let cap_ms = cap_t0.elapsed().as_secs_f64() * 1000.0;
                            drop(cap_guard);
                            graph_capture_ms += cap_ms;
                        }

                        if measure_block {
                            ev_start.record(compute_stream)?;
                        }
                        self.runtime.launch_block_graph(block_idx)?;
                        if measure_block {
                            ev_end.record(compute_stream)?;
                        }
                    } else {
                        if measure_block {
                            ev_start.record(compute_stream)?;
                        }
                        record_ltx25_block(
                            block_idx,
                            &self.model.config,
                            &self.blocks[block_idx],
                            &self.scratch,
                            &self.cublas,
                            &self.ops,
                            self.grid.video_tokens(),
                            self.grid.audio_tokens(),
                            self.text_tokens,
                            self.mod_frames,
                            self.rows_per_frame,
                            compute_stream,
                        )?;
                        if measure_block {
                            ev_end.record(compute_stream)?;
                        }
                    }

                    if sample_per_block_vram
                        && let Ok((free, total)) = self.runtime.mem_info()
                    {
                        let used = total.saturating_sub(free) as u64;
                        if used > peak_vram_bytes {
                            peak_vram_bytes = used;
                        }
                    }
                }

                // 3. Final output heads (`norm_out` + `proj_out`, `audio_norm_out` + `audio_proj_out`)
                //    + rectified-flow Euler step on both video and audio latents.
                let dt = (sigma_next - sigma_now) as f32;
                self.run_suffix_and_euler(dt)?;
                self.runtime.sync_compute()?;

                per_step_ms.push(step_t0.elapsed().as_secs_f64() * 1000.0);
                h2d_bytes_per_step.push(self.total_h2d_bytes().saturating_sub(h2d_before));

                if step_idx == 0 && self.use_graphs {
                    if let Some(ref upload) = self.varena_upload {
                        upload.set_async_enabled(true);
                        upload.set_ahead_enabled(!self.strict_single_slot);
                    }
                    if !self.strict_single_slot
                        && let Some(ref plan) = self.varena_plan
                    {
                        plan.activate("denoise").map_err(map_varena_err)?;
                    }
                }

                if measure_block {
                    for (ev_s, ev_e) in &block_events {
                        block_replay_sum_ms += f64::from(ev_e.elapsed_ms_since(ev_s)?);
                        block_replay_count += 1;
                    }
                }
                if let Ok((free, total)) = self.runtime.mem_info() {
                    let used = total.saturating_sub(free) as u64;
                    if used > peak_vram_bytes {
                        peak_vram_bytes = used;
                    }
                }
            }

            let total_denoise_ms = denoise_start.elapsed().as_secs_f64() * 1000.0;
            let step0_ms = per_step_ms.first().copied().unwrap_or(0.0);
            let steady_step_ms = if per_step_ms.len() > 1 {
                let tail = &per_step_ms[1..];
                tail.iter().sum::<f64>() / (tail.len() as f64)
            } else {
                step0_ms
            };
            let mean_block_ms = if block_replay_count > 0 {
                block_replay_sum_ms / (block_replay_count as f64)
            } else {
                0.0
            };

            // Download final denoised video & audio latents for parity stats & optional dump.
            let compute_stream = self.runtime.compute_stream_handle();
            let mut raw_video = vec![0u8; self.scratch.video_latent.bytes()];
            self.scratch
                .video_latent
                .download_sync(&mut raw_video, compute_stream)?;
            let (video_f32, video_latent_stats) = summarize_bf16_latent(&raw_video);

            let mut raw_audio = vec![0u8; self.scratch.audio_latent.bytes()];
            self.scratch
                .audio_latent
                .download_sync(&mut raw_audio, compute_stream)?;
            let (audio_f32, audio_latent_stats) = summarize_bf16_latent(&raw_audio);

            let dumped_latent_path = if let Some(ref dump_path) = config.dump_latent {
                write_f32_le(dump_path, &video_f32)?;
                Some(dump_path.display().to_string())
            } else {
                None
            };
            let dumped_audio_latent_path = if let Some(ref dump_path) = config.dump_audio_latent {
                write_f32_le(dump_path, &audio_f32)?;
                Some(dump_path.display().to_string())
            } else {
                None
            };

            let disk_bytes_read = self.disk_bytes_read;
            let disk_load_ms = self.disk_load_ms;
            let disk_gbps = if disk_load_ms > 0.0 {
                (disk_bytes_read as f64) / (disk_load_ms / 1000.0) / 1e9
            } else {
                0.0
            };
            let evictions = self
                .varena_device
                .and_then(|vdev| vdev.stats().ok())
                .map_or(0, |st| st.evictions);
            let h2d_bytes_moved = self.total_h2d_bytes();
            let peak_host_rss_bytes = read_peak_host_rss_bytes();
            let non_finite_count = video_latent_stats.non_finite + audio_latent_stats.non_finite;

            Ok(Ltx25BenchReport {
                variant: self.model.variant_name(),
                sm_code,
                synthetic_weights: self.synthetic,
                use_varena: self.use_varena,
                use_graphs: self.use_graphs,
                i2v_per_frame: self.i2v,
                width: self.grid.pixel_width,
                height: self.grid.pixel_height,
                frames: self.grid.pixel_frames,
                fps: self.grid.fps,
                video_tokens: self.grid.video_tokens(),
                audio_tokens: self.grid.audio_tokens(),
                text_tokens: self.text_tokens,
                mod_frames: self.mod_frames,
                steps: per_step_ms.len(),
                blocks: self.blocks.len(),
                weight_bytes: self.weight_bytes,
                activation_bytes: self.scratch.total_bytes(),
                process_init_ms: self.process_init_ms,
                disk_load_ms,
                disk_bytes_read,
                disk_gbps,
                initial_upload_ms: self.initial_upload_ms,
                graph_capture_ms,
                per_step_ms,
                step0_ms,
                steady_step_ms,
                mean_block_ms,
                h2d_bytes_moved,
                h2d_bytes_per_step,
                evictions,
                prefetch_stall_ms,
                peak_vram_bytes,
                peak_vram_gib: (peak_vram_bytes as f64) / GIB,
                peak_host_rss_bytes,
                non_finite_count,
                latent_l2_norm: video_latent_stats.l2_norm,
                total_denoise_ms,
                audio_latent_l2_norm: audio_latent_stats.l2_norm,
                video_latent_stats,
                audio_latent_stats,
                dumped_latent_path,
                dumped_audio_latent_path,
            })
        }

        fn total_h2d_bytes(&self) -> u64 {
            if let Some(ref upload) = self.varena_upload {
                return upload.h2d_bytes_moved();
            }
            self.initial_h2d_bytes
        }

        /// Run one `LTX2AdaLayerNormSingle` MLP:
        /// `emb = linear_2(silu(linear_1(t_sin)))`, `out = linear(silu(emb))`.
        #[allow(clippy::too_many_arguments)]
        fn run_adaln_single(
            &self,
            prefix: &str,
            t_sin: CuDevicePtr,
            rows: usize,
            dim: usize,
            num_mod_params: usize,
            tmp: CuDevicePtr,
            silu_buf: CuDevicePtr,
            emb_out: CuDevicePtr,
            mod_out: CuDevicePtr,
            stream: StreamHandle,
        ) -> Result<()> {
            let td = self.model.config.timestep_embed_dim as usize;
            let w1 = self
                .pinned
                .tensor_va(&format!("{prefix}.emb.timestep_embedder.linear_1.weight"))?;
            let b1 = self
                .pinned
                .tensor_va(&format!("{prefix}.emb.timestep_embedder.linear_1.bias"))?;
            let w2 = self
                .pinned
                .tensor_va(&format!("{prefix}.emb.timestep_embedder.linear_2.weight"))?;
            let b2 = self
                .pinned
                .tensor_va(&format!("{prefix}.emb.timestep_embedder.linear_2.bias"))?;
            let wl = self.pinned.tensor_va(&format!("{prefix}.linear.weight"))?;
            let bl = self.pinned.tensor_va(&format!("{prefix}.linear.bias"))?;

            self.cublas.linear_bf16(
                t_sin,
                w1,
                tmp,
                rows,
                dim,
                td,
                &self.scratch.cublas_ws,
                stream,
            )?;
            self.ops
                .add_bias_bf16(tmp, b1, rows as i64, dim as i32, stream)?;
            self.ops
                .silu_bf16(tmp, silu_buf, (rows * dim) as i64, stream)?;

            self.cublas.linear_bf16(
                silu_buf,
                w2,
                emb_out,
                rows,
                dim,
                dim,
                &self.scratch.cublas_ws,
                stream,
            )?;
            self.ops
                .add_bias_bf16(emb_out, b2, rows as i64, dim as i32, stream)?;
            self.ops
                .silu_bf16(emb_out, silu_buf, (rows * dim) as i64, stream)?;

            let out_dim = num_mod_params * dim;
            self.cublas.linear_bf16(
                silu_buf,
                wl,
                mod_out,
                rows,
                out_dim,
                dim,
                &self.scratch.cublas_ws,
                stream,
            )?;
            self.ops
                .add_bias_bf16(mod_out, bl, rows as i64, out_dim as i32, stream)?;
            Ok(())
        }

        fn run_prefix(&self, plan: &PerFrameModulationPlan) -> Result<()> {
            let stream = self.runtime.compute_stream_handle();
            let _pin = self.pinned.acquire_pin(stream)?;
            let cfg = &self.model.config;
            let vd = cfg.video_dim() as usize;
            let ad = cfg.audio_dim() as usize;
            let td = cfg.timestep_embed_dim as usize;
            let tv = self.grid.video_tokens();
            let ta = self.grid.audio_tokens();

            // 1. Patchify input projections (`proj_in`, `audio_proj_in`).
            self.cublas.linear_bf16(
                self.scratch.video_latent.ptr(),
                self.pinned.tensor_va("proj_in.weight")?,
                self.scratch.video_hidden.ptr(),
                tv,
                vd,
                cfg.in_channels as usize,
                &self.scratch.cublas_ws,
                stream,
            )?;
            self.ops.add_bias_bf16(
                self.scratch.video_hidden.ptr(),
                self.pinned.tensor_va("proj_in.bias")?,
                tv as i64,
                vd as i32,
                stream,
            )?;

            // Optional keyframe abs pos embedding on frame 0 (`I2V` / `Retake`).
            if cfg.use_keyframes_abs_pos_embedding && plan.mark_first_frame_keyframe {
                let frame0_tokens = self.grid.tokens_per_frame() as i64;
                self.ops.add_bias_bf16(
                    self.scratch.video_hidden.ptr(),
                    self.pinned.tensor_va("keyframes_abs_pos_embedding")?,
                    frame0_tokens,
                    vd as i32,
                    stream,
                )?;
            }

            self.cublas.linear_bf16(
                self.scratch.audio_latent.ptr(),
                self.pinned.tensor_va("audio_proj_in.weight")?,
                self.scratch.audio_hidden.ptr(),
                ta,
                ad,
                cfg.audio_in_channels as usize,
                &self.scratch.cublas_ws,
                stream,
            )?;
            self.ops.add_bias_bf16(
                self.scratch.audio_hidden.ptr(),
                self.pinned.tensor_va("audio_proj_in.bias")?,
                ta as i64,
                ad as i32,
                stream,
            )?;

            // 2. Global video (`1` or `F` rows per `se-173`) & audio timestep embeddings.
            let t_v_bytes = ltx25_timesteps_sinusoidal_bf16(&plan.frame_timesteps, td);
            self.scratch.t_sin_v.upload_sync(&t_v_bytes, stream)?;
            self.run_adaln_single(
                "time_embed",
                self.scratch.t_sin_v.ptr(),
                self.mod_frames,
                vd,
                cfg.video_mod_params() as usize,
                self.scratch.temb_tmp_v.ptr(),
                self.scratch.temb_silu_v.ptr(),
                self.scratch.temb_emb_v.ptr(),
                self.scratch.temb_v.ptr(),
                stream,
            )?;

            let t_a_bytes = ltx25_timesteps_sinusoidal_bf16(&[plan.audio_sigma], td);
            self.scratch.t_sin_a.upload_sync(&t_a_bytes, stream)?;
            self.run_adaln_single(
                "audio_time_embed",
                self.scratch.t_sin_a.ptr(),
                1,
                ad,
                cfg.audio_mod_params() as usize,
                self.scratch.temb_tmp_a.ptr(),
                self.scratch.temb_silu_a.ptr(),
                self.scratch.temb_emb_a.ptr(),
                self.scratch.temb_a.ptr(),
                stream,
            )?;

            // 3. Global prompt AdaLN modulation (`prompt_adaln`, `audio_prompt_adaln`).
            let sigma_v_bytes = ltx25_timesteps_sinusoidal_bf16(&[plan.video_sigma], td);
            self.scratch
                .t_sin_scalar
                .upload_sync(&sigma_v_bytes, stream)?;
            if cfg.prompt_modulation() && cfg.use_prompt_adaln_single {
                self.run_adaln_single(
                    "prompt_adaln",
                    self.scratch.t_sin_scalar.ptr(),
                    1,
                    vd,
                    2,
                    self.scratch.temb_tmp_v.ptr(),
                    self.scratch.temb_silu_v.ptr(),
                    self.scratch.temb_tmp_v.ptr(),
                    self.scratch.temb_prompt_v.ptr(),
                    stream,
                )?;
                self.run_adaln_single(
                    "audio_prompt_adaln",
                    self.scratch.t_sin_a.ptr(),
                    1,
                    ad,
                    2,
                    self.scratch.temb_tmp_a.ptr(),
                    self.scratch.temb_silu_a.ptr(),
                    self.scratch.temb_tmp_a.ptr(),
                    self.scratch.temb_prompt_a.ptr(),
                    stream,
                )?;
            }

            // 4. Global cross-modal AV modulation (`use_cross_timestep = True`: video uses audio_sigma, audio uses video_sigma).
            let gate_factor = cfg.cross_attn_gate_scale_factor() as f32;
            self.run_adaln_single(
                "av_cross_attn_video_scale_shift",
                self.scratch.t_sin_a.ptr(),
                1,
                vd,
                4,
                self.scratch.temb_tmp_v.ptr(),
                self.scratch.temb_silu_v.ptr(),
                self.scratch.temb_tmp_v.ptr(),
                self.scratch.temb_ca_v_ss.ptr(),
                stream,
            )?;
            let ca_v_gate_bytes =
                ltx25_timesteps_sinusoidal_bf16(&[plan.audio_sigma * gate_factor], td);
            self.scratch
                .t_sin_scalar
                .upload_sync(&ca_v_gate_bytes, stream)?;
            self.run_adaln_single(
                "av_cross_attn_video_a2v_gate",
                self.scratch.t_sin_scalar.ptr(),
                1,
                vd,
                1,
                self.scratch.temb_tmp_v.ptr(),
                self.scratch.temb_silu_v.ptr(),
                self.scratch.temb_tmp_v.ptr(),
                self.scratch.temb_ca_v_gate.ptr(),
                stream,
            )?;

            self.scratch
                .t_sin_scalar
                .upload_sync(&sigma_v_bytes, stream)?;
            self.run_adaln_single(
                "av_cross_attn_audio_scale_shift",
                self.scratch.t_sin_scalar.ptr(),
                1,
                ad,
                4,
                self.scratch.temb_tmp_a.ptr(),
                self.scratch.temb_silu_a.ptr(),
                self.scratch.temb_tmp_a.ptr(),
                self.scratch.temb_ca_a_ss.ptr(),
                stream,
            )?;
            let ca_a_gate_bytes =
                ltx25_timesteps_sinusoidal_bf16(&[plan.video_sigma * gate_factor], td);
            self.scratch
                .t_sin_scalar
                .upload_sync(&ca_a_gate_bytes, stream)?;
            self.run_adaln_single(
                "av_cross_attn_audio_v2a_gate",
                self.scratch.t_sin_scalar.ptr(),
                1,
                ad,
                1,
                self.scratch.temb_tmp_a.ptr(),
                self.scratch.temb_silu_a.ptr(),
                self.scratch.temb_tmp_a.ptr(),
                self.scratch.temb_ca_a_gate.ptr(),
                stream,
            )?;
            Ok(())
        }

        fn run_suffix_and_euler(&self, dt: f32) -> Result<()> {
            let stream = self.runtime.compute_stream_handle();
            let _pin = self.pinned.acquire_pin(stream)?;
            let cfg = &self.model.config;
            let vd = cfg.video_dim() as usize;
            let ad = cfg.audio_dim() as usize;
            let tv = self.grid.video_tokens();
            let ta = self.grid.audio_tokens();

            // Video output: `scale_shift_table [2, vd] + embedded_timestep [F, 1, vd]` -> LayerNorm -> proj_out.
            self.ops.add_table_mod_bf16(
                Some(self.scratch.temb_emb_v.ptr()),
                self.pinned.tensor_va("scale_shift_table")?,
                self.scratch.mod_final_v.ptr(),
                self.mod_frames as i64,
                2,
                vd as i32,
                true,
                stream,
            )?;
            let v_shift = self.scratch.mod_final_v.ptr();
            let v_scale = v_shift + (self.mod_frames * vd * 2) as u64;
            self.ops.fused_adaln_layernorm_bf16(
                self.scratch.v_norm.ptr(),
                self.scratch.video_hidden.ptr(),
                None,
                None,
                Some(v_shift),
                Some(v_scale),
                tv as i64,
                vd as i32,
                self.rows_per_frame as i64,
                cfg.norm_eps,
                stream,
            )?;
            self.cublas.linear_bf16(
                self.scratch.v_norm.ptr(),
                self.pinned.tensor_va("proj_out.weight")?,
                self.scratch.video_pred.ptr(),
                tv,
                cfg.out_channels as usize,
                vd,
                &self.scratch.cublas_ws,
                stream,
            )?;
            self.ops.add_bias_bf16(
                self.scratch.video_pred.ptr(),
                self.pinned.tensor_va("proj_out.bias")?,
                tv as i64,
                cfg.out_channels as i32,
                stream,
            )?;

            // Audio output: `audio_scale_shift_table [2, ad] + audio_embedded_timestep [1, 1, ad]` -> LayerNorm -> audio_proj_out.
            self.ops.add_table_mod_bf16(
                Some(self.scratch.temb_emb_a.ptr()),
                self.pinned.tensor_va("audio_scale_shift_table")?,
                self.scratch.mod_final_a.ptr(),
                1,
                2,
                ad as i32,
                true,
                stream,
            )?;
            let a_shift = self.scratch.mod_final_a.ptr();
            let a_scale = a_shift + (ad * 2) as u64;
            self.ops.fused_adaln_layernorm_bf16(
                self.scratch.a_norm.ptr(),
                self.scratch.audio_hidden.ptr(),
                None,
                None,
                Some(a_shift),
                Some(a_scale),
                ta as i64,
                ad as i32,
                0,
                cfg.norm_eps,
                stream,
            )?;
            self.cublas.linear_bf16(
                self.scratch.a_norm.ptr(),
                self.pinned.tensor_va("audio_proj_out.weight")?,
                self.scratch.audio_pred.ptr(),
                ta,
                cfg.audio_out_channels as usize,
                ad,
                &self.scratch.cublas_ws,
                stream,
            )?;
            self.ops.add_bias_bf16(
                self.scratch.audio_pred.ptr(),
                self.pinned.tensor_va("audio_proj_out.bias")?,
                ta as i64,
                cfg.audio_out_channels as i32,
                stream,
            )?;

            // Rectified-flow Euler update on both video and audio latents.
            // Note: in I2V mode, frame 0 is clean conditioning (`mask = 0`), so skip updating frame 0!
            let (v_lat_ptr, v_pred_ptr, v_euler_elems) = if self.i2v && self.grid.latent_frames > 1 {
                let skip_elems = self.grid.tokens_per_frame() * (cfg.in_channels as usize);
                let skip_bytes = skip_elems * 2;
                let rem_elems = tv * (cfg.in_channels as usize) - skip_elems;
                (
                    self.scratch.video_latent.ptr_at(skip_bytes)?,
                    self.scratch.video_pred.ptr_at(skip_bytes)?,
                    rem_elems as i64,
                )
            } else {
                (
                    self.scratch.video_latent.ptr(),
                    self.scratch.video_pred.ptr(),
                    (tv * (cfg.in_channels as usize)) as i64,
                )
            };
            self.ops
                .euler_step_bf16(v_lat_ptr, v_pred_ptr, dt, v_euler_elems, stream)?;
            self.ops.euler_step_bf16(
                self.scratch.audio_latent.ptr(),
                self.scratch.audio_pred.ptr(),
                dt,
                (ta * (cfg.audio_in_channels as usize)) as i64,
                stream,
            )?;
            Ok(())
        }
    }

    /// Record one complete LTX-2.5 dual-stream Audio+Video transformer block
    /// (`transformer_blocks.{idx}`) onto `stream` (capturable as a single per-block `CUgraphExec`).
    #[allow(clippy::too_many_arguments)]
    fn record_ltx25_block(
        idx: usize,
        cfg: &Ltx25Config,
        block: &BoundBlockRegion,
        scratch: &Ltx25Scratch,
        cublas: &CublasLt,
        ops: &StrassenKernelOps,
        video_tokens: usize,
        audio_tokens: usize,
        text_tokens: usize,
        mod_frames: usize,
        rows_per_frame: usize,
        stream: StreamHandle,
    ) -> strassen::Result<()> {
        let p = format!("transformer_blocks.{idx}");
        let vd = cfg.video_dim() as usize;
        let ad = cfg.audio_dim() as usize;
        let v_ff = cfg.video_ff_dim() as usize;
        let a_ff = cfg.audio_ff_dim() as usize;
        let v_heads = cfg.num_attention_heads as i32;
        let v_hd = cfg.attention_head_dim as i32;
        let a_heads = cfg.audio_num_attention_heads as i32;
        let a_hd = cfg.audio_attention_head_dim as i32;
        let eps = cfg.norm_eps;
        let rpf = rows_per_frame as i64;

        let v_mod_slice_bytes = (mod_frames * vd * 2) as u64;
        let a_mod_slice_bytes = (ad * 2) as u64;
        let vd_bytes = (vd * 2) as u64;
        let ad_bytes = (ad * 2) as u64;

        // Materialize per-block video & audio 9-param AdaLN tables (param-major `[9, F, D]`).
        ops.add_table_mod_bf16(
            Some(scratch.temb_v.ptr()),
            block.tensor_va(&format!("{p}.scale_shift_table"))?,
            scratch.mod_v.ptr(),
            mod_frames as i64,
            cfg.video_mod_params() as i32,
            vd as i32,
            false,
            stream,
        )?;
        let mv = |slot: u64| scratch.mod_v.ptr() + slot * v_mod_slice_bytes;
        let (v_shift_msa, v_scale_msa, v_gate_msa) = (mv(0), mv(1), mv(2));
        let (v_shift_mlp, v_scale_mlp, v_gate_mlp) = (mv(3), mv(4), mv(5));
        let (v_shift_txt_q, v_scale_txt_q, v_gate_txt_q) = (mv(6), mv(7), mv(8));

        ops.add_table_mod_bf16(
            Some(scratch.temb_a.ptr()),
            block.tensor_va(&format!("{p}.audio_scale_shift_table"))?,
            scratch.mod_a.ptr(),
            1,
            cfg.audio_mod_params() as i32,
            ad as i32,
            false,
            stream,
        )?;
        let ma = |slot: u64| scratch.mod_a.ptr() + slot * a_mod_slice_bytes;
        let (a_shift_msa, a_scale_msa, a_gate_msa) = (ma(0), ma(1), ma(2));
        let (a_shift_mlp, a_scale_mlp, a_gate_mlp) = (ma(3), ma(4), ma(5));
        let (a_shift_txt_q, a_scale_txt_q, a_gate_txt_q) = (ma(6), ma(7), ma(8));

        // ====================================================================
        // 1.1 Video Self-Attention (`attn1`)
        // ====================================================================
        ops.fused_adaln_rmsnorm_bf16(
            scratch.v_norm.ptr(),
            scratch.video_hidden.ptr(),
            None,
            Some(v_shift_msa),
            Some(v_scale_msa),
            video_tokens as i64,
            vd as i32,
            rpf,
            eps,
            stream,
        )?;
        record_attention(
            &format!("{p}.attn1"),
            block,
            cublas,
            ops,
            &scratch.cublas_ws,
            scratch.v_norm.ptr(),
            scratch.v_norm.ptr(),
            scratch.video_work.ptr(),
            scratch.gate_logits.ptr(),
            scratch.v_tmp.ptr(),
            video_tokens,
            video_tokens,
            vd,
            vd,
            vd,
            v_heads,
            v_hd,
            cfg.gated_attn,
            Some((scratch.v_cos.ptr(), scratch.v_sin.ptr())),
            None,
            eps,
            stream,
        )?;
        ops.fused_gate_residual_bf16(
            scratch.video_hidden.ptr(),
            scratch.video_hidden.ptr(),
            scratch.v_tmp.ptr(),
            Some(v_gate_msa),
            video_tokens as i64,
            vd as i32,
            rpf,
            stream,
        )?;

        // ====================================================================
        // 1.2 Audio Self-Attention (`audio_attn1`)
        // ====================================================================
        ops.fused_adaln_rmsnorm_bf16(
            scratch.a_norm.ptr(),
            scratch.audio_hidden.ptr(),
            None,
            Some(a_shift_msa),
            Some(a_scale_msa),
            audio_tokens as i64,
            ad as i32,
            0,
            eps,
            stream,
        )?;
        record_attention(
            &format!("{p}.audio_attn1"),
            block,
            cublas,
            ops,
            &scratch.cublas_ws,
            scratch.a_norm.ptr(),
            scratch.a_norm.ptr(),
            scratch.audio_work.ptr(),
            scratch.gate_logits.ptr(),
            scratch.a_tmp.ptr(),
            audio_tokens,
            audio_tokens,
            ad,
            ad,
            ad,
            a_heads,
            a_hd,
            cfg.audio_gated_attn,
            Some((scratch.a_cos.ptr(), scratch.a_sin.ptr())),
            None,
            eps,
            stream,
        )?;
        ops.fused_gate_residual_bf16(
            scratch.audio_hidden.ptr(),
            scratch.audio_hidden.ptr(),
            scratch.a_tmp.ptr(),
            Some(a_gate_msa),
            audio_tokens as i64,
            ad as i32,
            0,
            stream,
        )?;

        // ====================================================================
        // 2.1 Video-Text Cross-Attention (`attn2`)
        // ====================================================================
        let v_enc_ptr = if cfg.prompt_modulation() {
            ops.add_table_mod_bf16(
                cfg.use_prompt_adaln_single
                    .then(|| scratch.temb_prompt_v.ptr()),
                block.tensor_va(&format!("{p}.prompt_scale_shift_table"))?,
                scratch.mod_pv.ptr(),
                1,
                2,
                vd as i32,
                false,
                stream,
            )?;
            ops.affine_modulate_bf16(
                scratch.text_video_embeds.ptr(),
                Some(scratch.mod_pv.ptr()),
                Some(scratch.mod_pv.ptr() + vd_bytes),
                scratch.text_mod_v.ptr(),
                text_tokens as i64,
                vd as i32,
                0,
                stream,
            )?;
            scratch.text_mod_v.ptr()
        } else {
            scratch.text_video_embeds.ptr()
        };

        ops.fused_adaln_rmsnorm_bf16(
            scratch.v_norm.ptr(),
            scratch.video_hidden.ptr(),
            None,
            cfg.cross_attn_mod.then_some(v_shift_txt_q),
            cfg.cross_attn_mod.then_some(v_scale_txt_q),
            video_tokens as i64,
            vd as i32,
            rpf,
            eps,
            stream,
        )?;
        record_attention(
            &format!("{p}.attn2"),
            block,
            cublas,
            ops,
            &scratch.cublas_ws,
            scratch.v_norm.ptr(),
            v_enc_ptr,
            scratch.video_work.ptr(),
            scratch.gate_logits.ptr(),
            scratch.v_tmp.ptr(),
            video_tokens,
            text_tokens,
            vd,
            cfg.cross_attention_dim as usize,
            vd,
            v_heads,
            v_hd,
            cfg.gated_attn,
            None,
            None,
            eps,
            stream,
        )?;
        ops.fused_gate_residual_bf16(
            scratch.video_hidden.ptr(),
            scratch.video_hidden.ptr(),
            scratch.v_tmp.ptr(),
            cfg.cross_attn_mod.then_some(v_gate_txt_q),
            video_tokens as i64,
            vd as i32,
            rpf,
            stream,
        )?;

        // ====================================================================
        // 2.2 Audio-Text Cross-Attention (`audio_attn2`)
        // ====================================================================
        let a_enc_ptr = if cfg.prompt_modulation() {
            ops.add_table_mod_bf16(
                cfg.use_prompt_adaln_single
                    .then(|| scratch.temb_prompt_a.ptr()),
                block.tensor_va(&format!("{p}.audio_prompt_scale_shift_table"))?,
                scratch.mod_pa.ptr(),
                1,
                2,
                ad as i32,
                false,
                stream,
            )?;
            ops.affine_modulate_bf16(
                scratch.text_audio_embeds.ptr(),
                Some(scratch.mod_pa.ptr()),
                Some(scratch.mod_pa.ptr() + ad_bytes),
                scratch.text_mod_a.ptr(),
                text_tokens as i64,
                ad as i32,
                0,
                stream,
            )?;
            scratch.text_mod_a.ptr()
        } else {
            scratch.text_audio_embeds.ptr()
        };

        ops.fused_adaln_rmsnorm_bf16(
            scratch.a_norm.ptr(),
            scratch.audio_hidden.ptr(),
            None,
            cfg.audio_cross_attn_mod.then_some(a_shift_txt_q),
            cfg.audio_cross_attn_mod.then_some(a_scale_txt_q),
            audio_tokens as i64,
            ad as i32,
            0,
            eps,
            stream,
        )?;
        record_attention(
            &format!("{p}.audio_attn2"),
            block,
            cublas,
            ops,
            &scratch.cublas_ws,
            scratch.a_norm.ptr(),
            a_enc_ptr,
            scratch.audio_work.ptr(),
            scratch.gate_logits.ptr(),
            scratch.a_tmp.ptr(),
            audio_tokens,
            text_tokens,
            ad,
            cfg.audio_cross_attention_dim as usize,
            ad,
            a_heads,
            a_hd,
            cfg.audio_gated_attn,
            None,
            None,
            eps,
            stream,
        )?;
        ops.fused_gate_residual_bf16(
            scratch.audio_hidden.ptr(),
            scratch.audio_hidden.ptr(),
            scratch.a_tmp.ptr(),
            cfg.audio_cross_attn_mod.then_some(a_gate_txt_q),
            audio_tokens as i64,
            ad as i32,
            0,
            stream,
        )?;

        // ====================================================================
        // 3. Bidirectional Audio<->Video Cross-Modal Attention (`a2v` + `v2a`)
        // ====================================================================
        ops.fused_adaln_rmsnorm_bf16(
            scratch.v_norm.ptr(),
            scratch.video_hidden.ptr(),
            None,
            None,
            None,
            video_tokens as i64,
            vd as i32,
            0,
            eps,
            stream,
        )?;
        ops.fused_adaln_rmsnorm_bf16(
            scratch.a_norm.ptr(),
            scratch.audio_hidden.ptr(),
            None,
            None,
            None,
            audio_tokens as i64,
            ad as i32,
            0,
            eps,
            stream,
        )?;

        let v_ca_table = block.tensor_va(&format!("{p}.video_a2v_cross_attn_scale_shift_table"))?;
        let a_ca_table = block.tensor_va(&format!("{p}.audio_a2v_cross_attn_scale_shift_table"))?;

        // Notice Diffusers order for 5-row cross-modal tables:
        //   [0]=a2v_scale, [1]=a2v_shift, [2]=v2a_scale, [3]=v2a_shift, [4]=gate
        ops.add_table_mod_bf16(
            Some(scratch.temb_ca_v_ss.ptr()),
            v_ca_table,
            scratch.mod_ca_v_ss.ptr(),
            1,
            4,
            vd as i32,
            false,
            stream,
        )?;
        ops.add_table_mod_bf16(
            Some(scratch.temb_ca_v_gate.ptr()),
            v_ca_table + 4 * vd_bytes,
            scratch.mod_ca_v_gate.ptr(),
            1,
            1,
            vd as i32,
            false,
            stream,
        )?;
        ops.add_table_mod_bf16(
            Some(scratch.temb_ca_a_ss.ptr()),
            a_ca_table,
            scratch.mod_ca_a_ss.ptr(),
            1,
            4,
            ad as i32,
            false,
            stream,
        )?;
        ops.add_table_mod_bf16(
            Some(scratch.temb_ca_a_gate.ptr()),
            a_ca_table + 4 * ad_bytes,
            scratch.mod_ca_a_gate.ptr(),
            1,
            1,
            ad as i32,
            false,
            stream,
        )?;

        let v_a2v_scale = scratch.mod_ca_v_ss.ptr();
        let v_a2v_shift = v_a2v_scale + vd_bytes;
        let v_v2a_scale = v_a2v_scale + 2 * vd_bytes;
        let v_v2a_shift = v_a2v_scale + 3 * vd_bytes;

        let a_a2v_scale = scratch.mod_ca_a_ss.ptr();
        let a_a2v_shift = a_a2v_scale + ad_bytes;
        let a_v2a_scale = a_a2v_scale + 2 * ad_bytes;
        let a_v2a_shift = a_a2v_scale + 3 * ad_bytes;

        // 3.2 Audio-to-Video (`Q = video`, `KV = audio`, inner_dim = ad = 2048, out = vd = 4096)
        ops.affine_modulate_bf16(
            scratch.v_norm.ptr(),
            Some(v_a2v_shift),
            Some(v_a2v_scale),
            scratch.v_norm2.ptr(),
            video_tokens as i64,
            vd as i32,
            0,
            stream,
        )?;
        ops.affine_modulate_bf16(
            scratch.a_norm.ptr(),
            Some(a_a2v_shift),
            Some(a_a2v_scale),
            scratch.a_norm2.ptr(),
            audio_tokens as i64,
            ad as i32,
            0,
            stream,
        )?;
        record_attention(
            &format!("{p}.audio_to_video_attn"),
            block,
            cublas,
            ops,
            &scratch.cublas_ws,
            scratch.v_norm2.ptr(),
            scratch.a_norm2.ptr(),
            scratch.video_work.ptr(),
            scratch.gate_logits.ptr(),
            scratch.v_tmp.ptr(),
            video_tokens,
            audio_tokens,
            vd,
            ad,
            ad,
            a_heads,
            a_hd,
            cfg.gated_attn,
            Some((scratch.ca_v_cos.ptr(), scratch.ca_v_sin.ptr())),
            Some((scratch.ca_a_cos.ptr(), scratch.ca_a_sin.ptr())),
            eps,
            stream,
        )?;
        ops.fused_gate_residual_bf16(
            scratch.video_hidden.ptr(),
            scratch.video_hidden.ptr(),
            scratch.v_tmp.ptr(),
            Some(scratch.mod_ca_v_gate.ptr()),
            video_tokens as i64,
            vd as i32,
            0,
            stream,
        )?;

        // 3.3 Video-to-Audio (`Q = audio`, `KV = video`, inner_dim = ad = 2048, out = ad = 2048)
        ops.affine_modulate_bf16(
            scratch.v_norm.ptr(),
            Some(v_v2a_shift),
            Some(v_v2a_scale),
            scratch.v_norm2.ptr(),
            video_tokens as i64,
            vd as i32,
            0,
            stream,
        )?;
        ops.affine_modulate_bf16(
            scratch.a_norm.ptr(),
            Some(a_v2a_shift),
            Some(a_v2a_scale),
            scratch.a_norm2.ptr(),
            audio_tokens as i64,
            ad as i32,
            0,
            stream,
        )?;
        record_attention(
            &format!("{p}.video_to_audio_attn"),
            block,
            cublas,
            ops,
            &scratch.cublas_ws,
            scratch.a_norm2.ptr(),
            scratch.v_norm2.ptr(),
            scratch.video_work.ptr(),
            scratch.gate_logits.ptr(),
            scratch.a_tmp.ptr(),
            audio_tokens,
            video_tokens,
            ad,
            vd,
            ad,
            a_heads,
            a_hd,
            cfg.audio_gated_attn,
            Some((scratch.ca_a_cos.ptr(), scratch.ca_a_sin.ptr())),
            Some((scratch.ca_v_cos.ptr(), scratch.ca_v_sin.ptr())),
            eps,
            stream,
        )?;
        ops.fused_gate_residual_bf16(
            scratch.audio_hidden.ptr(),
            scratch.audio_hidden.ptr(),
            scratch.a_tmp.ptr(),
            Some(scratch.mod_ca_a_gate.ptr()),
            audio_tokens as i64,
            ad as i32,
            0,
            stream,
        )?;

        // ====================================================================
        // 4.1 Video Feedforward (`ff`: GELU-tanh, `ff_bias = false` on 2.5)
        // ====================================================================
        ops.fused_adaln_rmsnorm_bf16(
            scratch.v_norm.ptr(),
            scratch.video_hidden.ptr(),
            None,
            Some(v_shift_mlp),
            Some(v_scale_mlp),
            video_tokens as i64,
            vd as i32,
            rpf,
            eps,
            stream,
        )?;
        cublas.linear_bf16(
            scratch.v_norm.ptr(),
            block.tensor_va(&format!("{p}.ff.net.0.proj.weight"))?,
            scratch.video_work.ptr(),
            video_tokens,
            v_ff,
            vd,
            &scratch.cublas_ws,
            stream,
        )?;
        if cfg.ff_bias {
            ops.add_bias_bf16(
                scratch.video_work.ptr(),
                block.tensor_va(&format!("{p}.ff.net.0.proj.bias"))?,
                video_tokens as i64,
                v_ff as i32,
                stream,
            )?;
        }
        ops.gelu_tanh_bf16(
            scratch.video_work.ptr(),
            scratch.video_work.ptr(),
            (video_tokens * v_ff) as i64,
            stream,
        )?;
        cublas.linear_bf16(
            scratch.video_work.ptr(),
            block.tensor_va(&format!("{p}.ff.net.2.weight"))?,
            scratch.v_tmp.ptr(),
            video_tokens,
            vd,
            v_ff,
            &scratch.cublas_ws,
            stream,
        )?;
        if cfg.ff_bias {
            ops.add_bias_bf16(
                scratch.v_tmp.ptr(),
                block.tensor_va(&format!("{p}.ff.net.2.bias"))?,
                video_tokens as i64,
                vd as i32,
                stream,
            )?;
        }
        ops.fused_gate_residual_bf16(
            scratch.video_hidden.ptr(),
            scratch.video_hidden.ptr(),
            scratch.v_tmp.ptr(),
            Some(v_gate_mlp),
            video_tokens as i64,
            vd as i32,
            rpf,
            stream,
        )?;

        // ====================================================================
        // 4.2 Audio Feedforward (`audio_ff`: GELU-tanh, `audio_ff_bias = true` on 2.5)
        // ====================================================================
        ops.fused_adaln_rmsnorm_bf16(
            scratch.a_norm.ptr(),
            scratch.audio_hidden.ptr(),
            None,
            Some(a_shift_mlp),
            Some(a_scale_mlp),
            audio_tokens as i64,
            ad as i32,
            0,
            eps,
            stream,
        )?;
        cublas.linear_bf16(
            scratch.a_norm.ptr(),
            block.tensor_va(&format!("{p}.audio_ff.net.0.proj.weight"))?,
            scratch.audio_work.ptr(),
            audio_tokens,
            a_ff,
            ad,
            &scratch.cublas_ws,
            stream,
        )?;
        if cfg.audio_ff_bias {
            ops.add_bias_bf16(
                scratch.audio_work.ptr(),
                block.tensor_va(&format!("{p}.audio_ff.net.0.proj.bias"))?,
                audio_tokens as i64,
                a_ff as i32,
                stream,
            )?;
        }
        ops.gelu_tanh_bf16(
            scratch.audio_work.ptr(),
            scratch.audio_work.ptr(),
            (audio_tokens * a_ff) as i64,
            stream,
        )?;
        cublas.linear_bf16(
            scratch.audio_work.ptr(),
            block.tensor_va(&format!("{p}.audio_ff.net.2.weight"))?,
            scratch.a_tmp.ptr(),
            audio_tokens,
            ad,
            a_ff,
            &scratch.cublas_ws,
            stream,
        )?;
        if cfg.audio_ff_bias {
            ops.add_bias_bf16(
                scratch.a_tmp.ptr(),
                block.tensor_va(&format!("{p}.audio_ff.net.2.bias"))?,
                audio_tokens as i64,
                ad as i32,
                stream,
            )?;
        }
        ops.fused_gate_residual_bf16(
            scratch.audio_hidden.ptr(),
            scratch.audio_hidden.ptr(),
            scratch.a_tmp.ptr(),
            Some(a_gate_mlp),
            audio_tokens as i64,
            ad as i32,
            0,
            stream,
        )?;
        Ok(())
    }

    /// Record one complete `LTX2Attention` sub-layer:
    /// optional `to_gate_logits`, `to_q/k/v` (+bias), full-width `norm_q/k` RMSNorm,
    /// optional per-head split RoPE (shared or separate Q/K tables), Flash SDPA,
    /// per-head sigmoid gating (`2 * sigmoid(gate_logits)`), and `to_out.0` (+bias).
    #[allow(clippy::too_many_arguments)]
    fn record_attention(
        prefix: &str,
        block: &BoundBlockRegion,
        cublas: &CublasLt,
        ops: &StrassenKernelOps,
        cublas_ws: &DeviceBuf,
        q_in: CuDevicePtr,
        kv_in: CuDevicePtr,
        work_buf: CuDevicePtr,
        gate_logits_buf: CuDevicePtr,
        out_buf: CuDevicePtr,
        seq_q: usize,
        seq_k: usize,
        q_dim: usize,
        kv_dim: usize,
        inner_dim: usize,
        heads: i32,
        head_dim: i32,
        gated: bool,
        q_rope: Option<(CuDevicePtr, CuDevicePtr)>,
        k_rope: Option<(CuDevicePtr, CuDevicePtr)>,
        eps: f32,
        stream: StreamHandle,
    ) -> strassen::Result<()> {
        let q_bytes = (seq_q * inner_dim * 2) as u64;
        let k_bytes = (seq_k * inner_dim * 2) as u64;
        let q_ptr = work_buf;
        let attn_ptr = q_ptr + q_bytes;
        let k_ptr = attn_ptr + q_bytes;
        let v_ptr = k_ptr + k_bytes;

        if gated {
            cublas.linear_bf16(
                q_in,
                block.tensor_va(&format!("{prefix}.to_gate_logits.weight"))?,
                gate_logits_buf,
                seq_q,
                heads as usize,
                q_dim,
                cublas_ws,
                stream,
            )?;
            ops.add_bias_bf16(
                gate_logits_buf,
                block.tensor_va(&format!("{prefix}.to_gate_logits.bias"))?,
                seq_q as i64,
                heads,
                stream,
            )?;
        }

        // Q, K, V projections + biases
        cublas.linear_bf16(
            q_in,
            block.tensor_va(&format!("{prefix}.to_q.weight"))?,
            q_ptr,
            seq_q,
            inner_dim,
            q_dim,
            cublas_ws,
            stream,
        )?;
        ops.add_bias_bf16(
            q_ptr,
            block.tensor_va(&format!("{prefix}.to_q.bias"))?,
            seq_q as i64,
            inner_dim as i32,
            stream,
        )?;

        cublas.linear_bf16(
            kv_in,
            block.tensor_va(&format!("{prefix}.to_k.weight"))?,
            k_ptr,
            seq_k,
            inner_dim,
            kv_dim,
            cublas_ws,
            stream,
        )?;
        ops.add_bias_bf16(
            k_ptr,
            block.tensor_va(&format!("{prefix}.to_k.bias"))?,
            seq_k as i64,
            inner_dim as i32,
            stream,
        )?;

        cublas.linear_bf16(
            kv_in,
            block.tensor_va(&format!("{prefix}.to_v.weight"))?,
            v_ptr,
            seq_k,
            inner_dim,
            kv_dim,
            cublas_ws,
            stream,
        )?;
        ops.add_bias_bf16(
            v_ptr,
            block.tensor_va(&format!("{prefix}.to_v.bias"))?,
            seq_k as i64,
            inner_dim as i32,
            stream,
        )?;

        // Full-width Q/K RMSNorm (`rms_norm_across_heads`: `RMSNorm(heads * head_dim)`)
        // fused with optional per-head split RoPE in a single DRAM pass!
        let norm_q_w = block.tensor_va(&format!("{prefix}.norm_q.weight"))?;
        let norm_k_w = block.tensor_va(&format!("{prefix}.norm_k.weight"))?;
        if let Some((q_cos, q_sin)) = q_rope {
            if let Some((k_cos, k_sin)) = k_rope {
                ops.fused_rmsnorm_rope_split_per_head_bf16(
                    q_ptr,
                    None,
                    Some(norm_q_w),
                    None,
                    q_cos,
                    q_sin,
                    1,
                    seq_q as i32,
                    heads,
                    head_dim,
                    inner_dim as i64,
                    0,
                    eps,
                    stream,
                )?;
                ops.fused_rmsnorm_rope_split_per_head_bf16(
                    k_ptr,
                    None,
                    Some(norm_k_w),
                    None,
                    k_cos,
                    k_sin,
                    1,
                    seq_k as i32,
                    heads,
                    head_dim,
                    inner_dim as i64,
                    0,
                    eps,
                    stream,
                )?;
            } else {
                ops.fused_rmsnorm_rope_split_per_head_bf16(
                    q_ptr,
                    Some(k_ptr),
                    Some(norm_q_w),
                    Some(norm_k_w),
                    q_cos,
                    q_sin,
                    1,
                    seq_q as i32,
                    heads,
                    head_dim,
                    inner_dim as i64,
                    inner_dim as i64,
                    eps,
                    stream,
                )?;
            }
        } else {
            ops.rms_norm_bf16(
                q_ptr,
                Some(norm_q_w),
                q_ptr,
                seq_q as i64,
                inner_dim as i32,
                eps,
                stream,
            )?;
            ops.rms_norm_bf16(
                k_ptr,
                Some(norm_k_w),
                k_ptr,
                seq_k as i64,
                inner_dim as i32,
                eps,
                stream,
            )?;
        }

        // Flash SDPA (WMMA Tensor Core fast path for head_dim=128, tiled Flash SDPA for head_dim=64)
        ops.flash_sdpa_bf16(
            q_ptr,
            k_ptr,
            v_ptr,
            attn_ptr,
            1,
            heads,
            seq_q as i32,
            seq_k as i32,
            head_dim,
            inner_dim as i64,
            inner_dim as i64,
            inner_dim as i64,
            inner_dim as i64,
            0.0,
            stream,
        )?;

        // Per-head sigmoid attention gating (`attn_out *= 2.0 * sigmoid(gate_logits)`)
        if gated {
            ops.attn_head_gate_bf16(
                attn_ptr,
                gate_logits_buf,
                seq_q as i64,
                heads,
                head_dim,
                stream,
            )?;
        }

        // Output projection + bias
        cublas.linear_bf16(
            attn_ptr,
            block.tensor_va(&format!("{prefix}.to_out.0.weight"))?,
            out_buf,
            seq_q,
            q_dim,
            inner_dim,
            cublas_ws,
            stream,
        )?;
        ops.add_bias_bf16(
            out_buf,
            block.tensor_va(&format!("{prefix}.to_out.0.bias"))?,
            seq_q as i64,
            q_dim as i32,
            stream,
        )?;
        Ok(())
    }

    fn resolve_sigmas(config: &Ltx25BenchConfig) -> Result<Vec<f64>> {
        if let Some(ref dir) = config.load_inputs {
            let sigmas_path = dir.join("sigmas.json");
            if sigmas_path.exists() {
                let raw = std::fs::read_to_string(&sigmas_path)?;
                let parsed: Vec<f64> = serde_json::from_str(&raw)?;
                if !parsed.is_empty() {
                    return Ok(build_ltx25_schedule(&Ltx25ScheduleKind::Custom {
                        sigmas: parsed,
                    }));
                }
            }
        }
        let mut sched = if config.refine {
            build_ltx25_schedule(&Ltx25ScheduleKind::DistilledRefine)
        } else {
            build_ltx25_schedule(&Ltx25ScheduleKind::DistilledStage1)
        };
        if let Some(steps) = config.steps {
            let s = steps.max(1);
            if s + 1 < sched.len() {
                sched.truncate(s);
                sched.push(0.0);
            } else if s + 1 > sched.len() {
                sched = build_ltx25_schedule(&Ltx25ScheduleKind::FullRectified {
                    steps: s,
                    shift: 1.0,
                });
            }
        }
        Ok(sched)
    }

    fn upload_f32_slice(dst: &DeviceBuf, values: &[f32], stream: StreamHandle) -> Result<()> {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        dst.upload_sync(&bytes, stream)?;
        Ok(())
    }

    fn deterministic_bf16_vec(seed: u64, elems: usize, scale: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(elems * 2);
        let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        for _ in 0..elems {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let sample = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
            let unit = ((sample >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0;
            out.extend_from_slice(&f32_to_bf16_bits(unit * scale).to_le_bytes());
        }
        out
    }

    fn write_f32_le(path: &std::path::Path, values: &[f32]) -> Result<()> {
        let mut f = File::create(path)?;
        for &v in values {
            f.write_all(&v.to_le_bytes())?;
        }
        f.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use strassen::tensor::summarize_bf16_latent;

    use super::*;

    #[test]
    fn sinusoidal_timestep_encoding_matches_diffusers_flip_sin_to_cos() {
        let raw = ltx25_timesteps_sinusoidal_bf16(&[0.0, 1000.0], 256);
        assert_eq!(raw.len(), 2 * 256 * 2);
        let (vals, stats) = summarize_bf16_latent(&raw);
        assert_eq!(stats.non_finite, 0);
        // At t = 0: first 128 elements are cos(0) = 1.0, next 128 are sin(0) = 0.0.
        assert!((vals[0] - 1.0).abs() < 1e-6);
        assert!((vals[127] - 1.0).abs() < 1e-6);
        assert!(vals[128].abs() < 1e-6);
        assert!(vals[255].abs() < 1e-6);
        // At t = 1000: cos(1000) and sin(1000) at index 0 / 128 of second row.
        assert!((vals[256] - (1000.0_f64.cos() as f32)).abs() < 1e-2);
        assert!((vals[256 + 128] - (1000.0_f64.sin() as f32)).abs() < 1e-2);
    }
}
