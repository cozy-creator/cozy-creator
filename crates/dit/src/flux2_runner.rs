//! Real end-to-end FLUX.2 DiT GPU execution engine (`xs-232` Slice 2).
//!
//! Runs the full `Flux2Transformer2DModel` (`[dev]`, `[klein] 9B`, `[klein] 4B`) directly from
//! `tensorfs` `cozytensors` checkpoints (or deterministic synthetic BF16 weights for pure GPU
//! block/step benchmarking) over `varena` VMM stable virtual addresses (or standalone `DeviceBuf`),
//! using `cuBLASLt` BF16 GEMMs + `libember_kernels_sm{arch}.so` fused CUDA kernels + explicit
//! per-block `CUgraphExec` capture/replay (`cuGraphLaunch`).
//!
//! Zero Python, zero PyTorch, zero `unsafe` in this module (all FFI stays in `cuda_ffi`).

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::models::flux2::{
    FLUX2_ROPE_AXES_DIMS, FLUX2_ROPE_THETA, Flux2Config, grid_position_ids, text_position_ids,
};
use crate::scheduler::{bf16_bits_to_f32, f32_to_bf16_bits};
use crate::{Error, Result};

/// FLUX.2 variant selector for `--bench-flux2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Flux2BenchVariant {
    Klein4B,
    Klein9B,
    Dev,
}

impl Flux2BenchVariant {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "klein-4b" | "klein4b" | "4b" => Ok(Self::Klein4B),
            "klein-9b" | "klein9b" | "9b" => Ok(Self::Klein9B),
            "dev" | "flux-2-dev" | "32b" => Ok(Self::Dev),
            other => Err(Error::Config(format!(
                "unknown --variant {other:?}; expected klein-4b|klein-9b|dev"
            ))),
        }
    }

    pub fn config(self) -> Flux2Config {
        match self {
            Self::Klein4B => Flux2Config::klein_4b(),
            Self::Klein9B => Flux2Config::klein_9b(),
            Self::Dev => Flux2Config::dev(),
        }
    }
}

/// Configuration for a real GPU `--bench-flux2` execution.
#[derive(Debug, Clone)]
pub struct Flux2BenchConfig {
    pub variant: Flux2BenchVariant,
    pub store_path: Option<PathBuf>,
    pub synthetic: bool,
    pub sidecar_path: PathBuf,
    pub device: i32,
    pub width: u32,
    pub height: u32,
    pub text_tokens: u32,
    pub steps: usize,
    pub turbo: bool,
    pub guidance: Option<f32>,
    pub seed: u64,
    pub vram_limit_bytes: Option<u64>,
    pub use_varena: bool,
    pub use_graphs: bool,
    pub dump_latent: Option<PathBuf>,
}

/// Summary statistics of the final denoised latent tensor (for parity & sanity verification).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatentStats {
    pub elements: usize,
    pub min: f32,
    pub max: f32,
    pub mean: f64,
    pub l2_norm: f64,
    pub non_finite: usize,
}

/// Timing & memory report produced by `Flux2GpuRunner::run_benchmark`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Flux2BenchReport {
    pub variant: String,
    pub sm_code: u32,
    pub synthetic_weights: bool,
    pub use_varena: bool,
    pub use_graphs: bool,
    pub width: u32,
    pub height: u32,
    pub img_tokens: usize,
    pub txt_tokens: usize,
    pub steps: usize,
    pub double_blocks: usize,
    pub single_blocks: usize,
    pub weight_bytes: u64,
    pub activation_bytes: u64,
    pub weight_setup_ms: f64,
    pub graph_capture_total_ms: f64,
    pub mean_double_block_capture_ms: f64,
    pub mean_single_block_capture_ms: f64,
    pub mean_double_block_replay_ms: f64,
    pub mean_single_block_replay_ms: f64,
    pub step_ms: Vec<f64>,
    pub steady_state_step_ms: f64,
    pub total_denoise_ms: f64,
    pub peak_vram_used_bytes: u64,
    pub total_vram_bytes: u64,
    pub varena_resident_bytes: Option<u64>,
    pub varena_filled_bytes: Option<u64>,
    pub varena_evictions: Option<u64>,
    pub latent_stats: LatentStats,
    pub dumped_latent_path: Option<String>,
}

/// Precompute BFL FLUX.2 4D RoPE `(cos, sin)` tables (`[seq_total, head_dim / 2]` in `f32`)
/// for concatenated `[txt_tokens; img_tokens]` with `axes_dims = [32, 32, 32, 32]`, `theta = 2000.0`.
pub fn build_flux2_rope_tables(rows: u32, cols: u32, txt_len: u32) -> (Vec<f32>, Vec<f32>) {
    let mut ids = text_position_ids(txt_len);
    ids.extend(grid_position_ids(rows, cols, 0));
    let half_dim: usize = FLUX2_ROPE_AXES_DIMS.iter().sum::<usize>() / 2;
    let seq = ids.len();
    let mut cos_table = Vec::with_capacity(seq * half_dim);
    let mut sin_table = Vec::with_capacity(seq * half_dim);

    // Precompute per-axis inverse frequencies in f64 (matching Diffusers `get_1d_rotary_pos_embed`).
    let axis_inv_freqs: Vec<Vec<f64>> = FLUX2_ROPE_AXES_DIMS
        .iter()
        .map(|&axis_dim| {
            let pairs = axis_dim / 2;
            (0..pairs)
                .map(|j| 1.0 / FLUX2_ROPE_THETA.powf((2 * j) as f64 / (axis_dim as f64)))
                .collect()
        })
        .collect();

    for pos in &ids {
        for (axis, inv_freqs) in axis_inv_freqs.iter().enumerate() {
            let p = f64::from(pos[axis]);
            for &omega in inv_freqs {
                let angle = p * omega;
                cos_table.push(angle.cos() as f32);
                sin_table.push(angle.sin() as f32);
            }
        }
    }
    (cos_table, sin_table)
}

/// Exact Diffusers `Timesteps(num_channels=dim, flip_sin_to_cos=True, downscale_freq_shift=0)`
/// encoding of `value * 1000.0`, returned as little-endian BF16 bytes (`dim * 2` bytes).
pub fn timestep_sinusoidal_bf16(value: f32, dim: usize) -> Vec<u8> {
    let half = dim / 2;
    let scaled = f64::from(value) * 1000.0;
    let neg_log_max_period = -(10000.0_f64.ln());
    let mut cos_part = Vec::with_capacity(half);
    let mut sin_part = Vec::with_capacity(half);
    for i in 0..half {
        let exponent = neg_log_max_period * (i as f64) / (half as f64);
        let arg = scaled * exponent.exp();
        cos_part.push(arg.cos() as f32);
        sin_part.push(arg.sin() as f32);
    }
    let mut out = Vec::with_capacity(dim * 2);
    // `flip_sin_to_cos = True`: `[cos; sin]`.
    for v in cos_part.into_iter().chain(sin_part) {
        out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
    }
    out
}

/// Compute summary statistics over raw little-endian BF16 bytes, also returning widened `f32` values.
pub fn summarize_bf16_latent(raw: &[u8]) -> (Vec<f32>, LatentStats) {
    let n = raw.len() / 2;
    let mut values = Vec::with_capacity(n);
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut sum = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut non_finite = 0usize;

    for &[lo, hi] in raw.as_chunks::<2>().0 {
        let bits = u16::from_le_bytes([lo, hi]);
        let v = bf16_bits_to_f32(bits);
        values.push(v);
        if v.is_finite() {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
            let vf = f64::from(v);
            sum += vf;
            sum_sq += vf * vf;
        } else {
            non_finite += 1;
        }
    }
    let finite_count = n.saturating_sub(non_finite);
    let stats = LatentStats {
        elements: n,
        min: if finite_count > 0 { min_v } else { 0.0 },
        max: if finite_count > 0 { max_v } else { 0.0 },
        mean: if finite_count > 0 {
            sum / (finite_count as f64)
        } else {
            0.0
        },
        l2_norm: sum_sq.sqrt(),
        non_finite,
    };
    (values, stats)
}

#[cfg(feature = "cuda")]
pub mod gpu {
    //! Live CUDA / cuBLASLt / `varena` / per-block `CUgraphExec` FLUX.2 execution engine.

    use std::fs::File;
    use std::io::Write;
    use std::sync::Arc;
    use std::time::Instant;

    use tensorfs::store::Checkpoint;

    use super::{
        Flux2BenchConfig, Flux2BenchReport, build_flux2_rope_tables, summarize_bf16_latent,
        timestep_sinusoidal_bf16,
    };
    use crate::cuda_ffi::varena_bridge::{VarenaUploadContext, map_varena_err};
    use crate::cuda_ffi::{
        CuDevicePtr, CublasLt, CudaBlockGraphRuntime, DeviceBuf, EmberKernelOps, StreamHandle,
    };
    use crate::models::flux2::{FLUX2_PATCH_PX, Flux2Config, Flux2Model};
    use crate::scheduler::{FlowScheduleKind, build_schedule, f32_to_bf16_bits};
    use crate::weights::CheckpointResolver;
    use crate::weights::varena_bind::BoundBlockRegion;
    use crate::{Error, Result};

    const NORM_EPS: f32 = 1e-6;
    const CUBLAS_WORKSPACE_BYTES: usize = 32 * 1024 * 1024;

    /// Pre-allocated activation and workspace buffers whose device addresses stay 100% invariant
    /// across all denoising steps so per-block `CUgraphExec` graphs capture once and replay cleanly.
    struct Flux2Scratch {
        /// `[img_len, in_channels]` BF16 denoised latent state `x`.
        latent_x: DeviceBuf,
        /// `[img_len, out_channels]` BF16 velocity prediction `pred`.
        pred_out: DeviceBuf,
        /// `[txt_len, joint_attention_dim]` BF16 text prompt embeddings.
        text_embeds: DeviceBuf,
        /// `[txt_len + img_len, hidden_dim]` BF16 joint hidden states:
        /// `[0..txt_len]` is `txt`, `[txt_len..txt_len+img_len]` is `img` (zero-copy transition!).
        joint_hidden: DeviceBuf,
        /// `[S, hidden_dim]` BF16 normalized activation scratch.
        norm_buf: DeviceBuf,
        /// `[S, hidden_dim]` BF16 linear output scratch.
        tmp_buf: DeviceBuf,
        /// `[S, 3*D + 2*FF]` BF16 fused QKV+MLP scratch (also aliases Q/K/V/Attn & MLP 2*FF in double blocks).
        qkv_mlp_buf: DeviceBuf,
        /// `[S, D + FF]` BF16 concatenated `[attn_out | mlp_act]` scratch (also aliases MLP FF in double blocks).
        attn_mlp_buf: DeviceBuf,
        /// `[1, timestep_embed_dim]` BF16 sinusoidal timestep encoding.
        t_sin: DeviceBuf,
        /// `[1, timestep_embed_dim]` BF16 sinusoidal guidance encoding.
        g_sin: DeviceBuf,
        /// `[1, hidden_dim]` BF16 timestep embedding.
        temb: DeviceBuf,
        /// `[1, hidden_dim]` BF16 `silu(temb)`.
        temb_silu: DeviceBuf,
        /// `[1, hidden_dim]` BF16 scratch for `time_guidance_embed` / guidance addition.
        temb_tmp: DeviceBuf,
        /// `[1, 6 * hidden_dim]` BF16 shared double-stream image modulation `(shift, scale, gate) x 2`.
        mod_img: DeviceBuf,
        /// `[1, 6 * hidden_dim]` BF16 shared double-stream text modulation `(shift, scale, gate) x 2`.
        mod_txt: DeviceBuf,
        /// `[1, 3 * hidden_dim]` BF16 shared single-stream modulation `(shift, scale, gate)`.
        mod_single: DeviceBuf,
        /// `[1, 2 * hidden_dim]` BF16 final `norm_out` modulation `(scale, shift)`.
        mod_final: DeviceBuf,
        /// `[S, head_dim / 2]` F32 4D RoPE cosine table.
        cos_table: DeviceBuf,
        /// `[S, head_dim / 2]` F32 4D RoPE sine table.
        sin_table: DeviceBuf,
        /// 32 MiB reusable cuBLASLt workspace.
        cublas_ws: DeviceBuf,
    }

    impl Flux2Scratch {
        fn allocate(
            runtime: &CudaBlockGraphRuntime,
            cfg: &Flux2Config,
            img_tokens: usize,
            txt_tokens: usize,
        ) -> Result<Self> {
            let d = cfg.hidden_dim() as usize;
            let ff = cfg.ff_inner_dim() as usize;
            let s = img_tokens + txt_tokens;
            let in_c = cfg.in_channels as usize;
            let out_c = cfg.out_channels as usize;
            let txt_c = cfg.joint_attention_dim as usize;
            let t_dim = cfg.timestep_embed_dim as usize;
            let half_head = (cfg.attention_head_dim / 2) as usize;

            Ok(Self {
                latent_x: runtime.alloc_buf(img_tokens * in_c * 2)?,
                pred_out: runtime.alloc_buf(img_tokens * out_c * 2)?,
                text_embeds: runtime.alloc_buf(txt_tokens * txt_c * 2)?,
                joint_hidden: runtime.alloc_buf(s * d * 2)?,
                norm_buf: runtime.alloc_buf(s * d * 2)?,
                tmp_buf: runtime.alloc_buf(s * d * 2)?,
                qkv_mlp_buf: runtime.alloc_buf(s * (3 * d + 2 * ff) * 2)?,
                attn_mlp_buf: runtime.alloc_buf(s * (d + ff) * 2)?,
                t_sin: runtime.alloc_buf(t_dim * 2)?,
                g_sin: runtime.alloc_buf(t_dim * 2)?,
                temb: runtime.alloc_buf(d * 2)?,
                temb_silu: runtime.alloc_buf(d * 2)?,
                temb_tmp: runtime.alloc_buf(d * 2)?,
                mod_img: runtime.alloc_buf(6 * d * 2)?,
                mod_txt: runtime.alloc_buf(6 * d * 2)?,
                mod_single: runtime.alloc_buf(3 * d * 2)?,
                mod_final: runtime.alloc_buf(2 * d * 2)?,
                cos_table: runtime.alloc_buf(s * half_head * 4)?,
                sin_table: runtime.alloc_buf(s * half_head * 4)?,
                cublas_ws: runtime.alloc_buf(CUBLAS_WORKSPACE_BYTES)?,
            })
        }

        fn total_bytes(&self) -> u64 {
            (self.latent_x.bytes()
                + self.pred_out.bytes()
                + self.text_embeds.bytes()
                + self.joint_hidden.bytes()
                + self.norm_buf.bytes()
                + self.tmp_buf.bytes()
                + self.qkv_mlp_buf.bytes()
                + self.attn_mlp_buf.bytes()
                + self.t_sin.bytes()
                + self.g_sin.bytes()
                + self.temb.bytes()
                + self.temb_silu.bytes()
                + self.temb_tmp.bytes()
                + self.mod_img.bytes()
                + self.mod_txt.bytes()
                + self.mod_single.bytes()
                + self.mod_final.bytes()
                + self.cos_table.bytes()
                + self.sin_table.bytes()
                + self.cublas_ws.bytes()) as u64
        }
    }

    /// End-to-end zero-Python Rust FLUX.2 GPU executor (`cuBLASLt` + `libember_kernels_sm*.so`
    /// + `varena` VMM + per-block `CUgraphExec`).
    ///
    /// Field declaration order controls Rust drop order: GPU scratch buffers, `varena` weight
    /// regions, `CublasLt`, and the CUDA sidecar `.so` MUST drop before `runtime` releases the
    /// primary CUDA context. [`Drop`] additionally destroys all `CUgraphExec` handles first while
    /// the sidecar fatbins and primary context are still loaded.
    pub struct Flux2GpuRunner {
        model: Flux2Model,
        scratch: Flux2Scratch,
        blocks: Vec<BoundBlockRegion>,
        pinned: BoundBlockRegion,
        cublas: CublasLt,
        ops: EmberKernelOps,
        width: u32,
        height: u32,
        img_tokens: usize,
        txt_tokens: usize,
        weight_bytes: u64,
        weight_setup_ms: f64,
        synthetic: bool,
        use_varena: bool,
        use_graphs: bool,
        varena_device: Option<&'static varena::Device>,
        runtime: CudaBlockGraphRuntime,
    }

    impl Drop for Flux2GpuRunner {
        fn drop(&mut self) {
            // Destroy captured CUgraphExec handles while `ops` (`libember_kernels_*.so`),
            // `cublas`, `blocks`, `scratch`, and the primary CUDA context are all still live.
            self.runtime.destroy_block_graphs();
        }
    }

    impl Flux2GpuRunner {
        /// Construct a live GPU runner from either a `tensorfs` checkpoint (`config.store_path`)
        /// or synthetic BF16 weights (`config.synthetic == true`).
        pub fn build(config: &Flux2BenchConfig) -> Result<Self> {
            if config.width == 0
                || config.height == 0
                || !config.width.is_multiple_of(FLUX2_PATCH_PX)
                || !config.height.is_multiple_of(FLUX2_PATCH_PX)
            {
                return Err(Error::Config(format!(
                    "width ({}) and height ({}) must be non-zero multiples of {FLUX2_PATCH_PX}",
                    config.width, config.height
                )));
            }
            if !config.synthetic && config.store_path.is_none() {
                return Err(Error::Config(
                    "specify either `--store <CHECKPOINT>` or `--synthetic` for `--bench-flux2`"
                        .into(),
                ));
            }

            let t0 = Instant::now();

            // 1. Resolve FLUX.2 architecture & weight layout.
            let (checkpoint, model, resolved) = if let Some(ref store_path) = config.store_path {
                let ck = Arc::new(Checkpoint::folder(store_path, None)?);
                let tf = ck.component("transformer")?;
                let model = Flux2Model::from_component(tf)?;
                let resolved = CheckpointResolver::resolve(ck.header(), &model)?
                    .repack_logical_bf16();
                (Some(ck), model, resolved)
            } else {
                let model = Flux2Model::new(config.variant.config());
                let resolved = CheckpointResolver::synthetic_bf16(&model)?;
                (None, model, resolved)
            };

            let block_count = resolved.blocks.len();

            // 2. Activate `varena` VMM (if enabled) before creating block regions.
            let varena_device = if config.use_varena {
                varena::activate(config.device, false).map_err(map_varena_err)?;
                if let Some(limit) = config.vram_limit_bytes {
                    let _ = varena::set_limit(config.device, Some(limit as usize))
                        .map_err(map_varena_err)?;
                }
                Some(varena::Device::open(config.device).map_err(map_varena_err)?)
            } else {
                None
            };

            // 3. Initialize CUDA Driver runtime, cuBLASLt, and precompiled Ember sidecar.
            let runtime = CudaBlockGraphRuntime::new_on_device(config.device, block_count)?;
            let cublas = CublasLt::load()?;
            let ops = EmberKernelOps::load(&config.sidecar_path)?;

            let rows = config.height / FLUX2_PATCH_PX;
            let cols = config.width / FLUX2_PATCH_PX;
            let img_tokens = (rows as usize) * (cols as usize);
            let txt_tokens = config.text_tokens.max(1) as usize;

            // 4. Bind pinned shared weights and per-block regions into `varena` or `DeviceBuf`.
            let set_name = model.variant_name();
            let (pinned, blocks) = if let Some(vdev) = varena_device {
                let upload = Arc::new(VarenaUploadContext::from_runtime(&runtime)?);
                let pinned = match &checkpoint {
                    Some(ck) => BoundBlockRegion::from_checkpoint_varena(
                        vdev,
                        Arc::clone(&upload),
                        Arc::clone(ck),
                        resolved.component.clone(),
                        resolved.pinned.clone(),
                        &set_name,
                    )?,
                    None => BoundBlockRegion::from_synthetic_varena(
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
                        Some(ck) => BoundBlockRegion::from_checkpoint_varena(
                            vdev,
                            Arc::clone(&upload),
                            Arc::clone(ck),
                            resolved.component.clone(),
                            layout.clone(),
                            &set_name,
                        )?,
                        None => BoundBlockRegion::from_synthetic_varena(
                            vdev,
                            Arc::clone(&upload),
                            layout.clone(),
                            config.seed.wrapping_add((i as u64 + 1) * 1009),
                            &set_name,
                        )?,
                    };
                    blocks.push(b);
                }
                (pinned, blocks)
            } else {
                let pinned = match &checkpoint {
                    Some(ck) => BoundBlockRegion::from_checkpoint_standalone(
                        &runtime,
                        ck,
                        &resolved.component,
                        resolved.pinned.clone(),
                    )?,
                    None => BoundBlockRegion::from_synthetic_standalone(
                        &runtime,
                        resolved.pinned.clone(),
                        config.seed,
                    )?,
                };
                let mut blocks = Vec::with_capacity(block_count);
                for (i, layout) in resolved.blocks.iter().enumerate() {
                    let b = match &checkpoint {
                        Some(ck) => BoundBlockRegion::from_checkpoint_standalone(
                            &runtime,
                            ck,
                            &resolved.component,
                            layout.clone(),
                        )?,
                        None => BoundBlockRegion::from_synthetic_standalone(
                            &runtime,
                            layout.clone(),
                            config.seed.wrapping_add((i as u64 + 1) * 1009),
                        )?,
                    };
                    blocks.push(b);
                }
                (pinned, blocks)
            };

            // 5. Allocate fixed-VA activation scratch & upload 4D RoPE tables + initial inputs.
            let scratch = Flux2Scratch::allocate(&runtime, &model.config, img_tokens, txt_tokens)?;
            let (cos_host, sin_host) = build_flux2_rope_tables(rows, cols, txt_tokens as u32);
            upload_f32_slice(&scratch.cos_table, &cos_host, runtime.copy_stream_handle())?;
            upload_f32_slice(&scratch.sin_table, &sin_host, runtime.copy_stream_handle())?;

            // Deterministic initial noise latent & prompt embeddings (BF16).
            let latent_bytes = deterministic_bf16_vec(
                config.seed ^ 0x464c_5558_3200_0001,
                img_tokens * (model.config.in_channels as usize),
                0.5,
            );
            scratch
                .latent_x
                .upload_sync(&latent_bytes, runtime.copy_stream_handle())?;

            let txt_bytes = deterministic_bf16_vec(
                config.seed ^ 0x464c_5558_3200_0002,
                txt_tokens * (model.config.joint_attention_dim as usize),
                0.1,
            );
            scratch
                .text_embeds
                .upload_sync(&txt_bytes, runtime.copy_stream_handle())?;

            let weight_setup_ms = t0.elapsed().as_secs_f64() * 1000.0;

            Ok(Self {
                model,
                runtime,
                cublas,
                ops,
                pinned,
                blocks,
                scratch,
                width: config.width,
                height: config.height,
                img_tokens,
                txt_tokens,
                weight_bytes: resolved.total_stored_bytes,
                weight_setup_ms,
                synthetic: checkpoint.is_none(),
                use_varena: varena_device.is_some(),
                use_graphs: config.use_graphs,
                varena_device,
            })
        }

        /// Execute `config.steps` full FLUX.2 denoising steps on GPU, capturing per-block
        /// `CUgraphExec` graphs on step 0 and replaying them on steps `1..steps`, and return
        /// detailed timing, VRAM, and latent telemetry.
        pub fn run_benchmark(&mut self, config: &Flux2BenchConfig) -> Result<Flux2BenchReport> {
            let timesteps = build_schedule(
                FlowScheduleKind::Flux2Empirical {
                    image_tokens: self.img_tokens,
                    turbo: config.turbo,
                },
                config.steps.max(1),
            );
            let guidance = if self.model.config.guidance_embeds {
                Some(config.guidance.unwrap_or(4.0))
            } else {
                None
            };

            let sm_code = self.runtime.sm_code()?;
            let num_double = self.model.config.num_layers;
            let num_single = self.model.config.num_single_layers;

            let mut step_ms = Vec::with_capacity(timesteps.len().saturating_sub(1));
            let mut graph_capture_total_ms = 0.0_f64;
            let mut double_capture_sum = 0.0_f64;
            let mut single_capture_sum = 0.0_f64;
            let mut double_replay_sum = 0.0_f64;
            let mut double_replay_count = 0usize;
            let mut single_replay_sum = 0.0_f64;
            let mut single_replay_count = 0usize;
            let mut peak_vram_used_bytes = 0u64;
            let mut total_vram_bytes = 0u64;

            let mut block_events = Vec::with_capacity(self.blocks.len());
            for _ in 0..self.blocks.len() {
                block_events.push((self.runtime.timing_event()?, self.runtime.timing_event()?));
            }

            let denoise_start = Instant::now();

            for (step_idx, win) in timesteps.windows(2).enumerate() {
                let t_now = win[0];
                let t_next = win[1];
                let step_t0 = Instant::now();
                let measure_block = step_idx > 0 || timesteps.len() == 2;
                let sample_per_block_vram = step_idx == 0;

                // 1. Pinned shared prefix: time/guidance embed, shared modulations, x/context embedders.
                self.run_prefix(t_now as f32, guidance)?;

                // 2. All double-stream + single-stream DiT blocks with per-block `CUgraphExec`.
                // Events are recorded asynchronously without mid-step host synchronization so
                // GPU blocks stay fully pipelined during steady-state steps.
                for (block_idx, (ev_start, ev_end)) in block_events.iter().enumerate() {
                    let is_double = block_idx < num_double;
                    let compute_stream = self.runtime.compute_stream_handle();
                    let _pin = self.blocks[block_idx].acquire_pin(compute_stream)?;

                    if self.use_graphs {
                        if self.runtime.block_graph(block_idx).is_none() {
                            let cap_guard = if self.use_varena {
                                Some(
                                    varena::enter_capture(self.runtime.device())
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
                            let img_tokens = self.img_tokens;
                            let txt_tokens = self.txt_tokens;
                            self.runtime.capture_block_graph(block_idx, || {
                                if is_double {
                                    record_double_block(
                                        block_idx,
                                        cfg,
                                        block,
                                        scratch,
                                        cublas,
                                        ops,
                                        img_tokens,
                                        txt_tokens,
                                        compute_stream,
                                    )
                                } else {
                                    record_single_block(
                                        block_idx - num_double,
                                        cfg,
                                        block,
                                        scratch,
                                        cublas,
                                        ops,
                                        img_tokens + txt_tokens,
                                        compute_stream,
                                    )
                                }
                            })?;
                            let cap_ms = cap_t0.elapsed().as_secs_f64() * 1000.0;
                            drop(cap_guard);
                            graph_capture_total_ms += cap_ms;
                            if is_double {
                                double_capture_sum += cap_ms;
                            } else {
                                single_capture_sum += cap_ms;
                            }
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
                        if is_double {
                            record_double_block(
                                block_idx,
                                &self.model.config,
                                &self.blocks[block_idx],
                                &self.scratch,
                                &self.cublas,
                                &self.ops,
                                self.img_tokens,
                                self.txt_tokens,
                                compute_stream,
                            )?;
                        } else {
                            record_single_block(
                                block_idx - num_double,
                                &self.model.config,
                                &self.blocks[block_idx],
                                &self.scratch,
                                &self.cublas,
                                &self.ops,
                                self.img_tokens + self.txt_tokens,
                                compute_stream,
                            )?;
                        }
                        if measure_block {
                            ev_end.record(compute_stream)?;
                        }
                    }

                    // Track peak VRAM per block on step 0 (captures VMM streaming high-water mark
                    // without poisoning steady-state step latency with driver `cuMemGetInfo` locks).
                    if sample_per_block_vram
                        && let Ok((free, total)) = self.runtime.mem_info()
                    {
                        total_vram_bytes = total as u64;
                        let used = total.saturating_sub(free) as u64;
                        if used > peak_vram_used_bytes {
                            peak_vram_used_bytes = used;
                        }
                    }
                }

                // 3. Final head (`norm_out` + `proj_out`) + exact BF16 Euler update.
                self.run_suffix_and_euler((t_next - t_now) as f32)?;
                self.runtime.sync_compute()?;
                step_ms.push(step_t0.elapsed().as_secs_f64() * 1000.0);

                if measure_block {
                    for (block_idx, (ev_s, ev_e)) in block_events.iter().enumerate() {
                        let ms = f64::from(ev_e.elapsed_ms_since(ev_s)?);
                        if block_idx < num_double {
                            double_replay_sum += ms;
                            double_replay_count += 1;
                        } else {
                            single_replay_sum += ms;
                            single_replay_count += 1;
                        }
                    }
                }
                if let Ok((free, total)) = self.runtime.mem_info() {
                    total_vram_bytes = total as u64;
                    let used = total.saturating_sub(free) as u64;
                    if used > peak_vram_used_bytes {
                        peak_vram_used_bytes = used;
                    }
                }
            }

            let total_denoise_ms = denoise_start.elapsed().as_secs_f64() * 1000.0;
            let steady_state_step_ms = if step_ms.len() > 1 {
                let tail = &step_ms[1..];
                tail.iter().sum::<f64>() / (tail.len() as f64)
            } else {
                step_ms.first().copied().unwrap_or(0.0)
            };

            // Download final denoised latent for stats & optional parity dump.
            let mut raw_latent = vec![0u8; self.scratch.latent_x.bytes()];
            self.scratch
                .latent_x
                .download_sync(&mut raw_latent, self.runtime.compute_stream_handle())?;
            let (f32_values, latent_stats) = summarize_bf16_latent(&raw_latent);

            let dumped_latent_path = if let Some(ref dump_path) = config.dump_latent {
                let mut f = File::create(dump_path)?;
                for v in &f32_values {
                    f.write_all(&v.to_le_bytes())?;
                }
                f.flush()?;
                Some(dump_path.display().to_string())
            } else {
                None
            };

            let (varena_resident_bytes, varena_filled_bytes, varena_evictions) =
                if let Some(vdev) = self.varena_device {
                    match vdev.stats() {
                        Ok(st) => (
                            Some(st.resident_bytes as u64),
                            Some(st.filled_bytes),
                            Some(st.evictions),
                        ),
                        Err(_) => (None, None, None),
                    }
                } else {
                    (None, None, None)
                };

            Ok(Flux2BenchReport {
                variant: self.model.variant_name(),
                sm_code,
                synthetic_weights: self.synthetic,
                use_varena: self.use_varena,
                use_graphs: self.use_graphs,
                width: self.width,
                height: self.height,
                img_tokens: self.img_tokens,
                txt_tokens: self.txt_tokens,
                steps: step_ms.len(),
                double_blocks: num_double,
                single_blocks: num_single,
                weight_bytes: self.weight_bytes,
                activation_bytes: self.scratch.total_bytes(),
                weight_setup_ms: self.weight_setup_ms,
                graph_capture_total_ms,
                mean_double_block_capture_ms: if num_double > 0 {
                    double_capture_sum / (num_double as f64)
                } else {
                    0.0
                },
                mean_single_block_capture_ms: if num_single > 0 {
                    single_capture_sum / (num_single as f64)
                } else {
                    0.0
                },
                mean_double_block_replay_ms: if double_replay_count > 0 {
                    double_replay_sum / (double_replay_count as f64)
                } else {
                    0.0
                },
                mean_single_block_replay_ms: if single_replay_count > 0 {
                    single_replay_sum / (single_replay_count as f64)
                } else {
                    0.0
                },
                step_ms,
                steady_state_step_ms,
                total_denoise_ms,
                peak_vram_used_bytes,
                total_vram_bytes,
                varena_resident_bytes,
                varena_filled_bytes,
                varena_evictions,
                latent_stats,
                dumped_latent_path,
            })
        }

        fn run_prefix(&self, timestep: f32, guidance: Option<f32>) -> Result<()> {
            let stream = self.runtime.compute_stream_handle();
            let _pin = self.pinned.acquire_pin(stream)?;
            let cfg = &self.model.config;
            let d = cfg.hidden_dim() as usize;
            let t_dim = cfg.timestep_embed_dim as usize;

            // 1. Timestep sinusoidal -> MLP (`linear_1 -> silu -> linear_2`).
            let t_sin_bytes = timestep_sinusoidal_bf16(timestep, t_dim);
            self.scratch.t_sin.upload_sync(&t_sin_bytes, stream)?;

            let w_t1 = self
                .pinned
                .tensor_va("time_guidance_embed.timestep_embedder.linear_1.weight")?;
            let w_t2 = self
                .pinned
                .tensor_va("time_guidance_embed.timestep_embedder.linear_2.weight")?;
            self.cublas.linear_bf16(
                self.scratch.t_sin.ptr(),
                w_t1,
                self.scratch.temb_tmp.ptr(),
                1,
                d,
                t_dim,
                &self.scratch.cublas_ws,
                stream,
            )?;
            self.ops.silu_bf16(
                self.scratch.temb_tmp.ptr(),
                self.scratch.temb_silu.ptr(),
                d as i64,
                stream,
            )?;
            self.cublas.linear_bf16(
                self.scratch.temb_silu.ptr(),
                w_t2,
                self.scratch.temb.ptr(),
                1,
                d,
                d,
                &self.scratch.cublas_ws,
                stream,
            )?;

            // 2. Optional embedded guidance (`FLUX.2 [dev]`): `temb += guidance_mlp(g_sin)`.
            if let Some(g) = guidance {
                let g_sin_bytes = timestep_sinusoidal_bf16(g, t_dim);
                self.scratch.g_sin.upload_sync(&g_sin_bytes, stream)?;
                let w_g1 = self
                    .pinned
                    .tensor_va("time_guidance_embed.guidance_embedder.linear_1.weight")?;
                let w_g2 = self
                    .pinned
                    .tensor_va("time_guidance_embed.guidance_embedder.linear_2.weight")?;
                self.cublas.linear_bf16(
                    self.scratch.g_sin.ptr(),
                    w_g1,
                    self.scratch.temb_tmp.ptr(),
                    1,
                    d,
                    t_dim,
                    &self.scratch.cublas_ws,
                    stream,
                )?;
                self.ops.silu_bf16(
                    self.scratch.temb_tmp.ptr(),
                    self.scratch.temb_silu.ptr(),
                    d as i64,
                    stream,
                )?;
                self.cublas.linear_bf16(
                    self.scratch.temb_silu.ptr(),
                    w_g2,
                    self.scratch.temb_tmp.ptr(),
                    1,
                    d,
                    d,
                    &self.scratch.cublas_ws,
                    stream,
                )?;
                self.ops.gated_residual_bf16(
                    self.scratch.temb.ptr(),
                    self.scratch.temb_tmp.ptr(),
                    None,
                    1,
                    d as i32,
                    0,
                    stream,
                )?;
            }

            // 3. Shared AdaLN-Zero modulations from `silu(temb)`.
            self.ops.silu_bf16(
                self.scratch.temb.ptr(),
                self.scratch.temb_silu.ptr(),
                d as i64,
                stream,
            )?;

            let w_mod_img = self
                .pinned
                .tensor_va("double_stream_modulation_img.linear.weight")?;
            let w_mod_txt = self
                .pinned
                .tensor_va("double_stream_modulation_txt.linear.weight")?;
            let w_mod_single = self
                .pinned
                .tensor_va("single_stream_modulation.linear.weight")?;
            let w_norm_out = self.pinned.tensor_va("norm_out.linear.weight")?;

            self.cublas.linear_bf16(
                self.scratch.temb_silu.ptr(),
                w_mod_img,
                self.scratch.mod_img.ptr(),
                1,
                6 * d,
                d,
                &self.scratch.cublas_ws,
                stream,
            )?;
            self.cublas.linear_bf16(
                self.scratch.temb_silu.ptr(),
                w_mod_txt,
                self.scratch.mod_txt.ptr(),
                1,
                6 * d,
                d,
                &self.scratch.cublas_ws,
                stream,
            )?;
            self.cublas.linear_bf16(
                self.scratch.temb_silu.ptr(),
                w_mod_single,
                self.scratch.mod_single.ptr(),
                1,
                3 * d,
                d,
                &self.scratch.cublas_ws,
                stream,
            )?;
            self.cublas.linear_bf16(
                self.scratch.temb_silu.ptr(),
                w_norm_out,
                self.scratch.mod_final.ptr(),
                1,
                2 * d,
                d,
                &self.scratch.cublas_ws,
                stream,
            )?;

            // 4. Input projections straight into `[txt_hidden; img_hidden]` inside `joint_hidden`!
            let w_ctx = self.pinned.tensor_va("context_embedder.weight")?;
            let w_x = self.pinned.tensor_va("x_embedder.weight")?;
            let txt_ptr = self.scratch.joint_hidden.ptr();
            let img_ptr = self.scratch.joint_hidden.ptr_at(self.txt_tokens * d * 2)?;

            self.cublas.linear_bf16(
                self.scratch.text_embeds.ptr(),
                w_ctx,
                txt_ptr,
                self.txt_tokens,
                d,
                cfg.joint_attention_dim as usize,
                &self.scratch.cublas_ws,
                stream,
            )?;
            self.cublas.linear_bf16(
                self.scratch.latent_x.ptr(),
                w_x,
                img_ptr,
                self.img_tokens,
                d,
                cfg.in_channels as usize,
                &self.scratch.cublas_ws,
                stream,
            )?;
            Ok(())
        }

        fn run_suffix_and_euler(&self, dt: f32) -> Result<()> {
            let stream = self.runtime.compute_stream_handle();
            let _pin = self.pinned.acquire_pin(stream)?;
            let cfg = &self.model.config;
            let d = cfg.hidden_dim() as usize;
            let d_bytes = (d * 2) as u64;

            let img_ptr = self.scratch.joint_hidden.ptr_at(self.txt_tokens * d * 2)?;
            // Diffusers `AdaLayerNormContinuous`: `scale, shift = linear(silu(temb)).chunk(2)`!
            let final_scale = self.scratch.mod_final.ptr();
            let final_shift = self.scratch.mod_final.ptr() + d_bytes;

            self.ops.adaln_modulate_bf16(
                img_ptr,
                final_shift,
                final_scale,
                self.scratch.norm_buf.ptr(),
                self.img_tokens as i64,
                d as i32,
                0,
                NORM_EPS,
                stream,
            )?;

            let w_proj_out = self.pinned.tensor_va("proj_out.weight")?;
            self.cublas.linear_bf16(
                self.scratch.norm_buf.ptr(),
                w_proj_out,
                self.scratch.pred_out.ptr(),
                self.img_tokens,
                cfg.out_channels as usize,
                d,
                &self.scratch.cublas_ws,
                stream,
            )?;

            // Exact FLUX.2 BF16 rectified-flow Euler step: `x += bf16(pred * dt)`.
            let count = (self.img_tokens * (cfg.in_channels as usize)) as i64;
            self.ops.euler_step_bf16(
                self.scratch.latent_x.ptr(),
                self.scratch.pred_out.ptr(),
                dt,
                count,
                stream,
            )?;
            Ok(())
        }
    }

    /// Record all 28 GPU kernel/cuBLASLt operations for one FLUX.2 `DoubleStreamBlock`
    /// (`transformer_blocks.{idx}`) onto `stream` (capturable as one `CUgraphExec`).
    #[allow(clippy::too_many_arguments)]
    fn record_double_block(
        idx: usize,
        cfg: &Flux2Config,
        block: &BoundBlockRegion,
        scratch: &Flux2Scratch,
        cublas: &CublasLt,
        ops: &EmberKernelOps,
        img_tokens: usize,
        txt_tokens: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        let p = format!("transformer_blocks.{idx}");
        let d = cfg.hidden_dim() as usize;
        let ff = cfg.ff_inner_dim() as usize;
        let heads = cfg.num_attention_heads as i32;
        let head_dim = cfg.attention_head_dim as i32;
        let s = img_tokens + txt_tokens;
        let d_bytes = (d * 2) as u64;
        let sd_bytes = (s * d * 2) as u64;
        let txt_bytes = (txt_tokens * d * 2) as u64;

        // Hidden states live contiguously in `joint_hidden = [txt; img]`.
        let txt_ptr: CuDevicePtr = scratch.joint_hidden.ptr();
        let img_ptr: CuDevicePtr = scratch.joint_hidden.ptr() + txt_bytes;

        // Shared modulation slices: `(shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)`.
        let img_shift_msa = scratch.mod_img.ptr();
        let img_scale_msa = img_shift_msa + d_bytes;
        let img_gate_msa = img_shift_msa + 2 * d_bytes;
        let img_shift_mlp = img_shift_msa + 3 * d_bytes;
        let img_scale_mlp = img_shift_msa + 4 * d_bytes;
        let img_gate_mlp = img_shift_msa + 5 * d_bytes;

        let txt_shift_msa = scratch.mod_txt.ptr();
        let txt_scale_msa = txt_shift_msa + d_bytes;
        let txt_gate_msa = txt_shift_msa + 2 * d_bytes;
        let txt_shift_mlp = txt_shift_msa + 3 * d_bytes;
        let txt_scale_mlp = txt_shift_msa + 4 * d_bytes;
        let txt_gate_mlp = txt_shift_msa + 5 * d_bytes;

        // Alias `qkv_mlp_buf` as `[Q_joint; K_joint; V_joint; Attn_joint]` (4*S*D <= S*(3*D+2*FF)).
        let q_joint = scratch.qkv_mlp_buf.ptr();
        let k_joint = q_joint + sd_bytes;
        let v_joint = q_joint + 2 * sd_bytes;
        let attn_joint = q_joint + 3 * sd_bytes;

        // --- Image QKV ---
        ops.adaln_modulate_bf16(
            img_ptr,
            img_shift_msa,
            img_scale_msa,
            scratch.norm_buf.ptr(),
            img_tokens as i64,
            d as i32,
            0,
            NORM_EPS,
            stream,
        )?;
        cublas.linear_bf16(
            scratch.norm_buf.ptr(),
            block.tensor_va(&format!("{p}.attn.to_q.weight"))?,
            q_joint + txt_bytes,
            img_tokens,
            d,
            d,
            &scratch.cublas_ws,
            stream,
        )?;
        cublas.linear_bf16(
            scratch.norm_buf.ptr(),
            block.tensor_va(&format!("{p}.attn.to_k.weight"))?,
            k_joint + txt_bytes,
            img_tokens,
            d,
            d,
            &scratch.cublas_ws,
            stream,
        )?;
        cublas.linear_bf16(
            scratch.norm_buf.ptr(),
            block.tensor_va(&format!("{p}.attn.to_v.weight"))?,
            v_joint + txt_bytes,
            img_tokens,
            d,
            d,
            &scratch.cublas_ws,
            stream,
        )?;
        ops.qk_rms_norm_bf16(
            q_joint + txt_bytes,
            block.tensor_va(&format!("{p}.attn.norm_q.weight"))?,
            q_joint + txt_bytes,
            img_tokens as i64,
            heads,
            head_dim,
            d as i64,
            NORM_EPS,
            stream,
        )?;
        ops.qk_rms_norm_bf16(
            k_joint + txt_bytes,
            block.tensor_va(&format!("{p}.attn.norm_k.weight"))?,
            k_joint + txt_bytes,
            img_tokens as i64,
            heads,
            head_dim,
            d as i64,
            NORM_EPS,
            stream,
        )?;

        // --- Text QKV ---
        ops.adaln_modulate_bf16(
            txt_ptr,
            txt_shift_msa,
            txt_scale_msa,
            scratch.norm_buf.ptr(),
            txt_tokens as i64,
            d as i32,
            0,
            NORM_EPS,
            stream,
        )?;
        cublas.linear_bf16(
            scratch.norm_buf.ptr(),
            block.tensor_va(&format!("{p}.attn.add_q_proj.weight"))?,
            q_joint,
            txt_tokens,
            d,
            d,
            &scratch.cublas_ws,
            stream,
        )?;
        cublas.linear_bf16(
            scratch.norm_buf.ptr(),
            block.tensor_va(&format!("{p}.attn.add_k_proj.weight"))?,
            k_joint,
            txt_tokens,
            d,
            d,
            &scratch.cublas_ws,
            stream,
        )?;
        cublas.linear_bf16(
            scratch.norm_buf.ptr(),
            block.tensor_va(&format!("{p}.attn.add_v_proj.weight"))?,
            v_joint,
            txt_tokens,
            d,
            d,
            &scratch.cublas_ws,
            stream,
        )?;
        ops.qk_rms_norm_bf16(
            q_joint,
            block.tensor_va(&format!("{p}.attn.norm_added_q.weight"))?,
            q_joint,
            txt_tokens as i64,
            heads,
            head_dim,
            d as i64,
            NORM_EPS,
            stream,
        )?;
        ops.qk_rms_norm_bf16(
            k_joint,
            block.tensor_va(&format!("{p}.attn.norm_added_k.weight"))?,
            k_joint,
            txt_tokens as i64,
            heads,
            head_dim,
            d as i64,
            NORM_EPS,
            stream,
        )?;

        // --- Joint 4D RoPE + Flash SDPA ---
        ops.rope_4d_bf16(
            q_joint,
            Some(k_joint),
            scratch.cos_table.ptr(),
            scratch.sin_table.ptr(),
            1,
            s as i32,
            heads,
            head_dim,
            d as i64,
            d as i64,
            true,
            stream,
        )?;
        ops.flash_sdpa_bf16(
            q_joint,
            k_joint,
            v_joint,
            attn_joint,
            1,
            heads,
            s as i32,
            s as i32,
            head_dim,
            d as i64,
            d as i64,
            d as i64,
            d as i64,
            0.0,
            stream,
        )?;

        // --- Attention output projections + gated residuals ---
        cublas.linear_bf16(
            attn_joint + txt_bytes,
            block.tensor_va(&format!("{p}.attn.to_out.0.weight"))?,
            scratch.tmp_buf.ptr(),
            img_tokens,
            d,
            d,
            &scratch.cublas_ws,
            stream,
        )?;
        ops.gated_residual_bf16(
            img_ptr,
            scratch.tmp_buf.ptr(),
            Some(img_gate_msa),
            img_tokens as i64,
            d as i32,
            0,
            stream,
        )?;

        cublas.linear_bf16(
            attn_joint,
            block.tensor_va(&format!("{p}.attn.to_add_out.weight"))?,
            scratch.tmp_buf.ptr(),
            txt_tokens,
            d,
            d,
            &scratch.cublas_ws,
            stream,
        )?;
        ops.gated_residual_bf16(
            txt_ptr,
            scratch.tmp_buf.ptr(),
            Some(txt_gate_msa),
            txt_tokens as i64,
            d as i32,
            0,
            stream,
        )?;

        // --- Image SwiGLU MLP + gated residual ---
        ops.adaln_modulate_bf16(
            img_ptr,
            img_shift_mlp,
            img_scale_mlp,
            scratch.norm_buf.ptr(),
            img_tokens as i64,
            d as i32,
            0,
            NORM_EPS,
            stream,
        )?;
        cublas.linear_bf16(
            scratch.norm_buf.ptr(),
            block.tensor_va(&format!("{p}.ff.linear_in.weight"))?,
            scratch.qkv_mlp_buf.ptr(),
            img_tokens,
            2 * ff,
            d,
            &scratch.cublas_ws,
            stream,
        )?;
        ops.silu_mul_bf16(
            scratch.qkv_mlp_buf.ptr(),
            None,
            scratch.attn_mlp_buf.ptr(),
            img_tokens as i64,
            ff as i32,
            (2 * ff) as i64,
            ff as i64,
            false,
            stream,
        )?;
        cublas.linear_bf16(
            scratch.attn_mlp_buf.ptr(),
            block.tensor_va(&format!("{p}.ff.linear_out.weight"))?,
            scratch.tmp_buf.ptr(),
            img_tokens,
            d,
            ff,
            &scratch.cublas_ws,
            stream,
        )?;
        ops.gated_residual_bf16(
            img_ptr,
            scratch.tmp_buf.ptr(),
            Some(img_gate_mlp),
            img_tokens as i64,
            d as i32,
            0,
            stream,
        )?;

        // --- Text SwiGLU MLP + gated residual ---
        ops.adaln_modulate_bf16(
            txt_ptr,
            txt_shift_mlp,
            txt_scale_mlp,
            scratch.norm_buf.ptr(),
            txt_tokens as i64,
            d as i32,
            0,
            NORM_EPS,
            stream,
        )?;
        cublas.linear_bf16(
            scratch.norm_buf.ptr(),
            block.tensor_va(&format!("{p}.ff_context.linear_in.weight"))?,
            scratch.qkv_mlp_buf.ptr(),
            txt_tokens,
            2 * ff,
            d,
            &scratch.cublas_ws,
            stream,
        )?;
        ops.silu_mul_bf16(
            scratch.qkv_mlp_buf.ptr(),
            None,
            scratch.attn_mlp_buf.ptr(),
            txt_tokens as i64,
            ff as i32,
            (2 * ff) as i64,
            ff as i64,
            false,
            stream,
        )?;
        cublas.linear_bf16(
            scratch.attn_mlp_buf.ptr(),
            block.tensor_va(&format!("{p}.ff_context.linear_out.weight"))?,
            scratch.tmp_buf.ptr(),
            txt_tokens,
            d,
            ff,
            &scratch.cublas_ws,
            stream,
        )?;
        ops.gated_residual_bf16(
            txt_ptr,
            scratch.tmp_buf.ptr(),
            Some(txt_gate_mlp),
            txt_tokens as i64,
            d as i32,
            0,
            stream,
        )?;
        Ok(())
    }

    /// Record all 9 GPU kernel/cuBLASLt operations for one FLUX.2 `SingleStreamBlock`
    /// (`single_transformer_blocks.{idx}`) onto `stream` (capturable as one `CUgraphExec`).
    #[allow(clippy::too_many_arguments)]
    fn record_single_block(
        idx: usize,
        cfg: &Flux2Config,
        block: &BoundBlockRegion,
        scratch: &Flux2Scratch,
        cublas: &CublasLt,
        ops: &EmberKernelOps,
        seq_tokens: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        let p = format!("single_transformer_blocks.{idx}");
        let d = cfg.hidden_dim() as usize;
        let ff = cfg.ff_inner_dim() as usize;
        let heads = cfg.num_attention_heads as i32;
        let head_dim = cfg.attention_head_dim as i32;
        let w_qkv_mlp = 3 * d + 2 * ff;
        let w_out_in = d + ff;
        let d_bytes = (d * 2) as u64;

        let shift = scratch.mod_single.ptr();
        let scale = shift + d_bytes;
        let gate = shift + 2 * d_bytes;

        // 1. AdaLN modulation of joint sequence.
        ops.adaln_modulate_bf16(
            scratch.joint_hidden.ptr(),
            shift,
            scale,
            scratch.norm_buf.ptr(),
            seq_tokens as i64,
            d as i32,
            0,
            NORM_EPS,
            stream,
        )?;

        // 2. Fused QKV + MLP linear projection `[S, D] -> [S, 3*D + 2*FF]`.
        cublas.linear_bf16(
            scratch.norm_buf.ptr(),
            block.tensor_va(&format!("{p}.attn.to_qkv_mlp_proj.weight"))?,
            scratch.qkv_mlp_buf.ptr(),
            seq_tokens,
            w_qkv_mlp,
            d,
            &scratch.cublas_ws,
            stream,
        )?;

        let q_ptr = scratch.qkv_mlp_buf.ptr();
        let k_ptr = q_ptr + d_bytes;
        let v_ptr = q_ptr + 2 * d_bytes;
        let mlp_ptr = q_ptr + 3 * d_bytes;

        // 3 & 4. In-place strided per-head Q/K RMSNorm.
        ops.qk_rms_norm_bf16(
            q_ptr,
            block.tensor_va(&format!("{p}.attn.norm_q.weight"))?,
            q_ptr,
            seq_tokens as i64,
            heads,
            head_dim,
            w_qkv_mlp as i64,
            NORM_EPS,
            stream,
        )?;
        ops.qk_rms_norm_bf16(
            k_ptr,
            block.tensor_va(&format!("{p}.attn.norm_k.weight"))?,
            k_ptr,
            seq_tokens as i64,
            heads,
            head_dim,
            w_qkv_mlp as i64,
            NORM_EPS,
            stream,
        )?;

        // 5. In-place strided 4D RoPE on Q and K.
        ops.rope_4d_bf16(
            q_ptr,
            Some(k_ptr),
            scratch.cos_table.ptr(),
            scratch.sin_table.ptr(),
            1,
            seq_tokens as i32,
            heads,
            head_dim,
            w_qkv_mlp as i64,
            w_qkv_mlp as i64,
            true,
            stream,
        )?;

        // 6. Tiled Flash SDPA writing directly into columns `[0..D)` of `attn_mlp_buf [S, D + FF]`.
        ops.flash_sdpa_bf16(
            q_ptr,
            k_ptr,
            v_ptr,
            scratch.attn_mlp_buf.ptr(),
            1,
            heads,
            seq_tokens as i32,
            seq_tokens as i32,
            head_dim,
            w_qkv_mlp as i64,
            w_qkv_mlp as i64,
            w_qkv_mlp as i64,
            w_out_in as i64,
            0.0,
            stream,
        )?;

        // 7. Strided SwiGLU reading `[3*D .. 3*D + 2*FF)` and writing directly into `[D .. D + FF)`!
        ops.silu_mul_bf16(
            mlp_ptr,
            None,
            scratch.attn_mlp_buf.ptr() + d_bytes,
            seq_tokens as i64,
            ff as i32,
            w_qkv_mlp as i64,
            w_out_in as i64,
            false,
            stream,
        )?;

        // 8. Joint output projection `[S, D + FF] -> [S, D]`.
        cublas.linear_bf16(
            scratch.attn_mlp_buf.ptr(),
            block.tensor_va(&format!("{p}.attn.to_out.weight"))?,
            scratch.tmp_buf.ptr(),
            seq_tokens,
            d,
            w_out_in,
            &scratch.cublas_ws,
            stream,
        )?;

        // 9. Gated residual update `joint_hidden += gate * tmp_buf`.
        ops.gated_residual_bf16(
            scratch.joint_hidden.ptr(),
            scratch.tmp_buf.ptr(),
            Some(gate),
            seq_tokens as i64,
            d as i32,
            0,
            stream,
        )?;
        Ok(())
    }

    fn upload_f32_slice(
        buf: &DeviceBuf,
        values: &[f32],
        stream: StreamHandle,
    ) -> Result<()> {
        let mut raw = Vec::with_capacity(values.len() * 4);
        for &v in values {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        buf.upload_sync(&raw, stream)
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::flux2::Flux2Model;
    use crate::weights::CheckpointResolver;

    #[test]
    fn rope_4d_tables_have_exact_shape_and_unit_norm() {
        let (cos, sin) = build_flux2_rope_tables(4, 4, 8);
        // 8 text + 16 image = 24 tokens; half_dim = (32*4)/2 = 64.
        assert_eq!(cos.len(), 24 * 64);
        assert_eq!(sin.len(), 24 * 64);
        for (&c, &s) in cos.iter().zip(sin.iter()) {
            let norm = c * c + s * s;
            assert!((norm - 1.0).abs() < 1e-5, "cos^2+sin^2 = {norm}");
        }
        // Token 0 is text position (0, 0, 0, 0) -> cos == 1, sin == 0 everywhere.
        for j in 0..64 {
            assert!((cos[j] - 1.0).abs() < 1e-6);
            assert!(sin[j].abs() < 1e-6);
        }
        // Text token 3 has (0, 0, 0, 3) -> first 3 axes (0..48) have angle 0, axis 3 (48..64) non-zero.
        for j in 0..48 {
            assert!((cos[3 * 64 + j] - 1.0).abs() < 1e-6);
            assert!(sin[3 * 64 + j].abs() < 1e-6);
        }
        assert!(sin[3 * 64 + 48].abs() > 0.01);
    }

    #[test]
    fn timestep_sinusoidal_matches_diffusers_flip_sin_to_cos() {
        let bytes = timestep_sinusoidal_bf16(0.0, 256);
        assert_eq!(bytes.len(), 512);
        // At t=0: first 128 entries are cos(0)=1.0, next 128 entries are sin(0)=0.0.
        for i in 0..128 {
            let v = bf16_bits_to_f32(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]));
            assert_eq!(v, 1.0);
        }
        for i in 128..256 {
            let v = bf16_bits_to_f32(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]));
            assert_eq!(v, 0.0);
        }
    }

    #[test]
    fn synthetic_bf16_weights_pack_all_variants_cleanly() {
        for (variant, expected_blocks, expected_tensors) in [
            (Flux2BenchVariant::Klein4B, 25, 9 + 5 * 16 + 20 * 4),
            (Flux2BenchVariant::Klein9B, 32, 9 + 8 * 16 + 24 * 4),
            (Flux2BenchVariant::Dev, 56, 331),
        ] {
            let model = Flux2Model::new(variant.config());
            let weights = CheckpointResolver::synthetic_bf16(&model).unwrap();
            assert_eq!(weights.blocks.len(), expected_blocks);
            assert_eq!(weights.total_tensors, expected_tensors);
            assert_eq!(weights.pinned.aligned_bytes % 256, 0);
            for b in &weights.blocks {
                assert_eq!(b.aligned_bytes % 256, 0);
            }
        }
    }
}
