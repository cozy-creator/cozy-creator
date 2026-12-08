//! Real end-to-end Qwen-Image 2.1 (`QwenImage21Transformer2DModel`) CUDA/cuBLASLt/`varena`
//! GPU execution engine (`crates/models/qwen-image-2`).
//!
//! Runs the full 32-block Qwen-Image 2.1 MMDiT directly from `tensorfs` `cozytensors`
//! checkpoints (or deterministic synthetic BF16 weights) over `varena` VMM stable virtual
//! addresses (supporting 6 GiB `qwen4mp-6g` streaming through 180 GiB full residency), using:
//! - Step 0 (`extract` pass): exact `ZeroCenterRMSNorm` + `GELU(tanh)` `txt_in`, `causal_condition`
//!   split-row modulation (`t = 0` prefix, `t = t_0` target), exact block-causal prefix attention +
//!   SM80+ WMMA BF16 FlashAttention-2 on target tokens, extracting per-layer post-RoPE prefix K/V.
//! - Steps `1..N-1` (`cached` pass): pure GPU target-only pass with explicit per-block
//!   `CUgraphExec` capture/replay (`cuGraphLaunch`), staging each layer's cached prefix K/V into
//!   fixed-VA scratch buffers so all 16 block ops (LayerNorm+scale, Q/K/V GEMMs, Q/K RMSNorm,
//!   interleaved 3-axis M-RoPE, WMMA BF16 Flash SDPA over `[prefix; target]`, `to_out.0`,
//!   `tanh`-gated residual, SwiGLU `gate_layer`/`proj`/`out`, `tanh`-gated residual) replay with
//!   minimal CPU launch overhead.
//!
//! Zero Python, zero PyTorch, zero `unsafe` in this module (all FFI stays in `strassen::cuda_ffi`).

use std::fs;
use std::path::{Path, PathBuf};

use strassen::ops::{AttnBackend, BenchWeightLane};
use strassen::tensor::{LatentStats, summarize_bf16_latent};
use strassen::scheduler::f32_to_bf16_bits;
use serde::{Deserialize, Serialize};

use crate::{QWEN2_SIZE_MULTIPLE, QWEN2_VAE_SCALE_FACTOR, QwenImage2Error, Result};

/// Configuration for a real GPU `bench-qwen2` execution.
#[derive(Debug, Clone)]
pub struct Qwen2BenchConfig {
    pub store_path: Option<PathBuf>,
    pub synthetic: bool,
    pub sidecar_path: PathBuf,
    pub load_inputs: Option<PathBuf>,
    pub dump_latent: Option<PathBuf>,
    pub device: i32,
    pub width: u32,
    pub height: u32,
    pub text_tokens: u32,
    pub steps: usize,
    pub turbo: bool,
    pub seed: u64,
    pub vram_limit_bytes: Option<u64>,
    pub use_varena: bool,
    pub use_graphs: bool,
    pub weight_lane: BenchWeightLane,
    pub attn_backend: AttnBackend,
}

/// Optional metadata JSON inside `--load-inputs <dir>/meta.json` for Python parity tests.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct ParityInputMeta {
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub txt_tokens: Option<usize>,
    /// Optional explicit dtype (`"bf16"` or `"f32"`). Inferred from byte length when omitted.
    pub dtype: Option<String>,
}

/// Loaded raw parity inputs from `--load-inputs <dir>` (all converted to packed little-endian BF16).
#[derive(Debug, Clone)]
pub struct LoadedParityInputs {
    pub latents_bf16: Vec<u8>,
    pub prompt_embeds_bf16: Vec<u8>,
    pub txt_tokens: usize,
    pub sigmas_override: Option<Vec<f64>>,
}

/// Read raw parity tensors from `dir` for exact numerical parity against Python `packages/qwen-image-2`.
///
/// Looks for:
/// - `meta.json` (optional: `width`, `height`, `txt_tokens`, `dtype`)
/// - `latents.bf16` | `latents.f32` | `latents.bin` (`[img_tokens, in_channels]`)
/// - `prompt_embeds.bf16` | `prompt_embeds.f32` | `prompt_embeds.bin` (`[txt_tokens, context_in_dim]`)
/// - `sigmas.json` (optional: JSON array of `steps + 1` sigmas ending in `0.0`)
pub fn load_parity_inputs(
    dir: &Path,
    img_tokens: usize,
    in_channels: usize,
    context_in_dim: usize,
    default_txt_tokens: usize,
) -> Result<LoadedParityInputs> {
    let meta: ParityInputMeta = {
        let p = dir.join("meta.json");
        if p.exists() {
            serde_json::from_slice(&fs::read(&p)?)?
        } else {
            ParityInputMeta::default()
        }
    };

    let find_file = |stems: &[&str]| -> Result<PathBuf> {
        for s in stems {
            let p = dir.join(s);
            if p.exists() {
                return Ok(p);
            }
        }
        Err(QwenImage2Error::Config(format!(
            "missing input tensor in {}: expected one of {:?}",
            dir.display(),
            stems
        )))
    };

    let lat_path = find_file(&["latents.bf16", "latents.f32", "latents.bin"])?;
    let lat_raw = fs::read(&lat_path)?;
    let expected_lat_elems = img_tokens * in_channels;
    let latents_bf16 = decode_tensor_to_bf16(
        &lat_raw,
        expected_lat_elems,
        &lat_path,
        meta.dtype.as_deref(),
    )?;

    let txt_path = find_file(&["prompt_embeds.bf16", "prompt_embeds.f32", "prompt_embeds.bin"])?;
    let txt_raw = fs::read(&txt_path)?;
    let inferred_elem_size = infer_elem_bytes(&txt_path, meta.dtype.as_deref(), &txt_raw, context_in_dim)?;
    let txt_tokens = match meta.txt_tokens {
        Some(n) => n,
        None => {
            let row_bytes = context_in_dim * inferred_elem_size;
            if row_bytes == 0 || !txt_raw.len().is_multiple_of(row_bytes) {
                default_txt_tokens
            } else {
                (txt_raw.len() / row_bytes).max(1)
            }
        }
    };
    let expected_txt_elems = txt_tokens * context_in_dim;
    let prompt_embeds_bf16 = decode_tensor_to_bf16(
        &txt_raw,
        expected_txt_elems,
        &txt_path,
        meta.dtype.as_deref(),
    )?;

    let sigmas_path = dir.join("sigmas.json");
    let sigmas_override = if sigmas_path.exists() {
        let sigmas: Vec<f64> = serde_json::from_slice(&fs::read(&sigmas_path)?)?;
        if sigmas.len() < 2 {
            return Err(QwenImage2Error::Config(
                "sigmas.json must contain at least 2 entries (steps + 1)".into(),
            ));
        }
        Some(sigmas)
    } else {
        None
    };

    Ok(LoadedParityInputs {
        latents_bf16,
        prompt_embeds_bf16,
        txt_tokens,
        sigmas_override,
    })
}

fn infer_elem_bytes(
    path: &Path,
    dtype_hint: Option<&str>,
    raw: &[u8],
    row_elems: usize,
) -> Result<usize> {
    if let Some(d) = dtype_hint {
        return match d.to_ascii_lowercase().as_str() {
            "bf16" | "bfloat16" => Ok(2),
            "f32" | "float32" => Ok(4),
            other => Err(QwenImage2Error::Config(format!(
                "unsupported parity input dtype {other:?} (expected bf16 or f32)"
            ))),
        };
    }
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        if ext.eq_ignore_ascii_case("bf16") {
            return Ok(2);
        }
        if ext.eq_ignore_ascii_case("f32") {
            return Ok(4);
        }
    }
    if row_elems > 0 && raw.len().is_multiple_of(row_elems * 4) {
        Ok(4)
    } else {
        Ok(2)
    }
}

fn decode_tensor_to_bf16(
    raw: &[u8],
    expected_elems: usize,
    path: &Path,
    dtype_hint: Option<&str>,
) -> Result<Vec<u8>> {
    let want_bf16_bytes = expected_elems * 2;
    let want_f32_bytes = expected_elems * 4;
    let is_f32_ext = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("f32"));
    let is_bf16_ext = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("bf16"));

    if raw.len() == want_bf16_bytes
        && !is_f32_ext
        && !matches!(dtype_hint, Some("f32" | "float32"))
    {
        return Ok(raw.to_vec());
    }
    if raw.len() == want_f32_bytes
        && !is_bf16_ext
        && !matches!(dtype_hint, Some("bf16" | "bfloat16"))
    {
        let mut out = Vec::with_capacity(want_bf16_bytes);
        for chunk in raw.as_chunks::<4>().0 {
            let v = f32::from_le_bytes(*chunk);
            out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        return Ok(out);
    }
    Err(QwenImage2Error::Config(format!(
        "{}: unexpected byte length {} for {} elements (expected {} BF16 bytes or {} F32 bytes)",
        path.display(),
        raw.len(),
        expected_elems,
        want_bf16_bytes,
        want_f32_bytes
    )))
}

/// Complete JSON telemetry report produced by `QwenImage2GpuRunner::run_benchmark`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen2BenchReport {
    pub model: String,
    pub sm_code: u32,
    pub weight_lane: String,
    pub attn_backend: String,
    pub synthetic_weights: bool,
    pub use_varena: bool,
    pub use_graphs: bool,
    pub width: u32,
    pub height: u32,
    pub img_tokens: usize,
    pub txt_tokens: usize,
    pub steps: usize,
    pub turbo: bool,
    pub blocks: usize,
    pub weight_bytes: u64,
    pub activation_bytes: u64,
    pub kv_cache_bytes: u64,
    pub kv_cache_on_gpu: bool,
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
    pub total_denoise_ms: f64,
    pub h2d_bytes_moved: u64,
    pub h2d_bytes_per_step: Vec<u64>,
    pub evictions: u64,
    pub prefetch_stall_ms: f64,
    pub peak_vram_bytes: u64,
    pub peak_vram_gib: f64,
    pub total_vram_bytes: u64,
    pub peak_host_rss_bytes: u64,
    pub non_finite_count: usize,
    pub latent_l2_norm: f64,
    pub latent_stats: LatentStats,
    pub dumped_latent_path: Option<String>,
}

/// Read peak resident set size (`VmHWM`) on Linux in bytes (zero `unsafe`).
pub fn read_peak_host_rss_bytes() -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(status) = fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("VmHWM:") {
                    let kb: u64 = rest
                        .split_whitespace()
                        .next()
                        .and_then(|tok| tok.parse().ok())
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

/// Validate that `(width, height)` are legal Qwen-Image 2.1 dimensions (non-zero multiples of 32).
pub fn validate_canvas_dimensions(width: u32, height: u32) -> Result<(u32, u32)> {
    if width == 0
        || height == 0
        || !width.is_multiple_of(QWEN2_SIZE_MULTIPLE)
        || !height.is_multiple_of(QWEN2_SIZE_MULTIPLE)
    {
        return Err(QwenImage2Error::Config(format!(
            "width ({width}) and height ({height}) must be non-zero multiples of {QWEN2_SIZE_MULTIPLE}"
        )));
    }
    Ok((height / QWEN2_VAE_SCALE_FACTOR, width / QWEN2_VAE_SCALE_FACTOR))
}

/// Summarize raw BF16 bytes into `(f32_values, LatentStats)` via `strassen`.
pub fn summarize_qwen2_latent(raw: &[u8]) -> (Vec<f32>, LatentStats) {
    summarize_bf16_latent(raw)
}

#[cfg(feature = "cuda")]
pub mod gpu {
    //! Live CUDA / cuBLASLt / `varena` / per-block `CUgraphExec` Qwen-Image 2.1 execution engine.

    use std::fs::File;
    use std::io::Write;
    use std::sync::Arc;
    use std::time::Instant;

    use strassen::cuda_ffi::varena_bridge::{VarenaUploadContext, map_varena_err};
    use strassen::cuda_ffi::{
        CuDevicePtr, CublasLt, CudaBlockGraphRuntime, DeviceBuf, StrassenKernelOps, StreamHandle,
    };
    use strassen::models::DitArchitecture;
    use strassen::scheduler::f32_to_bf16_bits;
    use strassen::weights::varena_bind::{BoundBlockRegion, DEFAULT_PINNED_HOST_BUDGET_BYTES};
    use strassen::weights::{CheckpointResolver, QuantLane};
    use tensorfs::store::Checkpoint;

    use super::{
        AttnBackend, BenchWeightLane, Qwen2BenchConfig, Qwen2BenchReport, load_parity_inputs,
        read_peak_host_rss_bytes, summarize_qwen2_latent, validate_canvas_dimensions,
    };
    use crate::{
        PrefixKvCacheSpec, PrefixKvPlacement, QWEN2_FUN_ACC_SIGMAS, QwenImage2Config,
        QwenImage2Error, QwenImage2Model, QwenImage2SchedulerConfig, Result,
        build_qwen2_schedule, build_t2i_layout_and_rope, causal_sdpa_segment_bf16, gelu_tanh_bf16,
        qwen2_model_timestep, tanh_bf16_inplace, timestep_sinusoidal_bf16,
        zero_center_rms_norm_bf16,
    };

    const CUBLAS_WORKSPACE_BYTES: usize = 64 * 1024 * 1024;

    /// Per-layer Step-0 prefix K/V cache storage (GPU-resident or host-offloaded for 6–8 GiB caps).
    enum LayerKvStore {
        Gpu { k: Vec<DeviceBuf>, v: Vec<DeviceBuf> },
        Host { k: Vec<Vec<u8>>, v: Vec<Vec<u8>> },
    }

    impl LayerKvStore {
        fn allocate(runtime: &CudaBlockGraphRuntime, spec: &PrefixKvCacheSpec) -> Result<Self> {
            let half_bytes = (spec.per_layer_bytes / 2) as usize;
            match spec.placement {
                PrefixKvPlacement::GpuResident => {
                    let mut k = Vec::with_capacity(spec.num_layers);
                    let mut v = Vec::with_capacity(spec.num_layers);
                    for _ in 0..spec.num_layers {
                        k.push(runtime.alloc_buf(half_bytes.max(256))?);
                        v.push(runtime.alloc_buf(half_bytes.max(256))?);
                    }
                    Ok(Self::Gpu { k, v })
                }
                PrefixKvPlacement::HostOffloaded => Ok(Self::Host {
                    k: vec![vec![0u8; half_bytes]; spec.num_layers],
                    v: vec![vec![0u8; half_bytes]; spec.num_layers],
                }),
            }
        }

        fn is_gpu(&self) -> bool {
            matches!(self, Self::Gpu { .. })
        }

        fn gpu_bytes(&self) -> u64 {
            match self {
                Self::Gpu { k, v } => k
                    .iter()
                    .chain(v.iter())
                    .map(|b| b.bytes() as u64)
                    .sum(),
                Self::Host { .. } => 0,
            }
        }
    }

    /// Fixed-VA GPU activation & scratch buffers for Qwen-Image 2.1.
    ///
    /// Aliases attention scratch (`Q + K + V + AttnOut`) and SwiGLU MLP scratch (`gate + up`)
    /// inside a single `work_buf` (`max(4*S*D, 2*S*FF) * 2` bytes) so even 4 MP (`2048×2048`,
    /// 16,384 tokens) fits comfortably inside ~1.08 GiB activation VRAM — leaving >3.8 GiB
    /// headroom under a strict 6.0 GiB (`qwen4mp-6g`) VRAM cap!
    struct Qwen2Scratch {
        /// `[img_tokens, in_channels]` BF16 denoised latent state `x`.
        latent_x: DeviceBuf,
        /// `[img_tokens, out_channels]` BF16 velocity prediction `pred`.
        pred_out: DeviceBuf,
        /// `[S, hidden_dim]` BF16 hidden states:
        /// - Step 0 (`extract`): `[0..prefix_len]` = text, `[prefix_len..S]` = target image.
        /// - Steps `1..N-1` (`cached`): `[0..img_tokens]` = target image only.
        hidden: DeviceBuf,
        /// `[S, hidden_dim]` BF16 normalized activation & projection output scratch.
        norm_buf: DeviceBuf,
        /// `max(4*S*D, 2*S*FF)` BF16 shared attention/MLP working buffer.
        work_buf: DeviceBuf,
        /// Small staging buffer for prefix host<->GPU transfers (Step 0 `txt_in`, Step 0 causal
        /// text Q/K/V, `text_norm` weight). Sized to `max(prefix_len * D * 2, 16384)`.
        prefix_io: DeviceBuf,
        /// `[2, timestep_embed_dim]` BF16 sinusoidal `[t_target, 0.0]`.
        t_sin: DeviceBuf,
        /// `[2, hidden_dim]` BF16 `time_text_embed` output.
        temb: DeviceBuf,
        /// `[2, hidden_dim]` BF16 `silu(temb)`.
        temb_silu: DeviceBuf,
        /// `[2, 4 * hidden_dim]` BF16 shared modulation (`scale1, tanh(gate1), scale2, tanh(gate2)`).
        mod_buf: DeviceBuf,
        /// `[2, hidden_dim]` BF16 `norm_out` scale vector (row 0 = target, row 1 = prefix).
        norm_out_scale: DeviceBuf,
        /// `[S, head_dim / 2]` F32 interleaved 3-axis M-RoPE cosine table (joint `[prefix; target]`).
        cos_table: DeviceBuf,
        /// `[S, head_dim / 2]` F32 interleaved 3-axis M-RoPE sine table (joint `[prefix; target]`).
        sin_table: DeviceBuf,
        /// Optional `[S, max(D, FF)]` INT8 activation scratch for native `int8.convrot` GEMMs.
        q_int8_buf: Option<DeviceBuf>,
        /// Optional `[S]` F32 per-row activation scale scratch for native `int8.convrot` GEMMs.
        q_scales_buf: Option<DeviceBuf>,
        /// 64 MiB reusable cuBLASLt & CUTLASS StreamK workspace.
        cublas_ws: DeviceBuf,
    }

    impl Qwen2Scratch {
        fn allocate(
            runtime: &CudaBlockGraphRuntime,
            cfg: &QwenImage2Config,
            img_tokens: usize,
            prefix_len: usize,
            enable_int8_scratch: bool,
        ) -> Result<Self> {
            let d = cfg.hidden_dim() as usize;
            let ff = cfg.mlp_hidden_dim() as usize;
            let s = img_tokens + prefix_len;
            let in_c = cfg.packed_in_channels() as usize;
            let out_c = cfg.packed_out_channels() as usize;
            let t_dim = cfg.timestep_embed_dim as usize;
            let half_head = (cfg.attention_head_dim / 2) as usize;
            let work_elems = (4 * s * d).max(2 * s * ff);
            let prefix_io_bytes = (prefix_len * d * 2).max(d * 2).max(16 * 1024);

            let (q_int8_buf, q_scales_buf) = if enable_int8_scratch {
                (
                    Some(runtime.alloc_buf(s * d.max(ff))?),
                    Some(runtime.alloc_buf(s * 4)?),
                )
            } else {
                (None, None)
            };

            Ok(Self {
                latent_x: runtime.alloc_buf(img_tokens * in_c * 2)?,
                pred_out: runtime.alloc_buf(img_tokens * out_c * 2)?,
                hidden: runtime.alloc_buf(s * d * 2)?,
                norm_buf: runtime.alloc_buf(s * d * 2)?,
                work_buf: runtime.alloc_buf(work_elems * 2)?,
                prefix_io: runtime.alloc_buf(prefix_io_bytes)?,
                t_sin: runtime.alloc_buf(2 * t_dim * 2)?,
                temb: runtime.alloc_buf(2 * d * 2)?,
                temb_silu: runtime.alloc_buf(2 * d * 2)?,
                mod_buf: runtime.alloc_buf(2 * 4 * d * 2)?,
                norm_out_scale: runtime.alloc_buf(2 * d * 2)?,
                cos_table: runtime.alloc_buf(s * half_head * 4)?,
                sin_table: runtime.alloc_buf(s * half_head * 4)?,
                q_int8_buf,
                q_scales_buf,
                cublas_ws: runtime.alloc_buf(CUBLAS_WORKSPACE_BYTES)?,
            })
        }

        fn total_bytes(&self) -> u64 {
            (self.latent_x.bytes()
                + self.pred_out.bytes()
                + self.hidden.bytes()
                + self.norm_buf.bytes()
                + self.work_buf.bytes()
                + self.prefix_io.bytes()
                + self.t_sin.bytes()
                + self.temb.bytes()
                + self.temb_silu.bytes()
                + self.mod_buf.bytes()
                + self.norm_out_scale.bytes()
                + self.cos_table.bytes()
                + self.sin_table.bytes()
                + self.q_int8_buf.as_ref().map_or(0, DeviceBuf::bytes)
                + self.q_scales_buf.as_ref().map_or(0, DeviceBuf::bytes)
                + self.cublas_ws.bytes()) as u64
        }
    }

    /// End-to-end zero-Python Rust Qwen-Image 2.1 GPU executor (`cuBLASLt` +
    /// `libstrassen_kernels_sm*.so` + `varena` VMM + per-block `CUgraphExec` + prefix KV-cache).
    ///
    /// Field drop order is critical: GPU scratch buffers, KV-cache buffers, `varena` weight
    /// regions, `CublasLt`, and the CUDA sidecar `.so` MUST drop before `runtime` releases the
    /// primary CUDA context. [`Drop`] additionally destroys all `CUgraphExec` handles first while
    /// the sidecar fatbins and primary context are still live.
    pub struct QwenImage2GpuRunner {
        model: QwenImage2Model,
        scratch: Qwen2Scratch,
        kv_cache: LayerKvStore,
        kv_spec: PrefixKvCacheSpec,
        varena_plan: Option<Arc<strassen::alloc::plan::Plan>>,
        blocks: Vec<BoundBlockRegion>,
        pinned: BoundBlockRegion,
        varena_upload: Option<Arc<VarenaUploadContext>>,
        cublas: CublasLt,
        ops: StrassenKernelOps,
        text_embeds_host_bf16: Vec<u8>,
        sigmas_override: Option<Vec<f64>>,
        width: u32,
        height: u32,
        img_tokens: usize,
        txt_tokens: usize,
        sm_count: i32,
        weight_lane: QuantLane,
        attn_backend: AttnBackend,
        strict_single_slot: bool,
        weight_bytes: u64,
        process_init_ms: f64,
        disk_load_ms: f64,
        disk_bytes_read: u64,
        initial_upload_ms: f64,
        synthetic: bool,
        use_varena: bool,
        use_graphs: bool,
        varena_device: Option<&'static strassen::alloc::Device>,
        runtime: CudaBlockGraphRuntime,
    }

    impl Drop for QwenImage2GpuRunner {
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

    impl QwenImage2GpuRunner {
        /// Construct a live GPU runner from either a `tensorfs` checkpoint (`config.store_path`)
        /// or deterministic synthetic BF16 weights (`config.synthetic == true`).
        pub fn build(config: &Qwen2BenchConfig) -> Result<Self> {
            let (rows, cols) = validate_canvas_dimensions(config.width, config.height)?;
            if !config.synthetic && config.store_path.is_none() {
                return Err(QwenImage2Error::Config(
                    "specify either `--store <CHECKPOINT>` or `--synthetic` for `bench-qwen2`"
                        .into(),
                ));
            }
            let img_tokens = (rows as usize) * (cols as usize);

            // 1. Load precompiled sidecar & probe SM compute capability early so `--lane auto`
            //    respects B200/B300 (dense tcgen05 BF16) vs RTX 4090/5090 (`int8.convrot`).
            let init_t0 = Instant::now();
            let ops = StrassenKernelOps::load(&config.sidecar_path)?;
            let sidecar_has_int8 = ops.has_int8_convrot();
            if config.weight_lane == BenchWeightLane::Int8 && !sidecar_has_int8 {
                return Err(QwenImage2Error::Config(
                    "--lane int8 requested, but the loaded sidecar does not export cozy_int8_* symbols; rebuild build_sidecar.sh with --cozy-runtime-dir and --cutlass-dir"
                        .into(),
                ));
            }
            let probed_sm_code = CudaBlockGraphRuntime::query_device_sm_code(config.device)?;
            let allow_int8 = config
                .weight_lane
                .resolve_allow_int8(probed_sm_code, sidecar_has_int8);
            let mut process_init_ms = init_t0.elapsed().as_secs_f64() * 1000.0;

            // 2. Resolve Qwen-Image 2.1 architecture & checkpoint header (`disk_load_ms`).
            let disk_t0 = Instant::now();
            let (checkpoint, model, resolved) = if let Some(ref store_path) = config.store_path {
                let ck = Arc::new(
                    Checkpoint::folder(store_path, None).map_err(strassen::Error::from)?,
                );
                let tf = ck
                    .component("transformer")
                    .map_err(strassen::Error::from)?;
                let model = QwenImage2Model::from_component(tf)?;
                let resolved = CheckpointResolver::resolve(ck.header(), &model)?
                    .repack_for_execution(allow_int8);
                (Some(ck), model, resolved)
            } else {
                let model = QwenImage2Model::base_21();
                let resolved = if config.weight_lane == BenchWeightLane::Int8 {
                    CheckpointResolver::synthetic_int8_convrot(&model)?
                } else {
                    CheckpointResolver::synthetic_bf16(&model)?
                };
                (None, model, resolved)
            };
            let mut disk_load_ms = if checkpoint.is_some() {
                disk_t0.elapsed().as_secs_f64() * 1000.0
            } else {
                0.0
            };

            // Load parity inputs (if provided) so we know exact `txt_tokens` before allocating scratch.
            let parity_inputs = if let Some(ref input_dir) = config.load_inputs {
                Some(load_parity_inputs(
                    input_dir,
                    img_tokens,
                    model.config.packed_in_channels() as usize,
                    model.config.context_in_dim as usize,
                    config.text_tokens.max(1) as usize,
                )?)
            } else {
                None
            };
            let txt_tokens = parity_inputs
                .as_ref()
                .map_or(config.text_tokens.max(1) as usize, |p| p.txt_tokens);
            let block_count = resolved.blocks.len();
            let weight_lane = resolved.dominant_lane;
            let enable_int8_scratch = weight_lane == QuantLane::Int8ConvRot && sidecar_has_int8;

            // 3. Process / CUDA / cuBLASLt / varena init (`process_init_ms`).
            let cuda_t0 = Instant::now();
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

            let runtime = CudaBlockGraphRuntime::new_on_device(config.device, block_count)?;
            let sm_code = runtime.sm_code()?;
            let sm_count = runtime.sm_count()?;
            let cublas = CublasLt::load()?;

            let cudnn_avail = ops.cudnn_sdpa_available();
            let mut attn_backend = config.attn_backend.resolve(sm_code, cudnn_avail);
            if attn_backend == AttnBackend::Cudnn {
                let d = model.config.hidden_dim() as i64;
                let heads = model.config.num_attention_heads as i32;
                let head_dim = model.config.attention_head_dim as i32;
                let s_total = (img_tokens + txt_tokens) as i32;
                if ops
                    .cudnn_sdpa_prepare(
                        1,
                        heads,
                        img_tokens as i32,
                        s_total,
                        head_dim,
                        d,
                        d,
                        d,
                        d,
                    )
                    .is_err()
                {
                    attn_backend = AttnBackend::Fa2;
                }
            }
            process_init_ms += cuda_t0.elapsed().as_secs_f64() * 1000.0;

            // 4. Bind weights + allocate scratch + upload RoPE & initial tensors (`initial_upload_ms`).
            let upload_t0 = Instant::now();
            let set_name = model.variant_name();
            let mut disk_bytes_read = 0u64;
            let scratch = Qwen2Scratch::allocate(
                &runtime,
                &model.config,
                img_tokens,
                txt_tokens,
                enable_int8_scratch,
            )?;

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
                        disk_load_ms += pack_t0.elapsed().as_secs_f64() * 1000.0;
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
                    let pinned = match &checkpoint {
                        Some(ck) => {
                            let (reg, dbytes, _h2d) = BoundBlockRegion::from_checkpoint_standalone(
                                &runtime,
                                ck,
                                &resolved.component,
                                resolved.pinned.clone(),
                            )?;
                            disk_bytes_read = disk_bytes_read.saturating_add(dbytes);
                            reg
                        }
                        None => {
                            let (reg, _h2d) = BoundBlockRegion::from_synthetic_standalone(
                                &runtime,
                                resolved.pinned.clone(),
                                config.seed,
                            )?;
                            reg
                        }
                    };
                    let mut blocks = Vec::with_capacity(block_count);
                    for (i, layout) in resolved.blocks.iter().enumerate() {
                        let b = match &checkpoint {
                            Some(ck) => {
                                let (reg, dbytes, _h2d) =
                                    BoundBlockRegion::from_checkpoint_standalone(
                                        &runtime,
                                        ck,
                                        &resolved.component,
                                        layout.clone(),
                                    )?;
                                disk_bytes_read = disk_bytes_read.saturating_add(dbytes);
                                reg
                            }
                            None => {
                                let (reg, _h2d) = BoundBlockRegion::from_synthetic_standalone(
                                    &runtime,
                                    layout.clone(),
                                    config.seed.wrapping_add((i as u64 + 1) * 1009),
                                )?;
                                reg
                            }
                        };
                        blocks.push(b);
                    }
                    (pinned, blocks, None, None, false)
                };

            let kv_spec =
                PrefixKvCacheSpec::for_config(&model.config, txt_tokens, config.vram_limit_bytes);
            let kv_cache = LayerKvStore::allocate(&runtime, &kv_spec)?;

            // Build & upload exact interleaved 3-axis M-RoPE tables (`[txt_tokens + img_tokens, 64]`).
            let (_meta, cos_host, sin_host) =
                build_t2i_layout_and_rope(txt_tokens, rows, cols, model.config.axes_dims_rope)?;
            upload_f32_slice(&scratch.cos_table, &cos_host, runtime.copy_stream_handle())?;
            upload_f32_slice(&scratch.sin_table, &sin_host, runtime.copy_stream_handle())?;

            // Upload initial latent `x` and prepare host text embeddings.
            let (latent_bytes, text_embeds_host_bf16, sigmas_override) =
                if let Some(p) = parity_inputs {
                    (p.latents_bf16, p.prompt_embeds_bf16, p.sigmas_override)
                } else {
                    let lat = deterministic_bf16_vec(
                        config.seed ^ 0x5157_454e_3200_0001,
                        img_tokens * (model.config.packed_in_channels() as usize),
                        0.5,
                    );
                    let txt = deterministic_bf16_vec(
                        config.seed ^ 0x5157_454e_3200_0002,
                        txt_tokens * (model.config.context_in_dim as usize),
                        0.1,
                    );
                    (lat, txt, None)
                };
            scratch
                .latent_x
                .upload_sync(&latent_bytes, runtime.copy_stream_handle())?;

            let initial_upload_ms = upload_t0.elapsed().as_secs_f64() * 1000.0;

            Ok(Self {
                model,
                scratch,
                kv_cache,
                kv_spec,
                varena_plan,
                blocks,
                pinned,
                varena_upload,
                cublas,
                ops,
                text_embeds_host_bf16,
                sigmas_override,
                width: config.width,
                height: config.height,
                img_tokens,
                txt_tokens,
                sm_count,
                weight_lane,
                attn_backend,
                strict_single_slot,
                weight_bytes: resolved.total_stored_bytes,
                process_init_ms,
                disk_load_ms,
                disk_bytes_read,
                initial_upload_ms,
                synthetic: checkpoint.is_none(),
                use_varena: varena_device.is_some(),
                use_graphs: config.use_graphs,
                varena_device,
                runtime,
            })
        }

        /// Run the full Qwen-Image 2.1 denoising loop (Step 0 `extract` + Steps `1..N-1` `cached`
        /// with per-block `CUgraphExec` and `varena` VMM streaming) and return full JSON telemetry.
        pub fn run_benchmark(&mut self, config: &Qwen2BenchConfig) -> Result<Qwen2BenchReport> {
            let sigmas = if let Some(ref custom) = self.sigmas_override {
                custom.clone()
            } else if config.turbo {
                QWEN2_FUN_ACC_SIGMAS.to_vec()
            } else {
                build_qwen2_schedule(
                    &QwenImage2SchedulerConfig::base_21(),
                    config.steps.max(1),
                    self.img_tokens,
                )
            };

            let sm_code = self.runtime.sm_code()?;
            let num_blocks = self.blocks.len();
            let mut per_step_ms = Vec::with_capacity(sigmas.len().saturating_sub(1));
            let mut h2d_bytes_per_step = Vec::with_capacity(sigmas.len().saturating_sub(1));
            let mut graph_capture_ms = 0.0_f64;
            let mut prefetch_stall_ms = 0.0_f64;
            let mut block_replay_sum_ms = 0.0_f64;
            let mut block_replay_count = 0usize;
            let mut peak_vram_bytes = 0u64;
            let mut total_vram_bytes = 0u64;

            let mut block_events = Vec::with_capacity(num_blocks);
            for _ in 0..num_blocks {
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

            let mut prev_filled_bytes = self.varena_filled_bytes();
            let denoise_start = Instant::now();

            for (step_idx, win) in sigmas.windows(2).enumerate() {
                let sigma_now = win[0];
                let sigma_next = win[1];
                let t_model = qwen2_model_timestep(sigma_now);
                let dt = (sigma_next - sigma_now) as f32;
                let step_t0 = Instant::now();
                let is_extract = step_idx == 0;
                let measure_block = step_idx > 0 || sigmas.len() == 2;
                let sample_per_block_vram = step_idx <= 1;

                // 1. Step prefix: `time_text_embed([t, 0.0])`, shared `modulation` (+ exact `tanh`
                //    on gates), `norm_out` scale, `txt_in` (Step 0 only), and `img_in`.
                let stall_prefix = self.run_step_prefix(t_model, is_extract)?;
                prefetch_stall_ms += stall_prefix;

                // 2. All 32 transformer blocks.
                if is_extract {
                    // Step 0 (`extract`): full `[prefix; target]` sequence with exact causal text
                    // attention + GPU WMMA Flash SDPA on target tokens + prefix K/V cache extraction.
                    for (block_idx, (ev_start, ev_end)) in block_events.iter().enumerate() {
                        let compute_stream = self.runtime.compute_stream_handle();
                        let pin_t0 = Instant::now();
                        let _pin = self.blocks[block_idx].acquire_pin(compute_stream)?;
                        prefetch_stall_ms += pin_t0.elapsed().as_secs_f64() * 1000.0;

                        if measure_block {
                            ev_start.record(compute_stream)?;
                        }
                        self.run_extract_block(block_idx)?;
                        if measure_block {
                            ev_end.record(compute_stream)?;
                        }

                        if sample_per_block_vram
                            && let Ok((free, total)) = self.runtime.mem_info()
                        {
                            total_vram_bytes = total as u64;
                            let used = total.saturating_sub(free) as u64;
                            if used > peak_vram_bytes {
                                peak_vram_bytes = used;
                            }
                        }
                    }
                } else {
                    // Steps `1..N-1` (`cached`): target-only pass with per-block `CUgraphExec`!
                    for (block_idx, (ev_start, ev_end)) in block_events.iter().enumerate() {
                        let compute_stream = self.runtime.compute_stream_handle();
                        let pin_t0 = Instant::now();
                        let _pin = self.blocks[block_idx].acquire_pin(compute_stream)?;
                        prefetch_stall_ms += pin_t0.elapsed().as_secs_f64() * 1000.0;

                        // Stage layer `block_idx`'s cached prefix K/V into fixed-VA `work_buf`.
                        self.stage_prefix_kv(block_idx)?;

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
                                let img_tokens = self.img_tokens;
                                let prefix_len = self.txt_tokens;
                                let sm_count = self.sm_count;
                                let attn_backend = self.attn_backend;
                                self.runtime.capture_block_graph(block_idx, || {
                                    record_cached_block(
                                        block_idx,
                                        cfg,
                                        block,
                                        scratch,
                                        cublas,
                                        ops,
                                        img_tokens,
                                        prefix_len,
                                        sm_count,
                                        attn_backend,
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
                            record_cached_block(
                                block_idx,
                                &self.model.config,
                                &self.blocks[block_idx],
                                &self.scratch,
                                &self.cublas,
                                &self.ops,
                                self.img_tokens,
                                self.txt_tokens,
                                self.sm_count,
                                self.attn_backend,
                                compute_stream,
                            )?;
                            if measure_block {
                                ev_end.record(compute_stream)?;
                            }
                        }

                        if sample_per_block_vram
                            && let Ok((free, total)) = self.runtime.mem_info()
                        {
                            total_vram_bytes = total as u64;
                            let used = total.saturating_sub(free) as u64;
                            if used > peak_vram_bytes {
                                peak_vram_bytes = used;
                            }
                        }
                    }
                }

                // 3. Final head (`norm_out` scale-only LayerNorm + `proj_out`) + Euler step.
                let target_offset_tokens = if is_extract { self.txt_tokens } else { 0 };
                self.run_suffix_and_euler(dt, target_offset_tokens)?;
                self.runtime.sync_compute()?;
                per_step_ms.push(step_t0.elapsed().as_secs_f64() * 1000.0);

                // Activate async `Fill::into_async` + `strassen::alloc::plan::Plan` lookahead once step 1
                // has captured all cached-mode block graphs (avoiding capture races on H200/B200).
                if step_idx == 1 && self.use_graphs {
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

                // Track per-step H2D bytes moved (`varena` filled_bytes delta + host KV staging).
                let cur_filled = self.varena_filled_bytes();
                let varena_delta = cur_filled.saturating_sub(prev_filled_bytes);
                prev_filled_bytes = cur_filled;
                let host_kv_step_bytes = if !is_extract && !self.kv_cache.is_gpu() {
                    self.kv_spec.total_bytes
                } else {
                    0
                };
                h2d_bytes_per_step.push(varena_delta.saturating_add(host_kv_step_bytes));

                if measure_block {
                    for (ev_s, ev_e) in &block_events {
                        let ms = f64::from(ev_e.elapsed_ms_since(ev_s)?);
                        block_replay_sum_ms += ms;
                        block_replay_count += 1;
                    }
                }
                if let Ok((free, total)) = self.runtime.mem_info() {
                    total_vram_bytes = total as u64;
                    let used = total.saturating_sub(free) as u64;
                    if used > peak_vram_bytes {
                        peak_vram_bytes = used;
                    }
                }
            }

            let total_denoise_ms = denoise_start.elapsed().as_secs_f64() * 1000.0;
            let step0_ms = per_step_ms.first().copied().unwrap_or(0.0);
            let steady_step_ms = if per_step_ms.len() > 2 {
                // Steps 2..N-1 are pure steady-state graph replays (step 0 = extract, step 1 = capture).
                let tail = &per_step_ms[2..];
                tail.iter().sum::<f64>() / (tail.len() as f64)
            } else if per_step_ms.len() == 2 {
                per_step_ms[1]
            } else {
                step0_ms
            };
            let mean_block_ms = if block_replay_count > 0 {
                block_replay_sum_ms / (block_replay_count as f64)
            } else {
                0.0
            };

            // Download final denoised latent for stats & optional parity dump.
            let mut raw_latent = vec![0u8; self.scratch.latent_x.bytes()];
            self.scratch
                .latent_x
                .download_sync(&mut raw_latent, self.runtime.compute_stream_handle())?;
            let (f32_values, latent_stats) = summarize_qwen2_latent(&raw_latent);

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

            let (varena_filled_total, evictions) = if let Some(vdev) = self.varena_device {
                match vdev.stats() {
                    Ok(st) => (st.filled_bytes, st.evictions),
                    Err(_) => (0, 0),
                }
            } else {
                (self.weight_bytes, 0)
            };
            let extra_kv_h2d: u64 = if !self.kv_cache.is_gpu() {
                self.kv_spec
                    .total_bytes
                    .saturating_mul(per_step_ms.len().saturating_sub(1) as u64)
            } else {
                0
            };
            let h2d_bytes_moved = varena_filled_total.saturating_add(extra_kv_h2d);
            let disk_time_s = if self.use_varena {
                (self.disk_load_ms + prefetch_stall_ms) / 1000.0
            } else {
                (self.disk_load_ms + self.initial_upload_ms) / 1000.0
            };
            let disk_gbps = if self.disk_bytes_read > 0 && disk_time_s > 0.0 {
                (self.disk_bytes_read as f64 / 1e9) / disk_time_s
            } else {
                0.0
            };
            let gib = 1024.0 * 1024.0 * 1024.0;

            let weight_lane_str = self
                .weight_lane
                .scheme_name()
                .unwrap_or("bf16")
                .to_owned();

            Ok(Qwen2BenchReport {
                model: self.model.variant_name(),
                sm_code,
                weight_lane: weight_lane_str,
                attn_backend: self.attn_backend.as_str().to_owned(),
                synthetic_weights: self.synthetic,
                use_varena: self.use_varena,
                use_graphs: self.use_graphs,
                width: self.width,
                height: self.height,
                img_tokens: self.img_tokens,
                txt_tokens: self.txt_tokens,
                steps: per_step_ms.len(),
                turbo: config.turbo,
                blocks: num_blocks,
                weight_bytes: self.weight_bytes,
                activation_bytes: self.scratch.total_bytes() + self.kv_cache.gpu_bytes(),
                kv_cache_bytes: self.kv_spec.total_bytes,
                kv_cache_on_gpu: self.kv_cache.is_gpu(),
                process_init_ms: self.process_init_ms,
                disk_load_ms: self.disk_load_ms,
                disk_bytes_read: self.disk_bytes_read,
                disk_gbps,
                initial_upload_ms: self.initial_upload_ms,
                graph_capture_ms,
                per_step_ms,
                step0_ms,
                steady_step_ms,
                mean_block_ms,
                total_denoise_ms,
                h2d_bytes_moved,
                h2d_bytes_per_step,
                evictions,
                prefetch_stall_ms,
                peak_vram_bytes,
                peak_vram_gib: peak_vram_bytes as f64 / gib,
                total_vram_bytes,
                peak_host_rss_bytes: read_peak_host_rss_bytes(),
                non_finite_count: latent_stats.non_finite,
                latent_l2_norm: latent_stats.l2_norm,
                latent_stats,
                dumped_latent_path,
            })
        }

        fn varena_filled_bytes(&self) -> u64 {
            self.varena_device
                .and_then(|d| d.stats().ok())
                .map_or(0, |s| s.filled_bytes)
        }

        /// Step prefix: `time_text_embed([t, 0.0])`, shared `modulation` (+ exact `tanh` on gate
        /// slices), `norm_out` scale, `txt_in` (Step 0 only), and `img_in`.
        fn run_step_prefix(&self, timestep: f32, is_extract: bool) -> Result<f64> {
            let stream = self.runtime.compute_stream_handle();
            let pin_t0 = Instant::now();
            let _pin = self.pinned.acquire_pin(stream)?;
            let stall_ms = pin_t0.elapsed().as_secs_f64() * 1000.0;

            let cfg = &self.model.config;
            let d = cfg.hidden_dim() as usize;
            let t_dim = cfg.timestep_embed_dim as usize;

            // 1. Sinusoidal `[t_target, 0.0]` -> `time_text_embed` MLP (`linear_1 -> silu -> linear_2`).
            let t_sin_bytes = timestep_sinusoidal_bf16(&[timestep, 0.0], t_dim);
            self.scratch.t_sin.upload_sync(&t_sin_bytes, stream)?;

            let w_t1 = self
                .pinned
                .tensor_va("time_text_embed.timestep_embedder.linear_1.weight")?;
            let w_t2 = self
                .pinned
                .tensor_va("time_text_embed.timestep_embedder.linear_2.weight")?;
            self.cublas.linear_bf16(
                self.scratch.t_sin.ptr(),
                w_t1,
                self.scratch.temb.ptr(),
                2,
                d,
                t_dim,
                &self.scratch.cublas_ws,
                stream,
            )?;
            self.ops.silu_bf16(
                self.scratch.temb.ptr(),
                self.scratch.temb_silu.ptr(),
                (2 * d) as i64,
                stream,
            )?;
            self.cublas.linear_bf16(
                self.scratch.temb_silu.ptr(),
                w_t2,
                self.scratch.temb.ptr(),
                2,
                d,
                d,
                &self.scratch.cublas_ws,
                stream,
            )?;

            // 2. Shared modulation (`silu(temb) @ modulation.1^T` -> `[2, 4*D]`) + `norm_out.linear`.
            self.ops.silu_bf16(
                self.scratch.temb.ptr(),
                self.scratch.temb_silu.ptr(),
                (2 * d) as i64,
                stream,
            )?;
            let w_mod = self.pinned.tensor_va("modulation.1.weight")?;
            self.cublas.linear_bf16(
                self.scratch.temb_silu.ptr(),
                w_mod,
                self.scratch.mod_buf.ptr(),
                2,
                4 * d,
                d,
                &self.scratch.cublas_ws,
                stream,
            )?;
            let w_norm_out = self.pinned.tensor_va("norm_out.linear.weight")?;
            self.cublas.linear_bf16(
                self.scratch.temb_silu.ptr(),
                w_norm_out,
                self.scratch.norm_out_scale.ptr(),
                2,
                d,
                d,
                &self.scratch.cublas_ws,
                stream,
            )?;

            // Apply exact `tanh` to `gate1` (chunk 1) and `gate2` (chunk 3) on both modulation
            // rows (64 KiB total, once per step -> every block graph reuses `strassen_gated_residual_bf16`).
            let mod_bytes_len = self.scratch.mod_buf.bytes();
            let mut mod_host = vec![0u8; mod_bytes_len];
            self.scratch.mod_buf.download_sync(&mut mod_host, stream)?;
            let row_bytes = 4 * d * 2;
            let chunk_bytes = d * 2;
            for row in 0..2 {
                let base = row * row_bytes;
                tanh_bf16_inplace(&mut mod_host[base + chunk_bytes..base + 2 * chunk_bytes]);
                tanh_bf16_inplace(&mut mod_host[base + 3 * chunk_bytes..base + 4 * chunk_bytes]);
            }
            self.scratch.mod_buf.upload_sync(&mod_host, stream)?;

            // 3. Input projections:
            //    - Step 0 (`extract`): `txt_in` -> `hidden[0..prefix_len]`, `img_in` -> `hidden[prefix_len..S]`.
            //    - Steps `1..N-1` (`cached`): `img_in` -> `hidden[0..img_tokens]`.
            if is_extract {
                // Exact `QwenImage21TextProjection`: ZeroCenterRMSNorm -> in_layer -> GELU(tanh) -> out_layer.
                let w_txt_norm = self.pinned.tensor_va("txt_in.text_norm.weight")?;
                let txt_c = cfg.context_in_dim as usize;
                let w_norm_bytes = txt_c * 2;
                self.runtime
                    .dtod_on_compute(self.scratch.prefix_io.ptr(), w_txt_norm, w_norm_bytes)?;
                let mut norm_w_host = vec![0u8; w_norm_bytes];
                self.scratch.prefix_io.download_sync(&mut norm_w_host, stream)?;

                let normed_txt = zero_center_rms_norm_bf16(
                    &self.text_embeds_host_bf16,
                    &norm_w_host,
                    self.txt_tokens,
                    txt_c,
                    cfg.eps,
                );
                self.scratch.norm_buf.upload_sync(&normed_txt, stream)?;

                let w_txt_in = self.pinned.tensor_va("txt_in.in_layer.weight")?;
                self.cublas.linear_bf16(
                    self.scratch.norm_buf.ptr(),
                    w_txt_in,
                    self.scratch.prefix_io.ptr(),
                    self.txt_tokens,
                    d,
                    txt_c,
                    &self.scratch.cublas_ws,
                    stream,
                )?;
                let mut gelu_host = vec![0u8; self.txt_tokens * d * 2];
                self.scratch.prefix_io.download_sync(&mut gelu_host, stream)?;
                gelu_tanh_bf16(&mut gelu_host);
                self.scratch.norm_buf.upload_sync(&gelu_host, stream)?;

                let w_txt_out = self.pinned.tensor_va("txt_in.out_layer.weight")?;
                self.cublas.linear_bf16(
                    self.scratch.norm_buf.ptr(),
                    w_txt_out,
                    self.scratch.hidden.ptr(),
                    self.txt_tokens,
                    d,
                    d,
                    &self.scratch.cublas_ws,
                    stream,
                )?;
            }

            let w_img_in = self.pinned.tensor_va("img_in.weight")?;
            let img_dst = if is_extract {
                self.scratch.hidden.ptr_at(self.txt_tokens * d * 2)?
            } else {
                self.scratch.hidden.ptr()
            };
            self.cublas.linear_bf16(
                self.scratch.latent_x.ptr(),
                w_img_in,
                img_dst,
                self.img_tokens,
                d,
                cfg.packed_in_channels() as usize,
                &self.scratch.cublas_ws,
                stream,
            )?;

            Ok(stall_ms)
        }

        /// Step 0 (`extract`) execution of `transformer_blocks.{idx}` over `[prefix; target]`
        /// with exact split-row `causal_condition` modulation, causal prefix SDPA, GPU WMMA Flash
        /// SDPA on target tokens, and prefix K/V cache extraction.
        fn run_extract_block(&mut self, idx: usize) -> Result<()> {
            let stream = self.runtime.compute_stream_handle();
            let block = &self.blocks[idx];
            let cfg = &self.model.config;
            let d = cfg.hidden_dim() as usize;
            let ff = cfg.mlp_hidden_dim() as usize;
            let heads = cfg.num_attention_heads as i32;
            let head_dim = cfg.attention_head_dim as i32;
            let p_len = self.txt_tokens;
            let img_len = self.img_tokens;
            let s = p_len + img_len;
            let p = format!("transformer_blocks.{idx}");

            let d_bytes = (d * 2) as u64;
            let row_mod_bytes = 4 * d_bytes;
            let prefix_bytes = (p_len * d * 2) as u64;
            let sd_bytes = (s * d * 2) as u64;

            // Row 0 = target (t_0), Row 1 = prefix (t = 0).
            let mod_row0 = self.scratch.mod_buf.ptr();
            let mod_row1 = mod_row0 + row_mod_bytes;
            let scale1_t = mod_row0;
            let gate1_t = mod_row0 + d_bytes;
            let scale2_t = mod_row0 + 2 * d_bytes;
            let gate2_t = mod_row0 + 3 * d_bytes;

            let scale1_p = mod_row1;
            let gate1_p = mod_row1 + d_bytes;
            let scale2_p = mod_row1 + 2 * d_bytes;
            let gate2_p = mod_row1 + 3 * d_bytes;

            let h_prefix = self.scratch.hidden.ptr();
            let h_target = h_prefix + prefix_bytes;
            let n_prefix = self.scratch.norm_buf.ptr();
            let n_target = n_prefix + prefix_bytes;

            // 1. img_norm1 * (1 + scale1): row 1 for prefix, row 0 for target (single-pass LayerNorm+AdaLN).
            self.ops.fused_adaln_layernorm_bf16(
                n_prefix,
                h_prefix,
                None,
                None,
                None,
                Some(scale1_p),
                p_len as i64,
                d as i32,
                0,
                cfg.eps,
                stream,
            )?;
            self.ops.fused_adaln_layernorm_bf16(
                n_target,
                h_target,
                None,
                None,
                None,
                Some(scale1_t),
                img_len as i64,
                d as i32,
                0,
                cfg.eps,
                stream,
            )?;

            // 2. Q, K, V GEMMs over full `S` tokens into `work_buf = [Q; K; V; AttnOut]`.
            let q_ptr = self.scratch.work_buf.ptr();
            let k_ptr = q_ptr + sd_bytes;
            let v_ptr = q_ptr + 2 * sd_bytes;
            let attn_ptr = q_ptr + 3 * sd_bytes;

            linear_block(
                block,
                &format!("{p}.attn.to_q.weight"),
                n_prefix,
                q_ptr,
                s,
                d,
                d,
                &self.scratch,
                &self.cublas,
                &self.ops,
                self.sm_count,
                stream,
            )?;
            linear_block(
                block,
                &format!("{p}.attn.to_k.weight"),
                n_prefix,
                k_ptr,
                s,
                d,
                d,
                &self.scratch,
                &self.cublas,
                &self.ops,
                self.sm_count,
                stream,
            )?;
            linear_block(
                block,
                &format!("{p}.attn.to_v.weight"),
                n_prefix,
                v_ptr,
                s,
                d,
                d,
                &self.scratch,
                &self.cublas,
                &self.ops,
                self.sm_count,
                stream,
            )?;

            // 3. Fused per-head Q/K RMSNorm + interleaved 3-axis M-RoPE on `[0..S]` (1 pass instead of 3).
            self.ops.fused_qk_rmsnorm_rope_bf16(
                q_ptr,
                Some(k_ptr),
                Some(block.tensor_va(&format!("{p}.attn.norm_q.weight"))?),
                Some(block.tensor_va(&format!("{p}.attn.norm_k.weight"))?),
                self.scratch.cos_table.ptr(),
                self.scratch.sin_table.ptr(),
                1,
                s as i32,
                heads,
                head_dim,
                head_dim,
                d as i64,
                d as i64,
                true, // Qwen-Image 2.1 M-RoPE is interleaved `(2p, 2p+1)`
                cfg.eps,
                stream,
            )?;

            // 4. Extract post-RoPE prefix K[0..p_len] and V[0..p_len] into per-layer KV-cache!
            let p_bytes_usize = p_len * d * 2;
            let mut q_pref_host = vec![0u8; p_bytes_usize];
            let mut k_pref_host = vec![0u8; p_bytes_usize];
            let mut v_pref_host = vec![0u8; p_bytes_usize];
            self.runtime
                .dtod_on_compute(self.scratch.prefix_io.ptr(), q_ptr, p_bytes_usize)?;
            self.scratch
                .prefix_io
                .download_sync(&mut q_pref_host, stream)?;
            self.runtime
                .dtod_on_compute(self.scratch.prefix_io.ptr(), k_ptr, p_bytes_usize)?;
            self.scratch
                .prefix_io
                .download_sync(&mut k_pref_host, stream)?;
            self.runtime
                .dtod_on_compute(self.scratch.prefix_io.ptr(), v_ptr, p_bytes_usize)?;
            self.scratch
                .prefix_io
                .download_sync(&mut v_pref_host, stream)?;

            match &mut self.kv_cache {
                LayerKvStore::Gpu { k, v } => {
                    self.runtime
                        .dtod_on_compute(k[idx].ptr(), k_ptr, p_bytes_usize)?;
                    self.runtime
                        .dtod_on_compute(v[idx].ptr(), v_ptr, p_bytes_usize)?;
                }
                LayerKvStore::Host { k, v } => {
                    k[idx].copy_from_slice(&k_pref_host);
                    v[idx].copy_from_slice(&v_pref_host);
                }
            }

            // 5a. Exact causal FP32 SDPA on text prefix `[0..p_len)` -> upload to `attn_ptr[0..p_len]`.
            let attn_pref_host = causal_sdpa_segment_bf16(
                &q_pref_host,
                &k_pref_host,
                &v_pref_host,
                0,
                p_len,
                heads as usize,
                head_dim as usize,
            );
            self.scratch
                .work_buf
                .upload_at_sync(3 * s * d * 2, &attn_pref_host, stream)?;

            // 5b. Full unmasked BF16 Flash SDPA (cuDNN 9 on sm_90/100/103 or PTX MMA FA2).
            let attn_scale = 1.0_f32 / (head_dim as f32).sqrt();
            dispatch_sdpa(
                &self.ops,
                self.attn_backend,
                q_ptr + prefix_bytes,
                k_ptr,
                v_ptr,
                attn_ptr + prefix_bytes,
                1,
                heads,
                img_len as i32,
                s as i32,
                head_dim,
                d as i64,
                d as i64,
                d as i64,
                d as i64,
                attn_scale,
                stream,
            )?;

            // 6. Output projection `to_out.0` -> `norm_buf`, then `tanh(gate1)` gated residual.
            linear_block(
                block,
                &format!("{p}.attn.to_out.0.weight"),
                attn_ptr,
                n_prefix,
                s,
                d,
                d,
                &self.scratch,
                &self.cublas,
                &self.ops,
                self.sm_count,
                stream,
            )?;
            self.ops.fused_gate_residual_bf16(
                h_prefix,
                h_prefix,
                n_prefix,
                Some(gate1_p),
                p_len as i64,
                d as i32,
                0,
                stream,
            )?;
            self.ops.fused_gate_residual_bf16(
                h_target,
                h_target,
                n_target,
                Some(gate1_t),
                img_len as i64,
                d as i32,
                0,
                stream,
            )?;

            // 7. img_norm2 * (1 + scale2) -> SwiGLU (`gate_layer`, `proj`, `silu_mul`, `out`) -> residual.
            self.ops.fused_adaln_layernorm_bf16(
                n_prefix,
                h_prefix,
                None,
                None,
                None,
                Some(scale2_p),
                p_len as i64,
                d as i32,
                0,
                cfg.eps,
                stream,
            )?;
            self.ops.fused_adaln_layernorm_bf16(
                n_target,
                h_target,
                None,
                None,
                None,
                Some(scale2_t),
                img_len as i64,
                d as i32,
                0,
                cfg.eps,
                stream,
            )?;

            let mlp_gate_ptr = self.scratch.work_buf.ptr();
            let mlp_up_ptr = mlp_gate_ptr + (s * ff * 2) as u64;
            linear_block(
                block,
                &format!("{p}.img_mlp.gate_layer.weight"),
                n_prefix,
                mlp_gate_ptr,
                s,
                ff,
                d,
                &self.scratch,
                &self.cublas,
                &self.ops,
                self.sm_count,
                stream,
            )?;
            linear_block(
                block,
                &format!("{p}.img_mlp.proj.weight"),
                n_prefix,
                mlp_up_ptr,
                s,
                ff,
                d,
                &self.scratch,
                &self.cublas,
                &self.ops,
                self.sm_count,
                stream,
            )?;
            self.ops.silu_mul_bf16(
                mlp_gate_ptr,
                Some(mlp_up_ptr),
                mlp_gate_ptr,
                s as i64,
                ff as i32,
                ff as i64,
                ff as i64,
                true,
                stream,
            )?;
            linear_block(
                block,
                &format!("{p}.img_mlp.out.weight"),
                mlp_gate_ptr,
                n_prefix,
                s,
                d,
                ff,
                &self.scratch,
                &self.cublas,
                &self.ops,
                self.sm_count,
                stream,
            )?;
            self.ops.fused_gate_residual_bf16(
                h_prefix,
                h_prefix,
                n_prefix,
                Some(gate2_p),
                p_len as i64,
                d as i32,
                0,
                stream,
            )?;
            self.ops.fused_gate_residual_bf16(
                h_target,
                h_target,
                n_target,
                Some(gate2_t),
                img_len as i64,
                d as i32,
                0,
                stream,
            )?;
            Ok(())
        }

        /// Copy layer `idx`'s cached prefix K/V into fixed-VA `work_buf` slots right before
        /// launching `graph_block[idx]` in cached steps (`1..N-1`).
        fn stage_prefix_kv(&self, idx: usize) -> Result<()> {
            let d = self.model.config.hidden_dim() as usize;
            let s_q = self.img_tokens;
            let s_total = self.txt_tokens + s_q;
            let k_full_off = s_q * d * 2;
            let v_full_off = (s_q + s_total) * d * 2;
            let prefix_bytes = self.txt_tokens * d * 2;
            let stream = self.runtime.compute_stream_handle();

            match &self.kv_cache {
                LayerKvStore::Gpu { k, v } => {
                    let k_dst = self.scratch.work_buf.ptr_at(k_full_off)?;
                    let v_dst = self.scratch.work_buf.ptr_at(v_full_off)?;
                    self.runtime.dtod_on_compute(k_dst, k[idx].ptr(), prefix_bytes)?;
                    self.runtime.dtod_on_compute(v_dst, v[idx].ptr(), prefix_bytes)?;
                }
                LayerKvStore::Host { k, v } => {
                    self.scratch.work_buf.upload_at_sync(k_full_off, &k[idx], stream)?;
                    self.scratch.work_buf.upload_at_sync(v_full_off, &v[idx], stream)?;
                }
            }
            Ok(())
        }

        /// Final `norm_out` (scale-only LayerNorm) + `proj_out` + BF16 Euler update.
        fn run_suffix_and_euler(&self, dt: f32, target_offset_tokens: usize) -> Result<()> {
            let stream = self.runtime.compute_stream_handle();
            let _pin = self.pinned.acquire_pin(stream)?;
            let cfg = &self.model.config;
            let d = cfg.hidden_dim() as usize;

            let target_ptr = self.scratch.hidden.ptr_at(target_offset_tokens * d * 2)?;
            // `QwenImage21AdaLayerNormContinuous`: scale-only (row 0 = target), NO shift (`None`).
            let final_scale = self.scratch.norm_out_scale.ptr();
            self.ops.fused_adaln_layernorm_bf16(
                self.scratch.norm_buf.ptr(),
                target_ptr,
                None,
                None,
                None,
                Some(final_scale),
                self.img_tokens as i64,
                d as i32,
                0,
                cfg.eps,
                stream,
            )?;

            let w_proj_out = self.pinned.tensor_va("proj_out.weight")?;
            self.cublas.linear_bf16(
                self.scratch.norm_buf.ptr(),
                w_proj_out,
                self.scratch.pred_out.ptr(),
                self.img_tokens,
                cfg.packed_out_channels() as usize,
                d,
                &self.scratch.cublas_ws,
                stream,
            )?;

            let count = (self.img_tokens * (cfg.packed_in_channels() as usize)) as i64;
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

    /// Dispatch a Qwen-Image 2.1 block linear `Y[m, n] = X[m, k] @ W[n, k]^T` via either native
    /// `int8.convrot` (`cozy_int8_rotate_quantize` + `cozy_int8_mma_sync_gemm`) or `cuBLASLt` BF16.
    #[allow(clippy::too_many_arguments)]
    fn linear_block(
        block: &BoundBlockRegion,
        key: &str,
        x: CuDevicePtr,
        y: CuDevicePtr,
        m: usize,
        n: usize,
        k: usize,
        scratch: &Qwen2Scratch,
        cublas: &CublasLt,
        ops: &StrassenKernelOps,
        sm_count: i32,
        stream: StreamHandle,
    ) -> strassen::Result<()> {
        if block.tensor_lane(key) == Some(QuantLane::Int8ConvRot)
            && ops.has_int8_convrot()
            && k.is_multiple_of(256)
            && k <= 32768
            && let (Some(q_i8), Some(q_scales)) =
                (scratch.q_int8_buf.as_ref(), scratch.q_scales_buf.as_ref())
        {
            let w_i8 = block.tensor_va(key)?;
            let w_scale = block.tensor_part_va(key, "scale")?;
            ops.int8_rotate_quantize(
                x,
                q_i8.ptr(),
                q_scales.ptr(),
                m as i32,
                k as i32,
                None,
                stream,
            )?;
            return ops.int8_mma_sync_gemm(
                q_i8.ptr(),
                w_i8,
                q_scales.ptr(),
                w_scale,
                y,
                n as i64,
                m as i32,
                n as i32,
                k as i32,
                sm_count,
                &scratch.cublas_ws,
                stream,
            );
        }
        cublas.linear_bf16(
            x,
            block.tensor_va(key)?,
            y,
            m,
            n,
            k,
            &scratch.cublas_ws,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_sdpa(
        ops: &StrassenKernelOps,
        backend: AttnBackend,
        q: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        out: CuDevicePtr,
        batch: i32,
        heads: i32,
        seq_q: i32,
        seq_k: i32,
        head_dim: i32,
        q_stride: i64,
        k_stride: i64,
        v_stride: i64,
        o_stride: i64,
        scale: f32,
        stream: StreamHandle,
    ) -> strassen::Result<()> {
        match backend {
            AttnBackend::Auto | AttnBackend::Fa2 => ops.flash_sdpa_bf16(
                q, k, v, out, batch, heads, seq_q, seq_k, head_dim, q_stride, k_stride, v_stride,
                o_stride, scale, stream,
            ),
            AttnBackend::Cudnn => ops.cudnn_sdpa_bf16(
                q, k, v, out, batch, heads, seq_q, seq_k, head_dim, q_stride, k_stride, v_stride,
                o_stride, scale, stream,
            ),
            AttnBackend::Scalar => ops.flash_sdpa_bf16_scalar(
                q, k, v, out, batch, heads, seq_q, seq_k, head_dim, q_stride, k_stride, v_stride,
                o_stride, scale, stream,
            ),
        }
    }

    /// Record all 16 GPU operations for one cached-mode `QwenImage21TransformerBlock`
    /// (`transformer_blocks.{idx}`) onto `stream` — 100% capturable as one `CUgraphExec`!
    ///
    /// Layout inside `work_buf` during attention:
    /// - `[0 .. S_q*D]`                : `Q_target` (`[S_q, D]`)
    /// - `[S_q*D .. (S_q + S)*D]`      : `K_full = [K_prefix (staged) | K_target (written here)]`
    /// - `[(S_q + S)*D .. (S_q + 2S)*D]`: `V_full = [V_prefix (staged) | V_target (written here)]`
    /// - `[(S_q + 2S)*D .. (2S_q+2S)*D]`: `Attn_out` (`[S_q, D]`)
    ///
    /// Layout inside `work_buf` during SwiGLU MLP:
    /// - `[0 .. S_q*FF]`               : `mlp_gate` (overwritten in-place by `silu(gate) * up`)
    /// - `[S_q*FF .. 2*S_q*FF]`        : `mlp_up`
    #[allow(clippy::too_many_arguments)]
    fn record_cached_block(
        idx: usize,
        cfg: &QwenImage2Config,
        block: &BoundBlockRegion,
        scratch: &Qwen2Scratch,
        cublas: &CublasLt,
        ops: &StrassenKernelOps,
        img_tokens: usize,
        prefix_len: usize,
        sm_count: i32,
        attn_backend: AttnBackend,
        stream: StreamHandle,
    ) -> strassen::Result<()> {
        let p = format!("transformer_blocks.{idx}");
        let d = cfg.hidden_dim() as usize;
        let ff = cfg.mlp_hidden_dim() as usize;
        let heads = cfg.num_attention_heads as i32;
        let head_dim = cfg.attention_head_dim as i32;
        let half_head = (cfg.attention_head_dim / 2) as usize;
        let s_total = prefix_len + img_tokens;

        let d_bytes = (d * 2) as u64;
        let sq_d_bytes = (img_tokens * d * 2) as u64;
        let st_d_bytes = (s_total * d * 2) as u64;
        let pref_d_bytes = (prefix_len * d * 2) as u64;

        // Row 0 of `mod_buf`: target modulation `(scale1, tanh(gate1), scale2, tanh(gate2))`.
        let scale1: CuDevicePtr = scratch.mod_buf.ptr();
        let gate1: CuDevicePtr = scale1 + d_bytes;
        let scale2: CuDevicePtr = scale1 + 2 * d_bytes;
        let gate2: CuDevicePtr = scale1 + 3 * d_bytes;

        let h_ptr = scratch.hidden.ptr();
        let n_ptr = scratch.norm_buf.ptr();

        let q_ptr = scratch.work_buf.ptr();
        let k_full_ptr = q_ptr + sq_d_bytes;
        let v_full_ptr = k_full_ptr + st_d_bytes;
        let attn_ptr = v_full_ptr + st_d_bytes;
        let k_tgt_ptr = k_full_ptr + pref_d_bytes;
        let v_tgt_ptr = v_full_ptr + pref_d_bytes;

        // Target slice of the M-RoPE cos/sin tables starts at `prefix_len`.
        let rope_target_off = (prefix_len * half_head * 4) as u64;
        let cos_tgt = scratch.cos_table.ptr() + rope_target_off;
        let sin_tgt = scratch.sin_table.ptr() + rope_target_off;

        // 1. Single-pass img_norm1 * (1 + scale1)
        ops.fused_adaln_layernorm_bf16(
            n_ptr,
            h_ptr,
            None,
            None,
            None,
            Some(scale1),
            img_tokens as i64,
            d as i32,
            0,
            cfg.eps,
            stream,
        )?;
        // 2-4. Q, K_target, V_target projections (zero-copy append after cached prefix K/V!).
        linear_block(
            block,
            &format!("{p}.attn.to_q.weight"),
            n_ptr,
            q_ptr,
            img_tokens,
            d,
            d,
            scratch,
            cublas,
            ops,
            sm_count,
            stream,
        )?;
        linear_block(
            block,
            &format!("{p}.attn.to_k.weight"),
            n_ptr,
            k_tgt_ptr,
            img_tokens,
            d,
            d,
            scratch,
            cublas,
            ops,
            sm_count,
            stream,
        )?;
        linear_block(
            block,
            &format!("{p}.attn.to_v.weight"),
            n_ptr,
            v_tgt_ptr,
            img_tokens,
            d,
            d,
            scratch,
            cublas,
            ops,
            sm_count,
            stream,
        )?;
        // 5-7. Fused per-head Q/K RMSNorm + interleaved 3-axis M-RoPE on target Q & K (1 pass).
        ops.fused_qk_rmsnorm_rope_bf16(
            q_ptr,
            Some(k_tgt_ptr),
            Some(block.tensor_va(&format!("{p}.attn.norm_q.weight"))?),
            Some(block.tensor_va(&format!("{p}.attn.norm_k.weight"))?),
            cos_tgt,
            sin_tgt,
            1,
            img_tokens as i32,
            heads,
            head_dim,
            head_dim,
            d as i64,
            d as i64,
            true,
            cfg.eps,
            stream,
        )?;
        // 8. BF16 Flash SDPA over `[cached prefix; target]` (cuDNN 9 on sm_90/100/103 or FA2).
        let attn_scale = 1.0_f32 / (head_dim as f32).sqrt();
        dispatch_sdpa(
            ops,
            attn_backend,
            q_ptr,
            k_full_ptr,
            v_full_ptr,
            attn_ptr,
            1,
            heads,
            img_tokens as i32,
            s_total as i32,
            head_dim,
            d as i64,
            d as i64,
            d as i64,
            d as i64,
            attn_scale,
            stream,
        )?;
        // 9-10. `to_out.0` + `tanh(gate1)` gated residual.
        linear_block(
            block,
            &format!("{p}.attn.to_out.0.weight"),
            attn_ptr,
            n_ptr,
            img_tokens,
            d,
            d,
            scratch,
            cublas,
            ops,
            sm_count,
            stream,
        )?;
        ops.fused_gate_residual_bf16(
            h_ptr,
            h_ptr,
            n_ptr,
            Some(gate1),
            img_tokens as i64,
            d as i32,
            0,
            stream,
        )?;
        // 11. Single-pass img_norm2 * (1 + scale2)
        ops.fused_adaln_layernorm_bf16(
            n_ptr,
            h_ptr,
            None,
            None,
            None,
            Some(scale2),
            img_tokens as i64,
            d as i32,
            0,
            cfg.eps,
            stream,
        )?;
        // 12-15. SwiGLU `gate_layer`, `proj`, `silu(gate) * up` (in-place), `out`.
        let mlp_gate_ptr = scratch.work_buf.ptr();
        let mlp_up_ptr = mlp_gate_ptr + (img_tokens * ff * 2) as u64;
        linear_block(
            block,
            &format!("{p}.img_mlp.gate_layer.weight"),
            n_ptr,
            mlp_gate_ptr,
            img_tokens,
            ff,
            d,
            scratch,
            cublas,
            ops,
            sm_count,
            stream,
        )?;
        linear_block(
            block,
            &format!("{p}.img_mlp.proj.weight"),
            n_ptr,
            mlp_up_ptr,
            img_tokens,
            ff,
            d,
            scratch,
            cublas,
            ops,
            sm_count,
            stream,
        )?;
        ops.silu_mul_bf16(
            mlp_gate_ptr,
            Some(mlp_up_ptr),
            mlp_gate_ptr,
            img_tokens as i64,
            ff as i32,
            ff as i64,
            ff as i64,
            true,
            stream,
        )?;
        linear_block(
            block,
            &format!("{p}.img_mlp.out.weight"),
            mlp_gate_ptr,
            n_ptr,
            img_tokens,
            d,
            ff,
            scratch,
            cublas,
            ops,
            sm_count,
            stream,
        )?;
        // 16. Single-pass `tanh(gate2)` gated residual.
        ops.fused_gate_residual_bf16(
            h_ptr,
            h_ptr,
            n_ptr,
            Some(gate2),
            img_tokens as i64,
            d as i32,
            0,
            stream,
        )?;
        Ok(())
    }

    fn upload_f32_slice(buf: &DeviceBuf, data: &[f32], stream: StreamHandle) -> Result<()> {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        buf.upload_sync(&bytes, stream)?;
        Ok(())
    }

    fn deterministic_bf16_vec(seed: u64, count: usize, scale: f32) -> Vec<u8> {
        let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut out = Vec::with_capacity(count * 2);
        for _ in 0..count {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let x = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
            let u = ((x >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            out.extend_from_slice(&f32_to_bf16_bits(u * scale).to_le_bytes());
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_canvas_dimensions_enforces_multiple_of_32() {
        assert_eq!(validate_canvas_dimensions(1024, 1024).unwrap(), (64, 64));
        assert_eq!(validate_canvas_dimensions(2048, 2048).unwrap(), (128, 128));
        assert!(validate_canvas_dimensions(1008, 1024).is_err());
        assert!(validate_canvas_dimensions(0, 1024).is_err());
    }

    #[test]
    fn load_parity_inputs_handles_f32_and_bf16_and_sigmas() {
        let dir = std::env::temp_dir().join(format!(
            "qwen2_parity_input_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let img_tokens = 4usize;
        let in_c = 64usize;
        let txt_tokens = 3usize;
        let txt_c = 16usize;

        // Write f32 latents and bf16 prompt_embeds + sigmas.json.
        let mut lat_f32 = Vec::with_capacity(img_tokens * in_c * 4);
        for i in 0..(img_tokens * in_c) {
            lat_f32.extend_from_slice(&((i as f32) * 0.01).to_le_bytes());
        }
        fs::write(dir.join("latents.f32"), &lat_f32).unwrap();

        let mut txt_bf16 = Vec::with_capacity(txt_tokens * txt_c * 2);
        for i in 0..(txt_tokens * txt_c) {
            txt_bf16.extend_from_slice(&f32_to_bf16_bits((i as f32) * -0.02).to_le_bytes());
        }
        fs::write(dir.join("prompt_embeds.bf16"), &txt_bf16).unwrap();
        fs::write(dir.join("sigmas.json"), b"[1.0, 0.5, 0.0]").unwrap();

        let loaded = load_parity_inputs(&dir, img_tokens, in_c, txt_c, 8).unwrap();
        assert_eq!(loaded.latents_bf16.len(), img_tokens * in_c * 2);
        assert_eq!(loaded.txt_tokens, txt_tokens);
        assert_eq!(loaded.prompt_embeds_bf16, txt_bf16);
        assert_eq!(loaded.sigmas_override.as_deref(), Some(&[1.0, 0.5, 0.0][..]));

        let _ = fs::remove_dir_all(&dir);
    }
}
