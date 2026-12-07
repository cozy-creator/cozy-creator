//! Real end-to-end FLUX.2 DiT GPU execution engine (`xs-232` Slice 2).
//!
//! Runs the full `Flux2Transformer2DModel` (`[dev]`, `[klein] 9B`, `[klein] 4B`) directly from
//! `tensorfs` `cozytensors` checkpoints (or deterministic synthetic BF16 weights for pure GPU
//! block/step benchmarking) over `varena` VMM stable virtual addresses (or standalone `DeviceBuf`),
//! using `cuBLASLt` BF16 GEMMs + `libember_kernels_sm{arch}.so` fused CUDA kernels + explicit
//! per-block `CUgraphExec` capture/replay (`cuGraphLaunch`).
//!
//! Zero Python, zero PyTorch, zero `unsafe` in this module (all FFI stays in `cuda_ffi`).

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::models::flux2::{
    FLUX2_ROPE_AXES_DIMS, FLUX2_ROPE_THETA, Flux2Config, grid_position_ids, text_position_ids,
};
use crate::scheduler::{bf16_bits_to_f32, f32_to_bf16_bits};
use crate::{Error, Result};

/// Attention kernel backend selector for `--bench-flux2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AttnBackend {
    /// Automatic per-SM selection: cuDNN 9 Flash SDPA on `sm_90`/`sm_100`/`sm_103` when
    /// available (WGMMA FA3 on H200, `tcgen05` UMMA on B200/B300), and portable PTX MMA
    /// FlashAttention-2 (`fa2`) on `sm_80`/`sm_86`/`sm_89`/`sm_120`.
    #[default]
    Auto,
    /// High-occupancy SM80+ PTX MMA FlashAttention-2 (`ember_flash_sdpa_bf16`).
    Fa2,
    /// Runtime-loaded cuDNN 9 Flash SDPA (`ember_cudnn_sdpa_bf16`, falls back to `fa2` if unavailable).
    Cudnn,
    /// Exact FP32 online-softmax scalar reference (`ember_flash_sdpa_bf16_scalar`).
    Scalar,
}

impl AttnBackend {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "fa2" | "mma" | "flash" => Ok(Self::Fa2),
            "cudnn" | "cudnn9" => Ok(Self::Cudnn),
            "scalar" | "ref" => Ok(Self::Scalar),
            other => Err(Error::Config(format!(
                "unknown --attn-backend {other:?}; expected auto|fa2|cudnn|scalar"
            ))),
        }
    }

    /// Resolve `Auto` / `Cudnn` to the concrete kernel backend for `(sm_code, cudnn_available)`.
    pub fn resolve(self, sm_code: u32, cudnn_available: bool) -> Self {
        match self {
            Self::Auto => {
                let prefers_cudnn = ember_kernels::SmArch::from_sm_code(sm_code)
                    .is_some_and(ember_kernels::SmArch::prefers_cudnn_sdpa);
                if prefers_cudnn && cudnn_available {
                    Self::Cudnn
                } else {
                    Self::Fa2
                }
            }
            Self::Cudnn => {
                if cudnn_available {
                    Self::Cudnn
                } else {
                    Self::Fa2
                }
            }
            Self::Fa2 => Self::Fa2,
            Self::Scalar => Self::Scalar,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Fa2 => "fa2",
            Self::Cudnn => "cudnn",
            Self::Scalar => "scalar",
        }
    }
}

/// Weight quantization lane selector for `--bench-flux2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BenchWeightLane {
    /// Architecture-aware default: native `int8.convrot` on `sm_80`/`sm_86`/`sm_89`/`sm_90`/`sm_120`
    /// when checkpoint & sidecar support it; dense BF16 on `sm_100`/`sm_103` (`tcgen05` UMMA)
    /// where legacy SM80 `int8.convrot` is slower than dense BF16.
    #[default]
    Auto,
    /// Dense BF16 weights (`cuBLASLt` BF16 Tensor Cores).
    Bf16,
    /// Native `int8.convrot` weights (`cozy_int8_rotate_quantize` + `cozy_int8_mma_sync_gemm`).
    Int8,
}

impl BenchWeightLane {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "bf16" => Ok(Self::Bf16),
            "int8" | "int8.convrot" | "int8-convrot" => Ok(Self::Int8),
            other => Err(Error::Config(format!(
                "unknown --lane {other:?}; expected auto|bf16|int8"
            ))),
        }
    }

    /// Whether `int8.convrot` execution should be enabled for `(sm_code, sidecar_has_int8)`.
    pub fn resolve_allow_int8(self, sm_code: u32, sidecar_has_int8: bool) -> bool {
        match self {
            Self::Bf16 => false,
            Self::Int8 => sidecar_has_int8,
            Self::Auto => {
                let arch_prefers_int8 = ember_kernels::SmArch::from_sm_code(sm_code)
                    .is_none_or(ember_kernels::SmArch::prefers_sm80_int8_convrot);
                sidecar_has_int8 && arch_prefers_int8
            }
        }
    }
}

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
    pub store_cache_path: Option<PathBuf>,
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
    pub attn_backend: AttnBackend,
    pub weight_lane: BenchWeightLane,
    pub load_inputs: Option<PathBuf>,
    pub dump_latent: Option<PathBuf>,
}

/// Optional `meta.json` inside `--load-inputs <dir>` for exact Python-vs-Rust parity runs.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct ParityInputMeta {
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub img_tokens: Option<usize>,
    pub txt_tokens: Option<usize>,
    pub in_channels: Option<u64>,
    pub joint_attention_dim: Option<u64>,
    pub steps: Option<usize>,
    pub guidance: Option<f32>,
    pub ids_dtype: Option<String>,
    pub sigmas: Option<Vec<f64>>,
    pub sigmas_dtype: Option<String>,
}

/// Loaded real-weight parity inputs from `--load-inputs <dir>`.
#[derive(Debug, Clone)]
pub struct LoadedParityInputs {
    pub width: u32,
    pub height: u32,
    pub img_tokens: usize,
    pub txt_tokens: usize,
    pub latent_bf16: Vec<u8>,
    pub text_embeds_bf16: Vec<u8>,
    pub rope_tables: Option<(Vec<f32>, Vec<f32>)>,
    pub sigmas: Option<Vec<f64>>,
    pub guidance: Option<f32>,
}

/// Read Linux process peak resident set size (`VmHWM`) in bytes from `/proc/self/status`.
/// Returns `0` on non-Linux targets or if `/proc/self/status` is unavailable.
pub fn read_peak_host_rss_bytes() -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = fs::read_to_string("/proc/self/status") {
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("VmHWM:") {
                    let kib_str = rest.split_whitespace().next().unwrap_or("0");
                    if let Ok(kib) = kib_str.parse::<u64>() {
                        return kib.saturating_mul(1024);
                    }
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

/// Load real binary BF16/FP32 inputs (`latents.bin`, `txt_embeds.bin`, optional `img_ids.bin`,
/// `txt_ids.bin`, `sigmas.bin`, `meta.json`) from `dir` for exact numerical parity runs.
pub fn load_parity_inputs_dir(
    dir: &Path,
    cfg: &Flux2Config,
    fallback_width: u32,
    fallback_height: u32,
    fallback_txt_tokens: u32,
) -> Result<LoadedParityInputs> {
    if !dir.is_dir() {
        return Err(Error::Config(format!(
            "--load-inputs path {} is not a directory",
            dir.display()
        )));
    }
    let meta_path = dir.join("meta.json");
    let meta: ParityInputMeta = if meta_path.is_file() {
        let raw = fs::read_to_string(&meta_path)?;
        serde_json::from_str(&raw)?
    } else {
        ParityInputMeta::default()
    };

    let width = meta.width.unwrap_or(fallback_width);
    let height = meta.height.unwrap_or(fallback_height);
    let img_tokens = meta.img_tokens.unwrap_or_else(|| {
        ((height / crate::models::flux2::FLUX2_PATCH_PX) as usize)
            * ((width / crate::models::flux2::FLUX2_PATCH_PX) as usize)
    });
    let txt_tokens = meta
        .txt_tokens
        .unwrap_or_else(|| fallback_txt_tokens.max(1) as usize);
    let in_c = cfg.in_channels as usize;
    let txt_c = cfg.joint_attention_dim as usize;

    let latents_path = dir.join("latents.bin");
    let latents_raw = fs::read(&latents_path).map_err(|e| {
        Error::Config(format!(
            "failed to read {}: {e}",
            latents_path.display()
        ))
    })?;
    let latent_bf16 = decode_bf16_or_f32_to_bf16(&latents_raw, img_tokens * in_c, "latents.bin")?;

    let txt_path = dir.join("txt_embeds.bin");
    let txt_raw = fs::read(&txt_path).map_err(|e| {
        Error::Config(format!(
            "failed to read {}: {e}",
            txt_path.display()
        ))
    })?;
    let text_embeds_bf16 =
        decode_bf16_or_f32_to_bf16(&txt_raw, txt_tokens * txt_c, "txt_embeds.bin")?;

    let img_ids_path = dir.join("img_ids.bin");
    let txt_ids_path = dir.join("txt_ids.bin");
    let rope_tables = if img_ids_path.is_file() || txt_ids_path.is_file() {
        let ids_dtype = meta.ids_dtype.as_deref();
        let mut all_ids: Vec<[f64; 4]> = Vec::with_capacity(txt_tokens + img_tokens);
        if txt_ids_path.is_file() {
            let raw = fs::read(&txt_ids_path)?;
            all_ids.extend(decode_position_ids(&raw, txt_tokens, ids_dtype, "txt_ids.bin")?);
        } else {
            for p in text_position_ids(txt_tokens as u32) {
                all_ids.push([f64::from(p[0]), f64::from(p[1]), f64::from(p[2]), f64::from(p[3])]);
            }
        }
        if img_ids_path.is_file() {
            let raw = fs::read(&img_ids_path)?;
            all_ids.extend(decode_position_ids(&raw, img_tokens, ids_dtype, "img_ids.bin")?);
        } else {
            let rows = height / crate::models::flux2::FLUX2_PATCH_PX;
            let cols = width / crate::models::flux2::FLUX2_PATCH_PX;
            for p in grid_position_ids(rows, cols, 0) {
                all_ids.push([f64::from(p[0]), f64::from(p[1]), f64::from(p[2]), f64::from(p[3])]);
            }
        }
        Some(build_flux2_rope_tables_from_ids(&all_ids))
    } else {
        None
    };

    let sigmas_path = dir.join("sigmas.bin");
    let sigmas = if sigmas_path.is_file() {
        let raw = fs::read(&sigmas_path)?;
        Some(decode_sigmas(&raw, meta.sigmas_dtype.as_deref())?)
    } else {
        meta.sigmas
    };

    Ok(LoadedParityInputs {
        width,
        height,
        img_tokens,
        txt_tokens,
        latent_bf16,
        text_embeds_bf16,
        rope_tables,
        sigmas,
        guidance: meta.guidance,
    })
}

fn decode_bf16_or_f32_to_bf16(raw: &[u8], expected_elems: usize, label: &str) -> Result<Vec<u8>> {
    if raw.len() == expected_elems * 2 {
        Ok(raw.to_vec())
    } else if raw.len() == expected_elems * 4 {
        let mut out = Vec::with_capacity(expected_elems * 2);
        for &chunk in raw.as_chunks::<4>().0 {
            let v = f32::from_le_bytes(chunk);
            out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        Ok(out)
    } else {
        Err(Error::Config(format!(
            "{label}: byte length {} does not match {} BF16 ({} B) or FP32 ({} B) elements",
            raw.len(),
            expected_elems,
            expected_elems * 2,
            expected_elems * 4
        )))
    }
}

fn decode_position_ids(
    raw: &[u8],
    tokens: usize,
    dtype_hint: Option<&str>,
    label: &str,
) -> Result<Vec<[f64; 4]>> {
    let expected_vals = tokens * 4;
    let hint = dtype_hint.unwrap_or("auto").to_ascii_lowercase();
    if raw.len() == expected_vals * 8 || hint == "i64" || hint == "f64" {
        if raw.len() != expected_vals * 8 {
            return Err(Error::Config(format!(
                "{label}: expected {} bytes for {tokens}x4 64-bit ids, got {}",
                expected_vals * 8,
                raw.len()
            )));
        }
        let mut out = Vec::with_capacity(tokens);
        for row in raw.as_chunks::<32>().0 {
            let mut vals = [0.0f64; 4];
            for (i, &bytes) in row.as_chunks::<8>().0.iter().enumerate() {
                vals[i] = if hint == "f64" {
                    f64::from_le_bytes(bytes)
                } else {
                    i64::from_le_bytes(bytes) as f64
                };
            }
            out.push(vals);
        }
        return Ok(out);
    }
    if raw.len() == expected_vals * 4 {
        let mut out = Vec::with_capacity(tokens);
        for row in raw.as_chunks::<16>().0 {
            let mut vals = [0.0f64; 4];
            for (i, &bytes) in row.as_chunks::<4>().0.iter().enumerate() {
                vals[i] = match hint.as_str() {
                    "i32" => f64::from(i32::from_le_bytes(bytes)),
                    "u32" => f64::from(u32::from_le_bytes(bytes)),
                    _ => f64::from(f32::from_le_bytes(bytes)),
                };
            }
            out.push(vals);
        }
        return Ok(out);
    }
    Err(Error::Config(format!(
        "{label}: byte length {} does not match {tokens}x4 f32/i32/u32 ({} B) or i64/f64 ({} B)",
        raw.len(),
        expected_vals * 4,
        expected_vals * 8
    )))
}

fn decode_sigmas(raw: &[u8], dtype_hint: Option<&str>) -> Result<Vec<f64>> {
    let hint = dtype_hint.unwrap_or("f32").to_ascii_lowercase();
    if hint == "f64" {
        if !raw.len().is_multiple_of(8) || raw.len() < 16 {
            return Err(Error::Config(format!(
                "sigmas.bin: invalid f64 byte length {}",
                raw.len()
            )));
        }
        Ok(raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| f64::from_le_bytes(c))
            .collect())
    } else {
        if !raw.len().is_multiple_of(4) || raw.len() < 8 {
            return Err(Error::Config(format!(
                "sigmas.bin: invalid f32 byte length {}",
                raw.len()
            )));
        }
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f64::from(f32::from_le_bytes(c)))
            .collect())
    }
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
    pub weight_lane: String,
    pub attn_backend: String,
    pub streaming_mode: String,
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
    pub cublas_cached_plans: usize,
    // --- Granular timing breakdown (ms) ---
    pub process_init_ms: f64,
    pub disk_load_ms: f64,
    pub disk_bytes_read: u64,
    pub disk_gbps: f64,
    pub initial_upload_ms: f64,
    pub weight_setup_ms: f64,
    pub graph_capture_ms: f64,
    pub graph_capture_total_ms: f64,
    pub mean_double_block_capture_ms: f64,
    pub mean_single_block_capture_ms: f64,
    pub mean_double_block_ms: f64,
    pub mean_single_block_ms: f64,
    pub mean_double_block_replay_ms: f64,
    pub mean_single_block_replay_ms: f64,
    pub per_step_ms: Vec<f64>,
    pub step_ms: Vec<f64>,
    pub step0_ms: f64,
    pub steady_step_ms: f64,
    pub steady_state_step_ms: f64,
    pub total_denoise_ms: f64,
    // --- Memory movement & resource counters ---
    pub h2d_bytes_moved: u64,
    pub per_step_h2d_bytes: Vec<u64>,
    pub evictions: u64,
    pub prefetch_hits: u64,
    pub prefetch_stall_ms: f64,
    pub peak_vram_bytes: u64,
    pub peak_vram_gib: f64,
    pub peak_vram_used_bytes: u64,
    pub total_vram_bytes: u64,
    pub peak_host_rss_bytes: u64,
    pub varena_resident_bytes: Option<u64>,
    pub varena_filled_bytes: Option<u64>,
    pub varena_evictions: Option<u64>,
    pub varena_leaked_pages: u64,
    pub active_regions_on_exit: usize,
    // --- Output & parity I/O ---
    pub latent_stats: LatentStats,
    pub loaded_inputs_dir: Option<String>,
    pub dumped_latent_path: Option<String>,
}

/// Precompute BFL FLUX.2 4D RoPE `(cos, sin)` tables (`[seq_total, head_dim / 2]` in `f32`)
/// from arbitrary 4D `(t, h, w, l)` position coordinates with `axes_dims = [32, 32, 32, 32]`,
/// `theta = 2000.0`.
pub fn build_flux2_rope_tables_from_ids(ids: &[[f64; 4]]) -> (Vec<f32>, Vec<f32>) {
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

    for pos in ids {
        for (axis, inv_freqs) in axis_inv_freqs.iter().enumerate() {
            let p = pos[axis];
            for &omega in inv_freqs {
                let angle = p * omega;
                cos_table.push(angle.cos() as f32);
                sin_table.push(angle.sin() as f32);
            }
        }
    }
    (cos_table, sin_table)
}

/// Precompute BFL FLUX.2 4D RoPE `(cos, sin)` tables (`[seq_total, head_dim / 2]` in `f32`)
/// for concatenated `[txt_tokens; img_tokens]` with `axes_dims = [32, 32, 32, 32]`, `theta = 2000.0`.
pub fn build_flux2_rope_tables(rows: u32, cols: u32, txt_len: u32) -> (Vec<f32>, Vec<f32>) {
    let mut ids_u32 = text_position_ids(txt_len);
    ids_u32.extend(grid_position_ids(rows, cols, 0));
    let ids_f64: Vec<[f64; 4]> = ids_u32
        .into_iter()
        .map(|p| [f64::from(p[0]), f64::from(p[1]), f64::from(p[2]), f64::from(p[3])])
        .collect();
    build_flux2_rope_tables_from_ids(&ids_f64)
}

/// Exact Diffusers `Timesteps(num_channels=dim, flip_sin_to_cos=True, downscale_freq_shift=0)`
/// encoding of `bf16(bf16(value) * 1000.0)` matching `Flux2Transformer2DModel.forward`,
/// returned as little-endian BF16 bytes (`dim * 2` bytes).
pub fn timestep_sinusoidal_bf16(value: f32, dim: usize) -> Vec<u8> {
    let half = dim / 2;
    let t_bf16 = bf16_bits_to_f32(f32_to_bf16_bits(value));
    let scaled_bf16 = bf16_bits_to_f32(f32_to_bf16_bits(t_bf16 * 1000.0));
    let scaled = f64::from(scaled_bf16);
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
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::time::Instant;

    use tensorfs::store::{Checkpoint, Store};

    use super::{
        AttnBackend, BenchWeightLane, Flux2BenchConfig, Flux2BenchReport, build_flux2_rope_tables,
        load_parity_inputs_dir, read_peak_host_rss_bytes, summarize_bf16_latent,
        timestep_sinusoidal_bf16,
    };
    use crate::cuda_ffi::varena_bridge::{VarenaUploadContext, map_varena_err};
    use crate::cuda_ffi::{
        CuDevicePtr, CublasLt, CudaBlockGraphRuntime, DeviceBuf, EmberKernelOps, StreamHandle,
    };
    use crate::models::flux2::{FLUX2_PATCH_PX, Flux2Config, Flux2Model};
    use crate::scheduler::{FlowScheduleKind, build_schedule, f32_to_bf16_bits};
    use crate::weights::varena_bind::{BoundBlockRegion, DEFAULT_PINNED_HOST_BUDGET_BYTES};
    use crate::weights::{CheckpointResolver, QuantLane};
    use crate::{Error, Result};

    const NORM_EPS: f32 = 1e-6;
    const CUBLAS_WORKSPACE_BYTES: usize = 64 * 1024 * 1024;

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
        /// Optional `[S, D + FF]` INT8 activation buffer for native `int8.convrot` GEMMs.
        q_int8_buf: Option<DeviceBuf>,
        /// Optional `[S]` F32 per-row activation scale buffer for native `int8.convrot` GEMMs.
        q_scales_buf: Option<DeviceBuf>,
        /// 32 MiB reusable cuBLASLt & CUTLASS stream-K workspace.
        cublas_ws: DeviceBuf,
    }

    impl Flux2Scratch {
        fn allocate(
            runtime: &CudaBlockGraphRuntime,
            cfg: &Flux2Config,
            img_tokens: usize,
            txt_tokens: usize,
            enable_int8_scratch: bool,
        ) -> Result<Self> {
            let d = cfg.hidden_dim() as usize;
            let ff = cfg.ff_inner_dim() as usize;
            let s = img_tokens + txt_tokens;
            let in_c = cfg.in_channels as usize;
            let out_c = cfg.out_channels as usize;
            let txt_c = cfg.joint_attention_dim as usize;
            let t_dim = cfg.timestep_embed_dim as usize;
            let half_head = (cfg.attention_head_dim / 2) as usize;

            let (q_int8_buf, q_scales_buf) = if enable_int8_scratch {
                (
                    Some(runtime.alloc_buf(s * (d + ff))?),
                    Some(runtime.alloc_buf(s * 4)?),
                )
            } else {
                (None, None)
            };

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
                q_int8_buf,
                q_scales_buf,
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
                + self.q_int8_buf.as_ref().map_or(0, DeviceBuf::bytes)
                + self.q_scales_buf.as_ref().map_or(0, DeviceBuf::bytes)
                + self.cublas_ws.bytes()) as u64
        }
    }

    /// End-to-end zero-Python Rust FLUX.2 GPU executor (`cuBLASLt` + `libember_kernels_sm*.so`
    /// + `varena` VMM + per-block `CUgraphExec`).
    ///
    /// Field declaration order controls Rust drop order: GPU scratch buffers, `varena` plan/regions,
    /// `VarenaUploadContext`, `CublasLt`, and the CUDA sidecar `.so` MUST drop before `runtime`
    /// releases the primary CUDA context. [`Drop`] additionally destroys all `CUgraphExec` handles
    /// first while the sidecar fatbins and primary context are still loaded.
    pub struct Flux2GpuRunner {
        model: Flux2Model,
        scratch: Flux2Scratch,
        varena_plan: Option<Arc<varena::plan::Plan>>,
        blocks: Vec<BoundBlockRegion>,
        pinned: BoundBlockRegion,
        varena_upload: Option<Arc<VarenaUploadContext>>,
        cublas: CublasLt,
        ops: EmberKernelOps,
        width: u32,
        height: u32,
        img_tokens: usize,
        txt_tokens: usize,
        sm_count: i32,
        weight_lane: QuantLane,
        attn_backend: AttnBackend,
        streaming_mode: &'static str,
        strict_single_slot: bool,
        weight_bytes: u64,
        process_init_ms: f64,
        disk_load_ms: f64,
        disk_bytes_read: u64,
        initial_upload_ms: f64,
        initial_h2d_bytes: u64,
        weight_setup_ms: f64,
        synthetic: bool,
        use_varena: bool,
        use_graphs: bool,
        loaded_sigmas: Option<Vec<f64>>,
        loaded_guidance: Option<f32>,
        loaded_inputs_dir: Option<String>,
        varena_device: Option<&'static varena::Device>,
        runtime: CudaBlockGraphRuntime,
    }

    impl Drop for Flux2GpuRunner {
        fn drop(&mut self) {
            if let Some(ref plan) = self.varena_plan {
                let _ = plan.deactivate();
            }
            let _ = self.runtime.sync_compute();
            if let Some(ref upload) = self.varena_upload {
                let _ = upload.sync_copy_stream();
            }
            self.varena_plan = None;
            // Destroy captured CUgraphExec handles while `ops` (`libember_kernels_*.so`),
            // `cublas`, `blocks`, `scratch`, and the primary CUDA context are all still live.
            self.runtime.destroy_block_graphs();
        }
    }

    impl Flux2GpuRunner {
        /// Construct a live GPU runner from either a `tensorfs` checkpoint (`config.store_path`)
        /// or synthetic BF16/INT8 weights (`config.synthetic == true`).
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

            let total_t0 = Instant::now();

            // 1. Load precompiled sidecar and probe target SM compute capability early so
            // `--lane auto` respects B200/B300 (tcgen05 BF16) vs RTX 4090/5090 (int8.convrot).
            let init_t0 = Instant::now();
            let ops = EmberKernelOps::load(&config.sidecar_path)?;
            let sidecar_has_int8 = ops.has_int8_convrot();
            if config.weight_lane == BenchWeightLane::Int8 && !sidecar_has_int8 {
                return Err(Error::Config(
                    "--lane int8 requested, but the loaded sidecar does not export cozy_int8_* symbols; rebuild build_sidecar.sh with --cozy-runtime-dir and --cutlass-dir"
                        .into(),
                ));
            }
            let probed_sm_code = CudaBlockGraphRuntime::query_device_sm_code(config.device)?;
            let allow_int8 = config
                .weight_lane
                .resolve_allow_int8(probed_sm_code, sidecar_has_int8);
            let mut process_init_ms = init_t0.elapsed().as_secs_f64() * 1000.0;

            // 2. Resolve FLUX.2 architecture & weight layout from TensorFS or synthetic generator.
            let meta_t0 = Instant::now();
            let (checkpoint, model, resolved) = if let Some(ref store_path) = config.store_path {
                let cache_store = config
                    .store_cache_path
                    .clone()
                    .or_else(|| std::env::var_os("TENSORFS_STORE").map(PathBuf::from))
                    .map(Store::open)
                    .transpose()?;
                let ck = Arc::new(Checkpoint::folder(store_path, cache_store.as_ref())?);
                let tf = ck.component("transformer")?;
                let model = Flux2Model::from_component(tf)?;
                let resolved = CheckpointResolver::resolve(ck.header(), &model)?
                    .repack_for_execution(allow_int8);
                (Some(ck), model, resolved)
            } else {
                let model = Flux2Model::new(config.variant.config());
                let resolved = if config.weight_lane == BenchWeightLane::Int8 {
                    CheckpointResolver::synthetic_int8_convrot(&model)?
                } else {
                    CheckpointResolver::synthetic_bf16(&model)?
                };
                (None, model, resolved)
            };
            let mut disk_load_ms = if checkpoint.is_some() {
                meta_t0.elapsed().as_secs_f64() * 1000.0
            } else {
                0.0
            };

            let block_count = resolved.blocks.len();
            let weight_lane = resolved.dominant_lane;
            let enable_int8_scratch = weight_lane == QuantLane::Int8ConvRot && sidecar_has_int8;

            // 3. Activate `varena` VMM (if enabled) and initialize CUDA Driver + cuBLASLt.
            let cuda_t0 = Instant::now();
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

            let runtime = CudaBlockGraphRuntime::new_on_device(config.device, block_count)?;
            let sm_code = runtime.sm_code()?;
            let sm_count = runtime.sm_count()?;
            let cublas = CublasLt::load()?;

            // 4. Optional `--load-inputs <dir>` for exact real-weight Python-vs-Rust parity.
            let loaded_inputs = if let Some(ref inputs_dir) = config.load_inputs {
                Some(load_parity_inputs_dir(
                    inputs_dir,
                    &model.config,
                    config.width,
                    config.height,
                    config.text_tokens,
                )?)
            } else {
                None
            };

            let width = loaded_inputs.as_ref().map_or(config.width, |li| li.width);
            let height = loaded_inputs.as_ref().map_or(config.height, |li| li.height);
            let rows = height / FLUX2_PATCH_PX;
            let cols = width / FLUX2_PATCH_PX;
            let img_tokens = loaded_inputs
                .as_ref()
                .map_or((rows as usize) * (cols as usize), |li| li.img_tokens);
            let txt_tokens = loaded_inputs
                .as_ref()
                .map_or(config.text_tokens.max(1) as usize, |li| li.txt_tokens);

            // Resolve `--attn-backend auto|fa2|cudnn|scalar` and pre-build cuDNN 9 SDPA plans
            // outside CUDA Graph capture (falling back cleanly to `fa2` if unsupported).
            let cudnn_avail = ops.cudnn_sdpa_available();
            let mut attn_backend = config.attn_backend.resolve(sm_code, cudnn_avail);
            if attn_backend == AttnBackend::Cudnn {
                let d = model.config.hidden_dim() as i64;
                let ff = model.config.ff_inner_dim() as i64;
                let heads = model.config.num_attention_heads as i32;
                let head_dim = model.config.attention_head_dim as i32;
                let seq_total = (img_tokens + txt_tokens) as i32;
                let double_ok = ops
                    .cudnn_sdpa_prepare(1, heads, seq_total, seq_total, head_dim, d, d, d, d)
                    .is_ok();
                let single_in = 3 * d + 2 * ff;
                let single_out = d + ff;
                let single_ok = ops
                    .cudnn_sdpa_prepare(
                        1, heads, seq_total, seq_total, head_dim, single_in, single_in, single_in,
                        single_out,
                    )
                    .is_ok();
                if !(double_ok && single_ok) {
                    attn_backend = AttnBackend::Fa2;
                }
            }

            let scratch = Flux2Scratch::allocate(
                &runtime,
                &model.config,
                img_tokens,
                txt_tokens,
                enable_int8_scratch,
            )?;
            process_init_ms += cuda_t0.elapsed().as_secs_f64() * 1000.0;

            // 5. Bind pinned shared weights and per-block regions into `varena` or `DeviceBuf`.
            let set_name = model.variant_name();
            let mut disk_bytes_read = 0u64;
            let mut initial_h2d_bytes = 0u64;
            let mut initial_upload_ms: f64;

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

                // Protect pinned shared weights (`embedders`, `modulations`, `proj_out`) from eviction
                // when VRAM has headroom, and compute the safe `varena` lookahead depth:
                // - Under `<= 6.25 GiB` with `> 512 MiB` blocks (e.g. `klein-9b` 910 MiB double blocks
                //   at exact `--vram-gib 6.0`), drop to strict single-slot demand eviction (depth 1).
                // - Otherwise prepare `varena::plan::Plan` here, but DEFER `plan.activate("denoise")`
                //   until immediately AFTER step-0 CUDA Graph capture so background `varena-ahead`
                //   producers NEVER race with `varena::enter_capture` (fixes H200 64 GB capture race).
                let max_block_bytes = blocks
                    .iter()
                    .map(|b| b.layout.aligned_bytes)
                    .max()
                    .unwrap_or(0);
                let lookahead_depth = crate::graph::recommended_varena_lookahead_depth(
                    config.vram_limit_bytes,
                    max_block_bytes,
                );
                let strict_single_slot = lookahead_depth <= 1;
                let tight_vram = strict_single_slot
                    || config.vram_limit_bytes.is_some_and(|lim| {
                        let needed = pinned
                            .layout
                            .aligned_bytes
                            .saturating_add(max_block_bytes.saturating_mul(2))
                            .saturating_add(scratch.total_bytes())
                            .saturating_add(2 * 1024 * 1024 * 1024);
                        needed > lim
                    });
                if !tight_vram {
                    pinned.set_high(true)?;
                }
                let plan_regions: Vec<Arc<varena::Region>> = blocks
                    .iter()
                    .filter_map(BoundBlockRegion::varena_region)
                    .collect();
                let plan = if !strict_single_slot && !plan_regions.is_empty() {
                    let p = varena::plan::Plan::new(
                        config.device,
                        vec![("denoise".to_owned(), plan_regions)],
                    )
                    .map_err(map_varena_err)?;
                    Some(p)
                } else {
                    None
                };

                // Eagerly warm the pinned shared region on GPU and record initial upload time.
                let up_t0 = Instant::now();
                {
                    let _warm_pin = pinned.acquire_pin(runtime.copy_stream_handle())?;
                    runtime.sync_copy()?;
                }
                initial_upload_ms = up_t0.elapsed().as_secs_f64() * 1000.0;
                initial_h2d_bytes = upload.h2d_bytes_moved();

                (pinned, blocks, Some(upload), plan, strict_single_slot)
            } else {
                let up_t0 = Instant::now();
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
                            let (reg, dbytes, h2d) = BoundBlockRegion::from_checkpoint_standalone(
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
                let elapsed = up_t0.elapsed().as_secs_f64() * 1000.0;
                if checkpoint.is_some() {
                    disk_load_ms += elapsed * 0.5;
                    initial_upload_ms = elapsed * 0.5;
                } else {
                    initial_upload_ms = elapsed;
                }
                (pinned, blocks, None, None, false)
            };

            // 6. Upload 4D RoPE tables + initial latent & text embeddings.
            let io_up_t0 = Instant::now();
            let (cos_host, sin_host) = loaded_inputs
                .as_ref()
                .and_then(|li| li.rope_tables.clone())
                .unwrap_or_else(|| build_flux2_rope_tables(rows, cols, txt_tokens as u32));
            upload_f32_slice(&scratch.cos_table, &cos_host, runtime.copy_stream_handle())?;
            upload_f32_slice(&scratch.sin_table, &sin_host, runtime.copy_stream_handle())?;

            let (latent_bytes, txt_bytes) = if let Some(ref li) = loaded_inputs {
                (li.latent_bf16.clone(), li.text_embeds_bf16.clone())
            } else {
                (
                    deterministic_bf16_vec(
                        config.seed ^ 0x464c_5558_3200_0001,
                        img_tokens * (model.config.in_channels as usize),
                        0.5,
                    ),
                    deterministic_bf16_vec(
                        config.seed ^ 0x464c_5558_3200_0002,
                        txt_tokens * (model.config.joint_attention_dim as usize),
                        0.1,
                    ),
                )
            };
            scratch
                .latent_x
                .upload_sync(&latent_bytes, runtime.copy_stream_handle())?;
            scratch
                .text_embeds
                .upload_sync(&txt_bytes, runtime.copy_stream_handle())?;
            initial_upload_ms += io_up_t0.elapsed().as_secs_f64() * 1000.0;
            initial_h2d_bytes = initial_h2d_bytes
                .saturating_add((cos_host.len() * 4 + sin_host.len() * 4) as u64)
                .saturating_add(latent_bytes.len() as u64)
                .saturating_add(txt_bytes.len() as u64);

            let weight_setup_ms = total_t0.elapsed().as_secs_f64() * 1000.0;
            let streaming_mode = if varena_device.is_some() && config.vram_limit_bytes.is_some() {
                if strict_single_slot {
                    "single_slot_streaming"
                } else {
                    "double_buffered_streaming"
                }
            } else {
                "full_resident"
            };

            Ok(Self {
                model,
                scratch,
                varena_plan,
                blocks,
                pinned,
                varena_upload,
                cublas,
                ops,
                width,
                height,
                img_tokens,
                txt_tokens,
                sm_count,
                weight_lane,
                attn_backend,
                streaming_mode,
                strict_single_slot,
                weight_bytes: resolved.total_stored_bytes,
                process_init_ms,
                disk_load_ms,
                disk_bytes_read,
                initial_upload_ms,
                initial_h2d_bytes,
                weight_setup_ms,
                synthetic: checkpoint.is_none(),
                use_varena: varena_device.is_some(),
                use_graphs: config.use_graphs,
                loaded_sigmas: loaded_inputs.as_ref().and_then(|li| li.sigmas.clone()),
                loaded_guidance: loaded_inputs.as_ref().and_then(|li| li.guidance),
                loaded_inputs_dir: config
                    .load_inputs
                    .as_ref()
                    .map(|p| p.display().to_string()),
                varena_device,
                runtime,
            })
        }

        /// Execute `config.steps` full FLUX.2 denoising steps on GPU, capturing per-block
        /// `CUgraphExec` graphs on step 0 and replaying them on steps `1..steps` with hardware-
        /// overlapped async `varena` lookahead prefetch, returning complete timing/VRAM/parity telemetry.
        pub fn run_benchmark(&mut self, config: &Flux2BenchConfig) -> Result<Flux2BenchReport> {
            let timesteps = if let Some(ref sigmas) = self.loaded_sigmas {
                sigmas.clone()
            } else {
                build_schedule(
                    FlowScheduleKind::Flux2Empirical {
                        image_tokens: self.img_tokens,
                        turbo: config.turbo,
                    },
                    config.steps.max(1),
                )
            };
            let guidance = if self.model.config.guidance_embeds {
                Some(config.guidance.or(self.loaded_guidance).unwrap_or(4.0))
            } else {
                None
            };

            let sm_code = self.runtime.sm_code()?;
            let num_double = self.model.config.num_layers;
            let num_single = self.model.config.num_single_layers;

            let total_steps = timesteps.len().saturating_sub(1);
            let mut step_ms = Vec::with_capacity(total_steps);
            let mut per_step_h2d_bytes = Vec::with_capacity(total_steps);
            let mut graph_capture_total_ms = 0.0_f64;
            let mut double_capture_sum = 0.0_f64;
            let mut single_capture_sum = 0.0_f64;
            let mut double_replay_sum = 0.0_f64;
            let mut double_replay_count = 0usize;
            let mut single_replay_sum = 0.0_f64;
            let mut single_replay_count = 0usize;
            let mut peak_vram_used_bytes = 0u64;
            let mut total_vram_bytes = 0u64;
            let mut prefetch_hits = 0u64;
            let mut prefetch_stall_ms = 0.0_f64;

            let mut block_events = Vec::with_capacity(self.blocks.len());
            for _ in 0..self.blocks.len() {
                block_events.push((self.runtime.timing_event()?, self.runtime.timing_event()?));
            }

            // Keep synchronous commit + background lookahead DISABLED during step-0 CUDA Graph
            // capture so `varena::enter_capture` NEVER races with `varena-ahead` producer threads
            // (e.g. 64 GB `flux-2-dev` on H200). When not capturing graphs, activate async streaming
            // and `varena::plan::Plan` immediately (unless strict single-slot mode is active).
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

            for (step_idx, win) in timesteps.windows(2).enumerate() {
                let t_now = win[0];
                let t_next = win[1];
                let step_t0 = Instant::now();
                let measure_block = step_idx > 0 || total_steps == 1;
                let sample_per_block_vram = step_idx == 0;
                let h2d_before_step = self
                    .varena_upload
                    .as_ref()
                    .map_or(0, |u| u.h2d_bytes_moved());

                // 1. Pinned shared prefix: time/guidance embed, shared modulations, x/context embedders.
                self.run_prefix(t_now as f32, guidance)?;

                // 2. All double-stream + single-stream DiT blocks with per-block `CUgraphExec`
                // and overlapped `varena-ahead` async copy_stream lookahead prefetch.
                for (block_idx, (ev_start, ev_end)) in block_events.iter().enumerate() {
                    let is_double = block_idx < num_double;
                    let compute_stream = self.runtime.compute_stream_handle();

                    let already_prefetched = self.blocks[block_idx].holds_contents();
                    if measure_block && already_prefetched {
                        prefetch_hits = prefetch_hits.saturating_add(1);
                    }
                    let pin_t0 = Instant::now();
                    let _pin = self.blocks[block_idx].acquire_pin(compute_stream)?;
                    if measure_block && block_idx == 0 && self.use_varena && !already_prefetched {
                        prefetch_stall_ms += pin_t0.elapsed().as_secs_f64() * 1000.0;
                    }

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
                            let sm_count = self.sm_count;
                            let attn_backend = self.attn_backend;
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
                                        sm_count,
                                        attn_backend,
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
                                        sm_count,
                                        attn_backend,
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
                                self.sm_count,
                                self.attn_backend,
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
                                self.sm_count,
                                self.attn_backend,
                                compute_stream,
                            )?;
                        }
                        if measure_block {
                            ev_end.record(compute_stream)?;
                        }
                    }

                    // Drop `_pin` explicitly before optional strict-single-slot sync so the
                    // just-executed block is immediately reclaimable before the next huge block.
                    drop(_pin);
                    if self.strict_single_slot && step_idx == 0 && self.use_graphs {
                        self.runtime.sync_compute()?;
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

                let h2d_after_step = self
                    .varena_upload
                    .as_ref()
                    .map_or(0, |u| u.h2d_bytes_moved());
                per_step_h2d_bytes.push(h2d_after_step.saturating_sub(h2d_before_step));

                // Flip async `Fill::into_async` + `varena::plan::Plan` lookahead ON once step 0
                // has finished capturing all block graphs (unless strict single-slot mode is active)!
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
                    for (block_idx, (ev_s, ev_e)) in block_events.iter().enumerate() {
                        let ms = f64::from(ev_e.elapsed_ms_since(ev_s)?);
                        if block_idx < num_double {
                            double_replay_sum += ms;
                            double_replay_count += 1;
                        } else {
                            single_replay_sum += ms;
                            single_replay_count += 1;
                        }
                        // Exact GPU-side inter-block stall waiting on `cuStreamWaitEvent(prefetch_ready)`:
                        if block_idx > 0 && self.use_varena {
                            let prev_end = &block_events[block_idx - 1].1;
                            let gap_ms = f64::from(ev_s.elapsed_ms_since(prev_end)?);
                            if gap_ms > 0.0 {
                                prefetch_stall_ms += gap_ms;
                            }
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
            let step0_ms = step_ms.first().copied().unwrap_or(0.0);
            let steady_state_step_ms = if step_ms.len() > 1 {
                let tail = &step_ms[1..];
                tail.iter().sum::<f64>() / (tail.len() as f64)
            } else {
                step0_ms
            };

            // Download final denoised latent for stats & optional parity dump (+ companion JSON).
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
                let stats_path = PathBuf::from(format!("{}.json", dump_path.display()));
                let meta_json = serde_json::json!({
                    "variant": self.model.variant_name(),
                    "width": self.width,
                    "height": self.height,
                    "img_tokens": self.img_tokens,
                    "out_channels": self.model.config.out_channels,
                    "dtype": "f32",
                    "stats": &latent_stats,
                });
                std::fs::write(&stats_path, serde_json::to_string_pretty(&meta_json)?)?;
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

            let varena_upload_h2d = self
                .varena_upload
                .as_ref()
                .map_or(0, |u| u.h2d_bytes_moved());
            let h2d_bytes_moved = if self.use_varena {
                // `initial_h2d_bytes` already includes the initial `upload.h2d_bytes_moved()` + RoPE/inputs.
                // Replace the initial `upload` portion with final `varena_upload_h2d`.
                let non_varena_inputs = (self.scratch.cos_table.bytes()
                    + self.scratch.sin_table.bytes()
                    + self.scratch.latent_x.bytes()
                    + self.scratch.text_embeds.bytes()) as u64;
                varena_upload_h2d.saturating_add(non_varena_inputs)
            } else {
                self.initial_h2d_bytes
            };

            let mean_double_replay = if double_replay_count > 0 {
                double_replay_sum / (double_replay_count as f64)
            } else {
                0.0
            };
            let mean_single_replay = if single_replay_count > 0 {
                single_replay_sum / (single_replay_count as f64)
            } else {
                0.0
            };
            let disk_gbps = if self.disk_load_ms > 0.0 {
                (self.disk_bytes_read as f64) / (self.disk_load_ms / 1000.0) / 1e9
            } else {
                0.0
            };
            let peak_vram_gib = (peak_vram_used_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
            let peak_host_rss_bytes = read_peak_host_rss_bytes();
            let weight_lane_str = self
                .weight_lane
                .scheme_name()
                .unwrap_or("bf16")
                .to_owned();

            Ok(Flux2BenchReport {
                variant: self.model.variant_name(),
                sm_code,
                weight_lane: weight_lane_str,
                attn_backend: self.attn_backend.as_str().to_owned(),
                streaming_mode: self.streaming_mode.to_owned(),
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
                cublas_cached_plans: self.cublas.cached_plan_count(),
                process_init_ms: self.process_init_ms,
                disk_load_ms: self.disk_load_ms,
                disk_bytes_read: self.disk_bytes_read,
                disk_gbps,
                initial_upload_ms: self.initial_upload_ms,
                weight_setup_ms: self.weight_setup_ms,
                graph_capture_ms: graph_capture_total_ms,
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
                mean_double_block_ms: mean_double_replay,
                mean_single_block_ms: mean_single_replay,
                mean_double_block_replay_ms: mean_double_replay,
                mean_single_block_replay_ms: mean_single_replay,
                per_step_ms: step_ms.clone(),
                step_ms,
                step0_ms,
                steady_step_ms: steady_state_step_ms,
                steady_state_step_ms,
                total_denoise_ms,
                h2d_bytes_moved,
                per_step_h2d_bytes,
                evictions: varena_evictions.unwrap_or(0),
                prefetch_hits,
                prefetch_stall_ms,
                peak_vram_bytes: peak_vram_used_bytes,
                peak_vram_gib,
                peak_vram_used_bytes,
                total_vram_bytes,
                peak_host_rss_bytes,
                varena_resident_bytes,
                varena_filled_bytes,
                varena_evictions,
                varena_leaked_pages: 0,
                active_regions_on_exit: 0,
                latent_stats,
                loaded_inputs_dir: self.loaded_inputs_dir.clone(),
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

    /// Dispatch a block linear `Y[m, n] = X[m, k] @ W[n, k]^T` via either native `int8.convrot`
    /// (`cozy_int8_rotate_quantize` + `cozy_int8_mma_sync_gemm`) or cached `cuBLASLt` BF16 GEMM.
    #[allow(clippy::too_many_arguments)]
    fn linear_block(
        block: &BoundBlockRegion,
        key: &str,
        x: CuDevicePtr,
        y: CuDevicePtr,
        m: usize,
        n: usize,
        k: usize,
        scratch: &Flux2Scratch,
        cublas: &CublasLt,
        ops: &EmberKernelOps,
        sm_count: i32,
        stream: StreamHandle,
    ) -> Result<()> {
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
        ops: &EmberKernelOps,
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
        stream: StreamHandle,
    ) -> Result<()> {
        match backend {
            AttnBackend::Auto | AttnBackend::Fa2 => ops.flash_sdpa_bf16(
                q, k, v, out, batch, heads, seq_q, seq_k, head_dim, q_stride, k_stride, v_stride,
                o_stride, 0.0, stream,
            ),
            AttnBackend::Cudnn => ops.cudnn_sdpa_bf16(
                q, k, v, out, batch, heads, seq_q, seq_k, head_dim, q_stride, k_stride, v_stride,
                o_stride, 0.0, stream,
            ),
            AttnBackend::Scalar => ops.flash_sdpa_bf16_scalar(
                q, k, v, out, batch, heads, seq_q, seq_k, head_dim, q_stride, k_stride, v_stride,
                o_stride, 0.0, stream,
            ),
        }
    }

    /// Record all 28 GPU kernel/GEMM operations for one FLUX.2 `DoubleStreamBlock`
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
        sm_count: i32,
        attn_backend: AttnBackend,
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
        linear_block(
            block,
            &format!("{p}.attn.to_q.weight"),
            scratch.norm_buf.ptr(),
            q_joint + txt_bytes,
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
            scratch.norm_buf.ptr(),
            k_joint + txt_bytes,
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
            scratch.norm_buf.ptr(),
            v_joint + txt_bytes,
            img_tokens,
            d,
            d,
            scratch,
            cublas,
            ops,
            sm_count,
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
        linear_block(
            block,
            &format!("{p}.attn.add_q_proj.weight"),
            scratch.norm_buf.ptr(),
            q_joint,
            txt_tokens,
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
            &format!("{p}.attn.add_k_proj.weight"),
            scratch.norm_buf.ptr(),
            k_joint,
            txt_tokens,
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
            &format!("{p}.attn.add_v_proj.weight"),
            scratch.norm_buf.ptr(),
            v_joint,
            txt_tokens,
            d,
            d,
            scratch,
            cublas,
            ops,
            sm_count,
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
        dispatch_sdpa(
            ops,
            attn_backend,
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
            stream,
        )?;

        // --- Attention output projections + gated residuals ---
        linear_block(
            block,
            &format!("{p}.attn.to_out.0.weight"),
            attn_joint + txt_bytes,
            scratch.tmp_buf.ptr(),
            img_tokens,
            d,
            d,
            scratch,
            cublas,
            ops,
            sm_count,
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

        linear_block(
            block,
            &format!("{p}.attn.to_add_out.weight"),
            attn_joint,
            scratch.tmp_buf.ptr(),
            txt_tokens,
            d,
            d,
            scratch,
            cublas,
            ops,
            sm_count,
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

        // --- Image SwiGLU MLP + gated residual (Flux2SwiGLU: gate_first = true!) ---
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
        linear_block(
            block,
            &format!("{p}.ff.linear_in.weight"),
            scratch.norm_buf.ptr(),
            scratch.qkv_mlp_buf.ptr(),
            img_tokens,
            2 * ff,
            d,
            scratch,
            cublas,
            ops,
            sm_count,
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
            true,
            stream,
        )?;
        linear_block(
            block,
            &format!("{p}.ff.linear_out.weight"),
            scratch.attn_mlp_buf.ptr(),
            scratch.tmp_buf.ptr(),
            img_tokens,
            d,
            ff,
            scratch,
            cublas,
            ops,
            sm_count,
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

        // --- Text SwiGLU MLP + gated residual (Flux2SwiGLU: gate_first = true!) ---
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
        linear_block(
            block,
            &format!("{p}.ff_context.linear_in.weight"),
            scratch.norm_buf.ptr(),
            scratch.qkv_mlp_buf.ptr(),
            txt_tokens,
            2 * ff,
            d,
            scratch,
            cublas,
            ops,
            sm_count,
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
            true,
            stream,
        )?;
        linear_block(
            block,
            &format!("{p}.ff_context.linear_out.weight"),
            scratch.attn_mlp_buf.ptr(),
            scratch.tmp_buf.ptr(),
            txt_tokens,
            d,
            ff,
            scratch,
            cublas,
            ops,
            sm_count,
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

    /// Record all 9 GPU kernel/GEMM operations for one FLUX.2 `SingleStreamBlock`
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
        sm_count: i32,
        attn_backend: AttnBackend,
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
        linear_block(
            block,
            &format!("{p}.attn.to_qkv_mlp_proj.weight"),
            scratch.norm_buf.ptr(),
            scratch.qkv_mlp_buf.ptr(),
            seq_tokens,
            w_qkv_mlp,
            d,
            scratch,
            cublas,
            ops,
            sm_count,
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
        dispatch_sdpa(
            ops,
            attn_backend,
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
            stream,
        )?;

        // 7. Strided SwiGLU reading `[3*D .. 3*D + 2*FF)` (`gate_first = true` for Flux2SwiGLU!)
        // and writing directly into `[D .. D + FF)`!
        ops.silu_mul_bf16(
            mlp_ptr,
            None,
            scratch.attn_mlp_buf.ptr() + d_bytes,
            seq_tokens as i64,
            ff as i32,
            w_qkv_mlp as i64,
            w_out_in as i64,
            true,
            stream,
        )?;

        // 8. Joint output projection `[S, D + FF] -> [S, D]`.
        linear_block(
            block,
            &format!("{p}.attn.to_out.weight"),
            scratch.attn_mlp_buf.ptr(),
            scratch.tmp_buf.ptr(),
            seq_tokens,
            d,
            w_out_in,
            scratch,
            cublas,
            ops,
            sm_count,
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

    #[test]
    fn synthetic_int8_convrot_cuts_stored_weight_bytes_by_nearly_half() {
        let model = Flux2Model::klein_4b();
        let bf16 = CheckpointResolver::synthetic_bf16(&model).unwrap();
        let int8 = CheckpointResolver::synthetic_int8_convrot(&model).unwrap();
        assert_eq!(int8.blocks.len(), 25);
        assert_eq!(int8.dominant_lane, crate::weights::QuantLane::Int8ConvRot);
        assert!(
            int8.total_stored_bytes * 2 < bf16.total_stored_bytes * 11 / 10,
            "expected int8 stored ({}) ~ half of bf16 ({})",
            int8.total_stored_bytes,
            bf16.total_stored_bytes
        );
        for b in &int8.blocks {
            assert_eq!(b.aligned_bytes % 256, 0);
        }
    }

    #[test]
    fn loads_parity_inputs_dir_with_f32_and_bf16_tensors_and_sigmas() {
        let dir = std::env::temp_dir().join(format!(
            "ember_dit_parity_inputs_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let cfg = Flux2Config::klein_4b();
        let img_tokens = 4usize; // 32x32 px -> 2x2 patch grid
        let txt_tokens = 2usize;

        let meta = serde_json::json!({
            "width": 32,
            "height": 32,
            "img_tokens": img_tokens,
            "txt_tokens": txt_tokens,
            "ids_dtype": "i64",
            "guidance": null
        });
        std::fs::write(dir.join("meta.json"), meta.to_string()).unwrap();

        // latents.bin as FP32 -> auto-converted to BF16.
        let mut lat_f32 = Vec::with_capacity(img_tokens * 128 * 4);
        for i in 0..(img_tokens * 128) {
            lat_f32.extend_from_slice(&((i as f32) * 0.01).to_le_bytes());
        }
        std::fs::write(dir.join("latents.bin"), &lat_f32).unwrap();

        // txt_embeds.bin as native BF16.
        let mut txt_bf16 = Vec::with_capacity(txt_tokens * (cfg.joint_attention_dim as usize) * 2);
        for _ in 0..(txt_tokens * (cfg.joint_attention_dim as usize)) {
            txt_bf16.extend_from_slice(&f32_to_bf16_bits(0.25).to_le_bytes());
        }
        std::fs::write(dir.join("txt_embeds.bin"), &txt_bf16).unwrap();

        // img_ids.bin & txt_ids.bin as i64.
        let mut img_ids = Vec::new();
        for p in grid_position_ids(2, 2, 0) {
            for v in p {
                img_ids.extend_from_slice(&i64::from(v).to_le_bytes());
            }
        }
        std::fs::write(dir.join("img_ids.bin"), &img_ids).unwrap();

        let mut txt_ids = Vec::new();
        for p in text_position_ids(txt_tokens as u32) {
            for v in p {
                txt_ids.extend_from_slice(&i64::from(v).to_le_bytes());
            }
        }
        std::fs::write(dir.join("txt_ids.bin"), &txt_ids).unwrap();

        // sigmas.bin as f32.
        let sigmas_f32: [f32; 5] = [1.0, 0.75, 0.5, 0.25, 0.0];
        let mut sig_bytes = Vec::new();
        for s in sigmas_f32 {
            sig_bytes.extend_from_slice(&s.to_le_bytes());
        }
        std::fs::write(dir.join("sigmas.bin"), &sig_bytes).unwrap();

        let loaded = load_parity_inputs_dir(&dir, &cfg, 1024, 1024, 512).unwrap();
        assert_eq!(loaded.width, 32);
        assert_eq!(loaded.height, 32);
        assert_eq!(loaded.img_tokens, img_tokens);
        assert_eq!(loaded.txt_tokens, txt_tokens);
        assert_eq!(loaded.latent_bf16.len(), img_tokens * 128 * 2);
        assert_eq!(
            loaded.text_embeds_bf16.len(),
            txt_tokens * (cfg.joint_attention_dim as usize) * 2
        );
        let (cos, sin) = loaded.rope_tables.unwrap();
        assert_eq!(cos.len(), (img_tokens + txt_tokens) * 64);
        assert_eq!(sin.len(), (img_tokens + txt_tokens) * 64);
        assert_eq!(loaded.sigmas.unwrap(), vec![1.0, 0.75, 0.5, 0.25, 0.0]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reads_linux_peak_host_rss_bytes() {
        let rss = read_peak_host_rss_bytes();
        #[cfg(target_os = "linux")]
        assert!(rss > 0, "expected non-zero Linux VmHWM RSS");
        let _ = rss;
    }

    #[test]
    fn attn_backend_and_weight_lane_resolve_per_sm_arch() {
        assert_eq!(AttnBackend::parse("auto").unwrap(), AttnBackend::Auto);
        assert_eq!(AttnBackend::parse("fa2").unwrap(), AttnBackend::Fa2);
        assert_eq!(AttnBackend::parse("cudnn").unwrap(), AttnBackend::Cudnn);
        assert_eq!(AttnBackend::parse("scalar").unwrap(), AttnBackend::Scalar);

        // H200 (sm_90) and B200/B300 (sm_100/sm_103): auto -> cudnn when available, else fa2.
        for sm in [90, 100, 103] {
            assert_eq!(AttnBackend::Auto.resolve(sm, true), AttnBackend::Cudnn);
            assert_eq!(AttnBackend::Auto.resolve(sm, false), AttnBackend::Fa2);
        }
        // Ampere / Ada / RTX 5090 (sm_80/86/89/120): auto -> fa2 even when cuDNN 9 is present.
        for sm in [80, 86, 89, 120] {
            assert_eq!(AttnBackend::Auto.resolve(sm, true), AttnBackend::Fa2);
        }
        // Explicit cudnn falls back cleanly to fa2 when cuDNN is absent.
        assert_eq!(AttnBackend::Cudnn.resolve(120, true), AttnBackend::Cudnn);
        assert_eq!(AttnBackend::Cudnn.resolve(120, false), AttnBackend::Fa2);

        // Architecture-aware --lane auto: B200/B300 prefer dense BF16 over SM80 int8.convrot;
        // RTX 4090 (sm_89) and RTX 5090 (sm_120) prefer int8.convrot.
        assert!(!BenchWeightLane::Auto.resolve_allow_int8(100, true));
        assert!(!BenchWeightLane::Auto.resolve_allow_int8(103, true));
        assert!(BenchWeightLane::Int8.resolve_allow_int8(100, true));
        assert!(BenchWeightLane::Auto.resolve_allow_int8(89, true));
        assert!(BenchWeightLane::Auto.resolve_allow_int8(120, true));
        assert!(!BenchWeightLane::Bf16.resolve_allow_int8(120, true));
    }
}
