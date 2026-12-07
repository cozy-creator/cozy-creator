//! End-to-end MiniMax-H3 joint audio-video DiT GPU execution engine (`--features cuda`),
//! with single-process multi-GPU Ulysses Sequence Parallelism (`--gpus 1|2|4|7|8`, reusing
//! `strassen::ulysses` & `strassen::nccl_ffi`) and `int8.convrot` / dense BF16 lanes.
//!
//! Runs `MiniMaxH3Transformer3DModel` (50 main blocks + 2 text token refiner blocks, 638 tensors)
//! directly from `tensorfs` `cozytensors` checkpoints or deterministic synthetic weights over
//! `varena` VMM stable virtual addresses, using `cuBLASLt` BF16 / `cozy_int8` `int8.convrot` GEMMs,
//! `libstrassen_kernels_sm*.so` (`StrassenKernelOps`, preferring optional `cudnn_sdpa_bf16` when
//! exported else `flash_sdpa_bf16`), `H3PtxOps`, and per-block `CUgraphExec` capture/replay.
//!
//! Zero Python, zero PyTorch, zero `unsafe` in this module (all CUDA/NCCL FFI lives in
//! `strassen::cuda_ffi`, `strassen::nccl_ffi`, and `crate::ptx_ops`).

use std::path::{Path, PathBuf};

use strassen::scheduler::{bf16_bits_to_f32, f32_to_bf16_bits};
use strassen::dist::UlyssesPlan;
use strassen::weights::{
    BlockRegionLayout, BoundPart, BoundTensor, ResolvedModelWeights, align_up_256,
};
use strassen::kernels::QuantLane;
use serde::{Deserialize, Serialize};

use crate::{
    H3_DEFAULT_HEIGHT, H3_DEFAULT_WIDTH, H3_TURBO_EVALUATIONS, H3SequenceGeometry, KeyframeAnchor,
    MinimaxH3Config, MinimaxH3Error, MinimaxH3Variant, Result, TensorStats,
    is_h3_quantizable_linear, summarize_f32,
};

/// Execution precision lane for MiniMax-H3 GPU linear projections (`--lane auto|bf16|int8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum H3ExecutionLane {
    /// Automatic per-SM selection: `int8.convrot` (`cozy_int8` sidecar) on consumer RTX 30/40/50
    /// (`sm_86`, `sm_89`, `sm_120`) when exported by the sidecar, and dense BF16 on datacenter
    /// Hopper/Blackwell (`sm_90`, `sm_100`, `sm_103`).
    #[default]
    Auto,
    /// Dense BF16 (`cuBLASLt`).
    Bf16,
    /// `int8.convrot` Tensor Core GEMMs via `cozy_int8` sidecar (`rotate_quantize` + `mma_sync_gemm`).
    Int8,
}

impl H3ExecutionLane {
    /// Parse `--lane auto|bf16|int8` (also accepts `int8.convrot`).
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "bf16" => Ok(Self::Bf16),
            "int8" | "int8.convrot" => Ok(Self::Int8),
            other => Err(MinimaxH3Error::Config(format!(
                "unknown execution --lane {other:?}; expected auto|bf16|int8"
            ))),
        }
    }

    /// Resolve the effective runtime [`QuantLane`] for a target GPU `sm_code`, sidecar capability,
    /// and checkpoint/synthetic weight source.
    pub fn resolve_for_gpu(
        self,
        sm_code: u32,
        has_cozy_int8: bool,
        is_synthetic: bool,
        checkpoint_lane: QuantLane,
    ) -> Result<QuantLane> {
        match self {
            Self::Bf16 => Ok(QuantLane::Bf16),
            Self::Int8 => {
                if !has_cozy_int8 {
                    return Err(MinimaxH3Error::Config(
                        "--lane int8 requires a sidecar compiled with cozy_int8 (cozy_int8_rotate_quantize & cozy_int8_mma_sync_gemm); rebuild sidecar with COZY_RUNTIME_DIR or pass --lane bf16"
                            .into(),
                    ));
                }
                if !is_synthetic && checkpoint_lane != QuantLane::Int8ConvRot {
                    return Err(MinimaxH3Error::Config(format!(
                        "--lane int8 with --store requires an int8.convrot TensorFS checkpoint (found {checkpoint_lane:?}); pass --lane bf16 or --synthetic"
                    )));
                }
                Ok(QuantLane::Int8ConvRot)
            }
            Self::Auto => {
                // Datacenter H100/H200 (sm_90) and B200 (sm_100/103) prefer dense BF16.
                if matches!(sm_code, 90 | 100 | 103) {
                    return Ok(QuantLane::Bf16);
                }
                // Consumer RTX 30/40/50 (sm_86/89/120) use int8.convrot when cozy_int8 is available.
                if matches!(sm_code, 86 | 89 | 120)
                    && has_cozy_int8
                    && (is_synthetic || checkpoint_lane == QuantLane::Int8ConvRot)
                {
                    return Ok(QuantLane::Int8ConvRot);
                }
                Ok(QuantLane::Bf16)
            }
        }
    }
}

/// Human-readable canonical lane label for telemetry JSON.
pub fn lane_report_name(lane: QuantLane) -> &'static str {
    match lane {
        QuantLane::Int8ConvRot => "int8.convrot",
        QuantLane::Bf16 => "bf16",
        QuantLane::Fp16 => "fp16",
        QuantLane::Fp8Rowwise => "fp8.rowwise",
        QuantLane::Fp8Tensorwise => "fp8.tensorwise",
        QuantLane::Nvfp4 => "nvfp4",
        QuantLane::SvdqNvfp4 => "svdq.nvfp4",
        QuantLane::W4A8ConvRot => "w4a8.convrot",
    }
}

/// Contiguous slice of one modality tensor owned by a single Ulysses rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct H3RankRange {
    /// Starting row inside the global modality tensor (`0..modality_tokens`).
    pub modality_offset: usize,
    /// Starting row inside this rank's local `packed_hidden` (`0..seq_len`).
    pub local_offset: usize,
    /// Number of rows owned by this rank (`0` when disjoint).
    pub len: usize,
}

/// Exact sequence, head, and modality slice assignment for one GPU rank in Ulysses SP.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct H3RankShard {
    pub rank: usize,
    pub seq_offset: usize,
    pub seq_len: usize,
    pub head_offset: usize,
    pub head_count: usize,
    pub text: H3RankRange,
    pub cond_video: H3RankRange,
    pub audio: H3RankRange,
    pub target_video: H3RankRange,
}

/// Full multi-GPU Ulysses Sequence Parallelism plan + per-rank modality intersections for MiniMax-H3.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct H3UlyssesTopology {
    pub plan: UlyssesPlan,
    pub shards: Vec<H3RankShard>,
}

fn intersect_modality_range(
    mod_start: usize,
    mod_len: usize,
    s_start: usize,
    s_end: usize,
) -> H3RankRange {
    let lo = mod_start.max(s_start);
    let hi = mod_start.saturating_add(mod_len).min(s_end);
    if lo < hi {
        H3RankRange {
            modality_offset: lo - mod_start,
            local_offset: lo - s_start,
            len: hi - lo,
        }
    } else {
        H3RankRange {
            modality_offset: 0,
            local_offset: 0,
            len: 0,
        }
    }
}

impl H3UlyssesTopology {
    /// Build an exact multi-GPU Ulysses plan for MiniMax-H3 (`56` heads × `128` head_dim over
    /// `geom.total_tokens`) and compute each rank's exact modality slice intersections.
    pub fn build(gpus: usize, geom: &H3SequenceGeometry, cfg: &MinimaxH3Config) -> Result<Self> {
        let plan = UlyssesPlan::new(
            gpus,
            geom.total_tokens,
            cfg.num_attention_heads as usize,
            cfg.attention_head_dim as usize,
        )?;
        let mut shards = Vec::with_capacity(gpus);
        for rank in 0..gpus {
            let s_start = plan.seq_offset(rank);
            let s_len = plan.seq_count(rank);
            let s_end = s_start + s_len;
            shards.push(H3RankShard {
                rank,
                seq_offset: s_start,
                seq_len: s_len,
                head_offset: plan.head_offset(rank),
                head_count: plan.head_count(rank),
                text: intersect_modality_range(0, geom.text_tokens, s_start, s_end),
                cond_video: intersect_modality_range(
                    geom.condition_start,
                    geom.condition_video_tokens,
                    s_start,
                    s_end,
                ),
                audio: intersect_modality_range(
                    geom.audio_start,
                    geom.audio_tokens,
                    s_start,
                    s_end,
                ),
                target_video: intersect_modality_range(
                    geom.video_start,
                    geom.target_video_tokens,
                    s_start,
                    s_end,
                ),
            });
        }
        Ok(Self { plan, shards })
    }
}

/// Repack a resolved weight layout for execution on `effective_lane` (`Bf16` or `Int8ConvRot`).
///
/// - Pinned shared weights & text token refiner blocks always stay in BF16.
/// - When `effective_lane == QuantLane::Int8ConvRot`, all 6 quantizable linear projections inside
///   each main `transformer_blocks.{i}` (`to_q/k/v`, `to_out.0`, `ff.net.0.proj`, `ff.net.2`)
///   are packed as 256-byte-aligned `(weight: i8[N, K], scale: f32[N])` pairs.
pub fn repack_weights_for_execution(
    resolved: &ResolvedModelWeights,
    effective_lane: QuantLane,
    synthetic: bool,
) -> ResolvedModelWeights {
    if effective_lane != QuantLane::Int8ConvRot {
        return resolved.repack_logical_bf16();
    }

    let repack_bf16_tensor = |t: &BoundTensor| -> BoundTensor {
        if t.parts.len() == 1 && t.parts[0].role.is_empty() {
            t.clone()
        } else {
            BoundTensor {
                key: t.key.clone(),
                logical_dtype: "bf16".into(),
                logical_shape: t.logical_shape.clone(),
                lane: QuantLane::Bf16,
                stored_bytes: t.logical_bytes,
                logical_bytes: t.logical_bytes,
                parts: vec![BoundPart {
                    role: "decoded_bf16".into(),
                    dtype: "bf16".into(),
                    shape: t.logical_shape.clone(),
                    region_offset: 0,
                    length: t.logical_bytes,
                    chunk: 0,
                    chunk_offset: 0,
                }],
            }
        }
    };

    let align_layout = |layout: &BlockRegionLayout, mut tensors: Vec<BoundTensor>| -> BlockRegionLayout {
        let mut cursor = 0u64;
        let mut raw_stored_bytes = 0u64;
        let mut logical_bytes = 0u64;
        let mut has_int8 = false;
        for t in &mut tensors {
            raw_stored_bytes = raw_stored_bytes.saturating_add(t.stored_bytes);
            logical_bytes = logical_bytes.saturating_add(t.logical_bytes);
            if t.lane == QuantLane::Int8ConvRot {
                has_int8 = true;
            }
            for part in &mut t.parts {
                cursor = align_up_256(cursor);
                part.region_offset = cursor;
                cursor = cursor.saturating_add(part.length);
            }
        }
        BlockRegionLayout {
            name: layout.name.clone(),
            kind: layout.kind,
            aligned_bytes: align_up_256(cursor),
            raw_stored_bytes,
            logical_bytes,
            dominant_lane: if has_int8 {
                QuantLane::Int8ConvRot
            } else {
                QuantLane::Bf16
            },
            tensors,
        }
    };

    let pinned_tensors = resolved
        .pinned
        .tensors
        .iter()
        .map(repack_bf16_tensor)
        .collect();
    let pinned = align_layout(&resolved.pinned, pinned_tensors);

    let blocks: Vec<BlockRegionLayout> = resolved
        .blocks
        .iter()
        .map(|blk| {
            let tensors = blk
                .tensors
                .iter()
                .map(|t| {
                    let is_block_linear =
                        is_h3_quantizable_linear(&t.key) && t.logical_shape.len() == 2;
                    if is_block_linear && synthetic {
                        let n = t.logical_shape[0];
                        let k = t.logical_shape[1];
                        let w_bytes = n.saturating_mul(k);
                        let s_bytes = n.saturating_mul(4);
                        BoundTensor {
                            key: t.key.clone(),
                            logical_dtype: "bf16".into(),
                            logical_shape: t.logical_shape.clone(),
                            lane: QuantLane::Int8ConvRot,
                            stored_bytes: w_bytes.saturating_add(s_bytes),
                            logical_bytes: t.logical_bytes,
                            parts: vec![
                                BoundPart {
                                    role: "weight".into(),
                                    dtype: "i8".into(),
                                    shape: vec![n, k],
                                    region_offset: 0,
                                    length: w_bytes,
                                    chunk: 0,
                                    chunk_offset: 0,
                                },
                                BoundPart {
                                    role: "scale".into(),
                                    dtype: "f32".into(),
                                    shape: vec![n],
                                    region_offset: 0,
                                    length: s_bytes,
                                    chunk: 0,
                                    chunk_offset: 0,
                                },
                            ],
                        }
                    } else if is_block_linear && t.lane == QuantLane::Int8ConvRot {
                        let n = t.logical_shape[0];
                        let mut cloned = t.clone();
                        for part in &mut cloned.parts {
                            if part.role == "scale" {
                                part.length = part.length.max(n.saturating_mul(4));
                            }
                        }
                        cloned.stored_bytes = cloned.parts.iter().map(|p| p.length).sum();
                        cloned
                    } else {
                        repack_bf16_tensor(t)
                    }
                })
                .collect();
            align_layout(blk, tensors)
        })
        .collect();

    let total_stored_bytes =
        pinned.raw_stored_bytes + blocks.iter().map(|b| b.raw_stored_bytes).sum::<u64>();
    ResolvedModelWeights {
        component: resolved.component.clone(),
        dominant_lane: QuantLane::Int8ConvRot,
        total_tensors: resolved.total_tensors,
        total_stored_bytes,
        total_logical_bytes: resolved.total_logical_bytes,
        pinned,
        blocks,
    }
}

/// Configuration for a MiniMax-H3 GPU benchmark or numerical parity run.
#[derive(Debug, Clone)]
pub struct H3BenchConfig {
    pub variant: MinimaxH3Variant,
    pub store_path: Option<PathBuf>,
    pub synthetic: bool,
    pub sidecar_path: PathBuf,
    pub device: i32,
    /// Number of GPUs for Ulysses Sequence Parallelism (`1, 2, 4, 7, 8`, or any `P >= 1`).
    pub gpus: usize,
    /// Execution precision lane (`auto|bf16|int8`).
    pub lane: H3ExecutionLane,
    pub width: u32,
    pub height: u32,
    /// Pixel frame count (snapped up to `17n + 5`: 124 for 5s, 362 for 15s).
    pub num_frames: u32,
    pub text_tokens: usize,
    pub keyframe_anchors: Vec<KeyframeAnchor>,
    pub steps: usize,
    pub turbo: bool,
    pub seed: u64,
    pub vram_limit_bytes: Option<u64>,
    /// Optional query/token activation chunk size for tight-VRAM 15s 109k-token 3-phase execution.
    pub chunk_tokens: Option<usize>,
    pub use_varena: bool,
    pub use_graphs: bool,
    pub load_inputs: Option<PathBuf>,
    pub dump_latent: Option<PathBuf>,
}

impl Default for H3BenchConfig {
    fn default() -> Self {
        Self {
            variant: MinimaxH3Variant::Fl2va,
            store_path: None,
            synthetic: true,
            sidecar_path: PathBuf::from("libstrassen_kernels_sm89.so"),
            device: 0,
            gpus: 1,
            lane: H3ExecutionLane::Auto,
            width: H3_DEFAULT_WIDTH,
            height: H3_DEFAULT_HEIGHT,
            num_frames: 124,
            text_tokens: 128,
            keyframe_anchors: Vec::new(),
            steps: H3_TURBO_EVALUATIONS,
            turbo: true,
            seed: 42,
            vram_limit_bytes: None,
            chunk_tokens: None,
            use_varena: true,
            use_graphs: true,
            load_inputs: None,
            dump_latent: None,
        }
    }
}

/// Full telemetry & parity JSON report emitted by `bench_h3` (1× or multi-GPU Ulysses SP).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct H3BenchReport {
    pub model: String,
    pub variant: String,
    pub sm_code: u32,
    pub gpus: usize,
    pub devices: Vec<i32>,
    pub nccl_version: Option<i32>,
    pub lane: String,
    pub sdpa_backend: String,
    pub head_shards: Vec<usize>,
    pub seq_shards: Vec<usize>,
    pub synthetic_weights: bool,
    pub use_varena: bool,
    pub use_graphs: bool,
    pub width: u32,
    pub height: u32,
    pub num_frames: u32,
    pub num_latent_frames: u32,
    pub video_tokens: usize,
    pub audio_tokens: usize,
    pub text_tokens: usize,
    pub total_tokens: usize,
    pub chunk_tokens: usize,
    pub steps: usize,
    pub turbo: bool,
    pub num_layers: usize,
    pub num_refiner_layers: usize,
    pub weight_bytes: u64,
    pub activation_bytes: u64,
    pub vram_limit_gib: Option<f64>,
    // --- Core Timing, Ulysses Comm & I/O Telemetry ---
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
    pub all_to_all_comm_ms: f64,
    pub sdpa_ms: f64,
    pub p2p_total_bytes_per_step: usize,
    pub nvlink_effective_gbps_per_gpu: f64,
    pub nvlink_agg_gbps: f64,
    pub total_denoise_ms: f64,
    // --- VMM Streaming & Memory Telemetry ---
    pub h2d_bytes_moved: u64,
    pub h2d_bytes_per_step: Vec<u64>,
    pub evictions: u64,
    pub prefetch_stall_ms: f64,
    pub peak_vram_bytes: u64,
    pub peak_vram_gib: f64,
    pub peak_vram_gib_per_gpu: f64,
    pub peak_vram_gib_by_rank: Vec<f64>,
    pub total_vram_bytes: u64,
    pub peak_host_rss_bytes: u64,
    // --- Numerical Health & Parity Telemetry ---
    pub non_finite_count: usize,
    pub latent_l2_norm: f64,
    pub video_latent_stats: TensorStats,
    pub audio_latent_stats: TensorStats,
    pub dumped_video_latent_path: Option<String>,
    pub dumped_audio_latent_path: Option<String>,
}

/// Optional JSON metadata inside `--load-inputs <dir>/meta.json` for Python parity runs.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ParityInputMeta {
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub num_frames: Option<u32>,
    pub text_tokens: Option<usize>,
    pub steps: Option<usize>,
    pub turbo: Option<bool>,
}

/// Read peak host resident set size (`VmHWM` in bytes) from `/proc/self/status` on Linux.
pub fn read_peak_host_rss_bytes() -> u64 {
    let Ok(text) = std::fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kib: u64 = rest
                .split_whitespace()
                .next()
                .and_then(|tok| tok.parse().ok())
                .unwrap_or(0);
            return kib.saturating_mul(1024);
        }
    }
    0
}

/// Convert raw little-endian BF16 bytes into `f32` values and summary statistics.
pub fn summarize_bf16_bytes(raw: &[u8]) -> (Vec<f32>, TensorStats) {
    let mut values = Vec::with_capacity(raw.len() / 2);
    for &[lo, hi] in raw.as_chunks::<2>().0 {
        values.push(bf16_bits_to_f32(u16::from_le_bytes([lo, hi])));
    }
    let stats = summarize_f32(&values);
    (values, stats)
}

/// Convert raw little-endian F32 bytes into BF16 bytes (round-to-nearest-even).
pub fn f32_bytes_to_bf16_bytes(raw_f32: &[u8]) -> Result<Vec<u8>> {
    if !raw_f32.len().is_multiple_of(4) {
        return Err(MinimaxH3Error::Config(format!(
            "F32 buffer byte length ({}) is not a multiple of 4",
            raw_f32.len()
        )));
    }
    let mut out = Vec::with_capacity(raw_f32.len() / 2);
    for chunk in raw_f32.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(*chunk);
        out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
    }
    Ok(out)
}

/// Load a parity input tensor from `<dir>/<stem>.bf16` or `<dir>/<stem>.f32` as BF16 bytes.
pub fn load_input_tensor_bf16(dir: &Path, stem: &str, expected_elems: usize) -> Result<Vec<u8>> {
    let bf16_path = dir.join(format!("{stem}.bf16"));
    if bf16_path.exists() {
        let bytes = std::fs::read(&bf16_path)?;
        let expected_bytes = expected_elems * 2;
        if bytes.len() != expected_bytes {
            return Err(MinimaxH3Error::Config(format!(
                "{} has {} bytes, expected {} ({expected_elems} bf16 elems)",
                bf16_path.display(),
                bytes.len(),
                expected_bytes
            )));
        }
        return Ok(bytes);
    }
    let f32_path = dir.join(format!("{stem}.f32"));
    if f32_path.exists() {
        let bytes = std::fs::read(&f32_path)?;
        let expected_bytes = expected_elems * 4;
        if bytes.len() != expected_bytes {
            return Err(MinimaxH3Error::Config(format!(
                "{} has {} bytes, expected {} ({expected_elems} f32 elems)",
                f32_path.display(),
                bytes.len(),
                expected_bytes
            )));
        }
        return f32_bytes_to_bf16_bytes(&bytes);
    }
    Err(MinimaxH3Error::Config(format!(
        "missing parity input tensor {stem}.bf16 or {stem}.f32 in {}",
        dir.display()
    )))
}

/// Deterministic zero-mean BF16 byte generator (xorshift64*) for synthetic runs.
pub fn deterministic_bf16_vec(seed: u64, elems: usize, scale: f32) -> Vec<u8> {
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

/// Exact FP32 host `time_embedder` weights (`linear_1: [5376, 256]`, `linear_2: [2688, 5376]`),
/// matching Diffusers `_keep_in_fp32_modules = ["time_embedder"]` so `silu(temb)` runs in exact
/// float32 before casting to BF16 for per-block `adaln_proj.linear` and `norm_out.linear`.
#[derive(Debug, Clone)]
pub struct HostTimeEmbedder {
    pub freq_dim: usize,
    pub hidden_dim: usize,
    pub out_dim: usize,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
}

impl HostTimeEmbedder {
    /// Deterministic small synthetic weights for `--synthetic` benchmarks.
    pub fn synthetic(freq_dim: usize, hidden_dim: usize, out_dim: usize, seed: u64) -> Self {
        let mut state = seed.wrapping_add(0x517c_c1b7_2722_0a95);
        let mut next_f32 = |scale: f32| -> f32 {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let sample = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
            let unit = ((sample >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0;
            unit * scale
        };
        let w1 = (0..(hidden_dim * freq_dim))
            .map(|_| next_f32(0.01))
            .collect();
        let b1 = vec![0.0_f32; hidden_dim];
        let w2 = (0..(out_dim * hidden_dim))
            .map(|_| next_f32(0.01))
            .collect();
        let b2 = vec![0.0_f32; out_dim];
        Self {
            freq_dim,
            hidden_dim,
            out_dim,
            w1,
            b1,
            w2,
            b2,
        }
    }

    /// Evaluate `bf16(silu(linear_2(silu(linear_1(sinusoidal(t))))))` in exact FP32, matching
    /// `MiniMaxH3Transformer3DModel` + `MiniMaxH3AdaLayerNormModulation`.
    pub fn embed_silu_bf16(&self, t: f32) -> Vec<u8> {
        let sin_in = crate::timestep_sinusoidal_f32(t, self.freq_dim);
        let mut h = vec![0.0_f32; self.hidden_dim];
        for (r, h_out) in h.iter_mut().enumerate() {
            let row = &self.w1[r * self.freq_dim..(r + 1) * self.freq_dim];
            let mut acc = self.b1[r];
            for (&w, &x) in row.iter().zip(sin_in.iter()) {
                acc += w * x;
            }
            // SiLU inside TimestepEmbedding.
            *h_out = acc / (1.0_f32 + (-acc).exp());
        }
        let mut out_bf16 = Vec::with_capacity(self.out_dim * 2);
        for r in 0..self.out_dim {
            let row = &self.w2[r * self.hidden_dim..(r + 1) * self.hidden_dim];
            let mut acc = self.b2[r];
            for (&w, &x) in row.iter().zip(h.iter()) {
                acc += w * x;
            }
            // SiLU inside AdaLN / norm_out before BF16 cast.
            let activated = acc / (1.0_f32 + (-acc).exp());
            out_bf16.extend_from_slice(&f32_to_bf16_bits(activated).to_le_bytes());
        }
        out_bf16
    }
}

#[cfg(feature = "cuda")]
pub mod gpu {
    //! Live CUDA / cuBLASLt / `cozy_int8` / NCCL Ulysses SP / `varena` VMM / per-block
    //! `CUgraphExec` MiniMax-H3 GPU executor.

    use std::collections::BTreeMap;
    use std::fs::File;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Condvar, Mutex};
    use std::time::Instant;

    use strassen::cuda_ffi::varena_bridge::{
        VarenaUploadContext, commit_completed, map_varena_err, release_pin_fenced, use_region_on,
    };
    use strassen::cuda_ffi::{
        CuDevicePtr, CublasLt, CudaBlockGraphRuntime, CudaDriver, DeviceBuf, StrassenKernelOps,
        StreamHandle,
    };
    use strassen::nccl_ffi::{NcclRankComm, NcclWorld};
    use strassen::scheduler::{bf16_bits_to_f32, f32_to_bf16_bits};
    use strassen::dist::UlyssesPlan;
    use strassen::dist::gpu::UlyssesRankWorkspace;
    use strassen::weights::{
        BlockRegionLayout, BoundTensor, CheckpointResolver, ResolvedModelWeights,
    };
    use strassen::kernels::QuantLane;
    use tensorfs::format::{Dtype, Location};
    use tensorfs::store::Checkpoint;

    use super::{
        H3BenchConfig, H3BenchReport, H3RankShard, H3UlyssesTopology, HostTimeEmbedder,
        ParityInputMeta, deterministic_bf16_vec, f32_bytes_to_bf16_bytes, lane_report_name,
        load_input_tensor_bf16, read_peak_host_rss_bytes, repack_weights_for_execution,
        summarize_bf16_bytes,
    };
    use crate::ptx_ops::H3PtxOps;
    use crate::{
        H3_AUDIO_TAG, H3_KEYFRAME_NOISE_AUG, H3_ROPE_HALF_ROTARY_DIM, H3_TEXT_TAG, H3_VIDEO_TAG,
        H3DualSchedule, H3SequenceGeometry, MinimaxH3Config, MinimaxH3Error, MinimaxH3Model,
        Result, build_h3_position_ids, build_h3_rope_tables,
    };

    const CUBLAS_WORKSPACE_BYTES: usize = 64 * 1024 * 1024;
    const MAX_FF_CHUNK_ROWS: usize = 8192;

    /// Abort-aware thread barrier so any rank error wakes peer GPU threads immediately without
    /// ever deadlocking on a failed rank.
    struct AbortableBarrier {
        parties: usize,
        state: Mutex<BarrierState>,
        cv: Condvar,
    }

    struct BarrierState {
        generation: usize,
        arrived: usize,
        aborted: bool,
    }

    impl AbortableBarrier {
        fn new(parties: usize) -> Self {
            Self {
                parties: parties.max(1),
                state: Mutex::new(BarrierState {
                    generation: 0,
                    arrived: 0,
                    aborted: false,
                }),
                cv: Condvar::new(),
            }
        }

        fn wait(&self) -> Result<()> {
            if self.parties <= 1 {
                return Ok(());
            }
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.aborted {
                return Err(MinimaxH3Error::Runtime(
                    "peer Ulysses GPU rank aborted before barrier".into(),
                ));
            }
            let epoch = st.generation;
            st.arrived += 1;
            if st.arrived == self.parties {
                st.arrived = 0;
                st.generation = epoch.wrapping_add(1);
                self.cv.notify_all();
                return Ok(());
            }
            while st.generation == epoch && !st.aborted {
                st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            if st.aborted {
                Err(MinimaxH3Error::Runtime(
                    "peer Ulysses GPU rank aborted at barrier".into(),
                ))
            } else {
                Ok(())
            }
        }

        fn abort(&self) {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.aborted = true;
            self.cv.notify_all();
        }
    }

    /// RAII guard that aborts `AbortableBarrier` on early error return or panic.
    struct BarrierAbortGuard<'a> {
        barrier: &'a AbortableBarrier,
        disarmed: bool,
    }

    impl<'a> BarrierAbortGuard<'a> {
        fn new(barrier: &'a AbortableBarrier) -> Self {
            Self {
                barrier,
                disarmed: false,
            }
        }

        fn disarm(&mut self) {
            self.disarmed = true;
        }
    }

    impl Drop for BarrierAbortGuard<'_> {
        fn drop(&mut self) {
            if !self.disarmed {
                self.barrier.abort();
            }
        }
    }

    /// Atomic I/O and H2D transfer telemetry shared across `strassen::alloc::Source` callbacks.
    #[derive(Default)]
    struct IoTelemetry {
        disk_bytes_read: AtomicU64,
        disk_load_ns: AtomicU64,
        h2d_bytes_moved: AtomicU64,
    }

    impl IoTelemetry {
        fn record_disk(&self, bytes: u64, elapsed_ns: u64) {
            self.disk_bytes_read.fetch_add(bytes, Ordering::Relaxed);
            self.disk_load_ns.fetch_add(elapsed_ns, Ordering::Relaxed);
        }

        fn record_h2d(&self, bytes: u64) {
            self.h2d_bytes_moved.fetch_add(bytes, Ordering::Relaxed);
        }

        fn snapshot_h2d(&self) -> u64 {
            self.h2d_bytes_moved.load(Ordering::Relaxed)
        }
    }

    enum H3RegionBacking {
        Varena(Arc<strassen::alloc::Region>),
        /// Kept alive for RAII `cuMemFree` on drop; accessed through `H3BoundRegion::stable_va`.
        #[allow(dead_code)]
        Standalone(DeviceBuf),
    }

    struct ActivePin {
        pin: Option<strassen::alloc::Pin>,
        stream: StreamHandle,
    }

    impl Drop for ActivePin {
        fn drop(&mut self) {
            if let Some(pin) = self.pin.take() {
                release_pin_fenced(pin, self.stream);
            }
        }
    }

    /// Resolved tensor offset metadata inside an [`H3BoundRegion`].
    #[derive(Clone, Copy)]
    struct BoundTensorOffset {
        weight_offset: u64,
        scale_offset: Option<u64>,
        is_int8: bool,
    }

    /// Resolved device VA(s) for one linear weight (plain BF16 or `int8.convrot` weight + scale).
    #[derive(Clone, Copy)]
    struct LinearWeightVa {
        weight: CuDevicePtr,
        scale: Option<CuDevicePtr>,
    }

    impl LinearWeightVa {
        #[inline]
        fn is_int8(self) -> bool {
            self.scale.is_some()
        }
    }

    /// One weight region (`pinned_shared` or `transformer_blocks.{i}`) bound to a stable VA.
    struct H3BoundRegion {
        name: String,
        stable_va: CuDevicePtr,
        tensors: BTreeMap<String, BoundTensorOffset>,
        backing: H3RegionBacking,
    }

    impl H3BoundRegion {
        fn tensor_va(&self, key: &str) -> Result<CuDevicePtr> {
            let entry = self.tensors.get(key).copied().ok_or_else(|| {
                MinimaxH3Error::Runtime(format!(
                    "tensor {key:?} not bound in region {:?}",
                    self.name
                ))
            })?;
            Ok(self.stable_va + entry.weight_offset)
        }

        fn linear_va(&self, key: &str) -> Result<LinearWeightVa> {
            let entry = self.tensors.get(key).copied().ok_or_else(|| {
                MinimaxH3Error::Runtime(format!(
                    "linear tensor {key:?} not bound in region {:?}",
                    self.name
                ))
            })?;
            Ok(LinearWeightVa {
                weight: self.stable_va + entry.weight_offset,
                scale: if entry.is_int8 {
                    entry.scale_offset.map(|off| self.stable_va + off)
                } else {
                    None
                },
            })
        }

        fn acquire_pin(&self, stream: StreamHandle) -> Result<(ActivePin, f64)> {
            match &self.backing {
                H3RegionBacking::Varena(region) => {
                    let t0 = Instant::now();
                    let pin = use_region_on(region, stream)?;
                    let wait_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    Ok((
                        ActivePin {
                            pin: Some(pin),
                            stream,
                        },
                        wait_ms,
                    ))
                }
                H3RegionBacking::Standalone(_) => Ok((ActivePin { pin: None, stream }, 0.0)),
            }
        }
    }

    fn build_tensor_offsets(layout: &BlockRegionLayout) -> BTreeMap<String, BoundTensorOffset> {
        let mut map = BTreeMap::new();
        for t in &layout.tensors {
            if let Some(w_part) = t
                .parts
                .iter()
                .find(|p| p.role.is_empty() || p.role == "weight")
                .or_else(|| t.parts.first())
            {
                let scale_offset = t
                    .parts
                    .iter()
                    .find(|p| p.role == "scale")
                    .map(|p| p.region_offset);
                let is_int8 = t.lane == QuantLane::Int8ConvRot && scale_offset.is_some();
                map.insert(
                    t.key.clone(),
                    BoundTensorOffset {
                        weight_offset: w_part.region_offset,
                        scale_offset,
                        is_int8,
                    },
                );
            }
        }
        map
    }

    fn primary_offset(tensor: &BoundTensor) -> Result<usize> {
        let part = tensor
            .parts
            .iter()
            .find(|p| p.role.is_empty() || p.role == "weight")
            .or_else(|| tensor.parts.first())
            .ok_or_else(|| {
                MinimaxH3Error::Runtime(format!("tensor {:?} has no stored parts", tensor.key))
            })?;
        usize::try_from(part.region_offset)
            .map_err(|_| MinimaxH3Error::Runtime(format!("tensor {:?} offset overflow", tensor.key)))
    }

    fn bf16_bytes_to_f32_bytes(raw_bf16: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(raw_bf16.len() * 2);
        for &[lo, hi] in raw_bf16.as_chunks::<2>().0 {
            let v = bf16_bits_to_f32(u16::from_le_bytes([lo, hi]));
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// Read one checkpoint tensor as BF16 bytes (transparently converting F32 pinned tensors
    /// and decoding encoded FP8/INT8/NVFP4 tensors via TensorFS).
    fn read_checkpoint_tensor_as_bf16(
        checkpoint: &Checkpoint,
        component: &str,
        tensor: &BoundTensor,
        telemetry: &IoTelemetry,
    ) -> Result<Vec<u8>> {
        let t0 = Instant::now();
        let raw = if tensor.parts.len() == 1 && tensor.parts[0].role.is_empty() {
            let p = &tensor.parts[0];
            let mut buf = vec![0u8; p.length as usize];
            let loc = Location {
                chunk: p.chunk,
                offset: p.chunk_offset,
                length: p.length,
            };
            checkpoint.bytes_into(&loc, &mut buf)?;
            telemetry.record_disk(p.length, t0.elapsed().as_nanos() as u64);
            match p.dtype.as_str() {
                "BF16" | "bf16" => buf,
                "F32" | "f32" => f32_bytes_to_bf16_bytes(&buf)?,
                other => {
                    return Err(MinimaxH3Error::Runtime(format!(
                        "unsupported plain dtype {other:?} on {}",
                        tensor.key
                    )));
                }
            }
        } else {
            let decoded = checkpoint.read(component, &tensor.key)?;
            let disk_len: u64 = tensor.parts.iter().map(|p| p.length).sum();
            telemetry.record_disk(disk_len, t0.elapsed().as_nanos() as u64);
            decoded
        };
        Ok(raw)
    }

    fn read_checkpoint_tensor_as_f32(
        checkpoint: &Checkpoint,
        component: &str,
        key: &str,
        telemetry: &IoTelemetry,
    ) -> Result<Vec<f32>> {
        let comp = checkpoint.component(component)?;
        let t = comp
            .tensors
            .iter()
            .find(|t| t.key == key)
            .ok_or_else(|| MinimaxH3Error::Runtime(format!("missing tensor {key:?}")))?;
        let t0 = Instant::now();
        let raw = checkpoint.read(component, key)?;
        telemetry.record_disk(raw.len() as u64, t0.elapsed().as_nanos() as u64);
        match &t.dtype {
            Dtype::F32 => Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()),
            Dtype::BF16 => Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16_bits_to_f32(u16::from_le_bytes(*c)))
                .collect()),
            other => Err(MinimaxH3Error::Runtime(format!(
                "unsupported time_embedder dtype {other:?} on {key}"
            ))),
        }
    }

    fn bf16_constant_bytes(value: f32, elems: usize) -> Vec<u8> {
        let bits = f32_to_bf16_bits(value).to_le_bytes();
        let mut out = Vec::with_capacity(elems * 2);
        for _ in 0..elems {
            out.extend_from_slice(&bits);
        }
        out
    }

    fn f32_constant_bytes(value: f32, elems: usize) -> Vec<u8> {
        let bits = value.to_le_bytes();
        let mut out = Vec::with_capacity(elems * 4);
        for _ in 0..elems {
            out.extend_from_slice(&bits);
        }
        out
    }

    fn deterministic_i8_bytes(seed: u64, len: usize, max_abs: i8) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        let mut state = seed.wrapping_add(0xD1B5_4A32_D192_ED03);
        let span = i32::from(max_abs).max(1) * 2 + 1;
        for _ in 0..len {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let sample = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
            let centered = ((sample >> 48) as i32 % span) - i32::from(max_abs);
            out.push((centered as i8) as u8);
        }
        out
    }

    /// Populate synthetic weights cleanly: tiny zero-mean weights for 2D matrices, 1.0 for
    /// RMSNorm weights, 0.0 for biases, and deterministic `(i8, f32 scale)` for `int8.convrot`.
    fn fill_synthetic_region_bytes(
        upload: &VarenaUploadContext,
        fill: &strassen::alloc::Fill,
        tensors: &[BoundTensor],
        seed: u64,
        telemetry: &IoTelemetry,
    ) -> std::result::Result<(), strassen::alloc::Error> {
        let total = fill.len();
        let bf16_tile = deterministic_bf16_vec(seed, total.min(4 * 1024 * 1024) / 2, 0.005);
        let mut offset = 0usize;
        while offset < total {
            let n = (total - offset).min(bf16_tile.len());
            upload.upload_slice(fill, offset, &bf16_tile[..n])?;
            offset += n;
        }
        let i8_tile = deterministic_i8_bytes(seed ^ 0x494E_5438_0001, 4 * 1024 * 1024, 32);
        for tensor in tensors {
            if tensor.lane == QuantLane::Int8ConvRot {
                for part in &tensor.parts {
                    let part_off = part.region_offset as usize;
                    let part_len = part.length as usize;
                    if part.role == "scale" {
                        let rows = part_len / 4;
                        let scale_bytes = f32_constant_bytes(0.005_f32 / 32.0_f32, rows);
                        upload.upload_slice(fill, part_off, &scale_bytes)?;
                    } else {
                        let mut cur = 0usize;
                        while cur < part_len {
                            let n = (part_len - cur).min(i8_tile.len());
                            upload.upload_slice(fill, part_off + cur, &i8_tile[..n])?;
                            cur += n;
                        }
                    }
                }
            } else if tensor.logical_shape.len() == 1 {
                let elems = tensor.logical_shape[0] as usize;
                let fill_val = if tensor.key.ends_with(".bias") {
                    0.0_f32
                } else {
                    1.0_f32
                };
                let bytes = bf16_constant_bytes(fill_val, elems);
                let off = primary_offset(tensor).map_err(|e| strassen::alloc::Error::Source {
                    status: -1,
                    detail: e.to_string(),
                    bytes: tensor.logical_bytes,
                })?;
                upload.upload_slice(fill, off, &bytes)?;
            }
        }
        telemetry.record_h2d(total as u64);
        Ok(())
    }

    struct H3CheckpointSource {
        upload: Arc<VarenaUploadContext>,
        checkpoint: Arc<Checkpoint>,
        component: String,
        tensors: Vec<BoundTensor>,
        telemetry: Arc<IoTelemetry>,
    }

    impl strassen::alloc::Source for H3CheckpointSource {
        fn fill(
            &self,
            fill: strassen::alloc::Fill,
            _consumer: Option<u64>,
        ) -> strassen::alloc::Result<Option<strassen::alloc::Pin>> {
            self.upload.zero_fill(&fill)?;
            let mut moved = 0u64;
            for tensor in &self.tensors {
                if tensor.lane == QuantLane::Int8ConvRot {
                    for part in &tensor.parts {
                        let t0 = Instant::now();
                        let read_len = if part.role == "scale"
                            && matches!(part.dtype.as_str(), "BF16" | "bf16")
                        {
                            (part.shape.first().copied().unwrap_or(0) * 2) as usize
                        } else {
                            part.length as usize
                        };
                        let mut buf = vec![0u8; read_len];
                        let loc = Location {
                            chunk: part.chunk,
                            offset: part.chunk_offset,
                            length: read_len as u64,
                        };
                        self.checkpoint.bytes_into(&loc, &mut buf).map_err(|e| {
                            strassen::alloc::Error::Source {
                                status: -1,
                                detail: e.to_string(),
                                bytes: part.length,
                            }
                        })?;
                        self.telemetry
                            .record_disk(read_len as u64, t0.elapsed().as_nanos() as u64);
                        let data = if part.role == "scale"
                            && matches!(part.dtype.as_str(), "BF16" | "bf16")
                        {
                            bf16_bytes_to_f32_bytes(&buf)
                        } else {
                            buf
                        };
                        self.upload
                            .upload_slice(&fill, part.region_offset as usize, &data)?;
                        moved += data.len() as u64;
                    }
                } else {
                    let bytes = read_checkpoint_tensor_as_bf16(
                        &self.checkpoint,
                        &self.component,
                        tensor,
                        &self.telemetry,
                    )
                    .map_err(|e| strassen::alloc::Error::Source {
                        status: -1,
                        detail: e.to_string(),
                        bytes: tensor.logical_bytes,
                    })?;
                    let off = primary_offset(tensor).map_err(|e| strassen::alloc::Error::Source {
                        status: -1,
                        detail: e.to_string(),
                        bytes: tensor.logical_bytes,
                    })?;
                    self.upload.upload_slice(&fill, off, &bytes)?;
                    moved += bytes.len() as u64;
                }
            }
            self.telemetry.record_h2d(moved);
            Ok(Some(commit_completed(fill)?))
        }

        fn ahead(&self) -> bool {
            true
        }
    }

    struct H3SyntheticSource {
        upload: Arc<VarenaUploadContext>,
        tensors: Vec<BoundTensor>,
        seed: u64,
        telemetry: Arc<IoTelemetry>,
    }

    impl strassen::alloc::Source for H3SyntheticSource {
        fn fill(
            &self,
            fill: strassen::alloc::Fill,
            _consumer: Option<u64>,
        ) -> strassen::alloc::Result<Option<strassen::alloc::Pin>> {
            fill_synthetic_region_bytes(
                &self.upload,
                &fill,
                &self.tensors,
                self.seed,
                &self.telemetry,
            )?;
            Ok(Some(commit_completed(fill)?))
        }

        fn ahead(&self) -> bool {
            true
        }
    }

    /// Fixed-VA per-rank GPU activation scratch buffers so every block's pre-attn and post-attn
    /// `CUgraphExec` captures once and replays across all denoising steps with zero reallocation.
    ///
    /// Under multi-GPU Ulysses SP (`gpus = P`), every sequence buffer is sized strictly to this
    /// rank's local shard `s_r = seq_counts[rank] ≈ S / P` (cutting activation VRAM by `1/P`).
    struct H3Scratch {
        /// `[local_video_tokens, 96]` BF16 target video latent shard `x_v`.
        video_latent: DeviceBuf,
        /// `[local_video_tokens, 96]` BF16 predicted video velocity shard `v_v`.
        video_pred: DeviceBuf,
        /// `[local_cond_video_tokens, 96]` BF16 keyframe condition latent shard (optional).
        cond_video_latent: Option<DeviceBuf>,
        /// `[local_audio_tokens, 32]` BF16 audio latent shard `x_a`.
        audio_latent: DeviceBuf,
        /// `[local_audio_tokens, 32]` BF16 predicted audio velocity shard `v_a`.
        audio_pred: DeviceBuf,
        /// `[text_tokens, 5120]` BF16 raw Qwen3-VL text conditioning (allocated only if rank owns text).
        prompt_embeds: DeviceBuf,
        /// `[text_tokens, 5376]` BF16 refined text embeddings (allocated only if rank owns text).
        refined_text: DeviceBuf,
        /// `[s_r, 5376]` BF16 local packed hidden shard.
        packed_hidden: DeviceBuf,
        /// `[work_rows, 5376]` BF16 working buffer (norm / attn_out / ff_out — non-overlapping).
        work_buf: DeviceBuf,
        /// `[work_rows, 7168]` BF16 attention Q projection shard.
        q_buf: DeviceBuf,
        /// `[work_rows, 7168]` BF16 attention K projection shard.
        k_buf: DeviceBuf,
        /// `[work_rows, 7168]` BF16 attention V projection shard.
        v_buf: DeviceBuf,
        /// `[work_rows, 7168]` BF16 attention output shard.
        attn_out: DeviceBuf,
        /// `[ff_chunk, 28672]` BF16 chunked SwiGLU gate+up intermediate.
        ff_gate_up: DeviceBuf,
        /// `[ff_chunk, 14336]` BF16 chunked SwiGLU activated intermediate.
        ff_mid: DeviceBuf,
        /// Reusable `i8` activation buffer for `int8.convrot` (`cozy_int8_rotate_quantize`).
        int8_act_q: Option<DeviceBuf>,
        /// Reusable `f32` per-row activation scales for `int8.convrot`.
        int8_act_scales: Option<DeviceBuf>,
        /// `[num_t_slots, 2688]` BF16 activated timestep embeddings (`silu(time_embedder(t))`).
        temb_silu: DeviceBuf,
        /// `[num_t_slots, 96768]` BF16 per-block AdaLN modulation parameters.
        adaln_mod: DeviceBuf,
        /// `[num_t_slots, 10752]` BF16 final `norm_out` modulation `(shift, scale)`.
        norm_out_mod: DeviceBuf,
        /// `[s_r, 48]` F32 local 3D RoPE cosine table shard.
        cos_table: DeviceBuf,
        /// `[s_r, 48]` F32 local 3D RoPE sine table shard.
        sin_table: DeviceBuf,
        /// 32 MiB reusable cuBLASLt workspace.
        cublas_ws: DeviceBuf,
        ff_chunk: usize,
        num_t_slots: usize,
    }

    impl H3Scratch {
        fn allocate(
            runtime: &CudaBlockGraphRuntime,
            cfg: &MinimaxH3Config,
            geom: &H3SequenceGeometry,
            shard: &H3RankShard,
            enable_int8: bool,
        ) -> Result<Self> {
            let h = cfg.hidden_size as usize;
            let inner = cfg.attn_inner_dim() as usize;
            let ff = cfg.ffn_dim as usize;
            let v_dim = cfg.video_patch_dim() as usize;
            let a_dim = cfg.audio_in_channels as usize;
            let txt_dim = cfg.text_dim as usize;
            let te_dim = cfg.time_embed_dim as usize;
            let adaln_dim = cfg.adaln_out_dim() as usize;
            let s_r = shard.seq_len;
            let has_text = shard.text.len > 0;
            let work_rows = if has_text {
                s_r.max(geom.text_tokens)
            } else {
                s_r
            };
            let ff_chunk = work_rows.clamp(1, MAX_FF_CHUNK_ROWS);
            let num_t_slots = if geom.condition_video_tokens > 0 { 3 } else { 2 };

            let cond_video_latent = if shard.cond_video.len > 0 {
                Some(runtime.alloc_buf(shard.cond_video.len * v_dim * 2)?)
            } else {
                None
            };

            let (int8_act_q, int8_act_scales) = if enable_int8 && s_r > 0 {
                let q_bytes = (s_r * inner).max(ff_chunk * ff);
                let sc_bytes = s_r.max(ff_chunk) * 4;
                (
                    Some(runtime.alloc_buf(q_bytes)?),
                    Some(runtime.alloc_buf(sc_bytes)?),
                )
            } else {
                (None, None)
            };

            Ok(Self {
                video_latent: runtime.alloc_buf(shard.target_video.len * v_dim * 2)?,
                video_pred: runtime.alloc_buf(shard.target_video.len * v_dim * 2)?,
                cond_video_latent,
                audio_latent: runtime.alloc_buf(shard.audio.len * a_dim * 2)?,
                audio_pred: runtime.alloc_buf(shard.audio.len * a_dim * 2)?,
                prompt_embeds: runtime.alloc_buf(if has_text {
                    geom.text_tokens * txt_dim * 2
                } else {
                    0
                })?,
                refined_text: runtime.alloc_buf(if has_text {
                    geom.text_tokens * h * 2
                } else {
                    0
                })?,
                packed_hidden: runtime.alloc_buf(s_r * h * 2)?,
                work_buf: runtime.alloc_buf(work_rows * h * 2)?,
                q_buf: runtime.alloc_buf(work_rows * inner * 2)?,
                k_buf: runtime.alloc_buf(work_rows * inner * 2)?,
                v_buf: runtime.alloc_buf(work_rows * inner * 2)?,
                attn_out: runtime.alloc_buf(work_rows * inner * 2)?,
                ff_gate_up: runtime.alloc_buf(ff_chunk * 2 * ff * 2)?,
                ff_mid: runtime.alloc_buf(ff_chunk * ff * 2)?,
                int8_act_q,
                int8_act_scales,
                temb_silu: runtime.alloc_buf(num_t_slots * te_dim * 2)?,
                adaln_mod: runtime.alloc_buf(num_t_slots * adaln_dim * 2)?,
                norm_out_mod: runtime.alloc_buf(num_t_slots * 2 * h * 2)?,
                cos_table: runtime.alloc_buf(s_r * H3_ROPE_HALF_ROTARY_DIM * 4)?,
                sin_table: runtime.alloc_buf(s_r * H3_ROPE_HALF_ROTARY_DIM * 4)?,
                cublas_ws: runtime.alloc_buf(CUBLAS_WORKSPACE_BYTES)?,
                ff_chunk,
                num_t_slots,
            })
        }

        fn total_bytes(&self) -> u64 {
            let cond = self.cond_video_latent.as_ref().map_or(0, DeviceBuf::bytes);
            let i8_q = self.int8_act_q.as_ref().map_or(0, DeviceBuf::bytes);
            let i8_s = self.int8_act_scales.as_ref().map_or(0, DeviceBuf::bytes);
            (self.video_latent.bytes()
                + self.video_pred.bytes()
                + cond
                + self.audio_latent.bytes()
                + self.audio_pred.bytes()
                + self.prompt_embeds.bytes()
                + self.refined_text.bytes()
                + self.packed_hidden.bytes()
                + self.work_buf.bytes()
                + self.q_buf.bytes()
                + self.k_buf.bytes()
                + self.v_buf.bytes()
                + self.attn_out.bytes()
                + self.ff_gate_up.bytes()
                + self.ff_mid.bytes()
                + i8_q
                + i8_s
                + self.temb_silu.bytes()
                + self.adaln_mod.bytes()
                + self.norm_out_mod.bytes()
                + self.cos_table.bytes()
                + self.sin_table.bytes()
                + self.cublas_ws.bytes()) as u64
        }
    }

    /// Contiguous modality segment inside a rank's local `packed_hidden`:
    /// `(local_start_row, row_count, t_slot, modality_tag)`.
    #[derive(Clone, Copy)]
    struct PackedSegment {
        start: usize,
        len: usize,
        t_slot: usize,
        tag: u8,
    }

    fn local_packed_segments(shard: &H3RankShard) -> Vec<PackedSegment> {
        let mut segs = Vec::with_capacity(4);
        if shard.text.len > 0 {
            segs.push(PackedSegment {
                start: shard.text.local_offset,
                len: shard.text.len,
                t_slot: 0,
                tag: H3_TEXT_TAG,
            });
        }
        if shard.cond_video.len > 0 {
            segs.push(PackedSegment {
                start: shard.cond_video.local_offset,
                len: shard.cond_video.len,
                t_slot: 2,
                tag: H3_VIDEO_TAG,
            });
        }
        if shard.audio.len > 0 {
            segs.push(PackedSegment {
                start: shard.audio.local_offset,
                len: shard.audio.len,
                t_slot: 1,
                tag: H3_AUDIO_TAG,
            });
        }
        if shard.target_video.len > 0 {
            segs.push(PackedSegment {
                start: shard.target_video.local_offset,
                len: shard.target_video.len,
                t_slot: 0,
                tag: H3_VIDEO_TAG,
            });
        }
        segs
    }

    /// Shared read-only host inputs and resolved checkpoint metadata prepared once on the main
    /// thread and borrowed by all GPU rank threads inside `std::thread::scope`.
    struct SharedBenchContext {
        model: MinimaxH3Model,
        geom: H3SequenceGeometry,
        topology: H3UlyssesTopology,
        resolved: ResolvedModelWeights,
        checkpoint: Option<Arc<Checkpoint>>,
        time_embedder: HostTimeEmbedder,
        effective_lane: QuantLane,
        sm_code: u32,
        devices: Vec<i32>,
        cos_host: Vec<f32>,
        sin_host: Vec<f32>,
        video_bytes: Vec<u8>,
        audio_bytes: Vec<u8>,
        text_bytes: Vec<u8>,
        cond_bytes: Option<Vec<u8>>,
        telemetry: Arc<IoTelemetry>,
        process_init_ms: f64,
    }

    struct RankExecutionResult {
        sm_code: u32,
        initial_upload_ms: f64,
        graph_capture_ms: f64,
        prefetch_stall_ms: f64,
        per_step_ms: Vec<f64>,
        h2d_bytes_per_step: Vec<u64>,
        mean_block_ms: f64,
        comm_ms_per_step: f64,
        sdpa_ms_per_step: f64,
        activation_bytes: u64,
        peak_vram_bytes: u64,
        total_vram_bytes: u64,
        evictions: u64,
        video_latent_shard: Vec<u8>,
        audio_latent_shard: Vec<u8>,
    }

    /// Per-GPU rank executor owning its CUDA context, `varena` regions, activation scratch,
    /// optional `UlyssesRankWorkspace`, `cuBLASLt`, and `H3PtxOps`.
    ///
    /// Field declaration order guarantees GPU resources drop BEFORE `runtime` releases the primary
    /// CUDA context, and `Drop` destroys all `CUgraphExec` handles first while every fatbin/module
    /// is still loaded.
    struct H3RankExecutor {
        shard: H3RankShard,
        sms: i32,
        scratch: H3Scratch,
        ulysses_ws: Option<UlyssesRankWorkspace>,
        blocks: Vec<H3BoundRegion>,
        pinned: H3BoundRegion,
        ptx: H3PtxOps,
        cublas: CublasLt,
        telemetry: Arc<IoTelemetry>,
        initial_upload_ms: f64,
        use_varena: bool,
        use_graphs: bool,
        varena_device: Option<&'static strassen::alloc::Device>,
        runtime: CudaBlockGraphRuntime,
    }

    impl Drop for H3RankExecutor {
        fn drop(&mut self) {
            self.runtime.destroy_block_graphs();
        }
    }

    impl H3RankExecutor {
        fn build(
            rank: usize,
            dev: i32,
            config: &H3BenchConfig,
            shared: &SharedBenchContext,
        ) -> Result<Self> {
            let upload_t0 = Instant::now();
            let shard = shared.topology.shards[rank].clone();
            let block_count = shared.resolved.blocks.len();

            // 2 graph slots per block: `2 * i` = pre-attn, `2 * i + 1` = post-attn.
            let runtime = CudaBlockGraphRuntime::new_on_device(dev, block_count * 2)?;
            runtime.make_current()?;
            let sms = runtime.sm_count()?;
            let cublas = CublasLt::load()?;
            let ptx = H3PtxOps::load(&runtime)?;
            let varena_device = if config.use_varena {
                Some(strassen::alloc::Device::open(dev).map_err(map_varena_err)?)
            } else {
                None
            };
            let telemetry = Arc::new(IoTelemetry::default());

            // Bind pinned shared (+ refiner) region & 50 streamed transformer block regions.
            let set_name = shared.model.variant_name();
            let (pinned, blocks) = if let Some(vdev) = varena_device {
                let upload = Arc::new(VarenaUploadContext::from_runtime(&runtime)?);
                let bind_varena =
                    |layout: BlockRegionLayout, seed: u64| -> Result<H3BoundRegion> {
                        let tensors = build_tensor_offsets(&layout);
                        let aligned_len = usize::try_from(layout.aligned_bytes).map_err(|_| {
                            MinimaxH3Error::Runtime(format!(
                                "region {:?} size {} exceeds usize",
                                layout.name, layout.aligned_bytes
                            ))
                        })?;
                        let source: Arc<dyn strassen::alloc::Source> = match &shared.checkpoint {
                            Some(ck) => Arc::new(H3CheckpointSource {
                                upload: Arc::clone(&upload),
                                checkpoint: Arc::clone(ck),
                                component: shared.resolved.component.clone(),
                                tensors: layout.tensors.clone(),
                                telemetry: Arc::clone(&telemetry),
                            }),
                            None => Arc::new(H3SyntheticSource {
                                upload: Arc::clone(&upload),
                                tensors: layout.tensors.clone(),
                                seed,
                                telemetry: Arc::clone(&telemetry),
                            }),
                        };
                        let region = vdev
                            .region_in(aligned_len.max(256), source, Some(&set_name))
                            .map_err(map_varena_err)?;
                        let stable_va = region.ptr();
                        Ok(H3BoundRegion {
                            name: layout.name,
                            stable_va,
                            tensors,
                            backing: H3RegionBacking::Varena(region),
                        })
                    };
                let pinned = bind_varena(shared.resolved.pinned.clone(), config.seed)?;
                let mut blocks = Vec::with_capacity(block_count);
                for (i, layout) in shared.resolved.blocks.iter().enumerate() {
                    blocks.push(bind_varena(
                        layout.clone(),
                        config.seed.wrapping_add((i as u64 + 1) * 1009),
                    )?);
                }
                (pinned, blocks)
            } else {
                let bind_standalone =
                    |layout: BlockRegionLayout, seed: u64| -> Result<H3BoundRegion> {
                        let tensors = build_tensor_offsets(&layout);
                        let aligned_len = usize::try_from(layout.aligned_bytes).map_err(|_| {
                            MinimaxH3Error::Runtime(format!(
                                "region {:?} size {} exceeds usize",
                                layout.name, layout.aligned_bytes
                            ))
                        })?;
                        let buf = runtime.alloc_buf(aligned_len.max(256))?;
                        buf.zero_async(runtime.copy_stream_handle())?;
                        runtime.sync_copy()?;
                        match &shared.checkpoint {
                            Some(ck) => {
                                let mut moved = 0u64;
                                for tensor in &layout.tensors {
                                    if tensor.lane == QuantLane::Int8ConvRot {
                                        for part in &tensor.parts {
                                            let t0 = Instant::now();
                                            let read_len = if part.role == "scale"
                                                && matches!(part.dtype.as_str(), "BF16" | "bf16")
                                            {
                                                (part.shape.first().copied().unwrap_or(0) * 2)
                                                    as usize
                                            } else {
                                                part.length as usize
                                            };
                                            let mut raw = vec![0u8; read_len];
                                            let loc = Location {
                                                chunk: part.chunk,
                                                offset: part.chunk_offset,
                                                length: read_len as u64,
                                            };
                                            ck.bytes_into(&loc, &mut raw)?;
                                            telemetry.record_disk(
                                                read_len as u64,
                                                t0.elapsed().as_nanos() as u64,
                                            );
                                            let data = if part.role == "scale"
                                                && matches!(part.dtype.as_str(), "BF16" | "bf16")
                                            {
                                                bf16_bytes_to_f32_bytes(&raw)
                                            } else {
                                                raw
                                            };
                                            buf.upload_at_sync(
                                                part.region_offset as usize,
                                                &data,
                                                runtime.copy_stream_handle(),
                                            )?;
                                            moved += data.len() as u64;
                                        }
                                    } else {
                                        let bytes = read_checkpoint_tensor_as_bf16(
                                            ck,
                                            &shared.resolved.component,
                                            tensor,
                                            &telemetry,
                                        )?;
                                        let off = primary_offset(tensor)?;
                                        buf.upload_at_sync(
                                            off,
                                            &bytes,
                                            runtime.copy_stream_handle(),
                                        )?;
                                        moved += bytes.len() as u64;
                                    }
                                }
                                telemetry.record_h2d(moved);
                            }
                            None => {
                                let tile = deterministic_bf16_vec(
                                    seed,
                                    aligned_len.min(4 * 1024 * 1024) / 2,
                                    0.005,
                                );
                                let mut off = 0usize;
                                while off < aligned_len {
                                    let n = (aligned_len - off).min(tile.len());
                                    buf.upload_at_sync(
                                        off,
                                        &tile[..n],
                                        runtime.copy_stream_handle(),
                                    )?;
                                    off += n;
                                }
                                let i8_tile = deterministic_i8_bytes(
                                    seed ^ 0x494E_5438_0001,
                                    4 * 1024 * 1024,
                                    32,
                                );
                                for tensor in &layout.tensors {
                                    if tensor.lane == QuantLane::Int8ConvRot {
                                        for part in &tensor.parts {
                                            let part_off = part.region_offset as usize;
                                            let part_len = part.length as usize;
                                            if part.role == "scale" {
                                                let rows = part_len / 4;
                                                let scale_bytes =
                                                    f32_constant_bytes(0.005_f32 / 32.0_f32, rows);
                                                buf.upload_at_sync(
                                                    part_off,
                                                    &scale_bytes,
                                                    runtime.copy_stream_handle(),
                                                )?;
                                            } else {
                                                let mut cur = 0usize;
                                                while cur < part_len {
                                                    let n = (part_len - cur).min(i8_tile.len());
                                                    buf.upload_at_sync(
                                                        part_off + cur,
                                                        &i8_tile[..n],
                                                        runtime.copy_stream_handle(),
                                                    )?;
                                                    cur += n;
                                                }
                                            }
                                        }
                                    } else if tensor.logical_shape.len() == 1 {
                                        let elems = tensor.logical_shape[0] as usize;
                                        let val = if tensor.key.ends_with(".bias") {
                                            0.0_f32
                                        } else {
                                            1.0_f32
                                        };
                                        let bytes = bf16_constant_bytes(val, elems);
                                        let off = primary_offset(tensor)?;
                                        buf.upload_at_sync(
                                            off,
                                            &bytes,
                                            runtime.copy_stream_handle(),
                                        )?;
                                    }
                                }
                                telemetry.record_h2d(aligned_len as u64);
                            }
                        }
                        let stable_va = buf.ptr();
                        Ok(H3BoundRegion {
                            name: layout.name,
                            stable_va,
                            tensors,
                            backing: H3RegionBacking::Standalone(buf),
                        })
                    };
                let pinned = bind_standalone(shared.resolved.pinned.clone(), config.seed)?;
                let mut blocks = Vec::with_capacity(block_count);
                for (i, layout) in shared.resolved.blocks.iter().enumerate() {
                    blocks.push(bind_standalone(
                        layout.clone(),
                        config.seed.wrapping_add((i as u64 + 1) * 1009),
                    )?);
                }
                (pinned, blocks)
            };

            let enable_int8 = shared.effective_lane == QuantLane::Int8ConvRot;
            let scratch =
                H3Scratch::allocate(&runtime, &shared.model.config, &shared.geom, &shard, enable_int8)?;
            let ulysses_ws = if shared.topology.plan.world_size() > 1 {
                Some(UlyssesRankWorkspace::new(
                    &runtime,
                    shared.topology.plan.clone(),
                    rank,
                    2,
                )?)
            } else {
                None
            };

            // Upload ONLY this rank's local RoPE tables & modality latent slices.
            let copy_stream = runtime.copy_stream_handle();
            if shard.seq_len > 0 {
                let rope_start = shard.seq_offset * H3_ROPE_HALF_ROTARY_DIM;
                let rope_end = (shard.seq_offset + shard.seq_len) * H3_ROPE_HALF_ROTARY_DIM;
                upload_f32_slice(&scratch.cos_table, &shared.cos_host[rope_start..rope_end], copy_stream)?;
                upload_f32_slice(&scratch.sin_table, &shared.sin_host[rope_start..rope_end], copy_stream)?;
            }

            let v_row_bytes = (shared.model.config.video_patch_dim() as usize) * 2;
            if shard.target_video.len > 0 {
                let lo = shard.target_video.modality_offset * v_row_bytes;
                let hi = lo + shard.target_video.len * v_row_bytes;
                scratch
                    .video_latent
                    .upload_sync(&shared.video_bytes[lo..hi], copy_stream)?;
            }

            let a_row_bytes = (shared.model.config.audio_in_channels as usize) * 2;
            if shard.audio.len > 0 {
                let lo = shard.audio.modality_offset * a_row_bytes;
                let hi = lo + shard.audio.len * a_row_bytes;
                scratch
                    .audio_latent
                    .upload_sync(&shared.audio_bytes[lo..hi], copy_stream)?;
            }

            if shard.text.len > 0 {
                scratch
                    .prompt_embeds
                    .upload_sync(&shared.text_bytes, copy_stream)?;
            }

            if let (Some(cond_buf), Some(cond_all)) =
                (&scratch.cond_video_latent, &shared.cond_bytes)
                && shard.cond_video.len > 0
            {
                let lo = shard.cond_video.modality_offset * v_row_bytes;
                let hi = lo + shard.cond_video.len * v_row_bytes;
                cond_buf.upload_sync(&cond_all[lo..hi], copy_stream)?;
            }

            let initial_upload_ms = upload_t0.elapsed().as_secs_f64() * 1000.0;

            Ok(Self {
                shard,
                sms,
                scratch,
                ulysses_ws,
                blocks,
                pinned,
                ptx,
                cublas,
                telemetry,
                initial_upload_ms,
                use_varena: varena_device.is_some(),
                use_graphs: config.use_graphs,
                varena_device,
                runtime,
            })
        }

        fn execute(
            &mut self,
            shared: &SharedBenchContext,
            schedule: &H3DualSchedule,
            ops: &StrassenKernelOps,
            comm: Option<&NcclRankComm<'_>>,
            barrier: &AbortableBarrier,
        ) -> Result<RankExecutionResult> {
            self.runtime.make_current()?;
            let eval_count = schedule.num_evaluations();
            let sm_code = self.runtime.sm_code()?;
            let segments = local_packed_segments(&self.shard);
            let plan = &shared.topology.plan;
            let world_size = plan.world_size();
            let head_dim = shared.model.config.attention_head_dim as i32;
            let total_tokens_i32 = i32::try_from(shared.geom.total_tokens)
                .map_err(|_| MinimaxH3Error::Config("total_tokens overflows i32".into()))?;

            let mut per_step_ms = Vec::with_capacity(eval_count);
            let mut h2d_bytes_per_step = Vec::with_capacity(eval_count);
            let mut graph_capture_ms = 0.0_f64;
            let mut prefetch_stall_ms = 0.0_f64;
            let mut block_replay_sum_ms = 0.0_f64;
            let mut block_replay_count = 0usize;
            let mut total_comm_ms = 0.0_f64;
            let mut total_sdpa_ms = 0.0_f64;
            let mut measured_steps = 0usize;
            let mut peak_vram_bytes = 0u64;
            let mut total_vram_bytes = 0u64;

            // Preallocate 6 timing events per block:
            // [block_start, fwd_start, fwd_end, sdpa_end, inv_end, block_end].
            let mut block_events = Vec::with_capacity(self.blocks.len());
            for _ in 0..self.blocks.len() {
                block_events.push((
                    self.runtime.timing_event()?,
                    self.runtime.timing_event()?,
                    self.runtime.timing_event()?,
                    self.runtime.timing_event()?,
                    self.runtime.timing_event()?,
                    self.runtime.timing_event()?,
                ));
            }

            // 1. Refine text embeddings ONCE before the denoising loop (only on ranks owning text).
            prefetch_stall_ms += self.run_text_refiner(shared, ops)?;
            self.runtime.sync_compute()?;

            // Align all GPU ranks before entering step 0.
            barrier.wait()?;

            for step_idx in 0..eval_count {
                barrier.wait()?;
                let step_t0 = Instant::now();
                let h2d_before = self.telemetry.snapshot_h2d();
                let measure_block = step_idx > 0 || eval_count == 1;
                let sample_vram = step_idx == 0;

                let t_video = schedule.video.timesteps[step_idx];
                let t_audio = schedule.audio.timesteps[step_idx];

                // 2. Upload step timestep embeddings + pack this rank's local hidden shard.
                prefetch_stall_ms += self.run_step_prefix(shared, t_video, t_audio)?;

                // 3. Execute all 50 main transformer blocks with varena VMM streaming,
                //    per-block pre/post CUgraphExec, and fused Ulysses NCCL All-to-All + SDPA.
                for (block_idx, (ev_blk_s, ev_fwd_s, ev_fwd_e, ev_sdpa_e, ev_inv_e, ev_blk_e)) in
                    block_events.iter().enumerate()
                {
                    let compute_stream = self.runtime.compute_stream_handle();
                    let (_pin, stall_ms) = self.blocks[block_idx].acquire_pin(compute_stream)?;
                    prefetch_stall_ms += stall_ms;

                    let pre_slot = block_idx * 2;
                    let post_slot = block_idx * 2 + 1;

                    if self.use_graphs && self.runtime.block_graph(pre_slot).is_none() {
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
                        let cfg = &shared.model.config;
                        let s_r = self.shard.seq_len;
                        let scratch = &self.scratch;
                        let cublas = &self.cublas;
                        let ptx = &self.ptx;
                        let sms = self.sms;
                        self.runtime.capture_block_graph(pre_slot, || {
                            record_h3_block_pre_attn(
                                block_idx,
                                cfg,
                                s_r,
                                &segments,
                                block,
                                scratch,
                                cublas,
                                ops,
                                ptx,
                                sms,
                                compute_stream,
                            )
                            .map_err(|e| strassen::Error::Kernel(e.to_string()))
                        })?;
                        self.runtime.capture_block_graph(post_slot, || {
                            record_h3_block_post_attn(
                                block_idx,
                                cfg,
                                s_r,
                                &segments,
                                block,
                                scratch,
                                cublas,
                                ops,
                                ptx,
                                sms,
                                compute_stream,
                            )
                            .map_err(|e| strassen::Error::Kernel(e.to_string()))
                        })?;
                        graph_capture_ms += cap_t0.elapsed().as_secs_f64() * 1000.0;
                        drop(cap_guard);
                    }

                    if measure_block {
                        ev_blk_s.record(compute_stream)?;
                    }

                    // 3a. Pre-attention (AdaLN + norm1 + QKV GEMM + QK RMSNorm + partial 3D RoPE)
                    if self.use_graphs {
                        self.runtime.launch_block_graph(pre_slot)?;
                    } else {
                        record_h3_block_pre_attn(
                            block_idx,
                            &shared.model.config,
                            self.shard.seq_len,
                            &segments,
                            &self.blocks[block_idx],
                            &self.scratch,
                            &self.cublas,
                            ops,
                            &self.ptx,
                            self.sms,
                            compute_stream,
                        )?;
                    }

                    // 3b. Forward Ulysses All-to-All: `[S_r, 56, 128] -> [S, H_r, 128]`
                    if measure_block {
                        ev_fwd_s.record(compute_stream)?;
                    }
                    if let Some(ref ws) = self.ulysses_ws {
                        ws.all_to_all_qkv_seq_to_heads(
                            &self.runtime,
                            comm,
                            self.scratch.q_buf.ptr(),
                            self.scratch.k_buf.ptr(),
                            self.scratch.v_buf.ptr(),
                        )?;
                    }
                    if measure_block {
                        ev_fwd_e.record(compute_stream)?;
                    }

                    // 3c. Full-sequence SDPA on this rank's owned heads (`56 / P` heads over `S`),
                    //     preferring optional `cudnn_sdpa_bf16` when exported else `flash_sdpa_bf16`.
                    if let Some(ref ws) = self.ulysses_ws {
                        let h_r = self.shard.head_count;
                        if h_r > 0 {
                            let stride = (h_r * (head_dim as usize)) as i64;
                            ops.sdpa_bf16(
                                ws.q_heads().ptr(),
                                ws.k_heads().ptr(),
                                ws.v_heads().ptr(),
                                ws.o_heads().ptr(),
                                1,
                                h_r as i32,
                                total_tokens_i32,
                                total_tokens_i32,
                                head_dim,
                                stride,
                                stride,
                                stride,
                                stride,
                                0.0,
                                compute_stream,
                            )?;
                        }
                    } else {
                        let heads = shared.model.config.num_attention_heads as i32;
                        let inner = shared.model.config.attn_inner_dim() as i64;
                        ops.sdpa_bf16(
                            self.scratch.q_buf.ptr(),
                            self.scratch.k_buf.ptr(),
                            self.scratch.v_buf.ptr(),
                            self.scratch.attn_out.ptr(),
                            1,
                            heads,
                            total_tokens_i32,
                            total_tokens_i32,
                            head_dim,
                            inner,
                            inner,
                            inner,
                            inner,
                            0.0,
                            compute_stream,
                        )?;
                    }
                    if measure_block {
                        ev_sdpa_e.record(compute_stream)?;
                    }

                    // 3d. Inverse Ulysses All-to-All: `[S, H_r, 128] -> [S_r, 56, 128]`
                    if let Some(ref ws) = self.ulysses_ws {
                        ws.all_to_all_heads_to_seq(
                            &self.runtime,
                            comm,
                            ws.o_heads().ptr(),
                            self.scratch.attn_out.ptr(),
                        )?;
                    }
                    if measure_block {
                        ev_inv_e.record(compute_stream)?;
                    }

                    // 3e. Post-attention (O-proj + gated residual + norm2 + chunked SwiGLU + residual)
                    if self.use_graphs {
                        self.runtime.launch_block_graph(post_slot)?;
                    } else {
                        record_h3_block_post_attn(
                            block_idx,
                            &shared.model.config,
                            self.shard.seq_len,
                            &segments,
                            &self.blocks[block_idx],
                            &self.scratch,
                            &self.cublas,
                            ops,
                            &self.ptx,
                            self.sms,
                            compute_stream,
                        )?;
                    }

                    if measure_block {
                        ev_blk_e.record(compute_stream)?;
                    }

                    if sample_vram && let Ok((free, total)) = self.runtime.mem_info() {
                        total_vram_bytes = total as u64;
                        let used = total.saturating_sub(free) as u64;
                        if used > peak_vram_bytes {
                            peak_vram_bytes = used;
                        }
                    }
                }

                // 4. Final norm_out + proj_out / audio_proj_out + exact dual-modality Euler steps
                //    on this rank's local video/audio slices.
                let v_sigma_t = 1.0_f32 - t_video;
                let v_ratio = schedule.video.sigmas[step_idx + 1] / schedule.video.sigmas[step_idx];
                let a_sigma_t = 1.0_f32 - t_audio;
                let a_ratio = schedule.audio.sigmas[step_idx + 1] / schedule.audio.sigmas[step_idx];
                prefetch_stall_ms += self.run_step_suffix_and_euler(
                    shared, ops, v_sigma_t, v_ratio, a_sigma_t, a_ratio,
                )?;

                self.runtime.sync_compute()?;
                per_step_ms.push(step_t0.elapsed().as_secs_f64() * 1000.0);
                h2d_bytes_per_step.push(self.telemetry.snapshot_h2d().saturating_sub(h2d_before));

                if measure_block {
                    measured_steps += 1;
                    for (ev_blk_s, ev_fwd_s, ev_fwd_e, ev_sdpa_e, ev_inv_e, ev_blk_e) in
                        &block_events
                    {
                        block_replay_sum_ms += f64::from(ev_blk_e.elapsed_ms_since(ev_blk_s)?);
                        block_replay_count += 1;
                        if world_size > 1 {
                            total_comm_ms += f64::from(ev_fwd_e.elapsed_ms_since(ev_fwd_s)?)
                                + f64::from(ev_inv_e.elapsed_ms_since(ev_sdpa_e)?);
                        }
                        total_sdpa_ms += f64::from(ev_sdpa_e.elapsed_ms_since(ev_fwd_e)?);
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

            // Download this rank's local denoised video & audio latent shards.
            let mut video_latent_shard = vec![0u8; self.scratch.video_latent.bytes()];
            if !video_latent_shard.is_empty() {
                self.scratch
                    .video_latent
                    .download_sync(&mut video_latent_shard, self.runtime.compute_stream_handle())?;
            }

            let mut audio_latent_shard = vec![0u8; self.scratch.audio_latent.bytes()];
            if !audio_latent_shard.is_empty() {
                self.scratch
                    .audio_latent
                    .download_sync(&mut audio_latent_shard, self.runtime.compute_stream_handle())?;
            }

            let evictions = self
                .varena_device
                .and_then(|vdev| vdev.stats().ok())
                .map_or(0, |st| st.evictions);

            // Fold rank I/O telemetry into shared totals.
            shared.telemetry.disk_bytes_read.fetch_add(
                self.telemetry.disk_bytes_read.load(Ordering::Relaxed),
                Ordering::Relaxed,
            );
            shared.telemetry.disk_load_ns.fetch_add(
                self.telemetry.disk_load_ns.load(Ordering::Relaxed),
                Ordering::Relaxed,
            );
            shared.telemetry.h2d_bytes_moved.fetch_add(
                self.telemetry.h2d_bytes_moved.load(Ordering::Relaxed),
                Ordering::Relaxed,
            );

            let mean_block_ms = if block_replay_count > 0 {
                block_replay_sum_ms / (block_replay_count as f64)
            } else {
                0.0
            };
            let measured_f = measured_steps.max(1) as f64;
            let activation_bytes = self.scratch.total_bytes()
                + self
                    .ulysses_ws
                    .as_ref()
                    .map_or(0, |ws| ws.allocated_bytes() as u64);

            Ok(RankExecutionResult {
                sm_code,
                initial_upload_ms: self.initial_upload_ms,
                graph_capture_ms,
                prefetch_stall_ms,
                per_step_ms,
                h2d_bytes_per_step,
                mean_block_ms,
                comm_ms_per_step: total_comm_ms / measured_f,
                sdpa_ms_per_step: total_sdpa_ms / measured_f,
                activation_bytes,
                peak_vram_bytes,
                total_vram_bytes,
                evictions,
                video_latent_shard,
                audio_latent_shard,
            })
        }

        /// Run `context_embedder` + 2 `token_refiner` blocks + `token_refiner.final_norm` once
        /// (only on ranks whose sequence shard overlaps `[0..text_tokens)`).
        fn run_text_refiner(
            &self,
            shared: &SharedBenchContext,
            ops: &StrassenKernelOps,
        ) -> Result<f64> {
            if self.shard.text.len == 0 {
                return Ok(0.0);
            }
            let stream = self.runtime.compute_stream_handle();
            let (_pin, stall_ms) = self.pinned.acquire_pin(stream)?;
            let cfg = &shared.model.config;
            let h = cfg.hidden_size as usize;
            let inner = cfg.attn_inner_dim() as usize;
            let ff = cfg.ffn_dim as usize;
            let heads = cfg.num_attention_heads as i32;
            let head_dim = cfg.attention_head_dim as i32;
            let t_len = shared.geom.text_tokens;

            // 1. context_embedder: [T, 5120] -> [T, 5376] + bias
            self.cublas.linear_bf16(
                self.scratch.prompt_embeds.ptr(),
                self.pinned.tensor_va("context_embedder.weight")?,
                self.scratch.refined_text.ptr(),
                t_len,
                h,
                cfg.text_dim as usize,
                &self.scratch.cublas_ws,
                stream,
            )?;
            self.ptx.add_bias_bf16(
                self.scratch.refined_text.ptr(),
                self.pinned.tensor_va("context_embedder.bias")?,
                t_len as i64,
                h as i32,
                stream,
            )?;

            // 2. Token refiner blocks (plain pre-norm self-attention + SwiGLU FFN; no AdaLN, no RoPE).
            for r_idx in 0..cfg.num_refiner_layers {
                let p = format!("token_refiner.refiner_blocks.{r_idx}");
                ops.rms_norm_bf16(
                    self.scratch.refined_text.ptr(),
                    Some(self.pinned.tensor_va(&format!("{p}.norm1.weight"))?),
                    self.scratch.work_buf.ptr(),
                    t_len as i64,
                    h as i32,
                    cfg.norm_eps,
                    stream,
                )?;
                self.cublas.linear_bf16(
                    self.scratch.work_buf.ptr(),
                    self.pinned.tensor_va(&format!("{p}.attn.to_q.weight"))?,
                    self.scratch.q_buf.ptr(),
                    t_len,
                    inner,
                    h,
                    &self.scratch.cublas_ws,
                    stream,
                )?;
                self.cublas.linear_bf16(
                    self.scratch.work_buf.ptr(),
                    self.pinned.tensor_va(&format!("{p}.attn.to_k.weight"))?,
                    self.scratch.k_buf.ptr(),
                    t_len,
                    inner,
                    h,
                    &self.scratch.cublas_ws,
                    stream,
                )?;
                self.cublas.linear_bf16(
                    self.scratch.work_buf.ptr(),
                    self.pinned.tensor_va(&format!("{p}.attn.to_v.weight"))?,
                    self.scratch.v_buf.ptr(),
                    t_len,
                    inner,
                    h,
                    &self.scratch.cublas_ws,
                    stream,
                )?;
                ops.qk_rms_norm_bf16(
                    self.scratch.q_buf.ptr(),
                    self.pinned.tensor_va(&format!("{p}.attn.norm_q.weight"))?,
                    self.scratch.q_buf.ptr(),
                    t_len as i64,
                    heads,
                    head_dim,
                    inner as i64,
                    cfg.qk_norm_eps,
                    stream,
                )?;
                ops.qk_rms_norm_bf16(
                    self.scratch.k_buf.ptr(),
                    self.pinned.tensor_va(&format!("{p}.attn.norm_k.weight"))?,
                    self.scratch.k_buf.ptr(),
                    t_len as i64,
                    heads,
                    head_dim,
                    inner as i64,
                    cfg.qk_norm_eps,
                    stream,
                )?;
                ops.sdpa_bf16(
                    self.scratch.q_buf.ptr(),
                    self.scratch.k_buf.ptr(),
                    self.scratch.v_buf.ptr(),
                    self.scratch.attn_out.ptr(),
                    1,
                    heads,
                    t_len as i32,
                    t_len as i32,
                    head_dim,
                    inner as i64,
                    inner as i64,
                    inner as i64,
                    inner as i64,
                    0.0,
                    stream,
                )?;
                self.cublas.linear_bf16(
                    self.scratch.attn_out.ptr(),
                    self.pinned.tensor_va(&format!("{p}.attn.to_out.0.weight"))?,
                    self.scratch.work_buf.ptr(),
                    t_len,
                    h,
                    inner,
                    &self.scratch.cublas_ws,
                    stream,
                )?;
                ops.fused_gate_residual_bf16(
                    self.scratch.refined_text.ptr(),
                    self.scratch.refined_text.ptr(),
                    self.scratch.work_buf.ptr(),
                    None,
                    t_len as i64,
                    h as i32,
                    0,
                    stream,
                )?;

                ops.rms_norm_bf16(
                    self.scratch.refined_text.ptr(),
                    Some(self.pinned.tensor_va(&format!("{p}.norm2.weight"))?),
                    self.scratch.work_buf.ptr(),
                    t_len as i64,
                    h as i32,
                    cfg.norm_eps,
                    stream,
                )?;
                let w_ff0 = LinearWeightVa {
                    weight: self
                        .pinned
                        .tensor_va(&format!("{p}.ff.net.0.proj.weight"))?,
                    scale: None,
                };
                let w_ff2 = LinearWeightVa {
                    weight: self.pinned.tensor_va(&format!("{p}.ff.net.2.weight"))?,
                    scale: None,
                };
                run_chunked_swiglu_ffn(
                    self.scratch.work_buf.ptr(),
                    self.scratch.work_buf.ptr(),
                    w_ff0,
                    w_ff2,
                    t_len,
                    h,
                    ff,
                    self.scratch.ff_chunk,
                    &self.scratch,
                    &self.cublas,
                    ops,
                    self.sms,
                    stream,
                )?;
                ops.fused_gate_residual_bf16(
                    self.scratch.refined_text.ptr(),
                    self.scratch.refined_text.ptr(),
                    self.scratch.work_buf.ptr(),
                    None,
                    t_len as i64,
                    h as i32,
                    0,
                    stream,
                )?;
            }

            // 3. token_refiner.final_norm (in-place RMSNorm).
            ops.rms_norm_bf16(
                self.scratch.refined_text.ptr(),
                Some(self.pinned.tensor_va("token_refiner.final_norm.weight")?),
                self.scratch.refined_text.ptr(),
                t_len as i64,
                h as i32,
                cfg.final_norm_eps,
                stream,
            )?;
            Ok(stall_ms)
        }

        /// Upload exact FP32-computed `silu(time_embedder(t))` slots and project ONLY this rank's
        /// local modality slices into `packed_hidden[0..s_r]`.
        fn run_step_prefix(
            &self,
            shared: &SharedBenchContext,
            t_video: f32,
            t_audio: f32,
        ) -> Result<f64> {
            let stream = self.runtime.compute_stream_handle();
            let (_pin, stall_ms) = self.pinned.acquire_pin(stream)?;
            let cfg = &shared.model.config;
            let h = cfg.hidden_size as usize;
            let v_dim = cfg.video_patch_dim() as usize;
            let a_dim = cfg.audio_in_channels as usize;

            // 1. Exact FP32 `time_embedder` + `silu(temb)` uploaded as `[num_t_slots, 2688]` BF16.
            let mut temb_bytes =
                Vec::with_capacity(self.scratch.num_t_slots * (cfg.time_embed_dim as usize) * 2);
            temb_bytes.extend_from_slice(&shared.time_embedder.embed_silu_bf16(t_video));
            temb_bytes.extend_from_slice(&shared.time_embedder.embed_silu_bf16(t_audio));
            if self.scratch.num_t_slots == 3 {
                temb_bytes.extend_from_slice(
                    &shared
                        .time_embedder
                        .embed_silu_bf16(t_video.max(H3_KEYFRAME_NOISE_AUG)),
                );
            }
            self.scratch.temb_silu.upload_sync(&temb_bytes, stream)?;

            // 2. Copy local text slice from `refined_text` into `packed_hidden`.
            if self.shard.text.len > 0 {
                let src = self
                    .scratch
                    .refined_text
                    .ptr_at(self.shard.text.modality_offset * h * 2)?;
                let dst = self
                    .scratch
                    .packed_hidden
                    .ptr_at(self.shard.text.local_offset * h * 2)?;
                self.ptx
                    .copy_dtod_async(dst, src, self.shard.text.len * h * 2, stream)?;
            }

            // 3. Project optional local keyframe condition video rows.
            let w_proj_in = self.pinned.tensor_va("proj_in.weight")?;
            let b_proj_in = self.pinned.tensor_va("proj_in.bias")?;
            if let Some(ref cond_buf) = self.scratch.cond_video_latent
                && self.shard.cond_video.len > 0
            {
                let cond_dst = self
                    .scratch
                    .packed_hidden
                    .ptr_at(self.shard.cond_video.local_offset * h * 2)?;
                self.cublas.linear_bf16(
                    cond_buf.ptr(),
                    w_proj_in,
                    cond_dst,
                    self.shard.cond_video.len,
                    h,
                    v_dim,
                    &self.scratch.cublas_ws,
                    stream,
                )?;
                self.ptx.add_bias_bf16(
                    cond_dst,
                    b_proj_in,
                    self.shard.cond_video.len as i64,
                    h as i32,
                    stream,
                )?;
            }

            // 4. Project local audio latents.
            if self.shard.audio.len > 0 {
                let audio_dst = self
                    .scratch
                    .packed_hidden
                    .ptr_at(self.shard.audio.local_offset * h * 2)?;
                self.cublas.linear_bf16(
                    self.scratch.audio_latent.ptr(),
                    self.pinned.tensor_va("audio_proj_in.weight")?,
                    audio_dst,
                    self.shard.audio.len,
                    h,
                    a_dim,
                    &self.scratch.cublas_ws,
                    stream,
                )?;
                self.ptx.add_bias_bf16(
                    audio_dst,
                    self.pinned.tensor_va("audio_proj_in.bias")?,
                    self.shard.audio.len as i64,
                    h as i32,
                    stream,
                )?;
            }

            // 5. Project local target video latents.
            if self.shard.target_video.len > 0 {
                let video_dst = self
                    .scratch
                    .packed_hidden
                    .ptr_at(self.shard.target_video.local_offset * h * 2)?;
                self.cublas.linear_bf16(
                    self.scratch.video_latent.ptr(),
                    w_proj_in,
                    video_dst,
                    self.shard.target_video.len,
                    h,
                    v_dim,
                    &self.scratch.cublas_ws,
                    stream,
                )?;
                self.ptx.add_bias_bf16(
                    video_dst,
                    b_proj_in,
                    self.shard.target_video.len as i64,
                    h as i32,
                    stream,
                )?;
            }

            Ok(stall_ms)
        }

        /// Final `norm_out` + `proj_out` / `audio_proj_out` + dual-modality Euler steps on ONLY
        /// this rank's local target video and audio rows.
        #[allow(clippy::too_many_arguments)]
        fn run_step_suffix_and_euler(
            &self,
            shared: &SharedBenchContext,
            ops: &StrassenKernelOps,
            video_sigma_t: f32,
            video_ratio: f32,
            audio_sigma_t: f32,
            audio_ratio: f32,
        ) -> Result<f64> {
            if self.shard.target_video.len == 0 && self.shard.audio.len == 0 {
                return Ok(0.0);
            }
            let stream = self.runtime.compute_stream_handle();
            let (_pin, stall_ms) = self.pinned.acquire_pin(stream)?;
            let cfg = &shared.model.config;
            let h = cfg.hidden_size as usize;
            let h_bytes = (h * 2) as u64;
            let te_dim = cfg.time_embed_dim as usize;
            let v_dim = cfg.video_patch_dim() as usize;
            let a_dim = cfg.audio_in_channels as usize;

            // 1. Compute `norm_out.linear(silu(temb)) + bias` -> `[num_t_slots, 2 * H]` (`shift, scale`).
            self.cublas.linear_bf16(
                self.scratch.temb_silu.ptr(),
                self.pinned.tensor_va("norm_out.linear.weight")?,
                self.scratch.norm_out_mod.ptr(),
                self.scratch.num_t_slots,
                2 * h,
                te_dim,
                &self.scratch.cublas_ws,
                stream,
            )?;
            self.ptx.add_bias_bf16(
                self.scratch.norm_out_mod.ptr(),
                self.pinned.tensor_va("norm_out.linear.bias")?,
                self.scratch.num_t_slots as i64,
                (2 * h) as i32,
                stream,
            )?;

            let norm_out_w = self.pinned.tensor_va("norm_out.norm.weight")?;

            // 2. Local target video rows: `norm_out` (slot 0) -> `proj_out` + bias -> video Euler step.
            if self.shard.target_video.len > 0 {
                let v_hidden = self
                    .scratch
                    .packed_hidden
                    .ptr_at(self.shard.target_video.local_offset * h * 2)?;
                let v_normed = self.scratch.work_buf.ptr();
                let v_shift = self.scratch.norm_out_mod.ptr();
                let v_scale = v_shift + h_bytes;
                if ops.has_fused_adaln_rmsnorm() {
                    ops.fused_adaln_rmsnorm_bf16(
                        v_normed,
                        v_hidden,
                        Some(norm_out_w),
                        Some(v_shift),
                        Some(v_scale),
                        self.shard.target_video.len as i64,
                        h as i32,
                        0,
                        cfg.final_norm_eps,
                        stream,
                    )?;
                } else {
                    ops.rms_norm_bf16(
                        v_hidden,
                        Some(norm_out_w),
                        v_normed,
                        self.shard.target_video.len as i64,
                        h as i32,
                        cfg.final_norm_eps,
                        stream,
                    )?;
                    self.ptx.affine_modulate_bf16(
                        v_normed,
                        v_scale,
                        v_shift,
                        self.shard.target_video.len as i64,
                        h as i32,
                        stream,
                    )?;
                }
                self.cublas.linear_bf16(
                    v_normed,
                    self.pinned.tensor_va("proj_out.weight")?,
                    self.scratch.video_pred.ptr(),
                    self.shard.target_video.len,
                    v_dim,
                    h,
                    &self.scratch.cublas_ws,
                    stream,
                )?;
                self.ptx.add_bias_bf16(
                    self.scratch.video_pred.ptr(),
                    self.pinned.tensor_va("proj_out.bias")?,
                    self.shard.target_video.len as i64,
                    v_dim as i32,
                    stream,
                )?;
                self.ptx.euler_step_bf16(
                    self.scratch.video_latent.ptr(),
                    self.scratch.video_pred.ptr(),
                    video_sigma_t,
                    video_ratio,
                    (self.shard.target_video.len * v_dim) as i64,
                    stream,
                )?;
            }

            // 3. Local target audio rows: `norm_out` (slot 1) -> `audio_proj_out` + bias -> audio Euler step.
            if self.shard.audio.len > 0 {
                let a_hidden = self
                    .scratch
                    .packed_hidden
                    .ptr_at(self.shard.audio.local_offset * h * 2)?;
                let a_normed = self.scratch.work_buf.ptr();
                let a_shift = self.scratch.norm_out_mod.ptr() + 2 * h_bytes;
                let a_scale = a_shift + h_bytes;
                if ops.has_fused_adaln_rmsnorm() {
                    ops.fused_adaln_rmsnorm_bf16(
                        a_normed,
                        a_hidden,
                        Some(norm_out_w),
                        Some(a_shift),
                        Some(a_scale),
                        self.shard.audio.len as i64,
                        h as i32,
                        0,
                        cfg.final_norm_eps,
                        stream,
                    )?;
                } else {
                    ops.rms_norm_bf16(
                        a_hidden,
                        Some(norm_out_w),
                        a_normed,
                        self.shard.audio.len as i64,
                        h as i32,
                        cfg.final_norm_eps,
                        stream,
                    )?;
                    self.ptx.affine_modulate_bf16(
                        a_normed,
                        a_scale,
                        a_shift,
                        self.shard.audio.len as i64,
                        h as i32,
                        stream,
                    )?;
                }
                self.cublas.linear_bf16(
                    a_normed,
                    self.pinned.tensor_va("audio_proj_out.weight")?,
                    self.scratch.audio_pred.ptr(),
                    self.shard.audio.len,
                    a_dim,
                    h,
                    &self.scratch.cublas_ws,
                    stream,
                )?;
                self.ptx.add_bias_bf16(
                    self.scratch.audio_pred.ptr(),
                    self.pinned.tensor_va("audio_proj_out.bias")?,
                    self.shard.audio.len as i64,
                    a_dim as i32,
                    stream,
                )?;
                self.ptx.euler_step_bf16(
                    self.scratch.audio_latent.ptr(),
                    self.scratch.audio_pred.ptr(),
                    audio_sigma_t,
                    audio_ratio,
                    (self.shard.audio.len * a_dim) as i64,
                    stream,
                )?;
            }

            Ok(stall_ms)
        }
    }

    fn prepare_shared_context(
        config: &H3BenchConfig,
        ops: &StrassenKernelOps,
    ) -> Result<SharedBenchContext> {
        let init_t0 = Instant::now();
        if !config.synthetic && config.store_path.is_none() {
            return Err(MinimaxH3Error::Config(
                "specify either `--store <CHECKPOINT>` or `--synthetic`".into(),
            ));
        }
        if config.gpus == 0 {
            return Err(MinimaxH3Error::Config("--gpus must be >= 1".into()));
        }
        if config.device < 0 {
            return Err(MinimaxH3Error::Config(format!(
                "invalid negative --device {}",
                config.device
            )));
        }

        let driver = CudaDriver::load()?;
        let available_gpus = driver.device_count()? as usize;
        let devices: Vec<i32> = (0..config.gpus)
            .map(|i| config.device + i as i32)
            .collect();
        if let Some(&max_dev) = devices.iter().max()
            && (max_dev as usize) >= available_gpus
        {
            return Err(MinimaxH3Error::Config(format!(
                "requested devices {devices:?}, but CUDA reports only {available_gpus} visible device(s)"
            )));
        }

        let primary_dev = driver.device_get(devices[0])?;
        let (major, minor) = driver.device_compute_capability(primary_dev)?;
        let sm_code = (major * 10 + minor) as u32;

        // Optional parity metadata override from `--load-inputs <dir>/meta.json`.
        let mut width = config.width;
        let mut height = config.height;
        let mut num_frames = config.num_frames;
        let mut text_tokens = config.text_tokens;
        if let Some(ref input_dir) = config.load_inputs {
            let meta_path = input_dir.join("meta.json");
            if meta_path.exists() {
                let meta: ParityInputMeta = serde_json::from_slice(&std::fs::read(&meta_path)?)?;
                if let Some(w) = meta.width {
                    width = w;
                }
                if let Some(h) = meta.height {
                    height = h;
                }
                if let Some(f) = meta.num_frames {
                    num_frames = f;
                }
                if let Some(t) = meta.text_tokens {
                    text_tokens = t;
                }
            }
        }

        let geom = H3SequenceGeometry::build(
            width,
            height,
            num_frames,
            text_tokens,
            config.keyframe_anchors.clone(),
        )?;

        let telemetry = Arc::new(IoTelemetry::default());

        // Resolve MiniMax-H3 architecture & 256-byte aligned weight regions.
        let (checkpoint, model, raw_resolved, time_embedder) = if let Some(ref store_path) =
            config.store_path
        {
            let ck = Arc::new(Checkpoint::folder(store_path, None)?);
            let comp_name = config.variant.component_name();
            let tf = ck.component(comp_name)?;
            let model = MinimaxH3Model::from_component(tf)?;
            let resolved = CheckpointResolver::resolve(ck.header(), &model)?;
            let cfg = &model.config;
            let te = HostTimeEmbedder {
                freq_dim: cfg.freq_dim as usize,
                hidden_dim: cfg.time_embed_hidden_dim as usize,
                out_dim: cfg.time_embed_dim as usize,
                w1: read_checkpoint_tensor_as_f32(
                    &ck,
                    comp_name,
                    "time_embedder.linear_1.weight",
                    &telemetry,
                )?,
                b1: read_checkpoint_tensor_as_f32(
                    &ck,
                    comp_name,
                    "time_embedder.linear_1.bias",
                    &telemetry,
                )?,
                w2: read_checkpoint_tensor_as_f32(
                    &ck,
                    comp_name,
                    "time_embedder.linear_2.weight",
                    &telemetry,
                )?,
                b2: read_checkpoint_tensor_as_f32(
                    &ck,
                    comp_name,
                    "time_embedder.linear_2.bias",
                    &telemetry,
                )?,
            };
            (Some(ck), model, resolved, te)
        } else {
            let cfg = match config.variant {
                crate::MinimaxH3Variant::Ref2va => MinimaxH3Config::ref2va(),
                _ => MinimaxH3Config::fl2va(),
            };
            let model = MinimaxH3Model::new(cfg.clone());
            let resolved = CheckpointResolver::synthetic_bf16(&model)?;
            let te = HostTimeEmbedder::synthetic(
                cfg.freq_dim as usize,
                cfg.time_embed_hidden_dim as usize,
                cfg.time_embed_dim as usize,
                config.seed ^ 0x4833_5445_0001,
            );
            (None, model, resolved, te)
        };

        let is_synthetic = checkpoint.is_none();
        let effective_lane = config.lane.resolve_for_gpu(
            sm_code,
            ops.has_cozy_int8(),
            is_synthetic,
            raw_resolved.dominant_lane,
        )?;
        let resolved = repack_weights_for_execution(&raw_resolved, effective_lane, is_synthetic);

        let topology = H3UlyssesTopology::build(config.gpus, &geom, &model.config)?;

        let pos_ids = build_h3_position_ids(&geom);
        let (cos_host, sin_host) =
            build_h3_rope_tables(&pos_ids, model.config.rope_freq_dim, model.config.rope_theta);

        let v_elems = geom.target_video_tokens * (model.config.video_patch_dim() as usize);
        let a_elems = geom.audio_tokens * (model.config.audio_in_channels as usize);
        let t_elems = geom.text_tokens * (model.config.text_dim as usize);

        let (video_bytes, audio_bytes, text_bytes) = if let Some(ref input_dir) = config.load_inputs
        {
            (
                load_input_tensor_bf16(input_dir, "video_latent", v_elems)?,
                load_input_tensor_bf16(input_dir, "audio_latent", a_elems)?,
                load_input_tensor_bf16(input_dir, "prompt_embeds", t_elems)?,
            )
        } else {
            (
                deterministic_bf16_vec(config.seed ^ 0x4833_5649_4401, v_elems, 0.5),
                deterministic_bf16_vec(config.seed ^ 0x4833_4155_4402, a_elems, 0.5),
                deterministic_bf16_vec(config.seed ^ 0x4833_5458_5403, t_elems, 0.1),
            )
        };

        let cond_bytes = if geom.condition_video_tokens > 0 {
            let c_elems =
                geom.condition_video_tokens * (model.config.video_patch_dim() as usize);
            Some(if let Some(ref input_dir) = config.load_inputs {
                load_input_tensor_bf16(input_dir, "cond_video_latent", c_elems)?
            } else {
                deterministic_bf16_vec(config.seed ^ 0x4833_434F_4E04, c_elems, 0.25)
            })
        } else {
            None
        };

        // Activate `varena` sequentially on the main thread for all devices before NCCL init.
        if config.use_varena {
            for &dev in &devices {
                strassen::alloc::activate(dev, false).map_err(map_varena_err)?;
                if let Some(limit) = config.vram_limit_bytes {
                    let _ = strassen::alloc::set_limit(dev, Some(limit as usize)).map_err(map_varena_err)?;
                }
            }
        }

        let process_init_ms = init_t0.elapsed().as_secs_f64() * 1000.0;

        Ok(SharedBenchContext {
            model,
            geom,
            topology,
            resolved,
            checkpoint,
            time_embedder,
            effective_lane,
            sm_code,
            devices,
            cos_host,
            sin_host,
            video_bytes,
            audio_bytes,
            text_bytes,
            cond_bytes,
            telemetry,
            process_init_ms,
        })
    }

    fn assemble_report(
        config: &H3BenchConfig,
        shared: &SharedBenchContext,
        ops: &StrassenKernelOps,
        schedule: &H3DualSchedule,
        nccl_version: Option<i32>,
        total_denoise_ms: f64,
        ranks: Vec<RankExecutionResult>,
    ) -> Result<H3BenchReport> {
        let gpus = ranks.len();
        let eval_count = schedule.num_evaluations();
        let plan: &UlyssesPlan = &shared.topology.plan;

        let mut per_step_ms = vec![0.0_f64; eval_count];
        let mut h2d_bytes_per_step = vec![0u64; eval_count];
        for r in &ranks {
            for (s, &ms) in r.per_step_ms.iter().enumerate() {
                if ms > per_step_ms[s] {
                    per_step_ms[s] = ms;
                }
            }
            for (s, &b) in r.h2d_bytes_per_step.iter().enumerate() {
                h2d_bytes_per_step[s] = h2d_bytes_per_step[s].saturating_add(b);
            }
        }

        let step0_ms = per_step_ms.first().copied().unwrap_or(0.0);
        let steady_step_ms = if per_step_ms.len() > 1 {
            let tail = &per_step_ms[1..];
            tail.iter().sum::<f64>() / (tail.len() as f64)
        } else {
            step0_ms
        };
        let mean_block_ms = ranks.iter().map(|r| r.mean_block_ms).sum::<f64>() / (gpus as f64);
        let all_to_all_comm_ms =
            ranks.iter().map(|r| r.comm_ms_per_step).sum::<f64>() / (gpus as f64);
        let sdpa_ms = ranks.iter().map(|r| r.sdpa_ms_per_step).sum::<f64>() / (gpus as f64);

        let num_layers = shared.model.config.num_layers;
        let p2p_tx_bytes_per_step_per_gpu_max = (0..gpus)
            .map(|r| plan.rank_attention_p2p_tx_bytes(r, 2) * num_layers)
            .max()
            .unwrap_or(0);
        let p2p_total_bytes_per_step = plan.total_attention_p2p_bytes(2) * num_layers;
        let comm_secs = all_to_all_comm_ms / 1000.0;
        let nvlink_effective_gbps_per_gpu = if comm_secs > 0.0 && gpus > 1 {
            (p2p_tx_bytes_per_step_per_gpu_max as f64 / comm_secs) / 1e9
        } else {
            0.0
        };
        let nvlink_agg_gbps = if comm_secs > 0.0 && gpus > 1 {
            (p2p_total_bytes_per_step as f64 / comm_secs) / 1e9
        } else {
            0.0
        };

        let initial_upload_ms = ranks
            .iter()
            .map(|r| r.initial_upload_ms)
            .fold(0.0_f64, f64::max);
        let graph_capture_ms = ranks
            .iter()
            .map(|r| r.graph_capture_ms)
            .fold(0.0_f64, f64::max);
        let prefetch_stall_ms = ranks
            .iter()
            .map(|r| r.prefetch_stall_ms)
            .fold(0.0_f64, f64::max);
        let activation_bytes = ranks
            .iter()
            .map(|r| r.activation_bytes)
            .max()
            .unwrap_or(0);
        let peak_vram_bytes = ranks
            .iter()
            .map(|r| r.peak_vram_bytes)
            .max()
            .unwrap_or(0);
        let total_vram_bytes = ranks
            .iter()
            .map(|r| r.total_vram_bytes)
            .max()
            .unwrap_or(0);
        let gib = (1u64 << 30) as f64;
        let peak_vram_gib_by_rank: Vec<f64> = ranks
            .iter()
            .map(|r| (r.peak_vram_bytes as f64) / gib)
            .collect();
        let peak_vram_gib_per_gpu = (peak_vram_bytes as f64) / gib;
        let evictions: u64 = ranks.iter().map(|r| r.evictions).sum();
        let sm_code = ranks.first().map_or(shared.sm_code, |r| r.sm_code);

        // Concatenate denoised video & audio latent shards in rank order `0..P`.
        let mut raw_video = Vec::with_capacity(shared.video_bytes.len());
        let mut raw_audio = Vec::with_capacity(shared.audio_bytes.len());
        for r in &ranks {
            raw_video.extend_from_slice(&r.video_latent_shard);
            raw_audio.extend_from_slice(&r.audio_latent_shard);
        }
        let (video_f32, video_latent_stats) = summarize_bf16_bytes(&raw_video);
        let (audio_f32, audio_latent_stats) = summarize_bf16_bytes(&raw_audio);

        let (dumped_video_latent_path, dumped_audio_latent_path) =
            if let Some(ref dump_path) = config.dump_latent {
                write_f32_file(dump_path, &video_f32)?;
                let audio_path = dump_path.with_extension("audio.f32");
                write_f32_file(&audio_path, &audio_f32)?;
                (
                    Some(dump_path.display().to_string()),
                    Some(audio_path.display().to_string()),
                )
            } else {
                (None, None)
            };

        let disk_bytes_read = shared.telemetry.disk_bytes_read.load(Ordering::Relaxed);
        let disk_load_ms =
            (shared.telemetry.disk_load_ns.load(Ordering::Relaxed) as f64) / 1_000_000.0;
        let disk_gbps = if disk_load_ms > 0.0 {
            (disk_bytes_read as f64) / (disk_load_ms * 1e6)
        } else {
            0.0
        };
        let h2d_bytes_moved = shared.telemetry.snapshot_h2d();
        let non_finite_count = video_latent_stats.non_finite + audio_latent_stats.non_finite;
        let latent_l2_norm =
            (video_latent_stats.l2_norm.powi(2) + audio_latent_stats.l2_norm.powi(2)).sqrt();

        Ok(H3BenchReport {
            model: "minimax-h3".into(),
            variant: shared.model.variant_name(),
            sm_code,
            gpus,
            devices: shared.devices.clone(),
            nccl_version,
            lane: lane_report_name(shared.effective_lane).to_owned(),
            sdpa_backend: ops.sdpa_backend_name().to_owned(),
            head_shards: plan.head_counts().to_vec(),
            seq_shards: plan.seq_counts().to_vec(),
            synthetic_weights: shared.checkpoint.is_none(),
            use_varena: config.use_varena,
            use_graphs: config.use_graphs,
            width: shared.geom.width,
            height: shared.geom.height,
            num_frames: shared.geom.num_frames,
            num_latent_frames: shared.geom.num_latent_frames,
            video_tokens: shared.geom.target_video_tokens,
            audio_tokens: shared.geom.audio_tokens,
            text_tokens: shared.geom.text_tokens,
            total_tokens: shared.geom.total_tokens,
            chunk_tokens: shared.geom.total_tokens,
            steps: eval_count,
            turbo: schedule.turbo,
            num_layers,
            num_refiner_layers: shared.model.config.num_refiner_layers,
            weight_bytes: shared.resolved.total_stored_bytes,
            activation_bytes,
            vram_limit_gib: config.vram_limit_bytes.map(|b| (b as f64) / gib),
            process_init_ms: shared.process_init_ms,
            disk_load_ms,
            disk_bytes_read,
            disk_gbps,
            initial_upload_ms,
            graph_capture_ms,
            per_step_ms,
            step0_ms,
            steady_step_ms,
            mean_block_ms,
            all_to_all_comm_ms,
            sdpa_ms,
            p2p_total_bytes_per_step,
            nvlink_effective_gbps_per_gpu,
            nvlink_agg_gbps,
            total_denoise_ms,
            h2d_bytes_moved,
            h2d_bytes_per_step,
            evictions,
            prefetch_stall_ms,
            peak_vram_bytes,
            peak_vram_gib: peak_vram_gib_per_gpu,
            peak_vram_gib_per_gpu,
            peak_vram_gib_by_rank,
            total_vram_bytes,
            peak_host_rss_bytes: read_peak_host_rss_bytes(),
            non_finite_count,
            latent_l2_norm,
            video_latent_stats,
            audio_latent_stats,
            dumped_video_latent_path,
            dumped_audio_latent_path,
        })
    }

    /// Run a complete MiniMax-H3 GPU benchmark across `config.gpus` GPUs (`1, 2, 4, 7, 8, ...`).
    ///
    /// - `gpus == 1`: executes directly on `config.device` with zero NCCL dependency.
    /// - `gpus > 1`: initializes [`NcclWorld`] over `[device .. device + gpus]` and spawns 1 OS
    ///   thread per GPU inside `std::thread::scope` running real Ulysses Sequence Parallelism.
    pub fn run_h3_benchmark(config: &H3BenchConfig) -> Result<H3BenchReport> {
        if config.gpus == 1 {
            let geom = H3SequenceGeometry::build(
                config.width,
                config.height,
                config.num_frames,
                config.text_tokens,
                config.keyframe_anchors.clone(),
            )?;
            let eff_chunk = config.chunk_tokens.or_else(|| {
                MinimaxH3Model::recommended_chunk_tokens(config.vram_limit_bytes, geom.total_tokens)
            });
            if eff_chunk.is_some() {
                return crate::chunked::gpu::run_chunked_single_gpu(config);
            }
        }
        let ops = StrassenKernelOps::load(&config.sidecar_path)?;
        let shared = prepare_shared_context(config, &ops)?;
        let schedule = H3DualSchedule::build(config.steps.max(1), config.turbo)?;

        if config.gpus == 1 {
            let mut exec = H3RankExecutor::build(0, shared.devices[0], config, &shared)?;
            let barrier = AbortableBarrier::new(1);
            let denoise_start = Instant::now();
            let rank_res = exec.execute(&shared, &schedule, &ops, None, &barrier)?;
            let total_denoise_ms = denoise_start.elapsed().as_secs_f64() * 1000.0;
            return assemble_report(
                config,
                &shared,
                &ops,
                &schedule,
                None,
                total_denoise_ms,
                vec![rank_res],
            );
        }

        let nccl_world = NcclWorld::new(&shared.devices)?;
        let nccl_version = Some(nccl_world.version());
        let barrier = AbortableBarrier::new(config.gpus);
        let denoise_start = Instant::now();

        let rank_results: Vec<Result<RankExecutionResult>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(config.gpus);
            for (rank, &dev) in shared.devices.iter().enumerate() {
                let shared_ref = &shared;
                let schedule_ref = &schedule;
                let ops_ref = &ops;
                let nccl_ref = &nccl_world;
                let barrier_ref = &barrier;
                handles.push(scope.spawn(move || -> Result<RankExecutionResult> {
                    let mut abort_guard = BarrierAbortGuard::new(barrier_ref);
                    let mut exec = H3RankExecutor::build(rank, dev, config, shared_ref)?;
                    let comm = nccl_ref.rank(rank)?;
                    let res = exec.execute(shared_ref, schedule_ref, ops_ref, Some(&comm), barrier_ref)?;
                    abort_guard.disarm();
                    Ok(res)
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join().map_err(|_| {
                        MinimaxH3Error::Runtime("MiniMax-H3 Ulysses GPU worker thread panicked".into())
                    })?
                })
                .collect()
        });

        let total_denoise_ms = denoise_start.elapsed().as_secs_f64() * 1000.0;
        let mut collected = Vec::with_capacity(config.gpus);
        for res in rank_results {
            collected.push(res?);
        }

        assemble_report(
            config,
            &shared,
            &ops,
            &schedule,
            nccl_version,
            total_denoise_ms,
            collected,
        )
    }

    /// Single-GPU MiniMax-H3 executor handle (for callers building once and running benchmarks on
    /// `config.gpus == 1`; for multi-GPU Ulysses SP use [`run_h3_benchmark`]).
    pub struct MinimaxH3GpuRunner {
        shared: SharedBenchContext,
        exec: H3RankExecutor,
        ops: StrassenKernelOps,
    }

    impl MinimaxH3GpuRunner {
        /// Build a live single-GPU MiniMax-H3 runner from a `tensorfs` checkpoint or synthetic weights.
        pub fn build(config: &H3BenchConfig) -> Result<Self> {
            if config.gpus != 1 {
                return Err(MinimaxH3Error::Config(format!(
                    "MinimaxH3GpuRunner::build is single-GPU only (got gpus={}); use run_h3_benchmark for multi-GPU Ulysses SP",
                    config.gpus
                )));
            }
            let ops = StrassenKernelOps::load(&config.sidecar_path)?;
            let shared = prepare_shared_context(config, &ops)?;
            let exec = H3RankExecutor::build(0, shared.devices[0], config, &shared)?;
            Ok(Self { shared, exec, ops })
        }

        /// Execute `config.steps` full MiniMax-H3 denoising steps on GPU and emit [`H3BenchReport`].
        pub fn run_benchmark(&mut self, config: &H3BenchConfig) -> Result<H3BenchReport> {
            let schedule = H3DualSchedule::build(config.steps.max(1), config.turbo)?;
            let barrier = AbortableBarrier::new(1);
            let denoise_start = Instant::now();
            let rank_res =
                self.exec
                    .execute(&self.shared, &schedule, &self.ops, None, &barrier)?;
            let total_denoise_ms = denoise_start.elapsed().as_secs_f64() * 1000.0;
            assemble_report(
                config,
                &self.shared,
                &self.ops,
                &schedule,
                None,
                total_denoise_ms,
                vec![rank_res],
            )
        }
    }

    /// Record pre-attention operations for one `MiniMaxH3TransformerBlock` (`transformer_blocks.{idx}`)
    /// on this rank's sequence shard `[0..s_r)` (100% capturable into `CUgraphExec`).
    #[allow(clippy::too_many_arguments)]
    fn record_h3_block_pre_attn(
        idx: usize,
        cfg: &MinimaxH3Config,
        s_r: usize,
        segments: &[PackedSegment],
        block: &H3BoundRegion,
        scratch: &H3Scratch,
        cublas: &CublasLt,
        ops: &StrassenKernelOps,
        ptx: &H3PtxOps,
        sms: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let p = format!("transformer_blocks.{idx}");
        let h = cfg.hidden_size as usize;
        let inner = cfg.attn_inner_dim() as usize;
        let heads = cfg.num_attention_heads as i32;
        let head_dim = cfg.attention_head_dim as i32;
        let te_dim = cfg.time_embed_dim as usize;
        let adaln_dim = cfg.adaln_out_dim() as usize;
        let h_bytes = (h * 2) as u64;

        // 1. Per-block AdaLN projection: `[num_t_slots, 2688] -> [num_t_slots, 96768]` + bias.
        cublas.linear_bf16(
            scratch.temb_silu.ptr(),
            block.tensor_va(&format!("{p}.adaln_proj.linear.weight"))?,
            scratch.adaln_mod.ptr(),
            scratch.num_t_slots,
            adaln_dim,
            te_dim,
            &scratch.cublas_ws,
            stream,
        )?;
        ptx.add_bias_bf16(
            scratch.adaln_mod.ptr(),
            block.tensor_va(&format!("{p}.adaln_proj.linear.bias"))?,
            scratch.num_t_slots as i64,
            adaln_dim as i32,
            stream,
        )?;

        if s_r == 0 {
            return Ok(());
        }

        let adaln_row_ptr = |t_slot: usize, tag: u8| -> CuDevicePtr {
            let row = (t_slot * 3 + usize::from(tag)) as u64;
            scratch.adaln_mod.ptr() + row * 6 * h_bytes
        };

        // 2. Single-pass fused pre-attention RMSNorm (`norm1`) + per-local-segment AdaLN `(1 + scale_msa) + shift_msa`.
        let norm1_w = block.tensor_va(&format!("{p}.norm1.weight"))?;
        if ops.has_fused_adaln_rmsnorm() {
            for seg in segments {
                let in_ptr = scratch.packed_hidden.ptr() + (seg.start as u64) * h_bytes;
                let out_ptr = scratch.work_buf.ptr() + (seg.start as u64) * h_bytes;
                let row_ptr = adaln_row_ptr(seg.t_slot, seg.tag);
                let shift_msa = row_ptr;
                let scale_msa = row_ptr + h_bytes;
                ops.fused_adaln_rmsnorm_bf16(
                    out_ptr,
                    in_ptr,
                    Some(norm1_w),
                    Some(shift_msa),
                    Some(scale_msa),
                    seg.len as i64,
                    h as i32,
                    0,
                    cfg.norm_eps,
                    stream,
                )?;
            }
        } else {
            ops.rms_norm_bf16(
                scratch.packed_hidden.ptr(),
                Some(norm1_w),
                scratch.work_buf.ptr(),
                s_r as i64,
                h as i32,
                cfg.norm_eps,
                stream,
            )?;
            for seg in segments {
                let seg_ptr = scratch.work_buf.ptr() + (seg.start as u64) * h_bytes;
                let row_ptr = adaln_row_ptr(seg.t_slot, seg.tag);
                let shift_msa = row_ptr;
                let scale_msa = row_ptr + h_bytes;
                ptx.affine_modulate_bf16(
                    seg_ptr,
                    scale_msa,
                    shift_msa,
                    seg.len as i64,
                    h as i32,
                    stream,
                )?;
            }
        }

        // 3. Joint Q/K/V projections: `[S_r, 5376] -> [S_r, 7168]` (dense BF16 or int8.convrot).
        //    When int8.convrot is active, rotate-quantize `work_buf` ONCE and reuse across Q, K, V!
        let w_q = block.linear_va(&format!("{p}.attn.to_q.weight"))?;
        let w_k = block.linear_va(&format!("{p}.attn.to_k.weight"))?;
        let w_v = block.linear_va(&format!("{p}.attn.to_v.weight"))?;
        let qkv_int8 = w_q.is_int8() || w_k.is_int8() || w_v.is_int8();
        if qkv_int8 {
            let (q_act, q_scales) = require_int8_scratch(scratch)?;
            ops.int8_rotate_quantize(
                scratch.work_buf.ptr(),
                q_act,
                q_scales,
                s_r as i32,
                h as i32,
                None,
                stream,
            )?;
        }
        for (w, out_ptr) in [
            (w_q, scratch.q_buf.ptr()),
            (w_k, scratch.k_buf.ptr()),
            (w_v, scratch.v_buf.ptr()),
        ] {
            if let Some(w_scale) = w.scale {
                let (q_act, q_scales) = require_int8_scratch(scratch)?;
                ops.int8_mma_sync_gemm_with_bias(
                    q_act,
                    w.weight,
                    q_scales,
                    w_scale,
                    None,
                    out_ptr,
                    inner as i64,
                    false,
                    s_r as i32,
                    inner as i32,
                    h as i32,
                    sms,
                    -1,
                    &scratch.cublas_ws,
                    stream,
                )?;
            } else {
                cublas.linear_bf16(
                    scratch.work_buf.ptr(),
                    w.weight,
                    out_ptr,
                    s_r,
                    inner,
                    h,
                    &scratch.cublas_ws,
                    stream,
                )?;
            }
        }

        // 4-5. Fused per-head Q/K RMSNorm (`56` heads × `128`) + partial split-half 3D RoPE
        //      on leading 96 channels (32 pass-through) in 1 pass instead of 3.
        let norm_q_w = block.tensor_va(&format!("{p}.attn.norm_q.weight"))?;
        let norm_k_w = block.tensor_va(&format!("{p}.attn.norm_k.weight"))?;
        if ops.has_fused_qk_rmsnorm_rope() {
            ops.fused_qk_rmsnorm_rope_bf16(
                scratch.q_buf.ptr(),
                Some(scratch.k_buf.ptr()),
                Some(norm_q_w),
                Some(norm_k_w),
                scratch.cos_table.ptr(),
                scratch.sin_table.ptr(),
                1,
                s_r as i32,
                heads,
                head_dim,
                cfg.rotary_dim() as i32,
                inner as i64,
                inner as i64,
                false,
                cfg.qk_norm_eps,
                stream,
            )?;
        } else {
            ops.qk_rms_norm_bf16(
                scratch.q_buf.ptr(),
                norm_q_w,
                scratch.q_buf.ptr(),
                s_r as i64,
                heads,
                head_dim,
                inner as i64,
                cfg.qk_norm_eps,
                stream,
            )?;
            ops.qk_rms_norm_bf16(
                scratch.k_buf.ptr(),
                norm_k_w,
                scratch.k_buf.ptr(),
                s_r as i64,
                heads,
                head_dim,
                inner as i64,
                cfg.qk_norm_eps,
                stream,
            )?;
            ptx.partial_rope_bf16(
                scratch.q_buf.ptr(),
                Some(scratch.k_buf.ptr()),
                scratch.cos_table.ptr(),
                scratch.sin_table.ptr(),
                s_r as i32,
                heads,
                head_dim,
                (3 * cfg.rope_freq_dim) as i32,
                inner as i64,
                stream,
            )?;
        }

        Ok(())
    }

    /// Record post-attention operations for one `MiniMaxH3TransformerBlock` (`transformer_blocks.{idx}`)
    /// on this rank's sequence shard `[0..s_r)` (100% capturable into `CUgraphExec`).
    #[allow(clippy::too_many_arguments)]
    fn record_h3_block_post_attn(
        idx: usize,
        cfg: &MinimaxH3Config,
        s_r: usize,
        segments: &[PackedSegment],
        block: &H3BoundRegion,
        scratch: &H3Scratch,
        cublas: &CublasLt,
        ops: &StrassenKernelOps,
        ptx: &H3PtxOps,
        sms: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        if s_r == 0 {
            return Ok(());
        }
        let p = format!("transformer_blocks.{idx}");
        let h = cfg.hidden_size as usize;
        let inner = cfg.attn_inner_dim() as usize;
        let ff = cfg.ffn_dim as usize;
        let h_bytes = (h * 2) as u64;

        let adaln_row_ptr = |t_slot: usize, tag: u8| -> CuDevicePtr {
            let row = (t_slot * 3 + usize::from(tag)) as u64;
            scratch.adaln_mod.ptr() + row * 6 * h_bytes
        };

        // 7. Attention output projection `[S_r, 7168] -> [S_r, 5376]` + per-segment gated residual.
        let w_o = block.linear_va(&format!("{p}.attn.to_out.0.weight"))?;
        dispatch_linear_bf16_or_int8(
            scratch.attn_out.ptr(),
            w_o,
            scratch.work_buf.ptr(),
            s_r,
            h,
            inner,
            scratch,
            cublas,
            ops,
            sms,
            stream,
        )?;
        for seg in segments {
            let x_ptr = scratch.packed_hidden.ptr() + (seg.start as u64) * h_bytes;
            let sub_ptr = scratch.work_buf.ptr() + (seg.start as u64) * h_bytes;
            let gate_msa = adaln_row_ptr(seg.t_slot, seg.tag) + 2 * h_bytes;
            ops.fused_gate_residual_bf16(
                x_ptr,
                x_ptr,
                sub_ptr,
                Some(gate_msa),
                seg.len as i64,
                h as i32,
                0,
                stream,
            )?;
        }

        // 8. Single-pass fused pre-FFN RMSNorm (`norm2`) + per-local-segment AdaLN `(1 + scale_mlp) + shift_mlp`.
        let norm2_w = block.tensor_va(&format!("{p}.norm2.weight"))?;
        if ops.has_fused_adaln_rmsnorm() {
            for seg in segments {
                let in_ptr = scratch.packed_hidden.ptr() + (seg.start as u64) * h_bytes;
                let out_ptr = scratch.work_buf.ptr() + (seg.start as u64) * h_bytes;
                let row_ptr = adaln_row_ptr(seg.t_slot, seg.tag);
                let shift_mlp = row_ptr + 3 * h_bytes;
                let scale_mlp = row_ptr + 4 * h_bytes;
                ops.fused_adaln_rmsnorm_bf16(
                    out_ptr,
                    in_ptr,
                    Some(norm2_w),
                    Some(shift_mlp),
                    Some(scale_mlp),
                    seg.len as i64,
                    h as i32,
                    0,
                    cfg.norm_eps,
                    stream,
                )?;
            }
        } else {
            ops.rms_norm_bf16(
                scratch.packed_hidden.ptr(),
                Some(norm2_w),
                scratch.work_buf.ptr(),
                s_r as i64,
                h as i32,
                cfg.norm_eps,
                stream,
            )?;
            for seg in segments {
                let seg_ptr = scratch.work_buf.ptr() + (seg.start as u64) * h_bytes;
                let row_ptr = adaln_row_ptr(seg.t_slot, seg.tag);
                let shift_mlp = row_ptr + 3 * h_bytes;
                let scale_mlp = row_ptr + 4 * h_bytes;
                ptx.affine_modulate_bf16(
                    seg_ptr,
                    scale_mlp,
                    shift_mlp,
                    seg.len as i64,
                    h as i32,
                    stream,
                )?;
            }
        }

        // 9. Chunked SwiGLU FFN (`5376 -> 28672 -> silu_mul -> 14336 -> 5376`).
        let w_ff0 = block.linear_va(&format!("{p}.ff.net.0.proj.weight"))?;
        let w_ff2 = block.linear_va(&format!("{p}.ff.net.2.weight"))?;
        run_chunked_swiglu_ffn(
            scratch.work_buf.ptr(),
            scratch.work_buf.ptr(),
            w_ff0,
            w_ff2,
            s_r,
            h,
            ff,
            scratch.ff_chunk,
            scratch,
            cublas,
            ops,
            sms,
            stream,
        )?;

        // 10. Per-local-segment FFN gated residual (`packed_hidden += gate_mlp * ff_out`).
        for seg in segments {
            let x_ptr = scratch.packed_hidden.ptr() + (seg.start as u64) * h_bytes;
            let sub_ptr = scratch.work_buf.ptr() + (seg.start as u64) * h_bytes;
            let gate_mlp = adaln_row_ptr(seg.t_slot, seg.tag) + 5 * h_bytes;
            ops.fused_gate_residual_bf16(
                x_ptr,
                x_ptr,
                sub_ptr,
                Some(gate_mlp),
                seg.len as i64,
                h as i32,
                0,
                stream,
            )?;
        }

        Ok(())
    }

    fn require_int8_scratch(scratch: &H3Scratch) -> Result<(CuDevicePtr, CuDevicePtr)> {
        let q = scratch.int8_act_q.as_ref().ok_or_else(|| {
            MinimaxH3Error::Runtime("missing int8_act_q scratch buffer for int8.convrot".into())
        })?;
        let s = scratch.int8_act_scales.as_ref().ok_or_else(|| {
            MinimaxH3Error::Runtime("missing int8_act_scales scratch buffer for int8.convrot".into())
        })?;
        Ok((q.ptr(), s.ptr()))
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_linear_bf16_or_int8(
        x_ptr: CuDevicePtr,
        w: LinearWeightVa,
        out_ptr: CuDevicePtr,
        m: usize,
        n: usize,
        k: usize,
        scratch: &H3Scratch,
        cublas: &CublasLt,
        ops: &StrassenKernelOps,
        sms: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        if let Some(w_scale) = w.scale {
            let (q_act, q_scales) = require_int8_scratch(scratch)?;
            ops.int8_rotate_quantize(x_ptr, q_act, q_scales, m as i32, k as i32, None, stream)?;
            ops.int8_mma_sync_gemm_with_bias(
                q_act,
                w.weight,
                q_scales,
                w_scale,
                None,
                out_ptr,
                n as i64,
                false,
                m as i32,
                n as i32,
                k as i32,
                sms,
                -1,
                &scratch.cublas_ws,
                stream,
            )?;
        } else {
            cublas.linear_bf16(x_ptr, w.weight, out_ptr, m, n, k, &scratch.cublas_ws, stream)?;
        }
        Ok(())
    }

    /// Chunked SwiGLU FFN (`x -> ff.net.0.proj [2*FF] -> value*silu(gate) [FF] -> ff.net.2 [H]`).
    /// Reading `input_base[start..]` into `ff_gate_up` and writing `output_base[start..]` is safe
    /// even when `input_base == output_base` because each chunk completes before advancing.
    #[allow(clippy::too_many_arguments)]
    fn run_chunked_swiglu_ffn(
        input_base: CuDevicePtr,
        output_base: CuDevicePtr,
        w_ff0: LinearWeightVa,
        w_ff2: LinearWeightVa,
        rows: usize,
        h: usize,
        ff: usize,
        chunk_rows: usize,
        scratch: &H3Scratch,
        cublas: &CublasLt,
        ops: &StrassenKernelOps,
        sms: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let h_bytes = (h * 2) as u64;
        let mut start = 0usize;
        while start < rows {
            let n = (rows - start).min(chunk_rows);
            let row_off = (start as u64) * h_bytes;
            dispatch_linear_bf16_or_int8(
                input_base + row_off,
                w_ff0,
                scratch.ff_gate_up.ptr(),
                n,
                2 * ff,
                h,
                scratch,
                cublas,
                ops,
                sms,
                stream,
            )?;
            // Diffusers SwiGLU: `x1, gate = proj(x).chunk(2, dim=-1); return x1 * silu(gate)` (`gate_first = false`).
            ops.silu_mul_bf16(
                scratch.ff_gate_up.ptr(),
                None,
                scratch.ff_mid.ptr(),
                n as i64,
                ff as i32,
                (2 * ff) as i64,
                ff as i64,
                false,
                stream,
            )?;
            dispatch_linear_bf16_or_int8(
                scratch.ff_mid.ptr(),
                w_ff2,
                output_base + row_off,
                n,
                h,
                ff,
                scratch,
                cublas,
                ops,
                sms,
                stream,
            )?;
            start += n;
        }
        Ok(())
    }

    fn upload_f32_slice(buf: &DeviceBuf, values: &[f32], stream: StreamHandle) -> Result<()> {
        let mut raw = Vec::with_capacity(values.len() * 4);
        for &v in values {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        buf.upload_sync(&raw, stream)?;
        Ok(())
    }

    fn write_f32_file(path: &std::path::Path, values: &[f32]) -> Result<()> {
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
    use super::*;
    use crate::{MinimaxH3Model, frames_for_duration, timestep_sinusoidal_f32};
    use strassen::weights::CheckpointResolver;

    #[test]
    fn synthetic_bf16_checkpoint_packs_all_638_tensors_with_256b_alignment() {
        let model = MinimaxH3Model::fl2va();
        let weights = CheckpointResolver::synthetic_bf16(&model).unwrap();
        assert_eq!(weights.total_tensors, 638);
        assert_eq!(weights.blocks.len(), 50);
        assert_eq!(weights.pinned.aligned_bytes % 256, 0);
        for b in &weights.blocks {
            assert_eq!(b.aligned_bytes % 256, 0);
        }
    }

    #[test]
    fn ulysses_plan_minimax_h3_15s_56_heads_109190_tokens_all_world_sizes() {
        let cfg = MinimaxH3Config::fl2va();
        assert_eq!(cfg.num_attention_heads, 56);
        assert_eq!(cfg.attention_head_dim, 128);

        let frames_15s = frames_for_duration(15).unwrap();
        assert_eq!(frames_15s, 362);
        let geom = H3SequenceGeometry::build(
            H3_DEFAULT_WIDTH,
            H3_DEFAULT_HEIGHT,
            frames_15s,
            128,
            Vec::new(),
        )
        .unwrap();
        assert_eq!(geom.total_tokens, 109_190);

        let expected_heads: &[(usize, &[usize])] = &[
            (1, &[56]),
            (2, &[28, 28]),
            (3, &[19, 19, 18]),
            (4, &[14, 14, 14, 14]),
            (7, &[8, 8, 8, 8, 8, 8, 8]),
            (8, &[7, 7, 7, 7, 7, 7, 7, 7]),
        ];

        for &(gpus, want_heads) in expected_heads {
            let topo = H3UlyssesTopology::build(gpus, &geom, &cfg).unwrap();
            assert_eq!(topo.plan.world_size(), gpus);
            assert_eq!(topo.plan.seq_len(), 109_190);
            assert_eq!(topo.plan.num_heads(), 56);
            assert_eq!(topo.plan.head_dim(), 128);
            assert_eq!(topo.plan.head_counts(), want_heads);
            assert_eq!(topo.plan.head_counts().iter().sum::<usize>(), 56);
            assert_eq!(topo.plan.seq_counts().iter().sum::<usize>(), 109_190);

            // Verify balanced sequence counts (`max - min <= 1`).
            let s_min = *topo.plan.seq_counts().iter().min().unwrap();
            let s_max = *topo.plan.seq_counts().iter().max().unwrap();
            assert!(s_max - s_min <= 1, "unbalanced seq shards for P={gpus}");

            // Verify modality ranges across all ranks partition text, audio, and target video
            // contiguously with zero gaps or overlaps.
            let mut text_cursor = 0usize;
            let mut audio_cursor = 0usize;
            let mut video_cursor = 0usize;
            for shard in &topo.shards {
                assert_eq!(
                    shard.text.len
                        + shard.cond_video.len
                        + shard.audio.len
                        + shard.target_video.len,
                    shard.seq_len,
                    "rank {} local modality lengths must sum to seq_len",
                    shard.rank
                );
                if shard.text.len > 0 {
                    assert_eq!(shard.text.modality_offset, text_cursor);
                    text_cursor += shard.text.len;
                }
                if shard.audio.len > 0 {
                    assert_eq!(shard.audio.modality_offset, audio_cursor);
                    audio_cursor += shard.audio.len;
                }
                if shard.target_video.len > 0 {
                    assert_eq!(shard.target_video.modality_offset, video_cursor);
                    video_cursor += shard.target_video.len;
                }
            }
            assert_eq!(text_cursor, geom.text_tokens);
            assert_eq!(audio_cursor, geom.audio_tokens);
            assert_eq!(video_cursor, geom.target_video_tokens);
        }
    }

    #[test]
    fn ulysses_modality_boundary_split_across_ranks_is_exact() {
        // Construct a geometry with keyframes and high text_tokens so text, cond_video, audio,
        // and target_video boundaries cross rank borders under P=8.
        let cfg = MinimaxH3Config::fl2va();
        let geom = H3SequenceGeometry::build(
            512,
            256,
            124,
            1024,
            vec![KeyframeAnchor::First, KeyframeAnchor::Last],
        )
        .unwrap();
        let topo = H3UlyssesTopology::build(8, &geom, &cfg).unwrap();

        let sum_text: usize = topo.shards.iter().map(|s| s.text.len).sum();
        let sum_cond: usize = topo.shards.iter().map(|s| s.cond_video.len).sum();
        let sum_audio: usize = topo.shards.iter().map(|s| s.audio.len).sum();
        let sum_video: usize = topo.shards.iter().map(|s| s.target_video.len).sum();
        assert_eq!(sum_text, geom.text_tokens);
        assert_eq!(sum_cond, geom.condition_video_tokens);
        assert_eq!(sum_audio, geom.audio_tokens);
        assert_eq!(sum_video, geom.target_video_tokens);
        for shard in &topo.shards {
            let mut local_cursor = 0usize;
            for range in [shard.text, shard.cond_video, shard.audio, shard.target_video] {
                if range.len > 0 {
                    assert_eq!(range.local_offset, local_cursor);
                    local_cursor += range.len;
                }
            }
            assert_eq!(local_cursor, shard.seq_len);
        }
    }

    #[test]
    fn execution_lane_auto_and_explicit_resolution_matches_gpu_tiers() {
        // RTX 4090 (SM89) & RTX 5090 (SM120): auto picks int8.convrot when cozy_int8 is present.
        assert_eq!(
            H3ExecutionLane::Auto
                .resolve_for_gpu(89, true, true, QuantLane::Bf16)
                .unwrap(),
            QuantLane::Int8ConvRot
        );
        assert_eq!(
            H3ExecutionLane::Auto
                .resolve_for_gpu(120, true, true, QuantLane::Bf16)
                .unwrap(),
            QuantLane::Int8ConvRot
        );
        // Without cozy_int8 in sidecar, auto falls back cleanly to BF16.
        assert_eq!(
            H3ExecutionLane::Auto
                .resolve_for_gpu(89, false, true, QuantLane::Bf16)
                .unwrap(),
            QuantLane::Bf16
        );
        // H200 (SM90) & B200 (SM100): auto picks dense BF16 even when cozy_int8 is available.
        assert_eq!(
            H3ExecutionLane::Auto
                .resolve_for_gpu(90, true, true, QuantLane::Bf16)
                .unwrap(),
            QuantLane::Bf16
        );
        assert_eq!(
            H3ExecutionLane::Auto
                .resolve_for_gpu(100, true, true, QuantLane::Bf16)
                .unwrap(),
            QuantLane::Bf16
        );
        // Explicit --lane int8 fails loudly if sidecar lacks cozy_int8 or store is BF16.
        assert!(
            H3ExecutionLane::Int8
                .resolve_for_gpu(89, false, true, QuantLane::Bf16)
                .is_err()
        );
        assert!(
            H3ExecutionLane::Int8
                .resolve_for_gpu(89, true, false, QuantLane::Bf16)
                .is_err()
        );
        assert_eq!(
            H3ExecutionLane::Int8
                .resolve_for_gpu(89, true, false, QuantLane::Int8ConvRot)
                .unwrap(),
            QuantLane::Int8ConvRot
        );
    }

    #[test]
    fn repack_synthetic_weights_int8_convrot_packs_all_300_block_linears() {
        let model = MinimaxH3Model::fl2va();
        let bf16 = CheckpointResolver::synthetic_bf16(&model).unwrap();
        let int8 = repack_weights_for_execution(&bf16, QuantLane::Int8ConvRot, true);

        assert_eq!(int8.dominant_lane, QuantLane::Int8ConvRot);
        assert_eq!(int8.blocks.len(), 50);
        assert_eq!(int8.pinned.aligned_bytes % 256, 0);

        let mut int8_tensor_count = 0usize;
        for blk in &int8.blocks {
            assert_eq!(blk.aligned_bytes % 256, 0);
            for t in &blk.tensors {
                if t.lane == QuantLane::Int8ConvRot {
                    int8_tensor_count += 1;
                    assert_eq!(t.parts.len(), 2);
                    assert_eq!(t.parts[0].role, "weight");
                    assert_eq!(t.parts[1].role, "scale");
                    assert_eq!(t.parts[0].region_offset % 256, 0);
                    assert_eq!(t.parts[1].region_offset % 256, 0);
                }
            }
        }
        // 50 blocks × 6 quantizable block linears (to_q, to_k, to_v, to_out.0, ff.net.0.proj, ff.net.2).
        assert_eq!(int8_tensor_count, 300);
        assert!(
            int8.total_stored_bytes < bf16.total_stored_bytes,
            "int8.convrot weight footprint ({}) must be smaller than bf16 ({})",
            int8.total_stored_bytes,
            bf16.total_stored_bytes
        );
    }

    #[test]
    fn host_time_embedder_produces_finite_bf16_embedding() {
        let sin0 = timestep_sinusoidal_f32(0.0, 256);
        assert_eq!(sin0.len(), 256);
        assert_eq!(sin0[0], 1.0);
        assert_eq!(sin0[128], 0.0);

        let te = HostTimeEmbedder::synthetic(256, 64, 32, 7);
        let bytes = te.embed_silu_bf16(0.5);
        assert_eq!(bytes.len(), 64);
        let (_, stats) = summarize_bf16_bytes(&bytes);
        assert_eq!(stats.non_finite, 0);
        assert!(stats.l2_norm > 0.0);
    }

    #[test]
    fn f32_to_bf16_conversion_round_trips_cleanly() {
        let src = [0.0_f32, 1.0, -2.5, 42.25];
        let mut raw = Vec::new();
        for v in src {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let bf16 = f32_bytes_to_bf16_bytes(&raw).unwrap();
        let (restored, stats) = summarize_bf16_bytes(&bf16);
        assert_eq!(stats.non_finite, 0);
        for (a, b) in src.iter().zip(restored.iter()) {
            assert!((a - b).abs() < 0.2, "{a} vs {b}");
        }
    }
}
