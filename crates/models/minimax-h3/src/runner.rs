//! End-to-end MiniMax-H3 joint audio-video DiT GPU execution engine (`--features cuda`).
//!
//! Runs `MiniMaxH3Transformer3DModel` (50 main blocks + 2 text token refiner blocks, 638 tensors)
//! directly from `tensorfs` `cozytensors` checkpoints or deterministic synthetic BF16 weights over
//! `varena` VMM stable virtual addresses, using `cuBLASLt` BF16 GEMMs + `libember_kernels_sm*.so`
//! (`EmberKernelOps`) + `H3PtxOps` + explicit per-block `CUgraphExec` capture/replay.
//!
//! Zero Python, zero PyTorch, zero `unsafe` in this module (all CUDA FFI lives in
//! `ember_dit::cuda_ffi` and `crate::ptx_ops`).

use std::path::{Path, PathBuf};

use ember_dit::scheduler::{bf16_bits_to_f32, f32_to_bf16_bits};
use serde::{Deserialize, Serialize};

use crate::{
    H3_DEFAULT_HEIGHT, H3_DEFAULT_WIDTH, H3_TURBO_EVALUATIONS, KeyframeAnchor, MinimaxH3Error,
    MinimaxH3Variant, Result, TensorStats, summarize_f32,
};

/// Configuration for a MiniMax-H3 GPU benchmark or numerical parity run.
#[derive(Debug, Clone)]
pub struct H3BenchConfig {
    pub variant: MinimaxH3Variant,
    pub store_path: Option<PathBuf>,
    pub synthetic: bool,
    pub sidecar_path: PathBuf,
    pub device: i32,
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
    /// Optional token chunk size for activation chunking (auto-selected on tight 6–8 GiB caps for 15s).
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
            sidecar_path: PathBuf::from("libember_kernels_sm89.so"),
            device: 0,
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

/// Full telemetry & parity JSON report emitted by `MinimaxH3GpuRunner::run_benchmark` (`bench_h3`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct H3BenchReport {
    pub model: String,
    pub variant: String,
    pub sm_code: u32,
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
    // --- Core Timing & I/O Telemetry ---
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
    // --- VMM Streaming & Memory Telemetry ---
    pub h2d_bytes_moved: u64,
    pub h2d_bytes_per_step: Vec<u64>,
    pub evictions: u64,
    pub prefetch_stall_ms: f64,
    pub peak_vram_bytes: u64,
    pub peak_vram_gib: f64,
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
    //! Live CUDA / cuBLASLt / `varena` VMM / per-block `CUgraphExec` MiniMax-H3 GPU executor.

    use std::collections::BTreeMap;
    use std::fs::File;
    use std::io::Write;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Instant;

    use ember_dit::cuda_ffi::varena_bridge::{
        VarenaUploadContext, commit_completed, map_varena_err, release_pin_fenced, use_region_on,
    };
    use ember_dit::cuda_ffi::{
        CuDevicePtr, CublasLt, CudaBlockGraphRuntime, DeviceBuf, EmberKernelOps, StreamHandle,
    };
    use ember_dit::scheduler::f32_to_bf16_bits;
    use ember_dit::weights::{BlockRegionLayout, BoundTensor, CheckpointResolver};
    use tensorfs::format::{Dtype, Location};
    use tensorfs::store::Checkpoint;

    use super::{
        H3BenchConfig, H3BenchReport, HostTimeEmbedder, ParityInputMeta, deterministic_bf16_vec,
        f32_bytes_to_bf16_bytes, load_input_tensor_bf16, read_peak_host_rss_bytes,
        summarize_bf16_bytes,
    };
    use crate::ptx_ops::H3PtxOps;
    use crate::{
        H3_AUDIO_TAG, H3_KEYFRAME_NOISE_AUG, H3_ROPE_HALF_ROTARY_DIM, H3_TEXT_TAG, H3_VIDEO_TAG,
        H3DualSchedule, H3SequenceGeometry, MinimaxH3Config, MinimaxH3Error, MinimaxH3Model,
        Result, build_h3_position_ids, build_h3_rope_tables,
    };

    const CUBLAS_WORKSPACE_BYTES: usize = 32 * 1024 * 1024;
    const MAX_FF_CHUNK_ROWS: usize = 8192;

    /// Atomic I/O and H2D transfer telemetry shared across all `varena::Source` callbacks.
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
        Varena(Arc<varena::Region>),
        /// Kept alive for RAII `cuMemFree` on drop; accessed through `H3BoundRegion::stable_va`.
        #[allow(dead_code)]
        Standalone(DeviceBuf),
    }

    struct ActivePin {
        pin: Option<varena::Pin>,
        stream: StreamHandle,
    }

    impl Drop for ActivePin {
        fn drop(&mut self) {
            if let Some(pin) = self.pin.take() {
                release_pin_fenced(pin, self.stream);
            }
        }
    }

    /// One weight region (`pinned_shared` or `transformer_blocks.{i}`) bound to a stable VA.
    struct H3BoundRegion {
        name: String,
        stable_va: CuDevicePtr,
        offsets: BTreeMap<String, u64>,
        backing: H3RegionBacking,
    }

    impl H3BoundRegion {
        fn tensor_va(&self, key: &str) -> Result<CuDevicePtr> {
            let off = self.offsets.get(key).copied().ok_or_else(|| {
                MinimaxH3Error::Runtime(format!(
                    "tensor {key:?} not bound in region {:?}",
                    self.name
                ))
            })?;
            Ok(self.stable_va + off)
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

    fn build_offsets(layout: &BlockRegionLayout) -> BTreeMap<String, u64> {
        let mut map = BTreeMap::new();
        for t in &layout.tensors {
            if let Some(p) = t
                .parts
                .iter()
                .find(|p| p.role.is_empty() || p.role == "weight")
                .or_else(|| t.parts.first())
            {
                map.insert(t.key.clone(), p.region_offset);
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
                .map(|c| ember_dit::scheduler::bf16_bits_to_f32(u16::from_le_bytes(*c)))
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

    /// Populate synthetic weights cleanly: tiny zero-mean weights for 2D matrices, 1.0 for
    /// RMSNorm weights, and 0.0 for biases (so AdaLN `1 + scale` starts near 1 and gates stay small).
    fn fill_synthetic_region_bytes(
        upload: &VarenaUploadContext,
        fill: &varena::Fill,
        tensors: &[BoundTensor],
        seed: u64,
        telemetry: &IoTelemetry,
    ) -> std::result::Result<(), varena::Error> {
        let total = fill.len();
        let tile = deterministic_bf16_vec(seed, total.min(4 * 1024 * 1024) / 2, 0.005);
        let mut offset = 0usize;
        while offset < total {
            let n = (total - offset).min(tile.len());
            upload.upload_slice(fill, offset, &tile[..n])?;
            offset += n;
        }
        for tensor in tensors {
            if tensor.logical_shape.len() == 1 {
                let elems = tensor.logical_shape[0] as usize;
                let fill_val = if tensor.key.ends_with(".bias") {
                    0.0_f32
                } else {
                    1.0_f32
                };
                let bytes = bf16_constant_bytes(fill_val, elems);
                let off = primary_offset(tensor).map_err(|e| varena::Error::Source {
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

    impl varena::Source for H3CheckpointSource {
        fn fill(
            &self,
            fill: varena::Fill,
            _consumer: Option<u64>,
        ) -> varena::Result<Option<varena::Pin>> {
            self.upload.zero_fill(&fill)?;
            let mut moved = 0u64;
            for tensor in &self.tensors {
                let bytes = read_checkpoint_tensor_as_bf16(
                    &self.checkpoint,
                    &self.component,
                    tensor,
                    &self.telemetry,
                )
                .map_err(|e| varena::Error::Source {
                    status: -1,
                    detail: e.to_string(),
                    bytes: tensor.logical_bytes,
                })?;
                let off = primary_offset(tensor).map_err(|e| varena::Error::Source {
                    status: -1,
                    detail: e.to_string(),
                    bytes: tensor.logical_bytes,
                })?;
                self.upload.upload_slice(&fill, off, &bytes)?;
                moved += bytes.len() as u64;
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

    impl varena::Source for H3SyntheticSource {
        fn fill(
            &self,
            fill: varena::Fill,
            _consumer: Option<u64>,
        ) -> varena::Result<Option<varena::Pin>> {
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

    /// Fixed-VA GPU activation scratch buffers so every block's `CUgraphExec` captures once
    /// and replays across all denoising steps with zero reallocation.
    struct H3Scratch {
        /// `[target_video_tokens, 96]` BF16 target video latent state `x_v`.
        video_latent: DeviceBuf,
        /// `[target_video_tokens, 96]` BF16 predicted video velocity `v_v`.
        video_pred: DeviceBuf,
        /// `[condition_video_tokens, 96]` BF16 keyframe condition latent (optional).
        cond_video_latent: Option<DeviceBuf>,
        /// `[audio_tokens, 32]` BF16 audio latent state `x_a`.
        audio_latent: DeviceBuf,
        /// `[audio_tokens, 32]` BF16 predicted audio velocity `v_a`.
        audio_pred: DeviceBuf,
        /// `[text_tokens, 5120]` BF16 raw Qwen3-VL text conditioning.
        prompt_embeds: DeviceBuf,
        /// `[text_tokens, 5376]` BF16 refined text embeddings (computed once per request).
        refined_text: DeviceBuf,
        /// `[total_tokens, 5376]` BF16 packed sequence `[text | cond_video | audio | target_video]`.
        packed_hidden: DeviceBuf,
        /// `[attn_chunk, 5376]` BF16 working buffer (norm / attn_out / ff_out — non-overlapping).
        work_buf: DeviceBuf,
        /// `[attn_chunk, 7168]` BF16 attention Q projection (chunked for 15s 6–8 GiB runs).
        q_buf: DeviceBuf,
        /// `[total_tokens, 7168]` BF16 attention K projection.
        k_buf: DeviceBuf,
        /// `[total_tokens, 7168]` BF16 attention V projection.
        v_buf: DeviceBuf,
        /// `[attn_chunk, 7168]` BF16 attention output (chunked for 15s 6–8 GiB runs).
        attn_out: DeviceBuf,
        /// `[ff_chunk, 28672]` BF16 chunked SwiGLU gate+up intermediate (or `None` when aliased into `k_buf`).
        ff_gate_up: Option<DeviceBuf>,
        /// `[ff_chunk, 14336]` BF16 chunked SwiGLU activated intermediate (or `None` when aliased into `k_buf`).
        ff_mid: Option<DeviceBuf>,
        /// Byte offset inside `k_buf` for `ff_mid` when aliased (`ff_gate_up` is at offset 0).
        ff_mid_alias_off: u64,
        /// `[num_t_slots, 2688]` BF16 activated timestep embeddings (`silu(time_embedder(t))`).
        temb_silu: DeviceBuf,
        /// `[num_t_slots, 96768]` BF16 per-block AdaLN modulation parameters.
        adaln_mod: DeviceBuf,
        /// `[num_t_slots, 10752]` BF16 final `norm_out` modulation `(shift, scale)`.
        norm_out_mod: DeviceBuf,
        /// `[total_tokens, 48]` F32 3D RoPE cosine table.
        cos_table: DeviceBuf,
        /// `[total_tokens, 48]` F32 3D RoPE sine table.
        sin_table: DeviceBuf,
        /// 32 MiB reusable cuBLASLt workspace.
        cublas_ws: DeviceBuf,
        attn_chunk: usize,
        ff_chunk: usize,
        num_t_slots: usize,
    }

    impl H3Scratch {
        fn allocate(
            runtime: &CudaBlockGraphRuntime,
            cfg: &MinimaxH3Config,
            geom: &H3SequenceGeometry,
            chunk_tokens: Option<usize>,
        ) -> Result<Self> {
            let h = cfg.hidden_size as usize;
            let inner = cfg.attn_inner_dim() as usize;
            let ff = cfg.ffn_dim as usize;
            let v_dim = cfg.video_patch_dim() as usize;
            let a_dim = cfg.audio_in_channels as usize;
            let txt_dim = cfg.text_dim as usize;
            let te_dim = cfg.time_embed_dim as usize;
            let adaln_dim = cfg.adaln_out_dim() as usize;
            let s = geom.total_tokens;
            let attn_chunk = chunk_tokens
                .map_or(s, |c| c.max(geom.text_tokens.max(1)).min(s))
                .max(1);
            let ff_chunk = attn_chunk.clamp(1, MAX_FF_CHUNK_ROWS);
            let num_t_slots = if geom.condition_video_tokens > 0 { 3 } else { 2 };

            let cond_video_latent = if geom.condition_video_tokens > 0 {
                Some(runtime.alloc_buf(geom.condition_video_tokens * v_dim * 2)?)
            } else {
                None
            };

            let k_buf = runtime.alloc_buf(s * inner * 2)?;
            let ff_gate_up_bytes = ff_chunk * 2 * ff * 2;
            let ff_mid_bytes = ff_chunk * ff * 2;
            let ff_mid_alias_off = (ff_gate_up_bytes.div_ceil(256) * 256) as u64;
            let (ff_gate_up, ff_mid) = if k_buf.bytes() >= (ff_mid_alias_off as usize) + ff_mid_bytes
            {
                // `k_buf` is 100% dead during SwiGLU FFN; aliasing saves ~168 MiB on 15s 6 GiB runs!
                (None, None)
            } else {
                (
                    Some(runtime.alloc_buf(ff_gate_up_bytes)?),
                    Some(runtime.alloc_buf(ff_mid_bytes)?),
                )
            };

            Ok(Self {
                video_latent: runtime.alloc_buf(geom.target_video_tokens * v_dim * 2)?,
                video_pred: runtime.alloc_buf(geom.target_video_tokens * v_dim * 2)?,
                cond_video_latent,
                audio_latent: runtime.alloc_buf(geom.audio_tokens * a_dim * 2)?,
                audio_pred: runtime.alloc_buf(geom.audio_tokens * a_dim * 2)?,
                prompt_embeds: runtime.alloc_buf(geom.text_tokens * txt_dim * 2)?,
                refined_text: runtime.alloc_buf(geom.text_tokens * h * 2)?,
                packed_hidden: runtime.alloc_buf(s * h * 2)?,
                work_buf: runtime.alloc_buf(attn_chunk * h * 2)?,
                q_buf: runtime.alloc_buf(attn_chunk * inner * 2)?,
                k_buf,
                v_buf: runtime.alloc_buf(s * inner * 2)?,
                attn_out: runtime.alloc_buf(attn_chunk * inner * 2)?,
                ff_gate_up,
                ff_mid,
                ff_mid_alias_off,
                temb_silu: runtime.alloc_buf(num_t_slots * te_dim * 2)?,
                adaln_mod: runtime.alloc_buf(num_t_slots * adaln_dim * 2)?,
                norm_out_mod: runtime.alloc_buf(num_t_slots * 2 * h * 2)?,
                cos_table: runtime.alloc_buf(s * H3_ROPE_HALF_ROTARY_DIM * 4)?,
                sin_table: runtime.alloc_buf(s * H3_ROPE_HALF_ROTARY_DIM * 4)?,
                cublas_ws: runtime.alloc_buf(CUBLAS_WORKSPACE_BYTES)?,
                attn_chunk,
                ff_chunk,
                num_t_slots,
            })
        }

        fn ff_gate_up_ptr(&self) -> CuDevicePtr {
            self.ff_gate_up
                .as_ref()
                .map_or_else(|| self.k_buf.ptr(), DeviceBuf::ptr)
        }

        fn ff_mid_ptr(&self) -> CuDevicePtr {
            self.ff_mid
                .as_ref()
                .map_or_else(|| self.k_buf.ptr() + self.ff_mid_alias_off, DeviceBuf::ptr)
        }

        fn total_bytes(&self) -> u64 {
            let cond = self.cond_video_latent.as_ref().map_or(0, DeviceBuf::bytes);
            let ff_gu = self.ff_gate_up.as_ref().map_or(0, DeviceBuf::bytes);
            let ff_m = self.ff_mid.as_ref().map_or(0, DeviceBuf::bytes);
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
                + ff_gu
                + ff_m
                + self.temb_silu.bytes()
                + self.adaln_mod.bytes()
                + self.norm_out_mod.bytes()
                + self.cos_table.bytes()
                + self.sin_table.bytes()
                + self.cublas_ws.bytes()) as u64
        }
    }

    /// Contiguous modality segment inside `packed_hidden`: `(start_row, row_count, t_slot, modality_tag)`.
    #[derive(Clone, Copy)]
    struct PackedSegment {
        start: usize,
        len: usize,
        t_slot: usize,
        tag: u8,
    }

    fn packed_segments(geom: &H3SequenceGeometry) -> Vec<PackedSegment> {
        let mut segs = Vec::with_capacity(4);
        segs.push(PackedSegment {
            start: 0,
            len: geom.text_tokens,
            t_slot: 0,
            tag: H3_TEXT_TAG,
        });
        if geom.condition_video_tokens > 0 {
            segs.push(PackedSegment {
                start: geom.condition_start,
                len: geom.condition_video_tokens,
                t_slot: 2,
                tag: H3_VIDEO_TAG,
            });
        }
        segs.push(PackedSegment {
            start: geom.audio_start,
            len: geom.audio_tokens,
            t_slot: 1,
            tag: H3_AUDIO_TAG,
        });
        segs.push(PackedSegment {
            start: geom.video_start,
            len: geom.target_video_tokens,
            t_slot: 0,
            tag: H3_VIDEO_TAG,
        });
        segs
    }

    /// Re-pack a subset of `BoundTensor`s into a standalone `varena` `BlockRegionLayout`
    /// starting at offset 0 (256 B tensor alignment, 2 MiB region alignment).
    fn repack_sub_layout(
        base: &BlockRegionLayout,
        name: String,
        mut tensors: Vec<BoundTensor>,
    ) -> BlockRegionLayout {
        const TENSOR_ALIGN: u64 = 256;
        const REGION_ALIGN: u64 = 2 * 1024 * 1024;
        let mut cursor = 0u64;
        let mut raw_stored_bytes = 0u64;
        let mut logical_bytes = 0u64;
        for tensor in &mut tensors {
            logical_bytes = logical_bytes.saturating_add(tensor.logical_bytes);
            for part in &mut tensor.parts {
                cursor = cursor.div_ceil(TENSOR_ALIGN) * TENSOR_ALIGN;
                part.region_offset = cursor;
                cursor = cursor.saturating_add(part.length);
                raw_stored_bytes = raw_stored_bytes.saturating_add(part.length);
            }
        }
        let aligned_bytes = (cursor.max(TENSOR_ALIGN)).div_ceil(REGION_ALIGN) * REGION_ALIGN;
        BlockRegionLayout {
            name,
            kind: base.kind,
            aligned_bytes,
            raw_stored_bytes,
            logical_bytes,
            dominant_lane: base.dominant_lane,
            tensors,
        }
    }

    /// Three-phase split of one 1.29 GB H3 transformer block (`adaln` 496 MiB / `attn` 294 MiB /
    /// `ffn` 441 MiB) used under tight 6 GiB 15s 109k-token streaming so peak single-region weight
    /// residency stays `< 500 MiB` (`total VRAM < 6.0 GiB`).
    struct H3SplitBlock {
        adaln: H3BoundRegion,
        attn: H3BoundRegion,
        ffn: H3BoundRegion,
    }

    /// End-to-end MiniMax-H3 GPU executor (`cuBLASLt` + `EmberKernelOps` + `H3PtxOps` +
    /// `varena` VMM + per-block `CUgraphExec`).
    ///
    /// Field declaration order guarantees GPU resources (`scratch`, `blocks`, `split_blocks`,
    /// `refiner_phases`, `pinned`, `ptx`, `cublas`, `ops`) drop BEFORE `runtime` releases the
    /// primary CUDA context, and `Drop` destroys all `CUgraphExec` handles first while every
    /// fatbin/module is still loaded.
    pub struct MinimaxH3GpuRunner {
        model: MinimaxH3Model,
        geom: H3SequenceGeometry,
        time_embedder: HostTimeEmbedder,
        scratch: H3Scratch,
        blocks: Vec<H3BoundRegion>,
        split_blocks: Vec<H3SplitBlock>,
        refiner_phases: Vec<(H3BoundRegion, H3BoundRegion)>,
        pinned: H3BoundRegion,
        ptx: H3PtxOps,
        cublas: CublasLt,
        ops: EmberKernelOps,
        telemetry: Arc<IoTelemetry>,
        weight_bytes: u64,
        process_init_ms: f64,
        initial_upload_ms: f64,
        vram_limit_bytes: Option<u64>,
        synthetic: bool,
        use_varena: bool,
        use_graphs: bool,
        varena_device: Option<&'static varena::Device>,
        runtime: CudaBlockGraphRuntime,
    }

    impl Drop for MinimaxH3GpuRunner {
        fn drop(&mut self) {
            // Destroy captured CUgraphExec handles while PTX/sidecar/cuBLASLt/context are all live.
            self.runtime.destroy_block_graphs();
        }
    }

    impl MinimaxH3GpuRunner {
        /// Build a live MiniMax-H3 GPU runner from a `tensorfs` checkpoint or synthetic BF16 weights.
        pub fn build(config: &H3BenchConfig) -> Result<Self> {
            let init_t0 = Instant::now();
            if !config.synthetic && config.store_path.is_none() {
                return Err(MinimaxH3Error::Config(
                    "specify either `--store <CHECKPOINT>` or `--synthetic`".into(),
                ));
            }

            // Optional parity metadata override from `--load-inputs <dir>/meta.json`.
            let mut width = config.width;
            let mut height = config.height;
            let mut num_frames = config.num_frames;
            let mut text_tokens = config.text_tokens;
            if let Some(ref input_dir) = config.load_inputs {
                let meta_path = input_dir.join("meta.json");
                if meta_path.exists() {
                    let meta: ParityInputMeta =
                        serde_json::from_slice(&std::fs::read(&meta_path)?)?;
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

            // 1. Resolve MiniMax-H3 architecture & 256-byte aligned weight regions.
            let (checkpoint, model, resolved, time_embedder) = if let Some(ref store_path) =
                config.store_path
            {
                let ck = Arc::new(Checkpoint::folder(store_path, None)?);
                let comp_name = config.variant.component_name();
                let tf = ck.component(comp_name)?;
                let model = MinimaxH3Model::from_component(tf)?;
                let resolved =
                    CheckpointResolver::resolve(ck.header(), &model)?.repack_logical_bf16();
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

            let block_count = resolved.blocks.len();

            // 2. Activate `varena` VMM (if enabled) and enforce optional `--vram-gib` budget.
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

            // 3. Initialize CUDA Driver runtime, cuBLASLt, Ember kernel sidecar, and H3 PTX ops.
            let runtime = CudaBlockGraphRuntime::new_on_device(config.device, block_count)?;
            let cublas = CublasLt::load()?;
            let ops = EmberKernelOps::load(&config.sidecar_path)?;
            let ptx = H3PtxOps::load(&runtime)?;

            let process_init_ms = init_t0.elapsed().as_secs_f64() * 1000.0;
            let upload_t0 = Instant::now();

            // 4. Split refiner layers out of `pinned` (`1.69 GB -> 148 MiB` core pinned + per-layer
            //    `attn`/`ffn` refiner phases), and under tight `<= 6.5 GiB` chunked 15s mode also
            //    split each 1.29 GB main block into 3 sub-regions (`adaln` 496 MiB / `attn` 294 MiB
            //    / `ffn` 441 MiB) so peak VRAM stays strictly `< 6.0 GiB`.
            let eff_chunk = config.chunk_tokens.or_else(|| {
                MinimaxH3Model::recommended_chunk_tokens(config.vram_limit_bytes, geom.total_tokens)
            });
            let tight_split = varena_device.is_some()
                && config
                    .vram_limit_bytes
                    .is_some_and(|lim| lim <= 6_979_321_856) // <= 6.5 GiB
                && eff_chunk.is_some_and(|c| c < geom.total_tokens);

            let num_refiner = model.config.num_refiner_layers;
            let mut core_pinned_tensors = Vec::new();
            let mut refiner_attn_tensors: Vec<Vec<BoundTensor>> = vec![Vec::new(); num_refiner];
            let mut refiner_ffn_tensors: Vec<Vec<BoundTensor>> = vec![Vec::new(); num_refiner];
            for tensor in &resolved.pinned.tensors {
                if let Some(rest) = tensor.key.strip_prefix("token_refiner.refiner_blocks.")
                    && let Some((idx_str, suffix)) = rest.split_once('.')
                    && let Ok(r_idx) = idx_str.parse::<usize>()
                    && r_idx < num_refiner
                {
                    if suffix.starts_with("ff.") || suffix.starts_with("norm2.") {
                        refiner_ffn_tensors[r_idx].push(tensor.clone());
                    } else {
                        refiner_attn_tensors[r_idx].push(tensor.clone());
                    }
                    continue;
                }
                core_pinned_tensors.push(tensor.clone());
            }
            let pinned_core_layout = repack_sub_layout(
                &resolved.pinned,
                "pinned_core".to_owned(),
                core_pinned_tensors,
            );
            let mut refiner_layouts = Vec::with_capacity(num_refiner);
            for r_idx in 0..num_refiner {
                let attn_l = repack_sub_layout(
                    &resolved.pinned,
                    format!("refiner_{r_idx}_attn"),
                    std::mem::take(&mut refiner_attn_tensors[r_idx]),
                );
                let ffn_l = repack_sub_layout(
                    &resolved.pinned,
                    format!("refiner_{r_idx}_ffn"),
                    std::mem::take(&mut refiner_ffn_tensors[r_idx]),
                );
                refiner_layouts.push((attn_l, ffn_l));
            }

            let set_name = model.variant_name();
            let (pinned, refiner_phases, blocks, split_blocks) = if let Some(vdev) = varena_device {
                let upload = Arc::new(VarenaUploadContext::from_runtime(&runtime)?);
                let bind_varena =
                    |layout: BlockRegionLayout, seed: u64| -> Result<H3BoundRegion> {
                        let offsets = build_offsets(&layout);
                        let aligned_len = usize::try_from(layout.aligned_bytes).map_err(|_| {
                            MinimaxH3Error::Runtime(format!(
                                "region {:?} size {} exceeds usize",
                                layout.name, layout.aligned_bytes
                            ))
                        })?;
                        let source: Arc<dyn varena::Source> = match &checkpoint {
                            Some(ck) => Arc::new(H3CheckpointSource {
                                upload: Arc::clone(&upload),
                                checkpoint: Arc::clone(ck),
                                component: resolved.component.clone(),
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
                            offsets,
                            backing: H3RegionBacking::Varena(region),
                        })
                    };
                let pinned = bind_varena(pinned_core_layout, config.seed)?;
                let mut refiner_phases = Vec::with_capacity(num_refiner);
                for (r_idx, (attn_l, ffn_l)) in refiner_layouts.into_iter().enumerate() {
                    let attn = bind_varena(
                        attn_l,
                        config.seed.wrapping_add(((r_idx * 2 + 1) as u64) * 3571),
                    )?;
                    let ffn = bind_varena(
                        ffn_l,
                        config.seed.wrapping_add(((r_idx * 2 + 2) as u64) * 3571),
                    )?;
                    refiner_phases.push((attn, ffn));
                }
                if tight_split {
                    let mut split_blocks = Vec::with_capacity(block_count);
                    for (i, layout) in resolved.blocks.iter().enumerate() {
                        let mut adaln_t = Vec::new();
                        let mut attn_t = Vec::new();
                        let mut ffn_t = Vec::new();
                        for t in &layout.tensors {
                            if t.key.contains(".adaln_proj.") {
                                adaln_t.push(t.clone());
                            } else if t.key.contains(".ff.") || t.key.contains(".norm2.") {
                                ffn_t.push(t.clone());
                            } else {
                                attn_t.push(t.clone());
                            }
                        }
                        let base_seed = config.seed.wrapping_add((i as u64 + 1) * 1009);
                        let adaln = bind_varena(
                            repack_sub_layout(layout, format!("block_{i}_adaln"), adaln_t),
                            base_seed,
                        )?;
                        let attn = bind_varena(
                            repack_sub_layout(layout, format!("block_{i}_attn"), attn_t),
                            base_seed.wrapping_add(17),
                        )?;
                        let ffn = bind_varena(
                            repack_sub_layout(layout, format!("block_{i}_ffn"), ffn_t),
                            base_seed.wrapping_add(31),
                        )?;
                        split_blocks.push(H3SplitBlock { adaln, attn, ffn });
                    }
                    (pinned, refiner_phases, Vec::new(), split_blocks)
                } else {
                    let mut blocks = Vec::with_capacity(block_count);
                    for (i, layout) in resolved.blocks.iter().enumerate() {
                        blocks.push(bind_varena(
                            layout.clone(),
                            config.seed.wrapping_add((i as u64 + 1) * 1009),
                        )?);
                    }
                    (pinned, refiner_phases, blocks, Vec::new())
                }
            } else {
                let bind_standalone =
                    |layout: BlockRegionLayout, seed: u64| -> Result<H3BoundRegion> {
                        let offsets = build_offsets(&layout);
                        let aligned_len = usize::try_from(layout.aligned_bytes).map_err(|_| {
                            MinimaxH3Error::Runtime(format!(
                                "region {:?} size {} exceeds usize",
                                layout.name, layout.aligned_bytes
                            ))
                        })?;
                        let buf = runtime.alloc_buf(aligned_len.max(256))?;
                        buf.zero_async(runtime.copy_stream_handle())?;
                        runtime.sync_copy()?;
                        match &checkpoint {
                            Some(ck) => {
                                let mut moved = 0u64;
                                for tensor in &layout.tensors {
                                    let bytes = read_checkpoint_tensor_as_bf16(
                                        ck,
                                        &resolved.component,
                                        tensor,
                                        &telemetry,
                                    )?;
                                    let off = primary_offset(tensor)?;
                                    buf.upload_at_sync(off, &bytes, runtime.copy_stream_handle())?;
                                    moved += bytes.len() as u64;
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
                                for tensor in &layout.tensors {
                                    if tensor.logical_shape.len() == 1 {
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
                            offsets,
                            backing: H3RegionBacking::Standalone(buf),
                        })
                    };
                let pinned = bind_standalone(pinned_core_layout, config.seed)?;
                let mut refiner_phases = Vec::with_capacity(num_refiner);
                for (r_idx, (attn_l, ffn_l)) in refiner_layouts.into_iter().enumerate() {
                    let attn = bind_standalone(
                        attn_l,
                        config.seed.wrapping_add(((r_idx * 2 + 1) as u64) * 3571),
                    )?;
                    let ffn = bind_standalone(
                        ffn_l,
                        config.seed.wrapping_add(((r_idx * 2 + 2) as u64) * 3571),
                    )?;
                    refiner_phases.push((attn, ffn));
                }
                let mut blocks = Vec::with_capacity(block_count);
                for (i, layout) in resolved.blocks.iter().enumerate() {
                    blocks.push(bind_standalone(
                        layout.clone(),
                        config.seed.wrapping_add((i as u64 + 1) * 1009),
                    )?);
                }
                (pinned, refiner_phases, blocks, Vec::new())
            };

            // 5. Allocate fixed-VA activation scratch (auto-chunking for 15s on 6–8 GiB caps)
            //    & upload 3D RoPE tables + initial latents/text.
            let scratch = H3Scratch::allocate(&runtime, &model.config, &geom, eff_chunk)?;
            let pos_ids = build_h3_position_ids(&geom);
            let (cos_host, sin_host) =
                build_h3_rope_tables(&pos_ids, model.config.rope_freq_dim, model.config.rope_theta);
            upload_f32_slice(&scratch.cos_table, &cos_host, runtime.copy_stream_handle())?;
            upload_f32_slice(&scratch.sin_table, &sin_host, runtime.copy_stream_handle())?;

            let v_elems = geom.target_video_tokens * (model.config.video_patch_dim() as usize);
            let a_elems = geom.audio_tokens * (model.config.audio_in_channels as usize);
            let t_elems = geom.text_tokens * (model.config.text_dim as usize);

            let (video_bytes, audio_bytes, text_bytes) = if let Some(ref input_dir) =
                config.load_inputs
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

            scratch
                .video_latent
                .upload_sync(&video_bytes, runtime.copy_stream_handle())?;
            scratch
                .audio_latent
                .upload_sync(&audio_bytes, runtime.copy_stream_handle())?;
            scratch
                .prompt_embeds
                .upload_sync(&text_bytes, runtime.copy_stream_handle())?;

            if let Some(ref cond_buf) = scratch.cond_video_latent {
                let c_elems =
                    geom.condition_video_tokens * (model.config.video_patch_dim() as usize);
                let cond_bytes = if let Some(ref input_dir) = config.load_inputs {
                    load_input_tensor_bf16(input_dir, "cond_video_latent", c_elems)?
                } else {
                    deterministic_bf16_vec(config.seed ^ 0x4833_434F_4E04, c_elems, 0.25)
                };
                cond_buf.upload_sync(&cond_bytes, runtime.copy_stream_handle())?;
            }

            let initial_upload_ms = upload_t0.elapsed().as_secs_f64() * 1000.0;

            Ok(Self {
                model,
                geom,
                time_embedder,
                scratch,
                blocks,
                split_blocks,
                refiner_phases,
                pinned,
                ptx,
                cublas,
                ops,
                telemetry,
                weight_bytes: resolved.total_stored_bytes,
                process_init_ms,
                initial_upload_ms,
                vram_limit_bytes: config.vram_limit_bytes,
                synthetic: checkpoint.is_none(),
                use_varena: varena_device.is_some(),
                use_graphs: config.use_graphs,
                varena_device,
                runtime,
            })
        }

        /// Execute `config.steps` full MiniMax-H3 denoising steps on GPU, capturing per-block
        /// `CUgraphExec` graphs on step 0 and replaying them on steps `1..steps`, returning the
        /// complete JSON telemetry & parity report.
        pub fn run_benchmark(&mut self, config: &H3BenchConfig) -> Result<H3BenchReport> {
            let schedule = H3DualSchedule::build(config.steps.max(1), config.turbo)?;
            let eval_count = schedule.num_evaluations();
            let sm_code = self.runtime.sm_code()?;
            let segments = packed_segments(&self.geom);

            let mut per_step_ms = Vec::with_capacity(eval_count);
            let mut h2d_bytes_per_step = Vec::with_capacity(eval_count);
            let mut graph_capture_ms = 0.0_f64;
            let mut prefetch_stall_ms = 0.0_f64;
            let mut block_replay_sum_ms = 0.0_f64;
            let mut block_replay_count = 0usize;
            let mut peak_vram_bytes = 0u64;
            let mut total_vram_bytes = 0u64;

            let block_count = self.model.config.num_layers;
            let mut block_events = Vec::with_capacity(block_count);
            for _ in 0..block_count {
                block_events.push((self.runtime.timing_event()?, self.runtime.timing_event()?));
            }

            // 1. Refine text embeddings ONCE before the denoising loop (step-invariant!).
            prefetch_stall_ms += self.run_text_refiner()?;
            self.runtime.sync_compute()?;

            let denoise_start = Instant::now();

            for step_idx in 0..eval_count {
                let step_t0 = Instant::now();
                let h2d_before = self.telemetry.snapshot_h2d();
                let measure_block = step_idx > 0 || eval_count == 1;
                let sample_vram = step_idx == 0;

                let t_video = schedule.video.timesteps[step_idx];
                let t_audio = schedule.audio.timesteps[step_idx];

                // 2. Upload step timestep embeddings + pack [text | cond_video | audio | target_video].
                prefetch_stall_ms += self.run_step_prefix(t_video, t_audio)?;

                // 3. Execute all 50 main transformer blocks with varena VMM streaming (+ 3-phase
                //    sub-region streaming under tight <= 6.5 GiB 15s 109k-token mode).
                if !self.split_blocks.is_empty() {
                    self.runtime.sync_compute()?;
                    for (block_idx, (ev_start, ev_end)) in block_events.iter().enumerate() {
                        let compute_stream = self.runtime.compute_stream_handle();
                        let sb = &self.split_blocks[block_idx];
                        if measure_block {
                            ev_start.record(compute_stream)?;
                        }
                        {
                            let (_pin, stall_ms) = sb.adaln.acquire_pin(compute_stream)?;
                            prefetch_stall_ms += stall_ms;
                            record_h3_block_adaln(
                                block_idx,
                                &self.model.config,
                                &sb.adaln,
                                &self.scratch,
                                &self.cublas,
                                &self.ptx,
                                compute_stream,
                            )?;
                            drop(_pin);
                            self.runtime.sync_compute()?;
                        }
                        if sample_vram && let Ok((free, total)) = self.runtime.mem_info() {
                            total_vram_bytes = total as u64;
                            let used = total.saturating_sub(free) as u64;
                            if used > peak_vram_bytes {
                                peak_vram_bytes = used;
                            }
                        }
                        {
                            let (_pin, stall_ms) = sb.attn.acquire_pin(compute_stream)?;
                            prefetch_stall_ms += stall_ms;
                            record_h3_block_chunked_attn(
                                block_idx,
                                &self.model.config,
                                &self.geom,
                                &segments,
                                &sb.attn,
                                &self.scratch,
                                &self.cublas,
                                &self.ops,
                                &self.ptx,
                                compute_stream,
                            )?;
                            drop(_pin);
                            self.runtime.sync_compute()?;
                        }
                        {
                            let (_pin, stall_ms) = sb.ffn.acquire_pin(compute_stream)?;
                            prefetch_stall_ms += stall_ms;
                            record_h3_block_chunked_ffn(
                                block_idx,
                                &self.model.config,
                                &self.geom,
                                &segments,
                                &sb.ffn,
                                &self.scratch,
                                &self.cublas,
                                &self.ops,
                                &self.ptx,
                                compute_stream,
                            )?;
                            drop(_pin);
                            self.runtime.sync_compute()?;
                        }
                        if measure_block {
                            ev_end.record(compute_stream)?;
                        }
                        if sample_vram && let Ok((free, total)) = self.runtime.mem_info() {
                            total_vram_bytes = total as u64;
                            let used = total.saturating_sub(free) as u64;
                            if used > peak_vram_bytes {
                                peak_vram_bytes = used;
                            }
                        }
                    }
                } else {
                    for (block_idx, (ev_start, ev_end)) in block_events.iter().enumerate() {
                        let compute_stream = self.runtime.compute_stream_handle();
                        let (_pin, stall_ms) = self.blocks[block_idx].acquire_pin(compute_stream)?;
                        prefetch_stall_ms += stall_ms;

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
                                let geom = &self.geom;
                                let scratch = &self.scratch;
                                let cublas = &self.cublas;
                                let ops = &self.ops;
                                let ptx = &self.ptx;
                                self.runtime.capture_block_graph(block_idx, || {
                                    record_h3_transformer_block(
                                        block_idx,
                                        cfg,
                                        geom,
                                        &segments,
                                        block,
                                        scratch,
                                        cublas,
                                        ops,
                                        ptx,
                                        compute_stream,
                                    )
                                    .map_err(|e| ember_dit::Error::Kernel(e.to_string()))
                                })?;
                                graph_capture_ms += cap_t0.elapsed().as_secs_f64() * 1000.0;
                                drop(cap_guard);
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
                            record_h3_transformer_block(
                                block_idx,
                                &self.model.config,
                                &self.geom,
                                &segments,
                                &self.blocks[block_idx],
                                &self.scratch,
                                &self.cublas,
                                &self.ops,
                                &self.ptx,
                                compute_stream,
                            )?;
                            if measure_block {
                                ev_end.record(compute_stream)?;
                            }
                        }

                        if sample_vram && let Ok((free, total)) = self.runtime.mem_info() {
                            total_vram_bytes = total as u64;
                            let used = total.saturating_sub(free) as u64;
                            if used > peak_vram_bytes {
                                peak_vram_bytes = used;
                            }
                        }
                    }
                }

                // 4. Final norm_out + proj_out / audio_proj_out + exact dual-modality Euler steps.
                let v_sigma_t = 1.0_f32 - t_video;
                let v_ratio = schedule.video.sigmas[step_idx + 1] / schedule.video.sigmas[step_idx];
                let a_sigma_t = 1.0_f32 - t_audio;
                let a_ratio = schedule.audio.sigmas[step_idx + 1] / schedule.audio.sigmas[step_idx];
                prefetch_stall_ms += self.run_step_suffix_and_euler(
                    v_sigma_t, v_ratio, a_sigma_t, a_ratio,
                )?;

                self.runtime.sync_compute()?;
                per_step_ms.push(step_t0.elapsed().as_secs_f64() * 1000.0);
                h2d_bytes_per_step.push(self.telemetry.snapshot_h2d().saturating_sub(h2d_before));

                if measure_block {
                    for (ev_s, ev_e) in &block_events {
                        block_replay_sum_ms += f64::from(ev_e.elapsed_ms_since(ev_s)?);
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

            // Download final denoised video & audio latents for stats and parity dump.
            let mut raw_video = vec![0u8; self.scratch.video_latent.bytes()];
            self.scratch
                .video_latent
                .download_sync(&mut raw_video, self.runtime.compute_stream_handle())?;
            let (video_f32, video_latent_stats) = summarize_bf16_bytes(&raw_video);

            let mut raw_audio = vec![0u8; self.scratch.audio_latent.bytes()];
            self.scratch
                .audio_latent
                .download_sync(&mut raw_audio, self.runtime.compute_stream_handle())?;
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

            let evictions = self
                .varena_device
                .and_then(|vdev| vdev.stats().ok())
                .map_or(0, |st| st.evictions);

            let disk_bytes_read = self.telemetry.disk_bytes_read.load(Ordering::Relaxed);
            let disk_load_ms =
                (self.telemetry.disk_load_ns.load(Ordering::Relaxed) as f64) / 1_000_000.0;
            let disk_gbps = if disk_load_ms > 0.0 {
                (disk_bytes_read as f64) / (disk_load_ms * 1e6)
            } else {
                0.0
            };
            let h2d_bytes_moved = self.telemetry.snapshot_h2d();
            let non_finite_count =
                video_latent_stats.non_finite + audio_latent_stats.non_finite;
            let latent_l2_norm = (video_latent_stats.l2_norm.powi(2)
                + audio_latent_stats.l2_norm.powi(2))
            .sqrt();

            Ok(H3BenchReport {
                model: "minimax-h3".into(),
                variant: self.model.variant_name(),
                sm_code,
                synthetic_weights: self.synthetic,
                use_varena: self.use_varena,
                use_graphs: self.use_graphs,
                width: self.geom.width,
                height: self.geom.height,
                num_frames: self.geom.num_frames,
                num_latent_frames: self.geom.num_latent_frames,
                video_tokens: self.geom.target_video_tokens,
                audio_tokens: self.geom.audio_tokens,
                text_tokens: self.geom.text_tokens,
                total_tokens: self.geom.total_tokens,
                chunk_tokens: self.scratch.attn_chunk,
                steps: eval_count,
                turbo: schedule.turbo,
                num_layers: self.model.config.num_layers,
                num_refiner_layers: self.model.config.num_refiner_layers,
                weight_bytes: self.weight_bytes,
                activation_bytes: self.scratch.total_bytes(),
                vram_limit_gib: self
                    .vram_limit_bytes
                    .map(|b| (b as f64) / ((1u64 << 30) as f64)),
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
                total_denoise_ms,
                h2d_bytes_moved,
                h2d_bytes_per_step,
                evictions,
                prefetch_stall_ms,
                peak_vram_bytes,
                peak_vram_gib: (peak_vram_bytes as f64) / ((1u64 << 30) as f64),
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

        /// Run `context_embedder` + 2 `token_refiner` blocks (streamed in `attn`/`ffn` phases) +
        /// `token_refiner.final_norm` once.
        fn run_text_refiner(&self) -> Result<f64> {
            let stream = self.runtime.compute_stream_handle();
            let mut stall_ms = 0.0_f64;
            let cfg = &self.model.config;
            let h = cfg.hidden_size as usize;
            let inner = cfg.attn_inner_dim() as usize;
            let ff = cfg.ffn_dim as usize;
            let heads = cfg.num_attention_heads as i32;
            let head_dim = cfg.attention_head_dim as i32;
            let t_len = self.geom.text_tokens;

            // 1. context_embedder: [T, 5120] -> [T, 5376] + bias
            {
                let (_pin, s_ms) = self.pinned.acquire_pin(stream)?;
                stall_ms += s_ms;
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
                drop(_pin);
                if !self.split_blocks.is_empty() {
                    self.runtime.sync_compute()?;
                }
            }

            // 2. Token refiner blocks (streamed in attn / ffn phases so peak VRAM stays < 500 MiB).
            for (r_idx, (ref_attn, ref_ffn)) in self.refiner_phases.iter().enumerate() {
                let p = format!("token_refiner.refiner_blocks.{r_idx}");
                {
                    let (_pin, s_ms) = ref_attn.acquire_pin(stream)?;
                    stall_ms += s_ms;
                    self.ops.rms_norm_bf16(
                        self.scratch.refined_text.ptr(),
                        Some(ref_attn.tensor_va(&format!("{p}.norm1.weight"))?),
                        self.scratch.work_buf.ptr(),
                        t_len as i64,
                        h as i32,
                        cfg.norm_eps,
                        stream,
                    )?;
                    self.cublas.linear_bf16(
                        self.scratch.work_buf.ptr(),
                        ref_attn.tensor_va(&format!("{p}.attn.to_q.weight"))?,
                        self.scratch.q_buf.ptr(),
                        t_len,
                        inner,
                        h,
                        &self.scratch.cublas_ws,
                        stream,
                    )?;
                    self.cublas.linear_bf16(
                        self.scratch.work_buf.ptr(),
                        ref_attn.tensor_va(&format!("{p}.attn.to_k.weight"))?,
                        self.scratch.k_buf.ptr(),
                        t_len,
                        inner,
                        h,
                        &self.scratch.cublas_ws,
                        stream,
                    )?;
                    self.cublas.linear_bf16(
                        self.scratch.work_buf.ptr(),
                        ref_attn.tensor_va(&format!("{p}.attn.to_v.weight"))?,
                        self.scratch.v_buf.ptr(),
                        t_len,
                        inner,
                        h,
                        &self.scratch.cublas_ws,
                        stream,
                    )?;
                    self.ops.qk_rms_norm_bf16(
                        self.scratch.q_buf.ptr(),
                        ref_attn.tensor_va(&format!("{p}.attn.norm_q.weight"))?,
                        self.scratch.q_buf.ptr(),
                        t_len as i64,
                        heads,
                        head_dim,
                        inner as i64,
                        cfg.qk_norm_eps,
                        stream,
                    )?;
                    self.ops.qk_rms_norm_bf16(
                        self.scratch.k_buf.ptr(),
                        ref_attn.tensor_va(&format!("{p}.attn.norm_k.weight"))?,
                        self.scratch.k_buf.ptr(),
                        t_len as i64,
                        heads,
                        head_dim,
                        inner as i64,
                        cfg.qk_norm_eps,
                        stream,
                    )?;
                    self.ops.flash_sdpa_bf16(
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
                        ref_attn.tensor_va(&format!("{p}.attn.to_out.0.weight"))?,
                        self.scratch.work_buf.ptr(),
                        t_len,
                        h,
                        inner,
                        &self.scratch.cublas_ws,
                        stream,
                    )?;
                    self.ops.gated_residual_bf16(
                        self.scratch.refined_text.ptr(),
                        self.scratch.work_buf.ptr(),
                        None,
                        t_len as i64,
                        h as i32,
                        0,
                        stream,
                    )?;
                    drop(_pin);
                    if !self.split_blocks.is_empty() {
                        self.runtime.sync_compute()?;
                    }
                }

                // Refiner SwiGLU FFN (chunked in case text_tokens > ff_chunk).
                {
                    let (_pin, s_ms) = ref_ffn.acquire_pin(stream)?;
                    stall_ms += s_ms;
                    self.ops.rms_norm_bf16(
                        self.scratch.refined_text.ptr(),
                        Some(ref_ffn.tensor_va(&format!("{p}.norm2.weight"))?),
                        self.scratch.work_buf.ptr(),
                        t_len as i64,
                        h as i32,
                        cfg.norm_eps,
                        stream,
                    )?;
                    let w_ff0 = ref_ffn.tensor_va(&format!("{p}.ff.net.0.proj.weight"))?;
                    let w_ff2 = ref_ffn.tensor_va(&format!("{p}.ff.net.2.weight"))?;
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
                        &self.ops,
                        stream,
                    )?;
                    self.ops.gated_residual_bf16(
                        self.scratch.refined_text.ptr(),
                        self.scratch.work_buf.ptr(),
                        None,
                        t_len as i64,
                        h as i32,
                        0,
                        stream,
                    )?;
                    drop(_pin);
                    if !self.split_blocks.is_empty() {
                        self.runtime.sync_compute()?;
                    }
                }
            }

            // 3. token_refiner.final_norm (in-place RMSNorm).
            {
                let (_pin, s_ms) = self.pinned.acquire_pin(stream)?;
                stall_ms += s_ms;
                self.ops.rms_norm_bf16(
                    self.scratch.refined_text.ptr(),
                    Some(self.pinned.tensor_va("token_refiner.final_norm.weight")?),
                    self.scratch.refined_text.ptr(),
                    t_len as i64,
                    h as i32,
                    cfg.final_norm_eps,
                    stream,
                )?;
            }
            Ok(stall_ms)
        }

        /// Upload exact FP32-computed `silu(time_embedder(t))` slots and scatter modality inputs
        /// into contiguous `packed_hidden = [text | cond_video | target_audio | target_video]`.
        fn run_step_prefix(&self, t_video: f32, t_audio: f32) -> Result<f64> {
            let stream = self.runtime.compute_stream_handle();
            let (_pin, stall_ms) = self.pinned.acquire_pin(stream)?;
            let cfg = &self.model.config;
            let h = cfg.hidden_size as usize;
            let v_dim = cfg.video_patch_dim() as usize;
            let a_dim = cfg.audio_in_channels as usize;

            // 1. Exact FP32 `time_embedder` + `silu(temb)` uploaded as `[num_t_slots, 2688]` BF16.
            let mut temb_bytes =
                Vec::with_capacity(self.scratch.num_t_slots * (cfg.time_embed_dim as usize) * 2);
            temb_bytes.extend_from_slice(&self.time_embedder.embed_silu_bf16(t_video));
            temb_bytes.extend_from_slice(&self.time_embedder.embed_silu_bf16(t_audio));
            if self.scratch.num_t_slots == 3 {
                temb_bytes.extend_from_slice(
                    &self
                        .time_embedder
                        .embed_silu_bf16(t_video.max(H3_KEYFRAME_NOISE_AUG)),
                );
            }
            self.scratch.temb_silu.upload_sync(&temb_bytes, stream)?;

            // 2. Copy pre-refined text rows into `packed_hidden[0..text_tokens]`.
            self.ptx.copy_dtod_async(
                self.scratch.packed_hidden.ptr(),
                self.scratch.refined_text.ptr(),
                self.geom.text_tokens * h * 2,
                stream,
            )?;

            // 3. Project optional keyframe condition video rows into `packed_hidden[cond_start..]`.
            let w_proj_in = self.pinned.tensor_va("proj_in.weight")?;
            let b_proj_in = self.pinned.tensor_va("proj_in.bias")?;
            if let Some(ref cond_buf) = self.scratch.cond_video_latent {
                let cond_dst = self
                    .scratch
                    .packed_hidden
                    .ptr_at(self.geom.condition_start * h * 2)?;
                self.cublas.linear_bf16(
                    cond_buf.ptr(),
                    w_proj_in,
                    cond_dst,
                    self.geom.condition_video_tokens,
                    h,
                    v_dim,
                    &self.scratch.cublas_ws,
                    stream,
                )?;
                self.ptx.add_bias_bf16(
                    cond_dst,
                    b_proj_in,
                    self.geom.condition_video_tokens as i64,
                    h as i32,
                    stream,
                )?;
            }

            // 4. Project audio latents into `packed_hidden[audio_start..video_start]`.
            let audio_dst = self
                .scratch
                .packed_hidden
                .ptr_at(self.geom.audio_start * h * 2)?;
            self.cublas.linear_bf16(
                self.scratch.audio_latent.ptr(),
                self.pinned.tensor_va("audio_proj_in.weight")?,
                audio_dst,
                self.geom.audio_tokens,
                h,
                a_dim,
                &self.scratch.cublas_ws,
                stream,
            )?;
            self.ptx.add_bias_bf16(
                audio_dst,
                self.pinned.tensor_va("audio_proj_in.bias")?,
                self.geom.audio_tokens as i64,
                h as i32,
                stream,
            )?;

            // 5. Project target video latents into `packed_hidden[video_start..total_tokens]`.
            let video_dst = self
                .scratch
                .packed_hidden
                .ptr_at(self.geom.video_start * h * 2)?;
            self.cublas.linear_bf16(
                self.scratch.video_latent.ptr(),
                w_proj_in,
                video_dst,
                self.geom.target_video_tokens,
                h,
                v_dim,
                &self.scratch.cublas_ws,
                stream,
            )?;
            self.ptx.add_bias_bf16(
                video_dst,
                b_proj_in,
                self.geom.target_video_tokens as i64,
                h as i32,
                stream,
            )?;

            Ok(stall_ms)
        }

        /// Final `norm_out` + `proj_out` / `audio_proj_out` + dual-modality Euler steps.
        fn run_step_suffix_and_euler(
            &self,
            video_sigma_t: f32,
            video_ratio: f32,
            audio_sigma_t: f32,
            audio_ratio: f32,
        ) -> Result<f64> {
            let stream = self.runtime.compute_stream_handle();
            let (_pin, stall_ms) = self.pinned.acquire_pin(stream)?;
            let cfg = &self.model.config;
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

            // 2. Target video rows (chunked over `attn_chunk`): `norm_out` (slot 0) -> `proj_out` + bias -> video Euler step.
            let v_hidden = self
                .scratch
                .packed_hidden
                .ptr_at(self.geom.video_start * h * 2)?;
            let v_normed = self.scratch.work_buf.ptr();
            let v_shift = self.scratch.norm_out_mod.ptr();
            let v_scale = v_shift + h_bytes;
            let w_proj_out = self.pinned.tensor_va("proj_out.weight")?;
            let b_proj_out = self.pinned.tensor_va("proj_out.bias")?;
            let v_dim_bytes = (v_dim * 2) as u64;
            let mut v_start = 0usize;
            while v_start < self.geom.target_video_tokens {
                let n = (self.geom.target_video_tokens - v_start).min(self.scratch.attn_chunk);
                let src = v_hidden + (v_start as u64) * h_bytes;
                let dst = self.scratch.video_pred.ptr() + (v_start as u64) * v_dim_bytes;
                self.ops.rms_norm_bf16(
                    src,
                    Some(norm_out_w),
                    v_normed,
                    n as i64,
                    h as i32,
                    cfg.final_norm_eps,
                    stream,
                )?;
                self.ptx.affine_modulate_bf16(
                    v_normed,
                    v_scale,
                    v_shift,
                    n as i64,
                    h as i32,
                    stream,
                )?;
                self.cublas.linear_bf16(
                    v_normed,
                    w_proj_out,
                    dst,
                    n,
                    v_dim,
                    h,
                    &self.scratch.cublas_ws,
                    stream,
                )?;
                self.ptx
                    .add_bias_bf16(dst, b_proj_out, n as i64, v_dim as i32, stream)?;
                v_start += n;
            }
            self.ptx.euler_step_bf16(
                self.scratch.video_latent.ptr(),
                self.scratch.video_pred.ptr(),
                video_sigma_t,
                video_ratio,
                (self.geom.target_video_tokens * v_dim) as i64,
                stream,
            )?;

            // 3. Target audio rows (chunked over `attn_chunk`): `norm_out` (slot 1) -> `audio_proj_out` + bias -> audio Euler step.
            let a_hidden = self
                .scratch
                .packed_hidden
                .ptr_at(self.geom.audio_start * h * 2)?;
            let a_normed = self.scratch.work_buf.ptr();
            let a_shift = self.scratch.norm_out_mod.ptr() + 2 * h_bytes;
            let a_scale = a_shift + h_bytes;
            let w_audio_out = self.pinned.tensor_va("audio_proj_out.weight")?;
            let b_audio_out = self.pinned.tensor_va("audio_proj_out.bias")?;
            let a_dim_bytes = (a_dim * 2) as u64;
            let mut a_start = 0usize;
            while a_start < self.geom.audio_tokens {
                let n = (self.geom.audio_tokens - a_start).min(self.scratch.attn_chunk);
                let src = a_hidden + (a_start as u64) * h_bytes;
                let dst = self.scratch.audio_pred.ptr() + (a_start as u64) * a_dim_bytes;
                self.ops.rms_norm_bf16(
                    src,
                    Some(norm_out_w),
                    a_normed,
                    n as i64,
                    h as i32,
                    cfg.final_norm_eps,
                    stream,
                )?;
                self.ptx.affine_modulate_bf16(
                    a_normed,
                    a_scale,
                    a_shift,
                    n as i64,
                    h as i32,
                    stream,
                )?;
                self.cublas.linear_bf16(
                    a_normed,
                    w_audio_out,
                    dst,
                    n,
                    a_dim,
                    h,
                    &self.scratch.cublas_ws,
                    stream,
                )?;
                self.ptx
                    .add_bias_bf16(dst, b_audio_out, n as i64, a_dim as i32, stream)?;
                a_start += n;
            }
            self.ptx.euler_step_bf16(
                self.scratch.audio_latent.ptr(),
                self.scratch.audio_pred.ptr(),
                audio_sigma_t,
                audio_ratio,
                (self.geom.audio_tokens * a_dim) as i64,
                stream,
            )?;

            Ok(stall_ms)
        }
    }

    /// Phase 1 of a split H3 transformer block: AdaLN projection (`496 MiB`).
    #[allow(clippy::too_many_arguments)]
    fn record_h3_block_adaln(
        idx: usize,
        cfg: &MinimaxH3Config,
        adaln_reg: &H3BoundRegion,
        scratch: &H3Scratch,
        cublas: &CublasLt,
        ptx: &H3PtxOps,
        stream: StreamHandle,
    ) -> Result<()> {
        let p = format!("transformer_blocks.{idx}");
        let te_dim = cfg.time_embed_dim as usize;
        let adaln_dim = cfg.adaln_out_dim() as usize;
        cublas.linear_bf16(
            scratch.temb_silu.ptr(),
            adaln_reg.tensor_va(&format!("{p}.adaln_proj.linear.weight"))?,
            scratch.adaln_mod.ptr(),
            scratch.num_t_slots,
            adaln_dim,
            te_dim,
            &scratch.cublas_ws,
            stream,
        )?;
        ptx.add_bias_bf16(
            scratch.adaln_mod.ptr(),
            adaln_reg.tensor_va(&format!("{p}.adaln_proj.linear.bias"))?,
            scratch.num_t_slots as i64,
            adaln_dim as i32,
            stream,
        )?;
        Ok(())
    }

    /// Phase 2 of a split H3 transformer block: chunked Q/K/V + exact full-sequence SDPA (`294 MiB`).
    #[allow(clippy::too_many_arguments)]
    fn record_h3_block_chunked_attn(
        idx: usize,
        cfg: &MinimaxH3Config,
        geom: &H3SequenceGeometry,
        segments: &[PackedSegment],
        attn_reg: &H3BoundRegion,
        scratch: &H3Scratch,
        cublas: &CublasLt,
        ops: &EmberKernelOps,
        ptx: &H3PtxOps,
        stream: StreamHandle,
    ) -> Result<()> {
        let p = format!("transformer_blocks.{idx}");
        let h = cfg.hidden_size as usize;
        let inner = cfg.attn_inner_dim() as usize;
        let heads = cfg.num_attention_heads as i32;
        let head_dim = cfg.attention_head_dim as i32;
        let s = geom.total_tokens;
        let h_bytes = (h * 2) as u64;
        let inner_bytes = (inner * 2) as u64;
        let rope_row_bytes = (H3_ROPE_HALF_ROTARY_DIM * 4) as u64;
        let half_rotary = (3 * cfg.rope_freq_dim) as i32;
        let adaln_row_ptr = |t_slot: usize, tag: u8| -> CuDevicePtr {
            let row = (t_slot * 3 + usize::from(tag)) as u64;
            scratch.adaln_mod.ptr() + row * 6 * h_bytes
        };
        let norm1_w = attn_reg.tensor_va(&format!("{p}.norm1.weight"))?;
        let w_q = attn_reg.tensor_va(&format!("{p}.attn.to_q.weight"))?;
        let w_k = attn_reg.tensor_va(&format!("{p}.attn.to_k.weight"))?;
        let w_v = attn_reg.tensor_va(&format!("{p}.attn.to_v.weight"))?;
        let norm_q_w = attn_reg.tensor_va(&format!("{p}.attn.norm_q.weight"))?;
        let norm_k_w = attn_reg.tensor_va(&format!("{p}.attn.norm_k.weight"))?;
        let w_out = attn_reg.tensor_va(&format!("{p}.attn.to_out.0.weight"))?;

        let mut start = 0usize;
        while start < s {
            let n = (s - start).min(scratch.attn_chunk);
            let end = start + n;
            let h_src = scratch.packed_hidden.ptr() + (start as u64) * h_bytes;
            ops.rms_norm_bf16(
                h_src,
                Some(norm1_w),
                scratch.work_buf.ptr(),
                n as i64,
                h as i32,
                cfg.norm_eps,
                stream,
            )?;
            for seg in segments {
                let lo = seg.start.max(start);
                let hi = (seg.start + seg.len).min(end);
                if lo < hi {
                    let buf_off = ((lo - start) as u64) * h_bytes;
                    let row_ptr = adaln_row_ptr(seg.t_slot, seg.tag);
                    ptx.affine_modulate_bf16(
                        scratch.work_buf.ptr() + buf_off,
                        row_ptr + h_bytes,
                        row_ptr,
                        (hi - lo) as i64,
                        h as i32,
                        stream,
                    )?;
                }
            }
            let k_dst = scratch.k_buf.ptr() + (start as u64) * inner_bytes;
            let v_dst = scratch.v_buf.ptr() + (start as u64) * inner_bytes;
            cublas.linear_bf16(
                scratch.work_buf.ptr(),
                w_k,
                k_dst,
                n,
                inner,
                h,
                &scratch.cublas_ws,
                stream,
            )?;
            cublas.linear_bf16(
                scratch.work_buf.ptr(),
                w_v,
                v_dst,
                n,
                inner,
                h,
                &scratch.cublas_ws,
                stream,
            )?;
            ops.qk_rms_norm_bf16(
                k_dst,
                norm_k_w,
                k_dst,
                n as i64,
                heads,
                head_dim,
                inner as i64,
                cfg.qk_norm_eps,
                stream,
            )?;
            ptx.partial_rope_bf16(
                k_dst,
                None,
                scratch.cos_table.ptr() + (start as u64) * rope_row_bytes,
                scratch.sin_table.ptr() + (start as u64) * rope_row_bytes,
                n as i32,
                heads,
                head_dim,
                half_rotary,
                inner as i64,
                stream,
            )?;
            start = end;
        }

        let mut start = 0usize;
        while start < s {
            let n = (s - start).min(scratch.attn_chunk);
            let end = start + n;
            let h_src = scratch.packed_hidden.ptr() + (start as u64) * h_bytes;
            ops.rms_norm_bf16(
                h_src,
                Some(norm1_w),
                scratch.work_buf.ptr(),
                n as i64,
                h as i32,
                cfg.norm_eps,
                stream,
            )?;
            for seg in segments {
                let lo = seg.start.max(start);
                let hi = (seg.start + seg.len).min(end);
                if lo < hi {
                    let buf_off = ((lo - start) as u64) * h_bytes;
                    let row_ptr = adaln_row_ptr(seg.t_slot, seg.tag);
                    ptx.affine_modulate_bf16(
                        scratch.work_buf.ptr() + buf_off,
                        row_ptr + h_bytes,
                        row_ptr,
                        (hi - lo) as i64,
                        h as i32,
                        stream,
                    )?;
                }
            }
            cublas.linear_bf16(
                scratch.work_buf.ptr(),
                w_q,
                scratch.q_buf.ptr(),
                n,
                inner,
                h,
                &scratch.cublas_ws,
                stream,
            )?;
            ops.qk_rms_norm_bf16(
                scratch.q_buf.ptr(),
                norm_q_w,
                scratch.q_buf.ptr(),
                n as i64,
                heads,
                head_dim,
                inner as i64,
                cfg.qk_norm_eps,
                stream,
            )?;
            ptx.partial_rope_bf16(
                scratch.q_buf.ptr(),
                None,
                scratch.cos_table.ptr() + (start as u64) * rope_row_bytes,
                scratch.sin_table.ptr() + (start as u64) * rope_row_bytes,
                n as i32,
                heads,
                head_dim,
                half_rotary,
                inner as i64,
                stream,
            )?;
            ops.flash_sdpa_bf16(
                scratch.q_buf.ptr(),
                scratch.k_buf.ptr(),
                scratch.v_buf.ptr(),
                scratch.attn_out.ptr(),
                1,
                heads,
                n as i32,
                s as i32,
                head_dim,
                inner as i64,
                inner as i64,
                inner as i64,
                inner as i64,
                0.0,
                stream,
            )?;
            cublas.linear_bf16(
                scratch.attn_out.ptr(),
                w_out,
                scratch.work_buf.ptr(),
                n,
                h,
                inner,
                &scratch.cublas_ws,
                stream,
            )?;
            for seg in segments {
                let lo = seg.start.max(start);
                let hi = (seg.start + seg.len).min(end);
                if lo < hi {
                    let x_ptr = scratch.packed_hidden.ptr() + (lo as u64) * h_bytes;
                    let sub_ptr = scratch.work_buf.ptr() + ((lo - start) as u64) * h_bytes;
                    let gate_msa = adaln_row_ptr(seg.t_slot, seg.tag) + 2 * h_bytes;
                    ops.gated_residual_bf16(
                        x_ptr,
                        sub_ptr,
                        Some(gate_msa),
                        (hi - lo) as i64,
                        h as i32,
                        0,
                        stream,
                    )?;
                }
            }
            start = end;
        }
        Ok(())
    }

    /// Phase 3 of a split H3 transformer block: chunked SwiGLU FFN (`441 MiB`).
    #[allow(clippy::too_many_arguments)]
    fn record_h3_block_chunked_ffn(
        idx: usize,
        cfg: &MinimaxH3Config,
        geom: &H3SequenceGeometry,
        segments: &[PackedSegment],
        ffn_reg: &H3BoundRegion,
        scratch: &H3Scratch,
        cublas: &CublasLt,
        ops: &EmberKernelOps,
        ptx: &H3PtxOps,
        stream: StreamHandle,
    ) -> Result<()> {
        let p = format!("transformer_blocks.{idx}");
        let h = cfg.hidden_size as usize;
        let ff = cfg.ffn_dim as usize;
        let s = geom.total_tokens;
        let h_bytes = (h * 2) as u64;
        let adaln_row_ptr = |t_slot: usize, tag: u8| -> CuDevicePtr {
            let row = (t_slot * 3 + usize::from(tag)) as u64;
            scratch.adaln_mod.ptr() + row * 6 * h_bytes
        };
        let norm2_w = ffn_reg.tensor_va(&format!("{p}.norm2.weight"))?;
        let w_ff0 = ffn_reg.tensor_va(&format!("{p}.ff.net.0.proj.weight"))?;
        let w_ff2 = ffn_reg.tensor_va(&format!("{p}.ff.net.2.weight"))?;

        let mut start = 0usize;
        while start < s {
            let n = (s - start).min(scratch.ff_chunk);
            let end = start + n;
            let h_src = scratch.packed_hidden.ptr() + (start as u64) * h_bytes;
            ops.rms_norm_bf16(
                h_src,
                Some(norm2_w),
                scratch.work_buf.ptr(),
                n as i64,
                h as i32,
                cfg.norm_eps,
                stream,
            )?;
            for seg in segments {
                let lo = seg.start.max(start);
                let hi = (seg.start + seg.len).min(end);
                if lo < hi {
                    let buf_off = ((lo - start) as u64) * h_bytes;
                    let row_ptr = adaln_row_ptr(seg.t_slot, seg.tag);
                    ptx.affine_modulate_bf16(
                        scratch.work_buf.ptr() + buf_off,
                        row_ptr + 4 * h_bytes,
                        row_ptr + 3 * h_bytes,
                        (hi - lo) as i64,
                        h as i32,
                        stream,
                    )?;
                }
            }
            run_chunked_swiglu_ffn(
                scratch.work_buf.ptr(),
                scratch.work_buf.ptr(),
                w_ff0,
                w_ff2,
                n,
                h,
                ff,
                scratch.ff_chunk,
                scratch,
                cublas,
                ops,
                stream,
            )?;
            for seg in segments {
                let lo = seg.start.max(start);
                let hi = (seg.start + seg.len).min(end);
                if lo < hi {
                    let x_ptr = scratch.packed_hidden.ptr() + (lo as u64) * h_bytes;
                    let sub_ptr = scratch.work_buf.ptr() + ((lo - start) as u64) * h_bytes;
                    let gate_mlp = adaln_row_ptr(seg.t_slot, seg.tag) + 5 * h_bytes;
                    ops.gated_residual_bf16(
                        x_ptr,
                        sub_ptr,
                        Some(gate_mlp),
                        (hi - lo) as i64,
                        h as i32,
                        0,
                        stream,
                    )?;
                }
            }
            start = end;
        }
        Ok(())
    }

    /// Record all GPU kernel/cuBLASLt operations for one MiniMax-H3 `MiniMaxH3TransformerBlock`
    /// (`transformer_blocks.{idx}`) onto `stream` (100% capturable into one `CUgraphExec`).
    #[allow(clippy::too_many_arguments)]
    fn record_h3_transformer_block(
        idx: usize,
        cfg: &MinimaxH3Config,
        geom: &H3SequenceGeometry,
        segments: &[PackedSegment],
        block: &H3BoundRegion,
        scratch: &H3Scratch,
        cublas: &CublasLt,
        ops: &EmberKernelOps,
        ptx: &H3PtxOps,
        stream: StreamHandle,
    ) -> Result<()> {
        let p = format!("transformer_blocks.{idx}");
        let h = cfg.hidden_size as usize;
        let inner = cfg.attn_inner_dim() as usize;
        let ff = cfg.ffn_dim as usize;
        let heads = cfg.num_attention_heads as i32;
        let head_dim = cfg.attention_head_dim as i32;
        let te_dim = cfg.time_embed_dim as usize;
        let adaln_dim = cfg.adaln_out_dim() as usize;
        let s = geom.total_tokens;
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

        let adaln_row_ptr = |t_slot: usize, tag: u8| -> CuDevicePtr {
            let row = (t_slot * 3 + usize::from(tag)) as u64;
            scratch.adaln_mod.ptr() + row * 6 * h_bytes
        };

        // Chunked activation path for long sequences (`--chunk-tokens < S`, e.g. 15s `109k`
        // tokens on 6–8 GiB GPUs): exact full-sequence attention with bounded `work_buf`,
        // `q_buf`, `attn_out`, and `ff_chunk` scratch!
        if scratch.attn_chunk < s {
            let inner_bytes = (inner * 2) as u64;
            let rope_row_bytes = (H3_ROPE_HALF_ROTARY_DIM * 4) as u64;
            let half_rotary = (3 * cfg.rope_freq_dim) as i32;
            let norm1_w = block.tensor_va(&format!("{p}.norm1.weight"))?;
            let w_q = block.tensor_va(&format!("{p}.attn.to_q.weight"))?;
            let w_k = block.tensor_va(&format!("{p}.attn.to_k.weight"))?;
            let w_v = block.tensor_va(&format!("{p}.attn.to_v.weight"))?;
            let norm_q_w = block.tensor_va(&format!("{p}.attn.norm_q.weight"))?;
            let norm_k_w = block.tensor_va(&format!("{p}.attn.norm_k.weight"))?;
            let w_out = block.tensor_va(&format!("{p}.attn.to_out.0.weight"))?;
            let norm2_w = block.tensor_va(&format!("{p}.norm2.weight"))?;
            let w_ff0 = block.tensor_va(&format!("{p}.ff.net.0.proj.weight"))?;
            let w_ff2 = block.tensor_va(&format!("{p}.ff.net.2.weight"))?;

            // Pass 1: Build full-sequence K & V (with per-head QK RMSNorm + partial 3D RoPE) in chunks.
            let mut start = 0usize;
            while start < s {
                let n = (s - start).min(scratch.attn_chunk);
                let end = start + n;
                let h_src = scratch.packed_hidden.ptr() + (start as u64) * h_bytes;
                ops.rms_norm_bf16(
                    h_src,
                    Some(norm1_w),
                    scratch.work_buf.ptr(),
                    n as i64,
                    h as i32,
                    cfg.norm_eps,
                    stream,
                )?;
                for seg in segments {
                    let lo = seg.start.max(start);
                    let hi = (seg.start + seg.len).min(end);
                    if lo < hi {
                        let buf_off = ((lo - start) as u64) * h_bytes;
                        let row_ptr = adaln_row_ptr(seg.t_slot, seg.tag);
                        ptx.affine_modulate_bf16(
                            scratch.work_buf.ptr() + buf_off,
                            row_ptr + h_bytes,
                            row_ptr,
                            (hi - lo) as i64,
                            h as i32,
                            stream,
                        )?;
                    }
                }
                let k_dst = scratch.k_buf.ptr() + (start as u64) * inner_bytes;
                let v_dst = scratch.v_buf.ptr() + (start as u64) * inner_bytes;
                cublas.linear_bf16(
                    scratch.work_buf.ptr(),
                    w_k,
                    k_dst,
                    n,
                    inner,
                    h,
                    &scratch.cublas_ws,
                    stream,
                )?;
                cublas.linear_bf16(
                    scratch.work_buf.ptr(),
                    w_v,
                    v_dst,
                    n,
                    inner,
                    h,
                    &scratch.cublas_ws,
                    stream,
                )?;
                ops.qk_rms_norm_bf16(
                    k_dst,
                    norm_k_w,
                    k_dst,
                    n as i64,
                    heads,
                    head_dim,
                    inner as i64,
                    cfg.qk_norm_eps,
                    stream,
                )?;
                ptx.partial_rope_bf16(
                    k_dst,
                    None,
                    scratch.cos_table.ptr() + (start as u64) * rope_row_bytes,
                    scratch.sin_table.ptr() + (start as u64) * rope_row_bytes,
                    n as i32,
                    heads,
                    head_dim,
                    half_rotary,
                    inner as i64,
                    stream,
                )?;
                start = end;
            }

            // Pass 2: Query-chunked exact full-sequence Flash SDPA + `to_out.0` + gated residual.
            let mut start = 0usize;
            while start < s {
                let n = (s - start).min(scratch.attn_chunk);
                let end = start + n;
                let h_src = scratch.packed_hidden.ptr() + (start as u64) * h_bytes;
                ops.rms_norm_bf16(
                    h_src,
                    Some(norm1_w),
                    scratch.work_buf.ptr(),
                    n as i64,
                    h as i32,
                    cfg.norm_eps,
                    stream,
                )?;
                for seg in segments {
                    let lo = seg.start.max(start);
                    let hi = (seg.start + seg.len).min(end);
                    if lo < hi {
                        let buf_off = ((lo - start) as u64) * h_bytes;
                        let row_ptr = adaln_row_ptr(seg.t_slot, seg.tag);
                        ptx.affine_modulate_bf16(
                            scratch.work_buf.ptr() + buf_off,
                            row_ptr + h_bytes,
                            row_ptr,
                            (hi - lo) as i64,
                            h as i32,
                            stream,
                        )?;
                    }
                }
                cublas.linear_bf16(
                    scratch.work_buf.ptr(),
                    w_q,
                    scratch.q_buf.ptr(),
                    n,
                    inner,
                    h,
                    &scratch.cublas_ws,
                    stream,
                )?;
                ops.qk_rms_norm_bf16(
                    scratch.q_buf.ptr(),
                    norm_q_w,
                    scratch.q_buf.ptr(),
                    n as i64,
                    heads,
                    head_dim,
                    inner as i64,
                    cfg.qk_norm_eps,
                    stream,
                )?;
                ptx.partial_rope_bf16(
                    scratch.q_buf.ptr(),
                    None,
                    scratch.cos_table.ptr() + (start as u64) * rope_row_bytes,
                    scratch.sin_table.ptr() + (start as u64) * rope_row_bytes,
                    n as i32,
                    heads,
                    head_dim,
                    half_rotary,
                    inner as i64,
                    stream,
                )?;
                ops.flash_sdpa_bf16(
                    scratch.q_buf.ptr(),
                    scratch.k_buf.ptr(),
                    scratch.v_buf.ptr(),
                    scratch.attn_out.ptr(),
                    1,
                    heads,
                    n as i32,
                    s as i32,
                    head_dim,
                    inner as i64,
                    inner as i64,
                    inner as i64,
                    inner as i64,
                    0.0,
                    stream,
                )?;
                cublas.linear_bf16(
                    scratch.attn_out.ptr(),
                    w_out,
                    scratch.work_buf.ptr(),
                    n,
                    h,
                    inner,
                    &scratch.cublas_ws,
                    stream,
                )?;
                for seg in segments {
                    let lo = seg.start.max(start);
                    let hi = (seg.start + seg.len).min(end);
                    if lo < hi {
                        let x_ptr = scratch.packed_hidden.ptr() + (lo as u64) * h_bytes;
                        let sub_ptr = scratch.work_buf.ptr() + ((lo - start) as u64) * h_bytes;
                        let gate_msa = adaln_row_ptr(seg.t_slot, seg.tag) + 2 * h_bytes;
                        ops.gated_residual_bf16(
                            x_ptr,
                            sub_ptr,
                            Some(gate_msa),
                            (hi - lo) as i64,
                            h as i32,
                            0,
                            stream,
                        )?;
                    }
                }
                start = end;
            }

            // Pass 3: Chunked pre-FFN `norm2` + AdaLN + SwiGLU FFN + gated residual.
            let mut start = 0usize;
            while start < s {
                let n = (s - start).min(scratch.ff_chunk);
                let end = start + n;
                let h_src = scratch.packed_hidden.ptr() + (start as u64) * h_bytes;
                ops.rms_norm_bf16(
                    h_src,
                    Some(norm2_w),
                    scratch.work_buf.ptr(),
                    n as i64,
                    h as i32,
                    cfg.norm_eps,
                    stream,
                )?;
                for seg in segments {
                    let lo = seg.start.max(start);
                    let hi = (seg.start + seg.len).min(end);
                    if lo < hi {
                        let buf_off = ((lo - start) as u64) * h_bytes;
                        let row_ptr = adaln_row_ptr(seg.t_slot, seg.tag);
                        ptx.affine_modulate_bf16(
                            scratch.work_buf.ptr() + buf_off,
                            row_ptr + 4 * h_bytes,
                            row_ptr + 3 * h_bytes,
                            (hi - lo) as i64,
                            h as i32,
                            stream,
                        )?;
                    }
                }
                run_chunked_swiglu_ffn(
                    scratch.work_buf.ptr(),
                    scratch.work_buf.ptr(),
                    w_ff0,
                    w_ff2,
                    n,
                    h,
                    ff,
                    scratch.ff_chunk,
                    scratch,
                    cublas,
                    ops,
                    stream,
                )?;
                for seg in segments {
                    let lo = seg.start.max(start);
                    let hi = (seg.start + seg.len).min(end);
                    if lo < hi {
                        let x_ptr = scratch.packed_hidden.ptr() + (lo as u64) * h_bytes;
                        let sub_ptr = scratch.work_buf.ptr() + ((lo - start) as u64) * h_bytes;
                        let gate_mlp = adaln_row_ptr(seg.t_slot, seg.tag) + 5 * h_bytes;
                        ops.gated_residual_bf16(
                            x_ptr,
                            sub_ptr,
                            Some(gate_mlp),
                            (hi - lo) as i64,
                            h as i32,
                            0,
                            stream,
                        )?;
                    }
                }
                start = end;
            }
            return Ok(());
        }

        // 2. Pre-attention RMSNorm (`norm1`) + per-segment AdaLN `(1 + scale_msa) + shift_msa`.
        ops.rms_norm_bf16(
            scratch.packed_hidden.ptr(),
            Some(block.tensor_va(&format!("{p}.norm1.weight"))?),
            scratch.work_buf.ptr(),
            s as i64,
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

        // 3. Joint Q/K/V projections: `[S, 5376] -> [S, 7168]`.
        cublas.linear_bf16(
            scratch.work_buf.ptr(),
            block.tensor_va(&format!("{p}.attn.to_q.weight"))?,
            scratch.q_buf.ptr(),
            s,
            inner,
            h,
            &scratch.cublas_ws,
            stream,
        )?;
        cublas.linear_bf16(
            scratch.work_buf.ptr(),
            block.tensor_va(&format!("{p}.attn.to_k.weight"))?,
            scratch.k_buf.ptr(),
            s,
            inner,
            h,
            &scratch.cublas_ws,
            stream,
        )?;
        cublas.linear_bf16(
            scratch.work_buf.ptr(),
            block.tensor_va(&format!("{p}.attn.to_v.weight"))?,
            scratch.v_buf.ptr(),
            s,
            inner,
            h,
            &scratch.cublas_ws,
            stream,
        )?;

        // 4. Per-head Q/K RMSNorm (`56` heads × `128`).
        ops.qk_rms_norm_bf16(
            scratch.q_buf.ptr(),
            block.tensor_va(&format!("{p}.attn.norm_q.weight"))?,
            scratch.q_buf.ptr(),
            s as i64,
            heads,
            head_dim,
            inner as i64,
            cfg.qk_norm_eps,
            stream,
        )?;
        ops.qk_rms_norm_bf16(
            scratch.k_buf.ptr(),
            block.tensor_va(&format!("{p}.attn.norm_k.weight"))?,
            scratch.k_buf.ptr(),
            s as i64,
            heads,
            head_dim,
            inner as i64,
            cfg.qk_norm_eps,
            stream,
        )?;

        // 5. Partial split-half 3D RoPE on leading 96 channels of Q and K (32 pass-through).
        ptx.partial_rope_bf16(
            scratch.q_buf.ptr(),
            Some(scratch.k_buf.ptr()),
            scratch.cos_table.ptr(),
            scratch.sin_table.ptr(),
            s as i32,
            heads,
            head_dim,
            (3 * cfg.rope_freq_dim) as i32,
            inner as i64,
            stream,
        )?;

        // 6. Full self-attention (SM80+ WMMA BF16 FlashAttention-2 SDPA on head_dim = 128).
        ops.flash_sdpa_bf16(
            scratch.q_buf.ptr(),
            scratch.k_buf.ptr(),
            scratch.v_buf.ptr(),
            scratch.attn_out.ptr(),
            1,
            heads,
            s as i32,
            s as i32,
            head_dim,
            inner as i64,
            inner as i64,
            inner as i64,
            inner as i64,
            0.0,
            stream,
        )?;

        // 7. Attention output projection `[S, 7168] -> [S, 5376]` + per-segment gated residual.
        cublas.linear_bf16(
            scratch.attn_out.ptr(),
            block.tensor_va(&format!("{p}.attn.to_out.0.weight"))?,
            scratch.work_buf.ptr(),
            s,
            h,
            inner,
            &scratch.cublas_ws,
            stream,
        )?;
        for seg in segments {
            let x_ptr = scratch.packed_hidden.ptr() + (seg.start as u64) * h_bytes;
            let sub_ptr = scratch.work_buf.ptr() + (seg.start as u64) * h_bytes;
            let gate_msa = adaln_row_ptr(seg.t_slot, seg.tag) + 2 * h_bytes;
            ops.gated_residual_bf16(
                x_ptr,
                sub_ptr,
                Some(gate_msa),
                seg.len as i64,
                h as i32,
                0,
                stream,
            )?;
        }

        // 8. Pre-FFN RMSNorm (`norm2`) + per-segment AdaLN `(1 + scale_mlp) + shift_mlp`.
        ops.rms_norm_bf16(
            scratch.packed_hidden.ptr(),
            Some(block.tensor_va(&format!("{p}.norm2.weight"))?),
            scratch.work_buf.ptr(),
            s as i64,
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

        // 9. Chunked SwiGLU FFN (`5376 -> 28672 -> silu_mul -> 14336 -> 5376`) so 15s fits VRAM.
        let w_ff0 = block.tensor_va(&format!("{p}.ff.net.0.proj.weight"))?;
        let w_ff2 = block.tensor_va(&format!("{p}.ff.net.2.weight"))?;
        run_chunked_swiglu_ffn(
            scratch.work_buf.ptr(),
            scratch.work_buf.ptr(),
            w_ff0,
            w_ff2,
            s,
            h,
            ff,
            scratch.ff_chunk,
            scratch,
            cublas,
            ops,
            stream,
        )?;

        // 10. Per-segment FFN gated residual (`packed_hidden += gate_mlp * ff_out`).
        for seg in segments {
            let x_ptr = scratch.packed_hidden.ptr() + (seg.start as u64) * h_bytes;
            let sub_ptr = scratch.work_buf.ptr() + (seg.start as u64) * h_bytes;
            let gate_mlp = adaln_row_ptr(seg.t_slot, seg.tag) + 5 * h_bytes;
            ops.gated_residual_bf16(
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

    /// Chunked SwiGLU FFN (`x -> ff.net.0.proj [2*FF] -> value*silu(gate) [FF] -> ff.net.2 [H]`).
    /// Reading `input_base[start..]` into `ff_gate_up` and writing `output_base[start..]` is safe
    /// even when `input_base == output_base` because each chunk completes before advancing.
    #[allow(clippy::too_many_arguments)]
    fn run_chunked_swiglu_ffn(
        input_base: CuDevicePtr,
        output_base: CuDevicePtr,
        w_ff0: CuDevicePtr,
        w_ff2: CuDevicePtr,
        rows: usize,
        h: usize,
        ff: usize,
        chunk_rows: usize,
        scratch: &H3Scratch,
        cublas: &CublasLt,
        ops: &EmberKernelOps,
        stream: StreamHandle,
    ) -> Result<()> {
        let h_bytes = (h * 2) as u64;
        let mut start = 0usize;
        while start < rows {
            let n = (rows - start).min(chunk_rows);
            let row_off = (start as u64) * h_bytes;
            cublas.linear_bf16(
                input_base + row_off,
                w_ff0,
                scratch.ff_gate_up_ptr(),
                n,
                2 * ff,
                h,
                &scratch.cublas_ws,
                stream,
            )?;
            // Diffusers SwiGLU: `x1, gate = proj(x).chunk(2, dim=-1); return x1 * silu(gate)` (`gate_first = false`).
            ops.silu_mul_bf16(
                scratch.ff_gate_up_ptr(),
                None,
                scratch.ff_mid_ptr(),
                n as i64,
                ff as i32,
                (2 * ff) as i64,
                ff as i64,
                false,
                stream,
            )?;
            cublas.linear_bf16(
                scratch.ff_mid_ptr(),
                w_ff2,
                output_base + row_off,
                n,
                h,
                ff,
                &scratch.cublas_ws,
                stream,
            )?;
            start += n;
        }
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
    use crate::{MinimaxH3Model, timestep_sinusoidal_f32};
    use ember_dit::weights::CheckpointResolver;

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
