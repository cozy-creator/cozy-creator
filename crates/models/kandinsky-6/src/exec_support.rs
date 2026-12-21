//! Shared `strassen::author` + `CudaExecBackend` + `OomStepDownRunner` support for Kandinsky 6.0
//! CrossDiT (`dit.rs`) and VSR 2.0 (`sr.rs`):
//! - Unified checkpoint/synthetic [`Kandinsky6WeightStore`] implementing [`WeightResolver`] +
//!   [`WeightByteSource`] with full LoRA & DoRA (`dora_magnitude`) delta overlays and cooperative
//!   cancellation polling during H2D weight loads.
//! - Pure equal-shape `Net` math helpers (`repeat_axis`, `broadcast_bd_to_bsd`, FP32-precision
//!   `adaln_modulate`, FP32 `gate_residual`) staying strictly inside `cuda_bind.rs`'s `kernel_domain`.
//! - Host-side FP64 RoPE builders (`compute_video_3d_rope_f32`, `compute_audio_1d_rope_f32`,
//!   `compute_text_1d_rope_f32`) matching `RopeTable::from_nd_axes` / `from_1d` bit-for-bit.
//! - Shared `HardwareBudget` construction and `execute_plan_with_stepdown` runner.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};

use strassen::DType;
use strassen::adapter::{LoraDelta, LoraSet};
use strassen::author::{
    AuthorError, AuthorResult, MemoryWeightResolver, Net, Value, WeightMeta, WeightResolver,
    WeightSlot, decode_f32_slice, encode_f32_slice,
};
use strassen::engine::Engine;
use strassen::exec::{
    CudaExecBackend, ExecBackend, ExecError, ExecOutput, HardwareBudget, OomStepDownRunner,
    OpGraph, PlanError, PlanLadder, ResidencyMode, StepDownAttempt, StepDownOutcome,
    StepDownReceipt, ValId, WeightByteSource, WeightEncoding,
};
use strassen::models::ExpectedTensor;
use strassen::tensor::DimVec;
use strassen::weights::{BlockGroupManifest, ExpectedWeight, WeightManifest};
use strassen::QuantLane;
use tensorfs::format::{Body, Dtype as CozyDtype};
use tensorfs::store::Checkpoint;

use crate::{Kandinsky6Error, Result};

const DEFAULT_FALLBACK_VRAM_BYTES: u64 = 24 * 1024 * 1024 * 1024;
pub(crate) const CANCELLED_DURING_H2D_CONTEXT: &str = "kandinsky6_weight_h2d_cancelled";

// ============================================================================
// Error Mapping & HardwareBudget Construction
// ============================================================================

pub(crate) fn map_author_err(err: AuthorError) -> Kandinsky6Error {
    match err {
        AuthorError::Cancelled => Kandinsky6Error::Strassen(strassen::Error::Cancelled),
        AuthorError::Exec(e) => map_exec_err(e),
        AuthorError::Strassen(e) => Kandinsky6Error::Strassen(e),
        other => Kandinsky6Error::Config(other.to_string()),
    }
}

pub(crate) fn map_plan_err(err: PlanError) -> Kandinsky6Error {
    Kandinsky6Error::Strassen(strassen::Error::Kernel(err.to_string()))
}

pub(crate) fn map_exec_err(err: ExecError) -> Kandinsky6Error {
    match err {
        ExecError::Backend { ref context, .. } if context == CANCELLED_DURING_H2D_CONTEXT => {
            Kandinsky6Error::Strassen(strassen::Error::Cancelled)
        }
        other => Kandinsky6Error::Strassen(strassen::Error::Kernel(other.to_string())),
    }
}

pub(crate) fn encoding_for_dtype(dtype: DType) -> Result<WeightEncoding> {
    match dtype {
        DType::Bf16 => Ok(WeightEncoding::Bf16),
        DType::Fp16 => Ok(WeightEncoding::F16),
        DType::F32 => Ok(WeightEncoding::F32),
        other => Err(Kandinsky6Error::Config(format!(
            "unsupported Kandinsky-6 dense activation/weight dtype {other}"
        ))),
    }
}

/// Build a [`HardwareBudget`] for `compile_plan_for` from live device memory info and optional
/// host-supplied usable/cap hints (zero `engine.vram_budget_bytes()` calls).
pub fn default_hw_budget(
    engine: &Engine,
    usable_hint: Option<u64>,
    cap_hint: Option<u64>,
    steps: usize,
) -> HardwareBudget {
    let device_total = engine
        .mem_info()
        .map(|(_used, total)| total)
        .filter(|&t| t > 0)
        .unwrap_or(DEFAULT_FALLBACK_VRAM_BYTES);
    let usable = usable_hint
        .filter(|&v| v > 0)
        .unwrap_or_else(|| (device_total as f64 * 0.90) as u64)
        .max(256 * 1024 * 1024);
    let cap = cap_hint.filter(|&v| v > 0);
    HardwareBudget {
        usable_vram_bytes: usable,
        vram_cap_bytes: cap,
        pcie_h2d_gbps: 25.0,
        steps: steps.max(1),
        block_compute_ms_hint: 8.0,
    }
}

/// Execute `graph` over `ladder` using CUDA Graph capture on tier 0 (`FullResident`) when
/// enabled and stepping down automatically through [`OomStepDownRunner`] on OOM.
pub(crate) fn execute_plan_with_stepdown(
    backend: &mut CudaExecBackend,
    graph: &OpGraph,
    ladder: &PlanLadder,
    inputs: &BTreeMap<ValId, Vec<u8>>,
    allow_graph_capture: bool,
) -> std::result::Result<(ExecOutput, StepDownReceipt), ExecError> {
    if allow_graph_capture
        && backend.config().enable_cuda_graphs
        && backend.engine().is_cuda()
        && let Some(primary) = ladder.plans.first()
        && primary.residency_mode == ResidencyMode::FullResident
    {
        match backend.execute_plan_with_graph_capture(graph, primary, inputs) {
            Ok(out) => {
                return Ok((
                    out,
                    StepDownReceipt {
                        winning_tier_index: 0,
                        winning_mode: primary.residency_mode,
                        step_downs: 0,
                        attempts: vec![StepDownAttempt {
                            tier_index: 0,
                            residency_mode: primary.residency_mode,
                            peak_total_vram_bytes: primary.peak_total_vram_bytes,
                            outcome: StepDownOutcome::Succeeded,
                        }],
                    },
                ));
            }
            Err(ExecError::OutOfMemory { .. }) if ladder.plans.len() > 1 => {
                backend.drain_and_release_ephemeral();
                let remaining = PlanLadder {
                    graph_fingerprint: ladder.graph_fingerprint,
                    min_floor_bytes: ladder.min_floor_bytes,
                    effective_cap_bytes: ladder.effective_cap_bytes,
                    plans: ladder.plans[1..].to_vec(),
                };
                let (out, mut receipt) =
                    OomStepDownRunner::run(graph, &remaining, backend, inputs)?;
                receipt.winning_tier_index += 1;
                receipt.step_downs += 1;
                return Ok((out, receipt));
            }
            Err(err) => return Err(err),
        }
    }
    OomStepDownRunner::run(graph, ladder, backend, inputs)
}

// ============================================================================
// Pure Equal-Shape `strassen::author::Net` Helpers (Strict `#5324` & `#5356`/`#5359`)
// ============================================================================

/// Replicate `val` along `axis` `count` times via O(log2(count)) `concat` so every binary
/// elementwise op operates on exact equal shapes on both CPU and CUDA (`#5324`).
pub(crate) fn repeat_axis<'p>(
    net: &Net<'p>,
    val: Value<'p>,
    axis: usize,
    count: usize,
) -> AuthorResult<Value<'p>> {
    if count <= 1 {
        return Ok(val);
    }
    let (mut parts, mut cur, mut rem) = (Vec::new(), val, count);
    while rem > 0 {
        if rem & 1 == 1 {
            parts.push(cur);
        }
        rem >>= 1;
        if rem > 0 {
            cur = net.concat(&[cur, cur], axis)?;
        }
    }
    if parts.len() == 1 {
        Ok(parts[0])
    } else {
        net.concat(&parts, axis)
    }
}

/// Broadcast a `[B, D]` vector to `[B, seq, D]` using O(log2(seq)) `concat`.
pub(crate) fn broadcast_bd_to_bsd<'p>(
    net: &Net<'p>,
    v: Value<'p>,
    seq: usize,
) -> AuthorResult<Value<'p>> {
    let shape = net.shape(v)?;
    let (b, d) = (shape[0], shape[1]);
    let expanded = net.reshape(v, [b, 1, d])?;
    repeat_axis(net, expanded, 1, seq)
}

/// Broadcast a `[1, D]` row to `[B, seq, D]` using O(log2) `concat`.
pub(crate) fn broadcast_1d_to_bsd<'p>(
    net: &Net<'p>,
    row: Value<'p>,
    b: usize,
    seq: usize,
) -> AuthorResult<Value<'p>> {
    let d = net.shape(row)?[1];
    let r = net.reshape(row, [1, 1, d])?;
    let rb = repeat_axis(net, r, 0, b)?;
    repeat_axis(net, rb, 1, seq)
}

/// Affine-free `LayerNorm` + AdaLN modulation `ln(x) * (1 + scale) + shift` keeping `1 + scale`,
/// the modulation multiply, and shift add strictly in FP32 (`#5356`/`#5359`), with exact
/// equal-shape elementwise operands (`#5324`), then casting back to `x.dtype`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn adaln_modulate<'p>(
    net: &Net<'p>,
    norm_name: &str,
    x: Value<'p>,
    shift: Value<'p>,
    scale: Value<'p>,
    ones_f32: Value<'p>,
    eps: f32,
) -> AuthorResult<Value<'p>> {
    let desc = net.desc(x)?;
    let seq = desc.shape[1];
    let act_dt = desc.dtype;

    let normed = net.layer_norm(norm_name, x, eps, false)?;
    let normed_f32 = if act_dt == DType::F32 {
        normed
    } else {
        net.cast(normed, DType::F32)?
    };
    let scale_f32 = if net.dtype(scale)? == DType::F32 {
        scale
    } else {
        net.cast(scale, DType::F32)?
    };
    let shift_f32 = if net.dtype(shift)? == DType::F32 {
        shift
    } else {
        net.cast(shift, DType::F32)?
    };

    let one_plus_scale = broadcast_bd_to_bsd(net, net.add(ones_f32, scale_f32)?, seq)?;
    let scaled_f32 = net.mul(normed_f32, one_plus_scale)?;
    let shift_bsd = broadcast_bd_to_bsd(net, shift_f32, seq)?;
    let modulated_f32 = net.add(scaled_f32, shift_bsd)?;
    if act_dt == DType::F32 {
        Ok(modulated_f32)
    } else {
        net.cast(modulated_f32, act_dt)
    }
}

/// Gated residual `x + gate * delta` computed in FP32 (`#5356`) with strict equal shapes (`#5324`).
pub(crate) fn gate_residual<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    delta: Value<'p>,
    gate: Value<'p>,
) -> AuthorResult<Value<'p>> {
    let desc = net.desc(x)?;
    let seq = desc.shape[1];
    let act_dt = desc.dtype;

    let x_f32 = if act_dt == DType::F32 {
        x
    } else {
        net.cast(x, DType::F32)?
    };
    let d_f32 = if net.dtype(delta)? == DType::F32 {
        delta
    } else {
        net.cast(delta, DType::F32)?
    };
    let g_f32 = if net.dtype(gate)? == DType::F32 {
        gate
    } else {
        net.cast(gate, DType::F32)?
    };

    let g_bsd = broadcast_bd_to_bsd(net, g_f32, seq)?;
    let scaled = net.mul(d_f32, g_bsd)?;
    let out_f32 = net.add(x_f32, scaled)?;
    if act_dt == DType::F32 {
        Ok(out_f32)
    } else {
        net.cast(out_f32, act_dt)
    }
}

// ============================================================================
// Pure Host FP64 RoPE Table Builders (Bit-Identical to `RopeTable::from_nd_axes` / `from_1d`)
// ============================================================================

/// Compute Kandinsky 6.0 3D Video Interleaved RoPE `(cos, sin)` tables (`[seq, head_dim / 2]` F32)
/// matching `RopeTable::from_nd_axes` bit-for-bit.
pub fn compute_video_3d_rope_f32(
    t_gen: usize,
    h_patch: usize,
    w_patch: usize,
    axes_dims: [usize; 3],
    scale_factor: [f64; 3],
    tail_ref_count: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    if t_gen == 0 || h_patch == 0 || w_patch == 0 {
        return Err(Kandinsky6Error::Config(format!(
            "compute_video_3d_rope_f32 requires positive (t, h_p, w_p), got ({t_gen}, {h_patch}, {w_patch})"
        )));
    }
    if tail_ref_count > 2 {
        return Err(Kandinsky6Error::Config(format!(
            "tail_ref_count must be 0, 1, or 2, got {tail_ref_count}"
        )));
    }
    for (ax, &d) in axes_dims.iter().enumerate() {
        if d == 0 || !d.is_multiple_of(2) {
            return Err(Kandinsky6Error::Config(format!(
                "video RoPE axis {ax} dim ({d}) must be positive even"
            )));
        }
    }
    let mut t_positions: Vec<usize> = (0..t_gen).collect();
    if tail_ref_count == 1 {
        t_positions.push(0);
    } else if tail_ref_count == 2 {
        t_positions.push(0);
        t_positions.push(t_gen.saturating_sub(1));
    }

    let theta = 10_000.0_f64;
    let axis_freqs: [Vec<f64>; 3] = std::array::from_fn(|ax| {
        let d = axes_dims[ax];
        (0..d / 2)
            .map(|i| 1.0 / theta.powf((2 * i) as f64 / (d as f64)))
            .collect()
    });
    let half: usize = axes_dims.iter().sum::<usize>() / 2;
    let total = t_positions.len() * h_patch * w_patch;
    let mut cos = Vec::with_capacity(total * half);
    let mut sin = Vec::with_capacity(total * half);

    for &t in &t_positions {
        let tf = f64::from((t as f64 / scale_factor[0]) as f32);
        for h in 0..h_patch {
            let hf = f64::from((h as f64 / scale_factor[1]) as f32);
            for w in 0..w_patch {
                let wf = f64::from((w as f64 / scale_factor[2]) as f32);
                for (coord, freqs) in [(tf, &axis_freqs[0]), (hf, &axis_freqs[1]), (wf, &axis_freqs[2])] {
                    for &freq in freqs {
                        let a = coord * freq;
                        cos.push(a.cos() as f32);
                        sin.push(a.sin() as f32);
                    }
                }
            }
        }
    }
    Ok((cos, sin))
}

/// Compute Kandinsky 6.0 1D Audio Interleaved RoPE `(cos, sin)` tables (`[audio_len, head_dim_a / 2]` F32).
pub fn compute_audio_1d_rope_f32(
    audio_len: usize,
    head_dim_a: usize,
    audio_freqs_scaling: f64,
) -> Result<(Vec<f32>, Vec<f32>)> {
    if head_dim_a == 0 || !head_dim_a.is_multiple_of(2) {
        return Err(Kandinsky6Error::Config(format!(
            "audio RoPE head_dim_a ({head_dim_a}) must be positive even"
        )));
    }
    let half = head_dim_a / 2;
    let theta = 10_000.0_f64;
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / theta.powf((2 * i) as f64 / (head_dim_a as f64)))
        .collect();
    let mut cos = Vec::with_capacity(audio_len * half);
    let mut sin = Vec::with_capacity(audio_len * half);
    for pos in 0..audio_len {
        let p = f64::from(((pos as f64) * audio_freqs_scaling) as f32);
        for &freq in &inv_freq {
            let a = p * freq;
            cos.push(a.cos() as f32);
            sin.push(a.sin() as f32);
        }
    }
    Ok((cos, sin))
}

/// Compute Kandinsky 6.0 1D Text Interleaved RoPE `(cos, sin)` tables (`[text_len, head_dim / 2]` F32).
pub fn compute_text_1d_rope_f32(text_len: usize, head_dim: usize) -> Result<(Vec<f32>, Vec<f32>)> {
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(Kandinsky6Error::Config(format!(
            "text RoPE head_dim ({head_dim}) must be positive even"
        )));
    }
    let half = head_dim / 2;
    let theta = 10_000.0_f64;
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / theta.powf((2 * i) as f64 / (head_dim as f64)))
        .collect();
    let mut cos = Vec::with_capacity(text_len * half);
    let mut sin = Vec::with_capacity(text_len * half);
    for pos in 0..text_len {
        let p = pos as f64;
        for &freq in &inv_freq {
            let a = p * freq;
            cos.push(a.cos() as f32);
            sin.push(a.sin() as f32);
        }
    }
    Ok((cos, sin))
}

// ============================================================================
// Unified Checkpoint / Synthetic `WeightResolver` + `WeightByteSource` with LoRA/DoRA
// ============================================================================

enum WeightBacking {
    Checkpoint {
        checkpoint: Arc<Checkpoint>,
        component: String,
        key_map: BTreeMap<String, String>,
        src_dtypes: BTreeMap<String, DType>,
    },
    Memory(BTreeMap<String, Vec<u8>>),
}

/// Unified read-only weight metadata ([`WeightResolver`]) and byte loader ([`WeightByteSource`])
/// backing `CudaExecBackend` for both live TensorFS checkpoints and deterministic synthetic models,
/// with runtime LoRA & DoRA (`dora_magnitude`) delta overlay and H2D cancellation polling.
pub struct Kandinsky6WeightStore {
    backing: WeightBacking,
    target_dtype: DType,
    resolver: MemoryWeightResolver,
    loras: Arc<RwLock<Arc<LoraSet>>>,
    cancel_token: RwLock<Arc<AtomicBool>>,
}

impl Kandinsky6WeightStore {
    /// Open a TensorFS checkpoint component (`"transformer"`), normalizing all dense & encoded
    /// tensors to `target_dtype` (typically `DType::Bf16`) for uniform `cuda_bind` kernel binding.
    pub fn from_checkpoint(
        checkpoint: Arc<Checkpoint>,
        component: &str,
        target_dtype: DType,
        loras: Arc<RwLock<Arc<LoraSet>>>,
    ) -> Result<Self> {
        let encoding = encoding_for_dtype(target_dtype)?;
        let comp = checkpoint
            .component(component)
            .map_err(|e| Kandinsky6Error::Config(format!("checkpoint missing `{component}`: {e}")))?;
        let mut resolver = MemoryWeightResolver::new().with_strict_slots(true);
        let mut key_map = BTreeMap::new();
        let mut src_dtypes = BTreeMap::new();

        for t in &comp.tensors {
            let canon =
                strassen::weights::canonical_component_tensor_key(comp, &t.key).into_owned();
            let src_dt = match &t.body {
                Body::Data(_) => match t.dtype {
                    CozyDtype::F32 => DType::F32,
                    CozyDtype::F16 => DType::Fp16,
                    CozyDtype::BF16 => DType::Bf16,
                    _ => continue,
                },
                // `Checkpoint::read` decodes `Body::Encoded` tensors directly to dense BF16.
                Body::Encoded { .. } => DType::Bf16,
            };
            let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
            resolver
                .insert_shaped(WeightSlot::DEFAULT, &canon, shape.clone(), encoding)
                .map_err(map_author_err)?;
            key_map.insert(canon.clone(), t.key.clone());
            src_dtypes.insert(canon.clone(), src_dt);

            if let Some(prefix) = canon.strip_suffix(".base_layer.weight") {
                let bare = format!("{prefix}.weight");
                if !resolver.contains(WeightSlot::DEFAULT, &bare) {
                    resolver
                        .insert_shaped(WeightSlot::DEFAULT, &bare, shape, encoding)
                        .map_err(map_author_err)?;
                    key_map.insert(bare.clone(), t.key.clone());
                    src_dtypes.insert(bare, src_dt);
                }
            }
        }

        Ok(Self {
            backing: WeightBacking::Checkpoint {
                checkpoint,
                component: component.to_owned(),
                key_map,
                src_dtypes,
            },
            target_dtype,
            resolver,
            loras,
            cancel_token: RwLock::new(Arc::new(AtomicBool::new(false))),
        })
    }

    /// Construct deterministic synthetic weights for `expected` tensors in `target_dtype`.
    pub fn synthetic(
        expected: &[ExpectedTensor],
        seed: u64,
        target_dtype: DType,
        loras: Arc<RwLock<Arc<LoraSet>>>,
    ) -> Result<Self> {
        let encoding = encoding_for_dtype(target_dtype)?;
        let mut resolver = MemoryWeightResolver::new().with_strict_slots(true);
        let mut map = BTreeMap::new();

        for (t_idx, exp) in expected.iter().enumerate() {
            let shape: Vec<usize> = exp.shape.iter().map(|&d| d as usize).collect();
            let numel: usize = shape.iter().product();
            let is_norm = (exp.key.ends_with(".norm.weight")
                || exp.key.ends_with("_norm.weight")
                || exp.key.ends_with(".query_norm.weight")
                || exp.key.ends_with(".key_norm.weight"))
                && !exp.key.contains("modulation");
            let vals: Vec<f32> = if is_norm {
                vec![1.0_f32; numel]
            } else if exp.key.ends_with(".bias") || exp.key == "pooled_bias" {
                vec![0.0_f32; numel]
            } else {
                let fan_in = shape.last().copied().unwrap_or(1).max(1) as f32;
                let scale = 0.25 / fan_in.sqrt();
                (0..numel)
                    .map(|i| {
                        let h = seed
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add((t_idx as u64 + 1).wrapping_mul(1442695040888963407))
                            .wrapping_add((i as u64).wrapping_mul(2654435761));
                        let u = (((h >> 16) % 199) as f32 - 99.0) / 99.0;
                        u * scale
                    })
                    .collect()
            };
            resolver
                .insert_shaped(WeightSlot::DEFAULT, &exp.key, shape, encoding)
                .map_err(map_author_err)?;
            let bytes = encode_f32_slice(&vals, target_dtype).map_err(map_author_err)?;
            map.insert(exp.key.clone(), bytes);
        }

        Ok(Self {
            backing: WeightBacking::Memory(map),
            target_dtype,
            resolver,
            loras,
            cancel_token: RwLock::new(Arc::new(AtomicBool::new(false))),
        })
    }

    /// Construct a `WeightManifest` from declared expected tensors and block-group mapping.
    pub fn build_manifest(expected: &[ExpectedTensor], dtype: DType) -> Result<WeightManifest> {
        let elem_bytes = dtype.byte_size() as u64;
        let mut weights = Vec::with_capacity(expected.len());
        let mut by_group: BTreeMap<String, Vec<(String, u64)>> = BTreeMap::new();

        for exp in expected {
            let shape_usize: Vec<usize> = exp.shape.iter().map(|&d| d as usize).collect();
            let dim_vec = DimVec::from_slice(&shape_usize)?;
            let logical_bytes = (shape_usize.iter().product::<usize>() as u64) * elem_bytes;
            let group = if let Some(rest) = exp.key.strip_prefix("visual_transformer_blocks.")
                && let Some((idx, _)) = rest.split_once('.')
            {
                format!("visual_transformer_blocks.{idx}")
            } else {
                "pinned_shared".to_owned()
            };
            by_group
                .entry(group.clone())
                .or_default()
                .push((exp.key.clone(), logical_bytes));
            weights.push(ExpectedWeight {
                key: exp.key.clone(),
                shape: dim_vec,
                dtype,
                quantizable: exp.quantizable,
                optional: exp.optional,
                group,
                sub_phase: None,
                logical_bytes,
                lora_target: exp.key.strip_suffix(".weight").map(str::to_owned),
                lane: QuantLane::Bf16,
            });
        }

        let mut groups = Vec::with_capacity(by_group.len());
        for (name, items) in by_group {
            let kind = if name == "pinned_shared" {
                strassen::models::BlockGroupKind::PinnedShared
            } else {
                strassen::models::BlockGroupKind::StreamedBlock
            };
            let logical_bytes: u64 = items.iter().map(|(_, b)| *b).sum();
            let aligned_bytes: u64 = items.iter().map(|(_, b)| (*b + 255) & !255).sum();
            let keys = items.into_iter().map(|(k, _)| k).collect();
            groups.push(BlockGroupManifest {
                name,
                kind,
                weights: keys,
                sub_phases: Vec::new(),
                logical_bytes,
                aligned_bytes,
                stage_only: false,
            });
        }

        Ok(WeightManifest { weights, groups })
    }

    #[inline]
    pub fn target_dtype(&self) -> DType {
        self.target_dtype
    }

    #[inline]
    pub fn resolver(&self) -> &MemoryWeightResolver {
        &self.resolver
    }

    #[inline]
    pub fn loras_handle(&self) -> &Arc<RwLock<Arc<LoraSet>>> {
        &self.loras
    }

    pub fn set_cancel_token(&self, token: Arc<AtomicBool>) {
        *self.cancel_token.write().unwrap_or_else(|e| e.into_inner()) = token;
    }

    /// Read a tiny host lookup table (e.g. `visual_token_type_embeddings.weight` or `pooled_bias`)
    /// directly as FP32 values.
    pub fn read_weight_f32(&self, key: &str) -> Result<Vec<f32>> {
        let raw = self
            .load_weight_bytes(WeightSlot::DEFAULT, key)
            .map_err(map_exec_err)?;
        decode_f32_slice(&raw, self.target_dtype).map_err(map_author_err)
    }
}

impl WeightResolver for Kandinsky6WeightStore {
    fn resolve(&self, slot: &str, key: &str) -> AuthorResult<WeightMeta> {
        self.resolver.resolve(slot, key)
    }

    fn contains(&self, slot: &str, key: &str) -> bool {
        self.resolver.contains(slot, key)
    }

    fn has_slot(&self, slot: &str) -> bool {
        self.resolver.has_slot(slot)
    }
}

impl WeightByteSource for Kandinsky6WeightStore {
    fn load_weight_bytes(&self, slot: &str, key: &str) -> std::result::Result<Vec<u8>, ExecError> {
        if self
            .cancel_token
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .load(Ordering::Acquire)
        {
            return Err(ExecError::Backend {
                context: CANCELLED_DURING_H2D_CONTEXT.to_owned(),
                detail: format!("request cancelled during H2D copy of {slot}:{key}"),
            });
        }

        let base_bytes = match &self.backing {
            WeightBacking::Checkpoint {
                checkpoint,
                component,
                key_map,
                src_dtypes,
            } => {
                if slot != WeightSlot::DEFAULT {
                    return Err(ExecError::MissingWeight {
                        slot: slot.to_owned(),
                        key: key.to_owned(),
                    });
                }
                let phys = key_map.get(key).map(String::as_str).unwrap_or(key);
                let src_dt = src_dtypes.get(key).copied().unwrap_or(DType::Bf16);
                let raw = checkpoint.read(component, phys).map_err(|e| ExecError::Backend {
                    context: format!("checkpoint.read({component}/{phys})"),
                    detail: e.to_string(),
                })?;
                if src_dt == self.target_dtype {
                    raw
                } else {
                    let vals = decode_f32_slice(&raw, src_dt).map_err(|e| ExecError::Backend {
                        context: format!("decode {src_dt} for {component}/{phys}"),
                        detail: e.to_string(),
                    })?;
                    encode_f32_slice(&vals, self.target_dtype).map_err(|e| ExecError::Backend {
                        context: format!("encode {} for {component}/{phys}", self.target_dtype),
                        detail: e.to_string(),
                    })?
                }
            }
            WeightBacking::Memory(map) => {
                map.get(key).cloned().ok_or_else(|| ExecError::MissingWeight {
                    slot: slot.to_owned(),
                    key: key.to_owned(),
                })?
            }
        };

        let Some(module_key) = key.strip_suffix(".weight") else {
            return Ok(base_bytes);
        };
        let loras = self.loras.read().unwrap_or_else(|e| e.into_inner());
        if loras.is_empty() {
            return Ok(base_bytes);
        }
        let deltas = loras.deltas_for(module_key);
        if deltas.is_empty() {
            return Ok(base_bytes);
        }
        apply_lora_deltas_bytes(&base_bytes, self.target_dtype, &deltas)
    }
}

fn apply_lora_deltas_bytes(
    base_bytes: &[u8],
    dtype: DType,
    deltas: &[LoraDelta<'_>],
) -> std::result::Result<Vec<u8>, ExecError> {
    let mut w = decode_f32_slice(base_bytes, dtype).map_err(|e| ExecError::Backend {
        context: "lora decode".into(),
        detail: e.to_string(),
    })?;
    for d in deltas {
        let (out_f, in_f, rank) = (d.out_features, d.in_features, d.rank);
        if w.len() != out_f.saturating_mul(in_f) {
            return Err(ExecError::Backend {
                context: format!("lora({})", d.target_module),
                detail: format!("weight len {} != [{out_f}, {in_f}]", w.len()),
            });
        }
        if let Some(mag) = d.dora_magnitude {
            for (o, &mag_o) in mag.iter().enumerate().take(out_f) {
                let row = o * in_f;
                let mut v_row = vec![0.0_f32; in_f];
                let mut sq = 0.0_f32;
                for i in 0..in_f {
                    let ba: f32 =
                        (0..rank).map(|r| d.up[o * rank + r] * d.down[r * in_f + i]).sum();
                    v_row[i] = w[row + i] + d.lora_scale * ba;
                    sq += v_row[i] * v_row[i];
                }
                let inv = if sq > 0.0 { mag_o / sq.sqrt() } else { 0.0 };
                for i in 0..in_f {
                    w[row + i] += d.strength * (v_row[i] * inv - w[row + i]);
                }
            }
        } else {
            for o in 0..out_f {
                let row = o * in_f;
                for r in 0..rank {
                    let u = d.up[o * rank + r] * d.effective_scale;
                    if u == 0.0 {
                        continue;
                    }
                    for i in 0..in_f {
                        w[row + i] += u * d.down[r * in_f + i];
                    }
                }
            }
        }
    }
    encode_f32_slice(&w, dtype).map_err(|e| ExecError::Backend {
        context: "lora encode".into(),
        detail: e.to_string(),
    })
}
