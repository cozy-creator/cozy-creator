//! Merges adapters into a weight that is already on the GPU, in place, on the copy stream.
//!
//! The upload of an adapted weight is its checkpoint bytes followed by this merge, whether the
//! weight stays on the card or lands in a streaming slot. A failed merge leaves the weight half
//! changed: the caller must drop the buffer or refill it.

use std::sync::Arc;

use crate::adapter::LoraDelta;
use crate::cuda_ffi::{CuDevicePtr, DeviceBuf, LoraBakeDeltaArgs, StreamHandle};
use crate::engine::CudaEngineInner;
use crate::exec::adapter_cache::{WeightAdapters, fwht256_regular_in_place, reject_refit_dora};
use crate::exec::dma_stage::{PinnedDmaRing, UploadSource};
use crate::exec::executor::ExecError;
use crate::exec::graph::WeightEncoding;

const PART_ALIGN: usize = 256;

/// GPU memory a merge needs besides the weight itself.
pub(crate) struct MergeWork {
    mem: Arc<DeviceBuf>,
    /// cuBLASLt picks its algorithm by workspace size, so this one is as large as the engine's.
    gemm: Option<DeviceBuf>,
}

impl MergeWork {
    pub(crate) fn alloc(
        cuda: &CudaEngineInner,
        bytes: usize,
        dense: bool,
    ) -> Result<Self, ExecError> {
        let alloc = |len: usize| {
            DeviceBuf::alloc_on_stream(cuda.driver_arc(), cuda.device(), len, cuda.copy_stream())
                .map_err(|e| map_merge_err("adapter merge memory", len, e))
        };
        Ok(Self {
            mem: Arc::new(alloc(bytes.max(PART_ALIGN))?),
            gemm: dense
                .then(|| alloc(cuda.cublas_workspace().bytes()))
                .transpose()?,
        })
    }

    pub(crate) fn bytes(&self) -> usize {
        self.mem.bytes() + self.gemm.as_ref().map_or(0, DeviceBuf::bytes)
    }

    pub(crate) fn holds(&self, bytes: usize, dense: bool) -> bool {
        self.mem.bytes() >= bytes && (!dense || self.gemm.is_some())
    }
}

/// Byte offsets of the parts of [`MergeWork::mem`]. The factors come first, `up` at 0.
struct WorkLayout {
    down: usize,
    /// DoRA row gains, or NVFP4's running maximum.
    rows: usize,
    base_f32: usize,
    delta_f32: usize,
    end: usize,
}

impl WeightAdapters {
    fn work_layout(&self) -> WorkLayout {
        let (rows, cols) = self.shape();
        let rank = self.max_rank();
        let next = |at: usize, len: usize| at.saturating_add(len).next_multiple_of(PART_ALIGN);
        let down = next(0, rows.saturating_mul(rank).saturating_mul(4));
        let gains = next(down, rank.saturating_mul(cols).saturating_mul(4));
        let base_f32 = next(gains, rows.saturating_mul(4));
        let f32_bytes = rows.saturating_mul(cols).saturating_mul(4);
        let (base_len, delta_len) = match self.encoding() {
            WeightEncoding::F32 => (0, f32_bytes),
            WeightEncoding::Bf16 | WeightEncoding::F16 => (f32_bytes, f32_bytes),
            _ => (0, 0),
        };
        let delta_f32 = next(base_f32, base_len);
        WorkLayout {
            down,
            rows: gains,
            base_f32,
            delta_f32,
            end: next(delta_f32, delta_len),
        }
    }

    /// Size of the [`MergeWork`] this merge needs, and whether it includes a GEMM workspace.
    pub(crate) fn work_size(&self) -> (usize, bool) {
        let dense = matches!(
            self.encoding(),
            WeightEncoding::Bf16 | WeightEncoding::F16 | WeightEncoding::F32
        );
        (self.work_layout().end, dense)
    }

    /// Merges into the checkpoint bytes at `weight[offset..]`. `reserved` serves merges while a
    /// plan runs, when nothing may be allocated.
    pub(crate) fn merge_on_gpu(
        &self,
        cuda: &CudaEngineInner,
        ring: &mut PinnedDmaRing,
        reserved: Option<&MergeWork>,
        weight: &DeviceBuf,
        offset: usize,
    ) -> Result<(), ExecError> {
        self.merge_in_place(cuda, ring, reserved, weight, offset)
            .map_err(|e| self.explain(e))
    }

    fn merge_in_place(
        &self,
        cuda: &CudaEngineInner,
        ring: &mut PinnedDmaRing,
        reserved: Option<&MergeWork>,
        weight: &DeviceBuf,
        offset: usize,
    ) -> Result<(), ExecError> {
        let (bytes, dense) = self.work_size();
        let own;
        let work = match reserved {
            Some(work) if work.holds(bytes, dense) => work,
            _ => {
                own = MergeWork::alloc(cuda, bytes, dense)?;
                &own
            }
        };
        let mut merge = GpuMerge {
            cuda,
            ring,
            work,
            at: self.work_layout(),
            stream: cuda.copy_stream(),
            weight,
            offset,
            adapters: self,
        };
        for deltas in self.passes() {
            match self.encoding() {
                WeightEncoding::F32 => merge.dense(&deltas, None)?,
                WeightEncoding::Bf16 => merge.dense(&deltas, Some(1))?,
                WeightEncoding::F16 => merge.dense(&deltas, Some(2))?,
                WeightEncoding::Int8 if deltas.iter().any(|d| d.dora_magnitude.is_some()) => {
                    for d in &deltas {
                        merge.int8_one_by_one(d)?;
                    }
                }
                WeightEncoding::Fp8 | WeightEncoding::NvFp4 => {
                    reject_refit_dora(&deltas, self.name())?;
                    merge.quantized(&deltas)?;
                }
                _ => merge.quantized(&deltas)?,
            }
        }
        self.count_gpu_merge();
        Ok(())
    }
}

struct GpuMerge<'a> {
    cuda: &'a CudaEngineInner,
    ring: &'a mut PinnedDmaRing,
    work: &'a MergeWork,
    at: WorkLayout,
    stream: StreamHandle,
    weight: &'a DeviceBuf,
    offset: usize,
    adapters: &'a WeightAdapters,
}

impl GpuMerge<'_> {
    fn err(&self, e: crate::Error) -> ExecError {
        map_merge_err(self.adapters.name(), self.adapters.bytes(), e)
    }

    fn work_ptr(&self, at: usize) -> Result<CuDevicePtr, ExecError> {
        self.work.mem.ptr_at(at).map_err(|e| self.err(e))
    }

    fn weight_ptr(&self, part: u64) -> Result<CuDevicePtr, ExecError> {
        let base = self.weight.ptr_at(self.offset).map_err(|e| self.err(e))?;
        Ok(base + part)
    }

    fn send(&mut self, at: usize, bytes: Vec<u8>) -> Result<CuDevicePtr, ExecError> {
        let len = bytes.len();
        let bytes = UploadSource::bytes(bytes);
        self.ring.queue(&self.work.mem, at, &bytes, len)?;
        self.ring.start_queued()?;
        self.work_ptr(at)
    }

    /// Uploads `up` and `down` of `rank`.
    fn factors(
        &mut self,
        up: Vec<u8>,
        down: Vec<u8>,
        rank: usize,
    ) -> Result<LoraBakeDeltaArgs, ExecError> {
        let rank = i32::try_from(rank).map_err(|_| ExecError::Backend {
            context: self.adapters.name().to_owned(),
            detail: "adapter rank exceeds i32::MAX".into(),
        })?;
        let sent = if rank > 0 {
            (
                Some(self.send(0, up)?),
                Some(self.send(self.at.down, down)?),
            )
        } else {
            (None, None)
        };
        Ok(LoraBakeDeltaArgs {
            up: sent.0,
            down: sent.1,
            rank,
            ..Default::default()
        })
    }

    /// Requantizes the weight once, with all of `deltas` added.
    fn quantized(&mut self, deltas: &[LoraDelta<'_>]) -> Result<(), ExecError> {
        let (rows, cols) = self.adapters.shape();
        let (up, down, rank) = pack_stacked_lora_factors(deltas, rows, cols, self.adapters.name())?;
        if rank == 0 {
            return Ok(());
        }
        let args = self.factors(up, down, rank)?;
        self.launch(&args)
    }

    /// One delta of an `int8.convrot` stack that has a DoRA in it. The row gains of a DoRA are
    /// computed on the CPU from the weight as it is before this delta.
    fn int8_one_by_one(&mut self, d: &LoraDelta<'_>) -> Result<(), ExecError> {
        let (rows, cols) = self.adapters.shape();
        let Some(mag) = d.dora_magnitude else {
            let (up, down, rank) =
                pack_single_delta_factors(d, d.effective_scale, rows, cols, self.adapters.name())?;
            if rank == 0 {
                return Ok(());
            }
            let args = self.factors(up, down, rank)?;
            return self.launch(&args);
        };
        let mut packed = vec![0u8; self.adapters.bytes()];
        self.weight
            .download_at_sync(self.offset, &mut packed, self.stream)
            .map_err(|e| self.err(e))?;
        let (gains, up, down, rank) = compute_int8_convrot_dora_row_gains(
            &packed,
            self.part("scale")? as usize,
            d,
            mag,
            rows,
            cols,
            self.adapters.name(),
        )?;
        let mut args = self.factors(up, down, rank)?;
        args.row_gain = Some(self.send(self.at.rows, gains)?);
        self.launch(&args)
    }

    fn part(&self, name: &str) -> Result<u64, ExecError> {
        let (rows, cols) = self.adapters.shape();
        self.adapters
            .encoding()
            .quant_layout(&[rows, cols])
            .and_then(|l| l.offset(name))
            .ok_or_else(|| ExecError::Backend {
                context: self.adapters.name().to_owned(),
                detail: format!("{} has no '{name}' part", self.adapters.encoding()),
            })
    }

    fn launch(&self, args: &LoraBakeDeltaArgs) -> Result<(), ExecError> {
        let (rows, cols) = self.adapters.shape_i32()?;
        let ops = self.cuda.ops();
        let w = self.weight_ptr(self.part("weight")?)?;
        let s = self.weight_ptr(self.part("scale")?)?;
        match self.adapters.encoding() {
            WeightEncoding::Int8 => {
                ops.lora_bake_int8_convrot(w, s, w, s, rows, cols, args, self.stream)
            }
            WeightEncoding::Fp8 => {
                ops.lora_bake_fp8_rowwise(w, s, w, s, rows, cols, args, self.stream)
            }
            _ => {
                let s2 = self.weight_ptr(self.part("scale_2")?)?;
                let max = Some(self.work_ptr(self.at.rows)?);
                ops.lora_bake_nvfp4(w, s, s2, w, s, s2, max, rows, cols, args, self.stream)
            }
        }
        .map_err(|e| self.err(e))
    }

    /// Adds `deltas` in FP32. `cast` is the weight's dtype code, or `None` for FP32 weights.
    fn dense(&mut self, deltas: &[LoraDelta<'_>], cast: Option<i32>) -> Result<(), ExecError> {
        let (rows, cols) = self.adapters.shape();
        let count = (rows * cols) as i64;
        let dora = deltas.iter().any(|d| d.dora_magnitude.is_some());
        let stacked = if dora {
            None
        } else {
            Some(pack_stacked_lora_factors(
                deltas,
                rows,
                cols,
                self.adapters.name(),
            )?)
        };
        if count == 0 || stacked.as_ref().is_some_and(|(_, _, rank)| *rank == 0) {
            return Ok(());
        }
        let weight = self.weight_ptr(0)?;
        let base = match cast {
            Some(code) => {
                let base = self.work_ptr(self.at.base_f32)?;
                self.cuda
                    .ops()
                    .cast_dtype(weight, base, count, code, 0, self.stream)
                    .map_err(|e| self.err(e))?;
                base
            }
            None => weight,
        };
        if let Some((up, down, rank)) = stacked {
            let delta = self.low_rank(up, down, rank)?;
            self.add(base, delta)?;
        } else {
            for d in deltas {
                match d.dora_magnitude {
                    Some(mag) => self.dense_dora(base, d, mag)?,
                    None => {
                        let (up, down, rank) = pack_single_delta_factors(
                            d,
                            d.effective_scale,
                            rows,
                            cols,
                            self.adapters.name(),
                        )?;
                        if rank > 0 {
                            let delta = self.low_rank(up, down, rank)?;
                            self.add(base, delta)?;
                        }
                    }
                }
            }
        }
        if let Some(code) = cast {
            self.cuda
                .ops()
                .cast_dtype(base, weight, count, 0, code, self.stream)
                .map_err(|e| self.err(e))?;
        }
        Ok(())
    }

    /// `up @ down` in FP32.
    fn low_rank(
        &mut self,
        up: Vec<u8>,
        down: Vec<u8>,
        rank: usize,
    ) -> Result<CuDevicePtr, ExecError> {
        let (rows, cols) = self.adapters.shape();
        let (up, down) = (self.send(0, up)?, self.send(self.at.down, down)?);
        let delta = self.work_ptr(self.at.delta_f32)?;
        let workspace = self.work.gemm.as_ref().ok_or_else(|| ExecError::Backend {
            context: self.adapters.name().to_owned(),
            detail: "dense merge without a GEMM workspace".into(),
        })?;
        self.cuda
            .cublas()
            .matmul_nn_f32(up, down, delta, rows, cols, rank, workspace, self.stream)
            .map_err(|e| self.err(e))?;
        Ok(delta)
    }

    fn add(&self, to: CuDevicePtr, what: CuDevicePtr) -> Result<(), ExecError> {
        let (rows, cols) = self.adapters.shape();
        self.cuda
            .ops()
            .add_f32_inplace(to, what, (rows * cols) as i64, self.stream)
            .map_err(|e| self.err(e))
    }

    fn scale_rows(&mut self, x: CuDevicePtr, by: impl Fn(usize) -> f32) -> Result<(), ExecError> {
        let (rows, cols) = self.adapters.shape();
        let gains: Vec<u8> = (0..rows).flat_map(|o| by(o).to_le_bytes()).collect();
        let gains = self.send(self.at.rows, gains)?;
        self.conv_ops()?
            .mul_spatial_gate_nchw(crate::DType::F32, x, gains, x, rows, cols, 1, self.stream)
            .map_err(|e| self.err(e))
    }

    fn conv_ops(&self) -> Result<&crate::cuda_ffi::StrassenConvVaeOps, ExecError> {
        self.cuda
            .conv_vae_ops()
            .ok_or_else(|| ExecError::Unsupported {
                context: self.adapters.name().to_owned(),
                detail: "merging a DoRA on the GPU needs the conv_vae kernels".into(),
            })
    }

    /// `base = (1 - strength) * base + strength * mag * v / |v|`, where `v = base + lora_scale * B @ A`.
    fn dense_dora(
        &mut self,
        base: CuDevicePtr,
        d: &LoraDelta<'_>,
        mag: &[f32],
    ) -> Result<(), ExecError> {
        let (rows, cols) = self.adapters.shape();
        if mag.len() != rows {
            return Err(ExecError::Backend {
                context: self.adapters.name().to_owned(),
                detail: format!("DoRA magnitude len {} != out_features {rows}", mag.len()),
            });
        }
        let (up, down, rank) =
            pack_single_delta_factors(d, d.lora_scale, rows, cols, self.adapters.name())?;
        let v = if rank > 0 {
            self.low_rank(up, down, rank)?
        } else {
            let v = self.work_ptr(self.at.delta_f32)?;
            self.cuda
                .driver_arc()
                .memset_d8_on_stream(v, 0, rows * cols * 4, self.stream)
                .map_err(|e| self.err(e))?;
            v
        };
        self.add(v, base)?;
        // Zero rows stay zero.
        self.conv_ops()?
            .l2_normalize_rows_f32(v, v, rows, cols, 1e-30_f32, self.stream)
            .map_err(|e| self.err(e))?;
        let strength = f64::from(d.strength);
        self.scale_rows(base, |_| (1.0 - strength) as f32)?;
        self.scale_rows(v, |o| (strength * f64::from(mag[o])) as f32)?;
        self.add(base, v)
    }
}

fn map_merge_err(context: &str, requested: usize, err: crate::Error) -> ExecError {
    match err {
        crate::Error::Cancelled => ExecError::Cancelled,
        crate::Error::Unsupported(msg) => ExecError::Unsupported {
            context: context.to_owned(),
            detail: msg,
        },
        crate::Error::OutOfMemory(msg) => ExecError::OutOfMemory {
            location: format!("{context}: {msg}"),
            requested_bytes: requested as u64,
            available_bytes: 0,
        },
        crate::Error::ForeignMemoryPressure {
            requested_bytes,
            available_driver_bytes,
            ..
        } => ExecError::OutOfMemory {
            location: context.to_owned(),
            requested_bytes: requested_bytes as u64,
            available_bytes: available_driver_bytes as u64,
        },
        other => ExecError::Backend {
            context: context.to_owned(),
            detail: other.to_string(),
        },
    }
}

fn pack_single_delta_factors(
    d: &LoraDelta<'_>,
    scale: f32,
    out_features: usize,
    in_features: usize,
    ctx_name: &str,
) -> Result<(Vec<u8>, Vec<u8>, usize), ExecError> {
    let ctx_err = |detail: String| ExecError::Backend {
        context: ctx_name.to_owned(),
        detail,
    };
    if d.out_features != out_features || d.in_features != in_features {
        return Err(ctx_err(format!(
            "LoRA adapter {:?} shape [{}, {}] != [{out_features}, {in_features}]",
            d.adapter_name, d.out_features, d.in_features
        )));
    }
    if !d.strength.is_finite() || !d.lora_scale.is_finite() || !scale.is_finite() {
        return Err(ctx_err(format!(
            "LoRA adapter {:?} has non-finite scale",
            d.adapter_name
        )));
    }
    let r = d.rank;
    if r == 0 {
        return Ok((Vec::new(), Vec::new(), 0));
    }
    let mut up_bytes = vec![0u8; out_features * r * 4];
    for (i, &v) in d.up.iter().enumerate() {
        up_bytes[i * 4..(i + 1) * 4].copy_from_slice(&(v * scale).to_le_bytes());
    }
    let mut down_bytes = vec![0u8; r * in_features * 4];
    for (i, &v) in d.down.iter().enumerate() {
        down_bytes[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
    Ok((up_bytes, down_bytes, r))
}

/// Exact low-rank Hadamard-256 Gram DoRA row-gain & rescaled-`up` calculation (`GEMINI-NEXT-9` §3.5).
///
/// Since `H256` is orthonormal (`H256 H256^T = I`), for rotated packed `W_rot = Q * old_scale`:
///   `v_o = W_rot[o] + lora_scale * B_o @ (A H256)`
///   `||v_o||_2^2 = ||W_rot[o]||_2^2 + 2 s <W_rot[o], B_o A_rot> + s^2 B_o (A_rot A_rot^T) B_o^T`
///   `g_o = mag[o] / ||v_o||_2` (or `1.0` if `||v_o||_2 == 0`, preserving zero rows)
///   `row_gain[o] = 1 - strength + strength * g_o`
///   `up_eff[o, r] = strength * g_o * lora_scale * B[o, r]`
fn compute_int8_convrot_dora_row_gains(
    packed: &[u8],
    scale_off: usize,
    d: &LoraDelta<'_>,
    mag: &[f32],
    out_features: usize,
    in_features: usize,
    ctx_name: &str,
) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>, usize), ExecError> {
    let ctx_err = |detail: String| ExecError::Backend {
        context: ctx_name.to_owned(),
        detail,
    };
    if d.out_features != out_features || d.in_features != in_features {
        return Err(ctx_err(format!(
            "DoRA adapter {:?} shape [{}, {}] != [{out_features}, {in_features}]",
            d.adapter_name, d.out_features, d.in_features
        )));
    }
    if mag.len() != out_features {
        return Err(ctx_err(format!(
            "DoRA magnitude len {} != out_features {out_features}",
            mag.len()
        )));
    }
    if !d.strength.is_finite() || !d.lora_scale.is_finite() {
        return Err(ctx_err(format!(
            "DoRA adapter {:?} has non-finite scale",
            d.adapter_name
        )));
    }
    let rank = d.rank;
    // Rotate only the `rank` rows of `down` (`A`) into the Hadamard-256 basis.
    let mut a_rot = d.down.to_vec();
    for r in 0..rank {
        fwht256_regular_in_place(&mut a_rot[r * in_features..(r + 1) * in_features]);
    }
    // Exact f64 Gram matrix G[r1, r2] = <A_rot[r1], A_rot[r2]>.
    let mut gram = vec![0.0_f64; rank * rank];
    for r1 in 0..rank {
        let a1 = &a_rot[r1 * in_features..(r1 + 1) * in_features];
        for r2 in r1..rank {
            let a2 = &a_rot[r2 * in_features..(r2 + 1) * in_features];
            let dot: f64 = a1
                .iter()
                .zip(a2.iter())
                .map(|(&x, &y)| f64::from(x) * f64::from(y))
                .sum();
            gram[r1 * rank + r2] = dot;
            gram[r2 * rank + r1] = dot;
        }
    }

    let lora_scale = f64::from(d.lora_scale);
    let alpha = f64::from(d.strength);
    let mut row_gain_bytes = vec![0u8; out_features * 4];
    let mut up_bytes = vec![0u8; out_features * rank * 4];
    let mut wa = vec![0.0_f64; rank];
    let mut bs = vec![0.0_f64; rank];

    for o in 0..out_features {
        let s_sl = &packed[scale_off + o * 4..scale_off + (o + 1) * 4];
        let old_scale = f64::from(f32::from_le_bytes([s_sl[0], s_sl[1], s_sl[2], s_sl[3]]));
        let q_row = &packed[o * in_features..(o + 1) * in_features];

        let q_sq: i64 = q_row
            .iter()
            .map(|&qb| {
                let v = i64::from(qb as i8);
                v * v
            })
            .sum();
        let w_norm_sq = old_scale * old_scale * (q_sq as f64);

        for r in 0..rank {
            let a_row = &a_rot[r * in_features..(r + 1) * in_features];
            let dot_qa: f64 = q_row
                .iter()
                .zip(a_row.iter())
                .map(|(&qb, &av)| f64::from(qb as i8) * f64::from(av))
                .sum();
            wa[r] = old_scale * dot_qa;
            bs[r] = lora_scale * f64::from(d.up[o * rank + r]);
        }

        let mut cross = 0.0_f64;
        let mut quad = 0.0_f64;
        for r1 in 0..rank {
            cross += bs[r1] * wa[r1];
            let mut g_b = 0.0_f64;
            for r2 in 0..rank {
                g_b += gram[r1 * rank + r2] * bs[r2];
            }
            quad += bs[r1] * g_b;
        }
        let v_norm = (w_norm_sq + 2.0 * cross + quad).max(0.0).sqrt();
        let g_o = if v_norm > 0.0 {
            f64::from(mag[o]) / v_norm
        } else {
            1.0
        };
        let gain = (1.0 - alpha + alpha * g_o) as f32;
        row_gain_bytes[o * 4..(o + 1) * 4].copy_from_slice(&gain.to_le_bytes());

        let up_coeff = alpha * g_o * lora_scale;
        for r in 0..rank {
            let u = (up_coeff * f64::from(d.up[o * rank + r])) as f32;
            let off = (o * rank + r) * 4;
            up_bytes[off..off + 4].copy_from_slice(&u.to_le_bytes());
        }
    }

    let mut down_bytes = vec![0u8; rank * in_features * 4];
    for (i, &v) in d.down.iter().enumerate() {
        down_bytes[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
    Ok((row_gain_bytes, up_bytes, down_bytes, rank))
}

fn pack_stacked_lora_factors(
    deltas: &[LoraDelta<'_>],
    out_features: usize,
    in_features: usize,
    ctx_name: &str,
) -> Result<(Vec<u8>, Vec<u8>, usize), ExecError> {
    let ctx_err = |detail: String| ExecError::Backend {
        context: ctx_name.to_owned(),
        detail,
    };
    let mut total_rank = 0usize;
    for d in deltas {
        if d.out_features != out_features || d.in_features != in_features {
            return Err(ctx_err(format!(
                "LoRA adapter {:?} shape [{}, {}] != [{out_features}, {in_features}]",
                d.adapter_name, d.out_features, d.in_features
            )));
        }
        if !d.strength.is_finite() || !d.lora_scale.is_finite() || !d.effective_scale.is_finite() {
            return Err(ctx_err(format!(
                "LoRA adapter {:?} has non-finite scale",
                d.adapter_name
            )));
        }
        total_rank = total_rank
            .checked_add(d.rank)
            .ok_or_else(|| ctx_err("stacked rank overflow".into()))?;
    }
    if total_rank == 0 {
        return Ok((Vec::new(), Vec::new(), 0));
    }
    let mut up_bytes = vec![0u8; out_features * total_rank * 4];
    let mut down_bytes = vec![0u8; total_rank * in_features * 4];
    let mut r_cursor = 0usize;
    for d in deltas {
        let (r, s) = (d.rank, d.effective_scale);
        for o in 0..out_features {
            for (ri, &v) in d.up[o * r..(o + 1) * r].iter().enumerate() {
                let off = (o * total_rank + r_cursor + ri) * 4;
                up_bytes[off..off + 4].copy_from_slice(&(v * s).to_le_bytes());
            }
        }
        for ri in 0..r {
            for (ci, &v) in d.down[ri * in_features..(ri + 1) * in_features]
                .iter()
                .enumerate()
            {
                let off = ((r_cursor + ri) * in_features + ci) * 4;
                down_bytes[off..off + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        r_cursor += r;
    }
    Ok((up_bytes, down_bytes, total_rank))
}
