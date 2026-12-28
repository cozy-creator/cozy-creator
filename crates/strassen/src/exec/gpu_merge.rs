//! Merges adapters into a weight that is already on the GPU, in place, on the copy stream.
//!
//! The upload of an adapted weight is its checkpoint bytes followed by this merge, whether the
//! weight stays on the card or lands in a streaming slot. The merge of a quantized one starts by
//! itself behind the copies, while the next weights are read. A failed merge leaves the weight half
//! changed: the caller must drop the buffer or refill it.

use std::sync::Arc;

use crate::adapter::LoraDelta;
use crate::cuda_ffi::{CuDevicePtr, DeviceBuf, LoraBakeDeltaArgs, StreamHandle};
use crate::engine::CudaEngineInner;
use crate::exec::adapter_cache::{MergeRounding, WeightAdapters, fwht256_regular_in_place, reject_refit_dora};
use crate::exec::dma_stage::{PinnedDmaRing, UploadSource};
use crate::ShortAt;
use crate::exec::executor::{ExecError, map_strassen_err};
use crate::exec::graph::WeightEncoding;

const PART_ALIGN: usize = 256;
/// The workspace of the GEMM that makes `up @ down` some rows at a time (`MergeRounding::rows_at_once`).
const PRODUCT_GEMM_BYTES: usize = 2 * 1024 * 1024;

/// GPU memory a merge needs besides the weight itself. One serves every merge on the copy stream, as they run one after the other.
pub(crate) struct MergeWork {
    mem: Arc<DeviceBuf>,
    gemm: Option<DeviceBuf>,
    /// The card had no room for the products.
    least: bool,
}

/// Bytes of the two parts of a [`MergeWork`].
type WorkSize = (usize, usize);

impl MergeWork {
    fn alloc(cuda: &CudaEngineInner, (bytes, gemm): WorkSize) -> Result<Self, ExecError> {
        let alloc = |len: usize| {
            DeviceBuf::alloc_on_stream(cuda.driver_arc(), cuda.device(), len, cuda.copy_stream())
                .map_err(|e| map_merge_err("adapter merge memory", len, e))
        };
        Ok(Self {
            mem: Arc::new(alloc(bytes.max(PART_ALIGN))?),
            gemm: (gemm > 0).then(|| alloc(gemm)).transpose()?,
            least: false,
        })
    }

    pub(crate) fn bytes(&self) -> usize {
        self.mem.bytes() + self.gemm.as_ref().map_or(0, DeviceBuf::bytes)
    }

    fn holds(&self, (bytes, gemm): WorkSize) -> bool {
        self.mem.bytes() >= bytes && self.gemm.as_ref().map_or(0, DeviceBuf::bytes) >= gemm
    }

    /// Enough for each of `merges`. If the card has no room for the products of quantized weights, those do without, more slowly.
    pub(crate) fn alloc_for(
        cuda: &CudaEngineInner,
        merges: &[&WeightAdapters],
    ) -> Result<Self, ExecError> {
        let most = |size: fn(&WeightAdapters, &CudaEngineInner) -> WorkSize| {
            let sizes = merges.iter().map(|merge| size(merge, cuda));
            sizes.fold((0, 0), |(bytes, gemm), (b, g)| (bytes.max(b), gemm.max(g)))
        };
        let (full, least) = (most(WeightAdapters::work_size), most(WeightAdapters::least_work_size));
        match Self::alloc(cuda, full) {
            Err(ExecError::OutOfMemory { .. }) if least != full => Ok(Self { least: true, ..Self::alloc(cuda, least)? }),
            work => work,
        }
    }

    /// What a card without room for the product has for `merge`.
    pub(crate) fn least_for(cuda: &CudaEngineInner, merge: &WeightAdapters) -> Result<Self, ExecError> {
        Ok(Self { least: true, ..Self::alloc(cuda, merge.least_work_size(cuda))? })
    }

    pub(crate) fn is_least(&self) -> bool {
        self.least
    }

    pub(crate) fn say_if_least(&self) {
        if self.least {
            tracing::info!("the card has no room for a LoRA's product: weights are merged more slowly");
        }
    }
}

/// Byte offsets of the parts of [`MergeWork::mem`]. The factors come first, `up` at 0, and `up @ down` last.
#[derive(Clone, Copy)]
struct WorkLayout {
    down: usize,
    /// DoRA row gains.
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
            WeightEncoding::Bf16 | WeightEncoding::F16 if self.whole() => (f32_bytes, f32_bytes),
            WeightEncoding::NvFp4 => (0, 0),
            _ => (0, self.product_rows().min(rows).saturating_mul(cols).saturating_mul(4)),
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

    /// Rows of `up @ down` that are on the GPU at a time.
    fn product_rows(&self) -> usize {
        let (rows, cols) = self.shape();
        MergeRounding::rows_at_once(self.encoding(), rows, cols)
    }

    /// The [`MergeWork`] this merge needs.
    pub(crate) fn work_size(&self, cuda: &CudaEngineInner) -> WorkSize {
        let gemm = match self.encoding() {
            // cuBLASLt picks its algorithm by workspace size, so this one is as large as the engine's.
            _ if self.whole() => cuda.cublas_workspace().bytes(),
            WeightEncoding::NvFp4 => 0,
            _ => PRODUCT_GEMM_BYTES,
        };
        (self.work_layout().end, gemm)
    }

    /// Without the product: the kernel that rounds can add the factors itself.
    fn least_work_size(&self, cuda: &CudaEngineInner) -> WorkSize {
        if self.whole() { self.work_size(cuda) } else { (self.work_layout().delta_f32, 0) }
    }

    /// Merged as a whole in FP32 beside the weight, not by a kernel that adds and rounds some rows at a time.
    fn whole(&self) -> bool {
        match self.encoding() {
            WeightEncoding::F16 | WeightEncoding::F32 => true,
            WeightEncoding::Bf16 => self.passes().iter().flatten().any(|d| d.dora_magnitude.is_some()),
            _ => false,
        }
    }

    pub(crate) fn can_use(&self, cuda: &CudaEngineInner, work: &MergeWork) -> bool {
        work.holds(self.work_size(cuda)) || work.least && work.holds(self.least_work_size(cuda))
    }

    /// Merges into the checkpoint bytes at `weight[offset..]`. `work` is what an earlier merge left, for the next ones too. While a
    /// plan runs, when nothing may be allocated, it is large enough for all of them.
    pub(crate) fn merge_on_gpu(
        self: &Arc<Self>,
        cuda: &Arc<CudaEngineInner>,
        ring: &mut PinnedDmaRing,
        work: &mut Option<Arc<MergeWork>>,
        weight: &Arc<DeviceBuf>,
        offset: usize,
    ) -> Result<(), ExecError> {
        self.merge_in_place(cuda, ring, work, weight, offset)
            .map_err(|e| self.explain(e))
    }

    fn merge_in_place(
        self: &Arc<Self>,
        cuda: &Arc<CudaEngineInner>,
        ring: &mut PinnedDmaRing,
        work: &mut Option<Arc<MergeWork>>,
        weight: &Arc<DeviceBuf>,
        offset: usize,
    ) -> Result<(), ExecError> {
        let work = match work.as_ref().filter(|work| self.can_use(cuda, work)) {
            Some(enough) => Arc::clone(enough),
            None => {
                let own = Arc::new(ring.making_room(work, || MergeWork::alloc_for(cuda, &[self]))?);
                own.say_if_least();
                // A merge as a whole takes several times the weight's size, so the next weights get that back.
                *work = (!self.whole()).then(|| Arc::clone(&own));
                own
            }
        };
        let mut merge = GpuMerge {
            ring,
            card: OnCard {
                cuda: Arc::clone(cuda),
                work,
                at: self.work_layout(),
                stream: cuda.copy_stream(),
                weight: Arc::clone(weight),
                offset,
                adapters: Arc::clone(self),
            },
        };
        for (pass, deltas) in self.passes().iter().enumerate() {
            // Only a requantization can wait in the ring. The others put work on the stream at once.
            let dora = deltas.iter().any(|d| d.dora_magnitude.is_some());
            if dora || self.whole() {
                merge.ring.start_queued()?;
            }
            match self.encoding() {
                WeightEncoding::F32 => merge.dense(pass, deltas, None)?,
                WeightEncoding::Bf16 if self.whole() => merge.dense(pass, deltas, Some(1))?,
                WeightEncoding::F16 => merge.dense(pass, deltas, Some(2))?,
                WeightEncoding::Int8 if dora => {
                    for (nth, d) in deltas.iter().enumerate() {
                        merge.int8_one_by_one(d, self.rounding(pass, nth))?;
                    }
                }
                WeightEncoding::Fp8 | WeightEncoding::NvFp4 => {
                    reject_refit_dora(deltas, self.name())?;
                    merge.added_and_rounded(pass)?;
                }
                _ => merge.added_and_rounded(pass)?,
            }
        }
        self.count_gpu_merge();
        Ok(())
    }
}

struct GpuMerge<'a> {
    ring: &'a mut PinnedDmaRing,
    card: OnCard,
}

/// The part of a merge that runs on the card. It keeps alive what it uses until it has started.
#[derive(Clone)]
struct OnCard {
    cuda: Arc<CudaEngineInner>,
    work: Arc<MergeWork>,
    at: WorkLayout,
    stream: StreamHandle,
    weight: Arc<DeviceBuf>,
    offset: usize,
    adapters: Arc<WeightAdapters>,
}

impl std::ops::Deref for GpuMerge<'_> {
    type Target = OnCard;
    fn deref(&self) -> &OnCard {
        &self.card
    }
}

impl OnCard {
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

    /// Adds `up @ down` and rounds, some rows at a time: a matrix product takes a small part of the time the kernels need, which
    /// go through all of `down` for each row. Only the order of its sums is another. NVFP4 goes in one, so its kernel does it.
    fn launch(&self, args: &LoraBakeDeltaArgs, rounding: MergeRounding) -> Result<(), ExecError> {
        let (rows, cols) = self.adapters.shape();
        let room = self.work.holds(self.adapters.work_size(&self.cuda)) && self.adapters.encoding() != WeightEncoding::NvFp4;
        let (rank, at_once) = (args.rank as usize, self.adapters.product_rows());
        for first in (0..rows).step_by(at_once) {
            let count = at_once.min(rows - first);
            let mut part = LoraBakeDeltaArgs {
                up: args.up.map(|up| up + (first * rank * 4) as u64),
                row_gain: args.row_gain.map(|gain| gain + (first * 4) as u64),
                seed: rounding.seed(first),
                ..*args
            };
            if let (Some(up), Some(down), Some(workspace), true) = (part.up, part.down, &self.work.gemm, room) {
                let delta = self.work_ptr(self.at.delta_f32)?;
                self.cuda
                    .cublas()
                    .matmul_nn_f32(up, down, delta, count, cols, rank, workspace, self.stream)
                    .map_err(|e| self.err(e))?;
                part = LoraBakeDeltaArgs { up: None, down: None, rank: 0, dense: Some(delta), ..part };
            }
            self.add_and_round(first, count, &part)?;
        }
        Ok(())
    }

    /// Writes the BF16 weight from its merged FP32 values.
    fn round_bf16(&self, sum: CuDevicePtr, rounding: MergeRounding) -> Result<(), ExecError> {
        let (rows, cols) = self.adapters.shape_i32()?;
        let at_once = self.adapters.product_rows() as i32;
        for first in (0..rows).step_by(at_once as usize) {
            let at = i64::from(first) * i64::from(cols);
            let part = LoraBakeDeltaArgs {
                dense: Some(sum + 4 * at as u64),
                seed: rounding.seed(first as usize),
                ..Default::default()
            };
            let (to, count) = (self.weight_ptr(2 * at as u64)?, at_once.min(rows - first));
            self.cuda.ops().lora_bake_bf16(None, to, count, cols, &part, self.stream).map_err(|e| self.err(e))?;
        }
        Ok(())
    }

    /// `args` are for the `count` rows from `first` on.
    fn add_and_round(&self, first: usize, count: usize, args: &LoraBakeDeltaArgs) -> Result<(), ExecError> {
        let (_, cols) = self.adapters.shape_i32()?;
        let rows = i32::try_from(count).map_err(|_| self.err(crate::Error::Config("too many rows".into())))?;
        let ops = self.cuda.ops();
        if self.adapters.encoding() == WeightEncoding::Bf16 {
            let w = self.weight_ptr((first * cols as usize * 2) as u64)?;
            return ops.lora_bake_bf16(Some(w), w, rows, cols, args, self.stream).map_err(|e| self.err(e));
        }
        // One byte for each element, except for NVFP4, which is never taken by parts.
        let w = self.weight_ptr(self.part("weight")? + (first * cols as usize) as u64)?;
        let s = self.weight_ptr(self.part("scale")? + (first * 4) as u64)?;
        match self.adapters.encoding() {
            WeightEncoding::Int8 => {
                ops.lora_bake_int8_convrot(w, s, w, s, rows, cols, args, self.stream)
            }
            WeightEncoding::Fp8 => {
                ops.lora_bake_fp8_rowwise(w, s, w, s, rows, cols, args, self.stream)
            }
            _ => {
                let s2 = self.weight_ptr(self.part("scale_2")?)?;
                ops.lora_bake_nvfp4(w, s, s2, w, s, rows, cols, args, self.stream)
            }
        }
        .map_err(|e| self.err(e))
    }
}

impl GpuMerge<'_> {
    fn queue(&mut self, at: usize, (bytes, len): Upload) -> Result<CuDevicePtr, ExecError> {
        self.ring.queue(&self.card.work.mem, at, &bytes, len)?;
        self.work_ptr(at)
    }

    /// Queues the bytes and starts all that is queued, for work that goes on the stream next.
    fn send(&mut self, at: usize, bytes: Upload) -> Result<CuDevicePtr, ExecError> {
        let ptr = self.queue(at, bytes)?;
        self.ring.start_queued()?;
        Ok(ptr)
    }

    /// Queues `up` and `down` of `rank`.
    fn factors(
        &mut self,
        up: Upload,
        down: Upload,
        rank: usize,
    ) -> Result<LoraBakeDeltaArgs, ExecError> {
        let rank = i32::try_from(rank).map_err(|_| ExecError::Backend {
            context: self.adapters.name().to_owned(),
            detail: "adapter rank exceeds i32::MAX".into(),
        })?;
        let sent = if rank > 0 {
            (
                Some(self.queue(0, up)?),
                Some(self.queue(self.at.down, down)?),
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

    /// Rewrites the weight once, with all deltas of `pass` added, when it has arrived.
    fn added_and_rounded(&mut self, pass: usize) -> Result<(), ExecError> {
        let (up, down, rank) = self.adapters.stacked_factors(pass)?;
        if rank == 0 {
            return Ok(());
        }
        let (args, rounding) = (self.factors(up, down, rank)?, self.adapters.rounding(pass, 0));
        let card = self.card.clone();
        self.ring.then(Box::new(move || {
            card.launch(&args, rounding).map_err(|e| card.adapters.explain(e))
        }))
    }

    /// One delta of an `int8.convrot` stack that has a DoRA in it. The row gains of a DoRA are
    /// computed on the CPU from the weight as it is before this delta.
    fn int8_one_by_one(&mut self, d: &LoraDelta<'_>, rounding: MergeRounding) -> Result<(), ExecError> {
        let (rows, cols) = self.adapters.shape();
        let Some(mag) = d.dora_magnitude else {
            let (up, down, rank) =
                pack_single_delta_factors(d, d.effective_scale, rows, cols, self.adapters.name())?;
            if rank == 0 {
                return Ok(());
            }
            let args = self.factors(up, down, rank)?;
            self.ring.start_queued()?;
            return self.launch(&args, rounding);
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
        let mut args = self.factors(upload(up), upload(down), rank)?;
        args.row_gain = Some(self.send(self.at.rows, upload(gains))?);
        self.launch(&args, rounding)
    }

    /// Adds `deltas` in FP32. `cast` is the weight's dtype code, or `None` for FP32 weights.
    fn dense(
        &mut self,
        pass: usize,
        deltas: &[LoraDelta<'_>],
        cast: Option<i32>,
    ) -> Result<(), ExecError> {
        let (rows, cols) = self.adapters.shape();
        let count = (rows * cols) as i64;
        let dora = deltas.iter().any(|d| d.dora_magnitude.is_some());
        let stacked = if dora {
            None
        } else {
            Some(self.adapters.stacked_factors(pass)?)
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
        if self.adapters.encoding() == WeightEncoding::Bf16 {
            self.round_bf16(base, self.adapters.rounding(pass, 0))?;
        } else if let Some(code) = cast {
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
        up: Upload,
        down: Upload,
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
        let gains = self.send(self.at.rows, upload(gains))?;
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
        crate::Error::Unsupported(msg) => ExecError::Unsupported {
            context: context.to_owned(),
            detail: msg,
        },
        err => map_strassen_err(context, requested as u64, err).at(ShortAt::Lora),
    }
}

/// What goes to the card, and how many bytes.
type Upload = (UploadSource, usize);

fn upload(bytes: Vec<u8>) -> Upload {
    let len = bytes.len();
    (UploadSource::bytes(bytes), len)
}

fn put(out: &mut [u8], values: &[f32], scale: f32) {
    for (out, v) in out.chunks_exact_mut(4).zip(values) {
        out.copy_from_slice(&(v * scale).to_le_bytes());
    }
}

impl WeightAdapters {
    /// `up` and `down` of all deltas of a pass side by side, `up` with their scales in it, and their rank together.
    fn stacked_factors(self: &Arc<Self>, pass: usize) -> Result<(Upload, Upload, usize), ExecError> {
        let (rows, cols) = self.shape();
        let mut rank = 0usize;
        for d in &self.passes()[pass] {
            let wrong = if d.out_features != rows || d.in_features != cols {
                format!("shape [{}, {}] != [{rows}, {cols}]", d.out_features, d.in_features)
            } else if !d.strength.is_finite() || !d.lora_scale.is_finite() || !d.effective_scale.is_finite() {
                "has non-finite scale".to_owned()
            } else {
                rank = rank.saturating_add(d.rank);
                continue;
            };
            return Err(ExecError::Backend {
                context: self.name().to_owned(),
                detail: format!("LoRA adapter {:?} {wrong}", d.adapter_name),
            });
        }
        let (a, b) = (Arc::clone(self), Arc::clone(self));
        let up = move |at: usize, out: &mut [u8]| {
            let mut at = at / 4;
            let deltas = &a.passes()[pass];
            let mut left = out;
            while !left.is_empty() {
                let (row, mut col) = (at / rank, at % rank);
                for d in deltas {
                    if col >= d.rank {
                        col -= d.rank;
                        continue;
                    }
                    // Alone, a delta's rows lie one after the other.
                    let run = if d.rank == rank { usize::MAX } else { d.rank - col };
                    let n = run.min(left.len() / 4);
                    let (now, rest) = std::mem::take(&mut left).split_at_mut(n * 4);
                    put(now, &d.up[row * d.rank + col..][..n], d.effective_scale);
                    (left, at) = (rest, at + n);
                    break;
                }
            }
        };
        let down = move |at: usize, out: &mut [u8]| {
            let (mut at, mut left) = (at / 4, out);
            for d in &b.passes()[pass] {
                if at >= d.down.len() {
                    at -= d.down.len();
                    continue;
                }
                let n = (d.down.len() - at).min(left.len() / 4);
                let (now, rest) = std::mem::take(&mut left).split_at_mut(n * 4);
                put(now, &d.down[at..][..n], 1.0);
                (left, at) = (rest, 0);
            }
        };
        let made = |make: Arc<dyn Fn(usize, &mut [u8]) + Send + Sync>, values: usize| {
            (UploadSource::Made(make, 0), values * 4)
        };
        Ok((made(Arc::new(up), rows * rank), made(Arc::new(down), rank * cols), rank))
    }
}

fn pack_single_delta_factors(
    d: &LoraDelta<'_>,
    scale: f32,
    out_features: usize,
    in_features: usize,
    ctx_name: &str,
) -> Result<(Upload, Upload, usize), ExecError> {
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
        return Ok((upload(Vec::new()), upload(Vec::new()), 0));
    }
    let mut up_bytes = vec![0u8; out_features * r * 4];
    for (i, &v) in d.up.iter().enumerate() {
        up_bytes[i * 4..(i + 1) * 4].copy_from_slice(&(v * scale).to_le_bytes());
    }
    let mut down_bytes = vec![0u8; r * in_features * 4];
    for (i, &v) in d.down.iter().enumerate() {
        down_bytes[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
    Ok((upload(up_bytes), upload(down_bytes), r))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet};
    use crate::exec::adapter_cache::{BakedWeightCache, BakedWeightKey};

    /// A piece can begin and end anywhere in the factors.
    #[test]
    fn stacked_factors_are_the_same_however_they_are_cut() {
        let (rows, cols) = (5usize, 4usize);
        let values = |n: usize, from: f32| (0..n).map(|i| from + i as f32).collect::<Vec<_>>();
        let (ranks, strengths) = ([2usize, 3], [0.5_f32, 2.0]);
        let mut set = LoraSet::empty();
        for (i, (&rank, &strength)) in ranks.iter().zip(&strengths).enumerate() {
            let (down, up) = (values(rank * cols, 100.0 * i as f32), values(rows * rank, 1000.0 * (i + 1) as f32));
            let layer = LoraLayerDelta::new("m", cols, rows, rank, rank as f32, down, up, None, LoraFormat::StandardLora).unwrap();
            set = set.with_adapter(LoraAdapter::from_layers(format!("a{i}"), LoraFormat::StandardLora, strength, vec![layer]));
        }
        let key = BakedWeightKey::new(1, 1, "model", "m.weight", 1, [0; 32], WeightEncoding::Fp8, 0);
        let adapters = WeightAdapters::new(key, "m", 0, vec![Arc::new(set)], Arc::new(BakedWeightCache::default())).unwrap();
        let ((up, up_len), (down, down_len), rank) = Arc::new(adapters).stacked_factors(0).unwrap();
        assert_eq!(rank, 5);
        let mut want_up = Vec::new();
        for row in 0..rows {
            for i in 0..2 {
                want_up.extend((0..ranks[i]).map(|r| (1000.0 * (i + 1) as f32 + (row * ranks[i] + r) as f32) * strengths[i]));
            }
        }
        let want_down = [values(8, 0.0), values(12, 100.0)].concat();
        for (source, len, want) in [(up, up_len, want_up), (down, down_len, want_down)] {
            let want: Vec<u8> = want.iter().flat_map(|v| v.to_le_bytes()).collect();
            assert_eq!(len, want.len());
            for from in (0..len).step_by(4) {
                for to in (from + 4..=len).step_by(4) {
                    let mut got = vec![0u8; to - from];
                    source.skip(from).read(&mut got).unwrap();
                    assert!(got == want[from..to], "{from}..{to}");
                }
            }
        }
    }
}
