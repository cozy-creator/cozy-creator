use cozytensors::sha256::Sha256;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::author::host_tensor::HostTensor;
use crate::author::net::{AuthorError, AuthorResult};
use crate::exec::graph::{DType, TensorDesc};
use crate::exec::ulysses::{UlyssesRankConfig, UlyssesRowShardPlan, scatter_rank_shards_f32};

use super::{Request, Tensor};


/// Structured broadcast payload combining small JSON metadata `M`, validated [`HostTensor`]s
/// (preserving exact [`TensorDesc`] shape/dtype/layout), and optional raw byte blobs (e.g. `f64`
/// coordinate tables that have no [`DType`] variant).
#[derive(Debug, Clone)]
pub struct DistributedPlan<M> {
    pub meta: M,
    pub tensors: Vec<HostTensor>,
    pub blobs: Vec<Vec<u8>>,
}

impl<M> DistributedPlan<M> {
    #[inline]
    pub fn new(meta: M) -> Self {
        Self { meta, tensors: Vec::new(), blobs: Vec::new() }
    }

    #[inline]
    pub fn with_tensor(mut self, tensor: HostTensor) -> Self {
        self.tensors.push(tensor);
        self
    }

    #[inline]
    pub fn with_blob(mut self, blob: Vec<u8>) -> Self {
        self.blobs.push(blob);
        self
    }
}

/// Rank-0 preparation outcome in [`Distributed::leader_prepare_then_run`].
#[derive(Debug)]
pub enum LeaderPrep<M, L, Early = ()> {
    /// Broadcast `plan` to all ranks and execute the shared `run` path (`leader_local` stays on
    /// rank 0).
    Proceed { plan: DistributedPlan<M>, leader_local: L },
    /// Short-circuit cleanly (e.g. passthrough upscale): broadcasts a skip sentinel so followers
    /// exit immediately with [`DistributedRun::FollowerDone`]; rank 0 receives
    /// [`DistributedRun::Leader`]`(early)`.
    ShortCircuit(Early),
}

/// Outcome of [`Distributed::leader_prepare_then_run`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DistributedRun<Out> {
    Leader(Out),
    FollowerDone,
}

#[derive(Serialize, Deserialize)]
struct DistributedPlanWireHeader<M> {
    meta: M,
    tensor_descs: Vec<TensorDesc>,
    blob_count: usize,
}

#[derive(Serialize, Deserialize)]
enum LeaderPrepWire<M> {
    Proceed(M),
    ShortCircuit,
    LeaderPaused { next_step: usize, total_steps: usize },
    LeaderFailed(String),
}

#[inline]
fn dist_err(op: &str, detail: impl Into<String>) -> AuthorError {
    AuthorError::InvalidOp { op: format!("Distributed::{op}"), detail: detail.into() }
}

pub(super) fn encode_distributed_plan<M: Serialize>(plan: &DistributedPlan<M>) -> AuthorResult<Vec<u8>> {
    let header = DistributedPlanWireHeader {
        meta: &plan.meta,
        tensor_descs: plan.tensors.iter().map(|t| t.desc().clone()).collect(),
        blob_count: plan.blobs.len(),
    };
    let header_json = serde_json::to_vec(&header)
        .map_err(|e| dist_err("broadcast_plan", format!("serialize plan header: {e}")))?;
    let header_len = u32::try_from(header_json.len())
        .map_err(|_| dist_err("broadcast_plan", format!("plan header {} B > u32::MAX", header_json.len())))?;

    let mut total_len = 4usize.checked_add(header_json.len())
        .ok_or_else(|| dist_err("broadcast_plan", "plan wire length overflow"))?;
    for slice_len in plan.tensors.iter().map(|t| t.bytes().len()).chain(plan.blobs.iter().map(Vec::len)) {
        total_len = total_len.checked_add(8).and_then(|n| n.checked_add(slice_len))
            .ok_or_else(|| dist_err("broadcast_plan", "plan wire length overflow"))?;
    }

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(&header_json);
    for bytes in plan.tensors.iter().map(HostTensor::bytes).chain(plan.blobs.iter().map(Vec::as_slice)) {
        out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(bytes);
    }
    Ok(out)
}

pub(super) fn decode_distributed_plan<M: DeserializeOwned>(raw: &[u8]) -> AuthorResult<DistributedPlan<M>> {
    let take = |pos: &mut usize, len: usize| -> AuthorResult<&[u8]> {
        let end = pos.checked_add(len).filter(|&e| e <= raw.len()).ok_or_else(|| {
            dist_err("broadcast_plan", format!("truncated packet at {} (need {len} B, total {} B)", *pos, raw.len()))
        })?;
        let slice = &raw[*pos..end];
        *pos = end;
        Ok(slice)
    };
    let take_prefixed = |pos: &mut usize| -> AuthorResult<&[u8]> {
        let len_u64 = u64::from_le_bytes(take(pos, 8)?.try_into().expect("8 B len"));
        let len = usize::try_from(len_u64)
            .map_err(|_| dist_err("broadcast_plan", "payload length exceeds usize"))?;
        take(pos, len)
    };

    let mut pos = 0usize;
    let hdr_len = u32::from_le_bytes(take(&mut pos, 4)?.try_into().expect("4 B hdr len")) as usize;
    let header: DistributedPlanWireHeader<M> = serde_json::from_slice(take(&mut pos, hdr_len)?)
        .map_err(|e| dist_err("broadcast_plan", format!("deserialize plan header: {e}")))?;

    let max_items = (raw.len() - pos) / 8;
    if header.tensor_descs.len().checked_add(header.blob_count).is_none_or(|n| n > max_items) {
        return Err(dist_err(
            "broadcast_plan",
            format!(
                "header declares {} tensor(s) + {} blob(s) exceeding remaining {} B",
                header.tensor_descs.len(),
                header.blob_count,
                raw.len() - pos
            ),
        ));
    }

    let mut tensors = Vec::with_capacity(header.tensor_descs.len());
    for desc in header.tensor_descs {
        tensors.push(HostTensor::from_raw(desc, take_prefixed(&mut pos)?.to_vec())?);
    }
    let mut blobs = Vec::with_capacity(header.blob_count);
    for _ in 0..header.blob_count {
        blobs.push(take_prefixed(&mut pos)?.to_vec());
    }
    if pos != raw.len() {
        return Err(dist_err("broadcast_plan", format!("{} unexpected trailing byte(s)", raw.len() - pos)));
    }
    Ok(DistributedPlan { meta: header.meta, tensors, blobs })
}

/// Request-scoped distributed sequence-parallel handle returned by [`Request::distributed`].
#[must_use]
pub struct Distributed<'a, 'r>(pub(super) &'a mut Request<'r>);

impl<'r> Distributed<'_, 'r> {
    /// Active Ulysses distributed rank configuration (`world_size == 1` on single GPU).
    #[inline]
    pub fn rank(&self) -> UlyssesRankConfig {
        self.0.host.borrow().ulysses_rank()
    }

    #[inline]
    pub fn is_distributed(&self) -> bool {
        self.rank().is_distributed()
    }

    #[inline]
    pub fn is_leader(&self) -> bool {
        self.rank().rank == 0
    }

    #[inline]
    pub fn is_follower(&self) -> bool {
        self.is_distributed() && self.rank().rank > 0
    }

    /// Broadcast an opaque host byte packet from rank 0 to all Ulysses ranks.
    pub fn broadcast_bytes(&mut self, rank0_payload: Option<&[u8]>) -> AuthorResult<Vec<u8>> {
        self.0.check_cancelled()?;
        self.0.host.borrow_mut().ulysses_broadcast_bytes(rank0_payload)
    }

    /// Gather ragged host byte slices from all Ulysses ranks onto rank 0.
    pub fn gather_bytes_ragged(
        &mut self,
        local_payload: &[u8],
        rank_byte_counts: &[usize],
    ) -> AuthorResult<Option<Vec<u8>>> {
        self.0.check_cancelled()?;
        self.0.host.borrow_mut().ulysses_gather_bytes_ragged(local_payload, rank_byte_counts)
    }

    /// Gather ragged per-rank `f32` row shards planned by [`UlyssesRowShardPlan`] onto rank 0.
    ///
    /// - Validates plan geometry, checked byte products, and local shard length on every rank and
    ///   confirms cross-rank agreement before advancing to the payload gather collective so a
    ///   single-rank validation failure never deadlocks peer ranks.
    /// - Empty ranks (`plan.local_row_count == 0`) must supply an empty `local_rows` slice and
    ///   transmit `0` bytes.
    /// - Single-GPU (`world_size <= 1`): zero collectives (`Ok(Some(full_rows))`).
    /// - Distributed (`world_size > 1`): `Ok(Some(full_rows))` on rank 0, `Ok(None)` on followers.
    pub fn gather_row_shards_f32(
        &mut self,
        plan: &UlyssesRowShardPlan,
        local_rows: &[f32],
        total_rows: usize,
        cols: usize,
    ) -> AuthorResult<Option<Vec<f32>>> {
        self.0.check_cancelled()?;
        let rank_cfg = self.rank();
        let local_validated: AuthorResult<(Vec<usize>, usize)> = (|| {
            if plan.rank_cfg != rank_cfg {
                return Err(dist_err(
                    "gather_row_shards_f32",
                    format!(
                        "plan rank_cfg {:?} disagrees with active distributed rank {:?}",
                        plan.rank_cfg, rank_cfg
                    ),
                ));
            }
            let (rank_byte_counts, expected_total_bytes) =
                plan.checked_rank_byte_counts(total_rows, cols)?;
            let expected_local_elems = plan.local_row_count.checked_mul(cols).ok_or_else(|| {
                AuthorError::Plan(crate::exec::kernels::PlanError::ArithmeticOverflow {
                    context: "gather_row_shards_f32 local_row_count * cols".into(),
                })
            })?;
            if local_rows.len() != expected_local_elems {
                return Err(dist_err(
                    "gather_row_shards_f32",
                    format!(
                        "rank {} local shard len {} != expected {} ({} rows * {} cols)",
                        rank_cfg.rank,
                        local_rows.len(),
                        expected_local_elems,
                        plan.local_row_count,
                        cols
                    ),
                ));
            }
            Ok((rank_byte_counts, expected_total_bytes))
        })();

        if !rank_cfg.is_distributed() {
            let _ = local_validated?;
            if total_rows == 0 || plan.local_runs.as_slice() == [(0, total_rows)] {
                return Ok(Some(local_rows.to_vec()));
            }
            let mut out = vec![0.0_f32; total_rows * cols];
            let mut cursor = 0usize;
            for &(start, len) in &plan.local_runs {
                let n = len * cols;
                out[start * cols..(start + len) * cols]
                    .copy_from_slice(&local_rows[cursor..cursor + n]);
                cursor += n;
            }
            return Ok(Some(out));
        }

        // All ranks confirm local validity and identical shard geometry before entering the
        // ragged payload collective.
        let mut preflight = [0u8; 33];
        if let Ok((ref rank_byte_counts, expected_total_bytes)) = local_validated {
            preflight[0] = 1;
            let mut h = Sha256::new();
            h.update(b"strassen.ulysses.row_shard_gather/1:");
            h.update(&(plan.global_seq as u64).to_le_bytes());
            h.update(&(total_rows as u64).to_le_bytes());
            h.update(&(cols as u64).to_le_bytes());
            h.update(&(expected_total_bytes as u64).to_le_bytes());
            h.update(&(rank_byte_counts.len() as u64).to_le_bytes());
            for &c in rank_byte_counts {
                h.update(&(c as u64).to_le_bytes());
            }
            for runs in &plan.all_rank_runs {
                h.update(&(runs.len() as u64).to_le_bytes());
                for &(start, len) in runs {
                    h.update(&(start as u64).to_le_bytes());
                    h.update(&(len as u64).to_le_bytes());
                }
            }
            preflight[1..].copy_from_slice(&h.finish());
        }
        let gathered_preflight =
            self.gather_bytes_ragged(&preflight, &vec![preflight.len(); rank_cfg.world_size])?;
        let agreed_byte = if rank_cfg.rank == 0 {
            let raw = gathered_preflight.as_deref().ok_or_else(|| {
                dist_err("gather_row_shards_f32", "rank 0 preflight gather returned None")
            })?;
            let expected_len = rank_cfg.world_size * preflight.len();
            if raw.len() != expected_len {
                return Err(dist_err(
                    "gather_row_shards_f32",
                    format!("preflight gathered {} B != expected {} B", raw.len(), expected_len),
                ));
            }
            let first_digest = &raw[1..preflight.len()];
            let all_ok_and_same = raw
                .chunks_exact(preflight.len())
                .all(|pkt| pkt[0] == 1 && &pkt[1..] == first_digest);
            Some([u8::from(all_ok_and_same)])
        } else {
            None
        };
        let agreed = self.broadcast_bytes(agreed_byte.as_ref().map(|b| b.as_slice()))?;
        if agreed.len() != 1 {
            return Err(dist_err(
                "gather_row_shards_f32",
                format!("preflight agreement broadcast len {} != 1", agreed.len()),
            ));
        }
        let (rank_byte_counts, expected_total_bytes) = match (local_validated, agreed[0] != 0) {
            (Ok(v), true) => v,
            (Err(local_err), _) => return Err(local_err),
            (Ok(_), false) => {
                return Err(dist_err(
                    "gather_row_shards_f32",
                    "peer rank failed row-shard validation or disagreed on shard plan before gather",
                ));
            }
        };

        let mut local_bytes = Vec::with_capacity(rank_byte_counts[rank_cfg.rank]);
        for &f in local_rows {
            local_bytes.extend_from_slice(&f.to_le_bytes());
        }
        let gathered = self.gather_bytes_ragged(&local_bytes, &rank_byte_counts)?;
        if rank_cfg.rank == 0 {
            let raw = gathered.as_deref().ok_or_else(|| {
                dist_err("gather_row_shards_f32", "rank 0 gather_bytes_ragged returned None")
            })?;
            if raw.len() != expected_total_bytes {
                return Err(dist_err(
                    "gather_row_shards_f32",
                    format!(
                        "rank 0 gathered {} B != expected {} B",
                        raw.len(),
                        expected_total_bytes
                    ),
                ));
            }
            let full = scatter_rank_shards_f32(raw, &plan.all_rank_runs, total_rows, cols)?;
            Ok(Some(full))
        } else {
            Ok(None)
        }
    }

    /// Logical AND of a per-rank boolean capability/readiness flag across the gang.
    /// Single-GPU (`world_size <= 1`): returns `local_ready` with zero collectives.
    pub fn all_true(&mut self, local_ready: bool) -> AuthorResult<bool> {
        self.0.check_cancelled()?;
        let rank_cfg = self.rank();
        if !rank_cfg.is_distributed() {
            return Ok(local_ready);
        }
        let gathered = self.gather_bytes_ragged(&[u8::from(local_ready)], &vec![1usize; rank_cfg.world_size])?;
        let agreed = if rank_cfg.rank == 0 {
            let flags = gathered.as_deref()
                .ok_or_else(|| dist_err("all_true", "rank 0 gather returned None"))?;
            if flags.len() != rank_cfg.world_size {
                return Err(dist_err("all_true", format!("gathered {} flag(s) != {}", flags.len(), rank_cfg.world_size)));
            }
            Some([u8::from(flags.iter().all(|&b| b != 0))])
        } else {
            None
        };
        let bcast = self.broadcast_bytes(agreed.as_ref().map(|b| b.as_slice()))?;
        if bcast.len() != 1 {
            return Err(dist_err("all_true", format!("broadcast readiness len {} != 1", bcast.len())));
        }
        Ok(bcast[0] != 0)
    }

    /// Broadcast validated [`HostTensor`]s from rank 0 to all ranks in one collective packet.
    /// Single-GPU (`world_size <= 1`): returns `rank0_tensors` by move with zero copy.
    pub fn broadcast_tensors(&mut self, rank0_tensors: Option<Vec<HostTensor>>) -> AuthorResult<Vec<HostTensor>> {
        self.0.check_cancelled()?;
        let rank_cfg = self.rank();
        if !rank_cfg.is_distributed() {
            return rank0_tensors.ok_or_else(|| dist_err("broadcast_tensors", "rank 0 must supply tensors"));
        }
        let plan = if rank_cfg.rank == 0 {
            let tensors = rank0_tensors.ok_or_else(|| dist_err("broadcast_tensors", "rank 0 must supply tensors"))?;
            Some(DistributedPlan { meta: (), tensors, blobs: Vec::new() })
        } else {
            None
        };
        Ok(self.broadcast_plan(plan)?.tensors)
    }

    /// Broadcast a [`DistributedPlan<M>`] (JSON meta + validated [`HostTensor`]s + raw blobs) in
    /// one single [`Self::broadcast_bytes`] collective.
    /// Single-GPU (`world_size <= 1`): zero serialization and zero copy.
    pub fn broadcast_plan<M: Serialize + DeserializeOwned>(
        &mut self,
        rank0_plan: Option<DistributedPlan<M>>,
    ) -> AuthorResult<DistributedPlan<M>> {
        self.0.check_cancelled()?;
        let rank_cfg = self.rank();
        if !rank_cfg.is_distributed() {
            return rank0_plan.ok_or_else(|| dist_err("broadcast_plan", "rank 0 must supply a plan"));
        }
        if rank_cfg.rank == 0 {
            let plan = rank0_plan.ok_or_else(|| dist_err("broadcast_plan", "rank 0 must supply a plan"))?;
            let encoded = encode_distributed_plan(&plan)?;
            let _ = self.broadcast_bytes(Some(&encoded))?;
            Ok(plan)
        } else {
            decode_distributed_plan(&self.broadcast_bytes(None)?)
        }
    }

    /// Broadcast one on-device [`Tensor<'r>`] from rank 0 to all ranks:
    /// - `world_size == 1`: returns `rank0_tensor` untouched on GPU (`0 B` D2H / `0 B` H2D).
    /// - `world_size > 1`: rank 0 reads back (optionally casting to `wire_dtype`, e.g. `Bf16`),
    ///   broadcasts via [`Self::broadcast_tensors`], and returns its original on-device
    ///   [`Tensor<'r>`] while followers import the received [`HostTensor`] onto their GPU.
    pub async fn broadcast_device_tensor(
        &mut self,
        rank0_tensor: Option<Tensor<'r>>,
        wire_dtype: Option<DType>,
    ) -> AuthorResult<Tensor<'r>> {
        self.0.check_cancelled()?;
        let rank_cfg = self.rank();
        if rank_cfg.rank == 0 || !rank_cfg.is_distributed() {
            let tensor = rank0_tensor
                .ok_or_else(|| dist_err("broadcast_device_tensor", "rank 0 must supply a tensor"))?;
            self.0.check_tensor("Distributed::broadcast_device_tensor", &tensor)?;
            if !rank_cfg.is_distributed() {
                return Ok(tensor);
            }
            let host = self.0.readback(&tensor).await?;
            let wire = match wire_dtype {
                Some(dt) if host.dtype() != dt => {
                    HostTensor::from_f32_as(&host.to_f32()?, host.shape().to_vec(), dt)?
                        .with_layout(host.layout())
                }
                _ => host,
            };
            let _ = self.broadcast_tensors(Some(vec![wire]))?;
            Ok(tensor)
        } else {
            let mut received = self.broadcast_tensors(None)?;
            if received.len() != 1 {
                return Err(dist_err("broadcast_device_tensor", format!("expected 1 tensor, got {}", received.len())));
            }
            self.0.import(received.pop().expect("len == 1")).await
        }
    }

    /// Unified rank-0-prepare -> broadcast -> all-rank-run orchestrator.
    ///
    /// - Only rank 0 invokes `prepare(req)`.
    /// - `LeaderPrep::ShortCircuit(early)` broadcasts a skip tag so followers exit cleanly without
    ///   entering `run`; `AuthorError::Paused` in `prepare` broadcasts `LeaderPaused` so followers
    ///   exit via `finish_paused(&[], next_step, total_steps)` without deadlocking NCCL; other
    ///   non-cancel leader `prepare` failures broadcast `LeaderFailed` so followers exit cleanly
    ///   with `AuthorError::Cancelled` (preserving rank 0's categorized error).
    /// - Cancellation (`AuthorError::Cancelled` / `ExecError::Cancelled` / `Error::Cancelled`)
    ///   propagates immediately with zero trailing NCCL calls.
    pub async fn leader_prepare_then_run<M, L, Out>(
        &mut self,
        prepare: impl AsyncFnOnce(&mut Request<'r>) -> AuthorResult<LeaderPrep<M, L, Out>>,
        run: impl AsyncFnOnce(&mut Request<'r>, DistributedPlan<M>, Option<L>) -> AuthorResult<Out>,
    ) -> AuthorResult<DistributedRun<Out>>
    where
        M: Serialize + DeserializeOwned,
    {
        self.0.check_cancelled()?;
        let rank_cfg = self.rank();
        if !rank_cfg.is_distributed() {
            return match prepare(&mut *self.0).await? {
                LeaderPrep::ShortCircuit(early) => Ok(DistributedRun::Leader(early)),
                LeaderPrep::Proceed { plan, leader_local } => {
                    Ok(DistributedRun::Leader(run(&mut *self.0, plan, Some(leader_local)).await?))
                }
            };
        }
        if rank_cfg.rank == 0 {
            match prepare(&mut *self.0).await {
                Ok(LeaderPrep::Proceed { plan, leader_local }) => {
                    let wire_plan = DistributedPlan {
                        meta: LeaderPrepWire::Proceed(plan.meta),
                        tensors: plan.tensors,
                        blobs: plan.blobs,
                    };
                    let encoded = match encode_distributed_plan(&wire_plan) {
                        Ok(bytes) => bytes,
                        Err(enc_err) => {
                            let _ = self.broadcast_plan(Some(DistributedPlan::new(
                                LeaderPrepWire::<M>::LeaderFailed(enc_err.to_string()),
                            )));
                            return Err(enc_err);
                        }
                    };
                    let _ = self.broadcast_bytes(Some(&encoded))?;
                    let LeaderPrepWire::Proceed(meta) = wire_plan.meta else { unreachable!() };
                    let plan = DistributedPlan { meta, tensors: wire_plan.tensors, blobs: wire_plan.blobs };
                    Ok(DistributedRun::Leader(run(&mut *self.0, plan, Some(leader_local)).await?))
                }
                Ok(LeaderPrep::ShortCircuit(early)) => {
                    let _ = self.broadcast_plan(Some(DistributedPlan::new(LeaderPrepWire::<M>::ShortCircuit)))?;
                    Ok(DistributedRun::Leader(early))
                }
                Err(
                    err @ (AuthorError::Cancelled
                    | AuthorError::Exec(crate::exec::ExecError::Cancelled)
                    | AuthorError::Strassen(crate::Error::Cancelled)),
                ) => Err(err),
                Err(err @ AuthorError::Paused { next_step, total_steps, .. }) => {
                    let _ = self.broadcast_plan(Some(DistributedPlan::new(
                        LeaderPrepWire::<M>::LeaderPaused { next_step, total_steps },
                    )));
                    Err(err)
                }
                Err(err) => {
                    let _ = self.broadcast_plan(Some(DistributedPlan::new(
                        LeaderPrepWire::<M>::LeaderFailed(err.to_string()),
                    )));
                    Err(err)
                }
            }
        } else {
            let received = self.broadcast_plan::<LeaderPrepWire<M>>(None)?;
            match received.meta {
                LeaderPrepWire::ShortCircuit => Ok(DistributedRun::FollowerDone),
                LeaderPrepWire::LeaderPaused { next_step, total_steps } => {
                    self.0.finish_paused(&[], next_step, total_steps)?;
                    Ok(DistributedRun::FollowerDone)
                }
                LeaderPrepWire::LeaderFailed(msg) => {
                    tracing::warn!(
                        rank = rank_cfg.rank,
                        "rank 0 preparation failed; exiting follower: {msg}"
                    );
                    Err(AuthorError::Cancelled)
                }
                LeaderPrepWire::Proceed(meta) => {
                    let plan = DistributedPlan { meta, tensors: received.tensors, blobs: received.blobs };
                    let _ = run(&mut *self.0, plan, None).await?;
                    Ok(DistributedRun::FollowerDone)
                }
            }
        }
    }

    /// Send host bytes directly to `dst_rank` via point-to-point `ncclSend` (chunked `<= 64 MiB`
    /// through reusable device + pinned host staging; zero non-participating rank sync).
    pub fn send_bytes(&mut self, dst_rank: usize, payload: &[u8]) -> AuthorResult<()> {
        self.0.check_cancelled()?;
        self.0.host.borrow_mut().ulysses_send_bytes(dst_rank, payload)
    }

    /// Receive `byte_len` host bytes directly from `src_rank` via point-to-point `ncclRecv`
    /// (chunked `<= 64 MiB` through reusable device + pinned host staging).
    pub fn recv_bytes(&mut self, src_rank: usize, byte_len: usize) -> AuthorResult<Vec<u8>> {
        self.0.check_cancelled()?;
        self.0
            .host
            .borrow_mut()
            .ulysses_recv_bytes(src_rank, byte_len)
    }
}
