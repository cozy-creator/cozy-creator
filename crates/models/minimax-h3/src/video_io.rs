//! MiniMax-H3 Ulysses sequence-parallel row sharding, 5D latent safetensors loading,
//! and streaming MP4 mux verification (`crates/models/minimax-h3/src/video_io.rs`).

#![forbid(unsafe_code)]

use strassen::adapter::SafetensorsArchive;
use strassen::exec::ulysses::UlyssesRankConfig;
use strassen::prelude::*;
use strassen_media::mux::Mp4WriteSummary;
use strassen_model::{ModelError, Result as ModelResult};

/// Normalize `-0.0` to `+0.0` and return exact IEEE-754 binary32 bits for map lookup keys.
#[inline]
pub fn canonical_f32_bits(v: f32) -> u32 {
    if v == 0.0 {
        0.0_f32.to_bits()
    } else {
        v.to_bits()
    }
}

// ============================================================================
// Ulysses Sequence-Parallel Row Sharding, Ragged Gather & Broadcast
// ============================================================================

/// Find contiguous runs `(start_in_modality, len)` of rows whose packed global index falls inside
/// `[lo, hi)`, returning `(runs, total_local_rows)`.
pub fn build_local_row_runs(indices: &[usize], lo: usize, hi: usize) -> (Vec<(usize, usize)>, usize) {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut total = 0usize;
    for (local_i, &packed_idx) in indices.iter().enumerate() {
        if packed_idx >= lo && packed_idx < hi {
            if let Some(last) = runs.last_mut()
                && last.0 + last.1 == local_i
            {
                last.1 += 1;
            } else {
                runs.push((local_i, 1));
            }
            total += 1;
        }
    }
    (runs, total)
}

/// Extract contiguous row runs from row-major `src` (`[_, cols]`).
pub fn gather_row_runs_f32(src: &[f32], runs: &[(usize, usize)], cols: usize) -> Vec<f32> {
    let total_rows: usize = runs.iter().map(|&(_, l)| l).sum();
    let mut out = Vec::with_capacity(total_rows * cols);
    for &(start, len) in runs {
        out.extend_from_slice(&src[start * cols..(start + len) * cols]);
    }
    out
}

/// Scatter ragged little-endian `f32` rank shards gathered on rank 0 back into `[total_rows, cols]`.
pub fn scatter_rank_shards_f32(
    gathered_bytes: &[u8],
    all_runs: &[Vec<(usize, usize)>],
    total_rows: usize,
    cols: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; total_rows * cols];
    let mut cursor = 0usize;
    let chunks = gathered_bytes.as_chunks::<4>().0;
    for runs in all_runs {
        for &(start, len) in runs {
            let n = len * cols;
            let dst = &mut out[start * cols..(start + len) * cols];
            for (d, &b) in dst.iter_mut().zip(&chunks[cursor..cursor + n]) {
                *d = f32::from_le_bytes(b);
            }
            cursor += n;
        }
    }
    out
}

/// Rank-local Ulysses shard plan for one target modality embedded in a globally packed sequence.
#[derive(Debug, Clone)]
pub struct UlyssesRowShardPlan {
    pub rank_cfg: UlyssesRankConfig,
    pub global_seq: usize,
    pub s_r: usize,
    pub local_range: (usize, usize),
    pub pad_len: usize,
    pub local_runs: Vec<(usize, usize)>,
    pub local_row_count: usize,
    pub rank_row_counts: Vec<usize>,
    pub all_rank_runs: Vec<Vec<(usize, usize)>>,
}

impl UlyssesRowShardPlan {
    /// Partition `target_packed_indices` across `rank_cfg.world_size` uniform padded sequence
    /// chunks `s_r = ceil(global_seq / world_size)`.
    pub fn build(
        global_seq: usize,
        rank_cfg: UlyssesRankConfig,
        target_packed_indices: &[usize],
    ) -> Self {
        let ws = rank_cfg.world_size.max(1);
        let rank = rank_cfg.rank;
        let s_r = global_seq.div_ceil(ws);
        let r_start = (rank * s_r).min(global_seq);
        let r_end = ((rank + 1) * s_r).min(global_seq);
        let valid_local = r_end.saturating_sub(r_start);
        let pad_len = s_r.saturating_sub(valid_local);

        let mut all_rank_runs = Vec::with_capacity(ws);
        let mut rank_row_counts = Vec::with_capacity(ws);
        for r in 0..ws {
            let lo = (r * s_r).min(global_seq);
            let hi = ((r + 1) * s_r).min(global_seq);
            let (runs, count) = build_local_row_runs(target_packed_indices, lo, hi);
            all_rank_runs.push(runs);
            rank_row_counts.push(count);
        }
        let local_runs = all_rank_runs[rank].clone();
        let local_row_count = rank_row_counts[rank];

        Self {
            rank_cfg,
            global_seq,
            s_r,
            local_range: (r_start, r_end),
            pad_len,
            local_runs,
            local_row_count,
            rank_row_counts,
            all_rank_runs,
        }
    }

    /// Gather this rank's local rows from the full `[total_rows, cols]` host buffer, returning a
    /// 1-row zero placeholder when `local_row_count == 0` so device state tensors stay non-empty.
    pub fn gather_local_rows_f32(&self, full_rows: &[f32], cols: usize) -> Vec<f32> {
        if self.local_row_count > 0 {
            gather_row_runs_f32(full_rows, &self.local_runs, cols)
        } else {
            vec![0.0_f32; cols]
        }
    }

    /// Gather ragged per-rank F32 shards onto rank 0 (`Ok(Some(full))` on rank 0 or single GPU,
    /// `Ok(None)` on distributed followers).
    pub fn gather_all_f32(
        &self,
        req: &mut Request<'_>,
        local_rows: &[f32],
        total_rows: usize,
        cols: usize,
    ) -> AuthorResult<Option<Vec<f32>>> {
        if !self.rank_cfg.is_distributed() {
            return Ok(Some(local_rows.to_vec()));
        }
        let local_bytes: Vec<u8> = local_rows.iter().flat_map(|f| f.to_le_bytes()).collect();
        let rank_byte_counts: Vec<usize> = self
            .rank_row_counts
            .iter()
            .map(|&c| c * cols * 4)
            .collect();
        let gathered = req
            .distributed()
            .gather_bytes_ragged(&local_bytes, &rank_byte_counts)?;
        if self.rank_cfg.rank == 0 {
            Ok(Some(scatter_rank_shards_f32(
                gathered.as_deref().unwrap_or(&[]),
                &self.all_rank_runs,
                total_rows,
                cols,
            )))
        } else {
            Ok(None)
        }
    }
}

/// Read a device [`Tensor`] back to host raw BF16 little-endian bytes (converting from FP32/FP16
/// only when needed), suitable for compact Ulysses rank-0 conditioning broadcast.
pub async fn readback_tensor_bf16_bytes<'r>(
    req: &mut Request<'r>,
    tensor: &Tensor<'r>,
) -> AuthorResult<Vec<u8>> {
    let host = req.readback(tensor).await?;
    if host.dtype() == DType::Bf16 {
        Ok(host.bytes().to_vec())
    } else {
        let f32s = host.to_f32()?;
        Ok(HostTensor::from_f32_as(&f32s, host.shape().to_vec(), DType::Bf16)?
            .bytes()
            .to_vec())
    }
}

// ============================================================================
// Safetensors 5D Video Latent Loader
// ============================================================================

/// Parse a 5D `[1, expected_channels, T, H, W]` video latent tensor (plus optional
/// `__metadata__.text` prompt string) from raw `.safetensors` bytes using Strassen's hardened
/// [`SafetensorsArchive`] parser.
pub fn load_safetensors_5d_latents_f32(
    bytes: &[u8],
    tensor_key: &str,
    expected_channels: usize,
) -> ModelResult<([usize; 5], Vec<f32>, Option<String>)> {
    let archive = SafetensorsArchive::from_bytes(bytes)
        .map_err(|e| ModelError::InvalidInput(format!("invalid latents safetensors: {e}")))?;
    let text_meta = archive
        .metadata_str("text")
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());
    let (raw_shape, vals) = archive.read_f32(tensor_key).map_err(|e| {
        ModelError::InvalidInput(format!(
            "failed to read `{tensor_key}` from safetensors: {e}"
        ))
    })?;
    let shape: [usize; 5] = raw_shape.try_into().map_err(|_| {
        ModelError::InvalidInput(format!(
            "expected 5D [1, {expected_channels}, T, H, W] `{tensor_key}` tensor, got rank {}",
            raw_shape.len()
        ))
    })?;
    if shape[0] != 1
        || shape[1] != expected_channels
        || shape[2] == 0
        || shape[3] == 0
        || shape[4] == 0
    {
        return Err(ModelError::InvalidInput(format!(
            "unexpected `{tensor_key}` shape {shape:?} (expected [1, {expected_channels}, T>0, H>0, W>0])"
        )));
    }
    Ok((shape, vals, text_meta))
}

// ============================================================================
// Streaming Video Decode, MP4 OOM Recovery & Batched Host Tile Stitching
// ============================================================================

/// Verify an [`Mp4WriteSummary`] wrote the exact expected frame count and audio track presence.
pub fn verify_mp4_mux_summary(
    summary: &Mp4WriteSummary,
    expected_frames: usize,
    expect_audio: bool,
    op: &str,
) -> AuthorResult<()> {
    if expected_frames == 0
        || summary.frames_written != expected_frames
        || summary.has_audio != expect_audio
        || (expect_audio && summary.audio_samples_written == 0)
    {
        return Err(AuthorError::InvalidOp {
            op: op.to_owned(),
            detail: format!(
                "incomplete MP4 mux: wrote {}/{} frames and {} audio samples (audio expected: {expect_audio})",
                summary.frames_written, expected_frames, summary.audio_samples_written
            ),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ulysses_row_shard_plan_ragged_degrees_and_5d_safetensors_roundtrip() {
        let global_seq = 137usize;
        let indices: Vec<usize> = (19..112).collect();
        let cols = 4usize;
        let orig: Vec<f32> = (0..indices.len() * cols)
            .map(|i| (i as f32) * 0.25 - 3.0)
            .collect();

        for ws in [1usize, 2, 4, 7, 8] {
            let mut gathered = Vec::new();
            let mut all_runs = Vec::new();
            for rank in 0..ws {
                let rc = UlyssesRankConfig::new(rank, ws).unwrap();
                let plan = UlyssesRowShardPlan::build(global_seq, rc, &indices);
                let local = if plan.local_row_count > 0 {
                    plan.gather_local_rows_f32(&orig, cols)
                } else {
                    Vec::new()
                };
                assert_eq!(local.len(), plan.rank_row_counts[rank] * cols);
                gathered.extend(local.iter().flat_map(|f| f.to_le_bytes()));
                if rank == 0 {
                    all_runs = plan.all_rank_runs.clone();
                }
            }
            let re = scatter_rank_shards_f32(&gathered, &all_runs, indices.len(), cols);
            assert_eq!(re, orig, "ws={ws} ragged scatter mismatch");
        }

        let vals = vec![1.5_f32, -2.0, 0.25, 3.75];
        let raw_data: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let hdr = serde_json::json!({
            "__metadata__": { "text": "  cinematic twilight  " },
            "latents": {
                "dtype": "F32",
                "shape": [1, 2, 2, 1, 1],
                "data_offsets": [0, raw_data.len()]
            }
        })
        .to_string();
        let mut blob = Vec::new();
        blob.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        blob.extend_from_slice(hdr.as_bytes());
        blob.extend_from_slice(&raw_data);

        let (shape, got, text) = load_safetensors_5d_latents_f32(&blob, "latents", 2).unwrap();
        assert_eq!(shape, [1, 2, 2, 1, 1]);
        assert_eq!(got, vals);
        assert_eq!(text.as_deref(), Some("cinematic twilight"));
        assert!(load_safetensors_5d_latents_f32(&blob, "latents", 3).is_err());
    }
}
