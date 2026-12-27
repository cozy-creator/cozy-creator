//! `COZYSC01` fail-closed step-boundary pause/resume checkpoint codec (`cr-497`, `cr-659`) and
//! live multi-GPU Ulysses broadcast packet (`DistributedPlan<H3DenoiseHeader>`) for MiniMax-H3.

use std::convert::Infallible;

use serde::{Deserialize, Serialize};
use strassen::prelude::*;
use strassen_media::splice::SpliceAt;
use strassen_model::step_checkpoint::expect_tensor;
use strassen_model::{StepCheckpointReader, StepCheckpointWriter, TensorDtypeCheck};

use super::invalid_op;
use crate::continuation::Rational;
use crate::plugin_video_req::MinimaxH3Request;
use crate::ref2va::Ref2VaPackedPlan;
use crate::runner::StepSeries;
use crate::{
    H3_AUDIO_CHANNELS, H3_MODALITY_NUM, H3_VAE_SPATIAL_COMPRESSION, H3DualSchedule,
    MinimaxH3Config, audio_latent_num_frames, video_latent_num_frames,
};

/// Canonical `COZYSC01` checkpoint kind for MiniMax-H3 video step-boundary pause/resume.
pub(super) const H3_VIDEO_CHECKPOINT_KIND: &str = "minimax-h3-video";

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct H3PostDenoiseMeta {
    #[serde(default)]
    pub(super) effective_num_frames: u32,
    #[serde(default)]
    pub(super) deliver_start_frame: usize,
    #[serde(default)]
    pub(super) deliver_end_frame: usize,
    #[serde(default)]
    pub(super) carried_frames: u32,
    #[serde(default)]
    pub(super) carried_audio: bool,
    /// Exact rational entry offset (`context.audio_offset ∈ [-1/3, +1/3]` ticks) carried in from
    /// the predecessor `AVContext`, persisted across step-boundary pause/resume (`cr-710`).
    #[serde(default)]
    pub(super) entry_audio_offset: Rational,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) splice: Option<SpliceAt>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) retake_warnings: Vec<String>,
}

/// Live multi-GPU Ulysses rank-0 -> follower broadcast header (`DistributedPlan<H3DenoiseHeader>`).
/// Intentionally omits `post_meta`, which only rank 0 uses for Stage 6/7 delivery.
#[derive(Serialize, Deserialize)]
pub(super) struct H3DenoiseHeader {
    plan_hdr: Ref2VaPackedPlan,
    schedule: H3DualSchedule,
    #[serde(default)]
    start_step: usize,
}

/// Typed `COZYSC01` envelope metadata for MiniMax-H3 video pause/resume (`cr-497`, `cr-659`).
#[derive(Serialize, Deserialize)]
pub(super) struct H3VideoResumeMeta {
    pub(super) plan_hdr: Ref2VaPackedPlan,
    pub(super) schedule: H3DualSchedule,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) post_meta: Option<H3PostDenoiseMeta>,
}

/// Validated, unpacked `COZYSC01` step-boundary resume state ready for `leader_prepare_then_run`.
pub(super) struct H3UnpackedStepCheckpoint {
    pub(super) plan: Ref2VaPackedPlan,
    pub(super) schedule: H3DualSchedule,
    pub(super) text_hidden: Option<HostTensor>,
    pub(super) next_step: usize,
    pub(super) post_meta: Option<H3PostDenoiseMeta>,
}

pub(super) fn pack_h3_denoise_plan(
    mut plan: Ref2VaPackedPlan,
    schedule: H3DualSchedule,
    start_step: usize,
    resumed_hs_bf16: Option<HostTensor>,
) -> AuthorResult<DistributedPlan<H3DenoiseHeader>> {
    let v_lat = std::mem::take(&mut plan.video_latents);
    let a_lat = std::mem::take(&mut plan.audio_latents);
    let pos_bytes: Vec<u8> = std::mem::take(&mut plan.position_ids)
        .into_iter()
        .flatten()
        .flat_map(f64::to_le_bytes)
        .collect();
    let mut dplan = DistributedPlan::new(H3DenoiseHeader {
        plan_hdr: plan,
        schedule,
        start_step,
    })
    .with_tensor(HostTensor::from_f32(&v_lat, [v_lat.len()])?)
    .with_tensor(HostTensor::from_f32(&a_lat, [a_lat.len()])?)
    .with_blob(pos_bytes);
    if let Some(hs) = resumed_hs_bf16 {
        dplan = dplan.with_tensor(hs);
    }
    Ok(dplan)
}

pub(super) fn unpack_h3_denoise_plan(
    dplan: DistributedPlan<H3DenoiseHeader>,
) -> AuthorResult<(Ref2VaPackedPlan, H3DualSchedule, usize, Option<HostTensor>)> {
    let mut ts = dplan.tensors.into_iter();
    let v_ht = ts.next().ok_or_else(|| invalid_op("unpack_h3_denoise_plan", "missing video_latents"))?;
    let a_ht = ts.next().ok_or_else(|| invalid_op("unpack_h3_denoise_plan", "missing audio_latents"))?;
    let resumed_hs = ts.next();
    if ts.next().is_some() {
        return Err(invalid_op("unpack_h3_denoise_plan", "unexpected extra tensors in H3 denoise plan"));
    }
    if dplan.blobs.len() != 1 {
        return Err(invalid_op(
            "unpack_h3_denoise_plan",
            format!("expected 1 position_ids blob, got {}", dplan.blobs.len()),
        ));
    }
    let pos_blob = &dplan.blobs[0];
    if !pos_blob.len().is_multiple_of(24) {
        return Err(invalid_op(
            "unpack_h3_denoise_plan",
            format!("position_ids {} B not multiple of 24", pos_blob.len()),
        ));
    }
    let mut plan = dplan.meta.plan_hdr;
    plan.video_latents = v_ht.to_f32()?;
    plan.audio_latents = a_ht.to_f32()?;
    plan.position_ids = pos_blob
        .chunks_exact(24)
        .map(|c| [
            f64::from_le_bytes(c[0..8].try_into().unwrap()),
            f64::from_le_bytes(c[8..16].try_into().unwrap()),
            f64::from_le_bytes(c[16..24].try_into().unwrap()),
        ])
        .collect();
    Ok((plan, dplan.meta.schedule, dplan.meta.start_step, resumed_hs))
}

#[allow(clippy::too_many_arguments)]
fn build_h3_step_checkpoint_writer(
    plan: &Ref2VaPackedPlan,
    schedule: &H3DualSchedule,
    text_hidden: Option<HostTensor>,
    text_dim: usize,
    next_step: usize,
    total_steps: usize,
    post_meta: Option<H3PostDenoiseMeta>,
) -> AuthorResult<StepCheckpointWriter<H3VideoResumeMeta>> {
    let op = "minimax-h3-video::pack_step_checkpoint";
    if total_steps < schedule.num_evaluations() {
        return Err(invalid_op(
            op,
            format!(
                "checkpoint total_steps ({total_steps}) < schedule evaluations ({})",
                schedule.num_evaluations()
            ),
        ));
    }
    let mut plan_hdr = plan.clone();
    let v_lat = std::mem::take(&mut plan_hdr.video_latents);
    let a_lat = std::mem::take(&mut plan_hdr.audio_latents);
    let pos_ids = std::mem::take(&mut plan_hdr.position_ids);

    let v_rows = plan_hdr.video_indices.len();
    let v_dim = plan_hdr.video_patch_dim;
    let a_rows = plan_hdr.audio_indices.len();
    let a_dim = plan_hdr.audio_in_channels;
    let t_rows = plan_hdr.text_indices.len();
    let total_tokens = plan_hdr.total_tokens();

    if v_rows == 0 {
        return Err(AuthorError::InvalidShape {
            op: op.into(),
            detail: "checkpoint video_indices must be non-empty".into(),
        });
    }
    if pos_ids.len() != total_tokens {
        return Err(AuthorError::InvalidShape {
            op: op.into(),
            detail: format!("position_ids len ({}) != total_tokens ({total_tokens})", pos_ids.len()),
        });
    }

    let video_ht = HostTensor::from_f32(&v_lat, [v_rows, v_dim])?;
    let audio_ht = if a_rows > 0 {
        Some(HostTensor::from_f32(&a_lat, [a_rows, a_dim])?)
    } else {
        if !a_lat.is_empty() {
            return Err(AuthorError::InvalidShape {
                op: op.into(),
                detail: format!("non-empty audio_latents ({}) with empty audio_indices", a_lat.len()),
            });
        }
        None
    };
    let text_ht = match (t_rows > 0, text_hidden) {
        (true, Some(ht)) => {
            expect_tensor(
                &ht,
                &[t_rows, text_dim],
                TensorDtypeCheck::Exact(DType::Bf16),
                op,
                "text_hidden",
            )?;
            Some(ht)
        }
        (true, None) => {
            return Err(invalid_op(op, format!("missing text_hidden for {t_rows} text rows")));
        }
        (false, Some(_)) => {
            return Err(invalid_op(op, "unexpected text_hidden when text_indices is empty"));
        }
        (false, None) => None,
    };

    let mut w = StepCheckpointWriter::new(
        H3_VIDEO_CHECKPOINT_KIND,
        next_step,
        total_steps,
        H3VideoResumeMeta {
            plan_hdr,
            schedule: schedule.clone(),
            post_meta,
        },
    );
    w.push_host_tensor("video_latents", video_ht)?;
    w.push_opt_host_tensor("audio_latents", audio_ht)?;
    w.push_f64_triples("position_ids", &pos_ids)?;
    w.push_opt_host_tensor("text_hidden", text_ht)?;
    Ok(w)
}

/// Pack and atomically commit a `COZYSC01` MiniMax-H3 video step checkpoint via
/// [`StepCheckpointWriter::finish_paused`].
#[allow(clippy::too_many_arguments)]
pub(super) fn finish_h3_step_paused(
    req: &mut Request<'_>,
    plan: &Ref2VaPackedPlan,
    schedule: &H3DualSchedule,
    text_hidden: Option<HostTensor>,
    text_dim: usize,
    next_step: usize,
    total_steps: usize,
    post_meta: Option<H3PostDenoiseMeta>,
) -> AuthorResult<Infallible> {
    build_h3_step_checkpoint_writer(
        plan,
        schedule,
        text_hidden,
        text_dim,
        next_step,
        total_steps,
        post_meta,
    )?
    .finish_paused(req)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn pack_h3_step_checkpoint(
    plan: &Ref2VaPackedPlan,
    schedule: &H3DualSchedule,
    text_hidden: Option<HostTensor>,
    text_dim: usize,
    next_step: usize,
    total_steps: usize,
    post_meta: Option<H3PostDenoiseMeta>,
) -> AuthorResult<Vec<u8>> {
    build_h3_step_checkpoint_writer(
        plan,
        schedule,
        text_hidden,
        text_dim,
        next_step,
        total_steps,
        post_meta,
    )?
    .finish()
}

/// The step a run of `all` steps was paused before, counted over all its videos.
pub(super) fn paused_before_step(raw: &[u8], all: usize) -> AuthorResult<usize> {
    Ok(StepCheckpointReader::<H3VideoResumeMeta>::open(raw, H3_VIDEO_CHECKPOINT_KIND, all)?.next_step)
}

/// Fail-closed decode and pre-allocation validation of a `COZYSC01` MiniMax-H3 video step
/// checkpoint against `cfg` and `eff_req` BEFORE any tensor extraction or GPU import (`cr-497`).
///
/// Legacy unframed `BinaryPacketWriter` blobs fail closed inside [`StepCheckpointReader::open`]
/// with `Err(AuthorError::InvalidOp { .. })` — callers must NEVER silently restart fresh.
pub(super) fn unpack_h3_step_checkpoint(
    raw: &[u8],
    cfg: &MinimaxH3Config,
    eff_req: &MinimaxH3Request,
    series: StepSeries,
) -> AuthorResult<H3UnpackedStepCheckpoint> {
    let op = "minimax-h3-video::unpack_step_checkpoint";
    let expected_sched = H3DualSchedule::build(eff_req.steps, eff_req.turbo)
        .map_err(|e| invalid_op(op, e))?;
    let expected_steps = expected_sched.num_evaluations();

    let mut reader = StepCheckpointReader::<H3VideoResumeMeta>::open(
        raw,
        H3_VIDEO_CHECKPOINT_KIND,
        series.all(expected_steps),
    )?;

    // Validate all schedule, geometry, index, and delivery invariants BEFORE taking any payload.
    {
        let meta = &reader.meta;
        let sched = &meta.schedule;
        let plan = &meta.plan_hdr;

        if sched.num_evaluations() != expected_steps
            || sched.video.num_evaluations() != expected_steps
            || sched.audio.num_evaluations() != expected_steps
            || sched.video.sigmas.len() != expected_steps + 1
            || sched.audio.sigmas.len() != expected_steps + 1
            || !sched.video.shift.is_finite()
            || sched.video.shift <= 0.0
            || !sched.audio.shift.is_finite()
            || sched.audio.shift <= 0.0
            || !sched.video.sigmas.iter().all(|v| v.is_finite())
            || !sched.video.timesteps.iter().all(|v| v.is_finite())
            || !sched.audio.sigmas.iter().all(|v| v.is_finite())
            || !sched.audio.timesteps.iter().all(|v| v.is_finite())
        {
            return Err(invalid_op(
                op,
                format!(
                    "checkpoint schedule invalid or evaluations {} != expected {expected_steps}",
                    sched.num_evaluations()
                ),
            ));
        }
        if sched.turbo != eff_req.turbo {
            return Err(invalid_op(
                op,
                format!("checkpoint schedule turbo={} != request turbo={}", sched.turbo, eff_req.turbo),
            ));
        }
        if series != StepSeries::ALONE && plan.num_frames != eff_req.num_frames {
            return Err(invalid_op(op, format!("checkpoint of a video of {} frames != this one of {}", plan.num_frames, eff_req.num_frames)));
        }
        if plan.width != eff_req.width || plan.height != eff_req.height {
            return Err(AuthorError::InvalidShape {
                op: op.into(),
                detail: format!(
                    "checkpoint canvas {}x{} != request {}x{}",
                    plan.width, plan.height, eff_req.width, eff_req.height
                ),
            });
        }
        let expected_v_dim = cfg.video_patch_dim() as usize;
        let expected_a_dim = cfg.audio_in_channels as usize;
        let expected_patch = [
            cfg.patch_size[0] as u32,
            cfg.patch_size[1] as u32,
            cfg.patch_size[2] as u32,
        ];
        if plan.video_patch_dim != expected_v_dim
            || plan.audio_in_channels != expected_a_dim
            || plan.patch_size != expected_patch
        {
            return Err(AuthorError::InvalidShape {
                op: op.into(),
                detail: format!(
                    "checkpoint channel/patch dims ({}, {}, {:?}) != model ({expected_v_dim}, {expected_a_dim}, {expected_patch:?})",
                    plan.video_patch_dim, plan.audio_in_channels, plan.patch_size
                ),
            });
        }
        if !plan.video_latents.is_empty()
            || !plan.audio_latents.is_empty()
            || !plan.position_ids.is_empty()
        {
            return Err(invalid_op(
                op,
                "checkpoint plan_hdr must keep inline video_latents/audio_latents/position_ids empty",
            ));
        }
        let total_tokens = plan.total_tokens();
        let sum_tokens = plan
            .text_indices
            .len()
            .checked_add(plan.video_indices.len())
            .and_then(|n| n.checked_add(plan.audio_indices.len()));
        if total_tokens == 0 || plan.video_indices.is_empty() || sum_tokens != Some(total_tokens) {
            return Err(AuthorError::InvalidShape {
                op: op.into(),
                detail: format!(
                    "checkpoint token count mismatch: total_tokens={total_tokens}, text={} video={} audio={}",
                    plan.text_indices.len(),
                    plan.video_indices.len(),
                    plan.audio_indices.len()
                ),
            });
        }
        if plan.token_tags.iter().any(|&t| u64::from(t) >= H3_MODALITY_NUM) {
            return Err(invalid_op(
                op,
                format!("checkpoint token_tags contains modality tag >= {H3_MODALITY_NUM}"),
            ));
        }
        if plan.num_condition_video_rows > plan.video_indices.len()
            || plan.num_condition_audio_rows > plan.audio_indices.len()
        {
            return Err(AuthorError::InvalidShape {
                op: op.into(),
                detail: format!(
                    "checkpoint condition rows ({}/{}) exceed total ({}/{})",
                    plan.num_condition_video_rows,
                    plan.num_condition_audio_rows,
                    plan.video_indices.len(),
                    plan.audio_indices.len()
                ),
            });
        }
        let unprotected_cond_video = plan
            .carried_video_rows
            .checked_add(plan.guide_video_rows)
            .and_then(|n| n.checked_add(plan.ref_video_rows));
        if unprotected_cond_video.is_none_or(|n| n > plan.num_condition_video_rows) {
            return Err(AuthorError::InvalidShape {
                op: op.into(),
                detail: format!(
                    "checkpoint unprotected condition video rows ({}+{}+{}) exceed num_condition_video_rows ({})",
                    plan.carried_video_rows,
                    plan.guide_video_rows,
                    plan.ref_video_rows,
                    plan.num_condition_video_rows
                ),
            });
        }
        let mut seen = vec![false; total_tokens];
        for &idx in plan
            .text_indices
            .iter()
            .chain(plan.video_indices.iter())
            .chain(plan.audio_indices.iter())
        {
            if idx >= total_tokens || seen[idx] {
                return Err(AuthorError::InvalidShape {
                    op: op.into(),
                    detail: format!(
                        "checkpoint packed index {idx} out of bounds or duplicated for total_tokens={total_tokens}"
                    ),
                });
            }
            seen[idx] = true;
        }
        if plan.row_timestep_plan.len() != expected_steps {
            return Err(AuthorError::InvalidShape {
                op: op.into(),
                detail: format!(
                    "checkpoint row_timestep_plan len ({}) != expected {expected_steps}",
                    plan.row_timestep_plan.len()
                ),
            });
        }
        for (s_idx, sp) in plan.row_timestep_plan.iter().enumerate() {
            if sp.unique_timesteps.is_empty()
                || sp.timestep_indices.len() != total_tokens
                || !sp.unique_timesteps.iter().all(|v| v.is_finite())
                || sp.timestep_indices.iter().any(|&ti| ti >= sp.unique_timesteps.len())
            {
                return Err(AuthorError::InvalidShape {
                    op: op.into(),
                    detail: format!(
                        "checkpoint row_timestep_plan[{s_idx}] invalid for total_tokens={total_tokens}"
                    ),
                });
            }
        }
        let f_lat = video_latent_num_frames(plan.num_frames)
            .map_err(|e| AuthorError::InvalidShape { op: op.into(), detail: e.to_string() })?;
        let exp_lat_h = eff_req.height / H3_VAE_SPATIAL_COMPRESSION;
        let exp_lat_w = eff_req.width / H3_VAE_SPATIAL_COMPRESSION;
        if plan.num_latent_frames != f_lat
            || plan.latent_height != exp_lat_h
            || plan.latent_width != exp_lat_w
        {
            return Err(AuthorError::InvalidShape {
                op: op.into(),
                detail: format!(
                    "checkpoint latent geometry ({}x{}x{}) != expected ({f_lat}x{exp_lat_h}x{exp_lat_w})",
                    plan.num_latent_frames, plan.latent_height, plan.latent_width
                ),
            });
        }
        let exp_target_v_rows = (f_lat as usize)
            .checked_mul((exp_lat_h / expected_patch[1]) as usize)
            .and_then(|n| n.checked_mul((exp_lat_w / expected_patch[2]) as usize));
        if exp_target_v_rows != Some(plan.target_video_rows()) {
            return Err(AuthorError::InvalidShape {
                op: op.into(),
                detail: format!(
                    "checkpoint target_video_rows {} != expected {exp_target_v_rows:?}",
                    plan.target_video_rows()
                ),
            });
        }
        let exp_audio_latents = if eff_req.generate_audio {
            audio_latent_num_frames(plan.num_frames) as usize
        } else {
            0
        };
        let exp_target_a_rows = exp_audio_latents.checked_mul(H3_AUDIO_CHANNELS as usize);
        if plan.num_audio_latents != exp_audio_latents
            || exp_target_a_rows != Some(plan.target_audio_rows())
        {
            return Err(AuthorError::InvalidShape {
                op: op.into(),
                detail: format!(
                    "checkpoint audio geometry (num_audio_latents={}, target_audio_rows={}) != expected ({exp_audio_latents}, {exp_target_a_rows:?}) (generate_audio={})",
                    plan.num_audio_latents,
                    plan.target_audio_rows(),
                    eff_req.generate_audio
                ),
            });
        }
        if let Some(ref pm) = meta.post_meta {
            let third = Rational::from_ratio_const(1, 3);
            if !pm.entry_audio_offset.is_on_bounded_grid(3, third) {
                return Err(invalid_op(
                    op,
                    format!(
                        "checkpoint post_meta entry_audio_offset ({}) is off the frame/tick grid",
                        pm.entry_audio_offset
                    ),
                ));
            }
            if pm.effective_num_frames == 0
                || pm.effective_num_frames != plan.num_frames
                || pm.deliver_start_frame >= pm.deliver_end_frame
                || pm.deliver_end_frame > pm.effective_num_frames as usize
            {
                return Err(AuthorError::InvalidShape {
                    op: op.into(),
                    detail: format!(
                        "checkpoint post_meta frame range [{}..{}) invalid for effective_num_frames={} (plan.num_frames={})",
                        pm.deliver_start_frame,
                        pm.deliver_end_frame,
                        pm.effective_num_frames,
                        plan.num_frames
                    ),
                });
            }
        }
    }

    let v_rows = reader.meta.plan_hdr.video_indices.len();
    let v_dim = reader.meta.plan_hdr.video_patch_dim;
    let a_rows = reader.meta.plan_hdr.audio_indices.len();
    let a_dim = reader.meta.plan_hdr.audio_in_channels;
    let t_rows = reader.meta.plan_hdr.text_indices.len();
    let total_tokens = reader.meta.plan_hdr.total_tokens();
    let text_dim = cfg.text_dim as usize;

    let video_ht = reader.take_host_tensor(
        "video_latents",
        &[v_rows, v_dim],
        TensorDtypeCheck::Exact(DType::F32),
    )?;
    let audio_ht = reader.take_opt_host_tensor(
        "audio_latents",
        &[a_rows, a_dim],
        TensorDtypeCheck::Exact(DType::F32),
        a_rows > 0,
    )?;
    if a_rows > 0 && audio_ht.is_none() {
        return Err(invalid_op(op, "missing required checkpoint tensor \"audio_latents\""));
    }
    let position_ids = reader.take_f64_triples("position_ids", total_tokens)?;
    let text_hidden = reader.take_opt_host_tensor(
        "text_hidden",
        &[t_rows, text_dim],
        TensorDtypeCheck::Exact(DType::Bf16),
        t_rows > 0,
    )?;
    if t_rows > 0 && text_hidden.is_none() {
        return Err(invalid_op(op, "missing required checkpoint tensor \"text_hidden\""));
    }

    let next_step = reader.next_step.checked_sub(series.before).filter(|step| (1..=expected_steps).contains(step))
        .ok_or_else(|| invalid_op(op, format!("paused before step {}, which isn't this video's", reader.next_step)))?;
    let meta = reader.finish()?;
    let mut plan = meta.plan_hdr;
    plan.video_latents = video_ht.to_f32()?;
    plan.audio_latents = match audio_ht {
        Some(ht) => ht.to_f32()?,
        None => Vec::new(),
    };
    plan.position_ids = position_ids;

    Ok(H3UnpackedStepCheckpoint {
        plan,
        schedule: meta.schedule,
        text_hidden,
        next_step,
        post_meta: meta.post_meta,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Condvar, Mutex};

    use cozy_model_catalog::models::minimax_h3::GenerateInput;
    use cozy_plugin_spec::ModelInputs as _;
    use serde_json::json;
    use strassen::author::facade::{SessionRequestHost, UlyssesTransport, with_request};
    use strassen::author::{AuthorSession, MemoryWeightResolver, OperationId, RequestSpec};
    use strassen::exec::HardwareBudget;
    use strassen::exec::ulysses::UlyssesRankConfig;
    use strassen_model::step_checkpoint::{STEP_CHECKPOINT_FORMAT_VERSION, STEP_CHECKPOINT_MAGIC};

    use super::*;
    use super::super::orbit_turn_to_go_on_in;
    use crate::plugin_video_req::{MinimaxH3PreparedRequest, OrbitTurn, prepare_generate_request};
    use crate::ref2va::RefLayoutEntry;
    use crate::H3_TEXT_TAG;

    /// What a run's two ranks are told of the turn to go on in, `checkpoint` being the first one's.
    fn turns_of_two_ranks(checkpoint: Option<Vec<u8>>) -> [Option<OrbitTurn>; 2] {
        struct FromTheFirst(UlyssesRankConfig, Arc<(Mutex<Option<Vec<u8>>>, Condvar)>);
        impl UlyssesTransport for FromTheFirst {
            fn ulysses_rank(&self) -> UlyssesRankConfig {
                self.0
            }
            fn ulysses_broadcast_bytes(&mut self, said: Option<&[u8]>) -> AuthorResult<Vec<u8>> {
                let (slot, came) = &*self.1;
                assert_eq!(said.is_some(), self.0.rank == 0);
                if let Some(said) = said {
                    *slot.lock().unwrap() = Some(said.to_vec());
                    came.notify_all();
                }
                Ok(came.wait_while(slot.lock().unwrap(), |said| said.is_none()).unwrap().clone().unwrap())
            }
            fn ulysses_gather_bytes_ragged(&mut self, _: &[u8], _: &[usize]) -> AuthorResult<Option<Vec<u8>>> {
                unreachable!()
            }
            fn ulysses_send_bytes(&mut self, _: usize, _: &[u8]) -> AuthorResult<()> {
                unreachable!()
            }
            fn ulysses_recv_bytes(&mut self, _: usize, _: usize) -> AuthorResult<Vec<u8>> {
                unreachable!()
            }
        }
        let said = Arc::new((Mutex::new(None), Condvar::new()));
        let rank = |rank: usize, checkpoint: Option<Vec<u8>>| {
            let resolver = MemoryWeightResolver::new();
            let spec = RequestSpec::new(rank as u64, OperationId::new("test", "orbit"), HardwareBudget {
                usable_vram_bytes: 1 << 30, vram_cap_bytes: None, pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0,
            });
            let mut session = AuthorSession::new(strassen::Engine::cpu(strassen::SmArch::Sm89), spec);
            let mut host = SessionRequestHost::new(&mut session)
                .with_resolver(&resolver)
                .with_ulysses_transport(FromTheFirst(UlyssesRankConfig { rank, world_size: 2 }, Arc::clone(&said)));
            if let Some(checkpoint) = checkpoint {
                host = host.with_resume_checkpoint(checkpoint);
            }
            with_request(&mut host, |req| orbit_turn_to_go_on_in(req, true).unwrap())
        };
        std::thread::scope(|threads| {
            let second = threads.spawn(|| rank(1, None));
            [rank(0, checkpoint), second.join().unwrap()]
        })
    }

    fn test_cfg() -> MinimaxH3Config {
        MinimaxH3Config {
            text_dim: 4,
            ..MinimaxH3Config::fl2va()
        }
    }

    fn test_req(width: u32, height: u32, steps: usize, turbo: bool, generate_audio: bool) -> MinimaxH3Request {
        let input = GenerateInput::from_wire_value(json!({
            "prompt": { "text": "A steam train crossing a mountain bridge." },
            "turbo": turbo,
        }))
        .unwrap();
        let Ok(MinimaxH3PreparedRequest::Standard(mut req)) = prepare_generate_request(&input, (None, None)) else {
            panic!("expected Standard request");
        };
        req.width = width;
        req.height = height;
        req.steps = steps;
        req.turbo = turbo;
        req.generate_audio = generate_audio;
        *req
    }

    fn make_sample_plan(
        cfg: &MinimaxH3Config,
        sched: &H3DualSchedule,
        num_frames: u32,
        include_audio: bool,
        include_refs: bool,
    ) -> (Ref2VaPackedPlan, Vec<f32>, Vec<f32>) {
        let text_tags = vec![H3_TEXT_TAG; 4];
        let refs = if include_refs {
            vec![RefLayoutEntry::image(4, 4), RefLayoutEntry::video(2, 4, 4, 0)]
        } else {
            Vec::new()
        };
        let mut plan = Ref2VaPackedPlan::build_with_audio(
            &text_tags,
            &refs,
            128,
            128,
            num_frames,
            [
                cfg.patch_size[0] as u32,
                cfg.patch_size[1] as u32,
                cfg.patch_size[2] as u32,
            ],
            cfg.video_patch_dim() as usize,
            cfg.audio_in_channels as usize,
            include_audio,
        )
        .unwrap();
        let cond_v_len = plan.num_condition_video_rows * (cfg.video_patch_dim() as usize);
        let total_v_len = plan.video_indices.len() * (cfg.video_patch_dim() as usize);
        let total_a_len = plan.audio_indices.len() * (cfg.audio_in_channels as usize);
        let mut init_v = vec![0.125_f32; total_v_len];
        for (i, v) in init_v[..cond_v_len].iter_mut().enumerate() {
            *v = 10.0 + (i as f32) * 0.01;
        }
        let init_a = vec![-0.25_f32; total_a_len];
        plan.set_latents(init_v.clone(), init_a).unwrap();
        if include_refs {
            plan.unprotect_reference_videos(&refs, 0).unwrap();
        }
        plan.build_timestep_plan(sched).unwrap();

        let target_v: Vec<f32> = (0..(total_v_len - cond_v_len))
            .map(|i| -1.0 + (i as f32) * 0.005)
            .collect();
        let target_a: Vec<f32> = (0..total_a_len)
            .map(|i| 0.5 - (i as f32) * 0.002)
            .collect();
        assert!(plan.set_target_latents(&target_v[..1], &target_a).is_err());
        plan.set_target_latents(&target_v, &target_a).unwrap();
        assert_eq!(plan.condition_video_slice(), &init_v[..cond_v_len]);
        assert_eq!(plan.target_video_slice(), target_v.as_slice());
        assert_eq!(plan.target_audio_slice(), target_a.as_slice());
        (plan, target_v, target_a)
    }

    fn make_text_hidden(rows: usize, dim: usize) -> HostTensor {
        let f32s: Vec<f32> = (0..(rows * dim)).map(|i| (i as f32) * 0.25 - 1.5).collect();
        HostTensor::from_f32_as(&f32s, vec![rows, dim], DType::Bf16).unwrap()
    }

    #[test]
    fn cozysc01_roundtrip_full_and_optional_empty_audio_text_and_distributed_plan() {
        let cfg = test_cfg();
        let sched = H3DualSchedule::build(8, true).unwrap();
        let req = test_req(128, 128, 8, true, true);
        let (plan, _, _) = make_sample_plan(&cfg, &sched, 22, true, true);
        let post_meta = H3PostDenoiseMeta {
            effective_num_frames: 22,
            deliver_start_frame: 4,
            deliver_end_frame: 20,
            carried_frames: 4,
            carried_audio: true,
            entry_audio_offset: Rational::from_ratio_const(-1, 3),
            splice: Some(SpliceAt {
                start_s: 1.0,
                end_s: Some(5.0 + 1.0 / 6.0),
                overlap_s: 1.0 / 24.0,
            }),
            retake_warnings: vec!["retake_snap".into()],
        };
        let hs_ht = make_text_hidden(plan.text_indices.len(), cfg.text_dim as usize);

        // 1. Full COZYSC01 roundtrip (video + audio + f64 triples + BF16 text_hidden + post_meta).
        let raw = pack_h3_step_checkpoint(
            &plan,
            &sched,
            Some(hs_ht.clone()),
            cfg.text_dim as usize,
            3,
            8,
            Some(post_meta.clone()),
        )
        .unwrap();
        assert_eq!(&raw[..8], &STEP_CHECKPOINT_MAGIC);
        assert_eq!(&raw[8..12], &STEP_CHECKPOINT_FORMAT_VERSION.to_le_bytes());

        let dec = unpack_h3_step_checkpoint(&raw, &cfg, &req, StepSeries::ALONE).unwrap();
        assert_eq!(dec.next_step, 3);
        // As an Orbit's long turn, whose 8 steps come after the short one's 8.
        let (short, long) = (OrbitTurn::Short.series(true), OrbitTurn::Long.series(true));
        let paused = |step| pack_h3_step_checkpoint(&dec.plan, &dec.schedule, dec.text_hidden.clone(), cfg.text_dim as usize, step, 16, None).unwrap();
        assert_eq!(paused_before_step(&paused(11), 16).unwrap(), 11);
        let turn = MinimaxH3Request { num_frames: 22, ..req.clone() };
        let goes_on_at = |step, series| unpack_h3_step_checkpoint(&paused(step), &cfg, &turn, series).map(|state| state.next_step).ok();
        assert_eq!([5, 8, 9, 11].map(|step| goes_on_at(step, short)), [Some(5), Some(8), None, None]);
        assert_eq!([5, 8, 9, 11].map(|step| goes_on_at(step, long)), [None, None, Some(1), Some(3)]);
        assert!(unpack_h3_step_checkpoint(&paused(11), &cfg, &req, long).is_err(), "another turn's length");
        // Only the first of two GPUs' ranks has the checkpoint, and both go on in the same turn.
        assert_eq!(turns_of_two_ranks(None), [None; 2]);
        assert_eq!(turns_of_two_ranks(Some(paused(5))), [Some(OrbitTurn::Short); 2]);
        assert_eq!(turns_of_two_ranks(Some(paused(8))), [Some(OrbitTurn::Short); 2]);
        assert_eq!(turns_of_two_ranks(Some(paused(11))), [Some(OrbitTurn::Long); 2]);
        assert_eq!(dec.post_meta, Some(post_meta));
        assert_eq!(dec.plan.video_latents, plan.video_latents);
        assert_eq!(dec.plan.audio_latents, plan.audio_latents);
        assert_eq!(dec.plan.position_ids, plan.position_ids);
        assert_eq!(dec.plan.ref_video_rows, plan.ref_video_rows);
        assert_eq!(dec.plan.protected_prefix(), plan.protected_prefix());
        assert_eq!(dec.schedule, sched);
        assert_eq!(dec.text_hidden, Some(hs_ht.clone()));

        // 2. Roundtrip without audio_latents and without text_hidden (and post_meta = None).
        let req_no_audio = test_req(128, 128, 8, true, false);
        let (mut plan_min, _, _) = make_sample_plan(&cfg, &sched, 22, false, false);
        assert!(plan_min.audio_indices.is_empty());
        assert!(plan_min.audio_latents.is_empty());
        // First verify no-audio with text_hidden present.
        let hs_min = make_text_hidden(plan_min.text_indices.len(), cfg.text_dim as usize);
        let raw_no_aud = pack_h3_step_checkpoint(
            &plan_min,
            &sched,
            Some(hs_min.clone()),
            cfg.text_dim as usize,
            2,
            8,
            None,
        )
        .unwrap();
        let dec_no_aud = unpack_h3_step_checkpoint(&raw_no_aud, &cfg, &req_no_audio, StepSeries::ALONE).unwrap();
        assert_eq!(dec_no_aud.next_step, 2);
        assert!(dec_no_aud.plan.audio_latents.is_empty());
        assert_eq!(dec_no_aud.text_hidden, Some(hs_min));
        assert_eq!(dec_no_aud.post_meta, None);

        // Now strip text rows too so BOTH optional tensors (`audio_latents`, `text_hidden`) are absent.
        let n_txt = plan_min.text_indices.len();
        plan_min.text_indices.clear();
        plan_min.token_tags.drain(..n_txt);
        plan_min.position_ids.drain(..n_txt);
        for idx in &mut plan_min.video_indices {
            *idx -= n_txt;
        }
        plan_min.build_timestep_plan(&sched).unwrap();
        let raw_bare = pack_h3_step_checkpoint(
            &plan_min,
            &sched,
            None,
            cfg.text_dim as usize,
            5,
            8,
            None,
        )
        .unwrap();
        let dec_bare = unpack_h3_step_checkpoint(&raw_bare, &cfg, &req_no_audio, StepSeries::ALONE).unwrap();
        assert_eq!(dec_bare.next_step, 5);
        assert!(dec_bare.plan.audio_latents.is_empty());
        assert!(dec_bare.plan.text_indices.is_empty());
        assert_eq!(dec_bare.text_hidden, None);
        assert_eq!(dec_bare.plan.video_latents, plan_min.video_latents);
        assert_eq!(dec_bare.plan.position_ids, plan_min.position_ids);

        // 3. Live Ulysses `DistributedPlan<H3DenoiseHeader>` roundtrip stays separate & lossless.
        let dplan = pack_h3_denoise_plan(plan.clone(), sched.clone(), 3, Some(hs_ht.clone())).unwrap();
        let (u_plan, u_sched, u_start, u_hs) = unpack_h3_denoise_plan(dplan).unwrap();
        assert_eq!(u_start, 3);
        assert_eq!(u_plan.video_latents, plan.video_latents);
        assert_eq!(u_plan.audio_latents, plan.audio_latents);
        assert_eq!(u_plan.position_ids, plan.position_ids);
        assert_eq!(u_plan.ref_video_rows, plan.ref_video_rows);
        assert_eq!(u_plan.protected_prefix(), plan.protected_prefix());
        assert_eq!(u_sched.num_evaluations(), sched.num_evaluations());
        assert_eq!(u_hs, Some(hs_ht));
    }

    #[test]
    fn legacy_binary_packet_writer_blob_fails_closed_with_invalid_op() {
        let cfg = test_cfg();
        let sched = H3DualSchedule::build(8, true).unwrap();
        let req = test_req(128, 128, 8, true, true);
        let (plan, _, _) = make_sample_plan(&cfg, &sched, 22, true, false);

        // Construct an authentic pre-change unframed `[u32 json_len][json][u64 blob_len][bytes]...`
        // checkpoint blob (matching the retired public `BinaryPacketWriter` framing).
        let mut plan_hdr = plan.clone();
        let v_lat = std::mem::take(&mut plan_hdr.video_latents);
        let a_lat = std::mem::take(&mut plan_hdr.audio_latents);
        let pos_flat: Vec<f64> = std::mem::take(&mut plan_hdr.position_ids)
            .into_iter()
            .flatten()
            .collect();
        let hdr_json = serde_json::to_vec(&H3DenoiseHeader {
            plan_hdr,
            schedule: sched,
            start_step: 3,
        })
        .unwrap();
        let mut legacy_raw = Vec::new();
        legacy_raw.extend_from_slice(&(hdr_json.len() as u32).to_le_bytes());
        legacy_raw.extend_from_slice(&hdr_json);
        let push_bytes = |dst: &mut Vec<u8>, bytes: &[u8]| {
            dst.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
            dst.extend_from_slice(bytes);
        };
        let v_bytes: Vec<u8> = v_lat.iter().flat_map(|v| v.to_le_bytes()).collect();
        let a_bytes: Vec<u8> = a_lat.iter().flat_map(|v| v.to_le_bytes()).collect();
        let pos_bytes: Vec<u8> = pos_flat.iter().flat_map(|v| v.to_le_bytes()).collect();
        push_bytes(&mut legacy_raw, &v_bytes);
        push_bytes(&mut legacy_raw, &a_bytes);
        push_bytes(&mut legacy_raw, &pos_bytes);
        push_bytes(&mut legacy_raw, &vec![0u8; plan.text_indices.len() * (cfg.text_dim as usize) * 2]);

        let err = unpack_h3_step_checkpoint(&legacy_raw, &cfg, &req, StepSeries::ALONE).err().expect("legacy blob must fail closed");
        assert!(
            matches!(err, AuthorError::InvalidOp { .. }),
            "legacy BinaryPacketWriter blob must return AuthorError::InvalidOp, got {err:?}"
        );
    }

    #[test]
    fn corrupt_kind_steps_dims_turbo_trailing_extra_nonfinite_and_post_meta_fail_closed() {
        let cfg = test_cfg();
        let sched = H3DualSchedule::build(8, true).unwrap();
        let req = test_req(128, 128, 8, true, true);
        let (plan, _, _) = make_sample_plan(&cfg, &sched, 22, true, false);
        let hs_ht = make_text_hidden(plan.text_indices.len(), cfg.text_dim as usize);
        let valid_post = H3PostDenoiseMeta {
            effective_num_frames: 22,
            deliver_start_frame: 0,
            deliver_end_frame: 22,
            ..Default::default()
        };
        let valid_raw = pack_h3_step_checkpoint(
            &plan,
            &sched,
            Some(hs_ht.clone()),
            cfg.text_dim as usize,
            3,
            8,
            Some(valid_post.clone()),
        )
        .unwrap();

        // 1. Out-of-range steps rejected on pack (0, 8, 9) and mismatched step count rejected on unpack.
        for bad_step in [0usize, 8, 9] {
            assert!(pack_h3_step_checkpoint(&plan, &sched, Some(hs_ht.clone()), cfg.text_dim as usize, bad_step, 8, None).is_err());
        }
        let req_30 = test_req(128, 128, 30, false, true);
        assert!(unpack_h3_step_checkpoint(&valid_raw, &cfg, &req_30, StepSeries::ALONE).is_err());

        // 2. Mismatched dimensions, turbo flag, generate_audio, and channel dims fail closed.
        let mut req_bad_w = req.clone();
        req_bad_w.width = 256;
        assert!(unpack_h3_step_checkpoint(&valid_raw, &cfg, &req_bad_w, StepSeries::ALONE).is_err());
        let mut req_bad_h = req.clone();
        req_bad_h.height = 256;
        assert!(unpack_h3_step_checkpoint(&valid_raw, &cfg, &req_bad_h, StepSeries::ALONE).is_err());
        let mut req_bad_turbo = req.clone();
        req_bad_turbo.turbo = false;
        assert!(unpack_h3_step_checkpoint(&valid_raw, &cfg, &req_bad_turbo, StepSeries::ALONE).is_err());
        let mut req_bad_aud = req.clone();
        req_bad_aud.generate_audio = false;
        assert!(unpack_h3_step_checkpoint(&valid_raw, &cfg, &req_bad_aud, StepSeries::ALONE).is_err());
        let mut cfg_bad_v = cfg.clone();
        cfg_bad_v.in_channels = 16;
        assert!(unpack_h3_step_checkpoint(&valid_raw, &cfg_bad_v, &req, StepSeries::ALONE).is_err());
        let mut cfg_bad_a = cfg.clone();
        cfg_bad_a.audio_in_channels = 16;
        assert!(unpack_h3_step_checkpoint(&valid_raw, &cfg_bad_a, &req, StepSeries::ALONE).is_err());

        // 3. Trailing junk bytes fail closed.
        let mut trailing = valid_raw.clone();
        trailing.extend_from_slice(b"extra");
        assert!(unpack_h3_step_checkpoint(&trailing, &cfg, &req, StepSeries::ALONE).is_err());

        // 4. Corrupted checkpoint kind fails closed.
        let mut stripped_plan = plan.clone();
        let v_lat = std::mem::take(&mut stripped_plan.video_latents);
        let a_lat = std::mem::take(&mut stripped_plan.audio_latents);
        let pos_ids = std::mem::take(&mut stripped_plan.position_ids);
        let v_ht = HostTensor::from_f32(&v_lat, [stripped_plan.video_indices.len(), stripped_plan.video_patch_dim]).unwrap();
        let a_ht = HostTensor::from_f32(&a_lat, [stripped_plan.audio_indices.len(), stripped_plan.audio_in_channels]).unwrap();

        let make_custom = |kind: &'static str, meta: H3VideoResumeMeta, extra_tensor: bool, extra_blob: bool, omit_audio: bool| {
            let mut w = StepCheckpointWriter::new(kind, 3, 8, meta);
            w.push_host_tensor("video_latents", v_ht.clone()).unwrap();
            if !omit_audio {
                w.push_host_tensor("audio_latents", a_ht.clone()).unwrap();
            }
            w.push_f64_triples("position_ids", &pos_ids).unwrap();
            w.push_host_tensor("text_hidden", hs_ht.clone()).unwrap();
            if extra_tensor {
                w.push_host_tensor("rogue_tensor", HostTensor::from_f32(&[1.0], [1]).unwrap()).unwrap();
            }
            if extra_blob {
                w.push_f64_slice("rogue_blob", &[1.0]).unwrap();
            }
            w.finish().unwrap()
        };

        let base_meta = || H3VideoResumeMeta {
            plan_hdr: stripped_plan.clone(),
            schedule: sched.clone(),
            post_meta: Some(valid_post.clone()),
        };

        assert!(unpack_h3_step_checkpoint(&make_custom("wrong-kind", base_meta(), false, false, false), &cfg, &req, StepSeries::ALONE).is_err());
        // 5. Extra unconsumed tensor or blob fails closed in `reader.finish()`.
        assert!(unpack_h3_step_checkpoint(&make_custom(H3_VIDEO_CHECKPOINT_KIND, base_meta(), true, false, false), &cfg, &req, StepSeries::ALONE).is_err());
        assert!(unpack_h3_step_checkpoint(&make_custom(H3_VIDEO_CHECKPOINT_KIND, base_meta(), false, true, false), &cfg, &req, StepSeries::ALONE).is_err());
        // 6. Missing required audio_latents when `!audio_indices.is_empty()` fails closed.
        assert!(unpack_h3_step_checkpoint(&make_custom(H3_VIDEO_CHECKPOINT_KIND, base_meta(), false, false, true), &cfg, &req, StepSeries::ALONE).is_err());

        // 7. Non-empty inline `plan_hdr.{video_latents, audio_latents, position_ids}` fails closed.
        for mutate_inline in [
            |m: &mut H3VideoResumeMeta| m.plan_hdr.video_latents = vec![0.0],
            |m: &mut H3VideoResumeMeta| m.plan_hdr.audio_latents = vec![0.0],
            |m: &mut H3VideoResumeMeta| m.plan_hdr.position_ids = vec![[0.0; 3]],
        ] {
            let mut m = base_meta();
            mutate_inline(&mut m);
            let raw = make_custom(H3_VIDEO_CHECKPOINT_KIND, m, false, false, false);
            assert!(unpack_h3_step_checkpoint(&raw, &cfg, &req, StepSeries::ALONE).is_err());
        }

        // 8. Corrupted condition row counts / protected_prefix underflow / bad timestep plan fail closed.
        for mutate_plan in [
            |m: &mut H3VideoResumeMeta| m.plan_hdr.num_condition_video_rows = m.plan_hdr.video_indices.len() + 1,
            |m: &mut H3VideoResumeMeta| m.plan_hdr.num_condition_audio_rows = m.plan_hdr.audio_indices.len() + 1,
            |m: &mut H3VideoResumeMeta| m.plan_hdr.num_audio_latents = m.plan_hdr.num_audio_latents.wrapping_add(1),
            |m: &mut H3VideoResumeMeta| m.plan_hdr.guide_video_rows = m.plan_hdr.num_condition_video_rows + 1,
            |m: &mut H3VideoResumeMeta| { m.plan_hdr.row_timestep_plan.pop(); },
            |m: &mut H3VideoResumeMeta| { m.plan_hdr.token_tags.push(0); },
            |m: &mut H3VideoResumeMeta| { m.plan_hdr.token_tags[0] = 9; },
            |m: &mut H3VideoResumeMeta| { m.plan_hdr.video_indices[0] = m.plan_hdr.total_tokens(); },
        ] {
            let mut m = base_meta();
            mutate_plan(&mut m);
            let raw = make_custom(H3_VIDEO_CHECKPOINT_KIND, m, false, false, false);
            assert!(unpack_h3_step_checkpoint(&raw, &cfg, &req, StepSeries::ALONE).is_err());
        }

        // 9. Non-finite position_ids triple fails closed on pack AND on adversarial wire unpack.
        let mut bad_pos_plan = plan.clone();
        bad_pos_plan.position_ids[0][1] = f64::NAN;
        assert!(pack_h3_step_checkpoint(&bad_pos_plan, &sched, Some(hs_ht.clone()), cfg.text_dim as usize, 3, 8, None).is_err());
        bad_pos_plan.position_ids[0][1] = f64::INFINITY;
        assert!(pack_h3_step_checkpoint(&bad_pos_plan, &sched, Some(hs_ht.clone()), cfg.text_dim as usize, 3, 8, None).is_err());

        // Tamper a valid COZYSC01 blob in-place to inject NaN / +Inf into the `position_ids` blob.
        let sentinel = 987654.321_f64;
        let mut sentinel_plan = plan.clone();
        sentinel_plan.position_ids[0][1] = sentinel;
        let sentinel_raw = pack_h3_step_checkpoint(
            &sentinel_plan,
            &sched,
            Some(hs_ht.clone()),
            cfg.text_dim as usize,
            3,
            8,
            None,
        )
        .unwrap();
        let needle = sentinel.to_le_bytes();
        let pos_off = sentinel_raw
            .windows(8)
            .position(|w| w == needle)
            .expect("sentinel f64 must appear in COZYSC01 payload");
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut tampered = sentinel_raw.clone();
            tampered[pos_off..pos_off + 8].copy_from_slice(&bad.to_le_bytes());
            assert!(
                matches!(unpack_h3_step_checkpoint(&tampered, &cfg, &req, StepSeries::ALONE), Err(AuthorError::InvalidOp { .. })),
                "non-finite wire position_ids {bad} must fail closed with InvalidOp"
            );
        }

        // 10. Unexpected optional `audio_latents` / `text_hidden` when plan indices are empty fail closed.
        let req_no_aud = test_req(128, 128, 8, true, false);
        let (mut plan_bare, _, _) = make_sample_plan(&cfg, &sched, 22, false, false);
        let n_txt = plan_bare.text_indices.len();
        plan_bare.text_indices.clear();
        plan_bare.token_tags.drain(..n_txt);
        plan_bare.position_ids.drain(..n_txt);
        for idx in &mut plan_bare.video_indices {
            *idx -= n_txt;
        }
        plan_bare.build_timestep_plan(&sched).unwrap();
        let mut bare_hdr = plan_bare.clone();
        let bare_v = std::mem::take(&mut bare_hdr.video_latents);
        let _ = std::mem::take(&mut bare_hdr.audio_latents);
        let bare_pos = std::mem::take(&mut bare_hdr.position_ids);
        let bare_v_ht = HostTensor::from_f32(&bare_v, [bare_hdr.video_indices.len(), bare_hdr.video_patch_dim]).unwrap();
        for (extra_name, extra_ht) in [
            ("audio_latents", HostTensor::from_f32(&vec![0.0; bare_hdr.audio_in_channels], [1, bare_hdr.audio_in_channels]).unwrap()),
            ("text_hidden", make_text_hidden(1, cfg.text_dim as usize)),
        ] {
            let mut w = StepCheckpointWriter::new(
                H3_VIDEO_CHECKPOINT_KIND,
                3,
                8,
                H3VideoResumeMeta {
                    plan_hdr: bare_hdr.clone(),
                    schedule: sched.clone(),
                    post_meta: None,
                },
            );
            w.push_host_tensor("video_latents", bare_v_ht.clone()).unwrap();
            w.push_f64_triples("position_ids", &bare_pos).unwrap();
            w.push_host_tensor(extra_name, extra_ht).unwrap();
            let raw_unexp = w.finish().unwrap();
            assert!(
                matches!(unpack_h3_step_checkpoint(&raw_unexp, &cfg, &req_no_aud, StepSeries::ALONE), Err(AuthorError::InvalidOp { .. })),
                "unexpected {extra_name} must fail closed with InvalidOp"
            );
        }

        // 11. Malformed `post_meta` frame bounds fail closed.
        for bad_pm in [
            H3PostDenoiseMeta { effective_num_frames: 0, deliver_start_frame: 0, deliver_end_frame: 1, ..Default::default() },
            H3PostDenoiseMeta { effective_num_frames: 22, deliver_start_frame: 10, deliver_end_frame: 10, ..Default::default() },
            H3PostDenoiseMeta { effective_num_frames: 22, deliver_start_frame: 12, deliver_end_frame: 10, ..Default::default() },
            H3PostDenoiseMeta { effective_num_frames: 22, deliver_start_frame: 0, deliver_end_frame: 23, ..Default::default() },
            H3PostDenoiseMeta { effective_num_frames: 124, deliver_start_frame: 0, deliver_end_frame: 124, ..Default::default() },
            H3PostDenoiseMeta {
                effective_num_frames: 22,
                deliver_start_frame: 0,
                deliver_end_frame: 22,
                entry_audio_offset: Rational::from_ratio_const(2, 3),
                ..Default::default()
            },
        ] {
            let raw = pack_h3_step_checkpoint(
                &plan,
                &sched,
                Some(hs_ht.clone()),
                cfg.text_dim as usize,
                3,
                8,
                Some(bad_pm),
            )
            .unwrap();
            assert!(unpack_h3_step_checkpoint(&raw, &cfg, &req, StepSeries::ALONE).is_err());
        }
    }
}
