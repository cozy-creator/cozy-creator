//! `AVContext` v3 raw asset loading, context slice encoding (`retake_prefix`, `retake_suffix`,
//! `pickup_video`), and `.safetensors` continuation sidecar export.

use std::fs;

use strassen::prelude::*;
use strassen::{Error, Result};
use tensorfs::sha256::hex_digest;

use super::adapters::{H3RequestAdapterBundle, H3VideoSessionMeta};
use super::audio::encode_audio_condition_on_request;
use super::pause_packet::H3PostDenoiseMeta;
use super::{H3DecodedMuxResult, encode_visual_condition_memoized, invalid_op};
use crate::continuation::{
    AUDIO_TICKS, AVContext, AVContextAudio, AVContextVideo, Carry, ContinuationPlan, Rational,
    RenderProvenance, carries, export_context,
};
use crate::plugin_video_req::{MediaSource, MinimaxH3Request};
use crate::ref2va::{slice_trailing_stereo_audio_latent_ticks, trim_stereo_audio_latent_ticks};
use crate::runner::H3DenoiseOutput;
use crate::MinimaxH3Config;

/// Named visual+audio context slice encoded by Stage 3 (`retake_prefix`, `retake_suffix`, `pickup_video`).
pub(super) struct H3ContextSource<'a> {
    pub(super) rgb_frames: &'a [u8],
    pub(super) num_frames: usize,
    pub(super) height: u32,
    pub(super) width: u32,
    pub(super) audio_pcm: Option<(Vec<f32>, Vec<f32>)>,
    /// When `true`, slice the **trailing** `AUDIO_TICKS` (40) ticks after encoding up to 5 s
    /// of causal lead-in audio (`retake_prefix`, `retake_suffix`, and `pickup_video`, `cr-669` /
    /// `cr-710`); when `false`, trim the leading `AUDIO_TICKS`.
    pub(super) slice_trailing_audio: bool,
    pub(super) provenance: &'static str,
}

pub(super) fn read_media_raw_bytes(src: &MediaSource) -> Result<Vec<u8>> {
    match src {
        MediaSource::Ref { field, value } => Err(Error::Config(format!(
            "input_not_staged: field `{field}` reference `{value}` was not staged"
        ))),
        MediaSource::Staged(p) => fs::read(p).map_err(|e| {
            Error::Config(format!("failed to read media file {}: {e}", p.display()))
        }),
        MediaSource::InlineBytes(b) => Ok(b.clone()),
        _ => Err(Error::Config(
            "expected staged binary asset or inline bytes for AVContext v3".into(),
        )),
    }
}

/// A context's sound: the last `AUDIO_TICKS` of what's encoded if `trailing`, else the first.
pub(super) async fn encode_context_sound(
    req: &mut Request<'_>,
    meta: &H3VideoSessionMeta,
    a_channels: usize,
    (left, right): (Vec<f32>, Vec<f32>),
    trailing: bool,
) -> AuthorResult<AVContextAudio> {
    let raw = encode_audio_condition_on_request(req, meta, &left, &right).await?;
    drop((left, right));
    let data = if trailing {
        slice_trailing_stereo_audio_latent_ticks(raw, a_channels, AUDIO_TICKS)
    } else {
        trim_stereo_audio_latent_ticks(raw, a_channels, AUDIO_TICKS)
    };
    Ok(AVContextAudio { shape: [data.len() / a_channels, a_channels], data })
}

/// Encode a visual + optional stereo audio context slice into an [`AVContext`] v3 structure
/// using unlocked memoized Video VAE encoding and causal AudioVAE lead-in slicing.
pub(super) async fn finish_context_video_on_request(
    req: &mut Request<'_>,
    meta: &H3VideoSessionMeta,
    a_channels: usize,
    src: H3ContextSource<'_>,
) -> AuthorResult<AVContext> {
    let (v_shape, v_lat) = encode_visual_condition_memoized(
        req,
        meta,
        src.rgb_frames,
        src.num_frames,
        src.height,
        src.width,
    )
    .await?;
    let carried_audio = match src.audio_pcm {
        Some(sound) => {
            Some(encode_context_sound(req, meta, a_channels, sound, src.slice_trailing_audio).await?)
        }
        None => None,
    };
    AVContext::new(
        Some(AVContextVideo {
            shape: v_shape,
            data: v_lat,
        }),
        carried_audio,
        Rational::new(0, 1).expect("0/1 rational"),
        src.provenance,
    )
    .map_err(|e| {
        invalid_op(
            "AVContext::new",
            format!("build {} AVContext: {e}", src.provenance),
        )
    })
}

/// Stage 7: Export `AVContext` v3 `.safetensors` continuation sidecar + provenance metadata. It is the end of
/// the sample, so only a video that ends there has one. An edit laid over its source has none: they show it without that
/// (`xs-293`), and a pickup that went on from them would jump.
pub(super) fn export_h3_av_context_sidecar(
    cfg: &MinimaxH3Config,
    eff_req: &MinimaxH3Request,
    adapters: &H3RequestAdapterBundle,
    denoise_out: &H3DenoiseOutput,
    decoded: &H3DecodedMuxResult,
    post_meta: &H3PostDenoiseMeta,
) -> AuthorResult<(Option<Vec<u8>>, Option<String>)> {
    let v_channels = cfg.in_channels as usize;
    let a_channels = cfg.audio_in_channels as usize;
    let effective_num_frames = post_meta.effective_num_frames;
    if !(eff_req.export_av_context
        && decoded.composite_report.as_ref().is_none_or(|report| report.bypassed)
        && post_meta.deliver_end_frame == effective_num_frames as usize
        && carries(eff_req.height, eff_req.width)
        && v_channels == 24
        && a_channels == 32
        && effective_num_frames > eff_req.successor_carry_frames)
    {
        return Ok((None, None));
    }
    let carried_in = if post_meta.carried_frames > 0 || post_meta.carried_audio {
        Carry::new(post_meta.carried_frames, post_meta.carried_audio).map_err(|e| {
            AuthorError::InvalidOp {
                op: "Carry::new".into(),
                detail: e.to_string(),
            }
        })?
    } else {
        Carry::NONE
    };
    let carry_audio = eff_req.successor_carry_audio && !denoise_out.target_audio_f32.is_empty();
    let successor = Carry::new(eff_req.successor_carry_frames, carry_audio)
        .map_err(|e| invalid_op("Carry::new", e))?;
    let delivered_frames = effective_num_frames.saturating_sub(carried_in.head_frames());
    let Ok(cont_plan) =
        ContinuationPlan::new(delivered_frames, carried_in, successor, Carry::NONE, 0)
    else {
        return Ok((None, None));
    };

    let target_audio = &denoise_out.target_audio_f32;
    let n_aud = target_audio.len() / (2 * a_channels);
    let mut audio_c_t = vec![0.0f32; 2 * a_channels * n_aud];
    for ch in 0..2 {
        for t in 0..n_aud {
            let row = ch * n_aud + t;
            for c in 0..a_channels {
                audio_c_t[(ch * a_channels + c) * n_aud + t] = target_audio[row * a_channels + c];
            }
        }
    }
    let model_manifest = format!(
        "sha256:{}",
        hex_digest(
            format!(
                "minimax-h3:{}:{}:{}",
                eff_req.target_trunk().component_name(),
                cfg.hidden_size,
                cfg.num_layers
            )
            .as_bytes()
        )
    );
    let turbo_manifest = if eff_req.turbo {
        if let Some(ref manifest) = adapters.pdd8_manifest_sha256 {
            manifest.clone()
        } else {
            format!(
                "sha256:{}",
                hex_digest(crate::pdd::H3_PDD8_DEFAULT_REF.as_bytes())
            )
        }
    } else {
        String::new()
    };
    let provenance = RenderProvenance::new(model_manifest, turbo_manifest)
        .map_err(|e| invalid_op("RenderProvenance::new", e))?
        .to_json_string()
        .map_err(|e| e.into_author_error("RenderProvenance::to_json_string"))?;
    if let Ok(Some(exported)) = export_context(
        &decoded.video_ncthw_f32,
        [1, v_channels, decoded.f_lat, decoded.h_lat, decoded.w_lat],
        &audio_c_t,
        [2, a_channels, n_aud],
        &cont_plan,
        provenance.clone(),
    ) {
        let encoded = exported
            .encode_safetensors()
            .map_err(|e| invalid_op("AVContext::encode_safetensors", e))?;
        Ok((Some(encoded), Some(provenance)))
    } else {
        Ok((None, None))
    }
}
