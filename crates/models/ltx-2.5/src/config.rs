//! What the checkpoint says about its transformer and its connectors. What this crate doesn't compute is refused by name.

use serde::{Deserialize, Serialize};
use serde_json::Value as Json;

/// Pixels of a video and moments of its sound that one row of latents stands for.
pub const PIXELS: usize = 32;
pub const FRAMES: usize = 8;
pub const LATENT_CHANNELS: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Stream {
    pub heads: usize,
    pub head_dim: usize,
}

impl Stream {
    pub fn width(self) -> usize {
        self.heads * self.head_dim
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransformerConfig {
    pub video: Stream,
    pub audio: Stream,
    pub layers: usize,
    pub eps: f32,
    pub rope_theta: f64,
    /// The positions that count as 1: seconds, lines and columns.
    pub longest: [f32; 3],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConnectorsConfig {
    pub video: Stream,
    pub audio: Stream,
    pub layers: usize,
    pub registers: usize,
    /// The text encoder's width and how many of its states are read.
    pub text_width: usize,
    pub text_states: usize,
    pub rope_theta: f64,
    pub longest: f32,
}

type Refused = String;

pub(crate) fn number(config: &Json, key: &str) -> Result<usize, Refused> {
    config[key].as_u64().map(|n| n as usize).filter(|&n| n > 0).ok_or_else(|| format!("{key} is {}", config[key]))
}

fn float(config: &Json, key: &str) -> Result<f64, Refused> {
    config[key].as_f64().filter(|n| *n > 0.0).ok_or_else(|| format!("{key} is {}", config[key]))
}

pub(crate) fn only(config: &Json, wanted: &[(&str, Json)]) -> Result<(), Refused> {
    match wanted.iter().find(|(key, value)| config[*key] != *value) {
        Some((key, value)) => Err(format!("{key} is {}, and Cozy computes only {value}", config[*key])),
        None => Ok(()),
    }
}

impl TransformerConfig {
    pub fn from_json(config: &Json) -> Result<Self, Refused> {
        let yes = Json::from(true);
        only(config, &[
            ("in_channels", LATENT_CHANNELS.into()),
            ("audio_in_channels", LATENT_CHANNELS.into()),
            ("patch_size", 1.into()),
            ("patch_size_t", 1.into()),
            ("vae_scale_factors", Json::from(vec![FRAMES, PIXELS, PIXELS])),
            ("gated_attn", yes.clone()),
            ("audio_gated_attn", yes.clone()),
            ("cross_attn_mod", yes.clone()),
            ("audio_cross_attn_mod", yes.clone()),
            ("ff_bias", false.into()),
            ("audio_ff_bias", yes.clone()),
            ("use_prompt_adaln_single", yes.clone()),
            ("use_keyframes_abs_pos_embedding", yes),
            ("rope_type", "split".into()),
            ("timestep_scale_multiplier", 1000.into()),
            ("cross_attn_timestep_scale_multiplier", 1000.into()),
        ])?;
        let video = Stream { heads: number(config, "num_attention_heads")?, head_dim: number(config, "attention_head_dim")? };
        let audio = Stream { heads: number(config, "audio_num_attention_heads")?, head_dim: number(config, "audio_attention_head_dim")? };
        let seconds = float(config, "pos_embed_max_pos")? as f32;
        if number(config, "cross_attention_dim")? != video.width() || number(config, "audio_cross_attention_dim")? != audio.width() || float(config, "audio_pos_embed_max_pos")? as f32 != seconds {
            return Err("its streams don't fit each other".into());
        }
        Ok(Self {
            video,
            audio,
            layers: number(config, "num_layers")?,
            eps: float(config, "norm_eps")? as f32,
            rope_theta: float(config, "rope_theta")?,
            longest: [seconds, float(config, "base_height")? as f32, float(config, "base_width")? as f32],
        })
    }
}

impl ConnectorsConfig {
    pub fn from_json(config: &Json) -> Result<Self, Refused> {
        let yes = Json::from(true);
        only(config, &[
            ("per_modality_projections", yes.clone()),
            ("proj_bias", yes.clone()),
            ("video_gated_attn", yes.clone()),
            ("audio_gated_attn", yes),
            ("causal_temporal_positioning", false.into()),
            ("rope_type", "split".into()),
        ])?;
        let stream = |name: &str| -> Result<Stream, Refused> {
            Ok(Stream { heads: number(config, &format!("{name}_connector_num_attention_heads"))?, head_dim: number(config, &format!("{name}_connector_attention_head_dim"))? })
        };
        let same = |key: &str| -> Result<usize, Refused> {
            let [video, audio] = ["video", "audio"].map(|name| number(config, &format!("{name}_connector_{key}")));
            let video = video?;
            if video == audio? { Ok(video) } else { Err(format!("{key} differs between picture and sound")) }
        };
        Ok(Self {
            video: stream("video")?,
            audio: stream("audio")?,
            layers: same("num_layers")?,
            registers: same("num_learnable_registers")?,
            text_width: number(config, "caption_channels")?,
            text_states: number(config, "text_proj_in_factor")?,
            rope_theta: float(config, "rope_theta")?,
            longest: number(config, "connector_rope_base_seq_len")? as f32,
        })
    }
}
