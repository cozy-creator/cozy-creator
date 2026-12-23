//! Shared 4-for-1 MiniMax-H3 3D Video / 2D Image VAE (`AutoencoderKLMiniMaxH3`,
//! `AutoencoderKLMiniMaxH3Image`, `AutoencoderKLPH3Image`) on the unified Strassen Developer API.

pub mod decoder;
pub mod encoder;
pub mod tiling;

use strassen::author::{ProbeWeightResolver, derive_manifest_from_graphs};
use strassen::prelude::*;
use strassen::weights::WeightManifest;

pub use decoder::{
    H3_VAE_INT8_MIN_TILE_TOKENS, H3DecoderMode, H3ViTDecoderConfig, PH3_IMAGE_FRAME_POSITION,
    Rgb8FrameChunk, build_h3_vit_decoder_rope_tables, decode_h3_vit_image_rgb8,
    decode_h3_vit_video_streaming_rgb8, estimate_h3_video_decode_working_set_bytes,
    forward_h3_vit_decoder_tiles, is_consumer_int8_vae_arch, resolve_h3_vae_block_quant_policy,
    resolve_h3_vae_quant_policy, resolve_h3_vae_tile_batch_size, select_h3_video_decode_tiling,
};
pub use encoder::{
    H3_VAE_ENCODE_PROGRESS_STAGE, H3VaeEncoderConfig, encode_h3_vae_clip_f32,
    encode_h3_vae_condition_f32, encode_h3_vae_condition_f32_with_stage,
    encode_h3_vae_moments_f32, encode_h3_vae_moments_f32_with_stage, forward_h3_vae_encoder_clip,
};
pub use tiling::{
    CLIP_LENGTH, CONDITION_POSTERIOR_SEED, DEFAULT_LATENT_CHANNELS, FRAME_OVERLAP,
    FRAME_PRE_PADDING, H3_VIDEO_LATENTS_MEAN, H3_VIDEO_LATENTS_STD, H3SpatialDecodePlan,
    LatentStats, MIN_OVERLAP, PIXEL_MEAN, PIXEL_STD, SPATIAL_RATIO, TEMPORAL_RATIO,
    TEMPORAL_WINDOW_TOKENS, TILE_SIZE, TOKEN_DROP, TOKEN_OVERLAP, TOKENS_CHUNK_SIZE,
    TemporalDecodePlan, TemporalEncodePlan, TemporalWindow, TileGridPlan, TilePlan, blend_f32,
    concat_axis_f32, denormalize_bf16_ncthw_bytes_to_rgb8_frames, denormalize_ncthw_to_rgb8_frames,
    f16_bits_to_f32, f32_to_f16_bits, linear_blend_weights, normalize_rgb8_frames_to_ncthw,
    round_trip_f16_f32, round_trip_f16_slice, sample_posterior_f32, slice_axis_f32, split_tiles,
    split_tiles_with, stitch_tiles_f32,
};

use crate::{MinimaxH3Error, Result};

/// Canonical tensor count of `AutoencoderKLMiniMaxH3`: 118 encoder + 585 decoder = 703.
pub const H3_VIDEO_VAE_CANONICAL_TENSOR_COUNT: usize = 703;

/// Derive the exact combined encoder + decoder [`WeightManifest`] purely from `Ops::record`
/// (single source of truth, zero `WeightLoader`).
pub fn h3_video_vae_manifest(
    enc_cfg: &H3VaeEncoderConfig,
    dec_cfg: &H3ViTDecoderConfig,
) -> Result<WeightManifest> {
    enc_cfg.validate()?;
    dec_cfg.validate()?;
    let probe = ProbeWeightResolver;
    let enc_g = Ops::record(
        &[(
            "x",
            TensorDesc::contiguous(vec![1, enc_cfg.in_channels, 5, 32, 32], DType::Bf16),
        )],
        &probe,
        |ops, xs| forward_h3_vae_encoder_clip(ops, enc_cfg, xs[0]),
    )
    .map_err(|e| MinimaxH3Error::Config(e.to_string()))?;

    let dec_in = if dec_cfg.mode == H3DecoderMode::Image2d {
        vec![1, dec_cfg.latent_channels, 2, 2]
    } else {
        vec![1, dec_cfg.latent_channels, 1, 2, 2]
    };
    let seq = 4 + dec_cfg.num_suffix_tokens();
    let half = dec_cfg.rotary_dim() / 2;
    let dec_g = Ops::record(
        &[
            ("z", TensorDesc::contiguous(dec_in, DType::Bf16)),
            ("cos", TensorDesc::contiguous(vec![seq, half], DType::F32)),
            ("sin", TensorDesc::contiguous(vec![seq, half], DType::F32)),
            ("cls", TensorDesc::contiguous(vec![1, 1, dec_cfg.dim()], DType::Bf16)),
        ],
        &probe,
        |ops, xs| forward_h3_vit_decoder_tiles(ops, dec_cfg, xs[0], xs[1], xs[2], xs[3]),
    )
    .map_err(|e| MinimaxH3Error::Config(e.to_string()))?;

    derive_manifest_from_graphs(&[&enc_g, &dec_g], Some("model"), |key| {
        dec_cfg.mode == H3DecoderMode::Video3d
            && key.starts_with("decoder.transformer_blocks.")
            && key.ends_with(".weight")
            && (key.contains(".attn.to_") || key.contains(".ff.net."))
    })
    .map_err(|e| MinimaxH3Error::Config(e.to_string()))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    use super::*;

    #[test]
    fn manifest_bijection_matches_minimax_h3_family_json_703_tensors() {
        let manifest =
            h3_video_vae_manifest(&H3VaeEncoderConfig::canonical(), &H3ViTDecoderConfig::video_3d())
                .unwrap();
        assert_eq!(manifest.weights.len(), H3_VIDEO_VAE_CANONICAL_TENSOR_COUNT);

        let json_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tensorfs-tools/families/minimax-h3.json");
        let raw = std::fs::read_to_string(&json_path).unwrap();
        let doc: serde_json::Value = serde_json::from_str(&raw).unwrap();
        let json_keys = doc["components"]["vae"]["keys"].as_array().unwrap();
        assert_eq!(json_keys.len(), H3_VIDEO_VAE_CANONICAL_TENSOR_COUNT);

        let expected: BTreeMap<String, Vec<usize>> = json_keys
            .iter()
            .map(|e| {
                let arr = e.as_array().unwrap();
                let shape = arr[1].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
                (arr[0].as_str().unwrap().to_owned(), shape)
            })
            .collect();
        let actual: BTreeMap<String, Vec<usize>> = manifest
            .weights
            .iter()
            .map(|w| (w.key.clone(), w.shape.as_slice().to_vec()))
            .collect();
        assert_eq!(actual, expected);
    }
}
