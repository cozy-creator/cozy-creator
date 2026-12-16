//! Shared 4-for-1 MiniMax-H3 3D Video / 2D Image VAE (`AutoencoderKLMiniMaxH3`,
//! `AutoencoderKLMiniMaxH3Image`, `AutoencoderKLPH3Image`) on `strassen::v1`.
//!
//! Serves all 4 H3 family models from one clean `#![forbid(unsafe_code)]` implementation:
//! - [`tiling`]: spatial tile grid (`256×256`, `64` px min overlap, `16`-aligned), linear ramp
//!   stitching, streaming temporal windowing (`7` latents stepping by `5`, `17↔5` crossfade),
//!   ImageNet pixel normalization, 24-channel latent stats, IEEE-754 FP16 round-trip, and
//!   deterministic posterior sampling (`seed = 42`).
//! - [`encoder`]: causal 3D CNN [`H3VaeEncoder`] (`MiniMaxH3VideoEncoder3d` + `quant_conv`,
//!   118 tensors, time-isolated `GroupNorm(32)`, asymmetric `(0,1,0,1)` reflect downsample).
//! - [`decoder`]: parameterized 4-for-1 ViT [`H3ViTDecoder`] (`Video3d` 36L/2048/3D RoPE,
//!   `Image2d` 24L/1024/2D RoPE, `PH3Image3d` 36L/2048/fixed-t 3D RoPE), block-by-block
//!   tile batching, and streaming `RGB8` temporal video decode.

pub mod decoder;
pub mod encoder;
pub mod tiling;

use strassen::weights::{WeightLoader, WeightManifest};

pub use decoder::{
    H3_VAE_DECODER_GRAPH_SLOT_NAMESPACE, H3_VAE_INT8_MIN_TILE_TOKENS, H3DecoderMode, H3ViTDecoder,
    H3ViTDecoderBlock, H3ViTDecoderConfig, H3ViTDecoderPinned, PH3_IMAGE_FRAME_POSITION,
    PostQuantConv, Rgb8FrameChunk, estimate_h3_video_decode_working_set_bytes,
    is_consumer_int8_vae_arch, resolve_h3_vae_block_quant_policy, resolve_h3_vae_quant_policy,
    select_h3_video_decode_tiling,
};
pub use encoder::{
    H3CausalConv3d, H3DownBlock3d, H3Downsample3d, H3ResnetBlock3d, H3VaeEncoder,
    H3VaeEncoderConfig, H3VaeEncoderWeights,
};
pub use tiling::{
    CLIP_LENGTH, CONDITION_POSTERIOR_SEED, DEFAULT_LATENT_CHANNELS, FRAME_OVERLAP,
    FRAME_PRE_PADDING, H3_VAE_LARGE_TILE_SIZE, H3_VIDEO_LATENTS_MEAN, H3_VIDEO_LATENTS_STD,
    H3SpatialDecodePlan, LatentStats, MIN_OVERLAP, PIXEL_MEAN, PIXEL_STD, SPATIAL_RATIO,
    TEMPORAL_RATIO, TEMPORAL_WINDOW_TOKENS, TILE_SIZE, TOKEN_DROP, TOKEN_OVERLAP,
    TOKENS_CHUNK_SIZE, TemporalDecodePlan, TemporalEncodePlan, TemporalWindow, TileGridPlan,
    TilePlan, blend_tensors, denormalize_ncthw_to_rgb8_frames, f16_bits_to_f32, f32_to_f16_bits,
    linear_blend_weights, normalize_rgb8_frames_to_ncthw, posterior_mode_tensor,
    round_trip_f16_f32, round_trip_f16_slice, round_trip_f16_tensor, sample_posterior_f32,
    sample_posterior_tensor, split_tiles, split_tiles_with, stitch_tiles,
};

use crate::Result;

/// Canonical tensor count of `AutoencoderKLMiniMaxH3` (`vae` component in `minimax-h3.json`):
/// 118 encoder + `quant_conv` tensors + 585 decoder + `post_quant_conv` tensors = 703.
pub const H3_VIDEO_VAE_CANONICAL_TENSOR_COUNT: usize = 703;

/// Combined 4-for-1 MiniMax-H3 Video/Image VAE bundling [`H3VaeEncoder`] and [`H3ViTDecoder`].
#[derive(Debug)]
pub struct H3VideoVae {
    pub encoder: H3VaeEncoder,
    pub decoder: H3ViTDecoder,
}

impl H3VideoVae {
    /// Load both encoder (`encoder.*` + `quant_conv.*`) and decoder (`post_quant_conv.*` +
    /// `decoder.*`) on a single [`WeightLoader`].
    pub fn load(
        encoder_cfg: H3VaeEncoderConfig,
        decoder_cfg: H3ViTDecoderConfig,
        loader: &WeightLoader,
    ) -> Result<Self> {
        let encoder = H3VaeEncoder::load(encoder_cfg, loader)?;
        let decoder = H3ViTDecoder::load(decoder_cfg, loader)?;
        Ok(Self { encoder, decoder })
    }

    /// Collect the single-source-of-truth [`WeightManifest`] for any encoder/decoder config pair.
    pub fn manifest(
        encoder_cfg: H3VaeEncoderConfig,
        decoder_cfg: H3ViTDecoderConfig,
    ) -> Result<WeightManifest> {
        let loader = WeightLoader::manifest();
        let _vae = Self::load(encoder_cfg, decoder_cfg, &loader)?;
        Ok(loader.finish_manifest())
    }

    /// Canonical 703-tensor `AutoencoderKLMiniMaxH3` manifest (`minimax-h3` / `orbit` / Regen-2K).
    pub fn video_3d_manifest() -> Result<WeightManifest> {
        Self::manifest(H3VaeEncoderConfig::canonical(), H3ViTDecoderConfig::video_3d())
    }

    /// Canonical `AutoencoderKLMiniMaxH3Image` manifest (`minimax-h3-image`).
    pub fn image_2d_manifest() -> Result<WeightManifest> {
        Self::manifest(H3VaeEncoderConfig::canonical(), H3ViTDecoderConfig::image_2d())
    }

    /// Canonical `AutoencoderKLPH3Image` manifest (`p-h3-image`).
    pub fn ph3_image_3d_manifest() -> Result<WeightManifest> {
        Self::manifest(
            H3VaeEncoderConfig::canonical(),
            H3ViTDecoderConfig::ph3_image_3d(),
        )
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    use strassen::QuantLane;
    use strassen::ctx::StepCtx;
    use strassen::tensor::DType;
    use strassen::weights::WeightLoader;

    use super::*;

    fn tiny_encoder_config() -> H3VaeEncoderConfig {
        // Tiny 2-level encoder: spatial 2*2=4x downsample, temporal 2*2=4x downsample,
        // channels [4, 8], groups=2, latent_channels=4, clip_length=5, token_drop=1.
        H3VaeEncoderConfig {
            in_channels: 3,
            latent_channels: 4,
            block_out_channels: vec![4, 8],
            layers_per_block: 1,
            spatial_downsample_factors: vec![2, 2],
            temporal_downsample_factors: vec![2, 2],
            norm_num_groups: 2,
            norm_eps: 1e-6,
            clip_length: 5,
            token_drop: 1,
            tile_size: 16,
            min_overlap: 4,
            tile_batch_size: 2,
            latents_mean: vec![0.1, -0.2, 0.3, -0.4],
            latents_std: vec![1.2, 0.8, 1.5, 0.9],
        }
    }

    fn tiny_decoder_config(mode: H3DecoderMode) -> H3ViTDecoderConfig {
        let (patch_size_t, rope_dim_ratio, clip_length, token_drop) = match mode {
            H3DecoderMode::Video3d => (4, 0.75, 17, 3),
            H3DecoderMode::Image2d => (1, 0.5, 1, 0),
            H3DecoderMode::PH3Image3d => (1, 0.75, 1, 0),
        };
        // head_dim = 8:
        // - 3D modes: rotary_dim = 6 (divisible by 2*3 = 6), 2 pass-through channels!
        // - 2D mode:  rotary_dim = 4 (divisible by 2*2 = 4), 4 pass-through channels!
        H3ViTDecoderConfig {
            mode,
            latent_channels: 4,
            out_channels: 3,
            num_layers: 2,
            num_attention_heads: 2,
            attention_head_dim: 8,
            ffn_mult: 2,
            num_register_tokens: 4,
            rope_theta: 100.0,
            rope_dim_ratio,
            norm_eps: 1e-5,
            patch_size_t,
            patch_size_s: 2,
            clip_length,
            token_drop,
            tile_size: 8,
            min_overlap: 2,
            tile_batch_size: 2,
            latents_mean: vec![0.1, -0.2, 0.3, -0.4],
            latents_std: vec![1.2, 0.8, 1.5, 0.9],
        }
    }

    // ------------------------------------------------------------------------
    // 1. Spatial Tiling & Linear Ramp Stitching Tests
    // ------------------------------------------------------------------------

    #[test]
    fn split_tiles_matches_official_geometries() {
        // 256: fits in one tile
        let t256 = split_tiles(256, SPATIAL_RATIO).unwrap();
        assert_eq!(t256.starts, vec![0]);
        assert_eq!(t256.lengths, vec![256]);
        assert!(t256.overlaps.is_empty());

        // 768: 4 tiles, overlaps [96, 80, 80], starts [0, 160, 336, 512]
        let t768 = split_tiles(768, SPATIAL_RATIO).unwrap();
        assert_eq!(t768.starts, vec![0, 160, 336, 512]);
        assert_eq!(t768.lengths, vec![256; 4]);
        assert_eq!(t768.overlaps, vec![96, 80, 80]);
        assert_eq!(t768.starts.last().unwrap() + t768.lengths.last().unwrap(), 768);
        assert!(t768.overlaps.iter().all(|&o| o >= MIN_OVERLAP && o % SPATIAL_RATIO == 0));

        // 1344: 7 tiles, overlaps [80, 80, 80, 80, 64, 64]
        let t1344 = split_tiles(1344, SPATIAL_RATIO).unwrap();
        assert_eq!(t1344.num_tiles(), 7);
        assert_eq!(t1344.lengths, vec![256; 7]);
        assert_eq!(t1344.overlaps, vec![80, 80, 80, 80, 64, 64]);
        assert_eq!(t1344.starts.last().unwrap() + t1344.lengths.last().unwrap(), 1344);
        assert!(t1344.overlaps.iter().all(|&o| o >= MIN_OVERLAP && o % SPATIAL_RATIO == 0));

        // 1024: 5 tiles, exact 64 overlaps, starts [0, 192, 384, 576, 768]
        let t1024 = split_tiles(1024, SPATIAL_RATIO).unwrap();
        assert_eq!(t1024.starts, vec![0, 192, 384, 576, 768]);
        assert_eq!(t1024.lengths, vec![256; 5]);
        assert_eq!(t1024.overlaps, vec![64, 64, 64, 64]);
        assert_eq!(t1024.starts.last().unwrap() + t1024.lengths.last().unwrap(), 1024);

        // Negative tests: non-multiple-of-16 lengths (< 256 and > 256) and misaligned tile/overlap.
        assert!(matches!(
            split_tiles(250, SPATIAL_RATIO),
            Err(crate::MinimaxH3Error::Geometry(_))
        ));
        assert!(matches!(
            split_tiles(260, SPATIAL_RATIO),
            Err(crate::MinimaxH3Error::Geometry(_))
        ));
        assert!(matches!(
            split_tiles_with(320, 250, 64, SPATIAL_RATIO),
            Err(crate::MinimaxH3Error::Geometry(_))
        ));
        assert!(matches!(
            split_tiles_with(320, 256, 60, SPATIAL_RATIO),
            Err(crate::MinimaxH3Error::Geometry(_))
        ));
    }

    #[test]
    fn stitch_tiles_round_trip_constant_and_ramp_for_canonical_canvases() {
        let ctx = StepCtx::new(64 * 1024 * 1024);
        for &(height, width) in &[(256usize, 256usize), (768, 1344), (1024, 1024)] {
            // Test downscaled 1/8th equivalent geometry for fast CPU verification AND full 768x1344
            // using 1 channel to keep CPU runtime sub-second while testing exact 256/64/16 splits!
            let y_plan = split_tiles(height, SPATIAL_RATIO).unwrap();
            let x_plan = split_tiles(width, SPATIAL_RATIO).unwrap();

            // Build exact 2D affine ramp field: f(y, x) = 0.25 + 0.001 * y + 0.0005 * x
            let mut field = vec![0.0f32; height * width];
            for y in 0..height {
                for x in 0..width {
                    field[y * width + x] = 0.25 + 0.001 * (y as f32) + 0.0005 * (x as f32);
                }
            }
            let full = ctx.from_host_f32(&field, [1, 1, height, width]).unwrap();

            let mut rows = Vec::with_capacity(y_plan.num_tiles());
            for (&ys, &yl) in y_plan.starts.iter().zip(y_plan.lengths.iter()) {
                let mut row = Vec::with_capacity(x_plan.num_tiles());
                for (&xs, &xl) in x_plan.starts.iter().zip(x_plan.lengths.iter()) {
                    let tile = full
                        .narrow(2, ys, yl)
                        .unwrap()
                        .narrow(3, xs, xl)
                        .unwrap()
                        .contiguous(&ctx)
                        .unwrap();
                    row.push(tile);
                }
                rows.push(row);
            }

            let stitched = stitch_tiles(&ctx, &rows, &y_plan.overlaps, &x_plan.overlaps).unwrap();
            assert_eq!(stitched.shape(), &[1, 1, height, width]);
            let got = ctx.to_host_f32(&stitched).unwrap();
            let max_err = got
                .iter()
                .zip(field.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-5,
                "ramp stitch round-trip error {max_err} too large for {height}x{width}"
            );
        }

        // Also verify 5D constant field stitch ([1, 3, 2, 24, 24] with 12/4/4 tiling).
        let y_plan = split_tiles_with(24, 12, 4, 4).unwrap();
        let x_plan = split_tiles_with(24, 12, 4, 4).unwrap();
        let const_val = std::f32::consts::PI;
        let full5 = ctx
            .from_host_f32(&vec![const_val; 3 * 2 * 24 * 24], [1, 3, 2, 24, 24])
            .unwrap();
        let mut rows = Vec::new();
        for (&ys, &yl) in y_plan.starts.iter().zip(y_plan.lengths.iter()) {
            let mut row = Vec::new();
            for (&xs, &xl) in x_plan.starts.iter().zip(x_plan.lengths.iter()) {
                row.push(
                    full5
                        .narrow(3, ys, yl)
                        .unwrap()
                        .narrow(4, xs, xl)
                        .unwrap()
                        .contiguous(&ctx)
                        .unwrap(),
                );
            }
            rows.push(row);
        }
        let stitched5 = stitch_tiles(&ctx, &rows, &y_plan.overlaps, &x_plan.overlaps).unwrap();
        assert_eq!(stitched5.shape(), &[1, 3, 2, 24, 24]);
        let vals = ctx.to_host_f32(&stitched5).unwrap();
        assert!(vals.iter().all(|&v| (v - const_val).abs() < 1e-5));
    }

    // ------------------------------------------------------------------------
    // 2. Temporal Window Plan & 17<->5 Crossfade Weight Tests
    // ------------------------------------------------------------------------

    #[test]
    fn temporal_decode_plan_and_crossfade_weights() {
        // 5-frame crossfade weights must sum to 1.0 at every position.
        let (wa, wb) = linear_blend_weights(FRAME_OVERLAP);
        assert_eq!(wa.len(), 5);
        assert_eq!(wb.len(), 5);
        for (a, b) in wa.iter().zip(wb.iter()) {
            assert!((a + b - 1.0).abs() < 1e-6);
        }
        assert!((wa[0] - 1.0).abs() < 1e-6);
        assert!((wb[0] - 0.0).abs() < 1e-6);

        // 7 latents -> 1 window [0..7], 22 frames (17 + 5)
        let p7 = TemporalDecodePlan::canonical(7).unwrap();
        assert_eq!(p7.tokens_chunk_size, 5);
        assert_eq!(p7.token_overlap, 2);
        assert_eq!(p7.frame_pre_padding, 3);
        assert_eq!(p7.frame_overlap, 5);
        assert_eq!(p7.pad_tokens, 0);
        assert_eq!(p7.pad_frames, 0);
        assert_eq!(p7.windows.len(), 1);
        assert_eq!((p7.windows[0].latent_start, p7.windows[0].latent_end), (0, 7));
        assert_eq!(p7.output_frames, 22);

        // 12 latents -> 2 windows [0..7], [5..12], 39 frames (17 + 17 + 5)
        let p12 = TemporalDecodePlan::canonical(12).unwrap();
        assert_eq!(p12.windows.len(), 2);
        assert_eq!((p12.windows[0].latent_start, p12.windows[0].latent_end), (0, 7));
        assert_eq!((p12.windows[1].latent_start, p12.windows[1].latent_end), (5, 12));
        assert_eq!(p12.output_frames, 39);

        // 37 latents (5s = 124 frames) and 107 latents (15s = 362 frames)
        let p37 = TemporalDecodePlan::canonical(37).unwrap();
        assert_eq!(p37.windows.len(), 7);
        assert_eq!(p37.pad_tokens, 0);
        assert_eq!(p37.output_frames, 124);

        let p107 = TemporalDecodePlan::canonical(107).unwrap();
        assert_eq!(p107.windows.len(), 21);
        assert_eq!(p107.pad_tokens, 0);
        assert_eq!(p107.output_frames, 362);

        // Non-aligned 8 latents -> padded to 12, 13 pad frames trimmed -> 26 frames (22 + 4)
        let p8 = TemporalDecodePlan::canonical(8).unwrap();
        assert_eq!(p8.pad_tokens, 4);
        assert_eq!(p8.pad_frames, 13);
        assert_eq!(p8.output_frames, 26);

        // Tiny aligned 2 latents -> 5 frames (1 + 4)
        let p2 = TemporalDecodePlan::canonical(2).unwrap();
        assert_eq!(p2.windows.len(), 1);
        assert_eq!(p2.output_frames, 5);

        // Verify exact 1/4/4/4/4 VAE phase pattern across 10 latent indices.
        let spans: Vec<usize> = (0..10).map(|i| p37.latent_frame_span(i)).collect();
        assert_eq!(spans, vec![1, 4, 4, 4, 4, 1, 4, 4, 4, 4]);

        // Negative test: token_drop >= tokens_chunk_size must fail loudly.
        assert!(matches!(
            TemporalDecodePlan::with_params(12, 17, 4, 5),
            Err(crate::MinimaxH3Error::Geometry(_))
        ));
        assert!(matches!(
            TemporalDecodePlan::with_params(12, 17, 4, 7),
            Err(crate::MinimaxH3Error::Geometry(_))
        ));
    }

    // ------------------------------------------------------------------------
    // 3. Normalization, FP16 Round-Trip & Deterministic Posterior Tests
    // ------------------------------------------------------------------------

    #[test]
    fn normalization_fp16_roundtrip_and_posterior_determinism() {
        // Latent normalize <-> denormalize round-trip across 24 channels.
        let stats = LatentStats::h3_video();
        let orig: Vec<f32> = (0..24 * 6).map(|i| ((i as f32) * 0.17).sin() * 2.5).collect();
        let mut buf = orig.clone();
        stats.normalize_slice_in_place(&mut buf, 1).unwrap();
        stats.denormalize_slice_in_place(&mut buf, 1).unwrap();
        for (a, b) in orig.iter().zip(buf.iter()) {
            assert!((a - b).abs() < 1e-5, "latent round-trip mismatch: {a} vs {b}");
        }

        // ImageNet RGB8 normalize <-> denormalize exact 0-LSB round-trip across all 0..=255 bytes.
        let rgb8: Vec<u8> = (0..(256 * 3)).map(|i| (i % 256) as u8).collect();
        let norm = normalize_rgb8_frames_to_ncthw(&rgb8, 1, 16, 16).unwrap();
        let back = denormalize_ncthw_to_rgb8_frames(&norm, 1, 16, 16).unwrap();
        assert_eq!(back, rgb8, "RGB8 normalize/denormalize must round-trip with 0-LSB error");

        // FP16 round-trip & IEEE-754 binary16 RNE subnormal / boundary bit-exact tests.
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert_eq!(f16_bits_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
        assert_eq!(round_trip_f16_f32(-1.5), -1.5);
        assert!((round_trip_f16_f32(std::f32::consts::PI) - 3.140_625).abs() < 1e-6);

        let two_m25 = 2.0f32.powi(-25);
        assert_eq!(f32_to_f16_bits(two_m25), 0x0000); // exact tie -> even 0
        assert_eq!(f32_to_f16_bits(-two_m25), 0x8000); // exact tie -> even -0
        assert_eq!(f32_to_f16_bits(1.5 * two_m25), 0x0001); // > 2^-25 -> smallest +subnormal
        assert_eq!(f32_to_f16_bits(-1.5 * two_m25), 0x8001); // < -2^-25 -> smallest -subnormal
        assert_eq!(f16_bits_to_f32(0x0001), 2.0f32.powi(-24));
        assert_eq!(f16_bits_to_f32(0x8001), -2.0f32.powi(-24));

        assert_eq!(f32_to_f16_bits(65_504.0), 0x7BFF); // max finite binary16
        assert_eq!(f32_to_f16_bits(65_520.0), 0x7C00); // RNE tie-to-even overflows to +Inf
        assert!(round_trip_f16_f32(65_520.0).is_infinite());
        assert!(round_trip_f16_f32(100_000.0).is_infinite());
        assert_eq!(round_trip_f16_f32(1e-9), 0.0);

        let nan_bits = f32_to_f16_bits(f32::NAN);
        assert_eq!(nan_bits & 0x7C00, 0x7C00);
        assert_ne!(nan_bits & 0x03FF, 0);
        assert!(f16_bits_to_f32(nan_bits).is_nan());

        // Deterministic posterior sampling with seed=42 and logvar clamping to [-30, 20].
        let moments = vec![
            1.0f32, -2.0, 0.5, 0.25, // mean (2 channels x 2 elems)
            -100.0, 0.0, 0.0, 100.0, // logvar (clamped to [-30, 20])
        ];
        let s1 = sample_posterior_f32(&moments, 1, 2, 2, CONDITION_POSTERIOR_SEED).unwrap();
        let s2 = sample_posterior_f32(&moments, 1, 2, 2, CONDITION_POSTERIOR_SEED).unwrap();
        assert_eq!(s1, s2, "seed=42 posterior sample must be bit-identical");
        assert!(s1.iter().all(|v| v.is_finite()), "clamped logvar must stay finite");
        // With logvar = -30, std = exp(-15) ~= 3e-7 -> sample ~= mean = 1.0.
        assert!((s1[0] - 1.0).abs() < 1e-4);
    }

    // ------------------------------------------------------------------------
    // 4. Synthetic H3VaeEncoder Forward, Causality & Time-Isolation Tests
    // ------------------------------------------------------------------------

    #[test]
    fn encoder_tiny_forward_t1_t5_causality_and_condition_encode() {
        let cfg = tiny_encoder_config();
        let loader = WeightLoader::synthetic(QuantLane::Bf16, 1337);
        let enc = H3VaeEncoder::load(cfg.clone(), &loader).unwrap();
        let ctx = StepCtx::new(32 * 1024 * 1024);

        // A. Single-frame image (T=1): [1, 3, 1, 16, 16] -> [1, 8, 1, 4, 4]
        let img_data: Vec<f32> = (0..3 * 16 * 16).map(|i| ((i as f32) * 0.07).sin()).collect();
        let x_img = ctx.from_host_f32(&img_data, [1, 3, 1, 16, 16]).unwrap();
        let m_img = enc.encode_moments(&ctx, &x_img, false).unwrap();
        assert_eq!(m_img.shape(), &[1, 8, 1, 4, 4]);
        let m_img_vals = ctx.to_host_f32(&m_img).unwrap();
        assert!(m_img_vals.iter().all(|v| v.is_finite()));

        // 4D image wrapper matches 5D T=1 moments exactly!
        let x_img4 = ctx.from_host_f32(&img_data, [1, 3, 16, 16]).unwrap();
        let m_img4 = enc.encode_image_moments(&ctx, &x_img4, false).unwrap();
        assert_eq!(m_img4.shape(), &[1, 8, 4, 4]);
        assert_eq!(ctx.to_host_f32(&m_img4).unwrap(), m_img_vals);

        // B. Multi-frame video (T=5, clip_length=5, token_drop=1):
        //    untiled clip [1, 3, 5, 16, 16] -> temporal 2*2 downsample ceil(ceil(5/2)/2) = 2 latents;
        //    after dropping token_drop=1 -> [1, 8, 1, 4, 4].
        let vid_len = 3 * 5 * 16 * 16;
        let vid_data: Vec<f32> = (0..vid_len).map(|i| ((i as f32) * 0.03).cos()).collect();
        let x_vid = ctx.from_host_f32(&vid_data, [1, 3, 5, 16, 16]).unwrap();
        let clip_raw = enc.encode_clip(&ctx, &x_vid, false).unwrap();
        assert_eq!(clip_raw.shape(), &[1, 8, 2, 4, 4]);
        let vid_moments = enc.encode_moments(&ctx, &x_vid, false).unwrap();
        assert_eq!(vid_moments.shape(), &[1, 8, 1, 4, 4]);

        // C. Strict causality + time-isolated GroupNorm test:
        //    Perturb ONLY future frames t >= 1 (specifically t = 4) and verify t = 0 output
        //    is BIT-IDENTICAL (zero temporal leakage from future frames via conv OR GroupNorm!).
        let mut vid_perturbed = vid_data.clone();
        let hw = 16 * 16;
        for c in 0..3 {
            for t in 1..5 {
                let base = (c * 5 + t) * hw;
                for p in 0..hw {
                    vid_perturbed[base + p] += 9.5;
                }
            }
        }
        let x_vid_p = ctx.from_host_f32(&vid_perturbed, [1, 3, 5, 16, 16]).unwrap();
        let clip_raw_p = enc.encode_clip(&ctx, &x_vid_p, false).unwrap();
        let t0_orig = ctx
            .to_host_f32(&clip_raw.narrow(2, 0, 1).unwrap().contiguous(&ctx).unwrap())
            .unwrap();
        let t0_pert = ctx
            .to_host_f32(&clip_raw_p.narrow(2, 0, 1).unwrap().contiguous(&ctx).unwrap())
            .unwrap();
        let max_causal_diff = t0_orig
            .iter()
            .zip(t0_pert.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_causal_diff < 1e-6,
            "causal 3D encoder leaked future frames into t=0 (diff={max_causal_diff})"
        );

        // D. Condition encode (seed=42 + FP16 round-trip + normalize) determinism.
        let cond1 = enc
            .encode_condition(&ctx, &x_img, false, Some(CONDITION_POSTERIOR_SEED))
            .unwrap();
        let cond2 = enc
            .encode_condition(&ctx, &x_img, false, Some(CONDITION_POSTERIOR_SEED))
            .unwrap();
        assert_eq!(cond1.shape(), &[1, 4, 1, 4, 4]);
        assert_eq!(ctx.to_host_f32(&cond1).unwrap(), ctx.to_host_f32(&cond2).unwrap());

        // E. Tiled encode over a 24x24 frame (2x2 grid of 16x16 tiles, 8px overlap -> 2px latent overlap).
        let big_img: Vec<f32> = (0..3 * 24 * 24).map(|i| ((i as f32) * 0.05).sin()).collect();
        let x_big = ctx.from_host_f32(&big_img, [1, 3, 1, 24, 24]).unwrap();
        let tiled = enc.encode_moments(&ctx, &x_big, true).unwrap();
        assert_eq!(tiled.shape(), &[1, 8, 1, 6, 6]);
        assert!(ctx.to_host_f32(&tiled).unwrap().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn encoder_multi_tile_multi_frame_rewinds_outer_scratch_to_zero() {
        let mut cfg = tiny_encoder_config();
        // Multi-tile batch size > 1 so we also verify multi-frame (T > 1) forces 1-tile-at-a-time.
        cfg.tile_batch_size = 4;
        let loader = WeightLoader::synthetic(QuantLane::Bf16, 4242);
        let enc = H3VaeEncoder::load(cfg, &loader).unwrap();
        let ctx = StepCtx::new(32 * 1024 * 1024);

        // T=6 (> clip_length=5 => 2 temporal clips) × 24×24 (2×2 spatial tiles) = 8 tile passes.
        let data: Vec<f32> = (0..3 * 6 * 24 * 24)
            .map(|i| ((i as f32) * 0.03).sin())
            .collect();
        let x = ctx.from_host_f32(&data, [1, 3, 6, 24, 24]).unwrap();
        assert_eq!(ctx.scratch().cursor(), 0);

        let moments = enc.encode_moments(&ctx, &x, true).unwrap();
        assert_eq!(
            ctx.scratch().cursor(),
            0,
            "H3VaeEncoder::encode_moments must rewind 100% of outer scratch across multi-tile multi-frame video clips"
        );
        // 2 clips × 2 latents/clip - token_drop(1) = 3 latent frames, 24/4 = 6 spatial.
        assert_eq!(moments.shape(), &[1, 8, 3, 6, 6]);
        let vals = ctx.to_host_f32(&moments).unwrap();
        assert!(vals.iter().all(|v| v.is_finite()));
    }

    // ------------------------------------------------------------------------
    // 5. Parameterized H3ViTDecoder Tests (Video3d, Image2d, PH3Image3d)
    // ------------------------------------------------------------------------

    #[test]
    fn decoder_all_three_modes_forward_rope_and_tile_batching_parity() {
        // Test all 3 modes: Video3d, Image2d, PH3Image3d.
        for mode in [
            H3DecoderMode::Video3d,
            H3DecoderMode::Image2d,
            H3DecoderMode::PH3Image3d,
        ] {
            let mut cfg_b1 = tiny_decoder_config(mode);
            cfg_b1.tile_batch_size = 1;
            let mut cfg_b4 = tiny_decoder_config(mode);
            cfg_b4.tile_batch_size = 4;

            let loader1 = WeightLoader::synthetic(QuantLane::Bf16, 2026);
            let loader4 = WeightLoader::synthetic(QuantLane::Bf16, 2026);
            let mut dec_b1 = H3ViTDecoder::load(cfg_b1, &loader1).unwrap();
            let mut dec_b4 = H3ViTDecoder::load(cfg_b4, &loader4).unwrap();

            let mut ctx = StepCtx::new(64 * 1024 * 1024);

            // Verify RoPE table shape & mode-specific axis count / PH3 fixed frame position.
            let rope = dec_b1.build_rope_table(&ctx, 2, 4, 4).unwrap();
            let expected_rot = match mode {
                H3DecoderMode::Image2d => 4,
                H3DecoderMode::Video3d | H3DecoderMode::PH3Image3d => 6,
            };
            let expected_seq = match mode {
                H3DecoderMode::Image2d => 16,
                H3DecoderMode::Video3d | H3DecoderMode::PH3Image3d => 32,
            };
            assert_eq!(rope.rotary_dim(), expected_rot);
            assert_eq!(rope.seq_len(), expected_seq);
            if mode == H3DecoderMode::PH3Image3d {
                // Every frame must share identical temporal rotary angles (`PH3_IMAGE_FRAME_POSITION`).
                let cos_vals = ctx.to_host_f32(rope.cos()).unwrap();
                let half = expected_rot / 2;
                let frame0_t = cos_vals[0];
                let frame1_t = cos_vals[16 * half];
                assert!((frame0_t - frame1_t).abs() < 1e-6);
                let expected_t_cos = (2.0 * std::f64::consts::PI * PH3_IMAGE_FRAME_POSITION).cos() as f32;
                assert!((frame0_t - expected_t_cos).abs() < 1e-5);
            }

            // Build a 6x6 latent grid (= 12x12 pixels with patch_size_s=2; splits into 2x2 tiles of 8x8 px = 4x4 lat).
            let z = match mode {
                H3DecoderMode::Image2d => {
                    let data: Vec<f32> = (0..4 * 6 * 6).map(|i| ((i as f32) * 0.11).sin()).collect();
                    ctx.from_host_f32(&data, [1, 4, 6, 6]).unwrap()
                }
                H3DecoderMode::Video3d => {
                    let data: Vec<f32> =
                        (0..4 * 2 * 6 * 6).map(|i| ((i as f32) * 0.11).sin()).collect();
                    ctx.from_host_f32(&data, [1, 4, 2, 6, 6]).unwrap()
                }
                H3DecoderMode::PH3Image3d => {
                    let data: Vec<f32> =
                        (0..4 * 6 * 6).map(|i| ((i as f32) * 0.11).sin()).collect();
                    ctx.from_host_f32(&data, [1, 4, 1, 6, 6]).unwrap()
                }
            };

            // 1. Untiled decode works and produces exact output shape.
            let untiled = dec_b1.decode_clip(&mut ctx, &z, false).unwrap();
            match mode {
                H3DecoderMode::Image2d => assert_eq!(untiled.shape(), &[1, 3, 12, 12]),
                H3DecoderMode::Video3d => assert_eq!(untiled.shape(), &[1, 3, 8, 12, 12]),
                H3DecoderMode::PH3Image3d => assert_eq!(untiled.shape(), &[1, 3, 1, 12, 12]),
            }
            assert!(ctx.to_host_f32(&untiled).unwrap().iter().all(|v| v.is_finite()));

            // 2. Tiled decode with tile_batch_size=1 vs tile_batch_size=4 MUST be bit-identical!
            let tiled_b1 = dec_b1.decode_clip(&mut ctx, &z, true).unwrap();
            let tiled_b4 = dec_b4.decode_clip(&mut ctx, &z, true).unwrap();
            assert_eq!(tiled_b1.shape(), untiled.shape());
            assert_eq!(tiled_b4.shape(), untiled.shape());
            let v1 = ctx.to_host_f32(&tiled_b1).unwrap();
            let v4 = ctx.to_host_f32(&tiled_b4).unwrap();
            let max_diff = v1
                .iter()
                .zip(v4.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "mode={mode:?}: block-by-block tile_batch_size=1 vs 4 diverged by {max_diff}"
            );

            // 3. Single-tile decode (`4x4` latents = `8x8` pixels <= `tile_size = 8`) MUST match untiled bit-for-bit!
            let z_small = match mode {
                H3DecoderMode::Image2d => z.narrow(2, 0, 4).unwrap().narrow(3, 0, 4).unwrap().contiguous(&ctx).unwrap(),
                _ => z.narrow(3, 0, 4).unwrap().narrow(4, 0, 4).unwrap().contiguous(&ctx).unwrap(),
            };
            let s_tiled = dec_b4.decode_clip(&mut ctx, &z_small, true).unwrap();
            let s_untiled = dec_b4.decode_clip(&mut ctx, &z_small, false).unwrap();
            assert_eq!(
                ctx.to_host_f32(&s_tiled).unwrap(),
                ctx.to_host_f32(&s_untiled).unwrap()
            );

            // 4. Image RGB8 decode path for Image2d and PH3Image3d.
            if mode != H3DecoderMode::Video3d {
                let rgb = dec_b4.decode_image_rgb8(&mut ctx, &z_small, true).unwrap();
                assert_eq!(rgb.num_frames, 1);
                assert_eq!(rgb.height, 8);
                assert_eq!(rgb.width, 8);
                assert_eq!(rgb.data.len(), 8 * 8 * 3);
            }
        }
    }

    #[test]
    fn decoder_suffix_token_invariance_under_partial_rope() {
        let cfg = tiny_decoder_config(H3DecoderMode::Video3d);
        let loader = WeightLoader::synthetic(QuantLane::Bf16, 77);
        let dec = H3ViTDecoder::load(cfg.clone(), &loader).unwrap();
        let ctx = StepCtx::new(16 * 1024 * 1024);

        let frames = 2;
        let h = 2;
        let w = 2;
        let patches = frames * h * w; // 8
        let suffix = cfg.num_suffix_tokens(); // 5
        let seq = patches + suffix; // 13
        let heads = cfg.num_attention_heads;
        let head_dim = cfg.attention_head_dim;
        let rotary_dim = cfg.rotary_dim(); // 6 out of 8

        let rope = dec.build_rope_table(&ctx, frames, h, w).unwrap();
        let orig: Vec<f32> = (0..seq * heads * head_dim)
            .map(|i| ((i as f32) * 0.23 + 0.1).sin())
            .collect();
        let mut q = ctx.from_host_f32(&orig, [1, seq, heads, head_dim]).unwrap();
        let mut k = ctx.from_host_f32(&orig, [1, seq, heads, head_dim]).unwrap();

        rope.apply_qk_with_suffix_in_place(&ctx, &mut q, Some(&mut k), suffix)
            .unwrap();
        let q_after = ctx.to_host_f32(&q).unwrap();

        // Trailing 5 suffix tokens must be bit-identical (unrotated).
        for s in patches..seq {
            for hd in 0..heads * head_dim {
                let idx = s * heads * head_dim + hd;
                assert_eq!(
                    q_after[idx], orig[idx],
                    "suffix token {s} was unexpectedly rotated"
                );
            }
        }
        // Pass-through channels [rotary_dim..head_dim] of patch tokens must also be untouched!
        for s in 0..patches {
            for hi in 0..heads {
                for d in rotary_dim..head_dim {
                    let idx = (s * heads + hi) * head_dim + d;
                    assert_eq!(
                        q_after[idx], orig[idx],
                        "pass-through channel {d} of patch {s} was unexpectedly modified"
                    );
                }
            }
        }
    }

    #[test]
    fn decoder_streaming_video_decode_emits_exact_39_frames_and_rgb8_chunks() {
        let cfg = tiny_decoder_config(H3DecoderMode::Video3d);
        let loader = WeightLoader::synthetic(QuantLane::Bf16, 99);
        let mut dec = H3ViTDecoder::load(cfg, &loader).unwrap();
        let mut ctx = StepCtx::new(64 * 1024 * 1024);

        // T_lat = 12 -> 2 temporal windows ([0..7], [5..12]) -> chunks of [17, 17, 5] = 39 frames!
        let lat_data: Vec<f32> = (0..4 * 12 * 4 * 4)
            .map(|i| ((i as f32) * 0.09).sin())
            .collect();
        let z = ctx.from_host_f32(&lat_data, [1, 4, 12, 4, 4]).unwrap();

        let cursor_before = ctx.scratch().cursor();
        let mut chunk_lengths = Vec::new();
        let total = dec
            .decode_video_streaming(&mut ctx, &z, false, |c, chunk| {
                assert_eq!(chunk.dim(0)?, 1);
                assert_eq!(chunk.dim(1)?, 3);
                assert_eq!(chunk.dim(3)?, 8);
                assert_eq!(chunk.dim(4)?, 8);
                // Per-window scratch scope must rewind cleanly before emitting each chunk!
                assert_eq!(c.scratch().cursor(), cursor_before);
                chunk_lengths.push(chunk.dim(2)?);
                Ok(())
            })
            .unwrap();
        assert_eq!(total, 39);
        assert_eq!(chunk_lengths, vec![17, 17, 5]);
        assert_eq!(ctx.scratch().cursor(), cursor_before);

        let full = dec.decode_video(&mut ctx, &z, false).unwrap();
        assert_eq!(full.shape(), &[1, 3, 39, 8, 8]);

        let mut rgb_chunks = Vec::new();
        let rgb_total = dec
            .decode_video_streaming_rgb8(&mut ctx, &z, false, |chunk| {
                assert_eq!(chunk.height, 8);
                assert_eq!(chunk.width, 8);
                assert_eq!(chunk.data.len(), chunk.num_frames * 8 * 8 * 3);
                rgb_chunks.push(chunk.num_frames);
                Ok(())
            })
            .unwrap();
        assert_eq!(rgb_total, 39);
        assert_eq!(rgb_chunks, vec![17, 17, 5]);

        // Non-aligned T_lat = 8 -> padded to 12, 13 trailing frames held & trimmed -> 26 frames!
        let lat8: Vec<f32> = (0..4 * 8 * 4 * 4)
            .map(|i| ((i as f32) * 0.05).cos())
            .collect();
        let z8 = ctx.from_host_f32(&lat8, [1, 4, 8, 4, 4]).unwrap();
        let dec8 = dec.decode_video(&mut ctx, &z8, false).unwrap();
        assert_eq!(dec8.shape(), &[1, 3, 26, 8, 8]);

        // Mixed-precision BF16 activation path (FP32 RMSNorm + FP32 LayerScale + BF16 GEMMs).
        let lat2: Vec<f32> = (0..4 * 2 * 4 * 4)
            .map(|i| ((i as f32) * 0.13).sin())
            .collect();
        let z_bf16 = ctx.from_host_f32_as_bf16(&lat2, [1, 4, 2, 4, 4]).unwrap();
        assert_eq!(z_bf16.dtype(), DType::Bf16);
        let out_bf16 = dec.decode_clip(&mut ctx, &z_bf16, false).unwrap();
        assert_eq!(out_bf16.dtype(), DType::Bf16);
        assert_eq!(out_bf16.shape(), &[1, 3, 8, 8, 8]);
        assert!(ctx.to_host_f32(&out_bf16).unwrap().iter().all(|v| v.is_finite()));
    }

    // ------------------------------------------------------------------------
    // 6. Exact 703-Tensor Manifest Audit Against `minimax-h3.json`
    // ------------------------------------------------------------------------

    #[test]
    fn manifest_bijection_matches_minimax_h3_family_json_703_tensors() {
        let manifest = H3VideoVae::video_3d_manifest().unwrap();
        assert_eq!(
            manifest.weights.len(),
            H3_VIDEO_VAE_CANONICAL_TENSOR_COUNT,
            "expected exactly 703 canonical MiniMax-H3 VAE tensors"
        );

        // Verify Image2d and PH3Image3d manifests also validate cleanly.
        let img2d = H3VideoVae::image_2d_manifest().unwrap();
        assert_eq!(img2d.weights.len(), 118 + 2 + 2 + 1 + 24 * 16 + 2 + 2);
        let ph3 = H3VideoVae::ph3_image_3d_manifest().unwrap();
        assert_eq!(ph3.weights.len(), H3_VIDEO_VAE_CANONICAL_TENSOR_COUNT);

        // Verify exact key + shape bijection against `crates/tensorfs/families/minimax-h3.json`.
        let json_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tensorfs/families/minimax-h3.json");
        assert!(
            json_path.exists(),
            "expected minimax-h3.json at {}",
            json_path.display()
        );
        let raw = std::fs::read_to_string(&json_path).unwrap();
        let doc: serde_json::Value = serde_json::from_str(&raw).unwrap();
        let json_keys = doc["components"]["vae"]["keys"]
            .as_array()
            .expect("minimax-h3.json missing components.vae.keys");
        assert_eq!(json_keys.len(), H3_VIDEO_VAE_CANONICAL_TENSOR_COUNT);

        let expected: BTreeMap<String, Vec<usize>> = json_keys
            .iter()
            .map(|entry| {
                let arr = entry.as_array().unwrap();
                let key = arr[0].as_str().unwrap().to_owned();
                let shape: Vec<usize> = arr[1]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as usize)
                    .collect();
                (key, shape)
            })
            .collect();

        let actual: BTreeMap<String, Vec<usize>> = manifest
            .weights
            .iter()
            .map(|w| (w.key.clone(), w.shape.as_slice().to_vec()))
            .collect();

        assert_eq!(actual.len(), expected.len(), "duplicate keys in manifest");
        for (k, exp_shape) in &expected {
            let got_shape = actual
                .get(k)
                .unwrap_or_else(|| panic!("manifest missing canonical key {k:?}"));
            assert_eq!(
                got_shape, exp_shape,
                "shape mismatch for {k:?}: manifest={got_shape:?} vs minimax-h3.json={exp_shape:?}"
            );
        }
        for k in actual.keys() {
            assert!(
                expected.contains_key(k),
                "manifest emitted unexpected extra key {k:?}"
            );
        }
    }

    #[test]
    fn unpatchify_exact_index_layout_matches_diffusers() {
        let ctx = StepCtx::new(16 * 1024 * 1024);
        let cfg = H3ViTDecoderConfig {
            mode: H3DecoderMode::Video3d,
            latent_channels: 4,
            out_channels: 3,
            num_layers: 1,
            num_attention_heads: 2,
            attention_head_dim: 8,
            ffn_mult: 2,
            num_register_tokens: 1,
            rope_theta: 100.0,
            rope_dim_ratio: 0.75,
            norm_eps: 1e-5,
            patch_size_t: 2,
            patch_size_s: 2,
            clip_length: 2,
            token_drop: 0,
            tile_size: 8,
            min_overlap: 2,
            tile_batch_size: 2,
            latents_mean: vec![0.0; 4],
            latents_std: vec![1.0; 4],
        };
        // Verify exact 8D unpatchify permutation on known unique token values:
        // Encode `(b, f, y, x, c, dt, dy, dx)` uniquely into every element.
        let (b, f, h, w, c, pt, ps) = (2usize, 2, 2, 3, 3, 2, 2);
        let num_patches = f * h * w;
        let patch_dim = c * pt * ps * ps;
        let mut tok = vec![0.0f32; b * num_patches * patch_dim];
        for bi in 0..b {
            for fi in 0..f {
                for yi in 0..h {
                    for xi in 0..w {
                        let t_idx = (fi * h + yi) * w + xi;
                        for ci in 0..c {
                            for dt in 0..pt {
                                for dy in 0..ps {
                                    for dx in 0..ps {
                                        let ch_idx = ((ci * pt + dt) * ps + dy) * ps + dx;
                                        let ot = fi * pt + dt;
                                        let oy = yi * ps + dy;
                                        let ox = xi * ps + dx;
                                        let tag = ((((bi * 10 + ci) * 10 + ot) * 10 + oy) * 10 + ox)
                                            as f32;
                                        tok[(bi * num_patches + t_idx) * patch_dim + ch_idx] = tag;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let tok_t = ctx.from_host_f32(&tok, [b, num_patches, patch_dim]).unwrap();
        let stage1 = tok_t
            .view([b, f, h * w, c, pt, ps * ps])
            .unwrap()
            .permute(&[0, 3, 1, 4, 2, 5])
            .unwrap()
            .contiguous(&ctx)
            .unwrap();
        let stage2 = stage1
            .view([b * c * f * pt, h, w, ps, ps])
            .unwrap()
            .permute(&[0, 1, 3, 2, 4])
            .unwrap()
            .contiguous(&ctx)
            .unwrap()
            .view([b, c, f * pt, h * ps, w * ps])
            .unwrap();
        let got = ctx.to_host_f32(&stage2).unwrap();
        for bi in 0..b {
            for ci in 0..c {
                for ot in 0..f * pt {
                    for oy in 0..h * ps {
                        for ox in 0..w * ps {
                            let idx = ((((bi * c + ci) * (f * pt) + ot) * (h * ps) + oy)
                                * (w * ps))
                                + ox;
                            let expected_tag =
                                ((((bi * 10 + ci) * 10 + ot) * 10 + oy) * 10 + ox) as f32;
                            assert_eq!(got[idx], expected_tag);
                        }
                    }
                }
            }
        }
        assert_eq!(cfg.proj_out_dim(), patch_dim);
    }

    #[test]
    fn combined_h3_video_vae_roundtrip_and_non_aligned_encode() {
        let enc_cfg = tiny_encoder_config();
        let dec_cfg = tiny_decoder_config(H3DecoderMode::Video3d);
        let loader = WeightLoader::synthetic(QuantLane::Bf16, 4242);
        let mut vae = H3VideoVae::load(enc_cfg, dec_cfg, &loader).unwrap();
        let mut ctx = StepCtx::new(64 * 1024 * 1024);

        // Non-aligned T = 7 frames with clip_length = 5 -> padded to 10 (2 clips -> 4 latents),
        // then drop token_drop = 1 -> 3 latents.
        let frames = 7;
        let data: Vec<f32> = (0..3 * frames * 16 * 16)
            .map(|i| ((i as f32) * 0.04).sin())
            .collect();
        let x = ctx.from_host_f32(&data, [1, 3, frames, 16, 16]).unwrap();
        let latents = vae
            .encoder
            .encode_condition(&ctx, &x, false, Some(CONDITION_POSTERIOR_SEED))
            .unwrap();
        assert_eq!(latents.shape(), &[1, 4, 3, 4, 4]);

        let mut total_bytes = 0usize;
        let emitted = vae
            .decoder
            .decode_video_streaming_rgb8(&mut ctx, &latents, false, |chunk| {
                total_bytes += chunk.data.len();
                Ok(())
            })
            .unwrap();
        // 3 latents in canonical 17/4/3 temporal phase -> 1 + 4 + 4 = 9 frames!
        assert_eq!(emitted, 9);
        assert_eq!(total_bytes, 9 * 8 * 8 * 3);
    }

    #[test]
    fn h3_vit_decoder_config_from_component_infers_dim_heads_and_layers() {
        use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Location, Tensor as TfsTensor};

        // 1. Canonical image_2d() defaults to 32 heads (dim = 2048), matching real AutoencoderKLMiniMaxH3Image.
        let def = H3ViTDecoderConfig::image_2d();
        assert_eq!(def.num_attention_heads, 32);
        assert_eq!(def.attention_head_dim, 64);
        assert_eq!(def.dim(), 2048);
        assert_eq!(def.num_layers, 24);

        let mk_t = |key: &str, shape: &[u64]| TfsTensor {
            key: key.to_owned(),
            dtype: Dtype::BF16,
            shape: shape.to_vec(),
            body: Body::Data(Location {
                chunk: 0,
                offset: 0,
                length: shape.iter().product::<u64>() * 2,
            }),
        };

        // 2. Real AutoencoderKLMiniMaxH3Image component with dim=2048 (32x64), 24 layers, 4 registers.
        let comp_2048 = Component {
            name: "vae_decoder".into(),
            class: ClassRef::new("diffusers", "0.36.0", "AutoencoderKLMiniMaxH3Image"),
            config: Config::new(),
            tensors: vec![
                mk_t("decoder.proj_in.weight", &[2048, 24]),
                mk_t("decoder.register_tokens", &[1, 4, 2048]),
                mk_t("decoder.transformer_blocks.0.ff.net.2.weight", &[2048, 8192]),
                mk_t("decoder.transformer_blocks.23.attn.to_q.weight", &[2048, 2048]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let cfg_2048 =
            H3ViTDecoderConfig::from_component(&comp_2048, H3DecoderMode::Image2d).unwrap();
        assert_eq!(cfg_2048.dim(), 2048);
        assert_eq!(cfg_2048.num_attention_heads, 32);
        assert_eq!(cfg_2048.num_layers, 24);
        assert_eq!(cfg_2048.num_register_tokens, 4);
        assert_eq!(cfg_2048.ffn_mult, 4);

        // 3. Smaller 16-head / 12-layer component infers dim=1024 and 12 layers from tensors even
        //    if default preset has 32 heads / 24 layers.
        let comp_1024 = Component {
            name: "vae_decoder".into(),
            class: ClassRef::new("diffusers", "0.36.0", "AutoencoderKLMiniMaxH3Image"),
            config: Config::new(),
            tensors: vec![
                mk_t("decoder.proj_in.weight", &[1024, 24]),
                mk_t("decoder.register_tokens", &[1, 2, 1024]),
                mk_t("decoder.transformer_blocks.0.ff.net.2.weight", &[1024, 2048]),
                mk_t("decoder.transformer_blocks.11.attn.to_q.weight", &[1024, 1024]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let cfg_1024 =
            H3ViTDecoderConfig::from_component(&comp_1024, H3DecoderMode::Image2d).unwrap();
        assert_eq!(cfg_1024.dim(), 1024);
        assert_eq!(cfg_1024.num_attention_heads, 16);
        assert_eq!(cfg_1024.num_layers, 12);
        assert_eq!(cfg_1024.num_register_tokens, 2);
        assert_eq!(cfg_1024.ffn_mult, 2);
    }

    #[test]
    fn consumer_int8_h3_video_vae_gating_respects_tokens_mode_arch_and_profile() {
        use strassen::adapter::{InferenceProfile, QuantPolicy, QuantPreference};
        use strassen::SmArch;

        assert_eq!(H3_VAE_INT8_MIN_TILE_TOKENS, 1024);

        // Consumer/prosumer arches: Sm80, Sm86, Sm89, Sm120, Sm121.
        for arch in [
            SmArch::Sm80,
            SmArch::Sm86,
            SmArch::Sm89,
            SmArch::Sm120,
            SmArch::Sm121,
        ] {
            assert!(is_consumer_int8_vae_arch(arch));
            // 1,797-token Video3d tile under Fast/Aggressive engages QuantPolicy::auto() (int8.convrot).
            assert_eq!(
                resolve_h3_vae_quant_policy(
                    H3DecoderMode::Video3d,
                    1797,
                    InferenceProfile::Fast,
                    arch
                )
                .preference,
                QuantPreference::Auto
            );
            assert_eq!(
                resolve_h3_vae_quant_policy(
                    H3DecoderMode::Video3d,
                    1797,
                    InferenceProfile::Aggressive,
                    arch
                )
                .preference,
                QuantPreference::Auto
            );
            // Default Quality & Exact MUST stay 16-bit lossless even on 1,797-token Video3d tiles!
            assert_eq!(
                resolve_h3_vae_quant_policy(
                    H3DecoderMode::Video3d,
                    1797,
                    InferenceProfile::Quality,
                    arch
                ),
                QuantPolicy::force_bf16()
            );
            assert_eq!(
                resolve_h3_vae_quant_policy(
                    H3DecoderMode::Video3d,
                    1797,
                    InferenceProfile::Exact,
                    arch
                ),
                QuantPolicy::force_bf16()
            );
            // 261-token Image2d / PH3Image3d tiles ALWAYS stay 16-bit even under Fast/Aggressive!
            assert_eq!(
                resolve_h3_vae_quant_policy(
                    H3DecoderMode::Image2d,
                    261,
                    InferenceProfile::Fast,
                    arch
                ),
                QuantPolicy::force_bf16()
            );
            assert_eq!(
                resolve_h3_vae_quant_policy(
                    H3DecoderMode::PH3Image3d,
                    261,
                    InferenceProfile::Aggressive,
                    arch
                ),
                QuantPolicy::force_bf16()
            );
            // Small Video3d tiles (< 1024 tokens) stay 16-bit when weights are BF16...
            assert_eq!(
                resolve_h3_vae_quant_policy(
                    H3DecoderMode::Video3d,
                    1023,
                    InferenceProfile::Fast,
                    arch
                ),
                QuantPolicy::force_bf16()
            );
            assert_eq!(
                resolve_h3_vae_block_quant_policy(
                    H3DecoderMode::Video3d,
                    517,
                    InferenceProfile::Fast,
                    arch,
                    false
                ),
                QuantPolicy::force_bf16()
            );
            // ...but when a Video3d decoder was loaded as `Int8ConvRot` (`DType::I8`, no BF16
            // copy), short temporal tail chunks (`T <= 3` -> `seq_len = 517 < 1024`) MUST keep
            // `QuantPolicy::auto()` so `Linear` never routes `DType::I8` weights into `linear_bf16`!
            assert_eq!(
                resolve_h3_vae_block_quant_policy(
                    H3DecoderMode::Video3d,
                    517,
                    InferenceProfile::Fast,
                    arch,
                    true
                )
                .preference,
                QuantPreference::Auto
            );
            assert_eq!(
                resolve_h3_vae_block_quant_policy(
                    H3DecoderMode::Video3d,
                    261,
                    InferenceProfile::Aggressive,
                    arch,
                    true
                )
                .preference,
                QuantPreference::Auto
            );
        }

        // Datacenter arches (Sm90, Sm100, Sm103) ALWAYS stay 16-bit even for 1,797-token Video3d!
        for arch in [SmArch::Sm90, SmArch::Sm100, SmArch::Sm103] {
            assert!(!is_consumer_int8_vae_arch(arch));
            assert_eq!(
                resolve_h3_vae_quant_policy(
                    H3DecoderMode::Video3d,
                    1797,
                    InferenceProfile::Fast,
                    arch
                ),
                QuantPolicy::force_bf16()
            );
            assert_eq!(
                resolve_h3_vae_quant_policy(
                    H3DecoderMode::Video3d,
                    1797,
                    InferenceProfile::Aggressive,
                    arch
                ),
                QuantPolicy::force_bf16()
            );
        }
    }

    #[test]
    fn decoder_norm1_norm2_use_bf16_weights_while_layer_scales_stay_fp32() {
        let cfg = tiny_decoder_config(H3DecoderMode::Video3d);
        let loader = WeightLoader::synthetic(QuantLane::Bf16, 4242);
        let dec = H3ViTDecoder::load(cfg, &loader).unwrap();
        for idx in 0..dec.blocks.len() {
            let blk = dec.blocks.get(idx).unwrap();
            assert_eq!(
                blk.norm1.weight.as_ref().unwrap().dtype,
                DType::Bf16,
                "norm1 must load in Bf16 to hit rms_norm_fp32_preserve_dtype zero-cast CUDA path"
            );
            assert_eq!(
                blk.norm2.weight.as_ref().unwrap().dtype,
                DType::Bf16,
                "norm2 must load in Bf16 to hit rms_norm_fp32_preserve_dtype zero-cast CUDA path"
            );
            assert_eq!(blk.scale1.scale.dtype, DType::F32);
            assert_eq!(blk.scale2.scale.dtype, DType::F32);
        }

        // Direct F32 activation path with Bf16 `norm1`/`norm2` weights stays finite and in F32.
        let mut dec_f32 = dec;
        let mut ctx_f32 = StepCtx::new(64 * 1024 * 1024);
        let mut rng_f32 = tiling::DeterministicNormalRng::new(131);
        let lat_f32_vals = rng_f32.next_gaussian_vec(4 * 2 * 4 * 4);
        let z_f32 = ctx_f32.from_host_f32(&lat_f32_vals, [1, 4, 2, 4, 4]).unwrap();
        let out_f32 = dec_f32
            .decode_clip_with_plan(&mut ctx_f32, &z_f32, H3SpatialDecodePlan::Untiled)
            .unwrap();
        assert_eq!(out_f32.dtype(), DType::F32);
        assert!(
            ctx_f32
                .to_host_f32(&out_f32)
                .unwrap()
                .iter()
                .all(|v| v.is_finite())
        );
        assert!(dec_f32.cached_graph_geometry_hash().is_none());
    }

    #[test]
    fn decoder_adaptive_tiling_plan_and_graph_state_lifecycle() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let prod_cfg = H3ViTDecoderConfig::video_3d();

        // 1. 768×1344 on 80 GB H100 (e.g. 50 GiB free or 20 GiB free) selects Untiled;
        //    24 GB consumer GPU with ~3 GiB free safely picks canonical 256×256 tiles.
        let untiled_768p = estimate_h3_video_decode_working_set_bytes(
            &prod_cfg,
            768,
            1344,
            H3SpatialDecodePlan::Untiled,
            50 * GIB,
        );
        let tiled256_768p = estimate_h3_video_decode_working_set_bytes(
            &prod_cfg,
            768,
            1344,
            H3SpatialDecodePlan::canonical(),
            3 * GIB,
        );
        assert!(untiled_768p < 20 * GIB, "768p untiled estimate too large: {untiled_768p}");
        assert!(tiled256_768p < 3 * GIB, "768p 256px tiled estimate too large: {tiled256_768p}");
        assert_eq!(
            select_h3_video_decode_tiling(&prod_cfg, 768, 1344, 50 * GIB),
            H3SpatialDecodePlan::Untiled
        );
        assert_eq!(
            select_h3_video_decode_tiling(&prod_cfg, 768, 1344, 2 * GIB),
            H3SpatialDecodePlan::canonical()
        );
        assert_eq!(
            select_h3_video_decode_tiling(&prod_cfg, 768, 1344, 0),
            H3SpatialDecodePlan::canonical()
        );

        // 2. Intermediate free VRAM at high resolution (1536×2560): prefers 512×512 over 256×256
        //    when untiled exceeds free VRAM.
        let untiled_1536p = estimate_h3_video_decode_working_set_bytes(
            &prod_cfg,
            1536,
            2560,
            H3SpatialDecodePlan::Untiled,
            16 * GIB,
        );
        let probe_free = untiled_1536p - 1;
        let large_1536p = estimate_h3_video_decode_working_set_bytes(
            &prod_cfg,
            1536,
            2560,
            H3SpatialDecodePlan::Tiled {
                tile_size: H3_VAE_LARGE_TILE_SIZE,
                min_overlap: MIN_OVERLAP,
            },
            probe_free,
        );
        assert!(
            large_1536p <= probe_free,
            "512px tiling ({large_1536p}) should fit under untiled peak ({probe_free}) at 1536p"
        );
        assert_eq!(
            select_h3_video_decode_tiling(&prod_cfg, 1536, 2560, probe_free),
            H3SpatialDecodePlan::Tiled {
                tile_size: H3_VAE_LARGE_TILE_SIZE,
                min_overlap: MIN_OVERLAP,
            }
        );

        // 3. StepGraph geometry state reuses across internal `decode_tiles_batch` calls,
        //    invalidates on spatial change / arena change / clear, and releases cleanly on exit
        //    from standalone `decode_clip_with_plan`, `decode_image_rgb8`, and streaming decode.
        let cfg = tiny_decoder_config(H3DecoderMode::Video3d);
        let loader = WeightLoader::synthetic(QuantLane::Bf16, 777);
        let mut dec = H3ViTDecoder::load(cfg, &loader).unwrap();
        let mut ctx_a = StepCtx::new(64 * 1024 * 1024);
        let mut rng = tiling::DeterministicNormalRng::new(91);
        let lat_a_vals = rng.next_gaussian_vec(4 * 5 * 6 * 6);
        let z_a = ctx_a.from_host_f32(&lat_a_vals, [1, 4, 5, 6, 6]).unwrap();

        let _ = dec.decode_tiles_batch(&mut ctx_a, &z_a).unwrap();
        let gh_a = dec
            .cached_graph_geometry_hash()
            .expect("decode_tiles_batch populates decoder graph state");

        // Second call with identical ctx + shape reuses the same geometry hash cleanly.
        let _ = dec.decode_tiles_batch(&mut ctx_a, &z_a).unwrap();
        assert_eq!(dec.cached_graph_geometry_hash(), Some(gh_a));

        // Different StepCtx (new arena_id) MUST produce a distinct geometry hash.
        let mut ctx_b = StepCtx::new(64 * 1024 * 1024);
        let z_b = ctx_b.from_host_f32(&lat_a_vals, [1, 4, 5, 6, 6]).unwrap();
        let _ = dec.decode_tiles_batch(&mut ctx_b, &z_b).unwrap();
        let gh_b = dec.cached_graph_geometry_hash().unwrap();
        assert_ne!(gh_a, gh_b, "arena_id change must invalidate cached graph geometry");

        // Different spatial dims MUST invalidate geometry hash.
        let lat_c_vals = rng.next_gaussian_vec(4 * 5 * 8 * 8);
        let z_c = ctx_b.from_host_f32(&lat_c_vals, [1, 4, 5, 8, 8]).unwrap();
        let _ = dec.decode_tiles_batch(&mut ctx_b, &z_c).unwrap();
        let gh_c = dec.cached_graph_geometry_hash().unwrap();
        assert_ne!(gh_b, gh_c, "spatial dimension change must invalidate cached graph geometry");

        // `clear_graph_state`, `decode_clip_with_plan`, `decode_video_streaming_with_plan`, and
        // `decode_image_rgb8` MUST all clear `graph_state` on exit.
        dec.clear_graph_state();
        assert!(dec.cached_graph_geometry_hash().is_none());

        for plan in [
            H3SpatialDecodePlan::Untiled,
            H3SpatialDecodePlan::Tiled {
                tile_size: 8,
                min_overlap: 2,
            },
        ] {
            let _ = dec.decode_clip_with_plan(&mut ctx_b, &z_c, plan).unwrap();
            assert!(
                dec.cached_graph_geometry_hash().is_none(),
                "decode_clip_with_plan({plan:?}) must clear graph_state on return"
            );
        }

        let mut chunks_untiled = 0usize;
        let frames_u = dec
            .decode_video_streaming_with_plan(
                &mut ctx_b,
                &z_c,
                H3SpatialDecodePlan::Untiled,
                |_, _| {
                    chunks_untiled += 1;
                    Ok(())
                },
            )
            .unwrap();
        assert!(chunks_untiled > 0 && frames_u > 0);
        assert!(
            dec.cached_graph_geometry_hash().is_none(),
            "decode_video_streaming_with_plan must release graph_state on return"
        );

        let img_cfg = tiny_decoder_config(H3DecoderMode::Image2d);
        let img_loader = WeightLoader::synthetic(QuantLane::Bf16, 778);
        let mut img_dec = H3ViTDecoder::load(img_cfg, &img_loader).unwrap();
        let mut img_ctx = StepCtx::new(64 * 1024 * 1024);
        let img_lat_vals = rng.next_gaussian_vec(4 * 6 * 6);
        let img_z = img_ctx.from_host_f32(&img_lat_vals, [1, 4, 6, 6]).unwrap();
        let _ = img_dec.decode_image_rgb8(&mut img_ctx, &img_z, false).unwrap();
        assert!(
            img_dec.cached_graph_geometry_hash().is_none(),
            "decode_image_rgb8 must release graph_state on return"
        );
    }

    #[test]
    fn image_modes_select_adaptive_untiled_large_and_canonical_tiling() {
        const GIB: u64 = 1024 * 1024 * 1024;
        for cfg in [H3ViTDecoderConfig::image_2d(), H3ViTDecoderConfig::ph3_image_3d()] {
            // 1. Default 4 MP (`2048×2048`): untiled when VRAM fits (e.g. 16 GiB free),
            //    canonical `256×256` when unknown (`0`) or ultra-tight (`512 MiB`).
            assert_eq!(
                select_h3_video_decode_tiling(&cfg, 2048, 2048, 16 * GIB),
                H3SpatialDecodePlan::Untiled
            );
            assert_eq!(
                select_h3_video_decode_tiling(&cfg, 2048, 2048, 0),
                H3SpatialDecodePlan::canonical()
            );
            assert_eq!(
                select_h3_video_decode_tiling(&cfg, 2048, 2048, 512 * 1024 * 1024),
                H3SpatialDecodePlan::canonical()
            );

            // 2. 8 MP (`2912×2912`): untiled on datacenter VRAM, `512×512` intermediate tier
            //    when untiled exceeds free VRAM, canonical `256×256` when VRAM is tight.
            let untiled_8mp = estimate_h3_video_decode_working_set_bytes(
                &cfg,
                2912,
                2912,
                H3SpatialDecodePlan::Untiled,
                16 * GIB,
            );
            assert_eq!(
                select_h3_video_decode_tiling(&cfg, 2912, 2912, untiled_8mp + GIB),
                H3SpatialDecodePlan::Untiled
            );
            assert_eq!(
                select_h3_video_decode_tiling(&cfg, 2912, 2912, untiled_8mp.saturating_sub(1)),
                H3SpatialDecodePlan::Tiled {
                    tile_size: H3_VAE_LARGE_TILE_SIZE,
                    min_overlap: MIN_OVERLAP,
                }
            );
        }
    }
}
