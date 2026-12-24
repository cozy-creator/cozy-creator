//! MiniMax-H3 Video/Image VAE constants, spatial/temporal tiling plans, and thin typed wrappers
//! over [`strassen_media::tiling`] for the 4-for-1 MiniMax-H3 VAE (`minimax-h3`,
//! `minimax-h3-image`, `p-h3-image`, and `orbit` / Regenerate-2K).

use serde::{Deserialize, Serialize};
pub use strassen_components::fixture::DeterministicNormalRng;
use strassen_media::tiling as media_tiling;
pub use strassen_media::tiling::{
    CausalTemporalEncodePlan as TemporalEncodePlan, CausalTemporalWindow as TemporalWindow,
    LatentStats, TileGridPlan, TilePlan, blend_f32, concat_axis_f32, f16_bits_to_f32,
    f32_to_f16_bits, linear_blend_weights, round_trip_f16_f32, round_trip_f16_slice,
    sample_posterior_f32, slice_axis_f32, stitch_batched_tiles_16bit_to_ncthw_f32,
    stitch_tiles_f32,
};

use crate::Result;

/// ImageNet RGB channel mean used by MiniMax-H3 VAE pixel normalization.
pub const PIXEL_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
/// ImageNet RGB channel standard deviation used by MiniMax-H3 VAE pixel normalization.
pub const PIXEL_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Default spatial tile size in pixel space (`256 × 256`).
pub const TILE_SIZE: usize = 256;
/// Minimum spatial overlap between neighboring tiles in pixel space (`64` px).
pub const MIN_OVERLAP: usize = 64;
/// Spatial compression ratio (`2 * 2 * 2 * 2 = 16`).
pub const SPATIAL_RATIO: usize = 16;
/// Temporal compression ratio for 3D video VAE (`1 * 2 * 2 * 1 * 1 * 1 = 4`).
pub const TEMPORAL_RATIO: usize = 4;

/// Pixel frames per encoder clip (`17`).
pub const CLIP_LENGTH: usize = 17;
/// Latent frames stepped per temporal decode chunk (`ceil(17 / 4) = 5`).
pub const TOKENS_CHUNK_SIZE: usize = 5;
/// Trailing latent frames dropped per video encode (`3`).
pub const TOKEN_DROP: usize = 3;
/// Latent overlap between adjacent temporal decode windows (`(-3) mod 5 = 2`).
pub const TOKEN_OVERLAP: usize = 2;
/// Latent frames per temporal decode window (`5 + 2 = 7`).
pub const TEMPORAL_WINDOW_TOKENS: usize = TOKENS_CHUNK_SIZE + TOKEN_OVERLAP;
/// Leading pixel frames trimmed from each decoded temporal chunk (`(-17) mod 4 = 3`).
pub const FRAME_PRE_PADDING: usize = 3;
/// Pixel frames linearly cross-faded between adjacent decoded `17`-frame windows (`2 * 4 - 3 = 5`).
pub const FRAME_OVERLAP: usize = 5;
/// Default latent channel count for MiniMax-H3 Video/Image VAE.
pub const DEFAULT_LATENT_CHANNELS: usize = 24;
/// Fixed deterministic seed used by Diffusers `encode_vae_condition` posterior sampling.
pub const CONDITION_POSTERIOR_SEED: u64 = 42;

/// Official per-channel `latents_mean` (24 channels) from `MiniMax-H3` `vae/config.json`.
pub const H3_VIDEO_LATENTS_MEAN: [f32; 24] = [
    0.858_090_34, -0.960_659_15, 1.066_164, -0.509_032_55, -0.272_758_2, -1.367_541_4,
    -0.255_325_5, -0.269_075_54, -0.537_684_1, -0.046_409_73, 0.665_737_03, 0.196_901_28,
    -0.546_060_8, -0.403_534_2, -0.236_830_25, 0.259_284_53, -0.301_339_45, 0.211_341_99,
    -1.120_684_9, 0.358_193_34, -0.042_251_438, 0.260_483, 0.228_640_93, 0.705_603_2,
];

/// Official per-channel `latents_std` (24 channels) from `MiniMax-H3` `vae/config.json`.
pub const H3_VIDEO_LATENTS_STD: [f32; 24] = [
    1.222_377_4, 1.276_726_4, 1.683_177_5, 1.754_945_5, 1.563_621_6, 2.194_143_5, 0.965_313_8,
    1.056_988_6, 0.841_948_9, 0.772_995_3, 1.895_593_8, 0.946_841_84, 0.799_680_95, 0.449_889,
    0.719_74, 0.693_629_3, 2.961_095, 2.769_42, 3.049_618_5, 2.108_805_4, 3.276_226_3, 3.162_735_7,
    2.281_681_3, 2.612_784_4,
];

/// Spatial tiling plan for the MiniMax-H3 ViT decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum H3SpatialDecodePlan {
    /// Valid ONLY when `pix_h <= cfg.tile_size && pix_w <= cfg.tile_size` (`<= 256 × 256`).
    Untiled,
    /// Canonical `256 × 256` spatial tiling with linear ramp stitching (`min_overlap = 64`).
    Tiled { tile_size: usize, min_overlap: usize },
}

impl H3SpatialDecodePlan {
    #[inline]
    pub const fn canonical() -> Self {
        Self::Tiled { tile_size: TILE_SIZE, min_overlap: MIN_OVERLAP }
    }

    #[inline]
    pub const fn is_tiled(self) -> bool {
        matches!(self, Self::Tiled { .. })
    }

    #[inline]
    pub const fn to_tile_spec(self) -> Option<(usize, usize)> {
        match self {
            Self::Untiled => None,
            Self::Tiled { tile_size, min_overlap } => Some((tile_size, min_overlap)),
        }
    }

    #[inline]
    pub const fn from_tile_spec(spec: Option<(usize, usize)>) -> Self {
        match spec {
            None => Self::Untiled,
            Some((tile_size, min_overlap)) => Self::Tiled { tile_size, min_overlap },
        }
    }
}

pub fn split_tiles(length: usize, align: usize) -> Result<TilePlan> {
    split_tiles_with(length, TILE_SIZE, MIN_OVERLAP, align)
}

pub fn split_tiles_with(length: usize, tile_size: usize, min_overlap: usize, align: usize) -> Result<TilePlan> {
    media_tiling::split_tiles_aligned(length, tile_size, min_overlap, align).map_err(Into::into)
}

/// Complete deterministic streaming temporal decode plan matching Diffusers
/// `AutoencoderKLMiniMaxH3._decode`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TemporalDecodePlan(pub media_tiling::CausalTemporalDecodePlan);

impl std::ops::Deref for TemporalDecodePlan {
    type Target = media_tiling::CausalTemporalDecodePlan;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl TemporalDecodePlan {
    pub fn canonical(num_latents: usize) -> Result<Self> {
        Self::with_params(num_latents, CLIP_LENGTH, TEMPORAL_RATIO, TOKEN_DROP)
    }

    pub fn with_params(
        num_latents: usize,
        clip_length: usize,
        temporal_ratio: usize,
        token_drop: usize,
    ) -> Result<Self> {
        media_tiling::CausalTemporalDecodePlan::with_params(
            num_latents,
            clip_length,
            temporal_ratio,
            token_drop,
        )
        .map(Self)
        .map_err(Into::into)
    }
}

/// Canonical 24-channel MiniMax-H3 video VAE latent statistics.
pub fn h3_video_latent_stats() -> LatentStats {
    LatentStats { mean: H3_VIDEO_LATENTS_MEAN.to_vec(), std: H3_VIDEO_LATENTS_STD.to_vec() }
}

pub fn normalize_rgb8_frames_to_ncthw(rgb8: &[u8], frames: usize, height: usize, width: usize) -> Result<Vec<f32>> {
    media_tiling::normalize_rgb8_frames_to_ncthw(rgb8, frames, height, width, PIXEL_MEAN, PIXEL_STD)
        .map_err(Into::into)
}

pub fn denormalize_ncthw_to_rgb8_frames(ncthw: &[f32], frames: usize, height: usize, width: usize) -> Result<Vec<u8>> {
    media_tiling::denormalize_ncthw_to_rgb8_frames(ncthw, frames, height, width, PIXEL_MEAN, PIXEL_STD)
        .map_err(Into::into)
}

/// Fast Rayon 3×65,536 LUT conversion of contiguous ImageNet BF16 `[1, 3, T, H, W]` bytes to `RGB8`.
pub fn denormalize_bf16_ncthw_bytes_to_rgb8_frames(
    raw_bf16: &[u8],
    frames: usize,
    height: usize,
    width: usize,
) -> Result<Vec<u8>> {
    media_tiling::denormalize_bf16_ncthw_bytes_to_rgb8_frames(
        raw_bf16, frames, height, width, PIXEL_MEAN, PIXEL_STD,
    )
    .map_err(Into::into)
}
