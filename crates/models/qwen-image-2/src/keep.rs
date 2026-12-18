//! Re-exports of the shared edit-preservation post-process moved to
//! [`strassen_media::edit_preserve`] (`cm-005` MD-11), plus the Qwen-Image 2.1
//! VAE postprocess wrapper [`keep_unchanged_and_postprocess`].

pub use strassen_media::edit_preserve::{
    KEEP_ALIGNED_GAIN, KEEP_BLUR_SIGMA, KEEP_CHANGED_DELTA_E, KEEP_GLOBAL_FRACTION,
    KEEP_GLOBAL_SHIFT, KEEP_GROW_FRACTION, KEEP_MAX_UPSCALE, KEEP_MEASURE_SIDE, KEEP_MIN_STILL,
    KEEP_RATIO_TOLERANCE, KEEP_STILL_DELTA_E, KEEP_TRANSPARENT_THRESHOLD, KeepUnchangedConfig,
    Kept, SourceImage, is_transparent, keep_unchanged, keep_unchanged_with_config,
    preserve_unchanged_rgb8,
};

use crate::Result;
use crate::vae::{DecodedImage, postprocess_decoded_nchw_f32};

/// Apply [`keep_unchanged`] to a raw decoded `[C, H, W]` F32 canvas and run Qwen-Image 2.1's
/// RGBA/RGB postprocess (`postprocess_decoded_nchw_f32`), returning the final [`DecodedImage`]
/// and [`Kept`] telemetry.
pub fn keep_unchanged_and_postprocess(
    picture: &SourceImage,
    decoded_chw: &[f32],
    channels: usize,
    height: usize,
    width: usize,
) -> Result<(DecodedImage, Kept)> {
    let (blended, kept) = keep_unchanged(picture, decoded_chw, channels, height, width)?;
    let image = postprocess_decoded_nchw_f32(&blended, channels, height, width)?;
    Ok((image, kept))
}
