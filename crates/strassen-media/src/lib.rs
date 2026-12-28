//! Thin pure-Rust media I/O leaf crate for Cozy's Rust model runtimes.
//!
//! Strictly `#![forbid(unsafe_code)]`, `#![deny(unreachable_pub)]`, zero GPU/ML/async
//! dependencies (`strassen`, `varena`, `tensorfs`, `tokio`, `cuda` are all excluded):
//! - [`rational`]: Exact reduced `Rational` (`i64 / i64`, `den > 0`) for zero-drift A/V clocks.
//! - [`image`]: `RgbImage`/`RgbaImage`, PNG RGB/RGBA, RFC 9649 lossless `VP8L` WebP, PPM `P6`,
//!   float-domain `PixelIntegrityStats`, NCHW/HWC conversions, and hardened `ffmpeg` decode.
//! - [`resize`]: Lanczos-3 (flat `AxisWeights`), bilinear, Catmull-Rom bicubic, area/box
//!   resizers with explicit [`RoundingMode`], plus crop/restore/replicate-pad helpers.
//! - [`aspect`]: `W:H` aspect parsing, aspect-ratio grid snapping/fitting, short-edge bounding,
//!   and 1080p/1440p/2160p resolution tier sizing.
//! - [`mask`]: Separable dilation, box blur, Gaussian blur, feathered inpaint masking, area
//!   mask downsampling, `padding_mask_crop`, compositors, and `AlphaMatte`.
//! - [`tiling`]: All three exact 2D/3D tile planners & ramps (centered, open, endpoint),
//!   causal temporal VAE decode/encode plans, and normalized temporal window blending.
//! - [`mux`]: Linear RGB8 & equal-power stereo audio crossfaders, shot-cut detector, WAV PCM
//!   decoder, and (under `feature = "ffmpeg"`) hardened BT.709 H.264/AAC [`Mp4StreamWriter`] and
//!   [`Mp4Reader`].
//! - [`splice`]: [`splice_video`] puts a new part into a video, by time.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod aspect;
#[cfg(feature = "ffmpeg")]
pub mod async_mux;
pub mod audio;
pub mod color;
pub mod edit_frame;
pub mod edit_preserve;
pub mod fit;
pub mod image;
pub mod image_ops;
pub mod mask;
pub mod mux;
pub mod painted;
pub mod place;
pub mod rational;
pub mod resize;
pub mod signs;
#[cfg(feature = "ffmpeg")]
pub mod splice;
pub mod tiling;
pub mod timeline;
pub mod video;
pub mod video_composite;

use thiserror::Error;

/// Unified error type for `strassen-media`.
#[derive(Debug, Error)]
pub enum MediaError {
    #[error("media config error: {0}")]
    Config(String),
    #[error("media geometry error: {0}")]
    Geometry(String),
    #[error("media codec error: {0}")]
    Codec(String),
    #[error("media runtime error: {0}")]
    Runtime(String),
    #[error("media I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[cfg(feature = "ffmpeg")]
    #[error("media JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Convenience result alias for `strassen-media`.
pub type Result<T> = std::result::Result<T, MediaError>;

impl MediaError {
    /// Returns `true` when this error is a pixel-count refusal (`image_too_large`).
    pub fn is_image_too_large(&self) -> bool {
        matches!(self, Self::Geometry(msg) if msg.starts_with("image_too_large"))
    }
}

pub use aspect::{
    AspectGridSpec, BINARY_MEGAPIXEL, ResolutionTier, bound_short_edge, fit_video_canvas,
    fit_video_canvas_by_area, parse_aspect_pair, parse_reduced_aspect_ratio, picture_size,
    resolve_standard_aspect_ratio, size_at_area, size_in_range, snap_to_multiple,
};
pub use color::{ColorCorrection, correct_frame_chw_f32, correct_frame_chw_f32_masked};
pub use edit_frame::{
    DEFAULT_EDIT_FRAME_FEATHER_PX, EditFrame, OutpaintBlendMode, OutpaintFill, PreparedEditFrame,
    UnpaddedOverlapPlacement, aspect_ratio_mismatches, build_latent_keep_weights_f32,
    crop_edit_frame_overlap_rgb8, crop_edit_frame_overlap_rgba8, crop_unpadded_overlap_rgb8,
    is_blank_edit_prompt, is_pure_outpaint, outpaint_paste_allowed, overlap_patches, patch_places,
    plan_unpadded_overlap_placement, prepare_edit_frame, prepare_edit_frame_rgba8,
    prepare_edit_frame_rgba8_with_fill, prepare_edit_frame_with_feather,
    prepare_edit_frame_with_options, prepare_unpadded_overlap_rgba8, resize_unpadded_overlap_rgb8,
    resolve_effective_edit_frame, resolve_inherited_canvas_aspect, settle_pure_outpaint,
};
pub use edit_preserve::{
    KEEP_ALIGNED_GAIN, KEEP_BLUR_SIGMA, KEEP_CHANGED_DELTA_E, KEEP_FEATHER_FRACTION,
    KEEP_GLOBAL_FRACTION, KEEP_GLOBAL_SHIFT, KEEP_GROW_FRACTION, KEEP_MAX_MOVE, KEEP_MAX_UPSCALE,
    KEEP_MEASURE_SIDE, KEEP_MIN_STILL, KEEP_RATIO_TOLERANCE, KEEP_STILL_DELTA_E,
    KEEP_TRANSPARENT_THRESHOLD, KeepUnchangedConfig, Kept, SourceImage, blend_outpaint_mask_rgb8,
    check_source_eligible_for_snapback, is_transparent, keep_unchanged, keep_unchanged_with_config,
    paste_original_rgba8, prepare_snapback_source_nchw_f32, preserve_unchanged_rgb8,
    preserve_unchanged_rgb8_masked, preserve_unchanged_rgba8_masked, snapback_localized_edit_rgb8,
    snapback_localized_edit_rgba8,
};
pub use fit::{
    DeliveredFrameSlicer, FrameFit, FrameGrid, SizeRule, VideoCanvasRule, cap_reference_video_size,
    clamp_aspect_dims, cover, cover_within_aspect, fit_capped_reference_rgb8_frames,
    fit_resampled_rgb8_frames, resample_frame_count_at_fps, sample_uniform_video_frames,
    video_canvas,
};
pub use image::{
    ImageFormat, ImageHeader, ImageOutputFormat, MAX_IMAGE_FILE_BYTES, MAX_IMAGE_PIXELS,
    PixelIntegrityStats, PixelLayout, RgbImage, RgbaImage, WEBP_VP8L_MAX_DIMENSION, WebpHeader,
    check_finite_rgb, check_pixel_limit, composite_channel_over_white, composite_rgba8_over_white,
    composite_rgba8_over_white_in_place, decode_webp_lossless_header, decode_webp_lossless_rgba,
    encode_image_rgb, encode_image_rgba, encode_png_rgb, encode_png_rgba, encode_png_rgba_auto,
    encode_ppm_rgb, encode_webp_rgb, encode_webp_rgba, f32_chw_to_rgb_u8, f32_chw_to_rgba_u8,
    merge_rgb8_and_alpha_to_rgba8, nchw_f32_to_rgb8, planar_bf16_neg1_pos1_to_rgba8,
    plane_extrema_u8, probe_bytes, probe_file, probe_jpeg_orientation_file, rgb8_to_nchw_f32,
    rgb8_to_nchw_imagenet, rgb8_to_nchw_neg1_1, rgb8_to_rgba8,
    rgb_or_rgba_bytes_to_planar_bf16_neg1_pos1, rgb_or_rgba_bytes_to_planar_f16_neg1_pos1,
    rgba8_has_transparency, rgba8_to_nchw_neg1_1,
    rgba8_to_rgb8,
    split_rgba8_to_rgb_and_alpha, try_decode_ppm_p6, write_image_rgb,
};
#[cfg(feature = "ffmpeg")]
pub use image::{
    decode_image_file_rgb, decode_image_file_rgba, decode_image_file_with_ffmpeg,
    decode_image_rgb_via_ffmpeg, decode_image_rgba_via_ffmpeg,
};
pub use mask::{
    AlphaMatte, DEFAULT_INPAINT_BOX_BLUR_PASSES, DEFAULT_INPAINT_FADE_PX, DEFAULT_INPAINT_GROW_PX,
    InpaintFeatherConfig, MAX_BLUR_SIGMA, MaskBlurKernel, bleed_foreground_rgb_into_transparent,
    blend_inpaint_latents_f32, box_blur_mask_separable_f32, composite_inpaint_chw_f32,
    composite_inpaint_rgb_u8, composite_on_rgb, composite_on_white, composite_rgba_cutout,
    compute_padding_mask_crop, dilate_mask_separable_f32, downsample_mask_area_f32,
    feather_inpaint_mask_f32, gaussian_blur_mask_separable_f32, refine_foreground_rgb,
};
#[cfg(feature = "ffmpeg")]
pub use async_mux::ThreadedMp4Muxer;
pub use audio::{DEFAULT_RESAMPLE_LOWPASS_FILTER_WIDTH, DEFAULT_RESAMPLE_ROLLOFF, KAISER_DEFAULT_BETA, LogMelConfig, ResampleWindow, StftPadMode, bessel_i0, fft_radix2_in_place, fft_radix2_in_place_f64, hann_window_periodic, kaiser_sinc_filter1d, resample_waveform, resample_waveform_with_params, slaney_mel_filterbank, stft_magnitude, waveform_to_log_mel_f32};
pub use image_ops::{CroppedFaceTile, PadCropBox, PaddedTileCropConfig, RimBackdrop, apply_inpaint_mask_rgba8, bf16_ncthw_bytes_imagenet_to_rgb8, bf16_ncthw_to_rgb8, classify_rim_backdrop, composite_feathered_tile_rgba8, crop_face_tile_with_padding, crop_rgba8, feather_mask_f32, resize_lanczos_reflect_pad_center_crop_rgb8, thumb_psnr_db};
pub use mux::{
    AudioCrossfadePhase, AudioSpliceSide, DecodedAudioStereoF32, ShotCutConfig, blend_rgb8_frame,
    crossfade_audio_equal_power, crossfade_audio_planar, crossfade_audio_stereo_f32,
    crossfade_video_frames_rgb8, detect_shot_cuts, detect_shot_cuts_with_config,
    ffmpeg_version_supports_fps_mode, find_shot_cut_near, nearest_shot_cut, parse_ffmpeg_version,
    splice_audio_crossfade_stereo_f32, splice_audio_waveform, try_decode_wav_stereo_f32,
    try_decode_wav_stereo_f32_at_rate,
};
#[cfg(feature = "ffmpeg")]
pub use mux::{
    DecodedVideoRgb8, FFMPEG_DEMUXERS, Mp4AudioConfig, Mp4FrameStreamReader, Mp4Probe, Mp4Reader,
    Mp4StreamWriter, Mp4StreamWriterConfig, Mp4WriteSummary, VideoColorRange,
    apply_image_conditioning_crf_rgb8, ffmpeg_available, ffmpeg_input_args,
    ffmpeg_passthrough_args, ffmpeg_picture_demuxer, ffmpeg_supports_fps_mode, ffmpeg_vfr_args,
    ffprobe_available, mux_rgb8_mp4_bytes, mux_video_with_source_audio,
    transcode_mp4_video_copy_audio,
};
#[cfg(feature = "ffmpeg")]
pub use splice::{SpliceAt, Spliced, splice_video};
pub use rational::Rational;
pub use resize::{
    CropRegion, PadMode, PaddedReferenceRgba, RoundingMode, bilinear_interpolate_planes_f32,
    center_crop_rgb_u8, center_crop_rgba_u8, cover_crop_region, crop_rgb_u8,
    downsample_rgb8_max_pixels, fit_crop_rgba8_to_grid, fit_cropped_grid_dims,
    fit_pad_rgba8_to_grid, fit_padded_grid_dims, fit_resize_rgba8_lanczos, letterbox_rgb8,
    pad_rgb8, pad_rgba8, replicate_pad_nchw_f32, resize_area_chw_f32,
    resize_bicubic_interleaved_f32, resize_bicubic_rgb8, resize_bilinear_plane_u8,
    resize_bilinear_planes_f32,
    resize_bilinear_rgb8, resize_cover_crop_bicubic_interleaved_f32,
    resize_cover_crop_lanczos3_chw_f32, resize_cover_crop_plane_u8, resize_cover_crop_rgb8,
    resize_cover_crop_rgba8, resize_lanczos3_chw_f32, resize_lanczos3_plane_u8,
    resize_lanczos3_rgb8, resize_lanczos_rgba8_premultiplied, resize_rgb8_bicubic_pillow_nchw_f32,
    restore_rgb_u8,
};
pub use tiling::{
    AxisTilePlan, CausalTemporalDecodePlan, CausalTemporalEncodePlan, CausalTemporalWindow,
    DEFAULT_ROI_BG_CORE_MARGIN, DEFAULT_ROI_BG_SUBTLE_MARGIN, DEFAULT_ROI_CELL_ENERGY_THRESHOLD,
    DEFAULT_ROI_IDENTITY_ENERGY_EPSILON, DEFAULT_ROI_MAX_ACTIVE_CELL_FRACTION,
    DEFAULT_ROI_MAX_ACTIVE_TILE_FRACTION, DEFAULT_ROI_MAX_CHANNEL_MEAN_SHIFT,
    DEFAULT_ROI_MAX_GLOBAL_MEAN_SHIFT, DEFAULT_ROI_MAX_INACTIVE_MEAN_ENERGY,
    DEFAULT_ROI_MAX_INACTIVE_SUBTLE_FRACTION, DEFAULT_ROI_RECEPTIVE_FIELD_HALO_PX,
    DEFAULT_ROI_SUBTLE_CELL_ENERGY_THRESHOLD, LatentRoiConfig,
    LatentStats, MAX_MEDIA_RAYON_THREADS, Rgb8FrameChunk, RoiBypassReason, RoiTileSelection,
    RoiTileSelectionStats, TemporalFadeMode, TileGridPlan, TileNumbers, TileRow,
    axis_tile_plan_from_spans, blend_f32, blend_temporal_windows, compute_tile_ranges,
    concat_axis_f32, crossfade_rgb8_overlap, denormalize_bf16_ncthw_bytes_to_rgb8_frames,
    denormalize_ncthw_to_rgb8_frames, energy_percentiles_f32, f16_bits_to_f32, f32_to_f16_bits,
    linear_blend_weights,
    media_cpu_thread_budget, media_cpu_thread_budget_for, mirror_extend_slice,
    normalize_rgb8_frames_to_ncthw, pad_temporal_latents_f32, round_trip_f16_f32,
    round_trip_f16_slice, sample_posterior_f32, select_active_tiles_from_latent_diff,
    slice_axis_f32, snapback_boundary_ring_px, split_tiles_aligned, stitch_tiles_f32,
    temporal_blend_weights, tile_feather_1d, tile_spans_1d, trimmed_mean_f32_in_place,
    with_bounded_media_pool,
};
pub use video::{
    DecodedPackedRgb8Video, DecodedResampledVideo, DecodedRgb8Video, center_crop_rgb8_frames,
    extract_stereo_audio_window, extract_stereo_audio_window_at_frame, frames_shown,
    select_aac_sample_rate, slice_stereo_audio_for_frame_range, trim_stereo_audio_to_frames,
};
#[cfg(feature = "ffmpeg")]
pub use video::{
    decode_audio_file_stereo_f32, decode_audio_file_stereo_f32_max_seconds,
    decode_audio_file_stereo_f32_range, decode_video_file_packed_rgb8_with_audio,
    decode_video_file_resampled_rgb8, decode_video_file_rgb8_with_audio,
};
pub use video_composite::{
    VIDEO_COMPOSITE_BLUR_SIGMA, VIDEO_COMPOSITE_CHANGED_DELTA_E, VIDEO_COMPOSITE_COLOR_EMA_RADIUS,
    VIDEO_COMPOSITE_GLOBAL_CHANGED_FRACTION, VIDEO_COMPOSITE_GLOBAL_RELIGHT_CHROMA,
    VIDEO_COMPOSITE_GLOBAL_RELIGHT_DELTA_E, VIDEO_COMPOSITE_GROW_FRACTION,
    VIDEO_COMPOSITE_MAX_CHUNK_BYTES, VIDEO_COMPOSITE_MAX_EDITED_MATTE_FRACTION,
    VIDEO_COMPOSITE_MAX_STILL_HALF_RESIDUAL_DE, VIDEO_COMPOSITE_MAX_UPSCALE_TO_GEN,
    VIDEO_COMPOSITE_MEASURE_SIDE, VIDEO_COMPOSITE_MIN_EDGE_CORR,
    VIDEO_COMPOSITE_MIN_STILL_FRACTION, VIDEO_COMPOSITE_NEAR_MATCH_STRETCH_TOLERANCE,
    VIDEO_COMPOSITE_RATIO_TOLERANCE, VIDEO_COMPOSITE_STILL_DELTA_E,
    VIDEO_COMPOSITE_TEMPORAL_MASK_RADIUS, VideoCompositeConfig, VideoCompositeReport,
    VideoSourceAlignment, choose_composite_chunk_frames, composite_video_rgb8_frames,
    recommended_source_alignment,
};
#[cfg(feature = "ffmpeg")]
pub use video_composite::composite_video_files;
