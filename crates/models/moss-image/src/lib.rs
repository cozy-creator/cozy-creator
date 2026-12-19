//! MOSS-Image 5B single-stream DiT (`MOSSImageTransformer`, 463 tensors) and Strassen v1
//! [`MossImagePlugin`] (`#![forbid(unsafe_code)]`, `#![deny(unreachable_pub)]`).
//!
//! Architecture parity with `OpenMOSS-Team/MOSS-Image-SFT` (`packages/moss-image`):
//! - 2-block `TextProjection` (`text_embedder.proj` + `text_embedder.blocks.{0, 1}`) over
//!   Qwen3.5-9B's `result_norm` (`language_model.norm.weight`, dim `4096`)
//! - 42 single-stream DiT blocks (`layers.{0..41}`) with modulated RMSNorm, fused QK-RMSNorm +
//!   split-half 4D RoPE `(r, f, h, w)`, and `SiTU` FFN (`ffn_up_gate` laid out `[up | gate]`,
//!   `up` FIRST / `gate` SECOND)
//! - Precomputed reference KV cache at `t = 0` (`MossRefKvCache`) reused across all denoising steps
//! - Unconditional CFG branch skipping `UNCOND_SKIP = {22}` (reflected in `StepGraph` `geometry_hash`)
//! - `MossSnappedSchedule` (`shift = 5.0` snapped to `1000`-step `training_shift = 1.0` grid)
//! - Shared asymmetric `[96, 192, 384, 384]` `AutoencoderKLFlux2` (`MossVae`) encode/decode hookup

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod config;
pub mod model;
pub mod plugin;

#[cfg(test)]
mod tests;

use serde::{Deserialize, Serialize};

pub use config::{
    ManifestBijectionReport, MossImageConfig, MossImageModel, looks_like_moss_image_component,
    moss_tensor_lane,
};
pub use model::{
    MOSSImageTransformer, MossDiTBlock, MossEndpoint, MossForwardMode, MossPinnedModules,
    MossRefKvCache, MossStepLayout, MossVae, SLOT_JOINT_HIDDEN_CFG_PACKED, SLOT_JOINT_HIDDEN_COND,
    SLOT_LATENT_X, SLOT_MOD_BLOCK, SLOT_MOD_HEAD, SLOT_PRED_OUT, SLOT_PRED_UNCOND,
    SLOT_REF_LATENTS, SLOT_T_SIN, SLOT_TEXT_HIDDEN_COND, SLOT_TEXT_HIDDEN_UNCOND, TextBlock,
    TextProjection, build_moss_rope_table, moss_cfg_geometry_hash, moss_gaussian_latent_bf16,
    moss_image_positions, moss_image_positions_with_offset, moss_joint_positions,
    moss_joint_positions_with_offset, moss_reference_positions, moss_step_geometry_hash,
    moss_text_positions, moss_text_positions_with_offset, moss_timestep_sinusoidal_bf16,
    moss_vae_config, prepare_moss_control_rgb, prepare_moss_reference_rgb,
};
pub use plugin::{
    MOSS_DEFAULT_I2I_STRENGTH, MOSS_DEFAULT_UPSCALE_DENOISE, MOSS_UPSCALE_PROMPT,
    MossControlInputs, MossControlKind, MossEditInputs, MossGenerateInputs, MossImageCanvasInputs,
    MossImagePlugin, MossImageSession, MossImageToImageInputs, MossNoiseSource,
    MossTextToImageInputs, MossUpscaleInputs, moss_image_text_encode_request,
};
pub use strassen::scheduler::{
    MOSS_DEFAULT_SHIFT, MOSS_DEFAULT_TRAIN_TIMESTEPS, MOSS_DEFAULT_TRAINING_SHIFT,
    MossSnappedSchedule, moss_snapped_schedule,
};

/// Pixels per DiT token (VAE 8× spatial downsample × 2×2 patchify).
pub const MOSS_PATCH_PX: u32 = 16;
/// Maximum prompt token length fed from Qwen3.5-9B (`packages/moss-image/moss_image/model.py`).
pub const MOSS_MAX_TEXT_TOKENS: usize = 4096;
/// Default RMSNorm epsilon (`1e-6`).
pub const MOSS_DEFAULT_EPS: f32 = 1e-6;
/// Default 4D split-half RoPE base frequency (`10000.0`).
pub const MOSS_DEFAULT_ROPE_BASE: f64 = 10_000.0;
/// Upstream default guidance: negative CFG branch skips zero-based DiT block 22.
pub const MOSS_DEFAULT_UNCOND_SKIP: [usize; 1] = [22];
/// Default inference step count for text-to-image (`50`, valid range `1..=200`).
pub const MOSS_DEFAULT_STEPS: usize = 50;
/// Default inference step count for MOSS-Image-Edit (`30`).
pub const MOSS_EDIT_DEFAULT_STEPS: usize = 30;
/// Default inference step count for MOSS-Image control LoRAs (`30`, thedeoxen's workflows).
pub const MOSS_CONTROL_DEFAULT_STEPS: usize = 30;
pub const MOSS_MAX_STEPS: usize = 200;
/// Default CFG guidance scale for text-to-image (`3.0`).
pub const MOSS_DEFAULT_GUIDANCE: f32 = 3.0;
/// Default CFG guidance scale for MOSS-Image-Edit (`4.0`).
pub const MOSS_EDIT_DEFAULT_GUIDANCE: f32 = 4.0;
/// Default CFG guidance scale for MOSS-Image control LoRAs (`4.0`, thedeoxen's workflows).
pub const MOSS_CONTROL_DEFAULT_GUIDANCE: f32 = 4.0;
/// Default negative prompt for MOSS-Image control LoRAs when the caller leaves `negative_prompt`
/// empty (`packages/moss-image/moss_image/__init__.py::CONTROL_NEGATIVE`).
pub const MOSS_CONTROL_NEGATIVE: &str = "worst quality, bad anatomy, watermark, jpeg artifact";
/// Maximum pixel area (`384²`) fed to Qwen3.5's vision tower for MOSS-Image control conditioning
/// (`packages/moss-image/moss_image/model.py::GLIMPSE_PIXELS`, ComfyUI `TextEncodeMOSSImageEdit`).
pub const MOSS_CONTROL_VISION_MAX_PIXELS: usize = 384 * 384;
/// Default target area in binary megapixels (`1024²`) when MOSS-Image dimensions are omitted
/// (Owner decision 2026-12-18: `4.0` MP default across all image generation/edit models).
pub const MOSS_EDIT_DEFAULT_MEGAPIXELS: f64 = strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS;
/// Maximum longest-edge dimension (pixels) for MOSS-Image-Edit reference preprocessing.
pub const MOSS_REFERENCE_EDGE: u32 = 512;
/// Maximum number of reference conditioning images packed into `MossRefKvCache` (MOSS-Image-Edit).
pub const MOSS_MAX_REFERENCES: usize = 10;
/// Upstream text encoder identifier and final output norm weight key (`result_norm`).
pub const MOSS_TEXT_ENCODER_MODEL: &str = "Qwen3.5-9B";
pub const MOSS_TEXT_ENCODER_NORM_KEY: &str = "language_model.norm.weight";

/// One layout region placed on the canvas (`packages/moss-image/moss_image/__init__.py::layout_prompt`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayoutRegion {
    /// Normalized `[x0, y0, x1, y1]` box in `[0.0, 1.0]` from top-left canvas origin.
    #[serde(alias = "box")]
    pub box_norm: [f64; 4],
    /// Caption describing what appears inside the region.
    pub prompt: String,
    /// Optional exact rendered text string (`\n` breaks a line); marks item label as `"text"`.
    pub text: Option<String>,
}

/// Convert normalized `[x0, y0, x1, y1]` box to MOSS's centralized `yxyx` pixel coordinates
/// matching `packages/moss-image/moss_image/__init__.py::pixel_box`.
pub fn pixel_box(box_norm: [f64; 4], width: u32, height: u32) -> strassen::Result<[i64; 4]> {
    let [x0, y0, x1, y1] = box_norm;
    if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
        return Err(strassen::Error::Config(
            "layout region box coordinates must be finite".into(),
        ));
    }
    if x0 < 0.0 || y0 < 0.0 || x1 > 1.0 || y1 > 1.0 || x0 >= x1 || y0 >= y1 {
        return Err(strassen::Error::Config(format!(
            "invalid layout region box {box_norm:?}; expected 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1"
        )));
    }
    let w = f64::from(width);
    let h = f64::from(height);
    let round9 = |v: f64| (v * 1e9_f64).round() / 1e9_f64;
    let half_h = i64::from(height / 2);
    let half_w = i64::from(width / 2);
    Ok([
        round9(y0 * h).floor() as i64 - half_h,
        round9(x0 * w).floor() as i64 - half_w,
        round9(y1 * h).ceil() as i64 - half_h,
        round9(x1 * w).ceil() as i64 - half_w,
    ])
}

/// Compile MOSS-Image's compact layout JSON prompt when `regions` is non-empty, or return
/// `prompt` verbatim when `regions` is empty.
pub fn compile_layout_prompt(
    prompt: &str,
    regions: &[LayoutRegion],
    width: u32,
    height: u32,
) -> strassen::Result<String> {
    if regions.is_empty() {
        return Ok(prompt.to_owned());
    }
    let mut items = Vec::with_capacity(regions.len());
    for region in regions {
        let bbox = pixel_box(region.box_norm, width, height)?;
        let mut obj = serde_json::Map::new();
        obj.insert(
            "label".into(),
            serde_json::Value::String(if region.text.is_some() {
                "text".into()
            } else {
                "object".into()
            }),
        );
        obj.insert(
            "caption".into(),
            serde_json::Value::String(region.prompt.clone()),
        );
        if let Some(ref txt) = region.text {
            obj.insert("text".into(), serde_json::Value::String(txt.clone()));
        }
        obj.insert("bbox".into(), serde_json::json!(bbox));
        items.push(serde_json::Value::Object(obj));
    }
    let layout = serde_json::json!({
        "summary": { "caption": prompt.trim() },
        "items": items,
        "bbox_coord_space": "abs_centralized",
        "bbox_format": "yxyx",
    });
    Ok(serde_json::to_string(&layout)?)
}

/// Fit the first reference image's aspect ratio `(ref0_w, ref0_h)` to `megapixels` (default `4.0`,
/// binary megapixel = `1024²`) snapped onto MOSS-Image's `16`-pixel patch grid (`64..=4096`).
pub fn resolve_moss_edit_dimensions(
    ref0_w: u32,
    ref0_h: u32,
    megapixels: Option<f64>,
) -> strassen::Result<(u32, u32)> {
    const MIN_SIDE: u32 = 64;
    const MAX_SIDE: u32 = 4096;
    if ref0_w == 0 || ref0_h == 0 {
        return Err(strassen::Error::Config(format!(
            "MOSS-Image edit reference dimensions must be non-zero, got {ref0_w}x{ref0_h}"
        )));
    }
    let mp = megapixels.unwrap_or(MOSS_EDIT_DEFAULT_MEGAPIXELS);
    if !mp.is_finite() || mp <= 0.0 || mp > 16.0 {
        return Err(strassen::Error::Config(format!(
            "MOSS-Image edit megapixels must be finite and in (0.0, 16.0], got {mp}"
        )));
    }
    let area = mp * f64::from(1u32 << 20);
    let ratio = f64::from(ref0_w) / f64::from(ref0_h);
    let grid = f64::from(MOSS_PATCH_PX);
    let snap = |ideal: f64| -> u32 {
        let clamped = ideal.clamp(f64::from(MIN_SIDE), f64::from(MAX_SIDE));
        let snapped = ((clamped / grid).round() as u32) * MOSS_PATCH_PX;
        snapped.clamp(MIN_SIDE, MAX_SIDE)
    };
    let out_w = snap((area * ratio).sqrt());
    let out_h = snap((area / ratio).sqrt());
    Ok((out_w, out_h))
}
