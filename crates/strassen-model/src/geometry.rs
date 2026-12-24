//! Shared image sizing and placement. Keep model-specific presets in the plugin.
use cozy_plugin_spec::AspectRatio;
use strassen_media::aspect::{
    AspectGridSpec, BINARY_MEGAPIXEL, DEFAULT_IMAGE_MEGAPIXELS, parse_aspect_pair,
};
use strassen_media::edit_frame::{
    DEFAULT_EDIT_FRAME_FEATHER_PX, EditFrame, OutpaintFill, PreparedEditFrame,
    aspect_ratio_mismatches, outpaint_paste_allowed, prepare_edit_frame,
    prepare_edit_frame_rgba8_with_fill, prepare_edit_frame_with_options,
    resolve_effective_edit_frame, resolve_inherited_canvas_aspect,
};
use strassen_media::edit_preserve::{
    KeepUnchangedConfig, SourceImage, preserve_unchanged_rgb8_masked,
    preserve_unchanged_rgba8_masked,
};
use strassen_media::fit::SizeRule;
use strassen_media::image::{composite_rgba8_over_white, rgb8_to_rgba8, rgba8_to_rgb8};

use crate::{ModelError, Result};

#[derive(Debug, Clone, Copy)]
pub struct CanvasSizeSpec {
    pub bounds: AspectGridSpec,
    pub default_megapixels: f64,
}

impl CanvasSizeSpec {
    /// Explicit aspect wins over inherited source aspect, then square.
    /// Enforce the model's pixel ceiling *after* snapping onto its grid.
    pub fn resolve(
        &self,
        aspect: Option<&str>,
        megapixels: Option<f64>,
        inherited: Option<(u32, u32)>,
    ) -> Result<(u32, u32)> {
        let (x, y) = match (aspect, inherited) {
            (Some(a), _) => parse_aspect_pair(a)?,
            (None, Some((w, h))) => (f64::from(w), f64::from(h)),
            _ => (1.0, 1.0),
        };
        let b = self.bounds;
        b.validate()?;
        if !b.min_side.is_multiple_of(b.grid)
            || !b.max_side.is_multiple_of(b.grid)
            || b.max_megapixels * BINARY_MEGAPIXEL < f64::from(b.min_side).powi(2)
            || b.max_megapixels * BINARY_MEGAPIXEL * b.max_aspect.max(1.0 / b.min_aspect)
                > f64::from(u32::MAX - b.grid).powi(2)
        {
            return Err(ModelError::InvalidInput(
                "invalid canvas grid or area".into(),
            ));
        }
        let (mut w, mut h) = b.fit_canvas(x, y, megapixels.unwrap_or(self.default_megapixels))?;
        let pixels = (b.max_megapixels * BINARY_MEGAPIXEL) as u64;
        while u64::from(w) * u64::from(h) > pixels {
            if w >= h {
                w -= b.grid;
            } else {
                h -= b.grid;
            }
        }
        Ok((w, h))
    }
}

pub fn validate_megapixels(mp: Option<f64>) -> Result<()> {
    if let Some(mp) = mp
        && (!mp.is_finite() || mp <= 0.0)
    {
        return Err(ModelError::InvalidInput(format!(
            "`megapixels` ({mp}) must be finite and positive"
        )));
    }
    Ok(())
}

/// Convert decimal aspect parts without truncating ratios such as 2.39:1.
pub fn aspect_pair_u32(aspect: Option<&AspectRatio>) -> (u32, u32) {
    aspect.map_or((1, 1), |ar| {
        let part = |x: f64| (x * 1000.0).round().max(1.0) as u32;
        (part(ar.width_part()), part(ar.height_part()))
    })
}

/// If no dimension was given, keep the model's computed size verbatim.
/// Only explicit overrides go through this extra snap and warning path.
pub fn resolve_image_overrides(
    (w, h): (Option<u32>, Option<u32>),
    computed: (u32, u32),
    rule: SizeRule,
) -> Result<((u32, u32), Vec<serde_json::Value>)> {
    if w.is_none() && h.is_none() {
        return Ok((computed, Vec::new()));
    }
    let (w, h) = (
        u64::from(w.unwrap_or(computed.0)),
        u64::from(h.unwrap_or(computed.1)),
    );
    if w == 0 || h == 0 {
        return Err(ModelError::InvalidInput(
            "`width` and `height` must be positive integers".into(),
        ));
    }
    let (sw, sh, warning) = rule.snap_explicit_size(w, h);
    let adjustments = warning
        .map(|msg| {
            serde_json::json!({
                "field": "size", "kind": "adjusted", "requested": format!("{w}x{h}"),
                "applied": format!("{sw}x{sh}"), "reason": msg, "source": "handler",
            })
        })
        .into_iter()
        .collect();
    Ok(((sw, sh), adjustments))
}

pub fn validated_edit_frame(rect: Option<[f64; 4]>) -> Result<Option<EditFrame>> {
    rect.map(|[x, y, w, h]| {
        let frame = EditFrame { x, y, w, h };
        frame.validate().map_err(ModelError::InvalidInput)?;
        Ok(frame)
    })
    .transpose()
}

pub fn apply_primary_edit_frame_rgb(
    rgb: &[u8],
    source: (u32, u32),
    target: (u32, u32),
    explicit: Option<EditFrame>,
) -> Result<PreparedEditFrame> {
    let (w, h) = source;
    let (tw, th) = target;
    if [w, h, tw, th].contains(&0) {
        return Err(ModelError::InvalidInput("empty edit canvas".into()));
    }
    let frame = resolve_effective_edit_frame(explicit, w, h, tw, th);
    prepare_edit_frame(rgb, w, h, &frame, tw, th).map_err(ModelError::InvalidInput)
}

/// Declarative canvas grid, side bounds, binary-megapixel ceiling, and spatial patch stride for
/// typed image-diffusion packages (`flux-3-klein`, `qwen-image-2`, etc.).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageCanvasSpec {
    pub aspect_grid: u32,
    pub override_grid: u32,
    pub min_side: u32,
    pub max_side: u32,
    pub override_max_side: u32,
    pub max_pixels: u64,
    pub patch_px: u32,
}

/// Base canvas resolved from `(aspect_ratio, megapixels, width/height overrides)`.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedBaseCanvas {
    pub width: u32,
    pub height: u32,
    pub target_megapixels: f64,
    pub explicit_dimensions: bool,
    pub adjustments: Vec<serde_json::Value>,
}

/// Count 2D spatial patch tokens for `(width, height)` at stride `patch_px`.
#[inline]
pub fn patch_token_count(width: u32, height: u32, patch_px: u32) -> u32 {
    let stride = patch_px.max(1);
    u64::from(width.div_ceil(stride))
        .saturating_mul(u64::from(height.div_ceil(stride)))
        .min(u64::from(u32::MAX)) as u32
}

impl ImageCanvasSpec {
    #[inline]
    pub fn token_count(&self, width: u32, height: u32) -> u32 {
        patch_token_count(width, height, self.patch_px)
    }

    /// Fit `(aspect_w, aspect_h)` to `target_megapixels` (binary MiP) on `self.aspect_grid`,
    /// enforcing `self.max_pixels` after grid snapping.
    pub fn resolve_aspect_size(
        &self,
        model: &str,
        aspect_w: u32,
        aspect_h: u32,
        target_megapixels: f64,
    ) -> Result<(u32, u32)> {
        if aspect_w == 0 || aspect_h == 0 {
            return Err(ModelError::InvalidInput(format!(
                "{model} aspect dimensions must be non-zero, got {aspect_w}x{aspect_h}"
            )));
        }
        if !target_megapixels.is_finite() || target_megapixels <= 0.0 {
            return Err(ModelError::InvalidInput(format!(
                "{model} `megapixels` ({target_megapixels}) must be finite and positive"
            )));
        }
        let min_px = u64::from(self.min_side).saturating_mul(u64::from(self.min_side));
        let area = (target_megapixels * BINARY_MEGAPIXEL).clamp(min_px as f64, self.max_pixels as f64) as u64;
        let (mut w, mut h) = crate::diffusion::compute_aspect_snapped_size(
            aspect_w, aspect_h, self.aspect_grid, self.min_side, self.max_side, Some(area), None,
        )?;
        let lo = self.min_side.div_ceil(self.aspect_grid) * self.aspect_grid;
        while u64::from(w) * u64::from(h) > self.max_pixels {
            if w >= h && w > lo { w -= self.aspect_grid; }
            else if h > lo { h -= self.aspect_grid; }
            else { break; }
        }
        Ok((w, h))
    }

    pub fn resolve_base_canvas(
        &self,
        model: &str,
        aspect_ratio: Option<&AspectRatio>,
        megapixels: Option<f64>,
        overrides: (Option<u32>, Option<u32>),
    ) -> Result<ResolvedBaseCanvas> {
        validate_megapixels(megapixels)?;
        let target_megapixels = megapixels.unwrap_or(DEFAULT_IMAGE_MEGAPIXELS);
        let (rw, rh) = aspect_pair_u32(aspect_ratio);
        let (ar_w, ar_h) = self.resolve_aspect_size(model, rw, rh, target_megapixels)?;
        let explicit_dimensions = overrides.0.is_some() || overrides.1.is_some() || aspect_ratio.is_some();
        let ((width, height), adjustments) = resolve_image_overrides(
            overrides, (ar_w, ar_h), SizeRule::new(self.override_grid, self.min_side, self.override_max_side),
        )?;
        Ok(ResolvedBaseCanvas { width, height, target_megapixels, explicit_dimensions, adjustments })
    }

    pub fn apply_inherited_aspect(
        &self,
        model: &str,
        base: &ResolvedBaseCanvas,
        block_inheritance: bool,
        inherits_target: bool,
        edit_frame: Option<EditFrame>,
        first_media_dims: Option<(u32, u32)>,
    ) -> Result<(u32, u32)> {
        let (w, h) = if let Some((fw, fh)) = resolve_inherited_canvas_aspect(
            base.explicit_dimensions || block_inheritance, inherits_target, edit_frame, first_media_dims,
        ) {
            self.resolve_aspect_size(model, fw, fh, base.target_megapixels)?
        } else {
            (base.width, base.height)
        };
        if w == 0 || h == 0 || !w.is_multiple_of(self.patch_px) || !h.is_multiple_of(self.patch_px) {
            return Err(ModelError::InvalidInput(format!(
                "{model} canvas {w}x{h} must be multiples of {}", self.patch_px
            )));
        }
        Ok((w, h))
    }
}

/// Validate an optional `[x, y, w, h]` edit-frame rectangle inside a `strassen::prelude` author fn.
pub fn author_edit_frame(
    rect: Option<[f64; 4]>,
    op: &str,
) -> strassen::prelude::Result<Option<EditFrame>> {
    rect.map(|[x, y, w, h]| {
        let frame = EditFrame { x, y, w, h };
        frame.validate().map_err(|detail| strassen::prelude::AuthorError::InvalidOp { op: op.to_owned(), detail })?;
        Ok(frame)
    })
    .transpose()
}

/// Return the active [`EditFrame`] when reference `idx` is the primary non-upscale edit target
/// and `edit_frame` either modifies framing or resolves a `> 5%` source/canvas aspect mismatch.
#[inline]
pub fn active_primary_edit_frame(
    idx: usize,
    upscale: bool,
    has_edit_target: bool,
    edit_frame: Option<EditFrame>,
    src_dims: (u32, u32),
    canvas_dims: (u32, u32),
) -> Option<EditFrame> {
    let is_primary = idx == 0 && !upscale && (has_edit_target || edit_frame.is_some());
    let ef = is_primary.then_some(edit_frame).flatten()?;
    (!ef.is_identity() || aspect_ratio_mismatches(src_dims.0, src_dims.1, canvas_dims.0, canvas_dims.1)).then_some(ef)
}

/// Prepared primary RGB8 edit reference with optional outpaint mask and unstretched edit source.
pub struct ConditionedEditFrameRgb {
    pub cond_rgb: Vec<u8>,
    pub outpaint_mask: Option<Vec<u8>>,
    pub overlap_rect: (u32, u32, u32, u32),
    pub edit_source: Option<SourceImage>,
}

/// Prepared primary RGBA8 edit reference for dual VLM (`RGB8`) + VAE (`RGBA8`) conditioning.
pub struct ConditionedEditFrameRgba {
    pub vlm_rgb: Vec<u8>,
    pub vae_rgba: Vec<u8>,
    pub outpaint_mask: Option<Vec<u8>>,
    pub overlap_rect: (u32, u32, u32, u32),
    pub edit_source: Option<SourceImage>,
}

fn author_op_err(op: String, detail: impl ToString) -> strassen::prelude::AuthorError {
    strassen::prelude::AuthorError::InvalidOp { op, detail: detail.to_string() }
}

/// Prepare a primary RGB8 edit reference with zero-stretch [`prepare_edit_frame`] semantics.
pub fn prepare_conditioned_edit_frame_rgb(
    rgb: &[u8],
    src_dims: (u32, u32),
    canvas_dims: (u32, u32),
    cond_dims: (u32, u32),
    frame: &EditFrame,
    allow_edit_source: bool,
    op_prefix: &str,
) -> strassen::prelude::Result<ConditionedEditFrameRgb> {
    prepare_conditioned_edit_frame_rgb_with_fill(
        rgb, src_dims, canvas_dims, cond_dims, frame, allow_edit_source, OutpaintFill::EdgeSmear,
        op_prefix,
    )
}

/// Prepare a primary RGB8 edit reference with configurable [`OutpaintFill`].
#[allow(clippy::too_many_arguments)]
pub fn prepare_conditioned_edit_frame_rgb_with_fill(
    rgb: &[u8],
    src_dims: (u32, u32),
    canvas_dims: (u32, u32),
    cond_dims: (u32, u32),
    frame: &EditFrame,
    allow_edit_source: bool,
    fill: OutpaintFill,
    op_prefix: &str,
) -> strassen::prelude::Result<ConditionedEditFrameRgb> {
    let ((sw, sh), (cw, ch)) = (src_dims, canvas_dims);
    let ef_err = |d: String| author_op_err(format!("{op_prefix}::edit_frame"), d);
    let full = prepare_edit_frame_with_options(
        rgb, sw, sh, frame, cw, ch, DEFAULT_EDIT_FRAME_FEATHER_PX, fill,
    )
    .map_err(ef_err)?;
    let outpaint_mask = full.mask_gray;
    let overlap_rect = full.overlap_rect;
    let edit_source = if allow_edit_source && outpaint_paste_allowed(outpaint_mask.as_deref(), frame, sw, sh, cw, ch) {
        Some(SourceImage::rgb8(cw as usize, ch as usize, full.rgb.clone())
            .map_err(|e| author_op_err(format!("{op_prefix}::edit_source"), e))?)
    } else {
        None
    };
    let cond_rgb = if cond_dims == canvas_dims {
        full.rgb
    } else {
        prepare_edit_frame_with_options(
            rgb, sw, sh, frame, cond_dims.0, cond_dims.1, DEFAULT_EDIT_FRAME_FEATHER_PX, fill,
        )
        .map_err(ef_err)?
        .rgb
    };
    Ok(ConditionedEditFrameRgb { cond_rgb, outpaint_mask, overlap_rect, edit_source })
}

/// Prepare a primary RGBA8 edit reference for dual VLM (`RGB8` over white) + RGBA VAE conditioning.
pub fn prepare_conditioned_edit_frame_rgba(
    rgba: &[u8],
    src_dims: (u32, u32),
    canvas_dims: (u32, u32),
    cond_dims: (u32, u32),
    frame: &EditFrame,
    allow_edit_source: bool,
    op_prefix: &str,
) -> strassen::prelude::Result<ConditionedEditFrameRgba> {
    prepare_conditioned_edit_frame_rgba_with_fill(
        rgba, src_dims, canvas_dims, cond_dims, frame, allow_edit_source, OutpaintFill::EdgeSmear,
        op_prefix,
    )
}

/// Prepare a primary RGBA8 edit reference for dual VLM + RGBA VAE conditioning with configurable [`OutpaintFill`].
#[allow(clippy::too_many_arguments)]
pub fn prepare_conditioned_edit_frame_rgba_with_fill(
    rgba: &[u8],
    src_dims: (u32, u32),
    canvas_dims: (u32, u32),
    cond_dims: (u32, u32),
    frame: &EditFrame,
    allow_edit_source: bool,
    fill: OutpaintFill,
    op_prefix: &str,
) -> strassen::prelude::Result<ConditionedEditFrameRgba> {
    let ((sw, sh), (cw, ch)) = (src_dims, canvas_dims);
    let ef_err = |d: String| author_op_err(format!("{op_prefix}::edit_frame"), d);
    let rgb_white = composite_rgba8_over_white(rgba);
    let full_rgb = prepare_edit_frame_with_options(
        &rgb_white, sw, sh, frame, cw, ch, DEFAULT_EDIT_FRAME_FEATHER_PX, fill,
    )
    .map_err(ef_err)?;
    let outpaint_mask = full_rgb.mask_gray;
    let overlap_rect = full_rgb.overlap_rect;
    let full_rgba = prepare_edit_frame_rgba8_with_fill(rgba, sw, sh, frame, cw, ch, fill).map_err(ef_err)?;
    let edit_source = if allow_edit_source && outpaint_paste_allowed(outpaint_mask.as_deref(), frame, sw, sh, cw, ch) {
        Some(SourceImage::rgba8(cw as usize, ch as usize, full_rgba.clone())
            .map_err(|e| author_op_err(format!("{op_prefix}::edit_source"), e))?)
    } else {
        None
    };
    let (vlm_rgb, vae_rgba) = if cond_dims == canvas_dims {
        (full_rgb.rgb, full_rgba)
    } else {
        (
            prepare_edit_frame_with_options(
                &rgb_white, sw, sh, frame, cond_dims.0, cond_dims.1, DEFAULT_EDIT_FRAME_FEATHER_PX, fill,
            )
            .map_err(ef_err)?
            .rgb,
            prepare_edit_frame_rgba8_with_fill(rgba, sw, sh, frame, cond_dims.0, cond_dims.1, fill)
                .map_err(ef_err)?,
        )
    };
    Ok(ConditionedEditFrameRgba { vlm_rgb, vae_rgba, outpaint_mask, overlap_rect, edit_source })
}

/// Apply masked outpaint source preservation to a decoded RGBA8 canvas using RGB8 source pixels.
pub fn preserve_outpaint_rgb_as_rgba8(
    rgba_full: Vec<u8>,
    width: u32,
    height: u32,
    outpaint_mask: Option<&[u8]>,
    edit_source: Option<&SourceImage>,
    op: &str,
) -> strassen::prelude::Result<Vec<u8>> {
    let (Some(mask), Some(src)) = (outpaint_mask, edit_source) else { return Ok(rgba_full); };
    let rgb = rgba8_to_rgb8(&rgba_full);
    let (preserved, _) = preserve_unchanged_rgb8_masked(
        src, Some(mask), &rgb, width as usize, height as usize, &KeepUnchangedConfig::default(),
    )
    .map_err(|e| author_op_err(op.to_owned(), e))?;
    Ok(rgb8_to_rgba8(&preserved))
}

/// Apply masked outpaint source preservation to a decoded RGBA8 canvas using RGBA8 source pixels.
pub fn preserve_outpaint_rgba8(
    rgba: Vec<u8>,
    width: u32,
    height: u32,
    outpaint_mask: Option<&[u8]>,
    edit_source: Option<&SourceImage>,
    op: &str,
) -> strassen::prelude::Result<Vec<u8>> {
    let (Some(mask), Some(src)) = (outpaint_mask, edit_source) else { return Ok(rgba); };
    Ok(preserve_unchanged_rgba8_masked(
        src, Some(mask), rgba, width as usize, height as usize, &KeepUnchangedConfig::default(),
    )
    .map_err(|e| author_op_err(op.to_owned(), e))?
    .0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_explicit_dimensions_are_resnapped_and_reported() {
        let apply = |w| {
            resolve_image_overrides(
                (w, None),
                (333, 256),
                strassen_media::fit::SizeRule::new(16, 64, 4096),
            )
        };
        assert_eq!(apply(None).unwrap(), ((333, 256), vec![]));
        let ((w, h), warnings) = apply(Some(333)).unwrap();
        assert_eq!((w % 16, h), (0, 256));
        assert_eq!(warnings[0]["requested"], "333x256");
        assert!(apply(Some(0)).is_err());
        assert!(validated_edit_frame(Some([0., 0., 0., 1.])).is_err());
    }

    #[test]
    fn inherited_and_explicit_aspects_obey_post_snap_limit() {
        let spec = CanvasSizeSpec {
            bounds: AspectGridSpec {
                grid: 64,
                min_side: 64,
                max_side: 4096,
                min_megapixels: 0.25,
                max_megapixels: 1.,
                min_aspect: 0.25,
                max_aspect: 4.,
            },
            default_megapixels: 1.,
        };
        assert_eq!(spec.resolve(None, None, None).unwrap(), (1024, 1024));
        let source = Some((100, 200));
        let (w, h) = spec.resolve(None, None, source).unwrap();
        assert!(w < h);
        let (w, h) = spec.resolve(Some("16:9"), Some(4.), source).unwrap();
        assert!(w > h && w * h <= 1 << 20 && w % 64 == 0 && h % 64 == 0);
        assert!(spec.resolve(None, Some(f64::NAN), None).is_err());
    }

    #[test]
    fn implicit_outpaint_preserves_source_and_returns_mask() {
        let rgb = vec![120; 32 * 32 * 3];
        let identity = apply_primary_edit_frame_rgb(&rgb, (32, 32), (32, 32), None).unwrap();
        assert_eq!(identity.rgb, rgb);
        let out = apply_primary_edit_frame_rgb(&rgb, (32, 32), (64, 32), None).unwrap();
        assert_eq!(out.overlap_rect, (16, 0, 32, 32));
        let mask = out.mask_gray.unwrap();
        assert_eq!((mask[0], mask[16 * 64 + 32]), (255, 0));
    }

    #[test]
    fn image_canvas_spec_snaps_aspect_overrides_inheritance_and_patch_tokens() {
        let klein = ImageCanvasSpec {
            aspect_grid: 32, override_grid: 16, min_side: 64, max_side: 4096,
            override_max_side: 4096, max_pixels: 4 * 1024 * 1024, patch_px: 16,
        };
        assert_eq!(klein.resolve_aspect_size("K", 1, 1, 1.0).unwrap(), (1024, 1024));
        assert_eq!(klein.resolve_aspect_size("K", 1, 1, 4.0).unwrap(), (2048, 2048));
        assert_eq!(klein.resolve_aspect_size("K", 2, 3, 4.0).unwrap(), (1664, 2496));
        assert!(klein.resolve_aspect_size("K", 0, 1, 1.0).is_err());
        assert!(klein.resolve_aspect_size("K", 1, 1, 0.0).is_err());
        assert!(klein.resolve_aspect_size("K", 1, 1, f64::NAN).is_err());

        let base_override = klein.resolve_base_canvas("K", None, None, (Some(1000), Some(1000))).unwrap();
        assert_eq!((base_override.width, base_override.height), (1008, 1008));
        assert!(base_override.explicit_dimensions && base_override.adjustments.len() == 1);

        let base_default = klein.resolve_base_canvas("K", None, Some(1.0), (None, None)).unwrap();
        assert_eq!((base_default.width, base_default.height), (1024, 1024));
        assert!(!base_default.explicit_dimensions);
        let outpaint = EditFrame { x: -0.5, y: 0.0, w: 2.0, h: 1.0 };
        assert_eq!(
            klein.apply_inherited_aspect("K", &base_default, false, true, Some(outpaint), Some((1024, 1024))).unwrap(),
            klein.resolve_aspect_size("K", 2048, 1024, 1.0).unwrap()
        );
        assert_eq!(
            klein.apply_inherited_aspect("K", &base_default, true, true, Some(outpaint), Some((1024, 1024))).unwrap(),
            (1024, 1024)
        );
        assert_eq!(klein.token_count(2048, 2048), 16_384);
        assert_eq!(patch_token_count(896, 1184, 16), 4144);
    }

    #[test]
    fn conditioned_edit_frame_helpers_preserve_outpaint_mask_and_source_guards() {
        assert_eq!(author_edit_frame(None, "t").unwrap(), None);
        assert!(author_edit_frame(Some([2.0, 0.0, 1.0, 1.0]), "t").is_err());
        let ef = author_edit_frame(Some([-0.5, 0.0, 2.0, 1.0]), "t").unwrap().unwrap();
        assert!(active_primary_edit_frame(0, false, true, Some(ef), (64, 64), (128, 64)).is_some());
        assert!(active_primary_edit_frame(1, false, true, Some(ef), (64, 64), (128, 64)).is_none());
        assert!(active_primary_edit_frame(0, true, true, Some(ef), (64, 64), (128, 64)).is_none());
        assert!(active_primary_edit_frame(0, false, true, Some(EditFrame::identity()), (64, 64), (64, 64)).is_none());
        assert!(active_primary_edit_frame(0, false, true, Some(EditFrame::identity()), (64, 64), (128, 64)).is_some());

        let rgb = vec![120u8; 64 * 64 * 3];
        let framed_rgb = prepare_conditioned_edit_frame_rgb(&rgb, (64, 64), (128, 64), (64, 32), &ef, true, "test").unwrap();
        assert_eq!(framed_rgb.cond_rgb.len(), 64 * 32 * 3);
        let mask = framed_rgb.outpaint_mask.as_deref().unwrap();
        assert_eq!((mask[32 * 128 + 4], mask[32 * 128 + 64]), (255, 0));
        assert!(framed_rgb.edit_source.is_some());

        let rgba = vec![180u8; 64 * 64 * 4];
        let framed_rgba = prepare_conditioned_edit_frame_rgba(&rgba, (64, 64), (128, 64), (128, 64), &ef, false, "test").unwrap();
        assert_eq!((framed_rgba.vlm_rgb.len(), framed_rgba.vae_rgba.len()), (128 * 64 * 3, 128 * 64 * 4));
        assert!(framed_rgba.outpaint_mask.is_some() && framed_rgba.edit_source.is_none());

        assert_eq!(preserve_outpaint_rgba8(vec![1, 2, 3, 255], 1, 1, None, None, "t").unwrap(), vec![1, 2, 3, 255]);
        assert_eq!(preserve_outpaint_rgb_as_rgba8(vec![1, 2, 3, 255], 1, 1, None, None, "t").unwrap(), vec![1, 2, 3, 255]);
    }
}
