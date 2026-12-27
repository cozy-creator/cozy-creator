//! Shared image sizing and placement. Keep model-specific presets in the plugin.
use cozy_plugin_spec::{AspectRatio, EditFrame as CatalogEditFrame};
use strassen_media::aspect::{
    AspectGridSpec, BINARY_MEGAPIXEL, DEFAULT_IMAGE_MEGAPIXELS, parse_aspect_pair,
};
use strassen_media::edit_frame::{
    DEFAULT_EDIT_FRAME_FEATHER_PX, EditFrame, OutpaintFill, PreparedEditFrame,
    aspect_ratio_mismatches, crop_edit_frame_overlap_rgba8, outpaint_paste_allowed,
    prepare_edit_frame, prepare_edit_frame_rgba8_with_fill, prepare_edit_frame_with_options,
    resolve_effective_edit_frame, resolve_inherited_canvas_aspect,
};
use strassen_media::edit_preserve::{
    SourceImage, snapback_localized_edit_rgb8, snapback_localized_edit_rgba8,
};
use strassen_media::fit::SizeRule;
use strassen_media::image::composite_rgba8_over_white;
use strassen_media::resize::{
    RoundingMode, resize_lanczos3_rgb8, resize_lanczos_rgba8_premultiplied,
};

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

/// Convert a wire-level catalog [`CatalogEditFrame`] into a media [`EditFrame`].
#[inline]
pub fn catalog_edit_frame(f: &CatalogEditFrame) -> EditFrame {
    EditFrame::rect(f.x, f.y, f.w, f.h).with_preserve_interior(f.preserve_interior)
}

/// Optionally crop packed RGBA8 pixels to `(left, top, crop_w, crop_h)`, returning the input
/// buffer untouched (zero copy) when `crop_box` is `None`, covers the full frame, or is invalid.
pub fn crop_rgba8_box(
    rgba: Vec<u8>,
    width: u32,
    height: u32,
    crop_box: Option<(u32, u32, u32, u32)>,
) -> (Vec<u8>, u32, u32) {
    match crop_box {
        Some((l, t, cw, ch))
            if cw > 0
                && ch > 0
                && l.checked_add(cw).is_some_and(|r| r <= width)
                && t.checked_add(ch).is_some_and(|b| b <= height)
                && !(l == 0 && t == 0 && cw == width && ch == height)
                && (width as usize)
                    .checked_mul(height as usize)
                    .and_then(|px| px.checked_mul(4))
                    .is_some_and(|len| rgba.len() >= len) =>
        {
            let (sw, lu, tu, cwu, chu) =
                (width as usize, l as usize, t as usize, cw as usize, ch as usize);
            let mut out = Vec::with_capacity(cwu * chu * 4);
            for y in tu..(tu + chu) {
                let start = (y * sw + lu) * 4;
                out.extend_from_slice(&rgba[start..start + cwu * 4]);
            }
            (out, cw, ch)
        }
        _ => (rgba, width, height),
    }
}

pub fn validated_edit_frame(frame: Option<EditFrame>) -> Result<Option<EditFrame>> {
    frame
        .map(|ef| {
            ef.validate().map_err(ModelError::InvalidInput)?;
            Ok(ef)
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

/// Validate an optional [`EditFrame`] inside a `strassen::prelude` author fn.
pub fn author_edit_frame(
    frame: Option<EditFrame>,
    op: &str,
) -> strassen::prelude::Result<Option<EditFrame>> {
    frame
        .map(|ef| {
            ef.validate().map_err(|detail| strassen::prelude::AuthorError::InvalidOp { op: op.to_owned(), detail })?;
            Ok(ef)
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

/// An extension whose added part wasn't painted is made at most this often, each time from another seed.
pub const EXTENSION_TRIES: u64 = 2;

/// Whether an extended picture is handed over (cr-637). If a side that was added, where `mask` is 255, is still what `canvas` had there, it's
/// made anew; the `last` try is handed over all the same, and the person is told.
pub fn keep_extension(
    req: &mut strassen::prelude::Request<'_>, rgb: &[u8], canvas: &SourceImage, mask: &[u8], last: bool, model_label: &str,
) -> strassen::prelude::Result<bool> {
    let painted = strassen_media::painted::added_part_painted(rgb, canvas, mask)
        .map_err(|e| author_op_err(format!("{model_label}::keep_extension"), e))?;
    if !painted {
        tracing::info!(model = model_label, last, "the model left an added side as it was given");
        if last {
            req.warn("edit_frame", "An added side stayed empty or has only stripes: try another seed, or say what should be there.");
        }
    }
    Ok(painted || last)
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
    } else if outpaint_mask.is_some() || !aspect_ratio_mismatches(cw, ch, cond_dims.0, cond_dims.1) {
        resize_lanczos3_rgb8(
            &full.rgb,
            cw as usize,
            ch as usize,
            cond_dims.0 as usize,
            cond_dims.1 as usize,
            RoundingMode::HalfAwayFromZero,
        )
        .map_err(|e| ef_err(e.to_string()))?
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
    let edit_source = if allow_edit_source && outpaint_mask.is_some() {
        Some(SourceImage::rgba8(cw as usize, ch as usize, full_rgba.clone())
            .map_err(|e| author_op_err(format!("{op_prefix}::edit_source"), e))?)
    } else {
        None
    };
    let (vlm_rgb, vae_rgba) = if cond_dims == canvas_dims {
        (full_rgb.rgb, full_rgba)
    } else if outpaint_mask.is_some() || !aspect_ratio_mismatches(cw, ch, cond_dims.0, cond_dims.1) {
        (
            resize_lanczos3_rgb8(
                &full_rgb.rgb,
                cw as usize,
                ch as usize,
                cond_dims.0 as usize,
                cond_dims.1 as usize,
                RoundingMode::HalfAwayFromZero,
            )
            .map_err(|e| ef_err(e.to_string()))?,
            resize_lanczos_rgba8_premultiplied(
                &full_rgba,
                cw as usize,
                ch as usize,
                cond_dims.0 as usize,
                cond_dims.1 as usize,
                RoundingMode::TiesToEven,
            )
            .map_err(|e| ef_err(e.to_string()))?,
        )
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

/// Returns `true` when automatic drift-less localized edit snapback (`cr-667`) should run after
/// VAE decode for an in-place image edit across `_/minimax-h3-image`, `_/p-h3-image`,
/// `_/qwen-image-2`, and `_/flux.3-klein`.
///
/// Explicitly excludes:
/// - `upscale` requests (own semantics; `KEEP_MAX_UPSCALE = 1.25×` also skips),
/// - Workflow (1) Pure Outpainting (`interior_preserve == true`), which keeps its `outpaint_mask`
///   path untouched,
/// - Workflow (2) Edit + Canvas Expansion (`edit_frame.has_outpaint()`), owned by `cr-664`/`cr-665`,
/// - Reference-only generations without an `<edit:name>` target (`!has_edit_target`).
pub fn should_apply_in_place_edit_snapback(
    has_edit_target: bool,
    upscale: bool,
    interior_preserve: bool,
    edit_frame: Option<EditFrame>,
    has_primary_ref: bool,
) -> bool {
    has_edit_target
        && !upscale
        && !interior_preserve
        && !edit_frame.is_some_and(|ef| ef.has_outpaint())
        && has_primary_ref
}

/// Re-open the raw full-resolution primary edit reference (`<Picture 1>` / `<image1>`) directly
/// from staged inputs at decode time for `cr-667` drift-less edit snapback.
///
/// - Works identically on fresh AND `cr-497` resumed runs with **0 bytes** in step checkpoints!
/// - Preserves full native 16 MP resolution (never uses the 2048 px / 1 MP conditioning downscale).
/// - Preserves source RGBA8 alpha so transparent cutouts auto-bypass safely on all 4 models.
/// - Applies exact full-resolution unresized crop when `edit_frame` is a pure crop.
pub async fn load_full_res_edit_snapback_source(
    req: &mut strassen::prelude::Request<'_>,
    primary_ref_artifact_id: &str,
    edit_frame: Option<EditFrame>,
    op: &str,
) -> strassen::prelude::Result<SourceImage> {
    let handle = req.staged_image(primary_ref_artifact_id)?;
    let host_img = req.open_image(&handle).await?;
    let (src_w, src_h) = (host_img.width(), host_img.height());
    let rgba = host_img.to_rgba8()?;
    let (pixels, w, h) = if let Some(ef) = edit_frame
        && ef.is_pure_crop()
    {
        crop_edit_frame_overlap_rgba8(&rgba, src_w, src_h, &ef)
            .map_err(|detail| author_op_err(op.to_owned(), detail))?
    } else {
        (rgba, src_w, src_h)
    };
    SourceImage::rgba8(w as usize, h as usize, pixels)
        .map_err(|e| author_op_err(op.to_owned(), e))
}

/// Run automatic drift-less localized edit snapback (`cr-667`) on decoded RGB8 output and log
/// alignment, keep-fraction, and bypass telemetry.
pub fn apply_in_place_edit_snapback_rgb8(
    source: &SourceImage,
    output_rgb: Vec<u8>,
    width: u32,
    height: u32,
    model_label: &str,
) -> strassen::prelude::Result<Vec<u8>> {
    let t0 = std::time::Instant::now();
    let (snapped, kept) =
        snapback_localized_edit_rgb8(source, &output_rgb, width as usize, height as usize)
            .map_err(|e| author_op_err(format!("{model_label}::edit_snapback"), e))?;
    tracing::info!(
        model = model_label,
        src_w = source.width,
        src_h = source.height,
        out_w = width,
        out_h = height,
        kept_fraction = format_args!("{:.4}", kept.fraction),
        scale = format_args!("{:.5}", kept.scale),
        shift_x = format_args!("{:.2}", kept.shift.0),
        shift_y = format_args!("{:.2}", kept.shift.1),
        skipped = kept.skipped.as_deref().unwrap_or("none"),
        elapsed_ms = format_args!("{:.1}", t0.elapsed().as_secs_f64() * 1000.0),
        "in-place drift-less edit snapback complete"
    );
    Ok(snapped)
}

/// Run automatic drift-less localized edit snapback (`cr-667`) on decoded RGBA8 output and log
/// alignment, keep-fraction, and bypass telemetry.
pub fn apply_in_place_edit_snapback_rgba8(
    source: &SourceImage,
    output_rgba: Vec<u8>,
    width: u32,
    height: u32,
    model_label: &str,
) -> strassen::prelude::Result<Vec<u8>> {
    let t0 = std::time::Instant::now();
    let (snapped, kept) =
        snapback_localized_edit_rgba8(source, output_rgba, width as usize, height as usize)
            .map_err(|e| author_op_err(format!("{model_label}::edit_snapback"), e))?;
    tracing::info!(
        model = model_label,
        src_w = source.width,
        src_h = source.height,
        out_w = width,
        out_h = height,
        kept_fraction = format_args!("{:.4}", kept.fraction),
        scale = format_args!("{:.5}", kept.scale),
        shift_x = format_args!("{:.2}", kept.shift.0),
        shift_y = format_args!("{:.2}", kept.shift.1),
        skipped = kept.skipped.as_deref().unwrap_or("none"),
        elapsed_ms = format_args!("{:.1}", t0.elapsed().as_secs_f64() * 1000.0),
        "in-place drift-less edit snapback complete"
    );
    Ok(snapped)
}

/// Parameters controlling automatic drift-less localized edit snapback (`cr-667`).
#[derive(Debug, Clone, Copy)]
pub struct InPlaceEditSnapback<'a> {
    pub has_edit_target: bool,
    pub upscale: bool,
    pub interior_preserve: bool,
    pub edit_frame: Option<EditFrame>,
    pub primary_ref_artifact_id: Option<&'a str>,
    pub model_label: &'a str,
}

/// Conditionally load the full-resolution primary edit source and apply drift-less localized edit
/// snapback (`cr-667`) to decoded RGB8 pixels when eligible, returning `output_rgb` untouched
/// otherwise.
pub async fn maybe_apply_in_place_edit_snapback_rgb8(
    req: &mut strassen::prelude::Request<'_>,
    output_rgb: Vec<u8>,
    width: u32,
    height: u32,
    snapback: InPlaceEditSnapback<'_>,
) -> strassen::prelude::Result<Vec<u8>> {
    let Some(primary_ref_id) = snapback.primary_ref_artifact_id else {
        return Ok(output_rgb);
    };
    if !should_apply_in_place_edit_snapback(
        snapback.has_edit_target,
        snapback.upscale,
        snapback.interior_preserve,
        snapback.edit_frame,
        true,
    ) {
        return Ok(output_rgb);
    }
    let op = format!("{}::edit_snapback", snapback.model_label);
    let src = load_full_res_edit_snapback_source(req, primary_ref_id, snapback.edit_frame, &op).await?;
    apply_in_place_edit_snapback_rgb8(&src, output_rgb, width, height, snapback.model_label)
}

/// Conditionally load the full-resolution primary edit source and apply drift-less localized edit
/// snapback (`cr-667`) to decoded RGBA8 pixels when eligible, returning `output_rgba` untouched
/// otherwise.
pub async fn maybe_apply_in_place_edit_snapback_rgba8(
    req: &mut strassen::prelude::Request<'_>,
    output_rgba: Vec<u8>,
    width: u32,
    height: u32,
    snapback: InPlaceEditSnapback<'_>,
) -> strassen::prelude::Result<Vec<u8>> {
    let Some(primary_ref_id) = snapback.primary_ref_artifact_id else {
        return Ok(output_rgba);
    };
    if !should_apply_in_place_edit_snapback(
        snapback.has_edit_target,
        snapback.upscale,
        snapback.interior_preserve,
        snapback.edit_frame,
        true,
    ) {
        return Ok(output_rgba);
    }
    let op = format!("{}::edit_snapback", snapback.model_label);
    let src = load_full_res_edit_snapback_source(req, primary_ref_id, snapback.edit_frame, &op).await?;
    apply_in_place_edit_snapback_rgba8(&src, output_rgba, width, height, snapback.model_label)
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
        assert!(validated_edit_frame(Some(EditFrame::rect(0., 0., 0., 1.))).is_err());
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
        let outpaint = EditFrame::rect(-0.5, 0.0, 2.0, 1.0);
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
        assert!(author_edit_frame(Some(EditFrame::rect(2.0, 0.0, 1.0, 1.0)), "t").is_err());
        let ef = author_edit_frame(Some(EditFrame::rect(-0.5, 0.0, 2.0, 1.0)), "t").unwrap().unwrap();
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
    }

    #[test]
    fn conditioned_edit_frame_preserves_fractional_overlap_on_16px_vs_32px_grid() {
        // Ideogram 4.6 Workflow (1) pure outpaint: 16-px output canvas `1168x896` vs 32-px
        // conditioning grid `1152x896`. Resampling `full` directly keeps the normalized source
        // footprint `[ox/cw, (ox+ow)/cw]` aligned with `edit_source`/`outpaint_mask` instead of
        // stripping 16 px solely from the open margin (12+ px seam shift).
        let (sw, sh) = (896u32, 896u32);
        let (cw, ch) = (1168u32, 896u32);
        let (cond_w, cond_h) = (1152u32, 896u32);
        let green_rgb = [20u8, 220, 20].repeat((sw * sh) as usize);
        let green_rgba = [20u8, 220, 20, 255].repeat((sw * sh) as usize);
        let mid_y = (ch / 2) as usize;

        for (label, frame) in [
            ("right_only", EditFrame::rect(0.0, 0.0, 1.3, 1.0).with_preserve_interior(true)),
            ("left_only", EditFrame::rect(-0.3, 0.0, 1.3, 1.0).with_preserve_interior(true)),
        ] {
            let rgb_res = prepare_conditioned_edit_frame_rgb_with_fill(
                &green_rgb, (sw, sh), (cw, ch), (cond_w, cond_h), &frame, true, OutpaintFill::White, "test",
            )
            .unwrap();
            let rgba_res = prepare_conditioned_edit_frame_rgba_with_fill(
                &green_rgba, (sw, sh), (cw, ch), (cond_w, cond_h), &frame, true, OutpaintFill::White, "test",
            )
            .unwrap();
            assert_eq!(rgb_res.overlap_rect, rgba_res.overlap_rect);
            let (ox, _, ow, _) = rgb_res.overlap_rect;
            let want_lo = f64::from(ox) / f64::from(cw);
            let want_hi = f64::from(ox + ow) / f64::from(cw);

            let find_green_span = |buf: &[u8], stride_ch: usize| -> (usize, usize) {
                let row = &buf[mid_y * (cond_w as usize) * stride_ch..(mid_y + 1) * (cond_w as usize) * stride_ch];
                let mut first = None;
                let mut last = 0usize;
                for x in 0..(cond_w as usize) {
                    let r = row[x * stride_ch];
                    let g = row[x * stride_ch + 1];
                    if g > 150 && r < 128 {
                        if first.is_none() {
                            first = Some(x);
                        }
                        last = x + 1;
                    }
                }
                (first.expect("green overlap present"), last)
            };

            for (kind, (lo, hi)) in [
                ("cond_rgb", find_green_span(&rgb_res.cond_rgb, 3)),
                ("vlm_rgb", find_green_span(&rgba_res.vlm_rgb, 3)),
                ("vae_rgba", find_green_span(&rgba_res.vae_rgba, 4)),
            ] {
                let got_lo = (lo as f64) / f64::from(cond_w);
                let got_hi = (hi as f64) / f64::from(cond_w);
                let tol = 1.5 / f64::from(cond_w);
                assert!(
                    (got_lo - want_lo).abs() <= tol && (got_hi - want_hi).abs() <= tol,
                    "{label}/{kind}: normalized overlap [{got_lo:.5}, {got_hi:.5}] drifted from [{want_lo:.5}, {want_hi:.5}]"
                );
            }
        }
    }

    #[test]
    fn in_place_edit_snapback_gate_scopes_strictly_to_non_outpaint_non_upscale_edits() {
        let pure_crop = EditFrame::rect(0.1, 0.1, 0.8, 0.8);
        let outpaint = EditFrame::rect(-0.25, 0.0, 1.5, 1.0);
        // In-place edit (single or multi-ref), identity frame, and pure crop: ENABLED.
        assert!(should_apply_in_place_edit_snapback(true, false, false, None, true));
        assert!(should_apply_in_place_edit_snapback(true, false, false, Some(EditFrame::identity()), true));
        assert!(should_apply_in_place_edit_snapback(true, false, false, Some(pure_crop), true));
        // Excluded modes: no `<edit:name>`, upscale, Workflow (1) pure outpaint,
        // Workflow (2) edit + canvas expansion, or missing primary reference.
        assert!(!should_apply_in_place_edit_snapback(false, false, false, None, true));
        assert!(!should_apply_in_place_edit_snapback(true, true, false, None, true));
        assert!(!should_apply_in_place_edit_snapback(true, false, true, Some(outpaint.with_preserve_interior(true)), true));
        assert!(!should_apply_in_place_edit_snapback(true, false, false, Some(outpaint), true));
        assert!(!should_apply_in_place_edit_snapback(true, false, false, None, false));
    }

    #[test]
    fn catalog_edit_frame_and_crop_rgba8_box_handle_valid_and_boundary_cases() {
        let cf = CatalogEditFrame { x: -0.25, y: 0.1, w: 1.5, h: 0.8, preserve_interior: true };
        assert_eq!(catalog_edit_frame(&cf), EditFrame::rect(-0.25, 0.1, 1.5, 0.8).with_preserve_interior(true));

        let mut rgba = Vec::with_capacity(4 * 4 * 4);
        for y in 0..4u8 {
            for x in 0..4u8 {
                rgba.extend_from_slice(&[x, y, 99, 255]);
            }
        }
        assert_eq!(crop_rgba8_box(rgba.clone(), 4, 4, None), (rgba.clone(), 4, 4));
        assert_eq!(crop_rgba8_box(rgba.clone(), 4, 4, Some((0, 0, 4, 4))), (rgba.clone(), 4, 4));
        assert_eq!(crop_rgba8_box(rgba.clone(), 4, 4, Some((3, 0, 2, 1))), (rgba.clone(), 4, 4));
        assert_eq!(crop_rgba8_box(rgba.clone(), 4, 4, Some((u32::MAX, 0, 1, 1))), (rgba.clone(), 4, 4));
        let (cropped, cw, ch) = crop_rgba8_box(rgba, 4, 4, Some((1, 2, 2, 2)));
        assert_eq!((cw, ch), (2, 2));
        assert_eq!(&cropped[0..4], &[1, 2, 99, 255]);
        assert_eq!(&cropped[12..16], &[2, 3, 99, 255]);
    }
}
