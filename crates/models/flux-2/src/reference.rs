//! FLUX.2 reference image preprocessing, `<key>` -> `image N` mention rewriting,
//! canvas grid validation, and Lanczos-3 RGB resampling.
//!
//! Mirrors `packages/flux-2/flux_2/__init__.py` (`_said`, `SIZES`, `MAX_PICTURES`, `UPSCALE_PROMPT`)
//! and `packages/flux-2/flux_2/model.py` (`prepare_references`, BFL `default_prep`).

use serde::{Deserialize, Serialize};

use crate::{FLUX2_PATCH_PX, Flux2Error, Result};

/// Maximum number of reference images accepted by FLUX.2 (`packages/flux-2/flux_2/__init__.py::MAX_PICTURES`).
pub const MAX_REFERENCES: usize = 10;

/// Minimum allowed canvas side length in pixels (`packages/flux-2/flux_2/model.py::MIN_SIDE`).
pub const MIN_SIDE: u32 = 64;

/// Maximum allowed canvas side length in pixels (`packages/flux-2/flux_2/model.py::MAX_SIDE`).
pub const MAX_SIDE: u32 = 4096;

/// Minimum allowed canvas area in pixels (`64² = 4,096`).
pub const MIN_PIXELS: u64 = (MIN_SIDE as u64) * (MIN_SIDE as u64);

/// Maximum allowed canvas area in pixels (`4.0 MiP = 4 << 20 = 4,194,304`).
pub const MAX_PIXELS: u64 = 4 << 20;

/// Maximum aspect ratio (longer / shorter side) before center-cropping reference images (`8:1`).
pub const MAX_REFERENCE_ASPECT: u32 = 8;

/// BFL reference pixel-area cap when a single reference is supplied (`2024²`).
pub const SINGLE_REFERENCE_PIXELS: u64 = 2024 * 2024;

/// BFL reference pixel-area cap per image when multiple references are supplied (`1024²`).
pub const MULTI_REFERENCE_PIXELS: u64 = 1024 * 1024;

/// Canonical prompt used by the FLUX.2 `upscale` tool (`packages/flux-2/flux_2/__init__.py::UPSCALE_PROMPT`).
pub const UPSCALE_PROMPT: &str = "Upscale image 1 to a higher resolution. Keep the picture exactly as it is: \
the same composition, framing, colours, lighting and every detail; only make it sharper and more finely detailed.";

/// Result of rewriting `<key>` mentions in a FLUX.2 prompt to 1-based `image N` labels.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MentionRewriteResult {
    /// Rewritten prompt text with kept `<key>` occurrences replaced by `image 1`, `image 2`, ...
    pub prompt: String,
    /// Ordered keys kept (at most [`MAX_REFERENCES`]).
    pub kept_keys: Vec<String>,
    /// Overflow keys beyond [`MAX_REFERENCES`], in original mention order.
    pub dropped_keys: Vec<String>,
    /// Human-readable adjustment warnings (non-empty when `reference_keys.len() > MAX_REFERENCES`).
    pub warnings: Vec<String>,
}

/// Rewrite `<key>` mentions into FLUX.2's 1-based `image N` convention (matching Python `_said`),
/// capping at [`MAX_REFERENCES`] (`10`) and emitting an adjustment warning on overflow.
pub fn rewrite_prompt_mentions<S: AsRef<str>>(
    prompt: &str,
    reference_keys: &[S],
) -> MentionRewriteResult {
    let mut warnings = Vec::new();
    let (kept_slice, dropped_slice) = if reference_keys.len() > MAX_REFERENCES {
        let (kept, dropped) = reference_keys.split_at(MAX_REFERENCES);
        let dropped_labels: Vec<String> = dropped
            .iter()
            .map(|k| format!("<{}>", k.as_ref()))
            .collect();
        warnings.push(format!(
            "FLUX.2 takes {MAX_REFERENCES} pictures, so it goes without {}",
            dropped_labels.join(", ")
        ));
        (kept, dropped)
    } else {
        (reference_keys, &reference_keys[0..0])
    };

    let kept_keys: Vec<String> = kept_slice.iter().map(|k| k.as_ref().to_owned()).collect();
    let dropped_keys: Vec<String> = dropped_slice.iter().map(|k| k.as_ref().to_owned()).collect();

    let mut said = prompt.to_owned();
    for (idx, key) in kept_keys.iter().enumerate() {
        let token = format!("<{key}>");
        let label = format!("image {}", idx + 1);
        said = said.replace(&token, &label);
    }

    MentionRewriteResult {
        prompt: said,
        kept_keys,
        dropped_keys,
        warnings,
    }
}

/// Intermediate and final geometry computed by [`plan_reference_prep`] / [`prepare_reference_size`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReferencePrepPlan {
    /// Center-crop dimensions after enforcing max `8:1` aspect ratio.
    pub aspect_crop: (u32, u32),
    /// Dimensions after upscaling small sides so `min(w, h) >= 64` and enforcing the area cap
    /// (`2024²` for 1 reference, `1024²` for multiple references).
    pub resized: (u32, u32),
    /// Final dimensions after center-cropping onto the `16`-pixel grid (`FLUX2_PATCH_PX`).
    pub final_size: (u32, u32),
}

/// Compute the exact BFL `default_prep` geometry for a reference image of `(width, height)`
/// given `num_references` total reference images in the request:
/// 1. Center-crop to at most `8:1` aspect ratio.
/// 2. Scale up proportionally if `min(w, h) < 64`.
/// 3. Scale down proportionally if `w * h > limit` (`2024²` when `num_references <= 1`, `1024²` otherwise).
/// 4. Center-crop to a multiple of `16` ([`FLUX2_PATCH_PX`]).
pub fn plan_reference_prep(
    width: u32,
    height: u32,
    num_references: usize,
) -> Result<ReferencePrepPlan> {
    if width == 0 || height == 0 {
        return Err(Flux2Error::Config(format!(
            "reference image dimensions must be non-zero, got {width}x{height}"
        )));
    }

    // 1. Center-crop max 8:1 aspect ratio.
    let crop_w = width.min(height.saturating_mul(MAX_REFERENCE_ASPECT));
    let crop_h = height.min(width.saturating_mul(MAX_REFERENCE_ASPECT));

    // 2. Scale up if min(w, h) < 64.
    let (mut cur_w, mut cur_h) = (crop_w, crop_h);
    let min_dim = cur_w.min(cur_h);
    if min_dim < MIN_SIDE {
        let scale = f64::from(MIN_SIDE) / f64::from(min_dim);
        cur_w = ((f64::from(cur_w) * scale).round() as u32).max(MIN_SIDE);
        cur_h = ((f64::from(cur_h) * scale).round() as u32).max(MIN_SIDE);
    }

    // 3. Area cap: 2024² for 1 reference, 1024² per image for multiple references.
    let limit = if num_references <= 1 {
        SINGLE_REFERENCE_PIXELS
    } else {
        MULTI_REFERENCE_PIXELS
    };
    let area = u64::from(cur_w) * u64::from(cur_h);
    if area > limit {
        let scale = (limit as f64 / area as f64).sqrt();
        cur_w = ((f64::from(cur_w) * scale).floor() as u32).max(FLUX2_PATCH_PX);
        cur_h = ((f64::from(cur_h) * scale).floor() as u32).max(FLUX2_PATCH_PX);
    }

    // 4. Center-crop to multiple of 16.
    let final_w = (cur_w / FLUX2_PATCH_PX) * FLUX2_PATCH_PX;
    let final_h = (cur_h / FLUX2_PATCH_PX) * FLUX2_PATCH_PX;
    if final_w == 0 || final_h == 0 {
        return Err(Flux2Error::Config(format!(
            "reference image {width}x{height} collapsed below {FLUX2_PATCH_PX}px grid"
        )));
    }

    Ok(ReferencePrepPlan {
        aspect_crop: (crop_w, crop_h),
        resized: (cur_w, cur_h),
        final_size: (final_w, final_h),
    })
}

/// Compute the final `(width, height)` of a FLUX.2 reference image after BFL's `default_prep`.
pub fn prepare_reference_size(
    width: u32,
    height: u32,
    num_references: usize,
) -> Result<(u32, u32)> {
    Ok(plan_reference_prep(width, height, num_references)?.final_size)
}

/// Validate a FLUX.2 output canvas size against the `64..=4096` px side bounds,
/// `64²..=4.0 MP` area bounds, and `16`-pixel latent patch grid.
pub fn validate_canvas_size(width: u32, height: u32) -> Result<()> {
    if !(MIN_SIDE..=MAX_SIDE).contains(&width) || !(MIN_SIDE..=MAX_SIDE).contains(&height) {
        return Err(Flux2Error::Config(format!(
            "FLUX.2 canvas sides ({width}x{height}) must be within {MIN_SIDE}..={MAX_SIDE} px"
        )));
    }
    if !width.is_multiple_of(FLUX2_PATCH_PX) || !height.is_multiple_of(FLUX2_PATCH_PX) {
        return Err(Flux2Error::Config(format!(
            "FLUX.2 canvas size ({width}x{height}) must be a multiple of {FLUX2_PATCH_PX} px"
        )));
    }
    let pixels = u64::from(width) * u64::from(height);
    if !(MIN_PIXELS..=MAX_PIXELS).contains(&pixels) {
        return Err(Flux2Error::Config(format!(
            "FLUX.2 canvas area ({width}x{height} = {pixels} px) must be within {MIN_PIXELS}..={MAX_PIXELS} px (4.0 MiP)"
        )));
    }
    Ok(())
}

/// Fit an aspect ratio `(source_w, source_h)` to `target_megapixels` (in `1024²` MiP units)
/// on FLUX.2's `16`-pixel grid within `64..=4096` px sides and `64²..=4.0 MiP` area.
/// Returns `(width, height, warnings)`.
pub fn fit_canvas_size(
    source_w: u32,
    source_h: u32,
    target_megapixels: f64,
) -> Result<(u32, u32, Vec<String>)> {
    if source_w == 0 || source_h == 0 {
        return Err(Flux2Error::Config(format!(
            "source dimensions must be non-zero, got {source_w}x{source_h}"
        )));
    }
    if !target_megapixels.is_finite() || target_megapixels <= 0.0 {
        return Err(Flux2Error::Config(format!(
            "target_megapixels must be positive and finite, got {target_megapixels}"
        )));
    }

    let mut warnings = Vec::new();
    let raw_area = target_megapixels * (1u64 << 20) as f64;
    let clamped_area = raw_area.clamp(MIN_PIXELS as f64, MAX_PIXELS as f64);
    if raw_area < MIN_PIXELS as f64 - 1.0 {
        warnings.push(format!(
            "canvas area clamped up to FLUX.2's minimum ({MIN_PIXELS} px)"
        ));
    } else if raw_area > MAX_PIXELS as f64 + 1.0 {
        warnings.push(format!(
            "canvas area clamped down to FLUX.2's 4 MP maximum ({MAX_PIXELS} px)"
        ));
    }

    let ar = f64::from(source_w) / f64::from(source_h);
    let ideal_w = (clamped_area * ar).sqrt();
    let ideal_h = (clamped_area / ar).sqrt();

    let snap = |v: f64| -> u32 {
        let clamped = v.clamp(f64::from(MIN_SIDE), f64::from(MAX_SIDE));
        let snapped = ((clamped / f64::from(FLUX2_PATCH_PX)).round() as u32) * FLUX2_PATCH_PX;
        snapped.clamp(MIN_SIDE, MAX_SIDE)
    };
    let mut w = snap(ideal_w);
    let mut h = snap(ideal_h);

    if ideal_w < f64::from(MIN_SIDE)
        || ideal_w > f64::from(MAX_SIDE)
        || ideal_h < f64::from(MIN_SIDE)
        || ideal_h > f64::from(MAX_SIDE)
    {
        warnings.push(format!(
            "canvas sides clamped to {MIN_SIDE}..={MAX_SIDE} px ({w}x{h})"
        ));
    }

    while u64::from(w) * u64::from(h) > MAX_PIXELS {
        if w >= h && w > MIN_SIDE {
            w -= FLUX2_PATCH_PX;
        } else if h > MIN_SIDE {
            h -= FLUX2_PATCH_PX;
        } else {
            break;
        }
    }

    validate_canvas_size(w, h)?;
    Ok((w, h, warnings))
}

/// Center-crop an interleaved RGB8 buffer (`[src_h, src_w, 3]`) to `(dst_w, dst_h)`.
pub fn center_crop_rgb(
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Result<Vec<u8>> {
    let expected = (src_w as usize)
        .checked_mul(src_h as usize)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| Flux2Error::Config("RGB image size overflow".into()))?;
    if rgb.len() != expected {
        return Err(Flux2Error::Config(format!(
            "RGB buffer length {} != expected {expected} for {src_w}x{src_h}x3",
            rgb.len()
        )));
    }
    if dst_w > src_w || dst_h > src_h || dst_w == 0 || dst_h == 0 {
        return Err(Flux2Error::Config(format!(
            "invalid center crop {dst_w}x{dst_h} from {src_w}x{src_h}"
        )));
    }
    if dst_w == src_w && dst_h == src_h {
        return Ok(rgb.to_vec());
    }
    let left = ((src_w - dst_w) / 2) as usize;
    let top = ((src_h - dst_h) / 2) as usize;
    let dst_row_bytes = (dst_w as usize) * 3;
    let src_row_bytes = (src_w as usize) * 3;
    let mut out = vec![0u8; (dst_h as usize) * dst_row_bytes];
    for y in 0..(dst_h as usize) {
        let src_off = (top + y) * src_row_bytes + left * 3;
        let dst_off = y * dst_row_bytes;
        out[dst_off..dst_off + dst_row_bytes]
            .copy_from_slice(&rgb[src_off..src_off + dst_row_bytes]);
    }
    Ok(out)
}

#[inline]
fn lanczos3_kernel(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1e-12 {
        return 1.0;
    }
    if ax >= 3.0 {
        return 0.0;
    }
    let pi_x = std::f64::consts::PI * ax;
    let pi_x_3 = pi_x / 3.0;
    (pi_x.sin() / pi_x) * (pi_x_3.sin() / pi_x_3)
}

fn build_lanczos3_taps(src_len: usize, dst_len: usize) -> Vec<(usize, Vec<f64>)> {
    let scale = (src_len as f64) / (dst_len as f64);
    let filter_scale = scale.max(1.0);
    let support = 3.0 * filter_scale;
    let mut taps = Vec::with_capacity(dst_len);
    for dst_i in 0..dst_len {
        let center = (dst_i as f64 + 0.5) * scale - 0.5;
        let start = ((center - support).floor() as isize).max(0) as usize;
        let end = ((center + support).ceil() as isize).min(src_len as isize - 1) as usize;
        let mut weights = Vec::with_capacity(end - start + 1);
        let mut wsum = 0.0_f64;
        for src_i in start..=end {
            let w = lanczos3_kernel((src_i as f64 - center) / filter_scale);
            weights.push(w);
            wsum += w;
        }
        if wsum.abs() > 1e-12 {
            for w in &mut weights {
                *w /= wsum;
            }
        }
        taps.push((start, weights));
    }
    taps
}

/// Separable Lanczos-3 resampling of interleaved RGB8 `[src_h, src_w, 3]` -> `[dst_h, dst_w, 3]`
/// (matching PIL `Image.Resampling.LANCZOS`).
pub fn resize_rgb_lanczos(
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Result<Vec<u8>> {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return Err(Flux2Error::Config(format!(
            "resize dimensions must be non-zero: {src_w}x{src_h} -> {dst_w}x{dst_h}"
        )));
    }
    let expected = (src_w as usize)
        .checked_mul(src_h as usize)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| Flux2Error::Config("RGB resize size overflow".into()))?;
    if rgb.len() != expected {
        return Err(Flux2Error::Config(format!(
            "RGB buffer length {} != expected {expected} for {src_w}x{src_h}x3",
            rgb.len()
        )));
    }
    if src_w == dst_w && src_h == dst_h {
        return Ok(rgb.to_vec());
    }

    let (sw, sh, dw, dh) = (src_w as usize, src_h as usize, dst_w as usize, dst_h as usize);
    let h_taps = build_lanczos3_taps(sw, dw);
    let v_taps = build_lanczos3_taps(sh, dh);

    // Horizontal pass: [sh, sw, 3] -> [sh, dw, 3] in f64.
    let mut horiz = vec![0.0_f64; sh * dw * 3];
    for y in 0..sh {
        let src_row = y * sw * 3;
        let dst_row = y * dw * 3;
        for (x, (start, weights)) in h_taps.iter().enumerate() {
            let mut acc = [0.0_f64; 3];
            for (k, &w) in weights.iter().enumerate() {
                let off = src_row + (start + k) * 3;
                acc[0] += f64::from(rgb[off]) * w;
                acc[1] += f64::from(rgb[off + 1]) * w;
                acc[2] += f64::from(rgb[off + 2]) * w;
            }
            let out_off = dst_row + x * 3;
            horiz[out_off] = acc[0];
            horiz[out_off + 1] = acc[1];
            horiz[out_off + 2] = acc[2];
        }
    }

    // Vertical pass: [sh, dw, 3] -> [dh, dw, 3] u8.
    let mut out = vec![0u8; dh * dw * 3];
    for (y, (start, weights)) in v_taps.iter().enumerate() {
        let dst_row = y * dw * 3;
        for x in 0..dw {
            let mut acc = [0.0_f64; 3];
            for (k, &w) in weights.iter().enumerate() {
                let off = ((start + k) * dw + x) * 3;
                acc[0] += horiz[off] * w;
                acc[1] += horiz[off + 1] * w;
                acc[2] += horiz[off + 2] * w;
            }
            let out_off = dst_row + x * 3;
            out[out_off] = acc[0].round().clamp(0.0, 255.0) as u8;
            out[out_off + 1] = acc[1].round().clamp(0.0, 255.0) as u8;
            out[out_off + 2] = acc[2].round().clamp(0.0, 255.0) as u8;
        }
    }
    Ok(out)
}

/// Apply FLUX.2's full BFL `default_prep` preprocessing pipeline to an RGB8 reference image:
/// 1. Center-crop max `8:1` aspect ratio.
/// 2. Lanczos-3 upscale if `min(w, h) < 64`, and Lanczos-3 downscale if area exceeds
///    `2024²` (1 ref) or `1024²` (multiple refs).
/// 3. Center-crop onto the `16`-pixel grid.
pub fn prepare_reference_rgb(
    rgb: &[u8],
    width: u32,
    height: u32,
    num_references: usize,
) -> Result<(Vec<u8>, u32, u32)> {
    let plan = plan_reference_prep(width, height, num_references)?;
    let cropped = center_crop_rgb(rgb, width, height, plan.aspect_crop.0, plan.aspect_crop.1)?;
    let resized = resize_rgb_lanczos(
        &cropped,
        plan.aspect_crop.0,
        plan.aspect_crop.1,
        plan.resized.0,
        plan.resized.1,
    )?;
    let aligned = center_crop_rgb(
        &resized,
        plan.resized.0,
        plan.resized.1,
        plan.final_size.0,
        plan.final_size.1,
    )?;
    Ok((aligned, plan.final_size.0, plan.final_size.1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mention_rewrite_handles_up_to_10_refs_and_warns_on_overflow() {
        let keys: Vec<String> = (1..=3).map(|i| format!("pic{i}")).collect();
        let res = rewrite_prompt_mentions(
            "Put <pic1> next to <pic2> in the style of <pic3>, keep <pic1> smiling",
            &keys,
        );
        assert_eq!(
            res.prompt,
            "Put image 1 next to image 2 in the style of image 3, keep image 1 smiling"
        );
        assert_eq!(res.kept_keys, keys);
        assert!(res.dropped_keys.is_empty());
        assert!(res.warnings.is_empty());

        // Exactly 10 references -> no warning.
        let ten_keys: Vec<String> = (1..=10).map(|i| format!("r{i}")).collect();
        let ten_res = rewrite_prompt_mentions("Combine <r1> and <r10>", &ten_keys);
        assert_eq!(ten_res.prompt, "Combine image 1 and image 10");
        assert_eq!(ten_res.kept_keys.len(), MAX_REFERENCES);
        assert!(ten_res.dropped_keys.is_empty());
        assert!(ten_res.warnings.is_empty());

        // 12 references -> capped at 10, dropped keys left unreplaced, explicit warning emitted.
        let twelve_keys: Vec<String> = (1..=12).map(|i| format!("img{i}")).collect();
        let over = rewrite_prompt_mentions(
            "Use <img1>, <img10>, <img11>, and <img12>",
            &twelve_keys,
        );
        assert_eq!(over.kept_keys.len(), 10);
        assert_eq!(over.dropped_keys, vec!["img11", "img12"]);
        assert_eq!(over.prompt, "Use image 1, image 10, <img11>, and <img12>");
        assert_eq!(over.warnings.len(), 1);
        assert!(over.warnings[0].contains("FLUX.2 takes 10 pictures"));
        assert!(over.warnings[0].contains("<img11>, <img12>"));
    }

    #[test]
    fn prepare_reference_size_enforces_8_to_1_min64_area_caps_and_16px_grid() {
        // 1. 8:1 aspect ratio center crop (e.g. 2000 x 100 -> 800 x 100 -> grid 800 x 96).
        let plan_wide = plan_reference_prep(2000, 100, 1).unwrap();
        assert_eq!(plan_wide.aspect_crop, (800, 100));
        assert_eq!(plan_wide.final_size, (800, 96));

        let plan_tall = plan_reference_prep(100, 2000, 1).unwrap();
        assert_eq!(plan_tall.aspect_crop, (100, 800));
        assert_eq!(plan_tall.final_size, (96, 800));

        // 2. Scale up if min(w, h) < 64 (e.g. 32 x 48 -> scale 2.0 -> 64 x 96).
        assert_eq!(prepare_reference_size(32, 48, 1).unwrap(), (64, 96));
        // Tiny extreme aspect (1000 x 10 -> 8:1 crop 80 x 10 -> scale 6.4 -> 512 x 64).
        assert_eq!(prepare_reference_size(1000, 10, 1).unwrap(), (512, 64));

        // 3. Single-ref 2024² cap vs multi-ref 1024² cap.
        let (sw, sh) = prepare_reference_size(4096, 4096, 1).unwrap();
        assert_eq!((sw, sh), (2016, 2016));
        assert!(u64::from(sw) * u64::from(sh) <= SINGLE_REFERENCE_PIXELS);
        assert_eq!(sw % 16, 0);
        assert_eq!(sh % 16, 0);

        let (mw, mh) = prepare_reference_size(4096, 4096, 2).unwrap();
        assert_eq!((mw, mh), (1024, 1024));
        assert!(u64::from(mw) * u64::from(mh) <= MULTI_REFERENCE_PIXELS);

        // 2000x2000 fits under single-ref 2024² (4,000,000 <= 4,096,576) -> only 16px snap to 1984x1984?
        // 2000 / 16 = 125 exactly! So 2000x2000 stays 2000x2000 for 1 ref, but shrinks to 1024x1024 for 2 refs.
        assert_eq!(prepare_reference_size(2000, 2000, 1).unwrap(), (2000, 2000));
        assert_eq!(prepare_reference_size(2000, 2000, 3).unwrap(), (1024, 1024));

        // 4. Center-crop to multiple of 16.
        assert_eq!(prepare_reference_size(519, 527, 1).unwrap(), (512, 512));

        // 5. Reject zero sides.
        assert!(prepare_reference_size(0, 512, 1).is_err());
        assert!(prepare_reference_size(512, 0, 1).is_err());
    }

    #[test]
    fn canvas_size_validation_and_fit_obey_flux2_grid_and_4mp_limit() {
        validate_canvas_size(64, 64).unwrap();
        validate_canvas_size(1024, 1024).unwrap();
        validate_canvas_size(2048, 2048).unwrap();
        validate_canvas_size(4096, 1024).unwrap();

        // Out of range / non-multiple of 16 / > 4 MP rejected.
        assert!(validate_canvas_size(48, 64).is_err());
        assert!(validate_canvas_size(4112, 64).is_err());
        assert!(validate_canvas_size(1000, 1000).is_err());
        assert!(validate_canvas_size(2064, 2064).is_err()); // > 4 MiP

        let (w, h, warns) = fit_canvas_size(1920, 1080, 4.0).unwrap();
        validate_canvas_size(w, h).unwrap();
        assert!(warns.is_empty());
        assert!(u64::from(w) * u64::from(h) <= MAX_PIXELS);

        // Requesting 8 MP clamps down to <= 4 MP with maximum warning.
        let (cw, ch, cwarns) = fit_canvas_size(1000, 1000, 8.0).unwrap();
        validate_canvas_size(cw, ch).unwrap();
        assert!(!cwarns.is_empty());
        assert!(cwarns.iter().any(|w| w.contains("maximum")));
        assert_eq!((cw, ch), (2048, 2048));

        // Requesting tiny area (< 64²) clamps up to 64x64 with minimum warning.
        let (mw, mh, mwarns) = fit_canvas_size(1000, 1000, 0.0001).unwrap();
        validate_canvas_size(mw, mh).unwrap();
        assert!(mwarns.iter().any(|w| w.contains("minimum")));
        assert_eq!((mw, mh), (64, 64));
    }

    #[test]
    fn prepare_reference_rgb_preserves_constant_color_across_crop_and_lanczos() {
        let (w, h) = (32u32, 48u32);
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for _ in 0..(w * h) {
            rgb.extend_from_slice(&[42, 128, 211]);
        }
        let (out, ow, oh) = prepare_reference_rgb(&rgb, w, h, 1).unwrap();
        assert_eq!((ow, oh), (64, 96));
        assert_eq!(out.len(), (ow * oh * 3) as usize);
        for px in out.as_chunks::<3>().0 {
            assert_eq!(px, &[42, 128, 211]);
        }
    }
}
