//! Shared BF16-LUT, bicubic/Lanczos+pad/crop, RGBA crop/inpaint, padded face-tile crop &
//! feathered composite, and orbit thumbnail PSNR / 4%-rim backdrop platform primitives.

use std::sync::OnceLock;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use crate::mask::{InpaintFeatherConfig, MaskBlurKernel, feather_inpaint_mask_f32};
use crate::resize::{CropRegion, PadMode, RoundingMode, center_crop_rgb_u8, crop_rgb_u8, downsample_rgb8_max_pixels, pad_rgb8, resize_bicubic_interleaved_f32, resize_cover_crop_bicubic_interleaved_f32, resize_lanczos_rgba8_premultiplied, resize_lanczos3_rgb8};
use crate::{MediaError, Result};

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];
/// Unpadded content rectangle `(left, top, right, bottom)` returned when padding is applied.
pub type PadCropBox = (u32, u32, u32, u32);

fn build_bf16_lut(mean: f32, std: f32) -> Vec<u8> {
    (0..65_536u32).map(|b| ((f32::from_bits(b << 16) * std + mean).clamp(0.0, 1.0) * 255.0).round().clamp(0.0, 255.0) as u8).collect()
}

fn map_bf16_ncthw(t: usize, h: usize, w: usize, luts: [&[u8]; 3], read_u16: impl Fn(usize, usize) -> u16 + Sync) -> Result<Vec<u8>> {
    let thw = t.checked_mul(h).and_then(|n| n.checked_mul(w)).ok_or_else(|| MediaError::Geometry("NCTHW overflow".into()))?;
    let elems = thw.checked_mul(3).ok_or_else(|| MediaError::Geometry("NCTHW overflow".into()))?;
    let mut out = vec![0u8; elems];
    if elems == 0 { return Ok(out); }
    let hw = h * w;
    out.par_chunks_mut(hw * 3).enumerate().for_each(|(ti, frame)| {
        for p in 0..hw { let i = ti * hw + p; (frame[p * 3], frame[p * 3 + 1], frame[p * 3 + 2]) = (luts[0][read_u16(0, i) as usize], luts[1][read_u16(1, i) as usize], luts[2][read_u16(2, i) as usize]); }
    });
    Ok(out)
}

/// Convert `[-1, 1]` BF16 `[1, 3, T, H, W]` bits to packed `[T, H, W, 3]` RGB8 via 65,536-entry LUT.
pub fn bf16_ncthw_to_rgb8(bf16_bits: &[u16], t: usize, h: usize, w: usize) -> Result<Vec<u8>> {
    static LUT: OnceLock<Vec<u8>> = OnceLock::new();
    let thw = t.checked_mul(h).and_then(|n| n.checked_mul(w)).ok_or_else(|| MediaError::Geometry("overflow".into()))?;
    if bf16_bits.len() != thw.saturating_mul(3) { return Err(MediaError::Geometry("bf16_ncthw_to_rgb8 length mismatch".into())); }
    let l = LUT.get_or_init(|| build_bf16_lut(0.5, 0.5)).as_slice();
    map_bf16_ncthw(t, h, w, [l, l, l], |c, idx| bf16_bits[c * thw + idx])
}

/// Convert ImageNet-normalized little-endian BF16 bytes `[1, 3, T, H, W]` to packed RGB8 via 3×65,536 LUT.
pub fn bf16_ncthw_bytes_imagenet_to_rgb8(raw_bf16: &[u8], t: usize, h: usize, w: usize) -> Result<Vec<u8>> {
    static LUT: OnceLock<[Vec<u8>; 3]> = OnceLock::new();
    let thw = t.checked_mul(h).and_then(|n| n.checked_mul(w)).ok_or_else(|| MediaError::Geometry("overflow".into()))?;
    if raw_bf16.len() != thw.saturating_mul(6) { return Err(MediaError::Geometry("bf16_ncthw_bytes_imagenet_to_rgb8 length mismatch".into())); }
    let luts = LUT.get_or_init(|| std::array::from_fn(|c| build_bf16_lut(IMAGENET_MEAN[c], IMAGENET_STD[c])));
    map_bf16_ncthw(t, h, w, [&luts[0], &luts[1], &luts[2]], |c, idx| {
        let o = (c * thw + idx) * 2; u16::from_le_bytes([raw_bf16[o], raw_bf16[o + 1]])
    })
}

/// Catmull-Rom bicubic resize for packed RGB8 (zero-stretch cover-crop when `cover_crop = true`).
pub fn resize_bicubic_rgb8(rgb: &[u8], src_w: usize, src_h: usize, dst_w: usize, dst_h: usize, cover_crop: bool) -> Result<Vec<u8>> {
    let exp = src_w.checked_mul(src_h).and_then(|n| n.checked_mul(3)).ok_or_else(|| MediaError::Geometry("overflow".into()))?;
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 || rgb.len() != exp { return Err(MediaError::Geometry("resize_bicubic_rgb8 invalid dims".into())); }
    if (src_w, src_h) == (dst_w, dst_h) { return Ok(rgb.to_vec()); }
    let src_f32: Vec<f32> = rgb.iter().map(|&b| f32::from(b) / 255.0).collect();
    let res = if cover_crop { resize_cover_crop_bicubic_interleaved_f32(&src_f32, src_w, src_h, dst_w, dst_h, 3)? } else { resize_bicubic_interleaved_f32(&src_f32, src_w, src_h, dst_w, dst_h, 3)? };
    Ok(res.into_iter().map(|v| (v * 255.0).clamp(0.0, 255.0).round() as u8).collect())
}

/// Lanczos-3 resize RGB8 to `fit_size`, then center-crop and/or reflect/symmetric pad into `canvas_size`.
pub fn resize_lanczos_reflect_pad_center_crop_rgb8(
    rgb: &[u8], src_size: (u32, u32), fit_size: (u32, u32), canvas_size: (u32, u32), pad_mode: PadMode, rounding: RoundingMode,
) -> Result<(Vec<u8>, Option<PadCropBox>)> {
    let ((sw, sh), (mut cur_w, mut cur_h), (cw, ch)) = (src_size, fit_size, canvas_size);
    let mut cur = resize_lanczos3_rgb8(rgb, sw as usize, sh as usize, cur_w as usize, cur_h as usize, rounding)?;
    let (crop_w, crop_h) = (cur_w.min(cw), cur_h.min(ch));
    if crop_w < cur_w || crop_h < cur_h { cur = center_crop_rgb_u8(&cur, cur_w, cur_h, crop_w, crop_h)?; (cur_w, cur_h) = (crop_w, crop_h); }
    if (cur_w, cur_h) == (cw, ch) { return Ok((cur, None)); }
    let (left, top) = ((cw - cur_w) / 2, (ch - cur_h) / 2);
    Ok((pad_rgb8(&cur, (cur_w, cur_h), (cw, ch), (left, top), pad_mode)?, Some((left, top, left + cur_w, top + cur_h))))
}

/// Crop a packed `[height, width, 4]` RGBA8 buffer to `region`.
pub fn crop_rgba8(rgba: &[u8], width: usize, height: usize, region: CropRegion) -> Result<Vec<u8>> {
    let exp = width.checked_mul(height).and_then(|n| n.checked_mul(4)).ok_or_else(|| MediaError::Geometry("overflow".into()))?;
    if rgba.len() != exp || region.width == 0 || region.height == 0 || region.x.saturating_add(region.width) > width || region.y.saturating_add(region.height) > height {
        return Err(MediaError::Geometry(format!("crop_rgba8 {region:?} invalid for {width}x{height}")));
    }
    let mut out = Vec::with_capacity(region.width * region.height * 4);
    for y in region.y..(region.y + region.height) { out.extend_from_slice(&rgba[(y * width + region.x) * 4..(y * width + region.x + region.width) * 4]); }
    Ok(out)
}

/// Feather a `[height * width]` `[0.0, 1.0]` mask via dilation + box/Gaussian blur.
pub fn feather_mask_f32(mask: &[f32], width: usize, height: usize, grow_px: usize, blur_px: f32, kernel: MaskBlurKernel, preserve_original: bool) -> Result<Vec<f32>> {
    feather_inpaint_mask_f32(mask, width, height, &InpaintFeatherConfig { grow_px, mask_blur: blur_px, kernel, preserve_original_mask: preserve_original })
}

/// Composite `[H, W, 4]` RGBA8 images with a `[H * W]` `[0, 1]` mask: `round(m * gen + (1 - m) * orig)`.
pub fn apply_inpaint_mask_rgba8(gen_rgba: &[u8], orig_rgba: &[u8], mask: &[f32], width: usize, height: usize) -> Result<Vec<u8>> {
    let plane = width.checked_mul(height).ok_or_else(|| MediaError::Geometry("overflow".into()))?;
    let exp = plane.checked_mul(4).ok_or_else(|| MediaError::Geometry("overflow".into()))?;
    if plane == 0 || mask.len() != plane || gen_rgba.len() != exp || orig_rgba.len() != exp { return Err(MediaError::Geometry("apply_inpaint_mask_rgba8 dim mismatch".into())); }
    let mut out = vec![0u8; exp];
    for (p, &mv) in mask.iter().enumerate() {
        let (m, b) = (mv.clamp(0.0, 1.0), p * 4);
        for c in 0..4 { out[b + c] = (m * f32::from(gen_rgba[b + c]) + (1.0 - m) * f32::from(orig_rgba[b + c])).round().clamp(0.0, 255.0) as u8; }
    }
    Ok(out)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PaddedTileCropConfig { pub padding_ratio: f32, pub top_expand: f32, pub bottom_expand: f32, pub target_size: Option<usize>, pub grid: usize }
impl Default for PaddedTileCropConfig { fn default() -> Self { Self { padding_ratio: 1.6, top_expand: 0.45, bottom_expand: 0.25, target_size: Some(512), grid: 16 } } }
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CroppedFaceTile { pub region: CropRegion, pub width: usize, pub height: usize, pub data: Vec<u8> }

/// Extract a padded square face tile from RGB8, shifting inward before shrinking at edges.
pub fn crop_face_tile_with_padding(rgb8: &[u8], img_w: usize, img_h: usize, bbox_xyxy: [f32; 4], cfg: &PaddedTileCropConfig) -> Result<CroppedFaceTile> {
    let (bw, bh) = (bbox_xyxy[2] - bbox_xyxy[0], bbox_xyxy[3] - bbox_xyxy[1]);
    if img_w == 0 || img_h == 0 || !bbox_xyxy.iter().all(|v| v.is_finite()) || bw <= 0.0 || bh <= 0.0 || !cfg.padding_ratio.is_finite() || cfg.padding_ratio < 1.0 || cfg.grid == 0 {
        return Err(MediaError::Geometry("invalid crop_face_tile_with_padding params".into()));
    }
    let (cx, ry1, ry2) = (0.5 * (bbox_xyxy[0] + bbox_xyxy[2]), bbox_xyxy[1] - cfg.top_expand * bh, bbox_xyxy[3] + cfg.bottom_expand * bh);
    let desired = (bw.max(bh) * cfg.padding_ratio).max((ry2 - ry1).max(bh)).round().max(1.0) as usize;
    let min_dim = img_w.min(img_h);
    let (cw, ch) = if desired <= min_dim { (desired, desired) } else if (min_dim as f32) >= bw.max(bh) { (min_dim, min_dim) } else { (desired.min(img_w), desired.min(img_h)) };
    let x = ((cx - 0.5 * cw as f32).round() as isize).clamp(0, img_w.saturating_sub(cw) as isize) as usize;
    let y = ((0.5 * (ry1 + ry2) - 0.5 * ch as f32).round() as isize).clamp(0, img_h.saturating_sub(ch) as isize) as usize;
    let region = CropRegion { x, y, width: cw, height: ch };
    let cropped = crop_rgb_u8(rgb8, img_w, img_h, region)?;
    let snap = |d: usize| if cfg.grid <= 1 { d.max(1) } else { ((d + cfg.grid / 2) / cfg.grid).max(1) * cfg.grid };
    let (dw, dh) = match cfg.target_size {
        Some(t) => { let s = (t as f64) / (cw.max(ch) as f64); (snap(((cw as f64) * s).round().max(1.0) as usize), snap(((ch as f64) * s).round().max(1.0) as usize)) }
        None => (snap(cw), snap(ch)),
    };
    Ok(CroppedFaceTile { region, width: dw, height: dh, data: resize_lanczos3_rgb8(&cropped, cw, ch, dw, dh, RoundingMode::HalfAwayFromZero)? })
}

/// Resize `tile_rgba` + bilinear `tile_mask` (zeroing 1 px border on tiles >= 3x3) and blend into `canvas_rgba`.
#[allow(clippy::too_many_arguments)]
pub fn composite_feathered_tile_rgba8(
    canvas_rgba: &mut [u8], canvas_w: usize, canvas_h: usize, region: CropRegion,
    tile_rgba: &[u8], tile_w: usize, tile_h: usize, tile_mask: &[f32], blend_strength: f32,
) -> Result<()> {
    if canvas_rgba.len() != canvas_w * canvas_h * 4 || tile_mask.len() != tile_w * tile_h || region.width == 0 || region.height == 0 || tile_w == 0 || tile_h == 0
        || region.x + region.width > canvas_w || region.y + region.height > canvas_h || !blend_strength.is_finite() || !(0.0..=1.0).contains(&blend_strength)
    { return Err(MediaError::Geometry("composite_feathered_tile_rgba8 invalid args".into())); }
    let tile = resize_lanczos_rgba8_premultiplied(tile_rgba, tile_w, tile_h, region.width, region.height, RoundingMode::HalfAwayFromZero)?;
    let ((rw, rh), sx, sy) = ((region.width, region.height), tile_w as f32 / region.width as f32, tile_h as f32 / region.height as f32);
    for y in 0..rh {
        if rh >= 3 && (y == 0 || y + 1 == rh) { continue; }
        let fy_s = ((y as f32 + 0.5) * sy - 0.5).clamp(0.0, (tile_h - 1) as f32);
        let (y0, y1, fy) = (fy_s.floor() as usize, (fy_s.floor() as usize + 1).min(tile_h - 1), fy_s - fy_s.floor());
        for x in 0..rw {
            if rw >= 3 && (x == 0 || x + 1 == rw) { continue; }
            let fx_s = ((x as f32 + 0.5) * sx - 0.5).clamp(0.0, (tile_w - 1) as f32);
            let (x0, x1, fx) = (fx_s.floor() as usize, (fx_s.floor() as usize + 1).min(tile_w - 1), fx_s - fx_s.floor());
            let a = (((tile_mask[y0 * tile_w + x0] * (1.0 - fx) + tile_mask[y0 * tile_w + x1] * fx) * (1.0 - fy) + (tile_mask[y1 * tile_w + x0] * (1.0 - fx) + tile_mask[y1 * tile_w + x1] * fx) * fy) * blend_strength).clamp(0.0, 1.0);
            if a <= 0.0 { continue; }
            let (cp, tp) = (((region.y + y) * canvas_w + region.x + x) * 4, (y * rw + x) * 4);
            for c in 0..4 { canvas_rgba[cp + c] = (a * f32::from(tile[tp + c]) + (1.0 - a) * f32::from(canvas_rgba[cp + c])).round().clamp(0.0, 255.0) as u8; }
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RimBackdrop { Scene, Plain, White }
impl RimBackdrop {
    #[inline] pub const fn as_str(self) -> &'static str { match self { Self::Scene => "", Self::Plain => "plain", Self::White => "white" } }
    #[inline] pub const fn is_plain(self) -> bool { !matches!(self, Self::Scene) }
}

/// Deterministic 4%-rim backdrop classifier matching `orbit/__init__.py::backdrop`.
pub fn classify_rim_backdrop(rgb8: &[u8], width: usize, height: usize) -> Result<RimBackdrop> {
    let (pixels, w, h) = downsample_rgb8_max_pixels(rgb8, width, height, 1 << 16)?;
    let edge = (((w.min(h) as f64) * 0.04).round_ties_even().max(2.0) as usize).min(w.min(h));
    let (mut rs, mut gs, mut bs) = (Vec::new(), Vec::new(), Vec::new());
    let mut push = |y: usize, x: usize| { let o = (y * w + x) * 3; rs.push(i16::from(pixels[o])); gs.push(i16::from(pixels[o + 1])); bs.push(i16::from(pixels[o + 2])); };
    for y in (0..edge).chain((h - edge)..h) { for x in 0..w { push(y, x); } }
    for y in 0..h { for x in (0..edge).chain((w - edge)..w) { push(y, x); } }
    let med = |mut v: Vec<i16>| { v.sort_unstable(); let m = v.len() / 2; if v.len().is_multiple_of(2) { 0.5 * f64::from(v[m - 1] + v[m]) } else { f64::from(v[m]) } };
    let (mr, mg, mb) = (med(rs.clone()), med(gs.clone()), med(bs.clone()));
    let inliers = (0..rs.len()).filter(|&i| (f64::from(rs[i]) - mr).abs().max((f64::from(gs[i]) - mg).abs()).max((f64::from(bs[i]) - mb).abs()) < 16.0).count();
    Ok(if (inliers as f64) / (rs.len() as f64) < 0.85 { RimBackdrop::Scene } else if mr.min(mg).min(mb) > 200.0 { RimBackdrop::White } else { RimBackdrop::Plain })
}

/// Compute greyscale thumbnail PSNR in dB between two RGB8 frames (`99.0` dB if exact match).
pub fn thumb_psnr_db(frame_a_rgb8: &[u8], frame_b_rgb8: &[u8], width: usize, height: usize, thumb_w: usize, thumb_h: usize) -> Result<f64> {
    let exp = width.checked_mul(height).and_then(|n| n.checked_mul(3)).ok_or_else(|| MediaError::Geometry("overflow".into()))?;
    if width == 0 || height == 0 || thumb_w == 0 || thumb_h == 0 || frame_a_rgb8.len() != exp || frame_b_rgb8.len() != exp {
        return Err(MediaError::Geometry("thumb_psnr_db invalid dims".into()));
    }
    let (sx, sy) = (width as f64 / thumb_w as f64, height as f64 / thumb_h as f64);
    let sample = |rgb: &[u8], dy: usize, dx: usize| -> f32 {
        let (fy, fx) = ((((dy as f64) + 0.5) * sy - 0.5).clamp(0.0, (height - 1) as f64), (((dx as f64) + 0.5) * sx - 0.5).clamp(0.0, (width - 1) as f64));
        let ((y0, y1, wy), (x0, x1, wx)) = ((fy.floor() as usize, (fy.floor() as usize + 1).min(height - 1), fy - fy.floor()), (fx.floor() as usize, (fx.floor() as usize + 1).min(width - 1), fx - fx.floor()));
        let luma = |y: usize, x: usize| { let o = (y * width + x) * 3; (0.299 * f64::from(rgb[o]) + 0.587 * f64::from(rgb[o + 1]) + 0.114 * f64::from(rgb[o + 2])).round().clamp(0.0, 255.0) };
        ((luma(y0, x0) * (1.0 - wx) + luma(y0, x1) * wx) * (1.0 - wy) + (luma(y1, x0) * (1.0 - wx) + luma(y1, x1) * wx) * wy) as f32
    };
    let mut sum_sq = 0.0f64;
    for dy in 0..thumb_h { for dx in 0..thumb_w { let d = f64::from(sample(frame_a_rgb8, dy, dx)) - f64::from(sample(frame_b_rgb8, dy, dx)); sum_sq += d * d; } }
    Ok(if sum_sq == 0.0 { 99.0 } else { 10.0 * ((255.0 * 255.0 * (thumb_w * thumb_h) as f64) / sum_sq).log10() })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bf16_lut_parity_across_all_65536_patterns() {
        let all_bits: Vec<u16> = (0..=u16::MAX).collect();
        let (mut ncthw, mut raw_le) = (Vec::with_capacity(3 * 65_536), Vec::with_capacity(6 * 65_536));
        for _ in 0..3 { ncthw.extend_from_slice(&all_bits); for &b in &all_bits { raw_le.extend_from_slice(&b.to_le_bytes()); } }
        let (rgb, inet) = (bf16_ncthw_to_rgb8(&ncthw, 1, 256, 256).unwrap(), bf16_ncthw_bytes_imagenet_to_rgb8(&raw_le, 1, 256, 256).unwrap());
        for p in 0..65_536 {
            let v = f32::from_bits((p as u32) << 16);
            assert_eq!(&rgb[p * 3..p * 3 + 3], &[((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round().clamp(0.0, 255.0) as u8; 3]);
            for c in 0..3 { assert_eq!(inet[p * 3 + c], ((v * IMAGENET_STD[c] + IMAGENET_MEAN[c]).clamp(0.0, 1.0) * 255.0).round().clamp(0.0, 255.0) as u8); }
        }
    }
    #[test]
    fn crop_feather_resize_face_tile_psnr_and_backdrop() {
        let mut rgba = [0u8; 64];
        for y in 0..4 { for x in 0..4 { rgba[(y * 4 + x) * 4..(y * 4 + x) * 4 + 4].copy_from_slice(&[x as u8, y as u8, 99, 255]); } }
        let cropped = crop_rgba8(&rgba, 4, 4, CropRegion { x: 1, y: 2, width: 2, height: 2 }).unwrap();
        assert!(cropped[0..4] == [1, 2, 99, 255] && cropped[12..16] == [2, 3, 99, 255] && crop_rgba8(&rgba, 4, 4, CropRegion { x: 3, y: 0, width: 2, height: 1 }).is_err());
        let mut step = vec![0.0f32; 64 * 16];
        for y in 0..16 { for x in 0..16 { step[y * 64 + x] = 1.0; } }
        let f = feather_mask_f32(&step, 64, 16, 4, 4.0, MaskBlurKernel::BoxPasses { radius: 4, passes: 3 }, true).unwrap();
        assert!(f[8 * 64 + 4] == 1.0 && f[8 * 64..9 * 64].iter().any(|&v| v > 0.1 && v < 0.9));
        let blended = apply_inpaint_mask_rgba8(&[200u8; 16], &[100u8; 16], &[0.0, 0.5, 1.0, 0.25], 2, 2).unwrap();
        assert_eq!([blended[0], blended[4], blended[8], blended[12]], [100, 150, 200, 125]);
        let (padded, box_opt) = resize_lanczos_reflect_pad_center_crop_rgb8(&[120u8; 12 * 12 * 3], (12, 12), (10, 10), (16, 16), PadMode::Reflect, RoundingMode::HalfAwayFromZero).unwrap();
        assert!(padded.len() == 16 * 16 * 3 && box_opt == Some((3, 3, 13, 13)) && resize_bicubic_rgb8(&[77u8; 96], 8, 4, 4, 8, true).unwrap() == [77u8; 96]);
        let tile = crop_face_tile_with_padding(&[90u8; 64 * 64 * 3], 64, 64, [20.0, 20.0, 40.0, 40.0], &PaddedTileCropConfig { target_size: Some(32), grid: 16, ..Default::default() }).unwrap();
        let mut canvas = [50u8; 16 * 16 * 4];
        composite_feathered_tile_rgba8(&mut canvas, 16, 16, CropRegion { x: 4, y: 4, width: 8, height: 8 }, &[250u8; 8 * 8 * 4], 8, 8, &[1.0f32; 64], 1.0).unwrap();
        assert_eq!((tile.width, tile.height, canvas[(4 * 16 + 4) * 4], canvas[(8 * 16 + 8) * 4]), (32, 32, 50, 250));
        let (white, plain, scene) = ([250u8; 64 * 64 * 3], [120u8; 64 * 64 * 3], (0..64 * 64 * 3).map(|i| ((i * 73) % 256) as u8).collect::<Vec<_>>());
        assert_eq!((classify_rim_backdrop(&white, 64, 64).unwrap(), classify_rim_backdrop(&plain, 64, 64).unwrap(), classify_rim_backdrop(&scene, 64, 64).unwrap()), (RimBackdrop::White, RimBackdrop::Plain, RimBackdrop::Scene));
        assert!(thumb_psnr_db(&white, &white, 64, 64, 16, 16).unwrap() == 99.0 && thumb_psnr_db(&white, &plain, 64, 64, 16, 16).unwrap() < 15.0);
    }
}
