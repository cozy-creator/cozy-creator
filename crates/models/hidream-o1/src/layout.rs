//! HiDream-O1 sizing, reference image preparation, top-5 layout box canvas drawing,
//! patch packing/unpacking, Qwen3-VL chat template tokenization, and `get_rope_index_fix_point`
//! (`packages/hidream-o1/hidream_o1/{__init__,model}.py`).

use strassen::internal::tokenizer::{EncodeOptions, Tokenizer};
use strassen::{Error, Result};
use strassen_media::image::RgbImage;
use strassen_media::resize::{
    RoundingMode, resize_bicubic_interleaved_f32, resize_lanczos3_rgb8,
};

use crate::config::{
    HIDREAM_O1_BOI_TOKEN, HIDREAM_O1_CONDITION_IMAGE_SIZE, HIDREAM_O1_FIX_POINT,
    HIDREAM_O1_IM_END_TOKEN, HIDREAM_O1_IM_START_TOKEN, HIDREAM_O1_IMAGE_PAD_TOKEN,
    HIDREAM_O1_MAX_BOXES, HIDREAM_O1_MAX_MEGAPIXELS, HIDREAM_O1_MAX_SIDE,
    HIDREAM_O1_MIN_MEGAPIXELS, HIDREAM_O1_MIN_SIDE, HIDREAM_O1_MP, HIDREAM_O1_NATIVE_MEGAPIXELS,
    HIDREAM_O1_PATCH, HIDREAM_O1_TMS_TOKEN, HIDREAM_O1_VISION_END_TOKEN,
    HIDREAM_O1_VISION_START_TOKEN, HiDreamO1TextConfig,
};

/// Upstream's 10 layout box / frame RGB colors (`packages/hidream-o1/hidream_o1/model.py::COLOURS`).
pub const LAYOUT_COLOURS: [[u8; 3]; 10] = [
    [255, 0, 0],
    [0, 180, 0],
    [0, 0, 255],
    [204, 180, 0],
    [255, 0, 255],
    [0, 255, 255],
    [128, 0, 0],
    [0, 128, 0],
    [0, 0, 128],
    [128, 128, 0],
];

/// Normalized layout bounding box `[x0, y0, x1, y1]` in `[0.0, 1.0]`.
pub type NormalizedBox = [f64; 4];

/// Pixel bounding box `(x0, y0, x1, y1)` on the output canvas.
pub type PixelBox = (u32, u32, u32, u32);

/// One input picture paired with an optional normalized placement box.
#[derive(Debug, Clone)]
pub struct PlacedReference {
    pub image: RgbImage,
    pub box_norm: Option<NormalizedBox>,
}

/// Output of [`prepare_layout`]: resolved `(width, height)`, prepared reference images (each on
/// the `patch` grid; includes the trailing black layout canvas when any box is supplied), and
/// user-facing warnings/adjustments.
#[derive(Debug, Clone)]
pub struct PreparedLayout {
    pub width: u32,
    pub height: u32,
    pub references: Vec<RgbImage>,
    pub has_boxes: bool,
    pub warnings: Vec<String>,
}

/// Upstream's `grid_size`: scale `(width, height)` to `budget` pixels, snapping each side to the
/// `patch` grid (largest candidate `<= budget`, else smallest candidate; at least `patch` per side).
pub fn grid_size(width: f64, height: f64, budget: f64, patch: u32) -> (u32, u32) {
    let p = patch.max(1) as f64;
    let scale = (budget / (width * height).max(1.0)).sqrt();
    let w = width * scale;
    let h = height * scale;
    let snap = |v: f64| -> u32 { ((v / p).floor() as i64).max(0) as u32 * patch.max(1) };
    let r_w = snap(w.round_ties_even());
    let f_w = snap(w.floor());
    let r_h = snap(h.round_ties_even());
    let f_h = snap(h.floor());
    let mut candidates = [(r_w, r_h), (r_w, f_h), (f_w, r_h), (f_w, f_h)];
    candidates.sort_by(|a, b| {
        let aa = u64::from(a.0) * u64::from(a.1);
        let bb = u64::from(b.0) * u64::from(b.1);
        bb.cmp(&aa)
    });
    let chosen = candidates
        .iter()
        .copied()
        .find(|&(cw, ch)| (f64::from(cw) * f64::from(ch)) <= budget)
        .unwrap_or(candidates[3]);
    (chosen.0.max(patch.max(1)), chosen.1.max(patch.max(1)))
}

/// Fit `(ratio, pixels)` into HiDream-O1's `[256, 4096]` side bounds snapped to multiples of `32`.
pub fn fit_size_to_grid(ratio: f64, pixels: f64, patch: u32) -> (u32, u32) {
    let min_side = f64::from(HIDREAM_O1_MIN_SIDE);
    let max_side = f64::from(HIDREAM_O1_MAX_SIDE);
    let max_ratio = max_side / min_side;
    let clamped_ratio = ratio.clamp(1.0 / max_ratio, max_ratio);
    let mut w = (pixels * clamped_ratio).sqrt();
    let mut h = (pixels / clamped_ratio).sqrt();
    if w > max_side {
        let s = max_side / w;
        w = max_side;
        h *= s;
    }
    if h > max_side {
        let s = max_side / h;
        h = max_side;
        w *= s;
    }
    if w < min_side {
        let s = min_side / w;
        w = min_side;
        h = (h * s).min(max_side);
    }
    if h < min_side {
        let s = min_side / h;
        h = min_side;
        w = (w * s).min(max_side);
    }
    let snap = |v: f64| -> u32 {
        let p = f64::from(patch.max(1));
        let snapped = (v / p).round_ties_even() * p;
        (snapped as u32).clamp(HIDREAM_O1_MIN_SIDE, HIDREAM_O1_MAX_SIDE)
    };
    (snap(w), snap(h))
}

/// 2×2 box-filter halving matching PIL `Image.Resampling.BOX` for exact integer halving.
fn halve_box_rgb(image: &RgbImage) -> RgbImage {
    let dst_w = (image.width / 2).max(1);
    let dst_h = (image.height / 2).max(1);
    let mut out = vec![0u8; dst_w * dst_h * 3];
    for y in 0..dst_h {
        let sy0 = (y * 2).min(image.height - 1);
        let sy1 = (y * 2 + 1).min(image.height - 1);
        for x in 0..dst_w {
            let sx0 = (x * 2).min(image.width - 1);
            let sx1 = (x * 2 + 1).min(image.width - 1);
            let p00 = (sy0 * image.width + sx0) * 3;
            let p01 = (sy0 * image.width + sx1) * 3;
            let p10 = (sy1 * image.width + sx0) * 3;
            let p11 = (sy1 * image.width + sx1) * 3;
            let dst = (y * dst_w + x) * 3;
            for c in 0..3 {
                let sum = u32::from(image.data[p00 + c])
                    + u32::from(image.data[p01 + c])
                    + u32::from(image.data[p10 + c])
                    + u32::from(image.data[p11 + c]);
                out[dst + c] = ((sum + 2) / 4) as u8;
            }
        }
    }
    RgbImage {
        width: dst_w,
        height: dst_h,
        data: out,
    }
}

fn resize_bicubic_rgb8(image: &RgbImage, dst_w: usize, dst_h: usize) -> Result<RgbImage> {
    if image.width == dst_w && image.height == dst_h {
        return Ok(image.clone());
    }
    let src_f32: Vec<f32> = image
        .data
        .iter()
        .map(|&b| f32::from(b) * (1.0 / 255.0))
        .collect();
    let dst_f32 =
        resize_bicubic_interleaved_f32(&src_f32, image.width, image.height, dst_w, dst_h, 3)
            .map_err(|e| Error::Media(format!("bicubic resize: {e}")))?;
    let data: Vec<u8> = dst_f32
        .into_iter()
        .map(|v| (v * 255.0).clamp(0.0, 255.0).round_ties_even() as u8)
        .collect();
    RgbImage::new(dst_w, dst_h, data).map_err(|e| Error::Media(e.to_string()))
}

fn crop_rgb8(image: &RgbImage, left: usize, top: usize, w: usize, h: usize) -> Result<RgbImage> {
    let mut out = vec![0u8; w * h * 3];
    for y in 0..h {
        let src_row = ((top + y) * image.width + left) * 3;
        let dst_row = y * w * 3;
        out[dst_row..dst_row + w * 3].copy_from_slice(&image.data[src_row..src_row + w * 3]);
    }
    RgbImage::new(w, h, out).map_err(|e| Error::Media(e.to_string()))
}

/// Upstream's `resize_pilimage` / `area_resize`: 2×2 box halve while short side `>= 2 * size`,
/// then bicubic resize to `grid_size(..., size^2, patch)` and center-crop.
pub fn area_resize(image: &RgbImage, size: f64, patch: u32) -> Result<RgbImage> {
    let mut cur = image.clone();
    while (cur.width.min(cur.height) as f64) >= 2.0 * size {
        cur = halve_box_rgb(&cur);
    }
    let (width, height) = (cur.width as f64, cur.height as f64);
    let (w_u32, h_u32) = grid_size(width, height, size * size, patch);
    let (w, h) = (w_u32 as usize, h_u32 as usize);
    if width / (w as f64) < height / (h as f64) {
        let tall = ((height / (width / (w as f64))).round_ties_even() as usize).max(h);
        let resized = resize_bicubic_rgb8(&cur, w, tall)?;
        let top = (tall - h) / 2;
        crop_rgb8(&resized, 0, top, w, h)
    } else {
        let wide = ((width / (height / (h as f64))).round_ties_even() as usize).max(w);
        let resized = resize_bicubic_rgb8(&cur, wide, h)?;
        let left = (wide - w) / 2;
        crop_rgb8(&resized, left, 0, w, h)
    }
}

/// Side of the square area each of `count` references is resized to, given the output's longer side.
pub fn reference_size(target_side: u32, count: usize) -> u32 {
    if count <= 1 {
        target_side
    } else if count == 2 {
        target_side * 48 / 64
    } else if count <= 4 {
        target_side / 2
    } else if count <= 8 {
        target_side * 24 / 64
    } else {
        target_side / 4
    }
}

/// Convert normalized `[x0, y0, x1, y1]` to clamped pixel coordinates on `(width, height)`.
/// Returns `None` if the box collapses below 1 pixel in width or height.
pub fn canvas_box(b: NormalizedBox, width: u32, height: u32) -> Option<PixelBox> {
    let clamp_axis = |v: f64, limit: u32| -> u32 {
        let r = (v * f64::from(limit)).round_ties_even() as i64;
        r.clamp(0, i64::from(limit.saturating_sub(1))) as u32
    };
    let x0 = clamp_axis(b[0], width);
    let x1 = clamp_axis(b[2], width);
    let y0 = clamp_axis(b[1], height);
    let y1 = clamp_axis(b[3], height);
    if x1 > x0 && y1 > y0 {
        Some((x0, y0, x1, y1))
    } else {
        None
    }
}

/// Draw an axis-aligned rectangle outline of thickness `line_width` inside `[x0..=x1, y0..=y1]`,
/// matching Pillow's `ImageDraw.Draw.rectangle([x0, y0, x1, y1], outline=color, width=w)`.
fn draw_rectangle_outline(
    img: &mut RgbImage,
    (x0, y0, x1, y1): PixelBox,
    color: [u8; 3],
    line_width: u32,
) {
    let w = img.width as u32;
    let h = img.height as u32;
    let x0 = x0.min(w.saturating_sub(1));
    let x1 = x1.min(w.saturating_sub(1));
    let y0 = y0.min(h.saturating_sub(1));
    let y1 = y1.min(h.saturating_sub(1));
    let t_max = line_width.max(1);
    for t in 0..t_max {
        let lx = x0 + t;
        let rx = x1.saturating_sub(t);
        let ty = y0 + t;
        let by = y1.saturating_sub(t);
        if lx > rx || ty > by {
            break;
        }
        // Top and bottom edges
        for x in lx..=rx {
            let p_top = ((ty as usize) * img.width + (x as usize)) * 3;
            img.data[p_top..p_top + 3].copy_from_slice(&color);
            let p_bot = ((by as usize) * img.width + (x as usize)) * 3;
            img.data[p_bot..p_bot + 3].copy_from_slice(&color);
        }
        // Left and right edges
        for y in ty..=by {
            let p_left = ((y as usize) * img.width + (lx as usize)) * 3;
            img.data[p_left..p_left + 3].copy_from_slice(&color);
            let p_right = ((y as usize) * img.width + (rx as usize)) * 3;
            img.data[p_right..p_right + 3].copy_from_slice(&color);
        }
    }
}

/// Upstream's `create_layout_reference_images` (`packages/hidream-o1/hidream_o1/model.py::placed`):
/// draws top 5 boxes by area onto a black `(width, height)` canvas, frames each resized reference
/// in its assigned color (unused color if unboxed), and appends the resized canvas last.
pub fn build_placed_references(
    references: &[RgbImage],
    boxes: &[Option<PixelBox>],
    width: u32,
    height: u32,
    side: f64,
    patch: u32,
) -> Result<Vec<RgbImage>> {
    let box_area = |b: Option<PixelBox>| -> u64 {
        b.map_or(0, |(x0, y0, x1, y1)| u64::from(x1 - x0) * u64::from(y1 - y0))
    };
    let mut ranked: Vec<usize> = boxes
        .iter()
        .enumerate()
        .filter_map(|(i, b)| b.map(|_| i))
        .collect();
    // Stable descending sort by box area (matching Python's Timsort).
    ranked.sort_by(|&a, &b| box_area(boxes[b]).cmp(&box_area(boxes[a])));

    let line = ((f64::from(width) * f64::from(height)).sqrt() * 0.05) as u32;
    let mut canvas = RgbImage::new(
        width as usize,
        height as usize,
        vec![0u8; (width as usize) * (height as usize) * 3],
    )
    .map_err(|e| Error::Media(e.to_string()))?;

    let mut colours: Vec<Option<[u8; 3]>> = vec![None; references.len()];
    let mut used: Vec<[u8; 3]> = Vec::new();
    for (rank, &index) in ranked.iter().take(HIDREAM_O1_MAX_BOXES).enumerate() {
        let col = LAYOUT_COLOURS[rank % LAYOUT_COLOURS.len()];
        colours[index] = Some(col);
        if !used.contains(&col) {
            used.push(col);
        }
        let step = (line / (HIDREAM_O1_MAX_BOXES as u32)).max(1);
        let thickness = line.saturating_sub((rank as u32) * step).max(5);
        if let Some(pb) = boxes[index] {
            draw_rectangle_outline(&mut canvas, pb, col, thickness);
        }
    }

    let mut framed = Vec::with_capacity(references.len() + 1);
    for (index, reference) in references.iter().enumerate() {
        let col = match colours[index] {
            Some(c) => c,
            None => {
                let pref = LAYOUT_COLOURS[index % LAYOUT_COLOURS.len()];
                let chosen = if !used.contains(&pref) {
                    pref
                } else {
                    LAYOUT_COLOURS
                        .iter()
                        .copied()
                        .find(|c| !used.contains(c))
                        .unwrap_or(pref)
                };
                used.push(chosen);
                chosen
            }
        };
        let mut img = area_resize(reference, side, patch)?;
        let frame_t = ((img.width as f64 * img.height as f64).sqrt() * 0.04) as u32;
        if frame_t > 0 {
            let max_x = (img.width - 1) as u32;
            let max_y = (img.height - 1) as u32;
            draw_rectangle_outline(&mut img, (0, 0, max_x, max_y), col, frame_t);
        }
        framed.push(area_resize(&img, side, patch)?);
    }
    framed.push(area_resize(&canvas, side, patch)?);
    Ok(framed)
}

/// Resolve output `(width, height)` and prepared references matching `packages/hidream-o1/__init__.py::layout`.
pub fn prepare_layout(
    pictures: &[PlacedReference],
    aspect_ratio: Option<f64>,
    megapixels: Option<f64>,
    explicit_size: Option<(u32, u32)>,
    patch: u32,
) -> Result<PreparedLayout> {
    let mut warnings = Vec::new();
    let place = pictures.iter().any(|p| p.box_norm.is_some());
    let images: Vec<RgbImage> = pictures.iter().map(|p| p.image.clone()).collect();

    // Explicit `(width, height)` override (used by tests or direct API callers).
    if let Some((w, h)) = explicit_size {
        let width = ((w / patch.max(1)).max(1)) * patch.max(1);
        let height = ((h / patch.max(1)).max(1)) * patch.max(1);
        if !place {
            let side = f64::from(reference_size(width.max(height), images.len()));
            let refs = images
                .iter()
                .map(|img| area_resize(img, side, patch))
                .collect::<Result<Vec<_>>>()?;
            return Ok(PreparedLayout {
                width,
                height,
                references: refs,
                has_boxes: false,
                warnings,
            });
        }
        let pixel_boxes: Vec<Option<PixelBox>> = pictures
            .iter()
            .map(|p| p.box_norm.and_then(|b| canvas_box(b, width, height)))
            .collect();
        let side = f64::from(reference_size(width.max(height), images.len() + 1));
        let refs = build_placed_references(&images, &pixel_boxes, width, height, side, patch)?;
        return Ok(PreparedLayout {
            width,
            height,
            references: refs,
            has_boxes: true,
            warnings,
        });
    }

    let first_size = if !images.is_empty() && !place {
        Some((images[0].width as f64, images[0].height as f64))
    } else {
        None
    };

    let target_ratio = aspect_ratio
        .or_else(|| first_size.map(|(w, h)| w / h.max(1.0)))
        .unwrap_or(1.0);
    let raw_mp = megapixels
        .or_else(|| first_size.map(|(w, h)| (w * h) / (HIDREAM_O1_MP as f64)))
        .unwrap_or(HIDREAM_O1_NATIVE_MEGAPIXELS);
    let clamped_mp = raw_mp.clamp(HIDREAM_O1_MIN_MEGAPIXELS, HIDREAM_O1_MAX_MEGAPIXELS);
    if (clamped_mp - raw_mp).abs() > 1e-6 {
        warnings.push(format!(
            "megapixels {raw_mp:.2} clamped to {clamped_mp:.2} (HiDream-O1's 3.52-4 MP)"
        ));
    }
    let pixels = clamped_mp * (HIDREAM_O1_MP as f64);

    // Lone reference without explicit aspect_ratio / megapixels / box -> `keep_original_aspect`.
    if images.len() == 1 && aspect_ratio.is_none() && megapixels.is_none() && !place {
        let lone = area_resize(&images[0], pixels.sqrt(), patch)?;
        let (lw, lh) = (lone.width as u32, lone.height as u32);
        if lw.min(lh) >= HIDREAM_O1_MIN_SIDE && lw.max(lh) <= HIDREAM_O1_MAX_SIDE {
            return Ok(PreparedLayout {
                width: lw,
                height: lh,
                references: vec![lone],
                has_boxes: false,
                warnings,
            });
        }
    }

    let (width, height) = fit_size_to_grid(target_ratio, pixels, patch);
    if !place {
        let side = f64::from(reference_size(width.max(height), images.len()));
        let refs = images
            .iter()
            .map(|img| area_resize(img, side, patch))
            .collect::<Result<Vec<_>>>()?;
        return Ok(PreparedLayout {
            width,
            height,
            references: refs,
            has_boxes: false,
            warnings,
        });
    }

    let mut pixel_boxes = Vec::with_capacity(pictures.len());
    for (idx, p) in pictures.iter().enumerate() {
        let drawn = p.box_norm.and_then(|b| canvas_box(b, width, height));
        if p.box_norm.is_some() && drawn.is_none() {
            warnings.push(format!(
                "pictures.{idx}.box ignored: it is under a pixel on the {width}x{height} output"
            ));
        }
        pixel_boxes.push(drawn);
    }
    let drawn_count = pixel_boxes.iter().filter(|b| b.is_some()).count();
    if drawn_count > HIDREAM_O1_MAX_BOXES {
        warnings.push(format!(
            "HiDream-O1 draws only the {HIDREAM_O1_MAX_BOXES} largest boxes, as upstream"
        ));
    }
    let side = f64::from(reference_size(width.max(height), images.len() + 1));
    let refs = build_placed_references(&images, &pixel_boxes, width, height, side, patch)?;
    Ok(PreparedLayout {
        width,
        height,
        references: refs,
        has_boxes: true,
        warnings,
    })
}

/// Vision tower's copy of a prepared reference (`packages/hidream-o1/hidream_o1/model.py::condition_image`):
/// resized with Lanczos-3 to `base_side²` (`<=4` refs), `(base_side*48/64)²` (`<=8` refs), or
/// `(base_side/2)²` (`>8` refs), with width and height floored to multiples of `grid_step`.
pub fn condition_image_with_side(
    reference: &RgbImage,
    count: usize,
    base_side: usize,
    grid_step: usize,
) -> Result<RgbImage> {
    let step = grid_step.max(1);
    let side = if count <= 4 {
        base_side
    } else if count <= 8 {
        base_side * 48 / 64
    } else {
        base_side / 2
    };
    let ratio = (reference.width as f64) / (reference.height.max(1) as f64);
    let width = ((side * side) as f64 * ratio).sqrt();
    let w = ((width / (step as f64)).floor() as usize * step).max(step);
    let h = ((width / ratio / (step as f64)).floor() as usize * step).max(step);
    let data = resize_lanczos3_rgb8(
        &reference.data,
        reference.width,
        reference.height,
        w,
        h,
        RoundingMode::TiesToEven,
    )
    .map_err(|e| Error::Media(format!("condition_image lanczos3 resize: {e}")))?;
    RgbImage::new(w, h, data).map_err(|e| Error::Media(e.to_string()))
}

/// Canonical `condition_image` using `HIDREAM_O1_CONDITION_IMAGE_SIZE` (`384`).
pub fn condition_image(reference: &RgbImage, count: usize, grid_step: usize) -> Result<RgbImage> {
    condition_image_with_side(reference, count, HIDREAM_O1_CONDITION_IMAGE_SIZE, grid_step)
}

/// Pack `[3, height, width]` CHW floats into `[(height/patch) * (width/patch), 3 * patch * patch]`
/// patch rows (`(C, p, p)` inside each row, row-major over `(pr, pc)`).
pub fn chw_to_patch_rows(chw: &[f32], height: usize, width: usize, patch: usize) -> Result<Vec<f32>> {
    if !height.is_multiple_of(patch) || !width.is_multiple_of(patch) {
        return Err(Error::Config(format!(
            "chw_to_patch_rows: {width}x{height} not divisible by patch {patch}"
        )));
    }
    let hw = height * width;
    if chw.len() != 3 * hw {
        return Err(Error::Config(format!(
            "chw_to_patch_rows: expected {} floats, got {}",
            3 * hw,
            chw.len()
        )));
    }
    let rows = height / patch;
    let cols = width / patch;
    let patch_dim = 3 * patch * patch;
    let mut out = vec![0.0_f32; rows * cols * patch_dim];
    for pr in 0..rows {
        for pc in 0..cols {
            let row_base = (pr * cols + pc) * patch_dim;
            for c in 0..3 {
                let c_off = c * hw;
                for dy in 0..patch {
                    let y = pr * patch + dy;
                    let src = c_off + y * width + pc * patch;
                    let dst = row_base + (c * patch + dy) * patch;
                    out[dst..dst + patch].copy_from_slice(&chw[src..src + patch]);
                }
            }
        }
    }
    Ok(out)
}

/// Convert an `RgbImage` (dimensions divisible by `patch`) into `[-1, 1]` patch rows
/// `[(H/patch) * (W/patch), 3 * patch * patch]` (`packages/hidream-o1/hidream_o1/model.py::patches`).
pub fn rgb_image_to_patch_rows(image: &RgbImage, patch: usize) -> Result<Vec<f32>> {
    let hw = image.width * image.height;
    let mut chw = vec![0.0_f32; 3 * hw];
    for i in 0..hw {
        let p = i * 3;
        chw[i] = (f32::from(image.data[p]) / 255.0 - 0.5) / 0.5;
        chw[hw + i] = (f32::from(image.data[p + 1]) / 255.0 - 0.5) / 0.5;
        chw[2 * hw + i] = (f32::from(image.data[p + 2]) / 255.0 - 0.5) / 0.5;
    }
    chw_to_patch_rows(&chw, image.height, image.width, patch)
}

/// Unpack `[(height/patch)*(width/patch), 3*patch*patch]` patch rows back to `[3, height, width]` CHW.
pub fn patch_rows_to_chw(rows_data: &[f32], height: usize, width: usize, patch: usize) -> Result<Vec<f32>> {
    if !height.is_multiple_of(patch) || !width.is_multiple_of(patch) {
        return Err(Error::Config(format!(
            "patch_rows_to_chw: {width}x{height} not divisible by patch {patch}"
        )));
    }
    let rows = height / patch;
    let cols = width / patch;
    let patch_dim = 3 * patch * patch;
    if rows_data.len() != rows * cols * patch_dim {
        return Err(Error::Config(format!(
            "patch_rows_to_chw: expected {} floats, got {}",
            rows * cols * patch_dim,
            rows_data.len()
        )));
    }
    let hw = height * width;
    let mut chw = vec![0.0_f32; 3 * hw];
    for pr in 0..rows {
        for pc in 0..cols {
            let row_base = (pr * cols + pc) * patch_dim;
            for c in 0..3 {
                let c_off = c * hw;
                for dy in 0..patch {
                    let y = pr * patch + dy;
                    let src = row_base + (c * patch + dy) * patch;
                    let dst = c_off + y * width + pc * patch;
                    chw[dst..dst + patch].copy_from_slice(&rows_data[src..src + patch]);
                }
            }
        }
    }
    Ok(chw)
}

/// Convert denoised `[-1, 1]` patch rows into an [`RgbImage`] (`(z + 1) / 2 * 255` rounded).
pub fn patch_rows_to_rgb_image(
    rows_data: &[f32],
    height: usize,
    width: usize,
    patch: usize,
) -> Result<RgbImage> {
    let chw = patch_rows_to_chw(rows_data, height, width, patch)?;
    let hw = height * width;
    let mut rgb = vec![0u8; hw * 3];
    for i in 0..hw {
        let r = (((chw[i] + 1.0) * 0.5) * 255.0).clamp(0.0, 255.0).round_ties_even() as u8;
        let g = (((chw[hw + i] + 1.0) * 0.5) * 255.0).clamp(0.0, 255.0).round_ties_even() as u8;
        let b = (((chw[2 * hw + i] + 1.0) * 0.5) * 255.0)
            .clamp(0.0, 255.0)
            .round_ties_even() as u8;
        rgb[i * 3] = r;
        rgb[i * 3 + 1] = g;
        rgb[i * 3 + 2] = b;
    }
    RgbImage::new(width, height, rgb).map_err(|e| Error::Media(e.to_string()))
}

// --------------------------------------------------------------------------- Sequences & M-RoPE

/// Tokenized sequence + 3-axis M-RoPE coordinates for one caption (cond or uncond).
#[derive(Debug, Clone)]
pub struct HiDreamSequence {
    /// Text + `<|image_pad|>` + `<|boi_token|><|tms_token|>` token IDs.
    pub ids: Vec<u32>,
    /// Number of causal prefix tokens (`ids.len() - 1`, everything before `<|tms_token|>`).
    pub prefix_len: usize,
    /// `3 × T_total` 3-axis M-RoPE coordinates stored as `[axis][pos]`.
    pub positions: [Vec<i64>; 3],
    /// Contiguous `(start, len)` runs of `<|image_pad|>` tokens in `ids[0..prefix_len]`.
    pub image_pad_runs: Vec<(usize, usize)>,
    /// Resolved `<|image_pad|>` token ID.
    pub image_pad_id: u32,
}

impl HiDreamSequence {
    pub fn total_len(&self) -> usize {
        self.positions[0].len()
    }
}

/// Exact port of upstream `get_rope_index_fix_point` (`packages/hidream-o1/hidream_o1/model.py::rope_index`).
///
/// Returns `[t_pos, h_pos, w_pos]` each of length `T_total`.
pub fn get_rope_index_fix_point(
    tokens: &[u32],
    grids: &[(usize, usize, usize)],
    skips: &[usize],
    image_token: u32,
) -> Result<[Vec<i64>; 3]> {
    if grids.len() != skips.len() {
        return Err(Error::Config(format!(
            "get_rope_index_fix_point: grids len {} != skips len {}",
            grids.len(),
            skips.len()
        )));
    }
    let mut pos_t: Vec<i64> = Vec::new();
    let mut pos_h: Vec<i64> = Vec::new();
    let mut pos_w: Vec<i64> = Vec::new();

    let mut fix = HIDREAM_O1_FIX_POINT as i64;
    let mut st = 0usize;

    let max_so_far = |pt: &[i64], ph: &[i64], pw: &[i64]| -> Option<i64> {
        pt.iter()
            .chain(ph.iter())
            .chain(pw.iter())
            .copied()
            .max()
    };

    for (index, &(t, h, w)) in grids.iter().enumerate() {
        let ed = tokens[st..]
            .iter()
            .position(|&tok| tok == image_token)
            .map(|off| st + off)
            .ok_or_else(|| {
                Error::Config(format!(
                    "get_rope_index_fix_point: image token {image_token} not found at/after {st} (grid #{index})"
                ))
            })?;
        let text = ed.saturating_sub(st).saturating_sub(skips[index]);
        let at = max_so_far(&pos_t, &pos_h, &pos_w).map_or(0, |m| m + 1);
        for k in 0..text {
            let v = at + (k as i64);
            pos_t.push(v);
            pos_h.push(v);
            pos_w.push(v);
        }
        let base_offset = if skips[index] > 0 {
            if fix > 0 {
                fix -= at;
            }
            let off = fix + at;
            fix = 0;
            off
        } else {
            (text as i64) + at
        };
        for ti in 0..t {
            for hi in 0..h {
                for wi in 0..w {
                    pos_t.push((ti as i64) + base_offset);
                    pos_h.push((hi as i64) + base_offset);
                    pos_w.push((wi as i64) + base_offset);
                }
            }
        }
        st = ed + t * h * w;
    }

    if st < tokens.len() {
        let at = max_so_far(&pos_t, &pos_h, &pos_w).map_or(0, |m| m + 1);
        for k in 0..(tokens.len() - st) {
            let v = at + (k as i64);
            pos_t.push(v);
            pos_h.push(v);
            pos_w.push(v);
        }
    }

    Ok([pos_t, pos_h, pos_w])
}

/// Build the Qwen3-VL chat token sequence and M-RoPE positions for one caption (`sequence()` in `model.py`).
///
/// - `condition_merged_grids`: `[(1, h_m, w_m)]` post-merge vision-tower token grids (empty on T2I).
/// - `reference_patch_grids`: `[(ref_h / patch, ref_w / patch)]` prepared reference patch grids.
/// - `(target_rows, target_cols)`: `(H / patch, W / patch)` for the noisy target canvas.
pub fn build_sequence(
    tokenizer: &Tokenizer,
    caption: &str,
    condition_merged_grids: &[(usize, usize, usize)],
    reference_patch_grids: &[(usize, usize)],
    target_rows: usize,
    target_cols: usize,
) -> Result<HiDreamSequence> {
    let require_tok = |name: &str| -> Result<u32> {
        tokenizer
            .token_to_id(name)
            .ok_or_else(|| Error::Config(format!("HiDream-O1 tokenizer missing special token {name:?}")))
    };

    let im_start = require_tok(HIDREAM_O1_IM_START_TOKEN)?;
    let im_end = require_tok(HIDREAM_O1_IM_END_TOKEN)?;
    let image_pad = require_tok(HIDREAM_O1_IMAGE_PAD_TOKEN)?;
    let vision_start = require_tok(HIDREAM_O1_VISION_START_TOKEN)?;
    let vision_end = require_tok(HIDREAM_O1_VISION_END_TOKEN)?;
    let boi = require_tok(HIDREAM_O1_BOI_TOKEN)?;
    let tms = require_tok(HIDREAM_O1_TMS_TOKEN)?;

    let raw_opts = EncodeOptions::raw();
    let mut ids: Vec<u32> = Vec::new();
    let mut image_pad_runs: Vec<(usize, usize)> = Vec::new();

    // `<|im_start|>user\n` + optional vision blocks + `{caption}<|im_end|>\n<|im_start|>assistant\n<|boi_token|><|tms_token|>`
    ids.push(im_start);
    if condition_merged_grids.is_empty() {
        let user_text = format!("user\n{caption}");
        ids.extend(tokenizer.encode_with_options(&user_text, raw_opts).input_ids);
    } else {
        ids.extend(tokenizer.encode_with_options("user\n", raw_opts).input_ids);
        for &(t, hm, wm) in condition_merged_grids {
            let n_vis = t * hm * wm;
            ids.push(vision_start);
            let run_start = ids.len();
            ids.resize(run_start + n_vis, image_pad);
            image_pad_runs.push((run_start, n_vis));
            ids.push(vision_end);
        }
        ids.extend(tokenizer.encode_with_options(caption, raw_opts).input_ids);
    }
    ids.push(im_end);
    ids.extend(tokenizer.encode_with_options("\n", raw_opts).input_ids);
    ids.push(im_start);
    ids.extend(
        tokenizer
            .encode_with_options("assistant\n", raw_opts)
            .input_ids,
    );
    ids.push(boi);
    ids.push(tms);

    let prefix_len = ids.len() - 1;

    // Build `padded` and `(grids, skips)` exactly as `packages/hidream-o1/hidream_o1/model.py::sequence`.
    let mut vision_grids: Vec<(usize, usize, usize)> = Vec::with_capacity(1 + reference_patch_grids.len());
    vision_grids.push((1, target_rows, target_cols));
    for &(rh, rw) in reference_patch_grids {
        vision_grids.push((1, rh, rw));
    }

    let mut padded = ids.clone();
    for &(_, h, w) in &vision_grids {
        let n_tok = h * w;
        if n_tok == 0 {
            return Err(Error::Config("HiDream-O1 vision patch grid has 0 tokens".into()));
        }
        padded.push(vision_start);
        padded.resize(padded.len() + (n_tok - 1), image_pad);
    }

    let mut all_grids = Vec::with_capacity(condition_merged_grids.len() + vision_grids.len());
    all_grids.extend_from_slice(condition_merged_grids);
    all_grids.extend_from_slice(&vision_grids);

    let mut skips = Vec::with_capacity(all_grids.len());
    skips.resize(condition_merged_grids.len(), 0usize);
    skips.resize(all_grids.len(), 1usize);

    let positions = get_rope_index_fix_point(&padded, &all_grids, &skips, image_pad)?;

    Ok(HiDreamSequence {
        ids,
        prefix_len,
        positions,
        image_pad_runs,
        image_pad_id: image_pad,
    })
}

/// Build Qwen3-VL's interleaved 3-axis M-RoPE `(cos, sin)` FP32 tables of shape `[T, head_dim / 2]`
/// for `RopeLayout::SplitHalf` (`packages/hidream-o1/hidream_o1/model.py::_rope`).
pub fn build_interleaved_mrope_cos_sin(
    cfg: &HiDreamO1TextConfig,
    positions: &[Vec<i64>; 3],
) -> Result<(Vec<f32>, Vec<f32>)> {
    let seq_len = positions[0].len();
    if positions[1].len() != seq_len || positions[2].len() != seq_len {
        return Err(Error::Config(
            "build_interleaved_mrope_cos_sin: axis position lengths do not match".into(),
        ));
    }
    let dim = cfg.head_dim;
    let half = dim / 2;
    let theta = cfg.rope_theta;
    let inv: Vec<f32> = (0..half)
        .map(|i| (1.0_f64 / theta.powf((2 * i) as f64 / (dim as f64))) as f32)
        .collect();
    let h_limit = cfg.mrope_section[1] * 3;
    let w_limit = cfg.mrope_section[2] * 3;

    let mut cos_out = Vec::with_capacity(seq_len * half);
    let mut sin_out = Vec::with_capacity(seq_len * half);
    for ((&p0_raw, &p1_raw), &p2_raw) in positions[0]
        .iter()
        .zip(positions[1].iter())
        .zip(positions[2].iter())
        .take(seq_len)
    {
        let p0 = p0_raw as f32;
        let p1 = p1_raw as f32;
        let p2 = p2_raw as f32;
        for (i, &inv_i) in inv.iter().enumerate() {
            let p = if i % 3 == 1 && i < h_limit {
                p1
            } else if i % 3 == 2 && i < w_limit {
                p2
            } else {
                p0
            };
            let angle = p * inv_i;
            cos_out.push(angle.cos());
            sin_out.push(angle.sin());
        }
    }
    Ok((cos_out, sin_out))
}

/// Helper to build a default `PreparedLayout` for pure-T2I without references.
pub fn t2i_default_size(aspect_ratio: Option<f64>, megapixels: Option<f64>) -> (u32, u32) {
    let ratio = aspect_ratio.unwrap_or(1.0);
    let mp = megapixels
        .unwrap_or(HIDREAM_O1_NATIVE_MEGAPIXELS)
        .clamp(HIDREAM_O1_MIN_MEGAPIXELS, HIDREAM_O1_MAX_MEGAPIXELS);
    fit_size_to_grid(ratio, mp * (HIDREAM_O1_MP as f64), HIDREAM_O1_PATCH as u32)
}
