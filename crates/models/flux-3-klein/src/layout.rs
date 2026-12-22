//! Pure-Rust FLUX.3 Klein reference canvas/padding preparation and layout-table reconciler
//! (exact port of `packages/flux-3-klein/flux_3_klein/klein.py` & `upsampler.py`).

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};
use strassen_media::resize::{
    PadMode, RoundingMode, center_crop_rgb_u8, pad_rgb8, resize_lanczos3_rgb8,
};

use crate::config::{
    FLUX3_MATCH_MAX_PIXELS, FLUX3_MAX_SIDE, FLUX3_MIN_SIDE, FLUX3_MULTI_REFERENCE_MAX_PIXELS,
    FLUX3_PATCH_PX,
};

/// 0-1000 layout canvas scale (`packages/flux-3-klein/flux_3_klein/upsampler.py::SCALE`).
pub const LAYOUT_CANVAS_SCALE: i32 = 1000;

/// Round `value` up to a multiple of [`FLUX3_PATCH_PX`] (16).
#[inline]
fn ceil_patch(value: u32) -> u32 {
    value.div_ceil(FLUX3_PATCH_PX) * FLUX3_PATCH_PX
}

/// `(fitted_size, canvas_size)` of a lone FLUX.3 Klein reference image:
/// never upscaled; canvas is the fit rounded up to 16 px, clamped to `[64, 4096]` per side
/// and at most `4 MiP` (`packages/flux-3-klein/flux_3_klein/klein.py::reference_canvas`).
pub fn reference_canvas(width: u32, height: u32) -> strassen::Result<((u32, u32), (u32, u32))> {
    if width == 0 || height == 0 {
        return Err(strassen::Error::Config(format!(
            "reference image dimensions must be non-zero, got {width}x{height}"
        )));
    }
    let area = (width as f64) * (height as f64);
    let mut scale = 1.0_f64
        .min((FLUX3_MATCH_MAX_PIXELS as f64 / area).sqrt())
        .min(FLUX3_MAX_SIDE as f64 / width.max(height) as f64);
    loop {
        let fit_w = ((width as f64) * scale).round_ties_even().max(1.0) as u32;
        let fit_h = ((height as f64) * scale).round_ties_even().max(1.0) as u32;
        let canvas_w = ceil_patch(fit_w).clamp(FLUX3_MIN_SIDE, FLUX3_MAX_SIDE);
        let canvas_h = ceil_patch(fit_h).clamp(FLUX3_MIN_SIDE, FLUX3_MAX_SIDE);
        if u64::from(canvas_w) * u64::from(canvas_h) <= FLUX3_MATCH_MAX_PIXELS {
            return Ok(((fit_w, fit_h), (canvas_w, canvas_h)));
        }
        scale *= 0.995;
    }
}

/// Prepared single reference image (`rgb8`, `canvas_w`, `canvas_h`, optional `(left, top, right, bottom)` crop).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedSingleReference {
    pub rgb8: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub crop_box: Option<(u32, u32, u32, u32)>,
}

/// Prepare a lone reference image (`packages/flux-3-klein/flux_3_klein/klein.py::prepare_reference`):
/// Lanczos-downscale to fit <= 4 MiP / 4096 px, then reflect/symmetric pad to its 16 px canvas.
pub fn prepare_single_reference_rgb(
    rgb8: &[u8],
    width: u32,
    height: u32,
) -> strassen::Result<PreparedSingleReference> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| strassen::Error::Config("reference image dimensions overflow".into()))?;
    if rgb8.len() != expected {
        return Err(strassen::Error::Config(format!(
            "RGB8 buffer length {} != expected {expected} for {width}x{height}x3",
            rgb8.len()
        )));
    }
    let ((fit_w, fit_h), (canvas_w, canvas_h)) = reference_canvas(width, height)?;
    let fitted = if fit_w != width || fit_h != height {
        resize_lanczos3_rgb8(
            rgb8,
            width as usize,
            height as usize,
            fit_w as usize,
            fit_h as usize,
            RoundingMode::HalfAwayFromZero,
        )
        .map_err(|e| strassen::Error::Config(e.to_string()))?
    } else {
        rgb8.to_vec()
    };
    if canvas_w == fit_w && canvas_h == fit_h {
        return Ok(PreparedSingleReference {
            rgb8: fitted,
            width: canvas_w,
            height: canvas_h,
            crop_box: None,
        });
    }
    let left = (canvas_w - fit_w) / 2;
    let top = (canvas_h - fit_h) / 2;
    let mode = if fit_w.min(fit_h) > FLUX3_PATCH_PX {
        PadMode::Reflect
    } else {
        PadMode::Symmetric
    };
    let padded = pad_rgb8(
        &fitted,
        (fit_w, fit_h),
        (canvas_w, canvas_h),
        (left, top),
        mode,
    )
    .map_err(|e| strassen::Error::Config(e.to_string()))?;
    Ok(PreparedSingleReference {
        rgb8: padded,
        width: canvas_w,
        height: canvas_h,
        crop_box: Some((left, top, left + fit_w, top + fit_h)),
    })
}

/// Prepare one of several references (`packages/flux-3-klein/flux_3_klein/klein.py::prepare_multi_reference`):
/// downscale under 1 MP, then centre-crop to the 16-pixel grid.
pub fn prepare_multi_reference_rgb(
    rgb8: &[u8],
    width: u32,
    height: u32,
) -> strassen::Result<(Vec<u8>, u32, u32)> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| strassen::Error::Config("reference image dimensions overflow".into()))?;
    if width == 0 || height == 0 || rgb8.len() != expected {
        return Err(strassen::Error::Config(format!(
            "invalid RGB8 multi-reference input: {width}x{height}, {} bytes",
            rgb8.len()
        )));
    }
    let mut w = width;
    let mut h = height;
    let mut buf = rgb8.to_vec();
    if u64::from(w) * u64::from(h) > FLUX3_MULTI_REFERENCE_MAX_PIXELS {
        let scale =
            (FLUX3_MULTI_REFERENCE_MAX_PIXELS as f64 / (f64::from(w) * f64::from(h))).sqrt();
        let nw = ((f64::from(w) * scale) as u32).max(FLUX3_PATCH_PX);
        let nh = ((f64::from(h) * scale) as u32).max(FLUX3_PATCH_PX);
        buf = resize_lanczos3_rgb8(
            &buf,
            w as usize,
            h as usize,
            nw as usize,
            nh as usize,
            RoundingMode::HalfAwayFromZero,
        )
        .map_err(|e| strassen::Error::Config(e.to_string()))?;
        w = nw;
        h = nh;
    }
    let crop_w = (w / FLUX3_PATCH_PX) * FLUX3_PATCH_PX;
    let crop_h = (h / FLUX3_PATCH_PX) * FLUX3_PATCH_PX;
    if crop_w == 0 || crop_h == 0 {
        return Err(strassen::Error::Config(format!(
            "multi-reference image {width}x{height} smaller than patch stride {FLUX3_PATCH_PX}"
        )));
    }
    if crop_w == w && crop_h == h {
        return Ok((buf, w, h));
    }
    let cropped = center_crop_rgb_u8(&buf, w, h, crop_w, crop_h)
        .map_err(|e| strassen::Error::Config(e.to_string()))?;
    Ok((cropped, crop_w, crop_h))
}

// ============================================================================
// Pure-Rust FLUX.3 Klein Layout-Table Reconciler (upsampler.py)
// ============================================================================

/// Convert normalized `[x0, y0, x1, y1]` in `[0, 1]` to `[y_min, x_min, y_max, x_max]` on `0..=1000`.
pub fn canvas_box(box_xyxy: [f64; 4]) -> [i32; 4] {
    let scale = f64::from(LAYOUT_CANVAS_SCALE);
    let conv = |v: f64| -> i32 { (v.clamp(0.0, 1.0) * scale).round_ties_even() as i32 };
    let x0 = conv(box_xyxy[0]);
    let y0 = conv(box_xyxy[1]);
    let x1 = conv(box_xyxy[2]);
    let y1 = conv(box_xyxy[3]);
    [y0, x0, y1, x1]
}

/// Format Klein's layout caption: `<caption_trimmed> <json_rows>`.
pub fn with_layout_table(caption: &str, rows: &[Map<String, Value>]) -> String {
    let json = serde_json::to_string(rows).unwrap_or_else(|_| "[]".to_owned());
    format!("{} {json}", caption.trim_end())
}

/// Split a caption and trailing JSON list from the last `[` at which the suffix parses as a JSON list.
pub fn split_layout_table(text: &str) -> (String, Option<Vec<Value>>) {
    for (idx, ch) in text.char_indices().rev() {
        if ch == '['
            && let Ok(Value::Array(rows)) = serde_json::from_str::<Value>(&text[idx..])
        {
            return (text[..idx].trim_end().to_owned(), Some(rows));
        }
    }
    (text.trim().to_owned(), None)
}

fn is_valid_layout_id(id: &str) -> bool {
    let mut chars = id.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    first.is_ascii_alphabetic() && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn is_valid_origin(origin: &str) -> bool {
    if origin == "target" {
        return true;
    }
    origin
        .strip_prefix("ref_image_")
        .is_some_and(|rest| !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()))
}

/// Validate a `[y_min, x_min, y_max, x_max]` box on the `0..=1000` canvas.
pub fn valid_box(value: &Value) -> Option<[f64; 4]> {
    let arr = value.as_array()?;
    if arr.len() != 4 {
        return None;
    }
    let mut nums = [0.0_f64; 4];
    for (i, item) in arr.iter().enumerate() {
        if item.is_boolean() {
            return None;
        }
        let v = item.as_f64()?;
        if !v.is_finite() {
            return None;
        }
        nums[i] = v;
    }
    let [y1, x1, y2, x2] = nums;
    let scale = f64::from(LAYOUT_CANVAS_SCALE);
    let max_coord = y1.max(x1).max(y2).max(x2);
    if y1 < 0.0 || x1 < 0.0 || y2 <= y1 || x2 <= x1 || y2 > scale || x2 > scale || max_coord <= 1.0
    {
        return None;
    }
    Some(nums)
}

/// Detect whether `prompt` already carries a valid Klein layout table.
pub fn detect_layout_table(prompt: &str) -> Option<(String, Vec<Map<String, Value>>)> {
    let (text, rows_opt) = split_layout_table(prompt);
    let rows = rows_opt?;
    if rows.is_empty() {
        return None;
    }
    let mut parsed = Vec::with_capacity(rows.len());
    for row in rows {
        let obj = row.as_object()?;
        let id = obj.get("id")?.as_str()?;
        if !is_valid_layout_id(id) {
            return None;
        }
        let has_box = ["bbox", "src_bbox", "tgt_bbox"]
            .iter()
            .any(|k| obj.get(*k).and_then(valid_box).is_some());
        if !has_box {
            return None;
        }
        parsed.push(obj.clone());
    }
    let caption = if let Some(rest) = text.strip_prefix("ORIGINAL PROMPT:\n")
        && let Some((orig, _)) = rest.split_once("\n\nLOCKED BOUNDING-BOX ANNOTATIONS ")
    {
        orig.to_owned()
    } else {
        text
    };
    Some((caption, parsed))
}

/// Return `true` when `prompt` is a finished layout caption (every row's `<id>` is cited in the text).
pub fn is_finished_layout_caption(prompt: &str) -> bool {
    let Some((caption, rows)) = detect_layout_table(prompt) else {
        return false;
    };
    rows.iter().all(|row| {
        row.get("id")
            .and_then(Value::as_str)
            .is_some_and(|id| caption.contains(&format!("<{id}>")))
    })
}

fn box_iou(a: [f64; 4], b: [f64; 4]) -> f64 {
    let inter_h = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let inter_w = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = inter_h * inter_w;
    let area_a = (a[2] - a[0]) * (a[3] - a[1]);
    let area_b = (b[2] - b[0]) * (b[3] - b[1]);
    let union = area_a + area_b - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

fn first_box(row: &Map<String, Value>) -> Option<[f64; 4]> {
    ["bbox", "tgt_bbox", "src_bbox"]
        .iter()
        .find_map(|k| row.get(*k).and_then(valid_box))
}

fn valid_added_row(row: &Value, caption: &str) -> Option<Map<String, Value>> {
    let obj = row.as_object()?;
    let id = obj.get("id")?.as_str()?;
    let desc = obj.get("desc")?.as_str()?.trim();
    if !is_valid_layout_id(id) || !caption.contains(&format!("<{id}>")) || desc.is_empty() {
        return None;
    }
    if let Some(bbox) = obj.get("bbox")
        && valid_box(bbox).is_some()
    {
        let mut out = Map::new();
        out.insert("id".into(), Value::String(id.to_owned()));
        out.insert("bbox".into(), bbox.clone());
        out.insert("desc".into(), Value::String(desc.to_owned()));
        return Some(out);
    }
    let origin = obj.get("from")?.as_str()?;
    if !is_valid_origin(origin) {
        return None;
    }
    let src_val = obj.get("src_bbox").unwrap_or(&Value::Null);
    let tgt_val = obj.get("tgt_bbox").unwrap_or(&Value::Null);
    let src_box = if src_val.is_null() {
        None
    } else {
        Some(valid_box(src_val)?)
    };
    let tgt_box = if tgt_val.is_null() {
        None
    } else {
        Some(valid_box(tgt_val)?)
    };
    if (src_box.is_none() && tgt_box.is_none()) || ((origin == "target") == src_box.is_some()) {
        return None;
    }
    let mut out = Map::new();
    out.insert("id".into(), Value::String(id.to_owned()));
    out.insert("from".into(), Value::String(origin.to_owned()));
    out.insert(
        "src_bbox".into(),
        if src_box.is_some() {
            src_val.clone()
        } else {
            Value::Null
        },
    );
    out.insert(
        "tgt_bbox".into(),
        if tgt_box.is_some() {
            tgt_val.clone()
        } else {
            Value::Null
        },
    );
    out.insert("desc".into(), Value::String(desc.to_owned()));
    Some(out)
}

/// Re-impose locked user boxes onto an upsampler output (`packages/flux-3-klein/flux_3_klein/upsampler.py::reconcile`):
/// - Re-planned rows with `IoU >= 0.9` against a locked box inherit the locked `id` in both rows and `<id>` citations.
/// - Locked rows are preserved verbatim with the upsampler's non-empty `desc`.
/// - Additional valid, cited upsampler rows follow without duplicating IDs.
pub fn reconcile_layout_table(text: &str, locked: &[Map<String, Value>]) -> String {
    let (mut caption, rows_opt) = split_layout_table(text);
    let mut rows = rows_opt.unwrap_or_default();

    let locked_ids: BTreeSet<String> = locked
        .iter()
        .filter_map(|r| r.get("id").and_then(Value::as_str).map(ToOwned::to_owned))
        .collect();
    let row_ids: BTreeSet<String> = rows
        .iter()
        .filter_map(|r| r.get("id").and_then(Value::as_str).map(ToOwned::to_owned))
        .collect();

    let mut renamed: BTreeMap<String, String> = BTreeMap::new();
    for lock in locked {
        let Some(lock_id) = lock.get("id").and_then(Value::as_str) else {
            continue;
        };
        let Some(lock_box) = first_box(lock) else {
            continue;
        };
        if row_ids.contains(lock_id) {
            continue;
        }
        for row in &rows {
            let Some(obj) = row.as_object() else {
                continue;
            };
            let Some(rid) = obj.get("id").and_then(Value::as_str) else {
                continue;
            };
            if renamed.contains_key(rid) || locked_ids.contains(rid) {
                continue;
            }
            if let Some(rbox) = first_box(obj)
                && box_iou(rbox, lock_box) >= 0.9
            {
                renamed.insert(rid.to_owned(), lock_id.to_owned());
                break;
            }
        }
    }

    for row in &mut rows {
        if let Some(obj) = row.as_object_mut()
            && let Some(rid) = obj.get("id").and_then(Value::as_str).map(ToOwned::to_owned)
            && let Some(new_id) = renamed.get(&rid)
        {
            obj.insert("id".into(), Value::String(new_id.clone()));
        }
    }
    for (old_id, new_id) in &renamed {
        caption = caption.replace(&format!("<{old_id}>"), &format!("<{new_id}>"));
    }

    let mut by_id: BTreeMap<String, &Map<String, Value>> = BTreeMap::new();
    for row in &rows {
        if let Some(obj) = row.as_object()
            && let Some(id) = obj.get("id").and_then(Value::as_str)
        {
            by_id.insert(id.to_owned(), obj);
        }
    }

    let mut out: Vec<Map<String, Value>> = Vec::new();
    let mut emitted_ids: BTreeSet<String> = BTreeSet::new();
    for lock in locked {
        let mut merged = lock.clone();
        if let Some(id) = lock.get("id").and_then(Value::as_str) {
            emitted_ids.insert(id.to_owned());
            if let Some(desc) = by_id
                .get(id)
                .and_then(|r| r.get("desc"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|d| !d.is_empty())
            {
                merged.insert("desc".into(), Value::String(desc.to_owned()));
            } else if !merged.contains_key("desc") {
                merged.insert("desc".into(), Value::String(String::new()));
            }
        } else if !merged.contains_key("desc") {
            merged.insert("desc".into(), Value::String(String::new()));
        }
        out.push(merged);
    }

    for row in &rows {
        if let Some(added) = valid_added_row(row, &caption)
            && let Some(id) = added.get("id").and_then(Value::as_str)
            && emitted_ids.insert(id.to_owned())
        {
            out.push(added);
        }
    }

    with_layout_table(&caption, &out)
}

// ============================================================================
// Canvas Sizing, Normalized Box/Region Validation & RGBA Cropping
// ============================================================================

/// Structured layout region placed on FLUX.3 Klein's 0-1000 layout canvas.
#[derive(Debug, Clone, PartialEq)]
pub struct Flux3Region {
    /// Normalized `[x0, y0, x1, y1]` corners in `[0.0, 1.0]` with `x0 < x1` and `y0 < y1`.
    pub box_xyxy: [f64; 4],
    /// Description of what goes in the box.
    pub prompt: String,
    /// Optional literal text to render inside the box.
    pub text: Option<String>,
}

/// Validate a normalized `[x0, y0, x1, y1]` slice in `[0.0, 1.0]` with non-zero area on the
/// 0..=1000 canvas grid, sorting corners ascending.
pub fn parse_flux3_normalized_box_slice(
    coords_raw: &[f64],
    field: &str,
) -> std::result::Result<[f64; 4], String> {
    if coords_raw.len() != 4 {
        return Err(format!(
            "FLUX.3 Klein `{field}` must have exactly 4 coordinates (got {})",
            coords_raw.len()
        ));
    }
    let mut coords = [0.0_f64; 4];
    for (i, &v) in coords_raw.iter().enumerate() {
        if !v.is_finite() || !(0.0..=1.0).contains(&v) {
            return Err(format!(
                "FLUX.3 Klein `{field}[{i}]` ({v}) must be finite and in [0.0, 1.0]"
            ));
        }
        coords[i] = v;
    }
    let (x0, x1) = if coords[0] <= coords[2] {
        (coords[0], coords[2])
    } else {
        (coords[2], coords[0])
    };
    let (y0, y1) = if coords[1] <= coords[3] {
        (coords[1], coords[3])
    } else {
        (coords[3], coords[1])
    };
    if x0 == x1 || y0 == y1 {
        return Err(format!(
            "FLUX.3 Klein `{field}` must have non-zero width and height, got {coords:?}"
        ));
    }
    let grid = canvas_box([x0, y0, x1, y1]);
    let grid_val = Value::Array(grid.into_iter().map(Value::from).collect());
    if valid_box(&grid_val).is_none() {
        return Err(format!(
            "FLUX.3 Klein `{field}` collapses to a degenerate 0-1000 canvas box {grid:?}"
        ));
    }
    Ok([x0, y0, x1, y1])
}

/// Validate a JSON `[x0, y0, x1, y1]` normalized box array in `[0.0, 1.0]`.
pub fn parse_flux3_normalized_box_json(
    val: &Value,
    field: &str,
) -> std::result::Result<[f64; 4], String> {
    let arr = val.as_array().ok_or_else(|| {
        format!("FLUX.3 Klein `{field}` must be a 4-element array [x0, y0, x1, y1]")
    })?;
    if arr.len() != 4 {
        return Err(format!(
            "FLUX.3 Klein `{field}` must have exactly 4 coordinates (got {})",
            arr.len()
        ));
    }
    let mut nums = [0.0_f64; 4];
    for (i, item) in arr.iter().enumerate() {
        if item.is_boolean() {
            return Err(format!(
                "FLUX.3 Klein `{field}[{i}]` must be a number in [0.0, 1.0]"
            ));
        }
        nums[i] = item
            .as_f64()
            .ok_or_else(|| format!("FLUX.3 Klein `{field}[{i}]` must be a number in [0.0, 1.0]"))?;
    }
    parse_flux3_normalized_box_slice(&nums, field)
}

/// Parse and validate JSON `regions` rows into [`Flux3Region`]s.
pub fn parse_flux3_regions(raw_regions: &[Value]) -> std::result::Result<Vec<Flux3Region>, String> {
    let mut regions = Vec::with_capacity(raw_regions.len());
    for (i, item) in raw_regions.iter().enumerate() {
        let robj = item
            .as_object()
            .ok_or_else(|| format!("FLUX.3 Klein `regions[{i}]` must be a JSON object"))?;
        let box_val = robj
            .get("box")
            .ok_or_else(|| format!("FLUX.3 Klein `regions[{i}]` is missing required `box`"))?;
        let box_xyxy = parse_flux3_normalized_box_json(box_val, &format!("regions[{i}].box"))?;
        let prompt_str = robj
            .get("prompt")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                format!("FLUX.3 Klein `regions[{i}].prompt` must be a non-empty string")
            })?
            .to_owned();
        let text = match robj.get("text") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => {
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    return Err(format!(
                        "FLUX.3 Klein `regions[{i}].text` must be a non-empty string or null"
                    ));
                }
                Some(trimmed.to_owned())
            }
            Some(_) => {
                return Err(format!(
                    "FLUX.3 Klein `regions[{i}].text` must be a string or null"
                ));
            }
        };
        regions.push(Flux3Region {
            box_xyxy,
            prompt: prompt_str,
            text,
        });
    }
    Ok(regions)
}

/// Build FLUX.3 Klein's 0-1000 layout table rows matching verbatim upstream
/// `packages/flux-3-klein/flux_3_klein/__init__.py::layout_rows`.
pub fn build_flux3_layout_rows(
    reference_boxes: &[Option<[f64; 4]>],
    has_pictures: bool,
    regions: &[Flux3Region],
) -> Vec<Map<String, Value>> {
    let mut rows = Vec::new();
    for (i, maybe_box) in reference_boxes.iter().enumerate() {
        if let Some(box_xyxy) = maybe_box {
            let grid = canvas_box(*box_xyxy);
            let mut row = Map::new();
            row.insert(
                "id".into(),
                Value::String(format!("obj_{}", rows.len() + 1)),
            );
            row.insert("from".into(), Value::String(format!("ref_image_{i}")));
            row.insert("src_bbox".into(), Value::Null);
            row.insert(
                "tgt_bbox".into(),
                Value::Array(grid.into_iter().map(Value::from).collect()),
            );
            row.insert("desc".into(), Value::String(String::new()));
            rows.push(row);
        }
    }
    for region in regions {
        let grid = canvas_box(region.box_xyxy);
        let desc = match region.text.as_deref() {
            Some(text) if !text.is_empty() => format!("{} \"{text}\"", region.prompt.trim()),
            _ => region.prompt.trim().to_owned(),
        };
        let mut row = Map::new();
        row.insert(
            "id".into(),
            Value::String(format!("obj_{}", rows.len() + 1)),
        );
        if has_pictures {
            row.insert("from".into(), Value::String("target".to_owned()));
            row.insert("src_bbox".into(), Value::Null);
            row.insert(
                "tgt_bbox".into(),
                Value::Array(grid.into_iter().map(Value::from).collect()),
            );
            row.insert("desc".into(), Value::String(desc));
        } else {
            row.insert(
                "bbox".into(),
                Value::Array(grid.into_iter().map(Value::from).collect()),
            );
            row.insert("desc".into(), Value::String(desc));
        }
        rows.push(row);
    }
    rows
}

/// Compile any `boxes`/`regions` layout rows into FLUX.3 Klein's 0-1000 JSON layout caption.
pub fn resolve_flux3_effective_prompt(
    prompt: &str,
    reference_boxes: &[Option<[f64; 4]>],
    has_pictures: bool,
    regions: &[Flux3Region],
) -> String {
    let layout_rows = build_flux3_layout_rows(reference_boxes, has_pictures, regions);
    if layout_rows.is_empty() {
        return prompt.to_owned();
    }
    if detect_layout_table(prompt).is_some() {
        reconcile_layout_table(prompt, &layout_rows)
    } else {
        with_layout_table(prompt, &layout_rows)
    }
}

/// Fit an aspect ratio `(aspect_w, aspect_h)` to `target_megapixels` (in `1024²` binary MiP units)
/// on FLUX.3 Klein's 32-pixel canvas grid (`64..=4096` px sides, `<= 4 MiP`, matching
/// `packages/flux-3-klein/flux_3_klein/__init__.py::SIZES`).
pub fn resolve_flux3_klein_size(
    aspect_w: u32,
    aspect_h: u32,
    target_megapixels: f64,
) -> std::result::Result<(u32, u32), String> {
    const GRID: u32 = 32;
    const MIN_PIXELS: u64 = (FLUX3_MIN_SIDE as u64) * (FLUX3_MIN_SIDE as u64);

    if aspect_w == 0 || aspect_h == 0 {
        return Err(format!(
            "FLUX.3 Klein aspect dimensions must be non-zero, got {aspect_w}x{aspect_h}"
        ));
    }
    if !target_megapixels.is_finite() || target_megapixels <= 0.0 {
        return Err(format!(
            "FLUX.3 Klein `megapixels` ({target_megapixels}) must be finite and positive"
        ));
    }
    let area = (target_megapixels * (1u64 << 20) as f64)
        .clamp(MIN_PIXELS as f64, FLUX3_MATCH_MAX_PIXELS as f64);
    let ratio = f64::from(aspect_w) / f64::from(aspect_h);
    let snap = |v: f64| -> u32 {
        let clamped = v.clamp(f64::from(FLUX3_MIN_SIDE), f64::from(FLUX3_MAX_SIDE));
        (((clamped / f64::from(GRID)).round() as u32) * GRID).clamp(FLUX3_MIN_SIDE, FLUX3_MAX_SIDE)
    };
    let mut w = snap((area * ratio).sqrt());
    let mut h = snap((area / ratio).sqrt());
    while u64::from(w) * u64::from(h) > FLUX3_MATCH_MAX_PIXELS {
        if w >= h && w > FLUX3_MIN_SIDE {
            w -= GRID;
        } else if h > FLUX3_MIN_SIDE {
            h -= GRID;
        } else {
            break;
        }
    }
    Ok((w, h))
}

/// Resolve the effective FLUX.3 Klein canvas dimensions given decoded reference/init dimensions
/// and parsed request flags. Only `upscale`, `<edit:name>` (`has_edit_target`), or `init_image`
/// inherits target aspect ratio; plain reference-only generations keep the neutral canvas
/// (`xs-261`, Owner decision 2026-12-17).
#[allow(clippy::too_many_arguments)]
pub fn resolve_flux3_klein_canvas_dimensions(
    params_w: u32,
    params_h: u32,
    explicit_dimensions: bool,
    has_placed_references: bool,
    inherits_target: bool,
    megapixels: Option<f64>,
    first_media_dims: Option<(u32, u32)>,
) -> std::result::Result<(u32, u32), String> {
    if has_placed_references || explicit_dimensions || !inherits_target {
        return Ok((params_w, params_h));
    }
    let Some((ref_w, ref_h)) = first_media_dims else {
        return Ok((params_w, params_h));
    };
    if ref_w == 0 || ref_h == 0 {
        return Ok((params_w, params_h));
    }
    // Owner decision (2026-12-18): preserve edit/init/upscale target aspect ratio while defaulting
    // omitted `megapixels` to 4.0 MP (clamped cleanly to FLUX.3 Klein's <= 4 MiP bounds).
    let target_mp = megapixels.unwrap_or(strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS);
    resolve_flux3_klein_size(ref_w, ref_h, target_mp)
}

/// Crop an `[src_h, src_w, 4]` RGBA8 buffer to `[crop_h, crop_w, 4]` starting at `(left, top)`.
pub fn crop_rgba8(
    rgba: &[u8],
    src_w: u32,
    left: u32,
    top: u32,
    crop_w: u32,
    crop_h: u32,
) -> Vec<u8> {
    let sw = src_w as usize;
    let l = left as usize;
    let t = top as usize;
    let cw = crop_w as usize;
    let ch = crop_h as usize;
    let mut out = Vec::with_capacity(cw * ch * 4);
    for y in t..(t + ch) {
        let row_start = (y * sw + l) * 4;
        out.extend_from_slice(&rgba[row_start..row_start + cw * 4]);
    }
    out
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn layout_box_parser_reconciler_and_canvas_bounds() {
        assert_eq!(canvas_box([0.1, 0.2, 0.5, 0.8]), [200, 100, 800, 500]);
        assert_eq!(canvas_box([0.0005, 0.0015, 0.5, 0.5]), [2, 0, 500, 500]);
        assert_eq!(
            parse_flux3_normalized_box_slice(&[0.5, 0.8, 0.1, 0.2], "box").unwrap(),
            [0.1, 0.2, 0.5, 0.8]
        );
        assert!(parse_flux3_normalized_box_slice(&[0.5, 0.2, 0.5, 0.8], "box").is_err());
        assert!(parse_flux3_normalized_box_slice(&[0.0, 0.0, 1.2, 0.5], "box").is_err());

        let regions = parse_flux3_regions(&[
            json!({"box": [0.5, 0.1, 0.9, 0.3], "prompt": "neon sign", "text": "CAFE"}),
        ])
        .unwrap();
        let rows = build_flux3_layout_rows(&[Some([0.1, 0.3, 0.4, 0.8])], true, &regions);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["from"], "ref_image_0");
        assert_eq!(rows[0]["tgt_bbox"], json!([300, 100, 800, 400]));
        assert_eq!(rows[1]["desc"], "neon sign \"CAFE\"");

        let finished =
            r#"A red <obj_1> on a table [{"id":"obj_1","bbox":[100,200,400,500],"desc":"cup"}]"#;
        assert!(is_finished_layout_caption(finished));
        let (cap, det) = detect_layout_table(finished).unwrap();
        assert_eq!((cap.as_str(), det.len()), ("A red <obj_1> on a table", 1));

        let locked: Vec<Map<String, Value>> =
            serde_json::from_str(r#"[{"id":"obj_1","bbox":[100,200,400,500],"desc":"orig"}]"#)
                .unwrap();
        let upsampler = concat!(
            r#"A glossy <item_a> beside <obj_2> "#,
            r#"[{"id":"item_a","bbox":[102,202,400,500],"desc":"ceramic mug"},"#,
            r#"{"id":"obj_2","bbox":[500,600,800,900],"desc":"wooden spoon"},"#,
            r#"{"id":"uncited","bbox":[10,10,50,50],"desc":"drop"}]"#,
        );
        let rec = reconcile_layout_table(upsampler, &locked);
        assert!(rec.contains("<obj_1>") && !rec.contains("<item_a>") && rec.contains("<obj_2>"));
        let (_, rec_rows) = detect_layout_table(&rec).unwrap();
        assert_eq!(rec_rows.len(), 2);
        assert_eq!(rec_rows[0]["id"], "obj_1");
        assert_eq!(rec_rows[0]["bbox"], json!([100, 200, 400, 500]));
        assert_eq!(rec_rows[0]["desc"], "ceramic mug");

        assert_eq!(
            reference_canvas(500, 300).unwrap(),
            ((500, 300), (512, 304))
        );
        assert_eq!(resolve_flux3_klein_size(1, 1, 4.0).unwrap(), (2048, 2048));
    }
}
