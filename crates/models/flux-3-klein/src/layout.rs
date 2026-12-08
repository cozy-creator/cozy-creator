//! Pure-Rust FLUX.3 Klein reference canvas/padding preparation and layout-table reconciler
//! (exact port of `packages/flux-3-klein/flux_3_klein/klein.py` & `upsampler.py`).

use std::collections::{BTreeMap, BTreeSet};

use flux_2::{center_crop_rgb, resize_rgb_lanczos};
use serde_json::{Map, Value};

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

/// Reflect- or symmetric-pad an interleaved RGB8 image `[src_h, src_w, 3]` into `[dst_h, dst_w, 3]`
/// with `(top, left)` offsets, matching `numpy.pad(..., mode="reflect" if min(w,h) > 16 else "symmetric")`.
fn pad_rgb8(
    rgb: &[u8],
    (src_w, src_h): (u32, u32),
    (dst_w, dst_h): (u32, u32),
    (left, top): (u32, u32),
    reflect: bool,
) -> Vec<u8> {
    fn map_coord(i: i64, n: i64, reflect: bool) -> usize {
        if n <= 1 {
            return 0;
        }
        let mut idx = i;
        if reflect {
            // numpy mode="reflect": mirror around edge pixel (1, 0, 1, ...)
            while idx < 0 || idx >= n {
                if idx < 0 {
                    idx = -idx;
                } else {
                    idx = 2 * (n - 1) - idx;
                }
            }
        } else {
            // numpy mode="symmetric": mirror including edge pixel (0, 0, 1, ...)
            while idx < 0 || idx >= n {
                if idx < 0 {
                    idx = -idx - 1;
                } else {
                    idx = 2 * n - 1 - idx;
                }
            }
        }
        idx as usize
    }

    let (sw, sh, dw, dh) = (src_w as usize, src_h as usize, dst_w as usize, dst_h as usize);
    let mut out = vec![0u8; dw * dh * 3];
    for y in 0..dh {
        let sy = map_coord(y as i64 - i64::from(top), sh as i64, reflect);
        for x in 0..dw {
            let sx = map_coord(x as i64 - i64::from(left), sw as i64, reflect);
            let src_off = (sy * sw + sx) * 3;
            let dst_off = (y * dw + x) * 3;
            out[dst_off..dst_off + 3].copy_from_slice(&rgb[src_off..src_off + 3]);
        }
    }
    out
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
        resize_rgb_lanczos(rgb8, width, height, fit_w, fit_h)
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
    let reflect = fit_w.min(fit_h) > FLUX3_PATCH_PX;
    let padded = pad_rgb8(&fitted, (fit_w, fit_h), (canvas_w, canvas_h), (left, top), reflect);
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
        let scale = (FLUX3_MULTI_REFERENCE_MAX_PIXELS as f64 / (f64::from(w) * f64::from(h))).sqrt();
        let nw = ((f64::from(w) * scale) as u32).max(FLUX3_PATCH_PX);
        let nh = ((f64::from(h) * scale) as u32).max(FLUX3_PATCH_PX);
        buf = resize_rgb_lanczos(&buf, w, h, nw, nh)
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
    let cropped = center_crop_rgb(&buf, w, h, crop_w, crop_h)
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
        if src_box.is_some() { src_val.clone() } else { Value::Null },
    );
    out.insert(
        "tgt_bbox".into(),
        if tgt_box.is_some() { tgt_val.clone() } else { Value::Null },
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
