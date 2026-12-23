//! Pure-Rust FLUX.3 Klein reference canvas/padding preparation and 0..=1000 layout-table
//! reconciler (`packages/flux-3-klein/flux_3_klein/klein.py` & `upsampler.py`).

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value, json};
use strassen_media::resize::{
    PadMode, RoundingMode, center_crop_rgba_u8, pad_rgba8, resize_lanczos_rgba8_premultiplied,
};
use strassen_model::ImageCanvasSpec;

use crate::config::{
    FLUX3_MATCH_MAX_PIXELS, FLUX3_MAX_SIDE, FLUX3_MIN_SIDE, FLUX3_MULTI_REFERENCE_MAX_PIXELS,
    FLUX3_PATCH_PX,
};

/// 0-1000 layout canvas scale (`upsampler.py::SCALE`).
pub const LAYOUT_CANVAS_SCALE: i32 = 1000;

/// Canonical FLUX.3 Klein canvas sizing envelope (32 px aspect, 16 px override/patch, `<= 4 MiP`).
pub const FLUX3_CANVAS: ImageCanvasSpec = ImageCanvasSpec {
    aspect_grid: 32, override_grid: FLUX3_PATCH_PX, min_side: FLUX3_MIN_SIDE,
    max_side: FLUX3_MAX_SIDE, override_max_side: FLUX3_MAX_SIDE,
    max_pixels: FLUX3_MATCH_MAX_PIXELS, patch_px: FLUX3_PATCH_PX,
};

/// Fit an aspect ratio `(aspect_w, aspect_h)` to `target_megapixels` (binary MiP) on the 32 px grid.
pub fn resolve_flux3_klein_size(aspect_w: u32, aspect_h: u32, target_megapixels: f64) -> std::result::Result<(u32, u32), String> {
    FLUX3_CANVAS.resolve_aspect_size("FLUX.3 Klein", aspect_w, aspect_h, target_megapixels).map_err(|e| e.to_string())
}

fn validate_rgba8_buffer(rgba8: &[u8], width: u32, height: u32) -> strassen::Result<()> {
    let expected = (width as usize).checked_mul(height as usize).and_then(|n| n.checked_mul(4))
        .ok_or_else(|| strassen::Error::Config("reference image dimensions overflow".into()))?;
    if width == 0 || height == 0 || rgba8.len() != expected {
        return Err(strassen::Error::Config(format!("RGBA8 buffer length {} != expected {expected} ({width}x{height})", rgba8.len())));
    }
    Ok(())
}

/// `(fitted_size, canvas_size)` of a lone FLUX.3 Klein reference image (never upscaled; canvas
/// rounded up to 16 px, clamped to `[64, 4096]` per side and `<= 4 MiP`).
pub fn reference_canvas(width: u32, height: u32) -> strassen::Result<((u32, u32), (u32, u32))> {
    if width == 0 || height == 0 {
        return Err(strassen::Error::Config(format!("reference image dimensions must be non-zero, got {width}x{height}")));
    }
    let mut scale = 1.0_f64
        .min((FLUX3_MATCH_MAX_PIXELS as f64 / (f64::from(width) * f64::from(height))).sqrt())
        .min(f64::from(FLUX3_MAX_SIDE) / f64::from(width.max(height)));
    loop {
        let fit_w = (f64::from(width) * scale).round_ties_even().max(1.0) as u32;
        let fit_h = (f64::from(height) * scale).round_ties_even().max(1.0) as u32;
        let canvas_w = (fit_w.div_ceil(FLUX3_PATCH_PX) * FLUX3_PATCH_PX).clamp(FLUX3_MIN_SIDE, FLUX3_MAX_SIDE);
        let canvas_h = (fit_h.div_ceil(FLUX3_PATCH_PX) * FLUX3_PATCH_PX).clamp(FLUX3_MIN_SIDE, FLUX3_MAX_SIDE);
        if u64::from(canvas_w) * u64::from(canvas_h) <= FLUX3_MATCH_MAX_PIXELS {
            return Ok(((fit_w, fit_h), (canvas_w, canvas_h)));
        }
        scale *= 0.995;
    }
}

fn multi_reference_dims(src_w: u32, src_h: u32) -> strassen::Result<((u32, u32), (u32, u32))> {
    if src_w == 0 || src_h == 0 {
        return Err(strassen::Error::Config(format!("reference image dimensions must be non-zero, got {src_w}x{src_h}")));
    }
    let (mut w, mut h) = (src_w, src_h);
    if u64::from(w) * u64::from(h) > FLUX3_MULTI_REFERENCE_MAX_PIXELS {
        let scale = (FLUX3_MULTI_REFERENCE_MAX_PIXELS as f64 / (f64::from(w) * f64::from(h))).sqrt();
        (w, h) = (((f64::from(w) * scale) as u32).max(FLUX3_PATCH_PX), ((f64::from(h) * scale) as u32).max(FLUX3_PATCH_PX));
    }
    let (cw, ch) = ((w / FLUX3_PATCH_PX) * FLUX3_PATCH_PX, (h / FLUX3_PATCH_PX) * FLUX3_PATCH_PX);
    if cw == 0 || ch == 0 { return Err(strassen::Error::Config("multi-reference image smaller than patch stride".into())); }
    Ok(((w, h), (cw, ch)))
}

/// Exact prepared reference pixel dimensions matching single/multi-reference prep without decoding pixels.
pub fn prepared_reference_dims(src_w: u32, src_h: u32, total_cond_refs: usize) -> strassen::Result<(u32, u32)> {
    if total_cond_refs <= 1 { Ok(reference_canvas(src_w, src_h)?.1) } else { Ok(multi_reference_dims(src_w, src_h)?.1) }
}

/// Prepared single reference image (`rgba8`, `canvas_w`, `canvas_h`, optional crop box).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedSingleReferenceRgba { pub rgba8: Vec<u8>, pub width: u32, pub height: u32, pub crop_box: Option<(u32, u32, u32, u32)> }

pub fn prepare_single_reference_rgba(rgba8: &[u8], width: u32, height: u32) -> strassen::Result<PreparedSingleReferenceRgba> {
    validate_rgba8_buffer(rgba8, width, height)?;
    let ((fit_w, fit_h), (canvas_w, canvas_h)) = reference_canvas(width, height)?;
    let fitted = if (fit_w, fit_h) != (width, height) {
        resize_lanczos_rgba8_premultiplied(rgba8, width as usize, height as usize, fit_w as usize, fit_h as usize, RoundingMode::HalfAwayFromZero)
            .map_err(|e| strassen::Error::Config(e.to_string()))?
    } else { rgba8.to_vec() };
    if (canvas_w, canvas_h) == (fit_w, fit_h) {
        return Ok(PreparedSingleReferenceRgba { rgba8: fitted, width: canvas_w, height: canvas_h, crop_box: None });
    }
    let (left, top) = ((canvas_w - fit_w) / 2, (canvas_h - fit_h) / 2);
    let mode = if fit_w.min(fit_h) > FLUX3_PATCH_PX { PadMode::Reflect } else { PadMode::Symmetric };
    let padded = pad_rgba8(&fitted, (fit_w, fit_h), (canvas_w, canvas_h), (left, top), mode).map_err(|e| strassen::Error::Config(e.to_string()))?;
    Ok(PreparedSingleReferenceRgba { rgba8: padded, width: canvas_w, height: canvas_h, crop_box: Some((left, top, left + fit_w, top + fit_h)) })
}

pub fn prepare_multi_reference_rgba(rgba8: &[u8], width: u32, height: u32) -> strassen::Result<(Vec<u8>, u32, u32)> {
    validate_rgba8_buffer(rgba8, width, height)?;
    let ((scaled_w, scaled_h), (crop_w, crop_h)) = multi_reference_dims(width, height)?;
    let buf = if (scaled_w, scaled_h) != (width, height) {
        resize_lanczos_rgba8_premultiplied(rgba8, width as usize, height as usize, scaled_w as usize, scaled_h as usize, RoundingMode::HalfAwayFromZero)
            .map_err(|e| strassen::Error::Config(e.to_string()))?
    } else { rgba8.to_vec() };
    if (crop_w, crop_h) == (scaled_w, scaled_h) { return Ok((buf, scaled_w, scaled_h)); }
    Ok((center_crop_rgba_u8(&buf, scaled_w, scaled_h, crop_w, crop_h).map_err(|e| strassen::Error::Config(e.to_string()))?, crop_w, crop_h))
}

/// Convert normalized `[x0, y0, x1, y1]` in `[0, 1]` to `[y_min, x_min, y_max, x_max]` on `0..=1000`.
pub fn canvas_box(box_xyxy: [f64; 4]) -> [i32; 4] {
    let conv = |v: f64| (v.clamp(0.0, 1.0) * f64::from(LAYOUT_CANVAS_SCALE)).round_ties_even() as i32;
    [conv(box_xyxy[1]), conv(box_xyxy[0]), conv(box_xyxy[3]), conv(box_xyxy[2])]
}

fn json_obj(val: Value) -> Map<String, Value> {
    match val { Value::Object(map) => map, _ => Map::new() }
}

/// Format Klein's layout caption: `<caption_trimmed> <json_rows>`.
pub fn with_layout_table(caption: &str, rows: &[Map<String, Value>]) -> String {
    format!("{} {}", caption.trim_end(), serde_json::to_string(rows).unwrap_or_else(|_| "[]".to_owned()))
}

/// Split a caption and trailing JSON list from the last `[` at which the suffix parses as a JSON list.
pub fn split_layout_table(text: &str) -> (String, Option<Vec<Value>>) {
    for (idx, ch) in text.char_indices().rev() {
        if ch == '[' && let Ok(Value::Array(rows)) = serde_json::from_str::<Value>(&text[idx..]) {
            return (text[..idx].trim_end().to_owned(), Some(rows));
        }
    }
    (text.trim().to_owned(), None)
}

fn is_valid_layout_id(id: &str) -> bool {
    let mut chars = id.chars();
    chars.next().is_some_and(|c| c.is_ascii_alphabetic()) && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn is_valid_origin(origin: &str) -> bool {
    origin == "target" || origin.strip_prefix("ref_image_").is_some_and(|r| !r.is_empty() && r.chars().all(|c| c.is_ascii_digit()))
}

fn is_valid_canvas_box([y1, x1, y2, x2]: [f64; 4]) -> bool {
    let scale = f64::from(LAYOUT_CANVAS_SCALE);
    y1 >= 0.0 && x1 >= 0.0 && y2 > y1 && x2 > x1 && y2 <= scale && x2 <= scale && y1.max(x1).max(y2).max(x2) > 1.0
}

/// Validate a `[y_min, x_min, y_max, x_max]` box on the `0..=1000` canvas.
pub fn valid_box(value: &Value) -> Option<[f64; 4]> {
    let arr = value.as_array().filter(|a| a.len() == 4)?;
    let mut nums = [0.0_f64; 4];
    for (slot, item) in nums.iter_mut().zip(arr) {
        if item.is_boolean() { return None; }
        *slot = item.as_f64().filter(|x| x.is_finite())?;
    }
    is_valid_canvas_box(nums).then_some(nums)
}

/// Detect whether `prompt` already carries a valid Klein layout table.
pub fn detect_layout_table(prompt: &str) -> Option<(String, Vec<Map<String, Value>>)> {
    let (text, rows) = split_layout_table(prompt);
    let parsed: Vec<_> = rows.filter(|r| !r.is_empty())?.into_iter().map(|row| {
        let obj = row.as_object()?;
        (is_valid_layout_id(obj.get("id")?.as_str()?)
            && ["bbox", "src_bbox", "tgt_bbox"].iter().any(|k| obj.get(*k).and_then(valid_box).is_some()))
            .then(|| obj.clone())
    }).collect::<Option<_>>()?;
    let stripped = text
        .strip_prefix("ORIGINAL PROMPT:\n")
        .and_then(|rest| rest.split_once("\n\nLOCKED BOUNDING-BOX ANNOTATIONS "))
        .map(|(orig, _)| orig.to_owned());
    Some((stripped.unwrap_or(text), parsed))
}

fn box_iou(a: [f64; 4], b: [f64; 4]) -> f64 {
    let inter = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0) * (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

fn first_box(row: &Map<String, Value>) -> Option<[f64; 4]> {
    ["bbox", "tgt_bbox", "src_bbox"].iter().find_map(|k| row.get(*k).and_then(valid_box))
}

fn valid_added_row(row: &Value, caption: &str) -> Option<Map<String, Value>> {
    let obj = row.as_object()?;
    let (id, desc) = (obj.get("id")?.as_str()?, obj.get("desc")?.as_str()?.trim());
    if !is_valid_layout_id(id) || !caption.contains(&format!("<{id}>")) || desc.is_empty() { return None; }
    if let Some(bbox) = obj.get("bbox").filter(|b| valid_box(b).is_some()) {
        return Some(json_obj(json!({"id": id, "bbox": bbox, "desc": desc})));
    }
    let origin = obj.get("from")?.as_str().filter(|o| is_valid_origin(o))?;
    let (src_val, tgt_val) = (obj.get("src_bbox").unwrap_or(&Value::Null), obj.get("tgt_bbox").unwrap_or(&Value::Null));
    let src_box = if src_val.is_null() { None } else { Some(valid_box(src_val)?) };
    let tgt_box = if tgt_val.is_null() { None } else { Some(valid_box(tgt_val)?) };
    if (src_box.is_none() && tgt_box.is_none()) || ((origin == "target") == src_box.is_some()) { return None; }
    Some(json_obj(json!({
        "id": id, "from": origin,
        "src_bbox": if src_box.is_some() { src_val } else { &Value::Null },
        "tgt_bbox": if tgt_box.is_some() { tgt_val } else { &Value::Null },
        "desc": desc,
    })))
}

/// Re-impose locked user boxes onto an upsampler output (`upsampler.py::reconcile`).
pub fn reconcile_layout_table(text: &str, locked: &[Map<String, Value>]) -> String {
    let (mut caption, rows_opt) = split_layout_table(text);
    let mut rows = rows_opt.unwrap_or_default();
    let locked_ids: BTreeSet<&str> = locked.iter().filter_map(|r| r.get("id")?.as_str()).collect();
    let row_ids: BTreeSet<String> = rows.iter().filter_map(|r| r.as_object()?.get("id")?.as_str().map(ToOwned::to_owned)).collect();

    let mut renamed: BTreeMap<String, String> = BTreeMap::new();
    for lock in locked {
        let (Some(lock_id), Some(lock_box)) = (lock.get("id").and_then(Value::as_str), first_box(lock)) else { continue; };
        if row_ids.contains(lock_id) { continue; }
        for obj in rows.iter().filter_map(Value::as_object) {
            let Some(rid) = obj.get("id").and_then(Value::as_str) else { continue; };
            if !renamed.contains_key(rid) && !locked_ids.contains(rid) && first_box(obj).is_some_and(|rb| box_iou(rb, lock_box) >= 0.9) {
                renamed.insert(rid.to_owned(), lock_id.to_owned());
                break;
            }
        }
    }
    for obj in rows.iter_mut().filter_map(Value::as_object_mut) {
        if let Some(new_id) = obj.get("id").and_then(Value::as_str).and_then(|id| renamed.get(id)).cloned() {
            obj.insert("id".into(), Value::String(new_id));
        }
    }
    for (old_id, new_id) in &renamed { caption = caption.replace(&format!("<{old_id}>"), &format!("<{new_id}>")); }

    let by_id: BTreeMap<&str, &Map<String, Value>> = rows.iter()
        .filter_map(|r| { let o = r.as_object()?; Some((o.get("id")?.as_str()?, o)) })
        .collect();
    let (mut out, mut emitted_ids) = (Vec::new(), BTreeSet::new());
    for lock in locked {
        let mut merged = lock.clone();
        if let Some(id) = lock.get("id").and_then(Value::as_str) {
            emitted_ids.insert(id.to_owned());
            if let Some(desc) = by_id.get(id).and_then(|r| r.get("desc")).and_then(Value::as_str).map(str::trim).filter(|d| !d.is_empty()) {
                merged.insert("desc".into(), Value::String(desc.to_owned()));
            }
        }
        merged.entry("desc").or_insert_with(|| Value::String(String::new()));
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

/// Structured layout region placed on FLUX.3 Klein's 0-1000 layout canvas.
#[derive(Debug, Clone, PartialEq)]
pub struct Flux3Region { pub box_xyxy: [f64; 4], pub prompt: String, pub text: Option<String> }

/// Validate a normalized `[x0, y0, x1, y1]` slice in `[0.0, 1.0]` with non-zero 0..=1000 area.
pub fn parse_flux3_normalized_box_slice(coords_raw: &[f64], field: &str) -> std::result::Result<[f64; 4], String> {
    if coords_raw.len() != 4 {
        return Err(format!("FLUX.3 Klein `{field}` must have exactly 4 coordinates (got {})", coords_raw.len()));
    }
    for (i, &v) in coords_raw.iter().enumerate() {
        if !v.is_finite() || !(0.0..=1.0).contains(&v) {
            return Err(format!("FLUX.3 Klein `{field}[{i}]` ({v}) must be finite and in [0.0, 1.0]"));
        }
    }
    let (x0, x1) = if coords_raw[0] <= coords_raw[2] { (coords_raw[0], coords_raw[2]) } else { (coords_raw[2], coords_raw[0]) };
    let (y0, y1) = if coords_raw[1] <= coords_raw[3] { (coords_raw[1], coords_raw[3]) } else { (coords_raw[3], coords_raw[1]) };
    if x0 == x1 || y0 == y1 {
        return Err(format!("FLUX.3 Klein `{field}` must have non-zero width and height, got {coords_raw:?}"));
    }
    let grid = canvas_box([x0, y0, x1, y1]);
    if !is_valid_canvas_box(grid.map(f64::from)) {
        return Err(format!("FLUX.3 Klein `{field}` collapses to a degenerate 0-1000 canvas box {grid:?}"));
    }
    Ok([x0, y0, x1, y1])
}

/// Validate a JSON `[x0, y0, x1, y1]` normalized box array in `[0.0, 1.0]`.
pub fn parse_flux3_normalized_box_json(val: &Value, field: &str) -> std::result::Result<[f64; 4], String> {
    let arr = val.as_array().ok_or_else(|| format!("FLUX.3 Klein `{field}` must be a 4-element array [x0, y0, x1, y1]"))?;
    if arr.len() != 4 {
        return Err(format!("FLUX.3 Klein `{field}` must have exactly 4 coordinates (got {})", arr.len()));
    }
    let mut nums = [0.0_f64; 4];
    for (i, item) in arr.iter().enumerate() {
        if item.is_boolean() { return Err(format!("FLUX.3 Klein `{field}[{i}]` must be a number in [0.0, 1.0]")); }
        nums[i] = item.as_f64().ok_or_else(|| format!("FLUX.3 Klein `{field}[{i}]` must be a number in [0.0, 1.0]"))?;
    }
    parse_flux3_normalized_box_slice(&nums, field)
}

/// Parse and validate JSON `regions` rows into [`Flux3Region`]s.
pub fn parse_flux3_regions(raw_regions: &[Value]) -> std::result::Result<Vec<Flux3Region>, String> {
    raw_regions.iter().enumerate().map(|(i, item)| {
        let robj = item.as_object().ok_or_else(|| format!("FLUX.3 Klein `regions[{i}]` must be a JSON object"))?;
        let box_val = robj.get("box").ok_or_else(|| format!("FLUX.3 Klein `regions[{i}]` is missing required `box`"))?;
        let box_xyxy = parse_flux3_normalized_box_json(box_val, &format!("regions[{i}].box"))?;
        let prompt = robj.get("prompt").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty())
            .ok_or_else(|| format!("FLUX.3 Klein `regions[{i}].prompt` must be a non-empty string"))?.to_owned();
        let text = match robj.get("text") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if !s.trim().is_empty() => Some(s.trim().to_owned()),
            _ => return Err(format!("FLUX.3 Klein `regions[{i}].text` must be a non-empty string or null")),
        };
        Ok(Flux3Region { box_xyxy, prompt, text })
    }).collect()
}

/// Build FLUX.3 Klein's 0-1000 layout table rows (`flux_3_klein/__init__.py::layout_rows`).
pub fn build_flux3_layout_rows(reference_boxes: &[Option<[f64; 4]>], has_pictures: bool, regions: &[Flux3Region]) -> Vec<Map<String, Value>> {
    let mut rows = Vec::new();
    for (i, box_xyxy) in reference_boxes.iter().enumerate().filter_map(|(i, b)| b.map(|v| (i, v))) {
        rows.push(json_obj(json!({
            "id": format!("obj_{}", rows.len() + 1), "from": format!("ref_image_{i}"),
            "src_bbox": null, "tgt_bbox": canvas_box(box_xyxy), "desc": "",
        })));
    }
    for region in regions {
        let grid = canvas_box(region.box_xyxy);
        let desc = match region.text.as_deref().filter(|t| !t.is_empty()) {
            Some(text) => format!("{} \"{text}\"", region.prompt.trim()),
            None => region.prompt.trim().to_owned(),
        };
        let id = format!("obj_{}", rows.len() + 1);
        rows.push(if has_pictures {
            json_obj(json!({"id": id, "from": "target", "src_bbox": null, "tgt_bbox": grid, "desc": desc}))
        } else {
            json_obj(json!({"id": id, "bbox": grid, "desc": desc}))
        });
    }
    rows
}

pub fn resolve_flux3_effective_prompt(prompt: &str, reference_boxes: &[Option<[f64; 4]>], has_pictures: bool, regions: &[Flux3Region]) -> String {
    let layout_rows = build_flux3_layout_rows(reference_boxes, has_pictures, regions);
    if layout_rows.is_empty() { return prompt.to_owned(); }
    if detect_layout_table(prompt).is_some() { reconcile_layout_table(prompt, &layout_rows) } else { with_layout_table(prompt, &layout_rows) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn layout_boxes_and_reconciler_preserve_locked_ids_and_0_1000_bounds() {
        assert_eq!(canvas_box([0.1, 0.25, 0.9, 0.75]), [250, 100, 750, 900]);
        assert!(parse_flux3_normalized_box_slice(&[0.5, 0.5, 0.5, 0.8], "b").is_err());
        let regions = parse_flux3_regions(&[json!({"box": [0.1, 0.2, 0.5, 0.6], "prompt": "sign", "text": "OPEN"})]).unwrap();
        let rows = build_flux3_layout_rows(&[Some([0.0, 0.0, 0.5, 0.5])], true, &regions);
        let merged = reconcile_layout_table(
            "A scene with <plan_a> and <extra_b> [{\"id\":\"plan_a\",\"from\":\"ref_image_0\",\"src_bbox\":null,\"tgt_bbox\":[0,0,500,500],\"desc\":\"red fox\"},{\"id\":\"extra_b\",\"from\":\"target\",\"src_bbox\":null,\"tgt_bbox\":[600,600,900,900],\"desc\":\"lamp\"}]",
            &rows,
        );
        assert!(merged.contains("<obj_1>") && !merged.contains("<plan_a>") && merged.contains("red fox") && merged.contains("extra_b"));
    }

    #[test]
    fn rgba_reference_prep_preserves_alpha_without_dark_fringes() {
        let half_split = |w: usize, h: usize, right: [u8; 4]| -> Vec<u8> {
            (0..h).flat_map(|_| (0..w).flat_map(move |x| if x < w / 2 { [255, 0, 0, 255] } else { right })).collect()
        };
        // 1. Single-ref reflect pad (40x36 -> 64x64) & symmetric pad (16x16 -> 64x64) + exact pass-through.
        let src_pad = half_split(40, 36, [0, 255, 0, 0]);
        let prep_s = prepare_single_reference_rgba(&src_pad, 40, 36).unwrap();
        assert_eq!((prep_s.width, prep_s.height, prep_s.crop_box), (64, 64, Some((12, 14, 52, 50))));
        assert_eq!(&prep_s.rgba8[(32 * 64 + 16) * 4..][..4], &[255, 0, 0, 255]);
        assert_eq!(&prep_s.rgba8[(32 * 64 + 42) * 4..][..4], &[0, 255, 0, 0]);
        assert_eq!(&prep_s.rgba8[(32 * 64 + 4) * 4..][..4], &[255, 0, 0, 255]);
        assert_eq!(prep_s.rgba8[(32 * 64 + 60) * 4 + 3], 0);

        let small = [10u8, 20, 30, 128].repeat(16 * 16);
        let prep_sym = prepare_single_reference_rgba(&small, 16, 16).unwrap();
        assert!(prep_sym.width == 64 && prep_sym.height == 64 && prep_sym.rgba8.chunks_exact(4).all(|px| px == [10, 20, 30, 128]));
        let exact = prepare_single_reference_rgba(&prep_sym.rgba8, 64, 64).unwrap();
        assert_eq!((exact.crop_box, exact.rgba8), (None, prep_sym.rgba8));

        // 2. Multi-ref center-crop (40x36 -> 32x32) & premultiplied downscale (1040x1040 -> 1008x1008, zero dark fringe).
        let (crop_rgba, cw, ch) = prepare_multi_reference_rgba(&src_pad, 40, 36).unwrap();
        assert_eq!((cw, ch), (32, 32));
        assert_eq!((&crop_rgba[(16 * 32 + 4) * 4..][..4], crop_rgba[(16 * 32 + 28) * 4 + 3]), (&[255u8, 0, 0, 255][..], 0));
        let (down, dw, dh) = prepare_multi_reference_rgba(&half_split(1040, 1040, [0, 0, 0, 0]), 1040, 1040).unwrap();
        assert_eq!((dw, dh), prepared_reference_dims(1040, 1040, 2).unwrap());
        assert_eq!((dw, dh), (1008, 1008));
        let mid_row = (dh as usize / 2) * dw as usize * 4;
        for px in down[mid_row..mid_row + dw as usize * 4].chunks_exact(4) {
            if px[3] > 0 {
                assert!(px[0] >= 250 && px[1] == 0 && px[2] == 0, "dark fringe in {px:?}");
            } else {
                assert_eq!(px, [0, 0, 0, 0]);
            }
        }
        assert!(prepare_single_reference_rgba(&[0u8; 4], 0, 1).is_err());
        assert!(prepare_multi_reference_rgba(&[0u8; 3], 1, 1).is_err());
    }
}
