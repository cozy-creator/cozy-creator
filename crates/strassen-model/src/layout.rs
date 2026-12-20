//! Unified normalized box/region layout parser, validator, and canonical JSON serializer.
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use crate::error::{ModelError, Result};

/// Canonical 0..=1000 layout canvas scale (shared by FLUX.3 Klein & region-conditioned models).
pub const LAYOUT_CANVAS_SCALE: i32 = 1000;

/// Normalized `[x0, y0, x1, y1]` region in `[0.0, 1.0]` with optional `label` and `prompt`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NormalizedBox {
    pub x0: f64, pub y0: f64, pub x1: f64, pub y1: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub prompt: Option<String>,
}

fn inv(msg: impl Into<String>) -> ModelError { ModelError::InvalidInput(msg.into()) }
fn clean_opt(raw: Option<String>, field: &str) -> Result<Option<String>> {
    match raw { None => Ok(None), Some(s) if s.trim().is_empty() => Err(inv(format!("empty `{field}`"))), Some(s) => Ok(Some(s.trim().to_owned())) }
}
fn json_coords_4(v: &Value, field: &str) -> Result<[f64; 4]> {
    let arr = v.as_array().filter(|a| a.len() == 4).ok_or_else(|| inv(format!("`{field}` must be 4 numbers")))?;
    let mut out = [0.0; 4];
    for (i, item) in arr.iter().enumerate() { out[i] = item.as_f64().filter(|_| !item.is_boolean()).ok_or_else(|| inv(format!("`{field}[{i}]` non-numeric")))?; }
    Ok(out)
}

impl NormalizedBox {
    pub fn from_unit(coords: [f64; 4], label: Option<String>, prompt: Option<String>) -> Result<Self> {
        if coords.iter().any(|v| !v.is_finite() || !(0.0..=1.0).contains(v)) { return Err(inv(format!("box coords {coords:?} outside [0,1]"))); }
        let ((x0, x1), (y0, y1)) = (if coords[0] <= coords[2] { (coords[0], coords[2]) } else { (coords[2], coords[0]) }, if coords[1] <= coords[3] { (coords[1], coords[3]) } else { (coords[3], coords[1]) });
        let b = Self { x0, y0, x1, y1, label: clean_opt(label, "label")?, prompt: clean_opt(prompt, "prompt")? };
        b.validate()?;
        Ok(b)
    }
    pub fn from_canvas_1000(coords: [f64; 4], label: Option<String>, prompt: Option<String>) -> Result<Self> {
        let s = f64::from(LAYOUT_CANVAS_SCALE);
        if coords.iter().any(|v| !v.is_finite() || !(0.0..=s).contains(v)) { return Err(inv(format!("box coords outside [0,{LAYOUT_CANVAS_SCALE}]"))); }
        Self::from_unit(coords.map(|v| v / s), label, prompt)
    }
    pub fn from_xyxy_auto(coords: [f64; 4], label: Option<String>, prompt: Option<String>) -> Result<Self> {
        if coords.iter().any(|v| !v.is_finite() || *v < 0.0) { return Err(inv("box coords must be finite >= 0")); }
        if coords.into_iter().fold(0.0_f64, f64::max) <= 1.0 { Self::from_unit(coords, label, prompt) } else { Self::from_canvas_1000(coords, label, prompt) }
    }
    pub fn from_json(value: &Value) -> Result<Self> {
        if value.is_array() { return Self::from_xyxy_auto(json_coords_4(value, "box")?, None, None); }
        let obj = value.as_object().ok_or_else(|| inv("layout box must be JSON object or array"))?;
        let coords = match obj.get("box").or_else(|| obj.get("bbox")) {
            Some(b) => json_coords_4(b, "box")?,
            None => { let n = |k| obj.get(k).filter(|v| !v.is_boolean()).and_then(Value::as_f64).ok_or_else(|| inv(format!("invalid `{k}`"))); [n("x0")?, n("y0")?, n("x1")?, n("y1")?] }
        };
        let opt = |keys: &[&str]| -> Result<Option<String>> {
            for &k in keys { if let Some(v) = obj.get(k) && !v.is_null() { return v.as_str().map(|s| Some(s.to_owned())).ok_or_else(|| inv(format!("`{k}` must be string"))); } }
            Ok(None)
        };
        Self::from_xyxy_auto(coords, opt(&["label", "id", "text"])?, opt(&["prompt", "desc"])?)
    }
    pub fn parse_list_json(value: &Value) -> Result<Vec<Self>> { value.as_array().ok_or_else(|| inv("regions must be JSON array"))?.iter().map(Self::from_json).collect() }
    pub fn validate(&self) -> Result<()> {
        let coords = [self.x0, self.y0, self.x1, self.y1];
        if coords.iter().any(|v| !v.is_finite() || !(0.0..=1.0).contains(v)) || self.x1 <= self.x0 || self.y1 <= self.y0 { return Err(inv(format!("invalid box {coords:?}"))); }
        let [gx0, gy0, gx1, gy1] = self.to_canvas_xyxy();
        if gx1 <= gx0 || gy1 <= gy0 { return Err(inv("box collapses on 0..=1000 grid")); }
        Ok(())
    }
    #[inline] pub fn to_canvas_xyxy(&self) -> [i32; 4] { let q = |v: f64| (v.clamp(0.0, 1.0) * f64::from(LAYOUT_CANVAS_SCALE)).round_ties_even() as i32; [q(self.x0), q(self.y0), q(self.x1), q(self.y1)] }
    #[inline] pub fn to_canvas_yxyx(&self) -> [i32; 4] { let [x0, y0, x1, y1] = self.to_canvas_xyxy(); [y0, x0, y1, x1] }
    pub fn area(&self) -> f64 { (self.x1 - self.x0).max(0.0) * (self.y1 - self.y0).max(0.0) }
    pub fn intersection_area(&self, o: &Self) -> f64 { (self.x1.min(o.x1) - self.x0.max(o.x0)).max(0.0) * (self.y1.min(o.y1) - self.y0.max(o.y0)).max(0.0) }
    pub fn iou(&self, o: &Self) -> f64 { let i = self.intersection_area(o); let u = self.area() + o.area() - i; if u > 0.0 { i / u } else { 0.0 } }
    pub fn overlaps(&self, o: &Self) -> bool { self.intersection_area(o) > 0.0 }
    pub fn to_canonical_json(&self) -> Value {
        let ([x0, y0, x1, y1], mut m) = (self.to_canvas_xyxy(), Map::new());
        if let Some(ref l) = self.label { m.insert("label".into(), Value::String(l.clone())); }
        if let Some(ref p) = self.prompt { m.insert("prompt".into(), Value::String(p.clone())); }
        for (k, v) in [("x0", x0), ("x1", x1), ("y0", y0), ("y1", y1)] { m.insert(k.into(), Value::from(v)); }
        Value::Object(m)
    }
    pub fn to_canonical_json_string(&self) -> String { serde_json::to_string(&self.to_canonical_json()).unwrap_or_else(|_| "{}".into()) }
}

/// Validate bounds on every box and optionally enforce a pairwise maximum IoU overlap threshold.
pub fn validate_boxes(boxes: &[NormalizedBox], max_iou: Option<f64>) -> Result<()> {
    for b in boxes { b.validate()?; }
    if let Some(limit) = max_iou {
        if !limit.is_finite() || !(0.0..=1.0).contains(&limit) { return Err(inv(format!("invalid max_iou {limit}"))); }
        for i in 0..boxes.len() { for j in (i + 1)..boxes.len() { if boxes[i].iou(&boxes[j]) > limit { return Err(inv(format!("boxes[{i}] and boxes[{j}] IoU > {limit}"))); } } }
    }
    Ok(())
}

/// Split a caption and trailing JSON layout-row list from the last valid `[` suffix.
pub fn split_layout_table(text: &str) -> (String, Option<Vec<Value>>) {
    for (idx, ch) in text.char_indices().rev() {
        if ch == '[' && let Ok(Value::Array(rows)) = serde_json::from_str::<Value>(&text[idx..]) { return (text[..idx].trim_end().to_owned(), Some(rows)); }
    }
    (text.trim().to_owned(), None)
}

/// Format a layout caption `<caption_trimmed> <json_rows>`.
pub fn with_layout_table(caption: &str, rows: &[Map<String, Value>]) -> String { format!("{} {}", caption.trim_end(), serde_json::to_string(rows).unwrap_or_else(|_| "[]".into())) }

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn normalized_box_parses_validates_overlaps_and_serializes_canonically() {
        let a = NormalizedBox::from_json(&json!({"box": [0.5, 0.1, 0.1, 0.4], "label": "hero", "prompt": "a red fox"})).unwrap();
        assert_eq!((a.to_canvas_xyxy(), a.to_canvas_yxyx()), ([100, 100, 500, 400], [100, 100, 400, 500]));
        let b = NormalizedBox::from_json(&json!({"x0": 500, "y0": 400, "x1": 900, "y1": 800, "label": "sign"})).unwrap();
        assert!(!a.overlaps(&b) && validate_boxes(&[a.clone(), b], Some(0.0)).is_ok());
        let c = NormalizedBox::from_canvas_1000([200.0, 150.0, 500.0, 400.0], None, Some("overlap".into())).unwrap();
        assert!(a.overlaps(&c) && validate_boxes(&[a.clone(), c], Some(0.25)).is_err());
        let canon = a.to_canonical_json_string();
        assert_eq!(NormalizedBox::from_json(&serde_json::from_str(&canon).unwrap()).unwrap(), a);
        assert!(NormalizedBox::from_json(&json!([0.0, 0.0, 0.0, 1.0])).is_err() && NormalizedBox::from_json(&json!([0.0, 0.0, 1001.0, 100.0])).is_err() && NormalizedBox::from_json(&json!({"box": [true, 0, 10, 10]})).is_err());
        assert_eq!(NormalizedBox::parse_list_json(&json!([[0, 0, 500, 500], [0.5, 0.5, 1.0, 1.0]])).unwrap().len(), 2);
        let (cap, rows) = split_layout_table(&with_layout_table("Scene", &[a.to_canonical_json().as_object().unwrap().clone()]));
        assert_eq!((cap.as_str(), rows.unwrap().len()), ("Scene", 1));
    }
}
