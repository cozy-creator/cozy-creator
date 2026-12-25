//! Shared structured parameter inference, lenient JSON object unwrapping, and parameter
//! sanitization (`xs-291`).
//!
//! Single authority shared across:
//! - `crates/models/prompt-enhancer` (`_/prompt-enhancer/enhance` in `qwen4` and `official` modes),
//! - `crates/calcifer/src/enhance.rs`, `project/binder.rs`, `runs/mod.rs` (collecting user-unset
//!   inferable fields, validating enhancer replies, and applying them under strict user-set
//!   precedence), and
//! - `crates/calcifer/src/router.rs` (`cozy/auto` structured parameter sanitization and JSON
//!   unwrapping).

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::{
    calcifer::tool::{CatalogToolField, FieldType, ToolField},
    interface::{Callable, Field, Type},
    think::strip_think_blocks,
};

/// Wire-stable descriptor of one user-unset inferable input parameter forwarded to
/// `_/prompt-enhancer/enhance` (`xs-291`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InferableParamSpec {
    /// Canonical field name (top-level like `"aspect_ratio"`, `"duration_s"`, `"edit"`,
    /// or nested dotted path like `"edit_frame.preserve_interior"`).
    pub name: String,
    /// Simplified parameter kind: `"bool"`, `"int"`, `"float"`, `"str"`, `"choice"`,
    /// `"aspect_ratio"`, or `"seed"`.
    #[serde(rename = "type")]
    pub ty: String,
    /// Allowed discrete values for `"choice"` fields.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub choices: Vec<Value>,
    /// Optional inclusive lower bound for numeric fields (or exclusive when `min_exclusive` is true).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    /// Whether `min` is a strict lower bound (`>` rather than `>=`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub min_exclusive: bool,
    /// Optional inclusive upper bound for numeric fields (or exclusive when `max_exclusive` is true).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    /// Whether `max` is a strict upper bound (`<` rather than `<=`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub max_exclusive: bool,
    /// Optional minimum width/height ratio for `"aspect_ratio"` fields.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_ratio: Option<f64>,
    /// Optional maximum width/height ratio for `"aspect_ratio"` fields.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_ratio: Option<f64>,
    /// Optional explicit allowlist of aspect ratios (`extra.ratios.allowed`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_ratios: Vec<String>,
    /// Optional default value when unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<Value>,
}

impl InferableParamSpec {
    /// Build an [`InferableParamSpec`] from a declared `cozy.package/1` [`Field`].
    /// Returns `None` for non-scalar / media / prompt / structural field types.
    pub fn from_interface_field(name: &str, field: &Field) -> Option<Self> {
        let mut choices = Vec::new();
        let ty = match field.ty.plain() {
            Type::Bool => "bool",
            Type::Int => "int",
            Type::Float => "float",
            Type::Shape => "aspect_ratio",
            Type::Seed => "seed",
            Type::Str => "str",
            Type::Literal(vals) => {
                choices = vals.iter().filter(|v| !v.is_null()).cloned().collect();
                if choices.is_empty() {
                    return None;
                }
                "choice"
            }
            _ => return None,
        };

        let min = field
            .constraints
            .ge
            .or(field.constraints.gt)
            .or_else(|| field.extra.get("min").and_then(Value::as_f64));
        let min_exclusive = field.constraints.ge.is_none() && field.constraints.gt.is_some();
        let max = field
            .constraints
            .le
            .or(field.constraints.lt)
            .or_else(|| field.extra.get("max").and_then(Value::as_f64));
        let max_exclusive = field.constraints.le.is_none() && field.constraints.lt.is_some();
        let ratios = field.extra.get("ratios").and_then(Value::as_object);
        let min_ratio = ratios.and_then(|r| r.get("min")).and_then(Value::as_f64);
        let max_ratio = ratios.and_then(|r| r.get("max")).and_then(Value::as_f64);
        let allowed_ratios = ratios
            .and_then(|r| r.get("allowed"))
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        let default = field.default.as_ref().filter(|v| !v.is_null()).cloned();

        Some(Self {
            name: name.to_owned(),
            ty: ty.to_owned(),
            choices,
            min,
            min_exclusive,
            max,
            max_exclusive,
            min_ratio,
            max_ratio,
            allowed_ratios,
            default,
        })
    }

    /// Format a compact single-line structural specification for the Qwen-4 system addendum.
    pub fn format_prompt_line(&self) -> String {
        let mut meta = vec![self.ty.clone()];
        if !self.choices.is_empty() {
            let vals: Vec<String> = self
                .choices
                .iter()
                .map(|v| v.as_str().map_or_else(|| v.to_string(), str::to_owned))
                .collect();
            meta.push(format!("choices: {}", vals.join(" | ")));
        }
        match (self.min, self.max) {
            (Some(lo), Some(hi)) => {
                let lo_cmp = if self.min_exclusive { ">" } else { ">=" };
                let hi_cmp = if self.max_exclusive { "<" } else { "<=" };
                if !self.min_exclusive && !self.max_exclusive {
                    meta.push(format!("range {lo}..={hi}"));
                } else {
                    meta.push(format!("{lo_cmp}{lo} and {hi_cmp}{hi}"));
                }
            }
            (Some(lo), None) => {
                meta.push(format!("{}{lo}", if self.min_exclusive { ">" } else { ">=" }));
            }
            (None, Some(hi)) => {
                meta.push(format!("{}{hi}", if self.max_exclusive { "<" } else { "<=" }));
            }
            (None, None) => {}
        }
        if !self.allowed_ratios.is_empty() {
            meta.push(format!("allowed: {}", self.allowed_ratios.join(" | ")));
        } else if let (Some(lo), Some(hi)) = (self.min_ratio, self.max_ratio) {
            meta.push(format!("ratio {lo}..={hi}"));
        }
        if let Some(def) = &self.default {
            meta.push(format!("default={def}"));
        }
        format!("- {} ({})", self.name, meta.join(", "))
    }
}

/// Policy for numeric values falling outside declared `[min, max]` bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundsPolicy {
    /// Reject out-of-range values (`None`) — used for LLM-inferred parameters so hallucinations
    /// fall back cleanly to model defaults.
    Reject,
    /// Clamp out-of-range values to `[min, max]` and snap numeric choices — used when mapping
    /// `cozy/auto` inputs onto concrete tools with narrower bounds.
    Clamp,
}

/// Collect the set of field names explicitly set to a non-null value by the user before schema
/// defaults or normalization run. Includes dotted `"parent.child"` keys for non-null object
/// sub-fields (e.g. `"edit_frame.preserve_interior"`).
pub fn collect_explicit_fields(raw_inputs: &Map<String, Value>) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for (k, v) in raw_inputs {
        if v.is_null() {
            continue;
        }
        out.insert(k.clone());
        if let Value::Object(obj) = v {
            for (sub_k, sub_v) in obj {
                if !sub_v.is_null() {
                    out.insert(format!("{k}.{sub_k}"));
                }
            }
        }
    }
    out
}

/// Returns `true` if a raw `edit_frame` JSON object extends outside the normalized `[0, 1]`
/// source image rectangle (i.e. performs outpainting rather than a pure interior crop).
fn edit_frame_has_outpaint(obj: &Map<String, Value>) -> bool {
    const EPS: f64 = 1e-6;
    let (Some(x), Some(y), Some(w), Some(h)) = (
        obj.get("x").and_then(Value::as_f64).filter(|n| n.is_finite()),
        obj.get("y").and_then(Value::as_f64).filter(|n| n.is_finite()),
        obj.get("w").and_then(Value::as_f64).filter(|n| n.is_finite()),
        obj.get("h").and_then(Value::as_f64).filter(|n| n.is_finite()),
    ) else {
        return false;
    };
    w > 0.0 && h > 0.0 && (x < -EPS || y < -EPS || x + w > 1.0 + EPS || y + h > 1.0 + EPS)
}

/// Returns `true` when `param_key` (canonical top-level name, declared alias, or dotted
/// `"parent.child"`) is explicitly locked in `explicit_fields`.
pub fn is_param_locked(
    callable: &Callable,
    param_key: &str,
    explicit_fields: &BTreeSet<String>,
) -> bool {
    if explicit_fields.contains(param_key) {
        return true;
    }
    if let Some(field) = callable.field(param_key) {
        return field.aliases().any(|alias| explicit_fields.contains(alias));
    }
    false
}

/// Collect all declared `extra.inferable` parameters on `callable` that are NOT present in
/// `explicit_fields`.
///
/// - Top-level inferable fields are included only if neither their canonical name nor any declared
///   alias is in `explicit_fields`.
/// - `aspect_ratio` is never offered when an explicit `edit_frame` is present (so inferred aspect
///   ratios cannot override explicit `edit_frame` crop/outpaint geometry).
/// - Nested struct inferable sub-fields (such as `edit_frame.preserve_interior`) are included only
///   when the parent struct is already present as a JSON object in `raw_inputs` (and for
///   `edit_frame`, actually outpaints outside `[0, 1]`) and the sub-field is not in
///   `explicit_fields`.
pub fn collect_inferable_params(
    callable: &Callable,
    raw_inputs: &Map<String, Value>,
    explicit_fields: &BTreeSet<String>,
) -> Vec<InferableParamSpec> {
    let has_edit_frame = explicit_fields.contains("edit_frame")
        || raw_inputs.get("edit_frame").is_some_and(|v| !v.is_null());
    let mut out = Vec::new();
    for field in &callable.request.fields {
        if field.is_inferable() {
            if field.name == "aspect_ratio" && has_edit_frame {
                continue;
            }
            if !is_param_locked(callable, &field.name, explicit_fields)
                && let Some(spec) = InferableParamSpec::from_interface_field(&field.name, field)
            {
                out.push(spec);
            }
            continue;
        }
        if let Type::Struct(members) = field.ty.plain()
            && let Some(Value::Object(parent_obj)) = raw_inputs.get(&field.name)
        {
            if field.name == "edit_frame" && !edit_frame_has_outpaint(parent_obj) {
                continue;
            }
            for sub in &members.fields {
                if sub.is_inferable() {
                    let dotted = format!("{}.{}", field.name, sub.name);
                    let locked = explicit_fields.contains(&dotted)
                        || parent_obj.get(&sub.name).is_some_and(|v| !v.is_null());
                    if !locked
                        && let Some(spec) = InferableParamSpec::from_interface_field(&dotted, sub)
                    {
                        out.push(spec);
                    }
                }
            }
        }
    }
    out
}

/// Parse a `W:H` aspect ratio string and return its positive finite `W / H` ratio.
pub fn parse_aspect_ratio(raw: &str) -> Option<f64> {
    let trimmed = raw.trim();
    let (w_str, h_str) = trimmed.split_once(':')?;
    let w = w_str.trim().parse::<f64>().ok()?;
    let h = h_str.trim().parse::<f64>().ok()?;
    if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
        return None;
    }
    let ratio = w / h;
    ratio.is_finite().then_some(ratio)
}

/// Returns `true` when `raw` is a syntactically valid positive finite `W:H` aspect ratio.
pub fn is_valid_aspect_ratio(raw: &str) -> bool {
    parse_aspect_ratio(raw).is_some()
}

/// Strip a single outer markdown code fence (```` ```json ... ``` ```` or ```` ``` ... ``` ````).
pub fn strip_markdown_fence(text: &str) -> &str {
    let trimmed = text.trim();
    if let Some(after_open) = trimmed.strip_prefix("```") {
        let body = match after_open.find('\n') {
            Some(nl) => &after_open[nl + 1..],
            None => after_open,
        };
        body.trim().strip_suffix("```").map_or(body.trim(), str::trim)
    } else {
        trimmed
    }
}

/// Strip `<think>...</think>` blocks and optional outer markdown code fences, then leniently
/// extract a single top-level JSON object (direct parse first, else outermost `{...}` slice).
pub fn extract_json_object_lenient(raw: &str) -> Option<Map<String, Value>> {
    let no_think = strip_think_blocks(raw);
    let unfenced = strip_markdown_fence(&no_think);
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(unfenced) {
        return Some(map);
    }
    if let (Some(start), Some(end)) = (unfenced.find('{'), unfenced.rfind('}'))
        && end > start
        && let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&unfenced[start..=end])
    {
        return Some(map);
    }
    None
}

/// Scan `text` for valid JSON objects and return the last one that contains at least one
/// non-empty string field matching any key in `required_keys`.
pub fn extract_last_json_object_with_any_key(
    text: &str,
    required_keys: &[&str],
) -> Option<Map<String, Value>> {
    let mut best = None;
    for (idx, ch) in text.char_indices() {
        if ch != '{' {
            continue;
        }
        let mut de = serde_json::Deserializer::from_str(&text[idx..]).into_iter::<Value>();
        if let Some(Ok(Value::Object(map))) = de.next()
            && required_keys.iter().any(|&k| {
                map.get(k)
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.trim().is_empty())
            })
        {
            best = Some(map);
        }
    }
    best
}

/// Strictly validate and sanitize one LLM-inferred parameter value against `spec`, rejecting
/// out-of-range numbers, unknown choices, invalid aspect ratios, and wrong types (`None`).
pub fn sanitize_param_value(val: &Value, spec: &InferableParamSpec) -> Option<Value> {
    sanitize_param_value_with_policy(val, spec, BoundsPolicy::Reject, false)
}

/// Validate and sanitize one parameter value against `spec` under `policy`.
/// When `allow_open_choices` is `true` (used by `cozy/auto` preset choices), arbitrary values are
/// passed through for `"choice"` fields.
pub fn sanitize_param_value_with_policy(
    val: &Value,
    spec: &InferableParamSpec,
    policy: BoundsPolicy,
    allow_open_choices: bool,
) -> Option<Value> {
    if val.is_null() {
        return None;
    }
    match spec.ty.as_str() {
        "bool" => val.as_bool().map(Value::Bool),
        "int" => {
            let mut n = val.as_f64()?;
            if !n.is_finite() {
                return None;
            }
            if policy == BoundsPolicy::Reject && (n - n.round()).abs() > 1e-9 {
                return None;
            }
            match policy {
                BoundsPolicy::Reject => {
                    let below = spec
                        .min
                        .is_some_and(|lo| if spec.min_exclusive { n <= lo } else { n < lo });
                    let above = spec
                        .max
                        .is_some_and(|hi| if spec.max_exclusive { n >= hi } else { n > hi });
                    if below || above {
                        return None;
                    }
                }
                BoundsPolicy::Clamp => {
                    if let Some(lo) = spec.min {
                        n = n.max(lo);
                    }
                    if let Some(hi) = spec.max {
                        n = n.min(hi);
                    }
                }
            }
            let rounded = n.round();
            // `i64::MAX as f64` rounds up to 2^63 (9_223_372_036_854_775_808.0), so require strict `<`.
            if !rounded.is_finite()
                || rounded < (i64::MIN as f64)
                || rounded >= 9_223_372_036_854_775_808.0
            {
                return None;
            }
            Some(json!(rounded as i64))
        }
        "float" => {
            let mut n = val.as_f64()?;
            if !n.is_finite() {
                return None;
            }
            match policy {
                BoundsPolicy::Reject => {
                    let below = spec
                        .min
                        .is_some_and(|lo| if spec.min_exclusive { n <= lo } else { n < lo });
                    let above = spec
                        .max
                        .is_some_and(|hi| if spec.max_exclusive { n >= hi } else { n > hi });
                    if below || above {
                        return None;
                    }
                }
                BoundsPolicy::Clamp => {
                    if let Some(lo) = spec.min {
                        n = n.max(lo);
                    }
                    if let Some(hi) = spec.max {
                        n = n.min(hi);
                    }
                }
            }
            Some(json!(n))
        }
        "seed" => val.as_u64().map(|n| json!(n)),
        "aspect_ratio" => {
            let s = val.as_str()?.trim();
            let ratio = parse_aspect_ratio(s)?;
            if !spec.allowed_ratios.is_empty() {
                let matched = spec
                    .allowed_ratios
                    .iter()
                    .find(|allowed| allowed.trim() == s)?;
                return Some(Value::String(matched.trim().to_owned()));
            }
            if spec.min_ratio.is_some_and(|lo| ratio < lo)
                || spec.max_ratio.is_some_and(|hi| ratio > hi)
            {
                return None;
            }
            Some(Value::String(s.to_owned()))
        }
        "choice" => {
            if allow_open_choices {
                return Some(val.clone());
            }
            if spec.choices.is_empty() {
                return None;
            }
            if let Some(exact) = spec.choices.iter().find(|opt| *opt == val) {
                return Some(exact.clone());
            }
            if let Some(s) = val.as_str().map(str::trim)
                && let Some(matched) = spec
                    .choices
                    .iter()
                    .find(|opt| opt.as_str().is_some_and(|o| o.eq_ignore_ascii_case(s)))
            {
                return Some(matched.clone());
            }
            if policy == BoundsPolicy::Clamp {
                let val_num = val
                    .as_f64()
                    .or_else(|| val.as_str().and_then(|s| s.trim().parse::<f64>().ok()));
                if let Some(target) = val_num.filter(|n| n.is_finite()) {
                    let numeric_opts: Vec<(f64, &Value)> = spec
                        .choices
                        .iter()
                        .filter_map(|opt| {
                            let n = opt.as_f64().or_else(|| {
                                opt.as_str().and_then(|s| s.trim().parse::<f64>().ok())
                            })?;
                            n.is_finite().then_some((n, opt))
                        })
                        .collect();
                    if let Some((_, best)) = numeric_opts
                        .into_iter()
                        .min_by(|(a, _), (b, _)| (a - target).abs().total_cmp(&(b - target).abs()))
                    {
                        return Some(best.clone());
                    }
                }
            }
            None
        }
        "str" => val.as_str().map(|s| Value::String(s.to_owned())),
        _ => None,
    }
}

/// Sanitize a tool parameter for `cozy/auto` routing using [`CatalogToolField`] / [`ToolField`]
/// metadata (clamping numeric bounds and snapping numeric choices to match existing `cozy/auto`
/// semantics).
pub fn sanitize_tool_param_value(
    val: &Value,
    catalog_field: Option<&CatalogToolField>,
    full_field: Option<&ToolField>,
) -> Option<Value> {
    if val.is_null() {
        return None;
    }
    let field_ty = full_field
        .map(|f| f.ty)
        .or_else(|| catalog_field.map(|f| f.ty))?;
    let ty = match field_ty {
        FieldType::Toggle => "bool",
        FieldType::Number => {
            if full_field.is_some_and(|f| f.integer) {
                "int"
            } else {
                "float"
            }
        }
        FieldType::Seed => "seed",
        FieldType::Shape => "aspect_ratio",
        FieldType::Choice => "choice",
        FieldType::Words => "str",
        FieldType::Prompt
        | FieldType::Slot
        | FieldType::Timeline
        | FieldType::Group
        | FieldType::Mapping => return None,
    };
    let spec = InferableParamSpec {
        name: full_field
            .map(|f| f.field.clone())
            .or_else(|| catalog_field.map(|f| f.field.clone()))
            .unwrap_or_default(),
        ty: ty.to_owned(),
        choices: full_field
            .and_then(|f| f.options.clone())
            .unwrap_or_default(),
        min: full_field.and_then(|f| f.min),
        min_exclusive: false,
        max: full_field.and_then(|f| f.max),
        max_exclusive: false,
        min_ratio: None,
        max_ratio: None,
        allowed_ratios: Vec::new(),
        default: None,
    };
    let allow_open_choices = full_field.is_some_and(|f| f.presets)
        || full_field.and_then(|f| f.options.as_ref()).is_none();
    sanitize_param_value_with_policy(val, &spec, BoundsPolicy::Clamp, allow_open_choices)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_param_value_rejects_out_of_range_and_unknown_choices() {
        let dur_spec = InferableParamSpec {
            name: "duration_s".into(),
            ty: "float".into(),
            choices: vec![],
            min: Some(5.0),
            min_exclusive: false,
            max: Some(15.0),
            max_exclusive: false,
            min_ratio: None,
            max_ratio: None,
            allowed_ratios: vec![],
            default: Some(json!(5.0)),
        };
        assert_eq!(sanitize_param_value(&json!(10), &dur_spec), Some(json!(10.0)));
        assert_eq!(sanitize_param_value(&json!(5.0), &dur_spec), Some(json!(5.0)));
        assert_eq!(sanitize_param_value(&json!(15.0), &dur_spec), Some(json!(15.0)));
        assert_eq!(sanitize_param_value(&json!(4.9), &dur_spec), None);
        assert_eq!(sanitize_param_value(&json!(15.1), &dur_spec), None);
        assert_eq!(sanitize_param_value(&json!(999), &dur_spec), None);
        assert_eq!(sanitize_param_value(&json!("10"), &dur_spec), None);

        // Strict exclusive bounds (`gt` / `lt`) reject boundary equality.
        let strict_gt_spec = InferableParamSpec {
            min: Some(0.0),
            min_exclusive: true,
            max: Some(16.0),
            max_exclusive: true,
            ..dur_spec.clone()
        };
        assert_eq!(sanitize_param_value(&json!(0.0), &strict_gt_spec), None);
        assert_eq!(sanitize_param_value(&json!(16.0), &strict_gt_spec), None);
        assert_eq!(sanitize_param_value(&json!(4.0), &strict_gt_spec), Some(json!(4.0)));

        // Out-of-i64-range float rejected on `"int"` instead of saturating.
        let int_spec = InferableParamSpec {
            name: "count".into(),
            ty: "int".into(),
            choices: vec![],
            min: None,
            min_exclusive: false,
            max: None,
            max_exclusive: false,
            min_ratio: None,
            max_ratio: None,
            allowed_ratios: vec![],
            default: None,
        };
        assert_eq!(sanitize_param_value(&json!(1e30), &int_spec), None);
        assert_eq!(sanitize_param_value(&json!(-1e30), &int_spec), None);
        assert_eq!(sanitize_param_value(&json!(42), &int_spec), Some(json!(42)));

        let edit_spec = InferableParamSpec {
            name: "edit".into(),
            ty: "choice".into(),
            choices: vec![
                json!("character_swap"),
                json!("head_swap"),
                json!("motion_transfer"),
                json!("style_transfer"),
                json!("vfx_edit"),
            ],
            min: None,
            min_exclusive: false,
            max: None,
            max_exclusive: false,
            min_ratio: None,
            max_ratio: None,
            allowed_ratios: vec![],
            default: Some(json!("vfx_edit")),
        };
        assert_eq!(
            sanitize_param_value(&json!("character_swap"), &edit_spec),
            Some(json!("character_swap"))
        );
        assert_eq!(
            sanitize_param_value(&json!("STYLE_TRANSFER"), &edit_spec),
            Some(json!("style_transfer"))
        );
        assert_eq!(sanitize_param_value(&json!("invented_mode"), &edit_spec), None);
        assert_eq!(sanitize_param_value(&json!(42), &edit_spec), None);

        // Closed `"choice"` with empty choices must reject arbitrary values.
        let empty_choice_spec = InferableParamSpec {
            choices: vec![],
            ..edit_spec.clone()
        };
        assert_eq!(sanitize_param_value(&json!("anything"), &empty_choice_spec), None);

        let ar_spec = InferableParamSpec {
            name: "aspect_ratio".into(),
            ty: "aspect_ratio".into(),
            choices: vec![],
            min: None,
            min_exclusive: false,
            max: None,
            max_exclusive: false,
            min_ratio: Some(0.0625),
            max_ratio: Some(16.0),
            allowed_ratios: vec![],
            default: None,
        };
        assert_eq!(sanitize_param_value(&json!("16:9"), &ar_spec), Some(json!("16:9")));
        assert_eq!(sanitize_param_value(&json!("NaN:1"), &ar_spec), None);
        assert_eq!(sanitize_param_value(&json!("inf:2"), &ar_spec), None);
        assert_eq!(sanitize_param_value(&json!("0:9"), &ar_spec), None);
        assert_eq!(sanitize_param_value(&json!("100:1"), &ar_spec), None);
        assert_eq!(sanitize_param_value(&json!("wide"), &ar_spec), None);

        // Explicit `allowed_ratios` enforces allowlist membership.
        let allowed_ar_spec = InferableParamSpec {
            allowed_ratios: vec!["1:1".into(), "16:9".into(), "9:16".into()],
            ..ar_spec.clone()
        };
        assert_eq!(sanitize_param_value(&json!("16:9"), &allowed_ar_spec), Some(json!("16:9")));
        assert_eq!(sanitize_param_value(&json!("4:3"), &allowed_ar_spec), None);

        let bool_spec = InferableParamSpec {
            name: "edit_frame.preserve_interior".into(),
            ty: "bool".into(),
            choices: vec![],
            min: None,
            min_exclusive: false,
            max: None,
            max_exclusive: false,
            min_ratio: None,
            max_ratio: None,
            allowed_ratios: vec![],
            default: Some(json!(false)),
        };
        assert_eq!(sanitize_param_value(&json!(true), &bool_spec), Some(json!(true)));
        assert_eq!(sanitize_param_value(&json!(false), &bool_spec), Some(json!(false)));
        assert_eq!(sanitize_param_value(&json!("true"), &bool_spec), None);
    }

    #[test]
    fn extract_json_object_lenient_handles_think_fences_prose_and_rejects_plain_text() {
        let fenced = "<think>planning</think>\n```json\n{\"prompt\":\"A sunset\",\"params\":{\"aspect_ratio\":\"16:9\"}}\n```";
        let obj = extract_json_object_lenient(fenced).expect("fenced JSON parses");
        assert_eq!(obj["prompt"], json!("A sunset"));
        assert_eq!(obj["params"]["aspect_ratio"], json!("16:9"));

        let prose = "Sure! {\"prompt\":\"A sunset\",\"params\":{}}";
        let obj2 = extract_json_object_lenient(prose).expect("prose-wrapped JSON parses");
        assert_eq!(obj2["prompt"], json!("A sunset"));

        assert!(extract_json_object_lenient("Just a plain enhanced prompt with no JSON.").is_none());
        assert!(extract_json_object_lenient("{\"prompt\":\"truncated\",\"params\":{\"a\":1}").is_none());
    }

    #[test]
    fn collect_inferable_params_respects_explicit_fields_aliases_and_outpaint_frame() {
        let qwen = crate::builtins::find("qwen-image-2").expect("qwen-image-2");
        let qwen_iface = qwen.interface();
        let qwen_image = qwen_iface
            .callables
            .iter()
            .find(|c| c.name == "image")
            .unwrap();

        // 1. Neither aspect_ratio nor edit_frame set -> only aspect_ratio is inferable.
        let raw_plain = Map::from_iter([("prompt".into(), json!("wide panoramic sunset"))]);
        let explicit_plain = collect_explicit_fields(&raw_plain);
        let specs = collect_inferable_params(qwen_image, &raw_plain, &explicit_plain);
        let names: Vec<&str> = specs.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, vec!["aspect_ratio"]);

        // 2. User locked aspect_ratio="1:1" -> aspect_ratio is NOT offered.
        let raw_locked = Map::from_iter([
            ("prompt".into(), json!("wide panoramic sunset")),
            ("aspect_ratio".into(), json!("1:1")),
        ]);
        let explicit_locked = collect_explicit_fields(&raw_locked);
        let specs_locked = collect_inferable_params(qwen_image, &raw_locked, &explicit_locked);
        assert!(specs_locked.is_empty());

        // 3. Outpainting edit_frame without explicit aspect_ratio or preserve_interior:
        //    must offer ONLY `edit_frame.preserve_interior` (NOT `aspect_ratio`, because
        //    `edit_frame` owns the explicit framing geometry).
        let raw_outpaint = Map::from_iter([
            ("prompt".into(), json!("extend the sky")),
            (
                "edit_frame".into(),
                json!({"x": -0.25, "y": 0.0, "w": 1.5, "h": 1.0}),
            ),
        ]);
        let explicit_outpaint = collect_explicit_fields(&raw_outpaint);
        let specs_outpaint =
            collect_inferable_params(qwen_image, &raw_outpaint, &explicit_outpaint);
        let names_outpaint: Vec<&str> = specs_outpaint.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names_outpaint, vec!["edit_frame.preserve_interior"]);

        // 4. Outpainting edit_frame WITH explicit preserve_interior: false -> user-locked!
        let raw_locked_pi = Map::from_iter([
            ("prompt".into(), json!("extend the sky")),
            (
                "edit_frame".into(),
                json!({"x": -0.25, "y": 0.0, "w": 1.5, "h": 1.0, "preserve_interior": false}),
            ),
        ]);
        let explicit_locked_pi = collect_explicit_fields(&raw_locked_pi);
        assert!(explicit_locked_pi.contains("edit_frame.preserve_interior"));
        assert!(
            collect_inferable_params(qwen_image, &raw_locked_pi, &explicit_locked_pi).is_empty()
        );

        // 5. Pure crop edit_frame (no outpaint) -> suppresses BOTH `aspect_ratio` and `preserve_interior`.
        let raw_crop = Map::from_iter([
            ("prompt".into(), json!("zoom in")),
            (
                "edit_frame".into(),
                json!({"x": 0.1, "y": 0.1, "w": 0.5, "h": 0.5}),
            ),
        ]);
        let explicit_crop = collect_explicit_fields(&raw_crop);
        assert!(collect_inferable_params(qwen_image, &raw_crop, &explicit_crop).is_empty());

        // 6. MiniMax H3 generate & edit: `hear_source_audio` + `generate_audio` + `duration_s` / `edit`
        //    inferable, duration alias locks duration_s.
        let h3 = crate::builtins::find("minimax-h3").expect("minimax-h3");
        let h3_iface = h3.interface();
        let h3_gen = h3_iface
            .callables
            .iter()
            .find(|c| c.name == "generate")
            .unwrap();
        let raw_h3_unset = Map::from_iter([("prompt".into(), json!("a 10 second sunset"))]);
        let specs_h3 = collect_inferable_params(
            h3_gen,
            &raw_h3_unset,
            &collect_explicit_fields(&raw_h3_unset),
        );
        assert_eq!(
            specs_h3.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(),
            vec!["duration_s", "hear_source_audio", "generate_audio"]
        );
        let raw_h3_alias = Map::from_iter([
            ("prompt".into(), json!("a 10 second sunset")),
            ("duration".into(), json!(5.0)),
            ("hear_source_audio".into(), json!(false)),
            ("generate_audio".into(), json!(false)),
        ]);
        assert!(
            collect_inferable_params(
                h3_gen,
                &raw_h3_alias,
                &collect_explicit_fields(&raw_h3_alias),
            )
            .is_empty()
        );

        let h3_edit = h3_iface
            .callables
            .iter()
            .find(|c| c.name == "edit")
            .unwrap();
        let raw_h3_edit = Map::from_iter([("prompt".into(), json!("keep original audio"))]);
        let specs_h3_edit = collect_inferable_params(
            h3_edit,
            &raw_h3_edit,
            &collect_explicit_fields(&raw_h3_edit),
        );
        assert_eq!(
            specs_h3_edit.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(),
            vec!["edit", "hear_source_audio", "generate_audio"]
        );
        let raw_h3_edit_locked = Map::from_iter([
            ("prompt".into(), json!("keep original audio")),
            ("hear_source_audio".into(), json!(false)),
            ("generate_audio".into(), json!(false)),
        ]);
        let specs_h3_edit_locked = collect_inferable_params(
            h3_edit,
            &raw_h3_edit_locked,
            &collect_explicit_fields(&raw_h3_edit_locked),
        );
        assert_eq!(
            specs_h3_edit_locked
                .iter()
                .map(|s| s.name.as_str())
                .collect::<Vec<_>>(),
            vec!["edit"]
        );
        let raw_h3_edit_partial = Map::from_iter([
            ("prompt".into(), json!("keep original audio")),
            ("generate_audio".into(), json!(false)),
        ]);
        let specs_h3_edit_partial = collect_inferable_params(
            h3_edit,
            &raw_h3_edit_partial,
            &collect_explicit_fields(&raw_h3_edit_partial),
        );
        assert_eq!(
            specs_h3_edit_partial
                .iter()
                .map(|s| s.name.as_str())
                .collect::<Vec<_>>(),
            vec!["edit", "hear_source_audio"]
        );
    }
}
