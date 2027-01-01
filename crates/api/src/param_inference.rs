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
    /// Canonical field name, such as `"aspect_ratio"`.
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
    /// Optional base upper bound prior to conditional tightening (`extra.max_when`).
    /// When a conditional cap tightens `max` below `clamp_from_max`, values in
    /// `(max, clamp_from_max]` clamp down to `max` instead of falling back to the default,
    /// while values above `clamp_from_max` are still rejected as hallucinations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clamp_from_max: Option<f64>,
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
    /// Of [`KEEP_SIZE`]: the pictures whose size the model can keep.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keeps: Option<Keeps>,
}

/// The field that has a model keep an edited picture's size, to the pixel (cl-1806).
pub const KEEP_SIZE: &str = "keep_size";

/// The largest picture whose size a model can keep.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Keeps {
    pub megapixels: f64,
    /// Its longest side, in pixels.
    pub side: u32,
    /// Its long side to its short one. None: any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ratio: Option<f64>,
}

impl Keeps {
    pub fn holds(&self, (width, height): (u32, u32)) -> bool {
        let (long, short) = (width.max(height), width.min(height));
        let megapixels = f64::from(width) * f64::from(height) / f64::from(1u32 << 20);
        megapixels <= self.megapixels && long <= self.side && self.ratio.is_none_or(|most| f64::from(long) / f64::from(short) <= most)
    }
}

/// The values of a choice that its author offers to nobody: neither the page nor Qwen4 has them to choose from, and whoever sets one gets it.
pub(crate) fn unoffered(field: &Field) -> &[Value] {
    field.extra.get("unoffered").and_then(Value::as_array).map_or(&[], Vec::as_slice)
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
                choices = vals.iter().filter(|v| !v.is_null() && !unoffered(field).contains(v)).cloned().collect();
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
            clamp_from_max: None,
            min_ratio,
            max_ratio,
            allowed_ratios,
            default,
            keeps: field.extra.get("keeps").and_then(|keeps| serde_json::from_value(keeps.clone()).ok()),
        })
    }

    /// Build an [`InferableParamSpec`] from a declared `cozy.package/1` [`Field`], applying any
    /// active conditional upper bounds (`extra.max_when`) evaluated against `raw_inputs` (falling
    /// back to sibling field defaults).
    pub fn from_interface_field_for_inputs(
        callable: &Callable,
        name: &str,
        field: &Field,
        raw_inputs: &Map<String, Value>,
    ) -> Option<Self> {
        let mut spec = Self::from_interface_field(name, field)?;
        let base_max = spec.max;
        let base_max_exclusive = spec.max_exclusive;
        for rule in field.max_when() {
            if !rule.max.is_finite() {
                continue;
            }
            let peer_val = peer_field_value(callable, raw_inputs, &rule.when.field);
            if rule.when.holds(peer_val) {
                let tightens = spec
                    .max
                    .is_none_or(|hi| rule.max < hi || (rule.max == hi && spec.max_exclusive));
                if tightens {
                    spec.max = Some(rule.max);
                    spec.max_exclusive = false;
                }
            }
        }
        if let (Some(base), Some(tight)) = (base_max, spec.max)
            && tight < base
            && !base_max_exclusive
        {
            spec.clamp_from_max = Some(base);
        }
        Some(spec)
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
/// defaults or normalization run.
pub fn collect_explicit_fields(raw_inputs: &Map<String, Value>) -> BTreeSet<String> {
    raw_inputs.iter().filter(|(_, v)| !v.is_null()).map(|(k, _)| k.clone()).collect()
}

/// Returns `true` when `param_key` (its name or a declared alias) is explicitly locked in
/// `explicit_fields`.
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

/// Whether a rewrite that chose `names` may still be sent: each may be chosen, and nobody has set it since. Else its words
/// may fit settings that don't go out. No words are written for a size, so one that's set by hand since changes nothing about them.
pub fn still_fits<'a>(callable: &Callable, names: impl IntoIterator<Item = &'a String>, explicit_fields: &BTreeSet<String>) -> bool {
    names.into_iter().all(|name| {
        let told = !["megapixels", KEEP_SIZE].contains(&name.as_str());
        callable.field(name).is_some_and(Field::is_expandable) && !(told && is_param_locked(callable, name, explicit_fields))
    })
}

/// Whether a person has set the shape, the size or the frame by hand, so that an edit doesn't keep its original's size though its words ask for it.
pub fn sized_by_hand(callable: &Callable, explicit_fields: &BTreeSet<String>) -> bool {
    ["aspect_ratio", "megapixels", "edit_frame", "first_frame"].iter().any(|name| is_param_locked(callable, name, explicit_fields))
}

fn peer_field_value<'a>(
    callable: &'a Callable,
    raw_inputs: &'a Map<String, Value>,
    field_name: &str,
) -> &'a Value {
    let peer = callable.field(field_name);
    raw_inputs
        .get(field_name)
        .filter(|v| !v.is_null())
        .or_else(|| {
            peer.and_then(|p| {
                p.aliases()
                    .find_map(|alias| raw_inputs.get(alias).filter(|v| !v.is_null()))
            })
        })
        .or_else(|| peer.and_then(|p| p.default.as_ref()))
        .unwrap_or(&Value::Null)
}

/// Collect all declared `extra.inferable` parameters on `callable` that are NOT present in
/// `explicit_fields` and whose applicability guards hold.
///
/// - A field is included only if neither its canonical name nor any declared alias is in
///   `explicit_fields`.
/// - A field with a declared `When` predicate (`extra.when`) is included only when that predicate
///   holds against `raw_inputs` (falling back to the referenced peer field's declared default).
/// - `aspect_ratio` is never offered when an explicit `edit_frame` or `first_frame` is present
///   (so inferred aspect ratios cannot override explicit frame/crop/outpaint geometry).
/// - `keep_size` isn't either, nor where a person has set the shape or the megapixels.
/// - A member of a struct never is: a saved box leaves out what its person unticked, such as
///   `edit_frame.preserve_interior`.
pub fn collect_inferable_params(
    callable: &Callable,
    raw_inputs: &Map<String, Value>,
    explicit_fields: &BTreeSet<String>,
) -> Vec<InferableParamSpec> {
    let has_edit_frame = explicit_fields.contains("edit_frame")
        || raw_inputs.get("edit_frame").is_some_and(|v| !v.is_null());
    let has_first_frame = explicit_fields.contains("first_frame")
        || raw_inputs.get("first_frame").is_some_and(|v| !v.is_null());
    let framed = has_edit_frame || has_first_frame;
    let sized = framed || sized_by_hand(callable, explicit_fields);
    let mut out = Vec::new();
    for field in &callable.request.fields {
        if !field.is_inferable()
            || (field.name == "aspect_ratio" && framed)
            || (field.name == KEEP_SIZE && sized)
            || is_param_locked(callable, &field.name, explicit_fields)
        {
            continue;
        }
        if let Some(when) = field.when() {
            let peer = callable.field(&when.field);
            let peer_val = raw_inputs
                .get(&when.field)
                .filter(|v| !v.is_null())
                .or_else(|| {
                    peer.and_then(|p| {
                        p.aliases()
                            .find_map(|alias| raw_inputs.get(alias).filter(|v| !v.is_null()))
                    })
                })
                .or_else(|| peer.and_then(|p| p.default.as_ref()))
                .unwrap_or(&Value::Null);
            if !when.holds(peer_val) {
                continue;
            }
        }
        out.extend(InferableParamSpec::from_interface_field_for_inputs(
            callable,
            &field.name,
            field,
            raw_inputs,
        ));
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
                    if below {
                        return None;
                    }
                    if let Some(hi) = spec.max {
                        let above = if spec.max_exclusive { n >= hi } else { n > hi };
                        if above {
                            if !spec.max_exclusive
                                && spec.clamp_from_max.is_some_and(|base| n <= base)
                            {
                                n = hi;
                            } else {
                                return None;
                            }
                        }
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
                    if below {
                        return None;
                    }
                    if let Some(hi) = spec.max {
                        let above = if spec.max_exclusive { n >= hi } else { n > hi };
                        if above {
                            if !spec.max_exclusive
                                && spec.clamp_from_max.is_some_and(|base| n <= base)
                            {
                                n = hi;
                            } else {
                                return None;
                            }
                        }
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
        clamp_from_max: None,
        min_ratio: None,
        max_ratio: None,
        allowed_ratios: Vec::new(),
        default: None,
        keeps: None,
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
            clamp_from_max: None,
            min_ratio: None,
            max_ratio: None,
            allowed_ratios: vec![],
            default: Some(json!(5.0)),
            keeps: None,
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
            clamp_from_max: None,
            min_ratio: None,
            max_ratio: None,
            allowed_ratios: vec![],
            default: None,
            keeps: None,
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
            clamp_from_max: None,
            min_ratio: None,
            max_ratio: None,
            allowed_ratios: vec![],
            default: Some(json!("vfx_edit")),
            keeps: None,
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
            clamp_from_max: None,
            min_ratio: Some(0.0625),
            max_ratio: Some(16.0),
            allowed_ratios: vec![],
            default: None,
            keeps: None,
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
            name: "turbo".into(),
            ty: "bool".into(),
            choices: vec![],
            min: None,
            min_exclusive: false,
            max: None,
            max_exclusive: false,
            clamp_from_max: None,
            min_ratio: None,
            max_ratio: None,
            allowed_ratios: vec![],
            default: Some(json!(false)),
            keeps: None,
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

    fn offered(callable: &Callable, raw: Value) -> Vec<String> {
        let raw = raw.as_object().unwrap();
        collect_inferable_params(callable, raw, &collect_explicit_fields(raw)).into_iter().map(|spec| spec.name).collect()
    }

    #[test]
    fn only_marked_fields_a_person_left_unset_are_inferred() {
        let marked = |package: &str, function: &str, names: &[&str]| {
            let callables = crate::builtins::find(package).unwrap().interface().callables;
            let mut callable = callables.into_iter().find(|c| c.name == function).unwrap();
            for field in callable.request.fields.iter_mut().filter(|field| names.contains(&field.name.as_str())) {
                field.extra.insert("inferable".into(), json!(true));
            }
            callable
        };
        // Every image model's size and shape are read from the words. One set by hand leaves no original's size to keep.
        for (package, function) in [("qwen-image-2", "image"), ("flux.3-klein", "image"), ("ideogram-4-6", "image"), ("minimax-h3-image", "generate"), ("p-h3-image", "generate")] {
            let image = marked(package, function, &[]);
            assert_eq!(offered(&image, json!({"prompt": "wide panoramic sunset"})), ["aspect_ratio", "megapixels", "keep_size"], "{package}");
            assert_eq!(offered(&image, json!({"prompt": "wide panoramic sunset", "aspect_ratio": "1:1"})), ["megapixels"]);
            assert_eq!(offered(&image, json!({"prompt": "wide panoramic sunset", "megapixels": 2})), ["aspect_ratio"]);
            // An `edit_frame` says the shape itself.
            assert_eq!(offered(&image, json!({"prompt": "zoom in", "edit_frame": {"x": 0.1, "y": 0.1, "w": 0.5, "h": 0.5}})), ["megapixels"]);
        }

        // What the words ask for is held to the most a model makes. A call that names more isn't refused.
        for (package, most) in [("flux.3-klein", 4.0), ("ideogram-4-6", 16.0)] {
            let generate = marked(package, "generate", &[]);
            let spec = collect_inferable_params(&generate, &Map::new(), &BTreeSet::new()).into_iter().find(|spec| spec.name == "megapixels").unwrap();
            assert_eq!((spec.max, generate.field("megapixels").unwrap().constraints.le), (Some(most), None), "{package}");
        }

        // Built-in MiniMax-H3 `generate` marks hidden inferable params, gating `carried_frames` on `pickup`.
        let generate = marked("minimax-h3", "generate", &["aspect_ratio"]);
        assert_eq!(
            offered(&generate, json!({"prompt": "a sunset"})),
            ["duration_s", "aspect_ratio", "hear_source_audio", "generate_audio"]
        );
        // `first_frame` locks out inferred `aspect_ratio`.
        assert_eq!(
            offered(&generate, json!({"prompt": "a sunset", "first_frame": "sha256:aa"})),
            ["duration_s", "hear_source_audio", "generate_audio"]
        );
        // `duration` is another name of `duration_s`.
        assert_eq!(
            offered(&generate, json!({"prompt": "a sunset", "duration": 5.0})),
            ["aspect_ratio", "hear_source_audio", "generate_audio"]
        );
        // `carried_frames` is offered only when `pickup` is present (`When("pickup")`).
        assert_eq!(
            offered(
                &generate,
                json!({"prompt": "continue", "pickup": {"take": "sha256:aa", "out_frame": 22}})
            ),
            ["duration_s", "aspect_ratio", "hear_source_audio", "generate_audio", "carried_frames"]
        );

        // Built-in MiniMax-H3 `edit` offers its kind and the audio flags, never its length: that's its clip's.
        let edit = crate::builtins::find("minimax-h3")
            .unwrap()
            .interface()
            .callables
            .into_iter()
            .find(|c| c.name == "edit")
            .unwrap();
        assert_eq!(
            offered(&edit, json!({"plate": "sha256:bb", "prompt": "swap the person"})),
            ["edit", "hear_source_audio", "generate_audio"]
        );
        assert_eq!(
            offered(&edit, json!({"plate": "sha256:bb", "prompt": "swap the person", "edit": "character_swap"})),
            ["hear_source_audio", "generate_audio"]
        );

        // A rewrite is sent while all it chose may still be chosen.
        let fits = |callable: &Callable, names: &[&str], set: Value| {
            still_fits(callable, &names.iter().map(|name| (*name).to_owned()).collect::<Vec<_>>(), &collect_explicit_fields(set.as_object().unwrap()))
        };
        assert!(fits(&generate, &["duration_s"], json!({})) && fits(&generate, &[], json!({"duration_s": 5.0})));
        assert!(!fits(&generate, &["duration_s"], json!({"duration": 5.0})));
        assert!(fits(&generate, &["turbo"], json!({})) && !fits(&generate, &["turbo"], json!({"turbo": true})));
        assert!(!fits(&generate, &["seed"], json!({})) && !fits(&generate, &["nothing_such"], json!({})), "nobody's to choose");
        // No words are written for a size, so it may be set by hand afterwards. They are for a shape.
        let image = marked("qwen-image-2", "image", &[]);
        assert!(fits(&image, &["megapixels", "keep_size"], json!({"megapixels": 4})) && !fits(&image, &["aspect_ratio"], json!({"aspect_ratio": "1:1"})));
    }

    /// What the page shows is what's sent: it draws a visible unset field's default, and a shape's ratio beside "Auto" (xs-291).
    /// Hidden fields (`field.is_hidden()`) are not drawn in the Focus UI and may safely be inferred when unset (`cl-1844`). Of an image model's shape and
    /// megapixels it draws what was read from the words, and "Auto" until then (`cl-1806`).
    #[test]
    fn no_built_in_field_that_the_page_shows_a_value_for_is_inferred() {
        for package in crate::builtins::all() {
            for callable in &package.interface().callables {
                let mut unset = json!({});
                if callable.field("edit_frame").is_some() {
                    unset["edit_frame"] = json!({"x": -0.25, "y": 0.0, "w": 1.5, "h": 1.0});
                }
                for raw in [json!({}), unset] {
                    for name in offered(callable, raw) {
                        let field = callable.field(&name).unwrap_or_else(|| panic!("{}/{}: {name} is no field of its own", package.package, callable.name));
                        let read = callable.field(KEEP_SIZE).is_some() && ["aspect_ratio", "megapixels"].contains(&name.as_str());
                        let shown = !field.is_hidden() && !read && (field.default.is_some() || matches!(field.ty.plain(), Type::Shape));
                        assert!(!shown, "{}/{}: the page shows a value for {name} while it's unset", package.package, callable.name);
                    }
                }
            }
        }
    }

    #[test]
    fn ltx_2_5_duration_s_is_hidden_and_inferable_unless_explicit() {
        let iface = crate::builtins::find("ltx-2.5").unwrap().interface();
        let generate = iface.callables.iter().find(|c| c.name == "generate").unwrap();
        let dur = generate.field("duration_s").expect("ltx-2.5/generate duration_s");
        assert!(dur.is_hidden());
        assert!(dur.is_inferable());
        assert_eq!(offered(generate, json!({"prompt": "rain on a tin roof"})), ["duration_s"]);
        assert!(offered(generate, json!({"prompt": "rain on a tin roof", "duration_s": 8.0})).is_empty());
        assert!(offered(generate, json!({"prompt": "rain on a tin roof", "duration": 8.0})).is_empty());
    }

    #[test]
    fn ltx_2_5_1080p_caps_and_clamps_inferred_duration_s() {
        let iface = crate::builtins::find("ltx-2.5").unwrap().interface();
        let generate = iface.callables.iter().find(|c| c.name == "generate").unwrap();

        // At default/720p resolution, duration_s stays uncapped at 1..=20.
        for raw in [
            json!({"prompt": "a 16-second tracking shot"}),
            json!({"prompt": "a 16-second tracking shot", "resolution": "720p"}),
            json!({"prompt": "a 16-second tracking shot", "resolution": "540p"}),
        ] {
            let map = raw.as_object().unwrap();
            let specs = collect_inferable_params(generate, map, &collect_explicit_fields(map));
            assert_eq!(specs.len(), 1);
            let spec = &specs[0];
            assert_eq!(spec.name, "duration_s");
            assert_eq!(spec.max, Some(20.0));
            assert_eq!(spec.clamp_from_max, None);
            assert!(spec.format_prompt_line().contains("range 1..=20"));
            assert_eq!(sanitize_param_value(&json!(16.0), spec), Some(json!(16.0)));
            assert_eq!(sanitize_param_value(&json!(21.0), spec), None);
        }

        // At 1080p, `InferableParamSpec` advertises `range 1..=12` to Qwen-4 AND clamps
        // inferred values in `(12, 20]` cleanly to `12.0` (preventing `InvalidInput` crashes
        // while `duration_s` is hidden), while still rejecting hallucinations `> 20` or `< 1`.
        let raw_1080p = json!({"prompt": "a 16-second tracking shot", "resolution": "1080p"});
        let map_1080p = raw_1080p.as_object().unwrap();
        let specs_1080p =
            collect_inferable_params(generate, map_1080p, &collect_explicit_fields(map_1080p));
        assert_eq!(specs_1080p.len(), 1);
        let spec_1080p = &specs_1080p[0];
        assert_eq!(spec_1080p.name, "duration_s");
        assert_eq!(spec_1080p.max, Some(12.0));
        assert_eq!(spec_1080p.clamp_from_max, Some(20.0));
        assert!(spec_1080p.format_prompt_line().contains("range 1..=12"));
        assert_eq!(sanitize_param_value(&json!(10.0), spec_1080p), Some(json!(10.0)));
        assert_eq!(sanitize_param_value(&json!(12.0), spec_1080p), Some(json!(12.0)));
        assert_eq!(sanitize_param_value(&json!(16.0), spec_1080p), Some(json!(12.0)));
        assert_eq!(sanitize_param_value(&json!(20.0), spec_1080p), Some(json!(12.0)));
        assert_eq!(sanitize_param_value(&json!(20.1), spec_1080p), None);
        assert_eq!(sanitize_param_value(&json!(0.5), spec_1080p), None);

        // Explicit user `duration_s=16` at 1080p is NOT inferred, preserving package validation error.
        assert!(offered(
            generate,
            json!({"prompt": "a 16-second tracking shot", "resolution": "1080p", "duration_s": 16.0})
        )
        .is_empty());
    }
}
