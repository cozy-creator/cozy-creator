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

use std::collections::{BTreeMap, BTreeSet};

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

/// A setting that a rewriter chose for a call.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS), ts(rename = "ChosenSetting"))]
pub struct Chosen {
    pub value: Value,
    /// The person's own words it was read from. Empty: chosen without any.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub said: String,
}

/// Who chose a setting of a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum ChosenBy {
    /// The person, by hand.
    Person,
    /// The rewriter, from the person's words.
    Words,
    /// The rewriter, by itself.
    Rewriter,
    /// Nobody: the package's default.
    Default,
}

/// A setting as a call was sent.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Setting {
    pub value: Value,
    pub by: ChosenBy,
}

/// A picture's size where nobody said one, and the least that a rewriter may take by itself.
const USUAL_MEGAPIXELS: f64 = 4.0;
const LEAST_MEGAPIXELS: f64 = 2.0;

/// Whether `said` stands in `written`, whatever its case and spacing: whole words, where words have spaces.
fn stands_in(said: &str, written: &str) -> bool {
    let plain = |text: &str| text.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
    let (said, written) = (plain(said), plain(written));
    let word = |c: Option<char>| c.is_some_and(|c| c.is_ascii_alphanumeric());
    let whole = |at: usize| {
        let (before, after) = (written[..at].chars().next_back(), written[at + said.len()..].chars().next());
        !(word(before) && word(said.chars().next())) && !(word(after) && word(said.chars().next_back()))
    };
    !said.is_empty() && written.match_indices(&said).any(|(at, _)| whole(at))
}

/// Seconds and minutes, as the languages written in Latin letters begin them.
const UNITS_OF_TIME: [&str; 12] = ["sec", "sek", "seg", "min", "vteř", "saniye", "dakika", "giây", "phút", "detik", "menit", "perc"];

/// Whether `said` has a digit or a unit of time in it. In another script than Latin, where the units aren't known here, any words do.
fn names_a_time(said: &str) -> bool {
    let latin = |c: char| c < '\u{250}' || ('\u{1e00}'..='\u{1eff}').contains(&c);
    said.chars().any(|c| c.is_ascii_digit() || c.is_alphabetic() && !latin(c)) || UNITS_OF_TIME.iter().any(|unit| said.to_lowercase().contains(unit))
}

/// What a person asked a call for, as far as it decides what may be set without their words.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Written {
    pub prompt: String,
    /// It edits a picture or a video, which keeps its format.
    #[serde(default)]
    pub edits: bool,
}

impl InferableParamSpec {
    /// `value` as a rewriter may set it on a call that a person asked for with `written`, reading it from their words `said`. None: the default
    /// stays. Only words that stand in the prompt turn a switch, take a number above its default (it costs more the higher it is) or one
    /// without a default, give what's edited another format, or make a picture of under 2 megapixels, unless its model makes no larger one.
    pub fn settle(&self, value: &Value, said: &str, written: &Written) -> Option<Chosen> {
        let value = sanitize_param_value(value, self)?;
        let megapixels = self.name == "megapixels";
        // A poster's megapixels are nobody's words, a length is.
        let names_it = megapixels || value.as_f64().is_none_or(|value| self.agrees(said, value));
        if stands_in(said, &written.prompt) && names_it {
            return Some(Chosen { value, said: said.trim().to_owned() });
        }
        let default = self.default.as_ref();
        if value.is_boolean() || default == Some(&value) || (written.edits && self.ty == "aspect_ratio") {
            return None;
        }
        if let Some(number) = value.as_f64() {
            let usual = default.and_then(Value::as_f64).or(megapixels.then_some(USUAL_MEGAPIXELS))?;
            let least = if megapixels { LEAST_MEGAPIXELS.min(self.max.unwrap_or(LEAST_MEGAPIXELS)) } else { f64::NEG_INFINITY };
            if number >= usual || number < least {
                return None;
            }
        }
        Some(Chosen { value, said: String::new() })
    }

    /// Whether a number of `said` is `value`, where it has any in digits: "5 second" isn't 15, and "60 seconds" is the most there is. What says no
    /// time at all is no length: "Eine lange Kamerafahrt", "muted".
    fn agrees(&self, said: &str, value: f64) -> bool {
        if self.name.ends_with("_s") && !names_a_time(said) {
            return false;
        }
        let digits = said.split(|c: char| !c.is_ascii_digit() && c != '.');
        let mut numbers = digits.filter_map(|part| part.trim_matches('.').parse::<f64>().ok()).peekable();
        let within = |number: f64| number.max(self.min.unwrap_or(number)).min(self.max.unwrap_or(f64::INFINITY));
        numbers.peek().is_none() || numbers.any(|number| within(number) == value)
    }

    /// The JSON schema of its value.
    fn value_schema(&self) -> Value {
        let number = |ty: &str| {
            let mut schema = json!({"type": ty});
            for (key, bound) in [(if self.min_exclusive { "exclusiveMinimum" } else { "minimum" }, self.min), (if self.max_exclusive { "exclusiveMaximum" } else { "maximum" }, self.max)] {
                if let Some(bound) = bound {
                    schema[key] = json!(bound);
                }
            }
            schema
        };
        match self.ty.as_str() {
            "bool" => json!({"type": "boolean"}),
            "int" | "seed" => number("integer"),
            "float" => number("number"),
            "choice" => json!({"enum": self.choices}),
            "aspect_ratio" if !self.allowed_ratios.is_empty() => json!({"enum": self.allowed_ratios}),
            "aspect_ratio" => json!({"type": "string", "maxLength": 9}),
            _ => json!({"type": "string"}),
        }
    }
}

/// The JSON schema of an answer about `specs`, which are unset: each one's value with the words it was read from, or null.
pub fn answer_schema(specs: &[InferableParamSpec]) -> Value {
    let settings: Map<String, Value> = specs
        .iter()
        .map(|spec| {
            let read = json!({"type": "object", "properties": {"said": {"type": "string", "maxLength": 200}, "value": spec.value_schema()}, "required": ["said", "value"]});
            (spec.name.clone(), json!({"anyOf": [{"type": "null"}, read]}))
        })
        .collect();
    let names: Vec<&String> = settings.keys().collect();
    json!({"type": "object", "required": names, "properties": settings})
}

/// Every setting of `callable` that a rewriter may choose, as its call goes out with `payload`: what a person set in `explicit`, what
/// `chosen` holds, else the package's default. One the package decides from the call itself, such as an unset ratio, is left out.
pub fn settings_sent(callable: &Callable, payload: &Map<String, Value>, explicit: &BTreeSet<String>, chosen: &BTreeMap<String, Chosen>) -> BTreeMap<String, Setting> {
    let inferable = callable.request.fields.iter().filter(|field| field.is_inferable());
    inferable
        .filter_map(|field| {
            let sent = payload.get(&field.name).filter(|value| !value.is_null());
            let by = match chosen.get(&field.name) {
                Some(chosen) if chosen.said.is_empty() => ChosenBy::Rewriter,
                Some(_) => ChosenBy::Words,
                None if is_param_locked(callable, &field.name, explicit) => ChosenBy::Person,
                None => ChosenBy::Default,
            };
            let value = sent.or(field.default.as_ref().filter(|value| !value.is_null()))?.clone();
            Some((field.name.clone(), Setting { value, by }))
        })
        .collect()
}

/// A setting in a few words: `15 s`, `4 MP`, `16:9`, `edit: head swap`; a switch as its person said it, `silent`.
fn setting_words(name: &str, Chosen { value, said }: &Chosen) -> String {
    let plain = value.as_str().map_or_else(|| value.to_string(), str::to_owned);
    match (name, value) {
        ("aspect_ratio", _) => plain,
        ("megapixels", _) => format!("{} MP", plain.trim_end_matches(".0")),
        (_, Value::Number(_)) if name.ends_with("_s") => format!("{} s", plain.trim_end_matches(".0")),
        (_, Value::Bool(_)) if !said.is_empty() => said.clone(),
        (_, Value::Bool(on)) => format!("{}: {}", name.replace('_', " "), if *on { "on" } else { "off" }),
        _ => format!("{}: {}", name.replace('_', " "), plain.replace('_', " ")),
    }
}

/// What a rewriter chose, for a person: `From your words: 15 s, silent. Chosen: 16:9.`
pub fn chosen_words(chosen: &BTreeMap<String, Chosen>) -> String {
    let of = |heard: bool| {
        let mut words: Vec<String> = chosen.iter().filter(|(_, one)| one.said.is_empty() != heard).map(|(name, one)| setting_words(name, one)).collect();
        words.dedup();
        words.join(", ")
    };
    let line = |label: &str, words: String| (!words.is_empty()).then(|| format!("{label}: {words}."));
    [line("From your words", of(true)), line("Chosen", of(false))].into_iter().flatten().collect::<Vec<_>>().join(" ")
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

/// The inferable fields of `callable` that a person has set, which a rewriter isn't asked about.
pub fn set_by_hand(callable: &Callable, explicit_fields: &BTreeSet<String>) -> BTreeSet<String> {
    let inferable = callable.request.fields.iter().filter(|field| field.is_inferable());
    inferable.filter(|field| is_param_locked(callable, &field.name, explicit_fields)).map(|field| field.name.clone()).collect()
}

/// Collect all declared `extra.inferable` parameters on `callable` that are NOT present in
/// `explicit_fields`.
///
/// - A field is included only if neither its canonical name nor any declared alias is in
///   `explicit_fields`.
/// - `aspect_ratio` is never offered when an explicit `edit_frame` is present (so inferred aspect
///   ratios cannot override explicit `edit_frame` crop/outpaint geometry).
/// - A member of a struct never is: a saved box leaves out what its person unticked, such as
///   `edit_frame.preserve_interior`.
/// - A choice that works from a picture isn't, unless the prompt `has_picture`.
pub fn collect_inferable_params(
    callable: &Callable,
    raw_inputs: &Map<String, Value>,
    explicit_fields: &BTreeSet<String>,
    has_picture: bool,
) -> Vec<InferableParamSpec> {
    let has_edit_frame = explicit_fields.contains("edit_frame")
        || raw_inputs.get("edit_frame").is_some_and(|v| !v.is_null());
    let mut out = Vec::new();
    for field in &callable.request.fields {
        if !field.is_inferable()
            || (field.name == "aspect_ratio" && has_edit_frame)
            || is_param_locked(callable, &field.name, explicit_fields)
        {
            continue;
        }
        let Some(mut spec) = InferableParamSpec::from_interface_field(&field.name, field) else { continue };
        spec.choices.retain(|choice| has_picture || !field.from_picture(choice));
        out.push(spec);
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
            name: "turbo".into(),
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

    fn offered(callable: &Callable, raw: Value) -> Vec<String> {
        let raw = raw.as_object().unwrap();
        collect_inferable_params(callable, raw, &collect_explicit_fields(raw), false).into_iter().map(|spec| spec.name).collect()
    }

    fn callable(package: &str, function: &str) -> Callable {
        let callables = crate::builtins::find(package).unwrap().interface().callables;
        callables.into_iter().find(|callable| callable.name == function).unwrap()
    }

    #[test]
    fn an_edit_that_takes_somebody_from_a_picture_is_offered_only_with_one() {
        let edit = callable("minimax-h3", "edit");
        let spec = |has_picture: bool| {
            let specs = collect_inferable_params(&edit, &Map::new(), &BTreeSet::new(), has_picture);
            specs.into_iter().find(|spec| spec.name == "edit").unwrap()
        };
        assert_eq!(spec(false).choices, ["style_transfer", "vfx_edit"]);
        assert_eq!(spec(true).choices.len(), 5);
        let written = Written { prompt: "she wears a red coat".into(), edits: true };
        let swap = |has_picture: bool| spec(has_picture).settle(&json!("character_swap"), "she wears a red coat", &written);
        assert!(swap(false).is_none() && swap(true).is_some());
    }

    #[test]
    fn a_rewriter_is_asked_for_what_nobody_has_set() {
        let image = callable("qwen-image-2", "image");
        assert_eq!(offered(&image, json!({"prompt": "wide panoramic sunset"})), ["aspect_ratio", "megapixels"]);
        assert_eq!(offered(&image, json!({"prompt": "wide panoramic sunset", "aspect_ratio": "1:1"})), ["megapixels"]);
        // An `edit_frame` says the shape itself, and its lock is never a rewriter's: a saved box leaves out an unticked one.
        for frame in [json!({"x": 0.1, "y": 0.1, "w": 0.5, "h": 0.5}), json!({"x": -0.25, "y": 0.0, "w": 1.5, "h": 1.0})] {
            assert_eq!(offered(&image, json!({"prompt": "zoom", "edit_frame": frame})), ["megapixels"]);
        }
        let generate = callable("minimax-h3", "generate");
        assert_eq!(offered(&generate, json!({"prompt": "a sunset"})), ["duration_s", "aspect_ratio", "hear_source_audio", "generate_audio"]);
        // `duration` is another name of `duration_s`.
        assert_eq!(offered(&generate, json!({"prompt": "a sunset", "duration": 5.0})), ["aspect_ratio", "hear_source_audio", "generate_audio"]);
    }

    #[test]
    fn what_costs_more_takes_the_persons_words() {
        let spec = |package: &str, function: &str, name: &str| {
            let callable = callable(package, function);
            InferableParamSpec::from_interface_field(name, callable.field(name).unwrap()).unwrap()
        };
        // A number as a number, whichever way JSON writes it.
        let settle = |spec: &InferableParamSpec, value: Value, said: &str, written: &str| {
            let written = Written { prompt: written.into(), edits: false };
            spec.settle(&value, said, &written).map(|chosen| (chosen.value.as_f64().map_or(chosen.value, |number| json!(number)), chosen.said))
        };
        let length = spec("minimax-h3", "generate", "duration_s");
        let shot = "A silent 15 Second shot of a lighthouse";
        assert_eq!(settle(&length, json!(15), "15 second", shot), Some((json!(15.0), "15 second".into())));
        assert_eq!(settle(&length, json!(15), "fünfzehn  Sekunden", "ein Leuchtturm, fünfzehn Sekunden lang").unwrap().0, json!(15.0));
        assert_eq!(settle(&length, json!(10), "10秒", "灯塔的10秒镜头").unwrap().0, json!(10.0));
        // Words that aren't there, no words, and part of another word or number.
        // Nor words for another length.
        for (said, written) in [("a long shot", shot), ("", shot), ("5 s", "15 shots of a lighthouse"), ("ten", "often a lighthouse"), ("5 second", "A 5 second shot")] {
            assert_eq!(settle(&length, json!(15), said, written), None, "{said:?} in {written:?}");
        }
        // The default isn't a choice, and nothing goes past what the model makes.
        assert_eq!(settle(&length, json!(5), "", shot), None);
        assert_eq!(settle(&length, json!(5), "5 seconds", "5 seconds of rain").unwrap().1, "5 seconds");
        assert_eq!(settle(&length, json!(60), "60 seconds", "60 seconds of rain"), None);
        for (value, said) in [(15, "Eine lange Kamerafahrt"), (5, "muted"), (15, "as long as possible")] {
            assert_eq!(settle(&length, json!(value), said, said), None, "{said} says no time");
        }
        for (value, said) in [(8, "acht Sekunden"), (8, "ocho segundos"), (8, "huit secondes"), (15, "Half a minute"), (8, "八秒"), (8, "восемь секунд"), (8, "sekiz saniye")] {
            assert_eq!(settle(&length, json!(value), said, said).unwrap().1, said);
        }
        assert_eq!(settle(&length, json!(15), "60 seconds", "60 seconds of rain").unwrap().0, json!(15.0), "the longest it makes");

        for (package, function) in [("qwen-image-2", "image"), ("flux.3-klein", "image"), ("flux.3-klein", "generate"), ("p-h3-image", "generate")] {
            let size = spec(package, function, "megapixels");
            for unasked in [1, 4] {
                assert_eq!(settle(&size, json!(unasked), "", "a cat"), None, "{package}/{function}: {unasked}");
            }
            assert_eq!(settle(&size, json!(2), "", "a cat").unwrap().0, json!(2.0), "{package}/{function}");
            assert_eq!(settle(&size, json!(1), "tiny", "a tiny picture of a cat").unwrap().0, json!(1.0), "{package}/{function}");
        }
        let size = spec("qwen-image-2", "image", "megapixels");
        assert_eq!(settle(&size, json!(12), "", "a cat"), None);
        assert_eq!(settle(&size, json!(12), "for a large poster", "a cat for a large poster").unwrap().0, json!(12.0));
        // A switch isn't turned without words either.
        let sound = spec("minimax-h3", "generate", "generate_audio");
        assert_eq!(settle(&sound, json!(false), "silent", shot), Some((json!(false), "silent".into())));
        assert_eq!(settle(&sound, json!(false), "", "a lighthouse"), None);
        // A ratio may be chosen without words, and is said to be.
        let ratio = spec("qwen-image-2", "image", "aspect_ratio");
        assert_eq!(settle(&ratio, json!("16:9"), "", "a lake at dawn"), Some((json!("16:9"), String::new())));
        assert_eq!(settle(&ratio, json!("16:9"), "wide", "a lake at dawn"), Some((json!("16:9"), String::new())));
        // What's edited keeps its format, unless the words say otherwise.
        let edit = |said: &str| ratio.settle(&json!("16:9"), said, &Written { prompt: "Turn <image1> into a wide frame".into(), edits: true }).map(|chosen| chosen.said);
        assert_eq!((edit(""), edit("cinematic"), edit("wide")), (None, None, Some("wide".into())));
    }

    #[test]
    fn a_call_says_who_chose_its_settings() {
        let generate = callable("minimax-h3", "generate");
        let read = |value: Value, said: &str| Chosen { value, said: said.into() };
        let chosen = BTreeMap::from([("duration_s".to_owned(), read(json!(15), "15 second")), ("aspect_ratio".to_owned(), read(json!("16:9"), ""))]);
        assert_eq!(chosen_words(&chosen), "From your words: 15 s. Chosen: 16:9.");
        // Both of H3's sound switches come from one word.
        let silent = ["generate_audio", "hear_source_audio"].map(|name| (name.to_owned(), read(json!(false), "silent")));
        assert_eq!(chosen_words(&BTreeMap::from(silent)), "From your words: silent.");
        let payload = json!({"prompt": "…", "duration_s": 15, "aspect_ratio": "16:9"});
        let sent = settings_sent(&generate, payload.as_object().unwrap(), &BTreeSet::new(), &chosen);
        let sent: Vec<_> = sent.into_iter().map(|(name, setting)| (name, setting.value, setting.by)).collect();
        assert_eq!(sent, [("aspect_ratio".into(), json!("16:9"), ChosenBy::Rewriter), ("duration_s".into(), json!(15), ChosenBy::Words), ("generate_audio".into(), json!(true), ChosenBy::Default), ("hear_source_audio".into(), json!(false), ChosenBy::Default)]);
        let set = json!({"prompt": "…", "duration_s": 8.0});
        let sent = settings_sent(&generate, set.as_object().unwrap(), &collect_explicit_fields(set.as_object().unwrap()), &BTreeMap::new());
        assert_eq!(sent["duration_s"], Setting { value: json!(8.0), by: ChosenBy::Person });
        assert!(!sent.contains_key("aspect_ratio"), "the package takes it from the call");
    }

    /// What the page shows is what's sent: a field that a rewriter may set reaches the page as one that's unset, with no default drawn as
    /// a choice (xs-291).
    #[test]
    fn no_built_in_field_that_a_rewriter_may_set_shows_a_value_nobody_set() {
        let mut marked = 0;
        for package in crate::builtins::all() {
            for tool in package.tools() {
                let Some(callable) = package.interface().callables.into_iter().find(|callable| callable.name == tool.function) else { continue };
                for field in callable.request.fields.iter().filter(|field| field.is_inferable()) {
                    let shown = tool.fields.iter().find(|shown| shown.field == field.name).unwrap_or_else(|| panic!("{}: {} isn't on the page", tool.id, field.name));
                    assert!(shown.inferable && shown.auto && shown.default.is_none(), "{}: {} shows {:?}", tool.id, field.name, shown.default);
                    marked += 1;
                }
                let inside = callable.request.fields.iter().filter_map(|field| match field.ty.plain() { Type::Struct(members) => Some(members), _ => None });
                assert!(!inside.flat_map(|members| &members.fields).any(Field::is_inferable), "{}: a field inside another", tool.id);
            }
        }
        assert!(marked > 10);
    }
}
