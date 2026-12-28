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
    /// The model can keep an edited picture's size, so the megapixels may be `ORIGINAL`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keeps_size: Option<KeepsSize>,
}

/// The pictures whose size a model can keep, to the pixel (`keeps` of its field `keep_size`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct KeepsSize {
    pub megapixels: f64,
    /// Its longest side, in pixels.
    pub side: u32,
    /// Its long side to its short one. None: any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ratio: Option<f64>,
}

impl KeepsSize {
    pub fn of(callable: &Callable) -> Option<Self> {
        serde_json::from_value(callable.field(KEEP_SIZE)?.extra.get("keeps")?.clone()).ok()
    }

    pub fn holds(&self, size: (u32, u32)) -> bool {
        let (long, short) = (size.0.max(size.1), size.0.min(size.1));
        megapixels(size) <= self.megapixels && long <= self.side && self.ratio.is_none_or(|most| f64::from(long) / f64::from(short) <= most)
    }
}

/// The field that has a model keep an edited picture's size, to the pixel.
pub const KEEP_SIZE: &str = "keep_size";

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
            keeps_size: None,
        })
    }
}

/// A setting of a call, as a rewriter read it from the person's words.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS), ts(rename = "ChosenSetting"))]
pub struct Chosen {
    /// Null: it was set by hand, so the rewriter wasn't asked about it.
    pub value: Value,
    /// The words it was read from, as they stand in the prompt.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub said: String,
    /// The size of the edited picture, which it's to keep: width and height.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub original: Option<(u32, u32)>,
    /// The words ask for something the model doesn't make, and this is the nearest it does.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub nearest: bool,
}

impl<'de> Deserialize<'de> for Chosen {
    /// A value alone is one that a build with #5939 saved.
    fn deserialize<D: serde::Deserializer<'de>>(held: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Read {
            value: Value,
            #[serde(default)]
            said: String,
            #[serde(default)]
            original: Option<(u32, u32)>,
            #[serde(default)]
            nearest: bool,
        }
        Ok(match Value::deserialize(held)? {
            read @ Value::Object(_) => {
                let Read { value, said, original, nearest } = serde_json::from_value(read).map_err(serde::de::Error::custom)?;
                Self { value, said, original, nearest }
            }
            value => Self { value, ..Self::default() },
        })
    }
}

impl Chosen {
    /// Whether the result is to be as large as the edited picture, and the model can do that.
    fn keeps_size(&self) -> bool {
        self.original.is_some() && !self.nearest
    }
}

/// Has `payload` keep the edited picture's size where one of `read`, which are set on it, asks for that. A shape of the payload's own, by a
/// ratio or a moved frame, goes first: then only the megapixels are left of it.
pub fn set_keep_size(payload: &mut Map<String, Value>, read: &mut BTreeMap<String, Chosen>) {
    let set = |field: &str| payload.get(field).filter(|value| !value.is_null());
    let moved = |frame: &Value| [("x", 0.0), ("y", 0.0), ("w", 1.0), ("h", 1.0)].iter().any(|(side, whole)| (frame[side].as_f64().unwrap_or(*whole) - whole).abs() > 1e-6);
    if set("aspect_ratio").is_some() || set("edit_frame").is_some_and(moved) {
        read.values_mut().for_each(|read| read.original = None);
    }
    if read.values().any(Chosen::keeps_size) {
        payload.insert(KEEP_SIZE.to_owned(), json!(true));
    }
}

/// `width` by `height` in megapixels, as the models count them.
fn megapixels((width, height): (u32, u32)) -> f64 {
    f64::from(width) * f64::from(height) / f64::from(1u32 << 20)
}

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

/// What a rewriter answers for megapixels where an edited picture is to keep its size.
pub const ORIGINAL: &str = "original";

impl InferableParamSpec {
    /// `read` as it goes out with a call whose prompt is `written`. None: nobody asked for it, as its words don't stand there, or it's no
    /// value of this setting. `original` is the size of the edited picture, for a rewriter that was asked about it.
    pub fn settle(&self, read: &Chosen, written: &str, original: Option<(u32, u32)>) -> Option<Chosen> {
        if !stands_in(&read.said, written) {
            return None;
        }
        let text = read.value.as_str().map(str::trim);
        let original = if text == Some(ORIGINAL) { Some(original.filter(|_| self.keeps_size.is_some())?) } else { read.original.filter(|_| self.keeps_size.is_some()) };
        let pixels = |text: &str| text.split_once(['x', '×']).and_then(|(width, height)| Some((width.trim().parse().ok()?, height.trim().parse().ok()?)));
        let asked = match original.or_else(|| text.and_then(pixels)).filter(|_| self.name == "megapixels") {
            Some(size) => json!(megapixels(size)),
            None => read.value.clone(),
        };
        let value = sanitize_param_value_with_policy(&asked, self, BoundsPolicy::Clamp, false)?;
        // One that keeps its size comes back at it, whatever it's made at.
        let off = match (original, self.keeps_size) {
            (Some(size), Some(keeps)) => !keeps.holds(size),
            _ => asked.as_f64().zip(value.as_f64()).is_some_and(|(asked, made)| (asked - made).abs() > asked * 0.05),
        };
        Some(Chosen { value, said: read.said.trim().to_owned(), original, nearest: off || read.nearest })
    }

    /// The JSON schema of its value in an answer.
    fn value_schema(&self) -> Value {
        match self.ty.as_str() {
            _ if self.name == "megapixels" => json!({"anyOf": [{"type": "number"}, {"type": "string", "maxLength": 11}]}),
            "bool" => json!({"type": "boolean"}),
            "int" | "seed" => json!({"type": "integer"}),
            "float" => json!({"type": "number"}),
            "choice" => json!({"enum": self.choices}),
            "aspect_ratio" if !self.allowed_ratios.is_empty() => json!({"enum": self.allowed_ratios}),
            "aspect_ratio" => json!({"type": "string", "maxLength": 9}),
            _ => json!({"type": "string"}),
        }
    }
}

/// The JSON schema of an answer about `specs`: null if the words say nothing of any, else each one's value and words, or null.
pub fn answer_schema(specs: &[InferableParamSpec]) -> Value {
    let read = |spec: &InferableParamSpec| json!({"anyOf": [{"type": "null"}, {
        "type": "object", "properties": {"said": {"type": "string", "maxLength": 200}, "value": spec.value_schema()}, "required": ["said", "value"],
    }]});
    let settings: Map<String, Value> = specs.iter().map(|spec| (spec.name.clone(), read(spec))).collect();
    let names: Vec<&String> = settings.keys().collect();
    json!({"anyOf": [{"type": "null"}, {"type": "object", "required": names, "properties": settings}]})
}

/// What a rewriter read, for a person: `From your words: 1:1, the original's size, 1920 × 1080.`
pub fn chosen_words(chosen: &BTreeMap<String, Chosen>) -> String {
    let words: Vec<String> = chosen.iter().filter(|(_, read)| !read.value.is_null()).map(|(name, read)| {
        // 3840 × 2160 are 7.91 megapixels, which everybody calls 8.
        let short = |number: f64| if number >= 1.0 && (number - number.round()).abs() < 0.1 { number.round() } else { (number * 100.0).round() / 100.0 };
        let plain = read.value.as_f64().map_or_else(|| read.value.as_str().map_or_else(|| read.value.to_string(), str::to_owned), |number| short(number).to_string());
        let made = match name.as_str() {
            "aspect_ratio" => plain,
            "megapixels" => format!("{plain} MP"),
            _ => format!("{}: {plain}", name.replace('_', " ")),
        };
        match read.original {
            _ if read.nearest => format!("{made}, the nearest this model makes"),
            Some((width, height)) => format!("same size as the original, {width} × {height}"),
            None => made,
        }
    }).collect();
    if words.is_empty() { String::new() } else { format!("From your words: {}.", words.join(", ")) }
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

/// Whether a rewrite that `read` settings of `callable` may still be sent: each is a rewriter's to read, and one that was set by hand then,
/// so it wasn't asked about, still is. A value read and then set by hand gives way in the call; what the rewrite was told of is in its basis.
pub fn still_fits(callable: &Callable, read: &BTreeMap<String, Chosen>, explicit_fields: &BTreeSet<String>) -> bool {
    read.iter().all(|(name, read)| match read.value.is_null() {
        true => is_param_locked(callable, name, explicit_fields),
        false => callable.field(name).is_some_and(Field::is_inferable),
    })
}

/// The settings of `callable` that a rewriter may read and a person has set, so it isn't asked about them.
pub fn set_by_hand(callable: &Callable, explicit_fields: &BTreeSet<String>) -> BTreeMap<String, Chosen> {
    let inferable = callable.request.fields.iter().filter(|field| field.is_inferable());
    inferable.filter(|field| is_param_locked(callable, &field.name, explicit_fields)).map(|field| (field.name.clone(), Chosen::default())).collect()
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
pub fn collect_inferable_params(
    callable: &Callable,
    raw_inputs: &Map<String, Value>,
    explicit_fields: &BTreeSet<String>,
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
        let spec = InferableParamSpec::from_interface_field(&field.name, field);
        out.extend(spec.map(|spec| InferableParamSpec { keeps_size: KeepsSize::of(callable).filter(|_| spec.name == "megapixels"), ..spec }));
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
        keeps_size: None,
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
            keeps_size: None,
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
            keeps_size: None,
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
            keeps_size: None,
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
            keeps_size: None,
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
            keeps_size: None,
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

    fn callable(package: &str, function: &str) -> Callable {
        let callables = crate::builtins::find(package).unwrap().interface().callables;
        callables.into_iter().find(|callable| callable.name == function).unwrap()
    }

    /// Size and shape of the image models. No other setting of a model of ours is read from the words yet: the page shows its default.
    #[test]
    fn size_and_shape_that_nobody_set_are_read_and_nothing_else() {
        let image = ["flux.3-klein/generate", "flux.3-klein/generate_turbo", "flux.3-klein/image", "ideogram-4-6/generate", "ideogram-4-6/image",
            "minimax-h3-image/generate", "p-h3-image/generate", "qwen-image-2/generate", "qwen-image-2/generate_turbo", "qwen-image-2/image"];
        let mut read = BTreeSet::new();
        for package in crate::builtins::all() {
            for callable in &package.interface().callables {
                let names = offered(callable, json!({}));
                if !names.is_empty() {
                    assert_eq!(names, ["aspect_ratio", "megapixels"], "{}/{}", package.package, callable.name);
                    read.insert(format!("{}/{}", package.package.trim_start_matches("_/"), callable.name));
                }
            }
        }
        assert_eq!(read, image.map(str::to_owned).into());

        let image = callable("qwen-image-2", "image");
        assert_eq!(offered(&image, json!({"prompt": "a square cat", "aspect_ratio": "1:1"})), ["megapixels"]);
        // An `edit_frame` says the shape itself.
        assert_eq!(offered(&image, json!({"prompt": "zoom in", "edit_frame": {"x": 0.1, "y": 0.1, "w": 0.5, "h": 0.5}})), ["megapixels"]);
    }

    #[test]
    fn a_size_goes_out_only_with_words_that_ask_for_it() {
        let settled = |model: &str, name: &str, value: Value, said: &str, written: &str| {
            let (package, function) = model.split_once('/').unwrap();
            let callable = callable(package, function);
            let specs = collect_inferable_params(&callable, &Map::new(), &BTreeSet::new());
            let spec = specs.iter().find(|spec| spec.name == name).unwrap();
            spec.settle(&Chosen { value, said: said.into(), ..Chosen::default() }, written, Some((1920, 1080)))
        };
        let (image, klein) = ("qwen-image-2/image", "flux.3-klein/image");
        // Whatever the case and spacing, in any script. Not without words, with others, or with a part of one.
        for (said, written) in [("Quadratisch", "Eine Katze, quadratisch"), ("in  the square format", "in the\nsquare format"), ("正方形", "一只猫，正方形构图")] {
            assert_eq!(settled(image, "aspect_ratio", json!("1:1"), said, written).unwrap().value, json!("1:1"), "{written}");
        }
        for (said, written) in [("", "a cat"), ("square", "a cat"), ("wide", "a widening river"), ("4K", "14K gold")] {
            assert_eq!(settled(image, "aspect_ratio", json!("16:9"), said, written), None, "{said:?} in {written:?}");
        }
        let megapixels = |model: &str, value: Value| {
            let made = settled(model, "megapixels", value, "in 4K", "a harbour in 4K").unwrap();
            ((made.value.as_f64().unwrap() * 100.0).round() / 100.0, made.nearest)
        };
        assert_eq!((megapixels(image, json!("3840x2160")), megapixels(image, json!(2))), ((7.91, false), (2.0, false)));
        // Where a model ends earlier, or makes only some sizes, it's the nearest, and says so.
        assert_eq!((megapixels(klein, json!("3840x2160")), megapixels("flux.3-klein/generate", json!("3840x2160"))), ((4.0, true), (4.0, true)));
        assert_eq!((megapixels(klein, json!("1920x1080")), megapixels("minimax-h3-image/generate", json!("1920x1080"))), ((2.0, false), (4.0, true)));
        assert_eq!(settled(image, "megapixels", json!("huge"), "in 4K", "a harbour in 4K"), None);

        // As large as the original is its own size, and said as that.
        let kept = settled(image, "megapixels", json!(ORIGINAL), "same size", "Make it snow, same size").unwrap();
        assert_eq!((kept.original, kept.nearest), (Some((1920, 1080)), false));
        let said = |read: Chosen| chosen_words(&BTreeMap::from([("megapixels".to_owned(), read)]));
        assert_eq!(said(kept.clone()), "From your words: same size as the original, 1920 × 1080.");
        let larger = settled("minimax-h3-image/generate", "megapixels", json!(ORIGINAL), "same size", "Make it snow, same size").unwrap();
        assert_eq!((larger.value.as_f64(), larger.nearest), (Some(4.0), false), "it's made larger, then smaller again");
        // By what the model can keep, not by the megapixels it's made at, and only where it can.
        for (model, size, kept) in [
            ("flux.3-klein/image", (1365, 911), true), ("flux.3-klein/image", (2048, 1536), true), ("flux.3-klein/image", (4000, 3000), false), ("ideogram-4-6/image", (4000, 3000), true),
            ("ideogram-4-6/image", (6000, 4000), false), ("minimax-h3-image/generate", (1920, 804), false), ("minimax-h3-image/generate", (1080, 1920), true), ("p-h3-image/generate", (1920, 804), true),
        ] {
            let (package, function) = model.split_once('/').unwrap();
            let specs = collect_inferable_params(&callable(package, function), &Map::new(), &BTreeSet::new());
            let read = Chosen { value: json!(ORIGINAL), said: "same size".into(), ..Chosen::default() };
            let read = specs.iter().find(|spec| spec.name == "megapixels").unwrap().settle(&read, "same size", Some(size)).unwrap();
            assert_eq!((read.original, read.nearest), (Some(size), !kept), "{model} {size:?}: {read:?}");
        }
        assert_eq!(said(settled(klein, "megapixels", json!("3840x2160"), "in 4K", "in 4K").unwrap()), "From your words: 4 MP, the nearest this model makes.");
        assert_eq!(said(Chosen::default()), "");
        // Checked once more by Calcifer, which isn't told the original's size.
        let image = callable("qwen-image-2", "image");
        let specs = collect_inferable_params(&image, &Map::new(), &BTreeSet::new());
        let spec = specs.iter().find(|spec| spec.name == "megapixels").unwrap();
        assert_eq!(spec.settle(&kept, "Make it snow, same size", None), Some(kept.clone()));
        // A model that can't keep a size isn't told to by a rewriter that says so.
        assert_eq!(InferableParamSpec { keeps_size: None, ..spec.clone() }.settle(&kept, "Make it snow, same size", None).unwrap().original, None);
    }

    #[test]
    fn a_rewrite_stands_until_a_setting_it_wasnt_asked_about_is_given_back() {
        let image = callable("qwen-image-2", "image");
        let set = |names: &[&str]| names.iter().map(|name| (*name).to_owned()).collect::<BTreeSet<_>>();
        let read = BTreeMap::from([("megapixels".to_owned(), Chosen { value: json!(8), said: "in 4K".into(), ..Chosen::default() })]);
        assert!(still_fits(&image, &read, &set(&[])) && still_fits(&image, &read, &set(&["megapixels"])));
        let by_hand = set_by_hand(&image, &set(&["prompt", "megapixels"]));
        assert_eq!(by_hand, BTreeMap::from([("megapixels".to_owned(), Chosen::default())]));
        assert!(still_fits(&image, &by_hand, &set(&["megapixels"])) && !still_fits(&image, &by_hand, &set(&[])));
        assert!(!still_fits(&callable("minimax-h3", "generate"), &BTreeMap::from([("duration_s".to_owned(), read["megapixels"].clone())]), &set(&[])));
        // One that a build with #5939 saved is a value alone.
        assert_eq!(serde_json::from_value::<Chosen>(json!("16:9")).unwrap(), Chosen { value: json!("16:9"), ..Chosen::default() });
    }
}
