//! Core traits (`ModelInputs`, `ModelChoice`, `FlattenInputs`, `InputFieldSchema`) and private proc-macro runtime helpers.

use std::collections::{BTreeMap, HashMap};

use crate::error::SchemaError;
use crate::spec::{CanvasPolicy, ChoiceOptionSpec, FieldType, InputFieldSpec, RetiredFieldSpec};
use crate::types::{AspectRatio, ImageFormat, MediaKind, PromptInput, StagedInputs, StagedMedia};

/// Single-source-of-truth contract for a typed unit Rust `enum` choice field on [`ModelInputs`]
/// (`xs-292`).
///
/// Implemented automatically by `#[derive(ModelChoice)]`, which also generates:
/// - an inherent `const fn as_wire_str(self) -> &'static str` (enabling `const` defaults like
///   `#[cozy(choice, default = Mode::Fast)]`),
/// - [`InputFieldSchema`] (with `IS_MODEL_CHOICE = true`), and
/// - canonical wire `serde::Serialize` and zero-copy `serde::Deserialize` implementations
///   (do not also derive `Serialize` or `Deserialize` on the enum).
///
/// Compiles to the exact same `FieldType::String` + `FieldConstraint::ChoicesStr(Self::CHOICES)`
/// (`{"literal": [...]}`) wire format as string `#[cozy(choices(...))]`, with zero wire breaking
/// change.
///
/// A typo in `#[cozy(choice, default = "...")]` is caught at compile time:
///
/// ```compile_fail
/// use cozy_plugin_spec::{ModelChoice, ModelInputs};
///
/// #[derive(Clone, Copy, Debug, PartialEq, Eq, ModelChoice)]
/// enum Mode {
///     Fast,
///     Full,
/// }
///
/// #[derive(ModelInputs)]
/// #[cozy(entrypoint = "run")]
/// struct BadDefault {
///     #[cozy(choice, default = "ultra")]
///     mode: Mode,
/// }
/// ```
///
/// Forgetting `#[cozy(choice)]` on a `ModelChoice` field is also caught at compile time:
///
/// ```compile_fail
/// use cozy_plugin_spec::{ModelChoice, ModelInputs};
///
/// #[derive(Clone, Copy, Debug, PartialEq, Eq, ModelChoice)]
/// enum Mode {
///     Fast,
///     Full,
/// }
///
/// #[derive(ModelInputs)]
/// #[cozy(entrypoint = "run")]
/// struct MissingChoiceAttr {
///     mode: Mode,
/// }
/// ```
///
/// Using bare `#[cozy(choice, default)]` on a `ModelChoice` enum without a `#[default]` variant
/// fails at compile time so `"default"` is never silently omitted from `cozy.package/1`:
///
/// ```compile_fail
/// use cozy_plugin_spec::{ModelChoice, ModelInputs};
///
/// #[derive(Clone, Copy, Debug, PartialEq, Eq, ModelChoice)]
/// enum Mode {
///     Fast,
///     Full,
/// }
///
/// impl Default for Mode {
///     fn default() -> Self {
///         Self::Fast
///     }
/// }
///
/// #[derive(ModelInputs)]
/// #[cozy(entrypoint = "run")]
/// struct MissingDefaultAttr {
///     #[cozy(choice, default)]
///     mode: Mode,
/// }
/// ```
///
/// Non-null defaults on `Option<T>` `#[cozy(choice)]` fields are rejected at compile time (use a
/// non-`Option` field when a non-null default variant is desired):
///
/// ```compile_fail
/// use cozy_plugin_spec::{ModelChoice, ModelInputs};
///
/// #[derive(Clone, Copy, Debug, PartialEq, Eq, ModelChoice)]
/// enum Mode {
///     Fast,
///     Full,
/// }
///
/// #[derive(ModelInputs)]
/// #[cozy(entrypoint = "run")]
/// struct OptionWithNonNullDefault {
///     #[cozy(choice, default = "fast")]
///     mode: Option<Mode>,
/// }
/// ```
pub trait ModelChoice: Copy + Sized + 'static {
    /// Allowed canonical wire strings in variant declaration order.
    const CHOICES: &'static [&'static str];

    /// Canonical wire string of the `#[default]` variant, when declared.
    const DEFAULT_WIRE: Option<&'static str> = None;

    /// Optional per-variant UI display metadata projected into `extra.options`
    /// (`label` -> `words`, `description` -> `description`).
    const OPTION_META: &'static [ChoiceOptionSpec] = &[];

    /// Canonical wire string representation of `self`.
    fn as_wire_str(self) -> &'static str;

    /// Strictly parse a canonical wire string for `field`, returning
    /// [`SchemaError::InvalidChoiceStr`] when `raw` is not in [`Self::CHOICES`].
    fn from_wire_str(field: &str, raw: &str) -> Result<Self, SchemaError>;
}

/// Runtime field schema descriptor derived via [`InputFieldSchema`] trait classification
/// (`API-REVISION.md` A8 — never by fragile syntactic type-name matching alone).
#[derive(Clone, Debug, PartialEq)]
pub struct RuntimeFieldSpec {
    pub name: &'static str,
    pub aliases: &'static [&'static str],
    pub doc: &'static str,
    pub type_json: serde_json::Value,
    pub required: bool,
    pub default: Option<serde_json::Value>,
    pub media_kind: Option<MediaKind>,
    pub is_prompt: bool,
    pub is_list: bool,
    pub advanced: bool,
    pub prose: bool,
    pub hidden: bool,
}

/// Trait-based field classification for `#[derive(ModelInputs)]` (`API-REVISION.md` A8).
///
/// Any primitive, type alias (`Seed`, `Steps`), or facade type (`Prompt`, `Image`, `Video`,
/// `Audio`, `Mask`, `Loras`, `Canvas`, `TilePolicy`, `Bounded<T, N>`) advertises its canonical
/// wire schema, parsing, validation, and staged-media resolution through this trait rather than
/// syntactic type-name matching in `cozy-inputs-derive`.
pub trait InputFieldSchema: Sized {
    /// Whether this type is a [`ModelChoice`] enum (set to `true` by `#[derive(ModelChoice)]`).
    const IS_MODEL_CHOICE: bool = false;

    /// Canonical JSON wire type descriptor for this field type.
    fn field_type_json() -> serde_json::Value;

    /// Whether `null` / omission is accepted as `None`.
    fn is_optional() -> bool {
        false
    }

    /// Whether this field is an ordered sequence / bounded list.
    fn is_list() -> bool {
        false
    }

    /// Whether this field carries a structured prompt (text + optional references).
    fn is_prompt() -> bool {
        false
    }

    /// Media modality carried by this field (if it is an image/video/audio artifact or list thereof).
    fn media_kind() -> Option<MediaKind> {
        None
    }

    /// Parse a single wire JSON value into `Self`.
    fn parse_wire_field(field: &str, value: serde_json::Value) -> Result<Self, SchemaError>;

    /// Validate domain invariants on `self` (e.g. finiteness, bounds, safe artifact IDs).
    fn validate_field(&self, _field: &str) -> Result<(), SchemaError> {
        Ok(())
    }

    /// Resolve any embedded staged media references against `staged`.
    fn resolve_staged_field(
        &mut self,
        _field: &str,
        _allowed_kinds: &[MediaKind],
        _staged: &StagedInputs,
    ) -> Result<(), SchemaError> {
        Ok(())
    }

    /// Check integer range constraint (`#[cozy(range(min..=max))]`) via trait dispatch.
    fn check_range_i64_field(&self, field: &str, _min: i64, _max: i64) -> Result<(), SchemaError> {
        Err(SchemaError::InvalidType {
            field: field.to_owned(),
            message: "integer range constraint is not supported for this field type".into(),
        })
    }

    /// Check floating-point range constraint (`#[cozy(range(min..=max))]`) via trait dispatch.
    fn check_range_f64_field(&self, field: &str, _min: f64, _max: f64) -> Result<(), SchemaError> {
        Err(SchemaError::InvalidType {
            field: field.to_owned(),
            message: "float range constraint is not supported for this field type".into(),
        })
    }

    /// Check maximum collection/reference item count (`#[cozy(max_items = N)]`) via trait dispatch.
    fn check_max_items_field(&self, field: &str, _max_items: usize) -> Result<(), SchemaError> {
        Err(SchemaError::InvalidType {
            field: field.to_owned(),
            message: "max_items constraint is not supported for this field type".into(),
        })
    }
}

fn static_field_type_to_json(ty: FieldType) -> serde_json::Value {
    match ty {
        FieldType::String => serde_json::json!("string"),
        FieldType::Bool => serde_json::json!("bool"),
        FieldType::I64 => serde_json::json!("int"),
        FieldType::U64 | FieldType::Seed => serde_json::json!("uint"),
        FieldType::F64 => serde_json::json!("float"),
        FieldType::Prompt => serde_json::json!({ "prompt": {} }),
        FieldType::AspectRatio => serde_json::json!("aspect_ratio"),
        FieldType::ImageFormat => serde_json::json!({ "literal": ["png", "webp", "jpeg"] }),
        FieldType::StagedMedia(kind) => serde_json::json!({ "asset": kind.as_str() }),
        FieldType::List(inner) => serde_json::json!({ "list": static_field_type_to_json(*inner) }),
        FieldType::MapStringToF64List => {
            serde_json::json!({ "map": { "key": "string", "value": { "list": "float" } } })
        }
        FieldType::Json => serde_json::json!("json"),
    }
}

fn runtime_spec_from_static(f: &InputFieldSpec) -> RuntimeFieldSpec {
    let type_json = f
        .type_json
        .and_then(|raw| serde_json::from_str(raw).ok())
        .unwrap_or_else(|| static_field_type_to_json(f.ty));
    let media_kind = match f.ty {
        FieldType::StagedMedia(k) => Some(k),
        FieldType::List(inner) => match *inner {
            FieldType::StagedMedia(k) => Some(k),
            _ => None,
        },
        _ => None,
    };
    RuntimeFieldSpec {
        name: f.name,
        aliases: f.aliases,
        doc: f.doc,
        type_json,
        required: f.required,
        default: f.default.map(|d| d.to_json()),
        media_kind,
        is_prompt: matches!(f.ty, FieldType::Prompt),
        is_list: matches!(f.ty, FieldType::List(_)),
        advanced: f.advanced,
        prose: f.prose,
        hidden: f.hidden,
    }
}

macro_rules! impl_int_field_schema {
    ($json:literal, $($ty:ty),+ $(,)?) => {
        $(
            impl InputFieldSchema for $ty {
                fn field_type_json() -> serde_json::Value {
                    serde_json::json!($json)
                }
                fn parse_wire_field(field: &str, value: serde_json::Value) -> Result<Self, SchemaError> {
                    __private::deserialize_field::<Self>(field, value)
                }
                fn check_range_i64_field(&self, field: &str, min: i64, max: i64) -> Result<(), SchemaError> {
                    __private::check_range_i128(field, *self as i128, min, max)
                }
                fn check_range_f64_field(&self, field: &str, min: f64, max: f64) -> Result<(), SchemaError> {
                    __private::check_range_f64(field, *self as f64, min, max)
                }
            }
        )+
    };
}

impl_int_field_schema!("int", i8, i16, i32, i64, isize);
impl_int_field_schema!("uint", u8, u16, u32, u64, usize);

impl InputFieldSchema for bool {
    fn field_type_json() -> serde_json::Value {
        serde_json::json!("bool")
    }
    fn parse_wire_field(field: &str, value: serde_json::Value) -> Result<Self, SchemaError> {
        __private::deserialize_field::<Self>(field, value)
    }
}

impl InputFieldSchema for String {
    fn field_type_json() -> serde_json::Value {
        serde_json::json!("string")
    }
    fn parse_wire_field(field: &str, value: serde_json::Value) -> Result<Self, SchemaError> {
        __private::deserialize_field::<Self>(field, value)
    }
}

impl InputFieldSchema for f32 {
    fn field_type_json() -> serde_json::Value {
        serde_json::json!("float")
    }
    fn parse_wire_field(field: &str, value: serde_json::Value) -> Result<Self, SchemaError> {
        let v = __private::deserialize_field::<Self>(field, value)?;
        __private::check_finite_f64(field, f64::from(v))?;
        Ok(v)
    }
    fn validate_field(&self, field: &str) -> Result<(), SchemaError> {
        __private::check_finite_f64(field, f64::from(*self))
    }
    fn check_range_f64_field(&self, field: &str, min: f64, max: f64) -> Result<(), SchemaError> {
        __private::check_range_f64(field, f64::from(*self), min, max)
    }
}

impl InputFieldSchema for f64 {
    fn field_type_json() -> serde_json::Value {
        serde_json::json!("float")
    }
    fn parse_wire_field(field: &str, value: serde_json::Value) -> Result<Self, SchemaError> {
        let v = __private::deserialize_field::<Self>(field, value)?;
        __private::check_finite_f64(field, v)?;
        Ok(v)
    }
    fn validate_field(&self, field: &str) -> Result<(), SchemaError> {
        __private::check_finite_f64(field, *self)
    }
    fn check_range_f64_field(&self, field: &str, min: f64, max: f64) -> Result<(), SchemaError> {
        __private::check_range_f64(field, *self, min, max)
    }
}

impl InputFieldSchema for PromptInput {
    fn field_type_json() -> serde_json::Value {
        serde_json::json!({ "prompt": {} })
    }
    fn is_prompt() -> bool {
        true
    }
    fn parse_wire_field(field: &str, value: serde_json::Value) -> Result<Self, SchemaError> {
        PromptInput::from_wire_value(field, value)
    }
    fn validate_field(&self, field: &str) -> Result<(), SchemaError> {
        self.validate_refs(field)
    }
    fn resolve_staged_field(
        &mut self,
        field: &str,
        allowed_kinds: &[MediaKind],
        staged: &StagedInputs,
    ) -> Result<(), SchemaError> {
        self.resolve_staged(field, allowed_kinds, staged)
    }
    fn check_max_items_field(&self, field: &str, max_items: usize) -> Result<(), SchemaError> {
        __private::check_max_items(field, self.references.len(), max_items)
    }
}

impl InputFieldSchema for AspectRatio {
    fn field_type_json() -> serde_json::Value {
        serde_json::json!("aspect_ratio")
    }
    fn parse_wire_field(field: &str, value: serde_json::Value) -> Result<Self, SchemaError> {
        __private::parse_aspect_ratio(field, value)
    }
}

impl InputFieldSchema for ImageFormat {
    fn field_type_json() -> serde_json::Value {
        serde_json::json!({ "literal": ["png", "webp", "jpeg"] })
    }
    fn parse_wire_field(field: &str, value: serde_json::Value) -> Result<Self, SchemaError> {
        __private::deserialize_field::<Self>(field, value)
    }
}

impl InputFieldSchema for StagedMedia {
    fn field_type_json() -> serde_json::Value {
        serde_json::json!({ "asset": "media" })
    }
    fn parse_wire_field(field: &str, value: serde_json::Value) -> Result<Self, SchemaError> {
        StagedMedia::from_wire_value(field, value)
    }
    fn validate_field(&self, field: &str) -> Result<(), SchemaError> {
        self.validate_ref(field)
    }
    fn resolve_staged_field(
        &mut self,
        field: &str,
        allowed_kinds: &[MediaKind],
        staged: &StagedInputs,
    ) -> Result<(), SchemaError> {
        if allowed_kinds.len() == 1 {
            self.resolve(field, allowed_kinds[0], staged)
        } else {
            self.resolve_any_of(field, allowed_kinds, staged)
        }
    }
}

impl InputFieldSchema for serde_json::Value {
    fn field_type_json() -> serde_json::Value {
        serde_json::json!("json")
    }
    fn parse_wire_field(_field: &str, value: serde_json::Value) -> Result<Self, SchemaError> {
        Ok(value)
    }
}

impl<T: InputFieldSchema> InputFieldSchema for Option<T> {
    fn field_type_json() -> serde_json::Value {
        serde_json::json!({ "union": ["null", T::field_type_json()] })
    }
    fn is_optional() -> bool {
        true
    }
    fn is_list() -> bool {
        T::is_list()
    }
    fn is_prompt() -> bool {
        T::is_prompt()
    }
    fn media_kind() -> Option<MediaKind> {
        T::media_kind()
    }
    fn parse_wire_field(field: &str, value: serde_json::Value) -> Result<Self, SchemaError> {
        match value {
            serde_json::Value::Null => Ok(None),
            other => T::parse_wire_field(field, other).map(Some),
        }
    }
    fn validate_field(&self, field: &str) -> Result<(), SchemaError> {
        if let Some(inner) = self {
            inner.validate_field(field)?;
        }
        Ok(())
    }
    fn resolve_staged_field(
        &mut self,
        field: &str,
        allowed_kinds: &[MediaKind],
        staged: &StagedInputs,
    ) -> Result<(), SchemaError> {
        if let Some(inner) = self {
            inner.resolve_staged_field(field, allowed_kinds, staged)?;
        }
        Ok(())
    }
    fn check_range_i64_field(&self, field: &str, min: i64, max: i64) -> Result<(), SchemaError> {
        if let Some(inner) = self {
            inner.check_range_i64_field(field, min, max)?;
        }
        Ok(())
    }
    fn check_range_f64_field(&self, field: &str, min: f64, max: f64) -> Result<(), SchemaError> {
        if let Some(inner) = self {
            inner.check_range_f64_field(field, min, max)?;
        }
        Ok(())
    }
    fn check_max_items_field(&self, field: &str, max_items: usize) -> Result<(), SchemaError> {
        if let Some(inner) = self {
            inner.check_max_items_field(field, max_items)?;
        }
        Ok(())
    }
}

impl<T: InputFieldSchema> InputFieldSchema for Vec<T> {
    fn field_type_json() -> serde_json::Value {
        serde_json::json!({ "list": T::field_type_json() })
    }
    fn is_list() -> bool {
        true
    }
    fn media_kind() -> Option<MediaKind> {
        T::media_kind()
    }
    fn parse_wire_field(field: &str, value: serde_json::Value) -> Result<Self, SchemaError> {
        match value {
            serde_json::Value::Array(items) => items
                .into_iter()
                .enumerate()
                .map(|(i, v)| T::parse_wire_field(&format!("{field}[{i}]"), v))
                .collect(),
            other => Err(SchemaError::InvalidType {
                field: field.to_owned(),
                message: format!(
                    "expected array, got {}",
                    crate::types::json_type_name(&other)
                ),
            }),
        }
    }
    fn validate_field(&self, field: &str) -> Result<(), SchemaError> {
        for (i, item) in self.iter().enumerate() {
            item.validate_field(&format!("{field}[{i}]"))?;
        }
        Ok(())
    }
    fn resolve_staged_field(
        &mut self,
        field: &str,
        allowed_kinds: &[MediaKind],
        staged: &StagedInputs,
    ) -> Result<(), SchemaError> {
        for (i, item) in self.iter_mut().enumerate() {
            item.resolve_staged_field(&format!("{field}[{i}]"), allowed_kinds, staged)?;
        }
        Ok(())
    }
    fn check_range_i64_field(&self, field: &str, min: i64, max: i64) -> Result<(), SchemaError> {
        for item in self {
            item.check_range_i64_field(field, min, max)?;
        }
        Ok(())
    }
    fn check_range_f64_field(&self, field: &str, min: f64, max: f64) -> Result<(), SchemaError> {
        for item in self {
            item.check_range_f64_field(field, min, max)?;
        }
        Ok(())
    }
    fn check_max_items_field(&self, field: &str, max_items: usize) -> Result<(), SchemaError> {
        __private::check_max_items(field, self.len(), max_items)
    }
}

impl InputFieldSchema for BTreeMap<String, Vec<f64>> {
    fn field_type_json() -> serde_json::Value {
        serde_json::json!({ "map": { "key": "string", "value": { "list": "float" } } })
    }
    fn parse_wire_field(field: &str, value: serde_json::Value) -> Result<Self, SchemaError> {
        __private::deserialize_field::<Self>(field, value)
    }
}

impl InputFieldSchema for HashMap<String, Vec<f64>> {
    fn field_type_json() -> serde_json::Value {
        serde_json::json!({ "map": { "key": "string", "value": { "list": "float" } } })
    }
    fn parse_wire_field(field: &str, value: serde_json::Value) -> Result<Self, SchemaError> {
        __private::deserialize_field::<Self>(field, value)
    }
}

/// Single-source-of-truth contract for a model entrypoint's typed inputs.
///
/// Implemented automatically by `#[derive(ModelInputs)]`.
pub trait ModelInputs: Sized {
    /// Entrypoint function name (e.g. `"generate"`, `"image"`, `"upscale"`).
    const ENTRYPOINT: &'static str;

    /// Human-readable one-line summary for this entrypoint.
    const SUMMARY: &'static str;

    /// Complete static list of declared wire input fields (including flattened fields).
    const FIELDS: &'static [InputFieldSpec];

    /// Retired wire keys that fail loudly with explicit refusal messages.
    const RETIRED_FIELDS: &'static [RetiredFieldSpec];

    /// Optional entrypoint-level canvas policy override.
    const CANVAS: Option<CanvasPolicy>;

    /// `#[must_use]` destructurable struct holding every declared field so crates enabling
    /// `#![deny(unused_variables)]` fail to compile if any advertised field goes unwired.
    type Consumed;

    /// Strictly parse a wire JSON object:
    /// - Refuses retired keys with their explicit reason;
    /// - Refuses unknown keys (`deny_unknown_fields`);
    /// - Accepts declared aliases (rejecting ambiguous canonical+alias duplicates);
    /// - Validates finiteness, ranges, choices, max items, and staged media ref syntax.
    fn from_wire_value(value: serde_json::Value) -> Result<Self, SchemaError>;

    /// Serialize `self` into its canonical wire JSON object (zero caller `serde` dependency).
    fn to_wire_value(&self) -> Result<serde_json::Value, SchemaError>;

    /// Validate all declared invariants (finiteness, ranges, choices, max items, staged refs).
    fn validate(&self) -> Result<(), SchemaError>;

    /// Resolve every `StagedMedia` / `PromptInput` reference against `staged`.
    fn resolve_staged(&mut self, staged: &StagedInputs) -> Result<(), SchemaError>;

    /// Consume `self` into its exhaustive `#[must_use]` `<Name>Fields` struct.
    ///
    /// Combined with `#![deny(unused_variables)]`, advertising an input field without wiring it
    /// into execution becomes a compile error:
    ///
    /// ```compile_fail
    /// #![deny(unused_variables)]
    /// use cozy_plugin_spec::ModelInputs;
    ///
    /// #[derive(ModelInputs)]
    /// #[cozy(entrypoint = "generate")]
    /// struct Inputs {
    ///     prompt: String,
    ///     #[cozy(default = 20)]
    ///     steps: u32,
    /// }
    ///
    /// fn run(inputs: Inputs) -> String {
    ///     let InputsFields { prompt, steps } = inputs.into_fields();
    ///     prompt // `steps` is unused -> compile error
    /// }
    /// ```
    ///
    /// Declaring a retired key that overlaps an active field is also rejected at compile time:
    ///
    /// ```compile_fail
    /// use cozy_plugin_spec::ModelInputs;
    ///
    /// #[derive(ModelInputs)]
    /// #[cozy(entrypoint = "generate", retired("steps" => "Retired"))]
    /// struct BadInputs {
    ///     steps: u32,
    /// }
    /// ```
    fn into_fields(self) -> Self::Consumed;

    /// Runtime trait-classified field schemas (preferring [`InputFieldSchema`] over syntactic
    /// type names) (`API-REVISION.md` A8).
    fn runtime_fields() -> Vec<RuntimeFieldSpec> {
        Self::FIELDS.iter().map(runtime_spec_from_static).collect()
    }

    /// Canonical JSON wire schema derived directly from this `ModelInputs` declaration.
    fn wire_schema_json() -> serde_json::Value {
        let fields: Vec<serde_json::Value> = Self::runtime_fields()
            .into_iter()
            .map(|f| {
                let mut m = serde_json::Map::new();
                m.insert("name".into(), serde_json::Value::String(f.name.to_owned()));
                m.insert("type".into(), f.type_json);
                m.insert("required".into(), serde_json::Value::Bool(f.required));
                if let Some(default) = f.default {
                    m.insert("default".into(), default);
                }
                if !f.aliases.is_empty() {
                    m.insert("aliases".into(), serde_json::json!(f.aliases));
                }
                if !f.doc.is_empty() {
                    m.insert("doc".into(), serde_json::Value::String(f.doc.to_owned()));
                }
                if let Some(kind) = f.media_kind {
                    m.insert(
                        "media_kind".into(),
                        serde_json::Value::String(kind.as_str().to_owned()),
                    );
                }
                if f.advanced {
                    m.insert("advanced".into(), serde_json::Value::Bool(true));
                }
                if f.prose {
                    m.insert("prose".into(), serde_json::Value::Bool(true));
                }
                if f.hidden {
                    m.insert("hidden".into(), serde_json::Value::Bool(true));
                }
                serde_json::Value::Object(m)
            })
            .collect();
        let mut root = serde_json::Map::new();
        root.insert(
            "entrypoint".into(),
            serde_json::Value::String(Self::ENTRYPOINT.to_owned()),
        );
        if !Self::SUMMARY.is_empty() {
            root.insert(
                "summary".into(),
                serde_json::Value::String(Self::SUMMARY.to_owned()),
            );
        }
        root.insert("fields".into(), serde_json::Value::Array(fields));
        if !Self::RETIRED_FIELDS.is_empty() {
            let mut retired = serde_json::Map::new();
            for r in Self::RETIRED_FIELDS {
                retired.insert(
                    r.name.to_owned(),
                    serde_json::Value::String(r.reason.to_owned()),
                );
            }
            root.insert("retired_fields".into(), serde_json::Value::Object(retired));
        }
        if let Some(c) = Self::CANVAS {
            root.insert(
                "canvas".into(),
                serde_json::json!({
                    "grid": c.grid,
                    "min_side": c.min_side,
                    "max_side": c.max_side,
                    "max_mp": c.max_mp,
                    "default_mp": c.default_mp,
                }),
            );
        }
        serde_json::Value::Object(root)
    }
}

/// Helper trait implemented by structs that can be embedded via `#[cozy(flatten)]`.
///
/// Automatically implemented by `#[derive(ModelInputs)]` and implemented for [`crate::CanvasInput`].
pub trait FlattenInputs: Sized {
    /// Fields contributed by this flattened struct.
    const FLATTENED_FIELDS: &'static [InputFieldSpec];

    /// Retired keys contributed by this flattened struct.
    const FLATTENED_RETIRED: &'static [RetiredFieldSpec] = &[];

    /// Extract and remove this struct's keys from `map` and parse `Self`.
    fn take_from_wire_map(
        entrypoint: &'static str,
        map: &mut serde_json::Map<String, serde_json::Value>,
    ) -> Result<Self, SchemaError>;

    /// Insert this struct's canonical wire fields into `map`.
    fn write_to_wire_map(
        &self,
        map: &mut serde_json::Map<String, serde_json::Value>,
    ) -> Result<(), SchemaError>;

    /// Validate invariants on the flattened struct.
    fn validate_flattened(&self) -> Result<(), SchemaError>;

    /// Resolve staged media references inside the flattened struct.
    fn resolve_staged_flattened(&mut self, staged: &StagedInputs) -> Result<(), SchemaError>;

    /// Runtime trait-classified field schemas contributed by this flattened struct.
    fn flattened_runtime_fields() -> Vec<RuntimeFieldSpec> {
        Self::FLATTENED_FIELDS
            .iter()
            .map(runtime_spec_from_static)
            .collect()
    }
}

/// Private runtime helpers invoked by code generated by `#[derive(ModelInputs)]` and
/// `#[derive(ModelChoice)]`. Not part of the public semver API.
#[doc(hidden)]
pub mod __private {
    pub use serde;
    pub use serde_json;

    use std::marker::PhantomData;

    use serde::Serialize;
    use serde::de::DeserializeOwned;
    use serde_json::{Map, Value};

    use super::{InputFieldSchema, ModelChoice};
    use crate::error::SchemaError;
    use crate::types::{
        AspectRatio, MediaKind, PromptInput, StagedInputs, StagedMedia, json_type_name,
    };

    /// Compile-time string equality check used for `const` validation of string defaults on
    /// `#[cozy(choice)]` fields.
    pub const fn const_str_eq(a: &str, b: &str) -> bool {
        let ab = a.as_bytes();
        let bb = b.as_bytes();
        if ab.len() != bb.len() {
            return false;
        }
        let mut i = 0;
        while i < ab.len() {
            if ab[i] != bb[i] {
                return false;
            }
            i += 1;
        }
        true
    }

    /// Compile-time membership test for `#[cozy(choice, default = "...")]` string literals.
    pub const fn const_choices_contain(choices: &[&str], value: &str) -> bool {
        let mut i = 0;
        while i < choices.len() {
            if const_str_eq(choices[i], value) {
                return true;
            }
            i += 1;
        }
        false
    }

    /// Encode one [`ModelChoice`] enum value into its canonical JSON wire string.
    pub fn encode_model_choice<T: ModelChoice>(val: T) -> Value {
        Value::String(val.as_wire_str().to_owned())
    }

    /// Encode a slice of [`ModelChoice`] enum values into a JSON array of wire strings.
    pub fn encode_vec_model_choice<T: ModelChoice>(vals: &[T]) -> Value {
        Value::Array(vals.iter().copied().map(encode_model_choice).collect())
    }

    /// Parse one wire JSON string into a [`ModelChoice`] enum, returning
    /// [`SchemaError::InvalidChoiceStr`] on unrecognized choices and [`SchemaError::InvalidType`]
    /// on non-string values.
    pub fn parse_model_choice<T: ModelChoice>(
        field: &str,
        value: Value,
    ) -> Result<T, SchemaError> {
        match value {
            Value::String(s) => T::from_wire_str(field, &s),
            other => Err(SchemaError::InvalidType {
                field: field.to_owned(),
                message: format!("expected string, got {}", json_type_name(&other)),
            }),
        }
    }

    /// Parse an optional wire JSON string (`null` or string) into `Option<T: ModelChoice>`.
    pub fn parse_opt_model_choice<T: ModelChoice>(
        field: &str,
        value: Value,
    ) -> Result<Option<T>, SchemaError> {
        match value {
            Value::Null => Ok(None),
            other => parse_model_choice::<T>(field, other).map(Some),
        }
    }

    /// Parse a wire JSON array of strings into `Vec<T: ModelChoice>`.
    pub fn parse_vec_model_choice<T: ModelChoice>(
        field: &str,
        value: Value,
    ) -> Result<Vec<T>, SchemaError> {
        match value {
            Value::Array(items) => items
                .into_iter()
                .enumerate()
                .map(|(i, v)| parse_model_choice::<T>(&format!("{field}[{i}]"), v))
                .collect(),
            other => Err(SchemaError::InvalidType {
                field: field.to_owned(),
                message: format!("expected array, got {}", json_type_name(&other)),
            }),
        }
    }

    /// Parse an optional wire JSON array (`null` or array) into `Option<Vec<T: ModelChoice>>`.
    pub fn parse_opt_vec_model_choice<T: ModelChoice>(
        field: &str,
        value: Value,
    ) -> Result<Option<Vec<T>>, SchemaError> {
        match value {
            Value::Null => Ok(None),
            other => parse_vec_model_choice::<T>(field, other).map(Some),
        }
    }

    /// Compile-time autoref guard catching `ModelInputs` fields whose leaf type implements
    /// [`ModelChoice`] without `#[cozy(choice)]`, while allowing arbitrary non-`InputFieldSchema`
    /// `DeserializeOwned` structs (e.g. `EditFrame`) cleanly.
    pub struct NotModelChoiceProbe<T>(pub PhantomData<fn() -> T>);

    /// Sentinel returned when a `ModelChoice` enum is used in `#[derive(ModelInputs)]` without
    /// `#[cozy(choice)]`.
    pub struct MissingCozyChoiceAttr;

    #[diagnostic::on_unimplemented(
        message = "field uses a `#[derive(ModelChoice)]` enum without `#[cozy(choice)]`",
        note = "add `#[cozy(choice)]` so choices and schema metadata are emitted"
    )]
    pub trait RequiresCozyChoiceAttr {}

    impl RequiresCozyChoiceAttr for () {}

    #[inline(always)]
    pub fn require_not_unannotated_model_choice<T: RequiresCozyChoiceAttr>(_: T) {}

    pub trait RejectUnannotatedModelChoice {
        fn check_not_model_choice(&self) -> MissingCozyChoiceAttr;
    }

    impl<T: ModelChoice> RejectUnannotatedModelChoice for &NotModelChoiceProbe<T> {
        #[inline(always)]
        fn check_not_model_choice(&self) -> MissingCozyChoiceAttr {
            MissingCozyChoiceAttr
        }
    }

    pub trait AllowNonModelChoice {
        fn check_not_model_choice(&self);
    }

    impl<T> AllowNonModelChoice for NotModelChoiceProbe<T> {
        #[inline(always)]
        fn check_not_model_choice(&self) {}
    }

    /// Encode one typed input field into wire JSON (used by generated `ModelInputs::to_wire_value`).
    pub fn encode_wire_field<T: Serialize>(field: &str, val: &T) -> Result<Value, SchemaError> {
        serde_json::to_value(val).map_err(|e| SchemaError::InvalidType {
            field: field.to_owned(),
            message: e.to_string(),
        })
    }

    /// Autoref probe enabling trait-based `InputFieldSchema` dispatch with zero-break fallback
    /// for plain `DeserializeOwned` custom types (`API-REVISION.md` A8).
    pub struct SchemaProbe<T>(pub PhantomData<fn() -> T>);

    pub trait SpecializedFieldSchema<T> {
        fn field_type_json(&self) -> Value;
        fn media_kind(&self) -> Option<MediaKind>;
        fn is_prompt(&self) -> bool;
        fn is_list(&self) -> bool;
        fn parse_wire(&self, field: &str, value: Value) -> Result<T, SchemaError>;
        fn validate_wire(&self, field: &str, val: &T) -> Result<(), SchemaError>;
        fn resolve_staged_wire(
            &self,
            field: &str,
            val: &mut T,
            allowed: &[MediaKind],
            staged: &StagedInputs,
        ) -> Result<(), SchemaError>;
        fn check_range_i64_wire(
            &self,
            field: &str,
            val: &T,
            min: i64,
            max: i64,
        ) -> Result<(), SchemaError>;
        fn check_range_f64_wire(
            &self,
            field: &str,
            val: &T,
            min: f64,
            max: f64,
        ) -> Result<(), SchemaError>;
        fn check_max_items_wire(
            &self,
            field: &str,
            val: &T,
            max_items: usize,
        ) -> Result<(), SchemaError>;
    }

    impl<T: InputFieldSchema> SpecializedFieldSchema<T> for &SchemaProbe<T> {
        fn field_type_json(&self) -> Value {
            T::field_type_json()
        }
        fn media_kind(&self) -> Option<MediaKind> {
            T::media_kind()
        }
        fn is_prompt(&self) -> bool {
            T::is_prompt()
        }
        fn is_list(&self) -> bool {
            T::is_list()
        }
        fn parse_wire(&self, field: &str, value: Value) -> Result<T, SchemaError> {
            T::parse_wire_field(field, value)
        }
        fn validate_wire(&self, field: &str, val: &T) -> Result<(), SchemaError> {
            val.validate_field(field)
        }
        fn resolve_staged_wire(
            &self,
            field: &str,
            val: &mut T,
            allowed: &[MediaKind],
            staged: &StagedInputs,
        ) -> Result<(), SchemaError> {
            val.resolve_staged_field(field, allowed, staged)
        }
        fn check_range_i64_wire(
            &self,
            field: &str,
            val: &T,
            min: i64,
            max: i64,
        ) -> Result<(), SchemaError> {
            val.check_range_i64_field(field, min, max)
        }
        fn check_range_f64_wire(
            &self,
            field: &str,
            val: &T,
            min: f64,
            max: f64,
        ) -> Result<(), SchemaError> {
            val.check_range_f64_field(field, min, max)
        }
        fn check_max_items_wire(
            &self,
            field: &str,
            val: &T,
            max_items: usize,
        ) -> Result<(), SchemaError> {
            val.check_max_items_field(field, max_items)
        }
    }

    pub trait FallbackFieldSchema<T> {
        fn field_type_json(&self) -> Value;
        fn media_kind(&self) -> Option<MediaKind>;
        fn is_prompt(&self) -> bool;
        fn is_list(&self) -> bool;
        fn parse_wire(&self, field: &str, value: Value) -> Result<T, SchemaError>;
        fn validate_wire(&self, field: &str, val: &T) -> Result<(), SchemaError>;
        fn resolve_staged_wire(
            &self,
            field: &str,
            val: &mut T,
            allowed: &[MediaKind],
            staged: &StagedInputs,
        ) -> Result<(), SchemaError>;
        fn check_range_i64_wire(
            &self,
            field: &str,
            val: &T,
            min: i64,
            max: i64,
        ) -> Result<(), SchemaError>;
        fn check_range_f64_wire(
            &self,
            field: &str,
            val: &T,
            min: f64,
            max: f64,
        ) -> Result<(), SchemaError>;
        fn check_max_items_wire(
            &self,
            field: &str,
            val: &T,
            max_items: usize,
        ) -> Result<(), SchemaError>;
    }

    impl<T: DeserializeOwned> FallbackFieldSchema<T> for SchemaProbe<T> {
        fn field_type_json(&self) -> Value {
            serde_json::json!("json")
        }
        fn media_kind(&self) -> Option<MediaKind> {
            None
        }
        fn is_prompt(&self) -> bool {
            false
        }
        fn is_list(&self) -> bool {
            false
        }
        fn parse_wire(&self, field: &str, value: Value) -> Result<T, SchemaError> {
            deserialize_field::<T>(field, value)
        }
        fn validate_wire(&self, _field: &str, _val: &T) -> Result<(), SchemaError> {
            Ok(())
        }
        fn resolve_staged_wire(
            &self,
            _field: &str,
            _val: &mut T,
            _allowed: &[MediaKind],
            _staged: &StagedInputs,
        ) -> Result<(), SchemaError> {
            Ok(())
        }
        fn check_range_i64_wire(
            &self,
            field: &str,
            _val: &T,
            _min: i64,
            _max: i64,
        ) -> Result<(), SchemaError> {
            Err(SchemaError::InvalidType {
                field: field.to_owned(),
                message: "integer range constraint requires InputFieldSchema".into(),
            })
        }
        fn check_range_f64_wire(
            &self,
            field: &str,
            _val: &T,
            _min: f64,
            _max: f64,
        ) -> Result<(), SchemaError> {
            Err(SchemaError::InvalidType {
                field: field.to_owned(),
                message: "float range constraint requires InputFieldSchema".into(),
            })
        }
        fn check_max_items_wire(
            &self,
            field: &str,
            _val: &T,
            _max_items: usize,
        ) -> Result<(), SchemaError> {
            Err(SchemaError::InvalidType {
                field: field.to_owned(),
                message: "max_items constraint requires InputFieldSchema".into(),
            })
        }
    }

    pub fn take_field_or_alias(
        entrypoint: &'static str,
        map: &mut Map<String, Value>,
        canonical: &'static str,
        aliases: &[&'static str],
    ) -> Result<Option<Value>, SchemaError> {
        let mut found = map.remove(canonical);
        for &alias in aliases {
            if let Some(val) = map.remove(alias) {
                if found.is_some() {
                    return Err(SchemaError::DuplicateField {
                        entrypoint,
                        field: canonical.to_owned(),
                    });
                }
                found = Some(val);
            }
        }
        Ok(found)
    }

    pub fn deserialize_field<T: DeserializeOwned>(
        field: &str,
        value: Value,
    ) -> Result<T, SchemaError> {
        serde_json::from_value(value).map_err(|e| SchemaError::InvalidType {
            field: field.to_owned(),
            message: e.to_string(),
        })
    }

    pub fn parse_staged_media(field: &str, value: Value) -> Result<StagedMedia, SchemaError> {
        StagedMedia::from_wire_value(field, value)
    }

    pub fn parse_opt_staged_media(
        field: &str,
        value: Value,
    ) -> Result<Option<StagedMedia>, SchemaError> {
        match value {
            Value::Null => Ok(None),
            other => StagedMedia::from_wire_value(field, other).map(Some),
        }
    }

    pub fn parse_vec_staged_media(
        field: &str,
        value: Value,
    ) -> Result<Vec<StagedMedia>, SchemaError> {
        match value {
            Value::Array(items) => items
                .into_iter()
                .enumerate()
                .map(|(i, v)| StagedMedia::from_wire_value(&format!("{field}[{i}]"), v))
                .collect(),
            other => Err(SchemaError::InvalidType {
                field: field.to_owned(),
                message: format!(
                    "expected array of staged media references, got {}",
                    json_type_name(&other)
                ),
            }),
        }
    }

    pub fn parse_opt_vec_staged_media(
        field: &str,
        value: Value,
    ) -> Result<Option<Vec<StagedMedia>>, SchemaError> {
        match value {
            Value::Null => Ok(None),
            other => parse_vec_staged_media(field, other).map(Some),
        }
    }

    pub fn parse_prompt_input(field: &str, value: Value) -> Result<PromptInput, SchemaError> {
        PromptInput::from_wire_value(field, value)
    }

    pub fn parse_opt_prompt_input(
        field: &str,
        value: Value,
    ) -> Result<Option<PromptInput>, SchemaError> {
        match value {
            Value::Null => Ok(None),
            other => PromptInput::from_wire_value(field, other).map(Some),
        }
    }

    pub fn parse_aspect_ratio(field: &str, value: Value) -> Result<AspectRatio, SchemaError> {
        match value {
            Value::String(s) => AspectRatio::parse(&s),
            other => Err(SchemaError::InvalidType {
                field: field.to_owned(),
                message: format!(
                    "expected aspect ratio string, got {}",
                    json_type_name(&other)
                ),
            }),
        }
    }

    pub fn parse_opt_aspect_ratio(
        field: &str,
        value: Value,
    ) -> Result<Option<AspectRatio>, SchemaError> {
        match value {
            Value::Null => Ok(None),
            other => parse_aspect_ratio(field, other).map(Some),
        }
    }

    pub fn check_finite_f64(field: &str, value: f64) -> Result<(), SchemaError> {
        if !value.is_finite() {
            return Err(SchemaError::NonFiniteNumber {
                field: field.to_owned(),
                value,
            });
        }
        Ok(())
    }

    pub fn check_range_f64(field: &str, value: f64, min: f64, max: f64) -> Result<(), SchemaError> {
        check_finite_f64(field, value)?;
        if value < min || value > max {
            return Err(SchemaError::OutOfRangeF64 {
                field: field.to_owned(),
                value,
                min,
                max,
            });
        }
        Ok(())
    }

    pub fn check_range_i128(
        field: &str,
        value: i128,
        min: i64,
        max: i64,
    ) -> Result<(), SchemaError> {
        if value < i128::from(min) || value > i128::from(max) {
            let clamped = value.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
            return Err(SchemaError::OutOfRangeI64 {
                field: field.to_owned(),
                value: clamped,
                min,
                max,
            });
        }
        Ok(())
    }

    pub fn check_choices_str(
        field: &str,
        value: &str,
        choices: &'static [&'static str],
    ) -> Result<(), SchemaError> {
        if !choices.contains(&value) {
            return Err(SchemaError::InvalidChoiceStr {
                field: field.to_owned(),
                value: value.to_owned(),
                choices,
            });
        }
        Ok(())
    }

    pub fn check_choices_i128(
        field: &str,
        value: i128,
        choices: &'static [i64],
    ) -> Result<(), SchemaError> {
        let matched = i64::try_from(value).is_ok_and(|v| choices.contains(&v));
        if !matched {
            let clamped = value.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
            return Err(SchemaError::InvalidChoiceI64 {
                field: field.to_owned(),
                value: clamped,
                choices,
            });
        }
        Ok(())
    }

    pub fn check_max_items(field: &str, count: usize, max_items: usize) -> Result<(), SchemaError> {
        if count > max_items {
            return Err(SchemaError::TooManyItems {
                field: field.to_owned(),
                count,
                max_items,
            });
        }
        Ok(())
    }

    pub fn check_gt_f64(field: &str, value: f64, bound: f64) -> Result<(), SchemaError> {
        check_finite_f64(field, value)?;
        if !(value > bound) {
            return Err(SchemaError::OutOfRangeF64 {
                field: field.to_owned(),
                value,
                min: bound,
                max: f64::INFINITY,
            });
        }
        Ok(())
    }

    pub fn check_ge_f64(field: &str, value: f64, bound: f64) -> Result<(), SchemaError> {
        check_finite_f64(field, value)?;
        if value < bound {
            return Err(SchemaError::OutOfRangeF64 {
                field: field.to_owned(),
                value,
                min: bound,
                max: f64::INFINITY,
            });
        }
        Ok(())
    }

    pub fn check_le_f64(field: &str, value: f64, bound: f64) -> Result<(), SchemaError> {
        check_finite_f64(field, value)?;
        if value > bound {
            return Err(SchemaError::OutOfRangeF64 {
                field: field.to_owned(),
                value,
                min: f64::NEG_INFINITY,
                max: bound,
            });
        }
        Ok(())
    }

    pub fn check_ge_i128(field: &str, value: i128, bound: i64) -> Result<(), SchemaError> {
        if value < i128::from(bound) {
            let clamped = value.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
            return Err(SchemaError::OutOfRangeI64 {
                field: field.to_owned(),
                value: clamped,
                min: bound,
                max: i64::MAX,
            });
        }
        Ok(())
    }

    pub fn check_le_i128(field: &str, value: i128, bound: i64) -> Result<(), SchemaError> {
        if value > i128::from(bound) {
            let clamped = value.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
            return Err(SchemaError::OutOfRangeI64 {
                field: field.to_owned(),
                value: clamped,
                min: i64::MIN,
                max: bound,
            });
        }
        Ok(())
    }

    pub fn check_min_length(field: &str, len: usize, min_len: usize) -> Result<(), SchemaError> {
        if len < min_len {
            return Err(SchemaError::Custom {
                field: field.to_owned(),
                message: format!("length {len} is below minimum {min_len}"),
            });
        }
        Ok(())
    }
}
