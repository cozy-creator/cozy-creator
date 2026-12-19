//! Static model specifications and canonical `cozy.package/1` manifest JSON emission.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::error::SchemaError;
use crate::output::OutputKind;
use crate::traits::ModelInputs;
use crate::types::MediaKind;

/// Canonical manifest schema/format identifier emitted by [`ModelSpec::to_package_manifest_json`].
pub const PACKAGE_FORMAT: &str = "cozy.package/1";

/// Minimum Cozy runtime SemVer requirement emitted into generated `cozy.package/1` manifests.
pub const DEFAULT_COZY_REQ: &str = ">=0.29.0";

/// Native runtime executing a built-in Cozy model plugin.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeKind {
    /// Native Strassen diffusion / video DiT / vision worker (`cozy-runtime`).
    Strassen,
    /// Native libllama language / vision-language worker (`cozy-llama`).
    NativeLlm,
}

impl RuntimeKind {
    /// Canonical lowercase runtime name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Strassen => "strassen",
            Self::NativeLlm => "native_llm",
        }
    }
}

/// Resolution grid and megapixel bounds for a model or entrypoint canvas.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CanvasPolicy {
    pub grid: u32,
    pub min_side: u32,
    pub max_side: u32,
    pub max_mp: f64,
    pub default_mp: f64,
}

/// Role of a declared model weight slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlotKind {
    Checkpoint,
    Transformer,
    TextEncoder,
    Vae,
    AudioVae,
    Vocoder,
    Upsampler,
    Lora,
    ControlNet,
    VisionEncoder,
    Weights,
}

impl SlotKind {
    /// Canonical lowercase slot kind name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Checkpoint => "checkpoint",
            Self::Transformer => "transformer",
            Self::TextEncoder => "text_encoder",
            Self::Vae => "vae",
            Self::AudioVae => "audio_vae",
            Self::Vocoder => "vocoder",
            Self::Upsampler => "upsampler",
            Self::Lora => "lora",
            Self::ControlNet => "control_net",
            Self::VisionEncoder => "vision_encoder",
            Self::Weights => "weights",
        }
    }
}

/// One weight slot required or optionally loaded by a model plugin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotSpec {
    pub name: &'static str,
    pub kind: SlotKind,
    pub required: bool,
    pub lora_target: Option<&'static str>,
    pub default_ref: Option<&'static str>,
}

/// Native in-runtime prompt rewriter / upsampler configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NativeRewriterSpec {
    pub model_ref: &'static str,
    pub temperature: f32,
    pub max_tokens: u32,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub thinking: Option<bool>,
}

/// Prompting contract declared by a model plugin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PromptingSpec {
    pub dialect: &'static str,
    pub edit_first: bool,
    pub native_rewriter: Option<NativeRewriterSpec>,
    pub supports_negative: bool,
}

/// Retired wire field that fails loudly with an explicit refusal message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RetiredFieldSpec {
    pub name: &'static str,
    pub reason: &'static str,
}

impl RetiredFieldSpec {
    #[doc(hidden)]
    pub const __PLACEHOLDER: Self = Self {
        name: "",
        reason: "",
    };
}

/// Static wire type of one input field.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FieldType {
    String,
    Bool,
    I64,
    U64,
    F64,
    Prompt,
    AspectRatio,
    ImageFormat,
    Seed,
    StagedMedia(MediaKind),
    List(&'static FieldType),
    MapStringToF64List,
    Json,
}

/// Static validation constraint attached to one input field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FieldConstraint {
    RangeF64 {
        min: f64,
        max: f64,
    },
    RangeI64 {
        min: i64,
        max: i64,
    },
    ChoicesStr(&'static [&'static str]),
    ChoicesI64(&'static [i64]),
    StagedMedia {
        kind: MediaKind,
        max_items: Option<usize>,
    },
    MaxItems(usize),
}

/// Compile-time representable default value for an input field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DefaultValue {
    Null,
    Bool(bool),
    I64(i64),
    U64(u64),
    F64(f64),
    Str(&'static str),
    EmptyList,
    EmptyObject,
    EmptyPrompt,
}

impl DefaultValue {
    /// Convert this static default into its canonical JSON wire representation.
    pub fn to_json(self) -> Value {
        match self {
            Self::Null => Value::Null,
            Self::Bool(b) => Value::Bool(b),
            Self::I64(i) => json!(i),
            Self::U64(u) => json!(u),
            Self::F64(f) => json!(f),
            Self::Str(s) => Value::String(s.to_owned()),
            Self::EmptyList => Value::Array(Vec::new()),
            Self::EmptyObject => Value::Object(Map::new()),
            Self::EmptyPrompt => json!({ "text": "", "references": [] }),
        }
    }
}

/// Static schema descriptor for a single model input field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InputFieldSpec {
    pub name: &'static str,
    pub aliases: &'static [&'static str],
    pub doc: &'static str,
    pub ty: FieldType,
    pub required: bool,
    pub default: Option<DefaultValue>,
    pub constraints: &'static [FieldConstraint],
}

impl InputFieldSpec {
    #[doc(hidden)]
    pub const __PLACEHOLDER: Self = Self {
        name: "",
        aliases: &[],
        doc: "",
        ty: FieldType::Json,
        required: false,
        default: None,
        constraints: &[],
    };
}

/// Static descriptor for one callable entrypoint exposed by a model plugin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EntrypointSpec {
    pub name: &'static str,
    pub summary: &'static str,
    pub fields: &'static [InputFieldSpec],
    pub output: OutputKind,
    pub retired_fields: &'static [RetiredFieldSpec],
    pub canvas: Option<CanvasPolicy>,
}

/// Construct an [`EntrypointSpec`] directly from any `#[derive(ModelInputs)]` type so input
/// schemas are declared once and never duplicated across model crates and manifests.
pub const fn entrypoint_spec<T: ModelInputs>(output: OutputKind) -> EntrypointSpec {
    EntrypointSpec {
        name: T::ENTRYPOINT,
        summary: T::SUMMARY,
        fields: T::FIELDS,
        output,
        retired_fields: T::RETIRED_FIELDS,
        canvas: T::CANVAS,
    }
}

/// Single-source-of-truth specification for a Cozy model plugin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelSpec {
    pub id: &'static str,
    pub aliases: &'static [&'static str],
    pub release: &'static str,
    pub revision: u64,
    pub updated_at: &'static str,
    pub title: &'static str,
    pub summary: &'static str,
    pub runtime: RuntimeKind,
    pub entrypoints: &'static [EntrypointSpec],
    pub slots: &'static [SlotSpec],
    pub parallel_degrees: &'static [usize],
    pub canvas: Option<CanvasPolicy>,
    pub prompting: PromptingSpec,
    pub retired_fields: &'static [RetiredFieldSpec],
}

impl ModelSpec {
    /// Canonical `org/name` package identifier (`_/...` when `id` omits an org prefix).
    pub fn canonical_package_name(&self) -> String {
        if self.id.contains('/') {
            self.id.to_owned()
        } else {
            format!("_/{}", self.id)
        }
    }

    /// Short builtin family identifier without any `org/` prefix.
    pub fn family_name(&self) -> &str {
        self.id.split_once('/').map_or(self.id, |(_, name)| name)
    }

    /// Look up an entrypoint specification by name.
    pub fn entrypoint(&self, name: &str) -> Option<&EntrypointSpec> {
        self.entrypoints.iter().find(|ep| ep.name == name)
    }

    /// Whether `query` matches this model's canonical `id` (with or without `_/`) or any alias.
    pub fn matches_id(&self, query: &str) -> bool {
        let q = query.trim();
        if q.is_empty() {
            return false;
        }
        let q_short = q.strip_prefix("_/").unwrap_or(q);
        let id_short = self.id.strip_prefix("_/").unwrap_or(self.id);
        if q == self.id || q_short == id_short {
            return true;
        }
        self.aliases.iter().any(|&alias| {
            let alias_short = alias.strip_prefix("_/").unwrap_or(alias);
            q == alias || q_short == alias_short
        })
    }

    /// Fail loudly if `field` is retired at either package scope or entrypoint scope.
    pub fn check_retired_field(
        &self,
        entrypoint: Option<&str>,
        field: &str,
    ) -> Result<(), SchemaError> {
        let ep_name = entrypoint.unwrap_or(self.id);
        if let Some(ep) = entrypoint.and_then(|name| self.entrypoint(name))
            && let Some(ret) = ep.retired_fields.iter().find(|r| r.name == field)
        {
            return Err(SchemaError::RetiredField {
                entrypoint: ep.name,
                field: ret.name.to_owned(),
                reason: ret.reason.to_owned(),
            });
        }
        if let Some(ret) = self.retired_fields.iter().find(|r| r.name == field) {
            return Err(SchemaError::RetiredField {
                entrypoint: entrypoint
                    .and_then(|n| self.entrypoint(n).map(|ep| ep.name))
                    .unwrap_or(self.id),
                field: ret.name.to_owned(),
                reason: ret.reason.to_owned(),
            });
        }
        let _ = ep_name;
        Ok(())
    }

    /// Emit a canonical `cozy.package/1` manifest JSON document (zero legacy
    /// `cozy.package.interface/1` keys or `invocable` blocks).
    pub fn to_package_manifest_json(&self) -> Value {
        let mut root = Map::new();
        root.insert("format".into(), Value::String(PACKAGE_FORMAT.to_owned()));
        root.insert(
            "package".into(),
            Value::String(self.canonical_package_name()),
        );
        root.insert("release".into(), Value::String(self.release.to_owned()));
        root.insert("cozy".into(), Value::String(DEFAULT_COZY_REQ.to_owned()));
        root.insert(
            "family".into(),
            Value::String(self.family_name().to_owned()),
        );
        root.insert("summary".into(), Value::String(self.summary.to_owned()));

        let functions: Vec<Value> = self
            .entrypoints
            .iter()
            .map(|ep| self.emit_function_json(ep))
            .collect();
        root.insert("functions".into(), Value::Array(functions));

        root.insert("prompting".into(), self.emit_prompting_json());

        if !self.retired_fields.is_empty() {
            let mut retired = Map::new();
            for item in self.retired_fields {
                retired.insert(item.name.to_owned(), Value::String(item.reason.to_owned()));
            }
            root.insert("retired_fields".into(), Value::Object(retired));
        }

        Value::Object(root)
    }

    fn emit_function_json(&self, ep: &EntrypointSpec) -> Value {
        let mut func = Map::new();
        func.insert("name".into(), Value::String(ep.name.to_owned()));
        if !ep.summary.is_empty() {
            func.insert("description".into(), Value::String(ep.summary.to_owned()));
        }

        let models: Vec<Value> = self
            .slots
            .iter()
            .map(|slot| {
                let mut m = Map::new();
                m.insert("slot".into(), Value::String(slot.name.to_owned()));
                m.insert(
                    "path".into(),
                    Value::String(format!("{}.models.{}", ep.name, slot.name)),
                );
                m.insert("class".into(), Value::String(slot.kind.as_str().to_owned()));
                m.insert("required".into(), Value::Bool(slot.required));
                if !slot.required {
                    m.insert("on_demand".into(), Value::Bool(true));
                }
                if let Some(default_ref) = slot.default_ref {
                    m.insert("default".into(), Value::String(default_ref.to_owned()));
                }
                let loras = match slot.lora_target {
                    Some(target) => vec![Value::String(target.to_owned())],
                    None => Vec::new(),
                };
                m.insert("loras".into(), Value::Array(loras));
                Value::Object(m)
            })
            .collect();
        func.insert("models".into(), Value::Array(models));

        func.insert("prompting".into(), Value::String("default".to_owned()));

        let req_fields: Vec<Value> = ep.fields.iter().map(|f| self.emit_field_json(f)).collect();
        func.insert("request".into(), json!({ "fields": req_fields }));
        func.insert("result".into(), emit_result_json(ep.output));

        if !ep.retired_fields.is_empty() {
            let mut retired = Map::new();
            for item in ep.retired_fields {
                retired.insert(item.name.to_owned(), Value::String(item.reason.to_owned()));
            }
            func.insert("retired_fields".into(), Value::Object(retired));
        }

        if let Some(canvas) = ep.canvas.or(self.canvas) {
            func.insert(
                "canvas".into(),
                json!({
                    "grid": canvas.grid,
                    "min_side": canvas.min_side,
                    "max_side": canvas.max_side,
                    "max_mp": canvas.max_mp,
                    "default_mp": canvas.default_mp,
                }),
            );
        }

        if !self.parallel_degrees.is_empty() {
            func.insert("parallel_degrees".into(), json!(self.parallel_degrees));
        }

        func.insert(
            "tool".into(),
            json!({
                "label": self.title,
                "named": ep.name,
            }),
        );

        Value::Object(func)
    }

    fn emit_field_json(&self, f: &InputFieldSpec) -> Value {
        let mut obj = Map::new();
        obj.insert("name".into(), Value::String(f.name.to_owned()));

        let base_type = emit_field_type_json(f, self.prompting.edit_first);
        let wire_type = if !f.required && matches!(f.default, Some(DefaultValue::Null)) {
            json!({ "union": ["null", base_type] })
        } else {
            base_type
        };
        obj.insert("type".into(), wire_type);

        if !f.required {
            obj.insert("wire".into(), Value::String("optional".to_owned()));
        }
        if let Some(default) = f.default {
            obj.insert("default".into(), default.to_json());
        }

        let mut constraints = Map::new();
        for c in f.constraints {
            match *c {
                FieldConstraint::RangeF64 { min, max } => {
                    constraints.insert("ge".into(), json!(min));
                    constraints.insert("le".into(), json!(max));
                }
                FieldConstraint::RangeI64 { min, max } => {
                    constraints.insert("ge".into(), json!(min));
                    constraints.insert("le".into(), json!(max));
                }
                FieldConstraint::MaxItems(n) => {
                    constraints.insert("max_length".into(), json!(n));
                }
                FieldConstraint::StagedMedia {
                    max_items: Some(n), ..
                } => {
                    constraints.insert("max_length".into(), json!(n));
                }
                FieldConstraint::StagedMedia {
                    max_items: None, ..
                }
                | FieldConstraint::ChoicesStr(_)
                | FieldConstraint::ChoicesI64(_) => {}
            }
        }
        if !constraints.is_empty() {
            obj.insert("constraints".into(), Value::Object(constraints));
        }

        let mut extra = Map::new();
        if !f.doc.is_empty() {
            extra.insert("doc".into(), Value::String(f.doc.to_owned()));
        }
        if !f.aliases.is_empty() {
            extra.insert("aliases".into(), json!(f.aliases));
        }
        if !extra.is_empty() {
            obj.insert("extra".into(), Value::Object(extra));
        }

        Value::Object(obj)
    }

    fn emit_prompting_json(&self) -> Value {
        let rules = if !self.summary.trim().is_empty() {
            self.summary.to_owned()
        } else {
            format!(
                "Follow the {} prompting dialect for {}.",
                self.prompting.dialect, self.title
            )
        };

        let mut profile = Map::new();
        profile.insert("id".into(), Value::String(self.family_name().to_owned()));
        profile.insert("label".into(), Value::String(self.title.to_owned()));
        profile.insert(
            "dialect".into(),
            Value::String(self.prompting.dialect.to_owned()),
        );
        profile.insert("rules".into(), Value::String(rules));
        profile.insert(
            "supports_negative_prompt".into(),
            Value::Bool(self.prompting.supports_negative),
        );

        if let Some(rewriter) = self.prompting.native_rewriter {
            let mut rw = Map::new();
            rw.insert(
                "model_ref".into(),
                Value::String(rewriter.model_ref.to_owned()),
            );
            rw.insert("temperature".into(), json!(rewriter.temperature));
            rw.insert("max_tokens".into(), json!(rewriter.max_tokens));
            if let Some(top_p) = rewriter.top_p {
                rw.insert("top_p".into(), json!(top_p));
            }
            if let Some(top_k) = rewriter.top_k {
                rw.insert("top_k".into(), json!(top_k));
            }
            if let Some(thinking) = rewriter.thinking {
                rw.insert("thinking".into(), json!(thinking));
            }
            profile.insert("rewriter".into(), Value::Object(rw));
        }

        json!({
            "default": {
                "default": Value::Object(profile),
            }
        })
    }
}

fn emit_field_type_json(f: &InputFieldSpec, edit_first: bool) -> Value {
    for c in f.constraints {
        match *c {
            FieldConstraint::ChoicesStr(choices) if matches!(f.ty, FieldType::String) => {
                return json!({ "literal": choices });
            }
            FieldConstraint::ChoicesI64(choices)
                if matches!(f.ty, FieldType::I64 | FieldType::U64) =>
            {
                return json!({ "literal": choices });
            }
            _ => {}
        }
    }

    if f.name == "seed" && matches!(f.ty, FieldType::I64 | FieldType::U64) {
        return json!({ "input": "seed" });
    }

    emit_raw_field_type(f.ty, f.constraints, edit_first)
}

fn emit_raw_field_type(ty: FieldType, constraints: &[FieldConstraint], edit_first: bool) -> Value {
    match ty {
        FieldType::String => Value::String("str".to_owned()),
        FieldType::Bool => Value::String("bool".to_owned()),
        FieldType::I64 | FieldType::U64 => Value::String("int".to_owned()),
        FieldType::F64 => Value::String("float".to_owned()),
        FieldType::Prompt => {
            let mut kinds = Vec::new();
            let mut max_items = None;
            for c in constraints {
                match *c {
                    FieldConstraint::StagedMedia { kind, max_items: m } => {
                        let s = kind.as_str();
                        if !kinds.contains(&s) {
                            kinds.push(s);
                        }
                        if m.is_some() {
                            max_items = m;
                        }
                    }
                    FieldConstraint::MaxItems(n) => max_items = Some(n),
                    _ => {}
                }
            }
            let mut prompt_obj = Map::new();
            prompt_obj.insert("kinds".into(), json!(kinds));
            if let Some(m) = max_items {
                prompt_obj.insert("max".into(), json!(m));
            }
            prompt_obj.insert("promote_edit_to_front".into(), Value::Bool(edit_first));
            json!({ "prompt": Value::Object(prompt_obj) })
        }
        FieldType::AspectRatio => json!({ "input": "aspect_ratio" }),
        FieldType::ImageFormat => json!({ "literal": ["png", "webp", "jpeg"] }),
        FieldType::Seed => json!({ "input": "seed" }),
        FieldType::StagedMedia(kind) => json!({ "asset": kind.as_str() }),
        FieldType::List(inner) => {
            json!({ "list": emit_raw_field_type(*inner, &[], edit_first) })
        }
        FieldType::MapStringToF64List => {
            json!({ "map": { "key": "str", "value": { "list": "float" } } })
        }
        FieldType::Json => Value::String("json".to_owned()),
    }
}

fn emit_result_json(output: OutputKind) -> Value {
    match output {
        OutputKind::Image => json!({
            "fields": [
                { "name": "image", "type": { "asset": "image" } },
                { "name": "width", "type": "int" },
                { "name": "height", "type": "int" },
                { "name": "seed", "type": "int" },
                { "name": "prompt", "type": "str" }
            ]
        }),
        OutputKind::Video => json!({
            "fields": [
                { "name": "video", "type": { "asset": "video" } },
                { "name": "width", "type": "int" },
                { "name": "height", "type": "int" },
                { "name": "fps", "type": "float" },
                { "name": "frame_count", "type": "int" },
                { "name": "seed", "type": "int" },
                { "name": "prompt", "type": "str" }
            ]
        }),
        OutputKind::Audio => json!({
            "fields": [
                { "name": "audio", "type": { "asset": "audio" } },
                { "name": "sample_rate", "type": "int" },
                { "name": "channels", "type": "int" },
                { "name": "duration_s", "type": "float" },
                { "name": "seed", "type": "int" },
                { "name": "prompt", "type": "str" }
            ]
        }),
        OutputKind::Text => json!({
            "fields": [
                { "name": "text", "type": "str" }
            ]
        }),
        OutputKind::Multi => json!({
            "fields": [
                { "name": "artifacts", "type": { "list": { "asset": "file" } } }
            ]
        }),
    }
}
