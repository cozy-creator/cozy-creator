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
    /// Optional explicit model class name (`"Flux2"`, `"VisionLM"`, `"Ltx25"`).
    /// When `None`, falls back to `kind.as_str()`.
    pub class: Option<&'static str>,
    /// Checkpoint components fetched for this slot (`["text_encoder", "transformer", "vae"]`).
    pub components: &'static [&'static str],
    /// Method-to-component usage map for component fetching & recipe compatibility.
    pub component_use: &'static [(&'static str, &'static [&'static str])],
    /// Optional explicit list of LoRA target components (overrides `lora_target` when `Some`).
    pub loras: Option<&'static [&'static str]>,
    /// Optional CEL boolean expression gating on-demand loading (`"request.turbo"`, `"false"`).
    pub needs: Option<&'static str>,
    /// Whether this slot receives raw checkpoint weights (`Weights[M]`) rather than a built model.
    pub weights: bool,
    /// Optional execution phase (`"decode"` for LLM slots).
    pub phase: Option<&'static str>,
    /// Optional minimum bit width constraint (`16`, `4`, ...).
    pub min_bits: Option<u8>,
    /// Optional encoded-leaves policy (`"accept"`, `"refuse"`).
    pub encoded_leaves: Option<&'static str>,
    /// Optional placeable component list (`["text_encoder"]`).
    pub placeable: &'static [&'static str],
}

impl SlotSpec {
    /// Default empty slot template for struct-update syntax (`SlotSpec { name: ..., ..SlotSpec::EMPTY }`).
    pub const EMPTY: Self = Self {
        name: "",
        kind: SlotKind::Checkpoint,
        required: true,
        lora_target: None,
        default_ref: None,
        class: None,
        components: &[],
        component_use: &[],
        loras: None,
        needs: None,
        weights: false,
        phase: None,
        min_bits: None,
        encoded_leaves: None,
        placeable: &[],
    };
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

impl PromptingSpec {
    /// Empty prompting spec for non-prompted utility/vision/LLM packages.
    pub const NONE: Self = Self {
        dialect: "",
        edit_first: true,
        native_rewriter: None,
        supports_negative: false,
    };
}

/// Sampling & thinking parameters for a prompt dialect profile.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RewriterSamplingSpec {
    pub temperature: f32,
    pub edit_temperature: Option<f32>,
    pub max_tokens: u32,
    pub edit_max_tokens: Option<u32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub thinking: Option<bool>,
}

/// Recommended inference defaults projected into `GET /v1/guides`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecommendedDefaultsSpec {
    pub cfg: Option<f64>,
    pub steps: Option<u32>,
    pub megapixels: Option<f64>,
    pub aspect_ratios: &'static [&'static str],
}

/// One full dialect prompting profile emitted into `prompting.<set>.<key>`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PromptDialectSpec {
    pub key: &'static str,
    pub id: &'static str,
    pub label: &'static str,
    pub edit_id: Option<&'static str>,
    pub edit_label: Option<&'static str>,
    pub dialect: &'static str,
    pub summary: Option<&'static str>,
    pub capabilities: &'static [&'static str],
    pub styles: &'static [&'static str],
    pub rules: &'static str,
    pub edit_rules: Option<&'static str>,
    pub ref_template: Option<&'static str>,
    pub t2v_template: Option<&'static str>,
    pub output: &'static str,
    pub json_schema_hint: Option<&'static str>,
    pub supports_negative_prompt: bool,
    pub default_negative_prompt: Option<&'static str>,
    pub avoid: &'static [&'static str],
    pub rewriter: RewriterSamplingSpec,
    pub recommended: Option<RecommendedDefaultsSpec>,
}

/// One named set of prompting profiles (e.g. `"image"` or `"video"`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PromptProfileSetSpec {
    pub set: &'static str,
    pub dialects: &'static [PromptDialectSpec],
}

/// Quantization plan declared on a [`RecipeSpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantizePlanSpec {
    pub kind: &'static str,
    pub encoding: &'static str,
    pub components: &'static [&'static str],
    pub include: &'static [&'static str],
    pub exclude: &'static [&'static str],
    pub encodings: &'static [(&'static str, &'static str)],
    pub output_precision: Option<&'static str>,
    pub hook: Option<&'static str>,
}

/// One declarative quantization recipe emitted into `recipes[]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecipeSpec {
    pub name: &'static str,
    pub lane: &'static str,
    pub module: &'static str,
    pub export: &'static str,
    pub fingerprint: &'static str,
    pub calibrate: Option<&'static str>,
    pub model_class: &'static str,
    pub component_use: &'static [(&'static str, &'static [&'static str])],
    pub plan: QuantizePlanSpec,
}

/// Canvas tool declaration (`@app.tool`) for an entrypoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ToolDeclSpec {
    pub label: &'static str,
    pub named: &'static str,
    pub reserved: &'static [&'static str],
}

/// Weights output declared by a `quantize` entrypoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WeightsOutputSpec {
    pub output_id: &'static str,
    pub max_bytes: Option<u64>,
    pub mime_type: Option<&'static str>,
}

/// Child function call declared by a composed orchestrator entrypoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CallSpec {
    pub package: &'static str,
    pub function: &'static str,
    pub accelerator: Option<bool>,
    pub needs: Option<&'static str>,
    pub gpus: &'static [u32],
    pub models: &'static [SlotSpec],
}

/// Cost estimation formulas (CEL over `request` and `measured(machine)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EstimateSpec {
    pub size: &'static [(&'static str, &'static str)],
    pub ms: &'static str,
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

/// Wire presence contract for an input field.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FieldWire {
    #[default]
    Required,
    Optional,
    /// Optional on the wire; omitted means the model chooses its own default.
    Omissible,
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
    GtF64(f64),
    GeF64(f64),
    LeF64(f64),
    GeI64(i64),
    LeI64(i64),
    ChoicesStr(&'static [&'static str]),
    ChoicesI64(&'static [i64]),
    StagedMedia {
        kind: MediaKind,
        max_items: Option<usize>,
    },
    MinLength(usize),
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
    pub wire: FieldWire,
    pub default: Option<DefaultValue>,
    pub constraints: &'static [FieldConstraint],
    pub advanced: bool,
    pub hidden: bool,
    /// Optional canonical JSON schema override for structured wire types (`EditFrame`, `Control`,
    /// `PromptSpec` with `labels`, `Beat`, `Pickup`, `AskPrompt`, etc.).
    pub type_json: Option<&'static str>,
    /// Optional JSON object fragment merged into `"extra"` (`ratios`, `unit`, `step`, `options`,
    /// `placeholder`, `label`, `spans`, `description`).
    pub extra_json: Option<&'static str>,
}

impl InputFieldSpec {
    #[doc(hidden)]
    pub const __PLACEHOLDER: Self = Self {
        name: "",
        aliases: &[],
        doc: "",
        ty: FieldType::Json,
        required: false,
        wire: FieldWire::Optional,
        default: None,
        constraints: &[],
        advanced: false,
        hidden: false,
        type_json: None,
        extra_json: None,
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
    /// Optional per-entrypoint slot override; when `None`, inherits `ModelSpec::slots`.
    pub slots: Option<&'static [SlotSpec]>,
    /// Canvas tool declaration (`@app.tool`); `None` for CLI/programmatic-only or internal functions.
    pub tool: Option<ToolDeclSpec>,
    /// Named prompting profile set in `ModelSpec::prompting_profiles` (e.g. `"image"`, `"video"`).
    pub prompting_set: Option<&'static str>,
    /// Whether this function is internal (callable only by the package's own code).
    pub internal: bool,
    /// Optional accelerator declaration (`Some(false)` for CPU-only orchestrators and `quantize`).
    pub accelerator: Option<bool>,
    /// Callable module name (emitted flat on `cozy.package/1` function object, never inside legacy `invocable`).
    pub module: Option<&'static str>,
    /// Callable export name when different from `name` (e.g. `"quantize_calibrated"`).
    pub export: Option<&'static str>,
    /// Whether calls to this entrypoint are memoizable.
    pub memoize: Option<bool>,
    /// Request keys required for memoization (e.g. `&["seed"]`).
    pub memo_requires: &'static [&'static str],
    /// Optional exact JSON override for `"result"` (for custom result structs or `{"input": "model"}`).
    pub result_json: Option<&'static str>,
    /// Child calls made by a composed entrypoint.
    pub calls: &'static [CallSpec],
    /// Optional CEL cost estimation spec.
    pub estimate: Option<EstimateSpec>,
    /// Optional JSON `"assets"` slot declaration.
    pub assets_json: Option<&'static str>,
    /// Declared weights outputs (for `quantize` entrypoints).
    pub weights_outputs: &'static [WeightsOutputSpec],
    /// Whether to emit `"weights_outputs": []` even when empty (e.g. `qwen4/quantize`).
    pub emit_empty_weights_outputs: bool,
}

impl EntrypointSpec {
    /// Override the model slots declared by this entrypoint.
    pub const fn with_slots(mut self, slots: &'static [SlotSpec]) -> Self {
        self.slots = Some(slots);
        self
    }

    /// Declare this entrypoint as a canvas tool (`@app.tool`).
    pub const fn with_tool(mut self, label: &'static str, named: &'static str) -> Self {
        self.tool = Some(ToolDeclSpec {
            label,
            named,
            reserved: &[],
        });
        self
    }

    /// Declare this entrypoint as a canvas tool with reserved model tags.
    pub const fn with_tool_reserved(
        mut self,
        label: &'static str,
        named: &'static str,
        reserved: &'static [&'static str],
    ) -> Self {
        self.tool = Some(ToolDeclSpec {
            label,
            named,
            reserved,
        });
        self
    }

    /// Bind this entrypoint to a named prompting profile set (`"image"`, `"video"`, ...).
    pub const fn with_prompting(mut self, set: &'static str) -> Self {
        self.prompting_set = Some(set);
        self
    }

    /// Mark this entrypoint as internal.
    pub const fn with_internal(mut self, internal: bool) -> Self {
        self.internal = internal;
        self
    }

    /// Set the `accelerator` flag (`false` for CPU-only orchestrators and `quantize`).
    pub const fn with_accelerator(mut self, accelerator: bool) -> Self {
        self.accelerator = Some(accelerator);
        self
    }

    /// Set the callable module name.
    pub const fn with_module(mut self, module: &'static str) -> Self {
        self.module = Some(module);
        self
    }

    /// Set an explicit export name differing from `name`.
    pub const fn with_export(mut self, export: &'static str) -> Self {
        self.export = Some(export);
        self
    }

    /// Set memoization metadata.
    pub const fn with_memoize(mut self, memoize: bool, requires: &'static [&'static str]) -> Self {
        self.memoize = Some(memoize);
        self.memo_requires = requires;
        self
    }

    /// Override the emitted `"result"` JSON object.
    pub const fn with_result_json(mut self, result_json: &'static str) -> Self {
        self.result_json = Some(result_json);
        self
    }

    /// Attach composed child calls.
    pub const fn with_calls(mut self, calls: &'static [CallSpec]) -> Self {
        self.calls = calls;
        self
    }

    /// Attach a CEL cost estimate specification.
    pub const fn with_estimate(mut self, estimate: EstimateSpec) -> Self {
        self.estimate = Some(estimate);
        self
    }

    /// Attach an `"assets"` collection schema JSON object.
    pub const fn with_assets_json(mut self, assets_json: &'static str) -> Self {
        self.assets_json = Some(assets_json);
        self
    }

    /// Attach declared `weights_outputs` for a `quantize` entrypoint.
    pub const fn with_weights_outputs(mut self, outputs: &'static [WeightsOutputSpec]) -> Self {
        self.weights_outputs = outputs;
        self.emit_empty_weights_outputs = true;
        self
    }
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
        slots: None,
        tool: None,
        prompting_set: None,
        internal: false,
        accelerator: None,
        module: None,
        export: None,
        memoize: None,
        memo_requires: &[],
        result_json: None,
        calls: &[],
        estimate: None,
        assets_json: None,
        weights_outputs: &[],
        emit_empty_weights_outputs: false,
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
    /// Optional explicit runtime family name (`"flux2"`, `"llm"`, `"fibo-2"`, `"bi-ref-net"`).
    /// When empty, [`Self::family_name`] falls back to `id` without any `org/` prefix.
    pub family: &'static str,
    /// Executor application entrypoint (`"flux_2:app"`, `"h3:app"`, `"qwen4:app"`).
    pub application: &'static str,
    pub entrypoints: &'static [EntrypointSpec],
    pub slots: &'static [SlotSpec],
    pub parallel_degrees: &'static [usize],
    pub canvas: Option<CanvasPolicy>,
    pub prompting: PromptingSpec,
    /// Rich multi-dialect prompting profile sets emitted verbatim into `cozy.package/1` JSON.
    pub prompting_profiles: &'static [PromptProfileSetSpec],
    /// Declarative quantization recipes emitted into `cozy.package/1` JSON.
    pub recipes: &'static [RecipeSpec],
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
        if !self.family.is_empty() {
            self.family
        } else {
            self.id.split_once('/').map_or(self.id, |(_, name)| name)
        }
    }

    /// Look up an entrypoint specification by name.
    pub fn entrypoint(&self, name: &str) -> Option<&EntrypointSpec> {
        self.entrypoints.iter().find(|ep| ep.name == name)
    }

    /// Whether `query` matches this model's canonical `id` (with or without `_/`) or any alias.
    pub fn matches_id(&self, query: &str) -> bool {
        let q = query.trim();
        let q = q.split('@').next().unwrap_or(q).trim();
        if q.is_empty() {
            return false;
        }
        let q_short = q.strip_prefix("_/").unwrap_or(q);
        let id_short = self.id.strip_prefix("_/").unwrap_or(self.id);
        if q.eq_ignore_ascii_case(self.id) || q_short.eq_ignore_ascii_case(id_short) {
            return true;
        }
        self.aliases.iter().any(|&alias| {
            let alias_short = alias.strip_prefix("_/").unwrap_or(alias);
            q.eq_ignore_ascii_case(alias) || q_short.eq_ignore_ascii_case(alias_short)
        })
    }

    /// Fail loudly if `field` is retired at either package scope or entrypoint scope.
    pub fn check_retired_field(
        &self,
        entrypoint: Option<&str>,
        field: &str,
    ) -> Result<(), SchemaError> {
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

        if let Some(prompting) = self.emit_prompting_json() {
            root.insert("prompting".into(), prompting);
        }

        if !self.recipes.is_empty() {
            let recipes: Vec<Value> = self.recipes.iter().map(emit_recipe_json).collect();
            root.insert("recipes".into(), Value::Array(recipes));
        }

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
        if ep.internal {
            func.insert("internal".into(), Value::Bool(true));
        }
        if let Some(acc) = ep.accelerator {
            func.insert("accelerator".into(), Value::Bool(acc));
        }
        if let Some(module) = ep.module {
            func.insert("module".into(), Value::String(module.to_owned()));
            func.insert(
                "export".into(),
                Value::String(ep.export.unwrap_or(ep.name).to_owned()),
            );
        } else if let Some(export) = ep.export {
            func.insert("export".into(), Value::String(export.to_owned()));
        }
        if let Some(memoize) = ep.memoize {
            func.insert("memoize".into(), Value::Bool(memoize));
        }
        if !ep.memo_requires.is_empty() {
            func.insert("memo_requires".into(), json!(ep.memo_requires));
        }

        let slots = ep.slots.unwrap_or(self.slots);
        let models: Vec<Value> = slots
            .iter()
            .map(|slot| emit_slot_json(ep.name, slot))
            .collect();
        func.insert("models".into(), Value::Array(models));

        if let Some(set_name) = ep.prompting_set {
            func.insert("prompting".into(), Value::String(set_name.to_owned()));
        } else if self.prompting_profiles.is_empty() && !self.prompting.dialect.is_empty() {
            func.insert("prompting".into(), Value::String("default".to_owned()));
        }

        let req_fields: Vec<Value> = ep.fields.iter().map(|f| self.emit_field_json(f)).collect();
        func.insert("request".into(), json!({ "fields": req_fields }));

        let result = match ep.result_json {
            Some(raw) => serde_json::from_str(raw).expect("valid static result_json"),
            None => emit_result_json(ep.output),
        };
        func.insert("result".into(), result);

        if !ep.retired_fields.is_empty() {
            let mut retired = Map::new();
            for item in ep.retired_fields {
                retired.insert(item.name.to_owned(), Value::String(item.reason.to_owned()));
            }
            func.insert("retired_fields".into(), Value::Object(retired));
        }

        if ep.accelerator != Some(false)
            && let Some(canvas) = ep.canvas.or(self.canvas)
        {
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

        if ep.accelerator != Some(false) && !self.parallel_degrees.is_empty() {
            func.insert("parallel_degrees".into(), json!(self.parallel_degrees));
        }

        if let Some(tool) = ep.tool {
            let mut t = Map::new();
            t.insert("label".into(), Value::String(tool.label.to_owned()));
            t.insert("named".into(), Value::String(tool.named.to_owned()));
            if !tool.reserved.is_empty() {
                t.insert("reserved".into(), json!(tool.reserved));
            }
            func.insert("tool".into(), Value::Object(t));
        }

        if !ep.calls.is_empty() {
            let calls: Vec<Value> = ep.calls.iter().map(emit_call_json).collect();
            func.insert("calls".into(), Value::Array(calls));
        }

        if let Some(est) = ep.estimate {
            let mut size = Map::new();
            for &(k, v) in est.size {
                size.insert(k.to_owned(), Value::String(v.to_owned()));
            }
            func.insert(
                "estimate".into(),
                json!({
                    "size": Value::Object(size),
                    "ms": est.ms,
                }),
            );
        }

        if let Some(raw_assets) = ep.assets_json {
            let assets: Value = serde_json::from_str(raw_assets).expect("valid static assets_json");
            func.insert("assets".into(), assets);
        }

        if !ep.weights_outputs.is_empty() || ep.emit_empty_weights_outputs {
            let outputs: Vec<Value> = ep
                .weights_outputs
                .iter()
                .map(|w| {
                    let mut m = Map::new();
                    m.insert("output_id".into(), Value::String(w.output_id.to_owned()));
                    if let Some(max_bytes) = w.max_bytes {
                        m.insert("max_bytes".into(), json!(max_bytes));
                    }
                    if let Some(mime_type) = w.mime_type {
                        m.insert("mime_type".into(), Value::String(mime_type.to_owned()));
                    }
                    Value::Object(m)
                })
                .collect();
            func.insert("weights_outputs".into(), Value::Array(outputs));
        }

        Value::Object(func)
    }

    fn emit_field_json(&self, f: &InputFieldSpec) -> Value {
        let mut obj = Map::new();
        obj.insert("name".into(), Value::String(f.name.to_owned()));

        let wire_type = if let Some(raw_ty) = f.type_json {
            serde_json::from_str(raw_ty).expect("valid static type_json")
        } else {
            let base_type = emit_field_type_json(f, self.prompting.edit_first);
            let nullable = f.wire == FieldWire::Omissible
                || (!f.required && matches!(f.default, Some(DefaultValue::Null)));
            if nullable {
                json!({ "union": ["null", base_type] })
            } else {
                base_type
            }
        };
        obj.insert("type".into(), wire_type);

        match f.wire {
            FieldWire::Omissible => {
                obj.insert("wire".into(), Value::String("omissible".to_owned()));
            }
            FieldWire::Optional => {
                obj.insert("wire".into(), Value::String("optional".to_owned()));
                if let Some(default) = f.default {
                    obj.insert("default".into(), default.to_json());
                }
            }
            FieldWire::Required => {
                if !f.required {
                    obj.insert("wire".into(), Value::String("optional".to_owned()));
                }
                if let Some(default) = f.default {
                    obj.insert("default".into(), default.to_json());
                }
            }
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
                FieldConstraint::GtF64(v) => {
                    constraints.insert("gt".into(), json!(v));
                }
                FieldConstraint::GeF64(v) => {
                    constraints.insert("ge".into(), json!(v));
                }
                FieldConstraint::LeF64(v) => {
                    constraints.insert("le".into(), json!(v));
                }
                FieldConstraint::GeI64(v) => {
                    constraints.insert("ge".into(), json!(v));
                }
                FieldConstraint::LeI64(v) => {
                    constraints.insert("le".into(), json!(v));
                }
                FieldConstraint::MinLength(n) => {
                    constraints.insert("min_length".into(), json!(n));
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
        if let Some(raw_extra) = f.extra_json {
            let parsed: Value = serde_json::from_str(raw_extra).expect("valid static extra_json");
            if let Value::Object(map) = parsed {
                for (k, v) in map {
                    extra.insert(k, v);
                }
            }
        }
        if f.advanced {
            extra.insert("advanced".into(), Value::Bool(true));
        }
        if f.hidden {
            extra.insert("hidden".into(), Value::Bool(true));
        }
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

    fn emit_prompting_json(&self) -> Option<Value> {
        if !self.prompting_profiles.is_empty() {
            let mut root = Map::new();
            for set in self.prompting_profiles {
                let mut dialects = Map::new();
                for d in set.dialects {
                    dialects.insert(d.key.to_owned(), emit_prompt_dialect_json(d));
                }
                root.insert(set.set.to_owned(), Value::Object(dialects));
            }
            return Some(Value::Object(root));
        }

        if self.prompting.dialect.is_empty() {
            return None;
        }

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

        Some(json!({
            "default": {
                "default": Value::Object(profile),
            }
        }))
    }
}

fn emit_slot_json(fn_name: &str, slot: &SlotSpec) -> Value {
    let mut m = Map::new();
    m.insert("slot".into(), Value::String(slot.name.to_owned()));
    m.insert(
        "path".into(),
        Value::String(format!("{fn_name}.models.{}", slot.name)),
    );
    m.insert(
        "class".into(),
        Value::String(slot.class.unwrap_or(slot.kind.as_str()).to_owned()),
    );
    m.insert("required".into(), Value::Bool(slot.required));
    if !slot.required {
        m.insert("on_demand".into(), Value::Bool(true));
    }
    if let Some(default_ref) = slot.default_ref {
        m.insert("default".into(), Value::String(default_ref.to_owned()));
    }
    if !slot.components.is_empty() {
        m.insert("components".into(), json!(slot.components));
    }
    if !slot.component_use.is_empty() {
        let mut cu = Map::new();
        for &(method, comps) in slot.component_use {
            cu.insert(method.to_owned(), json!(comps));
        }
        m.insert("component_use".into(), Value::Object(cu));
    }
    if let Some(loras) = slot.loras {
        m.insert("loras".into(), json!(loras));
    } else if !slot.weights {
        let loras = match slot.lora_target {
            Some(target) => vec![Value::String(target.to_owned())],
            None => Vec::new(),
        };
        m.insert("loras".into(), Value::Array(loras));
    }
    if let Some(needs) = slot.needs {
        m.insert("needs".into(), Value::String(needs.to_owned()));
    }
    if slot.weights {
        m.insert("weights".into(), Value::Bool(true));
    }
    if let Some(phase) = slot.phase {
        m.insert("phase".into(), Value::String(phase.to_owned()));
    }
    if let Some(min_bits) = slot.min_bits {
        m.insert("min_bits".into(), json!(min_bits));
    }
    if let Some(encoded_leaves) = slot.encoded_leaves {
        m.insert(
            "encoded_leaves".into(),
            Value::String(encoded_leaves.to_owned()),
        );
    }
    if !slot.placeable.is_empty() {
        m.insert("placeable".into(), json!(slot.placeable));
    }
    Value::Object(m)
}

fn emit_call_json(call: &CallSpec) -> Value {
    let mut m = Map::new();
    m.insert("package".into(), Value::String(call.package.to_owned()));
    m.insert("function".into(), Value::String(call.function.to_owned()));
    if let Some(acc) = call.accelerator {
        m.insert("accelerator".into(), Value::Bool(acc));
    }
    if let Some(needs) = call.needs {
        m.insert("needs".into(), Value::String(needs.to_owned()));
    }
    if !call.gpus.is_empty() {
        m.insert("gpus".into(), json!(call.gpus));
    }
    if !call.models.is_empty() {
        let models: Vec<Value> = call
            .models
            .iter()
            .map(|slot| emit_slot_json(call.function, slot))
            .collect();
        m.insert("models".into(), Value::Array(models));
    }
    Value::Object(m)
}

fn emit_prompt_dialect_json(d: &PromptDialectSpec) -> Value {
    let mut m = Map::new();
    if !d.id.is_empty() {
        m.insert("id".into(), Value::String(d.id.to_owned()));
    }
    if !d.label.is_empty() {
        m.insert("label".into(), Value::String(d.label.to_owned()));
    }
    if let Some(edit_id) = d.edit_id {
        m.insert("edit_id".into(), Value::String(edit_id.to_owned()));
    }
    if let Some(edit_label) = d.edit_label {
        m.insert("edit_label".into(), Value::String(edit_label.to_owned()));
    }
    m.insert("dialect".into(), Value::String(d.dialect.to_owned()));
    if let Some(summary) = d.summary {
        m.insert("summary".into(), Value::String(summary.to_owned()));
    }
    if !d.capabilities.is_empty() {
        m.insert("capabilities".into(), json!(d.capabilities));
    }
    if !d.styles.is_empty() {
        m.insert("styles".into(), json!(d.styles));
    }
    m.insert("rules".into(), Value::String(d.rules.to_owned()));
    if let Some(edit_rules) = d.edit_rules {
        m.insert("edit_rules".into(), Value::String(edit_rules.to_owned()));
    }
    if let Some(ref_template) = d.ref_template {
        m.insert(
            "ref_template".into(),
            Value::String(ref_template.to_owned()),
        );
    }
    if let Some(t2v_template) = d.t2v_template {
        m.insert(
            "t2v_template".into(),
            Value::String(t2v_template.to_owned()),
        );
    }
    if !d.output.is_empty() {
        m.insert("output".into(), Value::String(d.output.to_owned()));
    }
    if let Some(hint) = d.json_schema_hint {
        m.insert("json_schema_hint".into(), Value::String(hint.to_owned()));
    }
    m.insert(
        "supports_negative_prompt".into(),
        Value::Bool(d.supports_negative_prompt),
    );
    if let Some(neg) = d.default_negative_prompt {
        m.insert(
            "default_negative_prompt".into(),
            Value::String(neg.to_owned()),
        );
    }
    if !d.avoid.is_empty() {
        m.insert("avoid".into(), json!(d.avoid));
    }
    let mut rw = Map::new();
    rw.insert("temperature".into(), json!(d.rewriter.temperature));
    if let Some(et) = d.rewriter.edit_temperature {
        rw.insert("edit_temperature".into(), json!(et));
    }
    rw.insert("max_tokens".into(), json!(d.rewriter.max_tokens));
    if let Some(emt) = d.rewriter.edit_max_tokens {
        rw.insert("edit_max_tokens".into(), json!(emt));
    }
    if let Some(top_p) = d.rewriter.top_p {
        rw.insert("top_p".into(), json!(top_p));
    }
    if let Some(top_k) = d.rewriter.top_k {
        rw.insert("top_k".into(), json!(top_k));
    }
    if let Some(thinking) = d.rewriter.thinking {
        rw.insert("thinking".into(), json!(thinking));
    }
    m.insert("rewriter".into(), Value::Object(rw));

    if let Some(rec) = d.recommended {
        let mut r = Map::new();
        if let Some(cfg) = rec.cfg {
            r.insert("cfg".into(), json!(cfg));
        }
        if let Some(steps) = rec.steps {
            r.insert("steps".into(), json!(steps));
        }
        if let Some(mp) = rec.megapixels {
            r.insert("megapixels".into(), json!(mp));
        }
        if !rec.aspect_ratios.is_empty() {
            r.insert("aspect_ratios".into(), json!(rec.aspect_ratios));
        }
        m.insert("recommended".into(), Value::Object(r));
    }
    Value::Object(m)
}

fn emit_recipe_json(recipe: &RecipeSpec) -> Value {
    let mut m = Map::new();
    m.insert("name".into(), Value::String(recipe.name.to_owned()));
    m.insert("lane".into(), Value::String(recipe.lane.to_owned()));
    m.insert("module".into(), Value::String(recipe.module.to_owned()));
    m.insert("export".into(), Value::String(recipe.export.to_owned()));
    m.insert(
        "fingerprint".into(),
        Value::String(recipe.fingerprint.to_owned()),
    );
    if let Some(cal) = recipe.calibrate {
        m.insert("calibrate".into(), Value::String(cal.to_owned()));
    }

    let mut cu = Map::new();
    for &(method, comps) in recipe.component_use {
        cu.insert(method.to_owned(), json!(comps));
    }
    m.insert(
        "model".into(),
        json!({
            "class": recipe.model_class,
            "component_use": Value::Object(cu),
        }),
    );

    let mut plan = Map::new();
    plan.insert("kind".into(), Value::String(recipe.plan.kind.to_owned()));
    plan.insert(
        "encoding".into(),
        Value::String(recipe.plan.encoding.to_owned()),
    );
    plan.insert("components".into(), json!(recipe.plan.components));
    if !recipe.plan.include.is_empty() {
        plan.insert("include".into(), json!(recipe.plan.include));
    }
    if !recipe.plan.exclude.is_empty() {
        plan.insert("exclude".into(), json!(recipe.plan.exclude));
    }
    if !recipe.plan.encodings.is_empty() {
        let encs: Vec<Value> = recipe
            .plan
            .encodings
            .iter()
            .map(|&(pattern, encoding)| {
                json!({
                    "pattern": pattern,
                    "encoding": encoding,
                })
            })
            .collect();
        plan.insert("encodings".into(), Value::Array(encs));
    }
    if let Some(op) = recipe.plan.output_precision {
        plan.insert("output_precision".into(), Value::String(op.to_owned()));
    }
    if let Some(hook) = recipe.plan.hook {
        plan.insert("hook".into(), Value::String(hook.to_owned()));
    }
    m.insert("plan".into(), Value::Object(plan));
    Value::Object(m)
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
                {
                    "asset_bound": {
                        "max_bytes": 1_099_511_627_776u64,
                        "max_decoded_bytes": 268_435_456u64,
                        "media_types": ["image/png", "image/webp"]
                    },
                    "name": "image",
                    "type": { "asset": "image" }
                },
                { "name": "width", "type": "int" },
                { "name": "height", "type": "int" },
                { "name": "seed", "type": "int" },
                { "name": "prompt", "type": "str" }
            ]
        }),
        OutputKind::Video => json!({
            "fields": [
                {
                    "asset_bound": {
                        "max_bytes": 1_099_511_627_776u64,
                        "media_types": ["video/mp4"]
                    },
                    "name": "video",
                    "type": { "asset": "video" }
                },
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
