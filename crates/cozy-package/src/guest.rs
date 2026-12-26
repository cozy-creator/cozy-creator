//! Guest-side SDK bindings and helpers for `wasm32-wasip2` packages targeting
//! `cozy:package@0.3.0` and `cozy:media/ops@0.2.0`.

use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Map, Value, json};

/// Canonical versioned WIT host world (`cozy.package/1`).
pub const WIT_HOST_WORLD: &str = "cozy:package@0.3.0";
/// Canonical versioned WIT native media operations interface.
pub const WIT_MEDIA_OPS: &str = "cozy:media/ops@0.2.0";

/// Structured error matching `cozy:package/host@0.3.0.error`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostError {
    pub code: String,
    pub message: String,
    pub retryable: bool,
}

impl HostError {
    pub fn new(
        code: impl Into<String>,
        message: impl Into<String>,
        retryable: bool,
    ) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            retryable,
        }
    }
}

/// Severity level matching `cozy:package/host@0.3.0.log-level`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogLevel {
    Debug,
    Info,
    Warn,
    Error,
}

/// Tool call specification matching `cozy:package/host@0.3.0.call-spec`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CallSpec {
    pub target: String,
    pub input_json: String,
    pub memo_key: Option<String>,
}

/// Completed tool call output matching `cozy:package/host@0.3.0.call-output`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CallOutput<A> {
    pub result_json: String,
    pub artifacts: Vec<A>,
}

/// Local LLM/VLM request matching `cozy:package/host@0.3.0.llm-request`.
#[derive(Clone, Debug, PartialEq)]
pub struct LlmRequest {
    pub model: Option<String>,
    pub system: Option<String>,
    pub prompt: String,
    pub images: Vec<String>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub json_schema: Option<String>,
}

/// Local LLM/VLM response matching `cozy:package/host@0.3.0.llm-response`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LlmResponse {
    pub text: String,
    pub model: String,
    pub finish_reason: Option<String>,
}

/// Host-managed RAII artifact handle matching `cozy:package/host@0.3.0.artifact`.
pub trait Artifact {
    fn id(&self) -> String;
    fn media_type(&self) -> String;
    fn read_bytes(&self) -> Result<Vec<u8>, HostError>;
}

/// Host interface matching `cozy:package/host@0.3.0`.
pub trait Host {
    type Artifact: Artifact;

    /// Invoke a Cozy tool locally (`call(spec)`).
    fn call(&mut self, spec: CallSpec) -> Result<CallOutput<Self::Artifact>, HostError>;

    /// Invoke a bounded batch of Cozy tools in parallel (`call-batch(specs)`).
    fn call_batch(
        &mut self,
        specs: Vec<CallSpec>,
    ) -> Result<Vec<Result<CallOutput<Self::Artifact>, HostError>>, HostError>;

    /// Ask a local Cozy LLM/VLM model a single-turn question (`llm-ask(req)`).
    fn llm_ask(&mut self, req: LlmRequest) -> Result<LlmResponse, HostError>;

    /// Read a memoized byte payload by key (`memo-get(key)`).
    fn memo_get(&mut self, key: &str) -> Result<Option<Vec<u8>>, HostError>;

    /// Store a memoized byte payload by key (`memo-put(key, value)`).
    fn memo_put(&mut self, key: &str, value: &[u8]) -> Result<(), HostError>;

    /// Acquire an owned RAII artifact handle for a named input (`get-input(name)`).
    fn get_input(&mut self, name: &str) -> Option<Self::Artifact>;

    /// Write an output artifact into the invocation's spool directory (`write-output`).
    fn write_output(
        &mut self,
        name: &str,
        mime: &str,
        bytes: &[u8],
    ) -> Result<Self::Artifact, HostError>;

    /// Register a named run output referencing a borrowed artifact (`emit-output`).
    fn emit_output(&mut self, name: &str, art: &Self::Artifact) -> Result<(), HostError>;

    /// Stream a progress update to Engine / Calcifer (`progress`).
    fn progress(&mut self, stage: &str, fraction: Option<f32>, detail: Option<&str>);

    /// Emit a structured log line (`log`).
    fn log(&mut self, level: LogLevel, msg: &str);

    /// Stream an intermediate preview image/frame (`report-preview`).
    fn report_preview(&mut self, mime: &str, bytes: &[u8]) -> Result<(), HostError>;

    /// Discover models, LoRAs, or tools matching `query_json` (`discover`).
    fn discover(&mut self, query_json: &str) -> Result<String, HostError>;

    /// Fetch the prompting/lineage guide JSON for `model` (`guide`).
    fn guide(&mut self, model: &str) -> Result<String, HostError>;

    /// Typed JSON convenience wrapper around [`Host::call`].
    fn call_json<Req: Serialize, Resp: DeserializeOwned>(
        &mut self,
        target: &str,
        request: &Req,
        memo_key: Option<String>,
    ) -> Result<(Resp, Vec<Self::Artifact>), HostError> {
        let input_json = serde_json::to_string(request).map_err(|e| {
            HostError::new(
                "invalid_input",
                format!("failed to encode request for {target}: {e}"),
                false,
            )
        })?;
        let out = self.call(CallSpec {
            target: target.to_owned(),
            input_json,
            memo_key,
        })?;
        let resp = serde_json::from_str(&out.result_json).map_err(|e| {
            HostError::new(
                "invalid_response",
                format!("failed to decode response from {target}: {e}"),
                false,
            )
        })?;
        Ok((resp, out.artifacts))
    }
}

/// Image metadata returned by `cozy:media/ops@0.2.0.image-meta`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageInfo {
    pub width: u32,
    pub height: u32,
    pub channels: u8,
}

/// Audio metadata returned by `cozy:media/ops@0.2.0.audio-meta`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioInfo {
    pub sample_rate: u32,
    pub channels: u16,
    pub frames: u64,
}

/// Native-speed media operations matching `cozy:media/ops@0.2.0`.
pub trait MediaOps {
    fn decode_image(&mut self, bytes: &[u8]) -> Result<u32, String>;
    fn image_meta(&self, handle: u32) -> Result<ImageInfo, String>;
    fn resize_image(
        &mut self,
        handle: u32,
        width: u32,
        height: u32,
        filter: &str,
    ) -> Result<u32, String>;
    fn crop_image(
        &mut self,
        handle: u32,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> Result<u32, String>;
    fn encode_image(&self, handle: u32, format: &str) -> Result<Vec<u8>, String>;
    fn drop_image(&mut self, handle: u32);

    fn decode_audio(&mut self, bytes: &[u8]) -> Result<u32, String>;
    fn audio_meta(&self, handle: u32) -> Result<AudioInfo, String>;
    fn encode_audio(&self, handle: u32, format: &str) -> Result<Vec<u8>, String>;
    fn drop_audio(&mut self, handle: u32);
}

/// RAII wrapper around an opaque `cozy:media/ops` image handle that automatically drops on scope exit.
pub struct ImageHandle<'a, M: MediaOps> {
    media: &'a mut M,
    raw: u32,
}

impl<'a, M: MediaOps> ImageHandle<'a, M> {
    pub fn decode(media: &'a mut M, bytes: &[u8]) -> Result<Self, String> {
        let raw = media.decode_image(bytes)?;
        Ok(Self { media, raw })
    }

    pub fn raw(&self) -> u32 {
        self.raw
    }

    pub fn meta(&self) -> Result<ImageInfo, String> {
        self.media.image_meta(self.raw)
    }

    /// Crop this image in place, dropping the previous handle and returning an owned handle
    /// to the cropped sub-image.
    pub fn crop(mut self, x: u32, y: u32, width: u32, height: u32) -> Result<Self, String> {
        let next = self.media.crop_image(self.raw, x, y, width, height)?;
        self.media.drop_image(self.raw);
        self.raw = next;
        Ok(self)
    }

    pub fn encode(&self, format: &str) -> Result<Vec<u8>, String> {
        self.media.encode_image(self.raw, format)
    }
}

impl<M: MediaOps> Drop for ImageHandle<'_, M> {
    fn drop(&mut self) {
        self.media.drop_image(self.raw);
    }
}

/// RAII wrapper around an opaque `cozy:media/ops` audio handle that automatically drops on scope exit.
pub struct AudioHandle<'a, M: MediaOps> {
    media: &'a mut M,
    raw: u32,
}

impl<'a, M: MediaOps> AudioHandle<'a, M> {
    pub fn decode(media: &'a mut M, bytes: &[u8]) -> Result<Self, String> {
        let raw = media.decode_audio(bytes)?;
        Ok(Self { media, raw })
    }

    pub fn raw(&self) -> u32 {
        self.raw
    }

    pub fn meta(&self) -> Result<AudioInfo, String> {
        self.media.audio_meta(self.raw)
    }

    pub fn encode(&self, format: &str) -> Result<Vec<u8>, String> {
        self.media.encode_audio(self.raw, format)
    }
}

impl<M: MediaOps> Drop for AudioHandle<'_, M> {
    fn drop(&mut self) {
        self.media.drop_audio(self.raw);
    }
}

/// Trait implemented by self-describing `.wasm` components to emit `describe() -> string`.
pub trait Describe {
    fn describe() -> PackageDescriptor;
}

/// Builder for a `cozy.package/1` `describe()` JSON document.
#[derive(Clone, Debug, Default)]
pub struct PackageDescriptor {
    pub package: String,
    pub release: String,
    pub summary: String,
    pub functions: Vec<Value>,
}

impl PackageDescriptor {
    pub fn new(package: impl Into<String>, release: impl Into<String>) -> Self {
        Self {
            package: package.into(),
            release: release.into(),
            summary: String::new(),
            functions: Vec::new(),
        }
    }

    pub fn summary(mut self, summary: impl Into<String>) -> Self {
        self.summary = summary.into();
        self
    }

    pub fn function(mut self, func: FunctionBuilder) -> Self {
        self.functions.push(func.build());
        self
    }

    pub fn to_json(&self) -> Value {
        json!({
            "format": "cozy.package/1",
            "package": self.package,
            "release": self.release,
            "summary": self.summary,
            "functions": self.functions,
        })
    }

    pub fn to_json_string(&self) -> String {
        self.to_json().to_string()
    }
}

/// Builder for one function entry in `describe()`.
#[derive(Clone, Debug)]
pub struct FunctionBuilder {
    name: String,
    label: Option<String>,
    summary: Option<String>,
    accelerator: bool,
    fields: Vec<Value>,
    result_fields: Vec<Value>,
    calls: Vec<Value>,
    retired_fields: Map<String, Value>,
}

impl FunctionBuilder {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            label: None,
            summary: None,
            accelerator: false,
            fields: Vec::new(),
            result_fields: Vec::new(),
            calls: Vec::new(),
            retired_fields: Map::new(),
        }
    }

    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    pub fn summary(mut self, summary: impl Into<String>) -> Self {
        self.summary = Some(summary.into());
        self
    }

    pub fn accelerator(mut self, yes: bool) -> Self {
        self.accelerator = yes;
        self
    }

    pub fn field(mut self, field: FieldBuilder) -> Self {
        self.fields.push(field.build());
        self
    }

    pub fn result_asset(mut self, name: impl Into<String>, kind: impl Into<String>) -> Self {
        self.result_fields.push(json!({
            "name": name.into(),
            "type": { "asset": kind.into() },
        }));
        self
    }

    pub fn result_field(mut self, field: FieldBuilder) -> Self {
        self.result_fields.push(field.build());
        self
    }

    pub fn calls(mut self, package: impl Into<String>, function: impl Into<String>) -> Self {
        self.calls.push(json!({
            "package": package.into(),
            "function": function.into(),
        }));
        self
    }

    pub fn retire_field(mut self, field: impl Into<String>, reason: impl Into<String>) -> Self {
        self.retired_fields.insert(field.into(), Value::String(reason.into()));
        self
    }

    pub fn build(self) -> Value {
        let mut obj = Map::new();
        obj.insert("name".into(), Value::String(self.name));
        if let Some(label) = self.label {
            obj.insert("tool".into(), json!({ "label": label }));
        }
        if let Some(summary) = self.summary {
            obj.insert("description".into(), Value::String(summary));
        }
        obj.insert("accelerator".into(), Value::Bool(self.accelerator));
        obj.insert("request".into(), json!({ "fields": self.fields }));
        obj.insert("result".into(), json!({ "fields": self.result_fields }));
        if !self.calls.is_empty() {
            obj.insert("calls".into(), Value::Array(self.calls));
        }
        if !self.retired_fields.is_empty() {
            obj.insert("retired_fields".into(), Value::Object(self.retired_fields));
        }
        Value::Object(obj)
    }
}

/// Builder for a function request field.
#[derive(Clone, Debug)]
pub struct FieldBuilder {
    name: String,
    ty: Value,
    default: Option<Value>,
    required: bool,
    description: Option<String>,
}

impl FieldBuilder {
    pub fn string(name: impl Into<String>) -> Self {
        Self::new(name, Value::String("str".into()))
    }

    pub fn integer(name: impl Into<String>) -> Self {
        Self::new(name, Value::String("int".into()))
    }

    pub fn number(name: impl Into<String>) -> Self {
        Self::new(name, Value::String("float".into()))
    }

    pub fn boolean(name: impl Into<String>) -> Self {
        Self::new(name, Value::String("bool".into()))
    }

    pub fn null(name: impl Into<String>) -> Self {
        Self::new(name, Value::String("null".into()))
    }

    pub fn asset(name: impl Into<String>, kind: impl Into<String>) -> Self {
        Self::new(name, json!({ "asset": kind.into() }))
    }

    pub fn prompt(name: impl Into<String>, prompt_spec: Value) -> Self {
        Self::new(name, json!({ "prompt": prompt_spec }))
    }

    fn new(name: impl Into<String>, ty: Value) -> Self {
        Self {
            name: name.into(),
            ty,
            default: None,
            required: false,
            description: None,
        }
    }

    pub fn required(mut self) -> Self {
        self.required = true;
        self
    }

    pub fn default(mut self, value: Value) -> Self {
        self.default = Some(value);
        self
    }

    pub fn description(mut self, text: impl Into<String>) -> Self {
        self.description = Some(text.into());
        self
    }

    pub fn build(self) -> Value {
        let mut obj = Map::new();
        obj.insert("name".into(), Value::String(self.name));
        obj.insert("type".into(), self.ty);
        obj.insert(
            "wire".into(),
            Value::String(if self.required { "required" } else { "optional" }.into()),
        );
        if let Some(default) = self.default {
            obj.insert("default".into(), default);
        }
        if let Some(desc) = self.description {
            obj.insert("extra".into(), json!({ "description": desc }));
        }
        Value::Object(obj)
    }
}
