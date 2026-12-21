//! Built-in model specification for `_/minimax-h3`.

use cozy_plugin_spec::{
    AspectRatio, CallSpec, EntrypointSpec, EstimateSpec, InputFieldSchema, MediaKind, ModelInputs,
    ModelSpec, OutputKind, PromptDialectSpec, PromptInput, PromptProfileSetSpec, PromptingSpec,
    QuantizePlanSpec, RecipeSpec, RecommendedDefaultsSpec, RetiredFieldSpec, RewriterSamplingSpec,
    RuntimeKind, SchemaError, SlotKind, SlotSpec, StagedInputs, StagedMedia, WeightsOutputSpec,
    entrypoint_spec,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::shared::{MODEL_RESULT_JSON, QUANTIZE_SOURCE_SLOTS, QuantizeInput};

const ALL_STAGED_KINDS: &[MediaKind] = &[MediaKind::Image, MediaKind::Video, MediaKind::Audio];

/// Typed staged binary/latents file reference (`latents`, `context`, `earlier_latents`) parsed
/// and resolved once at the runtime boundary (`cr-455`).
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(transparent)]
pub struct H3StagedFileInput(pub StagedMedia);

impl InputFieldSchema for H3StagedFileInput {
    fn field_type_json() -> Value {
        json!("json")
    }

    fn parse_wire_field(field: &str, value: Value) -> Result<Self, SchemaError> {
        StagedMedia::from_wire_value(field, value).map(Self)
    }

    fn validate_field(&self, field: &str) -> Result<(), SchemaError> {
        self.0.validate_ref(field)
    }

    fn resolve_staged_field(
        &mut self,
        field: &str,
        _allowed_kinds: &[MediaKind],
        staged: &StagedInputs,
    ) -> Result<(), SchemaError> {
        self.0.resolve_any_of(field, ALL_STAGED_KINDS, staged)
    }
}

/// Typed MiniMax-H3 video take envelope (`video` on `retake`/`upscale` and `pickup.take` on
/// `generate`), parsed and staged-resolved once at the runtime boundary (`cr-455`).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct H3VideoTakeInput {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video: Option<StagedMedia>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latents: Option<StagedMedia>,
    #[serde(default)]
    pub own: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

impl InputFieldSchema for H3VideoTakeInput {
    fn field_type_json() -> Value {
        json!("json")
    }

    fn parse_wire_field(field: &str, value: Value) -> Result<Self, SchemaError> {
        match value {
            Value::String(_) => Ok(Self {
                video: Some(StagedMedia::from_wire_value(field, value)?),
                latents: None,
                own: false,
                description: None,
            }),
            Value::Object(mut obj) => {
                if let Some(ty) = obj.remove("type").filter(|v| !v.is_null()) {
                    let s = ty.as_str().ok_or_else(|| SchemaError::InvalidType {
                        field: format!("{field}.type"),
                        message: "expected string `video`".into(),
                    })?;
                    if !s.trim().eq_ignore_ascii_case("video") {
                        return Err(SchemaError::InvalidType {
                            field: format!("{field}.type"),
                            message: format!("expected `video`, got {s:?}"),
                        });
                    }
                }
                if let Some(meta) = obj.remove("metadata").filter(|v| !v.is_null())
                    && !meta.is_object()
                {
                    return Err(SchemaError::InvalidType {
                        field: format!("{field}.metadata"),
                        message: "expected JSON object".into(),
                    });
                }
                let latents = obj
                    .remove("latents")
                    .filter(|v| !v.is_null())
                    .map(|v| StagedMedia::from_wire_value(&format!("{field}.latents"), v))
                    .transpose()?;
                let own = match obj.remove("own") {
                    None | Some(Value::Null) => false,
                    Some(Value::Bool(b)) => b,
                    Some(_) => {
                        return Err(SchemaError::InvalidType {
                            field: format!("{field}.own"),
                            message: "expected boolean".into(),
                        });
                    }
                };
                let description = match obj.remove("description") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(s)) => Some(s),
                    Some(_) => {
                        return Err(SchemaError::InvalidType {
                            field: format!("{field}.description"),
                            message: "expected string".into(),
                        });
                    }
                };
                let video = obj
                    .remove("file")
                    .or_else(|| obj.remove("asset"))
                    .or_else(|| obj.remove("video"))
                    .or_else(|| obj.remove("id"))
                    .filter(|v| !v.is_null())
                    .map(|v| StagedMedia::from_wire_value(&format!("{field}.file"), v))
                    .transpose()?;
                if let Some((unknown, _)) = obj.into_iter().next() {
                    return Err(SchemaError::InvalidType {
                        field: field.to_owned(),
                        message: format!("unexpected key `{unknown}` in video take object"),
                    });
                }
                if video.is_none() && latents.is_none() {
                    return Err(SchemaError::InvalidType {
                        field: field.to_owned(),
                        message: "video take must provide a staged `file`/`asset` or `latents`"
                            .into(),
                    });
                }
                Ok(Self {
                    video,
                    latents,
                    own,
                    description,
                })
            }
            _ => Err(SchemaError::InvalidType {
                field: field.to_owned(),
                message: "expected staged video reference string or object".into(),
            }),
        }
    }

    fn validate_field(&self, field: &str) -> Result<(), SchemaError> {
        if let Some(ref v) = self.video {
            v.validate_ref(field)?;
        }
        if let Some(ref l) = self.latents {
            l.validate_ref(&format!("{field}.latents"))?;
        }
        Ok(())
    }

    fn resolve_staged_field(
        &mut self,
        field: &str,
        _allowed_kinds: &[MediaKind],
        staged: &StagedInputs,
    ) -> Result<(), SchemaError> {
        if let Some(ref mut v) = self.video {
            v.resolve(field, MediaKind::Video, staged)?;
        }
        if let Some(ref mut l) = self.latents {
            l.resolve_any_of(&format!("{field}.latents"), ALL_STAGED_KINDS, staged)?;
        }
        Ok(())
    }
}

/// Typed `pickup` continuation input (`{ take, out_frame }`) on `minimax-h3/generate` (`cr-455`).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct H3PickupInput {
    pub take: H3VideoTakeInput,
    pub out_frame: u32,
}

impl InputFieldSchema for H3PickupInput {
    fn field_type_json() -> Value {
        json!("json")
    }

    fn parse_wire_field(field: &str, value: Value) -> Result<Self, SchemaError> {
        let Value::Object(mut obj) = value else {
            return Err(SchemaError::InvalidType {
                field: field.to_owned(),
                message: "expected object `{ take, out_frame }`".into(),
            });
        };
        let take_val = obj
            .remove("take")
            .filter(|v| !v.is_null())
            .ok_or_else(|| SchemaError::InvalidType {
                field: format!("{field}.take"),
                message: "missing required `take` field".into(),
            })?;
        let take = H3VideoTakeInput::parse_wire_field(&format!("{field}.take"), take_val)?;
        let out_frame_val = obj
            .remove("out_frame")
            .filter(|v| !v.is_null())
            .ok_or_else(|| SchemaError::InvalidType {
                field: format!("{field}.out_frame"),
                message: "missing required `out_frame` integer >= 1".into(),
            })?;
        let out_frame = out_frame_val
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| n >= 1)
            .ok_or_else(|| SchemaError::InvalidType {
                field: format!("{field}.out_frame"),
                message: "`out_frame` must be an integer >= 1".into(),
            })?;
        if let Some((unknown, _)) = obj.into_iter().next() {
            return Err(SchemaError::InvalidType {
                field: field.to_owned(),
                message: format!("unexpected key `{unknown}` in pickup object"),
            });
        }
        Ok(Self { take, out_frame })
    }

    fn validate_field(&self, field: &str) -> Result<(), SchemaError> {
        self.take.validate_field(&format!("{field}.take"))?;
        if self.out_frame < 1 {
            return Err(SchemaError::OutOfRangeI64 {
                field: format!("{field}.out_frame"),
                value: i64::from(self.out_frame),
                min: 1,
                max: i64::from(u32::MAX),
            });
        }
        Ok(())
    }

    fn resolve_staged_field(
        &mut self,
        field: &str,
        allowed_kinds: &[MediaKind],
        staged: &StagedInputs,
    ) -> Result<(), SchemaError> {
        self.take
            .resolve_staged_field(&format!("{field}.take"), allowed_kinds, staged)
    }
}

/// Typed video-clip metadata entry on `minimax-h3/ref2va_segment` (`videos`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct H3SegmentVideoMeta {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop: Option<i64>,
}

impl InputFieldSchema for H3SegmentVideoMeta {
    fn field_type_json() -> Value {
        json!("json")
    }

    fn parse_wire_field(field: &str, value: Value) -> Result<Self, SchemaError> {
        let parsed: Self = serde_json::from_value(value).map_err(|e| SchemaError::InvalidType {
            field: field.to_owned(),
            message: e.to_string(),
        })?;
        parsed.validate_field(field)?;
        Ok(parsed)
    }

    fn validate_field(&self, field: &str) -> Result<(), SchemaError> {
        if let Some(s) = self.start
            && s < 0
        {
            return Err(SchemaError::OutOfRangeI64 {
                field: format!("{field}.start"),
                value: s,
                min: 0,
                max: i64::MAX,
            });
        }
        if let Some(s) = self.stop
            && s < 0
        {
            return Err(SchemaError::OutOfRangeI64 {
                field: format!("{field}.stop"),
                value: s,
                min: 0,
                max: i64::MAX,
            });
        }
        Ok(())
    }
}

/// Typed `previous_provenance` record on `minimax-h3/ref2va_segment`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct H3SegmentProvenance {
    pub model_manifest: String,
    #[serde(default)]
    pub turbo_lora_manifest: String,
}

impl InputFieldSchema for H3SegmentProvenance {
    fn field_type_json() -> Value {
        json!("json")
    }

    fn parse_wire_field(field: &str, value: Value) -> Result<Self, SchemaError> {
        serde_json::from_value(value).map_err(|e| SchemaError::InvalidType {
            field: field.to_owned(),
            message: e.to_string(),
        })
    }
}

/// Typed `held` / `suffix` clip anchor on `minimax-h3/ref2va_segment`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct H3SegmentClipRef {
    pub video: StagedMedia,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latents: Option<StagedMedia>,
    pub at: i64,
}

impl InputFieldSchema for H3SegmentClipRef {
    fn field_type_json() -> Value {
        json!("json")
    }

    fn parse_wire_field(field: &str, value: Value) -> Result<Self, SchemaError> {
        let Value::Object(mut obj) = value else {
            return Err(SchemaError::InvalidType {
                field: field.to_owned(),
                message: "expected clip object `{ video, latents?, at }`".into(),
            });
        };
        let video_val = obj
            .remove("video")
            .filter(|v| !v.is_null())
            .ok_or_else(|| SchemaError::InvalidType {
                field: format!("{field}.video"),
                message: "missing required `video`".into(),
            })?;
        let video = StagedMedia::from_wire_value(&format!("{field}.video"), video_val)?;
        let latents = obj
            .remove("latents")
            .filter(|v| !v.is_null())
            .map(|v| StagedMedia::from_wire_value(&format!("{field}.latents"), v))
            .transpose()?;
        let at = obj
            .remove("at")
            .and_then(|v| v.as_i64())
            .ok_or_else(|| SchemaError::InvalidType {
                field: format!("{field}.at"),
                message: "missing required integer `at` >= 0".into(),
            })?;
        if let Some((unknown, _)) = obj.into_iter().next() {
            return Err(SchemaError::InvalidType {
                field: field.to_owned(),
                message: format!("unexpected key `{unknown}` in clip object"),
            });
        }
        let parsed = Self { video, latents, at };
        parsed.validate_field(field)?;
        Ok(parsed)
    }

    fn validate_field(&self, field: &str) -> Result<(), SchemaError> {
        self.video.validate_ref(&format!("{field}.video"))?;
        if let Some(ref l) = self.latents {
            l.validate_ref(&format!("{field}.latents"))?;
        }
        if self.at < 0 {
            return Err(SchemaError::OutOfRangeI64 {
                field: format!("{field}.at"),
                value: self.at,
                min: 0,
                max: i64::MAX,
            });
        }
        Ok(())
    }

    fn resolve_staged_field(
        &mut self,
        field: &str,
        _allowed_kinds: &[MediaKind],
        staged: &StagedInputs,
    ) -> Result<(), SchemaError> {
        self.video
            .resolve(&format!("{field}.video"), MediaKind::Video, staged)?;
        if let Some(ref mut l) = self.latents {
            l.resolve_any_of(&format!("{field}.latents"), ALL_STAGED_KINDS, staged)?;
        }
        Ok(())
    }
}

/// Typed reference asset item on `minimax-h3/ref2va_segment` (`assets`).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct H3SegmentAssetInput {
    pub asset: StagedMedia,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fidelity: Option<String>,
}

const ASSET_FIDELITIES: &[&str] = &["auto", "high", "low", "medium"];

impl InputFieldSchema for H3SegmentAssetInput {
    fn field_type_json() -> Value {
        json!("json")
    }

    fn parse_wire_field(field: &str, value: Value) -> Result<Self, SchemaError> {
        let Value::Object(mut obj) = value else {
            return Err(SchemaError::InvalidType {
                field: field.to_owned(),
                message: "expected asset object `{ asset, label?, fidelity? }`".into(),
            });
        };
        let asset_val = obj
            .remove("asset")
            .filter(|v| !v.is_null())
            .ok_or_else(|| SchemaError::InvalidType {
                field: format!("{field}.asset"),
                message: "missing required `asset`".into(),
            })?;
        let asset = StagedMedia::from_wire_value(&format!("{field}.asset"), asset_val)?;
        let label = match obj.remove("label") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(s),
            Some(_) => {
                return Err(SchemaError::InvalidType {
                    field: format!("{field}.label"),
                    message: "expected string".into(),
                });
            }
        };
        let fidelity = match obj.remove("fidelity") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(s),
            Some(_) => {
                return Err(SchemaError::InvalidType {
                    field: format!("{field}.fidelity"),
                    message: "expected string".into(),
                });
            }
        };
        if let Some((unknown, _)) = obj.into_iter().next() {
            return Err(SchemaError::InvalidType {
                field: field.to_owned(),
                message: format!("unexpected key `{unknown}` in asset object"),
            });
        }
        let parsed = Self {
            asset,
            label,
            fidelity,
        };
        parsed.validate_field(field)?;
        Ok(parsed)
    }

    fn validate_field(&self, field: &str) -> Result<(), SchemaError> {
        self.asset.validate_ref(&format!("{field}.asset"))?;
        if let Some(ref f) = self.fidelity
            && !ASSET_FIDELITIES.contains(&f.as_str())
        {
            return Err(SchemaError::InvalidChoiceStr {
                field: format!("{field}.fidelity"),
                value: f.clone(),
                choices: ASSET_FIDELITIES,
            });
        }
        Ok(())
    }

    fn resolve_staged_field(
        &mut self,
        field: &str,
        _allowed_kinds: &[MediaKind],
        staged: &StagedInputs,
    ) -> Result<(), SchemaError> {
        self.asset
            .resolve_any_of(&format!("{field}.asset"), ALL_STAGED_KINDS, staged)
    }
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(
    entrypoint = "edit",
    summary = "A plate edited from `prompt` on Ref2VA under the chosen edit's LoRA slot. With no picture mentioned in `prompt`, the plate's own first frame is the picture.",
    retired(
        "instructions" => "The `instructions` field is retired; use `prompt` instead.",
        "summary" => "The `summary` field is retired; use `prompt` instead.",
        "beats" => "The `beats` field is retired; use `prompt` and `duration_s` instead.",
        "soundscape" => "The `soundscape` field is retired; describe audio in `prompt` instead.",
        "music" => "The `music` field is retired; describe music in `prompt` instead."
    )
)]
pub struct EditInput {
    #[cozy(staged_media(video))]
    pub plate: StagedMedia,
    #[cozy(choices("character_swap", "head_swap", "motion_transfer", "style_transfer", "vfx_edit"), default = "vfx_edit", extra_json = "{\"label\":\"Edit\",\"options\":{\"character_swap\":{\"description\":\"Replace the main guide subject with the character in a reference image while following the guide performance\",\"words\":\"Character swap\"},\"head_swap\":{\"description\":\"Experimental reference-image head replacement over an aligned source video\",\"words\":\"Head swap\"},\"motion_transfer\":{\"description\":\"The character in the reference performs the guide video's motion\",\"words\":\"Motion transfer\"},\"style_transfer\":{\"description\":\"Transfer a visual style from an image or text description onto a video\",\"words\":\"Style transfer\"},\"vfx_edit\":{\"description\":\"General prompt-directed VFX editing with an aligned source video\",\"words\":\"VFX edit\"}}}")]
    pub edit: String,
    #[cozy(staged_media(audio, image, video), default, type_json = "{\"prompt\":{\"kinds\":[\"audio\",\"image\",\"video\"],\"labels\":[{\"as\":\"<{name}>\"}],\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    #[cozy(range(5.0..=15.0), alias = "duration", extra_json = "{\"step\":1,\"unit\":\"s\"}", type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub duration_s: Option<f64>,
    #[cozy(default = true)]
    pub turbo: bool,
    #[cozy(choices("draft", "standard", "full"), default = "standard")]
    pub quality: String,
    pub seed: Option<u64>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "fl2va_segment", summary = "A segment on FL2VA: its text and its first and/or last keyframe, or text alone.")]
pub struct Fl2vaSegmentInput {
    pub prompt: String,
    #[cozy(type_json = "\"int\"")]
    pub seed: u64,
    #[cozy(range(5..=15))]
    pub duration_s: i64,
    #[cozy(type_json = "{\"union\":[\"int\",\"null\"]}")]
    pub steps: Option<i64>,
    pub turbo: bool,
    #[cozy(choices("draft", "standard", "full"), default = "standard")]
    pub quality: String,
    #[cozy(staged_media(image))]
    pub first_frame: Option<StagedMedia>,
    #[cozy(staged_media(image))]
    pub last_frame: Option<StagedMedia>,
    pub canvas: Vec<i64>,
    #[cozy(choices(0, 22, 39, 56), default = 0)]
    pub next_context_frames: i64,
    #[cozy(default = false)]
    pub next_context_audio: bool,
    #[cozy(default = false)]
    pub latents: bool,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(
    entrypoint = "generate",
    summary = "One continuous shot up to 15 seconds, with sound: a single prompt with optional audio, image, and video references, duration, optional first and last frame, and Pick up from here, which continues a take from a frame. Returns the video and its latents, which a pickup of it resumes and an upscale starts from.",
    retired(
        "instructions" => "The `instructions` field is retired; use `prompt` instead.",
        "summary" => "The `summary` field is retired; use `prompt` instead.",
        "beats" => "The `beats` field is retired; use `prompt` and `duration_s` instead.",
        "soundscape" => "The `soundscape` field is retired; describe audio in `prompt` instead.",
        "music" => "The `music` field is retired; describe music in `prompt` instead."
    )
)]
pub struct GenerateInput {
    #[cozy(staged_media(audio, image, video), default, type_json = "{\"prompt\":{\"kinds\":[\"audio\",\"image\",\"video\"],\"labels\":[{\"as\":\"<{name}>\"}],\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    #[cozy(default = 5.0, range(5.0..=15.0), alias = "duration", extra_json = "{\"step\":1,\"unit\":\"s\"}")]
    pub duration_s: f64,
    #[cozy(extra_json = "{\"ratios\":{\"max\":4,\"min\":0.25}}")]
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(staged_media(image))]
    pub first_frame: Option<StagedMedia>,
    #[cozy(staged_media(image))]
    pub last_frame: Option<StagedMedia>,
    #[cozy(default = true)]
    pub turbo: bool,
    #[cozy(choices("draft", "standard", "full"), default = "standard")]
    pub quality: String,
    #[cozy(range(1..=100), advanced, type_json = "{\"union\":[\"int\",\"null\"]}")]
    pub steps: Option<i64>,
    #[cozy(choices(22, 39, 56), default = 22)]
    pub carried_frames: i64,
    pub seed: Option<u64>,
    #[cozy(type_json = "{\"union\":[\"null\",{\"pickup\":{\"fields\":[{\"name\":\"take\",\"type\":{\"fields\":[{\"default\":null,\"name\":\"latents\",\"type\":{\"union\":[\"null\",{\"asset\":\"latents\"}]},\"wire\":\"optional\"},{\"default\":false,\"name\":\"own\",\"type\":\"bool\",\"wire\":\"optional\"}],\"media\":\"video\"}},{\"extra\":{\"snap\":{\"every\":17,\"first\":124,\"offset\":5}},\"name\":\"out_frame\",\"type\":\"int\"}]}}]}")]
    pub pickup: Option<H3PickupInput>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "ref2va_segment", summary = "A segment on Ref2VA: its references, the context it carries in (a predecessor's, a cut take's, or a video's frames encoded), a redo's suffix, and its successor's.")]
pub struct Ref2vaSegmentInput {
    pub prompt: String,
    #[cozy(type_json = "\"int\"")]
    pub seed: u64,
    #[cozy(range(5..=15), type_json = "{\"union\":[\"int\",\"null\"]}")]
    pub duration_s: Option<i64>,
    #[cozy(type_json = "{\"union\":[\"int\",\"null\"]}")]
    pub steps: Option<i64>,
    pub turbo: bool,
    pub frames: i64,
    #[cozy(type_json = "{\"list\":{\"fields\":[{\"name\":\"anchor\",\"type\":\"bool\",\"wire\":\"optional\"},{\"constraints\":{\"ge\":0},\"name\":\"start\",\"type\":\"int\",\"wire\":\"optional\"},{\"constraints\":{\"ge\":0},\"name\":\"stop\",\"type\":\"int\",\"wire\":\"optional\"}]}}")]
    pub videos: Vec<H3SegmentVideoMeta>,
    pub canvas: Vec<i64>,
    #[cozy(choices(0, 22, 39, 56), default = 0)]
    pub context_frames: i64,
    #[cozy(default = false)]
    pub context_audio: bool,
    #[cozy(choices(0, 22, 39, 56), default = 0)]
    pub next_context_frames: i64,
    #[cozy(default = false)]
    pub next_context_audio: bool,
    #[cozy(type_json = "{\"union\":[\"null\",{\"fields\":[{\"name\":\"model_manifest\",\"type\":\"str\"},{\"default\":\"\",\"name\":\"turbo_lora_manifest\",\"type\":\"str\",\"wire\":\"optional\"}]}]}")]
    pub previous_provenance: Option<H3SegmentProvenance>,
    #[cozy(type_json = "{\"union\":[\"null\",{\"asset\":\"file\"}]}")]
    pub context: Option<H3StagedFileInput>,
    #[cozy(type_json = "{\"union\":[\"null\",{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776},\"name\":\"video\",\"type\":{\"asset\":\"video\"}},{\"default\":null,\"name\":\"latents\",\"type\":{\"union\":[\"null\",{\"asset\":\"file\"}]},\"wire\":\"optional\"},{\"constraints\":{\"ge\":0},\"name\":\"at\",\"type\":\"int\"}]}]}")]
    pub held: Option<H3SegmentClipRef>,
    #[cozy(range(1..=362), type_json = "{\"union\":[\"int\",\"null\"]}")]
    pub new_frames: Option<i64>,
    #[cozy(type_json = "{\"union\":[\"null\",{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776},\"name\":\"video\",\"type\":{\"asset\":\"video\"}},{\"default\":null,\"name\":\"latents\",\"type\":{\"union\":[\"null\",{\"asset\":\"file\"}]},\"wire\":\"optional\"},{\"constraints\":{\"ge\":0},\"name\":\"at\",\"type\":\"int\"}]}]}")]
    pub suffix: Option<H3SegmentClipRef>,
    #[cozy(choices(0, 22, 39, 56), default = 0)]
    pub suffix_frames: i64,
    #[cozy(default = false)]
    pub suffix_audio: bool,
    #[cozy(default = 0, ge = 0)]
    pub tail: i64,
    #[cozy(default = false)]
    pub lead: bool,
    #[cozy(default = false)]
    pub closes: bool,
    #[cozy(staged_media(image))]
    pub first_frame: Option<StagedMedia>,
    #[cozy(staged_media(image))]
    pub last_frame: Option<StagedMedia>,
    #[cozy(default)]
    pub picture_edges: Vec<i64>,
    #[cozy(default)]
    pub characters: Vec<String>,
    #[cozy(default = false)]
    pub latents: bool,
    #[cozy(default, type_json = "{\"list\":{\"asset\":\"file\"}}")]
    pub earlier_latents: Vec<H3StagedFileInput>,
    #[cozy(staged_media(video), default)]
    pub earlier_videos: Vec<StagedMedia>,
    #[cozy(choices("draft", "standard", "full"), default = "standard")]
    pub quality: String,
    #[cozy(min_length = 1, max_length = 12, type_json = "{\"list\":{\"fields\":[{\"name\":\"asset\",\"type\":{\"asset\":\"file\"}},{\"name\":\"label\",\"type\":\"str\",\"wire\":\"optional\"},{\"name\":\"fidelity\",\"type\":{\"literal\":[\"auto\",\"high\",\"low\",\"medium\"]},\"wire\":\"optional\"}]}}")]
    pub assets: Vec<H3SegmentAssetInput>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "regenerate_shot", summary = "Regenerate-2K over a whole shot: its 768p latent upscaled, refined at `resolution` (in overlapping windows past `refine_math.WINDOW_ROWS`), and decoded with its soundtrack.", retired("strength" => "Use `denoise` instead of `strength`."))]
pub struct RegenerateShotInput {
    #[cozy(staged_media(video))]
    pub video: StagedMedia,
    #[cozy(type_json = "{\"union\":[\"null\",{\"asset\":\"latents\"}]}")]
    pub latents: Option<H3StagedFileInput>,
    pub prompt: String,
    #[cozy(choices("768p", "1080p", "1440p", "2160p"), default = "1440p")]
    pub resolution: String,
    #[cozy(default = 0.7)]
    pub denoise: f64,
    #[cozy(type_json = "\"int\"")]
    pub seed: u64,
    #[cozy(choices("draft", "standard", "full"), default = "standard")]
    pub quality: String,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "retake", summary = "A range of a take made again from `prompt`, its picture and sound, the rest kept (README.md): the take is cut at the range's edges on H3's grid and only the middle is made, going on from the 22 frames before it, and landing on a shot change at its end or else on the 39 frames after it, held with their sound.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct RetakeInput {
    #[cozy(type_json = "{\"fields\":[{\"default\":null,\"name\":\"latents\",\"type\":{\"union\":[\"null\",{\"asset\":\"latents\"}]},\"wire\":\"optional\"},{\"default\":false,\"name\":\"own\",\"type\":\"bool\",\"wire\":\"optional\"}],\"media\":\"video\"}")]
    pub video: H3VideoTakeInput,
    #[cozy(range(0.0..=3600.0), extra_json = "{\"unit\":\"s\"}")]
    pub start_s: f64,
    #[cozy(range(0.0..=3600.0), extra_json = "{\"unit\":\"s\"}")]
    pub end_s: f64,
    #[cozy(staged_media(audio, image, video), default, extra_json = "{\"placeholder\":\"What happens instead, and what is heard\"}", type_json = "{\"prompt\":{\"kinds\":[\"audio\",\"image\",\"video\"],\"labels\":[{\"as\":\"<{name}>\"}],\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    #[cozy(default = true)]
    pub turbo: bool,
    #[cozy(choices("draft", "standard", "full"), default = "standard")]
    pub quality: String,
    pub seed: Option<u64>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "upscale", summary = "A take at 1080p, 1440p or 2160p, its sound kept (UPSCALE.md): its 768p latents upscaled and refined by H3 under the Regenerate LoRA, else its frames, from `prompt`, else the text the latents carry, else its description. A video already that big comes back as it is.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead.", "strength" => "Use `denoise` instead of `strength`."))]
pub struct UpscaleInput {
    #[cozy(type_json = "{\"fields\":[{\"default\":null,\"name\":\"latents\",\"type\":{\"union\":[\"null\",{\"asset\":\"latents\"}]},\"wire\":\"optional\"},{\"default\":false,\"name\":\"own\",\"type\":\"bool\",\"wire\":\"optional\"}],\"media\":\"video\"}")]
    pub video: H3VideoTakeInput,
    #[cozy(default, extra_json = "{\"placeholder\":\"Describe the video (empty: an H3 take's own text)\"}")]
    pub prompt: PromptInput,
    #[cozy(choices("1080p", "1440p", "2160p"), default = "1440p")]
    pub to: String,
    #[cozy(default = 0.7, range(0.7..=0.909), advanced)]
    pub denoise: f64,
}

const EDIT_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "character_swap",
        kind: SlotKind::Weights,
        required: true,
        default_ref: Some("alissonerdx/minimax-h3-character-swap@0.1.0"),
        class: Some("Model"),
        needs: Some("request.edit == \"character_swap\""),
        weights: true,
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "head_swap",
        kind: SlotKind::Weights,
        required: true,
        default_ref: Some("alissonerdx/minimax-h3-head-swap@0.1.0"),
        class: Some("Model"),
        needs: Some("request.edit == \"head_swap\""),
        weights: true,
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "style_transfer",
        kind: SlotKind::Weights,
        required: true,
        default_ref: Some("alissonerdx/minimax-h3-style-transfer@0.1.0"),
        class: Some("Model"),
        needs: Some("request.edit == \"style_transfer\""),
        weights: true,
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "vfx_edit",
        kind: SlotKind::Weights,
        required: true,
        default_ref: Some("alissonerdx/minimax-h3-vfx-edit@0.1.0"),
        class: Some("Model"),
        needs: Some("request.edit == \"vfx_edit\""),
        weights: true,
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "motion_transfer",
        kind: SlotKind::Weights,
        required: true,
        default_ref: Some("alissonerdx/minimax-h3-motion-transfer@0.1.0"),
        class: Some("Model"),
        needs: Some("request.edit == \"motion_transfer\""),
        weights: true,
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const FL2VA_SEGMENT_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "base_model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("minimaxai/minimax-h3@1.0.0-rc.8"),
        class: Some("H3TurboBase"),
        components: &["audio_vae", "transformer", "vae"],
        component_use: &[
            ("carried_sound", &["audio_vae"]),
            ("condition_fl2va_media", &["vae"]),
            ("condition_ref2va_media", &["audio_vae", "vae"]),
            ("decode_audio", &["audio_vae"]),
            ("decode_latents", &["vae"]),
            ("decode_video", &["vae"]),
            ("encode_clip", &["vae"]),
            ("held_sound", &["audio_vae"]),
            ("refine", &["transformer"]),
            ("sample_fl2va", &["transformer"]),
            ("sample_fl2va_turbo", &["transformer"]),
            ("sample_ref2va", &["transformer_ref"]),
            ("sample_ref2va_turbo", &["transformer_ref"]),
            ("silence", &["audio_vae"]),
        ],
        lora_target: Some("transformer"),
        loras: Some(&["transformer"]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "text_encoder",
        kind: SlotKind::TextEncoder,
        required: true,
        default_ref: Some("llmfan46/qwen3-vl-32b-instruct-ultra-uncensored-heretic@0.1.1"),
        class: Some("H3TextEncoder"),
        components: &["text_encoder"],
        component_use: &[
            ("condition", &["text_encoder"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        placeable: &["text_encoder"],
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "turbo_lora",
        kind: SlotKind::Lora,
        required: true,
        default_ref: Some("alibaba-pai/minimax-h3-turbo-lora@1.0.1"),
        class: Some("H3TurboLoRA"),
        components: &["fl2va_turbo"],
        component_use: &[
            ("sample_fl2va", &["fl2va_turbo"]),
            ("sample_ref2va", &["ref2va_turbo"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const GENERATE_SLOTS: &[SlotSpec] = &[
];

const REF2VA_SEGMENT_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "base_model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("minimaxai/minimax-h3@1.0.0-rc.8"),
        class: Some("H3TurboBase"),
        components: &["audio_vae", "transformer_ref", "vae"],
        component_use: &[
            ("carried_sound", &["audio_vae"]),
            ("condition_fl2va_media", &["vae"]),
            ("condition_ref2va_media", &["audio_vae", "vae"]),
            ("decode_audio", &["audio_vae"]),
            ("decode_latents", &["vae"]),
            ("decode_video", &["vae"]),
            ("encode_clip", &["vae"]),
            ("held_sound", &["audio_vae"]),
            ("refine", &["transformer"]),
            ("sample_fl2va", &["transformer"]),
            ("sample_fl2va_turbo", &["transformer"]),
            ("sample_ref2va", &["transformer_ref"]),
            ("sample_ref2va_turbo", &["transformer_ref"]),
            ("silence", &["audio_vae"]),
        ],
        lora_target: Some("transformer_ref"),
        loras: Some(&["transformer_ref"]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "text_encoder",
        kind: SlotKind::TextEncoder,
        required: true,
        default_ref: Some("llmfan46/qwen3-vl-32b-instruct-ultra-uncensored-heretic@0.1.1"),
        class: Some("H3TextEncoder"),
        components: &["text_encoder"],
        component_use: &[
            ("condition", &["text_encoder"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        placeable: &["text_encoder"],
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "turbo_lora",
        kind: SlotKind::Lora,
        required: true,
        default_ref: Some("alibaba-pai/minimax-h3-turbo-lora@1.0.1"),
        class: Some("H3TurboLoRA"),
        components: &["ref2va_turbo"],
        component_use: &[
            ("sample_fl2va", &["fl2va_turbo"]),
            ("sample_ref2va", &["ref2va_turbo"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const REGENERATE_SHOT_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "base_model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("minimaxai/minimax-h3@1.0.0-rc.8"),
        class: Some("H3TurboBase"),
        components: &["audio_vae", "transformer", "vae"],
        component_use: &[
            ("carried_sound", &["audio_vae"]),
            ("condition_fl2va_media", &["vae"]),
            ("condition_ref2va_media", &["audio_vae", "vae"]),
            ("decode_audio", &["audio_vae"]),
            ("decode_latents", &["vae"]),
            ("decode_video", &["vae"]),
            ("encode_clip", &["vae"]),
            ("held_sound", &["audio_vae"]),
            ("refine", &["transformer"]),
            ("sample_fl2va", &["transformer"]),
            ("sample_fl2va_turbo", &["transformer"]),
            ("sample_ref2va", &["transformer_ref"]),
            ("sample_ref2va_turbo", &["transformer_ref"]),
            ("silence", &["audio_vae"]),
        ],
        lora_target: Some("transformer"),
        loras: Some(&["transformer"]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "text_encoder",
        kind: SlotKind::TextEncoder,
        required: true,
        default_ref: Some("llmfan46/qwen3-vl-32b-instruct-ultra-uncensored-heretic@0.1.1"),
        class: Some("H3TextEncoder"),
        components: &["text_encoder"],
        component_use: &[
            ("condition", &["text_encoder"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        placeable: &["text_encoder"],
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "regenerate_lora",
        kind: SlotKind::Lora,
        required: true,
        default_ref: Some("efficient-large-model/open-h3-regenerate-2k@0.1.0"),
        class: Some("H3RegenerateLoRA"),
        components: &["fl2va_regenerate"],
        component_use: &[
            ("refine", &["fl2va_regenerate"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "latent_upscaler",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("lbh-123-ai/h3-latent-upscaler@0.1.2"),
        class: Some("H3LatentUpscaler"),
        components: &["upscaler"],
        component_use: &[
            ("upscale", &["upscaler"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const RETAKE_SLOTS: &[SlotSpec] = &[
];

const UPSCALE_SLOTS: &[SlotSpec] = &[
];

const EDIT_CALLS: &[CallSpec] = &[
    CallSpec {
        package: "minimax-h3",
        function: "fl2va_segment",
        accelerator: Some(true),
        needs: Some("false"),
        gpus: &[],
        models: &[
            SlotSpec {
                name: "base_model",
                kind: SlotKind::Checkpoint,
                required: true,
                default_ref: Some("minimaxai/minimax-h3@1.0.0-rc.8"),
                class: Some("H3TurboBase"),
                components: &["audio_vae", "transformer", "vae"],
                component_use: &[
                    ("carried_sound", &["audio_vae"]),
                    ("condition_fl2va_media", &["vae"]),
                    ("condition_ref2va_media", &["audio_vae", "vae"]),
                    ("decode_audio", &["audio_vae"]),
                    ("decode_latents", &["vae"]),
                    ("decode_video", &["vae"]),
                    ("encode_clip", &["vae"]),
                    ("held_sound", &["audio_vae"]),
                    ("refine", &["transformer"]),
                    ("sample_fl2va", &["transformer"]),
                    ("sample_fl2va_turbo", &["transformer"]),
                    ("sample_ref2va", &["transformer_ref"]),
                    ("sample_ref2va_turbo", &["transformer_ref"]),
                    ("silence", &["audio_vae"]),
                ],
                lora_target: Some("transformer"),
                loras: Some(&["transformer"]),
                encoded_leaves: Some("accept"),
                ..SlotSpec::EMPTY
            },
            SlotSpec {
                name: "text_encoder",
                kind: SlotKind::TextEncoder,
                required: true,
                default_ref: Some("llmfan46/qwen3-vl-32b-instruct-ultra-uncensored-heretic@0.1.1"),
                class: Some("H3TextEncoder"),
                components: &["text_encoder"],
                component_use: &[
                    ("condition", &["text_encoder"]),
                ],
                loras: Some(&[]),
                encoded_leaves: Some("accept"),
                placeable: &["text_encoder"],
                ..SlotSpec::EMPTY
            },
            SlotSpec {
                name: "turbo_lora",
                kind: SlotKind::Lora,
                required: true,
                default_ref: Some("alibaba-pai/minimax-h3-turbo-lora@1.0.1"),
                class: Some("H3TurboLoRA"),
                components: &["fl2va_turbo"],
                component_use: &[
                    ("sample_fl2va", &["fl2va_turbo"]),
                    ("sample_ref2va", &["ref2va_turbo"]),
                ],
                loras: Some(&[]),
                encoded_leaves: Some("accept"),
                ..SlotSpec::EMPTY
            },
        ],
    },
    CallSpec {
        package: "minimax-h3",
        function: "ref2va_segment",
        accelerator: Some(true),
        needs: Some("true"),
        gpus: &[],
        models: &[
            SlotSpec {
                name: "base_model",
                kind: SlotKind::Checkpoint,
                required: true,
                default_ref: Some("minimaxai/minimax-h3@1.0.0-rc.8"),
                class: Some("H3TurboBase"),
                components: &["audio_vae", "transformer_ref", "vae"],
                component_use: &[
                    ("carried_sound", &["audio_vae"]),
                    ("condition_fl2va_media", &["vae"]),
                    ("condition_ref2va_media", &["audio_vae", "vae"]),
                    ("decode_audio", &["audio_vae"]),
                    ("decode_latents", &["vae"]),
                    ("decode_video", &["vae"]),
                    ("encode_clip", &["vae"]),
                    ("held_sound", &["audio_vae"]),
                    ("refine", &["transformer"]),
                    ("sample_fl2va", &["transformer"]),
                    ("sample_fl2va_turbo", &["transformer"]),
                    ("sample_ref2va", &["transformer_ref"]),
                    ("sample_ref2va_turbo", &["transformer_ref"]),
                    ("silence", &["audio_vae"]),
                ],
                lora_target: Some("transformer_ref"),
                loras: Some(&["transformer_ref"]),
                encoded_leaves: Some("accept"),
                ..SlotSpec::EMPTY
            },
            SlotSpec {
                name: "text_encoder",
                kind: SlotKind::TextEncoder,
                required: true,
                default_ref: Some("llmfan46/qwen3-vl-32b-instruct-ultra-uncensored-heretic@0.1.1"),
                class: Some("H3TextEncoder"),
                components: &["text_encoder"],
                component_use: &[
                    ("condition", &["text_encoder"]),
                ],
                loras: Some(&[]),
                encoded_leaves: Some("accept"),
                placeable: &["text_encoder"],
                ..SlotSpec::EMPTY
            },
            SlotSpec {
                name: "turbo_lora",
                kind: SlotKind::Lora,
                required: true,
                default_ref: Some("alibaba-pai/minimax-h3-turbo-lora@1.0.1"),
                class: Some("H3TurboLoRA"),
                components: &["ref2va_turbo"],
                component_use: &[
                    ("sample_fl2va", &["fl2va_turbo"]),
                    ("sample_ref2va", &["ref2va_turbo"]),
                ],
                loras: Some(&[]),
                encoded_leaves: Some("accept"),
                ..SlotSpec::EMPTY
            },
        ],
    },
];

const GENERATE_CALLS: &[CallSpec] = &[
    CallSpec {
        package: "minimax-h3",
        function: "fl2va_segment",
        accelerator: Some(true),
        needs: Some("size(request.prompt.references) == 0 && request.pickup == null"),
        gpus: &[],
        models: &[
            SlotSpec {
                name: "base_model",
                kind: SlotKind::Checkpoint,
                required: true,
                default_ref: Some("minimaxai/minimax-h3@1.0.0-rc.8"),
                class: Some("H3TurboBase"),
                components: &["audio_vae", "transformer", "vae"],
                component_use: &[
                    ("carried_sound", &["audio_vae"]),
                    ("condition_fl2va_media", &["vae"]),
                    ("condition_ref2va_media", &["audio_vae", "vae"]),
                    ("decode_audio", &["audio_vae"]),
                    ("decode_latents", &["vae"]),
                    ("decode_video", &["vae"]),
                    ("encode_clip", &["vae"]),
                    ("held_sound", &["audio_vae"]),
                    ("refine", &["transformer"]),
                    ("sample_fl2va", &["transformer"]),
                    ("sample_fl2va_turbo", &["transformer"]),
                    ("sample_ref2va", &["transformer_ref"]),
                    ("sample_ref2va_turbo", &["transformer_ref"]),
                    ("silence", &["audio_vae"]),
                ],
                lora_target: Some("transformer"),
                loras: Some(&["transformer"]),
                encoded_leaves: Some("accept"),
                ..SlotSpec::EMPTY
            },
            SlotSpec {
                name: "text_encoder",
                kind: SlotKind::TextEncoder,
                required: true,
                default_ref: Some("llmfan46/qwen3-vl-32b-instruct-ultra-uncensored-heretic@0.1.1"),
                class: Some("H3TextEncoder"),
                components: &["text_encoder"],
                component_use: &[
                    ("condition", &["text_encoder"]),
                ],
                loras: Some(&[]),
                encoded_leaves: Some("accept"),
                placeable: &["text_encoder"],
                ..SlotSpec::EMPTY
            },
            SlotSpec {
                name: "turbo_lora",
                kind: SlotKind::Lora,
                required: true,
                default_ref: Some("alibaba-pai/minimax-h3-turbo-lora@1.0.1"),
                class: Some("H3TurboLoRA"),
                components: &["fl2va_turbo"],
                component_use: &[
                    ("sample_fl2va", &["fl2va_turbo"]),
                    ("sample_ref2va", &["ref2va_turbo"]),
                ],
                loras: Some(&[]),
                encoded_leaves: Some("accept"),
                ..SlotSpec::EMPTY
            },
        ],
    },
    CallSpec {
        package: "minimax-h3",
        function: "ref2va_segment",
        accelerator: Some(true),
        needs: Some("size(request.prompt.references) > 0 || request.pickup != null"),
        gpus: &[],
        models: &[
            SlotSpec {
                name: "base_model",
                kind: SlotKind::Checkpoint,
                required: true,
                default_ref: Some("minimaxai/minimax-h3@1.0.0-rc.8"),
                class: Some("H3TurboBase"),
                components: &["audio_vae", "transformer_ref", "vae"],
                component_use: &[
                    ("carried_sound", &["audio_vae"]),
                    ("condition_fl2va_media", &["vae"]),
                    ("condition_ref2va_media", &["audio_vae", "vae"]),
                    ("decode_audio", &["audio_vae"]),
                    ("decode_latents", &["vae"]),
                    ("decode_video", &["vae"]),
                    ("encode_clip", &["vae"]),
                    ("held_sound", &["audio_vae"]),
                    ("refine", &["transformer"]),
                    ("sample_fl2va", &["transformer"]),
                    ("sample_fl2va_turbo", &["transformer"]),
                    ("sample_ref2va", &["transformer_ref"]),
                    ("sample_ref2va_turbo", &["transformer_ref"]),
                    ("silence", &["audio_vae"]),
                ],
                lora_target: Some("transformer_ref"),
                loras: Some(&["transformer_ref"]),
                encoded_leaves: Some("accept"),
                ..SlotSpec::EMPTY
            },
            SlotSpec {
                name: "text_encoder",
                kind: SlotKind::TextEncoder,
                required: true,
                default_ref: Some("llmfan46/qwen3-vl-32b-instruct-ultra-uncensored-heretic@0.1.1"),
                class: Some("H3TextEncoder"),
                components: &["text_encoder"],
                component_use: &[
                    ("condition", &["text_encoder"]),
                ],
                loras: Some(&[]),
                encoded_leaves: Some("accept"),
                placeable: &["text_encoder"],
                ..SlotSpec::EMPTY
            },
            SlotSpec {
                name: "turbo_lora",
                kind: SlotKind::Lora,
                required: true,
                default_ref: Some("alibaba-pai/minimax-h3-turbo-lora@1.0.1"),
                class: Some("H3TurboLoRA"),
                components: &["ref2va_turbo"],
                component_use: &[
                    ("sample_fl2va", &["fl2va_turbo"]),
                    ("sample_ref2va", &["ref2va_turbo"]),
                ],
                loras: Some(&[]),
                encoded_leaves: Some("accept"),
                ..SlotSpec::EMPTY
            },
        ],
    },
];

const RETAKE_CALLS: &[CallSpec] = &[
    CallSpec {
        package: "minimax-h3",
        function: "ref2va_segment",
        accelerator: Some(true),
        needs: Some("true"),
        gpus: &[],
        models: &[
            SlotSpec {
                name: "base_model",
                kind: SlotKind::Checkpoint,
                required: true,
                default_ref: Some("minimaxai/minimax-h3@1.0.0-rc.8"),
                class: Some("H3TurboBase"),
                components: &["audio_vae", "transformer_ref", "vae"],
                component_use: &[
                    ("carried_sound", &["audio_vae"]),
                    ("condition_fl2va_media", &["vae"]),
                    ("condition_ref2va_media", &["audio_vae", "vae"]),
                    ("decode_audio", &["audio_vae"]),
                    ("decode_latents", &["vae"]),
                    ("decode_video", &["vae"]),
                    ("encode_clip", &["vae"]),
                    ("held_sound", &["audio_vae"]),
                    ("refine", &["transformer"]),
                    ("sample_fl2va", &["transformer"]),
                    ("sample_fl2va_turbo", &["transformer"]),
                    ("sample_ref2va", &["transformer_ref"]),
                    ("sample_ref2va_turbo", &["transformer_ref"]),
                    ("silence", &["audio_vae"]),
                ],
                lora_target: Some("transformer_ref"),
                loras: Some(&["transformer_ref"]),
                encoded_leaves: Some("accept"),
                ..SlotSpec::EMPTY
            },
            SlotSpec {
                name: "text_encoder",
                kind: SlotKind::TextEncoder,
                required: true,
                default_ref: Some("llmfan46/qwen3-vl-32b-instruct-ultra-uncensored-heretic@0.1.1"),
                class: Some("H3TextEncoder"),
                components: &["text_encoder"],
                component_use: &[
                    ("condition", &["text_encoder"]),
                ],
                loras: Some(&[]),
                encoded_leaves: Some("accept"),
                placeable: &["text_encoder"],
                ..SlotSpec::EMPTY
            },
            SlotSpec {
                name: "turbo_lora",
                kind: SlotKind::Lora,
                required: true,
                default_ref: Some("alibaba-pai/minimax-h3-turbo-lora@1.0.1"),
                class: Some("H3TurboLoRA"),
                components: &["ref2va_turbo"],
                component_use: &[
                    ("sample_fl2va", &["fl2va_turbo"]),
                    ("sample_ref2va", &["ref2va_turbo"]),
                ],
                loras: Some(&[]),
                encoded_leaves: Some("accept"),
                ..SlotSpec::EMPTY
            },
        ],
    },
];

const UPSCALE_CALLS: &[CallSpec] = &[
    CallSpec {
        package: "minimax-h3",
        function: "regenerate_shot",
        accelerator: Some(true),
        needs: None,
        gpus: &[],
        models: &[
            SlotSpec {
                name: "base_model",
                kind: SlotKind::Checkpoint,
                required: true,
                default_ref: Some("minimaxai/minimax-h3@1.0.0-rc.8"),
                class: Some("H3TurboBase"),
                components: &["audio_vae", "transformer", "vae"],
                component_use: &[
                    ("carried_sound", &["audio_vae"]),
                    ("condition_fl2va_media", &["vae"]),
                    ("condition_ref2va_media", &["audio_vae", "vae"]),
                    ("decode_audio", &["audio_vae"]),
                    ("decode_latents", &["vae"]),
                    ("decode_video", &["vae"]),
                    ("encode_clip", &["vae"]),
                    ("held_sound", &["audio_vae"]),
                    ("refine", &["transformer"]),
                    ("sample_fl2va", &["transformer"]),
                    ("sample_fl2va_turbo", &["transformer"]),
                    ("sample_ref2va", &["transformer_ref"]),
                    ("sample_ref2va_turbo", &["transformer_ref"]),
                    ("silence", &["audio_vae"]),
                ],
                lora_target: Some("transformer"),
                loras: Some(&["transformer"]),
                encoded_leaves: Some("accept"),
                ..SlotSpec::EMPTY
            },
            SlotSpec {
                name: "text_encoder",
                kind: SlotKind::TextEncoder,
                required: true,
                default_ref: Some("llmfan46/qwen3-vl-32b-instruct-ultra-uncensored-heretic@0.1.1"),
                class: Some("H3TextEncoder"),
                components: &["text_encoder"],
                component_use: &[
                    ("condition", &["text_encoder"]),
                ],
                loras: Some(&[]),
                encoded_leaves: Some("accept"),
                placeable: &["text_encoder"],
                ..SlotSpec::EMPTY
            },
            SlotSpec {
                name: "regenerate_lora",
                kind: SlotKind::Lora,
                required: true,
                default_ref: Some("efficient-large-model/open-h3-regenerate-2k@0.1.0"),
                class: Some("H3RegenerateLoRA"),
                components: &["fl2va_regenerate"],
                component_use: &[
                    ("refine", &["fl2va_regenerate"]),
                ],
                loras: Some(&[]),
                encoded_leaves: Some("accept"),
                ..SlotSpec::EMPTY
            },
            SlotSpec {
                name: "latent_upscaler",
                kind: SlotKind::Checkpoint,
                required: true,
                default_ref: Some("lbh-123-ai/h3-latent-upscaler@0.1.2"),
                class: Some("H3LatentUpscaler"),
                components: &["upscaler"],
                component_use: &[
                    ("upscale", &["upscaler"]),
                ],
                loras: Some(&[]),
                encoded_leaves: Some("accept"),
                ..SlotSpec::EMPTY
            },
        ],
    },
];

const QUANTIZE_WEIGHTS_OUTPUTS: &[WeightsOutputSpec] = &[
    WeightsOutputSpec {
        output_id: "bf16",
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    },
    WeightsOutputSpec {
        output_id: "bf16-full",
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    },
    WeightsOutputSpec {
        output_id: "fp8",
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    },
    WeightsOutputSpec {
        output_id: "int8",
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    },
    WeightsOutputSpec {
        output_id: "nvfp4",
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    },
];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<EditInput>(OutputKind::Video)
        .with_slots(EDIT_SLOTS)
        .with_module("h3")
        .with_memoize(false, &[])
        .with_accelerator(false)
        .with_prompting("video")
        .with_tool_reserved("MiniMax H3 Edit", "edit", &["d", "scenetrans", "cutoff", "english", "chinese", "mandarin", "cantonese", "japanese", "korean", "spanish", "french", "german", "italian", "portuguese", "russian", "arabic", "hindi", "bengali", "urdu", "punjabi", "tamil", "telugu", "indonesian", "malay", "vietnamese", "thai", "filipino", "tagalog", "turkish", "persian", "hebrew", "greek", "dutch", "swedish", "norwegian", "danish", "finnish", "polish", "czech", "ukrainian", "romanian", "hungarian", "swahili"])
        .with_result_json("{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776,\"media_types\":[\"video/mp4\"]},\"name\":\"video\",\"type\":{\"asset\":\"video\"}},{\"name\":\"warnings\",\"type\":{\"list\":\"str\"}},{\"name\":\"latents\",\"type\":{\"union\":[\"null\",{\"asset\":\"latents\"}]},\"wire\":\"optional\"},{\"name\":\"kept_s\",\"type\":{\"union\":[\"float\",\"null\"]},\"wire\":\"optional\"},{\"name\":\"seams\",\"type\":{\"list\":\"int\"},\"wire\":\"optional\"}]}")
        .with_calls(EDIT_CALLS),
    entrypoint_spec::<Fl2vaSegmentInput>(OutputKind::Video)
        .with_slots(FL2VA_SEGMENT_SLOTS)
        .with_module("h3")
        .with_memoize(true, &[])
        .with_internal(true)
        .with_prompting("video")
        .with_result_json("{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776,\"max_decoded_bytes\":33554432,\"media_types\":[\"video/mp4\"]},\"name\":\"video\",\"type\":{\"asset\":\"video\"}},{\"name\":\"warnings\",\"type\":{\"list\":\"str\"}},{\"name\":\"provenance\",\"type\":{\"fields\":[{\"name\":\"model_manifest\",\"type\":\"str\"},{\"name\":\"turbo_lora_manifest\",\"type\":\"str\",\"wire\":\"optional\"}]}},{\"asset_bound\":{\"max_bytes\":1099511627776,\"media_types\":[\"application/octet-stream\"]},\"name\":\"context\",\"type\":{\"asset\":\"file\"}},{\"name\":\"last_frame\",\"type\":{\"asset\":\"image\"}},{\"asset_bound\":{\"max_bytes\":1099511627776,\"media_types\":[\"application/octet-stream\"]},\"name\":\"latents\",\"type\":{\"asset\":\"file\"}}]}"),
    entrypoint_spec::<GenerateInput>(OutputKind::Video)
        .with_slots(GENERATE_SLOTS)
        .with_module("h3")
        .with_memoize(false, &[])
        .with_accelerator(false)
        .with_prompting("video")
        .with_tool_reserved("Shot", "shot", &["d", "scenetrans", "cutoff", "english", "chinese", "mandarin", "cantonese", "japanese", "korean", "spanish", "french", "german", "italian", "portuguese", "russian", "arabic", "hindi", "bengali", "urdu", "punjabi", "tamil", "telugu", "indonesian", "malay", "vietnamese", "thai", "filipino", "tagalog", "turkish", "persian", "hebrew", "greek", "dutch", "swedish", "norwegian", "danish", "finnish", "polish", "czech", "ukrainian", "romanian", "hungarian", "swahili"])
        .with_result_json("{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776,\"media_types\":[\"video/mp4\"]},\"name\":\"video\",\"type\":{\"asset\":\"video\"}},{\"name\":\"warnings\",\"type\":{\"list\":\"str\"}},{\"name\":\"latents\",\"type\":{\"union\":[\"null\",{\"asset\":\"latents\"}]},\"wire\":\"optional\"},{\"name\":\"kept_s\",\"type\":{\"union\":[\"float\",\"null\"]},\"wire\":\"optional\"},{\"name\":\"seams\",\"type\":{\"list\":\"int\"},\"wire\":\"optional\"}]}")
        .with_calls(GENERATE_CALLS)
        .with_estimate(EstimateSpec { size: &[("seconds", "double(request.duration_s)"), ("steps", "request.steps != null ? double(request.steps) : (request.turbo ? 8.0 : 30.0)")], ms: "measured(machine).warm_ms * (0.06 + 0.94 * max(0.17, pow(min(size.seconds, 15.0) / 15.0, 1.6)) * size.steps / 8.0) / (0.06 + 0.94 * max(0.17, pow(min(measured(machine).request.seconds, 15.0) / 15.0, 1.6)))" }),
    entrypoint_spec::<QuantizeInput>(OutputKind::Multi)
        .with_slots(QUANTIZE_SOURCE_SLOTS)
        .with_module("cozy_runtime.derive.recipes")
        .with_memoize(false, &[])
        .with_accelerator(false)
        .with_result_json(MODEL_RESULT_JSON)
        .with_weights_outputs(QUANTIZE_WEIGHTS_OUTPUTS),
    entrypoint_spec::<Ref2vaSegmentInput>(OutputKind::Video)
        .with_slots(REF2VA_SEGMENT_SLOTS)
        .with_module("h3")
        .with_memoize(true, &[])
        .with_internal(true)
        .with_prompting("video")
        .with_result_json("{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776,\"max_decoded_bytes\":33554432,\"media_types\":[\"video/mp4\"]},\"name\":\"video\",\"type\":{\"asset\":\"video\"}},{\"name\":\"warnings\",\"type\":{\"list\":\"str\"}},{\"name\":\"provenance\",\"type\":{\"fields\":[{\"name\":\"model_manifest\",\"type\":\"str\"},{\"name\":\"turbo_lora_manifest\",\"type\":\"str\",\"wire\":\"optional\"}]}},{\"asset_bound\":{\"max_bytes\":1099511627776,\"media_types\":[\"application/octet-stream\"]},\"name\":\"context\",\"type\":{\"asset\":\"file\"}},{\"name\":\"last_frame\",\"type\":{\"asset\":\"image\"}},{\"asset_bound\":{\"max_bytes\":1099511627776,\"media_types\":[\"application/octet-stream\"]},\"name\":\"latents\",\"type\":{\"asset\":\"file\"}}]}")
        .with_assets_json("{\"kinds\":[{\"kind\":\"audio\",\"max_count\":3,\"max_decoded_bytes\":67108864,\"media_types\":[\"audio/wav\",\"audio/ogg\",\"audio/flac\",\"audio/mpeg\",\"audio/m4a\",\"audio/aac\",\"audio/opus\",\"audio/x-aiff\",\"audio/amr\",\"audio/x-ape\"],\"prepare\":{\"excess\":\"truncate\",\"max_seconds\":15,\"profile\":\"audio-trim/1\"}},{\"kind\":\"image\",\"max_count\":9,\"max_decoded_bytes\":67108864,\"media_types\":[\"image/png\",\"image/jpeg\",\"image/gif\",\"image/bmp\",\"image/tiff\",\"image/webp\",\"image/avif\",\"image/jp2\",\"image/vnd.adobe.photoshop\",\"image/vnd.microsoft.icon\"],\"prepare\":{\"max_edge\":8192,\"max_pixels\":16777216,\"profile\":\"image-fit/1\"}},{\"kind\":\"video\",\"max_count\":3,\"max_decoded_bytes\":17179869184,\"media_types\":[\"video/mp4\",\"video/webm\",\"video/quicktime\",\"video/x-matroska\",\"video/x-msvideo\",\"video/x-m4v\",\"video/mpeg\",\"video/x-flv\",\"video/x-ms-wmv\"]}],\"parameter\":\"assets\"}"),
    entrypoint_spec::<RegenerateShotInput>(OutputKind::Video)
        .with_slots(REGENERATE_SHOT_SLOTS)
        .with_module("h3")
        .with_memoize(true, &[])
        .with_internal(true)
        .with_prompting("video")
        .with_result_json("{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776,\"media_types\":[\"video/mp4\"]},\"name\":\"video\",\"type\":{\"asset\":\"video\"}},{\"name\":\"warnings\",\"type\":{\"list\":\"str\"}}]}"),
    entrypoint_spec::<RetakeInput>(OutputKind::Video)
        .with_slots(RETAKE_SLOTS)
        .with_module("h3")
        .with_memoize(false, &[])
        .with_accelerator(false)
        .with_prompting("video")
        .with_tool_reserved("Retake", "retake", &["d", "scenetrans", "cutoff", "english", "chinese", "mandarin", "cantonese", "japanese", "korean", "spanish", "french", "german", "italian", "portuguese", "russian", "arabic", "hindi", "bengali", "urdu", "punjabi", "tamil", "telugu", "indonesian", "malay", "vietnamese", "thai", "filipino", "tagalog", "turkish", "persian", "hebrew", "greek", "dutch", "swedish", "norwegian", "danish", "finnish", "polish", "czech", "ukrainian", "romanian", "hungarian", "swahili"])
        .with_result_json("{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776,\"media_types\":[\"video/mp4\"]},\"name\":\"video\",\"type\":{\"asset\":\"video\"}},{\"name\":\"warnings\",\"type\":{\"list\":\"str\"}},{\"name\":\"latents\",\"type\":{\"union\":[\"null\",{\"asset\":\"latents\"}]},\"wire\":\"optional\"},{\"name\":\"kept_s\",\"type\":{\"union\":[\"float\",\"null\"]},\"wire\":\"optional\"},{\"name\":\"seams\",\"type\":{\"list\":\"int\"},\"wire\":\"optional\"}]}")
        .with_calls(RETAKE_CALLS),
    entrypoint_spec::<UpscaleInput>(OutputKind::Video)
        .with_slots(UPSCALE_SLOTS)
        .with_module("h3")
        .with_memoize(false, &[])
        .with_accelerator(false)
        .with_prompting("video")
        .with_tool_reserved("Upscale", "upscale", &["d", "scenetrans", "cutoff", "english", "chinese", "mandarin", "cantonese", "japanese", "korean", "spanish", "french", "german", "italian", "portuguese", "russian", "arabic", "hindi", "bengali", "urdu", "punjabi", "tamil", "telugu", "indonesian", "malay", "vietnamese", "thai", "filipino", "tagalog", "turkish", "persian", "hebrew", "greek", "dutch", "swedish", "norwegian", "danish", "finnish", "polish", "czech", "ukrainian", "romanian", "hungarian", "swahili"])
        .with_result_json("{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776,\"media_types\":[\"video/mp4\"]},\"name\":\"video\",\"type\":{\"asset\":\"video\"}},{\"name\":\"warnings\",\"type\":{\"list\":\"str\"},\"wire\":\"optional\"}]}")
        .with_calls(UPSCALE_CALLS),
];

const PROMPTING_PROFILES: &[PromptProfileSetSpec] = &[
    PromptProfileSetSpec {
        set: "video",
        dialects: &[
            PromptDialectSpec {
                key: "default",
                id: "minimax-h3",
                label: "MiniMax-H3 Video",
                edit_id: Some("minimax-h3-edit"),
                edit_label: Some("MiniMax-H3 Video Edit"),
                dialect: "six_section",
                summary: Some("Cinematic synchronized video and audio generation, reference-to-video, and video plate editing with MiniMax H3."),
                capabilities: &["t2v", "i2v", "ref2v", "edit"],
                styles: &["cinematic", "realistic", "anime", "commercial"],
                rules: "You are an expert video prompt writer for MiniMax-H3 following the official VIDEO_PROMPT_WRITING_GUIDE.\nWrite vivid, physically grounded cinema prose describing concrete subject actions, expressions, lighting, materials, environment, camera framing, camera movement (motion type + amplitude + speed, e.g. 'slow medium dolly in', 'gentle pan right'), pacing, and synchronized audio/soundscape cues.\nNever invent vague cinematic filler ('masterpiece', '8k', 'award-winning'). Avoid markdown code fences or commentary.",
                edit_rules: Some("You are an expert video editing prompt writer for MiniMax-H3 following the official VIDEO_PROMPT_WRITING_GUIDE_ref_en.md.\nClearly specify what changes on the edited subject/plate and what remains preserved (camera framing, timing, untouched subjects, background continuity). Use explicit timestamped continuity cues (`At MM:SS.mmm, ...`) when describing sequential edits over a clip, with concrete camera motion type + amplitude + speed, lighting integration, and synchronized audio/soundscape cues.\nAvoid markdown code fences or commentary."),
                ref_template: Some("Because `<asset>` references are present, emit the official 6-section MiniMax-H3 Ref2VA template (`MiniMaxAI/MiniMax-H3` `docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md`) verbatim using these exact colon-terminated section headers:\n1. `subject_definitions:` — visually compare all attached reference images FIRST; if multiple `<asset>` tokens show the SAME person, character, or object from different angles, poses, lighting, or outfits, define them together as ONE single subject (still preserving every token verbatim) rather than splitting them into separate people; otherwise map each distinct `<asset>` token to its role and concise visual appearance (using provided descriptions/images).\n2. `summary:` — one concise overview line prefixed with `[reference generation]` (or `[video editing]` when editing a plate/`<edit:...>`).\n3. `retention_analysis:` — state `fully_preserved - ...`, `partially_preserved - ...`, or `attribute_transfer - ...` for each subject/`<asset>` (grouping multiple tokens of the same subject together and NEVER fabricating `attribute_transfer` between photos of the same subject) so MiniMax-H3 extracts subject identity into motion instead of freezing or copying the reference frame.\n4. `detailed_description:` — shot-by-shot visual prose starting with `[Shot 1] ...`, `[Shot 2] At 00:05.000, ...` with concrete action, camera motion type + amplitude + speed, lighting, and pacing.\n5. `overall_soundscape:` — grounded diegetic ambient & foley sound cues across the clip (use `N/A` only when the user explicitly requests complete silence).\n6. `non_diegetic_music:` — background music instrumentation, tempo, and dynamics, or `N/A` when there is no non-diegetic score."),
                t2v_template: Some("Because no `<asset>` references are present (pure T2VA/I2VA/FL2VA/L2VA), emit the official MiniMax-H3 base template (`MiniMaxAI/MiniMax-H3` `docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md`) using these exact colon-terminated fields:\n- `integrated_multimodal_description:` — shot-by-shot visual and diegetic-audio prose starting with `[Shot 1] ...` (and `[Shot 2] At 00:05.000, ...` if multi-shot) detailing concrete action, camera motion type + amplitude + speed, lighting, dialogue, and pacing.\n- `overall_soundscape:` — grounded diegetic ambient & foley sound cues across the clip (use `N/A` only when the user explicitly requests complete silence).\n- `non_diegetic_music:` — background music instrumentation, tempo, and dynamics, or `N/A` when there is no non-diegetic score."),
                output: "text",
                json_schema_hint: None,
                supports_negative_prompt: false,
                default_negative_prompt: None,
                avoid: &["vague cinematic filler such as masterpiece, 8k, or award-winning", "omitting camera motion speed/amplitude or audio cues", "freezing a referenced <asset> instead of stating retention_analysis for motion"],
                rewriter: RewriterSamplingSpec {
                    temperature: 0.45,
                    edit_temperature: Some(0.35),
                    max_tokens: 1024,
                    edit_max_tokens: Some(1024),
                    top_p: Some(0.9),
                    top_k: Some(40),
                    thinking: Some(false),
                },
                recommended: Some(RecommendedDefaultsSpec {
                    cfg: None,
                    steps: Some(30),
                    megapixels: None,
                    aspect_ratios: &["16:9", "9:16", "1:1", "4:3", "2.39:1"],
                }),
                ..PromptDialectSpec::DEFAULTS
            },
        ],
    },
];

const RECIPES: &[RecipeSpec] = &[
    RecipeSpec {
        name: "bf16",
        lane: "bf16",
        module: "minimax_h3.preparation.job",
        export: "BF16",
        fingerprint: "",
        calibrate: None,
        model_class: "H3Model",
        component_use: &[
            ("carried_sound", &["audio_vae"]),
            ("condition_fl2va_media", &["vae"]),
            ("condition_ref2va_media", &["audio_vae", "vae"]),
            ("decode_audio", &["audio_vae"]),
            ("decode_latents", &["vae"]),
            ("decode_video", &["vae"]),
            ("encode_clip", &["vae"]),
            ("held_sound", &["audio_vae"]),
            ("sample_fl2va", &["transformer"]),
            ("sample_ref2va", &["transformer_ref"]),
            ("silence", &["audio_vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "derivation",
            encoding: "",
            components: &[],
            include: &[],
            exclude: &[],
            encodings: &[],
            output_precision: None,
            hook: Some("minimax_h3.preparation.job:quantize_lane"),
        },
    },
    RecipeSpec {
        name: "bf16_full",
        lane: "bf16-full",
        module: "minimax_h3.preparation.job",
        export: "BF16_FULL",
        fingerprint: "",
        calibrate: None,
        model_class: "H3Model",
        component_use: &[
            ("carried_sound", &["audio_vae"]),
            ("condition_fl2va_media", &["vae"]),
            ("condition_ref2va_media", &["audio_vae", "vae"]),
            ("decode_audio", &["audio_vae"]),
            ("decode_latents", &["vae"]),
            ("decode_video", &["vae"]),
            ("encode_clip", &["vae"]),
            ("held_sound", &["audio_vae"]),
            ("sample_fl2va", &["transformer"]),
            ("sample_ref2va", &["transformer_ref"]),
            ("silence", &["audio_vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "derivation",
            encoding: "",
            components: &[],
            include: &[],
            exclude: &[],
            encodings: &[],
            output_precision: None,
            hook: Some("minimax_h3.preparation.job:quantize_lane"),
        },
    },
    RecipeSpec {
        name: "fp8",
        lane: "fp8",
        module: "minimax_h3.preparation.job",
        export: "FP8",
        fingerprint: "",
        calibrate: None,
        model_class: "H3Model",
        component_use: &[
            ("carried_sound", &["audio_vae"]),
            ("condition_fl2va_media", &["vae"]),
            ("condition_ref2va_media", &["audio_vae", "vae"]),
            ("decode_audio", &["audio_vae"]),
            ("decode_latents", &["vae"]),
            ("decode_video", &["vae"]),
            ("encode_clip", &["vae"]),
            ("held_sound", &["audio_vae"]),
            ("sample_fl2va", &["transformer"]),
            ("sample_ref2va", &["transformer_ref"]),
            ("silence", &["audio_vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "derivation",
            encoding: "",
            components: &[],
            include: &[],
            exclude: &[],
            encodings: &[],
            output_precision: None,
            hook: Some("minimax_h3.preparation.job:quantize_lane"),
        },
    },
    RecipeSpec {
        name: "int8",
        lane: "int8",
        module: "minimax_h3.preparation.job",
        export: "INT8",
        fingerprint: "",
        calibrate: None,
        model_class: "H3Model",
        component_use: &[
            ("carried_sound", &["audio_vae"]),
            ("condition_fl2va_media", &["vae"]),
            ("condition_ref2va_media", &["audio_vae", "vae"]),
            ("decode_audio", &["audio_vae"]),
            ("decode_latents", &["vae"]),
            ("decode_video", &["vae"]),
            ("encode_clip", &["vae"]),
            ("held_sound", &["audio_vae"]),
            ("sample_fl2va", &["transformer"]),
            ("sample_ref2va", &["transformer_ref"]),
            ("silence", &["audio_vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "derivation",
            encoding: "",
            components: &[],
            include: &[],
            exclude: &[],
            encodings: &[],
            output_precision: None,
            hook: Some("minimax_h3.preparation.job:quantize_lane"),
        },
    },
    RecipeSpec {
        name: "nvfp4",
        lane: "nvfp4",
        module: "minimax_h3.preparation.job",
        export: "NVFP4",
        fingerprint: "",
        calibrate: None,
        model_class: "H3Model",
        component_use: &[
            ("carried_sound", &["audio_vae"]),
            ("condition_fl2va_media", &["vae"]),
            ("condition_ref2va_media", &["audio_vae", "vae"]),
            ("decode_audio", &["audio_vae"]),
            ("decode_latents", &["vae"]),
            ("decode_video", &["vae"]),
            ("encode_clip", &["vae"]),
            ("held_sound", &["audio_vae"]),
            ("sample_fl2va", &["transformer"]),
            ("sample_ref2va", &["transformer_ref"]),
            ("silence", &["audio_vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "derivation",
            encoding: "",
            components: &[],
            include: &[],
            exclude: &[],
            encodings: &[],
            output_precision: None,
            hook: Some("minimax_h3.preparation.job:quantize_lane"),
        },
    },
];

const RETIRED_FIELDS: &[RetiredFieldSpec] = &[
    RetiredFieldSpec {
        name: "instructions",
        reason: "The `instructions` field is retired; use `prompt` instead.",
    },
    RetiredFieldSpec {
        name: "summary",
        reason: "The `summary` field is retired; use `prompt` instead.",
    },
    RetiredFieldSpec {
        name: "beats",
        reason: "The `beats` field is retired; use `prompt` and `duration_s` instead.",
    },
    RetiredFieldSpec {
        name: "soundscape",
        reason: "The `soundscape` field is retired; describe audio in `prompt` instead.",
    },
    RetiredFieldSpec {
        name: "music",
        reason: "The `music` field is retired; describe music in `prompt` instead.",
    },
];

/// Canonical specification for `_/minimax-h3`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/minimax-h3",
    aliases: &["_/minimax_h3", "_/minimaxh3"],
    release: "0.17.0",
    revision: 1,
    updated_at: "2026-12-17T00:00:00Z",
    title: "MiniMax H3",
    summary: "MiniMax H3 video with sound: a shot of any length, an edit of a plate, and its upscale",
    runtime: RuntimeKind::Strassen,
    family: "minimax-h3",
    application: "h3:app",
    entrypoints: ENTRYPOINTS,
    slots: EDIT_SLOTS,
    parallel_degrees: &[1, 2, 4, 7, 8],
    canvas: None,
    prompting: PromptingSpec {
        dialect: "six_section",
        edit_first: true,
        native_rewriter: None,
        supports_negative: false,
    },
    prompting_profiles: PROMPTING_PROFILES,
    prompt_guide: Some(include_str!("../../../models/minimax-h3/PROMPT_GUIDE.md")),
    recipes: RECIPES,
    retired_fields: RETIRED_FIELDS,
};
