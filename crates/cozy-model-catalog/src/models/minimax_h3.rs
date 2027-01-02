//! Built-in model specification for `_/minimax-h3`.

pub mod subjects;

use cozy_plugin_spec::{
    AspectRatio, CallSpec, EntrypointSpec, EstimateSpec, GoesOnSpec, InputFieldSchema, MediaKind, ModelChoice,
    ModelInputs, ModelSpec, OutputKind, PromptForm, PromptInput, PromptingSpec, QuantizePlanSpec, RecipeSpec,
    RecommendedDefaultsSpec, RetiredFieldSpec, RuntimeKind, SchemaError, SlotKind, SlotSpec,
    StagedInputs, StagedMedia, ToolRole, WeightsOutputSpec, WorkflowSpec, entrypoint_spec,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::shared::{
    OPT_FLOAT_TYPE_JSON, OPT_INT_TYPE_JSON, RATIO_4_EXTRA_JSON, VIDEO_WARNINGS_OPT_RESULT_JSON,
    quantize_entrypoint, weights_output,
};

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
    /// In a pickup: the result is this take and the new part behind it. Else the new part alone.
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

/// Typed `held` clip anchor on `minimax-h3/ref2va_segment`.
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

/// A picture the video shows at a moment of its own (`minimax-h3/generate`'s `keyframes`).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct H3KeyframeInput {
    pub image: StagedMedia,
    pub at_s: f64,
}

impl InputFieldSchema for H3KeyframeInput {
    fn field_type_json() -> Value {
        json!("json")
    }

    fn parse_wire_field(field: &str, value: Value) -> Result<Self, SchemaError> {
        let wrong = |field: String, message: &str| SchemaError::InvalidType { field, message: message.into() };
        let Value::Object(mut obj) = value else { return Err(wrong(field.to_owned(), "expected object `{ image, at_s }`")) };
        let image = obj.remove("image").filter(|v| !v.is_null()).ok_or_else(|| wrong(format!("{field}.image"), "missing required `image`"))?;
        let image = StagedMedia::from_wire_value(&format!("{field}.image"), image)?;
        let at_s = obj.remove("at_s").as_ref().and_then(Value::as_f64).filter(|at| at.is_finite() && *at >= 0.0)
            .ok_or_else(|| wrong(format!("{field}.at_s"), "expected the seconds from the video's start, 0 or more"))?;
        if let Some((unknown, _)) = obj.into_iter().next() {
            return Err(wrong(field.to_owned(), &format!("unexpected key `{unknown}` in keyframe object")));
        }
        Ok(Self { image, at_s })
    }

    fn validate_field(&self, field: &str) -> Result<(), SchemaError> {
        self.image.validate_ref(&format!("{field}.image"))
    }

    fn resolve_staged_field(&mut self, field: &str, _allowed_kinds: &[MediaKind], staged: &StagedInputs) -> Result<(), SchemaError> {
        self.image.resolve(&format!("{field}.image"), MediaKind::Image, staged)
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

const H3_PROMPT_TYPE_JSON: &str = "{\"prompt\":{\"kinds\":[\"audio\",\"image\",\"video\"],\"labels\":[{\"as\":\"<{name}>\"}],\"promote_edit_to_front\":true}}";
const H3_TAKE_TYPE_JSON: &str = "{\"fields\":[{\"default\":null,\"name\":\"latents\",\"type\":{\"union\":[\"null\",{\"asset\":\"latents\"}]},\"wire\":\"optional\"},{\"default\":false,\"name\":\"own\",\"type\":\"bool\",\"wire\":\"optional\"}],\"media\":\"video\"}";
const H3_CLIP_REF_TYPE_JSON: &str = "{\"union\":[\"null\",{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776},\"name\":\"video\",\"type\":{\"asset\":\"video\"}},{\"default\":null,\"name\":\"latents\",\"type\":{\"union\":[\"null\",{\"asset\":\"file\"}]},\"wire\":\"optional\"},{\"constraints\":{\"ge\":0},\"name\":\"at\",\"type\":\"int\"}]}]}";

/// Built-in video-edit LoRA mode for `_/minimax-h3/edit`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, ModelChoice)]
pub enum H3EditMode {
    #[cozy(
        label = "Character swap",
        description = "Replace the main guide subject with the character in a reference image while following the guide performance"
    )]
    CharacterSwap,
    #[cozy(
        label = "Head swap",
        description = "Experimental reference-image head replacement over an aligned source video"
    )]
    HeadSwap,
    #[cozy(
        label = "Motion transfer",
        description = "Makes the movement of a person in the guide video with the character in the reference: a dance, a gesture, also for a creature or a toy"
    )]
    MotionTransfer,
    #[cozy(
        label = "Previs",
        description = "A rough 3D clip becomes a real film"
    )]
    Previs,
    #[cozy(
        label = "Style transfer",
        description = "Transfer a visual style from an image or text description onto a video"
    )]
    StyleTransfer,
    #[default]
    #[cozy(
        label = "VFX edit",
        description = "General prompt-directed VFX editing with an aligned source video"
    )]
    VfxEdit,
}

const H3_QUALITY_JSON: &str = "{\"description\":\"`fast` is the quickest, but people, hands and patterns taken from a clip may change.\"}";

/// Sampling quality preset for MiniMax-H3 entrypoints (`fast`, `standard`, `full`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, ModelChoice)]
pub enum H3Quality {
    #[cozy(label = "Fast")]
    Fast,
    #[default]
    #[cozy(label = "Standard")]
    Standard,
    #[cozy(label = "Full")]
    Full,
}

/// Non-destructive layered VFX video compositing mode (`xs-293` Phase 1).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, ModelChoice)]
pub enum VideoCompositeMode {
    #[default]
    #[cozy(
        label = "Off",
        description = "Deliver the generated video directly without layered source-plate compositing"
    )]
    Off,
    #[cozy(
        label = "Auto",
        description = "Composite localized edits over the untouched native-resolution source plate and automatically bypass on global edits, relights, or framing changes"
    )]
    Auto,
    #[cozy(
        label = "On",
        description = "Always composite the boundary-color-matched edit over the untouched native-resolution source plate"
    )]
    On,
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
    // Who types a wish for a rough clip can't rely on `previs` yet: in one of four films somebody faced the wrong way (cr-804). A Scene, which
    // writes the whole text itself, can.
    #[cozy(choice, default, hidden, inferable, extra_json = "{\"label\":\"Edit\",\"unoffered\":[\"previs\"]}")]
    pub edit: H3EditMode,
    #[cozy(default = true, hidden, inferable, extra_json = "{\"label\":\"Hear source audio\",\"description\":\"Feed the source video's audio (or attached <Audio 1>) into the model for lip-sync and beat alignment, and copy it onto the output when Generate audio is off\"}")]
    pub hear_source_audio: bool,
    #[cozy(default = false, hidden, inferable, extra_json = "{\"label\":\"Generate audio\",\"description\":\"Synthesize new synchronized audio through MiniMax-H3 instead of keeping the original track or rendering silent\"}")]
    pub generate_audio: bool,
    #[cozy(staged_media(audio, image, video), default, type_json = H3_PROMPT_TYPE_JSON)]
    pub prompt: PromptInput,
    // Unset, it's as long as its clip. Not `inferable`: nobody tells the rewriter how long that is, and a shorter guess loses the rest (cl-1844).
    #[cozy(range(5.0..=15.0), alias = "duration", hidden, extra_json = "{\"step\":1,\"unit\":\"s\"}", type_json = OPT_FLOAT_TYPE_JSON)]
    pub duration_s: Option<f64>,
    #[cozy(default = true)]
    pub turbo: bool,
    #[cozy(choice, default, extra_json = H3_QUALITY_JSON)]
    pub quality: H3Quality,
    #[cozy(
        choice,
        default,
        hidden,
        extra_json = "{\"label\":\"Composite\",\"description\":\"Non-destructive layered VFX compositing against the untouched native-resolution source plate (`off`, `auto`, or `on`)\"}"
    )]
    pub composite: VideoCompositeMode,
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
    #[cozy(type_json = OPT_INT_TYPE_JSON)]
    pub steps: Option<i64>,
    pub turbo: bool,
    #[cozy(choice, default, extra_json = H3_QUALITY_JSON)]
    pub quality: H3Quality,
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
    summary = "One continuous shot with sound, up to 15 seconds in one go and longer in several: a single prompt with optional audio, image, and video references, duration, optional first and last frame and pictures at moments between them, and Pick up from here, which continues a take from a frame. Returns the video and its latents, which a pickup of it resumes and an upscale starts from.",
    retired(
        "instructions" => "The `instructions` field is retired; use `prompt` instead.",
        "summary" => "The `summary` field is retired; use `prompt` instead.",
        "beats" => "The `beats` field is retired; use `prompt` and `duration_s` instead.",
        "soundscape" => "The `soundscape` field is retired; describe audio in `prompt` instead.",
        "music" => "The `music` field is retired; describe music in `prompt` instead."
    )
)]
pub struct GenerateInput {
    #[cozy(staged_media(audio, image, video), default, type_json = H3_PROMPT_TYPE_JSON)]
    pub prompt: PromptInput,
    #[cozy(default = 5.0, range(5.0..=15.0), alias = "duration", hidden, inferable, extra_json = "{\"step\":1,\"unit\":\"s\"}")]
    pub duration_s: f64,
    #[cozy(extra_json = RATIO_4_EXTRA_JSON)]
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(staged_media(image), hidden)]
    pub first_frame: Option<StagedMedia>,
    #[cozy(staged_media(image), hidden)]
    pub last_frame: Option<StagedMedia>,
    #[cozy(default, hidden, max_length = 16, type_json = "{\"list\":{\"fields\":[{\"name\":\"image\",\"type\":{\"asset\":\"image\"}},{\"constraints\":{\"ge\":0},\"name\":\"at_s\",\"type\":\"float\"}]}}", extra_json = "{\"label\":\"Keyframes\",\"description\":\"Pictures the video shows at moments of their own, each with its seconds from the start, in a pickup from the start of the new part: it moves towards each one and on from it. The first and last frame are such pictures too, with a field each. For one shot of up to 15 seconds.\"}")]
    pub keyframes: Vec<H3KeyframeInput>,
    #[cozy(default = true)]
    pub turbo: bool,
    #[cozy(default = false, hidden, inferable, extra_json = "{\"label\":\"Hear source audio\",\"description\":\"Feed a reference video's audio track or attached <Audio 1> into the model for lip-sync and beat alignment, and pass it through verbatim onto the output when Generate audio is off\"}")]
    pub hear_source_audio: bool,
    #[cozy(default = true, hidden, inferable, extra_json = "{\"label\":\"Generate audio\",\"description\":\"Synthesize synchronized audio from the prompt\"}")]
    pub generate_audio: bool,
    #[cozy(choice, default, extra_json = H3_QUALITY_JSON)]
    pub quality: H3Quality,
    #[cozy(range(1..=100), hidden, type_json = OPT_INT_TYPE_JSON)]
    pub steps: Option<i64>,
    // Without a pickup too it says how many frames its latents keep for what goes on from it (`successor_carry_frames`).
    #[cozy(choices(22, 39, 56), default = 22, hidden, inferable, extra_json = "{\"when\":{\"field\":\"pickup\",\"for_rewriter\":true}}")]
    pub carried_frames: i64,
    pub seed: Option<u64>,
    #[cozy(hidden, type_json = "{\"union\":[\"null\",{\"pickup\":{\"fields\":[{\"name\":\"take\",\"type\":{\"fields\":[{\"default\":null,\"name\":\"latents\",\"type\":{\"union\":[\"null\",{\"asset\":\"latents\"}]},\"wire\":\"optional\"},{\"default\":false,\"name\":\"own\",\"type\":\"bool\",\"wire\":\"optional\"}],\"media\":\"video\"}},{\"extra\":{\"snap\":{\"every\":1,\"first\":22,\"offset\":0}},\"name\":\"out_frame\",\"type\":\"int\"}]}}]}")]
    pub pickup: Option<H3PickupInput>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "ref2va_segment", summary = "A segment on Ref2VA: its references, the context it carries in (a predecessor's, a cut take's, or a video's frames encoded), and its successor's.")]
pub struct Ref2vaSegmentInput {
    pub prompt: String,
    #[cozy(type_json = "\"int\"")]
    pub seed: u64,
    #[cozy(range(5..=15), type_json = OPT_INT_TYPE_JSON)]
    pub duration_s: Option<i64>,
    #[cozy(type_json = OPT_INT_TYPE_JSON)]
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
    #[cozy(type_json = H3_CLIP_REF_TYPE_JSON)]
    pub held: Option<H3SegmentClipRef>,
    #[cozy(range(1..=362), type_json = OPT_INT_TYPE_JSON)]
    pub new_frames: Option<i64>,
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
    #[cozy(choice, default, extra_json = H3_QUALITY_JSON)]
    pub quality: H3Quality,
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
    #[cozy(choice, default, extra_json = H3_QUALITY_JSON)]
    pub quality: H3Quality,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "retake", summary = "A range of a take made again from `prompt`, its picture and sound, the rest kept (README.md): the take is cut at the range's edges on H3's grid and only the middle is made, going on from the 22 frames before it, and landing on a shot change at its end or else on the 39 frames after it, held with their sound.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct RetakeInput {
    #[cozy(type_json = H3_TAKE_TYPE_JSON)]
    pub video: H3VideoTakeInput,
    #[cozy(range(0.0..=3600.0), extra_json = "{\"unit\":\"s\"}")]
    pub start_s: f64,
    #[cozy(range(0.0..=3600.0), extra_json = "{\"unit\":\"s\"}")]
    pub end_s: f64,
    #[cozy(staged_media(audio, image, video), default, extra_json = "{\"placeholder\":\"What happens instead, and what is heard\"}", type_json = H3_PROMPT_TYPE_JSON)]
    pub prompt: PromptInput,
    #[cozy(default = true)]
    pub turbo: bool,
    #[cozy(choice, default, extra_json = H3_QUALITY_JSON)]
    pub quality: H3Quality,
    pub seed: Option<u64>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "upscale", summary = "A take at 1080p, 1440p or 2160p, its sound kept (UPSCALE.md): its 768p latents upscaled and refined by H3 under the Regenerate LoRA, else its frames, from `prompt`, else the text the latents carry, else its description. A video already that big comes back as it is.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead.", "strength" => "Use `denoise` instead of `strength`."))]
pub struct UpscaleInput {
    #[cozy(type_json = H3_TAKE_TYPE_JSON)]
    pub video: H3VideoTakeInput,
    #[cozy(default, extra_json = "{\"placeholder\":\"Describe the video (empty: an H3 take's own text)\"}")]
    pub prompt: PromptInput,
    #[cozy(choices("1080p", "1440p", "2160p"), default = "1440p")]
    pub to: String,
    #[cozy(default = 0.7, range(0.7..=0.909), hidden)]
    pub denoise: f64,
    pub seed: Option<u64>,
}

const fn h3_plate_slot(
    name: &'static str,
    default_ref: &'static str,
    needs: &'static str,
) -> SlotSpec {
    SlotSpec {
        name,
        kind: SlotKind::Weights,
        required: true,
        default_ref: Some(default_ref),
        class: Some("Model"),
        needs: Some(needs),
        weights: true,
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    }
}

const EDIT_SLOTS: &[SlotSpec] = &[
    h3_plate_slot("character_swap", "alissonerdx/minimax-h3-character-swap@0.1.0", "request.edit == \"character_swap\""),
    h3_plate_slot("head_swap", "alissonerdx/minimax-h3-head-swap@0.1.0", "request.edit == \"head_swap\""),
    h3_plate_slot("style_transfer", "alissonerdx/minimax-h3-style-transfer@0.1.0", "request.edit == \"style_transfer\""),
    h3_plate_slot("vfx_edit", "alissonerdx/minimax-h3-vfx-edit@0.1.0", "request.edit == \"vfx_edit\""),
    h3_plate_slot("motion_transfer", "alissonerdx/minimax-h3-motion-transfer@0.2.0", "request.edit == \"motion_transfer\""),
    h3_plate_slot("previs", "alissonerdx/minimax-h3-motion-transfer@0.1.0", "request.edit == \"previs\""),
];

const H3_BASE_COMPONENT_USE: &[(&str, &[&str])] = &[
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
];

const fn h3_base_slot(
    components: &'static [&'static str],
    lora_target: &'static str,
    loras: &'static [&'static str],
) -> SlotSpec {
    SlotSpec {
        name: "base_model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("minimaxai/minimax-h3@1.0.0-rc.8"),
        class: Some("H3TurboBase"),
        components,
        component_use: H3_BASE_COMPONENT_USE,
        lora_target: Some(lora_target),
        loras: Some(loras),
        encoded_leaves: Some("accept"),
        primary: Some(true),
        ..SlotSpec::EMPTY
    }
}

const H3_TEXT_ENCODER_SLOT: SlotSpec = SlotSpec {
    name: "text_encoder",
    kind: SlotKind::TextEncoder,
    required: true,
    default_ref: Some("llmfan46/qwen3-vl-32b-instruct-ultra-uncensored-heretic@0.1.1"),
    class: Some("H3TextEncoder"),
    components: &["text_encoder"],
    component_use: &[("condition", &["text_encoder"])],
    loras: Some(&[]),
    encoded_leaves: Some("accept"),
    placeable: &["text_encoder"],
    ..SlotSpec::EMPTY
};

const fn h3_turbo_lora_slot(components: &'static [&'static str]) -> SlotSpec {
    SlotSpec {
        name: "turbo_lora",
        kind: SlotKind::Lora,
        required: true,
        default_ref: Some("alibaba-pai/minimax-h3-turbo-lora@1.0.1"),
        class: Some("H3TurboLoRA"),
        components,
        component_use: &[
            ("sample_fl2va", &["fl2va_turbo"]),
            ("sample_ref2va", &["ref2va_turbo"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        label: Some("Speed-up LoRA"),
        primary: Some(true),
        ..SlotSpec::EMPTY
    }
}

const FL2VA_BASE_SLOT: SlotSpec =
    h3_base_slot(&["audio_vae", "transformer", "vae"], "transformer", &["transformer"]);
const REF2VA_BASE_SLOT: SlotSpec =
    h3_base_slot(&["audio_vae", "transformer_ref", "vae"], "transformer_ref", &["transformer_ref"]);

const FL2VA_SEGMENT_SLOTS: &[SlotSpec] = &[
    FL2VA_BASE_SLOT,
    H3_TEXT_ENCODER_SLOT,
    h3_turbo_lora_slot(&["fl2va_turbo"]),
];

const REF2VA_SEGMENT_SLOTS: &[SlotSpec] = &[
    REF2VA_BASE_SLOT,
    H3_TEXT_ENCODER_SLOT,
    h3_turbo_lora_slot(&["ref2va_turbo"]),
];

const REGENERATE_SHOT_SLOTS: &[SlotSpec] = &[
    FL2VA_BASE_SLOT,
    H3_TEXT_ENCODER_SLOT,
    SlotSpec {
        name: "regenerate_lora",
        kind: SlotKind::Lora,
        required: true,
        default_ref: Some("efficient-large-model/open-h3-regenerate-2k@0.1.0"),
        class: Some("H3RegenerateLoRA"),
        components: &["fl2va_regenerate"],
        component_use: &[("refine", &["fl2va_regenerate"])],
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
        component_use: &[("upscale", &["upscaler"])],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const fn h3_call(
    function: &'static str,
    needs: Option<&'static str>,
    models: &'static [SlotSpec],
) -> CallSpec {
    CallSpec {
        package: "minimax-h3",
        function,
        accelerator: Some(true),
        needs,
        gpus: &[],
        models,
    }
}

const EDIT_CALLS: &[CallSpec] = &[
    h3_call("fl2va_segment", Some("false"), FL2VA_SEGMENT_SLOTS),
    h3_call("ref2va_segment", Some("true"), REF2VA_SEGMENT_SLOTS),
];

const GENERATE_CALLS: &[CallSpec] = &[
    h3_call("fl2va_segment", Some("size(request.prompt.references) == 0 && request.pickup == null && size(request.keyframes) == 0"), FL2VA_SEGMENT_SLOTS),
    h3_call("ref2va_segment", Some("size(request.prompt.references) > 0 || request.pickup != null || size(request.keyframes) > 0"), REF2VA_SEGMENT_SLOTS),
];

const RETAKE_CALLS: &[CallSpec] = &[
    h3_call("ref2va_segment", Some("true"), REF2VA_SEGMENT_SLOTS),
];

const UPSCALE_CALLS: &[CallSpec] = &[
    h3_call("regenerate_shot", None, REGENERATE_SHOT_SLOTS),
];

const QUANTIZE_WEIGHTS_OUTPUTS: &[WeightsOutputSpec] = &[
    weights_output("bf16"),
    weights_output("bf16-full"),
    weights_output("fp8"),
    weights_output("int8"),
    weights_output("nvfp4"),
];

const H3_RESERVED_TAGS: &[&str] = &[
    "d", "scenetrans", "cutoff", "english", "chinese", "mandarin", "cantonese", "japanese",
    "korean", "spanish", "french", "german", "italian", "portuguese", "russian", "arabic",
    "hindi", "bengali", "urdu", "punjabi", "tamil", "telugu", "indonesian", "malay", "vietnamese",
    "thai", "filipino", "tagalog", "turkish", "persian", "hebrew", "greek", "dutch", "swedish",
    "norwegian", "danish", "finnish", "polish", "czech", "ukrainian", "romanian", "hungarian",
    "swahili",
];

const H3_VIDEO_RESULT_JSON: &str = "{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776,\"media_types\":[\"video/mp4\"]},\"name\":\"video\",\"type\":{\"asset\":\"video\"}},{\"name\":\"warnings\",\"type\":{\"list\":\"str\"}},{\"name\":\"latents\",\"type\":{\"union\":[\"null\",{\"asset\":\"latents\"}]},\"wire\":\"optional\"},{\"name\":\"kept_s\",\"type\":{\"union\":[\"float\",\"null\"]},\"wire\":\"optional\"},{\"name\":\"seams\",\"type\":{\"list\":\"int\"},\"wire\":\"optional\"}]}";

const H3_SEGMENT_RESULT_JSON: &str = "{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776,\"max_decoded_bytes\":33554432,\"media_types\":[\"video/mp4\"]},\"name\":\"video\",\"type\":{\"asset\":\"video\"}},{\"name\":\"warnings\",\"type\":{\"list\":\"str\"}},{\"name\":\"provenance\",\"type\":{\"fields\":[{\"name\":\"model_manifest\",\"type\":\"str\"},{\"name\":\"turbo_lora_manifest\",\"type\":\"str\",\"wire\":\"optional\"}]}},{\"asset_bound\":{\"max_bytes\":1099511627776,\"media_types\":[\"application/octet-stream\"]},\"name\":\"context\",\"type\":{\"asset\":\"file\"}},{\"name\":\"last_frame\",\"type\":{\"asset\":\"image\"}},{\"asset_bound\":{\"max_bytes\":1099511627776,\"media_types\":[\"application/octet-stream\"]},\"name\":\"latents\",\"type\":{\"asset\":\"file\"}}]}";

/// The words before a clip that ask for an edit of it.
const EDIT_WORKFLOWS: &[WorkflowSpec] = &[
    WorkflowSpec {
        bare: true,
        ..WorkflowSpec::new("Edit", "plate", &["video"], "Changes this clip itself: its place, light, weather, things or people. What isn't named stays")
    },
    WorkflowSpec {
        beside: &["image", "character"],
        sets: &[("edit", "\"motion_transfer\"")],
        called: "the guide video",
        text: "{beside} replaces the person in {on} and makes their movements.\n{words}",
        ..WorkflowSpec::new("Motion", "plate", &["video"], "Somebody else, from a picture or a character, makes this clip's movements: a dance, a gesture, also as a creature or a toy")
    },
    WorkflowSpec {
        sets: &[("edit", "\"style_transfer\"")],
        called: "the guide video",
        text: "The whole of {on} in another style.\nThe style is that of {beside}.\n{words}",
        ..WorkflowSpec::new("Style", "plate", &["video"], "The whole clip in another look, told in words or shown by a picture")
    },
    WorkflowSpec {
        beside: &["image", "character"],
        sets: &[("edit", "\"character_swap\"")],
        called: "the guide video",
        text: "{beside} replaces the person in {on} and does what that person does. Everything else stays.\n{words}",
        ..WorkflowSpec::new("Swap", "plate", &["video"], "Puts another person, from a picture or a character, in the place of the one in this clip")
    },
];

const RETAKE_WORKFLOWS: &[WorkflowSpec] =
    &[WorkflowSpec { on_take: true, ..WorkflowSpec::new("Retake", "video", &["video"], "Makes some seconds of this clip anew") }];

const UPSCALE_WORKFLOWS: &[WorkflowSpec] =
    &[WorkflowSpec { on_take: true, ..WorkflowSpec::new("Upscale", "video", &["video"], "Makes this clip larger and sharper") }];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<EditInput>(OutputKind::Video)
        .with_slots(EDIT_SLOTS)
        .with_module("h3")
        .with_memoize(false, &[])
        .with_accelerator(false)
        .with_step_yieldable(true)
        .with_tool_reserved("MiniMax H3 Edit", "edit", H3_RESERVED_TAGS)
        .with_role(ToolRole::Edit)
        .with_supports_edit(true)
        .with_workflows(EDIT_WORKFLOWS)
        .with_result_json(H3_VIDEO_RESULT_JSON)
        .with_calls(EDIT_CALLS),
    entrypoint_spec::<Fl2vaSegmentInput>(OutputKind::Video)
        .with_slots(FL2VA_SEGMENT_SLOTS)
        .with_module("h3")
        .with_memoize(true, &[])
        .with_internal(true)
        .with_step_yieldable(true)
        .with_result_json(H3_SEGMENT_RESULT_JSON),
    entrypoint_spec::<GenerateInput>(OutputKind::Video)
        .with_slots(&[])
        .with_module("h3")
        .with_memoize(false, &[])
        .with_accelerator(false)
        .with_step_yieldable(true)
        .with_tool_reserved("Shot", "shot", H3_RESERVED_TAGS)
        .with_ordinary()
        .with_goes_on(GoesOnSpec {
            length: "duration_s", pickup: "pickup", alone: &["keyframes"], fps: 24, every: 17, offset: 5, least: 124, most: 362, carries: 22,
            words: "integrated_multimodal_description: [Shot 1] {on}{look}{camera}{people}{light}{place}{happens}{ends}\n\
                    overall_soundscape: {sound}\nnon_diegetic_music: {music}",
        })
        .with_router_priority(100)
        .with_result_json(H3_VIDEO_RESULT_JSON)
        .with_calls(GENERATE_CALLS)
        // Each picture it's pinned to is one latent frame more in a step, of which 17 frames have five.
        .with_estimate(EstimateSpec { size: &[("seconds", "min(double(request.duration_s) + (request.pickup != null ? double(request.carried_frames) / 24.0 : 0.0), 15.0) + double(size(request.keyframes) + (request.first_frame != null ? 1 : 0) + (request.last_frame != null ? 1 : 0)) * 17.0 / 5.0 / 24.0"), ("steps", "request.turbo ? 8.0 : (request.steps != null ? double(request.steps) : 30.0)")], ms: "measured(machine).warm_ms * (0.06 + 0.94 * max(0.17, pow(size.seconds / 15.0, 1.6)) * size.steps / 8.0) / (0.06 + 0.94 * max(0.17, pow(min(measured(machine).request.seconds, 15.0) / 15.0, 1.6)))" }),
    quantize_entrypoint(QUANTIZE_WEIGHTS_OUTPUTS),
    entrypoint_spec::<Ref2vaSegmentInput>(OutputKind::Video)
        .with_slots(REF2VA_SEGMENT_SLOTS)
        .with_module("h3")
        .with_memoize(true, &[])
        .with_internal(true)
        .with_step_yieldable(true)
        .with_result_json(H3_SEGMENT_RESULT_JSON)
        .with_assets_json("{\"kinds\":[{\"kind\":\"audio\",\"max_count\":3,\"max_decoded_bytes\":67108864,\"media_types\":[\"audio/wav\",\"audio/ogg\",\"audio/flac\",\"audio/mpeg\",\"audio/m4a\",\"audio/aac\",\"audio/opus\",\"audio/x-aiff\",\"audio/amr\",\"audio/x-ape\"],\"prepare\":{\"excess\":\"truncate\",\"max_seconds\":15,\"profile\":\"audio-trim/1\"}},{\"kind\":\"image\",\"max_count\":9,\"max_decoded_bytes\":67108864,\"media_types\":[\"image/png\",\"image/jpeg\",\"image/gif\",\"image/bmp\",\"image/tiff\",\"image/webp\",\"image/avif\",\"image/jp2\",\"image/vnd.adobe.photoshop\",\"image/vnd.microsoft.icon\"],\"prepare\":{\"max_edge\":8192,\"max_pixels\":16777216,\"profile\":\"image-fit/1\"}},{\"kind\":\"video\",\"max_count\":3,\"max_decoded_bytes\":17179869184,\"media_types\":[\"video/mp4\",\"video/webm\",\"video/quicktime\",\"video/x-matroska\",\"video/x-msvideo\",\"video/x-m4v\",\"video/mpeg\",\"video/x-flv\",\"video/x-ms-wmv\"]}],\"parameter\":\"assets\"}"),
    entrypoint_spec::<RegenerateShotInput>(OutputKind::Video)
        .with_slots(REGENERATE_SHOT_SLOTS)
        .with_module("h3")
        .with_memoize(true, &[])
        .with_internal(true)
        .with_result_json("{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776,\"media_types\":[\"video/mp4\"]},\"name\":\"video\",\"type\":{\"asset\":\"video\"}},{\"name\":\"warnings\",\"type\":{\"list\":\"str\"}}]}"),
    entrypoint_spec::<RetakeInput>(OutputKind::Video)
        .with_slots(&[])
        .with_module("h3")
        .with_memoize(false, &[])
        .with_accelerator(false)
        .with_step_yieldable(true)
        .with_tool_reserved("Retake", "retake", H3_RESERVED_TAGS)
        .with_workflows(RETAKE_WORKFLOWS)
        .with_role(ToolRole::PostProcess)
        .with_result_json(H3_VIDEO_RESULT_JSON)
        .with_calls(RETAKE_CALLS),
    entrypoint_spec::<UpscaleInput>(OutputKind::Video)
        .with_slots(&[])
        .with_module("h3")
        .with_memoize(false, &[])
        .with_accelerator(false)
        .with_tool_reserved("Upscale", "upscale", H3_RESERVED_TAGS)
        .with_workflows(UPSCALE_WORKFLOWS)
        .with_role(ToolRole::Upscale)
        .with_result_json(VIDEO_WARNINGS_OPT_RESULT_JSON)
        .with_calls(UPSCALE_CALLS),
];

const H3_RECIPE_COMPONENT_USE: &[(&str, &[&str])] = &[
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
];

const fn h3_derivation_recipe(
    name: &'static str,
    lane: &'static str,
    export: &'static str,
) -> RecipeSpec {
    RecipeSpec {
        name,
        lane,
        export,
        fingerprint: "",
        calibrate: None,
        model_class: "H3Model",
        component_use: H3_RECIPE_COMPONENT_USE,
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
    }
}

const RECIPES: &[RecipeSpec] = &[
    h3_derivation_recipe("bf16", "bf16", "BF16"),
    h3_derivation_recipe("bf16_full", "bf16-full", "BF16_FULL"),
    h3_derivation_recipe("fp8", "fp8", "FP8"),
    h3_derivation_recipe("int8", "int8", "INT8"),
    h3_derivation_recipe("nvfp4", "nvfp4", "NVFP4"),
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

/// Canonical Qwen-4 MiniMax-H3 Director & Timeline Guide (`cl-1846`), embedded once here and
/// re-exported to Calcifer and prompt-enhancer consumers.
pub const DIRECTOR_GUIDE: &str = include_str!("../../../models/minimax-h3/DIRECTOR_GUIDE.md");

/// Canonical specification for `_/minimax-h3`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/minimax-h3",
    aliases: &["_/minimax_h3", "_/minimaxh3"],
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
        form: Some(PromptForm::H3Sections),
        edit_first: true,
        capabilities: &["t2v", "i2v", "ref2v", "edit"],
        styles: &["cinematic", "realistic", "anime", "commercial"],
        supports_negative: false,
        recommended: Some(RecommendedDefaultsSpec {
            cfg: None,
            steps: Some(30),
            megapixels: None,
            aspect_ratios: &["16:9", "9:16", "1:1", "4:3", "2.39:1"],
        }),
        native_rewriter: None,
    },
    prompt_guide: Some(include_str!("../../../models/minimax-h3/PROMPT_GUIDE.md")),
    recipes: RECIPES,
    retired_fields: RETIRED_FIELDS,
    capabilities: cozy_plugin_spec::EntrypointCapabilities::DEFAULT,
};
