//! Typed benchmark manifests, tracks, evaluation lanes, and manifest-driven model catalog.
//!
//! Ships with:
//! - [`default_model_catalog`]: projected directly from active servable built-in packages in
//!   `api::builtins` (`b.servable().is_ok()`), keeping `cozy-eval` in lockstep with workspace
//!   model crates (`minimax-h3`, `orbit`, `minimax-h3-image`, `p-h3-image`, `qwen-image-2`,
//!   `flux.3-klein`, `birefnet`, `upscale-models`/`upscale-dat2`, `qwen3`, `qwen3.5`, `qwen4`).
//! - [`resolve_hub_dataset`]: pulls, verifies, and materializes TensorHub benchmark datasets
//!   (`--dataset <org/name[@rev]>`) into the local dataset CAS.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{EvalError, Result};

/// Schema version for `BenchmarkSuite` JSON manifests.
pub const MANIFEST_SCHEMA_VERSION: u32 = 1;

/// High-level evaluation track categorizing the generative task.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum EvalTrack {
    /// Track 1: Text-to-Image generation (counting, spatial, attribute binding, text, style).
    #[serde(rename = "t2i", alias = "text_to_image", alias = "TextToImage")]
    TextToImage,
    /// Track 2: Subject / character identity preservation in a new scene, pose, or lighting.
    #[serde(rename = "ref", alias = "reference_identity", alias = "ReferenceIdentity")]
    ReferenceIdentity,
    /// Track 3: Instruction-based image editing (compliance vs. unedited region preservation).
    #[serde(rename = "edit", alias = "image_edit", alias = "ImageEdit")]
    ImageEdit,
    /// Track 4: Video generation (temporal coherence, prompt adherence, audio/motion checks).
    #[serde(rename = "video", alias = "video_generation", alias = "VideoGeneration")]
    VideoGeneration,
}

impl EvalTrack {
    /// Canonical lowercase CLI/directory slug (`t2i`, `ref`, `edit`, `video`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TextToImage => "t2i",
            Self::ReferenceIdentity => "ref",
            Self::ImageEdit => "edit",
            Self::VideoGeneration => "video",
        }
    }

    /// Human-readable display title for scorecards and contact sheets.
    pub fn display_title(self) -> &'static str {
        match self {
            Self::TextToImage => "Track 1 - Text-to-Image",
            Self::ReferenceIdentity => "Track 2 - Reference Identity",
            Self::ImageEdit => "Track 3 - Image Editing",
            Self::VideoGeneration => "Track 4 - Video Generation",
        }
    }

    /// Whether items in this track normally pair an input reference image with the output.
    pub fn expects_reference_image(self) -> bool {
        matches!(self, Self::ReferenceIdentity | Self::ImageEdit)
    }

    /// All image-centric tracks in canonical order.
    pub fn image_tracks() -> &'static [Self] {
        &[Self::TextToImage, Self::ReferenceIdentity, Self::ImageEdit]
    }

    /// Output modality produced by items in this track.
    pub fn modality(self) -> ModelModality {
        match self {
            Self::VideoGeneration => ModelModality::Video,
            Self::TextToImage | Self::ReferenceIdentity | Self::ImageEdit => ModelModality::Image,
        }
    }
}

/// Output media modality produced by a model (`image` -> `.png`, `video` -> `.mp4`, `text` -> `.txt`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelModality {
    #[default]
    Image,
    Video,
    Text,
}

impl ModelModality {
    /// Canonical lowercase modality slug (`"image"`, `"video"`, or `"text"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Video => "video",
            Self::Text => "text",
        }
    }

    /// Canonical output file extension (`"png"`, `"mp4"`, or `"txt"`).
    pub fn output_extension(self) -> &'static str {
        match self {
            Self::Image => "png",
            Self::Video => "mp4",
            Self::Text => "txt",
        }
    }
}

impl fmt::Display for ModelModality {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// How a model's request JSON carries the text prompt.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptStyle {
    /// Standard top-level string/prompt field named by `ModelSpec::prompt_field` (`"prompt"`).
    #[default]
    Field,
    /// Model accepts no text prompt field (e.g. `birefnet/remove_background`, `upscale-models/upscale_image`).
    None,
}

/// How a model's request JSON carries reference media inputs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceStyle {
    /// Calcifer inline `references: [{ name: "ref1", image: "<path>" }]` bound to `<ref1>` in prompts.
    #[default]
    InlineReferences,
    /// Explicit `pictures: [{ name: "ref1", image: "<path>" }]` list.
    Pictures,
    /// Video I2V `first_frame: "<path>"` (and inline `references` when `<ref1>` is referenced in a `Prompt` field).
    FirstFrame,
    /// Single-image input `image: "<path>"` with no denoise/prompt (e.g. `birefnet`, `upscale-models`).
    ImageInput,
    /// Multi-image list `images: ["<path>", ...]` (e.g. VLM/LLM `qwen3/ask`, `qwen3.5/ask`, `qwen4/ask`).
    ImagesList,
    /// Video-to-video / VSR `video: "<path>"` input.
    VideoInput,
    /// Img2img `image: "<path>"` + `denoise` without prompt `references`.
    Img2Img,
}

impl fmt::Display for EvalTrack {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for EvalTrack {
    type Err = EvalError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "t2i" | "text_to_image" | "text-to-image" => Ok(Self::TextToImage),
            "ref" | "reference" | "reference_identity" | "reference-identity" => {
                Ok(Self::ReferenceIdentity)
            }
            "edit" | "image_edit" | "image-edit" => Ok(Self::ImageEdit),
            "video" | "video_generation" | "video-generation" | "t2v" => Ok(Self::VideoGeneration),
            other => Err(EvalError::Config(format!(
                "unknown eval track `{other}` (expected one of: t2i, ref, edit, video)"
            ))),
        }
    }
}

/// Evaluation lane enforcing which metric families are statistically valid.
///
/// Borrowing the core methodological rule of `cozy-eval`: never apply pixel-wise parity metrics
/// (PSNR/SSIM/LPIPS between candidate and baseline renders) to trajectory-perturbing changes,
/// different model architectures, or fine-tuning/training runs where a different take of the same
/// prompt is valid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EvalLane {
    /// Same-model, same-seed, post-latent parity (VAE decode dtype, tiling, resize, color space,
    /// muxer) where pixel-wise PSNR/SSIM parity against a matched reference render is valid.
    PairedParity,
    /// Cross-model, quantization, attention-backend, or LoRA/edit quality benchmarking using
    /// semantic metrics (VIEScore, FaceID, subject/text similarity), no-reference signal stats,
    /// and verbatim-copy collapse guards over a paired prompt population.
    QualityBenchmark,
    /// Multi-checkpoint fine-tuning, LoRA, or from-scratch training curve evaluation across steps
    /// (`step_500`, `step_1000`, ...) tracking identity/style gain vs. adherence and diversity.
    TrainingTrajectory,
}

impl EvalLane {
    /// Canonical lowercase CLI slug.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PairedParity => "paired-parity",
            Self::QualityBenchmark => "quality-benchmark",
            Self::TrainingTrajectory => "training-trajectory",
        }
    }

    /// Whether reference-vs-candidate pixel-parity metrics (PSNR/SSIM parity) are admissible.
    pub fn allows_pixel_parity(self) -> bool {
        matches!(self, Self::PairedParity)
    }
}

impl fmt::Display for EvalLane {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for EvalLane {
    type Err = EvalError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "paired-parity" | "paired_parity" | "parity" | "same-trajectory" => {
                Ok(Self::PairedParity)
            }
            "quality-benchmark" | "quality_benchmark" | "quality" | "population" => {
                Ok(Self::QualityBenchmark)
            }
            "training-trajectory" | "training_trajectory" | "trajectory" | "training" => {
                Ok(Self::TrainingTrajectory)
            }
            other => Err(EvalError::Config(format!(
                "unknown eval lane `{other}` (expected: paired-parity, quality-benchmark, training-trajectory)"
            ))),
        }
    }
}

/// Nature of the change being evaluated, used to enforce valid [`EvalLane`] selection.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Serialize,
    Deserialize,
    clap::ValueEnum,
)]
#[serde(rename_all = "kebab-case")]
pub enum ChangeKind {
    /// Strictly post-latent change (VAE decode dtype, tiling, output resize, color conversion).
    PostLatent,
    /// Weight quantization (e.g. BF16 -> FP8/INT8).
    WeightQuantization,
    /// Activation quantization (e.g. W8A8).
    ActivationQuantization,
    /// Attention kernel / compiler / backend swap.
    AttentionBackend,
    /// Scheduler, step count, or guidance change.
    SchedulerOrSteps,
    /// LoRA attach/fuse or fine-tune checkpoint.
    LoraOrFinetune,
    /// New model architecture or training from scratch.
    NewWeights,
    /// Identical weights and config with different RNG seeds (null-control arm).
    SeedOnly,
}

impl ChangeKind {
    /// Returns `true` if this change perturbs the diffusion sampling trajectory so pixel distance
    /// to a matched render measures divergence ("different take") rather than quality damage.
    pub fn is_trajectory_perturbing(self) -> bool {
        !matches!(self, Self::PostLatent)
    }

    /// Minimum required [`EvalLane`] for this change kind.
    pub fn required_lane(self) -> EvalLane {
        match self {
            Self::PostLatent => EvalLane::PairedParity,
            Self::LoraOrFinetune | Self::NewWeights => EvalLane::TrainingTrajectory,
            Self::WeightQuantization
            | Self::ActivationQuantization
            | Self::AttentionBackend
            | Self::SchedulerOrSteps
            | Self::SeedOnly => EvalLane::QualityBenchmark,
        }
    }
}

/// Reference image asset metadata attached to a Track 2 (`ref`) or Track 3 (`edit`) item.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReferenceAsset {
    /// Relative or absolute local path to the reference image file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// Optional upstream download URL for reproducible dataset hydration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// Optional SHA-256 hex digest of the canonical reference file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// Optional image width in pixels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    /// Optional image height in pixels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
}

/// Structured DPG-Bench VQA dependency-graph proposition verified by the VLM judge.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DpgQuestion {
    /// Stable node identifier inside the DPG-Bench VQA dependency graph (e.g. `"q1"`).
    /// When empty in legacy manifests, graders assign a deterministic positional ID (`"q1"`, ...).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub id: String,
    pub question: String,
    /// Optional parent node IDs; under the official DPG-Bench rule, if any parent answers `No`,
    /// all descendant nodes automatically score `0.0`.
    #[serde(default, alias = "parents", skip_serializing_if = "Vec::is_empty")]
    pub parent_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected: Option<String>,
}

/// Structured GenEval object/count/color/position/attribute constraint verified by the VLM judge.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum GenEvalConstraint {
    /// Presence of a single named object class.
    SingleObject { object: String },
    /// Co-occurrence of two distinct named object classes.
    TwoObject { object_a: String, object_b: String },
    /// Exact count of a named object class.
    Counting { object: String, count: usize },
    /// Object bound to a specific color.
    Colors { object: String, color: String },
    /// Spatial relation between `object_a` and `object_b` (e.g. `"left of"`, `"above"`, `"on"`).
    Position {
        object_a: String,
        object_b: String,
        relation: String,
    },
    /// Dual color-attribute binding across two objects (`color_a object_a` and `color_b object_b`).
    ColorAttr {
        object_a: String,
        color_a: String,
        object_b: String,
        color_b: String,
    },
}

impl GenEvalConstraint {
    /// Canonical official GenEval category slug.
    pub fn category_name(&self) -> &'static str {
        match self {
            Self::SingleObject { .. } => "single_object",
            Self::TwoObject { .. } => "two_object",
            Self::Counting { .. } => "counting",
            Self::Colors { .. } => "colors",
            Self::Position { .. } => "position",
            Self::ColorAttr { .. } => "color_attr",
        }
    }

    /// Clear human/VLM-readable statement of the constraint to verify.
    pub fn describe(&self) -> String {
        match self {
            Self::SingleObject { object } => format!("The image clearly contains a `{object}`."),
            Self::TwoObject { object_a, object_b } => {
                format!("The image clearly contains both `{object_a}` and `{object_b}`.")
            }
            Self::Counting { object, count } => {
                format!("The image contains exactly {count} `{object}`(s).")
            }
            Self::Colors { object, color } => {
                format!("The image contains a `{object}` whose color is `{color}`.")
            }
            Self::Position {
                object_a,
                object_b,
                relation,
            } => {
                format!("`{object_a}` is positioned `{relation}` `{object_b}`.")
            }
            Self::ColorAttr {
                object_a,
                color_a,
                object_b,
                color_b,
            } => format!(
                "`{object_a}` has color `{color_a}` AND `{object_b}` has color `{color_b}` without color bleed."
            ),
        }
    }
}

/// Single curated evaluation item inside a [`BenchmarkSuite`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalItem {
    /// Stable unique identifier (e.g. `"ref_01_human_woman_desert_sword"`).
    pub id: String,
    /// Evaluation track (`t2i`, `ref`, `edit`, `video`).
    pub track: EvalTrack,
    /// Sub-category label (e.g. `"counting"`, `"human_scene_action_paul_diag"`, `"object_add"`).
    #[serde(default)]
    pub category: String,
    /// Prompt sent to Cozy models (may contain `<ref1>` reference token).
    pub prompt: String,
    /// Plain-language prompt without `<ref1>` tokens, used by VLM judges and CLIP-T scorers.
    #[serde(default)]
    pub prompt_plain: String,
    /// Structured reference asset metadata (preferred schema, bound as `<ref1>`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<ReferenceAsset>,
    /// Additional reference images (`ref2`, `ref3`, ...) for multi-image benchmarks (e.g. OmniContext).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_references: Vec<ReferenceAsset>,
    /// Compatibility alias for flat string path manifests (`"input_image": "images/ref/..."`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_image: Option<String>,
    /// Optional input video path for video-to-video / VSR items (e.g. `"videos/vsr/..."`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_video: Option<String>,
    /// Optional aspect ratio string (e.g. `"1:1"`, `"3:4"`, `"16:9"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aspect_ratio: Option<String>,
    /// Optional target duration in seconds for video benchmark items.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_s: Option<u32>,
    /// Whether this video item expects synchronized audio output (AV benchmark items).
    #[serde(default, skip_serializing_if = "is_false")]
    pub expect_audio: bool,
    /// Optional separate soundscape/audio prompt cue (folded into single-field `prompt` as `overall_soundscape:` for MiniMax-H3).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_prompt: Option<String>,
    /// Optional per-item deterministic seed override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Whether the subject is a human (enables FaceID evaluation).
    #[serde(default)]
    pub is_human: bool,
    /// Whether the prompt requests a scene/background/style change (arms verbatim-copy guard).
    #[serde(default)]
    pub expect_scene_change: bool,
    /// Whether this is a high-priority owner diagnostic case.
    #[serde(default, alias = "paul_diagnostic")]
    pub diagnostic_priority: bool,
    /// Optional short list of expected visual/behavioral checks.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub expected_checks: Vec<String>,
    /// Optional DPG-Bench VQA checklist propositions for Track 1 VLM grading.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dpg_questions: Vec<DpgQuestion>,
    /// Optional flat VQA question list (parsed as root DPG-Bench nodes when `dpg_questions` is empty).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vqa_questions: Vec<String>,
    /// Optional expected verbatim text strings for OCR exact-text verification.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub expected_text: Vec<String>,
    /// Optional structured GenEval constraints for strict-AND constraint grading.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub geneval_constraints: Vec<GenEvalConstraint>,
    /// Upstream dataset repository name (e.g. `"shi-labs/DPG-Bench"`).
    #[serde(default, alias = "source_repo")]
    pub source_dataset: String,
    /// Upstream dataset item ID.
    #[serde(default)]
    pub source_id: String,
}

impl EvalItem {
    /// Resolve the effective plain-language prompt for judges and text scorers.
    pub fn effective_prompt_plain(&self) -> &str {
        if !self.prompt_plain.is_empty() {
            &self.prompt_plain
        } else {
            &self.prompt
        }
    }

    /// Resolve the reference image path from either `reference.path` or legacy `input_image`.
    pub fn reference_path(&self) -> Option<&str> {
        self.reference
            .as_ref()
            .and_then(|r| r.path.as_deref())
            .or(self.input_image.as_deref())
    }

    /// Resolve all reference image paths in binding order (`ref1`, `ref2`, `ref3`, ...).
    pub fn all_reference_paths(&self) -> Vec<&str> {
        let mut out = Vec::new();
        if let Some(p) = self.reference_path() {
            out.push(p);
        }
        for extra in &self.extra_references {
            if let Some(p) = extra.path.as_deref() {
                out.push(p);
            }
        }
        out
    }

    /// Resolve the optional expected SHA-256 hex digest of the reference image.
    pub fn reference_sha256(&self) -> Option<&str> {
        self.reference.as_ref().and_then(|r| r.sha256.as_deref())
    }

    /// Resolve the input video path for VSR / video-to-video items.
    pub fn video_path(&self) -> Option<&str> {
        self.input_video.as_deref()
    }
}

fn is_false(v: &bool) -> bool {
    !*v
}

/// Verified Cozy CLI target and payload schema specification for one model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelSpec {
    /// Short model key used in CLI flags and output folders (e.g. `"flux.3-klein"`).
    pub name: String,
    /// Cozy `cozy run <target>` entrypoint (e.g. `"flux.3-klein/generate_turbo"`).
    pub target: String,
    /// Output media modality (`image` -> `.png`, `video` -> `.mp4`, `text` -> `.txt`).
    #[serde(default)]
    pub modality: ModelModality,
    /// How the text prompt is encoded into the request payload.
    #[serde(default)]
    pub prompt_style: PromptStyle,
    /// Input JSON field name carrying the prompt (`"prompt"`, or empty for promptless models).
    #[serde(default = "default_prompt_field")]
    pub prompt_field: String,
    /// How reference media (`image` / `video`) is encoded into the request payload.
    #[serde(default)]
    pub reference_style: ReferenceStyle,
    /// Whether this model requires an input reference image to run (e.g. `orbit/orbit`, `birefnet`).
    #[serde(default)]
    pub requires_reference: bool,
    /// Whether this model produces native synchronized audio (e.g. `minimax-h3`).
    #[serde(default)]
    pub supports_audio: bool,
    /// Whether the model accepts `duration_s` directly in the top-level request payload.
    #[serde(default)]
    pub supports_duration_s: bool,
    /// Default video duration in seconds when an item does not specify `duration_s`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_duration_s: Option<u32>,
    /// Optional `--model slot=ref` overrides forwarded to `cozy run`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub model_overrides: BTreeMap<String, String>,
    /// Optional `--lora <spec>` overrides forwarded to `cozy run` (e.g. LoRA/fine-tune sweeps).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lora_overrides: Vec<String>,
    /// Static extra JSON keys merged into every request payload.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra_inputs: BTreeMap<String, serde_json::Value>,
    /// Per-track extra JSON keys applied when building payloads for a specific [`EvalTrack`].
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub track_overrides: BTreeMap<EvalTrack, BTreeMap<String, serde_json::Value>>,
    /// Whether Track 3 (`edit`) instruction-based image editing is supported by this model.
    #[serde(default = "default_true")]
    pub supports_edit: bool,
    /// Whether Track 3 (`edit`) should also populate img2img `image` + `denoise`.
    #[serde(default)]
    pub edit_use_img2img: bool,
    /// Default img2img denoise strength when `edit_use_img2img` is true.
    #[serde(default = "default_edit_strength")]
    pub edit_strength: f32,
    /// Whether the model accepts `seed`.
    #[serde(default = "default_true")]
    pub supports_seed: bool,
    /// Whether the model accepts `aspect_ratio`.
    #[serde(default = "default_true")]
    pub supports_aspect_ratio: bool,
    /// Whether the model accepts `megapixels`.
    #[serde(default = "default_true")]
    pub supports_megapixels: bool,
    /// Optional minimum megapixels clamp.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub megapixels_min: Option<f32>,
    /// Optional maximum megapixels clamp.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub megapixels_max: Option<f32>,
    /// Whether this model is a primary catalog entry (false for secondary entrypoint variants).
    #[serde(default = "default_true")]
    pub primary: bool,
    /// Human-readable operational notes.
    #[serde(default)]
    pub notes: String,
}

fn default_prompt_field() -> String {
    "prompt".to_owned()
}

fn default_edit_strength() -> f32 {
    0.75
}

fn default_true() -> bool {
    true
}

impl ModelSpec {
    /// Construct a standard `prompt`-based image model spec with sensible defaults.
    pub fn standard(name: impl Into<String>, target: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            target: target.into(),
            modality: ModelModality::Image,
            prompt_style: PromptStyle::Field,
            prompt_field: "prompt".to_owned(),
            reference_style: ReferenceStyle::InlineReferences,
            requires_reference: false,
            supports_audio: false,
            supports_duration_s: false,
            default_duration_s: None,
            model_overrides: BTreeMap::new(),
            lora_overrides: Vec::new(),
            extra_inputs: BTreeMap::new(),
            track_overrides: BTreeMap::new(),
            supports_edit: true,
            edit_use_img2img: false,
            edit_strength: 0.75,
            supports_seed: true,
            supports_aspect_ratio: true,
            supports_megapixels: true,
            megapixels_min: None,
            megapixels_max: None,
            primary: true,
            notes: String::new(),
        }
    }

    /// Project a [`ModelSpec`] directly from an authoritative `api::builtins::BuiltinPackage`
    /// and one of its [`api::interface::Callable`] entrypoints.
    pub fn from_builtin_callable(
        builtin: &api::builtins::BuiltinPackage,
        callable: &api::interface::Callable,
        name: impl Into<String>,
        primary: bool,
    ) -> Self {
        use api::interface::{Type, Wire};

        let result_fields = &callable.result.fields;
        let modality = if result_fields
            .iter()
            .any(|f| f.name == "video" || f.ty.media().is_some_and(|(k, _)| k == "video"))
        {
            ModelModality::Video
        } else if result_fields
            .iter()
            .any(|f| f.name == "image" || f.ty.media().is_some_and(|(k, _)| k == "image"))
        {
            ModelModality::Image
        } else {
            ModelModality::Text
        };

        let prompt_field_decl = callable.field("prompt");
        let (prompt_style, prompt_field) = match prompt_field_decl {
            Some(_) => (PromptStyle::Field, "prompt".to_owned()),
            None => (PromptStyle::None, String::new()),
        };

        let prompt_spec = prompt_field_decl.and_then(|f| match f.ty.plain() {
            Type::Prompt(spec) => Some(spec),
            _ => None,
        });
        let has_video_input = callable.field("video").is_some_and(|f| {
            matches!(
                f.ty.plain(),
                Type::Asset(k) | Type::Media { kind: k, .. } if k == "video"
            )
        });
        let image_field = callable.field("image").filter(|f| {
            matches!(
                f.ty.plain(),
                Type::Asset(k) | Type::Media { kind: k, .. } if k == "image"
            )
        });
        let images_list_field = callable
            .field("images")
            .filter(|f| f.ty.media().is_some_and(|(k, is_list)| k == "image" && is_list));
        let has_pictures = callable.field("pictures").is_some();
        let has_first_frame = callable.field("first_frame").is_some();

        let (reference_style, requires_reference, edit_use_img2img) = if has_video_input {
            let req = callable
                .field("video")
                .is_some_and(|f| f.wire == Wire::Required);
            (ReferenceStyle::VideoInput, req, false)
        } else if has_pictures {
            let req = callable
                .field("pictures")
                .is_some_and(|f| f.wire == Wire::Required);
            (ReferenceStyle::Pictures, req, false)
        } else if has_first_frame && modality == ModelModality::Video {
            let req = callable
                .field("first_frame")
                .is_some_and(|f| f.wire == Wire::Required);
            (ReferenceStyle::FirstFrame, req, false)
        } else if let Some(img_f) = image_field
            && prompt_spec.is_none()
        {
            let req = img_f.wire == Wire::Required;
            if prompt_style == PromptStyle::None {
                (ReferenceStyle::ImageInput, req, false)
            } else {
                (ReferenceStyle::Img2Img, req, callable.field("denoise").is_some())
            }
        } else if let Some(imgs_f) = images_list_field
            && prompt_spec.is_none()
        {
            let req = imgs_f.wire == Wire::Required;
            (ReferenceStyle::ImagesList, req, false)
        } else {
            let req = prompt_spec.and_then(|p| p.min).unwrap_or(0) > 0;
            (ReferenceStyle::InlineReferences, req, false)
        };

        let supports_edit = modality == ModelModality::Image
            && (prompt_spec.is_some_and(|p| p.kinds.iter().any(|k| k == "image"))
                || has_pictures
                || edit_use_img2img);

        let supports_audio = callable.field("audio").is_some()
            || prompt_spec.is_some_and(|p| p.kinds.iter().any(|k| k == "audio"))
            || callable
                .models
                .iter()
                .chain(callable.calls.iter().flat_map(|c| &c.models))
                .any(|slot| {
                    slot.param.contains("audio")
                        || slot.fetched_components().iter().any(|c| c.contains("audio"))
                });

        let duration_field = callable.field("duration_s");
        let supports_duration_s = duration_field.is_some();
        let default_duration_s = duration_field.and_then(|f| {
            f.default
                .as_ref()
                .and_then(|v| v.as_u64().or_else(|| v.as_f64().map(|x| x.round().max(1.0) as u64)))
                .map(|v| v as u32)
        });

        let supports_seed = callable.field("seed").is_some();
        let supports_aspect_ratio = callable.field("aspect_ratio").is_some();

        let mp_field = callable.field("megapixels");
        let supports_megapixels = mp_field.is_some();
        let (megapixels_min, megapixels_max) = match mp_field {
            Some(f) => {
                let mut min_mp = f.constraints.ge.map(|v| v as f32);
                if let Some(gt) = f.constraints.gt {
                    let strict_floor = (gt as f32 + 0.25).max(0.25);
                    min_mp = Some(min_mp.map_or(strict_floor, |m| m.max(strict_floor)));
                }
                let mut max_mp = f.constraints.le.map(|v| v as f32);
                if let Some(lt) = f.constraints.lt {
                    let strict_ceil = (lt as f32 - 0.25).max(0.25);
                    max_mp = Some(max_mp.map_or(strict_ceil, |m| m.min(strict_ceil)));
                }
                if let Type::Literal(lits) = f.ty.plain() {
                    let nums: Vec<f32> = lits
                        .iter()
                        .filter_map(|lit| {
                            lit.as_f64()
                                .or_else(|| lit.as_str().and_then(|s| s.parse::<f64>().ok()))
                                .map(|x| x as f32)
                        })
                        .collect();
                    if let Some(lo) = nums.iter().copied().reduce(f32::min) {
                        min_mp = Some(min_mp.map_or(lo, |m| m.max(lo)));
                    }
                    if let Some(hi) = nums.iter().copied().reduce(f32::max) {
                        max_mp = Some(max_mp.map_or(hi, |m| m.min(hi)));
                    }
                }
                if let Some(canvas) = builtin.spec.canvas {
                    let cap = canvas.max_mp as f32;
                    max_mp = Some(max_mp.map_or(cap, |m| m.min(cap)));
                }
                (min_mp, max_mp)
            }
            None => (None, None),
        };

        let mut extra_inputs = BTreeMap::new();
        if modality == ModelModality::Video
            && callable
                .field("turbo")
                .and_then(|f| f.default.as_ref())
                == Some(&serde_json::Value::Bool(true))
        {
            extra_inputs.insert("turbo".to_owned(), serde_json::Value::Bool(true));
        }

        let notes = if !callable.description.trim().is_empty() {
            callable.description.trim().to_owned()
        } else {
            builtin.summary.to_owned()
        };

        Self {
            name: name.into(),
            target: format!("{}/{}", builtin.shown(), callable.name),
            modality,
            prompt_style,
            prompt_field,
            reference_style,
            requires_reference,
            supports_audio,
            supports_duration_s,
            default_duration_s,
            model_overrides: BTreeMap::new(),
            lora_overrides: Vec::new(),
            extra_inputs,
            track_overrides: BTreeMap::new(),
            supports_edit,
            edit_use_img2img,
            edit_strength: 0.75,
            supports_seed,
            supports_aspect_ratio,
            supports_megapixels,
            megapixels_min,
            megapixels_max,
            primary,
            notes,
        }
    }

    /// Construct a standard video model spec (`ModelModality::Video`, `.mp4` outputs, no `megapixels`).
    pub fn video(name: impl Into<String>, target: impl Into<String>) -> Self {
        let mut spec = Self::standard(name, target);
        spec.modality = ModelModality::Video;
        spec.reference_style = ReferenceStyle::FirstFrame;
        spec.supports_edit = false;
        spec.supports_megapixels = false;
        spec
    }

    /// Canonical output file extension for this model (`"png"` or `"mp4"`).
    pub fn output_extension(&self) -> &'static str {
        self.modality.output_extension()
    }

    /// Whether this model can validly execute `item` given modality, track support, and required media inputs.
    pub fn supports_item(&self, item: &EvalItem) -> bool {
        if self.modality != item.track.modality() {
            return false;
        }
        if item.track == EvalTrack::ImageEdit && !self.supports_edit {
            return false;
        }
        match self.modality {
            ModelModality::Image => match self.reference_style {
                ReferenceStyle::ImageInput => item.reference_path().is_some(),
                ReferenceStyle::Img2Img => {
                    item.track != EvalTrack::ReferenceIdentity
                        && (!self.requires_reference || item.reference_path().is_some())
                }
                _ => !self.requires_reference || item.reference_path().is_some(),
            },
            ModelModality::Video => match self.reference_style {
                ReferenceStyle::VideoInput => item.video_path().is_some(),
                _ if self.requires_reference => {
                    item.reference_path().is_some() && item.video_path().is_none()
                }
                _ => item.video_path().is_none(),
            },
            ModelModality::Text => false,
        }
    }

    /// Return a cloned `ModelSpec` with an additional `--model slot=ref` override.
    pub fn with_model_override(
        mut self,
        slot: impl Into<String>,
        model_ref: impl Into<String>,
    ) -> Self {
        self.model_overrides.insert(slot.into(), model_ref.into());
        self
    }

    /// Return a cloned `ModelSpec` with an additional `--lora <spec>` override (useful for
    /// LoRA/fine-tune checkpoint sweeps).
    pub fn with_lora_override(mut self, lora_spec: impl Into<String>) -> Self {
        self.lora_overrides.push(lora_spec.into());
        self
    }
}

/// Complete typed benchmark suite manifest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkSuite {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub suite_name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub sources: Vec<String>,
    pub items: Vec<EvalItem>,
    /// Optional model catalog overrides; if empty, [`default_model_catalog`] is used.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<ModelSpec>,
}

fn default_schema_version() -> u32 {
    MANIFEST_SCHEMA_VERSION
}

impl BenchmarkSuite {
    /// Load and validate a `BenchmarkSuite` from a JSON manifest file.
    pub fn load_from_path(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path).map_err(|e| {
            EvalError::Manifest(format!("failed to read manifest {}: {e}", path.display()))
        })?;
        let suite: Self = serde_json::from_str(&raw).map_err(|e| {
            EvalError::Manifest(format!("failed to parse manifest {}: {e}", path.display()))
        })?;
        suite.validate()?;
        Ok(suite)
    }

    /// Persist this suite as formatted JSON.
    pub fn save_to_path(&self, path: &Path) -> Result<()> {
        self.validate()?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let body = serde_json::to_string_pretty(self)? + "\n";
        fs::write(path, body)?;
        Ok(())
    }

    /// Validate uniqueness of item IDs and non-empty prompts.
    pub fn validate(&self) -> Result<()> {
        if self.suite_name.trim().is_empty() {
            return Err(EvalError::Manifest("suite_name must not be empty".into()));
        }
        let mut seen = std::collections::BTreeSet::new();
        for item in &self.items {
            crate::runner::validate_target_label(&item.id).map_err(|e| {
                EvalError::Manifest(format!("invalid item id `{}`: {e}", item.id))
            })?;
            if !seen.insert(item.id.as_str()) {
                return Err(EvalError::Manifest(format!(
                    "duplicate item id `{}` in suite `{}`",
                    item.id, self.suite_name
                )));
            }
            if item.prompt.trim().is_empty() {
                return Err(EvalError::Manifest(format!(
                    "item `{}` has an empty prompt",
                    item.id
                )));
            }
        }
        Ok(())
    }

    /// Filter items by optional track set and optional item ID set.
    pub fn filter_items(
        &self,
        tracks: Option<&[EvalTrack]>,
        item_ids: Option<&[String]>,
    ) -> Vec<&EvalItem> {
        self.items
            .iter()
            .filter(|it| {
                let track_ok = tracks.is_none_or(|ts| ts.contains(&it.track));
                let id_ok = item_ids.is_none_or(|ids| ids.iter().any(|id| id == &it.id));
                track_ok && id_ok
            })
            .collect()
    }

    /// Return the effective model catalog (suite overrides if present, else [`default_model_catalog`]).
    pub fn model_catalog(&self) -> Vec<ModelSpec> {
        if self.models.is_empty() {
            default_model_catalog()
        } else {
            self.models.clone()
        }
    }

    /// Count items per track.
    pub fn counts_by_track(&self) -> BTreeMap<EvalTrack, usize> {
        let mut counts = BTreeMap::new();
        for item in &self.items {
            *counts.entry(item.track).or_insert(0) += 1;
        }
        counts
    }
}

/// Verify a local file's SHA-256 digest against an expected hex string (case-insensitive, optional
/// `sha256:` prefix).
pub fn verify_file_sha256(path: &Path, expected_hex: &str) -> Result<String> {
    let bytes = fs::read(path)?;
    let actual = hex::encode(Sha256::digest(&bytes));
    let expected_norm = expected_hex
        .trim()
        .strip_prefix("sha256:")
        .unwrap_or(expected_hex.trim())
        .to_ascii_lowercase();
    if actual != expected_norm {
        return Err(EvalError::Manifest(format!(
            "SHA-256 mismatch for {}: expected {expected_norm}, got {actual}",
            path.display()
        )));
    }
    Ok(actual)
}

/// Verify every reference path and `ReferenceAsset.sha256` declared in `suite` against the
/// materialized files under `datasets_dir`.
///
/// Always rejects absolute paths, `..` traversals, backslashes, and unsafe segments on EVERY item
/// (regardless of whether `sha256` is `Some` or `None`) so untrusted dataset manifests cannot
/// trigger arbitrary local file reads. When `sha256` is present, also verifies exact file presence
/// and digest match.
pub fn verify_suite_references(suite: &BenchmarkSuite, datasets_dir: &Path) -> Result<usize> {
    verify_suite_references_inner(suite, datasets_dir, false)
}

fn verify_suite_references_inner(
    suite: &BenchmarkSuite,
    datasets_dir: &Path,
    allow_absolute_paths: bool,
) -> Result<usize> {
    let canon_root = if !allow_absolute_paths {
        Some(datasets_dir.canonicalize().map_err(|e| {
            EvalError::Manifest(format!(
                "failed to canonicalize datasets_dir `{}`: {e}",
                datasets_dir.display()
            ))
        })?)
    } else {
        None
    };

    let check_symlink_containment = |full: &Path, item_id: &str| -> Result<()> {
        if let Some(ref root) = canon_root
            && fs::symlink_metadata(full).is_ok()
        {
            let canon = full.canonicalize().map_err(|e| {
                EvalError::Manifest(format!(
                    "item `{item_id}` reference path `{}` failed canonicalization: {e}",
                    full.display()
                ))
            })?;
            if !canon.starts_with(root) {
                return Err(EvalError::Manifest(format!(
                    "item `{item_id}` reference path `{}` escapes datasets_dir `{}` via symlink",
                    full.display(),
                    root.display()
                )));
            }
        }
        Ok(())
    };

    let mut verified = 0usize;
    for item in &suite.items {
        // Validate every declared path field (`reference.path`, `extra_references[].path`,
        // legacy `input_image`, and `input_video`) even when `sha256` is `None`.
        for raw_path in [
            item.reference.as_ref().and_then(|r| r.path.as_deref()),
            item.input_image.as_deref(),
            item.input_video.as_deref(),
        ]
        .into_iter()
        .flatten()
        .chain(
            item.extra_references
                .iter()
                .filter_map(|r| r.path.as_deref()),
        ) {
            if allow_absolute_paths && Path::new(raw_path).is_absolute() {
                continue;
            }
            api::hub::datasets::validate_dataset_path(raw_path).map_err(|e| {
                EvalError::Manifest(format!("item `{}` has unsafe reference path: {e}", item.id))
            })?;
            let mut joined = datasets_dir.to_path_buf();
            for seg in raw_path.split('/') {
                joined.push(seg);
            }
            check_symlink_containment(&joined, &item.id)?;
        }

        let mut check_asset_sha = |rel_path_opt: Option<&str>, expected_sha: &str| -> Result<()> {
            let Some(rel_path) = rel_path_opt else {
                return Err(EvalError::Manifest(format!(
                    "item `{}` declares reference.sha256 without a reference path",
                    item.id
                )));
            };
            let full_path = if allow_absolute_paths && Path::new(rel_path).is_absolute() {
                PathBuf::from(rel_path)
            } else {
                let mut joined = datasets_dir.to_path_buf();
                for seg in rel_path.split('/') {
                    joined.push(seg);
                }
                joined
            };
            if !full_path.is_file() {
                return Err(EvalError::Manifest(format!(
                    "item `{}` reference asset missing at {}",
                    item.id,
                    full_path.display()
                )));
            }
            check_symlink_containment(&full_path, &item.id)?;
            verify_file_sha256(&full_path, expected_sha)?;
            verified += 1;
            Ok(())
        };

        if let Some(expected_sha) = item.reference_sha256() {
            check_asset_sha(item.reference_path(), expected_sha)?;
        }
        for extra in &item.extra_references {
            if let Some(expected_sha) = extra.sha256.as_deref() {
                check_asset_sha(extra.path.as_deref(), expected_sha)?;
            }
        }
    }
    Ok(verified)
}

#[derive(Debug, Deserialize)]
struct CalciferDatasetPullAnswer {
    dataset: String,
    release: Option<String>,
    snapshot: String,
    snapshot_sha256: String,
    tree: api::hub::datasets::DatasetTree,
    total_files: usize,
    total_bytes: u64,
    downloaded_objects: usize,
    downloaded_bytes: u64,
    cached_objects: usize,
}

pub(crate) fn discover_calcifer_base_and_token() -> Result<(String, Option<String>)> {
    let holder = crate::prompt_expander::discover_calcifer_holder().ok_or_else(|| {
        EvalError::Config(
            "Calcifer is not running (no calcifer.lock.holder found); start Calcifer with `cozy up` before pulling datasets".to_owned(),
        )
    })?;
    let base = format!("http://{}", holder.address);
    let token = (!holder.token.is_empty()).then_some(holder.token);
    Ok((base, token))
}

pub(crate) async fn pull_hub_dataset_via_calcifer(
    base_url: &str,
    token: Option<&str>,
    cas: &api::hub::datasets::LocalDatasetCas,
    spec: &str,
) -> Result<api::hub::datasets::PullResult> {
    let dataset_ref = api::hub::datasets::DatasetRef::parse(spec)
        .map_err(|e| EvalError::Config(format!("invalid --dataset `{spec}`: {e}")))?;
    let target = match &dataset_ref.target {
        api::hub::datasets::DatasetTarget::Latest => None,
        api::hub::datasets::DatasetTarget::Release(ver) => Some(ver.clone()),
        api::hub::datasets::DatasetTarget::Snapshot(snap) => Some(snap.clone()),
    };
    let http = reqwest::Client::builder()
        .no_proxy()
        .build()
        .map_err(|e| EvalError::Config(format!("failed to build Calcifer HTTP client: {e}")))?;
    let pull_url = format!(
        "{}/v1/datasets/{}/{}/pull",
        base_url.trim_end_matches('/'),
        dataset_ref.org,
        dataset_ref.name
    );
    let mut req = http
        .post(&pull_url)
        .json(&serde_json::json!({ "target": target }));
    if let Some(tok) = token {
        req = req.bearer_auth(tok);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| EvalError::Manifest(format!("failed to call Calcifer {pull_url}: {e}")))?;
    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(EvalError::Manifest(format!(
            "Calcifer refused dataset pull `{spec}` ({status}): {body}"
        )));
    }
    let answer: CalciferDatasetPullAnswer = resp
        .json()
        .await
        .map_err(|e| EvalError::Manifest(format!("invalid Calcifer dataset pull response: {e}")))?;

    let mat_dir = cas
        .snapshot_dir(&dataset_ref.org, &dataset_ref.name, &answer.snapshot)
        .map_err(|e| EvalError::Manifest(format!("invalid dataset snapshot dir: {e}")))?;
    fs::create_dir_all(&mat_dir)
        .map_err(|e| EvalError::Manifest(format!("create {}: {e}", mat_dir.display())))?;

    let mut copied = 0usize;
    for (rel_path, entry) in &answer.tree.files {
        api::hub::datasets::validate_dataset_path(rel_path)
            .map_err(|e| EvalError::Manifest(format!("invalid dataset file path `{rel_path}`: {e}")))?;
        let dest = mat_dir.join(rel_path);
        if dest.is_file() && verify_file_sha256(&dest, &entry.sha256).is_ok() {
            continue;
        }
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| EvalError::Manifest(format!("create {}: {e}", parent.display())))?;
        }
        if let Ok(cas_path) = cas.blob_path(&entry.sha256)
            && cas_path.is_file()
            && verify_file_sha256(&cas_path, &entry.sha256).is_ok()
        {
            fs::copy(&cas_path, &dest)
                .map_err(|e| EvalError::Manifest(format!("copying cached blob to {}: {e}", dest.display())))?;
            copied += 1;
            continue;
        }
        let blob_url = format!(
            "{}/v1/datasets/blobs/{}",
            base_url.trim_end_matches('/'),
            entry.sha256
        );
        let mut get_req = http.get(&blob_url);
        if let Some(tok) = token {
            get_req = get_req.bearer_auth(tok);
        }
        let blob_resp = get_req
            .send()
            .await
            .map_err(|e| EvalError::Manifest(format!("fetching blob {blob_url}: {e}")))?;
        if !blob_resp.status().is_success() {
            return Err(EvalError::Manifest(format!(
                "Calcifer returned {} for dataset blob {}",
                blob_resp.status(),
                entry.sha256
            )));
        }
        let bytes = blob_resp
            .bytes()
            .await
            .map_err(|e| EvalError::Manifest(format!("reading dataset blob {}: {e}", entry.sha256)))?;
        let _ = cas
            .put_verified_bytes(&entry.sha256, &bytes)
            .map_err(|e| EvalError::Manifest(format!("verifying dataset blob {}: {e}", entry.sha256)))?;
        fs::write(&dest, &bytes)
            .map_err(|e| EvalError::Manifest(format!("writing {}: {e}", dest.display())))?;
        copied += 1;
    }

    Ok(api::hub::datasets::PullResult {
        dataset: answer.dataset,
        release: answer.release,
        snapshot: answer.snapshot,
        snapshot_sha256: answer.snapshot_sha256,
        materialized_dir: mat_dir,
        total_files: answer.total_files,
        total_bytes: answer.total_bytes,
        downloaded_objects: answer.downloaded_objects,
        downloaded_bytes: answer.downloaded_bytes,
        cached_objects: answer.cached_objects,
        copied,
    })
}

/// Pulls and materializes a TensorHub dataset (`<org>/<name>[@<release|sha256:...>]`) through
/// Calcifer (`cl-1369`), loads `manifest.json` (or `manifest_override` if supplied), and verifies
/// all reference paths and `ReferenceAsset.sha256` digests against the materialized files.
pub async fn resolve_hub_dataset_with_calcifer(
    base_url: &str,
    token: Option<&str>,
    cas: &api::hub::datasets::LocalDatasetCas,
    spec: &str,
    manifest_override: Option<&Path>,
) -> Result<(BenchmarkSuite, PathBuf, api::hub::datasets::PullResult)> {
    let pulled = pull_hub_dataset_via_calcifer(base_url, token, cas, spec).await?;

    let mat_dir = pulled.materialized_dir.clone();
    let (suite, allow_absolute_paths) = match manifest_override {
        Some(path) => (BenchmarkSuite::load_from_path(path)?, true),
        None => {
            let bundled = mat_dir.join("manifest.json");
            if bundled.is_file() {
                (BenchmarkSuite::load_from_path(&bundled)?, false)
            } else {
                return Err(EvalError::Manifest(format!(
                    "dataset `{spec}` does not contain `manifest.json` at {}; pass `--manifest <path.json>` or publish a manifest with the dataset",
                    bundled.display()
                )));
            }
        }
    };
    verify_suite_references_inner(&suite, &mat_dir, allow_absolute_paths)?;
    Ok((suite, mat_dir, pulled))
}

/// Synchronous CLI entrypoint wrapping [`resolve_hub_dataset_with_calcifer`] via local Calcifer
/// (`calcifer.lock.holder`) and the default local CAS.
pub fn resolve_hub_dataset(
    spec: &str,
    manifest_override: Option<&Path>,
) -> Result<(BenchmarkSuite, PathBuf, api::hub::datasets::PullResult)> {
    let (base_url, token) = discover_calcifer_base_and_token()?;
    let cas = api::hub::datasets::LocalDatasetCas::default_cache();
    let rt = tokio::runtime::Runtime::new()
        .map_err(|e| EvalError::Config(format!("failed to create async runtime: {e}")))?;
    rt.block_on(resolve_hub_dataset_with_calcifer(
        &base_url,
        token.as_deref(),
        &cas,
        spec,
        manifest_override,
    ))
}

/// Normalize a model name or built-in package alias (e.g. `"flux-3-klein"` -> `"flux.3-klein"`,
/// `"flux-3-klein-base"` -> `"flux.3-klein-base"`, `"upscale-dat2"` -> `"upscale-models"`,
/// `"qwen-4"` -> `"qwen4"`) using `api::builtins::find`.
pub fn canonical_model_name(raw: &str) -> String {
    let norm = raw.trim().to_ascii_lowercase();
    if let Some(builtin) = api::builtins::find(&norm) {
        return builtin.shown();
    }
    for suffix in ["-turbo", "-base"] {
        if let Some(stem) = norm.strip_suffix(suffix)
            && let Some(builtin) = api::builtins::find(stem)
        {
            return format!("{}{suffix}", builtin.shown());
        }
    }
    norm
}

/// Select the primary eval entrypoint (and optional secondary variant `(suffix, callable_name)`)
/// for an active servable built-in package by inspecting its parsed `cozy.package/1` interface.
fn select_builtin_entrypoints<'a>(
    builtin: &api::builtins::BuiltinPackage,
    iface: &'a api::interface::Interface,
) -> Option<(&'a api::interface::Callable, Option<(&'static str, &'a api::interface::Callable)>)> {
    let find = |name: &str| {
        iface
            .callables
            .iter()
            .find(|c| !c.internal && !iface.runs_recipes(c) && c.name == name)
    };

    if builtin.runtime == api::builtins::BuiltinRuntime::Llm {
        let primary = find("ask")
            .or_else(|| find("write"))
            .or_else(|| iface.callables.iter().find(|c| !c.internal && !iface.runs_recipes(c)))?;
        return Some((primary, None));
    }

    if let (Some(gen_base), Some(gen_turbo)) = (find("generate"), find("generate_turbo")) {
        // Packages whose `image` tool declares a separate on-demand `full` slot load the distilled
        // checkpoint in `model` by default (e.g. `flux.3-klein`), making `generate_turbo` primary
        // and `generate` its `-base` variant; otherwise `generate` is primary and `generate_turbo`
        // is its `-turbo` variant (e.g. `qwen-image-2`).
        let turbo_is_primary = find("image")
            .is_some_and(|img| img.models.iter().any(|s| s.param == "full"));
        return if turbo_is_primary {
            Some((gen_turbo, Some(("-base", gen_base))))
        } else {
            Some((gen_base, Some(("-turbo", gen_turbo))))
        };
    }

    let primary = find("generate")
        .or_else(|| iface.callables.iter().find(|c| !c.internal && !iface.runs_recipes(c) && c.tool.is_some()))
        .or_else(|| iface.callables.iter().find(|c| !c.internal && !iface.runs_recipes(c)))?;
    Some((primary, None))
}

/// Canonical catalog of all active servable Cozy models with weight slots, projected directly from
/// `api::builtins::all()` (`b.servable().is_ok()`).
///
/// Includes every active workspace Strassen and native LLM package (`minimax-h3`, `orbit`,
/// `minimax-h3-image`, `p-h3-image`, `qwen-image-2`, `flux.3-klein`, `birefnet`,
/// `upscale-models`/`upscale-dat2`, `qwen3`, `qwen3.5`, `qwen4`) plus non-primary entrypoint
/// variants (`qwen-image-2-turbo`, `flux.3-klein-base`).
pub fn default_model_catalog() -> Vec<ModelSpec> {
    let mut primary_specs = Vec::new();
    let mut variant_specs = Vec::new();

    for builtin in api::builtins::all() {
        // The suite measures individual models. An orchestration package delegates
        // to its children and may return several artifacts with different roles.
        if builtin.servable().is_err() || builtin.spec.slots.is_empty() {
            continue;
        }
        let iface = builtin.interface();
        let Some((primary_ep, variant_ep)) = select_builtin_entrypoints(builtin, &iface) else {
            continue;
        };
        let shown = builtin.shown();
        primary_specs.push(ModelSpec::from_builtin_callable(
            builtin,
            primary_ep,
            shown.clone(),
            true,
        ));
        if let Some((suffix, ep)) = variant_ep {
            variant_specs.push(ModelSpec::from_builtin_callable(
                builtin,
                ep,
                format!("{shown}{suffix}"),
                false,
            ));
        }
    }

    primary_specs.extend(variant_specs);
    primary_specs
}

/// Names of all primary Cozy models (image + video + text) in canonical catalog order.
pub fn primary_model_names() -> Vec<String> {
    default_model_catalog()
        .into_iter()
        .filter(|m| m.primary)
        .map(|m| m.name)
        .collect()
}

/// Names of primary Cozy image models in canonical catalog order.
pub fn primary_image_model_names() -> Vec<String> {
    default_model_catalog()
        .into_iter()
        .filter(|m| m.primary && m.modality == ModelModality::Image)
        .map(|m| m.name)
        .collect()
}

/// Names of primary Cozy video models in canonical catalog order.
pub fn primary_video_model_names() -> Vec<String> {
    default_model_catalog()
        .into_iter()
        .filter(|m| m.primary && m.modality == ModelModality::Video)
        .map(|m| m.name)
        .collect()
}

/// Names of primary Cozy text / LLM models in canonical catalog order.
pub fn primary_text_model_names() -> Vec<String> {
    default_model_catalog()
        .into_iter()
        .filter(|m| m.primary && m.modality == ModelModality::Text)
        .map(|m| m.name)
        .collect()
}

/// Resolve a comma-separated model selector (`"all"`, `"all-image"`, `"all-video"`, `"all-text"`,
/// `"all-utility"`, `"all-variants"`, or `"m1,m2,..."` including `api::builtins` aliases such as
/// `flux-3-klein`, `upscale-dat2`, `relay-vsr`, `seedvr2-7b`, `qwen-4`) against a model catalog.
///
/// Generative bulk selectors (`"all"`, `"all-image"`, `"all-video"`) exclude promptless utility
/// tools (`PromptStyle::None`, e.g. `birefnet`, `upscale-models`, `relayvsr`, `seedvr2`); select
/// those explicitly by name/alias or via `"all-utility"`.
pub fn resolve_models(selector: &str, catalog: &[ModelSpec]) -> Result<Vec<ModelSpec>> {
    let trimmed = selector.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") {
        return Ok(catalog
            .iter()
            .filter(|m| m.primary && m.prompt_style != PromptStyle::None)
            .cloned()
            .collect());
    }
    if trimmed.eq_ignore_ascii_case("all-image") || trimmed.eq_ignore_ascii_case("images") {
        return Ok(catalog
            .iter()
            .filter(|m| {
                m.primary && m.modality == ModelModality::Image && m.prompt_style != PromptStyle::None
            })
            .cloned()
            .collect());
    }
    if trimmed.eq_ignore_ascii_case("all-video") || trimmed.eq_ignore_ascii_case("videos") {
        return Ok(catalog
            .iter()
            .filter(|m| {
                m.primary && m.modality == ModelModality::Video && m.prompt_style != PromptStyle::None
            })
            .cloned()
            .collect());
    }
    if trimmed.eq_ignore_ascii_case("all-text") || trimmed.eq_ignore_ascii_case("text") {
        return Ok(catalog
            .iter()
            .filter(|m| m.primary && m.modality == ModelModality::Text)
            .cloned()
            .collect());
    }
    if trimmed.eq_ignore_ascii_case("all-utility") || trimmed.eq_ignore_ascii_case("utility") {
        return Ok(catalog
            .iter()
            .filter(|m| m.primary && m.prompt_style == PromptStyle::None)
            .cloned()
            .collect());
    }
    if trimmed.eq_ignore_ascii_case("all-variants") {
        return Ok(catalog.to_vec());
    }
    let mut out = Vec::new();
    for name in trimmed
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let canonical = canonical_model_name(name);
        if let Some(spec) = catalog
            .iter()
            .find(|m| m.name.eq_ignore_ascii_case(name) || m.name == canonical)
        {
            out.push(spec.clone());
        } else {
            let valid: Vec<&str> = catalog.iter().map(|m| m.name.as_str()).collect();
            return Err(EvalError::Config(format!(
                "unknown model `{name}` (valid: {})",
                valid.join(", ")
            )));
        }
    }
    if out.is_empty() {
        return Err(EvalError::Config("no models selected".into()));
    }
    Ok(out)
}
