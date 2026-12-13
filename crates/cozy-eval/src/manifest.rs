//! Typed benchmark manifests, tracks, evaluation lanes, model catalog, and curated suite data.
//!
//! Ships with:
//! - [`default_model_catalog`]: primary Cozy image models (including `hidream-o1`), fast/base and
//!   80 GB class (`hunyuan-image-3`) variants, plus all 6 Cozy video / AV / world / VSR models
//!   (`minimax-h3`, `ltx-2.5`, `kandinsky-6`, `hy-nomas`, `orbit`, `relayvsr`), all verified
//!   against `crates/api/builtins/*.json`.
//! - [`default_benchmark_suite`]: 32 curated image benchmark items spanning Track 1 (`t2i`, 12
//!   items), Track 2 (`ref`, 10 items including diagnostic portrait prompts), and Track 3 (`edit`,
//!   10 items).
//! - [`default_video_benchmark_suite`]: curated video benchmark suite spanning motion physics,
//!   camera motion, human face/hands consistency, text/signage, synchronized AV, I2V/orbit, and
//!   video super-resolution (`video_t2v`, `video_i2v`, `video_av`, `video_vsr`).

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

/// Output media modality produced by a model (`image` -> `.png`, `video` -> `.mp4`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelModality {
    #[default]
    Image,
    Video,
}

impl ModelModality {
    /// Canonical lowercase modality slug (`"image"` or `"video"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Video => "video",
        }
    }

    /// Canonical output file extension (`"png"` or `"mp4"`).
    pub fn output_extension(self) -> &'static str {
        match self {
            Self::Image => "png",
            Self::Video => "mp4",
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
    /// Standard top-level string/prompt field named by `ModelSpec::prompt_field` (`"prompt"` or `"instructions"`).
    #[default]
    Field,
    /// MiniMax-H3 structured timeline (`beats: [{ duration, description }]` + optional `soundscape`).
    Beats,
    /// Model accepts no text prompt field (e.g. `relayvsr/upscale`).
    None,
}

/// How a model's request JSON carries reference media inputs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceStyle {
    /// Calcifer inline `references: [{ name: "ref1", image: "<path>" }]` bound to `<ref1>` in prompts.
    #[default]
    InlineReferences,
    /// Explicit `pictures: [{ name: "ref1", image: "<path>" }]` list (`hunyuan-image-3`).
    Pictures,
    /// Video I2V `first_frame: "<path>"` (and inline `references` when `<ref1>` is referenced in a `Prompt` field).
    FirstFrame,
    /// Video-to-video / VSR `video: "<path>"` input (`relayvsr/upscale`).
    VideoInput,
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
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
    /// Structured reference asset metadata (preferred schema).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<ReferenceAsset>,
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
    /// Optional separate soundscape/audio prompt cue (used by AV models with a `soundscape` field).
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
    /// Short model key used in CLI flags and output folders (e.g. `"flux-3-klein"`).
    pub name: String,
    /// Cozy `cozy run <target>` entrypoint (e.g. `"flux.3-klein/generate_turbo"`).
    pub target: String,
    /// Output media modality (`image` -> `.png`, `video` -> `.mp4`).
    #[serde(default)]
    pub modality: ModelModality,
    /// How the text prompt is encoded into the request payload.
    #[serde(default)]
    pub prompt_style: PromptStyle,
    /// Input JSON field name carrying the prompt (`"prompt"` or `"instructions"`).
    #[serde(default = "default_prompt_field")]
    pub prompt_field: String,
    /// How reference media (`image` / `video`) is encoded into the request payload.
    #[serde(default)]
    pub reference_style: ReferenceStyle,
    /// Whether this model requires an input reference image to run (e.g. `orbit/orbit`).
    #[serde(default)]
    pub requires_reference: bool,
    /// Whether this model produces native synchronized audio (e.g. `minimax-h3`, `ltx-2.5`, `kandinsky-6`).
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
    /// Per-track extra JSON keys (e.g. `keep_unchanged=false` on `ref`, `true` on `edit`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub track_overrides: BTreeMap<EvalTrack, BTreeMap<String, serde_json::Value>>,
    /// Whether Track 3 (`edit`) should also populate img2img `image` + `strength`.
    #[serde(default)]
    pub edit_use_img2img: bool,
    /// Default img2img denoise strength when `edit_use_img2img` is true.
    #[serde(default = "default_edit_strength")]
    pub edit_strength: f32,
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
    /// Whether this model belongs to the 11-model primary Cozy image suite.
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
            edit_use_img2img: false,
            edit_strength: 0.75,
            supports_aspect_ratio: true,
            supports_megapixels: true,
            megapixels_min: None,
            megapixels_max: None,
            primary: true,
            notes: String::new(),
        }
    }

    /// Construct a standard video model spec (`ModelModality::Video`, `.mp4` outputs, no `megapixels`).
    pub fn video(name: impl Into<String>, target: impl Into<String>) -> Self {
        let mut spec = Self::standard(name, target);
        spec.modality = ModelModality::Video;
        spec.reference_style = ReferenceStyle::FirstFrame;
        spec.supports_megapixels = false;
        spec
    }

    /// Canonical output file extension for this model (`"png"` or `"mp4"`).
    pub fn output_extension(&self) -> &'static str {
        self.modality.output_extension()
    }

    /// Whether this model can validly execute `item` given modality and required media inputs.
    pub fn supports_item(&self, item: &EvalItem) -> bool {
        if self.modality != item.track.modality() {
            return false;
        }
        match self.modality {
            ModelModality::Image => true,
            ModelModality::Video => match self.reference_style {
                ReferenceStyle::VideoInput => item.video_path().is_some(),
                _ if self.requires_reference => {
                    item.reference_path().is_some() && item.video_path().is_none()
                }
                _ => item.video_path().is_none(),
            },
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
        // Validate every declared path field (`reference.path`, legacy `input_image`, and
        // `input_video`) even when `sha256` is `None`.
        for raw_path in [
            item.reference.as_ref().and_then(|r| r.path.as_deref()),
            item.input_image.as_deref(),
            item.input_video.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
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

        let Some(expected_sha) = item.reference_sha256() else {
            continue;
        };
        let Some(rel_path) = item.reference_path() else {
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
    }
    Ok(verified)
}

/// Pulls and materializes a TensorHub dataset (`<org>/<name>[@<release|sha256:...>]`) into
/// `<cache>/datasets/<org>/<name>/<snapshot>`, loads `manifest.json` (or `manifest_override` if
/// supplied, falling back to `default_benchmark_suite()`), and verifies all reference paths and
/// `ReferenceAsset.sha256` digests against the materialized files.
pub async fn resolve_hub_dataset_with(
    client: &api::hub::Client,
    cas: &api::hub::datasets::LocalDatasetCas,
    spec: &str,
    manifest_override: Option<&Path>,
) -> Result<(BenchmarkSuite, PathBuf, api::hub::datasets::PullResult)> {
    let dataset_ref = api::hub::datasets::DatasetRef::parse(spec).map_err(|e| {
        EvalError::Config(format!("invalid --dataset `{spec}`: {e}"))
    })?;
    let pulled = api::hub::datasets::pull_dataset(
        client,
        cas,
        &dataset_ref,
        None,
        &api::hub::datasets::PullOptions::default(),
    )
    .await
    .map_err(|e| EvalError::Manifest(format!("failed to pull dataset `{spec}`: {e}")))?;

    let mat_dir = pulled.materialized_dir.clone();
    let (suite, allow_absolute_paths) = match manifest_override {
        Some(path) => (BenchmarkSuite::load_from_path(path)?, true),
        None => {
            let bundled = mat_dir.join("manifest.json");
            if bundled.is_file() {
                (BenchmarkSuite::load_from_path(&bundled)?, false)
            } else {
                (default_benchmark_suite(), false)
            }
        }
    };
    verify_suite_references_inner(&suite, &mat_dir, allow_absolute_paths)?;
    Ok((suite, mat_dir, pulled))
}

/// Synchronous CLI entrypoint wrapping [`resolve_hub_dataset_with`] using Cozy's loaded Hub
/// configuration, credentials (anonymous fallback for public datasets), and default local CAS.
pub fn resolve_hub_dataset(
    spec: &str,
    manifest_override: Option<&Path>,
) -> Result<(BenchmarkSuite, PathBuf, api::hub::datasets::PullResult)> {
    let loaded = api::config::load()
        .map_err(|e| EvalError::Config(format!("failed to load cozy config: {e}")))?;
    loaded
        .config
        .declare_local()
        .map_err(|e| EvalError::Config(format!("failed to declare local origins: {e}")))?;
    let hub = &loaded.config.hub_url;
    let http = api::hub::http(None)
        .map_err(|e| EvalError::Config(format!("failed to initialize Hub HTTP client: {e}")))?;
    let bulk_http = api::hub::bulk_http(None)
        .map_err(|e| EvalError::Config(format!("failed to initialize Hub bulk HTTP client: {e}")))?;
    let client = match api::hub::Client::signed_in(hub, &loaded.home, http.clone(), || {
        loaded.config.login(hub)
    }) {
        Ok(signed) => signed,
        Err(_) => api::hub::Client::connect(hub, http, api::hub::Credential::Anonymous),
    }
    .with_bulk_http(bulk_http);
    let cas = api::hub::datasets::LocalDatasetCas::default_cache();
    let rt = tokio::runtime::Runtime::new()
        .map_err(|e| EvalError::Config(format!("failed to create async runtime: {e}")))?;
    rt.block_on(resolve_hub_dataset_with(
        &client,
        &cas,
        spec,
        manifest_override,
    ))
}

/// Canonical catalog of Cozy image models (12 primary + turbo/base & 80 GB class variants) and
/// all 6 Cozy video / AV / world / VSR models, verified against `crates/api/builtins/*.json`.
pub fn default_model_catalog() -> Vec<ModelSpec> {
    let mut qwen_tracks = BTreeMap::new();
    qwen_tracks.insert(
        EvalTrack::ReferenceIdentity,
        BTreeMap::from([("keep_unchanged".to_owned(), serde_json::json!(false))]),
    );
    qwen_tracks.insert(
        EvalTrack::ImageEdit,
        BTreeMap::from([("keep_unchanged".to_owned(), serde_json::json!(true))]),
    );

    let mut qwen = ModelSpec::standard("qwen-image-2", "qwen-image-2/generate");
    qwen.track_overrides = qwen_tracks.clone();
    qwen.megapixels_min = Some(1.0);
    qwen.megapixels_max = Some(4.0);
    qwen.notes = "Qwen-Image-2.1 40-step base; megapixels in {1,2,4}".to_owned();

    let mut flux3 = ModelSpec::standard("flux-3-klein", "flux.3-klein/generate_turbo");
    flux3.notes = "FLUX.3 Klein 16-step distilled (canvas default)".to_owned();

    let mut flux2 = ModelSpec::standard("flux-2-klein-4b", "flux-2/generate").with_model_override(
        "model",
        "black-forest-labs/flux-2-klein-4b@0.1.0",
    );
    flux2.notes = "FLUX.2 Klein 4B via explicit --model override on flux-2/generate".to_owned();

    let mut fibo2 = ModelSpec::standard("fibo-2", "fibo-2/generate");
    fibo2.notes = "Fibo 2.0 Dev 50-step CFG 5".to_owned();

    let mut ph3 = ModelSpec::standard("p-h3-image", "p-h3-image/generate");
    ph3.prompt_field = "instructions".to_owned();
    ph3.megapixels_min = Some(1.0);
    ph3.megapixels_max = Some(16.0);
    ph3.notes = "P-H3-Image 8-step; uses `instructions` field".to_owned();

    let mut minimax = ModelSpec::standard("minimax-h3-image", "minimax-h3-image/generate");
    minimax.prompt_field = "instructions".to_owned();
    minimax.megapixels_min = Some(4.0);
    minimax.megapixels_max = Some(20.0);
    minimax.notes = "MiniMax-H3-Image 6-step; uses `instructions`, megapixels in [4, 20]".to_owned();

    let mut moss = ModelSpec::standard("moss-image", "moss-image/generate");
    moss.notes = "MOSS-Image; auto-loads chinoll/moss-image-edit LoRA when <ref1> is referenced"
        .to_owned();

    let mut krea2 = ModelSpec::standard("krea-2", "krea-2/generate");
    krea2.notes = "Krea 2 Raw 52-step; auto-loads conradlocke/identity-edit when <ref1> is used"
        .to_owned();

    let mut sdxl = ModelSpec::standard("sdxl", "sdxl/generate");
    sdxl.edit_use_img2img = true;
    sdxl.edit_strength = 0.75;
    sdxl.notes = "SDXL 1.0; Track 2 uses IP-Adapter+FaceID, Track 3 adds img2img image+strength"
        .to_owned();

    let mut ideogram = ModelSpec::standard("ideogram-4-6", "ideogram-4-6/generate");
    ideogram.supports_megapixels = false;
    ideogram.notes = "Ideogram 4.6 dev 12-step CFG-free with Snapback; no megapixels".to_owned();

    let mut anima = ModelSpec::standard("anima", "anima/generate");
    anima.edit_use_img2img = true;
    anima.edit_strength = 0.75;
    anima.notes = "Anima 1.0; Track 2 uses SigLIP2+IP-Adapter, Track 3 adds img2img image+strength"
        .to_owned();

    let mut hidream = ModelSpec::standard("hidream-o1", "hidream-o1/generate");
    hidream.notes =
        "HiDream-O1-Image 50-step UniPC CFG 5.0; inline `<ref1>` via `references`".to_owned();

    // Image variant & 80 GB class aliases (primary = false)
    let mut hidream_turbo = ModelSpec::standard("hidream-o1-turbo", "hidream-o1/generate_turbo");
    hidream_turbo.primary = false;
    hidream_turbo.notes =
        "HiDream-O1-Image-Dev 28-step distilled CFG-free; inline `<ref1>` via `references`"
            .to_owned();

    let mut hunyuan3 = ModelSpec::standard("hunyuan-image-3", "hunyuan-image-3/generate_turbo");
    hunyuan3.primary = false;
    hunyuan3.reference_style = ReferenceStyle::Pictures;
    hunyuan3.supports_megapixels = false;
    hunyuan3.notes = "HunyuanImage 3.0 Instruct-Distil 8-step (80 GB class, non-default); uses `pictures`, no megapixels"
        .to_owned();

    let mut hunyuan3_base = ModelSpec::standard("hunyuan-image-3-base", "hunyuan-image-3/generate");
    hunyuan3_base.primary = false;
    hunyuan3_base.reference_style = ReferenceStyle::Pictures;
    hunyuan3_base.supports_megapixels = false;
    hunyuan3_base.notes = "HunyuanImage 3.0 Instruct 50-step CFG 2.5 (80 GB class, non-default); uses `pictures`, no megapixels"
        .to_owned();

    let mut qwen_turbo = ModelSpec::standard("qwen-image-2-turbo", "qwen-image-2/generate_turbo");
    qwen_turbo.primary = false;
    qwen_turbo.track_overrides = qwen_tracks;
    qwen_turbo.megapixels_min = Some(1.0);
    qwen_turbo.megapixels_max = Some(4.0);
    qwen_turbo.notes = "Qwen-Image-2.1 4-step Fun Acc Turbo".to_owned();

    let mut flux3_base = ModelSpec::standard("flux-3-klein-base", "flux.3-klein/generate");
    flux3_base.primary = false;
    flux3_base.notes = "FLUX.3 Klein 50-step Base with CFG 4".to_owned();

    let mut flux2_9b = ModelSpec::standard("flux-2-klein-9b", "flux-2/generate")
        .with_model_override("model", "black-forest-labs/flux-2-klein-9b@0.1.0");
    flux2_9b.primary = false;
    flux2_9b.notes = "FLUX.2 Klein 9B".to_owned();

    let mut fibo2_turbo = ModelSpec::standard("fibo-2-turbo", "fibo-2/generate_turbo");
    fibo2_turbo.primary = false;
    fibo2_turbo.notes = "Fibo 2.0 Edit Turbo 4-step".to_owned();

    let mut krea2_turbo = ModelSpec::standard("krea-2-turbo", "krea-2/generate_turbo");
    krea2_turbo.primary = false;
    krea2_turbo.notes = "Krea 2 Turbo 8-step".to_owned();

    // Primary Video / AV / World / VSR models (primary = true, modality = Video)
    let mut minimax_h3 = ModelSpec::video("minimax-h3", "minimax-h3/generate");
    minimax_h3.prompt_style = PromptStyle::Beats;
    minimax_h3.prompt_field = "beats".to_owned();
    minimax_h3.reference_style = ReferenceStyle::FirstFrame;
    minimax_h3.supports_audio = true;
    minimax_h3.default_duration_s = Some(5);
    minimax_h3
        .extra_inputs
        .insert("turbo".to_owned(), serde_json::json!(true));
    minimax_h3.notes =
        "MiniMax-H3 native AV video generator; uses `beats` timeline + optional `soundscape` & `first_frame`"
            .to_owned();

    let mut ltx25 = ModelSpec::video("ltx-2.5", "ltx-2.5/generate");
    ltx25.supports_audio = true;
    ltx25.supports_duration_s = true;
    ltx25.default_duration_s = Some(5);
    ltx25
        .extra_inputs
        .insert("audio".to_owned(), serde_json::json!(true));
    ltx25.notes = "LTX-2.5 Distilled two-stage 1080p AV video generator; T2V + `first_frame` I2V"
        .to_owned();

    let mut kandinsky6 = ModelSpec::video("kandinsky-6", "kandinsky-6/generate");
    kandinsky6.supports_audio = true;
    kandinsky6.supports_duration_s = true;
    kandinsky6.default_duration_s = Some(5);
    kandinsky6
        .extra_inputs
        .insert("audio".to_owned(), serde_json::json!(true));
    kandinsky6.notes =
        "Kandinsky 6.0 native 44.1 kHz AV video generator; T2V + `first_frame` I2V".to_owned();

    let mut hy_nomas = ModelSpec::video("hy-nomas", "hy-nomas/generate");
    hy_nomas.supports_aspect_ratio = false;
    hy_nomas.supports_duration_s = true;
    hy_nomas.default_duration_s = Some(5);
    hy_nomas.notes =
        "Hy-Nomas 8.55B 8-step 720p 24fps interactive world model; T2V + `first_frame` I2V"
            .to_owned();

    let mut orbit = ModelSpec::video("orbit", "orbit/orbit");
    orbit.prompt_field = "instructions".to_owned();
    orbit.reference_style = ReferenceStyle::InlineReferences;
    orbit.requires_reference = true;
    orbit.supports_aspect_ratio = false;
    orbit.notes = "ORB360 360-degree clockwise camera orbit video from `<ref1>` picture".to_owned();

    let mut relayvsr = ModelSpec::video("relayvsr", "relayvsr/upscale");
    relayvsr.prompt_style = PromptStyle::None;
    relayvsr.prompt_field = String::new();
    relayvsr.reference_style = ReferenceStyle::VideoInput;
    relayvsr.requires_reference = true;
    relayvsr
        .extra_inputs
        .insert("resolution".to_owned(), serde_json::json!("1080p"));
    relayvsr.notes =
        "RelayVSR 4x video super-resolution upscaler; takes `video` MP4 input".to_owned();

    vec![
        qwen,
        flux3,
        flux2,
        fibo2,
        ph3,
        minimax,
        moss,
        krea2,
        sdxl,
        ideogram,
        anima,
        hidream,
        minimax_h3,
        ltx25,
        kandinsky6,
        hy_nomas,
        orbit,
        relayvsr,
        hidream_turbo,
        hunyuan3,
        hunyuan3_base,
        qwen_turbo,
        flux3_base,
        flux2_9b,
        fibo2_turbo,
        krea2_turbo,
    ]
}

/// Names of all primary Cozy models (image + video) in canonical catalog order.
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

/// Names of primary Cozy video / AV / world / VSR models in canonical catalog order.
pub fn primary_video_model_names() -> Vec<String> {
    default_model_catalog()
        .into_iter()
        .filter(|m| m.primary && m.modality == ModelModality::Video)
        .map(|m| m.name)
        .collect()
}

/// Resolve a comma-separated model selector (`"all"`, `"all-image"`, `"all-video"`,
/// `"all-variants"`, or `"m1,m2,..."`) against a model catalog.
pub fn resolve_models(selector: &str, catalog: &[ModelSpec]) -> Result<Vec<ModelSpec>> {
    let trimmed = selector.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") {
        return Ok(catalog.iter().filter(|m| m.primary).cloned().collect());
    }
    if trimmed.eq_ignore_ascii_case("all-image") || trimmed.eq_ignore_ascii_case("images") {
        return Ok(catalog
            .iter()
            .filter(|m| m.primary && m.modality == ModelModality::Image)
            .cloned()
            .collect());
    }
    if trimmed.eq_ignore_ascii_case("all-video") || trimmed.eq_ignore_ascii_case("videos") {
        return Ok(catalog
            .iter()
            .filter(|m| m.primary && m.modality == ModelModality::Video)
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
        if let Some(spec) = catalog.iter().find(|m| m.name == name) {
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

#[allow(clippy::too_many_arguments)]
fn make_t2i(
    id: &str,
    category: &str,
    source_dataset: &str,
    source_id: &str,
    prompt: &str,
    aspect_ratio: &str,
    is_human: bool,
    checks: &[&str],
) -> EvalItem {
    EvalItem {
        id: id.to_owned(),
        track: EvalTrack::TextToImage,
        category: category.to_owned(),
        prompt: prompt.to_owned(),
        prompt_plain: prompt.to_owned(),
        reference: None,
        input_image: None,
        input_video: None,
        aspect_ratio: Some(aspect_ratio.to_owned()),
        duration_s: None,
        expect_audio: false,
        audio_prompt: None,
        seed: None,
        is_human,
        expect_scene_change: false,
        diagnostic_priority: false,
        expected_checks: checks.iter().map(|s| (*s).to_owned()).collect(),
        dpg_questions: Vec::new(),
        vqa_questions: Vec::new(),
        expected_text: Vec::new(),
        geneval_constraints: Vec::new(),
        source_dataset: source_dataset.to_owned(),
        source_id: source_id.to_owned(),
    }
}

#[allow(clippy::too_many_arguments)]
fn make_paired(
    id: &str,
    track: EvalTrack,
    category: &str,
    source_dataset: &str,
    source_id: &str,
    prompt: &str,
    prompt_plain: &str,
    rel_img: &str,
    aspect_ratio: &str,
    is_human: bool,
    expect_scene_change: bool,
    diagnostic_priority: bool,
    checks: &[&str],
) -> EvalItem {
    EvalItem {
        id: id.to_owned(),
        track,
        category: category.to_owned(),
        prompt: prompt.to_owned(),
        prompt_plain: prompt_plain.to_owned(),
        reference: Some(ReferenceAsset {
            path: Some(rel_img.to_owned()),
            url: None,
            sha256: None,
            width: None,
            height: None,
        }),
        input_image: Some(rel_img.to_owned()),
        input_video: None,
        aspect_ratio: Some(aspect_ratio.to_owned()),
        duration_s: None,
        expect_audio: false,
        audio_prompt: None,
        seed: None,
        is_human,
        expect_scene_change,
        diagnostic_priority,
        expected_checks: checks.iter().map(|s| (*s).to_owned()).collect(),
        dpg_questions: Vec::new(),
        vqa_questions: Vec::new(),
        expected_text: Vec::new(),
        geneval_constraints: Vec::new(),
        source_dataset: source_dataset.to_owned(),
        source_id: source_id.to_owned(),
    }
}

/// Built-in 32-item Cozy Image Quality Benchmark v1 suite (12 T2I + 10 Ref-ID + 10 Image Edit).
pub fn default_benchmark_suite() -> BenchmarkSuite {
    let items = vec![
        // --- Track 1: Text-to-Image (12 items) ---
        make_t2i(
            "t2i_01_counting_boxes",
            "counting",
            "shi-labs/DPG-Bench",
            "partiprompts86",
            "A sizable blue box with a smooth, matte finish sits prominently in the center of the room. Atop its surface rest three small, vibrant yellow boxes, each with a glossy texture and sharp, clean edges. The blue box's substantial size dwarfs the trio of yellow boxes, creating a striking contrast in both color and scale.",
            "1:1",
            false,
            &["1 large matte blue box", "3 small glossy yellow boxes on top"],
        ),
        make_t2i(
            "t2i_02_counting_violins",
            "counting_spatial",
            "shi-labs/DPG-Bench",
            "partiprompts278",
            "Two violins with rich, brown varnish are standing upright, their necks leaning against a light-colored wooden chair. The bows are placed carefully on the ground in front of them, with the horsehair facing upwards. The instruments cast soft shadows on the polished floor, hinting at the natural light entering the room.",
            "1:1",
            false,
            &["exactly 2 violins leaning on chair", "bows on floor in front"],
        ),
        make_t2i(
            "t2i_03_spatial_flag",
            "spatial_order",
            "shi-labs/DPG-Bench",
            "partiprompts81",
            "a flag with three distinct vertical stripes prominently displayed against a clear sky. The leftmost stripe is a deep blue, the middle is a crisp white, and the rightmost stripe is a vibrant red. The flag is attached to a silver pole that is mounted on a grey building, fluttering gently in the breeze.",
            "1:1",
            false,
            &["vertical blue-white-red left-to-right order", "silver pole on grey building"],
        ),
        make_t2i(
            "t2i_04_spatial_cocktail",
            "spatial_photoreal",
            "shi-labs/DPG-Bench",
            "partiprompts53",
            "A tall glass filled with a vibrant red Bloody Mary cocktail, garnished with a green celery stick and a skewered olive. The glass is beaded with condensation and sits on a small white plate beside a folded white napkin. The cocktail is placed on a dark wooden bar counter, illuminated by warm overhead lighting.",
            "1:1",
            false,
            &["red cocktail with celery and olive", "white plate beside folded white napkin"],
        ),
        make_t2i(
            "t2i_05_attr_piano",
            "attribute_binding",
            "shi-labs/DPG-Bench",
            "partiprompts261",
            "A sleek black grand piano sits majestically in the center of the room, its polished surface reflecting the overhead lights. Adjacent to it is a white bench with curved legs, positioned perfectly for a pianist to sit and play. The piano's open lid reveals the intricate strings and hammers inside, ready to produce melodious sounds.",
            "1:1",
            false,
            &["black grand piano with open lid", "white bench adjacent"],
        ),
        make_t2i(
            "t2i_06_attr_sign",
            "attribute_concept",
            "shi-labs/DPG-Bench",
            "partiprompts286",
            "A bright yellow, diamond-shaped traffic sign stands out with a black silhouette of a wooly mammoth prominently displayed in its center. The sign's edges are slightly worn, indicating it has withstood the elements over time. It is mounted on a metal pole beside a road that meanders through a grassy area with a few scattered trees.",
            "1:1",
            false,
            &["yellow diamond traffic sign", "black wooly mammoth silhouette"],
        ),
        make_t2i(
            "t2i_07_complex_invisible",
            "complex_multiclause",
            "shi-labs/DPG-Bench",
            "partiprompts97",
            "An empty space where an invisible man would be, with a pair of horn-rimmed glasses seemingly floating in mid-air, and a pearl bead necklace draped in the space below them. In the space where his hands would be, a smartphone is held, as if being operated by the unseen figure. Around this curious scene, the room appears ordinary, with a couch and a coffee table nearby, upon which rests a scattering of magazines and a remote control.",
            "1:1",
            false,
            &["floating horn-rimmed glasses", "pearl necklace and floating smartphone", "no visible person"],
        ),
        make_t2i(
            "t2i_08_stylized_raccoon",
            "stylized_painting",
            "shi-labs/DPG-Bench",
            "partiprompts161",
            "a detailed oil painting that captures the essence of an elderly raccoon adorned with a distinguished black top hat. The raccoon's fur is depicted with textured, swirling strokes reminiscent of Van Gogh's signature style, and it clutches a bright red apple in its paws. The background swirls with vibrant colors, giving the impression of movement around the still figure of the raccoon.",
            "1:1",
            false,
            &["elderly raccoon in black top hat", "bright red apple in paws", "Van Gogh swirling oil strokes"],
        ),
        make_t2i(
            "t2i_09_text_unicorn_poster",
            "text_rendering",
            "OneIG-Bench/OneIG-Bench",
            "Text_Rendering/041",
            "Generate a poster titled \"Enchantment of the Unicorn Forest\", featuring a girl wielding a glowing wand as a unicorn emerges amid ancient forest mist.",
            "3:4",
            false,
            &["exact title text 'Enchantment of the Unicorn Forest'", "girl with glowing wand and unicorn"],
        ),
        make_t2i(
            "t2i_10_text_food_carnival",
            "text_rendering",
            "OneIG-Bench/OneIG-Bench",
            "Text_Rendering/042",
            "Create a poster with the words \"Food Carnival: Skewer Street Feast\", depicting a cheerful vendor grilling skewers along a vibrant food street.",
            "3:4",
            false,
            &["exact title text 'Food Carnival: Skewer Street Feast'", "vendor grilling skewers"],
        ),
        make_t2i(
            "t2i_11_photoreal_bamboo_portrait",
            "photoreal_portrait",
            "OneIG-Bench/OneIG-Bench",
            "Portrait/004",
            "A young man draped in a robe wanders through a serene and lush bamboo forest, captured in a style that reflects the essence of real individuals and environments.",
            "3:4",
            true,
            &["photoreal young man in robe", "lush bamboo forest"],
        ),
        make_t2i(
            "t2i_12_anime_stylized_girl",
            "anime_stylized",
            "OneIG-Bench/OneIG-Bench",
            "Anime_Stylization/012",
            "Anime, 1girl, solo, wide shot, looking at viewer, outstretched arms, closed eyes, hair between eyes, colored eyelashes, blue hair, long hair, sidelocks, white dress, two-tone blue and white veil, blue nails, black flower, sandals",
            "1:1",
            true,
            &["anime style blue long hair", "closed eyes outstretched arms", "white dress with blue/white veil"],
        ),
        // --- Track 2: Reference / Character Identity (10 items) ---
        make_paired(
            "ref_01_human_woman_desert_sword",
            EvalTrack::ReferenceIdentity,
            "human_scene_action_paul_diag",
            "yuangpeng/dreambench_plus",
            "data/images/live_subject/human/19.jpg",
            "Keep the exact facial identity, red hair, and likeness of <ref1>. A cinematic sunlit photograph of <ref1> standing in a vast golden desert dune landscape at golden hour, wearing weathered desert traveler attire and holding an ornate steel sword.",
            "A cinematic sunlit photograph of the same woman from the reference image standing in a vast golden desert dune landscape at golden hour, wearing weathered desert traveler attire and holding an ornate steel sword.",
            "images/ref/ref_01_human_woman_desert_sword.png",
            "3:4",
            true,
            true,
            true,
            &["preserves red-haired woman identity", "golden desert dunes scene", "holding ornate steel sword"],
        ),
        make_paired(
            "ref_02_human_woman_charsheet",
            EvalTrack::ReferenceIdentity,
            "human_character_sheet_paul_diag",
            "yuangpeng/dreambench_plus",
            "data/images/live_subject/human/15.jpg",
            "Full-body neutral standing character sheet of <ref1> facing straight forward with arms relaxed at sides, wearing casual everyday clothes, centered against a clean solid blank white studio background, preserving exact facial identity, glasses, braided hair, and likeness.",
            "Full-body neutral standing character sheet of the same woman from the reference image facing straight forward with arms relaxed at sides, centered against a clean solid blank white studio background.",
            "images/ref/ref_02_human_woman_charsheet.png",
            "3:4",
            true,
            true,
            true,
            &["full-body neutral front-facing pose", "solid blank white studio background", "preserves glasses and braided hair"],
        ),
        make_paired(
            "ref_03_human_man_coffeeshop",
            EvalTrack::ReferenceIdentity,
            "human_recontext",
            "yuangpeng/dreambench_plus",
            "data/images/live_subject/human/10.jpg",
            "A candid natural-light photograph of <ref1> reading a newspaper at a wooden table inside a cozy coffee shop, preserving the exact facial identity, beard, and hair of <ref1>.",
            "A photograph of the same man from the reference image reading a newspaper in a cozy coffee shop.",
            "images/ref/ref_03_human_man_coffeeshop.png",
            "4:3",
            true,
            true,
            false,
            &["preserves bearded man identity", "reading newspaper in coffee shop"],
        ),
        make_paired(
            "ref_04_human_man_campfire_guitar",
            EvalTrack::ReferenceIdentity,
            "human_recontext_lighting",
            "yuangpeng/dreambench_plus",
            "data/images/live_subject/human/02.jpg",
            "A cinematic photograph of <ref1> playing an acoustic guitar beside a warm glowing campfire under a starry night sky, preserving the exact facial identity and glasses of <ref1>.",
            "A photograph of the same man from the reference image playing guitar by a campfire at night.",
            "images/ref/ref_04_human_man_campfire_guitar.png",
            "4:3",
            true,
            true,
            false,
            &["preserves man and glasses", "playing guitar beside night campfire"],
        ),
        make_paired(
            "ref_05_human_kb_couple_beach",
            EvalTrack::ReferenceIdentity,
            "multi_human_scene_change",
            "black-forest-labs/kontext-bench",
            "0018_10 (Character Reference)",
            "Keep the exact facial identities of both people and their black dog from <ref1>. A sunlit candid photograph of the couple from <ref1> walking together on a sandy ocean beach with their black dog at golden hour.",
            "a photo of this couple walking on the beach together with the dog",
            "images/ref/ref_05_human_kb_couple_beach.png",
            "3:2",
            true,
            true,
            false,
            &["preserves both people and black dog", "sandy ocean beach at golden hour"],
        ),
        make_paired(
            "ref_06_human_kb_puffer_city",
            EvalTrack::ReferenceIdentity,
            "human_outfit_scene_change",
            "black-forest-labs/kontext-bench",
            "0031_01 (Character Reference)",
            "Keep the exact facial identity of <ref1>. <ref1> is now wearing a white puffer jacket, gold chain, and sunglasses at night in a neon-lit city street, candid photo.",
            "The man is now wearing a white puffer jacket, gold chain, and sunglasses at night in a city, candid photo",
            "images/ref/ref_06_human_kb_puffer_city.png",
            "3:4",
            true,
            true,
            false,
            &["preserves man identity", "white puffer jacket, gold chain, sunglasses", "night neon city"],
        ),
        make_paired(
            "ref_07_animal_kitten_garden",
            EvalTrack::ReferenceIdentity,
            "animal_recontext",
            "yuangpeng/dreambench_plus",
            "data/images/live_subject/animal/00.jpg",
            "A crisp natural photograph of <ref1> chasing a fluttering orange butterfly across a sunlit green backyard garden, keeping the exact markings and appearance of <ref1>.",
            "A photo of the same kitten from the reference image chasing a fluttering butterfly in a sunny garden.",
            "images/ref/ref_07_animal_kitten_garden.png",
            "1:1",
            false,
            true,
            false,
            &["same kitten markings", "chasing orange butterfly in sunny garden"],
        ),
        make_paired(
            "ref_08_animal_stork_lake",
            EvalTrack::ReferenceIdentity,
            "animal_recontext",
            "yuangpeng/dreambench_plus",
            "data/images/live_subject/animal/01.jpg",
            "A wildlife photograph of <ref1> gracefully wading along the shoreline of a misty mountain lake at sunrise, keeping the exact plumage and appearance of <ref1>.",
            "A photo of the same stork from the reference image wading in a serene mountain lake at sunrise.",
            "images/ref/ref_08_animal_stork_lake.png",
            "4:3",
            false,
            true,
            false,
            &["same stork plumage", "misty mountain lake sunrise"],
        ),
        make_paired(
            "ref_09_object_aviator_bear",
            EvalTrack::ReferenceIdentity,
            "object_recontext",
            "yuangpeng/dreambench_plus",
            "data/images/object/13.jpg",
            "A realistic photograph of <ref1> sitting on a mossy wooden park bench surrounded by colorful autumn leaves in golden afternoon sunlight, preserving every detail of <ref1>.",
            "A photograph of the same aviator teddy bear from the reference image sitting on a wooden park bench surrounded by autumn leaves.",
            "images/ref/ref_09_object_aviator_bear.png",
            "4:3",
            false,
            true,
            false,
            &["same aviator teddy bear", "wooden park bench with autumn leaves"],
        ),
        make_paired(
            "ref_10_object_basketball_shoe",
            EvalTrack::ReferenceIdentity,
            "object_recontext",
            "yuangpeng/dreambench_plus",
            "data/images/object/07.jpg",
            "A crisp product photograph of <ref1> resting on a polished wooden basketball gym floor with arena bleachers softly blurred in the background, keeping exact colors and logos of <ref1>.",
            "A photograph of the same basketball shoe from the reference image left on a wooden gym floor.",
            "images/ref/ref_10_object_basketball_shoe.png",
            "4:3",
            false,
            true,
            false,
            &["same basketball shoe colors and logo", "wooden basketball gym floor"],
        ),
        // --- Track 3: Instruction-Based Image Editing (10 items) ---
        make_paired(
            "edit_01_bg_beach_sunset",
            EvalTrack::ImageEdit,
            "background_replace",
            "black-forest-labs/kontext-bench",
            "0031_08 (Instruction Editing - Global)",
            "Edit <ref1>: Change the environment to a beach at sunset",
            "Change the environment to a beach at sunset",
            "images/edit/edit_01_bg_beach_sunset.png",
            "3:4",
            false,
            true,
            false,
            &["subject preserved", "background replaced with sunset beach"],
        ),
        make_paired(
            "edit_02_bg_galaxy",
            EvalTrack::ImageEdit,
            "background_replace",
            "black-forest-labs/kontext-bench",
            "0012_03 (Instruction Editing - Local)",
            "Edit <ref1>: Replace the background with a galaxy in space",
            "Replace the background with a galaxy in space",
            "images/edit/edit_02_bg_galaxy.png",
            "1:1",
            false,
            true,
            false,
            &["foreground subject preserved", "space galaxy background"],
        ),
        make_paired(
            "edit_03_add_tophat",
            EvalTrack::ImageEdit,
            "object_add",
            "black-forest-labs/kontext-bench",
            "0000_01 (Instruction Editing - Local)",
            "Edit <ref1>: give the cat a tophat",
            "give the cat a tophat",
            "images/edit/edit_03_add_tophat.png",
            "3:4",
            false,
            false,
            false,
            &["tophat added on cat head", "rest of image unchanged"],
        ),
        make_paired(
            "edit_04_add_dog_chair",
            EvalTrack::ImageEdit,
            "object_add",
            "black-forest-labs/kontext-bench",
            "0006_03 (Instruction Editing - Local)",
            "Edit <ref1>: add a dog sitting on the chair on the left",
            "add a dog sitting on the chair on the left",
            "images/edit/edit_04_add_dog_chair.png",
            "4:3",
            false,
            false,
            false,
            &["dog added on left chair", "room otherwise preserved"],
        ),
        make_paired(
            "edit_05_remove_person",
            EvalTrack::ImageEdit,
            "object_remove",
            "black-forest-labs/kontext-bench",
            "0003_00 (Instruction Editing - Local)",
            "Edit <ref1>: Remove the man in the brown jacket",
            "Remove the man in the brown jacket",
            "images/edit/edit_05_remove_person.png",
            "3:4",
            true,
            false,
            false,
            &["man in brown jacket cleanly removed", "remaining people preserved"],
        ),
        make_paired(
            "edit_06_remove_house",
            EvalTrack::ImageEdit,
            "object_remove",
            "black-forest-labs/kontext-bench",
            "0004_02 (Instruction Editing - Local)",
            "Edit <ref1>: Remove the house in the background",
            "Remove the house in the background",
            "images/edit/edit_06_remove_house.png",
            "9:16",
            true,
            false,
            false,
            &["background house removed", "foreground subject unchanged"],
        ),
        make_paired(
            "edit_07_outfit_tuxedos",
            EvalTrack::ImageEdit,
            "outfit_change",
            "black-forest-labs/kontext-bench",
            "0076_06 (Instruction Editing - Local)",
            "Edit <ref1>: They are all now wearing tuxedos",
            "They are all now wearing tuxedos",
            "images/edit/edit_07_outfit_tuxedos.png",
            "3:4",
            true,
            false,
            false,
            &["subjects now wear tuxedos", "identities and scene preserved"],
        ),
        make_paired(
            "edit_08_relight_factory_night",
            EvalTrack::ImageEdit,
            "relighting",
            "black-forest-labs/kontext-bench",
            "0033_03 (Instruction Editing - Global)",
            "Edit <ref1>: Show the factory at night, illuminated by lights shining at the factory",
            "Show the factory at night, illuminated by lights shining at the factory",
            "images/edit/edit_08_relight_factory_night.png",
            "3:2",
            false,
            true,
            false,
            &["factory structure preserved", "night lighting with spotlights"],
        ),
        make_paired(
            "edit_09_style_vangogh",
            EvalTrack::ImageEdit,
            "style_transfer",
            "black-forest-labs/kontext-bench",
            "0025_00 (Instruction Editing - Global)",
            "Edit <ref1>: This image in the style of Van Gogh's \"The Starry Night\"",
            "This image in the style of Van Gogh's \"The Starry Night\"",
            "images/edit/edit_09_style_vangogh.png",
            "4:3",
            false,
            true,
            false,
            &["scene composition preserved", "Starry Night swirling painterly style"],
        ),
        make_paired(
            "edit_10_text_sign_edit",
            EvalTrack::ImageEdit,
            "text_edit",
            "black-forest-labs/kontext-bench",
            "0002_02 (Text Editing)",
            "Edit <ref1>: make the black sign text say \"Pick a new direction\"",
            "make the black sign text say \"Pick a new direction\"",
            "images/edit/edit_10_text_sign_edit.png",
            "3:4",
            false,
            false,
            false,
            &["sign text updated to 'Pick a new direction'", "surroundings preserved"],
        ),
    ];

    BenchmarkSuite {
        schema_version: MANIFEST_SCHEMA_VERSION,
        suite_name: "cozy_image_quality_benchmark_v1".to_owned(),
        description: "32 curated items across T2I (DPG-Bench + OneIG-Bench), Reference Identity (DreamBench++ + KontextBench), and Image Editing (KontextBench)".to_owned(),
        sources: vec![
            "OneIG-Bench/OneIG-Bench".to_owned(),
            "black-forest-labs/kontext-bench".to_owned(),
            "shi-labs/DPG-Bench".to_owned(),
            "yuangpeng/dreambench_plus".to_owned(),
        ],
        items,
        models: Vec::new(),
    }
}

#[allow(clippy::too_many_arguments)]
fn make_video(
    id: &str,
    category: &str,
    prompt: &str,
    prompt_plain: &str,
    rel_img: Option<&str>,
    rel_video: Option<&str>,
    aspect_ratio: &str,
    duration_s: u32,
    is_human: bool,
    expect_audio: bool,
    audio_prompt: Option<&str>,
    checks: &[&str],
) -> EvalItem {
    EvalItem {
        id: id.to_owned(),
        track: EvalTrack::VideoGeneration,
        category: category.to_owned(),
        prompt: prompt.to_owned(),
        prompt_plain: prompt_plain.to_owned(),
        reference: rel_img.map(|p| ReferenceAsset {
            path: Some(p.to_owned()),
            url: None,
            sha256: None,
            width: None,
            height: None,
        }),
        input_image: rel_img.map(str::to_owned),
        input_video: rel_video.map(str::to_owned),
        aspect_ratio: Some(aspect_ratio.to_owned()),
        duration_s: Some(duration_s),
        expect_audio,
        audio_prompt: audio_prompt.map(str::to_owned),
        seed: None,
        is_human,
        expect_scene_change: false,
        diagnostic_priority: false,
        expected_checks: checks.iter().map(|s| (*s).to_owned()).collect(),
        dpg_questions: Vec::new(),
        vqa_questions: Vec::new(),
        expected_text: Vec::new(),
        geneval_constraints: Vec::new(),
        source_dataset: "cozy/video-benchmark-v1".to_owned(),
        source_id: id.to_owned(),
    }
}

/// Built-in 10-item Cozy Video Quality Benchmark v1 suite spanning motion physics, camera motion,
/// human face/hands consistency, text/signage, synchronized audio (AV), I2V/orbit, and VSR.
pub fn default_video_benchmark_suite() -> BenchmarkSuite {
    let items = vec![
        make_video(
            "video_t2v_01_motion_physics_pour",
            "video_t2v",
            "A clear glass pitcher slowly pours amber iced tea into a tall crystal glass filled with ice cubes on a sunlit wooden kitchen table, crisp liquid stream, rising bubbles, and light refracting through the glass.",
            "A clear glass pitcher slowly pours amber iced tea into a tall crystal glass filled with ice cubes on a sunlit wooden kitchen table, crisp liquid stream and rising bubbles.",
            None,
            None,
            "16:9",
            5,
            false,
            false,
            None,
            &[
                "continuous pouring liquid physics",
                "ice cubes shift naturally as glass fills",
                "no frozen or flickering frames",
            ],
        ),
        make_video(
            "video_t2v_02_camera_motion_dolly",
            "video_t2v",
            "Smooth slow cinematic dolly-in down a rain-slicked Tokyo side street at twilight, warm paper lanterns swaying gently in the breeze, glowing shop reflections shimmering across wet pavement.",
            "Smooth slow cinematic dolly-in down a rain-slicked Tokyo side street at twilight with swaying paper lanterns and reflections on wet pavement.",
            None,
            None,
            "16:9",
            5,
            false,
            false,
            None,
            &[
                "steady forward dolly camera motion",
                "consistent 3D street geometry and reflections",
                "no warping architecture",
            ],
        ),
        make_video(
            "video_t2v_03_human_face_hands_violin",
            "video_t2v",
            "Close-up cinematic portrait of a young woman playing a polished wooden violin in warm studio key light, expressive natural facial focus, steady left-hand fingering on the neck and smooth right-hand bow strokes across the strings.",
            "Close-up cinematic portrait of a young woman playing a wooden violin in warm studio light with natural facial expression and accurate bowing hands.",
            None,
            None,
            "16:9",
            5,
            true,
            false,
            None,
            &[
                "stable facial identity across full clip",
                "anatomically accurate hands and fingers on bow and neck",
                "realistic violin bow motion",
            ],
        ),
        make_video(
            "video_t2v_04_text_signage_cafe",
            "video_t2v",
            "Steady horizontal tracking shot past a vintage red-brick coffee shop storefront at dusk whose warm glowing neon window sign clearly reads \"OPEN 24 HOURS\" as a pedestrian walks past carrying an umbrella.",
            "Steady horizontal tracking shot past a red-brick coffee shop storefront with a glowing neon sign reading \"OPEN 24 HOURS\" as a pedestrian walks past.",
            None,
            None,
            "16:9",
            5,
            false,
            false,
            None,
            &[
                "legible stable text 'OPEN 24 HOURS' across frames",
                "smooth tracking camera motion",
                "coherent pedestrian walk cycle",
            ],
        ),
        make_video(
            "video_av_01_sync_campfire_guitar",
            "video_av",
            "A musician seated beside a crackling wood campfire in a quiet pine forest clearing at night strums a warm fingerpicked acoustic guitar melody as embers drift upward into the dark sky.",
            "A musician seated beside a crackling wood campfire in a forest clearing at night strums an acoustic guitar as embers drift upward.",
            None,
            None,
            "16:9",
            5,
            true,
            true,
            Some("Warm crackling wood campfire flames, soft night crickets, and crisp fingerpicked acoustic guitar chords."),
            &[
                "synchronized campfire crackle and acoustic guitar audio",
                "flickering firelight illuminating hands and guitar",
                "non-silent non-clipping audio track matching video duration",
            ],
        ),
        make_video(
            "video_av_02_sync_jazz_drummer",
            "video_av",
            "Medium close-up of a jazz drummer in a dimly lit club playing a crisp rhythmic groove on a snare drum and shimmering bronze ride cymbal with wooden drumsticks, dramatic rim lighting.",
            "Medium close-up of a jazz drummer playing snare drum and ride cymbal with wooden drumsticks under moody club lighting.",
            None,
            None,
            "16:9",
            5,
            true,
            true,
            Some("Crisp rhythmic jazz snare drum hits and bright shimmering bronze ride cymbal strikes in a small acoustic club."),
            &[
                "drumstick strikes aligned with audible snare/cymbal transients",
                "stable drummer face and hand anatomy",
                "clean dynamic audio levels without clipping",
            ],
        ),
        make_video(
            "video_av_03_sync_rain_train",
            "video_av",
            "Wide locked-off shot of a silver commuter train gliding smoothly past a rain-soaked rural station platform at dusk while heavy rain sheets off the corrugated metal canopy.",
            "Wide shot of a silver commuter train gliding past a rain-soaked rural station platform at dusk under heavy rain.",
            None,
            None,
            "16:9",
            5,
            false,
            true,
            Some("Steady heavy rainfall pattering on a corrugated metal canopy with rhythmic steel train wheel clatter passing left to right."),
            &[
                "consistent train cars moving smoothly across frame",
                "rain streaks and puddle ripples",
                "synchronized rain and passing train soundscape",
            ],
        ),
        make_video(
            "video_i2v_01_desert_sword_wind",
            "video_i2v",
            "Slow cinematic push-in as warm desert wind sweeps across the sunlit dunes, blowing the red-haired traveler's hair and weathered cloak while she steadies the ornate steel sword.",
            "Slow cinematic push-in on the red-haired desert traveler as wind blows her hair and cloak while she holds the ornate steel sword.",
            Some("images/ref/ref_01_human_woman_desert_sword.png"),
            None,
            "16:9",
            5,
            true,
            false,
            None,
            &[
                "faithful continuation from first_frame identity and attire",
                "natural wind motion in hair and cloak",
                "smooth camera push-in",
            ],
        ),
        make_video(
            "video_i2v_02_orbit_aviator_bear",
            "video_i2v",
            "Smooth 360-degree clockwise orbital camera rotation around <ref1> resting centered on a softly lit neutral studio pedestal, keeping exact object proportions and textures from every angle.",
            "Smooth 360-degree clockwise camera orbit around the aviator teddy bear on a softly lit studio pedestal.",
            Some("images/ref/ref_09_object_aviator_bear.png"),
            None,
            "16:9",
            5,
            false,
            false,
            None,
            &[
                "consistent 3D geometry during camera orbit",
                "preserves aviator goggles, leather jacket, and fur details",
                "smooth loopable motion without popping",
            ],
        ),
        make_video(
            "video_vsr_01_upscale_street",
            "video_vsr",
            "4x video super-resolution restoration preserving natural brick textures, shop lettering, and pedestrian motion without temporal flicker or ringing.",
            "4x video super-resolution sharpening fine architectural brick detail, shop lettering, and pedestrian motion without temporal flicker.",
            None,
            Some("videos/vsr/vsr_01_street_360p.mp4"),
            "16:9",
            5,
            false,
            false,
            None,
            &[
                "sharp high-frequency detail recovery at 1080p",
                "low temporal flicker and high temporal SSIM",
                "no edge halos or checkerboard artifacts",
            ],
        ),
    ];

    BenchmarkSuite {
        schema_version: MANIFEST_SCHEMA_VERSION,
        suite_name: "cozy_video_quality_benchmark_v1".to_owned(),
        description: "10 curated video items covering T2V motion physics, camera motion, human face/hands, text/signage, synchronized AV, I2V/orbit, and VSR".to_owned(),
        sources: vec!["cozy/video-benchmark-v1".to_owned()],
        items,
        models: Vec::new(),
    }
}

/// Combined built-in image (32 items) + video (10 items) benchmark suite (42 items total).
pub fn default_full_benchmark_suite() -> BenchmarkSuite {
    let mut image = default_benchmark_suite();
    let video = default_video_benchmark_suite();
    image.suite_name = "cozy_full_quality_benchmark_v1".to_owned();
    image.description = format!(
        "{} + {}",
        image.description, video.description
    );
    image.sources.extend(video.sources);
    image.items.extend(video.items);
    image
}
