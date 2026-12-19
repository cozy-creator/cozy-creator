//! Typed model outputs and artifact metadata returned by Cozy Strassen plugins.

use serde::{Deserialize, Serialize};

use crate::types::ImageFormat;

/// High-level output modality advertised by an [`crate::EntrypointSpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputKind {
    Image,
    Video,
    Audio,
    Text,
    Multi,
}

impl OutputKind {
    /// Canonical lowercase wire name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Video => "video",
            Self::Audio => "audio",
            Self::Text => "text",
            Self::Multi => "multi",
        }
    }
}

/// Generated image artifact metadata.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImageArtifact {
    pub id: String,
    pub format: ImageFormat,
    pub width: u32,
    pub height: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    pub byte_len: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

/// Generated video artifact metadata.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VideoArtifact {
    pub id: String,
    pub media_type: String,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub frame_count: u32,
    pub has_audio: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    pub byte_len: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

/// Generated audio artifact metadata.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioArtifact {
    pub id: String,
    pub media_type: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub duration_s: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    pub byte_len: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

/// Generated text artifact metadata.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TextArtifact {
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_tokens: Option<u32>,
}

/// Single output artifact inside a [`ModelOutput::Multi`] collection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum OutputArtifact {
    Image(ImageArtifact),
    Video(VideoArtifact),
    Audio(AudioArtifact),
    Text(TextArtifact),
}

impl OutputArtifact {
    /// The modality of this single artifact.
    pub const fn kind(&self) -> OutputKind {
        match self {
            Self::Image(_) => OutputKind::Image,
            Self::Video(_) => OutputKind::Video,
            Self::Audio(_) => OutputKind::Audio,
            Self::Text(_) => OutputKind::Text,
        }
    }
}

/// Canonical typed output returned by a Cozy model entrypoint.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ModelOutput {
    Image(ImageArtifact),
    Video(VideoArtifact),
    Audio(AudioArtifact),
    Text(TextArtifact),
    Multi { artifacts: Vec<OutputArtifact> },
}

impl ModelOutput {
    /// The top-level output kind of this result.
    pub const fn kind(&self) -> OutputKind {
        match self {
            Self::Image(_) => OutputKind::Image,
            Self::Video(_) => OutputKind::Video,
            Self::Audio(_) => OutputKind::Audio,
            Self::Text(_) => OutputKind::Text,
            Self::Multi { .. } => OutputKind::Multi,
        }
    }
}
