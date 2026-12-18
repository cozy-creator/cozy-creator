//! Shared runtime callback, media reference, and output value types (`strassen::model`).
//!
//! Owner decision (2026-12-16, `cr-362`): `Pipeline`, universal `GenerateRequest`, and unused
//! component traits were deleted in favour of strongly-typed per-model `ModelApp::Request`
//! contracts hosted by `cozy-runtime`.

#![forbid(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use serde::{Deserialize, Serialize};

use crate::v1::adapter::LoraFormat;
use crate::v1::ctx::StepTelemetry;
use crate::v1::tensor::Tensor;
use crate::v1::yield_gate::StepYieldGate;

/// Supported Cozy generation & editing task modalities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum TaskKind {
    TextToImage,
    ImageEdit,
    TextToVideo,
    ImageToVideo,
    VideoContinue,
    VideoRetake,
    AudioVideo,
    Upscale,
    Cutout,
}

/// Semantic role of one conditioning / reference media attachment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", content = "index", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ReferenceRole {
    Style,
    Subject,
    StartFrame,
    EndFrame,
    Keyframe(u32),
    VideoClip,
    AudioClip,
    PlateMask,
    Mask,
    Depth,
    Canny,
}

/// One reference media payload attached to a model generation request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ReferenceMedia {
    pub role: ReferenceRole,
    pub bytes: Vec<u8>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub frames: Option<u32>,
    pub sample_rate_hz: Option<u32>,
    pub weight: f32,
    pub label: Option<String>,
}

impl ReferenceMedia {
    pub fn image(role: ReferenceRole, bytes: Vec<u8>, width: u32, height: u32) -> Self {
        Self {
            role,
            bytes,
            width: Some(width),
            height: Some(height),
            frames: None,
            sample_rate_hz: None,
            weight: 1.0,
            label: None,
        }
    }

    pub fn video(
        role: ReferenceRole,
        bytes: Vec<u8>,
        width: u32,
        height: u32,
        frames: u32,
    ) -> Self {
        Self {
            role,
            bytes,
            width: Some(width),
            height: Some(height),
            frames: Some(frames),
            sample_rate_hz: None,
            weight: 1.0,
            label: None,
        }
    }

    pub fn audio(bytes: Vec<u8>, sample_rate_hz: u32) -> Self {
        Self {
            role: ReferenceRole::AudioClip,
            bytes,
            width: None,
            height: None,
            frames: None,
            sample_rate_hz: Some(sample_rate_hz),
            weight: 1.0,
            label: None,
        }
    }

    pub fn plate_mask(bytes: Vec<u8>, width: u32, height: u32) -> Self {
        Self::image(ReferenceRole::PlateMask, bytes, width, height)
    }

    pub fn with_weight(mut self, weight: f32) -> Self {
        self.weight = weight;
        self
    }

    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }
}

/// Declarative LoRA / plate adapter request specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LoraSpec {
    pub name: String,
    pub path: Option<String>,
    pub strength: f32,
    pub format_hint: Option<LoraFormat>,
}

impl LoraSpec {
    pub fn new(name: impl Into<String>, strength: f32) -> Self {
        Self {
            name: name.into(),
            path: None,
            strength,
            format_hint: None,
        }
    }

    pub fn with_path(mut self, path: impl Into<String>) -> Self {
        self.path = Some(path.into());
        self
    }

    pub fn with_format_hint(mut self, format: LoraFormat) -> Self {
        self.format_hint = Some(format);
        self
    }
}

/// Progress, preview, and cooperative cancellation hooks passed into model inference loops.
///
/// `step` is **1-based** (`1..=total_steps`, i.e., `step_idx + 1` after completing zero-based
/// denoising iteration `step_idx`).
pub trait RunCallbacks: Send {
    fn on_progress(&mut self, step: usize, total_steps: usize, sigma: f64);

    fn on_preview(&mut self, _step: usize, _preview: &Tensor) {}

    fn cancel_token(&self) -> Arc<AtomicBool>;

    /// Optional Tier 2 step-boundary VMM yield gate (`xs-262`). Returns `None` when preemption
    /// is not attached for this invocation (0 ns fast path).
    fn yield_gate(&self) -> Option<Arc<StepYieldGate>> {
        None
    }
}

/// Default no-op [`RunCallbacks`] implementation carrying a fresh cancellation token.
#[derive(Debug, Clone)]
pub struct NoopCallbacks {
    cancel: Arc<AtomicBool>,
    yield_gate: Option<Arc<StepYieldGate>>,
}

impl Default for NoopCallbacks {
    fn default() -> Self {
        Self::new()
    }
}

impl NoopCallbacks {
    pub fn new() -> Self {
        Self {
            cancel: Arc::new(AtomicBool::new(false)),
            yield_gate: None,
        }
    }

    pub fn with_cancel(cancel: Arc<AtomicBool>) -> Self {
        Self {
            cancel,
            yield_gate: None,
        }
    }

    pub fn with_yield_gate(mut self, gate: Arc<StepYieldGate>) -> Self {
        self.yield_gate = Some(gate);
        self
    }
}

impl RunCallbacks for NoopCallbacks {
    fn on_progress(&mut self, _step: usize, _total_steps: usize, _sigma: f64) {}

    fn cancel_token(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }

    fn yield_gate(&self) -> Option<Arc<StepYieldGate>> {
        self.yield_gate.clone()
    }
}

/// Multi-modal generation output returned by typed model inference pipelines.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct GenerateOutput {
    pub images: Vec<Tensor>,
    pub video: Option<Tensor>,
    pub audio: Option<Tensor>,
    pub latents: Option<Tensor>,
    pub telemetry: StepTelemetry,
}

impl GenerateOutput {
    pub fn new(telemetry: StepTelemetry) -> Self {
        Self {
            images: Vec::new(),
            video: None,
            audio: None,
            latents: None,
            telemetry,
        }
    }

    pub fn with_image(mut self, image: Tensor) -> Self {
        self.images.push(image);
        self
    }

    pub fn with_video(mut self, video: Tensor) -> Self {
        self.video = Some(video);
        self
    }

    pub fn with_audio(mut self, audio: Tensor) -> Self {
        self.audio = Some(audio);
        self
    }

    pub fn with_latents(mut self, latents: Tensor) -> Self {
        self.latents = Some(latents);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v1::ctx::StepCtx;

    #[test]
    fn multimodal_reference_media_lora_spec_and_output_contract() {
        let refs = vec![
            ReferenceMedia::image(ReferenceRole::StartFrame, vec![1, 2, 3], 1280, 720),
            ReferenceMedia::plate_mask(vec![255; 4], 2, 2),
            ReferenceMedia::image(ReferenceRole::Keyframe(48), vec![9, 9], 1280, 720),
        ];
        assert_eq!(refs.len(), 3);
        let spec =
            LoraSpec::new("h3-plate-cinematic", 0.8).with_format_hint(LoraFormat::MiniMaxPlate);
        assert_eq!(spec.name, "h3-plate-cinematic");

        let mut cb = NoopCallbacks::new();
        let ctx = StepCtx::new(64 * 1024).with_cancel(cb.cancel_token());
        for step_idx in 0..4 {
            ctx.check_cancelled().unwrap();
            let sigma = 1.0 - (step_idx as f64 / 4.0);
            cb.on_progress(step_idx + 1, 4, sigma);
        }
        let latent = Tensor::from_host_f32(&[0.0; 16], [1, 1, 4, 4]).unwrap();
        let out = GenerateOutput::new(ctx.telemetry()).with_latents(latent);
        assert!(out.latents.is_some());
    }
}
