//! Standard multi-modal pipeline contract (`strassen::model`).
//!
//! Defines `#[non_exhaustive]` request, reference media, LoRA spec, callback, output, and
//! [`Pipeline`] traits covering every Cozy generation modality (`TextToImage`, `ImageEdit`,
//! `TextToVideo`, `ImageToVideo`, `VideoContinue`, `VideoRetake`, `AudioVideo`, `Upscale`,
//! `Cutout`) so `cozy-runtime` speaks one stable interface across all model crates.

#![forbid(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use serde::{Deserialize, Serialize};

use crate::Result;
use crate::v1::adapter::{AttentionPolicy, LoraFormat, QuantPolicy};
use crate::v1::ctx::{StepCtx, StepTelemetry};
use crate::v1::tensor::Tensor;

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

/// Semantic role of one conditioning / reference media attachment in [`GenerateRequest`].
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

/// One reference media payload attached to a [`GenerateRequest`].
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

/// Unified multi-modal generation request consumed by [`Pipeline::generate`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct GenerateRequest {
    pub task: TaskKind,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub fps: Option<f32>,
    pub steps: usize,
    pub guidance: f32,
    pub seed: u64,
    pub turbo: bool,
    pub prompt: Option<String>,
    pub neg_prompt: Option<String>,
    pub prompt_embeds: Option<Tensor>,
    pub neg_prompt_embeds: Option<Tensor>,
    pub references: Vec<ReferenceMedia>,
    pub loras: Vec<LoraSpec>,
    pub quant_policy: QuantPolicy,
    pub attn_policy: AttentionPolicy,
}

impl GenerateRequest {
    pub fn text_to_image(width: u32, height: u32, steps: usize) -> Self {
        Self {
            task: TaskKind::TextToImage,
            width,
            height,
            frames: 1,
            fps: None,
            steps,
            guidance: 4.0,
            seed: 0,
            turbo: false,
            prompt: None,
            neg_prompt: None,
            prompt_embeds: None,
            neg_prompt_embeds: None,
            references: Vec::new(),
            loras: Vec::new(),
            quant_policy: QuantPolicy::auto(),
            attn_policy: AttentionPolicy::auto(),
        }
    }

    pub fn text_to_video(width: u32, height: u32, frames: u32, fps: f32, steps: usize) -> Self {
        Self {
            task: TaskKind::TextToVideo,
            width,
            height,
            frames,
            fps: Some(fps),
            steps,
            guidance: 4.0,
            seed: 0,
            turbo: false,
            prompt: None,
            neg_prompt: None,
            prompt_embeds: None,
            neg_prompt_embeds: None,
            references: Vec::new(),
            loras: Vec::new(),
            quant_policy: QuantPolicy::auto(),
            attn_policy: AttentionPolicy::auto(),
        }
    }

    pub fn with_task(mut self, task: TaskKind) -> Self {
        self.task = task;
        self
    }

    pub fn with_guidance(mut self, guidance: f32) -> Self {
        self.guidance = guidance;
        self
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn with_turbo(mut self, turbo: bool) -> Self {
        self.turbo = turbo;
        self
    }

    pub fn with_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.prompt = Some(prompt.into());
        self
    }

    pub fn with_neg_prompt(mut self, neg_prompt: impl Into<String>) -> Self {
        self.neg_prompt = Some(neg_prompt.into());
        self
    }

    pub fn with_prompt_embeds(mut self, embeds: Tensor) -> Self {
        self.prompt_embeds = Some(embeds);
        self
    }

    pub fn with_reference(mut self, media: ReferenceMedia) -> Self {
        self.references.push(media);
        self
    }

    pub fn with_lora(mut self, spec: LoraSpec) -> Self {
        self.loras.push(spec);
        self
    }

    pub fn with_quant_policy(mut self, policy: QuantPolicy) -> Self {
        self.quant_policy = policy;
        self
    }

    pub fn with_attn_policy(mut self, policy: AttentionPolicy) -> Self {
        self.attn_policy = policy;
        self
    }
}

/// Progress, preview, and cooperative cancellation hooks passed into [`Pipeline::generate`].
pub trait RunCallbacks: Send {
    fn on_progress(&mut self, step: usize, total_steps: usize, sigma: f64);

    fn on_preview(&mut self, _step: usize, _preview: &Tensor) {}

    fn cancel_token(&self) -> Arc<AtomicBool>;
}

/// Default no-op [`RunCallbacks`] implementation carrying a fresh cancellation token.
#[derive(Debug, Clone)]
pub struct NoopCallbacks {
    cancel: Arc<AtomicBool>,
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
        }
    }

    pub fn with_cancel(cancel: Arc<AtomicBool>) -> Self {
        Self { cancel }
    }
}

impl RunCallbacks for NoopCallbacks {
    fn on_progress(&mut self, _step: usize, _total_steps: usize, _sigma: f64) {}

    fn cancel_token(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }
}

/// Multi-modal generation output returned by [`Pipeline::generate`].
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

/// Standard end-to-end inference pipeline contract implemented by every flagship model crate
/// and consumed by `cozy-runtime`.
pub trait Pipeline: Send {
    /// Canonical model family identifier slug (e.g. `"flux2"`, `"minimax-h3"`, `"sdxl"`).
    fn family(&self) -> &'static str;
    fn variant(&self) -> &str;
    fn supported_tasks(&self) -> &[TaskKind];

    fn supports_task(&self, task: TaskKind) -> bool {
        self.supported_tasks().contains(&task)
    }

    fn generate(
        &mut self,
        req: &GenerateRequest,
        cb: &mut dyn RunCallbacks,
    ) -> Result<GenerateOutput>;
}

/// Composable denoiser component trait (DiT / UNet backbone).
pub trait Denoiser: Send {
    fn denoise_step(
        &mut self,
        ctx: &mut StepCtx,
        latents: &Tensor,
        timestep: f64,
        step_idx: usize,
    ) -> Result<Tensor>;
}

/// Composable VAE encoder component trait (image or video latents).
pub trait VaeEncoder: Send {
    fn encode(&mut self, ctx: &mut StepCtx, media: &Tensor) -> Result<Tensor>;
}

/// Composable VAE decoder component trait (image or video latents).
pub trait VaeDecoder: Send {
    fn decode(&mut self, ctx: &mut StepCtx, latents: &Tensor) -> Result<Tensor>;
}

/// Composable text encoder component trait (e.g. `Qwen3TextEncoder`, `T5`, `CLIP`).
pub trait TextEncoder: Send {
    fn encode_prompt(&mut self, ctx: &mut StepCtx, prompt: &str) -> Result<Tensor>;
}

/// Composable audio vocoder component trait (for `AudioVideo` pipelines such as LTX-2.5).
pub trait AudioVocoder: Send {
    fn decode_audio(&mut self, ctx: &mut StepCtx, audio_latents: &Tensor) -> Result<Tensor>;
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockPipeline;

    impl Pipeline for MockPipeline {
        fn family(&self) -> &'static str {
            "minimax-h3"
        }

        fn variant(&self) -> &str {
            "minimax-h3-mock"
        }

        fn supported_tasks(&self) -> &[TaskKind] {
            &[
                TaskKind::TextToVideo,
                TaskKind::ImageToVideo,
                TaskKind::VideoContinue,
                TaskKind::VideoRetake,
            ]
        }

        fn generate(
            &mut self,
            req: &GenerateRequest,
            cb: &mut dyn RunCallbacks,
        ) -> Result<GenerateOutput> {
            let ctx = StepCtx::new(64 * 1024).with_cancel(cb.cancel_token());
            for step in 0..req.steps {
                ctx.check_cancelled()?;
                let sigma = 1.0 - (step as f64 / req.steps.max(1) as f64);
                cb.on_progress(step, req.steps, sigma);
            }
            let latent = Tensor::from_host_f32(&[0.0; 16], [1, 1, 4, 4])?;
            Ok(GenerateOutput::new(ctx.telemetry()).with_latents(latent))
        }
    }

    #[test]
    fn pipeline_contract_and_multimodal_request_types() {
        let mut pipe = MockPipeline;
        assert_eq!(pipe.family(), "minimax-h3");
        assert!(pipe.supports_task(TaskKind::VideoRetake));
        assert!(!pipe.supports_task(TaskKind::Cutout));

        let req = GenerateRequest::text_to_video(1280, 720, 121, 24.0, 4)
            .with_task(TaskKind::VideoRetake)
            .with_reference(ReferenceMedia::image(
                ReferenceRole::StartFrame,
                vec![1, 2, 3],
                1280,
                720,
            ))
            .with_reference(ReferenceMedia::plate_mask(vec![255; 4], 2, 2))
            .with_reference(ReferenceMedia::image(
                ReferenceRole::Keyframe(48),
                vec![9, 9],
                1280,
                720,
            ))
            .with_lora(
                LoraSpec::new("h3-plate-cinematic", 0.8).with_format_hint(LoraFormat::MiniMaxPlate),
            );
        assert_eq!(req.references.len(), 3);
        assert_eq!(req.loras.len(), 1);

        let mut cb = NoopCallbacks::new();
        let out = pipe.generate(&req, &mut cb).unwrap();
        assert!(out.latents.is_some());
    }
}
