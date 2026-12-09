//! Flagship DiT / diffusion model architecture trait & registry (`xs-232`).
//!
//! Vertical Slice 1 implements [`flux2::Flux2Model`] completely (double-stream + single-stream
//! blocks, exact `cozytensors` weight keys, 4D RoPE, AdaLN-Zero, per-block `CUgraphExec` specs).
//! The [`DitArchitecture`] trait is shaped so Cozy's remaining flagship models (`minimax-h3`,
//! `qwen-image-2`, `ltx-2.5`, `flux.3-klein`, `sdxl`) plug in directly without changing the
//! core VMM/graph/IPC runtime.

pub mod flux2;

use serde::{Deserialize, Serialize};
use tensorfs::format::Header;

use crate::graph::BlockGraphSpec;
use crate::weights::QuantLane;
use crate::{Error, Result};

/// Flagship model families covered by the `xs-232` zero-Python Rust executor roadmap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ModelFamily {
    Flux2,
    Flux3Klein,
    MinimaxH3,
    QwenImage2,
    Ltx25,
    Sdxl,
}

/// Geometry of a denoising request used to size activations, schedules, and block graphs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DenoiseGeometry {
    pub width: u32,
    pub height: u32,
    /// `1` for image models (`flux-2`, `qwen-image-2`, `sdxl`); frame count for video DiTs.
    pub frames: u32,
    pub batch: u32,
    pub text_tokens: u32,
    /// Extra concatenated reference image tokens (FLUX.2 multi-image edit).
    pub reference_tokens: u32,
}

impl DenoiseGeometry {
    pub fn image_1024() -> Self {
        Self {
            width: 1024,
            height: 1024,
            frames: 1,
            batch: 1,
            text_tokens: 512,
            reference_tokens: 0,
        }
    }

    /// Packed image/video latent token count for a given spatial patch stride (16 for FLUX.2).
    pub fn latent_tokens(&self, patch_px: u32) -> usize {
        let rows = (self.height / patch_px.max(1)) as usize;
        let cols = (self.width / patch_px.max(1)) as usize;
        rows * cols * (self.frames.max(1) as usize)
    }

    pub fn total_sequence_tokens(&self, patch_px: u32) -> usize {
        self.latent_tokens(patch_px)
            + (self.reference_tokens as usize)
            + (self.text_tokens as usize)
    }
}

/// Whether a weight group stays permanently resident or streams per-block via `varena` VMM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockGroupKind {
    /// Small shared heads (embedders, shared modulation, final norm/proj) pinned for the step.
    PinnedShared,
    /// One DiT / transformer / UNet block mapped into its own stable-VA `varena` `Region` and
    /// executed by its own `CUgraphExec` (`graph_block[i]`).
    StreamedBlock,
}

/// Exact expected tensor declaration for checkpoint validation against `cozytensors/1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpectedTensor {
    pub key: String,
    pub shape: Vec<u64>,
    /// Whether quantized lanes (`int8.convrot`, `fp8.rowwise`, `nvfp4`) may encode this tensor.
    pub quantizable: bool,
    /// Optional tensors (e.g., `guidance_embedder` absent on FLUX.2 Klein).
    pub optional: bool,
}

/// Logical grouping of tensors into a `varena` `Region`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockGroupSpec {
    pub name: String,
    pub kind: BlockGroupKind,
    pub tensor_keys: Vec<String>,
}

/// Architecture contract implemented by each flagship model topology plugged into `ember-dit`
/// (from `crates/models/*`, starting with `crates/models/flux-2`).
pub trait DitArchitecture: Send + Sync {
    fn family(&self) -> ModelFamily;
    fn variant_name(&self) -> String;
    /// Primary denoiser component name in `cozytensors` (`"transformer"` for DiTs, `"unet"` for SDXL).
    fn component_name(&self) -> &'static str;
    /// Diffusers / Cozy class names matched during checkpoint detection.
    fn class_names(&self) -> &'static [&'static str];
    /// Every expected tensor key and exact logical shape in `component_name()`.
    fn expected_tensors(&self) -> Vec<ExpectedTensor>;
    /// Partition of tensors into pinned shared regions and streamed per-block `CUgraphExec` units.
    fn block_groups(&self) -> Vec<BlockGroupSpec>;
    /// Estimate peak working activation + attention scratch bytes for `geom`.
    fn estimate_activation_bytes(&self, geom: &DenoiseGeometry) -> u64;
    /// Default flow-matching / rectified-flow timestep schedule for `geom`.
    fn default_schedule(&self, geom: &DenoiseGeometry, steps: usize, turbo: bool) -> Vec<f64>;
    /// Explicit kernel capture graph specification for streamed block `block_index`.
    fn block_graph_spec(
        &self,
        block_index: usize,
        geom: &DenoiseGeometry,
        lane: QuantLane,
    ) -> BlockGraphSpec;
}

/// Detect and instantiate the matching flagship [`DitArchitecture`] from a `cozytensors` header.
pub fn resolve_architecture(header: &Header) -> Result<Box<dyn DitArchitecture>> {
    if let Some(tf) = header.component("transformer") {
        let class = tf.class.name.as_str();
        if class == "Flux2Transformer2DModel" || flux2::looks_like_flux2_component(tf) {
            let model = flux2::Flux2Model::from_component(tf)?;
            return Ok(Box::new(model));
        }
        if matches!(
            class,
            "MiniMaxH3Transformer3DModel"
                | "QwenImage21Transformer2DModel"
                | "LTX2VideoTransformer3DModel"
                | "Flux3Transformer2DModel"
        ) {
            return Err(Error::UnsupportedArchitecture(format!(
                "class {class:?} is planned for Phase 2 of xs-232; Vertical Slice 1 implements Flux2Transformer2DModel"
            )));
        }
    }
    if let Some(unet) = header.component("unet")
        && unet.class.name == "UNet2DConditionModel"
    {
        return Err(Error::UnsupportedArchitecture(
            "UNet2DConditionModel (sdxl) is planned for Phase 2 of xs-232; Vertical Slice 1 implements Flux2Transformer2DModel"
                .into(),
        ));
    }
    Err(Error::UnsupportedArchitecture(
        "no recognized flagship DiT component found in cozytensors header".into(),
    ))
}
