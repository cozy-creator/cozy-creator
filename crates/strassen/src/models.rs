//! Model architecture contract (`DitArchitecture`) and shared geometry/grouping types for
//! Cozy's zero-Python Rust inference stack (`strassen::models`).
//!
//! `crates/strassen` stays 100% model-agnostic (like `libtorch`). Individual flagship topologies
//! (`flux-2`, `minimax-h3`, `ltx-2-5`, `qwen-image-2`, `sdxl`) live in `crates/models/*` and
//! implement [`DitArchitecture`] without introducing any circular dependency into `strassen`.

use serde::{Deserialize, Serialize};

use crate::graph::BlockGraphSpec;
use crate::weights::QuantLane;

/// Flagship model families supported across `crates/models/*` and `cozy-runtime`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ModelFamily {
    Flux2,
    Flux3Klein,
    MinimaxH3,
    MinimaxH3Image,
    #[serde(rename = "p-h3-image")]
    PH3Image,
    QwenImage2,
    Ltx25,
    Sdxl,
    Krea2,
    MossImage,
    #[serde(rename = "fibo-2")]
    Fibo2,
    RelayVsr,
    BiRefNet,
    UpscaleDat2,
    #[serde(rename = "anima")]
    Anima,
    #[serde(rename = "ideogram-4-6")]
    Ideogram46,
    #[serde(rename = "hidream-o1")]
    HiDreamO1,
    #[serde(rename = "kandinsky-6")]
    Kandinsky6,
    #[serde(rename = "hunyuan-image-3")]
    HunyuanImage3,
    #[serde(rename = "hy-nomas")]
    HyNomas,
    #[serde(rename = "face-identity")]
    FaceIdentity,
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
    /// Extra concatenated reference image tokens (multi-image edit).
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

    /// Packed image/video latent token count for a given spatial patch stride (e.g. 16 for FLUX.2).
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

/// Architecture contract implemented by each flagship model crate under `crates/models/*`.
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
