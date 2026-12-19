//! Model-agnostic Strassen v1 developer toolkit (`strassen::toolkit`).
//!
//! Strictly `#![forbid(unsafe_code)]` with ZERO hardcoded Cozy model names:
//! - [`noise`]: Exact PyTorch CPU `MT19937` + Box-Muller `torch.randn` (`Noise::torch_cpu`),
//!   Philox4x32-10 (`Noise::philox`), and explicit legacy SplitMix64 (`Noise::splitmix64`).
//! - [`diffusion`]: Model-agnostic immutable [`diffusion::TimestepSchedule`], unified solvers
//!   (`FlowMatchEuler`, `FlowMatchShift`, `Euler`, `DpmPlusPlus2M`, `UniPc`), compile-time-safe
//!   named [`diffusion::CfgArgs`] + F32/BF16 [`diffusion::cfg_blend_f32_or_bf16`], and exact
//!   F32-preserving [`diffusion::img2img_init`].
//! - [`plan`]: 3-stage model-independent memory planning (`cr-415`): [`plan::DryRunTape`] with
//!   declared [`plan::DynamicBound`]s -> [`plan::DevicePrepPlan`] -> runtime [`plan::StepVerifier`].
//! - [`quant_cache`]: 8-slot inline activation quantization cache (`cr-416`) keyed by full
//!   storage/view/shape/stride/transform/prologue/mutation-epoch identity with alias-aware
//!   invalidation.
//! - [`graph_cache`]: Complete structural [`graph_cache::GraphKey`] and bounded-LRU RAII
//!   [`graph_cache::GraphCache`] (`cr-416`) whose owner handles immediately release slots on drop.
//! - [`residency`]: Shared [`residency::ResidencyPolicy`] / [`residency::StageSlot`], ephemeral
//!   [`residency::StageGuard`], adaptive [`residency::VaeDecodePolicy`], and deterministic
//!   [`residency::AttentionPolicyKey`] (`cr-402`).
//! - [`lora`]: RAII [`lora::LoraOverlayGuard`] / [`lora::LoraStageHelper`] and pure TensorFS
//!   LoRA checkpoint slot resolution (`cr-402`).

#![forbid(unsafe_code)]

pub mod diffusion;
pub mod graph_cache;
pub mod lora;
pub mod noise;
pub mod plan;
pub mod quant_cache;
pub mod residency;
