//! PyTorch-familiar, zero-unsafe neural network layer surface (`strassen::nn`).
//!
//! Strictly `#![forbid(unsafe_code)]`, zero raw pointers, zero `varena` or `cuda_ffi` exposure:
//! - [`Linear`] & [`LinearPrologue`]: unified BF16/FP16/INT8/FP8/SVDQ + fused prologues + LoRAs.
//! - [`Conv2d`], [`Conv3d`], [`Conv1d`], [`ConvTranspose1d`]: cuDNN 9 NHWC/NCHW, overlap tiling,
//!   causal temporal halo cache, quantized `conv8_3d`, and strict-FP32 audio vocoder convs.
//! - [`RMSNorm`], [`LayerNorm`], [`GroupNorm`], [`LayerScale`], [`AdalnTable`].
//! - [`RopeTable`] & [`RopeLayout`]: 1D / N-D multi-axis RoPE with fused QK-RMSNorm + RoPE.
//! - [`Attention`], [`AttnSpec`], [`KvCacheOp`], [`UlyssesMode`]: MHA/GQA/cross-attn/KV-cache +
//!   transparent 1×–8× Ulysses Sequence Parallelism.
//! - Activations, residuals, spatial & layout ops (`silu`, `gelu_tanh`, `swiglu`, `geglu`,
//!   `snake1d`, `gate_residual_in_place`, `add_in_place`, `scale_in_place`,
//!   `upsample_nearest_2d`, `euler_step_in_place`, `cat`, `to_layout`, `to_dtype`, `contiguous`).

#![forbid(unsafe_code)]

pub mod attention;
pub mod conv;
pub mod linear;
pub mod norm;
pub mod ops;
pub mod rope;

#[cfg(test)]
mod tests;

pub use attention::{AttnSpec, Attention, KvCacheOp, UlyssesMode};
pub use conv::{
    CausalConvCache, Conv1d, Conv1dConfig, Conv2d, Conv3d, ConvTranspose1d, ConvTranspose1dConfig,
    PadMode1d, SpatialTileConfig,
};
pub use linear::{Linear, LinearPrologue};
pub use norm::{AdalnTable, GroupNorm, LayerNorm, LayerScale, RMSNorm, RMSNorm2d};
pub use ops::{
    GateMode, add_in_place, affine_modulate, broadcast_channel_add_in_place, cat, causal_pad3d,
    cfg_blend, clamp_in_place, contiguous, copy_into, euler_step_in_place, gate_residual_in_place,
    gate_residual_in_place_with_mode, geglu, gelu_tanh, interpolate_2d_bicubic,
    kaiser_sinc_resample1d, pad_1d_replicate, pixel_shuffle_2d, pixel_unshuffle_2d,
    row_softmax_in_place, scale_in_place, sigmoid_mul, silu, situ, situ_split, snake_beta, snake1d,
    swiglu, swiglu_split, tiled_single_head_sdpa_bf16, to_dtype, to_layout, upsample_nearest_2d,
};
pub use rope::{RopeLayout, RopeTable};
pub use crate::v1::weights::{CausalPad3d, Conv2dConfig, Conv3dConfig};
