//! FLUX.3 Image Klein DiT (`Flux3Transformer2DModel` — 359/357 zero-bias tensors, 43 uniform
//! parallel blocks: 5×3 mode blocks + 28 single blocks, F32 AdaLN + gated residual, 4D
//! interleaved `NdRope`, `Sampler` Euler flow-matching + `flow_map`, unified `AutoencoderKLFlux2`,
//! and native `qwen_lm::qwen3_vl`) authored purely on `strassen::prelude::*` `#[entrypoint]`
//! + `req.sample` with ZERO `ModelPlugin` / `ModelSession` boilerplate.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod config;
pub mod entrypoints;
pub mod layout;
pub mod model;

pub use config::{Flux3KleinModel, looks_like_flux3_klein_component};
pub use entrypoints::{GENERATE, GENERATE_TURBO, IMAGE, UPSCALE, package};
