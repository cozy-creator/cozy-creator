//! Persistent zero-Python Rust `executor-api` GPU worker (`crates/cozy-runtime`,
//! package & binary `cozy-runtime`).
//!
//! Architecture boundary (Owner decision 2026-12-07):
//! - `crates/strassen` is the pure-Rust `libtorch`-replacement library (tensors, ops, per-SM
//!   sidecar CUDA kernels, `cuGraph`, NCCL Ulysses, `strassen::weights`, `strassen::alloc`).
//! - `crates/models/*` (`flux-2`, `flux-3-klein`, `minimax-h3`, `ltx-2-5`, `qwen-image-2`,
//!   `krea-2`, `moss-image`, `relayvsr`, `sdxl`, `upscale-dat2`, `birefnet`) depend only on
//!   `strassen`.
//! - `crates/cozy-runtime` is the thin persistent `executor-api` worker process that wires
//!   `executor-api`, `strassen`, and all Tier-1 + Tier-2 model crates together for Engine serving.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod anima_app;
pub mod birefnet_app;
pub mod dispatch;
pub mod fibo2_app;
pub mod flux2_app;
pub mod flux3_klein_app;
pub mod hidream_o1_app;
pub mod hunyuan_image_3_app;
pub mod hy_nomas_app;
pub mod ideogram_4_6_app;
pub mod kandinsky_6_app;
pub mod krea2_app;
pub mod llm_client;
pub mod ltx25_app;
pub mod media_io;
pub mod minimax_h3_app;
pub mod minimax_h3_image_app;
pub mod moss_image_app;
pub mod orbit_app;
pub mod p_h3_image_app;
pub mod quantize;
pub mod qwen_image_2_app;
pub mod relayvsr_app;
pub mod sdxl_app;
pub mod server;
pub mod upscale_dat2_app;
pub mod warm_cache;
pub mod wasm_host;
