//! Native Strassen LLM family implementations (`cr-445`).
//!
//! Every architecture module in this crate imports ONLY `strassen::prelude::*` (plus `serde` for
//! typed `SlotConfig`) and exports a pure linked [`strassen::prelude::Lm`] with zero `Engine`,
//! `varena`, CUDA, or scheduler dependencies.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

pub mod qwen3;
pub mod qwen3_5;
pub mod qwen3_vl;
pub mod qwen4;
