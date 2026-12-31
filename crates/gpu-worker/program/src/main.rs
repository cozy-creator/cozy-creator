//! `gpu-worker` persistent `executor-api` GPU worker binary (`xs-232`, `xs-235`).
//!
//! Usage:
//! - `gpu-worker --connect <ENDPOINT> [--vram-gib 6.0] [--arch sm120]`
//! - `gpu-worker --socket <PATH> [--vram-gib 6.0] [--arch sm120]`
//! - `gpu-worker --kernels [--arch sm120] [--json]`
//! - `gpu-worker --inspect-plan <CHECKPOINT.cozytensors|DIR> [--vram-gib 6.0] [--width 1024] [--height 1024] [--frames 1] [--steps 50] [--turbo] [--arch sm120] [--json]`
//!
//! Also dispatched via the unified multi-call `cozy` binary (`cozy __gpu_worker ...`, `#4429`).

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

use std::process::ExitCode;

fn main() -> ExitCode {
    build_stamp::hand_down();
    gpu_worker::run_from_args(std::env::args_os().skip(1))
}
