//! Native zero-Python `cozy-llama` executor binary.

#![forbid(unsafe_code)]

use std::process::ExitCode;

fn main() -> ExitCode {
    cozy_llm::cli::run()
}
