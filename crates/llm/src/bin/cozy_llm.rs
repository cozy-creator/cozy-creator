//! Temporary `cozy-llm` binary compatibility alias forwarding to `cozy-llama`.

#![forbid(unsafe_code)]

use std::process::ExitCode;

fn main() -> ExitCode {
    cozy_llm::cli::run()
}
