//! CLI entrypoint for the `xs-254` env/timer static CI guard (`--check` | `--write` | `--root`).

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

use std::env;
use std::process::ExitCode;

fn main() -> ExitCode {
    cozy_codegen::timers_and_env::run_cli(env::args().skip(1))
}
