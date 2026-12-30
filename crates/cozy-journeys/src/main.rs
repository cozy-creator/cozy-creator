#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

use std::process::ExitCode;

#[tokio::main]
async fn main() -> ExitCode {
    build_stamp::hand_down();
    cozy_journeys::cli_main().await
}
