//! Native HTTP/2 CLI entrypoint for `hero-shot-workflow`.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

use std::env;
use std::process::ExitCode;

use cozy_sdk::CozyCtx;
use hero_shot_workflow::{HeroShotParams, run_hero_shot};

#[tokio::main]
async fn main() -> ExitCode {
    let concept = env::args()
        .nth(1)
        .unwrap_or_else(|| "Editorial studio portrait in golden hour rim light".to_owned());

    let ctx = match CozyCtx::connect().await {
        Ok(ctx) => ctx,
        Err(err) => {
            eprintln!("cozy connect error: {err}");
            return ExitCode::FAILURE;
        }
    };

    let params = HeroShotParams {
        concept,
        candidates: 3,
        aspect_ratio: "16:9".to_owned(),
        resolution: "2160p".to_owned(),
    };

    match run_hero_shot(&ctx, params).await {
        Ok(summary) => {
            println!(
                "{}",
                serde_json::to_string_pretty(&summary).unwrap_or_default()
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("hero-shot workflow failed: {err}");
            ExitCode::FAILURE
        }
    }
}
