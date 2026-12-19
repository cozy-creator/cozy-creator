//! Zero-mock real end-to-end CLI and AI-agent user journeys for Cozy (`xs-275`).
//!
//! Every journey drives the real `cozy` binary -> real Calcifer daemon -> real Engine /
//! Strassen runtime -> real encrypted `project.db` / vault mount, with strict protected-path
//! guards and RAII scratch project cleanup.
#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

pub mod harness;
pub mod journeys;
pub mod media;
pub mod report;

use std::{path::PathBuf, process::ExitCode};

use clap::{Parser, ValueEnum};

use crate::{
    harness::{HarnessConfig, guard_environment},
    journeys::{JourneyId, parse_journey_list, run_suite},
    report::write_suite_summary,
};

/// Which journey tier to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Scope {
    /// Free CPU-only real journeys (J1, J2, J7a).
    Cpu,
    /// GPU journeys requiring a local GPU or `--on <machine>` (J3, J4, J5, J6a, J6b, J7b).
    Gpu,
    /// Every CLI journey (J1–J7).
    All,
}

/// Real end-to-end Cozy user journey runner (`xs-275`).
#[derive(Parser, Debug)]
#[command(
    name = "cozy-journeys",
    version = ::api::VERSION,
    about = "Run real end-to-end Cozy CLI & AI-agent user journeys (zero mocks)"
)]
pub struct Cli {
    /// Journey tier to run: `cpu`, `gpu`, or `all`.
    #[arg(long, value_enum, default_value_t = Scope::Cpu)]
    pub scope: Scope,

    /// Comma-separated or repeated journey IDs (e.g. `J1,J2,J7a`). Overrides `--scope`.
    #[arg(long = "journey", value_name = "ID[,ID...]", value_delimiter = ',')]
    pub journeys: Vec<String>,

    /// Machine name for GPU journeys (e.g. `local` or a rented pod name).
    #[arg(long = "on", visible_alias = "machine", value_name = "MACHINE")]
    pub on: Option<String>,

    /// Directory to write structured JSON reports, step transcripts, and `verdict.txt`.
    #[arg(long, value_name = "DIR")]
    pub artifacts: Option<PathBuf>,

    /// Path to the `cozy` binary to invoke (defaults to `cozy` on PATH).
    #[arg(long, value_name = "PATH", default_value = "cozy")]
    pub cozy_bin: PathBuf,

    /// Run inside an ephemeral isolated HOME/XDG_RUNTIME_DIR (for CI runners; never sets COZY_HOME).
    #[arg(long)]
    pub isolated_home: bool,

    /// Preserve scratch project directories on disk when a journey fails (vaults are still locked).
    #[arg(long)]
    pub keep_on_failure: bool,

    /// Enable `--verify-graph` CUDA graph parity verification hook on GPU journeys (J3/J5).
    #[arg(long)]
    pub verify_graph: bool,

    /// Image generation tool for J3/J4/J6a (default: `flux.3-klein/image`).
    #[arg(long, default_value = "flux.3-klein/image")]
    pub image_tool: String,

    /// Image editing tool for J3 (default: `qwen-image-2/image`).
    #[arg(long, default_value = "qwen-image-2/image")]
    pub edit_tool: String,

    /// Upscale tool for J3 (default: `upscale-models/upscale_image`).
    #[arg(long, default_value = "upscale-models/upscale_image")]
    pub upscale_tool: String,

    /// Video generation tool for J5/J6b (default: `ltx-2.5/generate`).
    #[arg(long, default_value = "ltx-2.5/generate")]
    pub video_tool: String,

    /// GPU memory limit for J6a never-OOM streaming check (default: `6GiB`).
    #[arg(long, default_value = "6GiB")]
    pub gpu_limit: String,

    /// Optional `--engine` target for J7b hot-swap test.
    #[arg(long)]
    pub swap_engine: Option<String>,

    /// Optional `--strassen` target for J7b hot-swap test.
    #[arg(long)]
    pub swap_strassen: Option<String>,
}

/// Run the CLI and return a process exit code (`0` on all pass, `1` on failure, `2` on usage/guard error).
pub async fn cli_main() -> ExitCode {
    let cli = Cli::parse();
    if let Err(err) = guard_environment(cli.isolated_home) {
        eprintln!("cozy-journeys: environment guard refused execution: {err}");
        return ExitCode::from(2);
    }
    let selected: Vec<JourneyId> = if cli.journeys.is_empty() {
        JourneyId::for_scope(cli.scope)
    } else {
        match parse_journey_list(&cli.journeys) {
            Ok(ids) => ids,
            Err(err) => {
                eprintln!("cozy-journeys: {err}");
                return ExitCode::from(2);
            }
        }
    };
    let artifacts_dir = cli.artifacts.unwrap_or_else(|| {
        let stamp = harness::utc_stamp();
        std::env::temp_dir().join(format!("cozy-journeys-{stamp}"))
    });
    if let Err(err) = std::fs::create_dir_all(&artifacts_dir) {
        eprintln!(
            "cozy-journeys: failed to create artifacts directory {}: {err}",
            artifacts_dir.display()
        );
        return ExitCode::from(2);
    }

    let config = HarnessConfig {
        cozy_bin: cli.cozy_bin,
        isolated_home: cli.isolated_home,
        keep_on_failure: cli.keep_on_failure,
        machine: cli.on,
        artifacts_dir: artifacts_dir.clone(),
        verify_graph: cli.verify_graph,
        image_tool: cli.image_tool,
        edit_tool: cli.edit_tool,
        upscale_tool: cli.upscale_tool,
        video_tool: cli.video_tool,
        gpu_limit: cli.gpu_limit,
        swap_engine: cli.swap_engine,
        swap_strassen: cli.swap_strassen,
    };

    let summary = run_suite(&config, &selected).await;
    if let Err(err) = write_suite_summary(&artifacts_dir, &summary) {
        eprintln!("cozy-journeys: failed to write summary: {err}");
        return ExitCode::FAILURE;
    }

    println!(
        "\ncozy-journeys verdict: {} ({}/{} passed, artifacts: {})",
        summary.verdict,
        summary.passed,
        summary.total,
        artifacts_dir.display()
    );
    if summary.failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
