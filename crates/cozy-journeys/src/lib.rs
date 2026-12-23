//! Zero-mock real end-to-end CLI and AI-agent user journeys for Cozy (`xs-275`).
//!
//! Every journey drives the real `cozy` binary -> real Calcifer daemon -> real Engine /
//! Strassen runtime -> real encrypted `project.db` / vault mount, with strict protected-path
//! guards and RAII scratch project cleanup.
#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

pub mod bench;
pub mod chat;
pub mod harness;
pub mod journeys;
pub mod media;
pub mod mutations;
pub mod report;

use std::{path::PathBuf, process::ExitCode};

use clap::{Parser, Subcommand, ValueEnum};

use crate::{
    bench::{BenchJudgeArgs, BenchRecordArgs, run_bench_judge, run_bench_record},
    chat::{ChatArgs, run_chat},
    harness::{HarnessConfig, guard_environment},
    journeys::{JourneyId, parse_journey_list, run_suite},
    mutations::{VerifyMutationsArgs, run_verify_mutations},
    report::{ReceiptContext, write_suite_summary},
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

impl Scope {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
            Self::All => "all",
        }
    }
}

/// Optional utility subcommands (`bench-record`, `bench-judge`, `verify-mutations`, `chat`).
#[derive(Subcommand, Debug)]
pub enum Command {
    /// Record canonical benchmark ledger JSONL rows from journey artifacts (`xs-279`).
    BenchRecord(BenchRecordArgs),
    /// Judge candidate warm latencies against a historical benchmark ledger (default 10% ceiling, `xs-279`).
    BenchJudge(BenchJudgeArgs),
    /// Run the deterministic 17-row regression mutation gate (`M01`–`M17`, `xs-278`).
    VerifyMutations(VerifyMutationsArgs),
    /// Qualify chat with a shipped LLM: questions, long conversations, streaming and history (`cr-445`).
    Chat(ChatArgs),
}

/// Real end-to-end Cozy user journey runner (`xs-275`).
#[derive(Parser, Debug)]
#[command(
    name = "cozy-journeys",
    version = ::api::VERSION,
    about = "Run real end-to-end Cozy CLI & AI-agent user journeys (zero mocks)"
)]
pub struct Cli {
    /// Optional subcommand (`bench-record`, `bench-judge`, `verify-mutations` or `chat`); omit to execute journeys.
    #[command(subcommand)]
    pub command: Option<Command>,

    /// Journey tier to run: `cpu`, `gpu`, or `all`.
    #[arg(long, value_enum, default_value_t = Scope::Cpu)]
    pub scope: Scope,

    /// Comma-separated or repeated journey IDs (e.g. `J1,J2,J7a`). Overrides `--scope`.
    #[arg(long = "journey", value_name = "ID[,ID...]", value_delimiter = ',')]
    pub journeys: Vec<String>,

    /// Machine name for GPU journeys (e.g. `local` or a rented pod name).
    #[arg(long = "on", visible_alias = "machine", value_name = "MACHINE")]
    pub on: Option<String>,

    /// Directory to write structured JSON reports, step transcripts, `verdict.txt`, and `receipt.json`.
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

    /// Require real CUDA graph parity verification telemetry on GPU journeys (J3/J5); fails closed
    /// if the build or machine does not emit graph-parity verification telemetry.
    #[arg(long)]
    pub verify_graph: bool,

    /// Enable strict live `StepVerifier` qualification mode (`--verify-plan`) on GPU journeys
    /// (J3/J5); passes `--verify-plan` to `cozy render` and fails closed whenever any run reports
    /// `plan_verification_mismatches > 0` or omits plan-verification telemetry.
    #[arg(long = "verify-plan")]
    pub verify_plan: bool,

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

    /// Maximum allowed latency (ms) for J6b interactive preemption burst while background video denoises.
    #[arg(long, default_value_t = 30_000)]
    pub interactive_sla_ms: u64,

    /// Required `--engine` target for J7b hot-swap test (unless `--swap-strassen` is given).
    #[arg(long)]
    pub swap_engine: Option<String>,

    /// Required `--strassen` target for J7b hot-swap test (unless `--swap-engine` is given).
    #[arg(long)]
    pub swap_strassen: Option<String>,

    /// Candidate `cozy` binary/version to install on `--on <machine>` via `cozy machine update --engine`
    /// BEFORE running GPU journeys, asserting exact version, git SHA, binary SHA-256, and `SIDECAR_SCHEMA_HASH` (`xs-277`).
    #[arg(long)]
    pub candidate_engine: Option<String>,

    /// Optional candidate Strassen sidecar (`.so`/archive/dir path) to install on `--on <machine>` via
    /// `cozy machine update --strassen` BEFORE running GPU journeys (`xs-277`).
    #[arg(long)]
    pub candidate_sidecar: Option<String>,

    /// Optional explicit expected `SIDECAR_SCHEMA_HASH` to assert on the pod (defaults to probing `--candidate-engine`).
    #[arg(long)]
    pub expected_schema_hash: Option<String>,

    /// Explicit Git commit SHA to record in `receipt.json` (defaults to `GITHUB_SHA` or `git rev-parse HEAD`).
    #[arg(long)]
    pub git_sha: Option<String>,
}

/// Run the CLI and return a process exit code (`0` on all pass, `1` on failure, `2` on usage/guard error).
pub async fn cli_main() -> ExitCode {
    let cli = Cli::parse();
    if let Some(sub) = cli.command {
        return match sub {
            Command::BenchRecord(args) => run_bench_record(&args),
            Command::BenchJudge(args) => run_bench_judge(&args),
            Command::VerifyMutations(args) => run_verify_mutations(&args),
            Command::Chat(args) => run_chat(&args).await,
        };
    }
    if let Err(err) = guard_environment(cli.isolated_home) {
        eprintln!("cozy-journeys: environment guard refused execution: {err}");
        return ExitCode::from(2);
    }
    let filtered = !cli.journeys.is_empty();
    let selected: Vec<JourneyId> = if !filtered {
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
        cozy_bin: cli.cozy_bin.clone(),
        isolated_home: cli.isolated_home,
        keep_on_failure: cli.keep_on_failure,
        machine: cli.on,
        artifacts_dir: artifacts_dir.clone(),
        verify_graph: cli.verify_graph,
        verify_plan: cli.verify_plan,
        image_tool: cli.image_tool,
        edit_tool: cli.edit_tool,
        upscale_tool: cli.upscale_tool,
        video_tool: cli.video_tool,
        gpu_limit: cli.gpu_limit,
        interactive_sla_ms: cli.interactive_sla_ms,
        swap_engine: cli.swap_engine,
        swap_strassen: cli.swap_strassen,
        candidate_engine: cli.candidate_engine,
        candidate_sidecar: cli.candidate_sidecar,
        expected_schema_hash: cli.expected_schema_hash,
        git_sha: cli.git_sha.clone(),
    };

    let summary = run_suite(&config, &selected).await;
    let receipt_ctx = ReceiptContext {
        cozy_bin: cli.cozy_bin,
        scope: cli.scope.as_str().to_owned(),
        filtered,
        git_sha: cli.git_sha,
        pod_verification: summary.pod_verification.clone(),
    };
    let receipt = match write_suite_summary(&artifacts_dir, &summary, &receipt_ctx) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("cozy-journeys: failed to write summary/receipt: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "\ncozy-journeys verdict: {} ({}/{} passed, binary_sha256: {}, filtered: {}, artifacts: {})",
        summary.verdict,
        summary.passed,
        summary.total,
        receipt.tested_binary_sha256,
        receipt.filtered,
        artifacts_dir.display()
    );
    if summary.failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
