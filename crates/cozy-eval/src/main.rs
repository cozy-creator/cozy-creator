//! `cozy-eval` CLI binary — zero-Python native Rust quality benchmark runner, scorer,
//! contact-sheet generator, regression comparator, and fine-tune/training trajectory analyzer.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

use std::process::ExitCode;

use clap::{Parser, Subcommand};
use cozy_eval::Result;

mod cmd;

#[derive(Debug, Parser)]
#[command(
    name = "cozy-eval",
    version,
    about = "Native Rust model quality evaluation harness for Cozy (sanity gates, LoRA/fine-tune sweeps, training trajectories)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
#[allow(clippy::large_enum_variant)]
enum Commands {
    /// List supported Cozy image and video models in the built-in benchmark catalog.
    ListModels(cmd::list_models::ListModelsArgs),
    /// Execute real `cozy run` jobs across models/checkpoints and benchmark tracks.
    Run(cmd::run::RunArgs),
    /// Score rendered outputs (signal integrity, SSIM/MS-SSIM, verbatim-copy guard, video/audio
    /// quality, optional native FaceID, optional VLM judge) and emit JSON + Markdown scorecard +
    /// optional PNG contact sheets.
    Score(cmd::score::ScoreArgs),
    /// Generate paired PNG contact sheets (and video filmstrip sheets) from a results directory
    /// and optional `scores.json`.
    Sheet(cmd::sheet::SheetArgs),
    /// Compare a baseline and candidate `scores.json` report for regressions & CI release gates.
    Compare(cmd::compare::CompareArgs),
    /// Measure a zero-change (`seed-only`) null control across two same-weight, different-seed
    /// `scores.json` reports and emit JSON + Markdown noise-budget summary.
    NullControl(cmd::null_control::NullControlArgs),
    /// Analyze a multi-checkpoint fine-tuning / LoRA / training series for Pareto frontier and
    /// overfitting / mode-collapse alerts.
    Trajectory(cmd::trajectory::TrajectoryArgs),
    /// Blind A/B pairwise arena comparing 2+ models/checkpoints with position-swap de-biasing and
    /// deterministic Bradley-Terry Elo ratings (`arena.json` + `arena.md`).
    Arena(cmd::arena::ArenaArgs),
    /// Compute pure-Rust Clean-FID / DINOv2-FID & unbiased polynomial-kernel KID between two
    /// directories of real and generated images.
    #[command(visible_alias = "fid")]
    Distribution(cmd::distribution::DistributionArgs),
    /// 3-Arm Prompt-Expander Benchmark (#4457, #4543): compare Arm 1 (Raw draft) vs Arm 2 (Official PE)
    /// vs Arm 3 (4-bit Qwen4-35B + `rewrite.rs` profiles) across Track 1 (T2I), Track 2 (Image-Edit),
    /// and Track 3 (Image-Reference), emitting JSON + side-by-side HTML + Markdown reports with
    /// GenEval, DPG-Bench (presence + absence), OCR, GEdit-Bench, PickScore/CLIP-T/DINOv2-I, and
    /// position-swap de-biased Bradley-Terry Elo (95% bootstrap CIs).
    #[command(name = "prompt-expander", visible_alias = "pe-bench")]
    PromptExpander(cmd::prompt_expander::PromptExpanderArgs),
}

impl Commands {
    fn run(self) -> Result<ExitCode> {
        match self {
            Self::ListModels(args) => args.run(),
            Self::Run(args) => args.run(),
            Self::Score(args) => args.run(),
            Self::Sheet(args) => args.run(),
            Self::Compare(args) => args.run(),
            Self::NullControl(args) => args.run(),
            Self::Trajectory(args) => args.run(),
            Self::Arena(args) => args.run(),
            Self::Distribution(args) => args.run(),
            Self::PromptExpander(args) => args.run(),
        }
    }
}

fn main() -> ExitCode {
    match run_cli_with(Cli::parse()) {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run_cli_with(cli: Cli) -> Result<ExitCode> {
    cli.command.run()
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use cmd::prompt_expander::create_unique_temp_project_dir;
    use cozy_eval::manifest::EvalTrack;

    #[test]
    fn prompt_expander_retired_bypass_flags_fail_loudly() {
        let dir = tempfile::tempdir().unwrap();
        let results = dir.path().join("results");
        let out = dir.path().join("out");
        let override_file = dir.path().join("profiles.json");
        fs::write(&override_file, "{}").unwrap();
        let override_str = override_file.to_string_lossy().into_owned();

        let retired_cases = [
            ("--rewriter-url", "http://127.0.0.1:9999"),
            ("--rewriter-api-key", "secret"),
            ("--rewriter-machine", "gpu-pod"),
            ("--rewriter-target", "qwen4/ask"),
            ("--rewriter-model", "some/model@0.1.0"),
            ("--rewriter-lane", "q4_k_m"),
            ("--profile-overrides", override_str.as_str()),
        ];

        for (flag, val) in retired_cases {
            let cli = Cli::try_parse_from([
                "cozy-eval",
                "prompt-expander",
                "--dry-run",
                "--models",
                "qwen-image-2",
                "--results-dir",
                results.to_str().unwrap(),
                "--out-dir",
                out.to_str().unwrap(),
                flag,
                val,
            ])
            .unwrap_or_else(|e| panic!("expected retired flag {flag} to parse: {e}"));

            let Err(err) = run_cli_with(cli) else {
                panic!("{flag} must fail loudly");
            };
            let msg = err.to_string();
            assert!(
                msg.contains(flag) && msg.contains("retired"),
                "unexpected error for {flag}: {msg}"
            );
        }
    }

    #[test]
    fn prompt_expander_omitted_project_dir_uses_unique_temp_dir_with_raii_cleanup() {
        let dir = tempfile::tempdir().unwrap();
        let results = dir.path().join("results");
        let out = dir.path().join("out");

        let g1 = create_unique_temp_project_dir(Some("1/4")).unwrap();
        let p1 = g1.path().to_path_buf();
        assert!(p1.is_dir());
        assert!(
            p1.file_name()
                .unwrap()
                .to_string_lossy()
                .contains("_s1of4_")
        );
        let g2 = create_unique_temp_project_dir(Some("2/4")).unwrap();
        assert_ne!(p1, g2.path());
        drop(g1);
        drop(g2);
        assert!(
            !p1.exists(),
            "TempDir guard must clean up scratch dir on drop"
        );

        let corpus_path = dir.path().join("corpus.json");
        let fixture_corpus = cozy_eval::prompt_expander::PromptExpanderCorpus {
            schema_version: cozy_eval::prompt_expander::PROMPT_EXPANDER_SCHEMA_VERSION,
            corpus_name: "main-temp-dir-smoke".to_owned(),
            description: "Minimal inline CLI unit-test fixture".to_owned(),
            items: vec![cozy_eval::prompt_expander::PromptExpanderItem {
                id: "pe_temp_dir_smoke".to_owned(),
                track: EvalTrack::TextToImage,
                category: "terse_draft".to_owned(),
                draft_prompt: "rainy neon ramen alley".to_owned(),
                intent_plain: "A rainy neon ramen alley.".to_owned(),
                reference: None,
                extra_references: Vec::new(),
                aspect_ratio: Some("1:1".to_owned()),
                duration_s: None,
                expect_audio: false,
                seed: 4201,
                is_human: false,
                expect_scene_change: false,
                expected_text: Vec::new(),
                expected_checks: Vec::new(),
                dialect_tags: Vec::new(),
                dpg_questions: Vec::new(),
                geneval_constraints: Vec::new(),
                absence_checks: Vec::new(),
                forbid_unsolicited_text: false,
            }],
        };
        fixture_corpus.save_to_path(&corpus_path).unwrap();

        let cli = Cli::try_parse_from([
            "cozy-eval",
            "prompt-expander",
            "--corpus-file",
            corpus_path.to_str().unwrap(),
            "--dry-run",
            "--skip-judge",
            "--models",
            "qwen-image-2",
            "--items",
            "pe_temp_dir_smoke",
            "--results-dir",
            results.to_str().unwrap(),
            "--out-dir",
            out.to_str().unwrap(),
        ])
        .unwrap();
        run_cli_with(cli).unwrap();
        assert!(out.join("prompt_expander_report.json").is_file());
    }
}
