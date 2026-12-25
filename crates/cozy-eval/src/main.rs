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
    /// Compare a baseline and candidate `scores.json` report for regressions & CI release gates.
    Compare(cmd::compare::CompareArgs),
    /// General-purpose cached benchmark & checking system (`rc`, `seed-cache`, `status`, `run`, `kernel-sweep`, `report`, `serve`).
    Bench(cmd::bench::BenchArgs),
    /// Minimize worst relative weight error under a measured tensor payload budget.
    PrecisionPlan(cmd::precision_plan::PrecisionPlanArgs),
}

impl Commands {
    fn run(self) -> Result<ExitCode> {
        match self {
            Self::ListModels(args) => args.run(),
            Self::Run(args) => args.run(),
            Self::Score(args) => args.run(),
            Self::Compare(args) => args.run(),
            Self::Bench(args) => args.run(),
            Self::PrecisionPlan(args) => args.run(),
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
    use cozy_eval::manifest::EvalTrack;

    #[test]
    fn score_command_rejects_tampered_output_and_accepts_verified_or_legacy_meta() {
        use sha2::{Digest as _, Sha256};

        let dir = tempfile::tempdir().unwrap();
        let datasets = dir.path().join("datasets");
        let results = dir.path().join("results");
        let out = dir.path().join("out");
        fs::create_dir_all(&datasets).unwrap();

        let item = cozy_eval::manifest::EvalItem {
            id: "score_tamper_01".to_owned(),
            track: EvalTrack::TextToImage,
            category: "general".to_owned(),
            prompt: "red ceramic mug on oak table".to_owned(),
            prompt_plain: "red ceramic mug on oak table".to_owned(),
            reference: None,
            extra_references: Vec::new(),
            input_image: None,
            input_video: None,
            aspect_ratio: Some("1:1".to_owned()),
            duration_s: None,
            expect_audio: false,
            audio_prompt: None,
            seed: Some(42),
            is_human: false,
            expect_scene_change: false,
            diagnostic_priority: false,
            expected_checks: Vec::new(),
            dpg_questions: Vec::new(),
            vqa_questions: Vec::new(),
            expected_text: Vec::new(),
            geneval_constraints: Vec::new(),
            source_dataset: "test".to_owned(),
            source_id: "score_tamper_01".to_owned(),
        };
        let suite = cozy_eval::manifest::BenchmarkSuite {
            schema_version: cozy_eval::manifest::MANIFEST_SCHEMA_VERSION,
            suite_name: "score-tamper-smoke".to_owned(),
            description: "Minimal inline score test suite".to_owned(),
            sources: Vec::new(),
            items: vec![item.clone()],
            models: Vec::new(),
        };
        let suite_path = datasets.join("suite.json");
        fs::write(&suite_path, serde_json::to_string_pretty(&suite).unwrap()).unwrap();

        let item_dir = results.join("flux.3-klein").join(item.track.as_str());
        fs::create_dir_all(&item_dir).unwrap();
        let png_path = item_dir.join(format!("{}.png", item.id));
        let meta_path = item_dir.join(format!("{}.meta.json", item.id));

        let img_a: Vec<u8> = (0..(32 * 32 * 3)).map(|i| ((i * 19) % 251) as u8).collect();
        strassen_media::write_image_rgb(&png_path, &img_a, 32, 32).unwrap();
        let sha_a = hex::encode(Sha256::digest(fs::read(&png_path).unwrap()));

        let run_score = || {
            let cli = Cli::try_parse_from([
                "cozy-eval",
                "score",
                "--manifest",
                suite_path.to_str().unwrap(),
                "--datasets-dir",
                datasets.to_str().unwrap(),
                "--results-dir",
                results.to_str().unwrap(),
                "--out-dir",
                out.to_str().unwrap(),
                "--models",
                "flux.3-klein",
                "--no-sheets",
            ])
            .unwrap();
            run_cli_with(cli)
        };

        // 1. Minimal legacy `.meta.json` without `output_sha256` still scores cleanly.
        fs::write(&meta_path, r#"{"status":"ok","elapsed_s":1.2}"#).unwrap();
        run_score().expect("legacy meta without output_sha256 should succeed");

        // 2. `.meta.json` with matching `output_sha256` scores cleanly.
        fs::write(
            &meta_path,
            format!(r#"{{"output_sha256":"{sha_a}","status":"ok","elapsed_s":1.2}}"#),
        )
        .unwrap();
        run_score().expect("verified matching output_sha256 should succeed");

        // 3. Tamper media bytes on disk -> `cozy-eval score` must reject with provenance mismatch!
        let img_b: Vec<u8> = (0..(32 * 32 * 3)).map(|i| ((i * 53 + 7) % 251) as u8).collect();
        strassen_media::write_image_rgb(&png_path, &img_b, 32, 32).unwrap();
        let err = run_score().expect_err("tampered output must be rejected by score command");
        let msg = err.to_string();
        assert!(
            msg.contains("provenance mismatch"),
            "expected provenance mismatch error, got: {msg}"
        );
    }
}
