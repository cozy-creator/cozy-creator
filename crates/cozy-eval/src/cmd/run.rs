use std::collections::BTreeSet;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::Args;
use cozy_eval::manifest::{ModelModality, resolve_models};
use cozy_eval::runner::{CheckpointTarget, RunnerConfig, run_suite};
use cozy_eval::{EvalError, Result};

use super::{SuiteArgs, parse_csv_list, parse_model_overrides, resolve_tracks_for_suite};

#[derive(Debug, Args)]
pub(crate) struct RunArgs {
    #[command(flatten)]
    suite: SuiteArgs,
    /// Comma-separated model names, `all` (primary for selected tracks), `all-image`, `all-video`, or `all-variants`.
    #[arg(long, default_value = "all")]
    models: String,
    /// Optional comma-separated tracks (`t2i,ref,edit,video`). Defaults to all tracks present in the loaded dataset.
    #[arg(long)]
    tracks: Option<String>,
    /// Optional comma-separated item IDs to run.
    #[arg(long)]
    items: Option<String>,
    /// Target Cozy machine (`cozy run --on <machine>`).
    #[arg(long)]
    machine: Option<String>,
    /// Precision lane override (`bf16`, `fp8`, `int8`).
    #[arg(long)]
    lane: Option<String>,
    /// Deterministic RNG seed.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Optional megapixels override (clamped per model).
    #[arg(long)]
    megapixels: Option<f32>,
    /// Per-invocation timeout in seconds.
    #[arg(long, default_value_t = 600)]
    timeout: u64,
    /// Isolated scratch Cozy project directory (defaults to `<temp_dir>/cozy_eval_proj`).
    #[arg(long)]
    project_dir: Option<PathBuf>,
    /// Output directory for generated images and `.meta.json` records.
    #[arg(long, default_value = "eval_results")]
    results_dir: PathBuf,
    /// Path to the `cozy` binary.
    #[arg(long, default_value = "cozy")]
    cozy_bin: String,
    /// Repeatable `--model-override slot=ref` forwarded to `cozy run`.
    #[arg(long = "model-override")]
    model_overrides: Vec<String>,
    /// Repeatable `--lora <spec>` forwarded to `cozy run` (e.g. LoRA/fine-tune sweeps).
    #[arg(long = "lora")]
    lora_overrides: Vec<String>,
    /// Optional custom output label (requires exactly 1 selected model, e.g. `step_1000`).
    #[arg(long)]
    label: Option<String>,
    /// Optional training step number recorded in `.meta.json`.
    #[arg(long)]
    step: Option<u64>,
    /// Re-run even if a valid output PNG already exists.
    #[arg(long)]
    overwrite: bool,
    /// Print exact commands and payloads without executing `cozy run`.
    #[arg(long)]
    dry_run: bool,
    /// Enable strict live StepVerifier qualification mode (`cozy run --verify-plan`); fails if
    /// any run reports `plan_verification_mismatches > 0` or omits verification telemetry.
    #[arg(long = "verify-plan")]
    verify_plan: bool,
}

impl RunArgs {
    pub(crate) fn run(self) -> Result<ExitCode> {
        let (suite, ds_dir) = self.suite.load()?;
        let parsed_tracks = resolve_tracks_for_suite(self.tracks.as_deref(), &suite)?;
        let catalog = suite.model_catalog();
        let mut selected_models = resolve_models(&self.models, &catalog)?;
        if self.models.trim().eq_ignore_ascii_case("all") {
            let wanted_modalities: BTreeSet<ModelModality> =
                parsed_tracks.iter().map(|t| t.modality()).collect();
            selected_models.retain(|m| wanted_modalities.contains(&m.modality));
        }
        if self.label.is_some() && selected_models.len() > 1 {
            return Err(EvalError::Config(
                "--label can only be used when running a single model (otherwise outputs would collide)"
                    .into(),
            ));
        }
        let item_ids = self.items.as_deref().map(parse_csv_list);
        let filtered = suite.filter_items(Some(&parsed_tracks), item_ids.as_deref());
        if filtered.is_empty() {
            return Err(EvalError::Config(
                "no benchmark items matched filters".into(),
            ));
        }
        let extra_overrides = parse_model_overrides(&self.model_overrides)?;
        let targets: Vec<CheckpointTarget> = selected_models
            .into_iter()
            .map(|m| CheckpointTarget {
                label: self.label.clone().unwrap_or_else(|| m.name.clone()),
                step: self.step,
                model: m,
            })
            .collect();

        let cfg = RunnerConfig {
            cozy_bin: self.cozy_bin,
            project_dir: self
                .project_dir
                .unwrap_or_else(|| std::env::temp_dir().join("cozy_eval_proj")),
            datasets_dir: ds_dir,
            results_dir: self.results_dir.clone(),
            machine: self.machine,
            lane: self.lane,
            seed: self.seed,
            megapixels_override: self.megapixels,
            timeout_secs: self.timeout,
            overwrite: self.overwrite,
            dry_run: self.dry_run,
            verify_plan: self.verify_plan,
            extra_model_overrides: extra_overrides,
            extra_lora_overrides: self.lora_overrides,
        };

        let log = run_suite(&targets, &filtered, &cfg)?;
        if self.dry_run {
            println!(
                "Dry-run verified {} jobs across {} target(s) and {} item(s).",
                log.total,
                log.models.len(),
                filtered.len()
            );
            for rec in log.records.iter().take(6) {
                println!(
                    "  {} | {}/{} -> {}",
                    rec.model,
                    rec.track,
                    rec.item_id,
                    rec.cmd.join(" ")
                );
            }
        } else {
            println!(
                "Run complete: total={} ok={} skipped={} failed={} (log: {})",
                log.total,
                log.ok,
                log.skipped_existing,
                log.failed,
                self.results_dir.join("run_log.json").display()
            );
        }
        if self.verify_plan && !self.dry_run && log.failed > 0 {
            return Ok(ExitCode::FAILURE);
        }
        Ok(ExitCode::SUCCESS)
    }
}
