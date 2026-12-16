use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::Args;
use cozy_eval::arena::{ArenaConfig, render_arena_markdown, run_arena, save_arena_report};
use cozy_eval::metrics::video::{DEFAULT_VIDEO_KEYFRAMES, VideoEvalConfig};
use cozy_eval::runner::validate_target_label;
use cozy_eval::{EvalError, Result};

use super::{SuiteArgs, VlmBackendArgs, discover_models, parse_csv_list, resolve_tracks_for_suite};

#[derive(Debug, Args)]
pub(crate) struct ArenaArgs {
    /// Comma-separated model names to compare (minimum 2; defaults to all subdirs in `--results-dir`).
    #[arg(long)]
    models: Option<String>,
    /// Directory containing `<model>/<track>/<item_id>.{png,mp4}` results.
    #[arg(long, default_value = "eval_results")]
    results_dir: PathBuf,
    /// Output directory for `arena.json`, `arena.md`, and optional `strips/`.
    #[arg(long, default_value = "eval_arena")]
    out_dir: PathBuf,
    #[command(flatten)]
    suite: SuiteArgs,
    /// Optional comma-separated tracks to compare (`t2i,ref,edit,video`). Defaults to all tracks present in the loaded dataset.
    #[arg(long)]
    tracks: Option<String>,
    /// Optional comma-separated item IDs to compare.
    #[arg(long)]
    items: Option<String>,
    #[command(flatten)]
    vlm: VlmBackendArgs,
    /// Path to the `cozy` binary (used with `--vlm-machine`).
    #[arg(long, default_value = "cozy")]
    cozy_bin: PathBuf,
    /// Isolated scratch Cozy project directory for `--vlm-machine`.
    #[arg(long)]
    project_dir: Option<PathBuf>,
    /// Model name sent to `--vlm-url`.
    #[arg(long, default_value = "Qwen/Qwen2.5-VL-7B-Instruct")]
    vlm_model: String,
    /// Disable position-swap `(A,B)` + `(B,A)` de-biasing (not recommended; default is ON).
    #[arg(long)]
    no_swap: bool,
    /// Emit blind side-by-side comparison strip PNGs under `<out-dir>/strips/`.
    #[arg(long)]
    strips: bool,
    /// Number of evenly spaced keyframes sampled per video clip (1..=32).
    #[arg(long, default_value_t = DEFAULT_VIDEO_KEYFRAMES)]
    video_keyframes: usize,
}

impl ArenaArgs {
    pub(crate) fn run(self) -> Result<ExitCode> {
        let parsed_vlm_preset = self.vlm.parse_preset()?;
        let clamped_vlm_batch = self.vlm.clamped_batch_size();
        if let Some(ref csv) = self.models {
            for model in parse_csv_list(csv) {
                validate_target_label(&model)?;
            }
        }
        let vlm_backend = self
            .vlm
            .connect(self.cozy_bin, self.project_dir, self.vlm_model, None)?
            .ok_or_else(|| {
                EvalError::Config(
                    "arena requires a VLM judge backend (--vlm-machine, --vlm-socket, or --vlm-url)"
                        .into(),
                )
            })?;

        let (suite, ds_dir) = self.suite.load()?;
        let parsed_tracks = resolve_tracks_for_suite(self.tracks.as_deref(), &suite)?;
        let item_ids = self.items.as_deref().map(parse_csv_list);
        let filtered = suite.filter_items(Some(&parsed_tracks), item_ids.as_deref());
        if filtered.is_empty() {
            return Err(EvalError::Config(
                "no benchmark items matched filters".into(),
            ));
        }
        let selected_models = match self.models {
            Some(csv) => parse_csv_list(&csv),
            None => discover_models(&self.results_dir),
        };
        if selected_models.len() < 2 {
            return Err(EvalError::Config(
                "arena requires at least 2 models to compare (pass --models a,b[,c...])".into(),
            ));
        }
        for model in &selected_models {
            validate_target_label(model)?;
        }

        let arena_cfg = ArenaConfig {
            suite_name: suite.suite_name.clone(),
            preset: parsed_vlm_preset,
            swap_debiasing: !self.no_swap,
            batch_size: clamped_vlm_batch,
            render_strips: self.strips,
            video_cfg: VideoEvalConfig {
                keyframe_count: self.video_keyframes.clamp(1, 32),
                ..VideoEvalConfig::default()
            },
            ..ArenaConfig::default()
        };
        let strips_dir = self.strips.then(|| self.out_dir.join("strips"));
        let report = run_arena(
            &vlm_backend,
            &selected_models,
            &filtered,
            &self.results_dir,
            &ds_dir,
            strips_dir.as_deref(),
            &arena_cfg,
        )?;

        fs::create_dir_all(&self.out_dir)?;
        let arena_json = self.out_dir.join("arena.json");
        let arena_md = self.out_dir.join("arena.md");
        save_arena_report(&report, &arena_json)?;
        let md = render_arena_markdown(&report);
        fs::write(&arena_md, &md)?;
        println!(
            "Arena complete: {} model(s), {} match(es), pos_bias={:.1}% | wrote {}, {}",
            report.models.len(),
            report.total_matches,
            report.position_bias_rate * 100.0,
            arena_json.display(),
            arena_md.display()
        );
        Ok(ExitCode::SUCCESS)
    }
}
