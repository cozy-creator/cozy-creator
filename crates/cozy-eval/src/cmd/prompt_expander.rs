use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Args;

use cozy_eval::metrics::video::{DEFAULT_VIDEO_KEYFRAMES, VideoEvalConfig};
use cozy_eval::metrics::vlm_judge::DEFAULT_VLM_MAX_SIDE;
use cozy_eval::prompt_expander::{
    CalciferRewriteHttpClient, PromptExpanderConfig, PromptExpanderCorpus, PromptExpanderScorers,
    apply_item_shard, parse_shard_spec, prompt_expander_model_catalog, render_prompt_expander_html,
    render_prompt_expander_markdown, resolve_hub_prompt_expander_corpus,
    resolve_prompt_expander_models, run_prompt_expander_benchmark_with_scorers,
    save_prompt_expander_json,
};
use cozy_eval::{EvalError, Result};

use super::{NativeScorerArgs, VlmBackendArgs, parse_csv_list};

#[derive(Debug, Args)]
pub(crate) struct PromptExpanderArgs {
    /// Comma-separated model names or presets (`pe-core`, `pe-large-n`, `pe-models`, `all-pe`).
    #[arg(long, default_value = "pe-core")]
    models: String,
    /// Path to a local `PromptExpanderCorpus` JSON file (for local development; prefer `--dataset <org/name[@rev]>` from TensorHub).
    #[arg(long = "corpus-file", visible_alias = "corpus", value_name = "PATH")]
    corpus_file: Option<PathBuf>,
    /// Optional comma-separated category filter (e.g. `geneval,dpg_presence_absence,ocr_typography,aesthetic_sdxl_dialect,image_edit,reference_identity`).
    #[arg(long)]
    categories: Option<String>,
    /// Optional comma-separated corpus item IDs to run.
    #[arg(long)]
    items: Option<String>,
    /// Optional 1-indexed deterministic item shard (`INDEX/TOTAL`, e.g. `1/4`) for parallel GPU pods.
    #[arg(long, value_name = "INDEX/TOTAL")]
    shard: Option<String>,
    /// Target Cozy machine (`cozy run --on <machine>`) for rendering (and default for rewriter & VLM judge).
    #[arg(long)]
    machine: Option<String>,
    /// Optional target model precision lane (`bf16`, `fp8`, `int8`).
    #[arg(long)]
    lane: Option<String>,
    /// Optional global seed override (by default each corpus item uses its deterministic fixed seed).
    #[arg(long)]
    seed_override: Option<u64>,
    /// Optional megapixels override (clamped per model).
    #[arg(long)]
    megapixels: Option<f32>,
    /// Per-invocation timeout in seconds.
    #[arg(long, default_value_t = 600)]
    timeout: u64,
    /// Isolated scratch Cozy project directory (defaults to a unique temporary directory removed on exit).
    #[arg(long)]
    project_dir: Option<PathBuf>,
    /// Base directory for resolving relative dataset reference paths.
    #[arg(long, conflicts_with = "dataset")]
    datasets_dir: Option<PathBuf>,
    /// TensorHub dataset reference (`<org>/<name>[@<release|sha256:...>]`) to materialize for ref/edit items.
    #[arg(long, value_name = "ORG/NAME[@REV]", conflicts_with = "datasets_dir")]
    dataset: Option<String>,
    /// Output directory for rendered per-arm media and `.meta.json` caches.
    #[arg(long, default_value = "eval_prompt_expander_results")]
    results_dir: PathBuf,
    /// Output directory for `prompt_expander_report.{json,html,md}` and optional `blind_sheets/`.
    #[arg(long, default_value = "eval_prompt_expander_report")]
    out_dir: PathBuf,
    /// Path to the `cozy` binary.
    #[arg(long, default_value = "cozy")]
    cozy_bin: String,
    /// Live Calcifer HTTP base URL (e.g. `http://127.0.0.1:8881`; auto-discovered from `calcifer.lock` when omitted).
    #[arg(long)]
    calcifer_url: Option<String>,
    /// Optional Calcifer project ID, code, or name (defaults to resolving/opening `--project-dir` on Calcifer).
    #[arg(long)]
    calcifer_project: Option<String>,
    /// Optional Calcifer loopback bearer token (auto-matched from `calcifer.lock.holder` or `COZY_CALCIFER_TOKEN` when omitted).
    #[arg(long)]
    calcifer_token: Option<String>,
    /// Retired bypass flag (fails loudly: Arm 3 now runs exclusively via Calcifer `/rewrite` + project-box runs).
    #[arg(long, hide = true)]
    rewriter_machine: Option<String>,
    /// Retired bypass flag (fails loudly: Arm 3 now runs exclusively via Calcifer `/rewrite` + project-box runs).
    #[arg(long, hide = true)]
    rewriter_target: Option<String>,
    /// Retired bypass flag (fails loudly: Arm 3 now runs exclusively via Calcifer `/rewrite` + project-box runs).
    #[arg(long, hide = true)]
    rewriter_model: Option<String>,
    /// Retired bypass flag (fails loudly: Arm 3 now runs exclusively via Calcifer `/rewrite` + project-box runs).
    #[arg(long, hide = true)]
    rewriter_lane: Option<String>,
    /// Retired bypass flag (fails loudly: Arm 3 now runs exclusively via Calcifer `/rewrite` + project-box runs).
    #[arg(long, hide = true)]
    rewriter_url: Option<String>,
    /// Retired bypass flag (fails loudly: Arm 3 now runs exclusively via Calcifer `/rewrite` + project-box runs).
    #[arg(long, hide = true)]
    rewriter_api_key: Option<String>,
    /// Retired bypass flag (fails loudly: prompt rules live exclusively in Calcifer `crates/calcifer/src/rewrite.rs`).
    #[arg(long, hide = true)]
    profile_overrides: Option<PathBuf>,
    #[command(flatten)]
    vlm: VlmBackendArgs,
    /// Maximum image side in pixels sent to VLM judge calls.
    #[arg(long, default_value_t = DEFAULT_VLM_MAX_SIDE)]
    vlm_max_side: usize,
    /// Model name sent to `--vlm-url`.
    #[arg(long, default_value = "google/gemma-4-31b-it")]
    vlm_model: String,
    #[command(flatten)]
    native_scorers: NativeScorerArgs,
    /// Score existing cached rendered media under `--results-dir` without invoking any renders or rewrites.
    #[arg(long)]
    score_only: bool,
    /// Skip automated VLM pointwise & pairwise judging (still renders all 3 arms & local metrics).
    #[arg(long)]
    skip_judge: bool,
    /// Skip blind pairwise head-to-head arena matches (keep pointwise VLM, GenEval, DPG, Absence, OCR).
    #[arg(long)]
    skip_pairwise: bool,
    /// Disable position-swap `(A,B)` + `(B,A)` de-biasing in pairwise matches (default is ON).
    #[arg(long)]
    no_swap: bool,
    /// Render anonymized shuffled A/B/C PNG contact strips under `<out-dir>/blind_sheets/`.
    #[arg(long)]
    blind_sheets: bool,
    /// Fail loudly if a ref/edit item's reference image file is missing on disk.
    #[arg(long)]
    strict_refs: bool,
    /// Number of evenly spaced keyframes sampled per video clip (1..=32).
    #[arg(long, default_value_t = DEFAULT_VIDEO_KEYFRAMES)]
    video_keyframes: usize,
    /// Re-run items even if valid cached outputs already exist.
    #[arg(long)]
    overwrite: bool,
    /// Validate models, corpus, PE flags, and rewrite profiles without running any GPU jobs.
    #[arg(long)]
    dry_run: bool,
    /// Protocol metadata: git SHA.
    #[arg(long, default_value = "unknown")]
    git_sha: String,
    /// Protocol metadata: GPU model.
    #[arg(long, default_value = "unknown")]
    gpu: String,
}

pub(crate) fn create_unique_temp_project_dir(shard: Option<&str>) -> Result<tempfile::TempDir> {
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let shard_tag = shard
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| format!("_s{}", s.replace('/', "of")))
        .unwrap_or_default();
    let prefix = format!("cozy_eval_pe_{ts}_p{}{shard_tag}_", std::process::id());
    tempfile::Builder::new()
        .prefix(&prefix)
        .tempdir()
        .map_err(EvalError::Io)
}

impl PromptExpanderArgs {
    fn reject_retired_flags(&self) -> Result<()> {
        for (flag, is_set) in [
            ("--rewriter-url", self.rewriter_url.is_some()),
            ("--rewriter-api-key", self.rewriter_api_key.is_some()),
            ("--rewriter-machine", self.rewriter_machine.is_some()),
            ("--rewriter-target", self.rewriter_target.is_some()),
            ("--rewriter-model", self.rewriter_model.is_some()),
            ("--rewriter-lane", self.rewriter_lane.is_some()),
            ("--profile-overrides", self.profile_overrides.is_some()),
        ] {
            if is_set {
                return Err(EvalError::Config(format!(
                    "`{flag}` has been retired: `cozy-eval prompt-expander` Arm 3 now exercises Calcifer's real `POST /v1/projects/{{id}}/rewrite` and project-box pipeline (`--calcifer-url` / `--calcifer-project` / `--calcifer-token` or local `calcifer.lock`) instead of bypassing Calcifer."
                )));
            }
        }
        Ok(())
    }

    fn load_corpus(&self) -> Result<(PromptExpanderCorpus, PathBuf)> {
        if let Some(ref spec) = self.dataset {
            let (corpus, dir, pulled) =
                resolve_hub_prompt_expander_corpus(spec, self.corpus_file.as_deref())?;
            eprintln!(
                "Dataset {}{} ({}) materialized at {} ({} files, {} downloaded, {} cached)",
                pulled.dataset,
                pulled
                    .release
                    .as_deref()
                    .map(|r| format!("@{r}"))
                    .unwrap_or_default(),
                pulled.snapshot,
                dir.display(),
                pulled.total_files,
                pulled.downloaded_objects,
                pulled.cached_objects,
            );
            Ok((corpus, dir))
        } else if let Some(path) = self.corpus_file.as_deref() {
            let corpus = PromptExpanderCorpus::load_from_path(path)?;
            let dir = self.datasets_dir.clone().unwrap_or_else(|| {
                path.parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| PathBuf::from("."))
            });
            Ok((corpus, dir))
        } else {
            Err(EvalError::Config(
                "a prompt-expander dataset is required: pass `--dataset <org/name[@rev]>` from TensorHub (e.g. `--dataset fidika/kontext-bench@1.0.0` or `--dataset fidika/dpg-bench@1.0.0`), or `--corpus-file <path.json>` for local development"
                    .into(),
            ))
        }
    }

    pub(crate) fn run(self) -> Result<ExitCode> {
        self.reject_retired_flags()?;
        let (loaded_corpus, ds_dir) = self.load_corpus()?;

        let catalog = prompt_expander_model_catalog();
        let selected_models = resolve_prompt_expander_models(&self.models, &catalog)?;
        let cat_filter = self.categories.as_deref().map(parse_csv_list);
        let item_filter = self.items.as_deref().map(parse_csv_list);
        let mut filtered_items =
            loaded_corpus.filter_items(cat_filter.as_deref(), item_filter.as_deref());
        if let Some(ref shard_spec) = self.shard {
            let (shard_idx, shard_total) = parse_shard_spec(shard_spec)?;
            filtered_items = apply_item_shard(&filtered_items, Some((shard_idx, shard_total)));
        }
        if filtered_items.is_empty() {
            return Err(EvalError::Config(
                "no prompt-expander corpus items matched filters".into(),
            ));
        }

        let (_tmp_proj_guard, proj_dir) = match self.project_dir {
            Some(dir) => (None, dir),
            None => {
                let guard = create_unique_temp_project_dir(self.shard.as_deref())?;
                let path = guard.path().to_path_buf();
                (Some(guard), path)
            }
        };
        let parsed_vlm_preset = self.vlm.parse_preset()?;
        let clamped_vlm_batch = self.vlm.clamped_batch_size();

        // Connect to live Calcifer (`--calcifer-url` or local `calcifer.lock.holder`) and resolve/open
        // the project before any Arm 1 / Arm 2 GPU renders run.
        let calcifer_client: Option<CalciferRewriteHttpClient> = if self.dry_run || self.score_only
        {
            None
        } else {
            Some(CalciferRewriteHttpClient::connect(
                self.calcifer_url.as_deref(),
                self.calcifer_project.as_deref(),
                self.calcifer_token.as_deref(),
                &proj_dir,
                &self.cozy_bin,
                self.timeout,
            )?)
        };

        // Build optional VLM judge backend (defaults to `--machine` unless `--skip-judge` or `--dry-run`).
        let vlm_backend = if self.skip_judge || self.dry_run {
            None
        } else {
            self.vlm.connect(
                PathBuf::from(&self.cozy_bin),
                Some(proj_dir.clone()),
                self.vlm_model,
                self.machine.clone(),
            )?
        };

        // Load optional native Strassen scorers (PickScore_v1, CLIP-T, DINOv2-I; zero FaceID).
        let mut strassen_engine = None;
        let (clip_scorer, pickscore_scorer, dinov2_scorer) = if self.dry_run {
            (None, None, None)
        } else {
            let loaded = self.native_scorers.load(&mut strassen_engine)?;
            (loaded.clip, loaded.pickscore, loaded.dinov2)
        };
        let scorers = PromptExpanderScorers {
            pickscore: pickscore_scorer.as_ref(),
            clip: clip_scorer.as_ref(),
            dinov2: dinov2_scorer.as_ref(),
        };

        let pe_cfg = PromptExpanderConfig {
            cozy_bin: self.cozy_bin,
            project_dir: proj_dir,
            datasets_dir: ds_dir,
            results_dir: self.results_dir,
            out_dir: self.out_dir.clone(),
            machine: self.machine,
            lane: self.lane,
            seed_override: self.seed_override,
            megapixels_override: self.megapixels,
            timeout_secs: self.timeout,
            overwrite: self.overwrite,
            dry_run: self.dry_run,
            score_only: self.score_only,
            strict_refs: self.strict_refs,
            skip_pairwise: self.skip_pairwise,
            swap_debiasing: !self.no_swap,
            render_blind_sheets: self.blind_sheets,
            vlm_preset: parsed_vlm_preset,
            vlm_max_side: self.vlm_max_side,
            vlm_batch_size: clamped_vlm_batch,
            video_cfg: VideoEvalConfig {
                keyframe_count: self.video_keyframes.clamp(1, 32),
                ..VideoEvalConfig::default()
            },
            calcifer_client: calcifer_client.clone(),
            git_sha: self.git_sha,
            gpu_model: self.gpu,
        };

        let report = run_prompt_expander_benchmark_with_scorers(
            &selected_models,
            &filtered_items,
            &loaded_corpus.corpus_name,
            calcifer_client.as_ref(),
            vlm_backend.as_ref(),
            &scorers,
            &pe_cfg,
        )?;

        if let Some(ref warn) = report.self_judge_warning {
            eprintln!("warning: {warn}");
        }

        fs::create_dir_all(&self.out_dir)?;
        let json_path = self.out_dir.join("prompt_expander_report.json");
        let html_path = self.out_dir.join("prompt_expander_report.html");
        let md_path = self.out_dir.join("prompt_expander_report.md");

        save_prompt_expander_json(&report, &json_path)?;
        let md = render_prompt_expander_markdown(&report);
        fs::write(&md_path, &md)?;
        let html = render_prompt_expander_html(&report, &self.out_dir);
        fs::write(&html_path, html)?;

        println!(
            "Prompt-Expander Benchmark ({}) complete: {} model(s), {} item comparison(s) | verdict={} | wrote {}, {}, {}",
            if self.dry_run {
                "dry-run"
            } else if self.score_only {
                "score-only"
            } else {
                "live"
            },
            report.models.len(),
            report.records.len(),
            report.overall_ordering_verdict.as_str(),
            json_path.display(),
            html_path.display(),
            md_path.display(),
        );
        Ok(ExitCode::SUCCESS)
    }
}
