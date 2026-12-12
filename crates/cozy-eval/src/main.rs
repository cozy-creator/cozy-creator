//! `cozy-eval` CLI binary — zero-Python native Rust quality benchmark runner, scorer,
//! contact-sheet generator, regression comparator, and fine-tune/training trajectory analyzer.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use strassen_media::{RgbImage, decode_image_file_rgb};

use cozy_eval::manifest::{
    BenchmarkSuite, ChangeKind, EvalLane, EvalTrack, default_benchmark_suite,
    default_model_catalog, resolve_hub_dataset, resolve_models,
};
use cozy_eval::metrics::similarity::{
    ColorHistogramScorer, SubjectSimilarityScorer, compute_set_diversity,
};
use cozy_eval::metrics::ssim::{
    CopyPasteConfig, compute_copy_paste_report, compute_image_signal_stats,
};
use cozy_eval::metrics::vlm_judge::{CozyLlamaJudge, VieScoreJudge};
use cozy_eval::metrics::MetricRegistry;
use cozy_eval::report::{
    EvalReport, load_json_report, render_comparison_markdown, render_markdown_scorecard,
    render_trajectory_markdown, save_json_report,
};
use cozy_eval::runner::{CheckpointTarget, RunRecord, RunnerConfig, run_suite};
use cozy_eval::sheet::{ContactSheetConfig, generate_all_contact_sheets};
use cozy_eval::validity::{
    CheckpointPoint, ComparisonConfig, EvalProtocol, EvalSeries, GateThresholds, ItemEvalScore,
    Verdict, aggregate_report, analyze_trajectory, compare_reports, evaluate_gate,
};
use cozy_eval::{EvalError, Result};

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
enum Commands {
    /// List supported Cozy image models in the built-in benchmark catalog.
    ListModels {
        /// Include non-primary turbo/base variant aliases.
        #[arg(long)]
        all: bool,
        /// Emit machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
    /// Execute real `cozy run` jobs across models/checkpoints and benchmark tracks.
    Run {
        /// Optional path to a benchmark manifest JSON (defaults to built-in 32-item suite).
        #[arg(long)]
        manifest: Option<PathBuf>,
        /// Comma-separated model names, `all` (11 primary), or `all-variants`.
        #[arg(long, default_value = "all")]
        models: String,
        /// Comma-separated tracks (`t2i,ref,edit,video`).
        #[arg(long, default_value = "t2i,ref,edit")]
        tracks: String,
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
        /// Base directory for resolving relative dataset reference paths.
        #[arg(long, conflicts_with = "dataset")]
        datasets_dir: Option<PathBuf>,
        /// TensorHub dataset reference (`<org>/<name>[@<release|sha256:...>]`) to pull, verify, and materialize into the local cache.
        #[arg(long, value_name = "ORG/NAME[@REV]", conflicts_with = "datasets_dir")]
        dataset: Option<String>,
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
    },
    /// Score rendered outputs (signal integrity, SSIM/MS-SSIM, verbatim-copy guard, optional VLM judge)
    /// and emit JSON + Markdown scorecard + optional PNG contact sheets.
    Score {
        /// Optional path to a benchmark manifest JSON (defaults to built-in 32-item suite).
        #[arg(long)]
        manifest: Option<PathBuf>,
        /// Base directory for resolving relative dataset reference paths.
        #[arg(long, conflicts_with = "dataset")]
        datasets_dir: Option<PathBuf>,
        /// TensorHub dataset reference (`<org>/<name>[@<release|sha256:...>]`) to pull, verify, and materialize into the local cache.
        #[arg(long, value_name = "ORG/NAME[@REV]", conflicts_with = "datasets_dir")]
        dataset: Option<String>,
        /// Directory containing `<model>/<track>/<item_id>.png` results.
        #[arg(long, default_value = "eval_results")]
        results_dir: PathBuf,
        /// Output directory for `scores.json`, `scorecard.md`, and `contact_sheets/`.
        #[arg(long, default_value = "eval_reports")]
        out_dir: PathBuf,
        /// Evaluation lane (`quality-benchmark`, `paired-parity`, `training-trajectory`).
        #[arg(long, default_value = "quality-benchmark")]
        eval_lane: String,
        /// Optional comma-separated models to score (defaults to all subdirs in `--results-dir`).
        #[arg(long)]
        models: Option<String>,
        /// Comma-separated tracks to score.
        #[arg(long, default_value = "t2i,ref,edit")]
        tracks: String,
        /// Native `cozy-llama` IPC socket path for VIEScore VLM judging (e.g. Qwen2.5-VL-7B).
        #[arg(long)]
        vlm_socket: Option<PathBuf>,
        /// Device spec passed to `cozy-llama` IPC (`cuda:0` or `cpu`).
        #[arg(long, default_value = "cuda:0")]
        vlm_devices: String,
        /// OpenAI-compatible HTTP base URL for VIEScore VLM judging (e.g. `http://127.0.0.1:8080/v1`).
        #[arg(long)]
        vlm_url: Option<String>,
        /// Model name sent to `--vlm-url`.
        #[arg(long, default_value = "Qwen/Qwen2.5-VL-7B-Instruct")]
        vlm_model: String,
        /// Optional API key for `--vlm-url` (falls back to `COZY_EVAL_VLM_API_KEY`).
        #[arg(long)]
        vlm_api_key: Option<String>,
        /// Skip generating PNG contact sheets.
        #[arg(long)]
        no_sheets: bool,
        /// Protocol metadata: git SHA.
        #[arg(long, default_value = "unknown")]
        git_sha: String,
        /// Protocol metadata: machine name.
        #[arg(long, default_value = "local")]
        machine: String,
        /// Protocol metadata: GPU model.
        #[arg(long, default_value = "unknown")]
        gpu: String,
        /// Protocol metadata: RNG seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Generate paired PNG contact sheets from a results directory and optional `scores.json`.
    Sheet {
        /// Optional path to a benchmark manifest JSON (defaults to built-in 32-item suite).
        #[arg(long)]
        manifest: Option<PathBuf>,
        /// Base directory for resolving relative dataset reference paths.
        #[arg(long, conflicts_with = "dataset")]
        datasets_dir: Option<PathBuf>,
        /// TensorHub dataset reference (`<org>/<name>[@<release|sha256:...>]`) to pull, verify, and materialize into the local cache.
        #[arg(long, value_name = "ORG/NAME[@REV]", conflicts_with = "datasets_dir")]
        dataset: Option<String>,
        /// Directory containing `<model>/<track>/<item_id>.png` results.
        #[arg(long, default_value = "eval_results")]
        results_dir: PathBuf,
        /// Optional path to `scores.json` for metric badge overlays.
        #[arg(long)]
        scores: Option<PathBuf>,
        /// Output directory for generated PNG contact sheets.
        #[arg(long, default_value = "eval_reports/contact_sheets")]
        out_dir: PathBuf,
        /// Optional comma-separated models to render.
        #[arg(long)]
        models: Option<String>,
    },
    /// Compare a baseline and candidate `scores.json` report for regressions & CI release gates.
    Compare {
        /// Path to baseline `scores.json`.
        #[arg(long)]
        baseline: PathBuf,
        /// Path to candidate `scores.json`.
        #[arg(long)]
        candidate: PathBuf,
        /// Optional output path for Markdown diff report.
        #[arg(long)]
        out_md: Option<PathBuf>,
        /// Optional output path for JSON diff report.
        #[arg(long)]
        out_json: Option<PathBuf>,
        /// Maximum tolerated VIEScore O drop before failing.
        #[arg(long, default_value_t = 0.5)]
        max_drop: f64,
        /// Allow comparing reports with mismatched suite or lane (emits warning instead of error).
        #[arg(long)]
        allow_protocol_mismatch: bool,
        /// Exit with non-zero code when the comparison verdict is `FAIL`.
        #[arg(long)]
        fail_on_regression: bool,
    },
    /// Analyze a multi-checkpoint fine-tuning / LoRA / training series for Pareto frontier and
    /// overfitting / mode-collapse alerts.
    Trajectory {
        /// Name of the training/fine-tune series.
        #[arg(long, default_value = "checkpoint-sweep")]
        name: String,
        /// Repeatable `<label>:<step>:<scores.json>` entries (e.g. `base:0:base.json`, `step_500:500:s500.json`).
        #[arg(long = "checkpoint", required = true)]
        checkpoints: Vec<String>,
        /// Optional model key inside each `scores.json` (defaults to the first model in each file).
        #[arg(long)]
        model: Option<String>,
        /// Optional output path for Markdown trajectory report.
        #[arg(long)]
        out_md: Option<PathBuf>,
        /// Optional output path for JSON trajectory report.
        #[arg(long)]
        out_json: Option<PathBuf>,
    },
}

fn main() -> ExitCode {
    match run_cli() {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn load_suite_and_datasets_dir(
    manifest: Option<&Path>,
    datasets_dir: Option<&Path>,
    dataset: Option<&str>,
) -> Result<(BenchmarkSuite, PathBuf)> {
    if let Some(spec) = dataset {
        let (suite, dir, pulled) = resolve_hub_dataset(spec, manifest)?;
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
        return Ok((suite, dir));
    }
    match manifest {
        Some(path) => {
            let suite = BenchmarkSuite::load_from_path(path)?;
            let dir = datasets_dir.map(Path::to_path_buf).unwrap_or_else(|| {
                path.parent()
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| PathBuf::from("."))
            });
            Ok((suite, dir))
        }
        None => Ok((
            default_benchmark_suite(),
            datasets_dir
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from(".")),
        )),
    }
}

fn parse_tracks(csv: &str) -> Result<Vec<EvalTrack>> {
    let mut out = Vec::new();
    for part in csv.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let track: EvalTrack = part.parse()?;
        if !out.contains(&track) {
            out.push(track);
        }
    }
    if out.is_empty() {
        return Err(EvalError::Config("at least one track must be specified".into()));
    }
    Ok(out)
}

fn parse_csv_list(csv: &str) -> Vec<String> {
    csv.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

fn parse_model_overrides(raw: &[String]) -> Result<BTreeMap<String, String>> {
    let mut map = BTreeMap::new();
    for entry in raw {
        let Some((k, v)) = entry.split_once('=') else {
            return Err(EvalError::Config(format!(
                "invalid --model-override `{entry}` (expected `slot=ref`)"
            )));
        };
        map.insert(k.trim().to_owned(), v.trim().to_owned());
    }
    Ok(map)
}

fn discover_models(results_dir: &Path) -> Vec<String> {
    let Ok(entries) = fs::read_dir(results_dir) else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .flatten()
        .filter(|e| e.path().is_dir())
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    names.sort();
    names
}

fn run_cli() -> Result<ExitCode> {
    let cli = Cli::parse();

    match cli.command {
        Commands::ListModels { all, json } => {
            let catalog: Vec<_> = default_model_catalog()
                .into_iter()
                .filter(|m| all || m.primary)
                .collect();
            if json {
                println!("{}", serde_json::to_string_pretty(&catalog)?);
            } else {
                println!("{:<20} {:<30} {:<12} Notes", "Model", "Target", "PromptField");
                println!("{}", "-".repeat(92));
                for m in &catalog {
                    println!(
                        "{:<20} {:<30} {:<12} {}",
                        m.name, m.target, m.prompt_field, m.notes
                    );
                }
            }
            Ok(ExitCode::SUCCESS)
        }

        Commands::Run {
            manifest,
            models,
            tracks,
            items,
            machine,
            lane,
            seed,
            megapixels,
            timeout,
            project_dir,
            datasets_dir,
            dataset,
            results_dir,
            cozy_bin,
            model_overrides,
            lora_overrides,
            label,
            step,
            overwrite,
            dry_run,
        } => {
            let (suite, ds_dir) = load_suite_and_datasets_dir(
                manifest.as_deref(),
                datasets_dir.as_deref(),
                dataset.as_deref(),
            )?;
            let catalog = suite.model_catalog();
            let selected_models = resolve_models(&models, &catalog)?;
            if label.is_some() && selected_models.len() > 1 {
                return Err(EvalError::Config(
                    "--label can only be used when running a single model (otherwise outputs would collide)".into(),
                ));
            }
            let parsed_tracks = parse_tracks(&tracks)?;
            let item_ids = items.as_deref().map(parse_csv_list);
            let filtered = suite.filter_items(Some(&parsed_tracks), item_ids.as_deref());
            if filtered.is_empty() {
                return Err(EvalError::Config("no benchmark items matched filters".into()));
            }
            let extra_overrides = parse_model_overrides(&model_overrides)?;
            let targets: Vec<CheckpointTarget> = selected_models
                .into_iter()
                .map(|m| CheckpointTarget {
                    label: label.clone().unwrap_or_else(|| m.name.clone()),
                    step,
                    model: m,
                })
                .collect();

            let cfg = RunnerConfig {
                cozy_bin,
                project_dir: project_dir
                    .unwrap_or_else(|| std::env::temp_dir().join("cozy_eval_proj")),
                datasets_dir: ds_dir,
                results_dir: results_dir.clone(),
                machine,
                lane,
                seed,
                megapixels_override: megapixels,
                timeout_secs: timeout,
                overwrite,
                dry_run,
                extra_model_overrides: extra_overrides,
                extra_lora_overrides: lora_overrides,
            };

            let log = run_suite(&targets, &filtered, &cfg)?;
            if dry_run {
                println!(
                    "Dry-run verified {} jobs across {} target(s) and {} item(s).",
                    log.total,
                    log.models.len(),
                    filtered.len()
                );
                for rec in log.records.iter().take(6) {
                    println!("  {} | {}/{} -> {}", rec.model, rec.track, rec.item_id, rec.cmd.join(" "));
                }
            } else {
                println!(
                    "Run complete: total={} ok={} skipped={} failed={} (log: {})",
                    log.total,
                    log.ok,
                    log.skipped_existing,
                    log.failed,
                    results_dir.join("run_log.json").display()
                );
            }
            Ok(ExitCode::SUCCESS)
        }

        Commands::Score {
            manifest,
            datasets_dir,
            dataset,
            results_dir,
            out_dir,
            eval_lane,
            models,
            tracks,
            vlm_socket,
            vlm_devices,
            vlm_url,
            vlm_model,
            vlm_api_key,
            no_sheets,
            git_sha,
            machine,
            gpu,
            seed,
        } => {
            let (suite, ds_dir) = load_suite_and_datasets_dir(
                manifest.as_deref(),
                datasets_dir.as_deref(),
                dataset.as_deref(),
            )?;
            let lane: EvalLane = eval_lane.parse()?;
            let parsed_tracks = parse_tracks(&tracks)?;
            let filtered = suite.filter_items(Some(&parsed_tracks), None);
            let selected_models = match models {
                Some(csv) => parse_csv_list(&csv),
                None => discover_models(&results_dir),
            };
            if selected_models.is_empty() {
                return Err(EvalError::Config(format!(
                    "no model result directories found in {}",
                    results_dir.display()
                )));
            }

            let vlm_judge = if let Some(sock) = vlm_socket {
                Some(VieScoreJudge::new(CozyLlamaJudge::from_ipc(sock, vlm_devices)))
            } else if let Some(url) = vlm_url {
                let key = vlm_api_key.or_else(|| std::env::var("COZY_EVAL_VLM_API_KEY").ok());
                Some(VieScoreJudge::new(CozyLlamaJudge::from_openai_http(
                    url, vlm_model, key,
                )))
            } else {
                None
            };

            let registry = MetricRegistry::with_builtin_cpu_metrics();
            let cp_cfg = CopyPasteConfig::default();
            let thresholds = GateThresholds::default();
            let hist_scorer = ColorHistogramScorer::default();

            let mut rows = Vec::new();
            let mut decoded_outputs_by_model: BTreeMap<String, Vec<RgbImage>> = BTreeMap::new();

            for model in &selected_models {
                for &item in &filtered {
                    let out_png = results_dir
                        .join(model)
                        .join(item.track.as_str())
                        .join(format!("{}.png", item.id));
                    let meta_json = results_dir
                        .join(model)
                        .join(item.track.as_str())
                        .join(format!("{}.meta.json", item.id));
                    let run_meta: Option<RunRecord> = fs::read_to_string(&meta_json)
                        .ok()
                        .and_then(|s| serde_json::from_str(&s).ok());
                    let ref_path = item.reference_path().map(|rel| ds_dir.join(rel));

                    let mut row = ItemEvalScore {
                        model: model.clone(),
                        track: item.track,
                        item_id: item.id.clone(),
                        category: item.category.clone(),
                        is_human: item.is_human,
                        expect_scene_change: item.expect_scene_change,
                        status: if out_png.is_file() {
                            "ok".to_owned()
                        } else {
                            run_meta
                                .as_ref()
                                .map(|m| format!("{:?}", m.status).to_ascii_lowercase())
                                .unwrap_or_else(|| "missing".to_owned())
                        },
                        elapsed_s: run_meta.and_then(|m| m.elapsed_s),
                        output_image: out_png
                            .is_file()
                            .then(|| out_png.to_string_lossy().into_owned()),
                        input_image: ref_path
                            .as_ref()
                            .map(|p| p.to_string_lossy().into_owned()),
                        signal: None,
                        copy_paste: None,
                        face_id: None,
                        vlm: None,
                        subject_sim: None,
                        image_text_sim: None,
                        extra_metrics: BTreeMap::new(),
                        failure_flags: Vec::new(),
                    };

                    if row.status == "ok" {
                        match decode_image_file_rgb(&out_png) {
                            Ok((ow, oh, odata)) => {
                                let out_img = RgbImage::new(ow as usize, oh as usize, odata)?;
                                row.signal = Some(compute_image_signal_stats(&out_img)?);

                                let ref_img = match ref_path.as_deref() {
                                    Some(rp) if rp.is_file() => {
                                        let (rw, rh, rdata) = decode_image_file_rgb(rp)?;
                                        Some(RgbImage::new(rw as usize, rh as usize, rdata)?)
                                    }
                                    _ => None,
                                };

                                if let Some(ref r_img) = ref_img {
                                    row.copy_paste = Some(compute_copy_paste_report(
                                        r_img,
                                        &out_img,
                                        item.track,
                                        item.expect_scene_change,
                                        &cp_cfg,
                                    )?);
                                    row.subject_sim =
                                        Some(hist_scorer.score_subject_pair(r_img, &out_img)?);
                                }

                                if let Some(ref judge) = vlm_judge {
                                    row.vlm = Some(judge.judge_item(
                                        item,
                                        &out_img,
                                        ref_img.as_ref(),
                                    )?);
                                }

                                decoded_outputs_by_model
                                    .entry(model.clone())
                                    .or_default()
                                    .push(out_img);
                            }
                            Err(_) => {
                                row.status = "decode_error".to_owned();
                            }
                        }
                    }

                    row.compute_failure_flags(&thresholds);
                    rows.push(row);
                }
            }

            let mut diversity_by_model = BTreeMap::new();
            for (model, imgs) in &decoded_outputs_by_model {
                if imgs.len() >= 2 {
                    let refs: Vec<&RgbImage> = imgs.iter().collect();
                    diversity_by_model.insert(model.clone(), compute_set_diversity(&refs)?);
                }
            }

            let changes = match lane {
                EvalLane::PairedParity => vec![ChangeKind::PostLatent],
                EvalLane::QualityBenchmark => vec![ChangeKind::NewWeights],
                EvalLane::TrainingTrajectory => vec![ChangeKind::LoraOrFinetune],
            };
            let mut protocol = EvalProtocol::new(&suite.suite_name, lane, changes, seed);
            protocol.git_sha = git_sha;
            protocol.machine = machine;
            protocol.gpu_model = gpu;
            protocol.vlm_judge = vlm_judge
                .as_ref()
                .map(|j| j.backend_name().to_owned())
                .unwrap_or_else(|| "disabled".to_owned());
            protocol.metric_impls = registry.impl_versions();

            let aggregates = aggregate_report(&rows, &selected_models, &diversity_by_model);
            let gate = evaluate_gate(&protocol, &aggregates, &thresholds, None)?;
            let report = EvalReport::build(
                protocol,
                selected_models.clone(),
                parsed_tracks,
                aggregates,
                gate,
                rows,
            )?;

            fs::create_dir_all(&out_dir)?;
            let scores_path = out_dir.join("scores.json");
            let scorecard_path = out_dir.join("scorecard.md");
            save_json_report(&report, &scores_path)?;
            fs::write(&scorecard_path, render_markdown_scorecard(&report))?;

            let mut sheet_count = 0usize;
            if !no_sheets {
                let sheets = generate_all_contact_sheets(
                    &suite.items,
                    &selected_models,
                    &ds_dir,
                    &results_dir,
                    &report.items,
                    &out_dir.join("contact_sheets"),
                    &ContactSheetConfig::default(),
                )?;
                sheet_count = sheets.len();
            }

            println!(
                "Scored {} model(s) ({} items) | verdict={:?} | wrote {}, {} (+{} contact sheets)",
                report.models.len(),
                report.items.len(),
                report.gate.verdict,
                scores_path.display(),
                scorecard_path.display(),
                sheet_count
            );
            Ok(ExitCode::SUCCESS)
        }

        Commands::Sheet {
            manifest,
            datasets_dir,
            dataset,
            results_dir,
            scores,
            out_dir,
            models,
        } => {
            let (suite, ds_dir) = load_suite_and_datasets_dir(
                manifest.as_deref(),
                datasets_dir.as_deref(),
                dataset.as_deref(),
            )?;
            let eval_rows = match scores {
                Some(ref p) if p.is_file() => load_json_report(p)?.items,
                _ => Vec::new(),
            };
            let selected_models = match models {
                Some(csv) => parse_csv_list(&csv),
                None => {
                    let from_scores: BTreeSet<String> =
                        eval_rows.iter().map(|r| r.model.clone()).collect();
                    if !from_scores.is_empty() {
                        from_scores.into_iter().collect()
                    } else {
                        discover_models(&results_dir)
                    }
                }
            };
            let written = generate_all_contact_sheets(
                &suite.items,
                &selected_models,
                &ds_dir,
                &results_dir,
                &eval_rows,
                &out_dir,
                &ContactSheetConfig::default(),
            )?;
            println!(
                "Generated {} contact sheet PNG(s) in {}",
                written.len(),
                out_dir.display()
            );
            Ok(ExitCode::SUCCESS)
        }

        Commands::Compare {
            baseline,
            candidate,
            out_md,
            out_json,
            max_drop,
            allow_protocol_mismatch,
            fail_on_regression,
        } => {
            let base = load_json_report(&baseline)?;
            let cand = load_json_report(&candidate)?;
            let cfg = ComparisonConfig {
                max_vlm_overall_drop: max_drop,
                strict_protocol_match: !allow_protocol_mismatch,
                ..ComparisonConfig::default()
            };
            let cmp = compare_reports(&base, &cand, &cfg)?;
            let md = render_comparison_markdown(&cmp);
            if let Some(p) = out_md {
                if let Some(parent) = p.parent()
                    && !parent.as_os_str().is_empty()
                {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&p, &md)?;
            }
            if let Some(p) = out_json {
                if let Some(parent) = p.parent()
                    && !parent.as_os_str().is_empty()
                {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&p, serde_json::to_string_pretty(&cmp)? + "\n")?;
            }
            print!("{md}");
            if fail_on_regression && cmp.verdict == Verdict::Fail {
                Ok(ExitCode::FAILURE)
            } else {
                Ok(ExitCode::SUCCESS)
            }
        }

        Commands::Trajectory {
            name,
            checkpoints,
            model,
            out_md,
            out_json,
        } => {
            let mut points = Vec::new();
            for spec in checkpoints {
                let mut parts = spec.splitn(3, ':');
                let label = parts
                    .next()
                    .ok_or_else(|| EvalError::Config(format!("invalid --checkpoint `{spec}`")))?;
                let step_str = parts
                    .next()
                    .ok_or_else(|| EvalError::Config(format!("invalid --checkpoint `{spec}`")))?;
                let path_str = parts
                    .next()
                    .ok_or_else(|| EvalError::Config(format!("invalid --checkpoint `{spec}`")))?;
                let step: u64 = step_str.parse().map_err(|_| {
                    EvalError::Config(format!("invalid step `{step_str}` in `{spec}`"))
                })?;
                let report = load_json_report(Path::new(path_str))?;
                let agg = match &model {
                    Some(m) => report.aggregates.get(m).ok_or_else(|| {
                        EvalError::Config(format!("model `{m}` not found in `{path_str}`"))
                    })?,
                    None => report.aggregates.values().next().ok_or_else(|| {
                        EvalError::Config(format!("report `{path_str}` has no model aggregates"))
                    })?,
                };
                points.push(CheckpointPoint::from_aggregate(label, step, agg));
            }

            let series = EvalSeries {
                series_name: name,
                checkpoints: points,
            };
            let traj = analyze_trajectory(&series);
            let md = render_trajectory_markdown(&traj);
            if let Some(p) = out_md {
                if let Some(parent) = p.parent()
                    && !parent.as_os_str().is_empty()
                {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&p, &md)?;
            }
            if let Some(p) = out_json {
                if let Some(parent) = p.parent()
                    && !parent.as_os_str().is_empty()
                {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&p, serde_json::to_string_pretty(&traj)? + "\n")?;
            }
            print!("{md}");
            Ok(ExitCode::SUCCESS)
        }
    }
}
