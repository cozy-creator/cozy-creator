use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::Args;
use strassen_media::{RgbImage, decode_image_file_rgb};

use cozy_eval::manifest::{ChangeKind, EvalItem, EvalLane, EvalTrack, ModelSpec};
use cozy_eval::metrics::MetricRegistry;
use cozy_eval::metrics::similarity::{
    ColorHistogramScorer, SubjectSimilarityScorer, compute_set_diversity,
};
use cozy_eval::metrics::ssim::{
    CopyPasteConfig, compute_copy_paste_report, compute_image_signal_stats,
};
use cozy_eval::metrics::video::{
    DEFAULT_VIDEO_KEYFRAMES, VideoEvalConfig, compute_video_face_id_consistency,
    evaluate_video_file, save_filmstrip_png,
};
use cozy_eval::metrics::vlm_judge::{CozyLlamaJudge, VieScoreJudge, VlmBatchItem, VlmBatchMedia};
use cozy_eval::protocols::{
    EvalProtocolMode, compute_protocol_reports, grade_dpg_item, grade_geneval_item, grade_ocr_item,
    parse_protocol_modes,
};
use cozy_eval::report::{EvalReport, render_markdown_scorecard, save_json_report};
use cozy_eval::runner::{RunRecord, is_valid_video_file, validate_target_label};
use cozy_eval::sheet::{ContactSheetConfig, generate_all_contact_sheets};
use cozy_eval::validity::{
    EvalProtocol, GateThresholds, ItemEvalScore, NullControlReport, aggregate_report, evaluate_gate,
};
use cozy_eval::{EvalError, Result};

use super::{
    NativeScorerArgs, SuiteArgs, VlmBackendArgs, discover_models, load_optional_face_id_scorer,
    parse_csv_list, resolve_tracks_for_suite,
};

#[derive(Debug, Args)]
pub(crate) struct ScoreArgs {
    #[command(flatten)]
    suite: SuiteArgs,
    /// Directory containing `<model>/<track>/<item_id>.{png,mp4}` results.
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
    /// Optional comma-separated tracks to score (`t2i,ref,edit,video`). Defaults to all tracks present in the loaded dataset.
    #[arg(long)]
    tracks: Option<String>,
    #[command(flatten)]
    vlm: VlmBackendArgs,
    /// Path to the `cozy` binary (used with `--vlm-machine`).
    #[arg(long, default_value = "cozy")]
    cozy_bin: PathBuf,
    /// Isolated scratch Cozy project directory for `--vlm-machine` (defaults to `<temp_dir>/cozy_eval_vlm_proj`).
    #[arg(long)]
    project_dir: Option<PathBuf>,
    /// Model name sent to `--vlm-url`.
    #[arg(long, default_value = "Qwen/Qwen2.5-VL-7B-Instruct")]
    vlm_model: String,
    #[command(flatten)]
    native_scorers: NativeScorerArgs,
    /// Comma-separated canonical benchmark protocol graders to enable (`dpg,ocr,geneval,gedit,vbench2,all`).
    #[arg(long)]
    protocol: Option<String>,
    /// Path to native Strassen YuNet face detector `.safetensors` weights.
    #[arg(long)]
    yunet_model: Option<PathBuf>,
    /// Path to native Strassen ArcFace embedder `.safetensors` weights.
    #[arg(long)]
    arcface_model: Option<PathBuf>,
    /// Directory containing `yunet*.safetensors` and `arcface*.safetensors` for auto-discovery.
    #[arg(long)]
    face_id_dir: Option<PathBuf>,
    /// Number of evenly spaced keyframes sampled per video clip (1..=32).
    #[arg(long, default_value_t = DEFAULT_VIDEO_KEYFRAMES)]
    video_keyframes: usize,
    /// Optional path to a `NullControlReport` JSON file to apply to the release gate.
    #[arg(long)]
    null_control: Option<PathBuf>,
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
}

enum PendingVlmMedia {
    Image(RgbImage),
    VideoFrames(Vec<RgbImage>),
    VideoFile(PathBuf),
}

struct PendingVlmJob<'a> {
    row_idx: usize,
    item: &'a EvalItem,
    media: PendingVlmMedia,
    reference: Option<RgbImage>,
}

fn flush_vlm_batch(
    judge: &VieScoreJudge<CozyLlamaJudge>,
    pending: &mut Vec<PendingVlmJob<'_>>,
    rows: &mut [ItemEvalScore],
    thresholds: &GateThresholds,
) -> Result<()> {
    if pending.is_empty() {
        return Ok(());
    }
    let batch_items: Vec<VlmBatchItem<'_>> = pending
        .iter()
        .map(|job| VlmBatchItem {
            item: job.item,
            media: match &job.media {
                PendingVlmMedia::Image(img) => VlmBatchMedia::Image(img),
                PendingVlmMedia::VideoFrames(frames) => VlmBatchMedia::VideoFrames(frames),
                PendingVlmMedia::VideoFile(path) => VlmBatchMedia::VideoFile(path),
            },
            reference: job.reference.as_ref(),
        })
        .collect();
    let outcomes = judge.judge_batch_results_with_components(&batch_items)?;
    for (job, outcome) in pending.drain(..).zip(outcomes) {
        match outcome {
            Ok((score, components)) => {
                rows[job.row_idx].vlm = Some(score);
                rows[job.row_idx].extra_metrics.extend(components);
                rows[job.row_idx].compute_failure_flags(thresholds);
            }
            Err(err) => {
                let row = &rows[job.row_idx];
                eprintln!(
                    "warning: skipping VLM score for `{}/{}/{}`: {err}",
                    row.model, row.track, row.item_id
                );
            }
        }
    }
    Ok(())
}

impl ScoreArgs {
    pub(crate) fn run(self) -> Result<ExitCode> {
        let parsed_vlm_preset = self.vlm.parse_preset()?;
        let clamped_vlm_batch = self.vlm.clamped_batch_size();
        let active_protocols: Vec<EvalProtocolMode> = match self.protocol.as_deref() {
            Some(csv) => parse_protocol_modes(csv)?,
            None => Vec::new(),
        };
        if let Some(ref csv) = self.models {
            for model in parse_csv_list(csv) {
                validate_target_label(&model)?;
            }
        }
        let vlm_backend =
            self.vlm
                .connect(self.cozy_bin, self.project_dir, self.vlm_model, None)?;
        let vlm_judge = vlm_backend.map(|b| VieScoreJudge::new(b).with_preset(parsed_vlm_preset));
        let (suite, ds_dir) = self.suite.load()?;
        let parsed_tracks = resolve_tracks_for_suite(self.tracks.as_deref(), &suite)?;
        let lane: EvalLane = self.eval_lane.parse()?;
        let filtered = suite.filter_items(Some(&parsed_tracks), None);
        let selected_models = match self.models {
            Some(csv) => parse_csv_list(&csv),
            None => discover_models(&self.results_dir),
        };
        if selected_models.is_empty() {
            return Err(EvalError::Config(format!(
                "no model result directories found in {}",
                self.results_dir.display()
            )));
        }
        for model in &selected_models {
            validate_target_label(model)?;
        }
        let catalog_by_name: BTreeMap<String, ModelSpec> = suite
            .model_catalog()
            .into_iter()
            .map(|spec| (spec.name.clone(), spec))
            .collect();

        let vlm_flush_chunk = if vlm_judge
            .as_ref()
            .is_some_and(|j| j.supports_native_video())
        {
            clamped_vlm_batch
        } else {
            1
        };

        let mut strassen_engine = None;
        let face_scorer = load_optional_face_id_scorer(
            self.yunet_model.as_deref(),
            self.arcface_model.as_deref(),
            self.face_id_dir.as_deref(),
            &mut strassen_engine,
        )?;
        let native = self.native_scorers.load(&mut strassen_engine)?;
        let clip_scorer = native.clip;
        let pickscore_scorer = native.pickscore;
        let dinov2_scorer = native.dinov2;

        let null_ctrl_report: Option<NullControlReport> = match self.null_control {
            Some(ref p) => {
                let raw = fs::read_to_string(p)?;
                Some(serde_json::from_str(&raw)?)
            }
            None => None,
        };

        let registry = MetricRegistry::with_builtin_cpu_metrics();
        let cp_cfg = CopyPasteConfig::default();
        let video_cfg = VideoEvalConfig {
            keyframe_count: self.video_keyframes.clamp(1, 32),
            ..VideoEvalConfig::default()
        };
        let thresholds = GateThresholds::default();
        let hist_scorer = ColorHistogramScorer::default();
        let mut warned_missing_ffmpeg = false;

        let mut rows = Vec::new();
        let mut decoded_outputs_by_model: BTreeMap<String, Vec<RgbImage>> = BTreeMap::new();
        let mut pending_vlm: Vec<PendingVlmJob<'_>> = Vec::new();

        for model in &selected_models {
            let mut current_track: Option<EvalTrack> = None;
            for &item in &filtered {
                if current_track.is_some_and(|t| t != item.track)
                    && let Some(ref judge) = vlm_judge
                {
                    flush_vlm_batch(judge, &mut pending_vlm, &mut rows, &thresholds)?;
                }
                current_track = Some(item.track);

                let item_dir = self.results_dir.join(model).join(item.track.as_str());
                let is_video_track = item.track == EvalTrack::VideoGeneration;
                let out_png = item_dir.join(format!("{}.png", item.id));
                let out_mp4 = item_dir.join(format!("{}.mp4", item.id));
                let meta_json = item_dir.join(format!("{}.meta.json", item.id));
                let run_meta: Option<RunRecord> = fs::read_to_string(&meta_json)
                    .ok()
                    .and_then(|s| serde_json::from_str(&s).ok());
                let ref_path = item.reference_path().map(|rel| ds_dir.join(rel));

                let media_present = if is_video_track {
                    is_valid_video_file(&out_mp4)
                } else {
                    out_png.is_file()
                };

                if !media_present
                    && catalog_by_name
                        .get(model)
                        .is_some_and(|spec| !spec.supports_item(item))
                {
                    continue;
                }

                let mut row = ItemEvalScore {
                    model: model.clone(),
                    track: item.track,
                    item_id: item.id.clone(),
                    category: item.category.clone(),
                    is_human: item.is_human,
                    expect_scene_change: item.expect_scene_change,
                    status: if media_present {
                        "ok".to_owned()
                    } else {
                        run_meta
                            .as_ref()
                            .map(|m| format!("{:?}", m.status).to_ascii_lowercase())
                            .unwrap_or_else(|| "missing".to_owned())
                    },
                    elapsed_s: run_meta.and_then(|m| m.elapsed_s),
                    output_image: (!is_video_track && out_png.is_file())
                        .then(|| out_png.to_string_lossy().into_owned()),
                    output_video: (is_video_track && media_present)
                        .then(|| out_mp4.to_string_lossy().into_owned()),
                    input_image: ref_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
                    signal: None,
                    video: None,
                    copy_paste: None,
                    face_id: None,
                    vlm: None,
                    subject_sim: None,
                    image_text_sim: None,
                    clip_i_sim: None,
                    clip_t_sim: None,
                    pick_score: None,
                    dinov2_i: None,
                    dinov2_subject_consistency: None,
                    dpg: None,
                    ocr: None,
                    geneval: None,
                    extra_metrics: BTreeMap::new(),
                    failure_flags: Vec::new(),
                };

                let mut vlm_media_for_row: Option<(PendingVlmMedia, Option<RgbImage>)> = None;

                if row.status == "ok" {
                    let ref_img = match ref_path.as_deref() {
                        Some(rp) if rp.is_file() => {
                            let (rw, rh, rdata) = decode_image_file_rgb(rp)?;
                            Some(RgbImage::new(rw as usize, rh as usize, rdata)?)
                        }
                        _ => None,
                    };

                    if is_video_track {
                        match evaluate_video_file(&out_mp4, &video_cfg) {
                            Ok(Some((mut vmetrics, keyframes))) => {
                                if let Some(first) = keyframes.first() {
                                    row.signal = Some(compute_image_signal_stats(first)?);
                                }
                                if let Some(ref scorer) = face_scorer {
                                    vmetrics.face_id_consistency =
                                        compute_video_face_id_consistency(
                                            &keyframes,
                                            ref_img.as_ref(),
                                            scorer,
                                        );
                                    if let (Some(r_img), Some(first)) =
                                        (ref_img.as_ref(), keyframes.first())
                                    {
                                        row.face_id = Some(scorer.score_pair(r_img, first));
                                    }
                                }
                                if let (Some(r_img), Some(first)) =
                                    (ref_img.as_ref(), keyframes.first())
                                {
                                    row.subject_sim =
                                        Some(hist_scorer.score_subject_pair(r_img, first)?);
                                    if let Some(ref clip) = clip_scorer {
                                        row.clip_i_sim =
                                            Some(clip.clip_image_similarity(r_img, first)?);
                                    }
                                    if let Some(ref dinov2) = dinov2_scorer {
                                        row.dinov2_i = Some(dinov2.dinov2_i(r_img, first)?);
                                    }
                                }
                                if let Some(ref dinov2) = dinov2_scorer
                                    && !keyframes.is_empty()
                                {
                                    let cons = dinov2.dinov2_video_consistency(&keyframes)?;
                                    vmetrics.dinov2_subject_consistency = Some(cons);
                                    row.dinov2_subject_consistency = Some(cons);
                                }
                                if let Some(ref clip) = clip_scorer
                                    && clip.has_text_encoder()
                                    && let Some(mid) = keyframes.get(keyframes.len() / 2)
                                {
                                    let sim = clip
                                        .clip_text_similarity(item.effective_prompt_plain(), mid)?;
                                    row.clip_t_sim = Some(sim);
                                    row.image_text_sim = Some(sim);
                                }
                                if let Some(ref ps) = pickscore_scorer
                                    && let Some(mid) = keyframes.get(keyframes.len() / 2)
                                {
                                    row.pick_score =
                                        Some(ps.pick_score(item.effective_prompt_plain(), mid)?);
                                }
                                // Cache horizontal filmstrip PNG for contact sheets & auditability.
                                let strip_path =
                                    item_dir.join(format!("{}.filmstrip.png", item.id));
                                let _ = save_filmstrip_png(&keyframes, 192, 0, 4, &strip_path);

                                if let Some(ref judge) = vlm_judge {
                                    let media = if judge.supports_native_video() {
                                        PendingVlmMedia::VideoFile(out_mp4.clone())
                                    } else {
                                        PendingVlmMedia::VideoFrames(keyframes)
                                    };
                                    vlm_media_for_row = Some((media, ref_img));
                                }
                                row.video = Some(vmetrics);
                            }
                            Ok(None) => {
                                if !warned_missing_ffmpeg {
                                    eprintln!(
                                        "warning: ffmpeg/ffprobe not found on PATH; skipping video frame/audio metric decoding"
                                    );
                                    warned_missing_ffmpeg = true;
                                }
                                if let Some(ref judge) = vlm_judge
                                    && judge.supports_native_video()
                                {
                                    vlm_media_for_row = Some((
                                        PendingVlmMedia::VideoFile(out_mp4.clone()),
                                        ref_img,
                                    ));
                                }
                            }
                            Err(_) => {
                                row.status = "decode_error".to_owned();
                            }
                        }
                    } else {
                        match decode_image_file_rgb(&out_png) {
                            Ok((ow, oh, odata)) => {
                                let out_img = RgbImage::new(ow as usize, oh as usize, odata)?;
                                row.signal = Some(compute_image_signal_stats(&out_img)?);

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
                                    if let Some(ref scorer) = face_scorer {
                                        row.face_id = Some(scorer.score_pair(r_img, &out_img));
                                    }
                                    if let Some(ref clip) = clip_scorer {
                                        row.clip_i_sim =
                                            Some(clip.clip_image_similarity(r_img, &out_img)?);
                                    }
                                    if let Some(ref dinov2) = dinov2_scorer {
                                        row.dinov2_i = Some(dinov2.dinov2_i(r_img, &out_img)?);
                                    }
                                }
                                if let Some(ref clip) = clip_scorer
                                    && clip.has_text_encoder()
                                {
                                    let sim = clip.clip_text_similarity(
                                        item.effective_prompt_plain(),
                                        &out_img,
                                    )?;
                                    row.clip_t_sim = Some(sim);
                                    row.image_text_sim = Some(sim);
                                }
                                if let Some(ref ps) = pickscore_scorer {
                                    row.pick_score = Some(
                                        ps.pick_score(item.effective_prompt_plain(), &out_img)?,
                                    );
                                }

                                if let Some(ref judge) = vlm_judge {
                                    if active_protocols.contains(&EvalProtocolMode::Dpg) {
                                        match grade_dpg_item(
                                            judge.backend(),
                                            item,
                                            &out_img,
                                            judge.max_side(),
                                        ) {
                                            Ok(res) => row.dpg = res,
                                            Err(err) => eprintln!(
                                                "warning: DPG-Bench grading failed for `{}/{}`: {err}",
                                                model, item.id
                                            ),
                                        }
                                    }
                                    let run_ocr = active_protocols.contains(&EvalProtocolMode::Ocr)
                                        || !item.expected_text.is_empty();
                                    if run_ocr {
                                        match grade_ocr_item(
                                            judge.backend(),
                                            item,
                                            &out_img,
                                            active_protocols.contains(&EvalProtocolMode::Ocr),
                                            judge.max_side(),
                                        ) {
                                            Ok(res) => row.ocr = res,
                                            Err(err) => eprintln!(
                                                "warning: OCR grading failed for `{}/{}`: {err}",
                                                model, item.id
                                            ),
                                        }
                                    }
                                    if active_protocols.contains(&EvalProtocolMode::GenEval) {
                                        match grade_geneval_item(
                                            judge.backend(),
                                            item,
                                            &out_img,
                                            judge.max_side(),
                                        ) {
                                            Ok(res) => row.geneval = res,
                                            Err(err) => eprintln!(
                                                "warning: GenEval grading failed for `{}/{}`: {err}",
                                                model, item.id
                                            ),
                                        }
                                    }
                                    vlm_media_for_row =
                                        Some((PendingVlmMedia::Image(out_img.clone()), ref_img));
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
                }

                row.compute_failure_flags(&thresholds);
                let row_idx = rows.len();
                rows.push(row);

                if let (Some(judge), Some((media, reference))) =
                    (vlm_judge.as_ref(), vlm_media_for_row)
                {
                    pending_vlm.push(PendingVlmJob {
                        row_idx,
                        item,
                        media,
                        reference,
                    });
                    if pending_vlm.len() >= vlm_flush_chunk {
                        flush_vlm_batch(judge, &mut pending_vlm, &mut rows, &thresholds)?;
                    }
                }
            }
            if let Some(ref judge) = vlm_judge {
                flush_vlm_batch(judge, &mut pending_vlm, &mut rows, &thresholds)?;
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
        let mut protocol = EvalProtocol::new(&suite.suite_name, lane, changes, self.seed);
        protocol.git_sha = self.git_sha;
        protocol.machine = self.machine;
        protocol.gpu_model = self.gpu;
        protocol.vlm_judge = vlm_judge
            .as_ref()
            .map(|j| j.backend_name().to_owned())
            .unwrap_or_else(|| "disabled".to_owned());
        if vlm_judge.is_some() {
            protocol.vlm_preset = parsed_vlm_preset.as_str().to_owned();
        }
        protocol.face_id_backend = if face_scorer.is_some() {
            "native-strassen-yunet-arcface".to_owned()
        } else {
            "disabled".to_owned()
        };
        protocol.clip_backend = clip_scorer
            .as_ref()
            .map(|c| c.backend_label().to_owned())
            .unwrap_or_else(|| "disabled".to_owned());
        if let Some(ref ps) = pickscore_scorer {
            protocol.pickscore_backend = ps.backend_label().to_owned();
        }
        if let Some(ref dinov2) = dinov2_scorer {
            protocol.dinov2_backend = dinov2.backend_label().to_owned();
        }
        protocol.metric_impls = registry.impl_versions();

        let aggregates = aggregate_report(&rows, &selected_models, &diversity_by_model);
        let gate = evaluate_gate(
            &protocol,
            &aggregates,
            &thresholds,
            null_ctrl_report.as_ref(),
        )?;
        let protocol_reports = compute_protocol_reports(&active_protocols, &rows, &selected_models);
        let report = EvalReport::build(
            protocol,
            selected_models.clone(),
            parsed_tracks,
            aggregates,
            gate,
            rows,
        )?
        .with_protocols(protocol_reports);

        fs::create_dir_all(&self.out_dir)?;
        let scores_path = self.out_dir.join("scores.json");
        let scorecard_path = self.out_dir.join("scorecard.md");
        save_json_report(&report, &scores_path)?;
        fs::write(&scorecard_path, render_markdown_scorecard(&report))?;

        let mut sheet_count = 0usize;
        if !self.no_sheets {
            let sheets = generate_all_contact_sheets(
                &suite.items,
                &selected_models,
                &ds_dir,
                &self.results_dir,
                &report.items,
                &self.out_dir.join("contact_sheets"),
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
}
