use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Args;
use sha2::{Digest, Sha256};
use strassen_media::{RgbImage, decode_image_file_rgb};

use cozy_eval::manifest::{ChangeKind, EvalItem, EvalLane, EvalTrack, ModelSpec};
use cozy_eval::metrics::MetricRegistry;
use cozy_eval::metrics::clip::{NativeClipScorer, clip_cosine_similarity};
use cozy_eval::metrics::dinov2::NativeDinov2Scorer;
use cozy_eval::metrics::similarity::{
    ColorHistogramScorer, DiversityAccumulator, SubjectSimilarityScorer,
};
use cozy_eval::metrics::ssim::{
    CopyPasteConfig, CopyPasteReport, compute_copy_paste_report, compute_image_signal_stats,
};
use cozy_eval::metrics::video::{
    DEFAULT_VIDEO_KEYFRAMES, VideoEvalConfig, compute_video_face_id_report_multi_ref,
    evaluate_video_file, paired_video_psnr, save_filmstrip_png,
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
    /// Directory containing baseline `<model>/<track>/<item_id>.{png,mp4}` outputs (required for `--eval-lane paired-parity`).
    #[arg(long)]
    baseline_results_dir: Option<PathBuf>,
    /// Actual change(s) under test. Paired parity requires an explicit post-latent declaration.
    #[arg(long = "change", value_enum, value_delimiter = ',')]
    changes: Vec<ChangeKind>,
    /// Explicit producer identity of the baseline renders (required for paired parity).
    #[arg(long)]
    baseline_machine: Option<String>,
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
    /// Producer of the candidate renders (must be explicit for paired parity).
    #[arg(long)]
    machine: Option<String>,
    /// Protocol metadata: GPU model.
    #[arg(long, default_value = "unknown")]
    gpu: String,
    /// Protocol metadata: RNG seed.
    #[arg(long, default_value_t = 42)]
    seed: u64,
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

/// Evaluate structural copy-paste similarity against EVERY input reference image in `refs` and
/// return the worst (highest-similarity / closest-copy) match so copying `ref_imgs[1..]` cannot
/// evade detection. Identical to single-ref when `refs.len() == 1`.
fn worst_copy_paste_across_refs(
    refs: &[RgbImage],
    output: &RgbImage,
    cfg: &CopyPasteConfig,
) -> Result<Option<CopyPasteReport>> {
    let mut worst: Option<CopyPasteReport> = None;
    for r_img in refs {
        let rep = compute_copy_paste_report(r_img, output, cfg)?;
        let replace = worst.as_ref().is_none_or(|w| {
            rep.ssim_luma
                .total_cmp(&w.ssim_luma)
                .then_with(|| rep.ms_ssim.total_cmp(&w.ms_ssim))
                .then_with(|| w.norm_l1.total_cmp(&rep.norm_l1))
                .then_with(|| rep.psnr_db.total_cmp(&w.psnr_db))
                .is_gt()
        });
        if replace {
            worst = Some(rep);
        }
    }
    Ok(worst)
}

/// Compute mean histogram subject similarity across ALL input references in `refs` so multi-ref
/// items evaluate fidelity to every reference rather than only `refs[0]`. Identical to single-ref
/// when `refs.len() == 1`.
fn mean_subject_sim_across_refs(
    scorer: &ColorHistogramScorer,
    refs: &[RgbImage],
    output: &RgbImage,
) -> Result<Option<f64>> {
    if refs.is_empty() {
        return Ok(None);
    }
    if refs.len() == 1 {
        return Ok(Some(scorer.score_subject_pair(&refs[0], output)?));
    }
    let mut sum = 0.0_f64;
    for r_img in refs {
        sum += scorer.score_subject_pair(r_img, output)?;
    }
    Ok(Some(round4(sum / (refs.len() as f64))))
}

/// Compute mean CLIP-I cosine similarity across ALL input references in `refs` (encoding `output`
/// once and averaging cosine similarity over all references so every referenced subject counts).
/// Identical to single-ref when `refs.len() == 1`.
fn mean_clip_i_across_refs(
    clip: &NativeClipScorer,
    refs: &[RgbImage],
    output: &RgbImage,
) -> Result<Option<f64>> {
    if refs.is_empty() {
        return Ok(None);
    }
    if refs.len() == 1 {
        return Ok(Some(clip.clip_image_similarity(&refs[0], output)?));
    }
    let emb_out = clip.encode_image_projected(output)?;
    let mut sum = 0.0_f64;
    for r_img in refs {
        let emb_ref = clip.encode_image_projected(r_img)?;
        sum += clip_cosine_similarity(&emb_ref, &emb_out)?;
    }
    Ok(Some(round4(sum / (refs.len() as f64))))
}

/// Compute mean DINOv2-I cosine similarity across ALL input references in `refs` (reusing one
/// `StepCtx` and encoding `output` once). Identical to single-ref when `refs.len() == 1`.
fn mean_dinov2_i_across_refs(
    dinov2: &NativeDinov2Scorer,
    refs: &[RgbImage],
    output: &RgbImage,
) -> Result<Option<f64>> {
    if refs.is_empty() {
        return Ok(None);
    }
    if refs.len() == 1 {
        return Ok(Some(dinov2.dinov2_i(&refs[0], output)?));
    }
    let ctx = dinov2.new_step_ctx()?;
    let emb_out: Vec<f64> = dinov2
        .extract_features_with_ctx(&ctx, output)?
        .into_iter()
        .map(f64::from)
        .collect();
    let mut sum = 0.0_f64;
    for r_img in refs {
        let emb_ref: Vec<f64> = dinov2
            .extract_features_with_ctx(&ctx, r_img)?
            .into_iter()
            .map(f64::from)
            .collect();
        sum += clip_cosine_similarity(&emb_ref, &emb_out)?;
    }
    Ok(Some(round4(sum / (refs.len() as f64))))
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
    references: Vec<RgbImage>,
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
            references: job.references.iter().collect(),
        })
        .collect();
    let outcomes = judge.judge_batch_results_with_components(&batch_items)?;
    for (job, outcome) in pending.drain(..).zip(outcomes) {
        match outcome {
            Ok((score, components)) => {
                rows[job.row_idx].vlm = Some(score);
                rows[job.row_idx].vlm_error = None;
                rows[job.row_idx].extra_metrics.extend(components);
                rows[job.row_idx].compute_failure_flags(thresholds);
            }
            Err(err) => {
                let row = &mut rows[job.row_idx];
                eprintln!(
                    "error: VLM judge failed for `{}/{}/{}`: {err}",
                    row.model, row.track, row.item_id
                );
                row.vlm = None;
                row.vlm_error = Some(err.to_string());
                row.compute_failure_flags(thresholds);
            }
        }
    }
    Ok(())
}

/// Validate any recorded provenance against the operator declarations. External
/// renders may have no Cozy receipts. A one-sided or stale receipt is never ignored.
fn paired_source(
    protocol: &EvalProtocol,
    model: &str,
    item: &EvalItem,
    baseline: &Path,
    candidate: &Path,
) -> Result<String> {
    let seed = item.seed.unwrap_or(protocol.seed);
    let receipt = |path: &Path, machine: &str| -> Result<Option<String>> {
        let meta = path.with_extension("meta.json");
        let bytes = match fs::read(&meta) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            result => result?,
        };
        #[derive(serde::Deserialize)]
        struct Receipt {
            #[serde(flatten)]
            run: RunRecord,
            render_key: String,
            output_sha256: String,
        }
        let receipt: Receipt = serde_json::from_slice(&bytes).map_err(|e| {
            EvalError::Manifest(format!(
                "invalid paired provenance in {} ({e})",
                meta.display()
            ))
        })?;
        let run = receipt.run;
        if !run.status.has_output()
            || run.seed != seed
            || run.model != model
            || run.track != item.track
            || run.item_id != item.id
            || run.machine.as_deref().is_some_and(|m| m != machine)
            || receipt.render_key.is_empty()
            || receipt.output_sha256.is_empty()
        {
            return Err(EvalError::Manifest(format!(
                "paired provenance disagrees with declared render in {}",
                meta.display()
            )));
        }
        Ok(Some(receipt.render_key))
    };
    cozy_eval::runner::verify_cached_output_digest(
        &baseline.with_extension("meta.json"),
        baseline,
    )?;
    let key = receipt(
        baseline,
        protocol.baseline_machine.as_deref().unwrap_or_default(),
    )?;
    if key != receipt(candidate, &protocol.machine)? {
        return Err(EvalError::Manifest(format!(
            "paired render inputs differ for {model}/{} (verify seed, references, lane and model)",
            item.id
        )));
    }
    let mut hash = Sha256::new();
    hash.update(serde_json_canonicalizer::to_vec(&(model, item, seed, key))?);
    let mut file = fs::File::open(baseline)?;
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
    }
    Ok(hex::encode(hash.finalize()))
}

impl ScoreArgs {
    pub(crate) fn run(self) -> Result<ExitCode> {
        self.native_scorers.validate_retired_flags()?;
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
        if lane == EvalLane::PairedParity && self.baseline_results_dir.is_none() {
            return Err(EvalError::Config(
                "--eval-lane paired-parity requires --baseline-results-dir <DIR> to compare candidate outputs against baseline outputs (never input references)"
                    .into(),
            ));
        }
        if let Some(ref base_dir) = self.baseline_results_dir
            && !base_dir.is_dir()
        {
            return Err(EvalError::Config(format!(
                "--baseline-results-dir does not exist or is not a directory: {}",
                base_dir.display()
            )));
        }
        let mut protocol = EvalProtocol::new(&suite.suite_name, lane, self.changes, self.seed);
        let mut paired_sources = Vec::new();
        if lane == EvalLane::PairedParity {
            protocol.declare_pair(
                self.machine.unwrap_or_default(),
                self.baseline_machine.unwrap_or_default(),
            )?;
        } else if let Some(machine) = self.machine {
            protocol.machine = machine;
        }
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

        let mut edit_policies = BTreeMap::new();
        let mut rows = Vec::new();
        let mut diversity: BTreeMap<String, DiversityAccumulator> = BTreeMap::new();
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

                if media_present {
                    let media_path = if is_video_track { &out_mp4 } else { &out_png };
                    cozy_eval::runner::verify_cached_output_digest(&meta_json, media_path)?;
                    if lane == EvalLane::PairedParity
                        && let Some(dir) = &self.baseline_results_dir
                    {
                        let reference = dir.join(model).join(item.track.as_str())
                            .join(media_path.file_name().expect("named output"));
                        if reference.is_file() {
                            paired_sources.push(paired_source(&protocol, model, item, &reference, media_path)?);
                        }
                    }
                }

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
                    expect_audio: item.expect_audio,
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
                    paired_parity: None,
                    face_id: None,
                    vlm: None,
                    vlm_error: None,
                    protocol_errors: BTreeMap::new(),
                    subject_sim: None,
                    image_text_sim: None,
                    clip_i_sim: None,
                    dinov2_i: None,
                    dinov2_subject_consistency: None,
                    dpg: None,
                    ocr: None,
                    geneval: None,
                    extra_metrics: BTreeMap::new(),
                    failure_flags: Vec::new(),
                };

                if item.edit_mask.is_some() {
                    row.extra_metrics.insert("edit_mask.required".into(), 1.0);
                }
                let mut vlm_media_for_row: Option<(PendingVlmMedia, Vec<RgbImage>)> = None;

                if row.status == "ok" {
                    let mut ref_imgs = Vec::new();
                    for rel in item.all_reference_paths() {
                        let p = std::path::Path::new(rel);
                        let full = if p.is_absolute() {
                            p.to_path_buf()
                        } else {
                            ds_dir.join(p)
                        };
                        if full.is_file() {
                            let (rw, rh, rdata) = decode_image_file_rgb(&full)?;
                            ref_imgs.push(RgbImage::new(rw as usize, rh as usize, rdata)?);
                        }
                    }

                    if is_video_track {
                        match evaluate_video_file(&out_mp4, &video_cfg) {
                            Ok(Some((mut vmetrics, keyframes))) => {
                                if let Some(first) = keyframes.first() {
                                    row.signal = Some(compute_image_signal_stats(first)?);
                                }
                                if item.is_human
                                    && let Some(ref scorer) = face_scorer
                                {
                                    let vf_report = compute_video_face_id_report_multi_ref(
                                        &keyframes,
                                        &ref_imgs,
                                        scorer,
                                    );
                                    vmetrics.face_id_consistency =
                                        vf_report.coverage_weighted_similarity;
                                    vmetrics.face_detection_coverage =
                                        Some(vf_report.face_detection_coverage);
                                    vmetrics.face_missed_frames =
                                        Some(vf_report.missed_face_frames);
                                    vmetrics.face_extra_frames = Some(vf_report.extra_face_frames);
                                    if !ref_imgs.is_empty()
                                        && let Some(first) = keyframes.first()
                                    {
                                        row.face_id =
                                            Some(scorer.score_multi_ref(&ref_imgs, first));
                                    }
                                }
                                if !ref_imgs.is_empty()
                                    && let Some(first) = keyframes.first()
                                {
                                    row.subject_sim = mean_subject_sim_across_refs(
                                        &hist_scorer,
                                        &ref_imgs,
                                        first,
                                    )?;
                                    if let Some(ref clip) = clip_scorer {
                                        row.clip_i_sim =
                                            mean_clip_i_across_refs(clip, &ref_imgs, first)?;
                                    }
                                    if let Some(ref dinov2) = dinov2_scorer {
                                        row.dinov2_i =
                                            mean_dinov2_i_across_refs(dinov2, &ref_imgs, first)?;
                                    }
                                }
                                if let Some(ref dinov2) = dinov2_scorer
                                    && !keyframes.is_empty()
                                {
                                    let cons = dinov2.dinov2_video_consistency(&keyframes)?;
                                    vmetrics.dinov2_subject_consistency = Some(cons);
                                    row.dinov2_subject_consistency = Some(cons);
                                }
                                // Cache horizontal filmstrip PNG for contact sheets & auditability.
                                let strip_path =
                                    item_dir.join(format!("{}.filmstrip.png", item.id));
                                let _ = save_filmstrip_png(&keyframes, 192, 0, 4, &strip_path);

                                if lane == EvalLane::PairedParity
                                    && let Some(ref base_dir) = self.baseline_results_dir
                                {
                                    let base_mp4 = base_dir
                                        .join(model)
                                        .join(item.track.as_str())
                                        .join(format!("{}.mp4", item.id));
                                    if !is_valid_video_file(&base_mp4) {
                                        row.status = "missing_baseline".to_owned();
                                    } else {
                                        match evaluate_video_file(&base_mp4, &video_cfg) {
                                            Ok(Some((_, base_keyframes)))
                                                if !base_keyframes.is_empty()
                                                    && base_keyframes.len() == keyframes.len() =>
                                            {
                                                let native = paired_video_psnr(&base_mp4, &out_mp4, &video_cfg)?;
                                                row.extra_metrics.insert("paired_native_psnr_db".into(), native);
                                                let mut worst_parity: Option<cozy_eval::CopyPasteReport> = None;
                                                for (bf, cf) in base_keyframes.iter().zip(&keyframes) {
                                                    if (bf.width, bf.height) != (cf.width, cf.height) {
                                                        return Err(EvalError::Metric("paired keyframe geometry mismatch".into()));
                                                    }
                                                    let rep = compute_copy_paste_report(bf, cf, &cp_cfg)?;
                                                    let replace = worst_parity
                                                        .as_ref()
                                                        .is_none_or(|w| rep.psnr_db < w.psnr_db);
                                                    if replace {
                                                        worst_parity = Some(rep);
                                                    }
                                                }
                                                row.paired_parity = worst_parity;
                                            }
                                            Ok(Some(_)) => {
                                                row.status = "baseline_decode_error".to_owned();
                                            }
                                            Ok(None) => {
                                                row.status = "video_uninspectable".to_owned();
                                            }
                                            Err(_) => {
                                                row.status = "baseline_decode_error".to_owned();
                                            }
                                        }
                                    }
                                }

                                if let Some(ref judge) = vlm_judge {
                                    let media = if judge.supports_native_video() {
                                        PendingVlmMedia::VideoFile(out_mp4.clone())
                                    } else {
                                        PendingVlmMedia::VideoFrames(keyframes)
                                    };
                                    vlm_media_for_row = Some((media, ref_imgs));
                                }
                                row.video = Some(vmetrics);
                            }
                            Ok(None) => {
                                if !warned_missing_ffmpeg {
                                    eprintln!(
                                        "error: ffmpeg/ffprobe not found on PATH; cannot inspect video `{}` (failing closed)",
                                        out_mp4.display()
                                    );
                                    warned_missing_ffmpeg = true;
                                }
                                row.status = "video_uninspectable".to_owned();
                            }
                            Err(_) => {
                                row.status = "decode_error".to_owned();
                            }
                        }
                    } else {
                        match decode_image_file_rgb(&out_png) {
                            Ok((ow, oh, odata)) => {
                                let out_img = RgbImage::new(ow as usize, oh as usize, odata)?;
                                diversity.entry(model.clone()).or_default().observe(&out_img)?;
                                row.signal = Some(compute_image_signal_stats(&out_img)?);
                                if let Some(mask) = &item.edit_mask {
                                    // A missing primary must never shift an extra reference into its place.
                                    if ref_imgs.len() != item.all_reference_paths().len() {
                                        return Err(EvalError::Manifest(format!(
                                            "item {} has missing edit references", item.id
                                        )));
                                    }
                                    let source = ref_imgs.first().ok_or_else(|| {
                                        EvalError::Manifest(format!("item {} needs an edit source", item.id))
                                    })?;
                                    mask.measure(&ds_dir, source, &out_img, &mut row.extra_metrics)?;
                                    let policy = (mask, source.width, source.height, Sha256::digest(&source.data).to_vec());
                                    if let Some(previous) = edit_policies.insert(item.id.as_str(), policy.clone())
                                        && previous != policy
                                    {
                                        return Err(EvalError::Manifest(format!(
                                            "item {} edit source changed while scoring", item.id
                                        )));
                                    }
                                }

                                if lane == EvalLane::PairedParity {
                                    if let Some(ref base_dir) = self.baseline_results_dir {
                                        let base_png = base_dir
                                            .join(model)
                                            .join(item.track.as_str())
                                            .join(format!("{}.png", item.id));
                                        if !base_png.is_file() {
                                            row.status = "missing_baseline".to_owned();
                                        } else {
                                            match decode_image_file_rgb(&base_png) {
                                                Ok((bw, bh, bdata)) => {
                                                    if (bw, bh) != (ow, oh) {
                                                        return Err(EvalError::Metric(format!(
                                                            "paired geometry mismatch for {model}/{} ({bw}x{bh} vs {ow}x{oh})",
                                                            item.id
                                                        )));
                                                    }
                                                    let base_img = RgbImage::new(
                                                        bw as usize,
                                                        bh as usize,
                                                        bdata,
                                                    )?;
                                                    let native = cozy_eval::compute_psnr(&base_img, &out_img)?;
                                                    row.extra_metrics.insert("paired_native_psnr_db".into(), native);
                                                    let parity = compute_copy_paste_report(
                                                        &base_img, &out_img, &cp_cfg,
                                                    )?;
                                                    row.paired_parity = Some(parity);
                                                }
                                                Err(_) => {
                                                    row.status = "baseline_decode_error".to_owned();
                                                }
                                            }
                                        }
                                    }
                                } else if !ref_imgs.is_empty() {
                                    if (item.track == EvalTrack::ImageEdit || item.expect_scene_change)
                                        && cozy_eval::metrics::edit_probe::verbatim_input_copy(&ref_imgs, &out_img)
                                    {
                                        row.extra_metrics.insert("verbatim_input_copy".into(), 1.0);
                                    }
                                    row.copy_paste = worst_copy_paste_across_refs(
                                        &ref_imgs, &out_img, &cp_cfg,
                                    )?;
                                    row.subject_sim = mean_subject_sim_across_refs(
                                        &hist_scorer,
                                        &ref_imgs,
                                        &out_img,
                                    )?;
                                    if item.is_human
                                        && let Some(ref scorer) = face_scorer
                                    {
                                        row.face_id =
                                            Some(scorer.score_multi_ref(&ref_imgs, &out_img));
                                    }
                                    if let Some(ref clip) = clip_scorer {
                                        row.clip_i_sim =
                                            mean_clip_i_across_refs(clip, &ref_imgs, &out_img)?;
                                    }
                                    if let Some(ref dinov2) = dinov2_scorer {
                                        row.dinov2_i =
                                            mean_dinov2_i_across_refs(dinov2, &ref_imgs, &out_img)?;
                                    }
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
                                            Err(err) => {
                                                eprintln!(
                                                    "error: DPG-Bench grading failed for `{}/{}`: {err}",
                                                    model, item.id
                                                );
                                                row.protocol_errors
                                                    .insert("dpg".to_owned(), err.to_string());
                                            }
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
                                            Err(err) => {
                                                eprintln!(
                                                    "error: OCR grading failed for `{}/{}`: {err}",
                                                    model, item.id
                                                );
                                                row.protocol_errors
                                                    .insert("ocr".to_owned(), err.to_string());
                                            }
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
                                            Err(err) => {
                                                eprintln!(
                                                    "error: GenEval grading failed for `{}/{}`: {err}",
                                                    model, item.id
                                                );
                                                row.protocol_errors
                                                    .insert("geneval".to_owned(), err.to_string());
                                            }
                                        }
                                    }
                                    vlm_media_for_row =
                                        Some((PendingVlmMedia::Image(out_img), ref_imgs));
                                }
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

                if let (Some(judge), Some((media, references))) =
                    (vlm_judge.as_ref(), vlm_media_for_row)
                {
                    pending_vlm.push(PendingVlmJob {
                        row_idx,
                        item,
                        media,
                        references,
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

        let diversity_by_model = diversity.into_iter().filter_map(|(model, set)| {
            let report = set.report();
            (report.sample_count >= 2).then_some((model, report))
        }).collect();

        if !paired_sources.is_empty() {
            paired_sources.sort_unstable();
            protocol.paired_source = Some(hex::encode(Sha256::digest(paired_sources.concat())));
        }
        protocol.git_sha = self.git_sha;
        protocol.gpu_model = self.gpu;
        protocol.vlm_judge = vlm_judge
            .as_ref()
            .map(|j| j.backend_name().to_owned())
            .unwrap_or_else(|| "disabled".to_owned());
        if vlm_judge.is_some() {
            protocol.vlm_preset = parsed_vlm_preset.as_str().to_owned();
        }
        protocol.face_id_backend = if face_scorer.is_some() {
            "native-strassen-yunet-arcface-coverage-v2".to_owned()
        } else {
            "disabled".to_owned()
        };
        protocol.clip_backend = clip_scorer
            .as_ref()
            .map(|c| c.backend_label().to_owned())
            .unwrap_or_else(|| "disabled".to_owned());
        if let Some(ref dinov2) = dinov2_scorer {
            protocol.dinov2_backend = dinov2.backend_label().to_owned();
        }
        protocol.metric_impls = registry.impl_versions();
        protocol.metric_impls.insert("edit_copy".into(), "exact-rgb-or-judge@1".into());
        protocol.metric_impls.insert("ocr_exact".into(), "disjoint-spans@1".into());
        if dinov2_scorer.is_some() {
            protocol.metric_impls.insert("dinov2_resize".into(), "hf-bit-floor@1".into());
        }

        if !edit_policies.is_empty() {
            let stamp = Sha256::digest(serde_json::to_vec(&edit_policies)?);
            protocol.metric_impls.insert(
                "edit_mask".into(),
                format!("native-cie76@1:{}", hex::encode(stamp)),
            );
        }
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
