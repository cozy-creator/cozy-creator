//! Self-contained interactive 5-tab HTML benchmark report generator and direct `cozy-eval`
//! quality scoring integration.
//!
//! Emits `<out_dir>/{index.html, report-data.json, assets/}` covering:
//! 1. **Overview & GPU Matrix** (KPI cards + 7-GPU `B200 / H100 / RTX 5090 / RTX 4090 / RTX 5070 Ti /
//!    RTX 3090 / RTX 3060` + `RTX PRO 6000` speed matrix + Kernel Dispatch Alerts)
//! 2. **Cozy vs fal.ai** (side-by-side images, lightbox zoom, `cozy-eval` scores, rationales, latency
//!    delta, kernel telemetry)
//! 3. **Cozy vs Old Cozy & Prompt Enhancers** (Old Cozy vs Current Cozy + 3-arm `Raw` / `Official PE`
//!    / `Qwen-4 PE` with rewritten prompt diffs, rewrite+render timings, `cozy-eval` quality)
//! 4. **Cozy vs ComfyUI (7 GPUs)** (GPU & verdict filters, precision notes, speedup badges,
//!    expandable Kernel/GEMM/StepGraph/Varena telemetry inspector)
//! 5. **Kernel Matrix (Speed × Quality)** (per-`(GPU, Model, Case)` exact vs lossy attention kernel
//!    comparison with warm median `exec_s`/`e2e_s`, speedup vs `cudnn9`, observed Strassen telemetry,
//!    SSIM/MS-SSIM/PSNR + VIEScore delta vs exact `cudnn9` reference, visual side-by-side previews,
//!    and data-driven fastest exact + quality-gated fastest lossy winner badges).

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use strassen_media::{RgbImage, decode_image_file_rgb};

use super::arms::{self, ArmsCase};
use super::cache::{BenchCache, eval_cache_key, kernel_ref_cache_key};
use super::kept;
use super::words;
use super::schema::{
    BenchEvalScore, CacheRecord, EXACT_KERNEL_MIN_SSIM, EXACT_REF_KERNEL_ID, GPU_PROFILES,
    KERNEL_SETTINGS, KernelRefComparison, KernelSettingSpec, LOSSY_QUALITY_FLOOR_SSIM,
    LOSSY_QUALITY_FLOOR_VIE_DELTA, ModelBenchSpec, PromptCase, compare_semver_versions,
    default_model_specs, find_kernel_setting, gpu_profile, normalize_gpu_id,
    normalize_kernel_setting_id,
};
use crate::manifest::EvalItem;
use crate::metrics::clip::{NativeClipScorer, clip_cosine_similarity};
use crate::metrics::dinov2::NativeDinov2Scorer;
use crate::metrics::edit_probe::verbatim_input_copy;
use crate::metrics::face_id::NativeFaceIdScorer;
use crate::metrics::ssim::{
    CopyPasteConfig, CopyPasteReport, compute_copy_paste_report, compute_image_signal_stats,
};
use crate::metrics::video::{
    VIDEO_IDENTITY_PROTOCOL_FRAMES, VideoEvalConfig, VideoExtractionOutcome,
    compute_video_face_id_report_multi_ref, compute_video_motion_amplitude, extract_video_data,
};
use crate::metrics::vlm_judge::{VieScoreJudge, VlmBatchItem, VlmBatchMedia, VlmJudgeBackend};
use crate::protocols::{grade_dpg_item, grade_geneval_item, grade_ocr_item, resolve_dpg_questions, score_ocr_targets};
use crate::{EvalError, Result};

/// Optional native & VLM scorers plugged directly into [`generate_report`] to populate
/// [`BenchEvalScore`] entries via `cozy-eval`'s own scoring pipeline.
#[derive(Default)]
pub struct BenchScorers {
    vlm_judge: Option<VieScoreJudge<Box<dyn VlmJudgeBackend>>>,
    face_id: Option<NativeFaceIdScorer>,
    clip: Option<NativeClipScorer>,
    dinov2: Option<NativeDinov2Scorer>,
    native_inputs: Vec<String>,
    native_device: Option<&'static str>,
    // A judge backend name does not establish immutable model weights.
    // Reuse VLM results for this invocation's sweep and report only.
    judged: RefCell<BTreeMap<String, BenchEvalScore>>,
}

impl BenchScorers {
    pub fn none() -> Self {
        Self::default()
    }

    pub fn new(vlm_judge: Option<VieScoreJudge<Box<dyn VlmJudgeBackend>>>) -> Self {
        Self {
            vlm_judge,
            ..Self::default()
        }
    }

    pub fn with_native(
        mut self,
        face: Option<NativeFaceIdScorer>,
        clip: Option<NativeClipScorer>,
        dino: Option<NativeDinov2Scorer>,
        files: &[&Path],
        cuda: bool,
    ) -> Result<Self> {
        self.face_id = face;
        self.clip = clip;
        self.dinov2 = dino;
        self.native_inputs = files
            .iter()
            .map(|p| BenchCache::input_digest(p))
            .collect::<Result<_>>()?;
        self.native_device = (!self.native_inputs.is_empty()
            || self.face_id.is_some()
            || self.clip.is_some()
            || self.dinov2.is_some())
        .then_some(if cuda { "cuda" } else { "cpu" });
        Ok(self)
    }

    pub fn judge_tag(&self) -> String {
        json!({
            "judge": self.vlm_judge.as_ref().map(|j| (
                j.backend_name(), j.preset().as_str(), j.max_side(), j.max_tokens(),
                j.supports_native_video(),
            )),
            "face": self.face_id.as_ref().map(|_| "reference-coverage-v3"),
            "clip": self.clip.as_ref().map(|c| c.backend_label()),
            "dino": self.dinov2.as_ref().map(|c| c.backend_label()),
            "inputs": self.native_inputs,
            "device": self.native_device,
            "frames": VIDEO_IDENTITY_PROTOCOL_FRAMES,
        })
        .to_string()
    }

    fn coverage(&self, scores: &BTreeMap<String, BenchEvalScore>, skipped: bool) -> Value {
        // Count distinct scored records so missing references or detector misses never fabricate 0.
        let metric = |configured: bool, get: fn(&BenchEvalScore) -> Option<f64>| {
            let measured = scores
                .values()
                .filter_map(get)
                .filter(|v| v.is_finite())
                .count();
            json!({"configured": configured, "measured_records": measured})
        };
        let vlm_enabled = !skipped && self.vlm_judge.is_some();
        let native_inputs: &[String] = if skipped { &[] } else { &self.native_inputs };
        json!({
            "skipped": skipped,
            "vlm_enabled": vlm_enabled,
            "native_device": if skipped { None } else { self.native_device },
            "native_input_sha256s": native_inputs,
            "ssim": metric(!skipped, |s| s.ssim.or(s.target_ssim)),
            "face_id": metric(!skipped && self.face_id.is_some(), |s| s.face_id),
            "clip_i": metric(!skipped && self.clip.is_some(), |s| s.clip_i),
            "dinov2_i": metric(!skipped && self.dinov2.is_some(), |s| s.dinov2_i),
        })
    }
}

/// Configuration for [`generate_report`].
#[derive(Debug, Clone)]
pub struct BenchReportConfig {
    pub title: String,
    pub current_version: Option<String>,
    pub old_version: Option<String>,
    pub skip_eval: bool,
    pub rescore: bool,
    /// Also write the page that shows the arms without their names.
    pub blind: bool,
    pub cases: Vec<PromptCase>,
}

impl Default for BenchReportConfig {
    fn default() -> Self {
        Self {
            title: "Cozy Creator — Benchmark & Quality Checking Report".to_owned(),
            current_version: None,
            old_version: None,
            skip_eval: false,
            rescore: false,
            blind: false,
            cases: Vec::new(),
        }
    }
}

/// Summary returned after generating a report bundle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeneratedReportSummary {
    pub out_dir: PathBuf,
    pub index_html: PathBuf,
    pub data_json: PathBuf,
    pub assets_copied: usize,
    pub evals_computed: usize,
    pub fal_pairs: usize,
    pub regression_cases: usize,
    pub comfy_cells: usize,
    pub comfy_speed_wins: usize,
    pub comfy_speed_losses: usize,
    /// Cells without a speed verdict, as the two arms' files have different sizes.
    #[serde(default)]
    pub comfy_sizes_differ: usize,
    pub kernel_alerts: usize,
    pub kernel_sweep_groups: usize,
    pub kernel_sweep_runs: usize,
    #[serde(default)]
    pub blind_cases: usize,
    #[serde(default)]
    pub integrity_warnings: Vec<String>,
}

/// Resolve existing reference image paths for `rec`, checking cache-relative `blobs/...` paths
/// and absolute paths on `rec.ref_paths` first, then falling back cleanly to `case.ref_paths`
/// (loaded from the benchmark dataset/suite) whenever any recorded path is missing or stale.
pub fn resolve_record_ref_paths(
    cache: &BenchCache,
    rec: &CacheRecord,
    case: Option<&PromptCase>,
) -> Vec<PathBuf> {
    let resolve_all = |paths: &[String]| -> Option<Vec<PathBuf>> {
        if paths.is_empty() {
            return None;
        }
        let mut out = Vec::with_capacity(paths.len());
        for rp in paths {
            let p = cache.blob_abs_path(rp);
            if p.is_file() {
                out.push(p);
            } else {
                return None;
            }
        }
        Some(out)
    };

    if let Some(found) = resolve_all(&rec.ref_paths) {
        return found;
    }
    if let Some(c) = case
        && let Some(found) = resolve_all(&c.ref_paths)
    {
        return found;
    }
    rec.ref_paths
        .iter()
        .map(|rp| cache.blob_abs_path(rp))
        .filter(|p| p.is_file())
        .collect()
}

/// Score a single cached media record using `cozy-eval`'s own pipeline and cache the result.
pub fn score_record_if_needed(
    cache: &BenchCache,
    rec: &CacheRecord,
    case: Option<&PromptCase>,
    scorers: &BenchScorers,
    rescore: bool,
) -> Result<Option<(BenchEvalScore, bool)>> {
    let Some(ref sha) = rec.output_sha256 else {
        return Ok(None);
    };
    let Some(ref rel_blob) = rec.output_blob else {
        return Ok(None);
    };
    let blob_path = cache.blob_abs_path(rel_blob);
    if !blob_path.is_file() {
        return Ok(None);
    }

    let is_video = rec.media_kind.eq_ignore_ascii_case("video");
    let is_human_case = case.is_some_and(|c| c.is_human);
    if is_video && scorers.vlm_judge.is_none() && !(is_human_case && scorers.face_id.is_some()) {
        return Ok(None);
    }

    let prompt_orig = if !rec.prompt_original.is_empty() {
        rec.prompt_original.as_str()
    } else if let Some(c) = case {
        c.prompt.as_str()
    } else {
        ""
    };
    let resolved_ref_paths = resolve_record_ref_paths(cache, rec, case);
    let effective_ref_sha256s = resolved_ref_paths
        .iter()
        .map(|p| BenchCache::input_digest(p))
        .collect::<Result<Vec<_>>>()?;
    let target_paths = case.map(|c| c.expected_outputs.as_slice()).unwrap_or_default();
    let resolved_target_paths: Vec<_> = target_paths.iter().map(|p| cache.blob_abs_path(p)).collect();
    let target_shas = resolved_target_paths
        .iter()
        .map(|p| BenchCache::input_digest(p))
        .collect::<Result<Vec<_>>>()?;
    if BenchCache::input_digest(&blob_path)? != *sha
        || resolved_ref_paths.len() < rec.ref_paths.len()
        || (!rec.ref_sha256s.is_empty() && rec.ref_sha256s != effective_ref_sha256s)
        || case.is_some_and(|c| {
            (c.requires_references() && resolved_ref_paths.is_empty())
                || c.ref_paths.len() > resolved_ref_paths.len()
        })
    {
        return Err(EvalError::Metric(format!(
            "{}: missing or changed media",
            rec.cache_key
        )));
    }

    let seeded = rec.metadata.get("v010_ocr_text").and_then(Value::as_str);
    let expect_ocr = !is_video
        && case.is_some_and(|c| !c.expected_text.is_empty())
        && (scorers.vlm_judge.is_some() || seeded.is_some());
    let asks = |questions: fn(&EvalItem) -> bool| {
        !is_video && scorers.vlm_judge.is_some() && case.and_then(|c| c.item.as_ref()).is_some_and(questions)
    };
    let expect_geneval = asks(|item| !item.geneval_constraints.is_empty());
    let expect_dpg = asks(|item| !resolve_dpg_questions(item).is_empty());
    let judge_tag = json!({
        "scorers": scorers.judge_tag(), "case": case, "media": rec.media_kind,
        "targets": target_shas, "seeded_ocr": seeded,
    })
    .to_string();
    let ekey = eval_cache_key(sha, &rec.case_id, prompt_orig, &effective_ref_sha256s, &judge_tag)?;
    let has_refs = !resolved_ref_paths.is_empty();
    let complete = |s: &BenchEvalScore| {
        (scorers.vlm_judge.is_none() || (s.viescore_o.is_some() && s.viescore_sc.is_some()))
            && (!expect_ocr || (s.ocr_exact.is_some() && s.ocr_fuzzy.is_some()))
            && (!expect_geneval || s.geneval.is_some())
            && (!expect_dpg || s.dpg.is_some())
            && (!is_human_case
                || scorers.face_id.is_none()
                || !has_refs
                || s.face_id.is_some()
                || s.face_detection_coverage.is_some()
                || s.failure_flags.iter().any(|f| f == "missing_face"))
            && (is_video
                || ((!has_refs
                    || (s.ssim.is_some()
                        && (scorers.clip.is_none() || s.clip_i.is_some())
                        && (scorers.dinov2.is_none() || s.dinov2_i.is_some())))
                    && (target_paths.is_empty() || s.target_ssim.is_some())))
    };
    let judged = scorers.vlm_judge.is_some();
    if !rescore {
        let hit = if judged {
            scorers.judged.borrow().get(&ekey).cloned()
        } else {
            cache.get_eval(&ekey)?
        };
        if let Some(score) = hit.filter(&complete) {
            return Ok(Some((score, false)));
        }
    }
    let finish = |score: BenchEvalScore| -> Result<_> {
        if !complete(&score) {
            return Err(EvalError::Metric(format!(
                "{}: missing requested score",
                rec.cache_key
            )));
        }
        if judged {
            scorers.judged.borrow_mut().insert(ekey, score.clone());
        } else {
            cache.put_eval(&ekey, &score)?;
        }
        Ok(Some((score, true)))
    };

    // Decode available reference images once for both video and image scoring paths.
    let mut ref_imgs = Vec::new();
    for p in &resolved_ref_paths {
        let (w, h, data) = decode_image_file_rgb(p)?;
        ref_imgs.push(RgbImage::new(w as usize, h as usize, data)?);
    }

    // Native VLM judging + 16-frame multi-ref FaceID & motion check for video blobs.
    if is_video {
        let mut score = BenchEvalScore::default();
        let is_human = case.is_some_and(|c| c.is_human);
        if is_human
            && let Some(ref face) = scorers.face_id
        {
            let vcfg = VideoEvalConfig {
                keyframe_count: VIDEO_IDENTITY_PROTOCOL_FRAMES,
                ..VideoEvalConfig::default()
            };
            if let Ok(VideoExtractionOutcome::Extracted(vdata)) =
                extract_video_data(&blob_path, &vcfg)
            {
                let (motion, is_static) = if ref_imgs.is_empty() {
                    // Frame-zero consistency is not reference identity.
                    let motion = compute_video_motion_amplitude(&vdata.keyframes)?;
                    (motion.motion_amplitude, motion.is_static_video)
                } else {
                    let vf = compute_video_face_id_report_multi_ref(&vdata.keyframes, &ref_imgs, face);
                    if let Some(reason) = vf.error {
                        return Err(EvalError::Metric(format!("{}: {reason}", rec.cache_key)));
                    }
                    let target = vf.target.ok_or_else(|| {
                        EvalError::Metric(format!("{}: missing reference FaceID", rec.cache_key))
                    })?;
                    score.face_id = target.similarity;
                    if target.status == crate::metrics::face_id::FaceIdStatus::MissingFaceInOutput {
                        score.failure_flags.push("missing_face".into());
                    }
                    score.face_detection_coverage = Some(vf.face_detection_coverage);
                    if vf.sampled_frames > 0 && vf.face_detection_coverage < 0.5 {
                        score.failure_flags.push("low_face_detection_coverage".to_owned());
                    }
                    (vf.motion_amplitude, vf.is_static_video)
                };
                score.video_motion_amplitude = Some(motion);
                if is_static {
                    score.failure_flags.push("static_video".to_owned());
                }
            }
        }
        if let Some(ref judge) = scorers.vlm_judge {
            let synthetic_case;
            let eval_case = match case {
                Some(c) => c,
                None => {
                    synthetic_case = PromptCase {
                        id: rec.case_id.clone(),
                        title: rec.case_id.clone(),
                        category: "video".to_owned(),
                        media_kind: "video".to_owned(),
                        prompt: prompt_orig.to_owned(),
                        cozy_prompt: None,
                        ref_paths: resolved_ref_paths
                            .iter()
                            .map(|p| p.to_string_lossy().into_owned())
                            .collect(),
                        ref_roles: Vec::new(),
                        seed: rec.seed.unwrap_or(42),
                        width: rec.width,
                        height: rec.height,
                        aspect_ratio: None,
                        duration_s: None,
                        expect_audio: false,
                        is_human: false,
                        expect_scene_change: false,
                        expected_text: Vec::new(),
                        expected_outputs: Vec::new(),
                        item: None,
                    };
                    &synthetic_case
                }
            };
            let eval_item = eval_case.to_eval_item();
            let ref_refs: Vec<&RgbImage> = ref_imgs.iter().collect();
            let batch = [VlmBatchItem {
                item: &eval_item,
                media: VlmBatchMedia::VideoFile(&blob_path),
                references: ref_refs,
            }];
            if let Ok(outcomes) = judge.judge_batch_results_with_components(&batch)
                && let Some(Ok((vie, _components))) = outcomes.into_iter().next()
            {
                score.viescore_sc = Some(round2(vie.sc));
                score.viescore_pq = vie.pq.map(round2);
                score.viescore_o = Some(round2(vie.overall));
                score.vlm_rationale = Some(vie.rationale);
                score.copy_paste_detected = Some(vie.copy_paste_detected);
                if vie.copy_paste_detected
                    && !score
                        .failure_flags
                        .iter()
                        .any(|f| f == "copy_paste_detected")
                {
                    score.failure_flags.push("copy_paste_detected".to_owned());
                }
            }
        }
        return finish(score);
    }

    let (w, h, rgb) = match decode_image_file_rgb(&blob_path) {
        Ok(decoded) => decoded,
        Err(_) => return Ok(None),
    };
    let out_img = RgbImage::new(w as usize, h as usize, rgb)?;

    let mut score = BenchEvalScore::default();

    // 1. Signal integrity check (always free, pure Rust).
    if let Ok(sig) = compute_image_signal_stats(&out_img)
        && sig.is_degenerate
    {
        score.failure_flags.push("degenerate_signal".to_owned());
    }

    // 2. Evaluate Wang-2004 SSIM / 5-scale MS-SSIM / PSNR / anti-copy-paste guard /
    //    multi-ref FaceID / CLIP-I / DINOv2-I across ALL reference images.
    let check_copy_paste_guard = case.is_some_and(|c| {
        c.expect_scene_change || (0..ref_imgs.len()).any(|i| c.is_edit_reference(i))
    });
    if !ref_imgs.is_empty() {
        // A byte-identical copy of any input, whatever its role, never exercised the model.
        let verbatim_copy = verbatim_input_copy(&ref_imgs, &out_img);
        score.verbatim_input_copy = verbatim_copy;
        if check_copy_paste_guard || verbatim_copy {
            score.copy_paste_detected = Some(verbatim_copy);
        }
        if verbatim_copy {
            score.failure_flags.push("copy_paste_detected".to_owned());
        }
        let cp_cfg = CopyPasteConfig::default();
        let mut worst_cp: Option<CopyPasteReport> = None;
        for r_img in &ref_imgs {
            if let Ok(cp) = compute_copy_paste_report(r_img, &out_img, &cp_cfg) {
                let replace = worst_cp.as_ref().is_none_or(|w| {
                    cp.ssim_luma
                        .total_cmp(&w.ssim_luma)
                        .then_with(|| cp.ms_ssim.total_cmp(&w.ms_ssim))
                        .then_with(|| w.norm_l1.total_cmp(&cp.norm_l1))
                        .then_with(|| cp.psnr_db.total_cmp(&w.psnr_db))
                        .is_gt()
                });
                if replace {
                    worst_cp = Some(cp);
                }
            }
        }
        if let Some(cp) = worst_cp {
            score.ssim = Some(round4(cp.ssim_luma));
            score.ms_ssim = Some(round4(cp.ms_ssim));
            score.psnr_db = Some(round2(cp.psnr_db));
        }
        let is_human = case.is_some_and(|c| c.is_human);
        if is_human
            && let Some(ref face) = scorers.face_id
        {
            let fid = face.score_multi_ref(&ref_imgs, &out_img);
            score.face_id = fid.similarity.map(round4);
            if fid.status == crate::metrics::face_id::FaceIdStatus::MissingFaceInOutput {
                score.failure_flags.push("missing_face".into());
            }
        }
        if let Some(ref clip) = scorers.clip {
            if ref_imgs.len() == 1 {
                if let Ok(sim) = clip.clip_image_similarity(&ref_imgs[0], &out_img) {
                    score.clip_i = Some(round4(sim));
                }
            } else if let Ok(emb_out) = clip.encode_image_projected(&out_img) {
                let mut sum = 0.0_f64;
                let mut ok_n = 0usize;
                for r_img in &ref_imgs {
                    if let Ok(emb_ref) = clip.encode_image_projected(r_img)
                        && let Ok(sim) = clip_cosine_similarity(&emb_ref, &emb_out)
                    {
                        sum += sim;
                        ok_n += 1;
                    }
                }
                if ok_n == ref_imgs.len() {
                    score.clip_i = Some(round4(sum / (ok_n as f64)));
                }
            }
        }
        if let Some(ref dino) = scorers.dinov2 {
            if ref_imgs.len() == 1 {
                if let Ok(sim) = dino.dinov2_i(&ref_imgs[0], &out_img) {
                    score.dinov2_i = Some(round4(sim));
                }
            } else if let Ok(out_f32) = dino.extract_features(&out_img) {
                let emb_out: Vec<f64> = out_f32.into_iter().map(f64::from).collect();
                let mut sum = 0.0_f64;
                let mut ok_n = 0usize;
                for r_img in &ref_imgs {
                    if let Ok(ref_f32) = dino.extract_features(r_img) {
                        let emb_ref: Vec<f64> = ref_f32.into_iter().map(f64::from).collect();
                        if let Ok(sim) = clip_cosine_similarity(&emb_ref, &emb_out) {
                            sum += sim;
                            ok_n += 1;
                        }
                    }
                }
                if ok_n == ref_imgs.len() {
                    score.dinov2_i = Some(round4(sum / (ok_n as f64)));
                }
            }
        }
    }

    // 2b. Grade generated output against desired/expected target outputs (`expected_outputs`)
    //     when supplied by the benchmark dataset.
    if !resolved_target_paths.is_empty() {
        let cp_cfg = CopyPasteConfig::default();
        let mut best_target: Option<CopyPasteReport> = None;
        for tp in &resolved_target_paths {
            let (tw, th, trgb) = decode_image_file_rgb(tp)?;
            let t_img = RgbImage::new(tw as usize, th as usize, trgb)?;
            let cp = compute_copy_paste_report(&t_img, &out_img, &cp_cfg)?;
            {
                let replace = best_target.as_ref().is_none_or(|b| {
                    cp.ssim_luma
                        .total_cmp(&b.ssim_luma)
                        .then_with(|| cp.ms_ssim.total_cmp(&b.ms_ssim))
                        .then_with(|| cp.psnr_db.total_cmp(&b.psnr_db))
                        .is_gt()
                });
                if replace {
                    best_target = Some(cp);
                }
            }
        }
        if let Some(cp) = best_target {
            score.target_ssim = Some(round4(cp.ssim_luma));
            score.target_ms_ssim = Some(round4(cp.ms_ssim));
            score.target_psnr = Some(round2(cp.psnr_db));
        }
    }

    // 3. Optional VLM VIEScore + OCR grading.
    if let Some(ref judge) = scorers.vlm_judge {
        let synthetic_case;
        let eval_case = match case {
            Some(c) => c,
            None => {
                synthetic_case = PromptCase {
                    id: rec.case_id.clone(),
                    title: rec.case_id.clone(),
                    category: if ref_imgs.is_empty() {
                        "t2i".to_owned()
                    } else {
                        "edit".to_owned()
                    },
                    media_kind: rec.media_kind.clone(),
                    prompt: prompt_orig.to_owned(),
                    cozy_prompt: None,
                    ref_paths: resolved_ref_paths
                        .iter()
                        .map(|p| p.to_string_lossy().into_owned())
                        .collect(),
                    ref_roles: Vec::new(),
                    seed: rec.seed.unwrap_or(42),
                    width: rec.width,
                    height: rec.height,
                    aspect_ratio: None,
                    duration_s: None,
                    expect_audio: false,
                    is_human: false,
                    expect_scene_change: false,
                    expected_text: Vec::new(),
                    expected_outputs: Vec::new(),
                    item: None,
                };
                &synthetic_case
            }
        };
        let eval_item = eval_case.to_eval_item();
        let ref_refs: Vec<&RgbImage> = ref_imgs.iter().collect();
        let batch = [VlmBatchItem {
            item: &eval_item,
            media: VlmBatchMedia::Image(&out_img),
            references: ref_refs,
        }];
        if let Ok(outcomes) = judge.judge_batch_results_with_components(&batch)
            && let Some(Ok((vie, _components))) = outcomes.into_iter().next()
        {
            score.viescore_sc = Some(round2(vie.sc));
            score.viescore_pq = vie.pq.map(round2);
            score.viescore_o = Some(round2(vie.overall));
            score.vlm_rationale = Some(vie.rationale);
            let detected = vie.copy_paste_detected || score.copy_paste_detected.unwrap_or(false);
            score.copy_paste_detected = Some(detected);
            if detected
                && !score
                    .failure_flags
                    .iter()
                    .any(|f| f == "copy_paste_detected")
            {
                score.failure_flags.push("copy_paste_detected".to_owned());
            }
        }
        if !eval_item.expected_text.is_empty()
            && let Ok(Some(ocr)) =
                grade_ocr_item(judge.backend(), &eval_item, &out_img, true, judge.max_side())
        {
            score.ocr_exact = Some(round4(ocr.exact_match_accuracy));
            score.ocr_fuzzy = Some(round4(ocr.normalized_levenshtein));
            score.ocr_text = Some(ocr.extracted_text);
        }
        if expect_geneval
            && let Ok(Some(geneval)) = grade_geneval_item(judge.backend(), &eval_item, &out_img, judge.max_side())
        {
            score.geneval = Some(geneval.item_score);
        }
        if expect_dpg
            && let Ok(Some(dpg)) = grade_dpg_item(judge.backend(), &eval_item, &out_img, judge.max_side())
        {
            score.dpg = Some(round4(dpg.item_score));
        }
    }

    // 4. Pure-Rust OCR grading from seeded v0.1.0 extracted text when VLM OCR was not run.
    if !judged
        && score.ocr_exact.is_none()
        && let Some(c) = case
        && !c.expected_text.is_empty()
        && let Some(extracted) = rec.metadata.get("v010_ocr_text").and_then(Value::as_str)
    {
        let ocr = score_ocr_targets(&c.expected_text, extracted);
        score.ocr_exact = Some(round4(ocr.exact_match_accuracy));
        score.ocr_fuzzy = Some(round4(ocr.normalized_levenshtein));
        score.ocr_text = Some(ocr.extracted_text);
    }

    finish(score)
}

/// Pair a candidate kernel-sweep record against the exact `cudnn9` reference record on the same
/// `(gpu_sku, model, case_id)` to compute Wang-2004 SSIM, 5-scale MS-SSIM, PSNR dB, and (when
/// eval scores are available) VIEScore SC/PQ/O + OCR deltas.
///
/// - Image comparisons without both scores retain structural diagnostics only, except exact drift
///   below the SSIM floor, which needs no score.
/// - Exact kernels flag drift for invalid candidates or `SSIM < EXACT_KERNEL_MIN_SSIM` (`0.995`).
/// - For lossy kernels (`is_lossy == true`), evaluates [`KernelRefComparison::meets_quality_floor`]
///   (`SSIM >= 0.85` and `VIEScore O delta >= -0.3` with both required).
/// - Deterministic structural comparisons are cached in `cache/kernel_ref/kref-<24hex>.json`.
pub fn compute_kernel_ref_comparison(
    cache: &BenchCache,
    ref_rec: &CacheRecord,
    cand_rec: &CacheRecord,
    cand_spec: Option<&KernelSettingSpec>,
    ref_eval: Option<&BenchEvalScore>,
    cand_eval: Option<&BenchEvalScore>,
    rescore: bool,
) -> Result<Option<KernelRefComparison>> {
    let (Some(ref_sha), Some(cand_sha)) = (
        ref_rec.output_sha256.as_deref(),
        cand_rec.output_sha256.as_deref(),
    ) else {
        return Ok(None);
    };
    let (Some(ref_rel), Some(cand_rel)) = (
        ref_rec.output_blob.as_deref(),
        cand_rec.output_blob.as_deref(),
    ) else {
        return Ok(None);
    };
    let ref_path = cache.blob_abs_path(ref_rel);
    let cand_path = cache.blob_abs_path(cand_rel);
    if !ref_path.is_file()
        || !cand_path.is_file()
        || ref_rec.media_kind != cand_rec.media_kind
        || BenchCache::input_digest(&ref_path)? != *ref_sha
        || BenchCache::input_digest(&cand_path)? != *cand_sha
    {
        return Ok(None);
    }

    let ref_kernel = ref_rec
        .kernel_setting
        .as_deref()
        .unwrap_or(EXACT_REF_KERNEL_ID);
    let cand_kernel = cand_rec.kernel_setting.as_deref().unwrap_or("unknown");
    let kref_key = kernel_ref_cache_key(ref_sha, cand_sha, ref_kernel, cand_kernel)?;

    let (ssim, ms_ssim, psnr_db, video_keyframes_compared) = if !rescore
        && let Some(cached) = cache.get_kernel_ref(&kref_key)?
        && cached.ssim.is_some()
    {
        (
            cached.ssim,
            cached.ms_ssim,
            cached.psnr_db,
            cached.video_keyframes_compared,
        )
    } else if cand_rec.media_kind.eq_ignore_ascii_case("video")
        || ref_rec.media_kind.eq_ignore_ascii_case("video")
    {
        let vcfg = VideoEvalConfig::default();
        let ref_ex = extract_video_data(&ref_path, &vcfg);
        let cand_ex = extract_video_data(&cand_path, &vcfg);
        match (ref_ex, cand_ex) {
            (
                Ok(VideoExtractionOutcome::Extracted(rvid)),
                Ok(VideoExtractionOutcome::Extracted(cvid)),
            ) => {
                let n = rvid.keyframes.len();
                let r = &rvid.probe;
                let c = &cvid.probe;
                if n == 0
                    || n != cvid.keyframes.len()
                    || (r.width, r.height) != (c.width, c.height)
                    || r.fps.is_none()
                    || r.fps != c.fps
                    || r.nb_frames != c.nb_frames
                    || r.video_duration_s != c.video_duration_s
                    || (r.nb_frames.is_none() && r.video_duration_s.is_none())
                {
                    (None, None, None, None)
                } else {
                    let cp_cfg = CopyPasteConfig::default();
                    let mut ssim_sum = 0.0;
                    let mut ms_sum = 0.0;
                    let mut psnr_sum = 0.0;
                    let mut ok_n = 0usize;
                    for (rf, cf) in rvid.keyframes.iter().zip(cvid.keyframes.iter()).take(n) {
                        if let Ok(cp) = compute_copy_paste_report(rf, cf, &cp_cfg) {
                            ssim_sum += cp.ssim_luma;
                            ms_sum += cp.ms_ssim;
                            psnr_sum += cp.psnr_db;
                            ok_n += 1;
                        }
                    }
                    if ok_n == n {
                        let denom = ok_n as f64;
                        (
                            Some(round4(ssim_sum / denom)),
                            Some(round4(ms_sum / denom)),
                            Some(round2(psnr_sum / denom)),
                            Some(ok_n),
                        )
                    } else {
                        (None, None, None, None)
                    }
                }
            }
            _ => (None, None, None, None),
        }
    } else {
        let Ok((rw, rh, rrgb)) = decode_image_file_rgb(&ref_path) else {
            return Ok(None);
        };
        let Ok((cw, ch, crgb)) = decode_image_file_rgb(&cand_path) else {
            return Ok(None);
        };
        if (rw, rh) != (cw, ch) {
            return Ok(None);
        }
        let ref_img = RgbImage::new(rw as usize, rh as usize, rrgb)?;
        let cand_img = RgbImage::new(cw as usize, ch as usize, crgb)?;
        let cp = compute_copy_paste_report(&ref_img, &cand_img, &CopyPasteConfig::default())?;
        (
            Some(round4(cp.ssim_luma)),
            Some(round4(cp.ms_ssim)),
            Some(round2(cp.psnr_db)),
            None,
        )
    };

    let viescore_sc_delta = match (
        cand_eval.and_then(|e| e.viescore_sc),
        ref_eval.and_then(|e| e.viescore_sc),
    ) {
        (Some(c), Some(r)) => Some(round2(c - r)),
        _ => None,
    };
    let viescore_pq_delta = match (
        cand_eval.and_then(|e| e.viescore_pq),
        ref_eval.and_then(|e| e.viescore_pq),
    ) {
        (Some(c), Some(r)) => Some(round2(c - r)),
        _ => None,
    };
    let viescore_o_delta = match (
        cand_eval.and_then(|e| e.viescore_o),
        ref_eval.and_then(|e| e.viescore_o),
    ) {
        (Some(c), Some(r)) => Some(round2(c - r)),
        _ => None,
    };
    let ocr_exact_delta = match (
        cand_eval.and_then(|e| e.ocr_exact),
        ref_eval.and_then(|e| e.ocr_exact),
    ) {
        (Some(c), Some(r)) => Some(round4(c - r)),
        _ => None,
    };
    let ocr_fuzzy_delta = match (
        cand_eval.and_then(|e| e.ocr_fuzzy),
        ref_eval.and_then(|e| e.ocr_fuzzy),
    ) {
        (Some(c), Some(r)) => Some(round4(c - r)),
        _ => None,
    };

    let is_lossy = cand_spec.is_some_and(|s| s.is_lossy);
    let candidate_invalid = cand_eval.zip(ref_eval).is_some_and(|(c, r)| invalid_candidate(c, r));
    let incomplete_reason = if !cand_rec.matches_kernel_reference(ref_rec)
        || cand_rec
            .kernel_setting
            .as_deref()
            .and_then(find_kernel_setting)
            .map(|s| s.id)
            != cand_spec.map(|s| s.id)
    {
        Some("unverified dispatch or incomparable runs")
    } else if ssim.is_none() {
        Some("no structural comparison")
    } else if ref_eval.is_some_and(hard_failure) {
        Some("invalid reference output")
    } else if !ref_rec.media_kind.eq_ignore_ascii_case("video")
        && (ref_eval.is_none() || cand_eval.is_none())
        // Exact drift below the SSIM floor needs no score.
        && (is_lossy || ssim.is_some_and(|s| s >= EXACT_KERNEL_MIN_SSIM))
    {
        Some("missing image score")
    } else if is_lossy && viescore_o_delta.is_none() && !candidate_invalid {
        Some("structural only")
    } else {
        None
    }
    .map(str::to_owned);
    // An invalid candidate against a valid reference is a failure, not missing evidence.
    let candidate_invalid = incomplete_reason.is_none() && candidate_invalid;
    let exact_drift_flagged = incomplete_reason.is_none()
        && !is_lossy
        && (candidate_invalid || ssim.is_some_and(|s| s < EXACT_KERNEL_MIN_SSIM));
    let meets_quality_floor = incomplete_reason.is_none()
        && is_lossy
        && !candidate_invalid
        && ssim.is_some_and(|s| s >= LOSSY_QUALITY_FLOOR_SSIM)
        && viescore_o_delta.is_some_and(|d| d >= LOSSY_QUALITY_FLOOR_VIE_DELTA);

    let cmp = KernelRefComparison {
        ref_kernel: ref_kernel.to_owned(),
        ref_cache_key: ref_rec.cache_key.clone(),
        ref_output_sha256: ref_sha.to_owned(),
        cand_output_sha256: cand_sha.to_owned(),
        ssim,
        ms_ssim,
        psnr_db,
        video_keyframes_compared,
        viescore_sc_delta,
        viescore_pq_delta,
        viescore_o_delta,
        ocr_exact_delta,
        ocr_fuzzy_delta,
        exact_drift_flagged,
        candidate_invalid,
        incomplete_reason,
        meets_quality_floor,
    };
    // Structural cache identity excludes the judge. Never persist its deltas
    // or a qualification decision under a reusable media-only key.
    if cmp.ssim.is_some() {
        cache.put_kernel_ref(&kref_key, &KernelRefComparison {
            viescore_sc_delta: None,
            viescore_pq_delta: None,
            viescore_o_delta: None,
            ocr_exact_delta: None,
            ocr_fuzzy_delta: None,
            exact_drift_flagged: false,
            candidate_invalid: false,
            incomplete_reason: Some("structural only".into()),
            meets_quality_floor: false,
            ..cmp.clone()
        })?;
    }
    Ok(Some(cmp))
}

/// A blank or verbatim-copied render never exercised the model, so nothing can be compared
/// against it. Motion heuristics and a VLM's copy suspicion remain diagnostics.
fn hard_failure(score: &BenchEvalScore) -> bool {
    score.verbatim_input_copy || score.failure_flags.iter().any(|f| f == "degenerate_signal")
}

/// The scorer emits `missing_face` only for identity cases with references and FaceID.
fn missing_face(score: &BenchEvalScore) -> bool {
    score.failure_flags.iter().any(|f| f == "missing_face")
}

/// A candidate fails when it is blank, copied, or loses a face its reference kept. A face the
/// detector also missed in the reference output is not the candidate kernel's fault.
fn invalid_candidate(cand: &BenchEvalScore, reference: &BenchEvalScore) -> bool {
    hard_failure(cand) || (missing_face(cand) && !missing_face(reference))
}

/// Generate the complete self-contained 5-tab HTML report bundle (`index.html`, `report-data.json`,
/// `assets/`) from `cache`.
pub fn generate_report(
    cache: &BenchCache,
    out_dir: &Path,
    cfg: &BenchReportConfig,
    scorers: &BenchScorers,
) -> Result<GeneratedReportSummary> {
    let assets_dir = out_dir.join("assets");
    fs::create_dir_all(&assets_dir)?;

    let fal_records = cache.list_records("fal")?;
    // This report compares runs that had all of their GPU's memory.
    let whole_gpu = |rec: &CacheRecord| rec.gpu_memory_limit.is_none();
    // `bench` once saved an arm whose rewrite had failed, with the raw prompt in it.
    let (cozy_records, unrewritten): (Vec<_>, Vec<_>) = cache.list_records("cozy")?.into_iter().filter(whole_gpu).partition(|rec| {
        rec.source != "live" || !matches!(rec.arm.as_str(), "official" | "qwen4") || rec.rewrite_s.is_some()
    });
    let comfy_records: Vec<_> = cache.list_records("comfyui")?.into_iter().filter(whole_gpu).collect();
    let versions: BTreeSet<_> = cozy_records.iter().filter_map(|rec| rec.cozy_version.clone()).collect();
    // A row stands beside no other if nobody knows what its model read, or if that was a name such as `<ref1>`.
    let (mut apart, cozy_records): (Vec<CacheRecord>, Vec<CacheRecord>) = cozy_records.into_iter().partition(words::apart);
    apart.sort_by(|a, b| (&a.cozy_version, &a.model, &a.case_id).cmp(&(&b.cozy_version, &b.model, &b.case_id)));
    let versions = Vec::from_iter(versions);

    let model_specs: BTreeMap<String, ModelBenchSpec> = default_model_specs()
        .into_iter()
        .map(|m| (m.id.clone(), m))
        .collect();
    let case_map: BTreeMap<String, PromptCase> = cfg
        .cases
        .iter()
        .cloned()
        .map(|c| (c.id.clone(), c))
        .collect();

    // Determine current_version and old_version defaults from cached cozy versions.
    let (current_version, old_version) =
        resolve_versions(&versions, cfg.current_version.as_deref(), cfg.old_version.as_deref());

    let mut copied_assets: BTreeSet<String> = BTreeSet::new();
    let mut integrity_warnings: Vec<String> = unrewritten
        .iter()
        .map(|rec| format!("{}: left out, as nothing rewrote the prompt of its `{}` arm", rec.cache_key, rec.arm))
        .collect();
    if let Some(judge) = scorers.vlm_judge.as_ref().filter(|judge| judge.backend_name().to_ascii_lowercase().contains("qwen4")) {
        integrity_warnings.push(format!("the judge `{}` is a Qwen4, like the rewriter of the `qwen4` arm", judge.backend_name()));
    }
    let mut evals_computed = 0usize;
    let mut eval_by_record_key: BTreeMap<String, BenchEvalScore> = BTreeMap::new();

    // A filtered suite still sees old records. Keep timings for diagnostics,
    // but only qualify renders with the requested reference roles.
    let matches_roles = |rec: &CacheRecord| {
        let case = case_map.get(&rec.case_id);
        rec.kernel_setting.is_none()
            || rec.media_kind.eq_ignore_ascii_case("video")
            || (rec.ref_paths.is_empty() && case.is_none_or(|c| c.ref_paths.is_empty()))
            || case.is_some_and(|c| c.ref_paths.len() == rec.ref_paths.len()
                && rec.metadata.get("edit_roles") == Some(&json!(c.edit_roles())))
    };

    // Run `cozy-eval` scoring (or load cached evals) across all media-bearing records.
    if !cfg.skip_eval {
        for rec in fal_records
            .iter()
            .chain(cozy_records.iter())
            .chain(comfy_records.iter())
        {
            let case = case_map.get(&rec.case_id);
            if !matches_roles(rec) {
                integrity_warnings.push(format!("{}: missing or mismatched reference roles", rec.cache_key));
                continue;
            }
            match score_record_if_needed(cache, rec, case, scorers, cfg.rescore) {
                Ok(Some((score, fresh))) => {
                    evals_computed += usize::from(fresh);
                    eval_by_record_key.insert(rec.cache_key.clone(), score);
                }
                Ok(None) => {}
                Err(err) => {
                    integrity_warnings.push(format!("{}: scoring incomplete ({err})", rec.cache_key))
                }
            }
        }
    }

    // Collect Kernel Dispatch & Residency Alerts from all cozy records.
    let mut kernel_alerts: Vec<Value> = Vec::new();
    for rec in &cozy_records {
        for msg in rec.telemetry.alerts() {
            kernel_alerts.push(json!({
                "model": rec.model,
                "case_id": rec.case_id,
                "gpu_sku": rec.gpu_sku.as_deref().unwrap_or("unknown"),
                "cozy_version": rec.cozy_version.as_deref().unwrap_or("unknown"),
                "message": msg,
            }));
        }
    }

    // Exclude any `current_version` record lacking an output blob from image/video comparison
    // cards, and run a built-in integrity check flagging any `current_version` edit/reference
    // record missing `ref_paths`.
    let mut dropped_current_no_blob = 0usize;
    let card_cozy_records: Vec<CacheRecord> = cozy_records
        .iter()
        .filter(|rec| {
            if rec.cozy_version.as_deref() == Some(current_version.as_str())
                && rec.output_blob.is_none()
            {
                dropped_current_no_blob += 1;
                return false;
            }
            true
        })
        .cloned()
        .collect();
    if dropped_current_no_blob > 0 {
        let msg = format!(
            "excluded {dropped_current_no_blob} `{current_version}` record(s) with no output blob from image/video comparison cards"
        );
        eprintln!("warning: [bench integrity] {msg}");
        integrity_warnings.push(msg);
    }
    for rec in &card_cozy_records {
        if rec.cozy_version.as_deref() != Some(current_version.as_str()) {
            continue;
        }
        let case = case_map.get(&rec.case_id);
        let expects_refs = matches!(rec.case_id.as_str(), "edit" | "multi_char" | "same_subject")
            || case.is_some_and(PromptCase::requires_references);
        if expects_refs && rec.ref_paths.is_empty() {
            let msg = format!(
                "`{current_version}` record {}/{} ({}, key={}) lacks `ref_paths` — reference images may have been dropped",
                rec.model, rec.case_id, rec.arm, rec.cache_key
            );
            eprintln!("warning: [bench integrity] {msg}");
            integrity_warnings.push(msg);
        }
    }
    if !integrity_warnings.is_empty() {
        eprintln!(
            "warning: [bench integrity] {} integrity issue(s) detected for `{current_version}`",
            integrity_warnings.len()
        );
    }

    // ---- Tab 2: Cozy vs fal.ai rows ----
    let mut fal_by_pair: BTreeMap<(String, String), &CacheRecord> = BTreeMap::new();
    for rec in &fal_records {
        fal_by_pair.insert((rec.model.clone(), rec.case_id.clone()), rec);
    }

    let mut fal_rows: Vec<Value> = Vec::new();
    for ((model, case_id), fal_rec) in &fal_by_pair {
        // Match `current_version` ONLY — never substitute an older Cozy version into a
        // `current_version` card when a model was not run on `current_version`.
        let cozy_rec = pick_cozy_record(
            &card_cozy_records,
            model,
            case_id,
            "raw",
            Some(&current_version),
            Some("h100-sxm5-80gb"),
        )
        .or_else(|| {
            pick_cozy_record(
                &card_cozy_records,
                model,
                case_id,
                "raw",
                Some(&current_version),
                None,
            )
        });

        let speed_ratio = match (
            fal_rec.primary_time_s(),
            cozy_rec.and_then(CacheRecord::primary_time_s),
        ) {
            (Some(ft), Some(zt)) if zt > 0.0 => Some(round2(ft / zt)),
            _ => None,
        };
        let case = case_map.get(case_id);
        let resolved_refs = resolve_record_ref_paths(cache, fal_rec, case);
        let refs = copy_refs_to_assets(&assets_dir, &resolved_refs, &mut copied_assets);
        let fal_asset = copy_blob_to_assets(cache, &assets_dir, fal_rec, &mut copied_assets);
        let cozy_asset =
            cozy_rec.and_then(|r| copy_blob_to_assets(cache, &assets_dir, r, &mut copied_assets));

        fal_rows.push(json!({
            "model": model,
            "model_name": model_display_name(model, &model_specs),
            "case_id": case_id,
            "case_title": case_display_title(case_id, case),
            "category": case.map(|c| c.category.as_str()).unwrap_or("t2i"),
            "prompt": if !fal_rec.prompt_original.is_empty() { fal_rec.prompt_original.as_str() } else { case.map(|c| c.prompt.as_str()).unwrap_or("") },
            "refs": refs,
            "fal": record_to_report_json(fal_rec, fal_asset, eval_by_record_key.get(&fal_rec.cache_key)),
            "cozy": cozy_rec.map(|r| record_to_report_json(r, cozy_asset, eval_by_record_key.get(&r.cache_key))),
            "speed_ratio": speed_ratio,
        }));
    }

    // ---- Tab 3: Old Cozy vs Current Cozy & 3-Arm Prompt Enhancers ----
    let mut reg_pairs: BTreeSet<(String, String)> = BTreeSet::new();
    for rec in &card_cozy_records {
        if rec.kernel_setting.is_none() && !rec.case_id.starts_with("perf_") {
            reg_pairs.insert((rec.model.clone(), rec.case_id.clone()));
        }
    }
    let mut reg_rows: Vec<Value> = Vec::new();
    let mut arms_cases: Vec<ArmsCase<'_>> = Vec::new();
    for (model, case_id) in &reg_pairs {
        let old_raw = if old_version.is_empty() || old_version == "none" {
            None
        } else {
            pick_cozy_record(
                &card_cozy_records,
                model,
                case_id,
                "raw",
                Some(&old_version),
                None,
            )
        };
        let preferred_gpu = old_raw
            .and_then(|r| r.gpu_sku.as_deref())
            .or(Some("h100-sxm5-80gb"));
        // Match `current_version` ONLY for `cur_raw`, `official_pe`, and `qwen4_pe` — never
        // fall back to `old_raw` or any older version when a model was not run on `current_version`.
        let cur_raw = pick_cozy_record(
            &card_cozy_records,
            model,
            case_id,
            "raw",
            Some(&current_version),
            preferred_gpu,
        )
        .or_else(|| {
            pick_cozy_record(
                &card_cozy_records,
                model,
                case_id,
                "raw",
                Some(&current_version),
                None,
            )
        });
        let official_pe = pick_cozy_record(
            &card_cozy_records,
            model,
            case_id,
            "official",
            Some(&current_version),
            preferred_gpu,
        )
        .or_else(|| {
            pick_cozy_record(
                &card_cozy_records,
                model,
                case_id,
                "official",
                Some(&current_version),
                None,
            )
        });
        let qwen4_pe = pick_cozy_record(
            &card_cozy_records,
            model,
            case_id,
            "qwen4",
            Some(&current_version),
            preferred_gpu,
        )
        .or_else(|| {
            pick_cozy_record(
                &card_cozy_records,
                model,
                case_id,
                "qwen4",
                Some(&current_version),
                None,
            )
        });

        let Some(sample) = cur_raw.or(old_raw).or(qwen4_pe).or(official_pe) else {
            continue;
        };
        let case = case_map.get(case_id);
        let prompt = Some(sample.prompt_original.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| case.map(|c| c.prompt.as_str()).unwrap_or(""));
        let resolved_refs = resolve_record_ref_paths(cache, sample, case);
        let refs = copy_refs_to_assets(&assets_dir, &resolved_refs, &mut copied_assets);
        let old_asset =
            old_raw.and_then(|r| copy_blob_to_assets(cache, &assets_dir, r, &mut copied_assets));
        let cur_asset =
            cur_raw.and_then(|r| copy_blob_to_assets(cache, &assets_dir, r, &mut copied_assets));
        let off_asset = official_pe
            .and_then(|r| copy_blob_to_assets(cache, &assets_dir, r, &mut copied_assets));
        let q4_asset =
            qwen4_pe.and_then(|r| copy_blob_to_assets(cache, &assets_dir, r, &mut copied_assets));
        let arms = [cur_raw, official_pe, qwen4_pe];
        let kept = arms.map(|rec| kept::of_record(rec?, case, model_specs.get(model)));
        // A change of our own prompt text is one to look at. But then the two pictures say nothing of which version is better.
        let other_words = old_raw.zip(cur_raw).filter(|(old, cur)| !words::same(old, cur)).and_then(|(old, cur)| Some([words::of(old)?, words::of(cur)?]));

        reg_rows.push(json!({
            "model": model,
            "model_name": model_display_name(model, &model_specs),
            "case_id": case_id,
            "case_title": case_display_title(case_id, case),
            "category": case.map(|c| c.category.as_str()).unwrap_or("t2i"),
            "prompt": prompt,
            "refs": refs,
            "old_raw": old_raw.map(|r| record_to_report_json(r, old_asset, eval_by_record_key.get(&r.cache_key))),
            "cur_raw": cur_raw.map(|r| record_to_report_json(r, cur_asset, eval_by_record_key.get(&r.cache_key))),
            "official_pe": official_pe.map(|r| record_to_report_json(r, off_asset, eval_by_record_key.get(&r.cache_key))),
            "qwen4_pe": qwen4_pe.map(|r| record_to_report_json(r, q4_asset, eval_by_record_key.get(&r.cache_key))),
            "official_kept": kept[1],
            "qwen4_kept": kept[2],
            "other_words": other_words,
        }));
        if case.is_none() {
            continue;
        }
        let finished = |rec: &&CacheRecord| {
            rec.status == "ok" && rec.output_blob.as_deref().is_some_and(|blob| cache.blob_abs_path(blob).is_file())
        };
        arms_cases.push(ArmsCase {
            model,
            case_id,
            prompt,
            refs: resolved_refs,
            arms: arms.map(|rec| rec.filter(finished)),
            kept,
        });
    }
    let arm_averages = arms::averages(&arms_cases, &eval_by_record_key);
    let blind_cases = if cfg.blind { arms::write_blind(cache, out_dir, &arms_cases)? } else { 0 };

    // ---- Tab 4: Cozy vs ComfyUI (7 GPUs + PRO 6000) ----
    let mut comfy_cells_map: BTreeMap<(String, String, String), &CacheRecord> = BTreeMap::new();
    let mut gpus_with_data: BTreeSet<String> = BTreeSet::new();
    for rec in &comfy_records {
        let gpu_id = rec
            .gpu_sku
            .as_deref()
            .map(normalize_gpu_id)
            .unwrap_or_else(|| "unknown".to_owned());
        gpus_with_data.insert(gpu_id.clone());
        // The newest that finished: one made at another size or with another ComfyUI stays in the cache beside it.
        let cell = comfy_cells_map.entry((gpu_id, rec.model.clone(), rec.case_id.clone())).or_insert(rec);
        if (rec.status == "ok", &rec.created_at) > (cell.status == "ok", &cell.created_at) {
            *cell = rec;
        }
    }

    let mut comfy_rows: Vec<Value> = Vec::new();
    let mut comfy_speed_wins = 0usize;
    let mut comfy_speed_losses = 0usize;
    let mut comfy_sizes_differ = 0usize;

    for ((gpu_id, model, case_id), comfy_rec) in &comfy_cells_map {
        // Never silently fall back to stale `v0.1.0-first` / `v0.1.0-perf` worker builds when
        // comparing against `current_version` — mismatched old builds produced bogus losses and
        // text-only placeholder cards on Tab 1 / Tab 4.
        let cozy_rec = pick_cozy_record(
            &card_cozy_records,
            model,
            case_id,
            "raw",
            Some(&current_version),
            Some(gpu_id),
        );

        let sizes = [cozy_rec, Some(*comfy_rec)].map(|rec| rec.and_then(|rec| size_of(cache, rec)));
        let (speed_verdict, speedup_vs_comfy) = match (
            cozy_rec.and_then(CacheRecord::primary_time_s),
            comfy_rec.primary_time_s(),
        ) {
            // Times of two sizes say nothing about which is faster.
            (Some(_), Some(_)) if matches!(sizes, [Some(ours), Some(theirs)] if ours != theirs) => {
                comfy_sizes_differ += 1;
                ("sizes_differ", None)
            }
            (Some(zt), Some(ct)) if zt > 0.0 && ct > 0.0 => {
                let ratio = round2(ct / zt);
                if zt <= ct {
                    comfy_speed_wins += 1;
                    ("win", Some(ratio))
                } else {
                    comfy_speed_losses += 1;
                    ("loss", Some(ratio))
                }
            }
            _ => ("pending", None),
        };

        let gpu_name = gpu_profile(gpu_id)
            .map(|p| p.name)
            .unwrap_or(gpu_id.as_str());
        let base_precision_note = model_specs
            .get(model)
            .and_then(|s| s.precision_note.as_deref());
        let fallback_notice = comfy_rec
            .metadata
            .get("precision_fallback_reason")
            .or_else(|| comfy_rec.metadata.get("precision_mismatch_reason"))
            .and_then(Value::as_str)
            .or_else(|| {
                cozy_rec.and_then(|r| {
                    r.metadata
                        .get("precision_fallback_reason")
                        .or_else(|| r.metadata.get("precision_mismatch_reason"))
                        .and_then(Value::as_str)
                })
            });
        let precision_note: Option<String> = match (base_precision_note, fallback_notice) {
            (Some(base), Some(fb)) if !base.contains(fb) => Some(format!("{base} — {fb}")),
            (Some(base), _) => Some(base.to_owned()),
            (None, Some(fb)) => Some(fb.to_owned()),
            (None, None) => None,
        };
        let cozy_asset =
            cozy_rec.and_then(|r| copy_blob_to_assets(cache, &assets_dir, r, &mut copied_assets));
        let comfy_asset = copy_blob_to_assets(cache, &assets_dir, comfy_rec, &mut copied_assets);
        let case = case_map.get(case_id);
        let resolved_refs = resolve_record_ref_paths(cache, comfy_rec, case);
        let refs = copy_refs_to_assets(&assets_dir, &resolved_refs, &mut copied_assets);

        comfy_rows.push(json!({
            "gpu_id": gpu_id,
            "gpu_name": gpu_name,
            "model": model,
            "model_name": model_display_name(model, &model_specs),
            "case_id": case_id,
            "case_title": case_display_title(case_id, case),
            "refs": refs,
            "speed_verdict": speed_verdict,
            "speedup_vs_comfy": speedup_vs_comfy,
            "precision_note": precision_note,
            "cozy": cozy_rec.map(|r| sized(record_to_report_json(r, cozy_asset, eval_by_record_key.get(&r.cache_key)), sizes[0])),
            "comfyui": sized(record_to_report_json(comfy_rec, comfy_asset, eval_by_record_key.get(&comfy_rec.cache_key)), sizes[1]),
        }));
    }

    // ---- Tab 5: Kernel Matrix (Speed × Quality) ----
    let mut kernel_groups_map: BTreeMap<(String, String, String), BTreeMap<String, &CacheRecord>> =
        BTreeMap::new();
    for rec in &card_cozy_records {
        let Some(ref raw_ks) = rec.kernel_setting else {
            continue;
        };
        if raw_ks.trim().is_empty() {
            continue;
        }
        if rec.cozy_version.as_deref() != Some(current_version.as_str()) {
            continue;
        }
        let ks = normalize_kernel_setting_id(raw_ks);
        let gpu_id = rec
            .gpu_sku
            .as_deref()
            .map(normalize_gpu_id)
            .unwrap_or_else(|| "unknown".to_owned());
        let slot = kernel_groups_map
            .entry((gpu_id, rec.model.clone(), rec.case_id.clone()))
            .or_default();
        // Prefer a matching render over a newer record for another workload.
        let replace = match slot.get(&ks) {
            None => true,
            Some(prev) if matches_roles(rec) != matches_roles(prev) => matches_roles(rec),
            Some(prev) if (rec.status == "ok") != (prev.status == "ok") => rec.status == "ok",
            Some(prev) => rec.created_at >= prev.created_at,
        };
        if replace {
            slot.insert(ks, rec);
        }
    }

    for by_kernel in kernel_groups_map.values_mut() {
        if let Some(exact) = by_kernel.get(EXACT_REF_KERNEL_ID).copied() {
            by_kernel.retain(|_, rec| words::same(rec, exact));
        }
    }

    let mut kernel_rows: Vec<Value> = Vec::new();
    let mut kernel_sweep_runs = 0usize;

    for ((gpu_id, model, case_id), by_kernel) in &kernel_groups_map {
        let mut ordered_keys: Vec<String> = by_kernel.keys().cloned().collect();
        ordered_keys.sort_by_key(|k| {
            let idx = KERNEL_SETTINGS
                .iter()
                .position(|s| s.id == k.as_str())
                .unwrap_or(usize::MAX);
            (idx, k.clone())
        });

        let scoring_incomplete = |rec: &CacheRecord| {
            let face_required = scorers.face_id.is_some() && case_map.get(case_id).is_some_and(|c| c.is_human);
            !cfg.skip_eval && (scorers.vlm_judge.is_some() || !rec.media_kind.eq_ignore_ascii_case("video") || face_required)
                && !eval_by_record_key.contains_key(&rec.cache_key)
        };
        let ref_rec = by_kernel.get(EXACT_REF_KERNEL_ID).copied().filter(|r| {
            r.kernel_time_against(r).is_some()
                && r.output_blob
                    .as_ref()
                    .zip(r.output_sha256.as_ref())
                    .is_some_and(|(path, sha)| {
                        BenchCache::input_digest(&cache.blob_abs_path(path)).is_ok_and(|v| v == *sha)
                    })
                && !scoring_incomplete(r)
        });
        let ref_eval = ref_rec.and_then(|r| eval_by_record_key.get(&r.cache_key));

        struct KernelRowEval<'a> {
            ks: String,
            spec: Option<&'static KernelSettingSpec>,
            rec: &'a CacheRecord,
            is_lossy: bool,
            is_ref: bool,
            exec_s: Option<f64>,
            e2e_s: Option<f64>,
            ranked_s: Option<f64>,
            speedup_exec: Option<f64>,
            speedup_e2e: Option<f64>,
            speedup_vs_cudnn9: Option<f64>,
            unapplied_pin: bool,
            ref_cmp: Option<KernelRefComparison>,
            asset: Option<String>,
        }

        let mut evaluated: Vec<KernelRowEval<'_>> = Vec::with_capacity(ordered_keys.len());
        for ks in ordered_keys {
            let rec = by_kernel[&ks];
            kernel_sweep_runs += 1;
            let spec = find_kernel_setting(&ks);
            let is_lossy = spec
                .map(|s| s.is_lossy)
                .or_else(|| rec.metadata.get("is_lossy").and_then(Value::as_bool))
                .unwrap_or(false);
            let is_ref = ks == EXACT_REF_KERNEL_ID;
            let exec_s = rec.execution_s;
            let e2e_s = rec.warm_median_s.or(rec.wall_s);
            let ranked_s = ref_rec.and_then(|r| rec.kernel_time_against(r));
            let speedup_vs_cudnn9 =
                ref_rec.and_then(|r| Some(round2(r.kernel_time_against(r)? / ranked_s?)));
            let speedup_exec =
                speedup_vs_cudnn9.filter(|_| ref_rec.is_some_and(|r| r.execution_s.is_some()));
            let speedup_e2e = speedup_vs_cudnn9.filter(|_| speedup_exec.is_none());
            let unapplied_pin = !rec.verified_pin();

            let cand_eval = eval_by_record_key.get(&rec.cache_key);
            let ref_cmp = if !is_ref
                && rec.status == "ok"
                && let Some(rrec) = ref_rec
            {
                compute_kernel_ref_comparison(cache, rrec, rec, spec, ref_eval, cand_eval, cfg.rescore)
                    .ok()
                    .flatten()
            } else {
                None
            };

            if let Some(ref cmp) = ref_cmp
                && cmp.exact_drift_flagged
            {
                kernel_alerts.push(json!({
                    "model": rec.model,
                    "case_id": rec.case_id,
                    "gpu_sku": gpu_id,
                    "cozy_version": rec.cozy_version.as_deref().unwrap_or("unknown"),
                    "message": if cmp.candidate_invalid {
                        format!(
                            "Exact kernel `{ks}` rendered an invalid output (blank, copied input or lost face) where the cudnn9 reference's was valid"
                        )
                    } else {
                        format!(
                            "Exact kernel `{ks}` drifted vs cudnn9 reference (SSIM={:.4} < {:.3})",
                            cmp.ssim.unwrap_or(0.0),
                            EXACT_KERNEL_MIN_SSIM
                        )
                    },
                }));
            }

            let asset = copy_blob_to_assets(cache, &assets_dir, rec, &mut copied_assets);
            evaluated.push(KernelRowEval {
                ks,
                spec,
                rec,
                is_lossy,
                is_ref,
                exec_s,
                e2e_s,
                ranked_s,
                speedup_exec,
                speedup_e2e,
                speedup_vs_cudnn9,
                unapplied_pin,
                ref_cmp,
                asset,
            });
        }

        // Keep timings and structural comparisons for diagnostics. The baseline has no
        // paired comparison of its own, so gate the entire group before ranking.
        let excluded = if cfg.skip_eval {
            Some("scoring skipped")
        } else if ref_eval.is_some_and(hard_failure) {
            Some("invalid reference output")
        } else {
            None
        };
        let winner = |lossy: bool| {
            if excluded.is_some() {
                return None;
            }
            evaluated
                .iter()
                .filter_map(|e| {
                    if e.is_lossy != lossy || scoring_incomplete(e.rec) {
                        return None;
                    }
                    let qualified = e.is_ref
                        || e.ref_cmp.as_ref().is_some_and(|c| {
                            c.incomplete_reason.is_none()
                                && if lossy {
                                    c.meets_quality_floor
                                } else {
                                    !c.exact_drift_flagged
                                        && c.ssim.is_some_and(|v| v >= EXACT_KERNEL_MIN_SSIM)
                                }
                        });
                    qualified.then_some((e.ranked_s?, &e.ks))
                })
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .map(|(_, id)| id.clone())
        };
        let winner_exact_kernel = winner(false);
        let winner_lossy_kernel = winner(true);

        let entries_json: Vec<Value> = evaluated
            .into_iter()
            .map(|e| {
                let is_exact_winner = winner_exact_kernel.as_deref() == Some(e.ks.as_str());
                let is_lossy_winner = winner_lossy_kernel.as_deref() == Some(e.ks.as_str());
                let label = e
                    .spec
                    .map(|s| s.label.to_owned())
                    .unwrap_or_else(|| e.ks.clone());
                let notes = e.spec.map(|s| s.notes).unwrap_or("");
                let observed_attention = e.rec.telemetry.observed_attention_kernels();
                let cand_eval = eval_by_record_key.get(&e.rec.cache_key);
                json!({
                    "kernel_setting": e.ks,
                    "label": label,
                    "notes": notes,
                    "is_lossy": e.is_lossy,
                    "is_ref": e.is_ref,
                    "group_exclusion": excluded,
                    "ranked_s": e.ranked_s,
                    "exec_s": e.exec_s,
                    "e2e_s": e.e2e_s,
                    "speedup_exec": e.speedup_exec,
                    "speedup_e2e": e.speedup_e2e,
                    "speedup_vs_cudnn9": e.speedup_vs_cudnn9,
                    "unapplied_pin": e.unapplied_pin,
                    "observed_attention": observed_attention,
                    "attention_selected": e.rec.telemetry.attention_selected,
                    "ref_comparison": e.ref_cmp,
                    "is_exact_winner": is_exact_winner,
                    "is_lossy_winner": is_lossy_winner,
                    "record": record_to_report_json(e.rec, e.asset, cand_eval),
                })
            })
            .collect();

        let prof = gpu_profile(gpu_id);
        let gpu_name = prof.map(|p| p.name).unwrap_or(gpu_id.as_str());
        let gpu_arch = prof.map(|p| p.arch).unwrap_or("unknown");
        let case = case_map.get(case_id);
        let sample_rec = ref_rec.or_else(|| by_kernel.values().next().copied());
        let refs = sample_rec
            .map(|r| {
                let resolved_refs = resolve_record_ref_paths(cache, r, case);
                copy_refs_to_assets(&assets_dir, &resolved_refs, &mut copied_assets)
            })
            .unwrap_or_default();

        kernel_rows.push(json!({
            "gpu_id": gpu_id,
            "gpu_name": gpu_name,
            "gpu_arch": gpu_arch,
            "model": model,
            "model_name": model_display_name(model, &model_specs),
            "case_id": case_id,
            "case_title": case_display_title(case_id, case),
            "category": case.map(|c| c.category.as_str()).unwrap_or("t2i"),
            "prompt": sample_rec
                .map(|r| r.prompt_original.as_str())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| case.map(|c| c.prompt.as_str()).unwrap_or("")),
            "refs": refs,
            "has_cudnn9_ref": ref_rec.is_some(),
            "winner_exact_kernel": winner_exact_kernel,
            "winner_lossy_kernel": winner_lossy_kernel,
            "entries": entries_json,
        }));
    }

    let target_gpus: Vec<Value> = GPU_PROFILES
        .iter()
        .map(|g| {
            json!({
                "id": g.id,
                "name": g.name,
                "arch": g.arch,
                "vram_gib": g.vram_gib,
                "in_target_matrix": g.in_target_matrix,
                "has_data": gpus_with_data.contains(g.id),
            })
        })
        .collect();

    let generated_at = Timestamp::now().to_string();
    let refreshed_status = cache.status()?;
    let report_data = json!({
        "title": cfg.title,
        "generated_at": generated_at,
        "current_version": current_version,
        "old_version": old_version,
        "target_gpus": target_gpus,
        "kernel_settings_catalog": KERNEL_SETTINGS,
        "scoring": scorers.coverage(&eval_by_record_key, cfg.skip_eval),
        "summary": {
            "fal_pairs": fal_rows.len(),
            "regression_cases": reg_rows.len(),
            "comfy_cells": comfy_rows.len(),
            "comfy_speed_wins": comfy_speed_wins,
            "comfy_speed_losses": comfy_speed_losses,
            "comfy_sizes_differ": comfy_sizes_differ,
            "kernel_alerts": kernel_alerts.len(),
            "kernel_sweep_groups": kernel_rows.len(),
            "kernel_sweep_runs": kernel_sweep_runs,
            "integrity_warnings": integrity_warnings.len(),
            "cache": refreshed_status,
        },
        "integrity_warnings": integrity_warnings,
        "apart": apart.iter().map(|rec| json!({"model": rec.model, "model_name": model_display_name(&rec.model, &model_specs), "case_id": rec.case_id, "arm": rec.arm,
            "cozy_version": rec.cozy_version, "gpu_sku": rec.gpu_sku})).collect::<Vec<_>>(),
        "kernel_alerts": kernel_alerts,
        "fal_rows": fal_rows,
        "reg_rows": reg_rows,
        "arm_averages": arm_averages,
        "comfy_rows": comfy_rows,
        "kernel_rows": kernel_rows,
    });

    let data_json_path = out_dir.join("report-data.json");
    let data_str = serde_json::to_string_pretty(&report_data)? + "\n";
    fs::write(&data_json_path, &data_str)?;

    let inline_json = escape_json_for_script_tag(&serde_json::to_string(&report_data)?);
    let html = render_html_shell(&cfg.title, &inline_json);
    let index_html_path = out_dir.join("index.html");
    fs::write(&index_html_path, html)?;

    Ok(GeneratedReportSummary {
        out_dir: out_dir.to_path_buf(),
        index_html: index_html_path,
        data_json: data_json_path,
        assets_copied: copied_assets.len(),
        evals_computed,
        fal_pairs: fal_rows.len(),
        regression_cases: reg_rows.len(),
        comfy_cells: comfy_rows.len(),
        comfy_speed_wins,
        comfy_speed_losses,
        comfy_sizes_differ,
        kernel_alerts: kernel_alerts.len(),
        kernel_sweep_groups: kernel_rows.len(),
        kernel_sweep_runs,
        blind_cases,
        integrity_warnings,
    })
}

fn copy_blob_to_assets(
    cache: &BenchCache,
    assets_dir: &Path,
    rec: &CacheRecord,
    copied_assets: &mut BTreeSet<String>,
) -> Option<String> {
    let rel = rec.output_blob.as_deref()?;
    let src = cache.blob_abs_path(rel);
    if !src.is_file() {
        return None;
    }
    let fname = src.file_name()?.to_string_lossy().into_owned();
    let dst = assets_dir.join(&fname);
    if !dst.is_file() {
        let _ = fs::copy(&src, &dst);
    }
    copied_assets.insert(fname.clone());
    Some(format!("assets/{fname}"))
}

fn copy_refs_to_assets(
    assets_dir: &Path,
    ref_paths: &[PathBuf],
    copied_assets: &mut BTreeSet<String>,
) -> Vec<String> {
    let mut out = Vec::new();
    for src in ref_paths {
        if !src.is_file() {
            continue;
        }
        if let Some(fname) = src.file_name() {
            let name = format!("ref_{}", fname.to_string_lossy());
            let dst = assets_dir.join(&name);
            if !dst.is_file() {
                let _ = fs::copy(src, &dst);
            }
            copied_assets.insert(name.clone());
            out.push(format!("assets/{name}"));
        }
    }
    out
}

fn resolve_versions(
    available: &[String],
    current_opt: Option<&str>,
    old_opt: Option<&str>,
) -> (String, String) {
    let mut sorted: Vec<String> = available
        .iter()
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty())
        .collect();
    sorted.sort_by(|a, b| compare_semver_versions(a, b));
    sorted.dedup();

    let cur = current_opt
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| sorted.last().cloned())
        .unwrap_or_else(|| "current".to_owned());

    let old = old_opt
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| {
            sorted
                .iter()
                .rev()
                .find(|v| compare_semver_versions(v, &cur).is_lt())
                .cloned()
        })
        .unwrap_or_else(|| "none".to_owned());
    (cur, old)
}

fn pick_cozy_record<'a>(
    records: &'a [CacheRecord],
    model: &str,
    case_id: &str,
    arm: &str,
    cozy_version: Option<&str>,
    gpu_sku: Option<&str>,
) -> Option<&'a CacheRecord> {
    let asked = |r: &&CacheRecord| {
        r.kernel_setting.is_none()
            && r.model == model
            && r.case_id == case_id
            && r.arm == arm
            && cozy_version.is_none_or(|v| r.cozy_version.as_deref() == Some(v))
            && gpu_sku.is_none_or(|g| {
                r.gpu_sku
                    .as_deref()
                    .map(normalize_gpu_id)
                    .as_deref()
                    == Some(g)
            })
    };
    // A failed try doesn't hide a finished one.
    records.iter().filter(asked).min_by_key(|r| r.status != "ok")
}

fn model_display_name(model_id: &str, specs: &BTreeMap<String, ModelBenchSpec>) -> String {
    specs
        .get(model_id)
        .map(|s| s.display_name.clone())
        .unwrap_or_else(|| model_id.to_owned())
}

fn case_display_title(case_id: &str, case: Option<&PromptCase>) -> String {
    if let Some(c) = case {
        return c.title.clone();
    }
    match case_id {
        "perf_flux2_dev_turbo" => "FLUX.2 Dev Turbo".to_owned(),
        "perf_fibo2_turbo_ref_edit" => "Fibo-2 Turbo Ref Edit".to_owned(),
        "perf_fibo2_turbo_t2i" => "Fibo-2 Turbo T2I".to_owned(),
        "perf_ideogram_4_6" => "Ideogram 4.6".to_owned(),
        "perf_moss_image_sft" => "MOSS-Image SFT".to_owned(),
        "perf_minimax_h3_turbo_15s" => "MiniMax H3 Turbo 15s".to_owned(),
        "perf_p_h3_image" => "P-H3-Image".to_owned(),
        "perf_relay_vsr" => "RelayVSR INT8".to_owned(),
        "perf_sdxl_4k_hidiffusion" => "SDXL 4096² HiDiffusion".to_owned(),
        other => other.to_owned(),
    }
}

/// The size of what `rec` made, read from the file. Without the file, what the record says.
fn size_of(cache: &BenchCache, rec: &CacheRecord) -> Option<(u32, u32)> {
    let file = rec.output_blob.as_deref().map(|blob| cache.blob_abs_path(blob)).filter(|path| path.is_file());
    let read = file.and_then(|path| match &rec.media_kind[..] {
        "video" => strassen_media::Mp4Reader::probe(&path).ok().map(|probe| (probe.width, probe.height)),
        _ => strassen_media::probe_file(&path).map(|header| (header.width, header.height)),
    });
    read.or(rec.width.zip(rec.height))
}

/// `card` with the size that the file has.
fn sized(mut card: Value, size: Option<(u32, u32)>) -> Value {
    if let Some((width, height)) = size {
        (card["width"], card["height"]) = (json!(width), json!(height));
    }
    card
}

fn record_to_report_json(
    rec: &CacheRecord,
    asset: Option<String>,
    eval: Option<&BenchEvalScore>,
) -> Value {
    json!({
        "cache_key": rec.cache_key,
        "track": rec.track,
        "model": rec.model,
        "case_id": rec.case_id,
        "arm": rec.arm,
        "status": rec.status,
        "source": rec.source,
        "gpu_sku": rec.gpu_sku,
        "media_kind": rec.media_kind,
        "asset": asset,
        "width": rec.width,
        "height": rec.height,
        "time_s": rec.primary_time_s(),
        "wall_s": rec.wall_s,
        "execution_s": rec.execution_s,
        "rewrite_s": rec.rewrite_s,
        "cold_s": rec.cold_s,
        "warm_median_s": rec.warm_median_s,
        "prompt_original": rec.prompt_original,
        "prompt_sent": rec.prompt_sent,
        "cozy_version": rec.cozy_version,
        "worker_sha": rec.worker_sha,
        "run_id": rec.run_id,
        "fal_endpoint": rec.fal_endpoint,
        "comfy_fingerprint": rec.comfy_fingerprint,
        "precision": rec.precision,
        "lane": rec.lane,
        "kernel_setting": rec.kernel_setting,
        "error": rec.error,
        "notes": rec.notes,
        "telemetry": rec.telemetry,
        "eval": eval,
    })
}

fn escape_json_for_script_tag(json: &str) -> String {
    json.replace("</", "<\\/")
        .replace('\u{2028}', "\\u2028")
        .replace('\u{2029}', "\\u2029")
}

pub(super) fn escape_html_text(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

pub(super) fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

fn render_html_shell(title: &str, inline_data_json: &str) -> String {
    let safe_title = escape_html_text(title);
    REPORT_HTML_TEMPLATE
        .replace("__COZY_BENCH_TITLE__", &safe_title)
        .replace("__COZY_BENCH_DATA__", inline_data_json)
}

const REPORT_HTML_TEMPLATE: &str = r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,">
<title>__COZY_BENCH_TITLE__</title>
<style>
:root {
  --bg:#0d1117; --surface:#151b26; --surface2:#1c2433; --border:#2a3548;
  --text:#e6edf7; --muted:#8fa1bd; --accent:#68a9ff; --win:#34d399;
  --loss:#f87171; --warn:#fbbf24; --chip:#222c3f;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:14px/1.5 system-ui,-apple-system,sans-serif}
header{padding:20px 28px;border-bottom:1px solid var(--border);background:linear-gradient(180deg,#131924,#0d1117)}
header h1{margin:4px 0 6px;font-size:22px;letter-spacing:-.02em}
.sub{color:var(--muted);font-size:12px}
.tabs{display:flex;gap:8px;padding:12px 28px;border-bottom:1px solid var(--border);background:var(--surface);position:sticky;top:0;z-index:20;flex-wrap:wrap}
.tab{background:var(--chip);color:var(--muted);border:1px solid var(--border);padding:8px 14px;border-radius:8px;cursor:pointer;font-weight:600;font-size:13px}
.tab.active{background:#1e3454;color:#fff;border-color:var(--accent)}
main{max-width:1480px;margin:0 auto;padding:24px 28px 64px}
.panel{display:none}.panel.active{display:block}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px;margin-bottom:24px}
.kpi{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:16px}
.kpi .label{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.05em}
.kpi .val{font-size:26px;font-weight:700;margin-top:4px}
.kpi .val.win{color:var(--win)} .kpi .val.loss{color:var(--loss)} .kpi .val.warn{color:var(--warn)}
.filters{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:18px;align-items:center}
select,input{background:var(--surface);color:var(--text);border:1px solid var(--border);border-radius:8px;padding:7px 10px;font-size:13px}
table{width:100%;border-collapse:collapse;background:var(--surface);border:1px solid var(--border);border-radius:12px;overflow:hidden;margin-bottom:24px}
th,td{padding:10px 12px;border-bottom:1px solid var(--border);text-align:left;vertical-align:top;font-size:13px}
th{background:var(--surface2);color:var(--muted);font-weight:600;font-size:12px;text-transform:uppercase;letter-spacing:.04em}
.badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:700}
.badge.win{background:rgba(52,211,153,.15);color:var(--win);border:1px solid rgba(52,211,153,.4)}
.badge.loss{background:rgba(248,113,113,.15);color:var(--loss);border:1px solid rgba(248,113,113,.4)}
.badge.warn{background:rgba(251,191,36,.15);color:var(--warn);border:1px solid rgba(251,191,36,.4)}
.badge.accent{background:rgba(104,169,255,.15);color:var(--accent);border:1px solid rgba(104,169,255,.45)}
.badge.neutral{background:var(--chip);color:var(--muted);border:1px solid var(--border)}
.winner-bar{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.kernel-tbl td{vertical-align:middle}
.thumb-cell img,.thumb-cell video{width:88px;height:66px;object-fit:cover;border-radius:6px;border:1px solid var(--border);background:#090c12;cursor:zoom-in}
.card{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:18px;margin-bottom:18px}
.card-head{display:flex;justify-content:space-between;align-items:flex-start;gap:12px;flex-wrap:wrap;margin-bottom:10px}
.card h3{margin:0;font-size:16px}
.prompt-box{background:#0f141e;border:1px solid var(--border);border-radius:8px;padding:10px 12px;font-size:12px;color:#c7d4ea;margin:8px 0 12px}
.arm-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px}
.arm{background:var(--surface2);border:1px solid var(--border);border-radius:10px;padding:12px;display:flex;flex-direction:column;gap:8px}
.arm img,.arm video{width:100%;max-height:360px;object-fit:contain;border-radius:8px;background:#090c12;cursor:zoom-in}
.arm-title{display:flex;justify-content:space-between;align-items:center;gap:8px;font-weight:700;font-size:13px}
.metrics{display:flex;flex-wrap:wrap;gap:6px}
.chip{background:var(--chip);border:1px solid var(--border);padding:3px 7px;border-radius:6px;font-size:11px;color:#d6e2f5}
.refs{display:flex;gap:8px;margin:6px 0 10px;flex-wrap:wrap}
.refs img{height:64px;border-radius:6px;border:1px solid var(--border);cursor:zoom-in}
details{margin-top:6px;font-size:12px;color:var(--muted)}
details summary{cursor:pointer;color:var(--accent)}
pre{background:#0a0e15;border:1px solid var(--border);border-radius:8px;padding:8px;overflow:auto;font-size:11px;color:#c5d6f0;white-space:pre-wrap}
.lightbox{position:fixed;inset:0;background:rgba(5,8,14,.92);display:none;align-items:center;justify-content:center;z-index:100;padding:24px}
.lightbox.open{display:flex}
.lightbox img{max-width:94vw;max-height:92vh;border-radius:10px;box-shadow:0 20px 60px rgba(0,0,0,.7)}
.empty{padding:28px;text-align:center;color:var(--muted);background:var(--surface);border:1px dashed var(--border);border-radius:12px}
</style>
</head>
<body>
<header>
  <div class="sub">COZY CREATOR BENCHMARK &amp; CHECKING SYSTEM &nbsp;·&nbsp; <span id="gen-at"></span></div>
  <h1 id="report-title">__COZY_BENCH_TITLE__</h1>
  <div class="sub" id="version-line"></div>
</header>
<nav class="tabs" role="tablist">
  <button class="tab active" data-tab="overview">1. Overview &amp; GPU Matrix</button>
  <button class="tab" data-tab="fal">2. Cozy vs fal.ai</button>
  <button class="tab" data-tab="regression">3. Cozy vs Old Cozy &amp; Prompt Enhancers</button>
  <button class="tab" data-tab="comfy">4. Cozy vs ComfyUI (7 GPUs)</button>
  <button class="tab" data-tab="kernels">5. Kernel Matrix (Speed &times; Quality)</button>
</nav>
<main>
  <section id="tab-overview" class="panel active"></section>
  <section id="tab-fal" class="panel"></section>
  <section id="tab-regression" class="panel"></section>
  <section id="tab-comfy" class="panel"></section>
  <section id="tab-kernels" class="panel"></section>
</main>
<div id="lightbox" class="lightbox"><img id="lb-img" alt="Zoomed output"></div>
<script>
const DATA = __COZY_BENCH_DATA__;
const esc = s => String(s ?? '').replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'})[m]);
const fmtSec = v => v == null ? '—' : `${Number(v).toFixed(2)}s`;
const fmtNum = (v, d=2) => v == null ? '—' : Number(v).toFixed(d);
function zoom(src) { const lb = document.getElementById('lightbox'); document.getElementById('lb-img').src = src; lb.classList.add('open'); }
document.getElementById('lightbox').addEventListener('click', function () { this.classList.remove('open'); });
document.addEventListener('click', function (ev) {
  const img = ev.target && ev.target.closest ? ev.target.closest('img[data-zoom-src]') : null;
  if (img) zoom(img.getAttribute('data-zoom-src'));
});

document.getElementById('gen-at').textContent = DATA.generated_at;
document.getElementById('version-line').textContent = `Current Cozy: ${DATA.current_version} · Baseline Cozy: ${DATA.old_version} · Cache: ${DATA.summary.cache.cache_dir}`;

document.querySelectorAll('.tab').forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll('.tab,.panel').forEach(el => el.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById('tab-' + btn.dataset.tab).classList.add('active');
  };
});

function renderTelemetry(tel) {
  if (!tel) return '';
  if (!tel.observability_complete) {
    return `<div class="chip" style="color:var(--warn)">Kernel telemetry: not recorded on this build</div>`;
  }
  const attn = Object.entries(tel.attention_selected || {}).map(([k,v]) => `${k}×${v}`).join(', ') || (tel.attention_applied || []).join(', ') || '—';
  const gemm = Object.entries(tel.gemm_selected || {}).map(([k,v]) => `${k}×${v}`).join(', ') || '—';
  const fb = Object.entries(tel.attention_fallback || {}).map(([k,v]) => `${k}×${v}`).join(', ');
  const sg = Object.entries(tel.step_graph || {}).map(([k,v]) => `${k}:${v}`).join(' ');
  return `<details><summary>Kernel &amp; Memory Dispatch (${esc(attn.slice(0,48))})</summary>
    <pre>Attention: ${esc(attn)}${fb ? '\nFallbacks: ' + esc(fb) : ''}
GEMM:      ${esc(gemm)}
StepGraph: ${esc(sg || '—')}
Varena:    ${esc(JSON.stringify(tel.varena || {}))}
Peak VRAM: ${tel.peak_vram_mib != null ? tel.peak_vram_mib + ' MiB' : '—'}  Throttled: ${tel.throttled ?? '—'}</pre></details>`;
}

function renderEvalChips(ev) {
  if (!ev) return `<span class="chip">cozy-eval: not scored yet</span>`;
  const chips = [];
  if (ev.viescore_sc != null) chips.push(`<span class="chip">VIE SC: <b>${fmtNum(ev.viescore_sc,1)}</b></span>`);
  if (ev.viescore_pq != null) chips.push(`<span class="chip">VIE PQ: <b>${fmtNum(ev.viescore_pq,1)}</b></span>`);
  if (ev.viescore_o != null) chips.push(`<span class="chip">VIE O: <b>${fmtNum(ev.viescore_o,1)}</b></span>`);
  if (ev.face_id != null) chips.push(`<span class="chip">FaceID: <b>${fmtNum(ev.face_id,3)}</b></span>`);
  if (ev.dinov2_i != null) chips.push(`<span class="chip">DINOv2: <b>${fmtNum(ev.dinov2_i,3)}</b></span>`);
  if (ev.clip_i != null) chips.push(`<span class="chip">CLIP-I: <b>${fmtNum(ev.clip_i,3)}</b></span>`);
  if (ev.geneval != null) chips.push(`<span class="chip">GenEval: <b>${fmtNum(ev.geneval,0)}</b></span>`);
  if (ev.dpg != null) chips.push(`<span class="chip">DPG: <b>${fmtNum(ev.dpg,3)}</b></span>`);
  if (ev.ocr_exact != null) chips.push(`<span class="chip">OCR: <b>${Math.round(ev.ocr_exact*100)}%</b></span>`);
  if (ev.ssim != null) chips.push(`<span class="chip">SSIM: <b>${fmtNum(ev.ssim,3)}</b></span>`);
  if (ev.target_ssim != null) chips.push(`<span class="chip">Target SSIM: <b>${fmtNum(ev.target_ssim,3)}</b></span>`);
  if (ev.target_psnr != null) chips.push(`<span class="chip">Target PSNR: <b>${fmtNum(ev.target_psnr,1)} dB</b></span>`);
  if (ev.copy_paste_detected) chips.push(`<span class="badge loss">COPY-PASTE</span>`);
  (ev.failure_flags || []).forEach(f => chips.push(`<span class="badge loss">${esc(f)}</span>`));
  if (!chips.length) chips.push(`<span class="chip">cozy-eval: checked</span>`);
  return chips.join(' ');
}

// The speed verdict of a Cozy and ComfyUI cell. There's none for two sizes.
function speedBadge(row) {
  const size = (rec) => `${rec.width}×${rec.height}`;
  if (row.speed_verdict === 'sizes_differ') return `<span class="badge warn">NO SPEED VERDICT · Cozy ${size(row.cozy)}, ComfyUI ${size(row.comfyui)}</span>`;
  const cls = row.speed_verdict === 'win' ? 'win' : (row.speed_verdict === 'loss' ? 'loss' : 'neutral');
  return `<span class="badge ${cls}">${row.speed_verdict.toUpperCase()}${row.speedup_vs_comfy ? ` · ${row.speedup_vs_comfy}×` : ''}</span>`;
}

// What an empty raw card says: there may be a row that's set aside for its words.
const absent = (r, version) => DATA.apart.some(a => a.model === r.model && a.case_id === r.case_id && a.arm === 'raw' && a.cozy_version === version) ? 'Set aside: see Overview' : 'Missing';

function renderArmCard(label, rec, kept, missing = 'Missing') {
  if (!rec) return `<div class="arm"><div class="arm-title"><span>${esc(label)}</span><span class="badge neutral">${esc(missing)}</span></div></div>`;
  const media = rec.asset
    ? (rec.media_kind === 'video'
        ? `<video controls muted loop src="${esc(rec.asset)}"></video>`
        : `<img src="${esc(rec.asset)}" loading="lazy" data-zoom-src="${esc(rec.asset)}">`)
    : `<div class="empty">${esc(rec.error || rec.notes || rec.status)}</div>`;
  const srcBadge = rec.source === 'live' ? `<span class="badge win">live</span>` : `<span class="badge neutral">${esc(rec.source)}</span>`;
  const rewriteChip = rec.rewrite_s != null ? `<span class="chip">Rewrite: ${fmtSec(rec.rewrite_s)}</span>` : '';
  const keptChip = rec.rewrite_s == null || kept === undefined ? ''
    : !kept ? '<span class="chip">Rewrite not checked</span>'
    : kept.lost.length ? `<span class="badge loss">Rewrite lost ${esc(kept.lost.join(', '))}</span>`
    : kept.asked ? `<span class="chip">Rewrite kept everything (${kept.asked} checked)</span>` : '';
  const execChip = rec.execution_s != null ? `<span class="chip">Exec: ${fmtSec(rec.execution_s)}</span>` : '';
  const resChip = rec.width ? `<span class="chip">${rec.width}×${rec.height}</span>` : '';
  const rationale = rec.eval && rec.eval.vlm_rationale
    ? `<details><summary>Judge rationale</summary><pre>${esc(rec.eval.vlm_rationale)}</pre></details>` : '';
  const promptDiff = rec.prompt_sent && rec.prompt_sent !== rec.prompt_original
    ? `<details><summary>Sent / Rewritten prompt</summary><pre>${esc(rec.prompt_sent)}</pre></details>` : '';
  return `<div class="arm">
    <div class="arm-title"><span>${esc(label)}</span><span>${srcBadge}</span></div>
    ${media}
    <div class="metrics">
      <span class="chip">Time: <b>${fmtSec(rec.time_s)}</b></span>
      ${execChip}${rewriteChip}${keptChip}${resChip}
      ${renderEvalChips(rec.eval)}
    </div>
    ${rec.track === 'cozy' ? renderTelemetry(rec.telemetry) : ''}
    ${promptDiff}${rationale}
  </div>`;
}

(function renderOverview() {
  const s = DATA.summary;
  const gpus = DATA.target_gpus;
  const cellMap = new Map(DATA.comfy_rows.map(r => [`${r.gpu_id}::${r.model}::${r.case_id}`, r]));
  const workloads = [...new Map(DATA.comfy_rows.map(r => [`${r.model}::${r.case_id}`, {model:r.model, model_name:r.model_name, case_id:r.case_id, case_title:r.case_title}])).values()];

  let matrixHtml = `<div class="empty">No Cozy vs ComfyUI cells cached yet. Run <code>cozy-eval bench run --tracks comfyui</code>.</div>`;
  if (workloads.length) {
    matrixHtml = `<table><thead><tr><th>Workload</th>${gpus.map(g => `<th>${esc(g.name)}<br><span class="sub">${esc(g.arch)} · ${g.vram_gib ?? '?'}G</span></th>`).join('')}</tr></thead><tbody>`
      + workloads.map(w => `<tr><td><b>${esc(w.model_name)}</b><br><span class="sub">${esc(w.case_title)}</span></td>`
        + gpus.map(g => {
            const row = cellMap.get(`${g.id}::${w.model}::${w.case_id}`);
            if (!row) return `<td><span class="badge neutral">Not run</span></td>`;
            const c = row.comfyui, z = row.cozy;
            return `<td><div><b>${fmtSec(z?.time_s)}</b> / ${fmtSec(c?.time_s)}</div>${speedBadge(row)}</td>`;
          }).join('') + `</tr>`).join('') + `</tbody></table>`;
  }

  const alertsHtml = DATA.kernel_alerts.length
    ? DATA.kernel_alerts.map(a => `<div class="card"><span class="badge warn">KERNEL ALERT</span> <b>${esc(a.model)}</b> (${esc(a.gpu_sku)}) — ${esc(a.message)}</div>`).join('')
    : `<div class="card"><span class="badge win">OK</span> No kernel fallback or StepGraph eager-drop alerts recorded in cached runs.</div>`;

  const scoringSummary = DATA.scoring.skipped
    ? 'Scoring skipped'
    : `VLM judge — ${DATA.scoring.vlm_enabled ? 'on' : 'off'} · `
      + [['SSIM', 'ssim'], ['FaceID', 'face_id'], ['CLIP-I', 'clip_i'], ['DINOv2-I', 'dinov2_i']]
        .map(([label, key]) => `${label} — ${DATA.scoring[key].configured ? `${DATA.scoring[key].measured_records} measured` : 'off'}`)
        .join(' · ');

  document.getElementById('tab-overview').innerHTML = `
    <div class="kpis">
      <div class="kpi"><div class="label">Cozy vs fal.ai Pairs</div><div class="val">${s.fal_pairs}</div></div>
      <div class="kpi"><div class="label">Old Cozy &amp; PE Cases</div><div class="val">${s.regression_cases}</div></div>
      <div class="kpi"><div class="label">ComfyUI Speed Wins</div><div class="val win">${s.comfy_speed_wins}</div></div>
      <div class="kpi"><div class="label">ComfyUI Speed Losses</div><div class="val ${s.comfy_speed_losses ? 'loss' : 'win'}">${s.comfy_speed_losses}</div></div>
      <div class="kpi"><div class="label">Kernel Sweep Runs</div><div class="val">${s.kernel_sweep_runs || 0}</div></div>
      <div class="kpi"><div class="label">Cached Blobs / Evals</div><div class="val">${s.cache.counts.blobs} / ${s.cache.counts.eval}</div></div>
    </div>
    <p class="sub">${esc(scoringSummary)}</p>
    <h2>Cozy vs ComfyUI Speed Matrix (Cozy / ComfyUI warm median)</h2>
    ${matrixHtml}
    <h2>Kernel Dispatch &amp; Residency Alerts</h2>
    ${alertsHtml}
    ${DATA.apart.length ? `<h2>Saved Rows Beside No Other</h2><details class="card"><summary>${DATA.apart.length} with pictures: their model read names such as &lt;ref1&gt; in place of its labels, or nobody kept what it read</summary>
      <pre>${DATA.apart.map(a => esc(`${a.cozy_version ?? 'unknown'} · ${a.model_name} · ${a.case_id} · ${a.arm} · ${a.gpu_sku ?? 'unknown'}`)).join('\n')}</pre></details>` : ''}`;
})();

(function renderFal() {
  const models = [...new Set(DATA.fal_rows.map(r => r.model))];
  const el = document.getElementById('tab-fal');
  el.innerHTML = `<div class="filters">
    <select id="fal-model"><option value="">All models (${models.length})</option>${models.map(m => `<option value="${esc(m)}">${esc(m)}</option>`).join('')}</select>
  </div><div id="fal-list"></div>`;
  function draw() {
    const mf = document.getElementById('fal-model').value;
    const rows = DATA.fal_rows.filter(r => !mf || r.model === mf);
    document.getElementById('fal-list').innerHTML = rows.length ? rows.map(r => `
      <div class="card">
        <div class="card-head">
          <h3>${esc(r.model_name)} — ${esc(r.case_title)} <span class="badge neutral">${esc(r.category)}</span></h3>
          <div>${r.speed_ratio != null ? `<span class="badge ${r.speed_ratio >= 1 ? 'win' : 'warn'}">Cozy ${r.speed_ratio}× vs fal</span>` : ''}</div>
        </div>
        <div class="prompt-box">${esc(r.prompt)}</div>
        ${r.refs.length ? `<div class="refs">${r.refs.map(u => `<img src="${esc(u)}" data-zoom-src="${esc(u)}">`).join('')}</div>` : ''}
        <div class="arm-grid">
          ${renderArmCard('Cozy (' + (r.cozy?.cozy_version || DATA.current_version || 'current') + ')', r.cozy, undefined, absent(r, DATA.current_version))}
          ${renderArmCard('fal.ai (' + (r.fal?.fal_endpoint || 'oracle') + ')', r.fal)}
        </div>
      </div>`).join('') : `<div class="empty">No fal.ai comparison records found.</div>`;
  }
  document.getElementById('fal-model').onchange = draw;
  draw();
})();

(function renderReg() {
  const models = [...new Set(DATA.reg_rows.map(r => r.model))];
  const el = document.getElementById('tab-regression');
  el.innerHTML = `<div class="filters">
    <select id="reg-model"><option value="">All models (${models.length})</option>${models.map(m => `<option value="${esc(m)}">${esc(m)}</option>`).join('')}</select>
  </div><div id="reg-averages"></div><div id="reg-list"></div>`;
  function averages(a) {
    return `<div class="card">
      <div class="card-head"><h3>${esc(a.model)} — averages over the ${a.cases} case(s) every arm finished${a.none.map(x => `; no result: ${esc(x)}`).join('')}</h3></div>
      <table><thead><tr><th></th>${a.arms.map(x => `<th>${esc(x.label)}<br><span class="sub">${x.finished} finished</span></th>`).join('')}<th>Cases</th></tr></thead>
      <tbody>${a.scores.map(s => `<tr><td>${esc(s.name)}</td>${s.counts ? s.counts.map(n => `<td>${n}</td>`).join('') : s.means.map(m => `<td>${fmtNum(m, 3)}</td>`).join('')}<td>${s.cases}</td></tr>`).join('')}</tbody></table>
    </div>`;
  }
  function draw() {
    const mf = document.getElementById('reg-model').value;
    document.getElementById('reg-averages').innerHTML = DATA.arm_averages.filter(a => !mf || a.model === mf).map(averages).join('');
    const rows = DATA.reg_rows.filter(r => !mf || r.model === mf);
    document.getElementById('reg-list').innerHTML = rows.length ? rows.map(r => `
      <div class="card">
        <div class="card-head">
          <h3>${esc(r.model_name)} — ${esc(r.case_title)} <span class="badge neutral">${esc(r.category)}</span></h3>
        </div>
        <div class="prompt-box">${esc(r.prompt)}</div>
        ${r.refs.length ? `<div class="refs">${r.refs.map(u => `<img src="${esc(u)}" data-zoom-src="${esc(u)}">`).join('')}</div>` : ''}
        ${r.other_words ? `<div><span class="badge warn">NO VERDICT</span> Old and Current read other words, so this doesn't show which version is better.
          <details><summary>What each read</summary><pre>${r.other_words.map((w, i) => `${i ? 'Current' : 'Old'}: ${esc(w)}`).join('\n\n')}</pre></details></div>` : ''}
        <div class="arm-grid">
          ${renderArmCard('Old Cozy (' + DATA.old_version + ' raw)', r.old_raw, undefined, absent(r, DATA.old_version))}
          ${renderArmCard('Current Cozy (' + DATA.current_version + ' raw)', r.cur_raw, undefined, absent(r, DATA.current_version))}
          ${renderArmCard('Official / Native PE', r.official_pe, r.official_kept)}
          ${renderArmCard('Qwen-4 PE (Cozy Custom)', r.qwen4_pe, r.qwen4_kept)}
        </div>
      </div>`).join('') : `<div class="empty">No regression / prompt-enhancer records found.</div>`;
  }
  document.getElementById('reg-model').onchange = draw;
  draw();
})();

(function renderComfy() {
  const gpus = [...new Set(DATA.comfy_rows.map(r => r.gpu_id))];
  const el = document.getElementById('tab-comfy');
  el.innerHTML = `<div class="filters">
    <select id="comfy-gpu"><option value="">All GPUs (${gpus.length})</option>${gpus.map(g => `<option value="${esc(g)}">${esc(g)}</option>`).join('')}</select>
    <select id="comfy-verdict"><option value="">All verdicts</option><option value="loss">Losses only</option><option value="win">Wins only</option><option value="sizes_differ">Two sizes only</option></select>
  </div><div id="comfy-list"></div>`;
  function draw() {
    const gf = document.getElementById('comfy-gpu').value;
    const vf = document.getElementById('comfy-verdict').value;
    const rows = DATA.comfy_rows.filter(r => (!gf || r.gpu_id === gf) && (!vf || r.speed_verdict === vf));
    document.getElementById('comfy-list').innerHTML = rows.length ? rows.map(r => `
      <div class="card">
        <div class="card-head">
          <h3>${esc(r.gpu_name)} · ${esc(r.model_name)} — ${esc(r.case_title)}</h3>
          <div>
            ${speedBadge(r)}
            ${r.precision_note ? `<span class="badge warn">${esc(r.precision_note)}</span>` : ''}
          </div>
        </div>
        <div class="arm-grid">
          ${renderArmCard('Cozy (' + (r.cozy?.worker_sha || r.cozy?.cozy_version || DATA.current_version || 'current') + ')', r.cozy)}
          ${renderArmCard('ComfyUI (' + (r.comfyui?.comfy_fingerprint?.comfyui_sha || 'cached') + ')', r.comfyui)}
        </div>
      </div>`).join('') : `<div class="empty">No Cozy vs ComfyUI records match this filter.</div>`;
  }
  document.getElementById('comfy-gpu').onchange = draw;
  document.getElementById('comfy-verdict').onchange = draw;
  draw();
})();

(function renderKernels() {
  const rowsAll = DATA.kernel_rows || [];
  const catalog = DATA.kernel_settings_catalog || [];
  const el = document.getElementById('tab-kernels');

  if (!rowsAll.length) {
    const catRows = catalog.map(k => `<tr>
      <td><code>${esc(k.id)}</code></td>
      <td>${esc(k.label)}</td>
      <td><span class="badge ${k.is_lossy ? 'warn' : 'accent'}">${k.is_lossy ? 'LOSSY' : 'EXACT'}</span></td>
      <td><code>${esc((k.supported_arches || []).join(', '))}</code></td>
      <td class="sub">${esc(k.notes)}</td>
    </tr>`).join('');
    el.innerHTML = `<div class="card">
      <h3>No Kernel Settings Sweep Records Cached Yet</h3>
      <p class="sub">Benchmark exact vs. lossy attention kernels across models and GPUs (with automatic Strassen telemetry pin verification, Wang-2004 SSIM / 5-scale MS-SSIM / PSNR vs exact <code>cudnn9</code> reference, and optional VIEScore + OCR delta):</p>
      <pre>cozy-eval bench kernel-sweep \\
  --machine &lt;pod&gt; \\
  --gpu rtx-5090 \\
  --models qwen-image-2,flux-2 \\
  --warm-repeats 2 \\
  --vlm-url &lt;openai-compatible-url&gt; \\
  --cache-dir &lt;cache-dir&gt; \\
  --out &lt;reports-dir&gt;/kernel-matrix</pre>
      <p class="sub">Default runs in Tabs 2–4 are isolated from kernel-sweep cache entries. Quality floors for Data-Driven Winner badges: Exact drift check <code>SSIM &ge; 0.995</code>; Lossy quality floor <code>SSIM &ge; 0.85</code> and <code>VIEScore &Delta; &ge; -0.3</code>.</p>
      ${catRows ? `<h4>Registered Kernel Settings Catalog (${catalog.length})</h4><table><thead><tr><th>ID</th><th>Label</th><th>Class</th><th>Supported Arches</th><th>Notes</th></tr></thead><tbody>${catRows}</tbody></table>` : ''}
    </div>`;
    return;
  }

  const gpus = [...new Set(rowsAll.map(r => r.gpu_id))];
  const models = [...new Set(rowsAll.map(r => r.model))];
  el.innerHTML = `<div class="filters">
    <select id="kern-gpu"><option value="">All GPUs (${gpus.length})</option>${gpus.map(g => `<option value="${esc(g)}">${esc(g)}</option>`).join('')}</select>
    <select id="kern-model"><option value="">All models (${models.length})</option>${models.map(m => `<option value="${esc(m)}">${esc(m)}</option>`).join('')}</select>
    <select id="kern-class"><option value="">Exact &amp; Lossy</option><option value="exact">Exact only</option><option value="lossy">Lossy only</option></select>
  </div><div id="kern-list"></div>`;

  function fmtDelta(v, d=2, floor=-0.3) {
    if (v == null) return '—';
    const n = Number(v);
    const sign = n > 0 ? '+' : '';
    const cls = n >= floor ? 'win' : 'loss';
    return `<span style="color:var(--${cls})">${sign}${n.toFixed(d)}</span>`;
  }

  function renderObserved(entry) {
    const sel = entry.attention_selected || {};
    const pairs = Object.entries(sel).map(([k,v]) => `${k}×${v}`);
    if (pairs.length) return `<code>${esc(pairs.join(', '))}</code>`;
    const obs = entry.observed_attention || [];
    if (obs.length) return `<code>${esc(obs.join(', '))}</code>`;
    return `<span class="sub">—</span>`;
  }

  function renderQualityCell(entry) {
    if (entry.group_exclusion) return '<span class="badge warn">' + esc(entry.group_exclusion) + '</span>';
    if (entry.is_ref && entry.ranked_s == null) return "Incomplete reference";
    if (entry.is_ref) return `<span class="badge accent">EXACT REF</span>`;
    const c = entry.ref_comparison;
    if (!c) return `<span class="sub">No cudnn9 ref</span>`;
    if (c.incomplete_reason) return '<span class="badge warn">' + esc(c.incomplete_reason) + '</span> SSIM: ' + fmtNum(c.ssim, 4);
    const ssimCls = entry.is_lossy
      ? (c.ssim != null && c.ssim >= 0.85 ? 'win' : 'loss')
      : (c.exact_drift_flagged ? 'loss' : 'win');
    const kfNote = c.video_keyframes_compared ? ` <span class="sub">(${c.video_keyframes_compared}f)</span>` : '';
    return `<div>SSIM: <b style="color:var(--${ssimCls})">${fmtNum(c.ssim, 4)}</b>${kfNote}</div>
      <div class="sub">MS-SSIM: ${fmtNum(c.ms_ssim, 4)} · PSNR: ${c.psnr_db != null ? fmtNum(c.psnr_db, 1) + ' dB' : '—'}</div>
      ${c.candidate_invalid ? `<span class="badge loss">INVALID OUTPUT</span>` : c.exact_drift_flagged ? `<span class="badge loss">EXACT DRIFT &lt; 0.995</span>` : ''}
      ${entry.is_lossy ? `<span class="badge ${c.meets_quality_floor ? 'win' : 'loss'}">${c.meets_quality_floor ? 'FLOOR PASS' : 'FLOOR FAIL'}</span>` : ''}`;
  }

  function renderVieCell(entry) {
    const ev = entry.record && entry.record.eval;
    const c = entry.ref_comparison;
    const vieO = ev && ev.viescore_o != null ? `<b>${fmtNum(ev.viescore_o, 2)}</b>` : '—';
    const delta = c && c.viescore_o_delta != null ? ` (${fmtDelta(c.viescore_o_delta, 2)})` : '';
    const ocr = ev && ev.ocr_exact != null ? `<div class="sub">OCR: ${Math.round(ev.ocr_exact * 100)}%${c && c.ocr_exact_delta != null ? ` (${fmtDelta(c.ocr_exact_delta * 100, 1, -2.0)}pp)` : ''}</div>` : '';
    return `<div>${vieO}${delta}</div>${ocr}`;
  }

  function draw() {
    const gf = document.getElementById('kern-gpu').value;
    const mf = document.getElementById('kern-model').value;
    const cf = document.getElementById('kern-class').value;
    const groups = rowsAll.filter(r => (!gf || r.gpu_id === gf) && (!mf || r.model === mf));
    const rendered = groups.map(g => {
      const entries = (g.entries || []).filter(e => !cf || (cf === 'lossy' ? e.is_lossy : !e.is_lossy));
      if (!entries.length) return '';
      const winExact = (g.entries || []).find(e => e.kernel_setting === g.winner_exact_kernel);
      const winLossy = (g.entries || []).find(e => e.kernel_setting === g.winner_lossy_kernel);
      const hasLossy = (g.entries || []).some(e => e.is_lossy);
      const winnerBadges = `
        ${winExact ? `<span class="badge accent">★ Fastest Exact: ${esc(winExact.kernel_setting)} (${fmtSec(winExact.ranked_s)}${winExact.speedup_vs_cudnn9 ? ' · ' + winExact.speedup_vs_cudnn9 + '×' : ''})</span>` : ''}
        ${winLossy ? `<span class="badge win">★ Fastest Lossy (Floor Pass): ${esc(winLossy.kernel_setting)} (${fmtSec(winLossy.ranked_s)}${winLossy.speedup_vs_cudnn9 ? ' · ' + winLossy.speedup_vs_cudnn9 + '×' : ''})</span>` : (hasLossy ? `<span class="badge warn">No lossy kernel met SSIM &ge; 0.85 / VIE &Delta; &ge; -0.3</span>` : '')}
      `;
      const tableRows = entries.map(e => {
        const sp = e.is_ref && e.ranked_s != null
          ? `<span class="badge neutral">1.00× (ref)</span>`
          : (e.speedup_vs_cudnn9 != null
              ? `<span class="badge ${e.speedup_vs_cudnn9 >= 1.02 ? 'win' : (e.speedup_vs_cudnn9 < 0.98 ? 'loss' : 'neutral')}">${fmtNum(e.speedup_vs_cudnn9, 2)}×</span>`
              : '—');
        const badges = [
          `<span class="badge ${e.is_lossy ? 'warn' : 'accent'}">${e.is_lossy ? 'LOSSY' : 'EXACT'}</span>`,
          e.is_exact_winner ? `<span class="badge accent">★ EXACT WINNER</span>` : '',
          e.is_lossy_winner ? `<span class="badge win">★ LOSSY WINNER</span>` : '',
          e.unapplied_pin ? `<span class="badge loss">UNAPPLIED PIN</span>` : '',
          e.record && e.record.status !== 'ok' ? `<span class="badge loss">${esc(e.record.status)}</span>` : '',
        ].filter(Boolean).join(' ');
        const asset = e.record && e.record.asset;
        const thumb = asset
          ? (e.record.media_kind === 'video'
              ? `<video muted loop controls src="${esc(asset)}"></video>`
              : `<img src="${esc(asset)}" loading="lazy" data-zoom-src="${esc(asset)}">`)
          : `<span class="sub">—</span>`;
        return `<tr>
          <td><div><b>${esc(e.kernel_setting)}</b></div><div class="sub">${esc(e.label)}</div><div style="margin-top:4px">${badges}</div></td>
          <td><div>Exec: <b>${fmtSec(e.exec_s)}</b></div><div class="sub">E2E: ${fmtSec(e.e2e_s)}</div></td>
          <td>${sp}</td>
          <td>${renderObserved(e)}</td>
          <td>${renderQualityCell(e)}</td>
          <td>${renderVieCell(e)}</td>
          <td class="thumb-cell">${thumb}</td>
        </tr>`;
      }).join('');

      const cards = entries.map(e => {
        const title = `${e.kernel_setting} · ${e.is_lossy ? 'Lossy' : 'Exact'}${e.speedup_vs_cudnn9 ? ' · ' + e.speedup_vs_cudnn9 + '×' : ''}`;
        return renderArmCard(title, e.record);
      }).join('');

      return `<div class="card">
        <div class="card-head">
          <h3>${esc(g.gpu_name)} <span class="badge neutral">${esc(g.gpu_arch)}</span> · ${esc(g.model_name)} — ${esc(g.case_title)}</h3>
          <div class="winner-bar">${winnerBadges}</div>
        </div>
        ${g.prompt ? `<div class="prompt-box">${esc(g.prompt)}</div>` : ''}
        ${g.refs && g.refs.length ? `<div class="refs">${g.refs.map(u => `<img src="${esc(u)}" data-zoom-src="${esc(u)}">`).join('')}</div>` : ''}
        <table class="kernel-tbl">
          <thead><tr>
            <th>Kernel Setting</th>
            <th>Warm Median (Exec / E2E)</th>
            <th>Speedup vs cudnn9</th>
            <th>Observed Dispatched Kernels</th>
            <th>Quality vs cudnn9 Ref</th>
            <th>VIEScore O (&Delta;)</th>
            <th>Preview</th>
          </tr></thead>
          <tbody>${tableRows}</tbody>
        </table>
        <details open><summary>Side-by-Side Visual Previews &amp; Full Strassen Telemetry (${entries.length} kernels)</summary>
          <div class="arm-grid" style="margin-top:10px">${cards}</div>
        </details>
      </div>`;
    }).filter(Boolean).join('');
    document.getElementById('kern-list').innerHTML = rendered || `<div class="empty">No kernel-sweep records match this filter.</div>`;
  }

  document.getElementById('kern-gpu').onchange = draw;
  document.getElementById('kern-model').onchange = draw;
  document.getElementById('kern-class').onchange = draw;
  draw();
})();
</script>
</body>
</html>
"##;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::schema::KernelTelemetry;
    mod arms;
    mod qualification;

    fn make_test_png(seed: u8) -> Vec<u8> {
        let mut rgb = vec![0u8; 32 * 32 * 3];
        for (i, px) in rgb.chunks_exact_mut(3).enumerate() {
            px[0] = seed.wrapping_add((i % 251) as u8);
            px[1] = seed.wrapping_add(((i * 3) % 251) as u8);
            px[2] = seed.wrapping_add(((i * 7) % 251) as u8);
        }
        strassen_media::encode_png_rgb(&rgb, 32, 32).unwrap()
    }

    fn base_record(cache_key: &str, case_id: &str, version: &str) -> CacheRecord {
        CacheRecord {
            arm: "raw".to_owned(),
            cache_key: cache_key.to_owned(),
            case_id: case_id.to_owned(),
            cold_s: None,
            comfy_fingerprint: BTreeMap::new(),
            cozy_version: Some(version.to_owned()),
            created_at: "2026-12-18T00:00:00Z".to_owned(),
            error: None,
            execution_s: Some(1.0),
            fal_endpoint: None,
            gpu_sku: Some("h100-sxm5-80gb".to_owned()),
            gpu_memory_limit: None,
            height: Some(32),
            kernel_setting: None,
            lane: None,
            media_kind: "image".to_owned(),
            metadata: BTreeMap::new(),
            model: "flux-2".to_owned(),
            notes: String::new(),
            output_blob: None,
            output_sha256: None,
            precision: None,
            prompt_original: "synthetic prompt".to_owned(),
            prompt_sent: "synthetic prompt".to_owned(),
            ref_paths: Vec::new(),
            ref_sha256s: Vec::new(),
            rewrite_s: None,
            run_id: None,
            seed: Some(42),
            source: "live".to_owned(),
            status: "ok".to_owned(),
            steps: None,
            telemetry: KernelTelemetry::default(),
            track: "cozy".to_owned(),
            wall_s: Some(1.0),
            warm_median_s: Some(1.0),
            warm_times_s: vec![1.0],
            width: Some(32),
            worker_sha: None,
        }
    }

    #[test]
    fn cached_edits_keep_near_matches_diagnostic() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = BenchCache::open(tmp.path().join("cache")).unwrap();
        let mut rgb = vec![0; 100 * 100 * 3];
        for (i, value) in rgb.iter_mut().enumerate() {
            *value = (i % 128) as u8;
        }
        let store = |pixels: &[u8]| {
            let png = strassen_media::encode_png_rgb(pixels, 100, 100).unwrap();
            cache.put_blob_bytes(&png, "png").unwrap()
        };
        let (sha, blob) = store(&rgb);
        let mut record = base_record("edited", "paint", "rc/0.30.0");
        record.ref_sha256s.push(sha);
        record.ref_paths.push(blob);
        let case: PromptCase = serde_json::from_value(json!({
            "id":"paint", "title":"local edit", "category":"edit",
            "prompt":"Paint a white square", "ref_paths":record.ref_paths
        })).unwrap();
        for copied in [true, false] {
            if !copied {
                for y in 0..10 {
                    rgb[y * 300..y * 300 + 30].fill(255);
                }
            }
            let (sha, blob) = store(&rgb);
            record.output_sha256 = Some(sha);
            record.output_blob = Some(blob);
            let (score, _) = score_record_if_needed(
                &cache, &record, Some(&case), &BenchScorers::none(), true
            ).unwrap().unwrap();
            assert!(score.ssim.unwrap() > 0.97);
            assert_eq!(score.copy_paste_detected, Some(copied));
        }
    }

    /// Which arm is faster is said only of two pictures of one size, and by the files: a record can have the size that was asked for.
    #[test]
    fn a_speed_verdict_needs_two_pictures_of_one_size() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = BenchCache::open(tmp.path().join("cache")).unwrap();
        for (case, ours, theirs) in [("same", 32u32, 32), ("larger", 64, 32), ("no_file", 64, 0)] {
            for (track, size, seconds) in [("cozy", ours, 1.0), ("comfyui", theirs, 2.0)] {
                let mut rec = base_record(&format!("{track}-{case}"), case, "rc/0.30.0");
                rec.track = track.to_owned();
                (rec.warm_median_s, rec.wall_s, rec.execution_s) = (Some(seconds), Some(seconds), Some(seconds));
                if track == "comfyui" {
                    (rec.arm, rec.cozy_version) = ("comfyui".to_owned(), None);
                }
                if size > 0 {
                    let png = strassen_media::encode_png_rgb(&vec![90; (size * size * 3) as usize], size, size).unwrap();
                    let (sha, blob) = cache.put_blob_bytes(&png, "png").unwrap();
                    (rec.output_sha256, rec.output_blob) = (Some(sha), Some(blob));
                }
                cache.put_record(&rec).unwrap();
            }
        }
        // One from before, of another size, whose key sorts behind the new one's.
        let mut old = cache.get_record("comfyui", "comfyui-same").unwrap().unwrap();
        let png = strassen_media::encode_png_rgb(&[90; 16 * 16 * 3], 16, 16).unwrap();
        (old.cache_key, old.created_at) = ("comfyui-same-old".to_owned(), "2026-12-17T00:00:00Z".to_owned());
        old.output_blob = Some(cache.put_blob_bytes(&png, "png").unwrap().1);
        cache.put_record(&old).unwrap();
        // And a newer one that failed.
        let mut failed = cache.get_record("comfyui", "comfyui-same").unwrap().unwrap();
        (failed.cache_key, failed.created_at) = ("comfyui-same-retry".to_owned(), "2026-12-19T00:00:00Z".to_owned());
        (failed.status, failed.warm_median_s, failed.wall_s, failed.execution_s, failed.output_blob) = ("oom".to_owned(), None, None, None, None);
        cache.put_record(&failed).unwrap();
        let cfg = BenchReportConfig { current_version: Some("rc/0.30.0".to_owned()), skip_eval: true, ..BenchReportConfig::default() };
        let summary = generate_report(&cache, &tmp.path().join("report"), &cfg, &BenchScorers::none()).unwrap();
        assert_eq!((summary.comfy_speed_wins, summary.comfy_speed_losses, summary.comfy_sizes_differ), (1, 0, 2));
        let data: Value = serde_json::from_slice(&fs::read(&summary.data_json).unwrap()).unwrap();
        let row = |case: &str| data["comfy_rows"].as_array().unwrap().iter().find(|row| row["case_id"] == case).unwrap().clone();
        assert_eq!((&row("same")["speed_verdict"], &row("same")["speedup_vs_comfy"]), (&json!("win"), &json!(2.0)));
        for case in ["larger", "no_file"] {
            let row = row(case);
            assert_eq!((&row["speed_verdict"], &row["speedup_vs_comfy"]), (&json!("sizes_differ"), &Value::Null), "{case}");
            assert_eq!((&row["cozy"]["width"], &row["comfyui"]["width"]), (&json!(64), &json!(32)), "{case}");
        }
    }

    /// If the models of an old and a current row read other words, the report says so beside both. A row with a name in place of its label, or
    /// from before rows kept what was read, stands beside none, nor beside fal.ai's.
    #[test]
    fn rows_whose_models_read_other_words_give_no_verdict() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = BenchCache::open(tmp.path().join("cache")).unwrap();
        let png = strassen_media::encode_png_rgb(&[90; 32 * 32 * 3], 32, 32).unwrap();
        let blob = cache.put_blob_bytes(&png, "png").unwrap().1;
        let put = |case: &str, version: Option<&str>, sent: &str, read: Option<&str>| {
            let mut rec = base_record(&format!("{case}-{}", version.unwrap_or("fal")), case, version.unwrap_or_default());
            if version.is_none() {
                (rec.track, rec.arm, rec.cozy_version) = ("fal".to_owned(), "fal".to_owned(), None);
            }
            (rec.prompt_sent, rec.output_blob) = (sent.to_owned(), Some(blob.clone()));
            rec.ref_paths = if case == "text" { vec![] } else { vec![blob.clone()] };
            if let Some(read) = read {
                let record = json!({"result": {"prompt": read}});
                words::keep(&mut rec.metadata, "flux.3-klein/image", sent, &record);
            }
            cache.put_record(&rec).unwrap();
        };
        let (old, new) = (Some("0.29.0"), Some("0.30.0"));
        let typed = "Edit <edit:ref1>: a scarf";
        put("text", old, "a fox", None);
        put("text", new, "a fox", Some("a fox"));
        put("same", old, typed, Some("Edit image 1: a scarf"));
        put("same", new, typed, Some("Edit image 1: a  scarf\n"));
        put("before", old, typed, None);
        put("before", new, typed, Some("Edit image 1: a scarf"));
        put("other", old, typed, Some("Image 1 with a scarf"));
        put("other", new, typed, Some("Edit image 1: a scarf"));
        put("names", new, typed, Some(typed));
        for case in ["same", "names"] {
            put(case, None, "Edit the input image: a scarf", None);
        }

        // A run that failed read nothing. It's told of as one, not as set aside.
        put("failed_before", new, typed, Some("Edit image 1: a scarf"));
        for (case, version) in [("failed", "0.30.0"), ("failed_before", "0.29.0")] {
            let mut failed = base_record(&format!("{case}-crash"), case, version);
            (failed.status, failed.prompt_sent, failed.ref_paths) = ("failed".to_owned(), typed.to_owned(), vec![blob.clone()]);
            cache.put_record(&failed).unwrap();
        }

        let cfg = BenchReportConfig { skip_eval: true, ..BenchReportConfig::default() };
        let summary = generate_report(&cache, &tmp.path().join("report"), &cfg, &BenchScorers::none()).unwrap();
        let data: Value = serde_json::from_slice(&fs::read(&summary.data_json).unwrap()).unwrap();
        assert!(data["integrity_warnings"][0].as_str().unwrap().starts_with("excluded 1 `0.30.0` record(s) with no output blob"), "{}", data["integrity_warnings"]);
        let row = |tab: &str, case: &str| data[tab].as_array().unwrap().iter().find(|row| row["case_id"] == case).cloned().unwrap_or_default();
        let pair = |case: &str| (row("reg_rows", case)["old_raw"].is_object(), row("reg_rows", case)["cur_raw"].is_object());
        assert_eq!(["text", "same", "before", "other", "names"].map(pair), [(true, true), (true, true), (false, true), (true, true), (false, false)]);
        for case in ["text", "same", "before", "failed_before"] {
            assert!(row("reg_rows", case)["other_words"].is_null(), "{case}");
        }
        assert_eq!(row("reg_rows", "other")["other_words"], json!(["Image 1 with a scarf", "Edit image 1: a scarf"]));
        assert_eq!((row("fal_rows", "same")["cozy"].is_object(), row("fal_rows", "names")["cozy"].is_object()), (true, false));
        let apart: Vec<_> = data["apart"].as_array().unwrap().iter().map(|row| row["case_id"].as_str().unwrap()).collect();
        assert_eq!(apart, ["before", "names"]);
    }

    #[test]
    fn report_excludes_current_no_blob_flags_missing_refs_and_grades_expected_outputs() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = BenchCache::open(tmp.path().join("cache")).unwrap();
        let out_dir = tmp.path().join("report");

        // 1. Blob-backed `t2i` record with matching `expected_outputs` target image.
        let t2i_bytes = make_test_png(17);
        let (t2i_sha, t2i_blob) = cache.put_blob_bytes(&t2i_bytes, "png").unwrap();
        let expected_path = tmp.path().join("desired_t2i.png");
        fs::write(&expected_path, &t2i_bytes).unwrap();
        let mut t2i_rec = base_record("cozy-t2i-ok", "t2i", "rc/0.29.0");
        t2i_rec.output_blob = Some(t2i_blob);
        t2i_rec.output_sha256 = Some(t2i_sha);
        cache.put_record(&t2i_rec).unwrap();

        // 2. Blobless (`NO_BLOB`) `poster` record for `current_version`: must be excluded from cards.
        let no_blob_rec = base_record("cozy-poster-noblob", "poster", "rc/0.29.0");
        cache.put_record(&no_blob_rec).unwrap();

        // 3. Blob-backed `edit` record for `current_version` with empty `ref_paths`: triggers integrity warning.
        let edit_bytes = make_test_png(99);
        let (edit_sha, edit_blob) = cache.put_blob_bytes(&edit_bytes, "png").unwrap();
        let mut edit_rec = base_record("cozy-edit-missing-ref", "edit", "rc/0.29.0");
        edit_rec.output_blob = Some(edit_blob);
        edit_rec.output_sha256 = Some(edit_sha);
        cache.put_record(&edit_rec).unwrap();

        let t2i_case = PromptCase {
            id: "t2i".to_owned(),
            title: "Synthetic T2I".to_owned(),
            category: "t2i".to_owned(),
            media_kind: "image".to_owned(),
            prompt: "synthetic prompt".to_owned(),
            cozy_prompt: None,
            ref_paths: Vec::new(),
            ref_roles: Vec::new(),
            seed: 42,
            width: Some(32),
            height: Some(32),
            aspect_ratio: Some("1:1".to_owned()),
            duration_s: None,
            expect_audio: false,
            is_human: false,
            expect_scene_change: false,
            expected_text: Vec::new(),
            expected_outputs: vec![expected_path.to_string_lossy().into_owned()],
            item: None,
        };

        let cfg = BenchReportConfig {
            title: "Test Report".to_owned(),
            current_version: Some("rc/0.29.0".to_owned()),
            old_version: Some("v0.1.0".to_owned()),
            skip_eval: false,
            rescore: false,
            blind: false,
            cases: vec![t2i_case],
        };

        let summary = generate_report(&cache, &out_dir, &cfg, &BenchScorers::none()).unwrap();
        // `poster` (NO_BLOB) excluded -> only `t2i` and `edit` remain in reg_rows.
        assert_eq!(summary.regression_cases, 2);
        assert!(
            summary
                .integrity_warnings
                .iter()
                .any(|w| w.contains("no output blob")),
            "expected NO_BLOB exclusion warning, got: {:?}",
            summary.integrity_warnings
        );
        assert!(
            summary
                .integrity_warnings
                .iter()
                .any(|w| w.contains("flux-2/edit") && w.contains("ref_paths")),
            "expected missing ref_paths integrity warning, got: {:?}",
            summary.integrity_warnings
        );

        let report_data: Value =
            serde_json::from_str(&fs::read_to_string(&summary.data_json).unwrap()).unwrap();
        let reg_rows = report_data["reg_rows"].as_array().unwrap();
        assert!(
            !reg_rows.iter().any(|r| r["case_id"] == "poster"),
            "NO_BLOB current_version record must not appear in reg_rows"
        );
        let t2i_row = reg_rows.iter().find(|r| r["case_id"] == "t2i").unwrap();
        let target_ssim = t2i_row["cur_raw"]["eval"]["target_ssim"].as_f64().unwrap();
        let target_ms_ssim = t2i_row["cur_raw"]["eval"]["target_ms_ssim"].as_f64().unwrap();
        let target_psnr = t2i_row["cur_raw"]["eval"]["target_psnr"].as_f64().unwrap();
        assert!((target_ssim - 1.0).abs() < 1e-4, "target_ssim={target_ssim}");
        assert!(
            (target_ms_ssim - 1.0).abs() < 1e-4,
            "target_ms_ssim={target_ms_ssim}"
        );
        assert!(target_psnr >= 40.0, "target_psnr={target_psnr}");
    }

    #[test]
    fn resolve_versions_orders_by_semver_and_pairs_monotonic_rcs() {
        let s = |xs: &[&str]| xs.iter().map(|v| (*v).to_owned()).collect::<Vec<_>>();

        // Monotonic RCs pair `rc.2` vs `rc.1` (and `rc.10` > `rc.2`), ignoring legacy `v0.1.0`.
        assert_eq!(
            resolve_versions(&s(&["v0.1.0", "0.29.0-rc.2", "0.29.0-rc.1"]), None, None),
            ("0.29.0-rc.2".to_owned(), "0.29.0-rc.1".to_owned())
        );
        assert_eq!(
            resolve_versions(
                &s(&["v0.1.0", "0.29.0-rc.10", "0.29.0-rc.2", "0.29.0-rc.1"]),
                None,
                None
            ),
            ("0.29.0-rc.10".to_owned(), "0.29.0-rc.2".to_owned())
        );
        // `0.29.0-rc.1` compares against `0.28.0`.
        assert_eq!(
            resolve_versions(&s(&["0.29.0-rc.1", "0.28.0"]), None, None),
            ("0.29.0-rc.1".to_owned(), "0.28.0".to_owned())
        );
        // Owner refinement: `0.29.0-dev+edbeb60e` -> `0.29.0-rc.1+d3a30e9e` auto-pairs cleanly.
        assert_eq!(
            resolve_versions(
                &s(&["0.29.0-rc.1+d3a30e9e", "0.29.0-dev+edbeb60e"]),
                None,
                None
            ),
            (
                "0.29.0-rc.1+d3a30e9e".to_owned(),
                "0.29.0-dev+edbeb60e".to_owned()
            )
        );
        // Explicit `current_version` picks immediately preceding SemVer version.
        assert_eq!(
            resolve_versions(
                &s(&["0.28.0", "0.29.0-rc.1", "0.29.0-rc.2", "0.29.0-rc.3"]),
                Some("0.29.0-rc.2"),
                None
            ),
            ("0.29.0-rc.2".to_owned(), "0.29.0-rc.1".to_owned())
        );
        // Single cached version falls back to `"none"` (never hardcoded `"v0.1.0"`).
        assert_eq!(
            resolve_versions(&s(&["0.29.0-rc.1+d3a30e9e"]), None, None),
            ("0.29.0-rc.1+d3a30e9e".to_owned(), "none".to_owned())
        );
    }

    #[test]
    fn report_never_falls_back_to_stale_version_on_tab2_or_tab3() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = BenchCache::open(tmp.path().join("cache")).unwrap();
        let out_dir = tmp.path().join("report");

        let img_bytes = make_test_png(33);
        let (sha, blob) = cache.put_blob_bytes(&img_bytes, "png").unwrap();

        let make_rec = |key: &str, track: &str, model: &str, arm: &str, ver: Option<&str>| {
            let mut r = base_record(key, "t2i", ver.unwrap_or(""));
            r.track = track.to_owned();
            r.model = model.to_owned();
            r.arm = arm.to_owned();
            r.rewrite_s = matches!(arm, "official" | "qwen4").then_some(1.0);
            r.cozy_version = ver.map(str::to_owned);
            r.output_blob = Some(blob.clone());
            r.output_sha256 = Some(sha.clone());
            r
        };

        // fal.ai oracle records for both models.
        cache
            .put_record(&make_rec("fal-flux2-t2i", "fal", "flux-2", "fal", None))
            .unwrap();
        cache
            .put_record(&make_rec("fal-qwen-t2i", "fal", "qwen-image-2", "fal", None))
            .unwrap();

        // Older `0.29.0-rc.1` has raw + official + qwen4 for BOTH models.
        for model in ["flux-2", "qwen-image-2"] {
            for arm in ["raw", "official", "qwen4"] {
                cache
                    .put_record(&make_rec(
                        &format!("cozy-rc1-{model}-{arm}"),
                        "cozy",
                        model,
                        arm,
                        Some("0.29.0-rc.1"),
                    ))
                    .unwrap();
            }
        }

        // Newer `0.29.0-rc.2` only ran `flux-2` raw (NOT `qwen-image-2`, and NO PE arms).
        cache
            .put_record(&make_rec(
                "cozy-rc2-flux2-raw",
                "cozy",
                "flux-2",
                "raw",
                Some("0.29.0-rc.2"),
            ))
            .unwrap();

        // It also saved a raw prompt as `qwen4`, which isn't that arm's score.
        let mut unrewritten = make_rec("cozy-rc2-flux2-qwen4", "cozy", "flux-2", "qwen4", Some("0.29.0-rc.2"));
        unrewritten.rewrite_s = None;
        cache.put_record(&unrewritten).unwrap();

        // `qwen-image-2` ran on it too, but with 6 GiB of the GPU's memory, and a later version only ran so.
        for version in ["0.29.0-rc.2", "0.29.0-rc.3"] {
            let mut limited = make_rec(&format!("cozy-{version}-qwen-raw-6gib"), "cozy", "qwen-image-2", "raw", Some(version));
            limited.gpu_memory_limit = Some(6 << 30);
            cache.put_record(&limited).unwrap();
        }

        let cfg = BenchReportConfig {
            title: "No Stale Fallback Test".to_owned(),
            current_version: None,
            old_version: None,
            skip_eval: true,
            rescore: false,
            blind: false,
            cases: Vec::new(),
        };
        let summary = generate_report(&cache, &out_dir, &cfg, &BenchScorers::none()).unwrap();
        let data: Value =
            serde_json::from_str(&fs::read_to_string(&summary.data_json).unwrap()).unwrap();

        assert_eq!(data["current_version"], "0.29.0-rc.2");
        assert_eq!(data["old_version"], "0.29.0-rc.1");

        // Tab 2 (`fal_rows`): `flux-2` matches `0.29.0-rc.2`, `qwen-image-2` must have `cozy: null`.
        let fal_rows = data["fal_rows"].as_array().unwrap();
        let fal_flux = fal_rows.iter().find(|r| r["model"] == "flux-2").unwrap();
        assert_eq!(fal_flux["cozy"]["cozy_version"], "0.29.0-rc.2");
        let fal_qwen = fal_rows
            .iter()
            .find(|r| r["model"] == "qwen-image-2")
            .unwrap();
        assert!(
            fal_qwen["cozy"].is_null(),
            "Tab 2 must not fall back to stale 0.29.0-rc.1 for qwen-image-2: {fal_qwen}"
        );
        assert!(fal_qwen["speed_ratio"].is_null());

        // Tab 3 (`reg_rows`): `cur_raw`, `official_pe`, `qwen4_pe` must strictly match `0.29.0-rc.2`.
        let reg_rows = data["reg_rows"].as_array().unwrap();
        let reg_flux = reg_rows.iter().find(|r| r["model"] == "flux-2").unwrap();
        assert_eq!(reg_flux["old_raw"]["cozy_version"], "0.29.0-rc.1");
        assert_eq!(reg_flux["cur_raw"]["cozy_version"], "0.29.0-rc.2");
        assert!(
            reg_flux["official_pe"].is_null(),
            "Tab 3 official_pe must not fall back to 0.29.0-rc.1"
        );
        assert!(
            reg_flux["qwen4_pe"].is_null(),
            "Tab 3 qwen4_pe must not fall back to 0.29.0-rc.1"
        );

        let reg_qwen = reg_rows
            .iter()
            .find(|r| r["model"] == "qwen-image-2")
            .unwrap();
        assert_eq!(reg_qwen["old_raw"]["cozy_version"], "0.29.0-rc.1");
        assert!(
            reg_qwen["cur_raw"].is_null(),
            "Tab 3 cur_raw must not substitute old_raw for qwen-image-2"
        );
        assert!(reg_qwen["official_pe"].is_null());
        assert!(reg_qwen["qwen4_pe"].is_null());
    }
}
