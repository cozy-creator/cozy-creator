//! Self-contained interactive 4-tab HTML benchmark report generator and direct `cozy-eval`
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
//!    expandable Kernel/GEMM/StepGraph/Varena telemetry inspector).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use strassen_media::{RgbImage, decode_image_file_rgb};

use super::cache::{BenchCache, CacheStatus, DEFAULT_V010_DIR, eval_cache_key};
use super::schema::{
    BenchEvalScore, CacheRecord, GPU_PROFILES, ModelBenchSpec, PromptCase, default_model_specs,
    default_prompt_cases, fallback_ref_paths_for_case, gpu_profile, normalize_gpu_id,
};
use crate::metrics::clip::NativeClipScorer;
use crate::metrics::dinov2::NativeDinov2Scorer;
use crate::metrics::face_id::NativeFaceIdScorer;
use crate::metrics::ssim::{
    CopyPasteConfig, compute_copy_paste_report, compute_image_signal_stats,
};
use crate::metrics::vlm_judge::{CozyLlamaJudge, VieScoreJudge, VlmBatchItem, VlmBatchMedia};
use crate::protocols::{grade_ocr_item, score_ocr_targets};
use crate::Result;

/// Optional native & VLM scorers plugged directly into [`generate_report`] to populate
/// [`BenchEvalScore`] entries via `cozy-eval`'s own scoring pipeline.
pub struct BenchScorers {
    pub vlm_judge: Option<VieScoreJudge<CozyLlamaJudge>>,
    pub face_id: Option<NativeFaceIdScorer>,
    pub clip: Option<NativeClipScorer>,
    pub dinov2: Option<NativeDinov2Scorer>,
}

impl BenchScorers {
    /// No active scorers (only pre-cached evals and signal stats are used when enabled).
    pub fn none() -> Self {
        Self {
            vlm_judge: None,
            face_id: None,
            clip: None,
            dinov2: None,
        }
    }

    /// Deterministic tag identifying the active scorer configuration for eval cache keying.
    pub fn judge_tag(&self) -> String {
        let vlm = self
            .vlm_judge
            .as_ref()
            .map(|j| j.backend_name().to_owned())
            .unwrap_or_else(|| "no-vlm".to_owned());
        let face = if self.face_id.is_some() { "face" } else { "nof" };
        let clip = if self.clip.is_some() { "clip" } else { "noc" };
        let dino = if self.dinov2.is_some() { "dino" } else { "nod" };
        format!("{vlm}|{face}|{clip}|{dino}")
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
            cases: default_prompt_cases(),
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
    pub kernel_alerts: usize,
}

/// Resolve existing reference image paths for `rec`, checking cache-relative `blobs/...` paths
/// and absolute paths on `rec.ref_paths` first, then falling back cleanly to `case.ref_paths` and
/// [`fallback_ref_paths_for_case`] whenever any recorded path is missing or stale.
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
    let fb = fallback_ref_paths_for_case(&rec.case_id, Some(Path::new(DEFAULT_V010_DIR)));
    if let Some(found) = resolve_all(&fb) {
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
    if !blob_path.is_file() || rec.media_kind.eq_ignore_ascii_case("video") {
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
    let effective_ref_sha256s: Vec<String> = if !rec.ref_sha256s.is_empty()
        && rec.ref_sha256s.len() == resolved_ref_paths.len()
        && !rec.ref_sha256s.iter().any(|s| s.starts_with("missing:"))
    {
        rec.ref_sha256s.clone()
    } else {
        resolved_ref_paths
            .iter()
            .map(|p| BenchCache::file_sha256(p))
            .collect()
    };

    let has_seeded_ocr = scorers.vlm_judge.is_none()
        && case.is_some_and(|c| !c.expected_text.is_empty())
        && rec.metadata.contains_key("v010_ocr_text");
    let judge_tag = if has_seeded_ocr {
        format!("{}|ocr-meta", scorers.judge_tag())
    } else {
        scorers.judge_tag()
    };
    let ekey = eval_cache_key(
        sha,
        &rec.case_id,
        prompt_orig,
        &effective_ref_sha256s,
        &judge_tag,
    )?;
    if !rescore
        && let Some(cached) = cache.get_eval(&ekey)?
    {
        return Ok(Some((cached, false)));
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

    // 2. Decode available reference images for Wang-2004 SSIM / 5-scale MS-SSIM / PSNR /
    //    copy-paste preservation guard / FaceID / CLIP-I / DINOv2-I / VLM.
    let mut ref_imgs = Vec::new();
    for p in &resolved_ref_paths {
        if let Ok((rw, rh, rrgb)) = decode_image_file_rgb(p)
            && let Ok(img) = RgbImage::new(rw as usize, rh as usize, rrgb)
        {
            ref_imgs.push(img);
        }
    }

    let check_copy_paste_guard = case.is_some_and(|c| {
        c.expect_scene_change || c.category.eq_ignore_ascii_case("edit")
    });
    if let Some(first_ref) = ref_imgs.first() {
        if let Ok(cp) = compute_copy_paste_report(first_ref, &out_img, &CopyPasteConfig::default())
        {
            score.ssim = Some(round4(cp.ssim_luma));
            score.ms_ssim = Some(round4(cp.ms_ssim));
            score.psnr_db = Some(round2(cp.psnr_db));
            if check_copy_paste_guard {
                let verbatim_copy = cp.ssim_luma >= 0.96 && cp.frac_changed <= 0.03;
                score.copy_paste_detected = Some(verbatim_copy);
                if verbatim_copy
                    && !score
                        .failure_flags
                        .iter()
                        .any(|f| f == "copy_paste_detected")
                {
                    score.failure_flags.push("copy_paste_detected".to_owned());
                }
            }
        }
        let is_human = case.map(|c| c.is_human).unwrap_or(false);
        if is_human
            && let Some(ref face) = scorers.face_id
        {
            let fid = face.score_pair(first_ref, &out_img);
            score.face_id = fid.similarity.map(round4);
        }
        if let Some(ref clip) = scorers.clip
            && let Ok(sim) = clip.clip_image_similarity(first_ref, &out_img)
        {
            score.clip_i = Some(round4(sim));
        }
        if let Some(ref dino) = scorers.dinov2
            && let Ok(sim) = dino.dinov2_i(first_ref, &out_img)
        {
            score.dinov2_i = Some(round4(sim));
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
        if !eval_item.expected_text.is_empty()
            && let Ok(Some(ocr)) =
                grade_ocr_item(judge.backend(), &eval_item, &out_img, true, judge.max_side())
        {
            score.ocr_exact = Some(round4(ocr.exact_match_accuracy));
            score.ocr_fuzzy = Some(round4(ocr.normalized_levenshtein));
            score.ocr_text = Some(ocr.extracted_text);
        }
    }

    // 4. Pure-Rust OCR grading from seeded v0.1.0 extracted text when VLM OCR was not run.
    if score.ocr_exact.is_none()
        && let Some(c) = case
        && !c.expected_text.is_empty()
        && let Some(extracted) = rec.metadata.get("v010_ocr_text").and_then(Value::as_str)
    {
        let ocr = score_ocr_targets(&c.expected_text, extracted);
        score.ocr_exact = Some(round4(ocr.exact_match_accuracy));
        score.ocr_fuzzy = Some(round4(ocr.normalized_levenshtein));
        score.ocr_text = Some(ocr.extracted_text);
    }

    cache.put_eval(&ekey, &score)?;
    Ok(Some((score, true)))
}

/// Generate the complete self-contained 4-tab HTML report bundle (`index.html`, `report-data.json`,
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
    let cozy_records = cache.list_records("cozy")?;
    let comfy_records = cache.list_records("comfyui")?;
    let cache_status: CacheStatus = cache.status()?;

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
        resolve_versions(&cache_status.cozy_versions, cfg.current_version.as_deref(), cfg.old_version.as_deref());

    let mut copied_assets: BTreeSet<String> = BTreeSet::new();
    let mut evals_computed = 0usize;
    let mut eval_by_record_key: BTreeMap<String, BenchEvalScore> = BTreeMap::new();

    // Run `cozy-eval` scoring (or load cached evals) across all media-bearing records.
    if !cfg.skip_eval {
        for rec in fal_records
            .iter()
            .chain(cozy_records.iter())
            .chain(comfy_records.iter())
        {
            let case = case_map.get(&rec.case_id);
            if let Ok(Some((score, freshly_computed))) =
                score_record_if_needed(cache, rec, case, scorers, cfg.rescore)
            {
                if freshly_computed {
                    evals_computed += 1;
                }
                eval_by_record_key.insert(rec.cache_key.clone(), score);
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

    // ---- Tab 2: Cozy vs fal.ai rows ----
    let mut fal_by_pair: BTreeMap<(String, String), &CacheRecord> = BTreeMap::new();
    for rec in &fal_records {
        fal_by_pair.insert((rec.model.clone(), rec.case_id.clone()), rec);
    }

    let mut fal_rows: Vec<Value> = Vec::new();
    for ((model, case_id), fal_rec) in &fal_by_pair {
        let cozy_rec = pick_cozy_record(
            &cozy_records,
            model,
            case_id,
            "raw",
            Some(&current_version),
            None,
        )
        .or_else(|| pick_cozy_record(&cozy_records, model, case_id, "raw", None, None));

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
    for rec in &cozy_records {
        if !rec.case_id.starts_with("perf_") {
            reg_pairs.insert((rec.model.clone(), rec.case_id.clone()));
        }
    }
    let mut reg_rows: Vec<Value> = Vec::new();
    for (model, case_id) in &reg_pairs {
        let old_raw = pick_cozy_record(&cozy_records, model, case_id, "raw", Some(&old_version), None);
        let cur_raw = pick_cozy_record(
            &cozy_records,
            model,
            case_id,
            "raw",
            Some(&current_version),
            None,
        )
        .or(old_raw);
        let official_pe = pick_cozy_record(
            &cozy_records,
            model,
            case_id,
            "official",
            Some(&current_version),
            None,
        )
        .or_else(|| pick_cozy_record(&cozy_records, model, case_id, "official", None, None));
        let qwen4_pe = pick_cozy_record(
            &cozy_records,
            model,
            case_id,
            "qwen4",
            Some(&current_version),
            None,
        )
        .or_else(|| pick_cozy_record(&cozy_records, model, case_id, "qwen4", None, None));

        let sample = cur_raw.or(old_raw).or(qwen4_pe).or(official_pe);
        let case = case_map.get(case_id);
        let refs = sample
            .map(|r| {
                let resolved_refs = resolve_record_ref_paths(cache, r, case);
                copy_refs_to_assets(&assets_dir, &resolved_refs, &mut copied_assets)
            })
            .unwrap_or_default();
        let old_asset =
            old_raw.and_then(|r| copy_blob_to_assets(cache, &assets_dir, r, &mut copied_assets));
        let cur_asset =
            cur_raw.and_then(|r| copy_blob_to_assets(cache, &assets_dir, r, &mut copied_assets));
        let off_asset = official_pe
            .and_then(|r| copy_blob_to_assets(cache, &assets_dir, r, &mut copied_assets));
        let q4_asset =
            qwen4_pe.and_then(|r| copy_blob_to_assets(cache, &assets_dir, r, &mut copied_assets));

        reg_rows.push(json!({
            "model": model,
            "model_name": model_display_name(model, &model_specs),
            "case_id": case_id,
            "case_title": case_display_title(case_id, case),
            "category": case.map(|c| c.category.as_str()).unwrap_or("t2i"),
            "prompt": sample.map(|r| r.prompt_original.as_str()).filter(|s| !s.is_empty()).unwrap_or_else(|| case.map(|c| c.prompt.as_str()).unwrap_or("")),
            "refs": refs,
            "old_raw": old_raw.map(|r| record_to_report_json(r, old_asset, eval_by_record_key.get(&r.cache_key))),
            "cur_raw": cur_raw.map(|r| record_to_report_json(r, cur_asset, eval_by_record_key.get(&r.cache_key))),
            "official_pe": official_pe.map(|r| record_to_report_json(r, off_asset, eval_by_record_key.get(&r.cache_key))),
            "qwen4_pe": qwen4_pe.map(|r| record_to_report_json(r, q4_asset, eval_by_record_key.get(&r.cache_key))),
        }));
    }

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
        comfy_cells_map.insert((gpu_id, rec.model.clone(), rec.case_id.clone()), rec);
    }

    let mut comfy_rows: Vec<Value> = Vec::new();
    let mut comfy_speed_wins = 0usize;
    let mut comfy_speed_losses = 0usize;

    for ((gpu_id, model, case_id), comfy_rec) in &comfy_cells_map {
        let cozy_rec = pick_cozy_record(
            &cozy_records,
            model,
            case_id,
            "raw",
            Some(&current_version),
            Some(gpu_id),
        )
        .or_else(|| {
            pick_cozy_record(&cozy_records, model, case_id, "raw", None, Some(gpu_id))
        });

        let (speed_verdict, speedup_vs_comfy) = match (
            cozy_rec.and_then(CacheRecord::primary_time_s),
            comfy_rec.primary_time_s(),
        ) {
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
            "cozy": cozy_rec.map(|r| record_to_report_json(r, cozy_asset, eval_by_record_key.get(&r.cache_key))),
            "comfyui": record_to_report_json(comfy_rec, comfy_asset, eval_by_record_key.get(&comfy_rec.cache_key)),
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
        "summary": {
            "fal_pairs": fal_rows.len(),
            "regression_cases": reg_rows.len(),
            "comfy_cells": comfy_rows.len(),
            "comfy_speed_wins": comfy_speed_wins,
            "comfy_speed_losses": comfy_speed_losses,
            "kernel_alerts": kernel_alerts.len(),
            "cache": refreshed_status,
        },
        "kernel_alerts": kernel_alerts,
        "fal_rows": fal_rows,
        "reg_rows": reg_rows,
        "comfy_rows": comfy_rows,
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
        kernel_alerts: kernel_alerts.len(),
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
    let cur = current_opt
        .map(str::to_owned)
        .or_else(|| available.last().cloned())
        .unwrap_or_else(|| "current".to_owned());
    let old = old_opt
        .map(str::to_owned)
        .or_else(|| {
            if available.iter().any(|v| v == "v0.1.0") {
                Some("v0.1.0".to_owned())
            } else {
                available.first().cloned()
            }
        })
        .unwrap_or_else(|| "v0.1.0".to_owned());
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
    records.iter().find(|r| {
        r.model == model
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
    })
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

fn escape_html_text(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round4(v: f64) -> f64 {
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
.badge.neutral{background:var(--chip);color:var(--muted);border:1px solid var(--border)}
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
</nav>
<main>
  <section id="tab-overview" class="panel active"></section>
  <section id="tab-fal" class="panel"></section>
  <section id="tab-regression" class="panel"></section>
  <section id="tab-comfy" class="panel"></section>
</main>
<div id="lightbox" class="lightbox" onclick="this.classList.remove('open')"><img id="lb-img" alt="Zoomed output"></div>
<script>
const DATA = __COZY_BENCH_DATA__;
const esc = s => String(s ?? '').replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'})[m]);
const fmtSec = v => v == null ? '—' : `${Number(v).toFixed(2)}s`;
const fmtNum = (v, d=2) => v == null ? '—' : Number(v).toFixed(d);
function zoom(src) { const lb = document.getElementById('lightbox'); document.getElementById('lb-img').src = src; lb.classList.add('open'); }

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
  if (ev.ocr_exact != null) chips.push(`<span class="chip">OCR: <b>${Math.round(ev.ocr_exact*100)}%</b></span>`);
  if (ev.ssim != null) chips.push(`<span class="chip">SSIM: <b>${fmtNum(ev.ssim,3)}</b></span>`);
  if (ev.copy_paste_detected) chips.push(`<span class="badge loss">COPY-PASTE</span>`);
  (ev.failure_flags || []).forEach(f => chips.push(`<span class="badge loss">${esc(f)}</span>`));
  if (!chips.length) chips.push(`<span class="chip">cozy-eval: checked</span>`);
  return chips.join(' ');
}

function renderArmCard(label, rec) {
  if (!rec) return `<div class="arm"><div class="arm-title"><span>${esc(label)}</span><span class="badge neutral">Missing</span></div></div>`;
  const media = rec.asset
    ? (rec.media_kind === 'video'
        ? `<video controls muted loop src="${esc(rec.asset)}"></video>`
        : `<img src="${esc(rec.asset)}" loading="lazy" onclick="zoom('${esc(rec.asset)}')">`)
    : `<div class="empty">${esc(rec.error || rec.notes || rec.status)}</div>`;
  const srcBadge = rec.source === 'live' ? `<span class="badge win">live</span>` : `<span class="badge neutral">${esc(rec.source)}</span>`;
  const rewriteChip = rec.rewrite_s != null ? `<span class="chip">Rewrite: ${fmtSec(rec.rewrite_s)}</span>` : '';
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
      ${execChip}${rewriteChip}${resChip}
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

  let matrixHtml = `<div class="empty">No Cozy vs ComfyUI cells cached yet. Run <code>cozy-eval bench seed-cache</code> or <code>cozy-eval bench run --tracks comfyui</code>.</div>`;
  if (workloads.length) {
    matrixHtml = `<table><thead><tr><th>Workload</th>${gpus.map(g => `<th>${esc(g.name)}<br><span class="sub">${esc(g.arch)} · ${g.vram_gib ?? '?'}G</span></th>`).join('')}</tr></thead><tbody>`
      + workloads.map(w => `<tr><td><b>${esc(w.model_name)}</b><br><span class="sub">${esc(w.case_title)}</span></td>`
        + gpus.map(g => {
            const row = cellMap.get(`${g.id}::${w.model}::${w.case_id}`);
            if (!row) return `<td><span class="badge neutral">Not run</span></td>`;
            const c = row.comfyui, z = row.cozy;
            const cls = row.speed_verdict === 'win' ? 'win' : (row.speed_verdict === 'loss' ? 'loss' : 'neutral');
            const sp = row.speedup_vs_comfy ? ` (${row.speedup_vs_comfy}×)` : '';
            return `<td><div><b>${fmtSec(z?.time_s)}</b> / ${fmtSec(c?.time_s)}</div><span class="badge ${cls}">${row.speed_verdict.toUpperCase()}${sp}</span></td>`;
          }).join('') + `</tr>`).join('') + `</tbody></table>`;
  }

  const alertsHtml = DATA.kernel_alerts.length
    ? DATA.kernel_alerts.map(a => `<div class="card"><span class="badge warn">KERNEL ALERT</span> <b>${esc(a.model)}</b> (${esc(a.gpu_sku)}) — ${esc(a.message)}</div>`).join('')
    : `<div class="card"><span class="badge win">OK</span> No kernel fallback or StepGraph eager-drop alerts recorded in cached runs.</div>`;

  document.getElementById('tab-overview').innerHTML = `
    <div class="kpis">
      <div class="kpi"><div class="label">Cozy vs fal.ai Pairs</div><div class="val">${s.fal_pairs}</div></div>
      <div class="kpi"><div class="label">Old Cozy &amp; PE Cases</div><div class="val">${s.regression_cases}</div></div>
      <div class="kpi"><div class="label">ComfyUI Speed Wins</div><div class="val win">${s.comfy_speed_wins}</div></div>
      <div class="kpi"><div class="label">ComfyUI Speed Losses</div><div class="val ${s.comfy_speed_losses ? 'loss' : 'win'}">${s.comfy_speed_losses}</div></div>
      <div class="kpi"><div class="label">Cached Blobs / Evals</div><div class="val">${s.cache.counts.blobs} / ${s.cache.counts.eval}</div></div>
    </div>
    <h2>Cozy vs ComfyUI Speed Matrix (Cozy / ComfyUI warm median)</h2>
    ${matrixHtml}
    <h2>Kernel Dispatch &amp; Residency Alerts</h2>
    ${alertsHtml}`;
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
        ${r.refs.length ? `<div class="refs">${r.refs.map(u => `<img src="${esc(u)}" onclick="zoom('${esc(u)}')">`).join('')}</div>` : ''}
        <div class="arm-grid">
          ${renderArmCard('Cozy (' + (r.cozy?.cozy_version || 'current') + ')', r.cozy)}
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
  </div><div id="reg-list"></div>`;
  function draw() {
    const mf = document.getElementById('reg-model').value;
    const rows = DATA.reg_rows.filter(r => !mf || r.model === mf);
    document.getElementById('reg-list').innerHTML = rows.length ? rows.map(r => `
      <div class="card">
        <div class="card-head">
          <h3>${esc(r.model_name)} — ${esc(r.case_title)} <span class="badge neutral">${esc(r.category)}</span></h3>
        </div>
        <div class="prompt-box">${esc(r.prompt)}</div>
        ${r.refs.length ? `<div class="refs">${r.refs.map(u => `<img src="${esc(u)}" onclick="zoom('${esc(u)}')">`).join('')}</div>` : ''}
        <div class="arm-grid">
          ${renderArmCard('Old Cozy (' + DATA.old_version + ' raw)', r.old_raw)}
          ${renderArmCard('Current Cozy (' + DATA.current_version + ' raw)', r.cur_raw)}
          ${renderArmCard('Official / Native PE', r.official_pe)}
          ${renderArmCard('Qwen-4 PE (Cozy Custom)', r.qwen4_pe)}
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
    <select id="comfy-verdict"><option value="">All verdicts</option><option value="loss">Losses only</option><option value="win">Wins only</option></select>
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
            <span class="badge ${r.speed_verdict === 'win' ? 'win' : (r.speed_verdict === 'loss' ? 'loss' : 'neutral')}">${r.speed_verdict.toUpperCase()}${r.speedup_vs_comfy ? ' · ' + r.speedup_vs_comfy + '×' : ''}</span>
            ${r.precision_note ? `<span class="badge warn">${esc(r.precision_note)}</span>` : ''}
          </div>
        </div>
        <div class="arm-grid">
          ${renderArmCard('Cozy (' + (r.cozy?.worker_sha || r.cozy?.cozy_version || 'current') + ')', r.cozy)}
          ${renderArmCard('ComfyUI (' + (r.comfyui?.comfy_fingerprint?.comfyui_sha || 'cached') + ')', r.comfyui)}
        </div>
      </div>`).join('') : `<div class="empty">No Cozy vs ComfyUI records match this filter.</div>`;
  }
  document.getElementById('comfy-gpu').onchange = draw;
  document.getElementById('comfy-verdict').onchange = draw;
  draw();
})();
</script>
</body>
</html>
"##;
