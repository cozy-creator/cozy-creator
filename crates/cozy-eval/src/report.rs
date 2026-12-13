//! Structured JSON report persistence and clean Markdown Quality Scorecard, regression diff,
//! and multi-checkpoint trajectory renderers.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::manifest::EvalTrack;
use crate::validity::{
    ComparisonReport, EvalProtocol, FailureFlag, GateVerdict, ItemEvalScore, MetricStats,
    ModelAggregate, NullControlReport, TrajectoryReport,
};
use crate::Result;

/// Canonical evaluation report written to `scores.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalReport {
    pub protocol: EvalProtocol,
    pub protocol_digest: String,
    pub models: Vec<String>,
    pub tracks: Vec<EvalTrack>,
    pub aggregates: BTreeMap<String, ModelAggregate>,
    pub gate: GateVerdict,
    pub items: Vec<ItemEvalScore>,
}

impl EvalReport {
    /// Assemble an [`EvalReport`] and compute its deterministic [`EvalProtocol::canonical_digest`].
    pub fn build(
        protocol: EvalProtocol,
        models: Vec<String>,
        tracks: Vec<EvalTrack>,
        aggregates: BTreeMap<String, ModelAggregate>,
        gate: GateVerdict,
        items: Vec<ItemEvalScore>,
    ) -> Result<Self> {
        let protocol_digest = protocol.canonical_digest()?;
        Ok(Self {
            protocol,
            protocol_digest,
            models,
            tracks,
            aggregates,
            gate,
            items,
        })
    }
}

/// Save an [`EvalReport`] as formatted JSON.
pub fn save_json_report(report: &EvalReport, path: &Path) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let body = serde_json::to_string_pretty(report)? + "\n";
    fs::write(path, body)?;
    Ok(())
}

/// Load an [`EvalReport`] from a JSON file.
pub fn load_json_report(path: &Path) -> Result<EvalReport> {
    let raw = fs::read_to_string(path)?;
    Ok(serde_json::from_str(&raw)?)
}

fn fmt_opt(v: Option<f64>, digits: usize) -> String {
    match v {
        Some(x) => format!("{x:.digits$}"),
        None => "—".to_owned(),
    }
}

fn fmt_stat(s: &Option<MetricStats>, digits: usize) -> String {
    fmt_opt(s.as_ref().map(|x| x.mean), digits)
}

/// Escape pipes and collapse newlines so arbitrary model/item/reason strings never break Markdown
/// tables.
fn md_cell(s: &str) -> String {
    s.replace('|', "\\|")
        .replace(['\r', '\n'], " ")
        .trim()
        .to_owned()
}

/// Render a complete Markdown Quality Scorecard for an [`EvalReport`].
pub fn render_markdown_scorecard(report: &EvalReport) -> String {
    let mut models_sorted: Vec<&String> = report.aggregates.keys().collect();
    models_sorted.sort_by(|a, b| {
        let sa = &report.aggregates[*a];
        let sb = &report.aggregates[*b];
        let oa = sa.vlm_overall.as_ref().map_or(-1.0, |m| m.mean);
        let ob = sb.vlm_overall.as_ref().map_or(-1.0, |m| m.mean);
        let cpa = sa
            .flag_counts
            .get(&FailureFlag::VerbatimCopy)
            .copied()
            .unwrap_or(0);
        let cpb = sb
            .flag_counts
            .get(&FailureFlag::VerbatimCopy)
            .copied()
            .unwrap_or(0);
        ob.total_cmp(&oa)
            .then_with(|| cpa.cmp(&cpb))
            .then_with(|| sb.pass_rate.total_cmp(&sa.pass_rate))
    });

    let p = &report.protocol;
    let mut lines = vec![
        "# Cozy Model Quality Evaluation Scorecard".to_owned(),
        String::new(),
        format!("- **Verdict:** `{:?}`", report.gate.verdict),
        format!(
            "- **Suite:** `{}` | **Lane:** `{}` | **Seed:** `{}`",
            p.suite_name, p.eval_lane, p.seed
        ),
        format!(
            "- **Git SHA:** `{}` | **Runtime:** `{}` | **Machine:** `{}` (`{}`)",
            p.git_sha, p.runtime_version, p.machine, p.gpu_model
        ),
        format!(
            "- **VLM Judge:** `{}` | **FaceID:** `{}` | **CLIP:** `{}` | **Protocol Digest:** `{}`",
            p.vlm_judge,
            p.face_id_backend,
            if p.clip_backend.is_empty() {
                "disabled"
            } else {
                p.clip_backend.as_str()
            },
            report.protocol_digest
        ),
        format!("- **Timestamp (UTC):** `{}`", p.timestamp_utc),
        String::new(),
    ];

    if !report.gate.reasons.is_empty() {
        lines.push("## Gate Notes".to_owned());
        lines.push(String::new());
        for reason in &report.gate.reasons {
            lines.push(format!("- {reason}"));
        }
        lines.push(String::new());
    }

    let has_video = report.tracks.contains(&EvalTrack::VideoGeneration)
        || report
            .aggregates
            .values()
            .any(|a| a.tracks.contains_key(&EvalTrack::VideoGeneration));
    let has_clip = report
        .aggregates
        .values()
        .any(|a| a.clip_i_sim.is_some() || a.clip_t_sim.is_some());

    lines.push("## Overall Leaderboard".to_owned());
    lines.push(String::new());
    if has_video {
        if has_clip {
            lines.push("| Model | Pass | VIEScore O | T2I O | Ref O | Edit O | Video O | FaceID | CLIP-I | CLIP-T | Subject Sim | Motion | T-SSIM | Audio RMS (dBFS) | Copy-Paste Flags | Avg Time (s) |".to_owned());
            lines.push("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|".to_owned());
        } else {
            lines.push("| Model | Pass | VIEScore O | T2I O | Ref O | Edit O | Video O | FaceID | Subject Sim | Motion | T-SSIM | Audio RMS (dBFS) | Copy-Paste Flags | Avg Time (s) |".to_owned());
            lines.push("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|".to_owned());
        }
    } else if has_clip {
        lines.push("| Model | Pass | VIEScore O | T2I O | Ref O | Edit O | FaceID | CLIP-I | CLIP-T | Subject Sim | Diversity | Copy-Paste Flags | Avg Time (s) |".to_owned());
        lines.push("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|".to_owned());
    } else {
        lines.push("| Model | Pass | VIEScore O | T2I O | Ref O | Edit O | FaceID | Subject Sim | Diversity | Copy-Paste Flags | Avg Time (s) |".to_owned());
        lines.push("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|".to_owned());
    }

    for m in &models_sorted {
        let s = &report.aggregates[*m];
        let cp = s
            .flag_counts
            .get(&FailureFlag::VerbatimCopy)
            .copied()
            .unwrap_or(0);
        let cp_str = if cp > 0 {
            format!("**{cp}**")
        } else {
            "0".to_owned()
        };
        let t2i_o = s
            .tracks
            .get(&EvalTrack::TextToImage)
            .and_then(|t| t.vlm_overall.as_ref().map(|x| x.mean));
        let ref_o = s
            .tracks
            .get(&EvalTrack::ReferenceIdentity)
            .and_then(|t| t.vlm_overall.as_ref().map(|x| x.mean));
        let edit_o = s
            .tracks
            .get(&EvalTrack::ImageEdit)
            .and_then(|t| t.vlm_overall.as_ref().map(|x| x.mean));
        let video_o = s
            .tracks
            .get(&EvalTrack::VideoGeneration)
            .and_then(|t| t.vlm_overall.as_ref().map(|x| x.mean));
        let div = s.diversity.as_ref().map(|d| d.diversity_score);

        if has_video {
            if has_clip {
                lines.push(format!(
                    "| `{}` | {}/{} ({:.0}%) | **{}** | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                    md_cell(m),
                    s.passed,
                    s.total,
                    s.pass_rate * 100.0,
                    fmt_stat(&s.vlm_overall, 2),
                    fmt_opt(t2i_o, 2),
                    fmt_opt(ref_o, 2),
                    fmt_opt(edit_o, 2),
                    fmt_opt(video_o, 2),
                    fmt_stat(&s.face_id, 3),
                    fmt_stat(&s.clip_i_sim, 3),
                    fmt_stat(&s.clip_t_sim, 3),
                    fmt_stat(&s.subject_sim, 3),
                    fmt_stat(&s.motion_energy, 3),
                    fmt_stat(&s.temporal_ssim, 3),
                    fmt_stat(&s.audio_rms_dbfs, 1),
                    cp_str,
                    fmt_stat(&s.elapsed_s, 1),
                ));
            } else {
                lines.push(format!(
                    "| `{}` | {}/{} ({:.0}%) | **{}** | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                    md_cell(m),
                    s.passed,
                    s.total,
                    s.pass_rate * 100.0,
                    fmt_stat(&s.vlm_overall, 2),
                    fmt_opt(t2i_o, 2),
                    fmt_opt(ref_o, 2),
                    fmt_opt(edit_o, 2),
                    fmt_opt(video_o, 2),
                    fmt_stat(&s.face_id, 3),
                    fmt_stat(&s.subject_sim, 3),
                    fmt_stat(&s.motion_energy, 3),
                    fmt_stat(&s.temporal_ssim, 3),
                    fmt_stat(&s.audio_rms_dbfs, 1),
                    cp_str,
                    fmt_stat(&s.elapsed_s, 1),
                ));
            }
        } else if has_clip {
            lines.push(format!(
                "| `{}` | {}/{} ({:.0}%) | **{}** | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                md_cell(m),
                s.passed,
                s.total,
                s.pass_rate * 100.0,
                fmt_stat(&s.vlm_overall, 2),
                fmt_opt(t2i_o, 2),
                fmt_opt(ref_o, 2),
                fmt_opt(edit_o, 2),
                fmt_stat(&s.face_id, 3),
                fmt_stat(&s.clip_i_sim, 3),
                fmt_stat(&s.clip_t_sim, 3),
                fmt_stat(&s.subject_sim, 3),
                fmt_opt(div, 3),
                cp_str,
                fmt_stat(&s.elapsed_s, 1),
            ));
        } else {
            lines.push(format!(
                "| `{}` | {}/{} ({:.0}%) | **{}** | {} | {} | {} | {} | {} | {} | {} | {} |",
                md_cell(m),
                s.passed,
                s.total,
                s.pass_rate * 100.0,
                fmt_stat(&s.vlm_overall, 2),
                fmt_opt(t2i_o, 2),
                fmt_opt(ref_o, 2),
                fmt_opt(edit_o, 2),
                fmt_stat(&s.face_id, 3),
                fmt_stat(&s.subject_sim, 3),
                fmt_opt(div, 3),
                cp_str,
                fmt_stat(&s.elapsed_s, 1),
            ));
        }
    }

    for &track in &report.tracks {
        lines.push(String::new());
        lines.push(format!("## {}", track.display_title()));
        lines.push(String::new());
        if track == EvalTrack::TextToImage {
            lines.push("| Model | Pass | SC (mean/p10) | PQ (mean/p10) | O | CLIP-T | Text Sim | Avg Time (s) |".to_owned());
            lines.push("|---|---:|---:|---:|---:|---:|---:|---:|".to_owned());
            for m in &models_sorted {
                if let Some(t) = report.aggregates[*m].tracks.get(&track) {
                    let sc = t
                        .vlm_sc
                        .as_ref()
                        .map_or("—".to_owned(), |x| format!("{:.2} / {:.2}", x.mean, x.p10));
                    let pq = t
                        .vlm_pq
                        .as_ref()
                        .map_or("—".to_owned(), |x| format!("{:.2} / {:.2}", x.mean, x.p10));
                    lines.push(format!(
                        "| `{}` | {}/{} | {sc} | {pq} | **{}** | {} | {} | {} |",
                        md_cell(m),
                        t.passed,
                        t.total,
                        fmt_stat(&t.vlm_overall, 2),
                        fmt_stat(&t.clip_t_sim, 3),
                        fmt_stat(&t.image_text_sim, 3),
                        fmt_stat(&t.elapsed_s, 1),
                    ));
                }
            }
        } else if track == EvalTrack::VideoGeneration {
            let track_has_clip = report
                .aggregates
                .values()
                .filter_map(|a| a.tracks.get(&track))
                .any(|t| t.clip_i_sim.is_some() || t.clip_t_sim.is_some());
            if track_has_clip {
                lines.push("| Model | Pass | SC | PQ | O | CLIP-I | CLIP-T | Motion | T-SSIM | Flicker | Frozen | Blank | Subj Cons. | FaceID | FaceID Cons. | Audio RMS (dBFS) | Peak (dBFS) | Clip | Silence | AV Δ (s) | Avg Time (s) |".to_owned());
                lines.push("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|".to_owned());
            } else {
                lines.push("| Model | Pass | SC | PQ | O | Motion | T-SSIM | Flicker | Frozen | Blank | Subj Cons. | FaceID | FaceID Cons. | Audio RMS (dBFS) | Peak (dBFS) | Clip | Silence | AV Δ (s) | Avg Time (s) |".to_owned());
                lines.push("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|".to_owned());
            }
            for m in &models_sorted {
                if let Some(t) = report.aggregates[*m].tracks.get(&track) {
                    if track_has_clip {
                        lines.push(format!(
                            "| `{}` | {}/{} | {} | {} | **{}** | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                            md_cell(m),
                            t.passed,
                            t.total,
                            fmt_stat(&t.vlm_sc, 2),
                            fmt_stat(&t.vlm_pq, 2),
                            fmt_stat(&t.vlm_overall, 2),
                            fmt_stat(&t.clip_i_sim, 3),
                            fmt_stat(&t.clip_t_sim, 3),
                            fmt_stat(&t.motion_energy, 3),
                            fmt_stat(&t.temporal_ssim, 3),
                            fmt_stat(&t.temporal_flicker, 4),
                            fmt_stat(&t.frozen_frame_ratio, 3),
                            fmt_stat(&t.blank_frame_ratio, 3),
                            fmt_stat(&t.video_subject_consistency, 3),
                            fmt_stat(&t.face_id, 3),
                            fmt_stat(&t.face_id_consistency, 3),
                            fmt_stat(&t.audio_rms_dbfs, 1),
                            fmt_stat(&t.audio_peak_dbfs, 1),
                            fmt_stat(&t.audio_clipping_ratio, 3),
                            fmt_stat(&t.audio_silence_ratio, 3),
                            fmt_stat(&t.av_duration_delta_s, 3),
                            fmt_stat(&t.elapsed_s, 1),
                        ));
                    } else {
                        lines.push(format!(
                            "| `{}` | {}/{} | {} | {} | **{}** | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                            md_cell(m),
                            t.passed,
                            t.total,
                            fmt_stat(&t.vlm_sc, 2),
                            fmt_stat(&t.vlm_pq, 2),
                            fmt_stat(&t.vlm_overall, 2),
                            fmt_stat(&t.motion_energy, 3),
                            fmt_stat(&t.temporal_ssim, 3),
                            fmt_stat(&t.temporal_flicker, 4),
                            fmt_stat(&t.frozen_frame_ratio, 3),
                            fmt_stat(&t.blank_frame_ratio, 3),
                            fmt_stat(&t.video_subject_consistency, 3),
                            fmt_stat(&t.face_id, 3),
                            fmt_stat(&t.face_id_consistency, 3),
                            fmt_stat(&t.audio_rms_dbfs, 1),
                            fmt_stat(&t.audio_peak_dbfs, 1),
                            fmt_stat(&t.audio_clipping_ratio, 3),
                            fmt_stat(&t.audio_silence_ratio, 3),
                            fmt_stat(&t.av_duration_delta_s, 3),
                            fmt_stat(&t.elapsed_s, 1),
                        ));
                    }
                }
            }
        } else {
            lines.push("| Model | Pass | SC | PQ | O | FaceID | CLIP-I | CLIP-T | Subject Sim | Mean SSIM | Mean PSNR (dB) | Copy-Paste |".to_owned());
            lines.push("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|".to_owned());
            for m in &models_sorted {
                if let Some(t) = report.aggregates[*m].tracks.get(&track) {
                    let cp = t
                        .flag_counts
                        .get(&FailureFlag::VerbatimCopy)
                        .copied()
                        .unwrap_or(0);
                    let cp_str = if cp > 0 {
                        format!("**{cp}**")
                    } else {
                        "0".to_owned()
                    };
                    lines.push(format!(
                        "| `{}` | {}/{} | {} | {} | **{}** | {} | {} | {} | {} | {} | {} | {} |",
                        md_cell(m),
                        t.passed,
                        t.total,
                        fmt_stat(&t.vlm_sc, 2),
                        fmt_stat(&t.vlm_pq, 2),
                        fmt_stat(&t.vlm_overall, 2),
                        fmt_stat(&t.face_id, 3),
                        fmt_stat(&t.clip_i_sim, 3),
                        fmt_stat(&t.clip_t_sim, 3),
                        fmt_stat(&t.subject_sim, 3),
                        fmt_stat(&t.ssim_luma, 3),
                        fmt_stat(&t.psnr_db, 2),
                        cp_str,
                    ));
                }
            }
        }
    }

    let cp_rows: Vec<&ItemEvalScore> = report
        .items
        .iter()
        .filter(|r| r.failure_flags.contains(&FailureFlag::VerbatimCopy))
        .collect();
    lines.push(String::new());
    lines.push("## Verbatim-Copy / Ignored-Edit Warnings".to_owned());
    lines.push(String::new());
    if cp_rows.is_empty() {
        lines.push("None detected.".to_owned());
    } else {
        lines.push("| Model | Track | Item | SSIM | L1 | Edge Diff | Reason |".to_owned());
        lines.push("|---|---|---|---:|---:|---:|---|".to_owned());
        for r in cp_rows {
            let ssim = r.copy_paste.as_ref().map(|c| c.ssim_luma);
            let l1 = r.copy_paste.as_ref().map(|c| c.norm_l1);
            let edge = r.copy_paste.as_ref().map(|c| c.edge_diff);
            let reason = r
                .copy_paste
                .as_ref()
                .and_then(|c| c.reason.as_deref())
                .unwrap_or("vlm_copy_paste_detected");
            lines.push(format!(
                "| `{}` | `{}` | `{}` | {} | {} | {} | {} |",
                md_cell(&r.model),
                r.track,
                md_cell(&r.item_id),
                fmt_opt(ssim, 3),
                fmt_opt(l1, 3),
                fmt_opt(edge, 3),
                md_cell(reason),
            ));
        }
    }

    let fail_rows: Vec<&ItemEvalScore> = report
        .items
        .iter()
        .filter(|r| r.status != "ok")
        .collect();
    if !fail_rows.is_empty() {
        lines.push(String::new());
        lines.push("## Missing / Failed Generations".to_owned());
        lines.push(String::new());
        for r in fail_rows.iter().take(40) {
            lines.push(format!(
                "- `{}` / `{}` / `{}`: `{}`",
                r.model, r.track, r.item_id, r.status
            ));
        }
        if fail_rows.len() > 40 {
            lines.push(format!("- ... (+{} more)", fail_rows.len() - 40));
        }
    }

    lines.push(String::new());
    lines.join("\n")
}

/// Render a baseline-vs-candidate regression diff as Markdown.
pub fn render_comparison_markdown(cmp: &ComparisonReport) -> String {
    let has_video_deltas = cmp.models.iter().any(|m| {
        m.motion_energy.is_some()
            || m.temporal_ssim.is_some()
            || m.temporal_flicker.is_some()
            || m.audio_rms_dbfs.is_some()
            || m.face_id_consistency.is_some()
    });
    let has_clip_deltas = cmp
        .models
        .iter()
        .any(|m| m.clip_i_sim.is_some() || m.clip_t_sim.is_some());

    let mut lines = vec![
        "# Cozy Evaluation Regression Comparison".to_owned(),
        String::new(),
        format!("- **Verdict:** `{:?}`", cmp.verdict),
        format!(
            "- **Baseline:** `{}` (`{}`) -> **Candidate:** `{}` (`{}`)",
            cmp.baseline_suite, cmp.baseline_git_sha, cmp.candidate_suite, cmp.candidate_git_sha
        ),
        String::new(),
    ];

    if has_video_deltas {
        if has_clip_deltas {
            lines.push("| Model | Pass Rate Δ | VIEScore O Δ | SC Δ | PQ Δ | FaceID Δ | CLIP-I Δ | CLIP-T Δ | FaceID Cons. Δ | Motion Δ | T-SSIM Δ | Flicker Δ | Audio RMS Δ | Copy-Paste (Base -> Cand) |".to_owned());
            lines.push("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|".to_owned());
        } else {
            lines.push("| Model | Pass Rate Δ | VIEScore O Δ | SC Δ | PQ Δ | FaceID Δ | FaceID Cons. Δ | Motion Δ | T-SSIM Δ | Flicker Δ | Audio RMS Δ | Copy-Paste (Base -> Cand) |".to_owned());
            lines.push("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|".to_owned());
        }
    } else if has_clip_deltas {
        lines.push("| Model | Pass Rate Δ | VIEScore O Δ | SC Δ | PQ Δ | FaceID Δ | CLIP-I Δ | CLIP-T Δ | Copy-Paste (Base -> Cand) |".to_owned());
        lines.push("|---|---:|---:|---:|---:|---:|---:|---:|---:|".to_owned());
    } else {
        lines.push("| Model | Pass Rate Δ | VIEScore O Δ | SC Δ | PQ Δ | FaceID Δ | Copy-Paste (Base -> Cand) |".to_owned());
        lines.push("|---|---:|---:|---:|---:|---:|---:|".to_owned());
    }

    for m in &cmp.models {
        let fmt_d = |d: &Option<crate::validity::MetricDelta>, digits: usize| {
            d.as_ref().map_or("—".to_owned(), |x| {
                format!(
                    "{:.digits$} -> {:.digits$} ({:+.digits$})",
                    x.baseline, x.candidate, x.delta
                )
            })
        };
        if has_video_deltas {
            if has_clip_deltas {
                lines.push(format!(
                    "| `{}` | {:.2} -> {:.2} ({:+.2}) | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} -> {} |",
                    md_cell(&m.model),
                    m.pass_rate.baseline,
                    m.pass_rate.candidate,
                    m.pass_rate.delta,
                    fmt_d(&m.vlm_overall, 2),
                    fmt_d(&m.vlm_sc, 2),
                    fmt_d(&m.vlm_pq, 2),
                    fmt_d(&m.face_id, 3),
                    fmt_d(&m.clip_i_sim, 3),
                    fmt_d(&m.clip_t_sim, 3),
                    fmt_d(&m.face_id_consistency, 3),
                    fmt_d(&m.motion_energy, 3),
                    fmt_d(&m.temporal_ssim, 3),
                    fmt_d(&m.temporal_flicker, 4),
                    fmt_d(&m.audio_rms_dbfs, 1),
                    m.baseline_copy_paste,
                    m.candidate_copy_paste,
                ));
            } else {
                lines.push(format!(
                    "| `{}` | {:.2} -> {:.2} ({:+.2}) | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} -> {} |",
                    md_cell(&m.model),
                    m.pass_rate.baseline,
                    m.pass_rate.candidate,
                    m.pass_rate.delta,
                    fmt_d(&m.vlm_overall, 2),
                    fmt_d(&m.vlm_sc, 2),
                    fmt_d(&m.vlm_pq, 2),
                    fmt_d(&m.face_id, 3),
                    fmt_d(&m.face_id_consistency, 3),
                    fmt_d(&m.motion_energy, 3),
                    fmt_d(&m.temporal_ssim, 3),
                    fmt_d(&m.temporal_flicker, 4),
                    fmt_d(&m.audio_rms_dbfs, 1),
                    m.baseline_copy_paste,
                    m.candidate_copy_paste,
                ));
            }
        } else if has_clip_deltas {
            lines.push(format!(
                "| `{}` | {:.2} -> {:.2} ({:+.2}) | {} | {} | {} | {} | {} | {} | {} -> {} |",
                md_cell(&m.model),
                m.pass_rate.baseline,
                m.pass_rate.candidate,
                m.pass_rate.delta,
                fmt_d(&m.vlm_overall, 2),
                fmt_d(&m.vlm_sc, 2),
                fmt_d(&m.vlm_pq, 2),
                fmt_d(&m.face_id, 3),
                fmt_d(&m.clip_i_sim, 3),
                fmt_d(&m.clip_t_sim, 3),
                m.baseline_copy_paste,
                m.candidate_copy_paste,
            ));
        } else {
            lines.push(format!(
                "| `{}` | {:.2} -> {:.2} ({:+.2}) | {} | {} | {} | {} | {} -> {} |",
                md_cell(&m.model),
                m.pass_rate.baseline,
                m.pass_rate.candidate,
                m.pass_rate.delta,
                fmt_d(&m.vlm_overall, 2),
                fmt_d(&m.vlm_sc, 2),
                fmt_d(&m.vlm_pq, 2),
                fmt_d(&m.face_id, 3),
                m.baseline_copy_paste,
                m.candidate_copy_paste,
            ));
        }
    }

    if !cmp.regressions.is_empty() {
        lines.push(String::new());
        lines.push("## Regressions".to_owned());
        lines.push(String::new());
        for r in &cmp.regressions {
            lines.push(format!("- {r}"));
        }
    }
    if !cmp.improvements.is_empty() {
        lines.push(String::new());
        lines.push("## Improvements".to_owned());
        lines.push(String::new());
        for i in &cmp.improvements {
            lines.push(format!("- {i}"));
        }
    }
    if !cmp.warnings.is_empty() {
        lines.push(String::new());
        lines.push("## Protocol Warnings".to_owned());
        lines.push(String::new());
        for w in &cmp.warnings {
            lines.push(format!("- {w}"));
        }
    }

    lines.push(String::new());
    lines.join("\n")
}

/// Render a multi-checkpoint fine-tuning / training trajectory analysis as Markdown.
pub fn render_trajectory_markdown(traj: &TrajectoryReport) -> String {
    let mut lines = vec![
        format!("# Cozy Training Trajectory Report — `{}`", traj.series_name),
        String::new(),
        format!(
            "- **Recommended Checkpoint:** `{}`",
            traj.recommended_checkpoint
                .as_deref()
                .unwrap_or("none")
        ),
        format!("- **Pareto Frontier:** `{}`", traj.pareto_frontier.join(", ")),
        String::new(),
        "| Step | Checkpoint | Pareto | Identity | SC | PQ | O | Diversity | Copy-Paste | Pass Rate |".to_owned(),
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|".to_owned(),
    ];

    for c in &traj.checkpoints {
        let on_pareto = if traj.pareto_frontier.contains(&c.label) {
            "YES"
        } else {
            ""
        };
        lines.push(format!(
            "| {} | `{}` | {} | {} | {} | {} | {} | {} | {} | {:.1}% |",
            c.step,
            md_cell(&c.label),
            on_pareto,
            fmt_opt(c.identity_score, 3),
            fmt_opt(c.adherence_sc, 2),
            fmt_opt(c.quality_pq, 2),
            fmt_opt(c.overall_o, 2),
            fmt_opt(c.diversity_score, 3),
            c.copy_paste_flags,
            c.pass_rate * 100.0,
        ));
    }

    if !traj.alerts.is_empty() {
        lines.push(String::new());
        lines.push("## Overfitting & Mode-Collapse Alerts".to_owned());
        lines.push(String::new());
        for a in &traj.alerts {
            lines.push(format!(
                "- step `{}` (`{}`): **{}** — {}",
                a.step, a.checkpoint, a.kind, a.detail
            ));
        }
    }

    lines.push(String::new());
    lines.join("\n")
}

/// Render a zero-change (`seed-only`) [`NullControlReport`] as a concise Markdown summary.
pub fn render_null_control_markdown(
    report: &NullControlReport,
    max_vlm_noise_budget: f64,
    max_face_noise_budget: f64,
) -> String {
    let status = if report.disregarded_checks.is_empty() && report.sample_count > 0 {
        "TRANSFERABLE"
    } else {
        "DISREGARDED_CHECKS"
    };
    let mut lines = vec![
        "# Cozy Evaluation Null-Control Report".to_owned(),
        String::new(),
        format!("- **Status:** `{status}`"),
        format!("- **Matched Samples:** `{}`", report.sample_count),
        format!("- **Protocol Digest:** `{}`", report.protocol_digest),
        String::new(),
        "| Metric | Max Seed-Only Delta | Noise Budget | Status |".to_owned(),
        "|---|---:|---:|---|".to_owned(),
    ];

    let vlm_status = if report
        .disregarded_checks
        .iter()
        .any(|c| c == "vlm_overall")
    {
        "DISREGARDED"
    } else if report.vlm_overall_delta_max.is_some() {
        "OK"
    } else {
        "N/A"
    };
    lines.push(format!(
        "| `vlm_overall` | {} | {:.3} | `{vlm_status}` |",
        fmt_opt(report.vlm_overall_delta_max, 4),
        max_vlm_noise_budget,
    ));

    let face_status = if report.disregarded_checks.iter().any(|c| c == "face_id") {
        "DISREGARDED"
    } else if report.face_id_delta_max.is_some() {
        "OK"
    } else {
        "N/A"
    };
    lines.push(format!(
        "| `face_id` | {} | {:.3} | `{face_status}` |",
        fmt_opt(report.face_id_delta_max, 4),
        max_face_noise_budget,
    ));

    if !report.disregarded_checks.is_empty() {
        lines.push(String::new());
        lines.push("## Disregarded Checks".to_owned());
        lines.push(String::new());
        for check in &report.disregarded_checks {
            lines.push(format!("- `{}`", md_cell(check)));
        }
    }

    lines.push(String::new());
    lines.join("\n")
}
