//! Structured JSON report persistence and clean Markdown Quality Scorecard, regression diff,
//! and multi-checkpoint trajectory renderers.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::manifest::EvalTrack;
use crate::metrics::fid::DistributionReport;
use crate::protocols::ProtocolReports;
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protocols: Option<ProtocolReports>,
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
            protocols: None,
        })
    }

    /// Attach canonical benchmark protocol summaries (omitted when empty).
    pub fn with_protocols(mut self, protocols: ProtocolReports) -> Self {
        if !protocols.is_empty() {
            self.protocols = Some(protocols);
        }
        self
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
            "- **VLM Judge:** `{}`{} | **FaceID:** `{}` | **CLIP:** `{}`{}{} | **Protocol Digest:** `{}`",
            p.vlm_judge,
            if p.vlm_preset.is_empty() {
                String::new()
            } else {
                format!(" (`{}`)", p.vlm_preset)
            },
            p.face_id_backend,
            if p.clip_backend.is_empty() {
                "disabled"
            } else {
                p.clip_backend.as_str()
            },
            if p.pickscore_backend.is_empty() {
                String::new()
            } else {
                format!(" | **PickScore:** `{}`", p.pickscore_backend)
            },
            if p.dinov2_backend.is_empty() {
                String::new()
            } else {
                format!(" | **DINOv2:** `{}`", p.dinov2_backend)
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
    let has_pickscore = report
        .aggregates
        .values()
        .any(|a| a.pick_score.is_some());
    let has_dinov2_i = report.aggregates.values().any(|a| a.dinov2_i.is_some());
    let has_dinov2_cons = report
        .aggregates
        .values()
        .any(|a| a.dinov2_subject_consistency.is_some());

    lines.push("## Overall Leaderboard".to_owned());
    lines.push(String::new());
    {
        let mut cols = vec![
            "Model",
            "Pass",
            "VIEScore O",
            "T2I O",
            "Ref O",
            "Edit O",
        ];
        if has_video {
            cols.push("Video O");
        }
        cols.push("FaceID");
        if has_clip {
            cols.push("CLIP-I");
            cols.push("CLIP-T");
        }
        if has_pickscore {
            cols.push("PickScore");
        }
        if has_dinov2_i {
            cols.push("DINOv2-I");
        }
        if has_dinov2_cons {
            cols.push("DINOv2 Cons.");
        }
        cols.push("Subject Sim");
        if has_video {
            cols.push("Motion");
            cols.push("T-SSIM");
            cols.push("Audio RMS (dBFS)");
        } else {
            cols.push("Diversity");
        }
        cols.push("Copy-Paste Flags");
        cols.push("Avg Time (s)");
        lines.push(format!("| {} |", cols.join(" | ")));
        let mut seps = vec!["---"];
        seps.extend(std::iter::repeat_n("---:", cols.len().saturating_sub(1)));
        lines.push(format!("|{}|", seps.join("|")));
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

        let mut cells = vec![
            format!("`{}`", md_cell(m)),
            format!("{}/{} ({:.0}%)", s.passed, s.total, s.pass_rate * 100.0),
            format!("**{}**", fmt_stat(&s.vlm_overall, 2)),
            fmt_opt(t2i_o, 2),
            fmt_opt(ref_o, 2),
            fmt_opt(edit_o, 2),
        ];
        if has_video {
            cells.push(fmt_opt(video_o, 2));
        }
        cells.push(fmt_stat(&s.face_id, 3));
        if has_clip {
            cells.push(fmt_stat(&s.clip_i_sim, 3));
            cells.push(fmt_stat(&s.clip_t_sim, 3));
        }
        if has_pickscore {
            cells.push(fmt_stat(&s.pick_score, 2));
        }
        if has_dinov2_i {
            cells.push(fmt_stat(&s.dinov2_i, 3));
        }
        if has_dinov2_cons {
            cells.push(fmt_stat(&s.dinov2_subject_consistency, 3));
        }
        cells.push(fmt_stat(&s.subject_sim, 3));
        if has_video {
            cells.push(fmt_stat(&s.motion_energy, 3));
            cells.push(fmt_stat(&s.temporal_ssim, 3));
            cells.push(fmt_stat(&s.audio_rms_dbfs, 1));
        } else {
            cells.push(fmt_opt(div, 3));
        }
        cells.push(cp_str);
        cells.push(fmt_stat(&s.elapsed_s, 1));
        lines.push(format!("| {} |", cells.join(" | ")));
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
            let track_has_dinov2 = report
                .aggregates
                .values()
                .filter_map(|a| a.tracks.get(&track))
                .any(|t| t.dinov2_i.is_some() || t.dinov2_subject_consistency.is_some());
            {
                let mut cols = vec!["Model", "Pass", "SC", "PQ", "O"];
                if track_has_clip {
                    cols.push("CLIP-I");
                    cols.push("CLIP-T");
                }
                if track_has_dinov2 {
                    cols.push("DINOv2-I");
                    cols.push("DINOv2 Cons.");
                }
                cols.extend([
                    "Motion",
                    "T-SSIM",
                    "Flicker",
                    "Frozen",
                    "Blank",
                    "Subj Cons.",
                    "FaceID",
                    "FaceID Cons.",
                    "Audio RMS (dBFS)",
                    "Peak (dBFS)",
                    "Clip",
                    "Silence",
                    "AV Δ (s)",
                    "Avg Time (s)",
                ]);
                lines.push(format!("| {} |", cols.join(" | ")));
                let mut seps = vec!["---"];
                seps.extend(std::iter::repeat_n("---:", cols.len().saturating_sub(1)));
                lines.push(format!("|{}|", seps.join("|")));
            }
            for m in &models_sorted {
                if let Some(t) = report.aggregates[*m].tracks.get(&track) {
                    let mut cells = vec![
                        format!("`{}`", md_cell(m)),
                        format!("{}/{}", t.passed, t.total),
                        fmt_stat(&t.vlm_sc, 2),
                        fmt_stat(&t.vlm_pq, 2),
                        format!("**{}**", fmt_stat(&t.vlm_overall, 2)),
                    ];
                    if track_has_clip {
                        cells.push(fmt_stat(&t.clip_i_sim, 3));
                        cells.push(fmt_stat(&t.clip_t_sim, 3));
                    }
                    if track_has_dinov2 {
                        cells.push(fmt_stat(&t.dinov2_i, 3));
                        cells.push(fmt_stat(&t.dinov2_subject_consistency, 3));
                    }
                    cells.extend([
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
                    ]);
                    lines.push(format!("| {} |", cells.join(" | ")));
                }
            }
        } else {
            let track_has_dinov2 = report
                .aggregates
                .values()
                .filter_map(|a| a.tracks.get(&track))
                .any(|t| t.dinov2_i.is_some());
            if track_has_dinov2 {
                lines.push("| Model | Pass | SC | PQ | O | FaceID | CLIP-I | CLIP-T | DINOv2-I | Subject Sim | Mean SSIM | Mean PSNR (dB) | Copy-Paste |".to_owned());
                lines.push("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|".to_owned());
            } else {
                lines.push("| Model | Pass | SC | PQ | O | FaceID | CLIP-I | CLIP-T | Subject Sim | Mean SSIM | Mean PSNR (dB) | Copy-Paste |".to_owned());
                lines.push("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|".to_owned());
            }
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
                    if track_has_dinov2 {
                        lines.push(format!(
                            "| `{}` | {}/{} | {} | {} | **{}** | {} | {} | {} | {} | {} | {} | {} | {} |",
                            md_cell(m),
                            t.passed,
                            t.total,
                            fmt_stat(&t.vlm_sc, 2),
                            fmt_stat(&t.vlm_pq, 2),
                            fmt_stat(&t.vlm_overall, 2),
                            fmt_stat(&t.face_id, 3),
                            fmt_stat(&t.clip_i_sim, 3),
                            fmt_stat(&t.clip_t_sim, 3),
                            fmt_stat(&t.dinov2_i, 3),
                            fmt_stat(&t.subject_sim, 3),
                            fmt_stat(&t.ssim_luma, 3),
                            fmt_stat(&t.psnr_db, 2),
                            cp_str,
                        ));
                    } else {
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
    }

    if let Some(ref protos) = report.protocols {
        render_protocol_sections(protos, &models_sorted, &mut lines);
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

fn render_protocol_sections(
    protos: &ProtocolReports,
    models_sorted: &[&String],
    lines: &mut Vec<String>,
) {
    if !protos.dpg.is_empty() {
        lines.push(String::new());
        lines.push("## DPG-Bench VQA Dependency Graph".to_owned());
        lines.push(String::new());
        lines.push(
            "| Model | Items | DPG Score | Raw Yes Rate | Nodes | Zeroed by Parent |".to_owned(),
        );
        lines.push("|---|---:|---:|---:|---:|---:|".to_owned());
        for m in models_sorted {
            if let Some(s) = protos.dpg.get(*m) {
                lines.push(format!(
                    "| `{}` | {} | **{:.2}%** | {:.2}% | {} | {} |",
                    md_cell(m),
                    s.items_evaluated,
                    s.mean_score * 100.0,
                    s.mean_raw_yes_rate * 100.0,
                    s.total_nodes,
                    s.total_zeroed_by_parent,
                ));
            }
        }
    }

    if !protos.ocr.is_empty() {
        lines.push(String::new());
        lines.push("## OCR Exact-Text Verification".to_owned());
        lines.push(String::new());
        lines.push(
            "| Model | Items | Norm. Levenshtein | Exact Match Acc. | Word Acc. |".to_owned(),
        );
        lines.push("|---|---:|---:|---:|---:|".to_owned());
        for m in models_sorted {
            if let Some(s) = protos.ocr.get(*m) {
                lines.push(format!(
                    "| `{}` | {} | **{:.2}%** | {:.2}% | {:.2}% |",
                    md_cell(m),
                    s.items_evaluated,
                    s.mean_normalized_levenshtein * 100.0,
                    s.mean_exact_match_accuracy * 100.0,
                    s.mean_word_accuracy * 100.0,
                ));
            }
        }
    }

    if !protos.geneval.is_empty() {
        let mut all_cats = std::collections::BTreeSet::new();
        for s in protos.geneval.values() {
            for cat in s.by_category.keys() {
                all_cats.insert(cat.clone());
            }
        }
        let cats: Vec<String> = all_cats.into_iter().collect();
        lines.push(String::new());
        lines.push("## GenEval Structured Constraints".to_owned());
        lines.push(String::new());
        let mut hdr = "| Model | Items | Overall | Strict-AND |".to_owned();
        let mut sep = "|---|---:|---:|---:|".to_owned();
        for c in &cats {
            hdr.push_str(&format!(" {} |", md_cell(c)));
            sep.push_str("---:|");
        }
        lines.push(hdr);
        lines.push(sep);
        for m in models_sorted {
            if let Some(s) = protos.geneval.get(*m) {
                let mut row = format!(
                    "| `{}` | {} | **{:.2}%** | {:.2}% |",
                    md_cell(m),
                    s.items_evaluated,
                    s.overall_score * 100.0,
                    s.strict_item_pass_rate * 100.0,
                );
                for c in &cats {
                    if let Some(cs) = s.by_category.get(c) {
                        row.push_str(&format!(
                            " {:.1}% ({}/{}) |",
                            cs.accuracy * 100.0,
                            cs.passed,
                            cs.total
                        ));
                    } else {
                        row.push_str(" — |");
                    }
                }
                lines.push(row);
            }
        }
    }

    if !protos.gedit.is_empty() {
        lines.push(String::new());
        lines.push("## GEdit-Bench Official Edit Aggregation".to_owned());
        lines.push(String::new());
        lines.push("| Model | Items | G_SC | G_PQ | G_O |".to_owned());
        lines.push("|---|---:|---:|---:|---:|".to_owned());
        for m in models_sorted {
            if let Some(s) = protos.gedit.get(*m) {
                lines.push(format!(
                    "| `{}` | {} | {:.2} | {:.2} | **{:.2}** |",
                    md_cell(m),
                    s.items_evaluated,
                    s.overall_g_sc,
                    s.overall_g_pq,
                    s.overall_g_o,
                ));
            }
        }
        lines.push(String::new());
        lines.push("| Model | Category | Count | G_SC | G_PQ | G_O | Copy-Paste |".to_owned());
        lines.push("|---|---|---:|---:|---:|---:|---:|".to_owned());
        for m in models_sorted {
            if let Some(s) = protos.gedit.get(*m) {
                for cat in s.categories.values() {
                    lines.push(format!(
                        "| `{}` | `{}` | {} | {:.2} | {:.2} | **{:.2}** | {} |",
                        md_cell(m),
                        md_cell(&cat.category),
                        cat.count,
                        cat.g_sc,
                        cat.g_pq,
                        cat.g_o,
                        cat.copy_paste_count,
                    ));
                }
            }
        }
    }

    if !protos.vbench2.is_empty() {
        lines.push(String::new());
        lines.push("## VBench-2.0 5-Pillar Rollup".to_owned());
        lines.push(String::new());
        lines.push(
            "| Model | Items | Human Fidelity | Controllability | Creativity | Physics | Commonsense | Total |"
                .to_owned(),
        );
        lines.push("|---|---:|---:|---:|---:|---:|---:|---:|".to_owned());
        for m in models_sorted {
            if let Some(s) = protos.vbench2.get(*m) {
                lines.push(format!(
                    "| `{}` | {} | {} | {} | {} | {} | {} | **{}** |",
                    md_cell(m),
                    s.items_evaluated,
                    fmt_opt(s.human_fidelity, 3),
                    fmt_opt(s.controllability, 3),
                    fmt_opt(s.creativity, 3),
                    fmt_opt(s.physics, 3),
                    fmt_opt(s.commonsense, 3),
                    fmt_opt(s.total_score, 3),
                ));
            }
        }
    }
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
    let has_pick_deltas = cmp.models.iter().any(|m| m.pick_score.is_some());
    let has_dinov2_deltas = cmp
        .models
        .iter()
        .any(|m| m.dinov2_i.is_some() || m.dinov2_subject_consistency.is_some());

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

    {
        let mut cols = vec![
            "Model",
            "Pass Rate Δ",
            "VIEScore O Δ",
            "SC Δ",
            "PQ Δ",
            "FaceID Δ",
        ];
        if has_clip_deltas {
            cols.push("CLIP-I Δ");
            cols.push("CLIP-T Δ");
        }
        if has_pick_deltas {
            cols.push("PickScore Δ");
        }
        if has_dinov2_deltas {
            cols.push("DINOv2-I Δ");
            cols.push("DINOv2 Cons. Δ");
        }
        if has_video_deltas {
            cols.push("FaceID Cons. Δ");
            cols.push("Motion Δ");
            cols.push("T-SSIM Δ");
            cols.push("Flicker Δ");
            cols.push("Audio RMS Δ");
        }
        cols.push("Copy-Paste (Base -> Cand)");
        lines.push(format!("| {} |", cols.join(" | ")));
        let mut seps = vec!["---"];
        seps.extend(std::iter::repeat_n("---:", cols.len().saturating_sub(1)));
        lines.push(format!("|{}|", seps.join("|")));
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
        let mut cells = vec![
            format!("`{}`", md_cell(&m.model)),
            format!(
                "{:.2} -> {:.2} ({:+.2})",
                m.pass_rate.baseline, m.pass_rate.candidate, m.pass_rate.delta
            ),
            fmt_d(&m.vlm_overall, 2),
            fmt_d(&m.vlm_sc, 2),
            fmt_d(&m.vlm_pq, 2),
            fmt_d(&m.face_id, 3),
        ];
        if has_clip_deltas {
            cells.push(fmt_d(&m.clip_i_sim, 3));
            cells.push(fmt_d(&m.clip_t_sim, 3));
        }
        if has_pick_deltas {
            cells.push(fmt_d(&m.pick_score, 2));
        }
        if has_dinov2_deltas {
            cells.push(fmt_d(&m.dinov2_i, 3));
            cells.push(fmt_d(&m.dinov2_subject_consistency, 3));
        }
        if has_video_deltas {
            cells.push(fmt_d(&m.face_id_consistency, 3));
            cells.push(fmt_d(&m.motion_energy, 3));
            cells.push(fmt_d(&m.temporal_ssim, 3));
            cells.push(fmt_d(&m.temporal_flicker, 4));
            cells.push(fmt_d(&m.audio_rms_dbfs, 1));
        }
        cells.push(format!("{} -> {}", m.baseline_copy_paste, m.candidate_copy_paste));
        lines.push(format!("| {} |", cells.join(" | ")));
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

/// Render a [`DistributionReport`] (Clean-FID / DINOv2-FID & KID) as concise Markdown.
pub fn render_distribution_markdown(report: &DistributionReport) -> String {
    let lines = vec![
        "# Cozy Distribution Drift Report (FID / KID)".to_owned(),
        String::new(),
        format!("- **Backbone:** `{}`", md_cell(&report.backbone)),
        format!(
            "- **Samples:** `real={}` | `gen={}` | **Feature Dim:** `{}`",
            report.n_real, report.n_gen, report.feature_dim
        ),
        String::new(),
        "| Metric | Value |".to_owned(),
        "|---|---:|".to_owned(),
        format!("| **FID** (lower is better) | **{:.4}** |", report.fid),
        format!(
            "| **KID** (mean ± std) | `{:.6} ± {:.6}` |",
            report.kid_mean, report.kid_std
        ),
        String::new(),
    ];
    lines.join("\n")
}
