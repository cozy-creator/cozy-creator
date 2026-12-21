//! Select one OCR transcriber for a score run. All backends share target matching.
use clap::{Args, ValueEnum};
use cozy_eval::metrics::vlm_judge::{CozyLlamaJudge, VieScoreJudge};
use cozy_eval::protocols::{
    effective_expected_text, grade_ocr_with_targets,
    tesseract::{Layout, Tesseract},
};
use cozy_eval::{EvalError, EvalItem, EvalTrack, GateVerdict, ItemEvalScore, Result, Verdict};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use strassen_media::RgbImage;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Backend {
    Vlm,
    Tesseract,
}

#[derive(Debug, Args)]
pub(super) struct OcrArgs {
    /// OCR only. By default use an enabled VLM. Tesseract 5 requires explicit opt-in.
    #[arg(long, value_enum)]
    ocr_backend: Option<Backend>,
    /// Tesseract page layout. Default sparse (PSM 11). Use single-line (PSM 7) only for isolated lines.
    #[arg(long, value_enum)]
    ocr_layout: Option<Layout>,
    /// One installed Tesseract language pack, e.g. eng (default) or chi_sim.
    #[arg(long)]
    ocr_language: Option<String>,
    /// Require every normalized text target occurrence on all eligible images. Failures write a failed gate and exit nonzero.
    #[arg(long)]
    require_ocr_exact: bool,
}

pub(super) struct OcrPlan {
    targets: BTreeMap<(EvalTrack, String), Vec<String>>,
    native: Option<Tesseract>,
    required: bool,
}

impl OcrArgs {
    pub(super) fn plan(
        self,
        items: &[&EvalItem],
        explicit_protocol: bool,
        vlm: bool,
    ) -> Result<OcrPlan> {
        let tesseract = matches!(self.ocr_backend, Some(Backend::Tesseract));
        if !tesseract && (self.ocr_language.is_some() || self.ocr_layout.is_some()) {
            return Err(EvalError::Config(
                "--ocr-language and --ocr-layout require --ocr-backend tesseract".into(),
            ));
        }
        let requested = self.ocr_backend.is_some() || self.require_ocr_exact;
        if requested && !vlm && !tesseract {
            return Err(EvalError::Config(
                "enable a VLM or pass --ocr-backend tesseract for OCR".into(),
            ));
        }
        let mut targets = BTreeMap::new();
        if vlm || tesseract {
            for item in items {
                if item.track == EvalTrack::VideoGeneration
                    || (!explicit_protocol && item.expected_text.is_empty())
                {
                    continue;
                }
                let expected = effective_expected_text(item, explicit_protocol);
                if !expected.is_empty() {
                    targets.insert((item.track, item.id.clone()), expected);
                }
            }
        }
        if requested && targets.is_empty() {
            return Err(EvalError::Config("no eligible image text targets. Provide expected_text or quoted text with --protocol ocr".into()));
        }
        let native = if tesseract {
            Some(Tesseract::load(
                self.ocr_language.unwrap_or_else(|| "eng".to_owned()),
                self.ocr_layout.unwrap_or(Layout::Sparse),
            )?)
        } else {
            None
        };
        Ok(OcrPlan {
            targets,
            native,
            required: self.require_ocr_exact,
        })
    }
}

impl OcrPlan {
    pub(super) fn grade(
        &self,
        item: &EvalItem,
        image: &RgbImage,
        judge: Option<&VieScoreJudge<CozyLlamaJudge>>,
        row: &mut ItemEvalScore,
    ) -> Result<()> {
        let Some(targets) = self.targets.get(&(item.track, item.id.clone())) else {
            return Ok(());
        };
        if let Some(tesseract) = &self.native {
            row.ocr = Some(tesseract.grade(image, targets).map_err(|e| {
                EvalError::Metric(format!("OCR failed for {}/{} ({e})", row.model, item.id))
            })?);
        } else if let Some(judge) = judge {
            match grade_ocr_with_targets(judge.backend(), item, targets, image, judge.max_side()) {
                Ok(result) => row.ocr = Some(result),
                Err(err) => {
                    eprintln!(
                        "error: OCR grading failed for {}/{} ({err})",
                        row.model, item.id
                    );
                    row.protocol_errors.insert("ocr".into(), err.to_string());
                }
            }
        }
        Ok(())
    }

    pub(super) fn stamp(&self, versions: &mut BTreeMap<String, String>) -> Result<()> {
        if self.targets.is_empty() {
            return Ok(());
        }
        let backend = self.native.as_ref().map_or("vlm@1", Tesseract::fingerprint);
        let inputs = serde_json::to_vec(&self.targets.iter().collect::<Vec<_>>())?;
        versions.insert("ocr_transcriber".into(), backend.to_owned());
        versions.insert("ocr_targets".into(), hex::encode(Sha256::digest(inputs)));
        versions.insert(
            "ocr_policy".into(),
            if self.required {
                "require-exact@1"
            } else {
                "report-only@1"
            }
            .into(),
        );
        Ok(())
    }

    pub(super) fn failed(
        &self,
        models: &[String],
        rows: &[ItemEvalScore],
        gate: &mut GateVerdict,
    ) -> bool {
        if !self.required {
            return false;
        }
        let expected = models.len() * self.targets.len();
        let mut matched = 0;
        let mut scored = 0;
        for row in rows {
            if row.status != "ok" {
                continue;
            }
            let Some(targets) = self.targets.get(&(row.track, row.item_id.clone())) else {
                continue;
            };
            let Some(result) = &row.ocr else { continue };
            if result.expected_targets != *targets || result.per_target.len() != targets.len() {
                continue;
            }
            scored += 1;
            if result.per_target.iter().all(|s| s.exact_match) {
                matched += 1;
            }
        }
        if matched == expected && scored == expected {
            return false;
        }
        if gate.verdict != Verdict::Degenerate {
            gate.verdict = Verdict::Fail;
        }
        gate.reasons.push(format!("required OCR matched every target in {matched}/{expected} images, scored {scored}/{expected}"));
        true
    }
}
