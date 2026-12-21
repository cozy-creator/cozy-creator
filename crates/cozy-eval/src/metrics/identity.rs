//! Explicit reference subjects shared by standalone and benchmark scoring.
//! The labels only describe evaluation. Rendering still uses the original asset order.
use super::face_id::{FaceIdScore, FaceIdScorer, FaceIdStatus, MatchedFacePair};
use super::video::{VideoFaceIdReport, compute_video_face_id_report_multi_ref, measure_identity};
use crate::{EvalError, Result};
use face_detailer::{FaceDetector, FaceEmbedder, MatcherConfig, match_faces_with_embeddings};
use serde::{Deserialize, Serialize};
use strassen_media::RgbImage;

/// One entry per input image. Equal labels are views of one person, distinct
/// labels require distinct outputs, and null omits a pose/style donor.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct IdentitySubjects(pub Vec<Option<String>>);

impl IdentitySubjects {
    pub fn unspecified(&self) -> bool {
        self.0.is_empty()
    }

    pub fn required(&self) -> bool {
        self.0.iter().any(Option::is_some)
    }

    /// Older datasets retain opt-in per-reference scoring.
    pub fn applies(&self, human: bool) -> bool {
        human && (self.unspecified() || self.required())
    }

    pub fn check_scorer(&self, id: &str, enabled: bool) -> Result<()> {
        if self.required() && !enabled {
            return Err(EvalError::Config(format!(
                "{id}: identity_subjects requires a configured FaceID scorer"
            )));
        }
        Ok(())
    }

    pub fn validate(&self, id: &str, human: bool, refs: usize) -> Result<()> {
        if self.unspecified() {
            return Ok(());
        }
        if self.0.len() != refs
            || self.required() && !human
            || self
                .0
                .iter()
                .flatten()
                .any(|name| name.trim().is_empty() || name.trim() != name)
        {
            return Err(EvalError::Manifest(format!(
                "{id}: identity_subjects needs one trimmed nonempty label or null per reference and is_human=true for named people"
            )));
        }
        Ok(())
    }

    pub fn score_image<D: FaceDetector, E: FaceEmbedder>(
        &self,
        scorer: &FaceIdScorer<D, E>,
        refs: &[RgbImage],
        output: &RgbImage,
    ) -> Result<FaceIdScore> {
        if self.unspecified() {
            return Ok(scorer.score_multi_ref(refs, output));
        }
        score_people(scorer, &self.centers(scorer, refs)?, output)
    }

    pub fn score_video<D: FaceDetector, E: FaceEmbedder>(
        &self,
        scorer: &FaceIdScorer<D, E>,
        refs: &[RgbImage],
        frames: &[RgbImage],
    ) -> Result<VideoFaceIdReport> {
        if self.unspecified() {
            return Ok(compute_video_face_id_report_multi_ref(frames, refs, scorer));
        }
        let centers = self.centers(scorer, refs)?;
        Ok(measure_identity(frames, frames, true, |frame| {
            score_people(scorer, &centers, frame)
        }))
    }

    // Average unit-length views once per distinct person, preserving first appearance.
    // Refuse ambiguous reference crops instead of silently taking the largest face.
    fn centers<D: FaceDetector, E: FaceEmbedder>(
        &self,
        scorer: &FaceIdScorer<D, E>,
        refs: &[RgbImage],
    ) -> Result<Vec<Vec<f32>>> {
        self.validate("FaceID", true, refs.len())?;
        if !self.required() {
            return Err(EvalError::Metric("no named identity subjects".into()));
        }
        let mut ids = std::collections::BTreeMap::new();
        let mut centers = Vec::<Vec<f32>>::new();
        for (index, (label, image)) in self.0.iter().zip(refs).enumerate() {
            let Some(label) = label else {
                continue;
            };
            let (_, mut embeddings) = scorer.extract_face_embeddings(image)?;
            let [view] = embeddings.as_mut_slice() else {
                return Err(EvalError::Metric(format!(
                    "identity reference {} must show exactly one detectable face",
                    index + 1
                )));
            };
            normalize(view)?;
            let slot = *ids.entry(label).or_insert_with(|| {
                centers.push(vec![0.; view.len()]);
                centers.len() - 1
            });
            let center = &mut centers[slot];
            if center.len() != view.len() {
                return Err(EvalError::Metric(
                    "inconsistent embedding dimensions".into(),
                ));
            }
            for (sum, x) in center.iter_mut().zip(view) {
                *sum += *x;
            }
        }
        for center in &mut centers {
            normalize(center)?;
        }
        Ok(centers)
    }
}

fn normalize(view: &mut [f32]) -> Result<()> {
    let norm = view
        .iter()
        .map(|&v| f64::from(v).powi(2))
        .sum::<f64>()
        .sqrt();
    if !norm.is_finite() || norm == 0. {
        return Err(EvalError::Metric("invalid or empty face embedding".into()));
    }
    for x in view {
        *x = (f64::from(*x) / norm) as f32;
    }
    Ok(())
}

fn score_people<D: FaceDetector, E: FaceEmbedder>(
    scorer: &FaceIdScorer<D, E>,
    centers: &[Vec<f32>],
    image: &RgbImage,
) -> Result<FaceIdScore> {
    let (_, mut outputs) = scorer.extract_face_embeddings(image)?;
    for v in &mut outputs {
        normalize(v)?;
    }
    // One joint assignment, with the existing matcher floor. Portrait order
    // conveys no spatial information about the generated composition.
    let assignments = match_faces_with_embeddings(
        centers,
        &outputs,
        None,
        None,
        &MatcherConfig {
            spatial_tiebreak_weight: 0.0,
            ..MatcherConfig::default()
        },
    )?;
    let pairs: Vec<_> = assignments
        .matches
        .into_iter()
        .map(|m| MatchedFacePair {
            ref_index: m.ref_index,
            out_index: m.target_index,
            cosine_similarity: f64::from(m.similarity),
        })
        .collect();
    let similarity = (!pairs.is_empty()).then(|| {
        let sum: f64 = pairs.iter().map(|m| m.cosine_similarity).sum();
        (10_000.0 * sum / (centers.len() as f64)).round() / 10_000.0
    });
    Ok(FaceIdScore {
        similarity,
        ref_faces_detected: centers.len(),
        out_faces_detected: outputs.len(),
        status: if pairs.len() == centers.len() {
            FaceIdStatus::Scored
        } else {
            FaceIdStatus::MissingFaceInOutput
        },
        matched_pairs: pairs,
    })
}
