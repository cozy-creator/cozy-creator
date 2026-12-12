//! Native Rust **Identity Preservation Scorer** directly reusing `face-detailer` and `face-swap`.
//!
//! Full native pipeline (zero Python / ONNX Runtime):
//! 1. Face detection via [`face_detailer::FaceDetector`] (e.g. [`face_detailer::YuNetDetector`]).
//! 2. Closed-form FP64 5-point Umeyama similarity alignment to canonical `112x112` ArcFace space
//!    via [`face_swap::warp_face_align`] and [`face_swap::AlignTemplate::ArcFace112`].
//! 3. Identity embedding extraction via [`face_detailer::FaceEmbedder`] (e.g.
//!    [`face_swap::ArcFaceEmbedder`] running native Strassen IR-SE50 / ResNet-18 / tiny).
//! 4. Cosine similarity via [`face_detailer::cosine_similarity`] (primary face or multi-face
//!    bipartite Hungarian matching via [`face_detailer::match_faces_with_embeddings`]).

use std::sync::Arc;

use face_detailer::{
    DetectedFace, FaceDetailerError, FaceDetector, FaceEmbedder, MatcherConfig, YuNet, YuNetConfig,
    YuNetDetector, cosine_similarity, match_faces_with_embeddings,
};
use face_swap::{
    AlignTemplate, ArcFaceConfig, ArcFaceEmbedder, ArcFaceResNet, FaceSwapError, warp_face_align,
};
use serde::{Deserialize, Serialize};
use strassen::v1::engine::Engine;
use strassen::v1::weights::WeightLoader;
use strassen_media::{CropRegion, RgbImage, RoundingMode, crop_rgb_u8, resize_bilinear_rgb8};

use crate::Result;

/// Canonical aligned crop resolution for ArcFace identity scoring.
pub const DEFAULT_ARCFACE_ALIGN_SIZE: usize = 112;

/// Outcome status of a face identity comparison.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FaceIdStatus {
    /// Both reference and output contained at least one detectable face and were scored.
    Scored,
    /// No face was detected in the reference image.
    MissingFaceInRef,
    /// No face was detected in the generated candidate output (hard identity failure on human
    /// portrait prompts).
    MissingFaceInOutput,
    /// Detector or embedder reported an error.
    Error(String),
}

/// One matched `(reference_face_index, output_face_index)` pair with its cosine similarity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatchedFacePair {
    pub ref_index: usize,
    pub out_index: usize,
    pub cosine_similarity: f64,
}

/// Structured output of [`FaceIdScorer::score_pair`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FaceIdScore {
    /// Primary cosine similarity in `[-1.0, 1.0]` (`None` when a face is missing or errored).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub similarity: Option<f64>,
    /// Number of faces detected in the reference image.
    pub ref_faces_detected: usize,
    /// Number of faces detected in the candidate output image.
    pub out_faces_detected: usize,
    /// Status flag distinguishing missing ref face, missing output face, and valid score.
    pub status: FaceIdStatus,
    /// Multi-face bipartite match details when multiple faces are present.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub matched_pairs: Vec<MatchedFacePair>,
}

/// Select the primary (largest bounding-box area, breaking ties by confidence score) face.
pub fn select_primary_face(faces: &[DetectedFace]) -> Option<(usize, &DetectedFace)> {
    faces.iter().enumerate().max_by(|(_, a), (_, b)| {
        a.area()
            .total_cmp(&b.area())
            .then_with(|| a.score.total_cmp(&b.score))
    })
}

/// Align one detected face into canonical ArcFace space (`align_size x align_size`) using
/// `face-swap`'s closed-form 5-point Umeyama similarity transform, returning the aligned crop and
/// a canonical [`DetectedFace`] inside that aligned crop.
pub fn align_detected_face(
    image: &RgbImage,
    face: &DetectedFace,
    align_size: usize,
) -> Result<(RgbImage, DetectedFace)> {
    let aligned_img = match warp_face_align(
        image,
        &face.landmarks,
        AlignTemplate::ArcFace112,
        align_size,
    ) {
        Ok(aligned) => aligned.image,
        Err(_) => {
            // Fallback: crop to the clamped face bounding box before bilinear resize rather than
            // squashing the entire scene frame.
            let x1 = (face.bbox[0].floor().max(0.0) as usize).min(image.width.saturating_sub(1));
            let y1 = (face.bbox[1].floor().max(0.0) as usize).min(image.height.saturating_sub(1));
            let x2 = (face.bbox[2].ceil().max((x1 + 1) as f32) as usize).min(image.width);
            let y2 = (face.bbox[3].ceil().max((y1 + 1) as f32) as usize).min(image.height);
            let crop_w = x2.saturating_sub(x1).max(1);
            let crop_h = y2.saturating_sub(y1).max(1);
            let cropped = crop_rgb_u8(
                &image.data,
                image.width,
                image.height,
                CropRegion {
                    x: x1,
                    y: y1,
                    width: crop_w,
                    height: crop_h,
                },
            )?;
            let data = resize_bilinear_rgb8(
                &cropped,
                crop_w,
                crop_h,
                align_size,
                align_size,
                RoundingMode::HalfAwayFromZero,
            )?;
            RgbImage::new(align_size, align_size, data)?
        }
    };

    let template_pts = AlignTemplate::ArcFace112.landmarks_for_size(align_size)?;
    let landmarks = [
        [template_pts[0][0] as f32, template_pts[0][1] as f32],
        [template_pts[1][0] as f32, template_pts[1][1] as f32],
        [template_pts[2][0] as f32, template_pts[2][1] as f32],
        [template_pts[3][0] as f32, template_pts[3][1] as f32],
        [template_pts[4][0] as f32, template_pts[4][1] as f32],
    ];
    let s = align_size as f32;
    let face_in_aligned = DetectedFace {
        bbox: [0.0, 0.0, s, s],
        score: face.score,
        landmarks,
    };
    Ok((aligned_img, face_in_aligned))
}

/// Generic native Rust FaceID identity preservation scorer composing any [`FaceDetector`] +
/// [`FaceEmbedder`].
pub struct FaceIdScorer<D: FaceDetector, E: FaceEmbedder> {
    detector: D,
    embedder: E,
    align_size: usize,
}

impl<D: FaceDetector, E: FaceEmbedder> FaceIdScorer<D, E> {
    /// Construct a scorer using `detector` and `embedder` at canonical `112x112` alignment size.
    pub fn new(detector: D, embedder: E) -> Self {
        Self {
            detector,
            embedder,
            align_size: DEFAULT_ARCFACE_ALIGN_SIZE,
        }
    }

    /// Override the aligned square crop size passed into `warp_face_align` (must match the
    /// embedder's expected `input_size`, e.g. `112` for ArcFace-50 or `32` for `ArcFaceConfig::tiny()`).
    pub fn with_align_size(mut self, align_size: usize) -> Self {
        self.align_size = align_size.max(16);
        self
    }

    /// Borrow the underlying face detector.
    pub fn detector(&self) -> &D {
        &self.detector
    }

    /// Borrow the underlying face embedder.
    pub fn embedder(&self) -> &E {
        &self.embedder
    }

    /// Detect -> Umeyama-align -> embed every face in `image`.
    pub fn extract_face_embeddings(
        &self,
        image: &RgbImage,
    ) -> Result<(Vec<DetectedFace>, Vec<Vec<f32>>)> {
        let faces = self.detector.detect(image)?;
        let mut embeddings = Vec::with_capacity(faces.len());
        for face in &faces {
            let (aligned, aligned_face) = align_detected_face(image, face, self.align_size)?;
            let emb = self.embedder.embed(&aligned, &aligned_face)?;
            embeddings.push(emb);
        }
        Ok((faces, embeddings))
    }

    /// Score facial identity preservation between `reference` and `output`.
    ///
    /// - Single-face images score the primary (largest) face directly.
    /// - Multi-face images run optimal bipartite Hungarian matching via
    ///   [`face_detailer::match_faces_with_embeddings`] and return the mean matched similarity
    ///   (falling back to the primary face pair if no pair exceeds the matcher floor).
    pub fn score_pair(&self, reference: &RgbImage, output: &RgbImage) -> FaceIdScore {
        let (ref_faces, ref_embs) = match self.extract_face_embeddings(reference) {
            Ok(res) => res,
            Err(err) => {
                return FaceIdScore {
                    similarity: None,
                    ref_faces_detected: 0,
                    out_faces_detected: 0,
                    status: FaceIdStatus::Error(err.to_string()),
                    matched_pairs: Vec::new(),
                };
            }
        };
        if ref_faces.is_empty() {
            return FaceIdScore {
                similarity: None,
                ref_faces_detected: 0,
                out_faces_detected: 0,
                status: FaceIdStatus::MissingFaceInRef,
                matched_pairs: Vec::new(),
            };
        }

        let (out_faces, out_embs) = match self.extract_face_embeddings(output) {
            Ok(res) => res,
            Err(err) => {
                return FaceIdScore {
                    similarity: None,
                    ref_faces_detected: ref_faces.len(),
                    out_faces_detected: 0,
                    status: FaceIdStatus::Error(err.to_string()),
                    matched_pairs: Vec::new(),
                };
            }
        };
        if out_faces.is_empty() {
            return FaceIdScore {
                similarity: None,
                ref_faces_detected: ref_faces.len(),
                out_faces_detected: 0,
                status: FaceIdStatus::MissingFaceInOutput,
                matched_pairs: Vec::new(),
            };
        }

        if ref_faces.len() == 1 && out_faces.len() == 1 {
            let sim_f32 = match cosine_similarity(&ref_embs[0], &out_embs[0]) {
                Ok(v) if v.is_finite() => v,
                Ok(_) => {
                    return FaceIdScore {
                        similarity: None,
                        ref_faces_detected: 1,
                        out_faces_detected: 1,
                        status: FaceIdStatus::Error("non-finite face cosine similarity".into()),
                        matched_pairs: Vec::new(),
                    };
                }
                Err(err) => {
                    return FaceIdScore {
                        similarity: None,
                        ref_faces_detected: 1,
                        out_faces_detected: 1,
                        status: FaceIdStatus::Error(err.to_string()),
                        matched_pairs: Vec::new(),
                    };
                }
            };
            let sim = f64::from(sim_f32);
            let sim_rounded = (sim * 10_000.0).round() / 10_000.0;
            return FaceIdScore {
                similarity: Some(sim_rounded),
                ref_faces_detected: 1,
                out_faces_detected: 1,
                status: FaceIdStatus::Scored,
                matched_pairs: vec![MatchedFacePair {
                    ref_index: 0,
                    out_index: 0,
                    cosine_similarity: sim_rounded,
                }],
            };
        }

        // Multi-face optimal bipartite matching via face-detailer's Hungarian matcher.
        let matcher_cfg = MatcherConfig {
            min_similarity: -1.0,
            ..MatcherConfig::default()
        };
        let ref_w = (reference.width.max(1)) as f32;
        let out_w = (output.width.max(1)) as f32;
        let ref_xs: Vec<f32> = ref_faces.iter().map(|f| f.center()[0] / ref_w).collect();
        let out_xs: Vec<f32> = out_faces.iter().map(|f| f.center()[0] / out_w).collect();
        let match_res = match_faces_with_embeddings(
            &ref_embs,
            &out_embs,
            Some(&ref_xs),
            Some(&out_xs),
            &matcher_cfg,
        );

        let matched_pairs: Vec<MatchedFacePair> = match match_res {
            Err(err) => {
                return FaceIdScore {
                    similarity: None,
                    ref_faces_detected: ref_faces.len(),
                    out_faces_detected: out_faces.len(),
                    status: FaceIdStatus::Error(err.to_string()),
                    matched_pairs: Vec::new(),
                };
            }
            Ok(report) if !report.matches.is_empty() => {
                let mut pairs = Vec::with_capacity(report.matches.len());
                for m in report.matches {
                    if !m.similarity.is_finite() {
                        return FaceIdScore {
                            similarity: None,
                            ref_faces_detected: ref_faces.len(),
                            out_faces_detected: out_faces.len(),
                            status: FaceIdStatus::Error(
                                "non-finite matched face cosine similarity".into(),
                            ),
                            matched_pairs: Vec::new(),
                        };
                    }
                    pairs.push(MatchedFacePair {
                        ref_index: m.ref_index,
                        out_index: m.target_index,
                        cosine_similarity: (f64::from(m.similarity) * 10_000.0).round() / 10_000.0,
                    });
                }
                pairs
            }
            Ok(_) => {
                let (ri, _) = select_primary_face(&ref_faces).expect("non-empty ref faces");
                let (oi, _) = select_primary_face(&out_faces).expect("non-empty out faces");
                let sim_f32 = match cosine_similarity(&ref_embs[ri], &out_embs[oi]) {
                    Ok(v) if v.is_finite() => v,
                    Ok(_) => {
                        return FaceIdScore {
                            similarity: None,
                            ref_faces_detected: ref_faces.len(),
                            out_faces_detected: out_faces.len(),
                            status: FaceIdStatus::Error(
                                "non-finite primary face cosine similarity".into(),
                            ),
                            matched_pairs: Vec::new(),
                        };
                    }
                    Err(err) => {
                        return FaceIdScore {
                            similarity: None,
                            ref_faces_detected: ref_faces.len(),
                            out_faces_detected: out_faces.len(),
                            status: FaceIdStatus::Error(err.to_string()),
                            matched_pairs: Vec::new(),
                        };
                    }
                };
                let sim = (f64::from(sim_f32) * 10_000.0).round() / 10_000.0;
                vec![MatchedFacePair {
                    ref_index: ri,
                    out_index: oi,
                    cosine_similarity: sim,
                }]
            }
        };

        let mean_sim = matched_pairs
            .iter()
            .map(|p| p.cosine_similarity)
            .sum::<f64>()
            / (matched_pairs.len().max(1) as f64);
        if !mean_sim.is_finite() {
            return FaceIdScore {
                similarity: None,
                ref_faces_detected: ref_faces.len(),
                out_faces_detected: out_faces.len(),
                status: FaceIdStatus::Error("non-finite mean face cosine similarity".into()),
                matched_pairs: Vec::new(),
            };
        }

        FaceIdScore {
            similarity: Some((mean_sim * 10_000.0).round() / 10_000.0),
            ref_faces_detected: ref_faces.len(),
            out_faces_detected: out_faces.len(),
            status: FaceIdStatus::Scored,
            matched_pairs,
        }
    }
}

/// Wrapper around [`ArcFaceEmbedder`] that invokes [`ArcFaceEmbedder::embed_aligned`] directly
/// on the Umeyama-aligned crop produced by [`FaceIdScorer`], avoiding a redundant second warp.
#[derive(Debug, Clone)]
pub struct PreAlignedArcFaceEmbedder(pub ArcFaceEmbedder);

impl FaceEmbedder for PreAlignedArcFaceEmbedder {
    fn embed(
        &self,
        aligned_crop: &RgbImage,
        _face_in_crop: &DetectedFace,
    ) -> face_detailer::Result<Vec<f32>> {
        self.0.embed_aligned(aligned_crop).map_err(|e| match e {
            FaceSwapError::Detailer(de) => de,
            FaceSwapError::Strassen(se) => FaceDetailerError::Strassen(se),
            FaceSwapError::Media(me) => FaceDetailerError::Media(me),
            other => FaceDetailerError::Config(other.to_string()),
        })
    }
}

/// Concrete type alias for the production native Strassen YuNet + ArcFace identity scorer.
pub type NativeFaceIdScorer = FaceIdScorer<YuNetDetector, PreAlignedArcFaceEmbedder>;

impl NativeFaceIdScorer {
    /// Load both YuNet (`face-detailer`) and ArcFace (`face-swap`) directly from Strassen
    /// [`WeightLoader`] instances on the shared `engine`.
    pub fn from_strassen_weights(
        yunet_wl: &WeightLoader,
        yunet_cfg: YuNetConfig,
        arcface_wl: &WeightLoader,
        arcface_cfg: ArcFaceConfig,
        engine: Arc<Engine>,
    ) -> Result<Self> {
        let align_size = arcface_cfg.input_size;
        let yunet = YuNet::from_loader(yunet_wl, yunet_cfg)?;
        let arcface = ArcFaceResNet::from_loader(arcface_wl, arcface_cfg)?;
        let detector = YuNetDetector::new(yunet, engine.clone());
        let embedder = PreAlignedArcFaceEmbedder(ArcFaceEmbedder::new(arcface, engine));
        Ok(Self::new(detector, embedder).with_align_size(align_size))
    }
}
