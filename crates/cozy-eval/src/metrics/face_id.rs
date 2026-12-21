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

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use face_detailer::{
    DetectedFace, FaceDetailerError, FaceDetector, FaceEmbedder, MatcherConfig, YuNet, YuNetConfig,
    YuNetDetector, cosine_similarity, match_faces_with_embeddings,
};
use face_swap::{
    AlignTemplate, ArcFaceConfig, ArcFaceEmbedder, ArcFaceResNet, FaceSwapError, warp_face_align,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use strassen::tensor::DType;
use strassen::engine::Engine;
use strassen::tensor::DimVec;
use strassen::weights::WeightLoader;
use strassen_media::{CropRegion, RgbImage, RoundingMode, crop_rgb_u8, resize_bilinear_rgb8};

use crate::{EvalError, Result};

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
    /// At least one required face was missing, even if other people matched.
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
    /// Mean over reference faces, including zero for unmatched people. Absent if none scored.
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

fn match_status(matched: usize, required: usize) -> FaceIdStatus {
    if matched < required {
        FaceIdStatus::MissingFaceInOutput
    } else {
        FaceIdStatus::Scored
    }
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
    ///   [`face_detailer::match_faces_with_embeddings`] and average over all reference faces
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
            / ref_faces.len() as f64;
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
            status: match_status(matched_pairs.len(), ref_faces.len()),
            matched_pairs,
        }
    }

    /// Score facial identity preservation across ALL reference images in `references` against
    /// `output`.
    ///
    /// - When `references.len() == 1`, delegates directly to [`Self::score_pair`] for exact
    ///   single-reference parity.
    /// - When `references.len() > 1`, evaluates every reference image that contains a detectable
    ///   face against `output` and returns the mean best-matched face cosine similarity across all
    ///   references that contain a face. Only reports [`FaceIdStatus::MissingFaceInRef`] if *no*
    ///   reference image contains a detectable face.
    pub fn score_multi_ref(&self, references: &[RgbImage], output: &RgbImage) -> FaceIdScore {
        if references.is_empty() {
            return FaceIdScore {
                similarity: None,
                ref_faces_detected: 0,
                out_faces_detected: 0,
                status: FaceIdStatus::MissingFaceInRef,
                matched_pairs: Vec::new(),
            };
        }
        if references.len() == 1 {
            return self.score_pair(&references[0], output);
        }

        let mut refs_with_faces: Vec<(usize, Vec<DetectedFace>, Vec<Vec<f32>>)> = Vec::new();
        let mut total_ref_faces = 0usize;
        let mut first_err: Option<String> = None;

        for (ref_idx, ref_img) in references.iter().enumerate() {
            match self.extract_face_embeddings(ref_img) {
                Ok((faces, embs)) => {
                    if !faces.is_empty() {
                        total_ref_faces += faces.len();
                        refs_with_faces.push((ref_idx, faces, embs));
                    }
                }
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(err.to_string());
                    }
                }
            }
        }

        if first_err.is_some() || refs_with_faces.is_empty() {
            return FaceIdScore {
                similarity: None,
                ref_faces_detected: 0,
                out_faces_detected: 0,
                status: match first_err {
                    Some(msg) => FaceIdStatus::Error(msg),
                    None => FaceIdStatus::MissingFaceInRef,
                },
                matched_pairs: Vec::new(),
            };
        }

        let (out_faces, out_embs) = match self.extract_face_embeddings(output) {
            Ok(res) => res,
            Err(err) => {
                return FaceIdScore {
                    similarity: None,
                    ref_faces_detected: total_ref_faces,
                    out_faces_detected: 0,
                    status: FaceIdStatus::Error(err.to_string()),
                    matched_pairs: Vec::new(),
                };
            }
        };
        if out_faces.is_empty() {
            return FaceIdScore {
                similarity: None,
                ref_faces_detected: total_ref_faces,
                out_faces_detected: 0,
                status: FaceIdStatus::MissingFaceInOutput,
                matched_pairs: Vec::new(),
            };
        }

        let matcher_cfg = MatcherConfig {
            min_similarity: -1.0,
            ..MatcherConfig::default()
        };
        let mut per_ref_sims: Vec<f64> = Vec::with_capacity(refs_with_faces.len());
        let mut matched_pairs: Vec<MatchedFacePair> = Vec::new();

        for (ref_idx, ref_faces, ref_embs) in &refs_with_faces {
            if ref_embs.len() == 1 {
                let mut best: Option<(usize, f64)> = None;
                for (o_idx, o_emb) in out_embs.iter().enumerate() {
                    let sim_f32 = match cosine_similarity(&ref_embs[0], o_emb) {
                        Ok(v) if v.is_finite() => v,
                        Ok(_) => {
                            return FaceIdScore {
                                similarity: None,
                                ref_faces_detected: total_ref_faces,
                                out_faces_detected: out_faces.len(),
                                status: FaceIdStatus::Error(
                                    "non-finite multi-ref face cosine similarity".into(),
                                ),
                                matched_pairs: Vec::new(),
                            };
                        }
                        Err(err) => {
                            return FaceIdScore {
                                similarity: None,
                                ref_faces_detected: total_ref_faces,
                                out_faces_detected: out_faces.len(),
                                status: FaceIdStatus::Error(err.to_string()),
                                matched_pairs: Vec::new(),
                            };
                        }
                    };
                    let sim = f64::from(sim_f32);
                    if best.is_none_or(|(_, b)| sim > b) {
                        best = Some((o_idx, sim));
                    }
                }
                if let Some((best_o, best_sim)) = best {
                    let rounded = (best_sim * 10_000.0).round() / 10_000.0;
                    per_ref_sims.push(rounded);
                    matched_pairs.push(MatchedFacePair {
                        ref_index: *ref_idx,
                        out_index: best_o,
                        cosine_similarity: rounded,
                    });
                }
            } else {
                match match_faces_with_embeddings(ref_embs, &out_embs, None, None, &matcher_cfg) {
                    Err(err) => {
                        return FaceIdScore {
                            similarity: None,
                            ref_faces_detected: total_ref_faces,
                            out_faces_detected: out_faces.len(),
                            status: FaceIdStatus::Error(err.to_string()),
                            matched_pairs: Vec::new(),
                        };
                    }
                    Ok(report) if !report.matches.is_empty() => {
                        let mut sum = 0.0_f64;
                        let mut count = 0usize;
                        for m in report.matches {
                            if !m.similarity.is_finite() {
                                return FaceIdScore {
                                    similarity: None,
                                    ref_faces_detected: total_ref_faces,
                                    out_faces_detected: out_faces.len(),
                                    status: FaceIdStatus::Error(
                                        "non-finite matched multi-ref face cosine similarity"
                                            .into(),
                                    ),
                                    matched_pairs: Vec::new(),
                                };
                            }
                            let rounded = (f64::from(m.similarity) * 10_000.0).round() / 10_000.0;
                            sum += rounded;
                            count += 1;
                            matched_pairs.push(MatchedFacePair {
                                ref_index: *ref_idx,
                                out_index: m.target_index,
                                cosine_similarity: rounded,
                            });
                        }
                        if count > 0 {
                            per_ref_sims.push((sum / ref_faces.len() as f64 * 10_000.0).round() / 10_000.0);
                        }
                    }
                    Ok(_) => {
                        let (ri, _) = select_primary_face(ref_faces).expect("non-empty ref faces");
                        let mut best: Option<(usize, f64)> = None;
                        for (o_idx, o_emb) in out_embs.iter().enumerate() {
                            if let Ok(v) = cosine_similarity(&ref_embs[ri], o_emb)
                                && v.is_finite()
                            {
                                let sim = f64::from(v);
                                if best.is_none_or(|(_, b)| sim > b) {
                                    best = Some((o_idx, sim));
                                }
                            }
                        }
                        if let Some((best_o, best_sim)) = best {
                            let rounded = (best_sim * 10_000.0).round() / 10_000.0;
                            per_ref_sims.push(rounded / ref_faces.len() as f64);
                            matched_pairs.push(MatchedFacePair {
                                ref_index: *ref_idx,
                                out_index: best_o,
                                cosine_similarity: rounded,
                            });
                        }
                    }
                }
            }
        }

        if per_ref_sims.is_empty() {
            return FaceIdScore {
                similarity: None,
                ref_faces_detected: total_ref_faces,
                out_faces_detected: out_faces.len(),
                status: FaceIdStatus::Error("no valid multi-ref face matches produced".into()),
                matched_pairs: Vec::new(),
            };
        }

        let mean_sim = per_ref_sims.iter().sum::<f64>() / (per_ref_sims.len() as f64);
        if !mean_sim.is_finite() {
            return FaceIdScore {
                similarity: None,
                ref_faces_detected: total_ref_faces,
                out_faces_detected: out_faces.len(),
                status: FaceIdStatus::Error(
                    "non-finite mean multi-ref face cosine similarity".into(),
                ),
                matched_pairs: Vec::new(),
            };
        }

        FaceIdScore {
            similarity: Some((mean_sim * 10_000.0).round() / 10_000.0),
            ref_faces_detected: total_ref_faces,
            out_faces_detected: out_faces.len(),
            status: match_status(matched_pairs.len(), total_ref_faces),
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

    /// Load YuNet and ArcFace directly from `.safetensors` files on `engine`, automatically
    /// inferring the matching [`YuNetConfig`] (`yunet_n` vs `yunet_s`) and [`ArcFaceConfig`]
    /// (`iresnet100`, `ir_se100`, `ir_se50`, `ir_50`, `resnet18`, or `tiny`) from the tensor
    /// header shapes and keys.
    pub fn from_safetensors_files(
        yunet_path: &Path,
        arcface_path: &Path,
        engine: Arc<Engine>,
    ) -> Result<Self> {
        let yunet_map = strip_known_prefix(
            parse_safetensors_file(yunet_path, Some("yunet."))?,
            "backbone.model0.conv1.weight",
            &["face_detector.", "model."],
        );
        let yunet_cfg = infer_yunet_config(&yunet_map);
        let yunet_wl = WeightLoader::from_host_bytes_on_engine(engine.clone(), yunet_map)
            .map_err(|e| EvalError::Metric(format!("failed to load YuNet weights: {e}")))?;

        let arcface_map = strip_known_prefix(
            parse_safetensors_file(arcface_path, Some("arcface."))?,
            "conv1.weight",
            &["face_embedder.", "model."],
        );
        let arcface_cfg = infer_arcface_config(&arcface_map);
        let arcface_wl = WeightLoader::from_host_bytes_on_engine(engine.clone(), arcface_map)
            .map_err(|e| EvalError::Metric(format!("failed to load ArcFace weights: {e}")))?;

        Self::from_strassen_weights(&yunet_wl, yunet_cfg, &arcface_wl, arcface_cfg, engine)
    }
}

/// Auto-discover `yunet*.safetensors` and `arcface*.safetensors` / `auraface*.safetensors`
/// inside `dir` (deterministic sorted filename order, case-insensitive prefix/extension match).
pub fn discover_face_id_weights(dir: &Path) -> Result<(PathBuf, PathBuf)> {
    if !dir.is_dir() {
        return Err(EvalError::Config(format!(
            "--face-id-dir `{}` does not exist or is not a directory",
            dir.display()
        )));
    }
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    entries.sort();

    let mut yunet = None;
    let mut arcface = None;
    for path in entries {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        if !lower.ends_with(".safetensors") {
            continue;
        }
        if yunet.is_none() && lower.starts_with("yunet") {
            yunet = Some(path.clone());
        } else if arcface.is_none()
            && (lower.starts_with("arcface") || lower.starts_with("auraface"))
        {
            arcface = Some(path.clone());
        }
    }

    match (yunet, arcface) {
        (Some(y), Some(a)) => Ok((y, a)),
        (None, Some(_)) => Err(EvalError::Config(format!(
            "no `yunet*.safetensors` found in `{}`",
            dir.display()
        ))),
        (Some(_), None) => Err(EvalError::Config(format!(
            "no `arcface*.safetensors` found in `{}`",
            dir.display()
        ))),
        (None, None) => Err(EvalError::Config(format!(
            "no `yunet*.safetensors` or `arcface*.safetensors` found in `{}`",
            dir.display()
        ))),
    }
}

pub(crate) type TensorMap = BTreeMap<String, (Vec<u8>, DimVec, DType)>;

/// Pure-Rust `.safetensors` parser producing a Strassen [`WeightLoader`] host tensor map
/// with the default 512 MiB file size cap (for lightweight detectors/embedders like YuNet/ArcFace).
fn parse_safetensors_file(path: &Path, optional_prefix: Option<&str>) -> Result<TensorMap> {
    const MAX_SAFETENSORS_FILE_BYTES: u64 = 512 * 1024 * 1024;
    parse_safetensors_file_with_limit(path, optional_prefix, MAX_SAFETENSORS_FILE_BYTES)
}

/// Hardened pure-Rust `.safetensors` parser with caller-specified `max_file_bytes` bound,
/// enforcing regular-file checks, TOCTOU-safe bounded reads, header limits, exact shape byte
/// lengths, duplicate-key rejection, and non-overlapping `data_offsets`.
pub(crate) fn parse_safetensors_file_with_limit(
    path: &Path,
    optional_prefix: Option<&str>,
    max_file_bytes: u64,
) -> Result<TensorMap> {
    const MAX_HEADER_BYTES: usize = 64 * 1024 * 1024;

    if cfg!(target_endian = "big") {
        return Err(EvalError::Config(
            "safetensors loading requires a little-endian host".into(),
        ));
    }

    let meta = fs::metadata(path).map_err(|e| {
        EvalError::Config(format!(
            "failed to stat safetensors weights `{}`: {e}",
            path.display()
        ))
    })?;
    if !meta.is_file() {
        return Err(EvalError::Config(format!(
            "safetensors path `{}` is not a regular file",
            path.display()
        )));
    }
    if meta.len() > max_file_bytes {
        return Err(EvalError::Config(format!(
            "safetensors file `{}` size {} exceeds maximum allowed {} bytes",
            path.display(),
            meta.len(),
            max_file_bytes
        )));
    }

    let file = fs::File::open(path).map_err(|e| {
        EvalError::Config(format!(
            "failed to open safetensors weights `{}`: {e}",
            path.display()
        ))
    })?;
    let mut raw = Vec::new();
    file.take(max_file_bytes.saturating_add(1))
        .read_to_end(&mut raw)
        .map_err(|e| {
            EvalError::Config(format!(
                "failed to read safetensors weights `{}`: {e}",
                path.display()
            ))
        })?;
    if (raw.len() as u64) > max_file_bytes {
        return Err(EvalError::Config(format!(
            "safetensors file `{}` grew past maximum allowed {} bytes during read",
            path.display(),
            max_file_bytes
        )));
    }

    if raw.len() < 8 {
        return Err(EvalError::Config(format!(
            "safetensors file `{}` is truncated (< 8 bytes)",
            path.display()
        )));
    }
    let header_len_u64 = u64::from_le_bytes([
        raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
    ]);
    let header_len = usize::try_from(header_len_u64).map_err(|_| {
        EvalError::Config(format!(
            "safetensors file `{}` header length overflows usize",
            path.display()
        ))
    })?;
    if header_len > MAX_HEADER_BYTES {
        return Err(EvalError::Config(format!(
            "safetensors file `{}` header length {header_len} exceeds {MAX_HEADER_BYTES} bytes",
            path.display()
        )));
    }
    let payload_start = 8usize.checked_add(header_len).ok_or_else(|| {
        EvalError::Config(format!(
            "safetensors file `{}` header offset overflow",
            path.display()
        ))
    })?;
    if payload_start > raw.len() {
        return Err(EvalError::Config(format!(
            "safetensors file `{}` header length {header_len} exceeds file size {}",
            path.display(),
            raw.len()
        )));
    }
    let header_val: Value = serde_json::from_slice(&raw[8..payload_start]).map_err(|e| {
        EvalError::Config(format!(
            "safetensors file `{}` has invalid JSON header: {e}",
            path.display()
        ))
    })?;
    let obj = header_val.as_object().ok_or_else(|| {
        EvalError::Config(format!(
            "safetensors file `{}` header is not a JSON object",
            path.display()
        ))
    })?;
    let payload = &raw[payload_start..];

    struct ParsedEntry {
        key: String,
        start: usize,
        end: usize,
        shape: DimVec,
        dtype: DType,
    }

    let mut entries = Vec::new();
    let mut seen_keys = BTreeSet::new();

    for (raw_key, entry) in obj {
        if raw_key == "__metadata__" {
            continue;
        }
        let info = entry.as_object().ok_or_else(|| {
            EvalError::Config(format!(
                "safetensors tensor `{raw_key}` entry is not an object"
            ))
        })?;
        let dtype_str = info
            .get("dtype")
            .and_then(Value::as_str)
            .ok_or_else(|| EvalError::Config(format!("tensor `{raw_key}` missing dtype")))?;
        let dtype = parse_safetensors_dtype(raw_key, dtype_str)?;
        let shape_arr = info
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| EvalError::Config(format!("tensor `{raw_key}` missing shape")))?;
        let mut dims = Vec::with_capacity(shape_arr.len());
        for d in shape_arr {
            let v = d.as_u64().ok_or_else(|| {
                EvalError::Config(format!("tensor `{raw_key}` has non-integer shape dim"))
            })?;
            dims.push(usize::try_from(v).map_err(|_| {
                EvalError::Config(format!("tensor `{raw_key}` shape dim overflows usize"))
            })?);
        }
        let shape = DimVec::from_slice(&dims)
            .map_err(|e| EvalError::Config(format!("tensor `{raw_key}` invalid shape: {e}")))?;

        let offsets = info
            .get("data_offsets")
            .and_then(Value::as_array)
            .filter(|a| a.len() == 2)
            .ok_or_else(|| {
                EvalError::Config(format!("tensor `{raw_key}` missing [start, end] data_offsets"))
            })?;
        let start = offsets[0]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| EvalError::Config(format!("tensor `{raw_key}` invalid start offset")))?;
        let end = offsets[1]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| EvalError::Config(format!("tensor `{raw_key}` invalid end offset")))?;
        if start > end || end > payload.len() {
            return Err(EvalError::Config(format!(
                "tensor `{raw_key}` offsets [{start}, {end}] out of payload bounds {}",
                payload.len()
            )));
        }
        let expected_bytes = shape.byte_len(dtype).map_err(|e| {
            EvalError::Config(format!("tensor `{raw_key}` shape byte size overflow: {e}"))
        })?;
        if end - start != expected_bytes {
            return Err(EvalError::Config(format!(
                "tensor `{raw_key}` slice length {} does not match expected {} bytes for shape {:?} ({dtype})",
                end - start,
                expected_bytes,
                shape.as_slice()
            )));
        }

        let key = optional_prefix
            .and_then(|p| raw_key.strip_prefix(p))
            .unwrap_or(raw_key)
            .to_owned();
        if !seen_keys.insert(key.clone()) {
            return Err(EvalError::Config(format!(
                "safetensors file `{}` contains duplicate tensor key `{key}`",
                path.display()
            )));
        }
        entries.push(ParsedEntry {
            key,
            start,
            end,
            shape,
            dtype,
        });
    }

    if entries.is_empty() {
        return Err(EvalError::Config(format!(
            "safetensors file `{}` contains zero tensors",
            path.display()
        )));
    }

    // Reject overlapping data_offsets ranges and enforce total copied bytes <= payload.len()
    // before allocating any tensor buffers.
    entries.sort_by_key(|e| (e.start, e.end));
    let mut prev_end = 0usize;
    let mut total_bytes = 0usize;
    for e in &entries {
        if e.start < prev_end {
            return Err(EvalError::Config(format!(
                "safetensors file `{}` has overlapping data_offsets at tensor `{}` ([{}, {}] overlaps previous end {prev_end})",
                path.display(),
                e.key,
                e.start,
                e.end
            )));
        }
        prev_end = e.end;
        total_bytes = total_bytes.checked_add(e.end - e.start).ok_or_else(|| {
            EvalError::Config("safetensors total tensor byte count overflow".into())
        })?;
    }
    if total_bytes > payload.len() {
        return Err(EvalError::Config(format!(
            "safetensors file `{}` total tensor bytes {total_bytes} exceed payload size {}",
            path.display(),
            payload.len()
        )));
    }

    let mut map = BTreeMap::new();
    for e in entries {
        map.insert(e.key, (payload[e.start..e.end].to_vec(), e.shape, e.dtype));
    }
    Ok(map)
}

fn parse_safetensors_dtype(key: &str, raw: &str) -> Result<DType> {
    match raw {
        "F32" => Ok(DType::F32),
        "BF16" => Ok(DType::Bf16),
        "F16" => Ok(DType::Fp16),
        "I8" => Ok(DType::I8),
        "U8" => Ok(DType::U8),
        "F8_E4M3" => Ok(DType::Fp8E4m3),
        "I32" => Ok(DType::I32),
        "I64" => Ok(DType::I64),
        other => Err(EvalError::Config(format!(
            "tensor `{key}` has unsupported safetensors dtype `{other}`"
        ))),
    }
}

fn strip_known_prefix(map: TensorMap, anchor_key: &str, prefixes: &[&str]) -> TensorMap {
    if map.contains_key(anchor_key) {
        return map;
    }
    let Some(matched) = prefixes
        .iter()
        .copied()
        .find(|p| map.contains_key(&format!("{p}{anchor_key}")))
    else {
        return map;
    };
    map.into_iter()
        .map(|(k, v)| {
            let stripped = k.strip_prefix(matched).unwrap_or(&k).to_owned();
            (stripped, v)
        })
        .collect()
}

fn infer_yunet_config(map: &TensorMap) -> YuNetConfig {
    let stage1_out = map
        .get("backbone.model1.conv2.conv1.weight")
        .or_else(|| map.get("backbone.model1.conv2.conv2.weight"))
        .or_else(|| map.get("backbone.model1.conv2.pointwise.weight"))
        .and_then(|(_, shape, _)| shape.as_slice().first().copied());
    let mut cfg = if stage1_out == Some(32) {
        YuNetConfig::yunet_s()
    } else {
        YuNetConfig::yunet_n()
    };
    let mut shared = 0usize;
    while map.contains_key(&format!(
        "bbox_head.multi_level_share_convs.0.{shared}.conv1.weight"
    )) {
        shared += 1;
    }
    if shared == 0
        && map
            .keys()
            .any(|k| k.starts_with("bbox_head.multi_level_share_convs."))
    {
        shared = 1;
    }
    cfg.shared_stacked_convs = shared;
    cfg
}

fn infer_arcface_config(map: &TensorMap) -> ArcFaceConfig {
    let stem_ch = map
        .get("conv1.weight")
        .and_then(|(_, shape, _)| shape.as_slice().first().copied())
        .unwrap_or(64);
    let has_se = map.keys().any(|k| k.contains(".se."));
    let has_layer3_29 = map.keys().any(|k| k.starts_with("layer3.29."));
    let has_layer3_13 = map.keys().any(|k| k.starts_with("layer3.13."));
    let has_layer3_1 = map.keys().any(|k| k.starts_with("layer3.1."));
    let mut cfg = if stem_ch == 8 && !has_layer3_1 {
        ArcFaceConfig::tiny()
    } else if has_layer3_29 {
        if has_se {
            ArcFaceConfig::ir_se100()
        } else {
            ArcFaceConfig::iresnet100()
        }
    } else if !has_layer3_13 && has_layer3_1 && !has_se {
        ArcFaceConfig::resnet18()
    } else if has_se {
        ArcFaceConfig::ir_se50()
    } else {
        ArcFaceConfig::ir_50()
    };

    if let Some((_, shape, _)) = map.get("conv1.weight")
        && shape.as_slice().len() == 4
    {
        cfg.stem_channels = shape.as_slice()[0];
    }
    for stage in 0..4 {
        let prefix = format!("layer{}.", stage + 1);
        let mut max_idx: Option<usize> = None;
        for key in map.keys() {
            if let Some(rest) = key.strip_prefix(&prefix)
                && let Some((idx_str, tail)) = rest.split_once('.')
                && tail == "conv1.weight"
                && let Ok(idx) = idx_str.parse::<usize>()
            {
                max_idx = Some(max_idx.map_or(idx, |prev| prev.max(idx)));
            }
        }
        if let Some(idx) = max_idx {
            cfg.stage_blocks[stage] = idx + 1;
        }
        if let Some((_, shape, _)) = map.get(&format!("{prefix}0.conv1.weight"))
            && shape.as_slice().len() == 4
        {
            cfg.stage_channels[stage] = shape.as_slice()[0];
        }
    }
    cfg.use_se = has_se;
    if has_se
        && let Some((_, shape, _)) = map.get("layer1.0.se.fc1.weight")
        && shape.as_slice().len() == 4
        && shape.as_slice()[0] > 0
    {
        cfg.se_reduction = (cfg.stage_channels[0] / shape.as_slice()[0]).max(1);
    }
    if let Some((_, shape, _)) = map.get("fc.weight")
        && shape.as_slice().len() == 2
        && cfg.stage_channels[3] > 0
    {
        let dims = shape.as_slice();
        cfg.embedding_dim = dims[0];
        let area = dims[1] / cfg.stage_channels[3];
        let side = area.isqrt();
        if side > 0 && side * side == area {
            cfg.input_size = side * 16;
        }
    }
    cfg
}

#[cfg(test)]
mod config_inference_tests {
    use super::*;

    fn map_from_manifest(manifest: &strassen::weights::WeightManifest) -> TensorMap {
        let mut map = TensorMap::new();
        for entry in &manifest.weights {
            map.insert(entry.key.clone(), (Vec::new(), entry.shape.clone(), entry.dtype));
        }
        map
    }

    #[test]
    fn infer_arcface_config_detects_iresnet100_and_se_variants() {
        let ir100 = ArcFaceConfig::iresnet100();
        let ir100_map = map_from_manifest(&ir100.canonical_manifest().unwrap());
        assert_eq!(infer_arcface_config(&ir100_map), ir100);

        let ir_se100 = ArcFaceConfig::ir_se100();
        let ir_se100_map = map_from_manifest(&ir_se100.canonical_manifest().unwrap());
        assert_eq!(infer_arcface_config(&ir_se100_map), ir_se100);

        let ir_se50 = ArcFaceConfig::ir_se50();
        let ir_se50_map = map_from_manifest(&ir_se50.canonical_manifest().unwrap());
        assert_eq!(infer_arcface_config(&ir_se50_map), ir_se50);

        let ir50 = ArcFaceConfig::ir_50();
        let ir50_map = map_from_manifest(&ir50.canonical_manifest().unwrap());
        assert_eq!(infer_arcface_config(&ir50_map), ir50);

        // Minimal key-only check for `layer3.29.` detection (without full manifest).
        let mut minimal = TensorMap::new();
        minimal.insert(
            "conv1.weight".to_owned(),
            (Vec::new(), DimVec::from_slice(&[64, 3, 3, 3]).unwrap(), DType::F32),
        );
        minimal.insert(
            "layer3.29.conv1.weight".to_owned(),
            (
                Vec::new(),
                DimVec::from_slice(&[256, 256, 3, 3]).unwrap(),
                DType::F32,
            ),
        );
        let inferred = infer_arcface_config(&minimal);
        assert_eq!(inferred.stage_blocks, [3, 13, 30, 3]);
        assert!(!inferred.use_se);

        minimal.insert(
            "layer1.0.se.fc1.weight".to_owned(),
            (Vec::new(), DimVec::from_slice(&[4, 64, 1, 1]).unwrap(), DType::F32),
        );
        let inferred_se = infer_arcface_config(&minimal);
        assert_eq!(inferred_se.stage_blocks, [3, 13, 30, 3]);
        assert!(inferred_se.use_se);
        assert_eq!(inferred_se.se_reduction, 16);
    }

    #[test]
    fn infer_yunet_config_detects_yunet_s_and_yunet_n() {
        let ys = YuNetConfig::yunet_s();
        let ys_map = map_from_manifest(&ys.canonical_manifest().unwrap());
        assert_eq!(infer_yunet_config(&ys_map), ys);

        let yn = YuNetConfig::yunet_n();
        let yn_map = map_from_manifest(&yn.canonical_manifest().unwrap());
        assert_eq!(infer_yunet_config(&yn_map), yn);
    }
}
