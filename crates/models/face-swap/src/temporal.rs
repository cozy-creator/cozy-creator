//! Video temporal face tracker with IoU + embedding association, EMA 5-point landmark smoothing,
//! and identity locking across brief occlusions / head turns.

use face_detailer::{
    DetectedFace, MatcherConfig, bbox_iou, cosine_similarity, match_faces_with_embeddings,
};
use serde::{Deserialize, Serialize};

use crate::embedder::{MultiRefIdentity, l2_normalize_vec};
use crate::{FaceSwapError, Result};

/// Configuration for [`TemporalFaceTracker`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TemporalTrackerConfig {
    /// Exponential moving average smoothing factor for 5-point landmarks in `(0.0, 1.0]`
    /// (default `0.65`: `smoothed = alpha * raw + (1 - alpha) * prev`). Lower values reduce
    /// frame-to-frame warp jitter more strongly.
    pub alpha_landmarks: f32,
    /// EMA smoothing factor for bounding boxes in `(0.0, 1.0]` (default `0.70`).
    pub alpha_bbox: f32,
    /// Slow EMA update factor for tracked identity appearance embeddings in `(0.0, 1.0]`
    /// (default `0.25`).
    pub alpha_embedding: f32,
    /// Weight of bounding-box IoU in frame-to-frame track association (default `0.45`).
    pub iou_weight: f32,
    /// Weight of embedding cosine similarity in frame-to-frame track association (default `0.55`).
    pub embedding_weight: f32,
    /// Minimum combined association score to link a detection to an active track (default `0.30`).
    pub min_association_score: f32,
    /// Maximum consecutive occluded/missed frames a track survives while retaining its locked
    /// reference identity (default `12`).
    pub max_missed_frames: usize,
    /// Minimum embedding cosine similarity allowing an occluded track (`missed_frames > 0`) to
    /// re-acquire cleanly even if the face shifted position during occlusion (default `0.45`).
    pub relock_min_embedding_similarity: f32,
}

impl Default for TemporalTrackerConfig {
    fn default() -> Self {
        Self {
            alpha_landmarks: 0.65,
            alpha_bbox: 0.70,
            alpha_embedding: 0.25,
            iou_weight: 0.45,
            embedding_weight: 0.55,
            min_association_score: 0.30,
            max_missed_frames: 12,
            relock_min_embedding_similarity: 0.45,
        }
    }
}

impl TemporalTrackerConfig {
    pub fn validate(&self) -> Result<()> {
        for (name, v) in [
            ("alpha_landmarks", self.alpha_landmarks),
            ("alpha_bbox", self.alpha_bbox),
            ("alpha_embedding", self.alpha_embedding),
        ] {
            if !v.is_finite() || v <= 0.0 || v > 1.0 {
                return Err(FaceSwapError::Config(format!(
                    "TemporalTrackerConfig {name} must be finite in (0.0, 1.0], got {v}"
                )));
            }
        }
        if !self.iou_weight.is_finite()
            || self.iou_weight < 0.0
            || !self.embedding_weight.is_finite()
            || self.embedding_weight < 0.0
            || (self.iou_weight + self.embedding_weight) <= 0.0
        {
            return Err(FaceSwapError::Config(
                "TemporalTrackerConfig iou_weight and embedding_weight must be non-negative with positive sum"
                    .into(),
            ));
        }
        if !self.min_association_score.is_finite() || !(0.0..=2.0).contains(&self.min_association_score)
        {
            return Err(FaceSwapError::Config(format!(
                "TemporalTrackerConfig min_association_score invalid: {}",
                self.min_association_score
            )));
        }
        if !self.relock_min_embedding_similarity.is_finite()
            || !(-1.0..=1.0).contains(&self.relock_min_embedding_similarity)
        {
            return Err(FaceSwapError::Config(format!(
                "TemporalTrackerConfig relock_min_embedding_similarity must be in [-1.0, 1.0], got {}",
                self.relock_min_embedding_similarity
            )));
        }
        Ok(())
    }
}

/// Persistent state of a single tracked person across video frames.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FaceTrack {
    /// Monotonically increasing unique track identifier.
    pub track_id: u64,
    /// Latest EMA-smoothed face bounding box and 5-point landmarks.
    pub smoothed_face: DetectedFace,
    /// Unit-normalized EMA appearance embedding for this tracked person.
    pub embedding: Vec<f32>,
    /// Locked source reference identity index (`None` if this person is an unmatched bystander).
    pub locked_ref_index: Option<usize>,
    /// Cosine similarity recorded when locking to `locked_ref_index`.
    pub locked_ref_similarity: f32,
    /// Consecutive frames in which this track had no matched detection (occlusion counter).
    pub missed_frames: usize,
    /// Total number of frames in which this track has been observed.
    pub age_frames: usize,
    /// Last frame index where this track was observed.
    pub last_seen_frame: usize,
}

/// Per-detection tracking output for a single video frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackedDetection {
    /// Persistent track ID assigned to this detection.
    pub track_id: u64,
    /// Index into the current frame's `detections` slice.
    pub detection_index: usize,
    /// Raw detector output for this frame.
    pub raw_face: DetectedFace,
    /// EMA-smoothed bounding box and 5-point landmarks to use for jitter-free alignment.
    pub smoothed_face: DetectedFace,
    /// Locked source reference identity index (`None` for unmatched bystanders).
    pub locked_ref_index: Option<usize>,
    /// Similarity score associated with `locked_ref_index`.
    pub locked_ref_similarity: f32,
    /// `true` when this track was re-acquired immediately after one or more occluded frames.
    pub reacquired_after_occlusion: bool,
}

/// Video temporal face tracker combining optimal IoU + embedding track association, EMA 5-point
/// landmark smoothing, and persistent identity locking across occlusions.
#[derive(Debug, Clone)]
pub struct TemporalFaceTracker {
    config: TemporalTrackerConfig,
    tracks: Vec<FaceTrack>,
    next_track_id: u64,
    frame_counter: usize,
}

impl TemporalFaceTracker {
    /// Construct a new [`TemporalFaceTracker`].
    pub fn new(config: TemporalTrackerConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            tracks: Vec::new(),
            next_track_id: 1,
            frame_counter: 0,
        })
    }

    /// Reset all active tracks and frame counters (e.g., on a video shot cut).
    pub fn reset(&mut self) {
        self.tracks.clear();
        self.next_track_id = 1;
        self.frame_counter = 0;
    }

    /// Inspect all currently live tracks (including tracks temporarily surviving an occlusion).
    pub fn active_tracks(&self) -> &[FaceTrack] {
        &self.tracks
    }

    /// Advance the tracker by one video frame.
    ///
    /// Associates `detections` (with matching `embeddings`) against existing tracks via optimal
    /// Hungarian matching on `iou_weight * IoU + embedding_weight * cosine_sim`, applies EMA
    /// smoothing to landmarks/bboxes, retains occluded tracks up to `max_missed_frames`, and
    /// locks newly appearing tracks to available `reference_identities`.
    pub fn update(
        &mut self,
        detections: &[DetectedFace],
        embeddings: &[Vec<f32>],
        reference_identities: &[MultiRefIdentity],
        matcher_cfg: &MatcherConfig,
    ) -> Result<Vec<TrackedDetection>> {
        matcher_cfg.validate()?;
        if detections.len() != embeddings.len() {
            return Err(FaceSwapError::Config(format!(
                "TemporalFaceTracker detections len ({}) != embeddings len ({})",
                detections.len(),
                embeddings.len()
            )));
        }
        // Validate all detection geometry & embeddings up front before mutating tracker state.
        for (di, det) in detections.iter().enumerate() {
            if !det.score.is_finite() {
                return Err(FaceSwapError::Geometry(format!(
                    "TemporalFaceTracker detection[{di}] has non-finite score: {}",
                    det.score
                )));
            }
            for &coord in &det.bbox {
                if !coord.is_finite() {
                    return Err(FaceSwapError::Geometry(format!(
                        "TemporalFaceTracker detection[{di}] bbox contains non-finite coordinate: {:?}",
                        det.bbox
                    )));
                }
            }
            for (li, lm) in det.landmarks.iter().enumerate() {
                if !lm[0].is_finite() || !lm[1].is_finite() {
                    return Err(FaceSwapError::Geometry(format!(
                        "TemporalFaceTracker detection[{di}] landmark[{li}] contains non-finite coordinate: {lm:?}"
                    )));
                }
            }
        }
        let mut unit_embs = Vec::with_capacity(embeddings.len());
        for e in embeddings {
            unit_embs.push(l2_normalize_vec(e)?);
        }

        let current_frame = self.frame_counter;
        self.frame_counter += 1;

        let n_tracks = self.tracks.len();
        let n_dets = detections.len();

        let mut matched_track = vec![false; n_tracks];
        let mut matched_det = vec![false; n_dets];
        let mut track_det_pairs: Vec<(usize, usize)> = Vec::new();

        if n_tracks > 0 && n_dets > 0 {
            let mut rewards = vec![vec![0.0_f64; n_dets]; n_tracks];
            let mut max_reward = 0.0_f64;

            for (ti, tr) in self.tracks.iter().enumerate() {
                for (di, det) in detections.iter().enumerate() {
                    let iou = bbox_iou(tr.smoothed_face.bbox, det.bbox);
                    let sim = cosine_similarity(&tr.embedding, &unit_embs[di])?;
                    let combined = self.config.iou_weight * iou
                        + self.config.embedding_weight * sim.max(0.0);

                    let allowed = if tr.missed_frames == 0 {
                        combined >= self.config.min_association_score
                    } else {
                        combined >= self.config.min_association_score
                            || sim >= self.config.relock_min_embedding_similarity
                    };

                    if allowed {
                        let eff = if tr.missed_frames > 0 {
                            f64::from(combined).max(f64::from(sim) * 0.9)
                        } else {
                            f64::from(combined)
                        }
                        .max(1e-6);
                        rewards[ti][di] = eff;
                        if eff > max_reward {
                            max_reward = eff;
                        }
                    }
                }
            }

            if max_reward > 0.0 {
                let k = n_tracks.max(n_dets);
                let mut cost = vec![vec![max_reward; k]; k];
                for ti in 0..n_tracks {
                    for di in 0..n_dets {
                        cost[ti][di] = (max_reward - rewards[ti][di]).max(0.0);
                    }
                }
                let assign = hungarian_min_cost(&cost);
                for (ti, &di) in assign.iter().enumerate().take(n_tracks) {
                    if di < n_dets && rewards[ti][di] > 0.0 {
                        matched_track[ti] = true;
                        matched_det[di] = true;
                        track_det_pairs.push((ti, di));
                    }
                }
            }
        }

        // 1) Update matched tracks with EMA smoothing.
        let mut results: Vec<TrackedDetection> = Vec::with_capacity(n_dets);
        for (ti, di) in track_det_pairs {
            let det = &detections[di];
            let tr = &mut self.tracks[ti];
            let reacquired = tr.missed_frames > 0;
            tr.missed_frames = 0;
            tr.age_frames += 1;
            tr.last_seen_frame = current_frame;
            tr.smoothed_face = ema_detected_face(
                &tr.smoothed_face,
                det,
                self.config.alpha_bbox,
                self.config.alpha_landmarks,
            );
            tr.embedding = ema_embedding(&tr.embedding, &unit_embs[di], self.config.alpha_embedding)?;
            results.push(TrackedDetection {
                track_id: tr.track_id,
                detection_index: di,
                raw_face: det.clone(),
                smoothed_face: tr.smoothed_face.clone(),
                locked_ref_index: tr.locked_ref_index,
                locked_ref_similarity: tr.locked_ref_similarity,
                reacquired_after_occlusion: reacquired,
            });
        }

        // 2) Increment missed_frames for occluded tracks and prune expired ones.
        let mut surviving_tracks = Vec::with_capacity(self.tracks.len() + n_dets);
        for (ti, mut tr) in self.tracks.drain(..).enumerate() {
            if !matched_track[ti] {
                tr.missed_frames += 1;
                if tr.missed_frames <= self.config.max_missed_frames {
                    surviving_tracks.push(tr);
                }
            } else {
                surviving_tracks.push(tr);
            }
        }
        self.tracks = surviving_tracks;

        // 3) Spawn new tracks for unmatched detections.
        let new_track_start = self.tracks.len();
        let mut new_det_indices = Vec::new();
        for di in 0..n_dets {
            if matched_det[di] {
                continue;
            }
            let track_id = self.next_track_id;
            self.next_track_id += 1;
            let tr = FaceTrack {
                track_id,
                smoothed_face: detections[di].clone(),
                embedding: unit_embs[di].clone(),
                locked_ref_index: None,
                locked_ref_similarity: 0.0,
                missed_frames: 0,
                age_frames: 1,
                last_seen_frame: current_frame,
            };
            self.tracks.push(tr);
            new_det_indices.push((di, track_id));
        }

        // 4) Assign unlocked tracks (seen on this frame) to currently unused reference identities.
        if !reference_identities.is_empty() {
            let mut ref_in_use = vec![false; reference_identities.len()];
            for tr in &self.tracks {
                if let Some(ri) = tr.locked_ref_index
                    && ri < ref_in_use.len()
                {
                    ref_in_use[ri] = true;
                }
            }

            let available_refs: Vec<usize> = (0..reference_identities.len())
                .filter(|&ri| !ref_in_use[ri])
                .collect();
            let unlocked_seen_tracks: Vec<usize> = self
                .tracks
                .iter()
                .enumerate()
                .filter_map(|(idx, tr)| {
                    (tr.last_seen_frame == current_frame && tr.locked_ref_index.is_none())
                        .then_some(idx)
                })
                .collect();

            if !available_refs.is_empty() && !unlocked_seen_tracks.is_empty() {
                let ref_embs: Vec<Vec<f32>> = available_refs
                    .iter()
                    .map(|&ri| reference_identities[ri].embedding.clone())
                    .collect();
                let tr_embs: Vec<Vec<f32>> = unlocked_seen_tracks
                    .iter()
                    .map(|&ti| self.tracks[ti].embedding.clone())
                    .collect();

                let report = match_faces_with_embeddings(
                    &ref_embs,
                    &tr_embs,
                    None,
                    None,
                    matcher_cfg,
                )?;
                for m in report.matches {
                    let real_ref_idx = available_refs[m.ref_index];
                    let real_tr_idx = unlocked_seen_tracks[m.target_index];
                    self.tracks[real_tr_idx].locked_ref_index = Some(real_ref_idx);
                    self.tracks[real_tr_idx].locked_ref_similarity = m.similarity;
                }
            }
        }

        // 5) Append TrackedDetections for newly spawned tracks and sync any newly locked refs.
        for (di, track_id) in new_det_indices {
            if let Some(tr) = self.tracks[new_track_start..]
                .iter()
                .find(|t| t.track_id == track_id)
            {
                results.push(TrackedDetection {
                    track_id,
                    detection_index: di,
                    raw_face: detections[di].clone(),
                    smoothed_face: tr.smoothed_face.clone(),
                    locked_ref_index: tr.locked_ref_index,
                    locked_ref_similarity: tr.locked_ref_similarity,
                    reacquired_after_occlusion: false,
                });
            }
        }

        // Sync any previously unlocked existing track that just locked on this frame.
        for res in &mut results {
            if res.locked_ref_index.is_none()
                && let Some(tr) = self.tracks.iter().find(|t| t.track_id == res.track_id)
            {
                res.locked_ref_index = tr.locked_ref_index;
                res.locked_ref_similarity = tr.locked_ref_similarity;
            }
        }

        results.sort_by_key(|r| r.detection_index);
        Ok(results)
    }
}

fn ema_detected_face(
    prev: &DetectedFace,
    curr: &DetectedFace,
    alpha_bbox: f32,
    alpha_landmarks: f32,
) -> DetectedFace {
    let inv_b = 1.0 - alpha_bbox;
    let inv_l = 1.0 - alpha_landmarks;
    let bbox = [
        alpha_bbox * curr.bbox[0] + inv_b * prev.bbox[0],
        alpha_bbox * curr.bbox[1] + inv_b * prev.bbox[1],
        alpha_bbox * curr.bbox[2] + inv_b * prev.bbox[2],
        alpha_bbox * curr.bbox[3] + inv_b * prev.bbox[3],
    ];
    let mut landmarks = [[0.0_f32; 2]; 5];
    for (i, lm) in landmarks.iter_mut().enumerate() {
        *lm = [
            alpha_landmarks * curr.landmarks[i][0] + inv_l * prev.landmarks[i][0],
            alpha_landmarks * curr.landmarks[i][1] + inv_l * prev.landmarks[i][1],
        ];
    }
    DetectedFace {
        bbox,
        score: curr.score,
        landmarks,
    }
}

fn ema_embedding(prev: &[f32], curr: &[f32], alpha: f32) -> Result<Vec<f32>> {
    if prev.len() != curr.len() {
        return Err(FaceSwapError::Config(format!(
            "temporal embedding dim mismatch: {} != {}",
            prev.len(),
            curr.len()
        )));
    }
    let inv = 1.0 - alpha;
    let blended: Vec<f32> = prev
        .iter()
        .zip(curr)
        .map(|(&p, &c)| alpha * c + inv * p)
        .collect();
    l2_normalize_vec(&blended)
}

/// Exact `O(n^3)` Hungarian minimum-cost square assignment for track-to-detection association.
fn hungarian_min_cost(cost: &[Vec<f64>]) -> Vec<usize> {
    let n = cost.len();
    if n == 0 {
        return Vec::new();
    }
    let mut u = vec![0.0_f64; n + 1];
    let mut v = vec![0.0_f64; n + 1];
    let mut p = vec![0usize; n + 1];
    let mut way = vec![0usize; n + 1];

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![f64::INFINITY; n + 1];
        let mut used = vec![false; n + 1];

        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;

            for j in 1..=n {
                if !used[j] {
                    let cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }

            for j in 0..=n {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }

            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }

        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut row_to_col = vec![0usize; n];
    for j in 1..=n {
        if p[j] != 0 {
            row_to_col[p[j] - 1] = j - 1;
        }
    }
    row_to_col
}
