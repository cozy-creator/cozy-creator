//! Lean native Strassen face-scoring core owned directly by `cozy-eval`.
//!
//! Decouples `cozy-eval`'s FaceID scorer from the unserved, unported `face-detailer` and
//! `face-swap` model crates while preserving bit-identical detection, alignment, embedding, and
//! bipartite matching behavior:
//! - [`YuNet`] / [`FaceDetector`]: OpenCV Zoo YuNet (`face_detection_yunet_2023mar`) face detector.
//! - [`warp_face_align`] / [`AlignTemplate`]: Closed-form FP64 5-point Umeyama similarity alignment.
//! - [`ArcFaceResNet`] / [`ArcFaceEmbedder`]: Native Strassen IResNet / IR-SE / ArcFace 512-D
//!   identity encoder.
//! - [`match_faces_with_embeddings`] / [`FaceEmbedder`]: Cosine similarity and optimal bipartite
//!   (Hungarian) multi-face matcher.

mod align;
mod arcface;
mod matcher;
mod yunet;

pub use align::{
    ARCFACE_112_TEMPLATE, AlignTemplate, AlignedFace, SimilarityTransform,
    estimate_similarity_transform, warp_affine_rgb_bilinear, warp_face_align,
};
pub use arcface::{
    ArcFaceConfig, ArcFaceEmbedder, ArcFaceResNet, arcface_forward, prelu_forward,
    preprocess_arcface_112, se_block_forward,
};
pub use matcher::{
    FaceEmbedder, FaceMatch, MatchReport, MatcherConfig, cosine_similarity,
    match_faces_with_embeddings,
};
pub use yunet::{
    DetectedFace, FaceDetector, InputColorOrder, YUNET_DIVISOR, YUNET_STRIDES, YuNet, YuNetConfig,
    YuNetLevelOutput, YuNetPreprocess, YuNetVariant, bbox_iou, decode_yunet_outputs, nms_faces,
    preprocess_yunet_input,
};

#[cfg(test)]
pub(crate) mod test_support {
    use std::sync::Arc;

    use strassen::WeightManifest;
    use strassen::author::{
        AuthorResult, CheckpointWeightStore, WeightMeta, WeightResolver, WeightSlot,
    };
    use strassen::exec::WeightEncoding;

    /// Answers every weight lookup as FP32, for recording a network manifest without a checkpoint.
    #[derive(Debug, Clone, Copy)]
    pub(crate) struct Fp32Probe;

    impl WeightResolver for Fp32Probe {
        fn resolve(&self, _slot: &str, _key: &str) -> AuthorResult<WeightMeta> {
            Ok(WeightMeta::new(4, WeightEncoding::F32))
        }
    }

    /// Deterministic synthetic FP32 weight values for offline CPU unit tests only.
    pub(crate) fn synthetic_weight(key: &str, shape: &[usize], seed: u64) -> Vec<f32> {
        let numel: usize = shape.iter().copied().product();
        if key.ends_with(".running_mean") {
            vec![0.0_f32; numel]
        } else if key.ends_with(".running_var") {
            vec![1.0_f32; numel]
        } else if key.contains("bn")
            || key.contains("features.")
            || key.ends_with(".downsample.1.weight")
            || key.ends_with(".downsample.1.bias")
        {
            if key.ends_with(".weight") {
                vec![1.0_f32; numel]
            } else {
                vec![0.0_f32; numel]
            }
        } else if key.contains("prelu") {
            vec![0.25_f32; numel]
        } else if key.ends_with(".bias") {
            vec![0.0_f32; numel]
        } else {
            let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
            for b in key.as_bytes() {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(u64::from(*b) + 1);
            }
            let fan_in = if shape.len() >= 2 {
                shape.iter().skip(1).copied().product::<usize>().max(1)
            } else {
                1
            };
            let scale = (2.0_f32 / (fan_in as f32)).sqrt().min(0.25);
            (0..numel)
                .map(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    let bits = (state >> 40) as u32;
                    let u = (bits as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                    u * scale
                })
                .collect()
        }
    }

    /// Build a `CheckpointWeightStore` of deterministic synthetic weights for `manifest`.
    pub(crate) fn synthetic_store(
        manifest: &WeightManifest,
        seed: u64,
    ) -> AuthorResult<Arc<CheckpointWeightStore>> {
        let store = CheckpointWeightStore::new();
        for w in &manifest.weights {
            let shape = w.shape.to_vec();
            let values = synthetic_weight(&w.key, &shape, seed);
            store.insert_f32(WeightSlot::DEFAULT, w.key.clone(), shape, &values)?;
        }
        Ok(Arc::new(store))
    }
}
