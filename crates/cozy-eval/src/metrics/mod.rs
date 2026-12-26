//! Built-in pure-Rust evaluation metrics.

pub mod clip;
pub mod dinov2;
pub mod edit_probe;
pub mod face_id;
pub mod face_models;
pub mod similarity;
pub mod ssim;
pub mod video;
pub(crate) mod vit;
pub mod vlm_judge;

/// Versions of the zero-weight CPU metrics, stamped into every report's protocol: two reports whose
/// versions differ are not compared as equals.
pub const CPU_METRIC_IMPLS: [(&str, &str); 3] = [
    ("color_histogram", "cozy-eval/color-histogram@1"),
    ("image_signal", "cozy-eval/image-signal@1"),
    ("ssim_parity", "cozy-eval/ssim-parity@2"),
];
