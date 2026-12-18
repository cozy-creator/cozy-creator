use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Args;
use strassen_media::{RgbImage, decode_image_file_rgb};

use cozy_eval::metrics::edit_probe::{
    COPY_PASTE_DELTA_E_THRESHOLD, COPY_PASTE_SSIM_THRESHOLD, EditProbeConfig,
};
use cozy_eval::metrics::face_id::{NativeFaceIdScorer, discover_face_id_weights};
use cozy_eval::metrics::identity_probe::{
    DEFAULT_IDENTITY_THRESHOLDS, IdentityEmbeddingBundle, render_identity_probe_markdown,
    score_identity_embedding_bundle, score_identity_images, score_identity_video,
};
use cozy_eval::metrics::video::VIDEO_IDENTITY_PROTOCOL_FRAMES;
use cozy_eval::{EvalError, Result};

use super::{default_strassen_engine, load_optional_face_id_scorer, write_with_parents};

#[derive(Debug, Args)]
pub(crate) struct IdentityProbeArgs {
    /// Reference image path(s) of the target person used to form the identity anchor.
    #[arg(long = "ref", value_name = "IMG_PATH")]
    refs: Vec<PathBuf>,
    /// Held-out photo(s) of the same person NOT supplied to the generator (WithAnyone protocol).
    #[arg(long = "held-out", value_name = "IMG_PATH")]
    held_out: Vec<PathBuf>,
    /// Generated candidate image path(s) to score against the identity anchor.
    #[arg(long, value_name = "IMG_PATH", conflicts_with_all = ["video", "embeddings_json"])]
    output: Vec<PathBuf>,
    /// Generated video clip to score using the 16-frame ConsisID + motion-amplitude protocol.
    #[arg(long, value_name = "VIDEO_PATH", conflicts_with_all = ["output", "embeddings_json"])]
    video: Option<PathBuf>,
    /// Number of evenly spaced keyframes sampled for `--video` (default `16`, clamped `1..=32`).
    #[arg(long, default_value_t = VIDEO_IDENTITY_PROTOCOL_FRAMES)]
    video_frames: usize,
    /// Precomputed JSON embedding bundle (ArcFace + optional AdaFace embeddings) for offline scoring.
    #[arg(long, value_name = "JSON_PATH", conflicts_with_all = ["output", "video"])]
    embeddings_json: Option<PathBuf>,
    /// Path to native Strassen YuNet face detector `.safetensors` weights.
    #[arg(long, value_name = "PATH")]
    yunet_model: Option<PathBuf>,
    /// Path to native Strassen ArcFace embedder `.safetensors` weights.
    #[arg(long, value_name = "PATH")]
    arcface_model: Option<PathBuf>,
    /// Optional path to native Strassen AdaFace IR-ResNet embedder `.safetensors` weights.
    #[arg(long, value_name = "PATH")]
    adaface_model: Option<PathBuf>,
    /// Directory containing `yunet*.safetensors` and `arcface*.safetensors` for auto-discovery.
    #[arg(long, value_name = "DIR")]
    face_id_dir: Option<PathBuf>,
    /// Comma-separated cosine similarity thresholds for the match-rate curve (default `0.4,0.5,0.6,0.7,0.8`).
    #[arg(long, default_value = "0.4,0.5,0.6,0.7,0.8")]
    thresholds: String,
    /// Luminance SSIM threshold at or above which copy-paste is flagged (default `0.97`).
    #[arg(long, default_value_t = COPY_PASTE_SSIM_THRESHOLD)]
    copy_paste_ssim: f64,
    /// Mean CIE76 Lab ΔE threshold below which copy-paste is flagged (default `2.5`).
    #[arg(long, default_value_t = COPY_PASTE_DELTA_E_THRESHOLD)]
    copy_paste_delta_e: f64,
    /// Optional output path for structured JSON `IdentityProbeReport`.
    #[arg(long, visible_alias = "out-json", value_name = "OUT_PATH")]
    json: Option<PathBuf>,
}

impl IdentityProbeArgs {
    pub(crate) fn run(self) -> Result<ExitCode> {
        let thresholds = parse_thresholds(&self.thresholds)?;
        let edit_cfg = EditProbeConfig {
            copy_paste_ssim_threshold: self.copy_paste_ssim,
            copy_paste_delta_e_threshold: self.copy_paste_delta_e,
            ..EditProbeConfig::default()
        };

        let report = if let Some(ref bundle_path) = self.embeddings_json {
            let raw = fs::read_to_string(bundle_path)?;
            let bundle: IdentityEmbeddingBundle = serde_json::from_str(&raw)?;
            score_identity_embedding_bundle(&bundle, &thresholds, &edit_cfg)?
        } else {
            if self.refs.is_empty() {
                return Err(EvalError::Config(
                    "identity-probe requires --ref <IMG_PATH> (or --embeddings-json <JSON_PATH>)"
                        .into(),
                ));
            }
            if self.output.is_empty() && self.video.is_none() {
                return Err(EvalError::Config(
                    "identity-probe requires at least one --output <IMG_PATH> or --video <VIDEO_PATH>"
                        .into(),
                ));
            }

            let mut shared_engine = None;
            let scorer = load_optional_face_id_scorer(
                self.yunet_model.as_deref(),
                self.arcface_model.as_deref(),
                self.face_id_dir.as_deref(),
                &mut shared_engine,
            )?
            .ok_or_else(|| {
                EvalError::Config(
                    "image/video identity-probe requires --face-id-dir <DIR> or both --yunet-model and --arcface-model (or use --embeddings-json for offline embedding scoring)"
                        .into(),
                )
            })?;

            let adaface_scorer = match self.adaface_model.as_deref() {
                Some(ada_path) => {
                    let yunet_path = match self.yunet_model.as_deref() {
                        Some(p) => p.to_path_buf(),
                        None => match self.face_id_dir.as_deref() {
                            Some(dir) => discover_face_id_weights(dir)?.0,
                            None => {
                                return Err(EvalError::Config(
                                    "--adaface-model requires --yunet-model or --face-id-dir"
                                        .into(),
                                ));
                            }
                        },
                    };
                    let engine = shared_engine
                        .get_or_insert_with(default_strassen_engine)
                        .clone();
                    Some(NativeFaceIdScorer::from_safetensors_files(
                        &yunet_path,
                        ada_path,
                        engine,
                    )?)
                }
                None => None,
            };

            let ref_imgs = load_rgb_list(&self.refs)?;
            let held_out_imgs = load_rgb_list(&self.held_out)?;

            if let Some(ref video_path) = self.video {
                if !video_path.is_file() {
                    return Err(EvalError::Config(format!(
                        "video file does not exist: {}",
                        video_path.display()
                    )));
                }
                score_identity_video(
                    &ref_imgs,
                    &held_out_imgs,
                    video_path,
                    self.video_frames,
                    &scorer,
                    adaface_scorer.as_ref(),
                    &thresholds,
                    &edit_cfg,
                )?
            } else {
                let mut decoded_outputs: Vec<(String, RgbImage)> =
                    Vec::with_capacity(self.output.len());
                for p in &self.output {
                    let label = p
                        .file_name()
                        .and_then(|n| n.to_str())
                        .map(str::to_owned)
                        .unwrap_or_else(|| p.display().to_string());
                    decoded_outputs.push((label, load_rgb(p)?));
                }
                let borrowed: Vec<(String, &RgbImage)> = decoded_outputs
                    .iter()
                    .map(|(label, img)| (label.clone(), img))
                    .collect();
                score_identity_images(
                    &ref_imgs,
                    &held_out_imgs,
                    &borrowed,
                    &scorer,
                    adaface_scorer.as_ref(),
                    &thresholds,
                    &edit_cfg,
                )?
            }
        };

        if let Some(ref json_path) = self.json {
            let pretty = serde_json::to_string_pretty(&report)? + "\n";
            write_with_parents(json_path, &pretty)?;
        }
        print!("{}", render_identity_probe_markdown(&report));
        Ok(ExitCode::SUCCESS)
    }
}

fn load_rgb(path: &Path) -> Result<RgbImage> {
    if !path.is_file() {
        return Err(EvalError::Config(format!(
            "image file does not exist: {}",
            path.display()
        )));
    }
    let (w, h, data) = decode_image_file_rgb(path)?;
    Ok(RgbImage::new(w as usize, h as usize, data)?)
}

fn load_rgb_list(paths: &[PathBuf]) -> Result<Vec<RgbImage>> {
    let mut out = Vec::with_capacity(paths.len());
    for p in paths {
        out.push(load_rgb(p)?);
    }
    Ok(out)
}

fn parse_thresholds(csv: &str) -> Result<Vec<f64>> {
    let mut out = Vec::new();
    for part in csv.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let val: f64 = part.parse().map_err(|e| {
            EvalError::Config(format!("invalid threshold `{part}` in --thresholds: {e}"))
        })?;
        if !val.is_finite() || !(-1.0..=1.0).contains(&val) {
            return Err(EvalError::Config(format!(
                "threshold `{val}` out of cosine range [-1.0, 1.0]"
            )));
        }
        out.push(val);
    }
    if out.is_empty() {
        Ok(DEFAULT_IDENTITY_THRESHOLDS.to_vec())
    } else {
        Ok(out)
    }
}
