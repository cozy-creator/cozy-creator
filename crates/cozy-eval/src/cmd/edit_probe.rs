use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Args;
use strassen_media::{RgbImage, decode_image_file_rgb};

use cozy_eval::metrics::edit_probe::{
    BLUR_SHARPNESS_RATIO_THRESHOLD, COPY_PASTE_DELTA_E_THRESHOLD, COPY_PASTE_SSIM_THRESHOLD,
    EditProbeConfig, UNCHANGED_DELTA_E_THRESHOLD, render_edit_probe_markdown, run_edit_probe,
};
use cozy_eval::{EvalError, Result};

use super::write_with_parents;

#[derive(Debug, Args)]
pub(crate) struct EditProbeArgs {
    /// Primary source image path for edit-fidelity, alignment, unchanged-region, and sharpness checks.
    #[arg(long, value_name = "IMG_PATH")]
    source: Option<PathBuf>,
    /// Additional (or standalone) reference image path(s) checked for copy-paste and PSNR/SSIM/Lab ΔE.
    #[arg(long = "ref", value_name = "IMG_PATH")]
    refs: Vec<PathBuf>,
    /// Generated or edited candidate output image path.
    #[arg(long, value_name = "IMG_PATH")]
    output: PathBuf,
    /// Optional edit mask image (bright pixels >= 0.5 = edited region; dark < 0.5 = unchanged region).
    #[arg(long, value_name = "IMG_PATH")]
    mask: Option<PathBuf>,
    /// Optional output path for structured JSON `EditProbeReport`.
    #[arg(long, visible_alias = "out-json", value_name = "OUT_PATH")]
    json: Option<PathBuf>,
    /// Luminance SSIM threshold at or above which copy-paste is flagged (default `0.97`).
    #[arg(long, default_value_t = COPY_PASTE_SSIM_THRESHOLD)]
    copy_paste_ssim: f64,
    /// Mean CIE76 Lab ΔE threshold below which copy-paste is flagged (default `2.5`).
    #[arg(long, default_value_t = COPY_PASTE_DELTA_E_THRESHOLD)]
    copy_paste_delta_e: f64,
    /// CIE76 Lab ΔE threshold above which outside-mask pixels count as changed (default `5.0`).
    #[arg(long, default_value_t = UNCHANGED_DELTA_E_THRESHOLD)]
    unchanged_delta_e: f64,
    /// Laplacian variance ratio (`output / source`) below which blur is flagged (default `0.65`).
    #[arg(long, default_value_t = BLUR_SHARPNESS_RATIO_THRESHOLD)]
    blur_ratio: f64,
}

impl EditProbeArgs {
    pub(crate) fn run(self) -> Result<ExitCode> {
        let mut ref_paths: Vec<(String, PathBuf)> = Vec::new();
        if let Some(src) = self.source {
            let label = format!("source:{}", display_basename(&src));
            ref_paths.push((label, src));
        }
        for (idx, p) in self.refs.into_iter().enumerate() {
            let label = format!("ref{idx}:{}", display_basename(&p));
            ref_paths.push((label, p));
        }
        if ref_paths.is_empty() {
            return Err(EvalError::Config(
                "edit-probe requires --source <IMG_PATH> and/or at least one --ref <IMG_PATH>"
                    .into(),
            ));
        }

        let mut decoded_refs: Vec<(String, RgbImage)> = Vec::with_capacity(ref_paths.len());
        for (label, path) in &ref_paths {
            decoded_refs.push((label.clone(), load_rgb(path)?));
        }
        let output_img = load_rgb(&self.output)?;
        let mask_img = match self.mask.as_deref() {
            Some(p) => Some(load_rgb(p)?),
            None => None,
        };

        let cfg = EditProbeConfig {
            copy_paste_ssim_threshold: self.copy_paste_ssim,
            copy_paste_delta_e_threshold: self.copy_paste_delta_e,
            unchanged_delta_e_threshold: self.unchanged_delta_e,
            blur_sharpness_ratio_threshold: self.blur_ratio,
            ..EditProbeConfig::default()
        };

        let borrowed_refs: Vec<(&str, &RgbImage)> = decoded_refs
            .iter()
            .map(|(label, img)| (label.as_str(), img))
            .collect();
        let report = run_edit_probe(&borrowed_refs, &output_img, mask_img.as_ref(), &cfg)?;

        if let Some(ref json_path) = self.json {
            let pretty = serde_json::to_string_pretty(&report)? + "\n";
            write_with_parents(json_path, &pretty)?;
        }
        print!("{}", render_edit_probe_markdown(&report));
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

fn display_basename(path: &Path) -> String {
    path.file_name()
        .and_then(|n| n.to_str())
        .map(str::to_owned)
        .unwrap_or_else(|| path.display().to_string())
}
