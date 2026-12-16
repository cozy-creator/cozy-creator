use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Args;
use strassen_media::{RgbImage, decode_image_file_rgb};

use cozy_eval::metrics::clip::NativeClipScorer;
use cozy_eval::metrics::dinov2::NativeDinov2Scorer;
use cozy_eval::metrics::fid::{
    DEFAULT_KID_NUM_SUBSETS, DEFAULT_KID_SUBSET_SIZE, DistributionReport,
};
use cozy_eval::report::render_distribution_markdown;
use cozy_eval::{EvalError, Result};

use super::{default_strassen_engine, write_with_parents};

#[derive(Debug, Args)]
pub(crate) struct DistributionArgs {
    /// Directory of real / reference images.
    #[arg(long)]
    real_dir: PathBuf,
    /// Directory of generated / candidate images.
    #[arg(long)]
    gen_dir: PathBuf,
    /// Path to native Strassen DINOv2 `.safetensors` weights (computes DINOv2-FID & DINOv2-KID).
    #[arg(long)]
    dinov2_weights: Option<PathBuf>,
    /// Path to native Strassen CLIP vision `.safetensors` weights (computes CLIP-FID & CLIP-KID).
    #[arg(long)]
    clip_weights: Option<PathBuf>,
    /// Number of deterministic random subsets for KID estimation.
    #[arg(long, default_value_t = DEFAULT_KID_NUM_SUBSETS)]
    num_subsets: usize,
    /// Subset size per KID draw (clamped to `min(n_real, n_gen)`).
    #[arg(long, default_value_t = DEFAULT_KID_SUBSET_SIZE)]
    subset_size: usize,
    /// Optional output path for structured JSON `DistributionReport`.
    #[arg(long)]
    out: Option<PathBuf>,
}

impl DistributionArgs {
    pub(crate) fn run(self) -> Result<ExitCode> {
        if self.dinov2_weights.is_some() && self.clip_weights.is_some() {
            return Err(EvalError::Config(
                "specify either --dinov2-weights or --clip-weights, not both".into(),
            ));
        }
        if self.dinov2_weights.is_none() && self.clip_weights.is_none() {
            return Err(EvalError::Config(
                "distribution requires either --dinov2-weights or --clip-weights".into(),
            ));
        }
        if self.num_subsets == 0 {
            return Err(EvalError::Config("--num-subsets must be >= 1".into()));
        }
        if self.subset_size < 2 {
            return Err(EvalError::Config(format!(
                "--subset-size must be >= 2, got {}",
                self.subset_size
            )));
        }

        let real_paths = collect_sorted_image_paths(&self.real_dir)?;
        let gen_paths = collect_sorted_image_paths(&self.gen_dir)?;
        if real_paths.len() < 2 {
            return Err(EvalError::Config(format!(
                "--real-dir `{}` must contain at least 2 images, found {}",
                self.real_dir.display(),
                real_paths.len()
            )));
        }
        if gen_paths.len() < 2 {
            return Err(EvalError::Config(format!(
                "--gen-dir `{}` must contain at least 2 images, found {}",
                self.gen_dir.display(),
                gen_paths.len()
            )));
        }

        let load_rgb = |p: &Path| -> Result<RgbImage> {
            let (w, h, data) = decode_image_file_rgb(p)?;
            Ok(RgbImage::new(w as usize, h as usize, data)?)
        };

        let engine = default_strassen_engine();
        let report = if let Some(ref weights) = self.dinov2_weights {
            let scorer = NativeDinov2Scorer::from_safetensors_file(weights, engine)?;
            let ctx = scorer.new_step_ctx()?;
            let real_feats = extract_all(&real_paths, &load_rgb, |img| {
                scorer.extract_features_with_ctx(&ctx, img)
            })?;
            let gen_feats = extract_all(&gen_paths, &load_rgb, |img| {
                scorer.extract_features_with_ctx(&ctx, img)
            })?;
            DistributionReport::from_features_f32(
                scorer.backend_label(),
                &real_feats,
                &gen_feats,
                self.num_subsets,
                self.subset_size,
            )?
        } else if let Some(ref weights) = self.clip_weights {
            let scorer = NativeClipScorer::from_safetensors_files(weights, None, None, engine)?;
            let real_feats = extract_all(&real_paths, &load_rgb, |img| {
                scorer.extract_image_features(img)
            })?;
            let gen_feats = extract_all(&gen_paths, &load_rgb, |img| {
                scorer.extract_image_features(img)
            })?;
            DistributionReport::from_features(
                scorer.backend_label(),
                &real_feats,
                &gen_feats,
                self.num_subsets,
                self.subset_size,
            )?
        } else {
            unreachable!("validated above")
        };

        if let Some(ref out_path) = self.out {
            let pretty = serde_json::to_string_pretty(&report)? + "\n";
            write_with_parents(out_path, &pretty)?;
        }
        print!("{}", render_distribution_markdown(&report));
        Ok(ExitCode::SUCCESS)
    }
}

fn extract_all<T>(
    paths: &[PathBuf],
    load: &impl Fn(&Path) -> Result<RgbImage>,
    mut extract: impl FnMut(&RgbImage) -> Result<T>,
) -> Result<Vec<T>> {
    let mut feats = Vec::with_capacity(paths.len());
    for p in paths {
        let img = load(p)?;
        feats.push(extract(&img)?);
    }
    Ok(feats)
}

fn is_supported_image_path(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    if name.starts_with('.') || name.ends_with(".filmstrip.png") {
        return false;
    }
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "png" | "jpg" | "jpeg" | "webp" | "bmp" | "tif" | "tiff"
    )
}

fn collect_sorted_image_paths(dir: &Path) -> Result<Vec<PathBuf>> {
    if !dir.is_dir() {
        return Err(EvalError::Config(format!(
            "image directory `{}` does not exist or is not a directory",
            dir.display()
        )));
    }
    let mut stack = vec![dir.to_path_buf()];
    let mut images = Vec::new();
    while let Some(cur) = stack.pop() {
        let mut entries: Vec<PathBuf> = fs::read_dir(&cur)?
            .filter_map(|e| e.ok().map(|de| de.path()))
            .collect();
        entries.sort();
        for p in entries {
            let Ok(meta) = fs::symlink_metadata(&p) else {
                continue;
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_dir() {
                let is_hidden = p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with('.'));
                if !is_hidden {
                    stack.push(p);
                }
            } else if meta.is_file() && is_supported_image_path(&p) {
                images.push(p);
            }
        }
    }
    images.sort();
    Ok(images)
}
