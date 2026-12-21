//! Dataset requirements for spatially registered edits. No mask becomes a model input.
use crate::manifest::{EvalItem, EvalTrack};
use crate::metrics::edit_probe::{cie76_delta_e, srgb_u8_to_cie_lab};
use crate::validity::FailureFlag;
use crate::{EvalError, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;
use strassen_media::RgbImage;

/// A white editable region on black, on the original reference's pixel grid.
/// Tolerances belong to the task. Counts are exact, with no fraction rounding.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EditMask {
    pub path: String,
    pub sha256: String,
    pub delta_e_threshold: u8,
    pub min_changed_inside: u64,
    pub max_changed_outside: u64,
}

fn invalid(message: &str) -> EvalError {
    EvalError::Manifest(format!("edit_mask: {message}"))
}

impl EditMask {
    pub(crate) fn validate(&self, item: &EvalItem) -> Result<()> {
        if item.track != EvalTrack::ImageEdit || item.reference_path().is_none() {
            return Err(invalid(
                "an image edit with a primary reference is required",
            ));
        }
        api::hub::datasets::validate_dataset_path(&self.path).map_err(|s| invalid(&s))?;
        if self.digest().len() != 64 || !self.digest().bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(invalid("expected SHA-256 of the mask PNG"));
        }
        if self.min_changed_inside == 0 {
            return Err(invalid("min_changed_inside must be positive"));
        }
        Ok(())
    }

    fn digest(&self) -> &str {
        self.sha256.strip_prefix("sha256:").unwrap_or(&self.sha256)
    }

    fn read_mask(&self, root: &Path) -> Result<(u32, u32, Vec<u8>)> {
        let root = root.canonicalize()?;
        let path = root.join(&self.path).canonicalize()?;
        if !path.starts_with(&root) || !path.is_file() {
            return Err(invalid("mask must be a file in the dataset"));
        }
        // Verify and decode the very same bytes for local and downloaded suites.
        let mut bytes = Vec::new();
        let limit = strassen_media::image::MAX_IMAGE_FILE_BYTES;
        std::fs::File::open(path)?
            .take(limit + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() as u64 > limit {
            return Err(invalid("file exceeds the image byte limit"));
        }
        if !hex::encode(Sha256::digest(&bytes)).eq_ignore_ascii_case(self.digest()) {
            return Err(invalid("mask SHA-256 mismatch"));
        }
        let (width, height, data) = strassen_media::image::try_decode_png(&bytes, true)
            .ok_or_else(|| invalid("expected a non-interlaced, 8-bit mask PNG"))?;

        for px in data.chunks_exact(4) {
            if !matches!(px, [0, 0, 0, 255] | [255, 255, 255, 255]) {
                return Err(invalid(
                    "mask must contain opaque black and white pixels only",
                ));
            }
        }
        Ok((width, height, data))
    }

    /// Record unwarped, full-resolution pixel counts. A spatial shift is a
    /// preservation error in these cases and must not be registered away.
    pub fn measure(
        &self,
        root: &Path,
        source: &RgbImage,
        output: &RgbImage,
        metrics: &mut BTreeMap<String, f64>,
    ) -> Result<()> {
        source.validate()?;
        output.validate()?;
        let (w, h, mask) = self.read_mask(root)?;
        if (w as usize, h as usize) != (source.width, source.height)
            || (output.width, output.height) != (source.width, source.height)
        {
            return Err(invalid("source, output and mask dimensions must agree"));
        }
        let mut totals = [0_u64; 2];
        let mut changed = [0_u64; 2];
        for ((a, b), m) in source
            .data
            .chunks_exact(3)
            .zip(output.data.chunks_exact(3))
            .zip(mask.chunks_exact(4))
        {
            let region = usize::from(m[0] == 255);
            totals[region] += 1;
            if a != b
                && cie76_delta_e(
                    srgb_u8_to_cie_lab(a[0], a[1], a[2]),
                    srgb_u8_to_cie_lab(b[0], b[1], b[2]),
                ) > f64::from(self.delta_e_threshold)
            {
                changed[region] += 1;
            }
        }
        let [outside, inside] = totals;
        if inside == 0
            || outside == 0
            || self.min_changed_inside > inside
            || self.max_changed_outside >= outside
        {
            return Err(invalid(
                "mask must have both regions and meaningful change limits",
            ));
        }
        for (key, value) in [
            ("edit_mask.inside_pixels", inside),
            ("edit_mask.outside_pixels", outside),
            ("edit_mask.changed_inside", changed[1]),
            ("edit_mask.changed_outside", changed[0]),
            ("edit_mask.min_changed_inside", self.min_changed_inside),
            ("edit_mask.max_changed_outside", self.max_changed_outside),
            (
                "edit_mask.delta_e_threshold",
                u64::from(self.delta_e_threshold),
            ),
        ] {
            metrics.insert(key.into(), value as f64);
        }
        Ok(())
    }
}

pub(crate) fn failures(metrics: &BTreeMap<String, f64>) -> Vec<FailureFlag> {
    let mut flags = Vec::new();
    if !metrics.contains_key("edit_mask.required") {
        return flags;
    }
    match (
        metrics.get("edit_mask.changed_inside"),
        metrics.get("edit_mask.min_changed_inside"),
        metrics.get("edit_mask.changed_outside"),
        metrics.get("edit_mask.max_changed_outside"),
    ) {
        (Some(i), Some(min), Some(o), Some(max)) => {
            if i < min {
                flags.push(FailureFlag::EditRegionUnchanged);
            }
            if o > max {
                flags.push(FailureFlag::ProtectedRegionChanged);
            }
        }
        _ => flags.push(FailureFlag::EditMaskUnmeasured),
    }
    flags
}
