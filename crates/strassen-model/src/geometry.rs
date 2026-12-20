//! Shared image sizing and placement. Keep model-specific presets in the plugin.
use strassen_media::aspect::{AspectGridSpec, BINARY_MEGAPIXEL, parse_aspect_pair};
use strassen_media::edit_frame::{
    EditFrame, PreparedEditFrame, prepare_edit_frame, resolve_effective_edit_frame,
};

use crate::{ModelError, Result};

#[derive(Debug, Clone, Copy)]
pub struct CanvasSizeSpec {
    pub bounds: AspectGridSpec,
    pub default_megapixels: f64,
}

impl CanvasSizeSpec {
    /// Explicit aspect wins over inherited source aspect, then square.
    /// Enforce the model's pixel ceiling *after* snapping onto its grid.
    pub fn resolve(
        &self,
        aspect: Option<&str>,
        megapixels: Option<f64>,
        inherited: Option<(u32, u32)>,
    ) -> Result<(u32, u32)> {
        let (x, y) = match (aspect, inherited) {
            (Some(a), _) => parse_aspect_pair(a)?,
            (None, Some((w, h))) => (f64::from(w), f64::from(h)),
            _ => (1.0, 1.0),
        };
        let b = self.bounds;
        b.validate()?;
        if !b.min_side.is_multiple_of(b.grid)
            || !b.max_side.is_multiple_of(b.grid)
            || b.max_megapixels * BINARY_MEGAPIXEL < f64::from(b.min_side).powi(2)
            || b.max_megapixels * BINARY_MEGAPIXEL * b.max_aspect.max(1.0 / b.min_aspect)
                > f64::from(u32::MAX - b.grid).powi(2)
        {
            return Err(ModelError::InvalidInput(
                "invalid canvas grid or area".into(),
            ));
        }
        let (mut w, mut h) = b.fit_canvas(x, y, megapixels.unwrap_or(self.default_megapixels))?;
        let pixels = (b.max_megapixels * BINARY_MEGAPIXEL) as u64;
        while u64::from(w) * u64::from(h) > pixels {
            if w >= h {
                w -= b.grid;
            } else {
                h -= b.grid;
            }
        }
        Ok((w, h))
    }
}

pub fn validate_megapixels(mp: Option<f64>) -> Result<()> {
    if let Some(mp) = mp
        && (!mp.is_finite() || mp <= 0.0)
    {
        return Err(ModelError::InvalidInput(format!(
            "`megapixels` ({mp}) must be finite and positive"
        )));
    }
    Ok(())
}

/// Convert decimal aspect parts without truncating ratios such as 2.39:1.
pub fn aspect_pair_u32(aspect: Option<&cozy_plugin_spec::AspectRatio>) -> (u32, u32) {
    aspect.map_or((1, 1), |ar| {
        let part = |x: f64| (x * 1000.0).round().max(1.0) as u32;
        (part(ar.width_part()), part(ar.height_part()))
    })
}

/// If no dimension was given, keep the model's computed size verbatim.
/// Only explicit overrides go through this extra snap and warning path.
pub fn resolve_image_overrides(
    (w, h): (Option<u32>, Option<u32>),
    computed: (u32, u32),
    rule: strassen_media::fit::SizeRule,
) -> Result<((u32, u32), Vec<serde_json::Value>)> {
    if w.is_none() && h.is_none() {
        return Ok((computed, Vec::new()));
    }
    let (w, h) = (
        u64::from(w.unwrap_or(computed.0)),
        u64::from(h.unwrap_or(computed.1)),
    );
    if w == 0 || h == 0 {
        return Err(ModelError::InvalidInput(
            "`width` and `height` must be positive integers".into(),
        ));
    }
    let (sw, sh, warning) = rule.snap_explicit_size(w, h);
    let adjustments = warning
        .map(|msg| {
            serde_json::json!({
                "field": "size", "kind": "adjusted", "requested": format!("{w}x{h}"),
                "applied": format!("{sw}x{sh}"), "reason": msg, "source": "handler",
            })
        })
        .into_iter()
        .collect();
    Ok(((sw, sh), adjustments))
}

pub fn validated_edit_frame(rect: Option<[f64; 4]>) -> Result<Option<EditFrame>> {
    rect.map(|[x, y, w, h]| {
        let frame = EditFrame { x, y, w, h };
        frame.validate().map_err(ModelError::InvalidInput)?;
        Ok(frame)
    })
    .transpose()
}

pub fn apply_primary_edit_frame_rgb(
    rgb: &[u8],
    source: (u32, u32),
    target: (u32, u32),
    explicit: Option<EditFrame>,
) -> Result<PreparedEditFrame> {
    let (w, h) = source;
    let (tw, th) = target;
    if [w, h, tw, th].contains(&0) {
        return Err(ModelError::InvalidInput("empty edit canvas".into()));
    }
    let frame = resolve_effective_edit_frame(explicit, w, h, tw, th);
    prepare_edit_frame(rgb, w, h, &frame, tw, th).map_err(ModelError::InvalidInput)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_explicit_dimensions_are_resnapped_and_reported() {
        let apply = |w| {
            resolve_image_overrides(
                (w, None),
                (333, 256),
                strassen_media::fit::SizeRule::new(16, 64, 4096),
            )
        };
        assert_eq!(apply(None).unwrap(), ((333, 256), vec![]));
        let ((w, h), warnings) = apply(Some(333)).unwrap();
        assert_eq!((w % 16, h), (0, 256));
        assert_eq!(warnings[0]["requested"], "333x256");
        assert!(apply(Some(0)).is_err());
        assert!(validated_edit_frame(Some([0., 0., 0., 1.])).is_err());
    }

    #[test]
    fn inherited_and_explicit_aspects_obey_post_snap_limit() {
        let spec = CanvasSizeSpec {
            bounds: AspectGridSpec {
                grid: 64,
                min_side: 64,
                max_side: 4096,
                min_megapixels: 0.25,
                max_megapixels: 1.,
                min_aspect: 0.25,
                max_aspect: 4.,
            },
            default_megapixels: 1.,
        };
        assert_eq!(spec.resolve(None, None, None).unwrap(), (1024, 1024));
        let source = Some((100, 200));
        let (w, h) = spec.resolve(None, None, source).unwrap();
        assert!(w < h);
        let (w, h) = spec.resolve(Some("16:9"), Some(4.), source).unwrap();
        assert!(w > h && w * h <= 1 << 20 && w % 64 == 0 && h % 64 == 0);
        assert!(spec.resolve(None, Some(f64::NAN), None).is_err());
    }

    #[test]
    fn implicit_outpaint_preserves_source_and_returns_mask() {
        let rgb = vec![120; 32 * 32 * 3];
        let identity = apply_primary_edit_frame_rgb(&rgb, (32, 32), (32, 32), None).unwrap();
        assert_eq!(identity.rgb, rgb);
        let out = apply_primary_edit_frame_rgb(&rgb, (32, 32), (64, 32), None).unwrap();
        assert_eq!(out.overlap_rect, (16, 0, 32, 32));
        let mask = out.mask_gray.unwrap();
        assert_eq!((mask[0], mask[16 * 64 + 32]), (255, 0));
    }
}
