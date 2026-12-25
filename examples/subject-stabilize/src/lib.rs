//! Stabilize an observed point track. The caller supplies tracking, chooses
//! the subject and owns the compositor. No frames are decoded or replaced.
#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

use serde::{Deserialize, Serialize};

/// Positions use square display pixels from the top left, after orientation.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Track {
    pub width: u32,
    pub height: u32,
    pub samples: Vec<Sample>,
}

/// Supply every frame in presentation order. A missing point breaks the fit.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sample {
    pub pts_us: i64,
    pub point: Option<[f64; 2]>,
    /// The first frame of a new shot or a changed tracking subject.
    #[serde(default)]
    pub cut: bool,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Settings {
    /// Half-width of the fitting window in elapsed milliseconds.
    pub radius_ms: u32,
    /// Fraction of the estimated jitter removed, in 0..=1.
    pub strength: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            radius_ms: 250,
            strength: 1.0,
        }
    }
}

/// Translation to add to the source layer, relative to its original origin.
#[derive(Debug, Serialize, Deserialize)]
pub struct Translation {
    pub pts_us: i64,
    pub dx: f64,
    pub dy: f64,
    pub tracked: bool,
    /// Start of a new segment. Never interpolate across a reset.
    pub reset: bool,
}

/// Inclusive top-left and exclusive bottom-right bounds in project space.
#[derive(Debug, Serialize, Deserialize)]
pub struct Bounds {
    pub left: i64,
    pub top: i64,
    pub right: i64,
    pub bottom: i64,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Curve {
    /// Union of all translated images and the original source rectangle.
    pub bounds: Bounds,
    pub samples: Vec<Translation>,
}

/// Time-weighted local linear regression. Fitting velocity as well as position
/// leaves a steady pan alone even when the window is asymmetric at a cut.
fn correction(window: &[Sample], center: &Sample, radius: f64) -> [f64; 2] {
    if window.len() < 3 {
        return [0.0; 2];
    }
    let [x, y] = center.point.expect("tracked segment");
    let (mut w, mut t, mut tt) = (0., 0., 0.);
    let (mut dx, mut dy, mut tx, mut ty) = (0., 0., 0., 0.);
    for sample in window {
        let [px, py] = sample.point.expect("tracked segment");
        let dt = (sample.pts_us - center.pts_us) as f64 / radius;
        let weight = 1.0 - dt.abs();
        w += weight;
        t += weight * dt;
        tt += weight * dt * dt;
        dx += weight * (px - x);
        dy += weight * (py - y);
        tx += weight * dt * (px - x);
        ty += weight * dt * (py - y);
    }
    // The center sample always contributes unit weight at t=0.
    let determinant = w * tt - t * t;
    if determinant <= 0.0 {
        return [0.0; 2];
    }
    [
        (tt * dx - t * tx) / determinant,
        (tt * dy - t * ty) / determinant,
    ]
}

/// Return one translation for every input timestamp, or reject the entire track.
/// No temporal resampling, zoom, automatic crop or motion across missing data.
pub fn stabilize(track: &Track, settings: Settings) -> Result<Curve, &'static str> {
    // Limit serialized result size in the workflow host and bound work even
    // if every timestamp in a long track falls inside one fitting window.
    const MAX_FRAMES: usize = 65_536;
    const MAX_TAPS: usize = 4_000_000;
    let s = &track.samples;
    if s.is_empty() || s.len() > MAX_FRAMES || track.width == 0 || track.height == 0 {
        return Err("expected a non-empty image and 1 to 65536 samples");
    }
    if settings.radius_ms == 0 || !(0.0..=1.0).contains(&settings.strength) {
        return Err("radius_ms must be positive and strength in 0..=1");
    }
    let radius = i64::from(settings.radius_ms) * 1_000;
    for (i, sample) in s.iter().enumerate() {
        if i > 0 && sample.pts_us <= s[i - 1].pts_us {
            return Err("timestamps must strictly increase");
        }
        if let Some([x, y]) = sample.point
            && (!(0.0..f64::from(track.width)).contains(&x)
                || !(0.0..f64::from(track.height)).contains(&y))
        {
            return Err("a tracked position was outside the image");
        }
    }
    let (width, height) = (i64::from(track.width), i64::from(track.height));
    let mut bounds = Bounds {
        left: 0,
        top: 0,
        right: width,
        bottom: height,
    };
    let mut samples = Vec::with_capacity(s.len());
    let mut taps = 0;
    let mut start = 0;
    while start < s.len() {
        if s[start].point.is_none() {
            samples.push(Translation {
                pts_us: s[start].pts_us,
                dx: 0.,
                dy: 0.,
                tracked: false,
                reset: true,
            });
            start += 1;
            continue;
        }
        let mut end = start + 1;
        while end < s.len()
            && !s[end].cut
            && s[end].point.is_some()
            && s[end].pts_us.abs_diff(s[end - 1].pts_us) < radius as u64
        {
            end += 1;
        }
        let (mut lo, mut hi) = (start, start);
        for i in start..end {
            let pts_us = s[i].pts_us;
            while s[lo].pts_us.abs_diff(pts_us) >= radius as u64 {
                lo += 1;
            }
            while hi < end && s[hi].pts_us.abs_diff(pts_us) < radius as u64 {
                hi += 1;
            }
            taps += hi - lo;
            if taps > MAX_TAPS {
                return Err("fit window is too dense; reduce the radius or process shorter shots");
            }
            let [x, y] = correction(&s[lo..hi], &s[i], radius as f64);
            // Ease back to the unshifted image on either side of a lost
            // track, without borrowing positions from the other side.
            let mut gain = settings.strength;
            if start > 0 && !s[start].cut && s[start - 1].point.is_none() {
                gain *= (pts_us.abs_diff(s[start].pts_us) as f64 / radius as f64).min(1.);
            }
            if end < s.len() && !s[end].cut && s[end].point.is_none() {
                gain *= (pts_us.abs_diff(s[end - 1].pts_us) as f64 / radius as f64).min(1.);
            }
            let offset = |v: f64| {
                if (v * gain).abs() < 1e-9 {
                    0.
                } else {
                    v * gain
                }
            };
            let (dx, dy) = (offset(x), offset(y));
            bounds.left = bounds.left.min(dx.floor() as i64);
            bounds.top = bounds.top.min(dy.floor() as i64);
            bounds.right = bounds.right.max(width + dx.ceil() as i64);
            bounds.bottom = bounds.bottom.max(height + dy.ceil() as i64);
            samples.push(Translation {
                pts_us,
                dx,
                dy,
                tracked: true,
                reset: i == start,
            });
        }
        start = end;
    }
    Ok(Curve { bounds, samples })
}

#[cfg(target_arch = "wasm32")]
async fn run(ctx: &cozy_sdk::CozyCtx, settings: Settings) -> Result<Curve, cozy_sdk::CozyError> {
    let input = ctx.get_input("track").ok_or_else(|| {
        cozy_sdk::CozyError::validation("missing_track", "supply --input track=points.json")
    })?;
    let track: Track = serde_json::from_slice(&input.read_bytes().await?)?;
    stabilize(&track, settings).map_err(|e| cozy_sdk::CozyError::validation("invalid_track", e))
}

#[cfg(target_arch = "wasm32")]
cozy_sdk::export_workflow!(run);
