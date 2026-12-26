//! Evidence of an ignored edit, and color distance in CIE L*a*b* (for edit masks, ev-033).

use std::sync::OnceLock;

use strassen_media::RgbImage;

/// An unchanged RGB source is direct evidence of an ignored edit. Global SSIM,
/// color distance and preservation outside a mask are diagnostics. A VLM can
/// separately detect an ignored edit even if re-encoding changed the bytes.
pub fn verbatim_input_copy(references: &[RgbImage], output: &RgbImage) -> bool {
    references.iter().any(|r| {
        r.width == output.width && r.height == output.height && r.data == output.data
    })
}

fn srgb_to_linear_lut() -> &'static [f64; 256] {
    static LUT: OnceLock<[f64; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = [0.0_f64; 256];
        for (i, slot) in table.iter_mut().enumerate() {
            let c = (i as f64) / 255.0;
            *slot = if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            };
        }
        table
    })
}

#[inline]
fn lab_f(t: f64) -> f64 {
    const EPSILON: f64 = 216.0 / 24389.0; // (6/29)^3 = 0.008856451679035631
    const KAPPA_DIV_116: f64 = 841.0 / 108.0; // (1/3) * (29/6)^2
    if t > EPSILON {
        t.cbrt()
    } else {
        KAPPA_DIV_116 * t + (4.0 / 29.0)
    }
}

/// Convert an 8-bit sRGB pixel `(r, g, b)` to CIE L*a*b* (D65 reference illuminant).
#[inline]
pub fn srgb_u8_to_cie_lab(r: u8, g: u8, b: u8) -> [f64; 3] {
    let lut = srgb_to_linear_lut();
    let rl = lut[usize::from(r)];
    let gl = lut[usize::from(g)];
    let bl = lut[usize::from(b)];

    let x = (0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl) / 0.95047;
    let y = 0.2126729 * rl + 0.7151522 * gl + 0.0721750 * bl;
    let z = (0.0193339 * rl + 0.1191920 * gl + 0.9503041 * bl) / 1.08883;

    let fx = lab_f(x);
    let fy = lab_f(y);
    let fz = lab_f(z);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// Euclidean CIE76 ΔE distance between two CIE L*a*b* colors.
#[inline]
pub fn cie76_delta_e(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dl = a[0] - b[0];
    let da = a[1] - b[1];
    let db = a[2] - b[2];
    (dl * dl + da * da + db * db).sqrt()
}
