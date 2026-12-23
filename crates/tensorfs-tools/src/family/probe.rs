//! The layout probe: whether a tensor a converter permutes holds its rows where the family's
//! reference does. A (key, shape) check cannot see a same-shape row permutation: a ComfyUI H3 DiT
//! read as the official layout has every key and shape right, and Q/K/V scrambled.
//!
//! The family keeps, per probed tensor, a sketch of some of the reference's `rows`-row blocks:
//! block `b`'s rows `W_b` give `y = W_b · r` (`r` the ±1 column signs of [`signs`] at `seed`),
//! and its sketch is `P · y` (`P` the `dims × rows` ±1 signs at `seed + 1`). A fine-tune of the
//! right layout keeps each block's direction; a block holding other rows does not. Ingest
//! computes the same sketch of the converted tensor and compares by cosine, block by block, with
//! each variant of the component (H3's FL2VA and Ref2VA transformers). Measured on H3 (dims 32):
//! fine-tunes of either variant agree ≥ 0.998 on every block, other blocks' rows ≤ 0.54,
//! transposed matrices ~0.0, and the variant a fine-tune derives from is 6–10× nearer than the
//! other in mean distance. Heavy SDXL CLIP-G fine-tunes (Pony v6, Illustrious, Nova Anime XL,
//! Hassaku XL) drift down to ~0.82–0.87 on individual attention blocks, while wrong layouts /
//! transposes still score ≤ 0.54 (~0.0 worst block), so each family sets `min_cosine` accordingly
//! (0.9 for H3 / Ideogram 4; 0.7 for SDXL).

use std::collections::BTreeMap;

#[cfg(feature = "import")]
use base64::Engine as _;
use serde::Deserialize;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(not(feature = "import"), allow(dead_code))]
pub struct Probe {
    pub seed: u64,
    pub rows: u64,
    pub dims: usize,
    /// A block below this cosine with every variant is refused.
    pub min_cosine: f64,
    /// A variant is recorded when its mean distance (1 − cosine) is this many times below every
    /// other variant's; nearer than that, the component keeps its own name.
    pub distinct: f64,
    pub tensors: Vec<Tensor>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(not(feature = "import"), allow(dead_code))]
pub struct Tensor {
    /// The canonical component and key.
    pub component: String,
    pub key: String,
    pub blocks: Vec<u64>,
    /// Each variant's sketches, `blocks × dims` little-endian F16, base64.
    pub sketch: BTreeMap<String, String>,
}

/// splitmix64's output for state `x`.
#[cfg(feature = "import")]
pub(crate) fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// `n` signs at `seed`: element `j` is −1 when the top bit of `splitmix64(seed·2³² + j)` is set.
#[cfg(feature = "import")]
pub(crate) fn signs(seed: u64, n: usize) -> Vec<f64> {
    (0..n as u64)
        .map(|j| if splitmix64((seed << 32).wrapping_add(j)) >> 63 == 1 { -1.0 } else { 1.0 })
        .collect()
}

#[cfg(feature = "import")]
impl Probe {
    /// The sketch of one block, its rows row-major (`rows × cols` values).
    pub(crate) fn sketch(&self, block: &[f64], cols: usize) -> Vec<f64> {
        let r = signs(self.seed, cols);
        let y: Vec<f64> = block.chunks_exact(cols).map(|row| row.iter().zip(&r).map(|(w, s)| w * s).sum()).collect();
        let p = signs(self.seed + 1, self.dims * y.len());
        (p.chunks_exact(y.len())).map(|signs| signs.iter().zip(&y).map(|(s, v)| s * v).sum()).collect()
    }

    /// The probed tensors of a canonical component.
    pub(crate) fn of<'a>(&'a self, component: &'a str) -> impl Iterator<Item = &'a Tensor> + 'a {
        self.tensors.iter().filter(move |t| t.component == component)
    }
}

#[cfg(feature = "import")]
impl Tensor {
    /// A variant's sketches, one `dims`-vector per block.
    pub(crate) fn sketches(&self, variant: &str, dims: usize) -> Option<Vec<Vec<f64>>> {
        let bytes = base64::engine::general_purpose::STANDARD.decode(self.sketch.get(variant)?).ok()?;
        let values: Vec<f64> = (bytes.as_chunks::<2>().0.iter())
            .map(|&b| crate::format::decode::elem::f16(u16::from_le_bytes(b)) as f64)
            .collect();
        (values.len() == dims * self.blocks.len()).then(|| values.chunks(dims).map(<[f64]>::to_vec).collect())
    }
}

#[cfg(feature = "import")]
pub(crate) fn cosine(a: &[f64], b: &[f64]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    match norm(a) * norm(b) {
        0.0 => 0.0,
        n => dot / n,
    }
}

/// One probed tensor's agreement with one variant: its worst block, that block's cosine, and the
/// mean distance (1 − cosine) over its blocks.
#[cfg(feature = "import")]
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Agreement {
    pub variant: String,
    pub worst_block: u64,
    pub worst: f64,
    pub distance: f64,
}

/// Each variant's agreement with `sketches` (the converted tensor's, one per probed block).
#[cfg(feature = "import")]
pub(crate) fn agreements(probe: &Probe, tensor: &Tensor, sketches: &[Vec<f64>]) -> Vec<Agreement> {
    let mut out = Vec::new();
    for variant in tensor.sketch.keys() {
        let Some(reference) = tensor.sketches(variant, probe.dims) else { continue };
        let cosines: Vec<(u64, f64)> =
            (tensor.blocks.iter().zip(reference.iter().zip(sketches))).map(|(b, (r, s))| (*b, cosine(r, s))).collect();
        let Some(&(worst_block, worst)) = cosines.iter().min_by(|a, b| a.1.total_cmp(&b.1)) else { continue };
        let distance = cosines.iter().map(|(_, c)| 1.0 - c).sum::<f64>() / cosines.len() as f64;
        out.push(Agreement { variant: variant.clone(), worst_block, worst, distance });
    }
    out
}

#[cfg(all(test, feature = "import"))]
mod tests {
    use super::*;

    fn encode_f16_sketch(values: &[f64]) -> String {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|&v| crate::import::engine::f32_to_f16((v as f32).to_bits()).to_le_bytes())
            .collect();
        base64::engine::general_purpose::STANDARD.encode(bytes)
    }

    /// Returns a vector whose cosine similarity with `reference` is `target` (`-1.0..=1.0`).
    fn vector_at_cosine(reference: &[f64], target: f64) -> Vec<f64> {
        let norm = reference.iter().map(|x| x * x).sum::<f64>().sqrt();
        let u: Vec<f64> = reference.iter().map(|x| x / norm).collect();
        // Pick a basis vector not collinear with `u`, orthogonalize via Gram-Schmidt.
        let mut basis = vec![0.0; u.len()];
        let idx = usize::from(u[0].abs() > 0.9);
        basis[idx] = 1.0;
        let dot: f64 = basis.iter().zip(&u).map(|(a, b)| a * b).sum();
        let mut v: Vec<f64> = basis.iter().zip(&u).map(|(a, b)| a - dot * b).collect();
        let v_norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        for x in &mut v {
            *x /= v_norm;
        }
        let sin = (1.0 - target * target).max(0.0).sqrt();
        u.iter().zip(&v).map(|(a, b)| target * a + sin * b).collect()
    }

    #[test]
    fn sdxl_probe_threshold_accepts_heavy_finetune_and_rejects_wrong_layout() {
        let sdxl = crate::family::named("sdxl").expect("sdxl family");
        let probe = sdxl.probe.as_ref().expect("sdxl probe");
        assert!((probe.min_cosine - 0.7).abs() < 1e-12, "expected sdxl min_cosine 0.7, got {}", probe.min_cosine);

        // Verify threshold separates heavy CLIP-G fine-tunes (e.g. Pony v6 0.826) from wrong-layout
        // blocks (<= 0.54) and transposed matrices (~0.0 / -0.01).
        let ref_vals: Vec<f64> = (0..32).map(|i| if i % 2 == 0 { 1.5 + i as f64 * 0.1 } else { -1.0 - i as f64 * 0.05 }).collect();
        let tensor = Tensor {
            component: "text_encoder_2".into(),
            key: "text_model.encoder.layers.0.self_attn.k_proj.weight".into(),
            blocks: vec![0, 6],
            sketch: BTreeMap::from([(
                "text_encoder_2".into(),
                encode_f16_sketch(&[ref_vals.as_slice(), ref_vals.as_slice()].concat()),
            )]),
        };
        let reference = tensor.sketches("text_encoder_2", probe.dims).unwrap();

        let finetune = vec![vector_at_cosine(&reference[0], 0.95), vector_at_cosine(&reference[1], 0.82)];
        let res = agreements(probe, &tensor, &finetune);
        assert_eq!(res.len(), 1);
        let a = &res[0];
        assert_eq!(a.worst_block, 6);
        assert!((a.worst - 0.82).abs() < 1e-6);
        assert!(a.worst >= probe.min_cosine, "heavy fine-tune at 0.82 must pass sdxl min_cosine");

        for (label, bad_cos) in [("other-block", 0.54), ("transposed", -0.01)] {
            let wrong = vec![vector_at_cosine(&reference[0], 0.95), vector_at_cosine(&reference[1], bad_cos)];
            let res = agreements(probe, &tensor, &wrong);
            assert_eq!(res.len(), 1);
            let a = &res[0];
            assert_eq!(a.worst_block, 6);
            assert!((a.worst - bad_cos).abs() < 1e-6);
            assert!(a.worst < probe.min_cosine, "{label} at {bad_cos} must fail sdxl min_cosine");
        }
    }
}
