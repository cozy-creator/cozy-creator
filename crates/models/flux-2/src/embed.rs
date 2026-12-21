//! FLUX.2 4D RoPE tables and sinusoidal timestep embeddings.

use strassen::DType;
use strassen::author::encode_f32_slice;
use strassen::diffusion::{
    SinusoidalTimestepConfig, bf16_bits_to_f32, sinusoidal_timestep_embedding_bf16,
};
use strassen_components::rope::flux2_4d_positions;

use crate::{FLUX2_REFERENCE_TIME_STEP, FLUX2_ROPE_AXES_DIMS, FLUX2_ROPE_THETA};

/// Precompute BFL FLUX.2 4D RoPE `(cos, sin)` tables (`[seq_total, head_dim / 2]` in `f32`)
/// from 4D `(t, h, w, l)` coordinates with equal per-axis dimensions `[head_dim / 4; 4]`
/// (for `head_dim == 128`, this is `[32, 32, 32, 32]`) and `theta = 2000.0`.
pub fn build_flux2_rope_tables_for_head_dim(
    ids: &[[f64; 4]],
    head_dim: usize,
) -> (Vec<f32>, Vec<f32>) {
    let axes_dims = if head_dim == 128 {
        FLUX2_ROPE_AXES_DIMS
    } else {
        let per_axis = head_dim / 4;
        [per_axis, per_axis, per_axis, per_axis]
    };
    let half_dim: usize = axes_dims.iter().sum::<usize>() / 2;
    let mut cos_table = Vec::with_capacity(ids.len() * half_dim);
    let mut sin_table = Vec::with_capacity(ids.len() * half_dim);
    let axis_inv_freqs: Vec<Vec<f64>> = axes_dims
        .iter()
        .map(|&axis_dim| {
            (0..axis_dim / 2)
                .map(|j| 1.0 / FLUX2_ROPE_THETA.powf((2 * j) as f64 / (axis_dim as f64)))
                .collect()
        })
        .collect();
    for pos in ids {
        for (axis, inv_freqs) in axis_inv_freqs.iter().enumerate() {
            let p = pos[axis];
            for &omega in inv_freqs {
                let angle = p * omega;
                cos_table.push(angle.cos() as f32);
                sin_table.push(angle.sin() as f32);
            }
        }
    }
    (cos_table, sin_table)
}

/// Precompute BFL FLUX.2 4D RoPE `(cos, sin)` tables (`[seq_total, 64]` in `f32`)
/// from 4D `(t, h, w, l)` coordinates with `axes_dims = [32, 32, 32, 32]`, `theta = 2000.0`.
pub fn build_flux2_rope_tables_from_ids(ids: &[[f64; 4]]) -> (Vec<f32>, Vec<f32>) {
    build_flux2_rope_tables_for_head_dim(ids, 128)
}

/// Precompute BFL FLUX.2 4D RoPE `(cos, sin)` tables for `[txt_tokens; img_tokens]`.
pub fn build_flux2_rope_tables(rows: u32, cols: u32, txt_len: u32) -> (Vec<f32>, Vec<f32>) {
    build_flux2_rope_tables_with_references(rows, cols, txt_len, &[])
}

/// Precompute BFL FLUX.2 4D RoPE `(cos, sin)` tables for
/// `[txt_tokens; target_img_tokens; ref_0_tokens; ...; ref_{k-1}_tokens]`, placing target tokens
/// at `t = 0` and each reference `i` at `t = 10 * (1 + i)` (`reference_time_index(i)`).
pub fn build_flux2_rope_tables_with_references(
    rows: u32,
    cols: u32,
    txt_len: u32,
    ref_grids: &[(u32, u32)],
) -> (Vec<f32>, Vec<f32>) {
    build_flux2_rope_tables_with_references_for_head_dim(rows, cols, txt_len, ref_grids, 128)
}

/// Precompute BFL FLUX.2 4D RoPE `(cos, sin)` tables for an arbitrary `head_dim` divisible by 8.
pub fn build_flux2_rope_tables_with_references_for_head_dim(
    rows: u32,
    cols: u32,
    txt_len: u32,
    ref_grids: &[(u32, u32)],
    head_dim: usize,
) -> (Vec<f32>, Vec<f32>) {
    let ids: Vec<[f64; 4]> =
        flux2_4d_positions(rows, cols, txt_len, ref_grids, FLUX2_REFERENCE_TIME_STEP)
            .into_iter()
            .map(|p| [f64::from(p[0]), f64::from(p[1]), f64::from(p[2]), f64::from(p[3])])
            .collect();
    build_flux2_rope_tables_for_head_dim(&ids, head_dim)
}

/// Precompute and encode FP32 `(cos_bytes, sin_bytes)` ready for `CudaExecBackend` graph inputs.
pub fn encode_flux2_rope_tables_f32(
    rows: u32,
    cols: u32,
    txt_len: u32,
    ref_grids: &[(u32, u32)],
    head_dim: usize,
) -> strassen::Result<(Vec<u8>, Vec<u8>)> {
    if head_dim == 0 || !head_dim.is_multiple_of(8) {
        return Err(strassen::Error::Config(format!(
            "FLUX.2 4D RoPE head_dim ({head_dim}) must be a non-zero multiple of 8"
        )));
    }
    let (cos, sin) =
        build_flux2_rope_tables_with_references_for_head_dim(rows, cols, txt_len, ref_grids, head_dim);
    Ok((
        encode_f32_slice(&cos, DType::F32).map_err(|e| strassen::Error::Config(e.to_string()))?,
        encode_f32_slice(&sin, DType::F32).map_err(|e| strassen::Error::Config(e.to_string()))?,
    ))
}

/// Exact Diffusers `Timesteps(num_channels=dim, flip_sin_to_cos=True, downscale_freq_shift=0)`
/// encoding of `bf16(bf16(value) * 1000.0)` returned as little-endian BF16 bytes (`dim * 2` B).
pub fn timestep_sinusoidal_bf16(value: f32, dim: usize) -> Vec<u8> {
    sinusoidal_timestep_embedding_bf16(
        &[value],
        dim,
        SinusoidalTimestepConfig::scaled_1000_bf16_f64(),
    )
    .expect("flux-2 timestep_sinusoidal_bf16 requires finite timestep and positive even dim")
}

/// Encode FLUX.2's sinusoidal timestep/guidance embedding into `dtype` (`Bf16`, `Fp16`, or `F32`).
pub fn timestep_sinusoidal_bytes(value: f32, dim: usize, dtype: DType) -> strassen::Result<Vec<u8>> {
    let bf16 = sinusoidal_timestep_embedding_bf16(
        &[value],
        dim,
        SinusoidalTimestepConfig::scaled_1000_bf16_f64(),
    )?;
    if dtype == DType::Bf16 {
        return Ok(bf16);
    }
    let vals: Vec<f32> = bf16
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&p| bf16_bits_to_f32(u16::from_le_bytes(p)))
        .collect();
    encode_f32_slice(&vals, dtype).map_err(|e| strassen::Error::Config(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_4d_tables_have_exact_shape_and_unit_norm() {
        let (cos, sin) = build_flux2_rope_tables(4, 4, 8);
        assert_eq!(cos.len(), 24 * 64);
        assert_eq!(sin.len(), 24 * 64);
        for (&c, &s) in cos.iter().zip(sin.iter()) {
            assert!((c * c + s * s - 1.0).abs() < 1e-5);
        }
        for j in 0..64 {
            assert!((cos[j] - 1.0).abs() < 1e-6);
            assert!(sin[j].abs() < 1e-6);
        }
        for j in 0..48 {
            assert!((cos[3 * 64 + j] - 1.0).abs() < 1e-6);
            assert!(sin[3 * 64 + j].abs() < 1e-6);
        }
        assert!(sin[3 * 64 + 48].abs() > 0.01);

        // Multi-ref RoPE tables place ref 0 at t = 10 and ref 1 at t = 20.
        let (cos_m, sin_m) = build_flux2_rope_tables_with_references(2, 2, 4, &[(1, 2), (2, 1)]);
        // 4 txt + 4 target + 2 ref0 + 2 ref1 = 12 tokens * 64 half-dim
        assert_eq!(cos_m.len(), 12 * 64);
        assert_eq!(sin_m.len(), 12 * 64);
        // Target token 0 (index 4): t=0 -> axis 0 sin == 0.
        assert!(sin_m[4 * 64].abs() < 1e-6);
        // Ref 0 token 0 (index 8): t=10 -> axis 0 angle 0 is 10.0 * 1.0.
        assert!((cos_m[8 * 64] - 10.0f64.cos() as f32).abs() < 1e-5);
        assert!((sin_m[8 * 64] - 10.0f64.sin() as f32).abs() < 1e-5);
        // Ref 1 token 0 (index 10): t=20 -> axis 0 angle 0 is 20.0 * 1.0.
        assert!((cos_m[10 * 64] - 20.0f64.cos() as f32).abs() < 1e-5);
        assert!((sin_m[10 * 64] - 20.0f64.sin() as f32).abs() < 1e-5);
    }

    #[test]
    fn timestep_sinusoidal_matches_diffusers_flip_sin_to_cos() {
        let bytes = timestep_sinusoidal_bf16(0.0, 256);
        assert_eq!(bytes.len(), 512);
        for i in 0..128 {
            assert_eq!(
                bf16_bits_to_f32(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]])),
                1.0
            );
        }
        for i in 128..256 {
            assert_eq!(
                bf16_bits_to_f32(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]])),
                0.0
            );
        }
    }
}
