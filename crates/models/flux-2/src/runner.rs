//! End-to-end FLUX.2 DiT execution runner & parity I/O harness built cleanly on `strassen::v1`.
//!
//! Strictly `#![forbid(unsafe_code)]`, zero raw pointers, zero manual scratch structs.

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::{
    FLUX2_REFERENCE_TIME_STEP, FLUX2_ROPE_AXES_DIMS, FLUX2_ROPE_THETA, Flux2Config,
    grid_position_ids, text_position_ids,
};
use strassen::diffusion::{
    SinusoidalTimestepConfig, f32_to_bf16_bits, sinusoidal_timestep_embedding_bf16,
};
use strassen::{Error, Result};
use strassen_components::rope::flux2_4d_positions;

pub use strassen::kernels::{AttnBackend, BenchWeightLane};
pub use strassen::models::{LatentStats, read_peak_host_rss_bytes, summarize_bf16_latent};

/// FLUX.2 variant selector for `bench_flux2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Flux2BenchVariant {
    Klein4B,
    Klein9B,
    Dev,
}

impl Flux2BenchVariant {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "klein-4b" | "klein4b" | "4b" => Ok(Self::Klein4B),
            "klein-9b" | "klein9b" | "9b" => Ok(Self::Klein9B),
            "dev" | "flux-2-dev" | "32b" => Ok(Self::Dev),
            other => Err(Error::Config(format!(
                "unknown --variant {other:?}; expected klein-4b|klein-9b|dev"
            ))),
        }
    }

    pub fn config(self) -> Flux2Config {
        match self {
            Self::Klein4B => Flux2Config::klein_4b(),
            Self::Klein9B => Flux2Config::klein_9b(),
            Self::Dev => Flux2Config::dev(),
        }
    }
}

/// Configuration for a live GPU `bench_flux2` / `cozy-runtime` execution.
#[derive(Debug, Clone)]
pub struct Flux2BenchConfig {
    pub variant: Flux2BenchVariant,
    pub store_path: Option<PathBuf>,
    pub store_cache_path: Option<PathBuf>,
    pub synthetic: bool,
    pub sidecar_path: PathBuf,
    pub device: i32,
    pub width: u32,
    pub height: u32,
    pub text_tokens: u32,
    pub steps: usize,
    pub turbo: bool,
    pub guidance: Option<f32>,
    pub seed: u64,
    pub vram_limit_bytes: Option<u64>,
    pub use_vmm: bool,
    pub use_graphs: bool,
    pub attn_backend: AttnBackend,
    pub weight_lane: BenchWeightLane,
    pub load_inputs: Option<PathBuf>,
    pub dump_latent: Option<PathBuf>,
}

/// Optional `meta.json` inside `--load-inputs <dir>` for exact Python-vs-Rust parity runs.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct ParityInputMeta {
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub img_tokens: Option<usize>,
    pub txt_tokens: Option<usize>,
    pub in_channels: Option<u64>,
    pub joint_attention_dim: Option<u64>,
    pub steps: Option<usize>,
    pub guidance: Option<f32>,
    pub ids_dtype: Option<String>,
    pub sigmas: Option<Vec<f64>>,
    pub sigmas_dtype: Option<String>,
}

/// Loaded real-weight parity inputs from `--load-inputs <dir>`.
#[derive(Debug, Clone)]
pub struct LoadedParityInputs {
    pub width: u32,
    pub height: u32,
    pub img_tokens: usize,
    pub txt_tokens: usize,
    pub latent_bf16: Vec<u8>,
    pub text_embeds_bf16: Vec<u8>,
    pub rope_tables: Option<(Vec<f32>, Vec<f32>)>,
    pub sigmas: Option<Vec<f64>>,
    pub guidance: Option<f32>,
}

/// Load binary BF16/FP32 inputs (`latents.bin`, `txt_embeds.bin`, optional `img_ids.bin`,
/// `txt_ids.bin`, `sigmas.bin`, `meta.json`) from `dir` for numerical parity runs.
pub fn load_parity_inputs_dir(
    dir: &Path,
    cfg: &Flux2Config,
    fallback_width: u32,
    fallback_height: u32,
    fallback_txt_tokens: u32,
) -> Result<LoadedParityInputs> {
    if !dir.is_dir() {
        return Err(Error::Config(format!(
            "--load-inputs path {} is not a directory",
            dir.display()
        )));
    }
    let meta_path = dir.join("meta.json");
    let meta: ParityInputMeta = if meta_path.is_file() {
        serde_json::from_str(&fs::read_to_string(&meta_path)?)?
    } else {
        ParityInputMeta::default()
    };

    let width = meta.width.unwrap_or(fallback_width);
    let height = meta.height.unwrap_or(fallback_height);
    let img_tokens = meta.img_tokens.unwrap_or_else(|| {
        ((height / crate::FLUX2_PATCH_PX) as usize) * ((width / crate::FLUX2_PATCH_PX) as usize)
    });
    let txt_tokens = meta.txt_tokens.unwrap_or_else(|| fallback_txt_tokens.max(1) as usize);

    let latents_raw = fs::read(dir.join("latents.bin"))
        .map_err(|e| Error::Config(format!("failed to read latents.bin: {e}")))?;
    let latent_bf16 =
        decode_bf16_or_f32_to_bf16(&latents_raw, img_tokens * cfg.in_channels as usize, "latents.bin")?;

    let txt_raw = fs::read(dir.join("txt_embeds.bin"))
        .map_err(|e| Error::Config(format!("failed to read txt_embeds.bin: {e}")))?;
    let text_embeds_bf16 = decode_bf16_or_f32_to_bf16(
        &txt_raw,
        txt_tokens * cfg.joint_attention_dim as usize,
        "txt_embeds.bin",
    )?;

    let (img_ids_path, txt_ids_path) = (dir.join("img_ids.bin"), dir.join("txt_ids.bin"));
    let rope_tables = if img_ids_path.is_file() || txt_ids_path.is_file() {
        let dtype_hint = meta.ids_dtype.as_deref();
        let mut all_ids = Vec::with_capacity(txt_tokens + img_tokens);
        if txt_ids_path.is_file() {
            all_ids.extend(decode_position_ids(&fs::read(&txt_ids_path)?, txt_tokens, dtype_hint, "txt_ids.bin")?);
        } else {
            all_ids.extend(
                text_position_ids(txt_tokens as u32)
                    .into_iter()
                    .map(|p| [f64::from(p[0]), f64::from(p[1]), f64::from(p[2]), f64::from(p[3])]),
            );
        }
        if img_ids_path.is_file() {
            all_ids.extend(decode_position_ids(&fs::read(&img_ids_path)?, img_tokens, dtype_hint, "img_ids.bin")?);
        } else {
            let (rows, cols) = (height / crate::FLUX2_PATCH_PX, width / crate::FLUX2_PATCH_PX);
            all_ids.extend(
                grid_position_ids(rows, cols, 0)
                    .into_iter()
                    .map(|p| [f64::from(p[0]), f64::from(p[1]), f64::from(p[2]), f64::from(p[3])]),
            );
        }
        Some(build_flux2_rope_tables_from_ids(&all_ids))
    } else {
        None
    };

    let sigmas_path = dir.join("sigmas.bin");
    let sigmas = if sigmas_path.is_file() {
        Some(decode_sigmas(&fs::read(&sigmas_path)?, meta.sigmas_dtype.as_deref())?)
    } else {
        meta.sigmas
    };

    Ok(LoadedParityInputs {
        width,
        height,
        img_tokens,
        txt_tokens,
        latent_bf16,
        text_embeds_bf16,
        rope_tables,
        sigmas,
        guidance: meta.guidance,
    })
}

fn decode_bf16_or_f32_to_bf16(raw: &[u8], expected_elems: usize, label: &str) -> Result<Vec<u8>> {
    if raw.len() == expected_elems * 2 {
        Ok(raw.to_vec())
    } else if raw.len() == expected_elems * 4 {
        let mut out = Vec::with_capacity(expected_elems * 2);
        for &c in raw.as_chunks::<4>().0 {
            out.extend_from_slice(&f32_to_bf16_bits(f32::from_le_bytes(c)).to_le_bytes());
        }
        Ok(out)
    } else {
        Err(Error::Config(format!(
            "{label}: byte length {} does not match {expected_elems} BF16 or FP32 elements",
            raw.len()
        )))
    }
}

fn decode_position_ids(
    raw: &[u8],
    tokens: usize,
    dtype_hint: Option<&str>,
    label: &str,
) -> Result<Vec<[f64; 4]>> {
    let expected = tokens * 4;
    let hint = dtype_hint.unwrap_or("auto").to_ascii_lowercase();
    if raw.len() == expected * 8 || hint == "i64" || hint == "f64" {
        if raw.len() != expected * 8 {
            return Err(Error::Config(format!(
                "{label}: expected {} bytes for {tokens}x4 64-bit ids, got {}",
                expected * 8,
                raw.len()
            )));
        }
        return Ok(raw
            .as_chunks::<32>()
            .0
            .iter()
            .map(|row| {
                let mut vals = [0.0f64; 4];
                for (i, &b) in row.as_chunks::<8>().0.iter().enumerate() {
                    vals[i] = if hint == "f64" {
                        f64::from_le_bytes(b)
                    } else {
                        i64::from_le_bytes(b) as f64
                    };
                }
                vals
            })
            .collect());
    }
    if raw.len() == expected * 4 {
        return Ok(raw
            .as_chunks::<16>()
            .0
            .iter()
            .map(|row| {
                let mut vals = [0.0f64; 4];
                for (i, &b) in row.as_chunks::<4>().0.iter().enumerate() {
                    vals[i] = match hint.as_str() {
                        "i32" => f64::from(i32::from_le_bytes(b)),
                        "u32" => f64::from(u32::from_le_bytes(b)),
                        _ => f64::from(f32::from_le_bytes(b)),
                    };
                }
                vals
            })
            .collect());
    }
    Err(Error::Config(format!(
        "{label}: byte length {} does not match {tokens}x4 32-bit or 64-bit ids",
        raw.len()
    )))
}

fn decode_sigmas(raw: &[u8], dtype_hint: Option<&str>) -> Result<Vec<f64>> {
    if dtype_hint.unwrap_or("f32").eq_ignore_ascii_case("f64") {
        if !raw.len().is_multiple_of(8) || raw.len() < 16 {
            return Err(Error::Config(format!("sigmas.bin: invalid f64 byte length {}", raw.len())));
        }
        Ok(raw.as_chunks::<8>().0.iter().map(|&c| f64::from_le_bytes(c)).collect())
    } else {
        if !raw.len().is_multiple_of(4) || raw.len() < 8 {
            return Err(Error::Config(format!("sigmas.bin: invalid f32 byte length {}", raw.len())));
        }
        Ok(raw.as_chunks::<4>().0.iter().map(|&c| f64::from(f32::from_le_bytes(c))).collect())
    }
}

/// Timing & memory report produced by `Flux2GpuRunner::run_benchmark`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Flux2BenchReport {
    pub variant: String,
    pub sm_code: u32,
    pub weight_lane: String,
    pub attn_backend: String,
    pub streaming_mode: String,
    pub synthetic_weights: bool,
    pub use_vmm: bool,
    pub use_graphs: bool,
    pub width: u32,
    pub height: u32,
    pub img_tokens: usize,
    pub txt_tokens: usize,
    pub steps: usize,
    pub double_blocks: usize,
    pub single_blocks: usize,
    pub weight_bytes: u64,
    pub activation_bytes: u64,
    pub cublas_cached_plans: usize,
    pub process_init_ms: f64,
    pub disk_load_ms: f64,
    pub disk_bytes_read: u64,
    pub disk_gbps: f64,
    pub initial_upload_ms: f64,
    pub weight_setup_ms: f64,
    pub graph_capture_ms: f64,
    pub graph_capture_total_ms: f64,
    pub mean_double_block_capture_ms: f64,
    pub mean_single_block_capture_ms: f64,
    pub mean_double_block_ms: f64,
    pub mean_single_block_ms: f64,
    pub mean_double_block_replay_ms: f64,
    pub mean_single_block_replay_ms: f64,
    pub per_step_ms: Vec<f64>,
    pub step_ms: Vec<f64>,
    pub step0_ms: f64,
    pub steady_step_ms: f64,
    pub steady_state_step_ms: f64,
    pub total_denoise_ms: f64,
    pub h2d_bytes_moved: u64,
    pub per_step_h2d_bytes: Vec<u64>,
    pub evictions: u64,
    pub prefetch_hits: u64,
    pub prefetch_stall_ms: f64,
    pub peak_vram_bytes: u64,
    pub peak_vram_gib: f64,
    pub peak_vram_used_bytes: u64,
    pub total_vram_bytes: u64,
    pub peak_host_rss_bytes: u64,
    pub vmm_resident_bytes: Option<u64>,
    pub vmm_filled_bytes: Option<u64>,
    pub vmm_evictions: Option<u64>,
    pub vmm_leaked_pages: u64,
    pub active_regions_on_exit: usize,
    pub latent_stats: LatentStats,
    pub loaded_inputs_dir: Option<String>,
    pub dumped_latent_path: Option<String>,
}

/// Precompute BFL FLUX.2 4D RoPE `(cos, sin)` tables (`[seq_total, head_dim / 2]` in `f32`)
/// from 4D `(t, h, w, l)` coordinates with `axes_dims = [32, 32, 32, 32]`, `theta = 2000.0`.
pub fn build_flux2_rope_tables_from_ids(ids: &[[f64; 4]]) -> (Vec<f32>, Vec<f32>) {
    let half_dim: usize = FLUX2_ROPE_AXES_DIMS.iter().sum::<usize>() / 2;
    let mut cos_table = Vec::with_capacity(ids.len() * half_dim);
    let mut sin_table = Vec::with_capacity(ids.len() * half_dim);
    let axis_inv_freqs: Vec<Vec<f64>> = FLUX2_ROPE_AXES_DIMS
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
    let ids: Vec<[f64; 4]> =
        flux2_4d_positions(rows, cols, txt_len, ref_grids, FLUX2_REFERENCE_TIME_STEP)
            .into_iter()
            .map(|p| [f64::from(p[0]), f64::from(p[1]), f64::from(p[2]), f64::from(p[3])])
            .collect();
    build_flux2_rope_tables_from_ids(&ids)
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

#[cfg(test)]
mod tests {
    use strassen::diffusion::bf16_bits_to_f32;

    use super::*;
    use crate::Flux2Model;
    use strassen::weights::CheckpointResolver;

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
            assert_eq!(bf16_bits_to_f32(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]])), 1.0);
        }
        for i in 128..256 {
            assert_eq!(bf16_bits_to_f32(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]])), 0.0);
        }
    }

    #[test]
    fn synthetic_bf16_weights_pack_all_variants_cleanly() {
        for (variant, expected_blocks, expected_tensors) in [
            (Flux2BenchVariant::Klein4B, 25, 9 + 5 * 16 + 20 * 4),
            (Flux2BenchVariant::Klein9B, 32, 9 + 8 * 16 + 24 * 4),
            (Flux2BenchVariant::Dev, 56, 331),
        ] {
            let weights = CheckpointResolver::synthetic_bf16(&Flux2Model::new(variant.config())).unwrap();
            assert_eq!(weights.blocks.len(), expected_blocks);
            assert_eq!(weights.total_tensors, expected_tensors);
            assert_eq!(weights.pinned.aligned_bytes % 256, 0);
            for b in &weights.blocks {
                assert_eq!(b.aligned_bytes % 256, 0);
            }
        }
    }

    #[test]
    fn synthetic_int8_convrot_cuts_stored_weight_bytes_by_nearly_half() {
        let model = Flux2Model::klein_4b();
        let bf16 = CheckpointResolver::synthetic_bf16(&model).unwrap();
        let int8 = CheckpointResolver::synthetic_int8_convrot(&model).unwrap();
        assert_eq!(int8.blocks.len(), 25);
        assert_eq!(int8.dominant_lane, strassen::QuantLane::Int8ConvRot);
        assert!(int8.total_stored_bytes * 2 < bf16.total_stored_bytes * 11 / 10);
        for b in &int8.blocks {
            assert_eq!(b.aligned_bytes % 256, 0);
        }
    }

    #[test]
    fn loads_parity_inputs_dir_with_f32_and_bf16_tensors_and_sigmas() {
        let dir = std::env::temp_dir().join(format!("strassen_parity_inputs_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let cfg = Flux2Config::klein_4b();
        let (img_tokens, txt_tokens) = (4usize, 2usize);
        fs::write(
            dir.join("meta.json"),
            serde_json::json!({
                "width": 32, "height": 32, "img_tokens": img_tokens,
                "txt_tokens": txt_tokens, "ids_dtype": "i64", "guidance": null
            })
            .to_string(),
        )
        .unwrap();

        let lat_f32: Vec<u8> = (0..img_tokens * 128)
            .flat_map(|i| ((i as f32) * 0.01).to_le_bytes())
            .collect();
        fs::write(dir.join("latents.bin"), &lat_f32).unwrap();

        let txt_bf16: Vec<u8> = (0..txt_tokens * cfg.joint_attention_dim as usize)
            .flat_map(|_| f32_to_bf16_bits(0.25).to_le_bytes())
            .collect();
        fs::write(dir.join("txt_embeds.bin"), &txt_bf16).unwrap();

        let img_ids: Vec<u8> = grid_position_ids(2, 2, 0)
            .into_iter()
            .flatten()
            .flat_map(|v| i64::from(v).to_le_bytes())
            .collect();
        fs::write(dir.join("img_ids.bin"), &img_ids).unwrap();

        let txt_ids: Vec<u8> = text_position_ids(txt_tokens as u32)
            .into_iter()
            .flatten()
            .flat_map(|v| i64::from(v).to_le_bytes())
            .collect();
        fs::write(dir.join("txt_ids.bin"), &txt_ids).unwrap();

        let sig_bytes: Vec<u8> = [1.0f32, 0.75, 0.5, 0.25, 0.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        fs::write(dir.join("sigmas.bin"), &sig_bytes).unwrap();

        let loaded = load_parity_inputs_dir(&dir, &cfg, 1024, 1024, 512).unwrap();
        assert_eq!((loaded.width, loaded.height, loaded.img_tokens, loaded.txt_tokens), (32, 32, img_tokens, txt_tokens));
        assert_eq!(loaded.latent_bf16.len(), img_tokens * 128 * 2);
        assert_eq!(loaded.text_embeds_bf16.len(), txt_tokens * cfg.joint_attention_dim as usize * 2);
        let (cos, sin) = loaded.rope_tables.unwrap();
        assert_eq!((cos.len(), sin.len()), ((img_tokens + txt_tokens) * 64, (img_tokens + txt_tokens) * 64));
        assert_eq!(loaded.sigmas.unwrap(), vec![1.0, 0.75, 0.5, 0.25, 0.0]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn reads_linux_peak_host_rss_bytes() {
        let rss = read_peak_host_rss_bytes();
        #[cfg(target_os = "linux")]
        assert!(rss > 0, "expected non-zero Linux VmHWM RSS");
        let _ = rss;
    }

    #[test]
    fn attn_backend_and_weight_lane_resolve_per_sm_arch() {
        assert_eq!(AttnBackend::parse("auto").unwrap(), AttnBackend::Auto);
        assert_eq!(
            AttnBackend::parse("flash-attention").unwrap(),
            AttnBackend::FlashAttention
        );
        assert_eq!(AttnBackend::parse("cudnn").unwrap(), AttnBackend::Cudnn);
        assert_eq!(AttnBackend::parse("scalar").unwrap(), AttnBackend::Scalar);
        // Legacy aliases must be refused (xs-257: one pin value each, no aliases).
        assert!(AttnBackend::parse("fa2").is_err());
        assert!(AttnBackend::parse("cudnn9").is_err());
        // Ada (sm_89), Hopper (sm_90), and Blackwell (sm_100/103/120/121) prefer cuDNN 9 Flash
        // SDPA in auto mode when available (live RTX 5090 / 4090 / PRO 6000 benchmark proof vs
        // ComfyUI HEAD), falling back cleanly to SM80 PTX MMA FlashAttention-2 if cuDNN 9 is unavailable.
        for sm in [89, 90, 100, 103, 120, 121] {
            assert_eq!(AttnBackend::Auto.resolve(sm, true), AttnBackend::Cudnn);
            assert_eq!(
                AttnBackend::Auto.resolve(sm, false),
                AttnBackend::FlashAttention
            );
        }
        for sm in [80, 86] {
            assert_eq!(
                AttnBackend::Auto.resolve(sm, true),
                AttnBackend::FlashAttention
            );
            assert_eq!(
                AttnBackend::Auto.resolve(sm, false),
                AttnBackend::FlashAttention
            );
        }
        assert_eq!(AttnBackend::Cudnn.resolve(120, true), AttnBackend::Cudnn);
        assert_eq!(
            AttnBackend::Cudnn.resolve(120, false),
            AttnBackend::FlashAttention
        );
        assert!(BenchWeightLane::Auto.resolve_allow_int8(100, true));
        assert!(!BenchWeightLane::Auto.resolve_allow_int8(103, true));
        assert!(BenchWeightLane::Int8.resolve_allow_int8(100, true));
        assert!(BenchWeightLane::Auto.resolve_allow_int8(89, true));
        assert!(BenchWeightLane::Auto.resolve_allow_int8(120, true));
        assert!(!BenchWeightLane::Bf16.resolve_allow_int8(120, true));
    }
}
