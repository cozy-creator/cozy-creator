//! Real prompt-conditioned FLUX.2 handler (`xs-238` Track E).
//!
//! Wires `cozy-runtime`'s `ModelFamily::Flux2` execution to:
//! - Live `cozy-llama` IPC hidden-state extraction via [`crate::llm_client`]
//!   (`Flux2EncoderProfile::Dev` -> Mistral-Small-3.2 `[9, 19, 29]` `[1, 512, 15360]`;
//!   `Flux2EncoderProfile::Klein9B` -> Qwen3 `[8, 17, 26]` `[1, 512, 12288]`;
//!   `Flux2EncoderProfile::Klein4B` -> Qwen3 `[8, 17, 26]` `[1, 512, 7680]`)
//!   or precomputed `.safetensors` override (refusing silent fallback to random embeddings!).
//! - [`sdxl::vae::VaeDecoder`] (`AutoencoderKLFlux2`) + [`sdxl::vae::check_finite_rgb`] integrity
//!   gate + [`sdxl::png::encode_png_rgb`].

use std::path::{Path, PathBuf};

use sdxl::png::{encode_png_rgb, f32_chw_to_rgb_u8};
#[cfg(feature = "cuda")]
use sdxl::vae::VaeConfig;
use sdxl::vae::{VaeDecoder, VaeTileConfig, check_finite_rgb, flux2_unpatchify_bn_f32};
use strassen::ctx::StepCtx;
use strassen::{Error, Result};

use crate::llm_client::{
    CozyLlamaClient, ExtractedHiddenStates, Flux2EncoderProfile, LlmClientConfig,
    resolve_flux2_text_embeds_cached,
};
use crate::sdxl_app::upload_nchw_for_vae;

#[cfg(feature = "cuda")]
use std::io::Write;
#[cfg(feature = "cuda")]
use std::sync::Arc;
#[cfg(feature = "cuda")]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(feature = "cuda")]
use std::time::Instant;

#[cfg(feature = "cuda")]
use crate::server::{GeneratedImage, GenerationParams, WarmFlux2Runner, send_progress_frame};
#[cfg(feature = "cuda")]
use tensorfs::store::Checkpoint;

/// Fetch and validate real FLUX.2 prompt embeddings (`[512, 15360|12288|7680]` BF16) via
/// `cozy-llama` IPC (reusing `llm_cache` when provided) or precomputed `.safetensors` override.
pub fn prepare_flux2_conditioning_cached(
    variant_name: &str,
    prompt: &str,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&mut Option<CozyLlamaClient>>,
    precomputed_override: Option<&Path>,
) -> Result<(Flux2EncoderProfile, ExtractedHiddenStates)> {
    let profile = Flux2EncoderProfile::from_variant_name(variant_name);
    let hs = resolve_flux2_text_embeds_cached(
        llm_cfg,
        llm_cache,
        precomputed_override,
        prompt,
        profile,
    )?;
    if hs.seq_len != profile.target_seq_len() || hs.hidden_dim != profile.hidden_dim() {
        return Err(Error::Config(format!(
            "FLUX.2 ({profile:?}) text embeddings shape [{}, {}] != expected [{}, {}]",
            hs.seq_len,
            hs.hidden_dim,
            profile.target_seq_len(),
            profile.hidden_dim()
        )));
    }
    Ok((profile, hs))
}

/// Convenience wrapper for [`prepare_flux2_conditioning_cached`] without a persistent client cache.
pub fn prepare_flux2_conditioning(
    variant_name: &str,
    prompt: &str,
    llm_cfg: &LlmClientConfig,
    precomputed_override: Option<&Path>,
) -> Result<(Flux2EncoderProfile, ExtractedHiddenStates)> {
    prepare_flux2_conditioning_cached(variant_name, prompt, llm_cfg, None, precomputed_override)
}

/// Extract optional `hidden_states_path` override from a FLUX.2 request payload.
pub fn parse_flux2_precomputed_path(payload: &serde_json::Value) -> Option<PathBuf> {
    payload
        .as_object()?
        .get("hidden_states_path")
        .and_then(serde_json::Value::as_str)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

/// Decode unpacked or packed FLUX.2 latents through `AutoencoderKLFlux2` (`sdxl::vae::VaeDecoder`)
/// with the [`check_finite_rgb`] NaN/Inf gate and encode PNG RGB bytes.
#[allow(clippy::too_many_arguments)]
pub fn decode_flux2_latent_with_check_finite_rgb(
    vae_decoder: &VaeDecoder,
    ctx: &StepCtx,
    packed_latent_f32: &[f32],
    width: u32,
    height: u32,
    bn_mean: &[f32],
    bn_var: &[f32],
    bn_eps: f32,
    tile: VaeTileConfig,
) -> Result<Vec<u8>> {
    let patch_px = flux_2::FLUX2_PATCH_PX as usize;
    let h_p = (height as usize) / patch_px;
    let w_p = (width as usize) / patch_px;
    let unpacked = flux2_unpatchify_bn_f32(
        packed_latent_f32,
        Some(bn_mean),
        Some(bn_var),
        h_p,
        w_p,
        vae_decoder.config.latent_channels as usize,
        bn_eps,
    );
    let h_lat = h_p * 2;
    let w_lat = w_p * 2;
    let z = upload_nchw_for_vae(
        ctx,
        &unpacked,
        [1, vae_decoder.config.latent_channels as usize, h_lat, w_lat],
    )?;
    let decoded = vae_decoder.decode_tiled(ctx, &z, false, tile)?;
    let rgb_chw_f32 = ctx.to_host_f32(&decoded)?;
    check_finite_rgb(&rgb_chw_f32).map_err(|e| Error::Kernel(e.to_string()))?;
    let (rgb_u8, _stats) = f32_chw_to_rgb_u8(&rgb_chw_f32, width, height)
        .map_err(|e| Error::Kernel(e.to_string()))?;
    encode_png_rgb(&rgb_u8, width, height).map_err(|e| Error::Kernel(e.to_string()))
}

/// Live CUDA GPU execution for `ModelFamily::Flux2` wired to real `cozy-llama` hidden states +
/// `AutoencoderKLFlux2` (`sdxl::vae`) + `check_finite_rgb` integrity check!
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_flux2_real_gpu_pipeline<W: Write>(
    request_id: &str,
    variant_name: &str,
    primary_checkpoint: Arc<Checkpoint>,
    vae_checkpoint: Option<Arc<Checkpoint>>,
    warm_flux2: &mut Option<WarmFlux2Runner>,
    device: i32,
    vram_budget_bytes: u64,
    sidecar_path: &Path,
    params: &GenerationParams,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&mut Option<CozyLlamaClient>>,
    precomputed_override: Option<&Path>,
    cancel_flag: &AtomicBool,
    writer: &mut W,
) -> Result<(Vec<GeneratedImage>, bool, u64)> {
    use flux_2::runner::gpu::Flux2GpuRunner;
    use flux_2::runner::{AttnBackend, BenchWeightLane, Flux2BenchConfig, Flux2BenchVariant};
    use sdxl::vae::gpu::AutoencoderKlGpuDecoder;
    use strassen::engine::{Engine, EngineConfig};

    let vae_source_ck: Arc<Checkpoint> = if let Some(vck) = vae_checkpoint {
        vck
    } else if primary_checkpoint.header().component("vae").is_some() {
        Arc::clone(&primary_checkpoint)
    } else {
        return Err(Error::Config(
            "FLUX.2 checkpoint is missing required `vae` component and no companion VAE binding was provided in Load.models"
                .into(),
        ));
    };

    // Phase 0: Extract real prompt conditioning via `cozy-llama` (`[9, 19, 29]` for Dev,
    // `[8, 17, 26]` for Klein) or precomputed `.safetensors` override — refusing silent fake fallback!
    let (_profile, text_hs) = prepare_flux2_conditioning_cached(
        variant_name,
        &params.prompt,
        llm_cfg,
        llm_cache,
        precomputed_override,
    )?;

    let num_images = params.num_images.max(1);
    let txt_tokens = flux_2::FLUX2_MAX_TEXT_TOKENS;
    let bench_variant = match variant_name {
        "flux-2-klein-4b" => Flux2BenchVariant::Klein4B,
        "flux-2-klein-9b" => Flux2BenchVariant::Klein9B,
        _ => Flux2BenchVariant::Dev,
    };

    let mut denoised_latents: Vec<(u64, Vec<f32>)> = Vec::with_capacity(num_images as usize);
    let mut peak_vram_bytes = 0u64;
    let mut actual_per_img_steps = params.steps.max(1) as u64;

    // Phase 1: Denoise all batch images on the warm `Flux2GpuRunner`.
    for img_idx in 0..num_images {
        if cancel_flag.load(Ordering::Acquire) {
            return Ok((Vec::new(), true, peak_vram_bytes));
        }
        let img_seed = params.seed.wrapping_add(u64::from(img_idx));
        let cfg = Flux2BenchConfig {
            variant: bench_variant,
            store_path: None,
            store_cache_path: None,
            synthetic: false,
            sidecar_path: sidecar_path.to_path_buf(),
            device,
            width: params.width,
            height: params.height,
            text_tokens: txt_tokens,
            steps: params.steps,
            turbo: params.turbo,
            guidance: Some(params.guidance_scale),
            seed: img_seed,
            vram_limit_bytes: Some(vram_budget_bytes),
            use_vmm: true,
            use_graphs: true,
            attn_backend: AttnBackend::Auto,
            weight_lane: BenchWeightLane::Auto,
            load_inputs: None,
            dump_latent: None,
        };

        let reuse_warm = warm_flux2.as_ref().is_some_and(|w| {
            w.width == params.width
                && w.height == params.height
                && w.txt_tokens == (txt_tokens as usize)
        });
        if !reuse_warm {
            *warm_flux2 = None;
            let runner =
                Flux2GpuRunner::build_with_checkpoint(Some(Arc::clone(&primary_checkpoint)), &cfg)
                    .map_err(|e| Error::Config(e.to_string()))?;
            *warm_flux2 = Some(WarmFlux2Runner {
                width: params.width,
                height: params.height,
                txt_tokens: txt_tokens as usize,
                runner,
            });
        }

        let warm = warm_flux2
            .as_mut()
            .expect("warm FLUX.2 runner initialized above");
        let (_, _, img_tokens, t_tokens, in_c, txt_c) = warm.runner.dims();
        let expected_txt_bytes = t_tokens * (txt_c as usize) * 2;
        if text_hs.hidden_states_bf16.len() != expected_txt_bytes {
            return Err(Error::Config(format!(
                "FLUX.2 text embedding bytes ({}) != runner expectation ({expected_txt_bytes})",
                text_hs.hidden_states_bf16.len()
            )));
        }

        // Exact Box-Muller unit Gaussian `N(0, 1)` initial latent noise.
        let latent_bf16 = deterministic_gaussian_bf16(
            img_seed ^ 0x464c_5558_3200_0001,
            img_tokens * (in_c as usize),
            1.0,
        );
        warm.runner
            .set_inputs_bf16(&latent_bf16, &text_hs.hidden_states_bf16)
            .map_err(|e| Error::Config(e.to_string()))?;

        let mut io_err: Option<std::io::Error> = None;
        let denoise = warm
            .runner
            .run_with_progress(&cfg, Some(cancel_flag), |step, per_img_total, step_ms| {
                actual_per_img_steps = per_img_total.max(1) as u64;
                let total_steps_all = actual_per_img_steps * u64::from(num_images);
                let global_step = u64::from(img_idx) * actual_per_img_steps + (step as u64);
                if let Err(e) = send_progress_frame(
                    writer,
                    request_id,
                    "denoising",
                    global_step,
                    total_steps_all,
                    step_ms,
                    global_step,
                ) {
                    io_err = Some(e);
                    return Ok(false);
                }
                Ok(!cancel_flag.load(Ordering::Acquire))
            })
            .map_err(|e| Error::Config(e.to_string()))?;

        if let Some(e) = io_err {
            return Err(Error::Io(e));
        }
        if denoise.cancelled {
            return Ok((
                Vec::new(),
                true,
                peak_vram_bytes.max(denoise.report.peak_vram_bytes),
            ));
        }
        peak_vram_bytes = peak_vram_bytes.max(denoise.report.peak_vram_bytes);
        denoised_latents.push((img_seed, denoise.latent_f32));
    }

    if cancel_flag.load(Ordering::Acquire) {
        return Ok((Vec::new(), true, peak_vram_bytes));
    }

    // Phase 2: Under constrained VRAM budgets (< 24 GiB), release transformer + reclaim driver pages.
    const FLUX2_CORESIDENT_VAE_MIN_VRAM: u64 = 24 * 1024 * 1024 * 1024;
    if vram_budget_bytes < FLUX2_CORESIDENT_VAE_MIN_VRAM {
        *warm_flux2 = None;
        let _ = strassen::alloc::make_driver_room(device);
    }

    // Phase 3: Decode via `AutoencoderKLFlux2` (`sdxl::vae`) + `check_finite_rgb` integrity gate.
    let vae_engine = Engine::cuda(
        EngineConfig::new()
            .with_device(device)
            .with_sidecar_path(sidecar_path)
            .with_vmm_streaming(false),
    )?;
    let vae_decoder = AutoencoderKlGpuDecoder::from_checkpoint(vae_engine, vae_source_ck)
        .map_err(|e| Error::Config(format!("FLUX.2 VAE init: {e}")))?;

    let mut images = Vec::with_capacity(denoised_latents.len());
    let total_steps_all = actual_per_img_steps * u64::from(num_images);
    for (img_idx, (img_seed, latent_f32)) in denoised_latents.into_iter().enumerate() {
        if cancel_flag.load(Ordering::Acquire) {
            return Ok((Vec::new(), true, peak_vram_bytes));
        }
        let decode_t0 = Instant::now();
        // Verify denoised latents are finite before tiled decode (which also runs `check_finite_rgb`
        // over the actual decoded RGB float pixels).
        check_finite_rgb(&latent_f32).map_err(|e| Error::Kernel(format!("FLUX.2 latent: {e}")))?;
        let (rgb, vrep) = vae_decoder
            .decode_host_f32_tiled(&latent_f32, params.width, params.height, VaeTileConfig::default())
            .map_err(|e| Error::Config(format!("FLUX.2 VAE decode: {e}")))?;
        peak_vram_bytes = peak_vram_bytes.max(vrep.peak_vram_bytes);

        let png_bytes =
            encode_png_rgb(&rgb, params.width, params.height).map_err(|e| Error::Kernel(e.to_string()))?;
        let decode_ms = decode_t0.elapsed().as_secs_f64() * 1000.0;
        if cancel_flag.load(Ordering::Acquire) {
            return Ok((Vec::new(), true, peak_vram_bytes));
        }
        send_progress_frame(
            writer,
            request_id,
            "decoding",
            (img_idx as u64) + 1,
            u64::from(num_images),
            decode_ms,
            total_steps_all + (img_idx as u64) + 1,
        )?;
        images.push(GeneratedImage {
            png_bytes,
            width: params.width,
            height: params.height,
            seed: img_seed,
        });
    }

    let _ = VaeConfig::flux2();
    Ok((images, false, peak_vram_bytes))
}

#[cfg(feature = "cuda")]
fn deterministic_gaussian_bf16(seed: u64, count: usize, sigma: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * 2);
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    if state == 0 {
        state = 0x517c_c1b7_2722_0a95;
    }
    let mut next_u01 = || -> f64 {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let s = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
        (((s >> 11) as f64) + 0.5) / ((1u64 << 53) as f64)
    };
    let mut emitted = 0usize;
    while emitted < count {
        let u1 = next_u01();
        let u2 = next_u01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        let z0 = (r * theta.cos()) as f32 * sigma;
        let z1 = (r * theta.sin()) as f32 * sigma;
        out.extend_from_slice(&strassen::scheduler::f32_to_bf16_bits(z0).to_le_bytes());
        emitted += 1;
        if emitted < count {
            out.extend_from_slice(&strassen::scheduler::f32_to_bf16_bits(z1).to_le_bytes());
            emitted += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use platform::ipc::LocalListener;
    use strassen::engine::Engine;
    use strassen::kernels::QuantLane;

    use super::*;

    #[test]
    fn flux2_real_conditioning_via_cozy_llama_and_vae_decode_with_check_finite_rgb() {
        let dir = tempfile::tempdir().unwrap();

        // 1. FLUX.2 [dev] -> layers [9, 19, 29], [512, 15360].
        let sock_dev = dir.path().join("flux2-dev-llm.ipc");
        let listener_dev = LocalListener::bind(&sock_dev).unwrap();
        let srv_dev = crate::llm_client::tests::spawn_mock_cozy_llama_server(
            listener_dev,
            15_360,
            10,
            vec![1; 10],
            vec![9, 19, 29],
        );
        let cfg = LlmClientConfig {
            endpoint: Some(sock_dev),
            spool_root: Some(dir.path().to_path_buf()),
            ..LlmClientConfig::default()
        };
        let (profile, hs) =
            prepare_flux2_conditioning("flux-2-dev", "glass greenhouse in winter", &cfg, None)
                .unwrap();
        srv_dev.join().unwrap();
        assert_eq!(profile, Flux2EncoderProfile::Dev);
        assert_eq!(hs.seq_len, 512);
        assert_eq!(hs.hidden_dim, 15_360);
        assert_eq!(hs.captured_layers, vec!["l_out-9", "l_out-19", "l_out-29"]);

        // 2. FLUX.2 [klein-9b] -> layers [8, 17, 26], [512, 12288].
        let sock_k9 = dir.path().join("flux2-k9-llm.ipc");
        let listener_k9 = LocalListener::bind(&sock_k9).unwrap();
        let srv_k9 = crate::llm_client::tests::spawn_mock_cozy_llama_server(
            listener_k9,
            12_288,
            6,
            vec![1; 6],
            vec![8, 17, 26],
        );
        let cfg_k9 = LlmClientConfig {
            endpoint: Some(sock_k9),
            spool_root: Some(dir.path().to_path_buf()),
            ..LlmClientConfig::default()
        };
        let (profile_k9, hs_k9) =
            prepare_flux2_conditioning("flux-2-klein-9b", "paper lantern", &cfg_k9, None).unwrap();
        srv_k9.join().unwrap();
        assert_eq!(profile_k9, Flux2EncoderProfile::Klein9B);
        assert_eq!(hs_k9.hidden_dim, 12_288);

        // 3. Refuses silent fallback when no cozy-llama socket or precomputed file is set!
        assert!(
            prepare_flux2_conditioning(
                "flux-2-dev",
                "no endpoint",
                &LlmClientConfig::default(),
                None
            )
            .is_err()
        );

        // 4. AutoencoderKLFlux2 (`sdxl::vae`) unpatchify + tiled decode + `check_finite_rgb` + PNG!
        let engine = Engine::cpu(strassen::kernels::SmArch::Sm120);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 32 * 1024 * 1024).unwrap();
        let mut vae_cfg = sdxl::vae::VaeConfig::flux2();
        vae_cfg.block_out_channels = vec![8, 8]; // spatial scale = 2 (tiny CPU test)
        vae_cfg.layers_per_block = 1;
        vae_cfg.norm_num_groups = 4;
        vae_cfg.latent_channels = 8; // packed_c = 8 * 4 = 32
        let vw = strassen::v1::weights::WeightLoader::synthetic_on(
            Arc::clone(&engine),
            QuantLane::Bf16,
            55,
        );
        let vae_dec = VaeDecoder::load(vae_cfg.clone(), &vw).unwrap();

        // 2x2 patches -> 4x4 latent -> 8x8 RGB output (with scale=2).
        let packed_c = (vae_cfg.latent_channels as usize) * 4;
        let packed = vec![0.05f32; packed_c * 2 * 2];
        let bn_mean = vec![0.0f32; packed_c];
        let bn_var = vec![1.0f32; packed_c];
        let unpacked = flux2_unpatchify_bn_f32(
            &packed,
            Some(&bn_mean),
            Some(&bn_var),
            2,
            2,
            vae_cfg.latent_channels as usize,
            1e-4,
        );
        let z = ctx
            .from_host_f32(&unpacked, [1, vae_cfg.latent_channels as usize, 4, 4])
            .unwrap();
        let dec = vae_dec
            .decode_tiled(&ctx, &z, false, VaeTileConfig::new(4, 0).unwrap())
            .unwrap();
        let rgb_f32 = ctx.to_host_f32(&dec).unwrap();
        check_finite_rgb(&rgb_f32).unwrap();
        let (rgb_u8, _) = f32_chw_to_rgb_u8(&rgb_f32, 8, 8).unwrap();
        let png = encode_png_rgb(&rgb_u8, 8, 8).unwrap();
        assert_eq!(&png[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

        // Verify `check_finite_rgb` rejects NaN / Inf cleanly!
        assert!(check_finite_rgb(&[0.1, f32::NAN, 0.2]).is_err());
        assert!(check_finite_rgb(&[0.1, f32::INFINITY, 0.2]).is_err());
    }
}
