//! Kandinsky 6.0 (Lite 3B & Pro 29B, MIT — native 44.1 kHz audio+video + lip-sync + VSR 2.0)
//! authored directly on `strassen::author::Net` + `CudaExecBackend` + `OomStepDownRunner`
//! (`#![forbid(unsafe_code)]`).
//!
//! Covers all 4 official TI2VA checkpoint variants plus VSR 2.0:
//! - **Lite 3B Base SFT** (`50` steps, CFG `5.0`, `audio_vae.scaling_factor = 0.5302`, 2,399 tensors)
//! - **Lite 3B PiFlow Distill** (`10` steps, CFG `1.0`, `n_grid = 10`, `audio_vae.scaling_factor = 0.417`, 2,399 tensors)
//! - **Pro 29B Base SFT** (`50` steps, CFG `5.0`, `audio_vae.scaling_factor = 0.5302`, 4,471 tensors)
//! - **Pro 29B PiFlow Distill** (`10` steps, CFG `1.0`, `n_grid = 10`, `audio_vae.scaling_factor = 0.417`, 4,471 tensors)
//! - **VSR 2.0 Distill** (`2` steps, `Kandinsky6SRTransformer3DModel`, 459 tensors)

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod audio;
pub mod clip;
pub mod config;
pub mod dit;
mod exec_support;
pub mod pipeline;
pub mod plugin;
pub mod sampler;
pub mod sr;
mod ulysses_dit;
pub mod video_vae;

use thiserror::Error;

/// Unified error type for `kandinsky-6`.
#[derive(Debug, Error)]
pub enum Kandinsky6Error {
    #[error("kandinsky-6 config error: {0}")]
    Config(String),
    #[error("kandinsky-6 sampler error: {0}")]
    Sampler(String),
    #[error("kandinsky-6 audio error: {0}")]
    Audio(String),
    #[error("strassen error: {0}")]
    Strassen(#[from] strassen::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, Kandinsky6Error>;

pub use audio::{
    MMAUDIO_VAE_CORE_TENSOR_COUNT, MMAUDIO_VOCODER_TENSOR_COUNT, MelConverter44k,
    MmaudioBigVganVocoder, MmaudioVae, MmaudioVaeConfig, MmaudioVocoderConfig,
    remove_mpconv1d_weight_norm_f32,
};
pub use clip::{
    CLIP_BOS_TOKEN_ID, CLIP_EOS_TOKEN_ID, CLIP_MAX_SEQUENCE_LENGTH, CLIP_VIT_L_TENSOR_COUNT,
    ClipTextConfig, ClipTextEncoder, ClipTokenizer, first_eos_or_argmax,
};
pub use config::{
    KANDINSKY6_AUDIO_DOWNSAMPLE_FACTOR, KANDINSKY6_AUDIO_SAMPLE_RATE,
    KANDINSKY6_AUDIO_VAE_COMPONENT, KANDINSKY6_AUDIO_VAE_SCALING_BASE,
    KANDINSKY6_AUDIO_VAE_SCALING_DISTILL, KANDINSKY6_BASE_DEFAULT_CFG,
    KANDINSKY6_BASE_DEFAULT_STEPS, KANDINSKY6_DEFAULT_FRAMES, KANDINSKY6_DEFAULT_HEIGHT,
    KANDINSKY6_DEFAULT_SHIFT, KANDINSKY6_DEFAULT_WIDTH, KANDINSKY6_DISTILL_DEFAULT_CFG,
    KANDINSKY6_DISTILL_DEFAULT_STEPS, KANDINSKY6_FPS, KANDINSKY6_LITE_TENSOR_COUNT,
    KANDINSKY6_PIFLOW_N_GRID, KANDINSKY6_PRO_TENSOR_COUNT, KANDINSKY6_QWEN_CROP_START,
    KANDINSKY6_SPATIAL_STRIDE, KANDINSKY6_TEXT_ENCODER_2_COMPONENT,
    KANDINSKY6_TEXT_ENCODER_COMPONENT, KANDINSKY6_TEXT_MAX_LEN, KANDINSKY6_TRANSFORMER_COMPONENT,
    KANDINSKY6_VAE_COMPONENT, KANDINSKY6_VAE_SPATIAL_STRIDE, KANDINSKY6_VAE_TEMPORAL_STRIDE,
    KANDINSKY6_VIDEO_VAE_SCALING_FACTOR, KANDINSKY6_VOCODER_COMPONENT, Kandinsky6Config,
    Kandinsky6Model, Kandinsky6Variant, audio_latent_frames, looks_like_kandinsky6_component,
    snap_video_frames, video_latent_frames,
};
pub use dit::{
    Kandinsky6Dit, Kandinsky6DitOutput, Kandinsky6StepGeometry, ProjectedTextCache,
    kandinsky6_step_forward, kandinsky6_text_proj_forward, patchify_visual_f32,
    record_kandinsky6_step_graph, record_kandinsky6_text_proj_graph, reshape_piflow_grid_first_f32,
    sinusoidal_time_embedding_f32, unpatchify_visual_f32,
};
pub use exec_support::{
    Kandinsky6WeightStore, compute_audio_1d_rope_f32, compute_text_1d_rope_f32,
    compute_video_3d_rope_f32, default_hw_budget,
};
pub use pipeline::{
    KANDINSKY6_EXPAND_MAX_TOKENS, KANDINSKY6_EXPAND_MEDIA_MARKER, KANDINSKY6_EXPAND_STOP_TOKENS,
    KANDINSKY6_QWEN_SYSTEM_PROMPT, Kandinsky6ConditioningMedia, Kandinsky6ExpandMode,
    Kandinsky6GenerateParams, Kandinsky6Mode, Kandinsky6Output, Kandinsky6Pipeline,
    Kandinsky6TextConditioning, build_visual_cond_input, format_kandinsky6_expand_prompt,
    format_kandinsky6_qwen_prompt, kandinsky6_expand_instruction_i2va,
    kandinsky6_expand_instruction_t2v, kandinsky6_expand_instruction_t2va,
    restore_tail_references_in_place, seeded_gaussian_f32, video_ncthw_f32_to_rgb8,
};
pub use plugin::{
    KANDINSKY6_MAX_DURATION_SECS, KANDINSKY6_MIN_DURATION_SECS, Kandinsky6GenerateInputs,
    Kandinsky6GenerateInputsFields, Kandinsky6Plugin, Kandinsky6Session, Kandinsky6UpscaleInputs,
    Kandinsky6UpscaleInputsFields, kandinsky6_text_encode_request, load_wav_mono_44k,
    resolve_kandinsky6_canvas,
};
pub use sampler::{
    DxPolicy, FlowMatchEulerSampler, PiflowSampler, PiflowSegment, shift_timestep, unwarp_timestep,
};
pub use sr::{
    KANDINSKY6_SR_DEFAULT_LQ_NOISE_SCALE, KANDINSKY6_SR_DEFAULT_MIN_OVERLAP,
    KANDINSKY6_SR_DEFAULT_SCALE, KANDINSKY6_SR_DEFAULT_SHIFT, KANDINSKY6_SR_DEFAULT_STEPS,
    KANDINSKY6_SR_LATENT_UPSCALER_COMPONENT, KANDINSKY6_SR_MAX_OUTPUT_SIDE,
    KANDINSKY6_SR_MAX_WINDOW_ACC_BYTES, KANDINSKY6_SR_TRANSFORMER_TENSOR_COUNT,
    KANDINSKY6_SR_VAE_SCALING_FACTOR, KANDINSKY6_SR_VAE_SEGMENT_FRAMES,
    KANDINSKY6_SR_VAE_SPATIAL_STRIDE, KANDINSKY6_SR_VAE_TEMPORAL_STRIDE,
    KANDINSKY6_SR_VAE_TENSOR_COUNT, KANDINSKY6_VSR_DEFAULT_REF, Kandinsky6SRConfig,
    Kandinsky6SRLatentUpscalerBank, Kandinsky6SRLatentUpscalerConfig, Kandinsky6SRModel,
    Kandinsky6SROutput, Kandinsky6SRParams, Kandinsky6SRPipeline, Kandinsky6SRTransformer3DModel,
    Kandinsky6SRVAE, Kandinsky6SRVaeConfig, looks_like_kandinsky6_sr_component,
    record_sr_step_graph, resolve_sr_output_geometry, select_sr_tile_size, sr_hann_window_2d,
    sr_step_forward, sr_tile_positions,
};
pub use video_vae::{
    AutoencoderKLHunyuanVideo, HUNYUAN_VIDEO_VAE_TENSOR_COUNT, HunyuanVideoVaeConfig,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, RwLock};
    use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet};
    use strassen::author::{
        MemoryWeightResolver, WeightSlot, compile_plan_for, encode_f32_slice,
    };
    use strassen::ctx::StepCtx;
    use strassen::engine::Engine;
    use strassen::exec::{
        CudaExecBackend, ExecTarget, HardwareBudget, LiveBackendConfig, OomStepDownRunner,
        ResidencyMode, ScheduleOp, WeightByteSource, WeightEncoding, compile_plan_ladder_prepared,
        verify_schedule,
    };
    use strassen::weights::WeightLoader;
    use strassen::{DType, DitArchitecture, QuantLane, SmArch};

    fn empty_loras() -> Arc<RwLock<Arc<LoraSet>>> {
        Arc::new(RwLock::new(LoraSet::empty_arc()))
    }

    fn resolver_for_config(cfg: &Kandinsky6Config, encoding: WeightEncoding) -> MemoryWeightResolver {
        let mut r = MemoryWeightResolver::new().with_strict_slots(true);
        for exp in cfg.expected_tensors() {
            let shape: Vec<usize> = exp.shape.iter().map(|&d| d as usize).collect();
            r.insert_shaped(WeightSlot::DEFAULT, &exp.key, shape, encoding)
                .expect("insert expected tensor");
        }
        r
    }

    #[test]
    fn canonical_configs_match_exact_upstream_tensor_counts_and_shapes() {
        let lite_base = Kandinsky6Config::lite_base();
        let lite_distill = Kandinsky6Config::lite_distill();
        let pro_base = Kandinsky6Config::pro_base();
        let pro_distill = Kandinsky6Config::pro_distill();

        for cfg in [&lite_base, &lite_distill, &pro_base, &pro_distill] {
            cfg.validate().expect("valid config");
        }
        assert_eq!(lite_base.expected_tensors().len(), KANDINSKY6_LITE_TENSOR_COUNT);
        assert_eq!(lite_distill.expected_tensors().len(), KANDINSKY6_LITE_TENSOR_COUNT);
        assert_eq!(pro_base.expected_tensors().len(), KANDINSKY6_PRO_TENSOR_COUNT);
        assert_eq!(pro_distill.expected_tensors().len(), KANDINSKY6_PRO_TENSOR_COUNT);

        // Verify swapped cross-gate modulation dimensions:
        // Lite: va_mod = 2*1792 + 896 = 4480, av_mod = 2*896 + 1792 = 3584.
        assert_eq!(lite_base.va_modulation_out_dim(), 4480);
        assert_eq!(lite_base.av_modulation_out_dim(), 3584);
        // Pro: va_mod = 2*4096 + 2048 = 10240, av_mod = 2*2048 + 4096 = 8192.
        assert_eq!(pro_base.va_modulation_out_dim(), 10240);
        assert_eq!(pro_base.av_modulation_out_dim(), 8192);

        // Verify per-variant audio VAE scaling factors (0.5302 base vs 0.417 distill).
        assert!((lite_base.audio_vae_scaling_factor - 0.5302).abs() < 1e-9);
        assert!((lite_distill.audio_vae_scaling_factor - 0.417).abs() < 1e-9);
        assert!((pro_base.audio_vae_scaling_factor - 0.5302).abs() < 1e-9);
        assert!((pro_distill.audio_vae_scaling_factor - 0.417).abs() < 1e-9);

        // Verify 5s @ 24fps audio latent length formula: 31 latent frames -> 218 audio frames.
        assert_eq!(video_latent_frames(121), 31);
        assert_eq!(audio_latent_frames(31, 24.0), 218);

        // Verify DitArchitecture contract.
        let model = Kandinsky6Model::new(lite_distill.clone()).unwrap();
        assert_eq!(model.family(), "kandinsky-6");
        assert_eq!(model.block_groups().len(), 1 + 32);
    }

    #[test]
    fn canonical_manifest_counts_for_vae_audio_vocoder_and_clip() {
        let vae = AutoencoderKLHunyuanVideo::load(
            &HunyuanVideoVaeConfig::canonical(),
            WeightLoader::manifest(),
        )
        .expect("vae manifest");
        assert_eq!(vae.manifest().weights.len(), HUNYUAN_VIDEO_VAE_TENSOR_COUNT);

        let avae = MmaudioVae::load(
            &MmaudioVaeConfig::canonical(KANDINSKY6_AUDIO_VAE_SCALING_DISTILL),
            WeightLoader::manifest(),
        )
        .expect("audio vae manifest");
        assert_eq!(avae.manifest().weights.len(), MMAUDIO_VAE_CORE_TENSOR_COUNT);

        let voc = MmaudioBigVganVocoder::load(
            &MmaudioVocoderConfig::canonical_44k(),
            WeightLoader::manifest(),
        )
        .expect("vocoder manifest");
        assert_eq!(voc.manifest().weights.len(), MMAUDIO_VOCODER_TENSOR_COUNT);

        let clip = ClipTextEncoder::load(&ClipTextConfig::vit_l_14(), WeightLoader::manifest())
            .expect("clip manifest");
        assert_eq!(clip.manifest().weights.len(), CLIP_VIT_L_TENSOR_COUNT);
    }

    #[test]
    fn piflow_and_euler_samplers_match_upstream_math() {
        // 1. Shift / unwarp roundtrip
        for t in [0.0, 0.1, 0.5, 0.85, 1.0] {
            let s = shift_timestep(t, 5.0);
            let t_back = unwarp_timestep(s, 5.0);
            assert!((t - t_back).abs() < 1e-12, "shift/unwarp roundtrip failed at {t}");
        }

        // 2. PiFlow 10-step segment math (`final_step_size_scale = 0.5`, base_seg = 1/9.5)
        let pf = PiflowSampler::default_kandinsky6();
        let segs = pf.segments(10).unwrap();
        assert_eq!(segs.len(), 10);
        assert!((segs[0].tau_src - 1.0).abs() < 1e-12);
        assert!((segs[0].segment_size - 1.0 / 9.5).abs() < 1e-12);
        assert!((segs[9].segment_size - 0.5 / 9.5).abs() < 1e-12);
        assert!((segs[9].tau_dst - pf.eps).abs() < 1e-12);

        // Exact recovery test: constant velocity u = (x - x0) / sigma_src converges to x0.
        let x0 = [0.25f32, -0.75, 1.5, 0.0];
        let x1 = [-1.0f32, 0.5, 0.25, 2.0];
        let mut x = x1.to_vec();
        let n_grid = 10;
        let mut u_grid = vec![0.0f32; n_grid * x0.len()];
        for seg in &segs {
            for g in 0..n_grid {
                for i in 0..x0.len() {
                    u_grid[g * x0.len() + i] = (x[i] - x0[i]) / (seg.sigma_src as f32);
                }
            }
            pf.step_segment(&mut x, &u_grid, n_grid, seg).unwrap();
        }
        for i in 0..x0.len() {
            assert!(
                (x[i] - x0[i]).abs() < 1e-3,
                "PiFlow constant-velocity recovery mismatch at {i}: got {}, want {}",
                x[i],
                x0[i]
            );
        }

        // 3. Base FlowMatch Euler 50-step CFG blend & exact recovery
        let euler = FlowMatchEulerSampler::default_kandinsky6();
        let sigmas = euler.sigmas(50);
        assert_eq!(sigmas.len(), 51);
        assert!((sigmas[0] - 1.0).abs() < 1e-12);
        assert!(sigmas[50].abs() < 1e-12);
        let blended = FlowMatchEulerSampler::cfg_blend(&[2.0, 4.0], &[1.0, 1.0], 5.0).unwrap();
        assert_eq!(blended, vec![6.0, 16.0]);
    }

    #[test]
    fn crossdit_tiny_forward_verifies_base_piflow_swapped_gates_and_double_ln() {
        let engine = Engine::cpu(SmArch::Sm90);

        // 1. Base CrossDiT (non-PiFlow): T2AV fused + T2V video-only.
        let cfg_base = Kandinsky6Config::tiny_for_test(false);
        let mut dit_base = Kandinsky6Dit::synthetic(
            Arc::clone(&engine),
            cfg_base.clone(),
            11,
            DType::Bf16,
            empty_loras(),
            false,
        )
        .expect("load tiny base dit");
        assert_eq!(dit_base.manifest().weights.len(), cfg_base.expected_tensors().len());

        let qwen = vec![0.1_f32; 4 * cfg_base.in_text_dim];
        let clip = vec![0.2_f32; cfg_base.in_text_dim2];
        let proj = dit_base.project_text_f32(&qwen, 1, 4, &clip).unwrap();

        let vis_in = vec![0.05_f32; 2 * 4 * 4 * cfg_base.visual_input_channels()];
        let aud_in = vec![-0.05_f32; 5 * cfg_base.in_audio_dim];
        let (vis_cos, vis_sin) =
            compute_video_3d_rope_f32(2, 2, 2, cfg_base.axes_dims, cfg_base.scale_factor, 0)
                .unwrap();
        let (aud_cos, aud_sin) =
            compute_audio_1d_rope_f32(5, cfg_base.head_dim_a(), cfg_base.audio_freqs_scaling)
                .unwrap();
        let (txt_cos_v, txt_sin_v) = compute_text_1d_rope_f32(4, cfg_base.head_dim()).unwrap();
        let (txt_cos_a, txt_sin_a) = compute_text_1d_rope_f32(4, cfg_base.head_dim_a()).unwrap();

        let out_av = dit_base
            .forward_step_f32(
                Some((&vis_in, [1, 2, 4, 4, cfg_base.visual_input_channels()])),
                Some((&aud_in, [1, 5, cfg_base.in_audio_dim])),
                &proj,
                &[500.0],
                &[500.0],
                Some((&vis_cos, &vis_sin)),
                Some((&aud_cos, &aud_sin)),
                Some((&txt_cos_v, &txt_sin_v)),
                Some((&txt_cos_a, &txt_sin_a)),
                None,
            )
            .expect("base T2AV forward");
        assert_eq!(
            out_av.video_shape.as_deref(),
            Some(&[1, 2, 4, 4, cfg_base.out_visual_dim][..])
        );
        assert_eq!(
            out_av.audio_shape.as_deref(),
            Some(&[1, 5, cfg_base.out_audio_dim][..])
        );
        assert!(out_av.video.as_ref().unwrap().iter().all(|v| v.is_finite()));
        assert!(out_av.audio.as_ref().unwrap().iter().all(|v| v.is_finite()));

        // Video-only (T2V) forward (`x_audio = None`).
        let out_v = dit_base
            .forward_step_f32(
                Some((&vis_in, [1, 2, 4, 4, cfg_base.visual_input_channels()])),
                None,
                &proj,
                &[500.0],
                &[0.0],
                Some((&vis_cos, &vis_sin)),
                None,
                Some((&txt_cos_v, &txt_sin_v)),
                None,
                None,
            )
            .expect("base T2V forward");
        assert!(out_v.video.is_some());
        assert!(out_v.audio.is_none());

        // 2. PiFlow Distill CrossDiT (`n_grid = 4`): outputs [1, 4, T, H, W, C_v] & [1, 4, A, C_a]
        //    plus I2AV tail conditioning (`visual_token_type_ids = [0, 0, 1]`).
        let cfg_pf = Kandinsky6Config::tiny_for_test(true);
        let mut dit_pf = Kandinsky6Dit::synthetic(
            Arc::clone(&engine),
            cfg_pf.clone(),
            17,
            DType::Bf16,
            empty_loras(),
            false,
        )
        .expect("load tiny piflow dit");
        let proj_pf = dit_pf.project_text_f32(&qwen, 1, 4, &clip).unwrap();
        let vis_tail = vec![0.05_f32; 3 * 4 * 4 * cfg_pf.visual_input_channels()];
        let (vis_cos_tail, vis_sin_tail) =
            compute_video_3d_rope_f32(2, 2, 2, cfg_pf.axes_dims, cfg_pf.scale_factor, 1).unwrap();
        let out_pf = dit_pf
            .forward_step_f32(
                Some((&vis_tail, [1, 3, 4, 4, cfg_pf.visual_input_channels()])),
                Some((&aud_in, [1, 5, cfg_pf.in_audio_dim])),
                &proj_pf,
                &[800.0],
                &[800.0],
                Some((&vis_cos_tail, &vis_sin_tail)),
                Some((&aud_cos, &aud_sin)),
                Some((&txt_cos_v, &txt_sin_v)),
                Some((&txt_cos_a, &txt_sin_a)),
                Some(&[0, 0, 1]),
            )
            .expect("piflow I2AV forward");
        assert_eq!(
            out_pf.video_shape.as_deref(),
            Some(&[1, 4, 3, 4, 4, cfg_pf.in_visual_dim][..])
        );
        assert_eq!(
            out_pf.audio_shape.as_deref(),
            Some(&[1, 4, 5, cfg_pf.in_audio_dim][..])
        );
    }

    #[test]
    fn video_vae_audio_vae_bigvgan_and_clip_tiny_forward() {
        let engine = Engine::cpu(SmArch::Sm90);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024).unwrap();

        // 1. AutoencoderKLHunyuanVideo encode + decode
        let vcfg = HunyuanVideoVaeConfig::tiny_for_test();
        let vae = AutoencoderKLHunyuanVideo::load(
            &vcfg,
            WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 21),
        )
        .expect("load tiny video vae");
        let vid = ctx
            .from_host_f32(&vec![0.1; 3 * 5 * 16 * 16], [1, 3, 5, 16, 16])
            .unwrap();
        let lat = vae.encode(&ctx, &vid).expect("vae encode");
        assert_eq!(lat.shape(), &[1, vcfg.latent_channels, 2, 2, 2]);
        let dec = vae.decode(&ctx, &lat).expect("vae decode");
        assert_eq!(dec.shape(), &[1, 3, 5, 16, 16]);
        let dec_vals = ctx.to_host_f32(&dec).unwrap();
        assert!(dec_vals.iter().all(|v| v.is_finite() && *v >= -1.0 && *v <= 1.0));

        // 2. MMAudioVAE 1D EDM2 encode + decode + BigVGAN v2 vocoder
        let acfg = MmaudioVaeConfig::tiny_for_test();
        let avae = MmaudioVae::load(
            &acfg,
            WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 23),
        )
        .expect("load tiny audio vae");
        let mel = ctx
            .from_host_f32(&vec![0.2; acfg.data_dim * 8], [1, acfg.data_dim, 8])
            .unwrap();
        let alat = avae.encode_mel(&ctx, &mel).expect("audio encode");
        assert_eq!(alat.shape(), &[1, 4, acfg.embed_dim]);
        let mel_rec = avae.decode_to_mel(&ctx, &alat).expect("audio decode");
        assert_eq!(mel_rec.shape(), &[1, acfg.data_dim, 8]);

        let voc_cfg = MmaudioVocoderConfig::tiny_for_test();
        let voc = MmaudioBigVganVocoder::load(
            &voc_cfg,
            WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 29),
        )
        .expect("load tiny bigvgan");
        let wav = voc.forward(&ctx, &mel_rec).expect("vocoder forward");
        assert_eq!(wav.shape(), &[1, 1, 8 * voc_cfg.total_upsample_factor()]);
        let wav_vals = ctx.to_host_f32(&wav).unwrap();
        assert!(wav_vals.iter().all(|v| v.is_finite() && *v >= -1.0 && *v <= 1.0));

        // 3. MelConverter44k pure-Rust STFT -> log-mel
        let mc = MelConverter44k::analytical_44k();
        let sine: Vec<f32> = (0..4096)
            .map(|i| (440.0 * 2.0 * std::f32::consts::PI * (i as f32) / 44100.0).sin() * 0.5)
            .collect();
        let (log_mel, frames) = mc.waveform_to_log_mel(&sine).expect("mel convert");
        assert_eq!(log_mel.len(), 128 * frames);
        assert!(log_mel.iter().all(|v| v.is_finite()));

        // 4. CLIP ViT-L/14 pooler_output
        let ccfg = ClipTextConfig::tiny_for_test();
        let clip = ClipTextEncoder::load(
            &ccfg,
            WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 31),
        )
        .expect("load tiny clip");
        let (last_h, pooled) = clip
            .forward(&ctx, &[vec![1, 5, 9, 2, 2, 2]], Some(&[3]))
            .expect("clip forward");
        assert_eq!(last_h.shape(), &[1, 6, ccfg.hidden_size]);
        assert_eq!(pooled.shape(), &[1, ccfg.hidden_size]);
    }

    #[test]
    fn pipeline_e2e_runs_t2av_i2av_and_a2v_lipsync_modes() {
        let engine = Engine::cpu(SmArch::Sm90);
        let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024).unwrap();

        let cfg = Kandinsky6Config::tiny_for_test(true);
        let dit = Kandinsky6Dit::synthetic(
            Arc::clone(&engine),
            cfg.clone(),
            41,
            DType::Bf16,
            empty_loras(),
            false,
        )
        .unwrap();
        let vae = AutoencoderKLHunyuanVideo::load(
            &HunyuanVideoVaeConfig::tiny_for_test(),
            WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 43),
        )
        .unwrap();
        let avae = MmaudioVae::load(
            &MmaudioVaeConfig::tiny_for_test(),
            WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 47),
        )
        .unwrap();
        let voc = MmaudioBigVganVocoder::load(
            &MmaudioVocoderConfig::tiny_for_test(),
            WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 53),
        )
        .unwrap();

        let mut pipe = Kandinsky6Pipeline::new(dit, Some(vae), Some(avae), Some(voc), None);

        let text = Kandinsky6TextConditioning {
            qwen_embeds: ctx
                .from_host_f32(&vec![0.1; 4 * cfg.in_text_dim], [1, 4, cfg.in_text_dim])
                .unwrap(),
            clip_pooled: ctx
                .from_host_f32(&vec![0.1; cfg.in_text_dim2], [1, cfg.in_text_dim2])
                .unwrap(),
            attention_mask: None,
            neg_qwen_embeds: None,
            neg_clip_pooled: None,
            neg_attention_mask: None,
        };

        // 1. T2AV (2 steps, 16x16x5 -> 2x2x2 latent, 4 audio frames)
        let mut steps_seen = 0usize;
        let t2av = pipe
            .generate(
                &mut ctx,
                &Kandinsky6GenerateParams {
                    mode: Kandinsky6Mode::T2av,
                    width: 16,
                    height: 16,
                    num_frames: 5,
                    fps: 24.0,
                    steps: 2,
                    guidance_scale: 1.0,
                    shift: 5.0,
                    seed: 7,
                    decode_video: true,
                    decode_audio: true,
                },
                &text,
                &Kandinsky6ConditioningMedia::default(),
                |_, _| steps_seen += 1,
            )
            .expect("T2AV pipeline");
        assert_eq!(steps_seen, 2);
        assert_eq!(t2av.video_rgb8.as_ref().unwrap().len(), 5 * 16 * 16 * 3);
        assert!(!t2av.audio_pcm_f32.as_ref().unwrap().is_empty());

        // 2. I2AV (`tail_cond_first_frame` with 1 pre-encoded ref frame)
        let ref_img_lat = ctx
            .from_host_f32(
                &vec![0.3; 2 * 2 * cfg.in_visual_dim],
                [1, 1, 2, 2, cfg.in_visual_dim],
            )
            .unwrap();
        let i2av = pipe
            .generate(
                &mut ctx,
                &Kandinsky6GenerateParams {
                    mode: Kandinsky6Mode::I2av,
                    width: 16,
                    height: 16,
                    num_frames: 5,
                    fps: 24.0,
                    steps: 2,
                    guidance_scale: 1.0,
                    shift: 5.0,
                    seed: 9,
                    decode_video: false,
                    decode_audio: false,
                },
                &text,
                &Kandinsky6ConditioningMedia {
                    ref_image_latents: Some(ref_img_lat),
                    ..Default::default()
                },
                |_, _| {},
            )
            .expect("I2AV pipeline");
        assert_eq!(i2av.video_latent_shape, [1, 2, 2, 2, cfg.in_visual_dim]);

        // 3. A2V lip-sync: clean audio latent MUST remain byte-identical (frozen at t_a = 0.0)!
        let clean_audio = vec![0.42f32; 4 * cfg.in_audio_dim];
        let ref_aud_lat = ctx
            .from_host_f32(&clean_audio, [1, 4, cfg.in_audio_dim])
            .unwrap();
        let a2v = pipe
            .generate(
                &mut ctx,
                &Kandinsky6GenerateParams {
                    mode: Kandinsky6Mode::A2v,
                    width: 16,
                    height: 16,
                    num_frames: 5,
                    fps: 24.0,
                    steps: 2,
                    guidance_scale: 1.0,
                    shift: 5.0,
                    seed: 13,
                    decode_video: false,
                    decode_audio: false,
                },
                &text,
                &Kandinsky6ConditioningMedia {
                    ref_audio_latent: Some(ref_aud_lat),
                    ..Default::default()
                },
                |_, _| {},
            )
            .expect("A2V lip-sync pipeline");
        assert_eq!(a2v.audio_latents.as_ref().unwrap(), &clean_audio);

        // Verify exact upstream prompt template spelling ("promt", "scren").
        let formatted = format_kandinsky6_qwen_prompt("A dog says <S>Hello<E>");
        assert!(formatted.contains("You are a promt engineer."));
        assert!(formatted.contains("video game or scren content."));
        assert!(formatted.ends_with("<|im_start|>user\nA dog says <S>Hello<E><|im_end|>"));
    }

    #[test]
    fn video_vae_upsample_factors_match_diffusers_and_tiling_roundtrips() {
        let canon = HunyuanVideoVaeConfig::canonical();
        assert_eq!(canon.downsample_strides(0), Some((1, 2, 2)));
        assert_eq!(canon.downsample_strides(1), Some((2, 2, 2)));
        assert_eq!(canon.downsample_strides(2), Some((2, 2, 2)));
        assert_eq!(canon.downsample_strides(3), None);

        assert_eq!(canon.upsample_factors(0), Some((1, 2, 2)));
        assert_eq!(canon.upsample_factors(1), Some((2, 2, 2)));
        assert_eq!(canon.upsample_factors(2), Some((2, 2, 2)));
        assert_eq!(canon.upsample_factors(3), None);

        let engine = Engine::cpu(SmArch::Sm90);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024).unwrap();
        let vcfg = HunyuanVideoVaeConfig::tiny_for_test();
        let vae = AutoencoderKLHunyuanVideo::load(
            &vcfg,
            WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 17),
        )
        .expect("tiny video VAE");

        let z_vals = vec![0.1f32; vcfg.latent_channels * 4 * 4 * 4];
        let z = ctx
            .from_host_f32(&z_vals, [1, vcfg.latent_channels, 4, 4, 4])
            .unwrap();
        let dec_tiled = vae.decode_tiled(&ctx, &z, 3, 1, 3, 1).expect("tiled decode");
        assert_eq!(dec_tiled.shape(), &[1, 3, 13, 32, 32]);
        assert!(
            ctx.to_host_f32(&dec_tiled)
                .unwrap()
                .iter()
                .all(|v| v.is_finite() && *v >= -1.0 && *v <= 1.0)
        );

        let enc_tiled = vae
            .encode_tiled(&ctx, &dec_tiled, 3, 1, 3, 1)
            .expect("tiled encode");
        assert_eq!(enc_tiled.shape(), &[1, vcfg.latent_channels, 4, 4, 4]);
        assert!(ctx.to_host_f32(&enc_tiled).unwrap().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn base_cfg_handles_differing_prompt_lengths_padded_masks_and_v2a_mode() {
        let engine = Engine::cpu(SmArch::Sm90);
        let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024).unwrap();
        let cfg = Kandinsky6Config::tiny_for_test(false); // Base SFT (CFG-capable)
        let dit = Kandinsky6Dit::synthetic(
            Arc::clone(&engine),
            cfg.clone(),
            77,
            DType::Bf16,
            empty_loras(),
            false,
        )
        .expect("tiny Base CrossDiT");
        let mut pipe = Kandinsky6Pipeline::new(dit, None, None, None, None);

        let pos_q = ctx
            .from_host_f32(&vec![0.1f32; 7 * cfg.in_text_dim], [1, 7, cfg.in_text_dim])
            .unwrap();
        let neg_q = ctx
            .from_host_f32(&vec![-0.05f32; 3 * cfg.in_text_dim], [1, 3, cfg.in_text_dim])
            .unwrap();
        let pos_c = ctx
            .from_host_f32(&vec![0.2f32; cfg.in_text_dim2], [1, cfg.in_text_dim2])
            .unwrap();
        let neg_c = ctx
            .from_host_f32(&vec![0.0f32; cfg.in_text_dim2], [1, cfg.in_text_dim2])
            .unwrap();

        let text = Kandinsky6TextConditioning {
            qwen_embeds: pos_q,
            clip_pooled: pos_c,
            attention_mask: Some(vec![vec![true, true, true, true, true, false, false]]),
            neg_qwen_embeds: Some(neg_q),
            neg_clip_pooled: Some(neg_c),
            neg_attention_mask: Some(vec![vec![true, true, false]]),
        };

        let out = pipe
            .generate(
                &mut ctx,
                &Kandinsky6GenerateParams {
                    mode: Kandinsky6Mode::T2av,
                    width: 16,
                    height: 16,
                    num_frames: 5,
                    fps: 24.0,
                    steps: 2,
                    guidance_scale: 3.5,
                    shift: 5.0,
                    seed: 19,
                    decode_video: false,
                    decode_audio: false,
                },
                &text,
                &Kandinsky6ConditioningMedia::default(),
                |_, _| {},
            )
            .expect("Base CFG with mismatched pos/neg prompt lengths must succeed");
        assert!(out.video_latents.iter().all(|v| v.is_finite()));
        assert!(out.audio_latents.as_ref().unwrap().iter().all(|v| v.is_finite()));

        // V2A mode: clean video latent held frozen at t_v = 0.0, audio denoised!
        let clean_video = vec![0.33f32; 2 * 2 * 2 * cfg.in_visual_dim];
        let ref_vid_lat = ctx
            .from_host_f32(&clean_video, [1, 2, 2, 2, cfg.in_visual_dim])
            .unwrap();
        let v2a = pipe
            .generate(
                &mut ctx,
                &Kandinsky6GenerateParams {
                    mode: Kandinsky6Mode::V2a,
                    width: 16,
                    height: 16,
                    num_frames: 5,
                    fps: 24.0,
                    steps: 2,
                    guidance_scale: 3.5,
                    shift: 5.0,
                    seed: 23,
                    decode_video: false,
                    decode_audio: false,
                },
                &text,
                &Kandinsky6ConditioningMedia {
                    ref_video_latent: Some(ref_vid_lat),
                    ..Default::default()
                },
                |_, _| {},
            )
            .expect("V2A foley pipeline");
        assert_eq!(v2a.video_latents, clean_video);
        assert!(v2a.audio_latents.as_ref().unwrap().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn projected_text_cache_is_immutable_across_steps() {
        let engine = Engine::cpu(SmArch::Sm90);
        let cfg = Kandinsky6Config::tiny_for_test(true);
        let mut dit = Kandinsky6Dit::synthetic(
            Arc::clone(&engine),
            cfg.clone(),
            99,
            DType::Bf16,
            empty_loras(),
            false,
        )
        .expect("tiny PiFlow CrossDiT");

        let qwen = vec![0.25_f32; 4 * cfg.in_text_dim];
        let clip = vec![-0.15_f32; cfg.in_text_dim2];
        let proj = dit.project_text_f32(&qwen, 1, 4, &clip).unwrap();
        let proj_before = proj.clone();

        let xv = vec![0.1_f32; 2 * 2 * 2 * cfg.visual_input_channels()];
        let xa = vec![-0.1_f32; 3 * cfg.in_audio_dim];
        let (vrc, vrs) =
            compute_video_3d_rope_f32(2, 1, 1, cfg.axes_dims, cfg.scale_factor, 0).unwrap();
        let (arc, ars) =
            compute_audio_1d_rope_f32(3, cfg.head_dim_a(), cfg.audio_freqs_scaling).unwrap();
        let (trvc, trvs) = compute_text_1d_rope_f32(4, cfg.head_dim()).unwrap();
        let (trac, tras) = compute_text_1d_rope_f32(4, cfg.head_dim_a()).unwrap();

        let out_a = dit
            .forward_step_f32(
                Some((&xv, [1, 2, 2, 2, cfg.visual_input_channels()])),
                Some((&xa, [1, 3, cfg.in_audio_dim])),
                &proj,
                &[1000.0],
                &[1000.0],
                Some((&vrc, &vrs)),
                Some((&arc, &ars)),
                Some((&trvc, &trvs)),
                Some((&trac, &tras)),
                None,
            )
            .unwrap();
        let out_b = dit
            .forward_step_f32(
                Some((&xv, [1, 2, 2, 2, cfg.visual_input_channels()])),
                Some((&xa, [1, 3, cfg.in_audio_dim])),
                &proj,
                &[1000.0],
                &[1000.0],
                Some((&vrc, &vrs)),
                Some((&arc, &ars)),
                Some((&trvc, &trvs)),
                Some((&trac, &tras)),
                None,
            )
            .unwrap();

        assert_eq!(proj, proj_before);
        assert_eq!(out_a.video, out_b.video);
        assert_eq!(out_a.audio, out_b.audio);
    }

    #[test]
    fn generate_step_yield_gate_preserves_bit_identical_output_and_cancels_cleanly() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use strassen::yield_gate::{StepYieldGate, YieldWaitOutcome};

        let engine = Engine::cpu(SmArch::Sm90);
        let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024).unwrap();
        let cfg = Kandinsky6Config::tiny_for_test(true); // PiFlow
        let dit = Kandinsky6Dit::synthetic(
            Arc::clone(&engine),
            cfg.clone(),
            77,
            DType::Bf16,
            empty_loras(),
            false,
        )
        .expect("tiny PiFlow CrossDiT");
        let mut pipe = Kandinsky6Pipeline::new(dit, None, None, None, None);

        let pos_q = ctx
            .from_host_f32(&vec![0.1f32; 4 * cfg.in_text_dim], [1, 4, cfg.in_text_dim])
            .unwrap();
        let pos_c = ctx
            .from_host_f32(&vec![0.2f32; cfg.in_text_dim2], [1, cfg.in_text_dim2])
            .unwrap();
        let text = Kandinsky6TextConditioning {
            qwen_embeds: pos_q,
            clip_pooled: pos_c,
            attention_mask: None,
            neg_qwen_embeds: None,
            neg_clip_pooled: None,
            neg_attention_mask: None,
        };
        let params = Kandinsky6GenerateParams {
            mode: Kandinsky6Mode::T2av,
            width: 16,
            height: 16,
            num_frames: 5,
            fps: 24.0,
            steps: 3,
            guidance_scale: 1.0,
            shift: 5.0,
            seed: 19,
            decode_video: false,
            decode_audio: false,
        };
        let media = Kandinsky6ConditioningMedia::default();

        // 1. Baseline unpreempted run.
        let base = pipe
            .generate(&mut ctx, &params, &text, &media, |_, _| {})
            .unwrap();

        // 2. Preempted run between step 0 and step 1 must produce bit-identical latents.
        let gate = StepYieldGate::new_arc();
        pipe.set_yield_gate(Some(Arc::clone(&gate)));
        let steps_seen = Arc::new(AtomicUsize::new(0));
        let mut waiter: Option<std::thread::JoinHandle<YieldWaitOutcome>> = None;
        let yielded = pipe
            .generate(&mut ctx, &params, &text, &media, |step, _total| {
                steps_seen.fetch_add(1, Ordering::Relaxed);
                if step == 1 {
                    let handle = gate.request_yield();
                    waiter = Some(std::thread::spawn(move || {
                        let outcome = handle.wait_until_yielded();
                        handle.release_yield();
                        outcome
                    }));
                }
            })
            .unwrap();
        let outcome = waiter
            .take()
            .expect("step 1 must spawn yield waiter")
            .join()
            .unwrap();
        assert_eq!(
            outcome,
            YieldWaitOutcome::Yielded {
                step_idx: 0,
                freed_vram_bytes: 0,
            }
        );
        assert_eq!(steps_seen.load(Ordering::Relaxed), 3);
        assert_eq!(gate.stats().yield_count, 1);
        assert_eq!(yielded.video_latents, base.video_latents);
        assert_eq!(yielded.audio_latents, base.audio_latents);

        // 3. Cancellation while yielded returns `Kandinsky6Error::Strassen(Error::Cancelled)` without running steps 2..3.
        let cancel_gate = StepYieldGate::new_arc();
        pipe.set_yield_gate(Some(Arc::clone(&cancel_gate)));
        let cancel_flag = Arc::new(AtomicBool::new(false));
        ctx.set_cancel(Arc::clone(&cancel_flag));
        let cancel_steps = Arc::new(AtomicUsize::new(0));
        let mut cancel_waiter: Option<std::thread::JoinHandle<YieldWaitOutcome>> = None;
        let res = pipe.generate(&mut ctx, &params, &text, &media, |step, _total| {
            cancel_steps.fetch_add(1, Ordering::Relaxed);
            if step == 1 {
                let handle = cancel_gate.request_yield();
                let gate_c = Arc::clone(&cancel_gate);
                let flag_c = Arc::clone(&cancel_flag);
                cancel_waiter = Some(std::thread::spawn(move || {
                    let outcome = handle.wait_until_yielded();
                    flag_c.store(true, Ordering::Release);
                    gate_c.cancel();
                    handle.release_yield();
                    outcome
                }));
            }
        });
        assert!(matches!(
            res,
            Err(Kandinsky6Error::Strassen(strassen::Error::Cancelled))
        ));
        let cancel_outcome = cancel_waiter
            .take()
            .expect("step 1 must spawn cancel waiter")
            .join()
            .unwrap();
        assert_eq!(
            cancel_outcome,
            YieldWaitOutcome::Yielded {
                step_idx: 0,
                freed_vram_bytes: 0,
            }
        );
        assert_eq!(cancel_steps.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn author_crossdit_sm120_kernel_domain_lite_pro_and_warm_cache_zero_pinned_movement() {
        // Every CUDA kernel ID emitted for Lite (hd=64 -> cudnn_sdpa_bf16) AND Pro
        // (hd=128 -> flash_attention_bf16) must stay strictly inside `cuda_bind.rs::kernel_domain`.
        const ALLOWED_CUDA_KERNELS: &[&str] = &[
            "rms_norm_bf16",
            "rms_norm_f16",
            "rms_norm_f32",
            "layer_norm_bf16",
            "layer_norm_f16",
            "layer_norm_f32",
            "cublaslt_matmul_bf16",
            "cublaslt_matmul_f16",
            "cublaslt_matmul_f32",
            "flash_attention_bf16",
            "cudnn_sdpa_bf16",
            "cuda_backend::rope",
            "qk_norm_rope_bf16",
            "cuda_backend::elementwise",
            "cast",
            "copy_strided",
            "cuda_backend::concat",
            "cuMemcpyHtoDAsync",
            "block_enter",
            "block_exit",
        ];

        let budget = HardwareBudget {
            usable_vram_bytes: 24 * 1024 * 1024 * 1024,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 10,
            block_compute_ms_hint: 8.0,
        };

        // Check Lite (head_dim=64, 1 block proxy + full 32-block canonical) and Pro (head_dim=128).
        for (label, mut cfg, expected_attn) in [
            ("lite_hd64", Kandinsky6Config::lite_distill(), "cudnn_sdpa_bf16"),
            ("pro_hd128", Kandinsky6Config::pro_distill(), "flash_attention_bf16"),
        ] {
            cfg.num_visual_blocks = 2; // Keep unit test fast while exercising exact Lite/Pro dims & head_dim!
            let resolver = resolver_for_config(&cfg, WeightEncoding::Bf16);
            let txt_graph =
                record_kandinsky6_text_proj_graph(&cfg, 1, 4, DType::Bf16, &resolver).unwrap();
            let txt_ladder = compile_plan_ladder_prepared(
                &txt_graph,
                ExecTarget::Sm120,
                &budget,
                |_, _| Ok(1 << 16),
            )
            .unwrap_or_else(|e| panic!("{label} text proj Sm120 plan failed: {e}"));
            for plan in &txt_ladder.plans {
                verify_schedule(&txt_graph, plan).unwrap();
            }

            let step_graph = record_kandinsky6_step_graph(
                &cfg,
                &Kandinsky6StepGeometry {
                    batch: 1,
                    v_tokens: 12,
                    a_tokens: 5,
                    text_len: 4,
                    token_type_runs: vec![(0, 8), (1, 4)],
                    num_type_rows: 2,
                    dtype: DType::Bf16,
                },
                &resolver,
            )
            .unwrap();
            let step_ladder = compile_plan_ladder_prepared(
                &step_graph,
                ExecTarget::Sm120,
                &budget,
                |_, _| Ok(1 << 16),
            )
            .unwrap_or_else(|e| panic!("{label} step Sm120 plan failed: {e}"));

            let mut saw_expected_attn = false;
            for plan in &step_ladder.plans {
                verify_schedule(&step_graph, plan).unwrap();
                for op in &plan.schedule {
                    if let ScheduleOp::ComputeNode { kernel_id, .. } = op {
                        assert!(
                            ALLOWED_CUDA_KERNELS.contains(&kernel_id.as_str()),
                            "{label}: emitted disallowed CUDA kernel `{kernel_id}`"
                        );
                        if kernel_id == expected_attn {
                            saw_expected_attn = true;
                        }
                    }
                }
            }
            assert!(
                saw_expected_attn,
                "{label}: expected attention kernel `{expected_attn}` in Sm120 plan"
            );
        }

        // Warm-cache 0 B pinned movement & 0 allocations during run on tiny CrossDiT.
        let engine = Engine::cpu(SmArch::Sm120);
        let cfg = Kandinsky6Config::tiny_for_test(true);
        let mut dit = Kandinsky6Dit::synthetic(
            Arc::clone(&engine),
            cfg.clone(),
            101,
            DType::Bf16,
            empty_loras(),
            false,
        )
        .unwrap();
        let proj = dit
            .project_text_f32(&vec![0.1_f32; 4 * cfg.in_text_dim], 1, 4, &vec![0.2_f32; cfg.in_text_dim2])
            .unwrap();
        let xv = vec![0.05_f32; 2 * 2 * 2 * cfg.visual_input_channels()];
        let xa = vec![-0.05_f32; 3 * cfg.in_audio_dim];
        let (vrc, vrs) =
            compute_video_3d_rope_f32(2, 1, 1, cfg.axes_dims, cfg.scale_factor, 0).unwrap();
        let (arc, ars) =
            compute_audio_1d_rope_f32(3, cfg.head_dim_a(), cfg.audio_freqs_scaling).unwrap();
        let (trvc, trvs) = compute_text_1d_rope_f32(4, cfg.head_dim()).unwrap();
        let (trac, tras) = compute_text_1d_rope_f32(4, cfg.head_dim_a()).unwrap();

        let out1 = dit
            .forward_step_f32(
                Some((&xv, [1, 2, 2, 2, cfg.visual_input_channels()])),
                Some((&xa, [1, 3, cfg.in_audio_dim])),
                &proj,
                &[800.0],
                &[800.0],
                Some((&vrc, &vrs)),
                Some((&arc, &ars)),
                Some((&trvc, &trvs)),
                Some((&trac, &tras)),
                None,
            )
            .unwrap();
        assert_eq!(dit.plan_cache_hits(), 0);
        assert_eq!(dit.plan_cache_misses(), 1);
        let allocs_after_cold = dit.backend_stats().total_device_allocations;

        let out2 = dit
            .forward_step_f32(
                Some((&xv, [1, 2, 2, 2, cfg.visual_input_channels()])),
                Some((&xa, [1, 3, cfg.in_audio_dim])),
                &proj,
                &[800.0],
                &[800.0],
                Some((&vrc, &vrs)),
                Some((&arc, &ars)),
                Some((&trvc, &trvs)),
                Some((&trac, &tras)),
                None,
            )
            .unwrap();
        assert_eq!(dit.plan_cache_hits(), 1);
        assert!(dit.backend_stats().warm_prepare_hits >= 1);
        assert_eq!(dit.backend_stats().pinned_bytes_uploaded_last_run, 0);
        assert_eq!(dit.backend_stats().total_device_allocations, allocs_after_cold);
        assert_eq!(out1.video, out2.video);
        assert_eq!(out1.audio, out2.audio);
    }

    #[test]
    fn author_crossdit_oom_step_down_bit_identical() {
        let engine = Engine::cpu(SmArch::Sm120);
        let cfg = Kandinsky6Config::tiny_for_test(true);
        let dit = Kandinsky6Dit::synthetic(
            Arc::clone(&engine),
            cfg.clone(),
            107,
            DType::Bf16,
            empty_loras(),
            false,
        )
        .unwrap();
        let geom = Kandinsky6StepGeometry {
            batch: 1,
            v_tokens: 2,
            a_tokens: 3,
            text_len: 4,
            token_type_runs: vec![],
            num_type_rows: 0,
            dtype: DType::Bf16,
        };
        let graph =
            record_kandinsky6_step_graph(&cfg, &geom, dit.weight_store().as_ref()).unwrap();
        let budget = HardwareBudget {
            usable_vram_bytes: 512 * 1024 * 1024,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 2,
            block_compute_ms_hint: 8.0,
        };
        let ladder = compile_plan_for(&graph, dit.backend(), &budget).unwrap();
        let full_peak = ladder.plans[0].peak_total_vram_bytes;
        let fallback = ladder
            .plans
            .iter()
            .skip(1)
            .find(|p| p.residency_mode != ResidencyMode::FullResident && p.peak_total_vram_bytes < full_peak);

        let (vrc, vrs) =
            compute_video_3d_rope_f32(2, 1, 1, cfg.axes_dims, cfg.scale_factor, 0).unwrap();
        let (arc, ars) =
            compute_audio_1d_rope_f32(3, cfg.head_dim_a(), cfg.audio_freqs_scaling).unwrap();
        let (trvc, trvs) = compute_text_1d_rope_f32(4, cfg.head_dim()).unwrap();
        let (trac, tras) = compute_text_1d_rope_f32(4, cfg.head_dim_a()).unwrap();
        let inputs = BTreeMap::from([
            (graph.inputs[0], encode_f32_slice(&vec![0.05_f32; 2 * cfg.visual_patch_in_dim()], DType::Bf16).unwrap()),
            (graph.inputs[1], encode_f32_slice(&vec![0.1_f32; 4 * cfg.model_dim], DType::Bf16).unwrap()),
            (graph.inputs[2], encode_f32_slice(&vec![0.2_f32; cfg.time_dim], DType::Bf16).unwrap()),
            (graph.inputs[3], encode_f32_slice(&sinusoidal_time_embedding_f32(&[800.0], cfg.model_dim), DType::Bf16).unwrap()),
            (graph.inputs[4], encode_f32_slice(&vec![1.0_f32; cfg.model_dim], DType::F32).unwrap()),
            (graph.inputs[5], encode_f32_slice(&vrc, DType::F32).unwrap()),
            (graph.inputs[6], encode_f32_slice(&vrs, DType::F32).unwrap()),
            (graph.inputs[7], encode_f32_slice(&trvc, DType::F32).unwrap()),
            (graph.inputs[8], encode_f32_slice(&trvs, DType::F32).unwrap()),
            (graph.inputs[9], encode_f32_slice(&vec![-0.05_f32; 3 * cfg.in_audio_dim], DType::Bf16).unwrap()),
            (graph.inputs[10], encode_f32_slice(&vec![0.1_f32; 4 * cfg.model_dim_a], DType::Bf16).unwrap()),
            (graph.inputs[11], encode_f32_slice(&vec![0.2_f32; cfg.time_dim_a], DType::Bf16).unwrap()),
            (graph.inputs[12], encode_f32_slice(&sinusoidal_time_embedding_f32(&[800.0], cfg.model_dim_a), DType::Bf16).unwrap()),
            (graph.inputs[13], encode_f32_slice(&vec![1.0_f32; cfg.model_dim_a], DType::F32).unwrap()),
            (graph.inputs[14], encode_f32_slice(&arc, DType::F32).unwrap()),
            (graph.inputs[15], encode_f32_slice(&ars, DType::F32).unwrap()),
            (graph.inputs[16], encode_f32_slice(&trac, DType::F32).unwrap()),
            (graph.inputs[17], encode_f32_slice(&tras, DType::F32).unwrap()),
        ]);

        let weight_src: Arc<dyn WeightByteSource> = dit.weight_store().clone();
        let mut full_be = CudaExecBackend::new(Arc::clone(&engine));
        full_be.bind_weight_source(Arc::clone(&weight_src));
        let (full_out, full_rec) =
            OomStepDownRunner::run(&graph, &ladder, &mut full_be, &inputs).unwrap();
        assert_eq!(full_rec.winning_mode, ResidencyMode::FullResident);
        assert_eq!(full_rec.step_downs, 0);
        assert_eq!(full_out.allocations_during_run, 0);

        if let Some(fb) = fallback {
            let mut oom_be = CudaExecBackend::with_config(
                Arc::clone(&engine),
                LiveBackendConfig {
                    enable_cuda_graphs: false,
                    oom_limit_bytes: Some(fb.peak_total_vram_bytes),
                },
            );
            oom_be.bind_weight_source(weight_src);
            let (oom_out, oom_rec) =
                OomStepDownRunner::run(&graph, &ladder, &mut oom_be, &inputs).unwrap();
            assert!(oom_rec.step_downs >= 1);
            assert_ne!(oom_rec.winning_mode, ResidencyMode::FullResident);
            assert_eq!(oom_out.allocations_during_run, 0);
            assert_eq!(oom_out.outputs[&graph.outputs[0]], full_out.outputs[&graph.outputs[0]]);
            assert_eq!(oom_out.outputs[&graph.outputs[1]], full_out.outputs[&graph.outputs[1]]);
        }
    }

    #[test]
    fn author_crossdit_lora_and_dora_modify_output_deterministically() {
        let engine = Engine::cpu(SmArch::Sm120);
        let cfg = Kandinsky6Config::tiny_for_test(true);
        let mut dit = Kandinsky6Dit::synthetic(
            Arc::clone(&engine),
            cfg.clone(),
            113,
            DType::Bf16,
            empty_loras(),
            false,
        )
        .unwrap();
        let proj = dit
            .project_text_f32(&vec![0.1_f32; 4 * cfg.in_text_dim], 1, 4, &vec![0.2_f32; cfg.in_text_dim2])
            .unwrap();
        let xv = vec![0.15_f32; 2 * 2 * 2 * cfg.visual_input_channels()];
        let xa = vec![-0.1_f32; 3 * cfg.in_audio_dim];
        let (vrc, vrs) =
            compute_video_3d_rope_f32(2, 1, 1, cfg.axes_dims, cfg.scale_factor, 0).unwrap();
        let (arc, ars) =
            compute_audio_1d_rope_f32(3, cfg.head_dim_a(), cfg.audio_freqs_scaling).unwrap();
        let (trvc, trvs) = compute_text_1d_rope_f32(4, cfg.head_dim()).unwrap();
        let (trac, tras) = compute_text_1d_rope_f32(4, cfg.head_dim_a()).unwrap();

        let run_step = |d: &mut Kandinsky6Dit| {
            d.forward_step_f32(
                Some((&xv, [1, 2, 2, 2, cfg.visual_input_channels()])),
                Some((&xa, [1, 3, cfg.in_audio_dim])),
                &proj,
                &[800.0],
                &[800.0],
                Some((&vrc, &vrs)),
                Some((&arc, &ars)),
                Some((&trvc, &trvs)),
                Some((&trac, &tras)),
                None,
            )
            .unwrap()
        };

        let base = run_step(&mut dit);
        let d = cfg.model_dim;
        let rank = 2usize;
        let target = "visual_transformer_blocks.0.video_dec_block.self_attention.to_query";

        // Standard LoRA delta.
        let lora_delta = LoraLayerDelta::new(
            target,
            d,
            d,
            rank,
            4.0,
            vec![0.25_f32; rank * d],
            vec![0.35_f32; d * rank],
            None,
            LoraFormat::StandardLora,
        )
        .unwrap();
        let lora_set = Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            "test_lora",
            LoraFormat::StandardLora,
            1.0,
            vec![lora_delta],
        )));
        dit.set_loras(lora_set).unwrap();
        let with_lora = run_step(&mut dit);
        assert_ne!(with_lora.video, base.video);

        // DoRA delta (with `dora_magnitude`).
        let dora_delta = LoraLayerDelta::new(
            target,
            d,
            d,
            rank,
            4.0,
            vec![0.25_f32; rank * d],
            vec![0.35_f32; d * rank],
            Some(vec![1.5_f32; d]),
            LoraFormat::Dora,
        )
        .unwrap();
        let dora_set = Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            "test_dora",
            LoraFormat::Dora,
            1.0,
            vec![dora_delta],
        )));
        dit.set_loras(dora_set).unwrap();
        let with_dora = run_step(&mut dit);
        assert_ne!(with_dora.video, base.video);
        assert_ne!(with_dora.video, with_lora.video);

        // Clearing LoRAs restores bit-identical baseline output!
        dit.set_loras(LoraSet::empty_arc()).unwrap();
        let restored = run_step(&mut dit);
        assert_eq!(restored.video, base.video);
        assert_eq!(restored.audio, base.audio);
    }

    #[test]
    fn author_crossdit_cancels_cleanly_during_weight_h2d() {
        let engine = Engine::cpu(SmArch::Sm120);
        let cfg = Kandinsky6Config::tiny_for_test(true);
        let mut dit = Kandinsky6Dit::synthetic(
            Arc::clone(&engine),
            cfg.clone(),
            127,
            DType::Bf16,
            empty_loras(),
            false,
        )
        .unwrap();
        let proj = dit
            .project_text_f32(&vec![0.1_f32; 4 * cfg.in_text_dim], 1, 4, &vec![0.2_f32; cfg.in_text_dim2])
            .unwrap();
        let xv = vec![0.05_f32; 2 * 2 * 2 * cfg.visual_input_channels()];
        let (vrc, vrs) =
            compute_video_3d_rope_f32(2, 1, 1, cfg.axes_dims, cfg.scale_factor, 0).unwrap();
        let (trvc, trvs) = compute_text_1d_rope_f32(4, cfg.head_dim()).unwrap();

        dit.drain_ephemeral();
        dit.set_cancel_token(Arc::new(AtomicBool::new(true)));
        let err = dit
            .forward_step_f32(
                Some((&xv, [1, 2, 2, 2, cfg.visual_input_channels()])),
                None,
                &proj,
                &[800.0],
                &[0.0],
                Some((&vrc, &vrs)),
                None,
                Some((&trvc, &trvs)),
                None,
                None,
            )
            .unwrap_err();
        assert!(matches!(err, Kandinsky6Error::Strassen(strassen::Error::Cancelled)));
    }
}
