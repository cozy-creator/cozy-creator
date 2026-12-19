//! Kandinsky 6.0 (Lite 3B & Pro 29B, MIT — native 44.1 kHz audio+video + lip-sync) built cleanly
//! on `strassen::v1` (`#![forbid(unsafe_code)]`).
//!
//! Covers all 4 official checkpoint variants:
//! - **Lite 3B Base SFT** (`50` steps, CFG `5.0`, `audio_vae.scaling_factor = 0.5302`, 2,399 tensors)
//! - **Lite 3B PiFlow Distill** (`10` steps, CFG `1.0`, `n_grid = 10`, `audio_vae.scaling_factor = 0.417`, 2,399 tensors)
//! - **Pro 29B Base SFT** (`50` steps, CFG `5.0`, `audio_vae.scaling_factor = 0.5302`, 4,471 tensors)
//! - **Pro 29B PiFlow Distill** (`10` steps, CFG `1.0`, `n_grid = 10`, `audio_vae.scaling_factor = 0.417`, 4,471 tensors)

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod audio;
pub mod clip;
pub mod config;
pub mod dit;
pub mod pipeline;
pub mod plugin;
pub mod scheduler;
pub mod sr;
pub mod video_vae;

use thiserror::Error;

/// Unified error type for `kandinsky-6`.
#[derive(Debug, Error)]
pub enum Kandinsky6Error {
    #[error("kandinsky-6 config error: {0}")]
    Config(String),
    #[error("kandinsky-6 scheduler error: {0}")]
    Scheduler(String),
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
    KANDINSKY6_AUDIO_DOWNSAMPLE_FACTOR, KANDINSKY6_AUDIO_SAMPLE_RATE, KANDINSKY6_AUDIO_VAE_COMPONENT,
    KANDINSKY6_AUDIO_VAE_SCALING_BASE, KANDINSKY6_AUDIO_VAE_SCALING_DISTILL,
    KANDINSKY6_BASE_DEFAULT_CFG, KANDINSKY6_BASE_DEFAULT_STEPS, KANDINSKY6_DEFAULT_FRAMES,
    KANDINSKY6_DEFAULT_HEIGHT, KANDINSKY6_DEFAULT_SHIFT, KANDINSKY6_DEFAULT_WIDTH,
    KANDINSKY6_DISTILL_DEFAULT_CFG, KANDINSKY6_DISTILL_DEFAULT_STEPS, KANDINSKY6_FPS,
    KANDINSKY6_LITE_TENSOR_COUNT, KANDINSKY6_PIFLOW_N_GRID, KANDINSKY6_PRO_TENSOR_COUNT,
    KANDINSKY6_QWEN_CROP_START, KANDINSKY6_SPATIAL_STRIDE, KANDINSKY6_TEXT_ENCODER_2_COMPONENT,
    KANDINSKY6_TEXT_ENCODER_COMPONENT, KANDINSKY6_TEXT_MAX_LEN, KANDINSKY6_TRANSFORMER_COMPONENT,
    KANDINSKY6_VAE_COMPONENT, KANDINSKY6_VAE_SPATIAL_STRIDE, KANDINSKY6_VAE_TEMPORAL_STRIDE,
    KANDINSKY6_VIDEO_VAE_SCALING_FACTOR, KANDINSKY6_VOCODER_COMPONENT, Kandinsky6Config,
    Kandinsky6Model, Kandinsky6Variant, audio_latent_frames, looks_like_kandinsky6_component,
    snap_video_frames, video_latent_frames,
};
pub use dit::{
    FusedTransformerDecoderBlock, Kandinsky6Dit, Kandinsky6DitOutput, Kandinsky6StepWork,
    ProjectedTextCache, build_audio_1d_rope, build_text_1d_rope, build_text_attn_bias,
    build_video_3d_rope, patchify_visual_latents, reshape_piflow_grid_first,
    sinusoidal_time_embedding_f32,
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
pub use scheduler::{
    DxPolicy, FlowMatchEulerScheduler, PiflowScheduler, PiflowSegment, shift_timestep,
    unwarp_timestep,
};
pub use sr::{
    KANDINSKY6_SR_DEFAULT_LQ_NOISE_SCALE, KANDINSKY6_SR_DEFAULT_MIN_OVERLAP,
    KANDINSKY6_SR_DEFAULT_SCALE, KANDINSKY6_SR_DEFAULT_SHIFT, KANDINSKY6_SR_DEFAULT_STEPS,
    KANDINSKY6_SR_LATENT_UPSCALER_COMPONENT, KANDINSKY6_SR_MAX_OUTPUT_SIDE,
    KANDINSKY6_SR_MAX_WINDOW_ACC_BYTES, KANDINSKY6_SR_TRANSFORMER_TENSOR_COUNT,
    KANDINSKY6_SR_VAE_SCALING_FACTOR, KANDINSKY6_SR_VAE_SEGMENT_FRAMES,
    KANDINSKY6_SR_VAE_SPATIAL_STRIDE, KANDINSKY6_SR_VAE_TEMPORAL_STRIDE,
    KANDINSKY6_SR_VAE_TENSOR_COUNT, KANDINSKY6_VSR_DEFAULT_REF, Kandinsky6SRBlock,
    Kandinsky6SRConfig, Kandinsky6SRLatentUpscalerBank, Kandinsky6SRLatentUpscalerConfig,
    Kandinsky6SRModel, Kandinsky6SROutput, Kandinsky6SRParams, Kandinsky6SRPipeline,
    Kandinsky6SRTransformer3DModel, Kandinsky6SRVAE, Kandinsky6SRVaeConfig,
    looks_like_kandinsky6_sr_component, resolve_sr_output_geometry, select_sr_tile_size,
    sr_hann_window_2d, sr_tile_positions,
};
pub use video_vae::{
    AutoencoderKLHunyuanVideo, HUNYUAN_VIDEO_VAE_TENSOR_COUNT, HunyuanVideoVaeConfig,
};
pub use plugin::{
    KANDINSKY6_MAX_DURATION_SECS, KANDINSKY6_MIN_DURATION_SECS,
    KANDINSKY6_MULTI_RANK_RESOURCE_KEY, Kandinsky6FollowerPayload, Kandinsky6GenerateInputs,
    Kandinsky6GenerateInputsFields, Kandinsky6MultiRankDriver, Kandinsky6MultiRankHandle,
    Kandinsky6Plugin, Kandinsky6Session, Kandinsky6UpscaleInputs, Kandinsky6UpscaleInputsFields,
    build_kandinsky6_dry_run_tape, build_kandinsky6_graph_key, kandinsky6_text_encode_request,
    load_wav_mono_44k, resolve_kandinsky6_canvas,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use strassen::SmArch;
    use strassen::DitArchitecture;
    use strassen::ctx::StepCtx;
    use strassen::engine::Engine;
    use strassen::weights::WeightLoader;
    use strassen::QuantLane;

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
    fn piflow_and_euler_schedulers_match_upstream_math() {
        // 1. Shift / unwarp roundtrip
        for t in [0.0, 0.1, 0.5, 0.85, 1.0] {
            let s = shift_timestep(t, 5.0);
            let t_back = unwarp_timestep(s, 5.0);
            assert!((t - t_back).abs() < 1e-12, "shift/unwarp roundtrip failed at {t}");
        }

        // 2. PiFlow 10-step segment math (`final_step_size_scale = 0.5`, base_seg = 1/9.5)
        let pf = PiflowScheduler::default_kandinsky6();
        let segs = pf.segments(10).unwrap();
        assert_eq!(segs.len(), 10);
        assert!((segs[0].tau_src - 1.0).abs() < 1e-12);
        assert!((segs[0].segment_size - 1.0 / 9.5).abs() < 1e-12);
        assert!((segs[9].segment_size - 0.5 / 9.5).abs() < 1e-12);
        assert!((segs[9].tau_dst - pf.eps).abs() < 1e-12);

        // Exact recovery test: if constant velocity u = x_1 - x_0 across all grid points,
        // rolling out all 10 segments from x_1 must converge to x_0!
        let x0 = [0.25f32, -0.75, 1.5, 0.0];
        let x1 = [-1.0f32, 0.5, 0.25, 2.0];
        let mut x = x1.to_vec();
        let n_grid = 10;
        let mut u_grid = vec![0.0f32; n_grid * x0.len()];
        for seg in &segs {
            // u = (x - x0) / sigma_src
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
        let euler = FlowMatchEulerScheduler::default_kandinsky6();
        let sigmas = euler.sigmas(50);
        assert_eq!(sigmas.len(), 51);
        assert!((sigmas[0] - 1.0).abs() < 1e-12);
        assert!(sigmas[50].abs() < 1e-12);
        let blended = FlowMatchEulerScheduler::cfg_blend(&[2.0, 4.0], &[1.0, 1.0], 5.0).unwrap();
        assert_eq!(blended, vec![6.0, 16.0]);
    }

    #[test]
    fn crossdit_tiny_forward_verifies_base_piflow_swapped_gates_and_double_ln() {
        let engine = Engine::cpu(SmArch::Sm90);
        let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024).unwrap();

        // 1. Base CrossDiT (non-PiFlow): T2AV fused + T2V video-only.
        let cfg_base = Kandinsky6Config::tiny_for_test(false);
        let mut dit_base =
            Kandinsky6Dit::load(&cfg_base, WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 11))
                .expect("load tiny base dit");
        assert_eq!(dit_base.manifest().weights.len(), cfg_base.expected_tensors().len());

        let qwen = ctx.from_host_f32(&vec![0.1; 6 * cfg_base.in_text_dim], [1, 6, cfg_base.in_text_dim]).unwrap();
        let clip = ctx.from_host_f32(&vec![0.2; cfg_base.in_text_dim2], [1, cfg_base.in_text_dim2]).unwrap();
        let proj = dit_base.project_text(&ctx, &qwen, &clip).unwrap();

        let vis_in = ctx
            .from_host_f32(&vec![0.05; 2 * 4 * 4 * cfg_base.visual_input_channels()], [1, 2, 4, 4, cfg_base.visual_input_channels()])
            .unwrap();
        let aud_in = ctx
            .from_host_f32(&vec![-0.05; 5 * cfg_base.in_audio_dim], [1, 5, cfg_base.in_audio_dim])
            .unwrap();
        let vis_rope = build_video_3d_rope(&ctx, 2, 2, 2, cfg_base.axes_dims, cfg_base.scale_factor, 0).unwrap();
        let aud_rope = build_audio_1d_rope(&ctx, 5, cfg_base.head_dim_a(), cfg_base.audio_freqs_scaling).unwrap();
        let txt_rope_v = build_text_1d_rope(&ctx, 6, cfg_base.head_dim()).unwrap();
        let txt_rope_a = build_text_1d_rope(&ctx, 6, cfg_base.head_dim_a()).unwrap();
        let mask = build_text_attn_bias(&ctx, &[vec![true, true, true, true, false, false]]).unwrap();

        let out_av = dit_base
            .forward(
                &mut ctx,
                Some(&vis_in),
                Some(&aud_in),
                &proj,
                &[500.0],
                &[500.0],
                Some(&vis_rope),
                Some(&aud_rope),
                &txt_rope_v,
                &txt_rope_a,
                mask.as_ref(),
                None,
                None,
            )
            .expect("base T2AV forward");
        let v_out = out_av.video.expect("video output");
        let a_out = out_av.audio.expect("audio output");
        assert_eq!(v_out.shape(), &[1, 2, 4, 4, cfg_base.out_visual_dim]);
        assert_eq!(a_out.shape(), &[1, 5, cfg_base.out_audio_dim]);
        assert!(ctx.to_host_f32(&v_out).unwrap().iter().all(|v| v.is_finite()));
        assert!(ctx.to_host_f32(&a_out).unwrap().iter().all(|v| v.is_finite()));

        // Video-only (T2V) forward (`x_audio = None`).
        let out_v = dit_base
            .forward(
                &mut ctx,
                Some(&vis_in),
                None,
                &proj,
                &[500.0],
                &[0.0],
                Some(&vis_rope),
                None,
                &txt_rope_v,
                &txt_rope_a,
                mask.as_ref(),
                None,
                None,
            )
            .expect("base T2V forward");
        assert!(out_v.video.is_some());
        assert!(out_v.audio.is_none());

        // 2. PiFlow Distill CrossDiT (`n_grid = 4`): outputs [1, 4, T, H, W, C_v] & [1, 4, A, C_a]
        //    plus I2AV tail conditioning (`visual_token_type_ids = [0, 0, 1]`).
        let cfg_pf = Kandinsky6Config::tiny_for_test(true);
        let mut dit_pf =
            Kandinsky6Dit::load(&cfg_pf, WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 17))
                .expect("load tiny piflow dit");
        let proj_pf = dit_pf.project_text(&ctx, &qwen, &clip).unwrap();
        let vis_tail = ctx
            .from_host_f32(&vec![0.05; 3 * 4 * 4 * cfg_pf.visual_input_channels()], [1, 3, 4, 4, cfg_pf.visual_input_channels()])
            .unwrap();
        let vis_rope_tail =
            build_video_3d_rope(&ctx, 2, 2, 2, cfg_pf.axes_dims, cfg_pf.scale_factor, 1).unwrap();
        let out_pf = dit_pf
            .forward(
                &mut ctx,
                Some(&vis_tail),
                Some(&aud_in),
                &proj_pf,
                &[800.0],
                &[800.0],
                Some(&vis_rope_tail),
                Some(&aud_rope),
                &txt_rope_v,
                &txt_rope_a,
                None,
                Some(&[0, 0, 1]),
                None,
            )
            .expect("piflow I2AV forward");
        assert_eq!(out_pf.video.unwrap().shape(), &[1, 4, 3, 4, 4, cfg_pf.in_visual_dim]);
        assert_eq!(out_pf.audio.unwrap().shape(), &[1, 4, 5, cfg_pf.in_audio_dim]);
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
        let vid = ctx.from_host_f32(&vec![0.1; 3 * 5 * 16 * 16], [1, 3, 5, 16, 16]).unwrap();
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
        let mel = ctx.from_host_f32(&vec![0.2; acfg.data_dim * 8], [1, acfg.data_dim, 8]).unwrap();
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
        let sine: Vec<f32> = (0..4096).map(|i| (440.0 * 2.0 * std::f32::consts::PI * (i as f32) / 44100.0).sin() * 0.5).collect();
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
        let (last_h, pooled) = clip.forward(&ctx, &[vec![1, 5, 9, 2, 2, 2]], Some(&[3])).expect("clip forward");
        assert_eq!(last_h.shape(), &[1, 6, ccfg.hidden_size]);
        assert_eq!(pooled.shape(), &[1, ccfg.hidden_size]);
    }

    #[test]
    fn pipeline_e2e_runs_t2av_i2av_and_a2v_lipsync_modes() {
        let engine = Engine::cpu(SmArch::Sm90);
        let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024).unwrap();

        let cfg = Kandinsky6Config::tiny_for_test(true);
        let dit = Kandinsky6Dit::load(
            &cfg,
            WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 41),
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

        let mut pipe = Kandinsky6Pipeline::new(dit, Some(vae), Some(avae), Some(voc), None, false);

        let text = Kandinsky6TextConditioning {
            qwen_embeds: ctx.from_host_f32(&vec![0.1; 4 * cfg.in_text_dim], [1, 4, cfg.in_text_dim]).unwrap(),
            clip_pooled: ctx.from_host_f32(&vec![0.1; cfg.in_text_dim2], [1, cfg.in_text_dim2]).unwrap(),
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
        let ref_img_lat = ctx.from_host_f32(&vec![0.3; 2 * 2 * cfg.in_visual_dim], [1, 1, 2, 2, cfg.in_visual_dim]).unwrap();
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
        // Tail ref frame must be cropped back to T_gen = 2!
        assert_eq!(i2av.video_latent_shape, [1, 2, 2, 2, cfg.in_visual_dim]);

        // 3. A2V lip-sync: clean audio latent MUST remain byte-identical (frozen at t_a = 0.0)!
        let clean_audio = vec![0.42f32; 4 * cfg.in_audio_dim];
        let ref_aud_lat = ctx.from_host_f32(&clean_audio, [1, 4, cfg.in_audio_dim]).unwrap();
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
        // Canonical Diffusers HunyuanVideo3D VAE: down=[1,2,2],[2,2,2],[2,2,2],None;
        // up=[1,2,2],[2,2,2],[2,2,2],None!
        let canon = HunyuanVideoVaeConfig::canonical();
        assert_eq!(canon.downsample_strides(0), Some((1, 2, 2)));
        assert_eq!(canon.downsample_strides(1), Some((2, 2, 2)));
        assert_eq!(canon.downsample_strides(2), Some((2, 2, 2)));
        assert_eq!(canon.downsample_strides(3), None);

        assert_eq!(canon.upsample_factors(0), Some((1, 2, 2)));
        assert_eq!(canon.upsample_factors(1), Some((2, 2, 2)));
        assert_eq!(canon.upsample_factors(2), Some((2, 2, 2)));
        assert_eq!(canon.upsample_factors(3), None);

        // Exercise frame-causal MidAttention3D (t > 1) and temporal+spatial tiling on tiny VAE!
        let engine = Engine::cpu(SmArch::Sm90);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024).unwrap();
        let vcfg = HunyuanVideoVaeConfig::tiny_for_test();
        let vae = AutoencoderKLHunyuanVideo::load(
            &vcfg,
            WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 17),
        )
        .expect("tiny video VAE");

        // Latent T=4 (decodes to 1 + 3*4 = 13 frames), H_lat=4 (32 px), W_lat=4 (32 px).
        // Tile with tile_t=3, overlap_t=1, tile_hw=3, overlap_hw=1 to exercise both temporal & spatial tiling.
        let z_vals = vec![0.1f32; vcfg.latent_channels * 4 * 4 * 4];
        let z = ctx
            .from_host_f32(&z_vals, [1, vcfg.latent_channels, 4, 4, 4])
            .unwrap();
        let dec_tiled = vae.decode_tiled(&ctx, &z, 3, 1, 3, 1).expect("tiled decode");
        assert_eq!(dec_tiled.shape(), &[1, 3, 13, 32, 32]);
        assert!(ctx.to_host_f32(&dec_tiled).unwrap().iter().all(|v| v.is_finite() && *v >= -1.0 && *v <= 1.0));

        // Tiled encode back to [1, C_lat, 4, 4, 4]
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
        let dit = Kandinsky6Dit::load(
            &cfg,
            WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 77),
        )
        .expect("tiny Base CrossDiT");
        let mut pipe = Kandinsky6Pipeline::new(dit, None, None, None, None, false);

        // Positive prompt length 7 with 2 padded tokens (-> compacted to 5),
        // Negative prompt length 3 with 1 padded token (-> compacted to 2).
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
        let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024).unwrap();
        let cfg = Kandinsky6Config::tiny_for_test(true);
        let mut dit = Kandinsky6Dit::load(
            &cfg,
            WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 99),
        )
        .expect("tiny PiFlow CrossDiT");

        let qwen = ctx
            .from_host_f32(&vec![0.25f32; 4 * cfg.in_text_dim], [1, 4, cfg.in_text_dim])
            .unwrap();
        let clip = ctx
            .from_host_f32(&vec![-0.15f32; cfg.in_text_dim2], [1, cfg.in_text_dim2])
            .unwrap();
        let proj = dit.project_text(&ctx, &qwen, &clip).unwrap();
        let vt_before = ctx.to_host_f32(&proj.video_text).unwrap();
        let at_before = ctx.to_host_f32(&proj.audio_text).unwrap();

        let xv = ctx
            .from_host_f32(&vec![0.1f32; 2 * 2 * 2 * cfg.visual_input_channels()], [1, 2, 2, 2, cfg.visual_input_channels()])
            .unwrap();
        let xa = ctx
            .from_host_f32(&vec![-0.1f32; 3 * cfg.in_audio_dim], [1, 3, cfg.in_audio_dim])
            .unwrap();
        let vr = build_video_3d_rope(&ctx, 2, 1, 1, cfg.axes_dims, cfg.scale_factor, 0).unwrap();
        let ar = build_audio_1d_rope(&ctx, 3, cfg.head_dim_a(), cfg.audio_freqs_scaling).unwrap();
        let tr_v = build_text_1d_rope(&ctx, 4, cfg.head_dim()).unwrap();
        let tr_a = build_text_1d_rope(&ctx, 4, cfg.head_dim_a()).unwrap();
        let mut work = dit.alloc_step_work(&ctx, 1, 2, 3, 4).unwrap();

        // Both work-buffered and unbuffered forward paths must leave ProjectedTextCache bit-identical.
        let out_a = dit
            .forward_with_work(
                &mut ctx, Some(&xv), Some(&xa), &proj, &[1000.0], &[1000.0],
                Some(&vr), Some(&ar), &tr_v, &tr_a, None, None, Some(&mut work), None,
            )
            .unwrap();
        let out_b = dit
            .forward_with_work(
                &mut ctx, Some(&xv), Some(&xa), &proj, &[1000.0], &[1000.0],
                Some(&vr), Some(&ar), &tr_v, &tr_a, None, None, None, None,
            )
            .unwrap();

        assert_eq!(ctx.to_host_f32(&proj.video_text).unwrap(), vt_before);
        assert_eq!(ctx.to_host_f32(&proj.audio_text).unwrap(), at_before);
        assert_eq!(
            ctx.to_host_f32(out_a.video.as_ref().unwrap()).unwrap(),
            ctx.to_host_f32(out_b.video.as_ref().unwrap()).unwrap()
        );
    }

    #[test]
    fn generate_step_yield_gate_preserves_bit_identical_output_and_cancels_cleanly() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use strassen::yield_gate::{StepYieldGate, YieldWaitOutcome};

        let engine = Engine::cpu(SmArch::Sm90);
        let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024).unwrap();
        let cfg = Kandinsky6Config::tiny_for_test(true); // PiFlow
        let dit = Kandinsky6Dit::load(
            &cfg,
            WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 77),
        )
        .expect("tiny PiFlow CrossDiT");
        let mut pipe = Kandinsky6Pipeline::new(dit, None, None, None, None, false);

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
}
