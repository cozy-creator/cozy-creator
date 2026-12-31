//! Native Rust MAGI-2 model crate foundation (`crates/models/magi-2/`, `cr-805` Phase 2A).
//!
//! Covers all three upstream MAGI-2 variants verified verbatim against `SandAI-org/MAGI-2`,
//! `SandAI-org/MAGI-2-preview`, and `mesmerlord/ComfyUI-MAGI2Wrapper`:
//! - **Preview 114B (`cozy.magi2.preview/1`)** & **1080p Refiner 7B (`cozy.magi2.refiner/1`)** —
//!   clean **Apache 2.0**, zero license gate required.
//! - **Flagship 482B (`cozy.magi2.dit/1`)** — governed by `MAGI Model Community License v1.0`;
//!   guarded by an explicit [`NonCommercialAttestation`] BYO-local-weights gate (never hosted on
//!   commercial TensorHub without written authorization from Sand AI).
//!
//! Strictly `#![forbid(unsafe_code)]`, zero Python, zero `strassen::internal` usage, and leaves
//! `cozy-model-catalog` untouched for `v0.1.0` until real-GPU parity passes.

#![forbid(unsafe_code)]

pub mod audio_vae;
pub mod caption;
pub mod config;
pub mod context;
pub mod convert;
pub mod dit;
pub mod gpu_backend;
pub mod media;
pub mod pipeline;
#[cfg(any(feature = "cuda", test))]
mod placement;
pub mod prompt;
pub mod rope;
pub mod sampler;
#[cfg(any(feature = "cuda", test))]
mod step_memory;
pub mod vae;

use serde::{Deserialize, Serialize};
use tensorfs::format::Header;

pub use audio_vae::{
    AudioLatentStats, EAR_VAE_DEFAULT_CHUNK_LATENTS, EAR_VAE_DEFAULT_HALO_LATENTS, EarVaeConfig,
    EarVaeDecodeChunk, Magi2AudioDecoderKind, STABLE_AUDIO_OPEN_DEFAULT_CHUNK_LATENTS,
    STABLE_AUDIO_OPEN_DEFAULT_HALO_LATENTS, STABLE_AUDIO_OPEN_HOP_SAMPLES,
    STABLE_AUDIO_OPEN_PREVIEW_LATENT_FPS, STABLE_AUDIO_OPEN_SAMPLE_RATE, StableAudioOpenConfig,
    decode_ear_vae_latents, decode_stable_audio_open_latents, ear_vae_positions,
    fuse_weight_norm_dim0, load_audio_latent_stats, load_ear_vae_weights,
    load_stable_audio_open_decoder_weights, plan_ear_vae_decode_chunks,
    plan_stable_audio_decode_chunks, record_ear_vae_oobleck_decoder_ops,
    record_ear_vae_oobleck_encoder_ops, record_ear_vae_transformer_ops,
    record_stable_audio_oobleck_decoder_ops,
};
pub use caption::{PREVIEW_ISOLATED_CHARS, caption_markdown, preview_text};
pub use config::{
    COZY_ARCH_EAR_VAE_AUDIO, COZY_ARCH_MAGI2_DIT, COZY_ARCH_MAGI2_PREVIEW,
    COZY_ARCH_MAGI2_REFINER, COZY_ARCH_MAGI2_TURBO_VAED, COZY_ARCH_STABLE_AUDIO_OPEN,
    DataProxyConfig, LocalWindowAttnConfig, Magi2Config, Magi2Error, Magi2EvalConfig, Magi2Variant,
    MhcConfig, MhcStyle, MoeConfig, MoeExpertLayout, NUM_MODALITY, ParameterAccounting, Result,
    SwiGlu7Layout,
};
pub use context::{
    ForwardContext, Modality, build_step_time_features, inject_time_features_inplace,
    inject_time_features_ops, sinusoidal_embedding_1d,
};
pub use convert::{
    ExpertSlabLayout, MAGI2_COMPONENT_NAME, MAGI2_MAX_CHUNK_BYTES, Magi2CheckpointStore,
    Magi2ConvertOptions, Magi2ConvertReport as Magi2CheckpointConvertReport, Magi2LoadedTensor,
    Magi2QuantTarget, Magi2QuantizationSummary, Magi2SourceFormat, Magi2TensorPartData,
    SafetensorsFileReader, SafetensorsTensorInfo, ShardFetcher, ShardedSafetensorsReader,
    SlabMatrixLayout, SlabPartSlice, choose_experts_per_slab, convert_magi2_checkpoint,
    paired_slab_aligned_bytes, quantize_int4_convrot256, routed_slab_group_id, slab_down_key,
    slab_gate_up_key, tile_nvfp4_cublas_128x4, transcode_nvfp4_high_to_low_nibbles,
    untile_nvfp4_cublas_128x4,
};
pub use dit::{
    HyperConnectionWeights, MAGI2_NORM_EPS, Magi2KernelHooks, Magi2Refiner, Magi2Transformer,
    MagiAttentionWeights, MagiDenseMlpWeights, MagiLayerMlp, MagiMoEWeights, MagiTransformerLayer,
    PostAdapterWeights, PreAdapterWeights, SWIGLU7_ALPHA, SWIGLU7_BIAS, SWIGLU7_LIMIT,
    attention_with_sinks_f32, grouped_linear_f32, record_attention_ops, record_dense_mlp_ops,
    record_modality_linear_ops, record_modality_rms_norm_ops, record_refiner_ops,
    record_swiglu7_ops, refiner_3d_block_window_visible, rms_norm_f32, sinkhorn_knopp_f32,
    swiglu7_f32, swiglu7_scalar,
};
pub use gpu_backend::{
    RealMagi2Converter, RealMagi2GpuBackend, RealMagi2GpuConfig, quant_format_to_target,
};
pub use media::{
    MAGI2_AUDIO_SAMPLE_RATE, Magi2Mp4MuxConfig, Magi2Mp4MuxSummary, build_contact_sheet_rgb8,
    encode_wav_pcm16_stereo, fps_to_rational, mux_rgb8_frames_to_mp4, resolve_ffmpeg_bin,
    select_contact_sheet_indices, write_contact_sheet_png, write_wav_pcm16_stereo,
};
pub use pipeline::{
    Magi2CheckpointConverter, Magi2ConvertReport, Magi2ConvertRequest, Magi2DistTopology,
    Magi2GenerateReport, Magi2GenerateRequest, Magi2GpuBackend, Magi2KernelParityItem,
    Magi2KernelParityReport, Magi2LoadedModelInfo, Magi2QuantFormat, Magi2StepInput,
    Magi2StepOutput, UnwiredDitGpuBackend, UnwiredMagi2Converter, merge_cfg_step_velocities,
    run_magi2_convert, run_magi2_generate, trilinear_upsample_ncthw_align_corners_f32,
};
pub use prompt::{
    AUDIO_PLACEHOLDER, DEFAULT_PREVIEW_NEGATIVE_PROMPT, FEATURE_DIM, FEATURE_LAYER,
    MAGI2_PROMPT_RULES, MAX_PROMPT_TOKENS, Magi2ChatMessage, Magi2PromptEmbeds,
    NULL_PROMPT_EMBEDS_KEY, PROMPT_EMBEDS_KEY, PromptEncodeOptions, QWEN_IM_END, QWEN_IM_START,
    QWEN_MAX_VIDEO_FRAMES, QWEN_VIDEO_FPS, QWEN35_27B_NUM_LAYERS, ReferenceSlotKind,
    STRASSEN_MEDIA_PLACEHOLDER, SplitBpeTokenization, SplitBpeTokenizer, USER_PROMPT_DELIMITER,
    USER_PROMPT_LABEL, USER_PROMPT_MARKER, build_split_bpe_token_ids, encode_prompt_or_load_file,
    format_magi2_chat_message, load_prompt_embeds_safetensors, qwen35_text_encode_request,
    qwen35_text_encode_spec, rebuild_prompt_suffix_ids, save_prompt_embeds_safetensors,
    slice_prompt_suffix_hidden, validate_qwen35_27b_config,
};
pub use rope::{
    FourierRope, MagiClock, REFERENCE_VIDEO_FPS, ROPE_THETA, ReferenceCoordSpecs, apply_rope_f32,
    apply_rope_ops, build_grid_coords_3axis, build_multimodal_coords, freq_bands, to_4axis,
};
pub use sampler::{
    DualStreamSchedule, EAR_VAE_HOP_SAMPLES, EAR_VAE_SAMPLE_RATE, MagCacheConfig,
    MagCacheController, MagCacheDecision, apply_refiner_noise_f32, cfg_merge_velocity_f32,
    euler_step_f32, hold_first_frame_i2v, latent_lengths, preview_latent_lengths, shift_sigma,
    PREVIEW_SECONDS, StreamSolver, flagship_noise, preview_noise, preview_schedule,
    shifted_schedule, stream_seed, tail_frames, zero_snr_ddpm_sigma,
};
pub use vae::{
    TurboVaedConfig, TurboVaedDecodedVideo, TurboVaedTemporalWindow, TurboVaedWindowShard,
    WAN22_CAUSAL_CACHE_T, WAN22_LATENT_MEAN, WAN22_LATENT_STD, Wan22CausalEncodeChunk,
    Wan22VaeEncoderConfig, build_turbo_vaed_tile_plan, decode_turbo_vaed_to_rgb8,
    denormalize_wan22_latents, load_turbo_vaed_weights, plan_turbo_vaed_windows,
    plan_wan22_causal_encode_chunks, record_turbo_vaed_chunk_ops, record_wan22_frame_encoder_ops,
};

/// Canonical license string required inside [`NonCommercialAttestation`] for `Flagship482B`.
pub const MAGI_COMMUNITY_LICENSE_V1: &str = "MAGI-Model-Community-License-1.0";

/// Explicit non-commercial BYO-weights attestation required before loading or running
/// [`Magi2Variant::Flagship482B`] (`cozy.magi2.dit/1`).
///
/// Upstream `sand-ai/MAGI-2` (482B) and all quantized derivatives are governed by the
/// `MAGI Model Community License v1.0`, which classifies all for-profit use (including internal
/// evaluation/R&D) as Commercial Use requiring prior written authorization from Sand AI.
/// Apache-2.0 [`Magi2Variant::Preview114B`] and [`Magi2Variant::Refiner7B`] do NOT require this
/// attestation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NonCommercialAttestation {
    /// Must equal [`MAGI_COMMUNITY_LICENSE_V1`].
    pub acknowledged_license: String,
    /// Caller affirms strictly non-commercial use (or holds written Sand AI commercial rights).
    pub non_commercial_use_confirmed: bool,
    /// Caller affirms weights are user-supplied BYO local files (never hosted on commercial TensorHub).
    pub byo_local_weights_confirmed: bool,
    /// Human-readable description of local BYO weight origin (e.g. local path or user tag).
    pub weight_origin: String,
}

impl NonCommercialAttestation {
    /// Construct a valid non-commercial BYO-local-weights attestation for `Flagship482B`.
    pub fn byo_non_commercial(weight_origin: impl Into<String>) -> Self {
        Self {
            acknowledged_license: MAGI_COMMUNITY_LICENSE_V1.to_owned(),
            non_commercial_use_confirmed: true,
            byo_local_weights_confirmed: true,
            weight_origin: weight_origin.into(),
        }
    }

    /// Validate that every required attestation field is explicitly confirmed.
    pub fn validate(&self) -> Result<()> {
        if self.acknowledged_license != MAGI_COMMUNITY_LICENSE_V1 {
            return Err(Magi2Error::LicenseGate(format!(
                "Flagship482B requires acknowledging {:?}, got {:?}",
                MAGI_COMMUNITY_LICENSE_V1, self.acknowledged_license
            )));
        }
        if !self.non_commercial_use_confirmed {
            return Err(Magi2Error::LicenseGate(
                "Flagship482B (MAGI Model Community License v1.0) requires explicit non-commercial confirmation"
                    .into(),
            ));
        }
        if !self.byo_local_weights_confirmed || self.weight_origin.trim().is_empty() {
            return Err(Magi2Error::LicenseGate(
                "Flagship482B requires user-supplied BYO local weights (non-empty weight_origin); \
                 use Apache-2.0 Preview114B + Refiner7B for commercial runs"
                    .into(),
            ));
        }
        Ok(())
    }
}

/// Enforce MAGI-2 licensing safety before opening or running a variant.
///
/// - [`Magi2Variant::Preview114B`] & [`Magi2Variant::Refiner7B`] (Apache 2.0): always allowed,
///   with or without an attestation.
/// - [`Magi2Variant::Flagship482B`] (`MAGI Model Community License v1.0`): refused loudly unless a
///   valid [`NonCommercialAttestation`] is supplied.
pub fn verify_variant_license_gate(
    variant: Magi2Variant,
    attestation: Option<&NonCommercialAttestation>,
) -> Result<()> {
    if !variant.requires_non_commercial_attestation() {
        return Ok(());
    }
    let Some(att) = attestation else {
        return Err(Magi2Error::LicenseGate(format!(
            "refused to load {variant:?} ({}): governed by {}. Provide an explicit \
             NonCommercialAttestation for local BYO non-commercial weights, or select Apache-2.0 \
             Preview114B ({}) + Refiner7B ({})",
            variant.arch(),
            variant.license_id(),
            COZY_ARCH_MAGI2_PREVIEW,
            COZY_ARCH_MAGI2_REFINER,
        )));
    };
    att.validate()
}

/// Declared `cozytensors/2` component roles expected for a MAGI-2 checkpoint bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Magi2ComponentManifest {
    pub variant: Magi2Variant,
    pub dit_arch: &'static str,
    pub text_encoder_arch: &'static str,
    pub video_decoder_arch: &'static str,
    pub audio_vae_arch: &'static str,
}

impl Magi2ComponentManifest {
    /// Canonical `cozytensors/2` component architecture tags for `variant`.
    pub const fn for_variant(variant: Magi2Variant) -> Self {
        let audio_vae_arch = match variant {
            Magi2Variant::Preview114B | Magi2Variant::Refiner7B => COZY_ARCH_STABLE_AUDIO_OPEN,
            Magi2Variant::Flagship482B => COZY_ARCH_EAR_VAE_AUDIO,
        };
        Self {
            variant,
            dit_arch: variant.arch(),
            text_encoder_arch: tensorfs::format::COZY_ARCH_QWEN3_5_LM,
            video_decoder_arch: COZY_ARCH_MAGI2_TURBO_VAED,
            audio_vae_arch,
        }
    }
}

/// High-level MAGI-2 pipeline configuration scaffold inspected from a `cozytensors/2` header or
/// constructed from a validated [`Magi2Config`].
#[derive(Debug, Clone)]
pub struct Magi2PipelineScaffold {
    pub config: Magi2Config,
    pub manifest: Magi2ComponentManifest,
    pub hooks: Magi2KernelHooks,
    pub magcache: MagCacheConfig,
}

impl Magi2PipelineScaffold {
    /// Construct a license-verified [`Magi2PipelineScaffold`] from a validated [`Magi2Config`].
    pub fn open(
        config: Magi2Config,
        attestation: Option<&NonCommercialAttestation>,
        hooks: Magi2KernelHooks,
        magcache: MagCacheConfig,
    ) -> Result<Self> {
        config.validate()?;
        verify_variant_license_gate(config.variant, attestation)?;
        let manifest = Magi2ComponentManifest::for_variant(config.variant);
        Ok(Self {
            config,
            manifest,
            hooks,
            magcache,
        })
    }

    /// Inspect a `cozytensors/2` [`Header`] component (default `"transformer"`), enforcing both
    /// `cozytensors/2` format and the [`verify_variant_license_gate`] policy.
    pub fn from_v2_header(
        header: &Header,
        component_name: &str,
        attestation: Option<&NonCommercialAttestation>,
    ) -> Result<Self> {
        if !header.is_v2() {
            return Err(Magi2Error::Config(
                tensorfs::format::V2_REQUIRED_ERROR.into(),
            ));
        }
        let arch = header.component_arch(component_name).ok_or_else(|| {
            Magi2Error::Config(format!(
                "cozytensors/2 header missing component {component_name:?} arch tag"
            ))
        })?;
        let variant = Magi2Variant::from_arch(arch).ok_or_else(|| {
            Magi2Error::Config(format!(
                "component {component_name:?} has unrecognized MAGI-2 arch {arch:?}"
            ))
        })?;
        verify_variant_license_gate(variant, attestation)?;
        let component = header.component(component_name).ok_or_else(|| {
            Magi2Error::Config(format!(
                "cozytensors/2 header missing component {component_name:?}"
            ))
        })?;
        let config = Magi2Config::from_cozytensors_component(component, Some(arch))?;
        Self::open(
            config,
            attestation,
            Magi2KernelHooks::default(),
            MagCacheConfig::disabled(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flagship_482b_requires_non_commercial_attestation_while_preview_and_refiner_are_apache2() {
        // Preview 114B and Refiner 7B are clean Apache 2.0: open with zero attestation!
        let preview = Magi2PipelineScaffold::open(
            Magi2Config::preview_114b(),
            None,
            Magi2KernelHooks::default(),
            MagCacheConfig::disabled(),
        )
        .unwrap();
        assert_eq!(preview.manifest.dit_arch, COZY_ARCH_MAGI2_PREVIEW);
        assert_eq!(preview.manifest.video_decoder_arch, COZY_ARCH_MAGI2_TURBO_VAED);
        assert_eq!(preview.manifest.audio_vae_arch, COZY_ARCH_STABLE_AUDIO_OPEN);

        let refiner = Magi2PipelineScaffold::open(
            Magi2Config::refiner_7b(),
            None,
            Magi2KernelHooks::default(),
            MagCacheConfig::disabled(),
        )
        .unwrap();
        assert_eq!(refiner.manifest.dit_arch, COZY_ARCH_MAGI2_REFINER);

        // Flagship 482B MUST refuse without explicit non-commercial BYO attestation!
        let refused = Magi2PipelineScaffold::open(
            Magi2Config::flagship_482b(),
            None,
            Magi2KernelHooks::default(),
            MagCacheConfig::disabled(),
        );
        assert!(matches!(refused, Err(Magi2Error::LicenseGate(_))));

        // Partial/invalid attestation is also refused loudly.
        let mut bad_att = NonCommercialAttestation::byo_non_commercial("/local/magi2");
        bad_att.non_commercial_use_confirmed = false;
        assert!(matches!(
            verify_variant_license_gate(Magi2Variant::Flagship482B, Some(&bad_att)),
            Err(Magi2Error::LicenseGate(_))
        ));

        // Explicit valid BYO non-commercial attestation permits Flagship 482B.
        let good_att = NonCommercialAttestation::byo_non_commercial("/local/byo/magi2-nvfp4");
        let flagship = Magi2PipelineScaffold::open(
            Magi2Config::flagship_482b(),
            Some(&good_att),
            Magi2KernelHooks::low_vram_6gib(),
            MagCacheConfig::disabled(),
        )
        .unwrap();
        assert_eq!(flagship.manifest.dit_arch, COZY_ARCH_MAGI2_DIT);
        assert_eq!(flagship.hooks.moe_head_tile_size, Some(1));
        assert!(!flagship.magcache.enabled);
    }
}
