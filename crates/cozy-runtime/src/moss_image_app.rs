//! Real prompt-conditioned `moss-image` handler (`xs-238` Tier 2).
//!
//! Wires `cozy-runtime`'s `ModelFamily::MossImage` execution to:
//! - Live `cozy-llama` IPC Qwen3.5-9B `FinalNorm` hidden-state extraction (chat template
//!   `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n`, `max_length = 4096`)
//!   via [`crate::llm_client`] or precomputed `.safetensors` override (refusing silent fallback!).
//! - Optional structured layout compilation via [`moss_image::compile_layout_prompt`].
//! - [`moss_image::MossImagePipeline`] (42 single-stream SiTU DiT blocks, 2-block `TextProjection`,
//!   `t = 0` reference KV cache, `UNCOND_SKIP = {22}` CFG, `MossSnappedSchedule`).
//! - Shared asymmetric `[96, 192, 384, 384]` `AutoencoderKLFlux2` ([`moss_image::MossVae`]) +
//!   PNG / lossless WebP output encoding.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use moss_image::{
    LayoutRegion, MOSS_DEFAULT_GUIDANCE, MOSS_DEFAULT_STEPS, MOSS_MAX_REFERENCES,
    MossImagePipeline, compile_layout_prompt,
};
use serde_json::Value;
use strassen::adapter::{AttentionBackend, InferenceProfile, QuantPolicy};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::model::{GenerateRequest, Pipeline, ReferenceMedia, ReferenceRole, TaskKind};
use strassen::models::ModelFamily;
use strassen::v1::tensor::DType;
use strassen::{Error, Result};

use crate::llm_client::{
    SharedLlmClientCache, ExtractedHiddenStates, LlmClientConfig,
    resolve_moss_image_hidden_states_cached,
};
use crate::media_io::{
    ImageFormat, ImageInputSource, IpcStepCallbacks, encode_rgb_with_format,
};
use crate::server::{GeneratedImage, GenerationParams, send_progress_frame};
use crate::warm_cache::WarmRunnerKey;
#[cfg(feature = "cuda")]
use crate::warm_cache::{ConstructionWarmCache, WarmRunner};

#[cfg(feature = "cuda")]
use moss_image::{MOSSImageTransformer, MossImageConfig, MossVae};
#[cfg(feature = "cuda")]
use strassen::engine::EngineConfig;
#[cfg(feature = "cuda")]
use strassen::v1::weights::WeightLoader;
#[cfg(feature = "cuda")]
use tensorfs::store::Checkpoint;

/// MOSS-Image request extensions parsed alongside [`GenerationParams`].
#[derive(Debug, Clone)]
pub struct MossImageRequestExtras {
    pub references: Vec<ImageInputSource>,
    pub init_image: Option<ImageInputSource>,
    pub denoise: f64,
    pub upscale: bool,
    pub regions: Vec<LayoutRegion>,
    pub output_format: ImageFormat,
    pub hidden_states_path: Option<PathBuf>,
    pub negative_hidden_states_path: Option<PathBuf>,
    pub profile: InferenceProfile,
    pub attention_backend: Option<AttentionBackend>,
}

impl Default for MossImageRequestExtras {
    fn default() -> Self {
        Self {
            references: Vec::new(),
            init_image: None,
            denoise: 1.0,
            upscale: false,
            regions: Vec::new(),
            output_format: ImageFormat::Png,
            hidden_states_path: None,
            negative_hidden_states_path: None,
            profile: InferenceProfile::Quality,
            attention_backend: None,
        }
    }
}

impl MossImageRequestExtras {
    /// Parse MOSS-Image extensions from a `PrepareRequest` / `Invoke` payload.
    pub fn from_payload(
        payload: &Value,
        entrypoint: &str,
        inputs_map: &BTreeMap<String, PathBuf>,
    ) -> std::result::Result<Self, String> {
        let upscale = entrypoint.to_ascii_lowercase().contains("upscale")
            || payload
                .as_object()
                .and_then(|o| o.get("upscale"))
                .and_then(Value::as_bool)
                .unwrap_or(false);
        let Some(obj) = payload.as_object() else {
            return Ok(Self {
                upscale,
                ..Self::default()
            });
        };

        let mut references = Vec::new();
        if let Some(arr_val) = obj
            .get("references")
            .or_else(|| obj.get("reference_images"))
            .or_else(|| obj.get("pictures"))
            .filter(|v| !v.is_null())
        {
            let arr = arr_val
                .as_array()
                .ok_or_else(|| "`references` must be a JSON array".to_owned())?;
            if arr.len() > MOSS_MAX_REFERENCES {
                return Err(format!(
                    "MOSS-Image supports at most {MOSS_MAX_REFERENCES} reference images (got {})",
                    arr.len()
                ));
            }
            for (i, item) in arr.iter().enumerate() {
                references.push(ImageInputSource::from_json(
                    item,
                    inputs_map,
                    &format!("references[{i}]"),
                )?);
            }
        }
        if references.is_empty() {
            let extracted = crate::media_io::extract_prompt_and_references(obj, inputs_map)?;
            if extracted.image_references.len() > MOSS_MAX_REFERENCES {
                return Err(format!(
                    "MOSS-Image supports at most {MOSS_MAX_REFERENCES} reference images (got {})",
                    extracted.image_references.len()
                ));
            }
            for (_, src) in extracted.image_references {
                references.push(src);
            }
        }

        let init_image = obj
            .get("init_image")
            .or_else(|| obj.get("image"))
            .filter(|v| !v.is_null())
            .map(|v| ImageInputSource::from_json(v, inputs_map, "init_image"))
            .transpose()?;

        let denoise = match obj
            .get("denoise")
            .or_else(|| obj.get("strength"))
            .filter(|v| !v.is_null())
        {
            None => 1.0,
            Some(v) => {
                let d = v
                    .as_f64()
                    .ok_or_else(|| "`denoise` must be a number in (0.0, 1.0]".to_owned())?;
                if !d.is_finite() || d <= 0.0 || d > 1.0 {
                    return Err(format!("`denoise` ({d}) must be finite and in (0.0, 1.0]"));
                }
                d
            }
        };

        let regions = match obj.get("regions").filter(|v| !v.is_null()) {
            None => Vec::new(),
            Some(v) => serde_json::from_value::<Vec<LayoutRegion>>(v.clone())
                .map_err(|e| format!("invalid MOSS-Image `regions`: {e}"))?,
        };

        let output_format = match obj.get("output_format").and_then(Value::as_str) {
            Some(s) => ImageFormat::parse(s)?,
            None => ImageFormat::Png,
        };

        let hidden_states_path = obj
            .get("hidden_states_path")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        let negative_hidden_states_path = obj
            .get("negative_hidden_states_path")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);

        let (profile, attention_backend) = crate::parse_inference_profile_and_attention(obj)?;

        Ok(Self {
            references,
            init_image,
            denoise,
            upscale,
            regions,
            output_format,
            hidden_states_path,
            negative_hidden_states_path,
            profile,
            attention_backend,
        })
    }

    pub fn resolve_inputs(&mut self, inputs_map: &BTreeMap<String, PathBuf>) {
        for r in &mut self.references {
            r.resolve_inputs(inputs_map);
        }
        if let Some(ref mut src) = self.init_image {
            src.resolve_inputs(inputs_map);
        }
    }

    pub const fn default_steps() -> usize {
        MOSS_DEFAULT_STEPS
    }

    pub const fn default_guidance() -> f32 {
        MOSS_DEFAULT_GUIDANCE
    }
}

/// Fetch and validate real MOSS-Image Qwen3.5-9B `FinalNorm` hidden states via `cozy-llama` IPC
/// or precomputed `.safetensors` override (refusing silent fallback!).
pub fn prepare_moss_image_conditioning_cached(
    prompt: &str,
    expected_hidden_dim: usize,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
) -> Result<ExtractedHiddenStates> {
    let hs = resolve_moss_image_hidden_states_cached(
        llm_cfg,
        llm_cache,
        precomputed_override,
        prompt,
        expected_hidden_dim,
    )?;
    if hs.hidden_dim != expected_hidden_dim {
        return Err(Error::Config(format!(
            "MOSS-Image Qwen3.5 hidden_dim ({}) != expected ({expected_hidden_dim})",
            hs.hidden_dim
        )));
    }
    Ok(hs)
}

/// Execute MOSS-Image end-to-end against an already-constructed [`MossImagePipeline`]
/// (with wired [`moss_image::MossVae`]). Works identically on both CPU and CUDA engines.
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_moss_image_with_pipeline<W: Write + Send>(
    request_id: &str,
    engine: Arc<Engine>,
    pipeline: &mut MossImagePipeline,
    params: &GenerationParams,
    extras: &MossImageRequestExtras,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<(Vec<GeneratedImage>, bool, u64)> {
    let cfg = pipeline.transformer().config.clone();
    let expected_dim = cfg.text_dim;

    let compiled_prompt =
        compile_layout_prompt(&params.prompt, &extras.regions, params.width, params.height)?;

    // 1. Extract positive (and optional negative for CFG) Qwen3.5-9B conditioning.
    let pos_hs = prepare_moss_image_conditioning_cached(
        &compiled_prompt,
        expected_dim,
        llm_cfg,
        llm_cache,
        extras.hidden_states_path.as_deref(),
    )?;
    let use_cfg = params.guidance_scale > 1.0;
    let neg_hs = if use_cfg {
        Some(prepare_moss_image_conditioning_cached(
            &params.negative_prompt,
            expected_dim,
            llm_cfg,
            llm_cache,
            extras.negative_hidden_states_path.as_deref(),
        )?)
    } else {
        None
    };

    // 2. Decode optional reference images & StartFrame.
    let mut ref_media: Vec<ReferenceMedia> = Vec::with_capacity(
        extras.references.len() + usize::from(extras.init_image.is_some()),
    );
    if let Some(ref init_src) = extras.init_image {
        let (w, h, rgb) = init_src.decode_rgb()?;
        let mut media = ReferenceMedia::image(ReferenceRole::StartFrame, rgb, w, h);
        media.weight = extras.denoise as f32;
        ref_media.push(media);
    }
    for src in &extras.references {
        let (w, h, rgb) = src.decode_rgb()?;
        ref_media.push(ReferenceMedia::image(ReferenceRole::Subject, rgb, w, h));
    }

    let task = if extras.upscale {
        TaskKind::Upscale
    } else if !extras.references.is_empty() || extras.init_image.is_some() {
        TaskKind::ImageEdit
    } else {
        TaskKind::TextToImage
    };

    let io_ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024)?;
    let pos_t = {
        let mut t = io_ctx.alloc_persistent([pos_hs.seq_len, expected_dim], DType::Bf16)?;
        io_ctx.upload_bf16_into(&mut t, &pos_hs.hidden_states_bf16)?;
        t
    };
    let neg_t = match neg_hs {
        Some(ref hs) => {
            let mut t = io_ctx.alloc_persistent([hs.seq_len, expected_dim], DType::Bf16)?;
            io_ctx.upload_bf16_into(&mut t, &hs.hidden_states_bf16)?;
            Some(t)
        }
        None => None,
    };

    let num_images = params.num_images.max(1);
    let steps_per_img = params.steps.max(1) as u64;
    let total_steps_all = steps_per_img * u64::from(num_images);
    let mut images = Vec::with_capacity(num_images as usize);
    let mut peak_vram_bytes = 0u64;

    for img_idx in 0..num_images {
        if cancel_flag.load(Ordering::Acquire) {
            return Ok((Vec::new(), true, peak_vram_bytes));
        }
        let img_seed = params.seed.wrapping_add(u64::from(img_idx));
        let mut gen_req = GenerateRequest::text_to_image(
            params.width,
            params.height,
            params.steps.max(1),
        );
        gen_req.task = task;
        gen_req.prompt = Some(compiled_prompt.clone());
        gen_req.neg_prompt = (!params.negative_prompt.is_empty())
            .then(|| params.negative_prompt.clone());
        gen_req.guidance = params.guidance_scale.max(1.0);
        gen_req.seed = img_seed;
        gen_req.turbo = params.turbo;
        gen_req.references = ref_media.clone();
        gen_req.prompt_embeds = Some(pos_t.clone());
        gen_req.neg_prompt_embeds = neg_t.clone();
        gen_req.quant_policy = QuantPolicy::auto();
        gen_req.attn_policy = crate::resolve_image_attention_policy(
            extras.profile,
            extras.attention_backend,
            engine.arch(),
        )?;

        let mut cbs = IpcStepCallbacks::new(
            request_id,
            "denoising",
            u64::from(img_idx) * steps_per_img,
            Some(total_steps_all),
            Arc::clone(&cancel_flag),
            writer,
        );
        let gen_res = pipeline.generate(&gen_req, &mut cbs);
        if let Some(io_err) = cbs.take_io_error() {
            return Err(Error::Io(io_err));
        }
        if cancel_flag.load(Ordering::Acquire) {
            return Ok((Vec::new(), true, peak_vram_bytes));
        }
        let out = gen_res?;
        peak_vram_bytes = peak_vram_bytes.max(out.telemetry.scratch_high_water_bytes as u64);
        if let Some((used, _)) = engine.mem_info() {
            peak_vram_bytes = peak_vram_bytes.max(used);
        }

        let decode_t0 = Instant::now();
        let img = out.images.first().ok_or_else(|| {
            Error::Config(
                "MossImagePipeline returned no decoded image (missing MossVae)".into(),
            )
        })?;
        let shape = img.shape();
        if shape.len() != 3 || shape[2] != 3 || img.dtype() != DType::U8 {
            return Err(Error::Config(format!(
                "MOSS-Image decoded tensor expected [H, W, 3] U8, got shape={shape:?} dtype={}",
                img.dtype()
            )));
        }
        let rgb = io_ctx.to_host_bytes(img)?;
        let out_h = shape[0] as u32;
        let out_w = shape[1] as u32;
        let encoded = encode_rgb_with_format(&rgb, out_w, out_h, extras.output_format)?;
        let decode_ms = decode_t0.elapsed().as_secs_f64() * 1000.0;
        send_progress_frame(
            writer,
            request_id,
            "decoding",
            u64::from(img_idx) + 1,
            u64::from(num_images),
            decode_ms,
            total_steps_all + u64::from(img_idx) + 1,
        )?;
        images.push(GeneratedImage {
            png_bytes: encoded,
            width: out_w,
            height: out_h,
            seed: img_seed,
        });
    }

    Ok((images, false, peak_vram_bytes))
}

/// Build the exact [`WarmRunnerKey`] for MOSS-Image (`MossImagePipeline` + `MossVae`).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn build_moss_image_warm_key(
    device: i32,
    vram_budget_bytes: u64,
    primary_sha256: &str,
    vae_sha256: &str,
    quant_policy: QuantPolicy,
) -> WarmRunnerKey {
    WarmRunnerKey::new(
        ModelFamily::MossImage,
        device,
        vram_budget_bytes,
        primary_sha256,
        vae_sha256,
        quant_policy,
    )
}

/// Resident GPU runner for `ModelFamily::MossImage` cached across warm invokes.
///
/// Field declaration order is safety-critical: `pipeline` (which owns the cached `StepGraph`,
/// persistent `MossStepState`/`MossRefKvCache`, and `StepCtx`) drops BEFORE `engine`.
#[cfg(feature = "cuda")]
pub(crate) struct WarmMossImageRunner {
    pipeline: MossImagePipeline,
    engine: Arc<Engine>,
}

#[cfg(feature = "cuda")]
impl WarmMossImageRunner {
    pub(crate) fn release_gpu_ephemera(&mut self) {
        self.pipeline.clear_graph_cache();
        self.engine.release_ephemeral_buffers();
    }
}

/// Live CUDA GPU execution for `ModelFamily::MossImage`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_moss_image_real_gpu_pipeline<W: Write + Send>(
    request_id: &str,
    primary_checkpoint: Arc<Checkpoint>,
    vae_checkpoint: Option<Arc<Checkpoint>>,
    warm_cache: &ConstructionWarmCache,
    device: i32,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    sidecar_path: &Path,
    params: &GenerationParams,
    extras: &MossImageRequestExtras,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<(Vec<GeneratedImage>, bool, u64)> {
    let vae_source = vae_checkpoint
        .or_else(|| {
            primary_checkpoint
                .header()
                .component("vae")
                .is_some()
                .then(|| Arc::clone(&primary_checkpoint))
        })
        .ok_or_else(|| {
            Error::Config(
                "MOSS-Image checkpoint is missing required `vae` component and no companion VAE binding was provided in Load.models"
                    .into(),
            )
        })?;

    let quant_policy = QuantPolicy::auto();
    let warm_key = build_moss_image_warm_key(
        device,
        vram_budget_bytes,
        &primary_checkpoint.id().sha256,
        &vae_source.id().sha256,
        quant_policy.clone(),
    );

    let (cached, evicted_device) = warm_cache.take_matching_or_evict(&warm_key);
    if let Some(ev_dev) = evicted_device {
        let _ = strassen::alloc::reclaim_idle(ev_dev, true);
    }
    let mut warm = match cached {
        Some(WarmRunner::MossImage(runner)) => *runner,
        _ => {
            let engine = Engine::cuda(
                EngineConfig::new()
                    .with_device(device)
                    .with_sidecar_path(sidecar_path)
                    .with_vmm_streaming(true)
                    .with_optional_vram_budget_bytes(vram_cap_bytes),
            )?;

            let dit_comp = primary_checkpoint
                .component("transformer")
                .map_err(|e| Error::Weights(e.to_string()))?;
            let dit_cfg = MossImageConfig::from_component(dit_comp)
                .map_err(|e| Error::Config(e.to_string()))?;
            let dit_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(&primary_checkpoint),
                "transformer",
                quant_policy,
            )?
            .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
            let transformer = MOSSImageTransformer::load(dit_cfg, &dit_loader)?;
            let vae = MossVae::from_checkpoint(Arc::clone(&engine), vae_source)?;

            // Leave `start_denoise_override` unset so each request's `StartFrame` `ReferenceMedia.weight`
            // supplies its exact `extras.denoise` without leaking across cached invocations.
            let pipeline = MossImagePipeline::new(Arc::clone(&engine), transformer, true).with_vae(vae);
            WarmMossImageRunner { pipeline, engine }
        }
    };

    let res = execute_moss_image_with_pipeline(
        request_id,
        Arc::clone(&warm.engine),
        &mut warm.pipeline,
        params,
        extras,
        llm_cfg,
        llm_cache,
        cancel_flag,
        writer,
    );
    if res.is_ok() {
        warm_cache.insert(warm_key, WarmRunner::MossImage(Box::new(warm)));
    }
    res
}

#[cfg(test)]
mod tests {
    use moss_image::{
        MOSS_DEFAULT_EPS, MOSS_DEFAULT_ROPE_BASE, MOSS_TEXT_ENCODER_MODEL,
        MOSS_TEXT_ENCODER_NORM_KEY, MOSSImageTransformer, MossImageConfig, MossVae,
    };
    use platform::ipc::LocalListener;
    use sdxl::vae::{VaeConfig, VaeDecoder, VaeEncoder};
    use serde_json::json;
    use strassen::engine::Engine;
    use strassen::kernels::{QuantLane, SmArch};
    use strassen::v1::weights::WeightLoader;

    use super::*;

    #[test]
    fn moss_image_request_validation_cozy_llama_and_real_cpu_pipeline() {
        let extras = MossImageRequestExtras::from_payload(
            &json!({
                "regions": [{
                    "box_norm": [0.0, 0.0, 0.5, 0.5],
                    "prompt": "red lantern",
                    "text": null
                }],
                "output_format": "webp"
            }),
            "generate",
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(extras.regions.len(), 1);
        assert_eq!(extras.output_format, ImageFormat::Webp);

        // End-to-end tiny CPU MossImagePipeline + MossVae + mock cozy-llama!
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("moss-llm.ipc");
        let listener = LocalListener::bind(&sock).unwrap();
        let srv = crate::llm_client::tests::spawn_mock_cozy_llama_server(
            listener,
            32,
            6,
            vec![1; 6],
            vec![],
        );
        let llm_cfg = LlmClientConfig {
            endpoint: Some(sock),
            spool_root: Some(dir.path().to_path_buf()),
            ..LlmClientConfig::default()
        };

        let engine = Engine::cpu(SmArch::Sm120);
        let dit_cfg = MossImageConfig {
            dim: 32,
            num_heads: 2,
            head_dim: 16,
            ffn_dim: 64,
            num_layers: 2,
            text_embedder_layers: 1,
            text_dim: 32,
            freq_dim: 16,
            latent_channels: 16,
            rope_base: MOSS_DEFAULT_ROPE_BASE,
            eps: MOSS_DEFAULT_EPS,
            uncond_skip_layers: vec![1],
            text_encoder_model: MOSS_TEXT_ENCODER_MODEL.to_owned(),
            text_encoder_norm_key: MOSS_TEXT_ENCODER_NORM_KEY.to_owned(),
        };
        let dit_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 61);
        let transformer = MOSSImageTransformer::load(dit_cfg, &dit_loader).unwrap();

        let vae_cfg = VaeConfig {
            latent_channels: 4,
            block_out_channels: vec![8, 8],
            layers_per_block: 1,
            norm_num_groups: 4,
            has_batch_norm: false,
            ..VaeConfig::flux2()
        };
        let vae_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 63);
        let enc = VaeEncoder::load(vae_cfg.clone(), &vae_loader).unwrap();
        let dec = VaeDecoder::load(vae_cfg.clone(), &vae_loader).unwrap();
        let vae = MossVae::new(vae_cfg, Some(enc), Some(dec), None, None).unwrap();

        let mut pipeline = MossImagePipeline::new(Arc::clone(&engine), transformer, false)
            .with_vae(vae);
        let params = GenerationParams {
            prompt: "glazed stoneware pitcher".into(),
            negative_prompt: String::new(),
            width: 8,
            height: 8,
            steps: 2,
            guidance_scale: 1.0,
            seed: 17,
            num_images: 1,
            turbo: false,
            aspect_ratio: None,
        };
        let mut sink = Vec::new();
        let (images, cancelled, _peak) = execute_moss_image_with_pipeline(
            "req-moss-1",
            engine,
            &mut pipeline,
            &params,
            &MossImageRequestExtras::default(),
            &llm_cfg,
            None,
            Arc::new(AtomicBool::new(false)),
            &mut sink,
        )
        .unwrap();
        srv.join().unwrap();

        assert!(!cancelled);
        assert_eq!(images.len(), 1);
        assert_eq!((images[0].width, images[0].height), (8, 8));
        assert_eq!(&images[0].png_bytes[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

        // Refuses silent fallback when no cozy-llama socket or precomputed file is set.
        assert!(
            prepare_moss_image_conditioning_cached(
                "missing llm",
                32,
                &LlmClientConfig::default(),
                None,
                None,
            )
            .is_err()
        );
    }
}
