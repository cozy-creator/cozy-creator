//! Real prompt-conditioned Ideogram 4.6 dev (`ModelFamily::Ideogram46`) handler.
//!
//! Wires `cozy-runtime`'s `ModelFamily::Ideogram46` execution (`generate`, `image` canvas box) to:
//! - Live `cozy-llama` IPC Qwen3-VL-8B-Instruct 13-layer raw interleaved extraction
//!   (`l_out-{0,3,6,9,12,15,18,21,24,27,30,33,35}`, `packing = "gemma_interleaved"`, `[S, 53248]`
//!   BF16) via [`crate::llm_client::resolve_ideogram46_hidden_states_cached`], with
//!   `add_generation_prompt = !has_references`, or precomputed `.safetensors` override.
//! - [`ideogram_4_6::Ideogram46Pipeline`] (529-tensor Diffusers split or 461-tensor Comfy fused
//!   34-layer single-stream DiT, 12-step CFG-free `V4_6_TURBO_12` logit-normal Euler loop,
//!   4×4 reference image encoding, optional pixel-space `diff_snapback` editing).
//! - Process-wide [`SharedFlux2VaeCache`] + [`SharedLlmClientCache`] reuse across model swaps.

use std::collections::BTreeMap;
use std::io::Write;
#[cfg(feature = "cuda")]
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use ideogram_4_6::{
    IDEOGRAM46_DEFAULT_ALPHA, IDEOGRAM46_DEFAULT_MU, IDEOGRAM46_DEFAULT_STD,
    IDEOGRAM46_DEFAULT_STEPS, IDEOGRAM46_IN_CHANNELS, IDEOGRAM46_PIXEL_STRIDE,
    Ideogram46DenoiseConditioning, Ideogram46GenerateParams, Ideogram46Pipeline, SnapbackParams,
};
#[cfg(feature = "cuda")]
use ideogram_4_6::{
    Flux2Vae, Ideogram46Config, Ideogram46Flux2VaeBnStats, Ideogram46Transformer,
};
use serde_json::Value;
use strassen::adapter::QuantPolicy;
use strassen::models::ModelFamily;
#[cfg(feature = "cuda")]
use strassen::v1::adapter::{LoraSet, parse_lora_key};
use strassen::{Error, Result};
use strassen_media::image::RgbImage;
#[cfg(feature = "cuda")]
use tensorfs::store::Checkpoint;

use crate::llm_client::{
    LlmClientConfig, SharedLlmClientCache, resolve_ideogram46_hidden_states_cached,
};
use crate::media_io::{ImageFormat, ImageInputSource, encode_rgb_with_format};
use crate::sdxl_app::deterministic_gaussian_f32;
use crate::server::{GeneratedImage, GenerationParams, send_progress_frame};
use crate::warm_cache::{WarmAdapterKey, WarmRunnerKey};
#[cfg(feature = "cuda")]
use crate::warm_cache::{
    ConstructionWarmCache, SharedFlux2VaeCache, SharedFlux2VaeEntry, SharedVaeKey, WarmRunner,
};

#[cfg(feature = "cuda")]
use strassen::engine::{Engine, EngineConfig};
#[cfg(feature = "cuda")]
use strassen::v1::weights::WeightLoader;
#[cfg(feature = "cuda")]
use strassen_components::vae::autoencoder_kl::VaeConfig;

/// Ideogram 4.6 dev request extensions parsed alongside [`GenerationParams`].
#[derive(Debug, Clone)]
pub struct Ideogram46RequestExtras {
    /// Ordered reference images for multi-ref / multi-turn editing.
    pub references: Vec<ImageInputSource>,
    /// Optional binary snapback edit mask.
    pub mask: Option<ImageInputSource>,
    /// Whether pixel-space `diff_snapback` is enabled on same-size edits (default `true`).
    pub snapback: bool,
    /// Optional logit-normal schedule mean `mu` override (default `1.25`).
    pub mu: f64,
    /// Optional logit-normal schedule `std` override (default `2.25`).
    pub std: f64,
    /// Optional resolution-shift slope `alpha` override (default `0.25`).
    pub alpha: f64,
    pub output_format: ImageFormat,
    pub hidden_states_path: Option<PathBuf>,
}

impl Default for Ideogram46RequestExtras {
    fn default() -> Self {
        Self {
            references: Vec::new(),
            mask: None,
            snapback: true,
            mu: IDEOGRAM46_DEFAULT_MU,
            std: IDEOGRAM46_DEFAULT_STD,
            alpha: IDEOGRAM46_DEFAULT_ALPHA,
            output_format: ImageFormat::Png,
            hidden_states_path: None,
        }
    }
}

impl Ideogram46RequestExtras {
    /// Parse Ideogram 4.6 extensions from a `PrepareRequest` / `Invoke` JSON payload.
    pub fn from_payload(
        payload: &Value,
        inputs_map: &BTreeMap<String, PathBuf>,
    ) -> std::result::Result<Self, String> {
        let Some(obj) = payload.as_object() else {
            return Ok(Self::default());
        };

        let mut references = Vec::new();
        let (field_prefix, prompt_val) = if let Some(v) = obj.get("prompt") {
            ("prompt", Some(v))
        } else if let Some(v) = obj.get("instructions") {
            ("instructions", Some(v))
        } else {
            ("prompt", None)
        };
        let has_image_locator = |m: &serde_json::Map<String, Value>| -> bool {
            [
                "path",
                "asset_ref",
                "rgb_base64",
                "rgba_base64",
                "base64",
                "image_base64",
                "data_uri",
                "url",
            ]
            .iter()
            .any(|k| m.get(*k).is_some_and(|v| !v.is_null()))
        };

        if let Some(p_obj) = prompt_val.and_then(Value::as_object)
            && let Some(refs_val) = p_obj.get("references").filter(|v| !v.is_null())
        {
            match refs_val {
                Value::Array(arr) => {
                    for (i, item) in arr.iter().enumerate() {
                        let Some(item_obj) = item.as_object() else {
                            continue;
                        };
                        if let Some(ty) = item_obj.get("type").and_then(Value::as_str)
                            && ty != "image"
                        {
                            continue;
                        }
                        let placeholder_key = format!("{field_prefix}.references.{i}.file");
                        let source = if let Some(file_val) =
                            item_obj.get("file").filter(|v| !v.is_null())
                        {
                            ImageInputSource::from_json(file_val, inputs_map, &placeholder_key)?
                        } else if has_image_locator(item_obj) {
                            ImageInputSource::from_json(item, inputs_map, &placeholder_key)?
                        } else if let Some(mapped) = inputs_map.get(&placeholder_key) {
                            ImageInputSource::Path(mapped.clone())
                        } else {
                            ImageInputSource::Path(PathBuf::from(placeholder_key))
                        };
                        references.push(source);
                    }
                }
                Value::Object(refs_obj) => {
                    for (key, item) in refs_obj {
                        if item.is_null() {
                            continue;
                        }
                        if let Some(ty) = item.get("type").and_then(Value::as_str)
                            && ty != "image"
                        {
                            continue;
                        }
                        let placeholder_key = format!("{field_prefix}.references.{key}.file");
                        let source = if let Some(file_val) =
                            item.get("file").filter(|v| !v.is_null())
                        {
                            ImageInputSource::from_json(file_val, inputs_map, &placeholder_key)?
                        } else if item.as_object().is_some_and(has_image_locator) || item.is_string()
                        {
                            ImageInputSource::from_json(item, inputs_map, &placeholder_key)?
                        } else if let Some(mapped) = inputs_map.get(&placeholder_key) {
                            ImageInputSource::Path(mapped.clone())
                        } else {
                            ImageInputSource::Path(PathBuf::from(placeholder_key))
                        };
                        references.push(source);
                    }
                }
                _ => {
                    return Err(format!(
                        "`{field_prefix}.references` must be a JSON array or object"
                    ));
                }
            }
        }

        if references.is_empty() {
            if let Some(arr_val) = obj
                .get("reference_images")
                .or_else(|| obj.get("references"))
                .or_else(|| obj.get("images"))
                .filter(|v| !v.is_null())
            {
                let arr = arr_val
                    .as_array()
                    .ok_or_else(|| "`reference_images` must be a JSON array".to_owned())?;
                for (i, item) in arr.iter().enumerate() {
                    references.push(ImageInputSource::from_json(
                        item,
                        inputs_map,
                        &format!("reference_images[{i}]"),
                    )?);
                }
            } else if let Some(single) = obj.get("image").filter(|v| !v.is_null()) {
                references.push(ImageInputSource::from_json(single, inputs_map, "image")?);
            }
        }

        let mask = obj
            .get("mask")
            .or_else(|| obj.get("mask_image"))
            .filter(|v| !v.is_null())
            .map(|v| ImageInputSource::from_json(v, inputs_map, "mask"))
            .transpose()?;

        let snapback = obj
            .get("snapback")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let mu = obj
            .get("mu")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite())
            .unwrap_or(IDEOGRAM46_DEFAULT_MU);
        let std = obj
            .get("std")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(IDEOGRAM46_DEFAULT_STD);
        let alpha = obj
            .get("alpha")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite())
            .unwrap_or(IDEOGRAM46_DEFAULT_ALPHA);

        let output_format = match obj.get("output_format").and_then(Value::as_str) {
            Some(s) => ImageFormat::parse(s)?,
            None => ImageFormat::Png,
        };
        let hidden_states_path = obj
            .get("hidden_states_path")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);

        Ok(Self {
            references,
            mask,
            snapback,
            mu,
            std,
            alpha,
            output_format,
            hidden_states_path,
        })
    }

    pub fn resolve_inputs(&mut self, inputs_map: &BTreeMap<String, PathBuf>) {
        for r in &mut self.references {
            r.resolve_inputs(inputs_map);
        }
        if let Some(ref mut m) = self.mask {
            m.resolve_inputs(inputs_map);
        }
    }

    pub fn default_steps() -> usize {
        IDEOGRAM46_DEFAULT_STEPS
    }

    /// Ideogram 4.6 dev is CFG-free (`1.0`).
    pub fn default_guidance() -> f32 {
        1.0
    }
}

/// Bound TensorFS PEFT LoRA slot resolved from `Load.models` for an Ideogram 4.6 invocation.
#[cfg(feature = "cuda")]
#[derive(Debug, Clone)]
pub(crate) struct Ideogram46LoraSlot {
    pub(crate) slot_name: String,
    pub(crate) checkpoint: Arc<Checkpoint>,
    pub(crate) sha256: String,
}

#[cfg(feature = "cuda")]
pub(crate) fn extract_ideogram46_lora_slots<'a>(
    active_dit_checkpoint: &Arc<Checkpoint>,
    slots: impl IntoIterator<Item = (&'a str, &'a Arc<Checkpoint>)>,
) -> Vec<Ideogram46LoraSlot> {
    let primary_sha = &active_dit_checkpoint.id().sha256;
    let mut out = Vec::new();
    for (slot_name, ck) in slots {
        if Arc::ptr_eq(ck, active_dit_checkpoint)
            || &ck.id().sha256 == primary_sha
            || crate::server::is_optional_companion_slot(slot_name)
        {
            continue;
        }
        let Some(tf) = ck.header().component("transformer") else {
            continue;
        };
        if !tf.tensors.iter().any(|t| parse_lora_key(&t.key).is_some()) {
            continue;
        }
        out.push(Ideogram46LoraSlot {
            slot_name: slot_name.to_owned(),
            checkpoint: Arc::clone(ck),
            sha256: ck.id().sha256.clone(),
        });
    }
    out
}

#[cfg(feature = "cuda")]
fn load_ideogram46_lora_set(slots: &[Ideogram46LoraSlot]) -> Result<Option<Arc<LoraSet>>> {
    if slots.is_empty() {
        return Ok(None);
    }
    let mut set = LoraSet::empty();
    for slot in slots {
        let mut adapter =
            flux_2::load_flux2_turbo_lora_from_checkpoint(&slot.checkpoint, 1.0).map_err(|e| {
                Error::Weights(format!(
                    "failed to load Ideogram 4.6 LoRA slot {:?} ({}): {e}",
                    slot.slot_name, slot.sha256
                ))
            })?;
        adapter.name = format!("{}:{}", slot.slot_name, slot.sha256);
        set.push(adapter);
    }
    Ok(Some(Arc::new(set)))
}

#[cfg(feature = "cuda")]
fn decode_tfs_f32(dtype: &tensorfs::format::Dtype, raw: &[u8]) -> Result<Vec<f32>> {
    match dtype {
        tensorfs::format::Dtype::F32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect()),
        tensorfs::format::Dtype::BF16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| strassen::scheduler::bf16_bits_to_f32(u16::from_le_bytes(b)))
            .collect()),
        other => Err(Error::Weights(format!(
            "unsupported VAE BN stats dtype {other:?} (expected F32 or BF16)"
        ))),
    }
}

#[cfg(feature = "cuda")]
fn read_flux2_vae_bn_stats(vae_checkpoint: &Checkpoint) -> Result<Ideogram46Flux2VaeBnStats> {
    let comp = vae_checkpoint
        .component("vae")
        .map_err(|e| Error::Weights(format!("checkpoint missing 'vae' component: {e}")))?;
    let cfg = VaeConfig::from_component(comp)?;
    if !cfg.has_batch_norm {
        return Ok(Ideogram46Flux2VaeBnStats::none());
    }
    let read_f32_vec = |key: &str| -> Result<Option<Vec<f32>>> {
        let Some(t) = comp.tensors.iter().find(|t| t.key == key) else {
            return Ok(None);
        };
        let raw = vae_checkpoint
            .read("vae", key)
            .map_err(|e| Error::Weights(format!("read vae.{key}: {e}")))?;
        Ok(Some(decode_tfs_f32(&t.dtype, &raw)?))
    };
    Ok(Ideogram46Flux2VaeBnStats {
        bn_mean: read_f32_vec("bn.running_mean")?,
        bn_var: read_f32_vec("bn.running_var")?,
        bn_eps: cfg.batch_norm_eps,
    })
}

/// Execute Ideogram 4.6 dev generation against any caller-provided [`Ideogram46Pipeline`]
/// (CPU or CUDA).
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn execute_ideogram46_with_pipeline<W: Write + Send>(
    request_id: &str,
    pipeline: &mut Ideogram46Pipeline,
    params: &GenerationParams,
    extras: &Ideogram46RequestExtras,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<(Vec<GeneratedImage>, bool, u64)> {
    let t_start = Instant::now();

    // 1. Decode any reference images and optional mask.
    let mut ref_images: Vec<RgbImage> = Vec::with_capacity(extras.references.len());
    for src in &extras.references {
        let (w, h, rgb) = src.decode_rgb()?;
        ref_images.push(
            RgbImage::new(w as usize, h as usize, rgb)
                .map_err(|e| Error::Media(format!("reference image: {e}")))?,
        );
    }
    let mask_gray: Option<(Vec<u8>, usize, usize)> = match extras.mask.as_ref() {
        Some(m) => {
            let (w, h, rgb) = m.decode_rgb()?;
            let gray: Vec<u8> = rgb.chunks_exact(3).map(|px| px[0]).collect();
            Some((gray, w as usize, h as usize))
        }
        None => None,
    };

    let has_references = !ref_images.is_empty();

    // 2. Encode prompt via Qwen3-VL-8B-Instruct 13-layer `GemmaInterleaved` extraction
    //    (`add_generation_prompt = !has_references`).
    let llm_dim = pipeline.transformer().config.llm_features_dim;
    let hs = resolve_ideogram46_hidden_states_cached(
        llm_cfg,
        llm_cache,
        extras.hidden_states_path.as_deref(),
        &params.prompt,
        has_references,
        llm_dim,
    )?;

    // 3. Encode reference images through shared Flux2Vae into 4x4 `(ph, pw, C=32)` tokens.
    let reference_latents = pipeline.encode_reference_images(&ref_images)?;
    let cond = Ideogram46DenoiseConditioning {
        llm_features_bf16: hs.hidden_states_bf16,
        num_text_tokens: hs.seq_len,
        llm_features_dim: hs.hidden_dim,
        reference_latents,
    };

    let grid_h = (params.height / IDEOGRAM46_PIXEL_STRIDE) as usize;
    let grid_w = (params.width / IDEOGRAM46_PIXEL_STRIDE) as usize;
    let latent_elems = grid_h * grid_w * IDEOGRAM46_IN_CHANNELS;

    let num_images = params.num_images.max(1);
    let mut images = Vec::with_capacity(num_images as usize);
    for img_idx in 0..num_images {
        let img_seed = params.seed.wrapping_add(u64::from(img_idx));
        let init_latents = deterministic_gaussian_f32(img_seed, latent_elems);

        let gen_params = Ideogram46GenerateParams {
            width: params.width,
            height: params.height,
            steps: params.steps,
            mu: extras.mu,
            std: extras.std,
            alpha: extras.alpha,
            seed: img_seed,
            snapback: extras.snapback,
            snapback_params: SnapbackParams::default(),
        };

        let mut last_step = Instant::now();
        let out = pipeline.generate_rgb8(
            &gen_params,
            &cond,
            init_latents,
            ref_images.first(),
            mask_gray
                .as_ref()
                .map(|(b, w, h)| (b.as_slice(), *w, *h)),
            |step, total| {
                let step_ms = last_step.elapsed().as_secs_f64() * 1000.0;
                last_step = Instant::now();
                let _ = send_progress_frame(
                    writer,
                    request_id,
                    "denoising",
                    step as u64,
                    total as u64,
                    step_ms,
                    1,
                );
            },
            || cancel_flag.load(Ordering::Relaxed),
        )?;

        if out.cancelled {
            return Ok((Vec::new(), true, 0));
        }

        let encoded = match extras.output_format {
            ImageFormat::Png => out.png_bytes,
            other => encode_rgb_with_format(
                &out.image.rgb8,
                out.image.width,
                out.image.height,
                other,
            )?,
        };
        images.push(GeneratedImage {
            png_bytes: encoded,
            width: out.image.width,
            height: out.image.height,
            seed: img_seed,
        });
    }

    tracing::info!(
        request_id,
        width = params.width,
        height = params.height,
        steps = params.steps,
        refs = ref_images.len(),
        snapback = extras.snapback,
        elapsed_ms = t_start.elapsed().as_millis() as u64,
        "ideogram-4-6 generation complete"
    );

    Ok((images, false, 0))
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn ideogram46_adapter_keys(lora_digests: &[(String, String)]) -> Vec<WarmAdapterKey> {
    lora_digests
        .iter()
        .map(|(name, sha)| WarmAdapterKey::new(name.clone(), sha.clone(), "lora", 1.0))
        .collect()
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn build_ideogram46_warm_key(
    device: i32,
    vram_budget_bytes: u64,
    primary_sha256: &str,
    vae_weights_fp: &str,
    quant_policy: QuantPolicy,
) -> WarmRunnerKey {
    WarmRunnerKey::new(
        ModelFamily::Ideogram46,
        device,
        vram_budget_bytes,
        primary_sha256,
        vae_weights_fp,
        quant_policy,
    )
}

/// Resident GPU runner for `ModelFamily::Ideogram46` cached across warm invokes on
/// `LoadedConstruction`.
///
/// Field declaration order is safety-critical: `pipeline` drops BEFORE `engine`.
#[cfg(feature = "cuda")]
pub(crate) struct WarmIdeogram46Runner {
    pipeline: Ideogram46Pipeline,
    active_adapters: Vec<WarmAdapterKey>,
    engine: Arc<Engine>,
}

#[cfg(feature = "cuda")]
impl WarmIdeogram46Runner {
    pub(crate) fn release_gpu_ephemera(&mut self) {
        self.pipeline.clear_graph_cache();
        self.engine.release_ephemeral_buffers();
        self.engine.reclaim_own_vmm_weights();
    }

    pub(crate) fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(&self.engine)]
    }
}

/// Live CUDA GPU execution for `ModelFamily::Ideogram46` backed by unified
/// [`ConstructionWarmCache`], [`SharedFlux2VaeCache`], and [`SharedLlmClientCache`].
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_ideogram46_real_gpu_pipeline<W: Write + Send>(
    request_id: &str,
    dit_checkpoint: Arc<Checkpoint>,
    vae_checkpoint: Option<Arc<Checkpoint>>,
    lora_slots: &[Ideogram46LoraSlot],
    warm_cache: &ConstructionWarmCache,
    shared_flux2_vae: &SharedFlux2VaeCache,
    device: i32,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    sidecar_path: &Path,
    params: &GenerationParams,
    extras: &Ideogram46RequestExtras,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<(Vec<GeneratedImage>, bool, u64)> {
    let vae_source = vae_checkpoint
        .or_else(|| {
            dit_checkpoint
                .header()
                .component("vae")
                .is_some()
                .then(|| Arc::clone(&dit_checkpoint))
        })
        .ok_or_else(|| {
            Error::Config(
                "Ideogram 4.6 checkpoint is missing required `vae` component and no companion VAE binding was provided in Load.models"
                    .into(),
            )
        })?;

    let quant_policy = QuantPolicy::auto();
    let vae_key = SharedVaeKey::from_flux2_vae_checkpoint(device, &vae_source);
    let vae_warm_tag = vae_key.warm_key_tag();
    let lora_digests: Vec<(String, String)> = lora_slots
        .iter()
        .map(|s| (s.slot_name.clone(), s.sha256.clone()))
        .collect();
    let requested_adapters = ideogram46_adapter_keys(&lora_digests);
    let warm_key = build_ideogram46_warm_key(
        device,
        vram_budget_bytes,
        &dit_checkpoint.id().sha256,
        &vae_warm_tag,
        quant_policy.clone(),
    );

    let (cached, evicted_device) = warm_cache.take_matching_or_evict(&warm_key);
    if let Some(ev_dev) = evicted_device {
        let _ = strassen::alloc::reclaim_idle(ev_dev, true);
    }
    let mut warm = match cached {
        Some(WarmRunner::Ideogram46(mut runner)) => {
            if runner.active_adapters != requested_adapters {
                let lora_set = load_ideogram46_lora_set(lora_slots)?;
                runner.pipeline.set_loras(lora_set);
                runner.active_adapters = requested_adapters.clone();
            }
            *runner
        }
        _ => {
            let engine = Engine::cuda(
                EngineConfig::new()
                    .with_device(device)
                    .with_sidecar_path(sidecar_path)
                    .with_vmm_streaming(true)
                    .with_optional_vram_budget_bytes(vram_cap_bytes),
            )?;

            let dit_comp = dit_checkpoint
                .component("transformer")
                .map_err(|e| Error::Weights(e.to_string()))?;
            let dit_cfg = Ideogram46Config::from_component(dit_comp)
                .map_err(|e| Error::Config(e.to_string()))?;
            let dit_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(&dit_checkpoint),
                "transformer",
                quant_policy,
            )?
            .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
            let transformer = Ideogram46Transformer::load(&dit_cfg, &dit_loader)?;

            let bn_stats = read_flux2_vae_bn_stats(&vae_source)?;
            let (shared_vae, vae_hit) = shared_flux2_vae.get_or_try_insert_with(
                vae_key.clone(),
                || -> Result<SharedFlux2VaeEntry> {
                    let vae_engine = Engine::cuda(
                        EngineConfig::new()
                            .with_device(device)
                            .with_sidecar_path(sidecar_path)
                            .with_vmm_streaming(false),
                    )?;
                    let vae =
                        Flux2Vae::from_checkpoint(Arc::clone(&vae_engine), Arc::clone(&vae_source))?;
                    Ok(SharedFlux2VaeEntry {
                        vae: Arc::new(vae),
                        engine: vae_engine,
                    })
                },
            )?;
            if vae_hit {
                tracing::info!(
                    vae_weights_fp = %vae_key.weights_fingerprint,
                    vae_config_fp = %vae_key.config_fingerprint,
                    "Ideogram 4.6 reused shared Flux2Vae by weight+config fingerprint (0s reload)"
                );
            }

            let mut pipeline = Ideogram46Pipeline::new(Arc::clone(&engine), transformer)
                .with_shared_vae(shared_vae.vae, shared_vae.engine, bn_stats);
            if let Some(lora_set) = load_ideogram46_lora_set(lora_slots)? {
                pipeline = pipeline.with_loras(lora_set);
            }
            WarmIdeogram46Runner {
                pipeline,
                active_adapters: requested_adapters.clone(),
                engine,
            }
        }
    };

    let res = execute_ideogram46_with_pipeline(
        request_id,
        &mut warm.pipeline,
        params,
        extras,
        llm_cfg,
        llm_cache,
        cancel_flag,
        writer,
    );
    let peak_vram_bytes = warm.engine.mem_info().map_or(0, |(used, _)| used);
    if res.is_ok() {
        warm_cache.insert(warm_key, WarmRunner::Ideogram46(Box::new(warm)));
    }
    res.map(|(images, cancelled, _)| (images, cancelled, peak_vram_bytes))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::llm_client::LlmHiddenStateQuery;

    #[test]
    fn ideogram46_extras_parses_structured_prompt_and_snapback() {
        let payload = json!({
            "prompt": {
                "text": "change the teapot to emerald ceramic",
                "references": [
                    { "type": "image", "key": "teapot", "file": { "path": "/tmp/a.png" } }
                ]
            },
            "snapback": false,
            "mu": 1.3,
            "std": 2.0,
            "alpha": 0.2,
            "output_format": "webp"
        });
        let extras = Ideogram46RequestExtras::from_payload(&payload, &BTreeMap::new()).unwrap();
        assert_eq!(extras.references.len(), 1);
        assert!(!extras.snapback);
        assert!((extras.mu - 1.3).abs() < 1e-12);
        assert!((extras.std - 2.0).abs() < 1e-12);
        assert!((extras.alpha - 0.2).abs() < 1e-12);
        assert_eq!(extras.output_format, ImageFormat::Webp);
    }

    #[test]
    fn ideogram46_llm_query_sets_13_layers_gemma_interleaved_and_chat_switch() {
        let q_t2i = LlmHiddenStateQuery::ideogram_4_6("a misty valley", false, Some(53248));
        assert_eq!(
            q_t2i.layers,
            vec![0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35]
        );
        assert_eq!(q_t2i.packing.as_deref(), Some("gemma_interleaved"));
        assert!(!q_t2i.add_special_tokens);
        assert!(q_t2i.parse_special);
        assert!(q_t2i.prompt.ends_with("<|im_start|>assistant\n"));

        let q_i2i = LlmHiddenStateQuery::ideogram_4_6("add snow", true, Some(53248));
        assert_eq!(q_i2i.prompt, "<|im_start|>user\nadd snow<|im_end|>\n");
        assert!(!q_i2i.prompt.contains("assistant"));
    }
}
