//! Real BiRefNet (`Swin-L + ASPPDeformable DCNv2 + BiRefNetDecoder`) background removal handler
//! (`xs-238` Tier 1).
//!
//! Wires `cozy-runtime`'s `ModelFamily::BiRefNet` execution to:
//! - Strict FP32 [`birefnet::BiRefNet`] loaded from `cozytensors/1` with audited eval keys.
//! - Canonical 1024×1024 ImageNet preprocessing -> Swin-L + ASPPDeformable + BiRefNetDecoder ->
//!   bilinear alpha matte back to original resolution -> RGBA transparent cutout, white composite,
//!   custom RGB composite, or grayscale alpha matte.
//! - Pure-Rust RGBA/RGB PNG or lossless WebP encoding and Engine spool custody.

use std::collections::BTreeMap;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
#[cfg(any(feature = "cuda", test))]
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use birefnet::{BiRefNet, RgbImage, composite_on_rgb};
use executor_api::{Output, RESULT_DOCUMENT, ResultRef};
use serde_json::{Value, json};
use strassen::adapter::QuantPolicy;
use strassen::ctx::StepCtx;
use strassen::models::ModelFamily;
use strassen::Result;
use tensorfs::sha256::hex_digest;

use crate::media_io::{
    ImageFormat, ImageInputSource, encode_rgb_with_format, encode_rgba_with_format,
};
use crate::server::{
    send_progress_frame, validate_spool_dir_pub, write_spool_file_checked_pub,
};
use crate::warm_cache::WarmRunnerKey;

#[cfg(feature = "cuda")]
use crate::warm_cache::{ConstructionWarmCache, WarmRunner};
#[cfg(feature = "cuda")]
use birefnet::BiRefNetConfig;
#[cfg(feature = "cuda")]
use strassen::engine::{Engine, EngineConfig};
#[cfg(feature = "cuda")]
use strassen::v1::weights::WeightLoader;
#[cfg(feature = "cuda")]
use tensorfs::store::Checkpoint;

/// Desired output rendering mode for `birefnet`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BiRefNetOutputMode {
    /// Transparent RGBA cutout (`color_type = 6` PNG or RGBA WebP).
    RgbaCutout,
    /// Opaque RGB composited on pure white `[255, 255, 255]` (Owner decision 2026-12-13:
    /// default matching `packages/birefnet/birefnet/__init__.py:36-60` and `builtins/birefnet.json`).
    #[default]
    WhiteBackground,
    /// Opaque RGB composited on caller-specified `[r, g, b]`.
    CustomRgb([u8; 3]),
    /// Grayscale alpha matte encoded as RGB PNG/WebP (`[a, a, a]`).
    AlphaMask,
}

impl BiRefNetOutputMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::RgbaCutout => "rgba",
            Self::WhiteBackground => "white",
            Self::CustomRgb(_) => "rgb",
            Self::AlphaMask => "mask",
        }
    }
}

/// Validated `birefnet` request parsed during `PrepareRequest` / `Invoke`.
#[derive(Debug, Clone)]
pub struct BiRefNetRequest {
    pub image: ImageInputSource,
    pub output_mode: BiRefNetOutputMode,
    pub output_format: ImageFormat,
}

impl BiRefNetRequest {
    pub fn from_payload(
        payload: &Value,
        _entrypoint: &str,
        inputs_map: &BTreeMap<String, PathBuf>,
    ) -> std::result::Result<Self, String> {
        let obj = payload
            .as_object()
            .ok_or_else(|| "birefnet request payload must be a JSON object".to_owned())?;

        let img_val = obj
            .get("image")
            .or_else(|| obj.get("picture"))
            .or_else(|| obj.get("input"))
            .filter(|v| !v.is_null())
            .ok_or_else(|| {
                "birefnet requires an input image (`image`, `picture`, or `input`)".to_owned()
            })?;
        let image = ImageInputSource::from_json(img_val, inputs_map, "image")?;

        let output_mode = if let Some(bg_val) = obj.get("background_rgb").filter(|v| !v.is_null()) {
            let arr = bg_val
                .as_array()
                .filter(|a| a.len() == 3)
                .ok_or_else(|| "`background_rgb` must be a 3-element array [r, g, b]".to_owned())?;
            let mut rgb = [0u8; 3];
            for (i, item) in arr.iter().enumerate() {
                rgb[i] = item
                    .as_u64()
                    .and_then(|n| u8::try_from(n).ok())
                    .ok_or_else(|| "`background_rgb` entries must be integers in 0..=255".to_owned())?;
            }
            BiRefNetOutputMode::CustomRgb(rgb)
        } else if let Some(explicit_white) = obj.get("white_background").and_then(Value::as_bool) {
            if explicit_white {
                BiRefNetOutputMode::WhiteBackground
            } else {
                BiRefNetOutputMode::RgbaCutout
            }
        } else {
            match obj
                .get("output_mode")
                .or_else(|| obj.get("mode"))
                .and_then(Value::as_str)
            {
                None | Some("") | Some("white") | Some("white_background") => {
                    BiRefNetOutputMode::WhiteBackground
                }
                Some("rgba") | Some("cutout") | Some("transparent") => {
                    BiRefNetOutputMode::RgbaCutout
                }
                Some("mask") | Some("alpha") => BiRefNetOutputMode::AlphaMask,
                Some(other) => {
                    return Err(format!(
                        "unsupported birefnet `output_mode` {other:?} (expected `white`, `rgba`, or `mask`)"
                    ));
                }
            }
        };

        // Owner decision (2026-12-13): default to lossless WebP matching `builtins/birefnet.json`
        // (`media_types: ["image/webp"]`) and `packages/birefnet/birefnet/__init__.py:60`.
        let output_format = match obj.get("output_format").and_then(Value::as_str) {
            Some(s) => ImageFormat::parse(s)?,
            None => ImageFormat::Webp,
        };

        Ok(Self {
            image,
            output_mode,
            output_format,
        })
    }

    pub fn resolve_inputs(&mut self, inputs_map: &BTreeMap<String, PathBuf>) {
        self.image.resolve_inputs(inputs_map);
    }

    pub fn summary_features(&self) -> BTreeMap<String, Value> {
        let mut f = BTreeMap::new();
        f.insert("output_mode".into(), Value::from(self.output_mode.as_str()));
        f.insert("output_format".into(), Value::from(self.output_format.as_str()));
        f
    }
}

/// Output produced by `birefnet`.
#[derive(Debug, Clone)]
pub struct BiRefNetOutput {
    pub bytes: Vec<u8>,
    pub media_type: &'static str,
    pub width: u32,
    pub height: u32,
    pub has_alpha: bool,
    pub cancelled: bool,
    pub peak_vram_bytes: u64,
}

/// Execute `birefnet` against a pre-loaded [`BiRefNet`] model (works identically on CPU and CUDA).
pub fn execute_birefnet_with_model<W: Write>(
    request_id: &str,
    req: &BiRefNetRequest,
    model: &BiRefNet,
    ctx: &StepCtx,
    cancel_flag: &AtomicBool,
    writer: &mut W,
) -> Result<BiRefNetOutput> {
    if cancel_flag.load(Ordering::Acquire) {
        return Ok(BiRefNetOutput {
            bytes: Vec::new(),
            media_type: req.output_format.media_type(),
            width: 0,
            height: 0,
            has_alpha: false,
            cancelled: true,
            peak_vram_bytes: 0,
        });
    }

    let (iw, ih, irgb) = req.image.decode_rgb()?;
    let rgb_img = RgbImage::new(iw as usize, ih as usize, irgb)?;

    let t0 = Instant::now();
    let alpha = model.predict_alpha(ctx, &rgb_img)?;
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    if cancel_flag.load(Ordering::Acquire) {
        return Ok(BiRefNetOutput {
            bytes: Vec::new(),
            media_type: req.output_format.media_type(),
            width: 0,
            height: 0,
            has_alpha: false,
            cancelled: true,
            peak_vram_bytes: 0,
        });
    }

    send_progress_frame(writer, request_id, "segmenting", 1, 1, ms, 1)?;

    let (bytes, has_alpha) = match req.output_mode {
        BiRefNetOutputMode::RgbaCutout => {
            let cutout = birefnet::composite_rgba_cutout(&rgb_img, &alpha)?;
            (
                encode_rgba_with_format(&cutout.data, iw, ih, req.output_format)?,
                true,
            )
        }
        BiRefNetOutputMode::WhiteBackground => {
            let white = birefnet::composite_on_white(&rgb_img, &alpha)?;
            (
                encode_rgb_with_format(&white.data, iw, ih, req.output_format)?,
                false,
            )
        }
        BiRefNetOutputMode::CustomRgb(bg) => {
            let comp = composite_on_rgb(&rgb_img, &alpha, bg)?;
            (
                encode_rgb_with_format(&comp.data, iw, ih, req.output_format)?,
                false,
            )
        }
        BiRefNetOutputMode::AlphaMask => {
            let mut mask_rgb = Vec::with_capacity((iw as usize) * (ih as usize) * 3);
            for &a in &alpha.alpha_u8 {
                mask_rgb.extend_from_slice(&[a, a, a]);
            }
            (
                encode_rgb_with_format(&mask_rgb, iw, ih, req.output_format)?,
                false,
            )
        }
    };

    let peak_vram_bytes = ctx.engine().mem_info().map_or(0, |(used, _)| used);
    Ok(BiRefNetOutput {
        bytes,
        media_type: req.output_format.media_type(),
        width: iw,
        height: ih,
        has_alpha,
        cancelled: false,
        peak_vram_bytes,
    })
}

/// Build the exact [`WarmRunnerKey`] for `ModelFamily::BiRefNet`.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn build_birefnet_warm_key(
    device: i32,
    vram_budget_bytes: u64,
    primary_sha256: &str,
    component_name: &str,
    key_prefix: &str,
    sidecar_path: &Path,
    quant_policy: QuantPolicy,
) -> WarmRunnerKey {
    WarmRunnerKey::new(
        ModelFamily::BiRefNet,
        device,
        vram_budget_bytes,
        primary_sha256,
        "",
        quant_policy,
    )
    .with_companion("component", component_name)
    .with_flag("key_prefix", key_prefix)
    .with_flag("sidecar", sidecar_path.display().to_string())
}

/// Cached resident BiRefNet GPU runner held in `LoadedConstruction.warm_runner` across warm invokes
/// (`Engine` + resident `BiRefNet` weights + reusable `StepCtx`).
#[cfg(feature = "cuda")]
pub(crate) struct WarmBiRefNetRunner {
    _engine: Arc<Engine>,
    model: BiRefNet,
    ctx: StepCtx,
}

#[cfg(feature = "cuda")]
impl WarmBiRefNetRunner {
    pub(crate) fn release_gpu_ephemera(&mut self) {
        self._engine.release_ephemeral_buffers();
        self._engine.reclaim_own_vmm_weights();
    }

    pub(crate) fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(&self._engine)]
    }
}

/// Live CUDA GPU execution for `ModelFamily::BiRefNet` with unified [`ConstructionWarmCache`].
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_birefnet_real_gpu_pipeline<W: Write>(
    request_id: &str,
    req: &BiRefNetRequest,
    checkpoint: Arc<Checkpoint>,
    component_name: &str,
    key_prefix: &str,
    config: &BiRefNetConfig,
    warm_cache: &ConstructionWarmCache,
    device: i32,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    sidecar_path: &Path,
    cancel_flag: &AtomicBool,
    writer: &mut W,
) -> Result<BiRefNetOutput> {
    let quant_policy = QuantPolicy::force_bf16();
    let warm_key = build_birefnet_warm_key(
        device,
        vram_budget_bytes,
        &checkpoint.id().sha256,
        component_name,
        key_prefix,
        sidecar_path,
        quant_policy.clone(),
    );
    let (cached, evicted_device) = warm_cache.take_matching_or_evict(&warm_key);
    if let Some(ev_dev) = evicted_device {
        let _ = strassen::alloc::reclaim_idle(ev_dev, true);
    }
    let warm = match cached {
        Some(WarmRunner::BiRefNet(runner)) => *runner,
        _ => {
            let engine = Engine::cuda(
                EngineConfig::new()
                    .with_device(device)
                    .with_sidecar_path(sidecar_path)
                    .with_vmm_streaming(false)
                    .with_optional_vram_budget_bytes(vram_cap_bytes),
            )?;
            let base_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                checkpoint,
                component_name,
                quant_policy,
            )?;
            let loader = if key_prefix.is_empty() {
                base_loader
            } else {
                base_loader.pp(key_prefix.trim_end_matches('.'))
            };
            let model = BiRefNet::from_loader(&loader, config.clone())?;
            let ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
            WarmBiRefNetRunner {
                _engine: engine,
                model,
                ctx,
            }
        }
    };
    let res = execute_birefnet_with_model(request_id, req, &warm.model, &warm.ctx, cancel_flag, writer);
    if res.is_ok() {
        warm_cache.insert(warm_key, WarmRunner::BiRefNet(Box::new(warm)));
    }
    res
}

/// Explicit opt-in CPU smoke/contract execution for `ServerConfig.cpu_smoke_mode` (never used in
/// production GPU mode).
pub fn run_birefnet_synthetic_pipeline<W: Write>(
    request_id: &str,
    req: &BiRefNetRequest,
    cancel_flag: &AtomicBool,
    writer: &mut W,
) -> Result<BiRefNetOutput> {
    if cancel_flag.load(Ordering::Acquire) {
        return Ok(BiRefNetOutput {
            bytes: Vec::new(),
            media_type: req.output_format.media_type(),
            width: 0,
            height: 0,
            has_alpha: false,
            cancelled: true,
            peak_vram_bytes: 0,
        });
    }
    let (iw, ih, irgb) = req.image.decode_rgb()?;
    let rgb_img = RgbImage::new(iw as usize, ih as usize, irgb)?;
    // Deterministic center-foreground matte for CPU contract testing.
    let alpha_f32: Vec<f32> = (0..(ih as usize))
        .flat_map(|y| {
            (0..(iw as usize)).map(move |x| {
                let dx = (x as f32 + 0.5) / (iw as f32) - 0.5;
                let dy = (y as f32 + 0.5) / (ih as f32) - 0.5;
                if dx * dx + dy * dy <= 0.16 { 1.0 } else { 0.0 }
            })
        })
        .collect();
    let alpha = birefnet::AlphaMatte::from_f32(iw as usize, ih as usize, alpha_f32)?;
    send_progress_frame(writer, request_id, "segmenting", 1, 1, 0.5, 1)?;
    let (bytes, has_alpha) = match req.output_mode {
        BiRefNetOutputMode::RgbaCutout => {
            let cut = birefnet::composite_rgba_cutout(&rgb_img, &alpha)?;
            (
                encode_rgba_with_format(&cut.data, iw, ih, req.output_format)?,
                true,
            )
        }
        BiRefNetOutputMode::WhiteBackground => {
            let w = birefnet::composite_on_white(&rgb_img, &alpha)?;
            (
                encode_rgb_with_format(&w.data, iw, ih, req.output_format)?,
                false,
            )
        }
        BiRefNetOutputMode::CustomRgb(bg) => {
            let c = composite_on_rgb(&rgb_img, &alpha, bg)?;
            (
                encode_rgb_with_format(&c.data, iw, ih, req.output_format)?,
                false,
            )
        }
        BiRefNetOutputMode::AlphaMask => {
            let mut mask_rgb = Vec::with_capacity((iw as usize) * (ih as usize) * 3);
            for &a in &alpha.alpha_u8 {
                mask_rgb.extend_from_slice(&[a, a, a]);
            }
            (
                encode_rgb_with_format(&mask_rgb, iw, ih, req.output_format)?,
                false,
            )
        }
    };
    Ok(BiRefNetOutput {
        bytes,
        media_type: req.output_format.media_type(),
        width: iw,
        height: ih,
        has_alpha,
        cancelled: false,
        peak_vram_bytes: 0,
    })
}

/// Write `birefnet` cutout/composite artifact into `<spool>/image-0` and canonical `result.canonical`.
pub fn write_birefnet_spool_outputs(
    invoke: &executor_api::Invoke,
    variant_name: &str,
    req: &BiRefNetRequest,
    out: &BiRefNetOutput,
) -> io::Result<(ResultRef, Vec<Output>)> {
    validate_spool_dir_pub(&invoke.spool)?;
    let size_bytes = out.bytes.len() as u64;
    if invoke.max_output_bytes > 0 && size_bytes > invoke.max_output_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "birefnet output bytes ({size_bytes}) exceed max_output_bytes ({})",
                invoke.max_output_bytes
            ),
        ));
    }

    let asset_ref = format!("attempt:{}/image/0", invoke.request_id);
    let spool_file = invoke.spool.join("image-0");
    write_spool_file_checked_pub(&spool_file, &out.bytes)?;

    let digest = format!("sha256:{}", hex_digest(&out.bytes));
    let outputs = vec![Output {
        output_id: "image".into(),
        asset_ref: asset_ref.clone(),
        kind: "image".into(),
        media_type: out.media_type.into(),
        size_bytes: Some(size_bytes),
    }];

    let doc = json!({
        "image": {
            "asset_ref": asset_ref,
            "kind": "image",
            "media_type": out.media_type,
            "width": out.width,
            "height": out.height,
            "has_alpha": out.has_alpha,
            "digest": digest,
            "length": size_bytes,
        },
        "model": variant_name,
        "output_mode": req.output_mode.as_str(),
        "width": out.width,
        "height": out.height,
        "has_alpha": out.has_alpha,
    });
    let doc_bytes = serde_json::to_vec(&doc)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    write_spool_file_checked_pub(&invoke.spool.join(RESULT_DOCUMENT), &doc_bytes)?;

    let result_ref = ResultRef {
        digest: format!("sha256:{}", hex_digest(&doc_bytes)),
        length: doc_bytes.len() as u64,
    };
    Ok((result_ref, outputs))
}

#[cfg(test)]
mod tests {
    use birefnet::BiRefNetConfig;
    use strassen::engine::Engine;
    use strassen::kernels::{QuantLane, SmArch};
    use strassen::v1::weights::WeightLoader;

    use super::*;
    use crate::llm_client::encode_base64;

    #[test]
    fn birefnet_request_validation_and_real_cpu_model_execution() {
        let rgb = [64u8, 128, 192].repeat(32 * 32);
        let payload = json!({
            "image": {
                "width": 32,
                "height": 32,
                "rgb_base64": encode_base64(&rgb),
            },
            "output_mode": "rgba",
            "output_format": "png",
        });
        let req = BiRefNetRequest::from_payload(&payload, "remove_background", &BTreeMap::new())
            .unwrap();
        assert_eq!(req.output_mode, BiRefNetOutputMode::RgbaCutout);

        // Missing image refused loudly.
        assert!(
            BiRefNetRequest::from_payload(&json!({}), "remove_background", &BTreeMap::new())
                .is_err()
        );

        // Real tiny `BiRefNet` CPU forward pass -> RGBA PNG cutout!
        let engine = Engine::cpu(SmArch::Sm120);
        let wl = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 73);
        let cfg = BiRefNetConfig::tiny_test();
        let model = BiRefNet::from_loader(&wl, cfg).unwrap();
        let ctx = StepCtx::with_engine(engine, 32 * 1024 * 1024).unwrap();
        let mut sink = Vec::new();
        let out = execute_birefnet_with_model(
            "req-biref-1",
            &req,
            &model,
            &ctx,
            &AtomicBool::new(false),
            &mut sink,
        )
        .unwrap();
        assert!(!out.cancelled);
        assert!(out.has_alpha);
        assert_eq!((out.width, out.height), (32, 32));
        assert_eq!(&out.bytes[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert_eq!(out.bytes[25], 6); // RGBA PNG!
    }

    #[test]
    fn birefnet_omitted_defaults_match_python_white_background_webp() {
        let rgb = [64u8, 128, 192].repeat(16 * 16);
        let req = BiRefNetRequest::from_payload(
            &json!({
                "image": {
                    "width": 16,
                    "height": 16,
                    "rgb_base64": encode_base64(&rgb),
                }
            }),
            "remove_background",
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(req.output_mode, BiRefNetOutputMode::WhiteBackground);
        assert_eq!(req.output_format, ImageFormat::Webp);

        let mut sink = Vec::new();
        let out = run_birefnet_synthetic_pipeline(
            "req-biref-default",
            &req,
            &AtomicBool::new(false),
            &mut sink,
        )
        .unwrap();
        assert!(!out.has_alpha);
        assert_eq!(out.media_type, "image/webp");
        assert_eq!(&out.bytes[..4], b"RIFF");
        assert_eq!(&out.bytes[8..12], b"WEBP");
    }
}
