//! Real BiRefNet (`Swin-L + ASPPDeformable DCNv2 + BiRefNetDecoder`) background removal handler
//! (`xs-238` Tier 1).
//!
//! Wires `cozy-runtime`'s `ModelFamily::BiRefNet` execution to:
//! - Strict FP32 [`birefnet::BiRefNet`] loaded from `cozytensors/1` with audited eval keys.
//! - Canonical 1024×1024 ImageNet preprocessing -> Swin-L + ASPPDeformable + BiRefNetDecoder ->
//!   bilinear alpha matte back to original resolution -> RGBA transparent cutout, white composite,
//!   custom RGB composite, or grayscale alpha matte.
//! - Pure-Rust RGBA/RGB PNG or lossless WebP encoding and Engine spool custody.

use std::any::Any;
use std::collections::BTreeMap;
use std::io::{self, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use birefnet::{BiRefNet, RgbImage, composite_on_rgb};
use executor_api::{Output, RESULT_DOCUMENT, ResultRef};
use serde::Deserialize;
use serde_json::{Value, json};
use strassen::adapter::QuantPolicy;
use strassen::ctx::StepCtx;
use crate::dispatch::{ModelFamily, ResolvedModel};
use strassen::engine::Engine;
#[cfg(feature = "cuda")]
use strassen::engine::EngineConfig;
use strassen::{Error, Result};
use tensorfs::sha256::hex_digest;

use crate::llm_client::LlmHiddenStateQuery;
use crate::media_io::{
    ImageFormat, ImageInputSource, StagedInputError, StagedInputs, encode_rgba_with_format,
};
use crate::model_app::{
    AppBinding, AppInfo, AppOutputs, EntrypointSchema, LoadCtx, ModelApp, PrepareMeta, RunCtx,
    Runner, strip_unconsumed_host_fields,
};
use crate::server::{
    send_progress_frame, validate_spool_dir_pub, write_spool_file_checked_pub,
};
use crate::warm_cache::WarmRunnerKey;

#[cfg(feature = "cuda")]
use strassen::weights::WeightLoader;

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

/// Strict serde wire schema for `birefnet` (`#[serde(deny_unknown_fields)]` enforces internal
/// host/manifest invariants so unknown Invoke fields are refused loudly, `cr-362`).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct BiRefNetWireRequest {
    #[serde(default)]
    image: Option<Value>,
    #[serde(default)]
    picture: Option<Value>,
    #[serde(default)]
    input: Option<Value>,
    #[serde(default)]
    output_mode: Option<Value>,
    #[serde(default)]
    mode: Option<Value>,
    #[serde(default)]
    white_background: Option<Value>,
    #[serde(default)]
    background_rgb: Option<Value>,
    #[serde(default)]
    output_format: Option<Value>,
}

/// Validated `birefnet` request parsed during `PrepareRequest` / `Invoke`.
#[derive(Debug, Clone)]
pub struct BiRefNetRequest {
    pub image: ImageInputSource,
    pub output_mode: BiRefNetOutputMode,
    pub output_format: ImageFormat,
}

impl<'de> Deserialize<'de> for BiRefNetRequest {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = Value::deserialize(deserializer)?;
        Self::from_payload(&raw, "remove_background", &StagedInputs::empty())
            .map_err(serde::de::Error::custom)
    }
}

impl BiRefNetRequest {
    pub fn from_payload(
        payload: &Value,
        _entrypoint: &str,
        staged: &StagedInputs,
    ) -> std::result::Result<Self, String> {
        let sanitized = strip_unconsumed_host_fields(payload, &[]);
        let wire: BiRefNetWireRequest = serde_json::from_value(sanitized)
            .map_err(|e| format!("invalid birefnet request: {e}"))?;

        let img_val = wire
            .image
            .as_ref()
            .or(wire.picture.as_ref())
            .or(wire.input.as_ref())
            .filter(|v| !v.is_null())
            .ok_or_else(|| {
                "birefnet requires an input image (`image`, `picture`, or `input`)".to_owned()
            })?;
        let image = ImageInputSource::from_json(img_val, staged, "image")?;

        let output_mode = if let Some(bg_val) = wire.background_rgb.as_ref().filter(|v| !v.is_null()) {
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
        } else if let Some(explicit_white) = wire.white_background.as_ref().and_then(Value::as_bool) {
            if explicit_white {
                BiRefNetOutputMode::WhiteBackground
            } else {
                BiRefNetOutputMode::RgbaCutout
            }
        } else {
            match wire
                .output_mode
                .as_ref()
                .or(wire.mode.as_ref())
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

        let output_format = match wire.output_format.as_ref().and_then(Value::as_str) {
            Some(s) => ImageFormat::parse(s)?,
            None => ImageFormat::Webp,
        };

        Ok(Self {
            image,
            output_mode,
            output_format,
        })
    }

    pub fn resolve_inputs(
        &mut self,
        staged: &StagedInputs,
    ) -> std::result::Result<(), StagedInputError> {
        self.image.resolve_inputs(staged)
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
pub fn execute_birefnet_with_model<W: Write + ?Sized>(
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

    let (rgba, has_alpha) = match req.output_mode {
        BiRefNetOutputMode::RgbaCutout => {
            let cutout = birefnet::composite_rgba_cutout(&rgb_img, &alpha)?;
            (cutout.data.clone(), true)
        }
        BiRefNetOutputMode::WhiteBackground => {
            let white = birefnet::composite_on_white(&rgb_img, &alpha)?;
            (strassen_media::image::rgb8_to_rgba8(&white.data), false)
        }
        BiRefNetOutputMode::CustomRgb(bg) => {
            let comp = composite_on_rgb(&rgb_img, &alpha, bg)?;
            (strassen_media::image::rgb8_to_rgba8(&comp.data), false)
        }
        BiRefNetOutputMode::AlphaMask => {
            let mut mask_rgba = Vec::with_capacity((iw as usize) * (ih as usize) * 4);
            for &a in &alpha.alpha_u8 {
                mask_rgba.extend_from_slice(&[a, a, a, 255]);
            }
            (mask_rgba, false)
        }
    };
    let bytes = encode_rgba_with_format(&rgba, iw, ih, req.output_format)?;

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

/// Cached resident BiRefNet GPU runner owned by the host [`ConstructionWarmCache`] (`cr-362`).
///
/// Returns `supports_host_ram_demotion() == false` because BiRefNet weights are non-VMM FP32
/// allocations that must be dropped to free GPU VRAM on host-RAM demotion.
pub struct WarmBiRefNetRunner {
    engine: Arc<Engine>,
    model: BiRefNet,
    ctx: StepCtx,
}

impl Runner for WarmBiRefNetRunner {
    fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(&self.engine)]
    }

    fn supports_host_ram_demotion(&self) -> bool {
        false
    }

    fn release_ephemera(&mut self) {
        self.engine.release_ephemeral_buffers();
        self.engine.reclaim_own_vmm_weights();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any + Send> {
        self
    }
}

/// `ModelApp` implementation for `bi-ref-net` (`cr-362`).
pub struct BiRefNetApp;

const BIREFNET_ENTRYPOINTS: &[EntrypointSchema] = &[EntrypointSchema {
    name: "remove_background",
    aliases: &["", "cutout"],
    fields: &[
        "image",
        "picture",
        "input",
        "output_mode",
        "mode",
        "white_background",
        "background_rgb",
        "output_format",
    ],
}];

impl ModelApp for BiRefNetApp {
    const FAMILY: &'static str = "bi-ref-net";
    type Request = BiRefNetRequest;
    type Runner = WarmBiRefNetRunner;

    fn info() -> AppInfo {
        AppInfo {
            family: Self::FAMILY,
            entrypoints: BIREFNET_ENTRYPOINTS,
            supports_host_ram_demotion: false,
            parallel_degrees: &[1],
            latent_space: None,
        }
    }

    fn parse_request(
        entrypoint: &str,
        payload: &Value,
        staged: &StagedInputs,
        _meta: &PrepareMeta<'_>,
    ) -> std::result::Result<(Self::Request, Vec<Value>, Option<LlmHiddenStateQuery>), String> {
        let req = BiRefNetRequest::from_payload(payload, entrypoint, staged)?;
        Ok((req, Vec::new(), None))
    }

    fn resolve_inputs(
        req: &mut Self::Request,
        staged: &StagedInputs,
    ) -> std::result::Result<(), StagedInputError> {
        req.resolve_inputs(staged)
    }

    fn summary_features(req: &Self::Request, _meta: &PrepareMeta<'_>) -> BTreeMap<String, Value> {
        req.summary_features()
    }

    fn key(bind: &AppBinding<'_>, _req: &Self::Request, ctx: &LoadCtx<'_>) -> WarmRunnerKey {
        let (component_name, key_prefix) = match bind.model {
            ResolvedModel::BiRefNet {
                component_name,
                key_prefix,
                ..
            } => (component_name.as_str(), key_prefix.as_str()),
            _ => ("model", ""),
        };
        build_birefnet_warm_key(
            ctx.device,
            ctx.vram_budget_bytes,
            &bind.primary_checkpoint.id().sha256,
            component_name,
            key_prefix,
            ctx.sidecar_path,
            QuantPolicy::force_bf16(),
        )
    }

    fn load(bind: &AppBinding<'_>, _key: &WarmRunnerKey, ctx: &LoadCtx<'_>) -> Result<Self::Runner> {
        let ResolvedModel::BiRefNet {
            component_name,
            config,
            key_prefix,
            ..
        } = bind.model
        else {
            return Err(Error::Config("expected ResolvedModel::BiRefNet".into()));
        };
        #[cfg(feature = "cuda")]
        {
            let engine = Engine::cuda(
                EngineConfig::new()
                    .with_device(ctx.device)
                    .with_sidecar_path(ctx.sidecar_path)
                    .with_optional_vram_budget_bytes(ctx.vram_cap_bytes),
            )?;
            let base_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(&bind.primary_checkpoint),
                component_name,
                QuantPolicy::force_bf16(),
            )?;
            let loader = if key_prefix.is_empty() {
                base_loader
            } else {
                base_loader.pp(key_prefix.trim_end_matches('.'))
            };
            let model = BiRefNet::from_loader(&loader, config.clone())?;
            let step_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
            Ok(WarmBiRefNetRunner {
                engine,
                model,
                ctx: step_ctx,
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (component_name, config, key_prefix, ctx);
            Err(Error::Unsupported(
                "BiRefNet requires a CUDA build (`cozy-runtime --features cuda`)".into(),
            ))
        }
    }

    fn run(
        runner: &mut Self::Runner,
        req: Self::Request,
        ctx: &mut RunCtx<'_>,
    ) -> Result<AppOutputs> {
        let request_id = ctx.request_id().to_owned();
        let cancel = ctx.cancel_token();
        let out = execute_birefnet_with_model(
            &request_id,
            &req,
            &runner.model,
            &runner.ctx,
            &cancel,
            ctx.writer_mut(),
        )?;
        if out.cancelled {
            return Ok(AppOutputs::Cancelled {
                peak_vram_bytes: out.peak_vram_bytes,
            });
        }
        let mut extra = BTreeMap::new();
        extra.insert("output_mode".into(), json!(req.output_mode.as_str()));
        Ok(AppOutputs::SingleImage {
            bytes: out.bytes,
            media_type: out.media_type,
            width: out.width,
            height: out.height,
            has_alpha: out.has_alpha,
            extra_doc_fields: extra,
            peak_vram_bytes: out.peak_vram_bytes,
        })
    }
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
    use strassen::{QuantLane, SmArch};
    use strassen::weights::WeightLoader;

    use super::*;

    #[test]
    fn birefnet_request_validation_and_real_cpu_model_execution() {
        let dir = tempfile::tempdir().unwrap();
        let img_path = dir.path().join("in.png");
        let rgb = [64u8, 128, 192].repeat(32 * 32);
        std::fs::write(&img_path, strassen_media::image::encode_png_rgb(&rgb, 32, 32).unwrap()).unwrap();
        let staged = StagedInputs::from_pairs([("image", img_path)]);

        let payload = json!({
            "image": "image",
            "output_mode": "rgba",
            "output_format": "png",
        });
        let req = BiRefNetRequest::from_payload(&payload, "remove_background", &staged)
            .unwrap();
        assert_eq!(req.output_mode, BiRefNetOutputMode::RgbaCutout);

        // Missing image refused loudly.
        assert!(
            BiRefNetRequest::from_payload(&json!({}), "remove_background", &StagedInputs::empty())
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
        let dir = tempfile::tempdir().unwrap();
        let img_path = dir.path().join("in.png");
        let rgb = [64u8, 128, 192].repeat(16 * 16);
        std::fs::write(&img_path, strassen_media::image::encode_png_rgb(&rgb, 16, 16).unwrap()).unwrap();
        let staged = StagedInputs::from_pairs([("image", img_path)]);

        let req = BiRefNetRequest::from_payload(
            &json!({ "image": "image" }),
            "remove_background",
            &staged,
        )
        .unwrap();
        assert_eq!(req.output_mode, BiRefNetOutputMode::WhiteBackground);
        assert_eq!(req.output_format, ImageFormat::Webp);

        let engine = Engine::cpu(SmArch::Sm120);
        let wl = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 74);
        let model = BiRefNet::from_loader(&wl, BiRefNetConfig::tiny_test()).unwrap();
        let ctx = StepCtx::with_engine(engine, 32 * 1024 * 1024).unwrap();
        let mut sink = Vec::new();
        let out = execute_birefnet_with_model(
            "req-biref-default",
            &req,
            &model,
            &ctx,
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
