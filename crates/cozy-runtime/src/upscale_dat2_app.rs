//! Real Dual Aggregation Transformer v2 (`upscale-dat2`) super-resolution handler (`xs-238` Tier 1).
//!
//! Wires `cozy-runtime`'s `ModelFamily::UpscaleDat2` execution to:
//! - Strict FP32 [`upscale_dat2::Dat2Model`] loaded from `cozytensors/1` with mandatory
//!   [`upscale_dat2::Dat2Model::verify_rpe_biases`] window-orientation enforcement.
//! - Overlap-tiled linear-ramp blending, min-16 replicate padding, multi-pass escalation, and
//!   Lanczos-3 final resize with automatic alpha pass-through (`upscale_rgba`).
//! - Pure-Rust RGB/RGBA PNG or lossless WebP output encoding and Engine spool custody.

use std::any::Any;
use std::collections::BTreeMap;
use std::io::{self, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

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
use upscale_dat2::{Dat2Model, Resolution, RgbaImage};

use crate::llm_client::LlmHiddenStateQuery;
use crate::media_io::{
    ImageFormat, ImageInputSource, StagedInputError, StagedInputs, encode_rgb_with_format,
    encode_rgba_with_format,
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

/// Strict serde wire schema for `upscale-dat2` (`#[serde(deny_unknown_fields)]`, `cr-362`).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct UpscaleDat2WireRequest {
    #[serde(default)]
    image: Option<Value>,
    #[serde(default)]
    picture: Option<Value>,
    #[serde(default)]
    input: Option<Value>,
    #[serde(default)]
    resolution: Option<Value>,
    #[serde(default)]
    output_format: Option<Value>,
}

/// Validated `upscale-dat2` request parsed during `PrepareRequest` / `Invoke`.
#[derive(Debug, Clone)]
pub struct UpscaleDat2Request {
    pub image: ImageInputSource,
    pub resolution: Resolution,
    pub output_format: ImageFormat,
}

impl<'de> Deserialize<'de> for UpscaleDat2Request {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = Value::deserialize(deserializer)?;
        Self::from_payload(&raw, "upscale_image", &StagedInputs::empty())
            .map_err(serde::de::Error::custom)
    }
}

impl UpscaleDat2Request {
    pub fn from_payload(
        payload: &Value,
        _entrypoint: &str,
        staged: &StagedInputs,
    ) -> std::result::Result<Self, String> {
        let sanitized = strip_unconsumed_host_fields(payload, &[]);
        let wire: UpscaleDat2WireRequest = serde_json::from_value(sanitized)
            .map_err(|e| format!("invalid upscale-dat2 request: {e}"))?;

        let img_val = wire
            .image
            .as_ref()
            .or(wire.picture.as_ref())
            .or(wire.input.as_ref())
            .filter(|v| !v.is_null())
            .ok_or_else(|| {
                "upscale-dat2 requires an input image (`image`, `picture`, or `input`)".to_owned()
            })?;
        let image = ImageInputSource::from_json(img_val, staged, "image")?;

        let resolution = match wire.resolution.as_ref().and_then(Value::as_str) {
            None | Some("") | Some("2160p") | Some("4k") | Some("uhd") => Resolution::R2160p,
            Some("1440p") | Some("2k") | Some("qhd") => Resolution::R1440p,
            Some("1080p") | Some("hd") | Some("fhd") => Resolution::R1080p,
            Some(other) => {
                return Err(format!(
                    "unsupported upscale-dat2 `resolution` {other:?} (expected `1080p`, `1440p`, or `2160p`)"
                ));
            }
        };

        let output_format = match wire.output_format.as_ref().and_then(Value::as_str) {
            Some(s) => ImageFormat::parse(s)?,
            None => ImageFormat::Webp,
        };

        Ok(Self {
            image,
            resolution,
            output_format,
        })
    }

    pub fn resolve_inputs(
        &mut self,
        staged: &StagedInputs,
    ) -> std::result::Result<(), StagedInputError> {
        self.image.resolve_inputs(staged)
    }

    pub fn resolution_str(&self) -> &'static str {
        match self.resolution {
            Resolution::R1080p => "1080p",
            Resolution::R1440p => "1440p",
            Resolution::R2160p => "2160p",
        }
    }

    pub fn summary_features(&self) -> BTreeMap<String, Value> {
        let mut f = BTreeMap::new();
        f.insert("resolution".into(), Value::from(self.resolution_str()));
        f.insert("output_format".into(), Value::from(self.output_format.as_str()));
        f
    }
}

/// Output produced by `upscale-dat2`.
#[derive(Debug, Clone)]
pub struct UpscaleDat2Output {
    pub bytes: Vec<u8>,
    pub media_type: &'static str,
    pub width: u32,
    pub height: u32,
    pub passes: usize,
    pub has_alpha: bool,
    pub cancelled: bool,
    pub peak_vram_bytes: u64,
}

/// Execute `upscale-dat2` against a pre-loaded [`Dat2Model`] (works on both CPU and CUDA engines).
pub fn execute_upscale_dat2_with_model<W: Write + ?Sized>(
    request_id: &str,
    req: &UpscaleDat2Request,
    model: &Dat2Model,
    ctx: &StepCtx,
    cancel_flag: &AtomicBool,
    writer: &mut W,
) -> Result<UpscaleDat2Output> {
    if cancel_flag.load(Ordering::Acquire) {
        return Ok(UpscaleDat2Output {
            bytes: Vec::new(),
            media_type: req.output_format.media_type(),
            width: 0,
            height: 0,
            passes: 0,
            has_alpha: false,
            cancelled: true,
            peak_vram_bytes: 0,
        });
    }

    model.verify_rpe_biases(ctx)?;

    let (iw, ih, irgba) = req.image.decode_rgba()?;
    let rgba_img = RgbaImage::new(iw as usize, ih as usize, irgba)?;

    let t0 = Instant::now();
    let up = model.upscale_rgba(ctx, &rgba_img, req.resolution)?;
    let up_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if cancel_flag.load(Ordering::Acquire) {
        return Ok(UpscaleDat2Output {
            bytes: Vec::new(),
            media_type: req.output_format.media_type(),
            width: 0,
            height: 0,
            passes: 0,
            has_alpha: false,
            cancelled: true,
            peak_vram_bytes: 0,
        });
    }

    send_progress_frame(writer, request_id, "upscaling", 1, 1, up_ms, 1)?;

    let out_w = up.width as u32;
    let out_h = up.height as u32;
    let has_alpha = up.alpha.is_some();
    let bytes = if has_alpha {
        encode_rgba_with_format(&up.to_rgba8(), out_w, out_h, req.output_format)?
    } else {
        encode_rgb_with_format(&up.rgb, out_w, out_h, req.output_format)?
    };
    let peak_vram_bytes = ctx.engine().mem_info().map_or(0, |(used, _)| used);

    Ok(UpscaleDat2Output {
        bytes,
        media_type: req.output_format.media_type(),
        width: out_w,
        height: out_h,
        passes: up.passes,
        has_alpha,
        cancelled: false,
        peak_vram_bytes,
    })
}

/// Build the exact [`WarmRunnerKey`] for `ModelFamily::UpscaleDat2`.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn build_upscale_dat2_warm_key(
    device: i32,
    vram_budget_bytes: u64,
    primary_sha256: &str,
    component_name: &str,
    key_prefix: &str,
    sidecar_path: &Path,
    quant_policy: QuantPolicy,
) -> WarmRunnerKey {
    WarmRunnerKey::new(
        ModelFamily::UpscaleDat2,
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

/// Cached resident DAT2 GPU runner owned by the host [`ConstructionWarmCache`] (`cr-362`).
///
/// Returns `supports_host_ram_demotion() == false` because DAT2 weights are non-VMM FP32
/// allocations that must be dropped to free GPU VRAM on host-RAM demotion.
pub struct WarmUpscaleDat2Runner {
    engine: Arc<Engine>,
    model: Dat2Model,
    ctx: StepCtx,
}

impl Runner for WarmUpscaleDat2Runner {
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

/// `ModelApp` implementation for `upscale-dat2` (`cr-362`).
pub struct UpscaleDat2App;

const UPSCALE_DAT2_ENTRYPOINTS: &[EntrypointSchema] = &[EntrypointSchema {
    name: "upscale_image",
    aliases: &["upscale", ""],
    fields: &["image", "picture", "input", "resolution", "output_format"],
}];

impl ModelApp for UpscaleDat2App {
    const FAMILY: &'static str = "upscale-dat2";
    type Request = UpscaleDat2Request;
    type Runner = WarmUpscaleDat2Runner;

    fn info() -> AppInfo {
        AppInfo {
            family: Self::FAMILY,
            entrypoints: UPSCALE_DAT2_ENTRYPOINTS,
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
        let req = UpscaleDat2Request::from_payload(payload, entrypoint, staged)?;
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
            ResolvedModel::UpscaleDat2 {
                component_name,
                key_prefix,
                ..
            } => (component_name.as_str(), key_prefix.as_str()),
            _ => ("model", ""),
        };
        build_upscale_dat2_warm_key(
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
        let ResolvedModel::UpscaleDat2 {
            component_name,
            config,
            key_prefix,
            ..
        } = bind.model
        else {
            return Err(Error::Config("expected ResolvedModel::UpscaleDat2".into()));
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
            let model = Dat2Model::from_loader(&loader, config.clone())?;
            let step_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
            Ok(WarmUpscaleDat2Runner {
                engine,
                model,
                ctx: step_ctx,
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (component_name, config, key_prefix, ctx);
            Err(Error::Unsupported(
                "UpscaleDat2 requires a CUDA build (`cozy-runtime --features cuda`)".into(),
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
        let out = execute_upscale_dat2_with_model(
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
        extra.insert("resolution".into(), json!(req.resolution_str()));
        extra.insert("passes".into(), json!(out.passes));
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

/// Write `upscale-dat2` image artifact into `<spool>/image-0` and canonical `result.canonical`.
pub fn write_upscale_dat2_spool_outputs(
    invoke: &executor_api::Invoke,
    variant_name: &str,
    req: &UpscaleDat2Request,
    out: &UpscaleDat2Output,
) -> io::Result<(ResultRef, Vec<Output>)> {
    validate_spool_dir_pub(&invoke.spool)?;
    let size_bytes = out.bytes.len() as u64;
    if invoke.max_output_bytes > 0 && size_bytes > invoke.max_output_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "upscale-dat2 output bytes ({size_bytes}) exceed max_output_bytes ({})",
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
        "resolution": req.resolution_str(),
        "passes": out.passes,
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
    use strassen::engine::Engine;
    use strassen::{QuantLane, SmArch};
    use strassen::weights::WeightLoader;
    use upscale_dat2::Dat2Config;

    use super::*;
    use crate::llm_client::encode_base64;

    #[test]
    fn upscale_dat2_request_validation_and_real_cpu_model_execution() {
        let dir = tempfile::tempdir().unwrap();
        let img_path = dir.path().join("in.png");
        let rgba = [120u8, 180, 220, 200].repeat(4 * 4);
        std::fs::write(&img_path, strassen_media::image::encode_png_rgba(&rgba, 4, 4).unwrap()).unwrap();
        let staged = StagedInputs::from_pairs([("image", img_path)]);

        let payload = json!({
            "image": "image",
            "resolution": "1080p",
            "output_format": "png",
        });
        let req = UpscaleDat2Request::from_payload(&payload, "upscale", &staged).unwrap();
        assert_eq!(req.resolution, Resolution::R1080p);
        assert_eq!(req.output_format, ImageFormat::Png);

        let default_req = UpscaleDat2Request::from_payload(
            &json!({ "image": "image" }),
            "upscale",
            &staged,
        )
        .unwrap();
        assert_eq!(default_req.output_format, ImageFormat::Webp);

        // Missing image refused loudly.
        assert!(UpscaleDat2Request::from_payload(&json!({}), "upscale", &StagedInputs::empty()).is_err());

        // Real tiny `Dat2Model` forward pass.
        let engine = Engine::cpu(SmArch::Sm120);
        let wl = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 41);
        let cfg = Dat2Config::tiny_test();
        let model = Dat2Model::from_loader(&wl, cfg).unwrap();
        let ctx = StepCtx::with_engine(engine, 32 * 1024 * 1024).unwrap();
        let tiny_rgb = upscale_dat2::RgbImage::new(4, 4, vec![128u8; 4 * 4 * 3]).unwrap();
        let up = model.upscale_rgb8_tiled(&ctx, &tiny_rgb).unwrap();
        assert_eq!((up.width, up.height), (8, 8));
    }
}
