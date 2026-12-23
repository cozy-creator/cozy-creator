//! Pure typed `#[entrypoint]` + `TypedEntrypointPackage` implementation of BiRefNet
//! (`_/birefnet/remove_background`): ZERO raw request JSON parsing, ZERO legacy
//! `ModelPlugin`/`ModelSession`, and ONE immutable [`BiRefNetResolvedRequest`] shared by
//! preparation and execution (`cr-455`).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use cozy_model_catalog::models::birefnet::{
    RemoveBackgroundInput, RemoveBackgroundInputFields, SPEC as BIREFNET_SPEC,
};
use cozy_plugin_spec::{ImageFormat, ModelInputs as _};
use strassen::adapter::ModelWorkload;
use strassen::author::encode_f32_slice;
use strassen::prelude::*;
use strassen_model::media::probe_staged_image_dims;
use strassen_model::{
    BoundaryWirePolicy, EntrypointMountPlan, EntrypointPrepareHints, EntrypointSlotMount,
    ModelError, SlotMountKind, StagedMediaRegistration, TypedEntrypointPackage, TypedPrepareCtx,
    WarmSessionKeySpec, WeightSlots,
};

use crate::config::{
    BiRefNetConfig, COMPONENT_NAME, infer_birefnet_config_from_component,
    looks_like_birefnet_component,
};
use crate::model::{
    AlphaMatte, RgbImage, birefnet_alpha_forward, composite_on_rgb, composite_on_white,
    composite_rgba_cutout, mount_birefnet_checkpoint, preprocess_rgb_imagenet,
    resize_bilinear_plane,
};

const MODEL_SLOT: &str = "model";
const INPUT_ARTIFACT_ID: &str = "birefnet_input";

/// Desired output rendering mode for `_/birefnet/remove_background`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BiRefNetOutputMode {
    /// Transparent RGBA cutout (4-channel RGBA PNG or RGBA WebP).
    RgbaCutout,
    /// Opaque RGB composited on pure white `[255, 255, 255]` (default matching catalog).
    #[default]
    WhiteBackground,
    /// Opaque RGB composited on caller-specified `[r, g, b]`.
    CustomRgb([u8; 3]),
    /// Grayscale alpha matte encoded as RGB PNG/WebP (`[a, a, a]`).
    AlphaMask,
}

impl BiRefNetOutputMode {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RgbaCutout => "rgba",
            Self::WhiteBackground => "white",
            Self::CustomRgb(_) => "rgb",
            Self::AlphaMask => "mask",
        }
    }

    #[inline]
    pub const fn has_alpha(self) -> bool {
        matches!(self, Self::RgbaCutout)
    }
}

/// Immutable resolved request parameters computed once in the typed prepare hook and passed
/// directly via `req.prepared::<BiRefNetResolvedRequest>()` with zero JSON round-trip (`cr-455`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BiRefNetResolvedRequest {
    pub artifact_id: String,
    pub digest: String,
    pub output_mode: BiRefNetOutputMode,
    pub output_format: ImageFormat,
    pub width: Option<u32>,
    pub height: Option<u32>,
}

fn parse_output_mode(raw: &str) -> strassen_model::Result<BiRefNetOutputMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "white" | "white_background" => Ok(BiRefNetOutputMode::WhiteBackground),
        "rgba" | "cutout" | "transparent" => Ok(BiRefNetOutputMode::RgbaCutout),
        "mask" | "alpha" => Ok(BiRefNetOutputMode::AlphaMask),
        other => Err(ModelError::InvalidInput(format!(
            "unsupported birefnet `output_mode` {other:?} (expected `white`, `rgba`, or `mask`)"
        ))),
    }
}

fn parse_output_format(raw: &str) -> strassen_model::Result<ImageFormat> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "webp" => Ok(ImageFormat::Webp),
        "png" => Ok(ImageFormat::Png),
        other => Err(ModelError::InvalidInput(format!(
            "unsupported birefnet `output_format` {other:?} (expected `webp` or `png`)"
        ))),
    }
}

fn image_encode_for(mode: BiRefNetOutputMode, format: ImageFormat) -> Result<ImageEncode> {
    match (mode.has_alpha(), format) {
        (true, ImageFormat::Png) => Ok(ImageEncode::rgba_png()),
        (true, ImageFormat::Webp) => Ok(ImageEncode::rgba_webp()),
        (false, ImageFormat::Png) => Ok(ImageEncode::png()),
        (false, ImageFormat::Webp) => Ok(ImageEncode::webp()),
        (true, ImageFormat::Jpeg) => Err(AuthorError::InvalidOp {
            op: "birefnet::remove_background".into(),
            detail: "JPEG output does not support transparent `rgba` mode; use `png` or `webp`"
                .into(),
        }),
        (false, ImageFormat::Jpeg) => Ok(ImageEncode::png()),
    }
}

fn resolve_request(
    req: &Request<'_>,
    input: RemoveBackgroundInput,
) -> Result<Arc<BiRefNetResolvedRequest>> {
    if let Some(prepared) = req.prepared::<BiRefNetResolvedRequest>() {
        return Ok(prepared);
    }
    let RemoveBackgroundInputFields {
        image,
        output_mode,
        output_format,
    } = input.into_fields();
    let mode = parse_output_mode(&output_mode).map_err(|e| AuthorError::InvalidOp {
        op: "birefnet::remove_background".into(),
        detail: e.to_string(),
    })?;
    let format = parse_output_format(&output_format).map_err(|e| AuthorError::InvalidOp {
        op: "birefnet::remove_background".into(),
        detail: e.to_string(),
    })?;
    let artifact_id = if !image.id().trim().is_empty() {
        image.id().to_owned()
    } else {
        INPUT_ARTIFACT_ID.to_owned()
    };
    Ok(Arc::new(BiRefNetResolvedRequest {
        artifact_id,
        digest: String::new(),
        output_mode: mode,
        output_format: format,
        width: None,
        height: None,
    }))
}

// ============================================================================
// Pure `#[entrypoint]` (`remove_background`)
// ============================================================================

#[entrypoint(package = "_/birefnet")]
async fn remove_background(
    req: &mut Request<'_>,
    input: RemoveBackgroundInput,
) -> Result<Image> {
    req.check_cancelled()?;
    let plan = resolve_request(req, input)?;
    let cfg: BiRefNetConfig = req.config(MODEL_SLOT)?;
    cfg.validate().map_err(AuthorError::Strassen)?;
    if cfg.in_channels != 3 {
        return Err(AuthorError::InvalidOp {
            op: "birefnet::remove_background".into(),
            detail: format!(
                "remove_background requires cfg.in_channels == 3 for RGB input, got {}",
                cfg.in_channels
            ),
        });
    }

    let img_handle = req.staged_image(&plan.artifact_id)?;
    let host_img = req.open_image(&img_handle).await?;
    let (iw, ih) = (host_img.width(), host_img.height());
    let irgb = host_img.to_rgb8()?;
    let rgb_img = RgbImage::new(iw as usize, ih as usize, irgb).map_err(AuthorError::Strassen)?;

    let s = cfg.input_size;
    let nchw = preprocess_rgb_imagenet(&rgb_img, s, cfg.imagenet_mean, cfg.imagenet_std)
        .map_err(AuthorError::Strassen)?;
    let nchw_bf16 = encode_f32_slice(&nchw, DType::Bf16)?;
    let input_ht = HostTensor::from_raw(
        TensorDesc::new(vec![1, 3, s, s], DType::Bf16, Layout::Nchw),
        nchw_bf16,
    )?;

    req.check_cancelled()?;
    req.stage("segmenting");

    let x_dev = req.import(input_ht).await?;
    let alpha_dev = req
        .compute(&x_dev, |ops, x| birefnet_alpha_forward(ops, x, &cfg, false))
        .await?;
    let alpha_host = req.readback(&alpha_dev).await?;
    req.progress(1, 1, "segmenting");
    req.check_cancelled()?;

    let raw_alpha = alpha_host.to_f32()?;
    let expected = s.checked_mul(s).ok_or_else(|| AuthorError::InvalidShape {
        op: "birefnet::remove_background".into(),
        detail: "alpha matte size overflow".into(),
    })?;
    if raw_alpha.len() != expected {
        return Err(AuthorError::InvalidShape {
            op: "birefnet::remove_background".into(),
            detail: format!(
                "birefnet alpha forward returned {} elements, expected {expected} ({s}x{s})",
                raw_alpha.len()
            ),
        });
    }

    let resized_alpha = resize_bilinear_plane(&raw_alpha, s, s, iw as usize, ih as usize)
        .map_err(AuthorError::Strassen)?;
    let alpha =
        AlphaMatte::from_f32(iw as usize, ih as usize, resized_alpha).map_err(AuthorError::Strassen)?;

    if req.tap_enabled() {
        let alpha_f32: Vec<f32> = alpha
            .alpha_u8
            .iter()
            .map(|&a| f32::from(a) / 255.0)
            .collect();
        req.tap_host_f32("alpha.matte", None, vec![ih as usize, iw as usize], &alpha_f32);
    }

    let enc = image_encode_for(plan.output_mode, plan.output_format)?;
    let host_out = match plan.output_mode {
        BiRefNetOutputMode::RgbaCutout => {
            let cutout = composite_rgba_cutout(&rgb_img, &alpha).map_err(AuthorError::Strassen)?;
            HostImage::from_rgba8(iw, ih, cutout.0.data)?
        }
        BiRefNetOutputMode::WhiteBackground => {
            let white = composite_on_white(&rgb_img, &alpha).map_err(AuthorError::Strassen)?;
            HostImage::from_rgb8(iw, ih, white.0.data)?
        }
        BiRefNetOutputMode::CustomRgb(bg) => {
            let comp = composite_on_rgb(&rgb_img, &alpha, bg).map_err(AuthorError::Strassen)?;
            HostImage::from_rgb8(iw, ih, comp.0.data)?
        }
        BiRefNetOutputMode::AlphaMask => {
            let mut mask_rgb = Vec::with_capacity((iw as usize) * (ih as usize) * 3);
            for &a in &alpha.alpha_u8 {
                mask_rgb.extend_from_slice(&[a, a, a]);
            }
            HostImage::from_rgb8(iw, ih, mask_rgb)?
        }
    };

    req.set_output_meta("output_mode", serde_json::json!(plan.output_mode.as_str()));
    req.image_from_host(host_out, &enc).await
}

// ============================================================================
// Pure-Rust Typed Preparation & Declarative `TypedEntrypointPackage`
// ============================================================================

fn prepare_remove_background(
    input: &RemoveBackgroundInput,
    ctx: &TypedPrepareCtx<'_>,
) -> strassen_model::Result<EntrypointPrepareHints> {
    let output_mode = parse_output_mode(&input.output_mode)?;
    let output_format = parse_output_format(&input.output_format)?;

    let mut staged_media = Vec::new();
    let mut staged_media_digests = BTreeMap::new();
    let mut digest = String::new();
    let mut probed_dims = None;

    if ctx.is_staged {
        probed_dims = probe_staged_image_dims(&input.image);
        let (reg, dig) =
            StagedMediaRegistration::from_staged_image(INPUT_ARTIFACT_ID, &input.image)?;
        if !dig.is_empty() {
            staged_media_digests.insert(INPUT_ARTIFACT_ID.to_owned(), dig.clone());
            digest = dig;
        }
        staged_media.push(reg);
    }

    let resolved = BiRefNetResolvedRequest {
        artifact_id: INPUT_ARTIFACT_ID.to_owned(),
        digest,
        output_mode,
        output_format,
        width: probed_dims.map(|(w, _)| w),
        height: probed_dims.map(|(_, h)| h),
    };

    let mut hints = EntrypointPrepareHints::typed(ctx.entrypoint).with_prepared_state(resolved);
    hints.set_feature("output_mode", output_mode.as_str());
    hints.set_feature("output_format", output_format.as_str());
    hints.steps_hint = 1;
    hints.staged_media = staged_media;
    hints.staged_media_digests = staged_media_digests;
    hints.output_meta.format = output_format;
    hints.output_meta.has_alpha = output_mode.has_alpha();
    hints.output_meta.single_image_result = true;
    if let Some((w, h)) = probed_dims {
        hints.output_meta.width = w;
        hints.output_meta.height = h;
    }
    hints.output_meta.extra_doc_fields.insert(
        "output_mode".into(),
        serde_json::Value::String(output_mode.as_str().to_owned()),
    );
    Ok(hints)
}

fn birefnet_mount_plan(weights: &WeightSlots) -> EntrypointMountPlan {
    let warm_key = weights
        .checkpoint(MODEL_SLOT)
        .or_else(|| weights.checkpoint("primary"))
        .or_else(|| weights.checkpoint("transformer"))
        .map(|ck| WarmSessionKeySpec::new().with_primary_sha(ck.id().sha256.clone()));

    let mount = Arc::new(
        |_engine: &Arc<strassen::Engine>,
         store: &strassen::author::CheckpointWeightStore,
         slots: &WeightSlots,
         slot_configs: &mut BTreeMap<String, serde_json::Value>,
         _resources: &mut BTreeMap<String, Arc<dyn std::any::Any + Send + Sync>>|
         -> strassen_model::Result<()> {
            let ckpt = slots
                .checkpoint(MODEL_SLOT)
                .or_else(|| slots.checkpoint("primary"))
                .or_else(|| slots.checkpoint("transformer"))
                .ok_or_else(|| {
                    ModelError::Weights(
                        "birefnet requires a bound `model` checkpoint".into(),
                    )
                })?;
            let comp = ckpt
                .header()
                .components()
                .iter()
                .find(|c| looks_like_birefnet_component(c))
                .or_else(|| ckpt.header().component(COMPONENT_NAME))
                .ok_or_else(|| {
                    ModelError::Weights(
                        "birefnet checkpoint does not contain a BiRefNet model component".into(),
                    )
                })?;
            let (cfg, key_prefix) = infer_birefnet_config_from_component(comp)?;
            mount_birefnet_checkpoint(
                store,
                MODEL_SLOT,
                Arc::clone(ckpt),
                &comp.name,
                &key_prefix,
                &cfg,
            )?;
            let cfg_json = serde_json::to_value(&cfg)
                .map_err(|e| ModelError::Weights(format!("serialize BiRefNetConfig: {e}")))?;
            slot_configs.insert(MODEL_SLOT.to_owned(), cfg_json);
            Ok(())
        },
    );

    EntrypointMountPlan {
        default_slot: MODEL_SLOT.to_owned(),
        slots: vec![EntrypointSlotMount {
            slot_name: MODEL_SLOT.to_owned(),
            weight_slot: MODEL_SLOT.to_owned(),
            fallback_weight_slots: vec!["primary".into(), "transformer".into()],
            required: true,
            kind: SlotMountKind::Custom { mount },
        }],
        extra_slot_configs: BTreeMap::new(),
        extra_resources: BTreeMap::new(),
        declared_roles: vec![MODEL_SLOT.to_owned()],
        warm_key,
        primary_quant_slot: None,
        text_encode_template: None,
        concurrent_llm_worker: false,
    }
}

/// Declarative typed [`TypedEntrypointPackage`] registering BiRefNet's `#[entrypoint]`
/// (`remove_background`) with ZERO raw request JSON parsing and ZERO `ModelPlugin`/`ModelSession`.
pub fn package() -> TypedEntrypointPackage {
    TypedEntrypointPackage::new(&BIREFNET_SPEC)
        .with_entrypoint(&REMOVE_BACKGROUND_REGISTRATION, prepare_remove_background)
        .with_workload(ModelWorkload::VaeOrDecoder)
        .with_wire_policy(BoundaryWirePolicy::strict())
        .with_resolve_alias(|_, ep, _| (ep == "cutout").then_some("remove_background"))
        .with_mount_plan(|weights, _| Ok(birefnet_mount_plan(weights)))
}
