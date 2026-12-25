//! Pure typed `#[entrypoint]` + `TypedEntrypointPackage` implementation of BiRefNet
//! (`_/birefnet/remove_background`): ZERO raw request JSON parsing and ONE immutable [`BiRefNetResolvedRequest`] shared by
//! preparation and execution (`cr-455`).

#![forbid(unsafe_code)]

use std::sync::Arc;

use cozy_model_catalog::models::birefnet::{
    RemoveBackgroundInput, RemoveBackgroundInputFields, SPEC as BIREFNET_SPEC,
};
use cozy_plugin_spec::{ImageFormat, ModelInputs as _};
use strassen::adapter::ModelWorkload;
use strassen::author::encode_f32_slice;
use strassen::prelude::*;
use strassen_media::image::RgbImage;
use strassen_media::mask::{
    AlphaMatte, composite_on_rgb, composite_on_white, composite_rgba_cutout,
};
use strassen_media::resize::bilinear_interpolate_planes_f32;
use strassen_model::{
    BoundaryWirePolicy, EntrypointMountPlan, EntrypointPrepareHints, ModelError,
    TypedEntrypointPackage, TypedPrepareCtx, WeightSlots, resolve_prepared_or,
};

use crate::config::BiRefNetConfig;
use crate::model::{birefnet_alpha_forward, mount_birefnet_checkpoint, preprocess_rgb_imagenet};

fn media_author_err(err: strassen_media::MediaError) -> AuthorError {
    AuthorError::Strassen(strassen::Error::Config(err.to_string()))
}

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
    match format {
        ImageFormat::Png => Ok(ImageEncode::png()),
        ImageFormat::Webp => Ok(ImageEncode::webp()),
        ImageFormat::Jpeg if mode.has_alpha() => Err(AuthorError::InvalidOp {
            op: "birefnet::remove_background".into(),
            detail: "JPEG output does not support transparent `rgba` mode; use `png` or `webp`"
                .into(),
        }),
        ImageFormat::Jpeg => Ok(ImageEncode::rgb_png()),
    }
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
    let plan = resolve_prepared_or(req, "birefnet::remove_background", || {
        let RemoveBackgroundInputFields {
            image,
            output_mode,
            output_format,
        } = input.into_fields();
        let artifact_id = if !image.id().trim().is_empty() {
            image.id().to_owned()
        } else {
            INPUT_ARTIFACT_ID.to_owned()
        };
        Ok(BiRefNetResolvedRequest {
            artifact_id,
            digest: String::new(),
            output_mode: parse_output_mode(&output_mode)?,
            output_format: parse_output_format(&output_format)?,
            width: None,
            height: None,
        })
    })?;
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
    let rgb_img =
        RgbImage::new(iw as usize, ih as usize, host_img.to_rgb8()?).map_err(media_author_err)?;

    let s = cfg.input_size;
    let nchw = preprocess_rgb_imagenet(&rgb_img, s, cfg.imagenet_mean, cfg.imagenet_std)
        .map_err(AuthorError::Strassen)?;
    let input_ht = HostTensor::from_raw(
        TensorDesc::new(vec![1, 3, s, s], DType::Bf16, Layout::Nchw),
        encode_f32_slice(&nchw, DType::Bf16)?,
    )?;

    req.check_cancelled()?;
    req.stage("segmenting");

    let x_dev = req.import(input_ht).await?;
    let alpha_dev = req
        .compute(&x_dev, |ops, x| birefnet_alpha_forward(ops, x, &cfg, false))
        .await?;
    let raw_alpha = req.readback(&alpha_dev).await?.to_f32()?;
    req.progress(1, 1, "segmenting");
    req.check_cancelled()?;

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

    let resized_alpha =
        bilinear_interpolate_planes_f32(&raw_alpha, 1, s, s, ih as usize, iw as usize, false)
            .map_err(media_author_err)?;
    let alpha =
        AlphaMatte::from_f32(iw as usize, ih as usize, resized_alpha).map_err(media_author_err)?;

    if req.tap_enabled() {
        let alpha_f32: Vec<f32> = alpha.alpha_u8.iter().map(|&a| f32::from(a) / 255.0).collect();
        req.tap_host_f32("alpha.matte", None, vec![ih as usize, iw as usize], &alpha_f32);
    }

    let enc = image_encode_for(plan.output_mode, plan.output_format)?;
    let rgba_bytes = match plan.output_mode {
        BiRefNetOutputMode::RgbaCutout => {
            composite_rgba_cutout(&rgb_img, &alpha)
                .map_err(media_author_err)?
                .data
        }
        BiRefNetOutputMode::WhiteBackground => {
            let white = composite_on_white(&rgb_img, &alpha).map_err(media_author_err)?;
            strassen_media::image::rgb8_to_rgba8(&white.data)
        }
        BiRefNetOutputMode::CustomRgb(bg) => {
            let comp = composite_on_rgb(&rgb_img, &alpha, bg).map_err(media_author_err)?;
            strassen_media::image::rgb8_to_rgba8(&comp.data)
        }
        BiRefNetOutputMode::AlphaMask => alpha
            .alpha_u8
            .iter()
            .flat_map(|&a| [a, a, a, 255])
            .collect(),
    };

    req.set_output_meta("output_mode", serde_json::json!(plan.output_mode.as_str()));
    req.image_from_host(HostImage::from_rgba8(iw, ih, rgba_bytes)?, &enc)
        .await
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

    let mut hints = EntrypointPrepareHints::typed(ctx.entrypoint);
    let (probed_dims, digest) =
        hints.stage_single_image(ctx.is_staged, INPUT_ARTIFACT_ID, &input.image)?;
    hints.set_prepared_state(BiRefNetResolvedRequest {
        artifact_id: INPUT_ARTIFACT_ID.to_owned(),
        digest,
        output_mode,
        output_format,
        width: probed_dims.map(|(w, _)| w),
        height: probed_dims.map(|(_, h)| h),
    });
    hints.set_feature("output_mode", output_mode.as_str());
    hints.set_feature("output_format", output_format.as_str());
    hints.steps_hint = 1;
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
    EntrypointMountPlan::single_slot_custom(
        weights,
        Arc::new(|_engine, store, slots, slot_configs, _resources| {
            let ckpt = slots.primary_model_checkpoint().ok_or_else(|| {
                ModelError::Weights("birefnet requires a bound `model` checkpoint".into())
            })?;
            if !ckpt.header().is_v2() {
                return Err(ModelError::Weights(
                    tensorfs::format::V2_REQUIRED_ERROR.into(),
                ));
            }
            let comp = ckpt
                .header()
                .components()
                .iter()
                .find(|c| {
                    ckpt.header().component_arch(&c.name)
                        == Some(tensorfs::format::COZY_ARCH_BIREFNET)
                })
                .ok_or_else(|| {
                    ModelError::Weights(
                        "birefnet checkpoint does not contain a cozy.birefnet component".into(),
                    )
                })?;
            let cfg = BiRefNetConfig::from_config(comp)?;
            mount_birefnet_checkpoint(store, MODEL_SLOT, Arc::clone(ckpt), &comp.name, "", &cfg)?;
            let cfg_json = serde_json::to_value(&cfg)
                .map_err(|e| ModelError::Weights(format!("serialize BiRefNetConfig: {e}")))?;
            slot_configs.insert(MODEL_SLOT.to_owned(), cfg_json);
            Ok(())
        }),
    )
}

/// Declarative typed [`TypedEntrypointPackage`] registering BiRefNet's `#[entrypoint]`
/// (`remove_background`) with ZERO raw request JSON parsing.
pub fn package() -> TypedEntrypointPackage {
    TypedEntrypointPackage::new(&BIREFNET_SPEC)
        .with_entrypoint(&REMOVE_BACKGROUND_REGISTRATION, prepare_remove_background)
        .with_workload(ModelWorkload::VaeOrDecoder)
        .with_wire_policy(BoundaryWirePolicy::strict())
        .with_resolve_alias(|_, ep, _| (ep == "cutout").then_some("remove_background"))
        .with_mount_plan(|weights, _| Ok(birefnet_mount_plan(weights)))
}
