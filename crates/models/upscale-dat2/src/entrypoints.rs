//! Pure typed `#[entrypoint]` + `TypedEntrypointPackage` implementation of **Upscale Models / DAT2**
//! (`_/upscale-models`, alias `_/upscale-dat2`, entrypoint alias `upscale`): ZERO raw request JSON
//! parsing, ZERO legacy `ModelPlugin`/`ModelSession`, declarative `req.tile_map` (`ALIGN = 32`,
//! `edge = overlap * scale`, `Accum::F64`), and RGBA-by-default output (`Owner decision 2026-12-23`).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use cozy_model_catalog::models::upscale_models::{
    SPEC as UPSCALE_MODELS_SPEC, UpscaleImageInput, UpscaleImageInputFields,
};
use cozy_plugin_spec::{ImageFormat, ModelInputs as _};
use strassen::adapter::ModelWorkload;
use strassen::prelude::*;
use strassen_model::media::probe_staged_image_dims;
use strassen_model::{
    BoundaryWirePolicy, EntrypointMountPlan, EntrypointPrepareHints, EntrypointSlotMount,
    ModelError, SlotMountKind, StagedMediaRegistration, TypedEntrypointPackage, TypedPrepareCtx,
    WarmSessionKeySpec, WeightSlots,
};

use crate::config::{
    COMPONENT_NAME, Dat2Config, infer_dat2_config_from_component, looks_like_upscale_dat2_component,
};
use crate::model::{
    OVERLAP, Resolution, RgbImage, RgbaImage, TILE, UpscaleOutput, crop_nchw_f32, dat2_forward,
    dat2_tile_plan, denormalize_nchw_f32, mount_dat2_checkpoint, nchw_f32_to_rgb8,
    normalize_nchw_f32, passes, picture_size, plane_extrema_u8, replicate_pad_min16,
    resize_lanczos3_plane_u8, resize_lanczos3_rgb8, rgb8_to_nchw_f32,
};

const MODEL_SLOT: &str = "model";
const INPUT_ARTIFACT_ID: &str = "upscale_dat2_input";

/// Immutable resolved request parameters computed once in the typed prepare hook and passed
/// directly via `req.prepared::<UpscaleDat2ResolvedRequest>()` with zero JSON round-trip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpscaleDat2ResolvedRequest {
    pub artifact_id: String,
    pub digest: String,
    pub resolution: Resolution,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub tile: usize,
    pub overlap: usize,
}

fn resolution_as_str(resolution: Resolution) -> &'static str {
    match resolution {
        Resolution::R1080p => "1080p",
        Resolution::R1440p => "1440p",
        Resolution::R2160p => "2160p",
    }
}

fn parse_resolution_str(raw: &str) -> strassen_model::Result<Resolution> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "2160p" | "4k" | "uhd" => Ok(Resolution::R2160p),
        "1440p" | "2k" | "qhd" => Ok(Resolution::R1440p),
        "1080p" | "hd" | "fhd" => Ok(Resolution::R1080p),
        other => Err(ModelError::InvalidInput(format!(
            "unsupported upscale-dat2 `resolution` {other:?} (expected `1080p`, `1440p`, or `2160p`)"
        ))),
    }
}

fn resolve_request(
    req: &Request<'_>,
    input: UpscaleImageInput,
) -> Result<Arc<UpscaleDat2ResolvedRequest>> {
    if let Some(prepared) = req.prepared::<UpscaleDat2ResolvedRequest>() {
        return Ok(prepared);
    }
    let UpscaleImageInputFields { image, resolution } = input.into_fields();
    let resolution = parse_resolution_str(&resolution).map_err(|e| AuthorError::InvalidOp {
        op: "upscale_dat2::upscale_image".into(),
        detail: e.to_string(),
    })?;
    let artifact_id = if !image.id().trim().is_empty() {
        image.id().to_owned()
    } else {
        INPUT_ARTIFACT_ID.to_owned()
    };
    Ok(Arc::new(UpscaleDat2ResolvedRequest {
        artifact_id,
        digest: String::new(),
        resolution,
        width: None,
        height: None,
        tile: TILE,
        overlap: OVERLAP,
    }))
}

/// Execute one strict-FP32 DAT2 super-resolution pass over an RGB8 image via `Request::compute`
/// (single-tile fast path) or `Request::tile_map` (`ALIGN = 32`, `edge = overlap * scale`,
/// `Accum::F64`), with `MIN_SIDE = 16` replicate padding, mean/range normalization, and exact
/// output cropping.
pub async fn dat2_upscale_pass_rgb8(
    req: &mut Request<'_>,
    rgb: &RgbImage,
    cfg: &Dat2Config,
    tile: usize,
    overlap: usize,
    abs_var: bool,
) -> Result<RgbImage> {
    req.check_cancelled()?;
    if cfg.in_chans != 3 {
        return Err(AuthorError::InvalidOp {
            op: "upscale_dat2::dat2_upscale_pass_rgb8".into(),
            detail: format!(
                "DAT2 RGB upscale requires cfg.in_chans == 3, got {}",
                cfg.in_chans
            ),
        });
    }
    let orig_h = rgb.height;
    let orig_w = rgb.width;
    let nchw = rgb8_to_nchw_f32(&rgb.data, orig_w, orig_h).map_err(AuthorError::Strassen)?;
    let (padded, ph, pw) =
        replicate_pad_min16(&nchw, 3, orig_h, orig_w).map_err(AuthorError::Strassen)?;
    let norm = normalize_nchw_f32(&padded, ph, pw, cfg);
    let input_ht = HostTensor::from_f32(&norm, vec![1, 3, ph, pw])?.with_layout(Layout::Nchw);
    let x_dev = req.import(input_ht).await?;

    let y_dev = if ph <= tile && pw <= tile {
        let y = req
            .compute(&x_dev, |ops, xv| dat2_forward(ops, xv, cfg, abs_var))
            .await?;
        req.progress(1, 1, "");
        y
    } else {
        let tile_plan = dat2_tile_plan(ph, pw, tile, overlap, cfg.scale)?;
        req.tile_map(&x_dev, &tile_plan, |ops, tile_x| {
            dat2_forward(ops, tile_x, cfg, abs_var)
        })
        .await?
    };
    drop(x_dev);

    let y_host = req.readback(&y_dev).await?;
    drop(y_dev);
    req.check_cancelled()?;

    let full_oh = ph * cfg.scale;
    let full_ow = pw * cfg.scale;
    let mut out_nchw = y_host.to_f32()?;
    let expected = 3 * full_oh * full_ow;
    if out_nchw.len() != expected {
        return Err(AuthorError::InvalidShape {
            op: "upscale_dat2::dat2_upscale_pass_rgb8".into(),
            detail: format!(
                "DAT2 forward returned {} elements, expected {expected} (3x{full_oh}x{full_ow})",
                out_nchw.len()
            ),
        });
    }
    denormalize_nchw_f32(&mut out_nchw, full_oh, full_ow, cfg);
    let crop_oh = orig_h * cfg.scale;
    let crop_ow = orig_w * cfg.scale;
    let final_nchw = crop_nchw_f32(&out_nchw, 3, full_oh, full_ow, crop_oh, crop_ow);
    let out_rgb = nchw_f32_to_rgb8(&final_nchw, crop_ow, crop_oh).map_err(AuthorError::Strassen)?;
    RgbImage::new(crop_ow, crop_oh, out_rgb).map_err(AuthorError::Strassen)
}

// ============================================================================
// Pure `#[entrypoint]` (`upscale_image`)
// ============================================================================

#[entrypoint(package = "_/upscale-models")]
async fn upscale_image(req: &mut Request<'_>, input: UpscaleImageInput) -> Result<Image> {
    req.check_cancelled()?;
    let plan = resolve_request(req, input)?;
    let cfg: Dat2Config = req.config(MODEL_SLOT)?;
    cfg.validate().map_err(AuthorError::Strassen)?;
    if cfg.in_chans != 3 {
        return Err(AuthorError::InvalidOp {
            op: "upscale_dat2::upscale_image".into(),
            detail: format!(
                "upscale_image requires cfg.in_chans == 3 for RGB input, got {}",
                cfg.in_chans
            ),
        });
    }

    let img_handle = req.staged_image(&plan.artifact_id)?;
    let host_img = req.open_image(&img_handle).await?;
    let (iw, ih) = (host_img.width() as usize, host_img.height() as usize);
    // Owner decision (2026-12-23): decode as RGBA by default so alpha is preserved across all
    // image pipelines (opaque RGB inputs receive A=255 cleanly).
    let irgba = host_img.to_rgba8()?;
    let rgba_img = RgbaImage::new(iw, ih, irgba).map_err(AuthorError::Strassen)?;

    let (target_w, target_h) =
        picture_size(iw, ih, plan.resolution).map_err(AuthorError::Strassen)?;
    let num_passes =
        passes(iw, ih, (target_w, target_h), cfg.scale).map_err(AuthorError::Strassen)?;
    let (mut made, alpha) = rgba_img.split_rgb_alpha();

    req.check_cancelled()?;
    req.stage("upscaling");

    let (out_w, out_h, out_rgb, out_alpha) = if num_passes == 0 {
        req.progress(1, 1, "");
        let passthrough_alpha = match plane_extrema_u8(&alpha) {
            Some((255, 255)) | None => None,
            Some(_) => Some(alpha),
        };
        (iw, ih, made.0.data, passthrough_alpha)
    } else {
        for pass_idx in 0..num_passes {
            req.check_cancelled()?;
            if num_passes > 1 {
                req.stage(&format!("upscaling, pass {} of {num_passes}", pass_idx + 1));
            }
            made = dat2_upscale_pass_rgb8(req, &made, &cfg, plan.tile, plan.overlap, false).await?;
        }
        req.check_cancelled()?;
        let resized_rgb =
            resize_lanczos3_rgb8(&made.data, made.width, made.height, target_w, target_h)
                .map_err(AuthorError::Strassen)?;
        let resized_alpha = match plane_extrema_u8(&alpha) {
            Some((255, 255)) | None => None,
            Some(_) => Some(
                resize_lanczos3_plane_u8(&alpha, iw, ih, target_w, target_h)
                    .map_err(AuthorError::Strassen)?,
            ),
        };
        (target_w, target_h, resized_rgb, resized_alpha)
    };

    req.check_cancelled()?;
    let up = UpscaleOutput {
        width: out_w,
        height: out_h,
        passes: num_passes,
        rgb: out_rgb,
        alpha: out_alpha,
    };

    if req.tap_enabled() {
        let rgb_f32: Vec<f32> = up.rgb.iter().map(|&b| f32::from(b) / 255.0).collect();
        req.tap_host_f32("image", None, vec![up.height, up.width, 3], &rgb_f32);
    }

    req.set_output_meta(
        "resolution",
        serde_json::json!(resolution_as_str(plan.resolution)),
    );
    req.set_output_meta("passes", serde_json::json!(up.passes));

    // Owner decision (2026-12-23): emit RGBA WebP by default so alpha is never stripped.
    let host_out = HostImage::from_rgba8(up.width as u32, up.height as u32, up.to_rgba8())?;
    req.image_from_host(host_out, &ImageEncode::rgba_webp())
        .await
}

// ============================================================================
// Pure-Rust Typed Preparation & Declarative `TypedEntrypointPackage`
// ============================================================================

fn prepare_upscale_image(
    input: &UpscaleImageInput,
    ctx: &TypedPrepareCtx<'_>,
) -> strassen_model::Result<EntrypointPrepareHints> {
    let resolution = parse_resolution_str(&input.resolution)?;
    let res_label = resolution_as_str(resolution);

    let mut staged_media = Vec::new();
    let mut staged_media_digests = BTreeMap::new();
    let mut digest = String::new();
    let mut probed_out_dims = None;

    if ctx.is_staged {
        if let Some((iw, ih)) = probe_staged_image_dims(&input.image) {
            let (tw, th) = picture_size(iw as usize, ih as usize, resolution)
                .map_err(ModelError::from)?;
            let out_dims = if (iw as usize) >= tw && (ih as usize) >= th {
                (iw, ih)
            } else {
                (tw as u32, th as u32)
            };
            probed_out_dims = Some(out_dims);
        }
        let (reg, dig) =
            StagedMediaRegistration::from_staged_image(INPUT_ARTIFACT_ID, &input.image)?;
        if !dig.is_empty() {
            staged_media_digests.insert(INPUT_ARTIFACT_ID.to_owned(), dig.clone());
            digest = dig;
        }
        staged_media.push(reg);
    }

    let resolved = UpscaleDat2ResolvedRequest {
        artifact_id: INPUT_ARTIFACT_ID.to_owned(),
        digest,
        resolution,
        width: probed_out_dims.map(|(w, _)| w),
        height: probed_out_dims.map(|(_, h)| h),
        tile: TILE,
        overlap: OVERLAP,
    };

    let mut hints = EntrypointPrepareHints::typed(ctx.entrypoint).with_prepared_state(resolved);
    hints.set_feature("resolution", res_label);
    hints.set_feature("output_format", ImageFormat::Webp.as_str());
    hints.steps_hint = 1;
    hints.staged_media = staged_media;
    hints.staged_media_digests = staged_media_digests;
    hints.output_meta.format = ImageFormat::Webp;
    hints.output_meta.has_alpha = true;
    hints.output_meta.single_image_result = true;
    if let Some((w, h)) = probed_out_dims {
        hints.output_meta.width = w;
        hints.output_meta.height = h;
    }
    hints.output_meta.extra_doc_fields.insert(
        "resolution".into(),
        serde_json::Value::String(res_label.to_owned()),
    );
    Ok(hints)
}

fn upscale_dat2_mount_plan(weights: &WeightSlots) -> EntrypointMountPlan {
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
                        "upscale-dat2 requires a bound `model` checkpoint".into(),
                    )
                })?;
            let comp = ckpt
                .header()
                .components()
                .iter()
                .find(|c| looks_like_upscale_dat2_component(c))
                .or_else(|| ckpt.header().component(COMPONENT_NAME))
                .ok_or_else(|| {
                    ModelError::Weights(
                        "upscale-dat2 checkpoint does not contain a DAT2 model component".into(),
                    )
                })?;
            let (cfg, key_prefix) = infer_dat2_config_from_component(comp)?;
            mount_dat2_checkpoint(
                store,
                MODEL_SLOT,
                Arc::clone(ckpt),
                &comp.name,
                &key_prefix,
                &cfg,
            )?;
            let cfg_json = serde_json::to_value(&cfg)
                .map_err(|e| ModelError::Weights(format!("serialize Dat2Config: {e}")))?;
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

/// Declarative typed [`TypedEntrypointPackage`] registering DAT2's `#[entrypoint]`
/// (`upscale_image`, alias `upscale`) with ZERO raw request JSON parsing and ZERO
/// `ModelPlugin`/`ModelSession`.
pub fn package() -> TypedEntrypointPackage {
    TypedEntrypointPackage::new(&UPSCALE_MODELS_SPEC)
        .with_entrypoint(&UPSCALE_IMAGE_REGISTRATION, prepare_upscale_image)
        .with_workload(ModelWorkload::VaeOrDecoder)
        .with_wire_policy(BoundaryWirePolicy::strict())
        .with_resolve_alias(|_, ep, _| (ep == "upscale").then_some("upscale_image"))
        .with_mount_plan(|weights, _| Ok(upscale_dat2_mount_plan(weights)))
}
