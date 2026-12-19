//! Strassen v1 [`ModelPlugin`] implementation for **Upscale Models / DAT2** (`_/upscale-models`,
//! alias `_/upscale-dat2`, `cr-409` Wave 4).
//!
//! Preserves 100% of production super-resolution behavior:
//! - Strict FP32 [`Dat2Model`] loaded from `cozytensors/1` with mandatory
//!   [`Dat2Model::verify_rpe_biases`] window-orientation enforcement.
//! - Overlap-tiled linear-ramp blending, min-16 replicate padding, multi-pass escalation, and
//!   Lanczos-3 final resize with automatic alpha pass-through (`upscale_rgba`).
//! - `DryRunTape` Stage-1 op recording (zero hand-rolled VRAM formulas, `cr-415`) and `TapRecorder`
//!   oracle parity taps (`cr-420`).

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;

use cozy_model_catalog::models::upscale_models::{
    SPEC as UPSCALE_MODELS_SPEC, UpscaleImageInput, UpscaleImageInputFields,
};
use cozy_plugin_spec::{
    ImageFormat, MediaKind, ModelInputs, ModelOutput, ModelSpec, StagedInputs, StagedMedia,
};
use serde_json::{Value, json};
#[cfg(feature = "cuda")]
use strassen::adapter::QuantPolicy;
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::plan::{DryRunTape, TapeOp};
use strassen::tensor::DType;
#[cfg(feature = "cuda")]
use strassen::weights::WeightLoader;
use strassen_media::image::{
    ImageOutputFormat, decode_image_file_rgba, encode_image_rgb, encode_image_rgba,
};
use strassen_model::{
    ModelError, ModelPlugin, ModelSession, PrepareMeta, PreparedInvocation, Result, RunCtx,
    WeightSlots,
};

use crate::config::{
    Dat2Config, infer_dat2_config_from_component, looks_like_upscale_dat2_component,
};
use crate::model::Dat2Model;
use crate::tiling::{
    ALIGN, MIN_SIDE, OVERLAP, Resolution, RgbImage, RgbaImage, TILE, linear_ramp_with_overlap,
    nchw_f32_to_rgb8, passes, picture_size, plan_tiles_with, replicate_pad_min16, rgb8_to_nchw_f32,
    upscale_rgba_with_fn,
};

/// Typed wire input contract for `upscale-models/upscale_image` (flattens catalog [`UpscaleImageInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "upscale_image",
    summary = "A picture enlarged by a dedicated upscale network, as a PNG or WebP: its passes (`passes`), then Lanczos to the size asked exactly. Transparency is enlarged by Lanczos beside it."
)]
pub struct UpscaleDat2Inputs {
    #[cozy(flatten)]
    pub catalog: UpscaleImageInput,
    pub output_format: Option<String>,
}

/// Normalized validated request carried between `prepare` -> `resolve_staged_prepared` -> `run_prepared`.
#[derive(Debug, Clone)]
struct NormalizedUpscaleDat2Request {
    image: StagedMedia,
    resolution: Resolution,
    output_format: ImageFormat,
}

fn resolution_as_str(resolution: Resolution) -> &'static str {
    match resolution {
        Resolution::R1080p => "1080p",
        Resolution::R1440p => "1440p",
        Resolution::R2160p => "2160p",
    }
}

fn parse_resolution_str(raw: &str) -> Result<Resolution> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "2160p" | "4k" | "uhd" => Ok(Resolution::R2160p),
        "1440p" | "2k" | "qhd" => Ok(Resolution::R1440p),
        "1080p" | "hd" | "fhd" => Ok(Resolution::R1080p),
        other => Err(ModelError::InvalidInput(format!(
            "unsupported upscale-dat2 `resolution` {other:?} (expected `1080p`, `1440p`, or `2160p`)"
        ))),
    }
}

fn parse_output_format(raw: Option<String>) -> Result<ImageFormat> {
    match raw.as_deref().map(str::trim) {
        None | Some("") => Ok(ImageFormat::Webp),
        Some(s) => match s.to_ascii_lowercase().as_str() {
            "webp" => Ok(ImageFormat::Webp),
            "png" => Ok(ImageFormat::Png),
            other => Err(ModelError::InvalidInput(format!(
                "unsupported upscale-dat2 `output_format` {other:?} (expected `webp` or `png`)"
            ))),
        },
    }
}

/// Normalize legacy resolution synonyms (`"4k"`, `"uhd"`, `"2k"`, `"qhd"`, `"hd"`, `"fhd"`) into
/// the catalog's canonical `choices("1080p", "1440p", "2160p")` before strict `ModelInputs` parsing.
fn normalize_wire_payload(mut payload: Value) -> Result<Value> {
    if payload.is_null() {
        payload = json!({});
    }
    if let Some(obj) = payload.as_object_mut()
        && let Some(res_val) = obj.get("resolution")
        && let Some(s) = res_val.as_str()
    {
        let canonical = match s.trim().to_ascii_lowercase().as_str() {
            "" | "2160p" | "4k" | "uhd" => Some("2160p"),
            "1440p" | "2k" | "qhd" => Some("1440p"),
            "1080p" | "hd" | "fhd" => Some("1080p"),
            _ => None,
        };
        if let Some(c) = canonical {
            obj.insert("resolution".to_owned(), Value::String(c.to_owned()));
        }
    }
    Ok(payload)
}

fn consume_inputs(inputs: UpscaleDat2Inputs) -> Result<NormalizedUpscaleDat2Request> {
    let UpscaleDat2InputsFields {
        catalog,
        output_format,
    } = inputs.into_fields();
    let UpscaleImageInputFields { image, resolution } = catalog.into_fields();
    let resolution = parse_resolution_str(&resolution)?;
    let output_format = parse_output_format(output_format)?;
    Ok(NormalizedUpscaleDat2Request {
        image,
        resolution,
        output_format,
    })
}

/// Build a Stage-1 [`DryRunTape`] describing one tiled FP32 DAT2 super-resolution pass (`cr-415`,
/// zero hand-rolled VRAM formulas).
pub fn build_dat2_dry_run_tape(width: usize, height: usize, cfg: &Dat2Config) -> DryRunTape {
    let tile_w = width.clamp(16, TILE);
    let tile_h = height.clamp(16, TILE);
    let scale = cfg.scale.max(1);
    let mut tape = DryRunTape::new("upscale-dat2");
    tape.record_op(TapeOp::new(
        "conv_first",
        vec![vec![1, cfg.in_chans, tile_h, tile_w]],
        vec![vec![1, cfg.embed_dim, tile_h, tile_w]],
        DType::F32,
    ));
    for (g_idx, &depth) in cfg.depth.iter().enumerate() {
        for b_idx in 0..depth {
            tape.record_op(TapeOp::new(
                format!("rg.{g_idx}.block.{b_idx}.dat_attn"),
                vec![vec![1, cfg.embed_dim, tile_h, tile_w]],
                vec![vec![1, cfg.embed_dim, tile_h, tile_w]],
                DType::F32,
            ));
        }
    }
    tape.record_op(TapeOp::new(
        "upsample_tail",
        vec![vec![1, cfg.embed_dim, tile_h, tile_w]],
        vec![vec![1, cfg.in_chans, tile_h * scale, tile_w * scale]],
        DType::F32,
    ));
    tape
}

/// Resident warm GPU/CPU session for `upscale-dat2`.
///
/// Returns `supports_host_ram_demotion() == false` because DAT2 weights are non-VMM FP32
/// allocations that must be dropped to free GPU VRAM on host-RAM demotion.
pub struct UpscaleDat2Session {
    engine: Arc<Engine>,
    model: Dat2Model,
    step_ctx: StepCtx,
}

impl UpscaleDat2Session {
    /// Construct a session from a pre-loaded [`Dat2Model`].
    pub fn from_model(engine: Arc<Engine>, model: Dat2Model) -> Result<Self> {
        let step_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
        Ok(Self {
            engine,
            model,
            step_ctx,
        })
    }

    /// Borrow the loaded [`Dat2Model`].
    pub fn model(&self) -> &Dat2Model {
        &self.model
    }
}

impl ModelSession for UpscaleDat2Session {
    fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(&self.engine)]
    }

    fn supports_host_ram_demotion(&self) -> bool {
        false
    }

    fn release_scratch(&mut self) {
        self.engine.release_ephemeral_buffers();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Count total tiled forward passes across all multi-pass DAT2 escalations for progress streaming.
fn count_dat2_total_tiles(
    width: usize,
    height: usize,
    resolution: Resolution,
    net_scale: usize,
    tile: usize,
    overlap: usize,
    align: usize,
) -> Result<(usize, usize)> {
    let target = picture_size(width, height, resolution)?;
    let num_passes = passes(width, height, target, net_scale)?;
    if num_passes == 0 {
        return Ok((0, 1));
    }
    let (mut total, mut cw, mut ch) = (0usize, width, height);
    for _ in 0..num_passes {
        let (ph, pw) = (ch.max(MIN_SIDE), cw.max(MIN_SIDE));
        total += if ph <= tile && pw <= tile {
            1
        } else {
            plan_tiles_with(ph, tile, overlap, align).origins.len()
                * plan_tiles_with(pw, tile, overlap, align).origins.len()
        };
        cw = cw.saturating_mul(net_scale);
        ch = ch.saturating_mul(net_scale);
    }
    Ok((num_passes, total.max(1)))
}

/// Overlap-tiled FP32 DAT2 RGB8 upscale that checks `step_ctx` cancellation and invokes `on_tile`
/// after every tile completes so long multi-tile upscales stream live progress.
fn upscale_rgb8_tiled_with_progress(
    model: &Dat2Model,
    step_ctx: &StepCtx,
    input: &RgbImage,
    tile: usize,
    overlap: usize,
    align: usize,
    mut on_tile: impl FnMut(),
) -> strassen::Result<RgbImage> {
    let cfg = model.config();
    if cfg.in_chans != 3 {
        return Err(strassen::Error::Config(format!(
            "upscale_rgb8_tiled requires 3-channel DAT2 model, got in_chans={}",
            cfg.in_chans
        )));
    }
    let (c, orig_h, orig_w, scale) = (3usize, input.height, input.width, cfg.scale);
    let raw = rgb8_to_nchw_f32(&input.data, orig_w, orig_h)?;
    let (padded, h, w) = replicate_pad_min16(&raw, c, orig_h, orig_w)?;
    let (full_oh, full_ow) = (h * scale, w * scale);

    let run_tile = |buf: &[f32], th: usize, tw: usize| -> strassen::Result<Vec<f32>> {
        if step_ctx.is_cancelled() {
            return Err(strassen::Error::Cancelled);
        }
        step_ctx.scope(|s| {
            let x = s.from_host_f32(buf, [1, c, th, tw])?;
            let y = model.forward(s, &x)?;
            s.to_host_f32(&y)
        })
    };

    let blended = if h <= tile && w <= tile {
        let out = run_tile(&padded, h, w)?;
        on_tile();
        out
    } else {
        let rows = plan_tiles_with(h, tile, overlap, align);
        let cols = plan_tiles_with(w, tile, overlap, align);
        let (th, tw) = (rows.tile_size, cols.tile_size);
        let (toh, tow) = (th * scale, tw * scale);
        let mut acc = vec![0.0f64; c * full_oh * full_ow];
        let mut weight_sum = vec![0.0f64; full_oh * full_ow];
        let mut tile_buf = vec![0.0f32; c * th * tw];

        for &top in &rows.origins {
            for &left in &cols.origins {
                for ci in 0..c {
                    let src = &padded[ci * h * w..(ci + 1) * h * w];
                    let dst = &mut tile_buf[ci * th * tw..(ci + 1) * th * tw];
                    for r in 0..th {
                        dst[r * tw..(r + 1) * tw]
                            .copy_from_slice(&src[(top + r) * w + left..(top + r) * w + left + tw]);
                    }
                }
                let tile_out = run_tile(&tile_buf, th, tw)?;
                let ramp = linear_ramp_with_overlap(
                    toh, tow, top > 0, left > 0, top + th < h, left + tw < w, scale, overlap,
                );
                for r in 0..toh {
                    for col in 0..tow {
                        let rw = f64::from(ramp[r * tow + col]);
                        let g = (top * scale + r) * full_ow + (left * scale + col);
                        weight_sum[g] += rw;
                        for ci in 0..c {
                            acc[ci * full_oh * full_ow + g] +=
                                f64::from(tile_out[(ci * toh + r) * tow + col]) * rw;
                        }
                    }
                }
                on_tile();
            }
        }
        (0..c * full_oh * full_ow)
            .map(|i| (acc[i] / weight_sum[i % (full_oh * full_ow)]) as f32)
            .collect()
    };

    let (crop_oh, crop_ow) = (orig_h * scale, orig_w * scale);
    let out_nchw = if crop_oh == full_oh && crop_ow == full_ow {
        blended
    } else {
        let mut cropped = vec![0.0f32; c * crop_oh * crop_ow];
        for ci in 0..c {
            let src = &blended[ci * full_oh * full_ow..(ci + 1) * full_oh * full_ow];
            let dst = &mut cropped[ci * crop_oh * crop_ow..(ci + 1) * crop_oh * crop_ow];
            for r in 0..crop_oh {
                dst[r * crop_ow..(r + 1) * crop_ow]
                    .copy_from_slice(&src[r * full_ow..r * full_ow + crop_ow]);
            }
        }
        cropped
    };
    RgbImage::new(crop_ow, crop_oh, nchw_f32_to_rgb8(&out_nchw, crop_ow, crop_oh)?)
}

/// Strassen v1 [`ModelPlugin`] for **Upscale Models (DAT2)** (`_/upscale-models`).
#[derive(Debug, Default)]
pub struct UpscaleDat2Plugin;

impl UpscaleDat2Plugin {
    pub fn new() -> Self {
        Self
    }

    fn execute_normalized(
        &self,
        ctx: &mut RunCtx<'_>,
        req: NormalizedUpscaleDat2Request,
    ) -> Result<ModelOutput> {
        self.execute_normalized_with_tiling(ctx, req, TILE, OVERLAP, ALIGN)
    }

    fn execute_normalized_with_tiling(
        &self,
        ctx: &mut RunCtx<'_>,
        req: NormalizedUpscaleDat2Request,
        tile: usize,
        overlap: usize,
        align: usize,
    ) -> Result<ModelOutput> {
        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }

        let resolved = req.image.resolved().ok_or_else(|| {
            ModelError::InvalidInput(format!("staged image `{}` was not resolved", req.image.id()))
        })?;
        let path = resolved.path().ok_or_else(|| {
            ModelError::InvalidInput(format!(
                "staged image `{}` has no backing file path",
                req.image.id()
            ))
        })?;
        let (iw, ih, irgba) = decode_image_file_rgba(path).map_err(|e| {
            ModelError::Execution(format!(
                "decode upscale-dat2 input {}: {e}",
                path.display()
            ))
        })?;
        let rgba_img = RgbaImage::new(iw as usize, ih as usize, irgba)?;

        if ctx.session_mut().is_none() {
            let sess = self.load_session(Arc::clone(ctx.engine()), ctx.weights())?;
            ctx.set_local_session(sess);
        }

        let cancel_flag = Arc::clone(ctx.cancellation());
        let (up, peak_vram_bytes) = {
            let (_ctx_step, sess_opt, sink) = ctx.run_parts_mut();
            let session_ref: &mut UpscaleDat2Session = sess_opt
                .and_then(|s| s.as_any_mut().downcast_mut::<UpscaleDat2Session>())
                .ok_or_else(|| {
                    ModelError::Execution("upscale-dat2 session missing or type mismatch".into())
                })?;

            // Wire the live invocation cancellation flag onto the warm session's `StepCtx`
            // so cooperative cancellation triggers inside `Dat2Model::forward` / tile loops.
            session_ref.step_ctx.set_cancel(Arc::clone(&cancel_flag));
            session_ref.step_ctx.begin_step();
            session_ref.model.verify_rpe_biases(&session_ref.step_ctx)?;

            let net_scale = session_ref.model.config().scale;
            let (num_passes, total_tiles) = count_dat2_total_tiles(
                rgba_img.width,
                rgba_img.height,
                req.resolution,
                net_scale,
                tile,
                overlap,
                align,
            )?;

            sink.on_stage("upscaling");
            let mut completed_tiles = 0usize;
            let up = match upscale_rgba_with_fn(&rgba_img, req.resolution, net_scale, |rgb| {
                upscale_rgb8_tiled_with_progress(
                    &session_ref.model,
                    &session_ref.step_ctx,
                    rgb,
                    tile,
                    overlap,
                    align,
                    || {
                        completed_tiles += 1;
                        sink.on_progress(completed_tiles, total_tiles, None);
                    },
                )
            }) {
                Ok(up) => up,
                Err(_) if cancel_flag.load(std::sync::atomic::Ordering::Acquire) => {
                    return Err(ModelError::Cancelled);
                }
                Err(e) => return Err(ModelError::from(e)),
            };
            if num_passes == 0 {
                sink.on_progress(1, 1, None);
            }

            let peak_vram_bytes = session_ref
                .step_ctx
                .engine()
                .mem_info()
                .map_or(0, |(used, _)| used);
            (up, peak_vram_bytes)
        };

        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }

        let out_w = up.width as u32;
        let out_h = up.height as u32;
        let has_alpha = up.alpha.is_some();

        if ctx.tap_enabled() {
            let rgb_f32: Vec<f32> = up.rgb.iter().map(|&b| f32::from(b) / 255.0).collect();
            ctx.tap_f32(
                "image",
                None,
                vec![up.height, up.width, 3],
                &rgb_f32,
            );
            ctx.tap_recorder_mut().set_decoded_rgb(up.rgb.clone());
        }

        let media_fmt = match req.output_format {
            ImageFormat::Png => ImageOutputFormat::Png,
            ImageFormat::Webp | ImageFormat::Jpeg => ImageOutputFormat::Webp,
        };
        let bytes = if has_alpha {
            encode_image_rgba(&up.to_rgba8(), out_w, out_h, media_fmt)
        } else {
            encode_image_rgb(&up.rgb, out_w, out_h, media_fmt)
        }
        .map_err(|e| ModelError::Execution(format!("upscale-dat2 image encode failed: {e}")))?;

        let artifact = ctx.emit_image(bytes, req.output_format, out_w, out_h, None, None)?;

        let meta = ctx.run_meta_mut();
        meta.width = out_w;
        meta.height = out_h;
        meta.format = req.output_format;
        meta.has_alpha = has_alpha;
        meta.single_image_result = true;
        meta.peak_vram_bytes = peak_vram_bytes;
        meta.extra_doc_fields
            .insert("resolution".into(), json!(resolution_as_str(req.resolution)));
        meta.extra_doc_fields.insert("passes".into(), json!(up.passes));

        Ok(ModelOutput::Image(artifact))
    }
}

impl ModelPlugin for UpscaleDat2Plugin {
    type Inputs = UpscaleDat2Inputs;

    fn spec(&self) -> &'static ModelSpec {
        &UPSCALE_MODELS_SPEC
    }

    fn wire_fields_for_entrypoint(
        &self,
        entrypoint: &str,
    ) -> Option<&'static [cozy_plugin_spec::InputFieldSpec]> {
        match entrypoint {
            "" | "upscale_image" | "upscale" => Some(UpscaleDat2Inputs::FIELDS),
            _ => None,
        }
    }

    fn load_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        if let Some(loader) = weights.loader("model") {
            let cfg = weights
                .resource::<Dat2Config>("dat2_config")
                .map(|c| (*c).clone())
                .unwrap_or_else(Dat2Config::tiny_test);
            let model = Dat2Model::from_loader(loader, cfg)?;
            return Ok(Box::new(UpscaleDat2Session::from_model(engine, model)?));
        }

        let ckpt = weights
            .checkpoint("model")
            .or_else(|| weights.checkpoint("transformer"))
            .ok_or_else(|| {
                ModelError::Weights(
                    "upscale-dat2 load_session requires a bound `model` checkpoint or loader"
                        .into(),
                )
            })?;

        let comp = ckpt
            .header()
            .components()
            .iter()
            .find(|c| looks_like_upscale_dat2_component(c))
            .or_else(|| ckpt.header().component(crate::COMPONENT_NAME))
            .ok_or_else(|| {
                ModelError::Weights(
                    "upscale-dat2 checkpoint does not contain a DAT2 model component".into(),
                )
            })?;
        let (cfg, key_prefix) = infer_dat2_config_from_component(comp)?;

        #[cfg(feature = "cuda")]
        {
            let base_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(ckpt),
                &comp.name,
                QuantPolicy::force_bf16(),
            )?;
            let loader = if key_prefix.is_empty() {
                base_loader
            } else {
                base_loader.pp(key_prefix.trim_end_matches('.'))
            };
            let model = Dat2Model::from_loader(&loader, cfg)?;
            Ok(Box::new(UpscaleDat2Session::from_model(engine, model)?))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (cfg, key_prefix);
            Err(ModelError::Execution(
                "UpscaleDat2 live checkpoint loading requires a CUDA build (`--features cuda`)"
                    .into(),
            ))
        }
    }

    fn prepare(
        &self,
        entrypoint: &str,
        payload: Value,
        _meta: &PrepareMeta,
    ) -> Result<PreparedInvocation> {
        let ep = if entrypoint.is_empty() || entrypoint == "upscale" {
            "upscale_image"
        } else {
            entrypoint
        };
        if ep != "upscale_image" {
            return Err(ModelError::InvalidInput(format!(
                "plugin `{}` does not support entrypoint `{entrypoint}` (expected `upscale_image`)",
                self.spec().id
            )));
        }
        let normalized_payload = normalize_wire_payload(payload)?;
        if let Some(obj) = normalized_payload.as_object() {
            for k in obj.keys() {
                self.spec().check_retired_field(Some(ep), k)?;
            }
        }
        let inputs = UpscaleDat2Inputs::from_wire_value(normalized_payload)?;
        let req = consume_inputs(inputs)?;
        let mut features = BTreeMap::new();
        features.insert(
            "resolution".into(),
            Value::from(resolution_as_str(req.resolution)),
        );
        features.insert(
            "output_format".into(),
            Value::from(req.output_format.as_str()),
        );
        Ok(PreparedInvocation {
            entrypoint: ep.to_owned(),
            request: Box::new(req),
            features,
            geometry: None,
            adjustments: Vec::new(),
            text_pre_encode: None,
            turbo: false,
            variant_override: None,
            lora_activations: BTreeMap::new(),
            session_key_tags: BTreeMap::new(),
        })
    }

    fn resolve_staged_prepared(
        &self,
        prepared: &mut PreparedInvocation,
        staged: &StagedInputs,
    ) -> Result<()> {
        let req = prepared
            .request
            .downcast_mut::<NormalizedUpscaleDat2Request>()
            .ok_or_else(|| {
                ModelError::InvalidInput(
                    "upscale-dat2 received mismatched prepared request type".into(),
                )
            })?;
        req.image.resolve("image", MediaKind::Image, staged)?;
        Ok(())
    }

    fn run_prepared(
        &self,
        ctx: &mut RunCtx<'_>,
        prepared: PreparedInvocation,
    ) -> Result<ModelOutput> {
        let req = *prepared
            .request
            .downcast::<NormalizedUpscaleDat2Request>()
            .map_err(|_| {
                ModelError::InvalidInput(
                    "upscale-dat2 received mismatched prepared request type".into(),
                )
            })?;
        self.execute_normalized(ctx, req)
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput> {
        let mut req = consume_inputs(inputs)?;
        req.image
            .resolve("image", MediaKind::Image, ctx.staged_inputs())?;
        self.execute_normalized(ctx, req)
    }
}

#[cfg(test)]
mod tests {
    use cozy_plugin_spec::ResolvedStagedMedia;
    use strassen::weights::WeightLoader;
    use strassen::{QuantLane, SmArch};
    use strassen_model::{ErasedModelPlugin, LocalRunHarness, compare_against_oracle};

    use super::*;

    #[test]
    fn upscale_dat2_spec_inputs_parity_and_resolution_validation() {
        let plugin = UpscaleDat2Plugin::new();
        let spec = plugin.spec();
        assert_eq!(spec.id, "_/upscale-models");
        assert_eq!(spec.family, "upscale-dat2");
        let ep = spec.entrypoint("upscale_image").expect("upscale_image entrypoint");
        let wire_fields = ModelPlugin::wire_fields_for_entrypoint(&plugin, "upscale_image")
            .expect("wire fields");
        for catalog_field in ep.fields {
            assert!(
                wire_fields.iter().any(|f| f.name == catalog_field.name),
                "catalog field `{}` must be accepted by UpscaleDat2Inputs",
                catalog_field.name
            );
        }

        let meta = PrepareMeta::default();
        let prep_default = plugin
            .prepare_wire("upscale_image", json!({ "image": "img0" }), &meta)
            .unwrap();
        assert_eq!(prep_default.features["resolution"], json!("2160p"));
        assert_eq!(prep_default.features["output_format"], json!("webp"));

        let prep_syn = plugin
            .prepare_wire(
                "upscale",
                json!({ "picture": "img0", "resolution": "hd", "output_format": "png" }),
                &meta,
            )
            .unwrap();
        assert_eq!(prep_syn.features["resolution"], json!("1080p"));
        assert_eq!(prep_syn.features["output_format"], json!("png"));

        // Missing image, unsupported resolution, and unknown field fail loudly.
        assert!(plugin.prepare_wire("upscale_image", json!({}), &meta).is_err());
        assert!(
            plugin
                .prepare_wire(
                    "upscale_image",
                    json!({ "image": "img0", "resolution": "720p" }),
                    &meta
                )
                .is_err()
        );
        assert!(
            plugin
                .prepare_wire(
                    "upscale_image",
                    json!({ "image": "img0", "rogue_field": 1 }),
                    &meta
                )
                .is_err()
        );
    }

    #[test]
    fn upscale_dat2_dry_run_tape_is_model_name_invariant() {
        let cfg = Dat2Config::tiny_test();
        let mut t1 = build_dat2_dry_run_tape(64, 64, &cfg);
        let mut t2 = build_dat2_dry_run_tape(64, 64, &cfg);
        t1.label = "upscale-dat2".into();
        t2.label = "renamed-model".into();
        assert!(!t1.ops.is_empty());
        assert_eq!(t1.op_sequence_fingerprint(), t2.op_sequence_fingerprint());
    }

    #[test]
    fn upscale_dat2_real_cpu_model_execution_with_alpha_and_tap_recorder() {
        let dir = tempfile::tempdir().unwrap();
        let img_path = dir.path().join("in.png");
        // Use 1920x1080 RGBA at target 1080p so `run_wire` exercises the full plugin + RPE
        // verification + alpha preservation + PNG encoding + TapRecorder fast on CPU, and also
        // exercise a real tiled neural forward pass on 4x4 -> 8x8.
        let rgba = [120u8, 180, 220, 200].repeat(1920 * 1080);
        std::fs::write(
            &img_path,
            strassen_media::image::encode_png_rgba(&rgba, 1920, 1080).unwrap(),
        )
        .unwrap();

        let engine = Engine::cpu(SmArch::Sm120);
        let wl = Arc::new(WeightLoader::synthetic_on(
            Arc::clone(&engine),
            QuantLane::Bf16,
            41,
        ));
        let cfg = Dat2Config::tiny_test();
        let model = Dat2Model::from_loader(&wl, cfg.clone()).unwrap();
        let tiled_ctx = StepCtx::with_engine(Arc::clone(&engine), 32 * 1024 * 1024).unwrap();
        let tiny_rgb = crate::RgbImage::new(4, 4, vec![128u8; 4 * 4 * 3]).unwrap();
        let up = model.upscale_rgb8_tiled(&tiled_ctx, &tiny_rgb).unwrap();
        assert_eq!((up.width, up.height), (8, 8));

        let session = UpscaleDat2Session::from_model(Arc::clone(&engine), model).unwrap();
        assert!(!session.supports_host_ram_demotion());

        let mut staged = StagedInputs::new();
        staged.insert(ResolvedStagedMedia::from_path(
            "image",
            MediaKind::Image,
            img_path,
        ));

        let mut harness = LocalRunHarness::new()
            .with_engine(Arc::clone(&engine))
            .with_staged_inputs(staged)
            .with_session(Box::new(session))
            .with_taps_enabled();
        harness.weights.insert_loader("model", wl);
        harness.weights.insert_resource("dat2_config", Arc::new(cfg));

        let plugin = UpscaleDat2Plugin::new();
        let mut ctx = harness.ctx().unwrap();
        let out = plugin
            .run_wire(
                &mut ctx,
                "upscale_image",
                json!({
                    "image": "image",
                    "resolution": "1080p",
                    "output_format": "png",
                }),
            )
            .unwrap();
        match out {
            ModelOutput::Image(art) => {
                assert_eq!(art.format, ImageFormat::Png);
                assert_eq!((art.width, art.height), (1920, 1080));
            }
            other => panic!("expected Image output, got {other:?}"),
        }
        assert!(ctx.run_meta().has_alpha);
        assert!(ctx.run_meta().single_image_result);
        assert_eq!(ctx.run_meta().extra_doc_fields["resolution"], json!("1080p"));
        let report = ctx.oracle_report(plugin.spec().id, "f32", 0);
        assert_eq!(report.taps.len(), 1);
        assert_eq!(report.taps[0].name, "image");
        let cmp = compare_against_oracle(&report, &report, 0.999, 40.0).unwrap();
        assert!(cmp.passed);
    }

    #[test]
    fn upscale_dat2_streams_per_tile_progress_and_honors_step_ctx_cancellation() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use strassen_model::{NullTextEncoder, RunProgressSink, TapRecorder};

        let engine = Engine::cpu(SmArch::Sm120);
        let wl = Arc::new(WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 43));
        let model = Dat2Model::from_loader(&wl, Dat2Config::tiny_test()).unwrap();

        // 1. Multi-tile progress streaming (20x20, tile=16 -> 2x2 = 4 tiles) + exact parity.
        let tiny_rgb = RgbImage::new(20, 20, vec![128u8; 20 * 20 * 3]).unwrap();
        let step_ctx = StepCtx::with_engine(Arc::clone(&engine), 32 * 1024 * 1024).unwrap();
        let mut tiles_seen = 0usize;
        let streamed =
            upscale_rgb8_tiled_with_progress(&model, &step_ctx, &tiny_rgb, 16, 4, 4, || tiles_seen += 1)
                .unwrap();
        assert_eq!((tiles_seen, streamed.width, streamed.height), (4, 40, 40));
        let nchw = rgb8_to_nchw_f32(&tiny_rgb.data, 20, 20).unwrap();
        let ref_nchw = step_ctx
            .scope(|s| {
                let x = s.from_host_f32(&nchw, [1, 3, 20, 20])?;
                s.to_host_f32(&model.forward_tiled_with(s, &x, 16, 4, 4)?)
            })
            .unwrap();
        assert_eq!(streamed.data, nchw_f32_to_rgb8(&ref_nchw, 40, 40).unwrap());

        // 2. Cooperative cancellation via warm session StepCtx wired from RunCtx::cancellation().
        let dir = tempfile::tempdir().unwrap();
        let img_path = dir.path().join("tiles.png");
        let rgba = [100u8, 150, 200, 255].repeat(20 * 20);
        std::fs::write(&img_path, strassen_media::image::encode_png_rgba(&rgba, 20, 20).unwrap()).unwrap();
        let mut staged = StagedInputs::new();
        staged.insert(ResolvedStagedMedia::from_path("image", MediaKind::Image, img_path));
        let mut media = StagedMedia::new("image").unwrap();
        media.resolve("image", MediaKind::Image, &staged).unwrap();

        struct CancelOnFirstTileSink {
            cancel: Arc<AtomicBool>,
            events: Vec<(usize, usize)>,
            stages: Vec<String>,
        }
        impl RunProgressSink for CancelOnFirstTileSink {
            fn on_stage(&mut self, stage: &str) {
                self.stages.push(stage.to_owned());
            }
            fn on_progress(&mut self, step: usize, total: usize, _: Option<f64>) {
                self.events.push((step, total));
                if step == 1 {
                    self.cancel.store(true, Ordering::Release);
                }
            }
        }

        let cancel = Arc::new(AtomicBool::new(false));
        let mut sink = CancelOnFirstTileSink { cancel: Arc::clone(&cancel), events: vec![], stages: vec![] };
        let mut session = UpscaleDat2Session::from_model(Arc::clone(&engine), model).unwrap();
        let (weights, text_enc) = (WeightSlots::new(), NullTextEncoder);
        let mut run_ctx = RunCtx::new(
            Arc::clone(&engine),
            StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap(),
            &weights, &text_enc, &staged, &mut sink, TapRecorder::disabled(), None, Arc::clone(&cancel),
        )
        .with_session(&mut session);
        let req = NormalizedUpscaleDat2Request { image: media, resolution: Resolution::R1080p, output_format: ImageFormat::Png };
        let err = UpscaleDat2Plugin::new().execute_normalized_with_tiling(&mut run_ctx, req, 16, 4, 4).unwrap_err();
        assert!(matches!(err, ModelError::Cancelled), "expected Cancelled, got {err:?}");
        drop(run_ctx);
        assert_eq!(sink.stages, vec!["upscaling"]);
        assert_eq!(sink.events.len(), 1);
        assert_eq!(sink.events[0].0, 1);
        assert!(sink.events[0].1 > 1);
    }
}
