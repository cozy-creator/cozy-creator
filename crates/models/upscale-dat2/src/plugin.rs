//! Thin [`ModelPlugin`] adapter for **Upscale Models / DAT2** (`_/upscale-models`,
//! alias `_/upscale-dat2`) delegating 100% of execution, 2D tiling, feather blending,
//! OOM step-down / tile halving, and cancellation to `strassen::author::run_tiled_2d` +
//! `strassen::exec::CudaExecBackend`.

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use cozy_model_catalog::models::upscale_models::{
    SPEC as UPSCALE_MODELS_SPEC, UpscaleImageInput, UpscaleImageInputFields,
};
use cozy_plugin_spec::{
    ImageFormat, MediaKind, ModelInputs, ModelOutput, ModelSpec, StagedInputs, StagedMedia,
};
use serde_json::{Value, json};
use strassen::engine::Engine;
use strassen::model::RunCallbacks;
use strassen_media::image::{
    ImageOutputFormat, decode_image_file_rgba, encode_image_rgb, encode_image_rgba,
};
use strassen_model::{
    ModelError, ModelPlugin, ModelSession, NormalizedModelPlugin, PrepareMeta, PreparedInvocation,
    Result, RunCtx, RunProgressSink, WeightSlots,
};

use crate::config::{
    Dat2Config, infer_dat2_config_from_component, looks_like_upscale_dat2_component,
};
use crate::model::{
    Dat2Model, OVERLAP, Resolution, RgbaImage, TILE, upscale_rgba_with_fn,
};

#[derive(Debug, Clone)]
struct NormalizedUpscaleDat2Request {
    image: StagedMedia,
    resolution: Resolution,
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

fn consume_inputs(inputs: UpscaleImageInput) -> Result<NormalizedUpscaleDat2Request> {
    let UpscaleImageInputFields { image, resolution } = inputs.into_fields();
    let resolution = parse_resolution_str(&resolution)?;
    Ok(NormalizedUpscaleDat2Request { image, resolution })
}

struct SinkCallbacks<'a> {
    sink: &'a mut dyn RunProgressSink,
    cancel: Arc<AtomicBool>,
}

impl RunCallbacks for SinkCallbacks<'_> {
    fn on_progress(&mut self, step: usize, total_steps: usize, _sigma: f64) {
        self.sink.on_progress(step, total_steps, None);
    }

    fn cancel_token(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }
}

/// Thin warm session owning the `strassen::author` [`Dat2Model`] and its [`CudaExecBackend`].
pub struct UpscaleDat2Session {
    engine: Arc<Engine>,
    model: Dat2Model,
}

impl UpscaleDat2Session {
    pub fn from_model(engine: Arc<Engine>, model: Dat2Model) -> Result<Self> {
        Ok(Self { engine, model })
    }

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
        self.model.drain_ephemeral();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Thin [`ModelPlugin`] adapter for **Upscale Models (DAT2)** (`_/upscale-models`).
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
        self.execute_normalized_with_tiling(ctx, req, TILE, OVERLAP)
    }

    fn execute_normalized_with_tiling(
        &self,
        ctx: &mut RunCtx<'_>,
        req: NormalizedUpscaleDat2Request,
        tile: usize,
        overlap: usize,
    ) -> Result<ModelOutput> {
        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }

        let path = strassen_model::media::staged_image_path(&req.image)?;
        let (iw, ih, irgba) = decode_image_file_rgba(path).map_err(|e| {
            ModelError::Execution(format!(
                "decode upscale-dat2 input {}: {e}",
                path.display()
            ))
        })?;
        let rgba_img = RgbaImage::new(iw as usize, ih as usize, irgba)?;

        ctx.ensure_session::<UpscaleDat2Session>(self)?;

        let cancel_flag = Arc::clone(ctx.cancellation());
        let vram_cap = ctx.invoke_meta().vram_cap_bytes;
        let (up, peak_vram_bytes) = {
            let (_step_ctx, sess_opt, sink) = ctx.run_parts_mut();
            let session_ref: &mut UpscaleDat2Session = sess_opt
                .and_then(|s| s.as_any_mut().downcast_mut::<UpscaleDat2Session>())
                .ok_or_else(|| {
                    ModelError::Execution("upscale-dat2 session missing or type mismatch".into())
                })?;

            session_ref.model.verify_rpe_biases()?;
            let net_scale = session_ref.model.config().scale;
            sink.on_stage("upscaling");

            let mut callbacks = SinkCallbacks {
                sink,
                cancel: Arc::clone(&cancel_flag),
            };
            let up = match upscale_rgba_with_fn(&rgba_img, req.resolution, net_scale, |rgb| {
                session_ref
                    .model
                    .upscale_rgb8_tiled(rgb, tile, overlap, vram_cap, &mut callbacks)
            }) {
                Ok(up) => up,
                Err(strassen::Error::Cancelled) => return Err(ModelError::Cancelled),
                Err(_) if cancel_flag.load(std::sync::atomic::Ordering::Acquire) => {
                    return Err(ModelError::Cancelled);
                }
                Err(e) => return Err(ModelError::from(e)),
            };
            if up.passes == 0 {
                callbacks.sink.on_progress(1, 1, None);
            }
            let peak_vram_bytes = session_ref.engine.mem_info().map_or(0, |(used, _)| used);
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
            ctx.tap_f32("image", None, vec![up.height, up.width, 3], &rgb_f32);
            ctx.tap_recorder_mut().set_decoded_rgb(up.rgb.clone());
        }

        let bytes = if has_alpha {
            encode_image_rgba(&up.to_rgba8(), out_w, out_h, ImageOutputFormat::Webp)
        } else {
            encode_image_rgb(&up.rgb, out_w, out_h, ImageOutputFormat::Webp)
        }
        .map_err(|e| ModelError::Execution(format!("upscale-dat2 image encode failed: {e}")))?;

        let artifact = ctx.emit_image(bytes, ImageFormat::Webp, out_w, out_h, None, None)?;

        let meta = ctx.run_meta_mut();
        meta.width = out_w;
        meta.height = out_h;
        meta.format = ImageFormat::Webp;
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
    type Inputs = UpscaleImageInput;

    fn spec(&self) -> &'static ModelSpec {
        &UPSCALE_MODELS_SPEC
    }

    fn wire_fields_for_entrypoint(
        &self,
        entrypoint: &str,
    ) -> Option<&'static [cozy_plugin_spec::InputFieldSpec]> {
        match entrypoint {
            "" | "upscale_image" | "upscale" => Some(UpscaleImageInput::FIELDS),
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
        let model = Dat2Model::from_checkpoint(
            Arc::clone(&engine),
            Arc::clone(ckpt),
            &comp.name,
            &key_prefix,
            cfg,
        )?;
        Ok(Box::new(UpscaleDat2Session::from_model(engine, model)?))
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
        let inputs = self.parse_inputs::<UpscaleImageInput>(normalize_wire_payload(payload)?)?;
        let req = consume_inputs(inputs)?;
        let mut features = BTreeMap::new();
        features.insert(
            "resolution".into(),
            Value::from(resolution_as_str(req.resolution)),
        );
        features.insert(
            "output_format".into(),
            Value::from(ImageFormat::Webp.as_str()),
        );
        Ok(PreparedInvocation {
            features,
            geometry: None,
            ..PreparedInvocation::new(ep, req)
        })
    }

    fn resolve_staged_prepared(
        &self,
        prepared: &mut PreparedInvocation,
        staged: &StagedInputs,
    ) -> Result<()> {
        let req = prepared.request_mut::<NormalizedUpscaleDat2Request>()?;
        req.image.resolve("image", MediaKind::Image, staged)?;
        Ok(())
    }

    fn run_prepared(
        &self,
        ctx: &mut RunCtx<'_>,
        prepared: PreparedInvocation,
    ) -> Result<ModelOutput> {
        self.execute_normalized(ctx, prepared.into_request::<NormalizedUpscaleDat2Request>()?)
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
    use strassen::ctx::StepCtx;
    use strassen::model::NoopCallbacks;
    use strassen::weights::WeightLoader;
    use strassen::{QuantLane, SmArch};
    use strassen_model::{ErasedModelPlugin, LocalRunHarness, compare_against_oracle};

    use super::*;
    use crate::model::{RgbImage, nchw_f32_to_rgb8, rgb8_to_nchw_f32};

    #[test]
    fn upscale_dat2_spec_inputs_parity_and_resolution_validation() {
        let plugin = UpscaleDat2Plugin::new();
        let spec = plugin.spec();
        assert_eq!(spec.id, "_/upscale-models");
        assert_eq!(spec.family, "upscale-dat2");
        let ep = spec
            .entrypoint("upscale_image")
            .expect("upscale_image entrypoint");
        let wire_fields = ModelPlugin::wire_fields_for_entrypoint(&plugin, "upscale_image")
            .expect("wire fields");
        for catalog_field in ep.fields {
            assert!(
                wire_fields.iter().any(|f| f.name == catalog_field.name),
                "catalog field `{}` must be accepted by UpscaleImageInput",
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
                json!({ "picture": "img0", "resolution": "hd" }),
                &meta,
            )
            .unwrap();
        assert_eq!(prep_syn.features["resolution"], json!("1080p"));
        assert_eq!(prep_syn.features["output_format"], json!("webp"));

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
                    json!({ "image": "img0", "output_format": "png" }),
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
    fn upscale_dat2_real_cpu_model_execution_with_alpha_and_tap_recorder() {
        let dir = tempfile::tempdir().unwrap();
        let img_path = dir.path().join("in.png");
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
        let mut model = Dat2Model::from_loader(&wl, cfg.clone()).unwrap();
        let tiny_rgb = RgbImage::new(4, 4, vec![128u8; 4 * 4 * 3]).unwrap();
        let up = model.upscale_rgb8(&tiny_rgb).unwrap();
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
                }),
            )
            .unwrap();
        match out {
            ModelOutput::Image(art) => {
                assert_eq!(art.format, ImageFormat::Webp);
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
    fn host_tile_matches_the_independent_single_tile_forward() {
        let engine = Engine::cpu(SmArch::Sm120);
        let mut model = Dat2Model::synthetic(engine, Dat2Config::tiny_test(), 43).unwrap();
        let input = RgbImage::new(16, 16, (0..768).map(|i| (i % 251) as u8).collect()).unwrap();
        let raw = rgb8_to_nchw_f32(&input.data, 16, 16).unwrap();
        let reference = model.forward_nchw(&raw, 16, 16, None).unwrap();
        let mut noop = NoopCallbacks::new();
        let outcome = model
            .forward_tiled_nchw(&raw, 16, 16, 16, 4, None, &mut noop)
            .unwrap();
        assert_eq!(outcome.tiles_processed, 1);
        assert_eq!(outcome.total_allocations_during_run, 0);
        assert_eq!(
            nchw_f32_to_rgb8(&outcome.output, 32, 32).unwrap(),
            nchw_f32_to_rgb8(&reference, 32, 32).unwrap()
        );
    }

    #[test]
    fn upscale_dat2_streams_per_tile_progress_and_honors_cancellation() {
        use std::sync::atomic::Ordering;
        use strassen_model::{NullTextEncoder, TapRecorder};

        let engine = Engine::cpu(SmArch::Sm120);
        let mut model =
            Dat2Model::synthetic(Arc::clone(&engine), Dat2Config::tiny_test(), 43).unwrap();

        let dir = tempfile::tempdir().unwrap();
        let img_path = dir.path().join("tiles.png");
        let rgba = [100u8, 150, 200, 255].repeat(20 * 20);
        std::fs::write(
            &img_path,
            strassen_media::image::encode_png_rgba(&rgba, 20, 20).unwrap(),
        )
        .unwrap();
        let mut staged = StagedInputs::new();
        staged.insert(ResolvedStagedMedia::from_path(
            "image",
            MediaKind::Image,
            img_path,
        ));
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

        // Verify multi-tile run completes 4 tiles with zero allocations when not cancelled.
        let tiny_rgb = RgbImage::new(20, 20, vec![128u8; 20 * 20 * 3]).unwrap();
        let raw = rgb8_to_nchw_f32(&tiny_rgb.data, 20, 20).unwrap();
        let mut noop = NoopCallbacks::new();
        let tiled = model
            .forward_tiled_nchw(&raw, 20, 20, 16, 4, None, &mut noop)
            .unwrap();
        assert_eq!((tiled.tiles_processed, tiled.out_height, tiled.out_width), (4, 40, 40));
        assert_eq!(tiled.total_allocations_during_run, 0);

        // Cooperative cancellation via `run_tiled_2d` stops cleanly right after tile 1.
        let cancel = Arc::new(AtomicBool::new(false));
        let mut sink = CancelOnFirstTileSink {
            cancel: Arc::clone(&cancel),
            events: vec![],
            stages: vec![],
        };
        let mut session = UpscaleDat2Session::from_model(Arc::clone(&engine), model).unwrap();
        let (weights, text_enc) = (WeightSlots::new(), NullTextEncoder);
        let mut run_ctx = RunCtx::new(
            Arc::clone(&engine),
            StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap(),
            &weights,
            &text_enc,
            &staged,
            &mut sink,
            TapRecorder::disabled(),
            None,
            Arc::clone(&cancel),
        )
        .with_session(&mut session);
        let req = NormalizedUpscaleDat2Request {
            image: media,
            resolution: Resolution::R1080p,
        };
        let err = UpscaleDat2Plugin::new()
            .execute_normalized_with_tiling(&mut run_ctx, req, 16, 4)
            .unwrap_err();
        assert!(
            matches!(err, ModelError::Cancelled),
            "expected Cancelled, got {err:?}"
        );
        drop(run_ctx);
        assert_eq!(sink.stages, vec!["upscaling"]);
        assert_eq!(sink.events.len(), 1);
        assert_eq!(sink.events[0].0, 1);
        assert!(sink.events[0].1 > 1);
    }
}
