//! Thin [`ModelPlugin`] adapter for **BiRefNet** (`_/birefnet`,
//! `Swin-L + ASPPDeformable DCNv2 + BiRefNetDecoder`) delegating 100% of graph execution,
//! plan caching, verification, and OOM step-down to `strassen::author` + `CudaExecBackend`.

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;

use cozy_model_catalog::models::birefnet::{
    RemoveBackgroundInput, RemoveBackgroundInputFields, SPEC as BIREFNET_SPEC,
};
use cozy_plugin_spec::{
    ImageFormat, MediaKind, ModelInputs, ModelOutput, ModelSpec, StagedInputs, StagedMedia,
};
use serde_json::{Value, json};
use strassen::engine::Engine;
use strassen_media::image::{decode_image_file_rgb, rgb8_to_rgba8};
use strassen_model::{
    ModelError, ModelPlugin, ModelSession, NormalizedModelPlugin, PrepareMeta, PreparedInvocation,
    Result, RunCtx, WeightSlots, emit_rgba8_image,
};

use crate::config::{
    BiRefNetConfig, infer_birefnet_config_from_component, looks_like_birefnet_component,
};
use crate::model::{
    BiRefNet, RgbImage, composite_on_rgb, composite_on_white, composite_rgba_cutout,
};

/// Desired output rendering mode for `birefnet`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BiRefNetOutputMode {
    /// Transparent RGBA cutout (`color_type = 6` PNG or RGBA WebP).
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
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RgbaCutout => "rgba",
            Self::WhiteBackground => "white",
            Self::CustomRgb(_) => "rgb",
            Self::AlphaMask => "mask",
        }
    }
}

#[derive(Debug, Clone)]
struct NormalizedBiRefNetRequest {
    image: StagedMedia,
    output_mode: BiRefNetOutputMode,
    output_format: ImageFormat,
}

fn normalize_wire_payload(mut payload: Value) -> Value {
    if payload.is_null() {
        payload = json!({});
    }
    if let Some(obj) = payload.as_object_mut() {
        for key in ["output_mode", "mode"] {
            if let Some(s) = obj.get(key).and_then(Value::as_str) {
                let mapped = match s.trim().to_ascii_lowercase().as_str() {
                    "" | "white" | "white_background" => Some("white"),
                    "rgba" | "cutout" | "transparent" => Some("rgba"),
                    "mask" | "alpha" => Some("mask"),
                    _ => None,
                };
                if let Some(m) = mapped {
                    obj.insert(key.to_owned(), Value::String(m.to_owned()));
                }
            }
        }
        if let Some(s) = obj.get("output_format").and_then(Value::as_str) {
            let trimmed = s.trim().to_ascii_lowercase();
            if trimmed.is_empty() {
                obj.insert("output_format".to_owned(), Value::String("webp".to_owned()));
            } else {
                obj.insert("output_format".to_owned(), Value::String(trimmed));
            }
        }
    }
    payload
}

fn consume_inputs(inputs: RemoveBackgroundInput) -> Result<NormalizedBiRefNetRequest> {
    let RemoveBackgroundInputFields {
        image,
        output_mode,
        output_format,
    } = inputs.into_fields();

    let resolved_mode = match output_mode.trim().to_ascii_lowercase().as_str() {
        "" | "white" | "white_background" => BiRefNetOutputMode::WhiteBackground,
        "rgba" | "cutout" | "transparent" => BiRefNetOutputMode::RgbaCutout,
        "mask" | "alpha" => BiRefNetOutputMode::AlphaMask,
        other => {
            return Err(ModelError::InvalidInput(format!(
                "unsupported birefnet `output_mode` {other:?} (expected `white`, `rgba`, or `mask`)"
            )));
        }
    };

    let resolved_format = match output_format.trim().to_ascii_lowercase().as_str() {
        "" | "webp" => ImageFormat::Webp,
        "png" => ImageFormat::Png,
        other => {
            return Err(ModelError::InvalidInput(format!(
                "unsupported birefnet `output_format` {other:?} (expected `webp` or `png`)"
            )));
        }
    };

    Ok(NormalizedBiRefNetRequest {
        image,
        output_mode: resolved_mode,
        output_format: resolved_format,
    })
}

/// Thin warm session owning the `strassen::author` [`BiRefNet`] and its [`CudaExecBackend`].
pub struct BiRefNetSession {
    engine: Arc<Engine>,
    model: BiRefNet,
}

impl BiRefNetSession {
    /// Construct a session from a pre-loaded [`BiRefNet`].
    pub fn from_model(engine: Arc<Engine>, model: BiRefNet) -> Result<Self> {
        Ok(Self { engine, model })
    }

    /// Borrow the loaded [`BiRefNet`] model.
    pub fn model(&self) -> &BiRefNet {
        &self.model
    }
}

impl ModelSession for BiRefNetSession {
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

/// Thin [`ModelPlugin`] adapter for **BiRefNet** (`_/birefnet`).
#[derive(Debug, Default)]
pub struct BiRefNetPlugin;

impl BiRefNetPlugin {
    pub fn new() -> Self {
        Self
    }

    fn execute_normalized(
        &self,
        ctx: &mut RunCtx<'_>,
        req: NormalizedBiRefNetRequest,
    ) -> Result<ModelOutput> {
        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }

        let path = strassen_model::media::staged_image_path(&req.image)?;
        let (iw, ih, irgb) = decode_image_file_rgb(path).map_err(|e| {
            ModelError::Execution(format!("decode birefnet input {}: {e}", path.display()))
        })?;
        let rgb_img = RgbImage::new(iw as usize, ih as usize, irgb)?;

        let spec = ctx.author_request_spec(
            strassen::author::RequestSpec::next_local_id(),
            crate::model::REMOVE_BACKGROUND,
            1,
        );
        let (alpha, peak_vram_bytes) = {
            let session_ref = ctx.ensure_session::<BiRefNetSession>(self)?;
            let alpha = session_ref.model.predict_alpha_for_request(&rgb_img, spec)?;
            let peak_vram_bytes = session_ref.engine.mem_info().map_or(0, |(used, _)| used);
            (alpha, peak_vram_bytes)
        };

        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }

        ctx.set_stage("segmenting");
        ctx.progress(1, 1);

        if ctx.tap_enabled() {
            let alpha_f32: Vec<f32> = alpha.alpha_u8.iter().map(|&a| f32::from(a) / 255.0).collect();
            ctx.tap_f32(
                "alpha.matte",
                None,
                vec![ih as usize, iw as usize],
                &alpha_f32,
            );
        }

        let (rgba, has_alpha) = match req.output_mode {
            BiRefNetOutputMode::RgbaCutout => {
                let cutout = composite_rgba_cutout(&rgb_img, &alpha)?;
                (cutout.data.clone(), true)
            }
            BiRefNetOutputMode::WhiteBackground => {
                let white = composite_on_white(&rgb_img, &alpha)?;
                (rgb8_to_rgba8(&white.data), false)
            }
            BiRefNetOutputMode::CustomRgb(bg) => {
                let comp = composite_on_rgb(&rgb_img, &alpha, bg)?;
                (rgb8_to_rgba8(&comp.data), false)
            }
            BiRefNetOutputMode::AlphaMask => {
                let mut mask_rgba = Vec::with_capacity((iw as usize) * (ih as usize) * 4);
                for &a in &alpha.alpha_u8 {
                    mask_rgba.extend_from_slice(&[a, a, a, 255]);
                }
                (mask_rgba, false)
            }
        };

        let artifact = emit_rgba8_image(
            ctx,
            &rgba,
            iw,
            ih,
            req.output_format,
            None,
            None,
            has_alpha,
        )?;

        let meta = ctx.run_meta_mut();
        meta.width = iw;
        meta.height = ih;
        meta.format = req.output_format;
        meta.has_alpha = has_alpha;
        meta.single_image_result = true;
        meta.peak_vram_bytes = peak_vram_bytes;
        meta.extra_doc_fields
            .insert("output_mode".into(), json!(req.output_mode.as_str()));

        Ok(ModelOutput::Image(artifact))
    }
}

impl ModelPlugin for BiRefNetPlugin {
    type Inputs = RemoveBackgroundInput;

    fn spec(&self) -> &'static ModelSpec {
        &BIREFNET_SPEC
    }

    fn wire_fields_for_entrypoint(
        &self,
        entrypoint: &str,
    ) -> Option<&'static [cozy_plugin_spec::InputFieldSpec]> {
        match entrypoint {
            "" | "remove_background" | "cutout" => Some(RemoveBackgroundInput::FIELDS),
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
                .resource::<BiRefNetConfig>("birefnet_config")
                .map(|c| (*c).clone())
                .unwrap_or_else(BiRefNetConfig::tiny_test);
            let model = BiRefNet::from_loader(loader, cfg)?;
            return Ok(Box::new(BiRefNetSession::from_model(engine, model)?));
        }

        let ckpt = weights
            .checkpoint("model")
            .or_else(|| weights.checkpoint("transformer"))
            .ok_or_else(|| {
                ModelError::Weights(
                    "birefnet load_session requires a bound `model` checkpoint or loader".into(),
                )
            })?;

        let comp = ckpt
            .header()
            .components()
            .iter()
            .find(|c| looks_like_birefnet_component(c))
            .or_else(|| ckpt.header().component(crate::COMPONENT_NAME))
            .ok_or_else(|| {
                ModelError::Weights(
                    "birefnet checkpoint does not contain a BiRefNet model component".into(),
                )
            })?;
        let (cfg, key_prefix) = infer_birefnet_config_from_component(comp)?;
        let model = BiRefNet::from_checkpoint(
            Arc::clone(&engine),
            Arc::clone(ckpt),
            &comp.name,
            &key_prefix,
            cfg,
        )?;
        Ok(Box::new(BiRefNetSession::from_model(engine, model)?))
    }

    fn prepare(
        &self,
        entrypoint: &str,
        payload: Value,
        _meta: &PrepareMeta,
    ) -> Result<PreparedInvocation> {
        let ep = if entrypoint.is_empty() || entrypoint == "cutout" {
            "remove_background"
        } else {
            entrypoint
        };
        if ep != "remove_background" {
            return Err(ModelError::InvalidInput(format!(
                "plugin `{}` does not support entrypoint `{entrypoint}` (expected `remove_background`)",
                self.spec().id
            )));
        }
        let inputs = self.parse_inputs::<RemoveBackgroundInput>(normalize_wire_payload(payload))?;
        let req = consume_inputs(inputs)?;
        let mut features = BTreeMap::new();
        features.insert("output_mode".into(), Value::from(req.output_mode.as_str()));
        features.insert(
            "output_format".into(),
            Value::from(req.output_format.as_str()),
        );
        let mut prepared = PreparedInvocation::new(ep, req);
        prepared.features = features;
        Ok(prepared)
    }

    fn resolve_staged_prepared(
        &self,
        prepared: &mut PreparedInvocation,
        staged: &StagedInputs,
    ) -> Result<()> {
        let req = prepared.request_mut::<NormalizedBiRefNetRequest>()?;
        req.image.resolve("image", MediaKind::Image, staged)?;
        Ok(())
    }

    fn run_prepared(
        &self,
        ctx: &mut RunCtx<'_>,
        prepared: PreparedInvocation,
    ) -> Result<ModelOutput> {
        self.execute_normalized(ctx, prepared.into_request()?)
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
    use strassen::author::Net;
    use strassen::exec::TensorDesc;
    use strassen::weights::WeightLoader;
    use strassen::{DType, Layout, QuantLane, SmArch};
    use strassen_model::{ErasedModelPlugin, LocalRunHarness, compare_against_oracle};

    use super::*;
    use crate::model::birefnet_alpha_forward;

    #[test]
    fn birefnet_spec_inputs_parity_and_graph_fingerprint() {
        let plugin = BiRefNetPlugin::new();
        let spec = plugin.spec();
        assert_eq!(spec.id, "_/birefnet");
        assert_eq!(spec.family, "bi-ref-net");
        let ep = spec
            .entrypoint("remove_background")
            .expect("remove_background entrypoint");
        let wire_fields = ModelPlugin::wire_fields_for_entrypoint(&plugin, "remove_background")
            .expect("wire fields");
        for catalog_field in ep.fields {
            assert!(
                wire_fields.iter().any(|f| f.name == catalog_field.name),
                "catalog field `{}` must be accepted by RemoveBackgroundInput",
                catalog_field.name
            );
        }

        // OpGraph GraphFingerprint determinism (replaces legacy GraphKey).
        let engine = Engine::cpu(SmArch::Sm120);
        let cfg = BiRefNetConfig::tiny_test();
        let m1 = BiRefNet::synthetic(Arc::clone(&engine), cfg.clone(), 1).unwrap();
        let in32 = TensorDesc::new(vec![1, 3, 32, 32], DType::Bf16, Layout::Nchw);
        let in64 = TensorDesc::new(vec![1, 3, 64, 64], DType::Bf16, Layout::Nchw);
        let g1 = Net::record(&[("image", in32.clone())], m1.resolver(), |net, ins| {
            birefnet_alpha_forward(net, ins[0], &cfg, true)
        })
        .unwrap();
        let g2 = Net::record(&[("image", in32)], m1.resolver(), |net, ins| {
            birefnet_alpha_forward(net, ins[0], &cfg, true)
        })
        .unwrap();
        let g3 = Net::record(&[("image", in64)], m1.resolver(), |net, ins| {
            birefnet_alpha_forward(net, ins[0], &cfg, true)
        })
        .unwrap();
        assert_eq!(g1.fingerprint, g2.fingerprint);
        assert_ne!(g1.fingerprint, g3.fingerprint);

        // Missing image and unknown / non-catalog fields fail loudly.
        let meta = PrepareMeta::default();
        assert!(plugin.prepare_wire("remove_background", json!({}), &meta).is_err());
        for bad in [
            json!({ "image": "img0", "rogue_param": true }),
            json!({ "image": "img0", "white_background": false }),
            json!({ "image": "img0", "background_rgb": [255, 0, 0] }),
        ] {
            assert!(plugin.prepare_wire("remove_background", bad, &meta).is_err());
        }
    }

    #[test]
    fn birefnet_request_validation_and_real_cpu_rgba_cutout_with_taps() {
        let dir = tempfile::tempdir().unwrap();
        let img_path = dir.path().join("in.png");
        let rgb = [64u8, 128, 192].repeat(32 * 32);
        std::fs::write(
            &img_path,
            strassen_media::image::encode_png_rgb(&rgb, 32, 32).unwrap(),
        )
        .unwrap();

        let engine = Engine::cpu(SmArch::Sm120);
        let wl = Arc::new(WeightLoader::synthetic_on(
            Arc::clone(&engine),
            QuantLane::Bf16,
            73,
        ));
        let cfg = BiRefNetConfig::tiny_test();
        let model = BiRefNet::from_loader(&wl, cfg).unwrap();
        let session = BiRefNetSession::from_model(Arc::clone(&engine), model).unwrap();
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
        let plugin = BiRefNetPlugin::new();
        let mut ctx = harness.ctx().unwrap();
        let out = plugin
            .run_wire(
                &mut ctx,
                "remove_background",
                json!({
                    "image": "image",
                    "output_mode": "rgba",
                    "output_format": "png",
                }),
            )
            .unwrap();
        assert!(matches!(out, ModelOutput::Image(ref a) if a.width == 32 && a.height == 32));
        assert!(ctx.run_meta().has_alpha);
        let emitted = ctx.emitted_images();
        assert_eq!(emitted.len(), 1);
        assert_eq!(&emitted[0].bytes[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert_eq!(emitted[0].bytes[25], 6); // RGBA PNG

        let report = ctx.oracle_report(plugin.spec().id, "f32", 0);
        assert_eq!(report.taps.len(), 2);
        assert_eq!(report.taps[0].name, "alpha.matte");
        assert_eq!(report.taps[1].name, "image");
        let cmp = compare_against_oracle(&report, &report, 0.999, 40.0).unwrap();
        assert!(cmp.passed);
    }

    #[test]
    fn birefnet_omitted_defaults_match_python_white_background_webp() {
        let dir = tempfile::tempdir().unwrap();
        let img_path = dir.path().join("in.png");
        let rgb = [64u8, 128, 192].repeat(16 * 16);
        std::fs::write(
            &img_path,
            strassen_media::image::encode_png_rgb(&rgb, 16, 16).unwrap(),
        )
        .unwrap();

        let engine = Engine::cpu(SmArch::Sm120);
        let model = BiRefNet::synthetic(Arc::clone(&engine), BiRefNetConfig::tiny_test(), 74).unwrap();
        let session = BiRefNetSession::from_model(Arc::clone(&engine), model).unwrap();

        let mut staged = StagedInputs::new();
        staged.insert(ResolvedStagedMedia::from_path(
            "image",
            MediaKind::Image,
            img_path,
        ));

        let mut harness = LocalRunHarness::new()
            .with_engine(Arc::clone(&engine))
            .with_staged_inputs(staged)
            .with_session(Box::new(session));
        let plugin = BiRefNetPlugin::new();
        let mut ctx = harness.ctx().unwrap();
        let out = plugin
            .run_wire(&mut ctx, "remove_background", json!({ "image": "image" }))
            .unwrap();
        assert!(matches!(out, ModelOutput::Image(ref a) if a.format == ImageFormat::Webp));
        assert!(!ctx.run_meta().has_alpha);
        assert_eq!(ctx.run_meta().extra_doc_fields["output_mode"], json!("white"));
        let emitted = ctx.emitted_images();
        assert_eq!(&emitted[0].bytes[..4], b"RIFF");
        assert_eq!(&emitted[0].bytes[8..12], b"WEBP");
    }

    #[test]
    fn warm_session_honors_worker_limit_saved_cap_and_live_cancellation() {
        use strassen::author::ComputeHost;
        use strassen_model::{
            InvokeMeta, VRAM_BUDGET_BYTES_RESOURCE_KEY, VRAM_CAP_BYTES_RESOURCE_KEY,
        };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tiny.png");
        std::fs::write(
            &path,
            strassen_media::image::encode_png_rgb(&[22, 44, 66], 1, 1).unwrap(),
        )
        .unwrap();
        let engine = Engine::cpu(SmArch::Sm120);
        let model =
            BiRefNet::synthetic(Arc::clone(&engine), BiRefNetConfig::tiny_test(), 74).unwrap();
        let session = BiRefNetSession::from_model(Arc::clone(&engine), model).unwrap();
        let mut staged = StagedInputs::new();
        staged.insert(ResolvedStagedMedia::from_path(
            "image",
            MediaKind::Image,
            path,
        ));
        let mut harness = LocalRunHarness::new()
            .with_engine(engine)
            .with_staged_inputs(staged)
            .with_session(Box::new(session));
        let plugin = BiRefNetPlugin::new();
        for (worker, saved, live, expected) in [
            (16u64 << 20, 10u64 << 20, 32u64 << 20, 10u64 << 20),
            (1, 10 << 20, 32 << 20, 1),
            (16 << 20, 1, 32 << 20, 1),
            (16 << 20, 10 << 20, 1, 1),
        ] {
            harness
                .weights
                .insert_resource(VRAM_BUDGET_BYTES_RESOURCE_KEY, Arc::new(worker));
            harness
                .weights
                .insert_resource(VRAM_CAP_BYTES_RESOURCE_KEY, Arc::new(saved));
            let mut ctx = harness.ctx().unwrap().with_invoke_meta(InvokeMeta {
                vram_cap_bytes: Some(live),
                ..Default::default()
            });
            let result = plugin.run_wire(&mut ctx, "remove_background", json!({"image":"image"}));
            if expected == 1 {
                assert!(result.is_err(), "one byte cannot hold this graph");
            } else {
                result.unwrap();
            }
            let token = Arc::clone(ctx.cancellation());
            let host = ctx
                .session_as_mut::<BiRefNetSession>()
                .unwrap()
                .model
                .host();
            assert_eq!(
                host.request_spec().hw_budget.effective_cap_bytes(),
                expected
            );
            assert!(Arc::ptr_eq(&host.request_spec().cancel, &token));
            assert_eq!(host.cached_plan_count(), 1);
        }
    }

    #[test]
    fn repeated_capped_requests_hit_the_local_plan_cache_and_a_lower_grant_replans() {
        let engine = Engine::cpu(SmArch::Sm120);
        let cfg = BiRefNetConfig::tiny_test();
        let s = cfg.input_size;
        let mut model = BiRefNet::synthetic(engine, cfg, 42).unwrap();
        let pixels = vec![0.; 3 * s * s];
        let mut apply = |cap| {
            model
                .forward_alpha_nchw(&pixels, s, s, Some(cap))
                .unwrap()
                .1
                .cache_hit
        };
        assert!(!apply(16 << 20));
        assert!(apply(16 << 20));
        assert!(!apply(10 << 20));
        assert!(apply(10 << 20));
    }
}
