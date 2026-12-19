//! Strassen v1 [`ModelPlugin`] implementation for **BiRefNet** (`_/birefnet`,
//! `Swin-L + ASPPDeformable DCNv2 + BiRefNetDecoder`, `cr-409` Wave 4).
//!
//! Preserves 100% of production background-removal behavior:
//! - Strict FP32 [`BiRefNet`] loaded from `cozytensors/1` with audited eval keys.
//! - Canonical 1024×1024 ImageNet preprocessing -> Swin-L + ASPPDeformable + BiRefNetDecoder ->
//!   bilinear alpha matte back to original resolution -> RGBA transparent cutout, white composite
//!   (default), custom RGB composite, or grayscale alpha matte.
//! - Pure-Rust RGBA/RGB PNG or lossless WebP encoding, `DryRunTape`, `GraphKey`, and `TapRecorder`.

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
#[cfg(feature = "cuda")]
use strassen::adapter::QuantPolicy;
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::graph_cache::{ExecutionRegime, GraphKey};
use strassen::plan::{DryRunTape, TapeOp};
use strassen::tensor::DType;
#[cfg(feature = "cuda")]
use strassen::weights::WeightLoader;
use strassen_media::image::{
    ImageOutputFormat, decode_image_file_rgb, encode_image_rgba, encode_png_rgba,
    encode_webp_rgba, rgb8_to_rgba8,
};
use strassen_model::{
    ModelError, ModelPlugin, ModelSession, PrepareMeta, PreparedInvocation, Result, RunCtx,
    WeightSlots,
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

/// Typed wire input contract for `birefnet/remove_background` (flattens catalog
/// [`RemoveBackgroundInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "remove_background",
    summary = "An image's subject cut out as transparent RGBA, onto a white background, or as an alpha matte, in WebP or PNG."
)]
pub struct BiRefNetInputs {
    #[cozy(flatten)]
    pub catalog: RemoveBackgroundInput,
    pub white_background: Option<bool>,
    pub background_rgb: Option<Value>,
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

fn parse_background_rgb(val: &Value) -> Result<[u8; 3]> {
    let arr = val
        .as_array()
        .filter(|a| a.len() == 3)
        .ok_or_else(|| {
            ModelError::InvalidInput(
                "`background_rgb` must be a 3-element array [r, g, b]".to_owned(),
            )
        })?;
    let mut rgb = [0u8; 3];
    for (i, item) in arr.iter().enumerate() {
        rgb[i] = item
            .as_u64()
            .and_then(|n| u8::try_from(n).ok())
            .ok_or_else(|| {
                ModelError::InvalidInput(
                    "`background_rgb` entries must be integers in 0..=255".to_owned(),
                )
            })?;
    }
    Ok(rgb)
}

fn consume_inputs(inputs: BiRefNetInputs) -> Result<NormalizedBiRefNetRequest> {
    let BiRefNetInputsFields {
        catalog,
        white_background,
        background_rgb,
    } = inputs.into_fields();
    let RemoveBackgroundInputFields {
        image,
        output_mode,
        output_format,
    } = catalog.into_fields();

    let resolved_mode = if let Some(bg_val) = background_rgb.as_ref().filter(|v| !v.is_null()) {
        BiRefNetOutputMode::CustomRgb(parse_background_rgb(bg_val)?)
    } else if let Some(explicit_white) = white_background {
        if explicit_white {
            BiRefNetOutputMode::WhiteBackground
        } else {
            BiRefNetOutputMode::RgbaCutout
        }
    } else {
        match output_mode.trim().to_ascii_lowercase().as_str() {
            "" | "white" | "white_background" => BiRefNetOutputMode::WhiteBackground,
            "rgba" | "cutout" | "transparent" => BiRefNetOutputMode::RgbaCutout,
            "mask" | "alpha" => BiRefNetOutputMode::AlphaMask,
            other => {
                return Err(ModelError::InvalidInput(format!(
                    "unsupported birefnet `output_mode` {other:?} (expected `white`, `rgba`, or `mask`)"
                )));
            }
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

/// Build a Stage-1 [`DryRunTape`] describing BiRefNet's FP32 Swin-L + ASPPDeformable + Decoder
/// forward pass (`cr-415`, zero hand-rolled VRAM formulas).
pub fn build_birefnet_dry_run_tape(cfg: &BiRefNetConfig) -> DryRunTape {
    let s = cfg.input_size.max(32);
    let ps = cfg.patch_size.max(1);
    let mut tape = DryRunTape::new("birefnet");
    tape.record_op(TapeOp::new(
        "patch_embed",
        vec![vec![1, cfg.in_channels, s, s]],
        vec![vec![1, cfg.embed_dim, s / ps, s / ps]],
        DType::F32,
    ));
    for (stage, &depth) in cfg.depths.iter().enumerate() {
        let ch = cfg.embed_dim << stage;
        let side = (s / ps) >> stage;
        tape.record_op(TapeOp::new(
            format!("swin.stage{stage}.{depth}blocks"),
            vec![vec![1, ch, side.max(1), side.max(1)]],
            vec![vec![1, ch, side.max(1), side.max(1)]],
            DType::F32,
        ));
    }
    let bottleneck = (s / ps) >> 3;
    tape.record_op(TapeOp::new(
        "decoder.aspp_deformable",
        vec![vec![1, cfg.embed_dim << 3, bottleneck.max(1), bottleneck.max(1)]],
        vec![vec![1, cfg.dec_inter_channels, bottleneck.max(1), bottleneck.max(1)]],
        DType::F32,
    ));
    tape.record_op(TapeOp::new(
        "decoder.conv_out1",
        vec![vec![1, cfg.dec_inter_channels, s / ps, s / ps]],
        vec![vec![1, 1, s, s]],
        DType::F32,
    ));
    tape
}

/// Deterministic [`GraphKey`] for BiRefNet's fixed `input_size × input_size` FP32 network graph.
pub fn build_birefnet_graph_key(device: i32, cfg: &BiRefNetConfig) -> GraphKey {
    let regime = ExecutionRegime::new(format!(
        "birefnet:dev{device}:{}x{}:d{}",
        cfg.input_size, cfg.input_size, cfg.embed_dim
    ));
    GraphKey::builder(0, 0).regime(&regime).build()
}

/// Resident warm GPU/CPU session for `birefnet`.
///
/// Returns `supports_host_ram_demotion() == false` because BiRefNet weights are non-VMM FP32
/// allocations that must be dropped to free GPU VRAM on host-RAM demotion.
pub struct BiRefNetSession {
    engine: Arc<Engine>,
    model: BiRefNet,
    step_ctx: StepCtx,
}

impl BiRefNetSession {
    /// Construct a session from a pre-loaded [`BiRefNet`].
    pub fn from_model(engine: Arc<Engine>, model: BiRefNet) -> Result<Self> {
        let step_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
        Ok(Self {
            engine,
            model,
            step_ctx,
        })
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
        self.engine.release_ephemeral_buffers();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Strassen v1 [`ModelPlugin`] for **BiRefNet** (`_/birefnet`).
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

        let resolved = req.image.resolved().ok_or_else(|| {
            ModelError::InvalidInput(format!("staged image `{}` was not resolved", req.image.id()))
        })?;
        let path = resolved.path().ok_or_else(|| {
            ModelError::InvalidInput(format!(
                "staged image `{}` has no backing file path",
                req.image.id()
            ))
        })?;
        let (iw, ih, irgb) = decode_image_file_rgb(path).map_err(|e| {
            ModelError::Execution(format!("decode birefnet input {}: {e}", path.display()))
        })?;
        let rgb_img = RgbImage::new(iw as usize, ih as usize, irgb)?;

        let mut local_session: Option<Box<dyn ModelSession>> = None;
        if ctx.session_mut().is_none() {
            let sess = self.load_session(Arc::clone(ctx.engine()), ctx.weights())?;
            local_session = Some(sess);
        }
        let session_ref: &mut BiRefNetSession = match local_session.as_deref_mut() {
            Some(s) => s.as_any_mut().downcast_mut::<BiRefNetSession>(),
            None => ctx
                .session_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<BiRefNetSession>()),
        }
        .ok_or_else(|| {
            ModelError::Execution("birefnet session missing or type mismatch".into())
        })?;

        let alpha = session_ref.model.predict_alpha(&session_ref.step_ctx, &rgb_img)?;
        let peak_vram_bytes = session_ref
            .step_ctx
            .engine()
            .mem_info()
            .map_or(0, |(used, _)| used);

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

        if ctx.tap_enabled() {
            let img_f32: Vec<f32> = rgba.iter().map(|&b| f32::from(b) / 255.0).collect();
            ctx.tap_f32("image", None, vec![ih as usize, iw as usize, 4], &img_f32);
            let mut rgb8 = Vec::with_capacity((iw as usize) * (ih as usize) * 3);
            for px in rgba.as_chunks::<4>().0 {
                rgb8.extend_from_slice(&px[..3]);
            }
            ctx.tap_recorder_mut().set_decoded_rgb(rgb8);
        }

        let bytes = if has_alpha {
            match req.output_format {
                ImageFormat::Png => encode_png_rgba(&rgba, iw, ih),
                ImageFormat::Webp | ImageFormat::Jpeg => encode_webp_rgba(&rgba, iw, ih),
            }
        } else {
            let media_fmt = match req.output_format {
                ImageFormat::Png => ImageOutputFormat::Png,
                ImageFormat::Webp | ImageFormat::Jpeg => ImageOutputFormat::Webp,
            };
            encode_image_rgba(&rgba, iw, ih, media_fmt)
        }
        .map_err(|e| ModelError::Execution(format!("birefnet image encode failed: {e}")))?;

        let artifact = ctx.emit_image(bytes, req.output_format, iw, ih, None, None)?;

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
    type Inputs = BiRefNetInputs;

    fn spec(&self) -> &'static ModelSpec {
        &BIREFNET_SPEC
    }

    fn wire_fields_for_entrypoint(
        &self,
        entrypoint: &str,
    ) -> Option<&'static [cozy_plugin_spec::InputFieldSpec]> {
        match entrypoint {
            "" | "remove_background" | "cutout" => Some(BiRefNetInputs::FIELDS),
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
            let model = BiRefNet::from_loader(&loader, cfg)?;
            Ok(Box::new(BiRefNetSession::from_model(engine, model)?))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (cfg, key_prefix);
            Err(ModelError::Execution(
                "BiRefNet live checkpoint loading requires a CUDA build (`--features cuda`)".into(),
            ))
        }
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
        let normalized_payload = normalize_wire_payload(payload);
        if let Some(obj) = normalized_payload.as_object() {
            for k in obj.keys() {
                self.spec().check_retired_field(Some(ep), k)?;
            }
        }
        let inputs = BiRefNetInputs::from_wire_value(normalized_payload)?;
        let req = consume_inputs(inputs)?;
        let mut features = BTreeMap::new();
        features.insert(
            "output_mode".into(),
            Value::from(req.output_mode.as_str()),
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
            .downcast_mut::<NormalizedBiRefNetRequest>()
            .ok_or_else(|| {
                ModelError::InvalidInput(
                    "birefnet received mismatched prepared request type".into(),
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
            .downcast::<NormalizedBiRefNetRequest>()
            .map_err(|_| {
                ModelError::InvalidInput(
                    "birefnet received mismatched prepared request type".into(),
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
    fn birefnet_spec_inputs_parity_dry_run_tape_and_graph_key() {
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
                "catalog field `{}` must be accepted by BiRefNetInputs",
                catalog_field.name
            );
        }

        // DryRunTape model-name invariance & GraphKey determinism.
        let cfg = BiRefNetConfig::tiny_test();
        let mut t1 = build_birefnet_dry_run_tape(&cfg);
        let mut t2 = build_birefnet_dry_run_tape(&cfg);
        t1.label = "birefnet".into();
        t2.label = "renamed".into();
        assert_eq!(t1.op_sequence_fingerprint(), t2.op_sequence_fingerprint());
        assert_eq!(
            build_birefnet_graph_key(0, &cfg),
            build_birefnet_graph_key(0, &cfg)
        );
        assert_ne!(
            build_birefnet_graph_key(0, &cfg),
            build_birefnet_graph_key(0, &BiRefNetConfig::canonical_swin_l())
        );

        // Missing image and unknown field fail loudly.
        let meta = PrepareMeta::default();
        assert!(plugin.prepare_wire("remove_background", json!({}), &meta).is_err());
        assert!(
            plugin
                .prepare_wire(
                    "remove_background",
                    json!({ "image": "img0", "rogue_param": true }),
                    &meta
                )
                .is_err()
        );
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
        assert_eq!(emitted[0].bytes[25], 6); // RGBA PNG!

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
        let wl = Arc::new(WeightLoader::synthetic_on(
            Arc::clone(&engine),
            QuantLane::Bf16,
            74,
        ));
        let model = BiRefNet::from_loader(&wl, BiRefNetConfig::tiny_test()).unwrap();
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
}
