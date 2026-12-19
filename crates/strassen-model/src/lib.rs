//! Acyclic model-author execution crate for Cozy Strassen (`crates/strassen-model`).
//!
//! Architecture invariants (`cr-402`, `cr-419`, `cr-420`, Owner decisions 2026-12-18):
//! - Strictly `#![forbid(unsafe_code)]` and `#![deny(unreachable_pub)]`.
//! - Depends ONLY on `cozy-plugin-spec`, `strassen`, `strassen-media`, `serde`, `serde_json`,
//!   and `thiserror` — **ZERO `cozy-runtime` dependency!**
//! - Exposes [`ModelPlugin`], [`ErasedModelPlugin`], [`RunCtx`], [`DenoiseLoop`], fixed-VA
//!   [`SlotPool`], [`LatentRgbPreviewer`], [`TextEncoderService`], [`WeightSlots`], and the
//!   `cr-420` pre-rewrite parity oracle ([`TapRecorder`], [`OracleReport`],
//!   [`compare_against_oracle`]).

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

pub mod ctx;
pub mod denoise;
pub mod error;
pub mod oracle;
pub mod pipeline;
pub mod plugin;
pub mod preview;
pub mod session;
pub mod text_encoder;
pub mod weights;

pub use crate::ctx::{
    BoundReferenceRecord, EmittedImage, EmittedSidecar, EmittedVideo, LocalRunHarness,
    NoopProgressSink, RecordingProgressSink, RunArtifactMeta, RunCtx, RunProgressSink,
    UlyssesDriver, VramReliever,
};
pub use crate::denoise::{DenoiseConfig, DenoiseLoop, DenoiseStats, DenoiseStep, DenoiseStepOutput, SlotPool};
pub use crate::error::{ModelError, Result};
pub use crate::oracle::{
    DEFAULT_TAP_SKETCH_LEN, OracleComparison, OracleMismatchError, OracleReport, TapDelta,
    TapRecorder, TapSample, compare_against_oracle,
};
pub use crate::pipeline::{
    DecodedRgbaImage, DecodedStagedImage, FinalizedLatent, ImageBatchConfig, ImagePipelineDriver,
    ImageStepResult, NoiseKind, VideoArtifactMeta, VideoPipelineHelper, WorkDirGuard,
    bound_adapter_slots, decode_prompt_references_with_provenance, decode_staged_image_rgb,
    decode_staged_image_rgba, decode_staged_images_with_provenance, encode_image_rgba_for_format,
    is_model_oom_error, resolve_adapter_checkpoint_slots, validate_text_embed_shape,
};
pub use crate::plugin::{
    ErasedModelPlugin, ModelPlugin, ModelSession, PrepareMeta, PreparedInvocation,
    StatelessSession, WarmSessionKeySpec,
};
pub use crate::preview::{LatentRgbPreviewer, PreviewFrame};
pub use crate::session::{
    VmmPlanSuspendGuard, VmmSuspendable, WarmDitSession, next_session_instance_id,
};
pub use crate::text_encoder::{
    NullTextEncoder, TextEncodeOutput, TextEncodeRefMedia, TextEncodeRequest, TextEncodeRgbImage,
    TextEncodeVideoClip, TextEncoderService,
};
pub use crate::weights::{
    ACTIVE_LORA_SLOTS_RESOURCE_KEY, ADAPTER_SLOTS_RESOURCE_KEY, AdapterCheckpointSlot,
    BoundWeightSlot, WeightSlots,
};

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::thread;

    use cozy_plugin_spec::{
        ImageArtifact, ImageFormat, ModelInputs, ModelOutput, ModelSpec, OutputKind, PromptingSpec,
        RuntimeKind, entrypoint_spec,
    };
    use serde_json::json;
    use strassen::diffusion::TimestepSchedule;
    use strassen::graph_cache::{ExecutionRegime, GraphCache, GraphKey};
    use strassen::noise::Noise;
    use strassen::{DType, StepYieldGate, YieldWaitOutcome};

    use super::*;

    #[derive(ModelInputs)]
    #[cozy(entrypoint = "generate", summary = "Standalone dummy plugin test")]
    struct DummyInputs {
        prompt: String,
        #[cozy(default = 3, range(1..=8))]
        steps: u32,
        #[cozy(default = 42)]
        seed: u64,
    }

    struct EchoTextEncoder;

    impl TextEncoderService for EchoTextEncoder {
        fn encode(&self, req: &TextEncodeRequest) -> Result<TextEncodeOutput> {
            let token_count = req.prompt.split_whitespace().count().max(1);
            Ok(TextEncodeOutput {
                hidden_states: vec![0.25_f32; token_count * 4],
                hidden_states_bf16: None,
                shape: vec![token_count, 4],
                attention_mask: Some(vec![1u8; token_count]),
                image_pad_mask: None,
                pooled: None,
                token_count,
            })
        }
    }

    const DUMMY_ENTRYPOINTS: &[cozy_plugin_spec::EntrypointSpec] =
        &[entrypoint_spec::<DummyInputs>(OutputKind::Image)];

    const DUMMY_SPEC: ModelSpec = ModelSpec {
        id: "_/dummy-standalone",
        aliases: &["dummy-standalone"],
        release: "0.29.0",
        revision: 1,
        updated_at: "2026-12-18",
        title: "Dummy Standalone Plugin",
        summary: "Proves ModelPlugin compiles & executes with ZERO cozy-runtime dependency",
        runtime: RuntimeKind::Strassen,
        family: "dummy-standalone",
        application: "dummy:app",
        entrypoints: DUMMY_ENTRYPOINTS,
        slots: &[],
        parallel_degrees: &[1],
        canvas: None,
        prompting: PromptingSpec {
            dialect: "plain",
            edit_first: false,
            native_rewriter: None,
            supports_negative: false,
        },
        prompting_profiles: &[],
        recipes: &[],
        retired_fields: &[],
    };

    struct DummyStandalonePlugin {
        graph_cache: GraphCache<()>,
    }

    impl ModelPlugin for DummyStandalonePlugin {
        type Inputs = DummyInputs;

        fn spec(&self) -> &'static ModelSpec {
            &DUMMY_SPEC
        }

        fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput> {
            let DummyInputsFields {
                prompt,
                steps,
                seed,
            } = inputs.into_fields();

            let enc = ctx
                .text_encoder()
                .encode(&TextEncodeRequest::new(prompt.clone(), 512))?;
            assert!(enc.token_count >= 1);

            let mut noise = Noise::torch_cpu(seed);
            let init = noise.randn_f32(3 * 4 * 4);
            let schedule = TimestepSchedule::linear(steps as usize);
            let mut denoiser = DenoiseLoop::new(DenoiseConfig::default())
                .with_previewer(LatentRgbPreviewer::identity_rgb())
                .with_graph_cache(&self.graph_cache);

            // Pre-allocate the fixed-VA latent slot before entering the loop so every step
            // (including Step 0!) reuses the exact same fixed-VA slot and hits GraphCache.
            let (_initial_slot, initial_reused) = denoiser.slots_mut().allocate_or_reuse(
                ctx.step_ctx(),
                "latent",
                &[1, 3, 4, 4],
                DType::F32,
            )?;
            assert!(!initial_reused);

            let stats = denoiser.run(
                ctx,
                &schedule,
                None,
                Some(|step: &DenoiseStep| {
                    GraphKey::builder(0, 0)
                        .regime(&ExecutionRegime::new("steady"))
                        .scratch_gen(step.slot_pool_epoch)
                        .build()
                }),
                |_c| Ok(64 * 1024 * 1024),
                |_c| Ok(()),
                |c, slots, step| {
                    let (latent_slot, reused) =
                        slots.allocate_or_reuse(c.step_ctx(), "latent", &[1, 3, 4, 4], DType::F32)?;
                    assert!(reused, "SlotPool must reuse fixed-VA slot on every step");
                    let preview_tensor = c.step_ctx().from_host_f32(&init, [1, 3, 4, 4])?;
                    c.tap_f32(
                        &format!("step.{}.latent", step.step_index),
                        Some(step.step_index),
                        vec![1, 3, 4, 4],
                        &init,
                    );
                    let _ = latent_slot;
                    Ok(DenoiseStepOutput {
                        preview_latent: Some(preview_tensor),
                        executed_ops: Vec::new(),
                        observed_peak_bytes: None,
                    })
                },
            )?;
            assert_eq!(stats.steps_completed, steps as usize);
            assert_eq!(stats.previews_emitted, steps as usize);
            assert_eq!(stats.graph_captures, 1);
            assert_eq!(stats.graph_replays, (steps as usize).saturating_sub(1));

            Ok(ModelOutput::Image(ImageArtifact {
                id: "dummy-0".to_owned(),
                format: ImageFormat::Png,
                width: 4,
                height: 4,
                seed: Some(seed),
                prompt: Some(prompt),
                byte_len: 48,
                sha256: None,
            }))
        }
    }

    #[test]
    fn standalone_model_plugin_runs_with_zero_cozy_runtime_dependency_and_preempts_via_yield_gate() {
        let plugin = DummyStandalonePlugin {
            graph_cache: GraphCache::new(4),
        };
        let gate = StepYieldGate::new_arc();
        let gate_req = Arc::clone(&gate);

        // Request preemption before loop starts; worker yields between step 0 and step 1.
        let handle = gate_req.request_yield();
        let waiter = thread::spawn(move || {
            let outcome = handle.wait_until_yielded();
            handle.release_yield();
            outcome
        });

        let mut harness = LocalRunHarness::new()
            .with_text_encoder(EchoTextEncoder)
            .with_yield_gate(Arc::clone(&gate))
            .with_taps_enabled();

        let (output, report) = {
            let mut ctx = harness.ctx().unwrap();
            let out = plugin
                .run_wire(
                    &mut ctx,
                    "generate",
                    json!({ "prompt": "a crisp mountain lake", "steps": 3, "seed": 7 }),
                )
                .expect("standalone plugin must execute cleanly");
            let report = ctx.oracle_report(plugin.spec().id, "f32", 7);
            (out, report)
        };

        let yield_outcome = waiter.join().unwrap();
        assert_eq!(
            yield_outcome,
            YieldWaitOutcome::Yielded {
                step_idx: 0,
                freed_vram_bytes: 64 * 1024 * 1024,
            }
        );
        assert_eq!(harness.sink.progress_events.len(), 3);
        assert_eq!(harness.sink.previews.len(), 3);
        assert_eq!(report.taps.len(), 3);
        assert!(matches!(output, ModelOutput::Image(img) if img.seed == Some(7)));

        // Identical oracle self-check passes cleanly.
        let cmp = compare_against_oracle(&report, &report, 0.999, 40.0).unwrap();
        assert!(cmp.passed);
    }
}
