//! Acyclic model-author execution crate for Cozy Strassen (`crates/strassen-model`).
//!
//! Architecture invariants (`cr-402`, `cr-419`, `cr-420`, Owner decisions 2026-12-18):
//! - Strictly `#![forbid(unsafe_code)]` and `#![deny(unreachable_pub)]`.
//! - Depends ONLY on `cozy-plugin-spec`, `strassen`, `strassen-components`, `strassen-media`,
//!   `serde`, `serde_json`, and `thiserror` — **ZERO `cozy-runtime` dependency!**
//! - Exposes [`ModelPlugin`], [`ErasedModelPlugin`], [`RunCtx`], [`DenoiseLoop`], fixed-VA
//!   [`SlotPool`], [`LatentRgbPreviewer`], [`TextEncoderService`], [`WeightSlots`], and the
//!   `cr-420` pre-rewrite parity oracle ([`TapRecorder`], [`OracleReport`],
//!   [`compare_against_oracle`]).

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

pub mod adapters;
pub mod author_host;
pub mod ctx;
pub mod denoise;
pub mod diffusion;
pub mod error;
pub mod geometry;
pub mod media;
pub mod native_llm;
pub mod oracle;
pub mod output;
pub mod plugin;
pub mod prepare;
pub mod preview;
pub mod session;
pub mod text_encoder;
pub mod vram;
pub mod weights;
pub use crate::adapters::{
    AdapterStackCache, ComposedCheckpointLora, decode_checkpoint_tensor_f32,
    load_checkpoint_lora_component, load_composed_checkpoint_loras, load_peft_lora_from_checkpoint,
};
pub use crate::author_host::{
    DEFAULT_VRAM_SAMPLING_INTERVAL_MS, HostAuthorSession, RequestVramTelemetry,
    VramHighWaterMonitor, mount_hf_llm_checkpoint_slot,
};
pub use crate::text_encoder::{ChatTemplate, encode_text_bf16};
pub use crate::weights::{load_checkpoint_tokenizer, open_component_loader};

pub use crate::session::{GraphSessionState, VmmDenoiseSession};
pub use crate::vram::run_vae_with_oom_retry;

pub use crate::ctx::{
    BinaryPacketReader, BinaryPacketWriter, BoundReferenceRecord, EmittedImage, EmittedSidecar,
    EmittedVideo, InvokeMeta, LocalRunHarness, LoraLoader, NoopProgressSink, RecordingProgressSink,
    RunArtifactMeta, RunCtx, RunProgressSink, UlyssesContext, VramReliever,
};
pub use crate::denoise::{
    DenoiseConfig, DenoiseLoop, DenoiseStats, DenoiseStep, DenoiseStepOutput, SlotPool,
};
pub use crate::diffusion::{
    DecodedImagePixels, DecodedRgbTapView, DitAttentionDecision, FloatTapView, ImageTaps,
    PreparedReferenceImage, ReferenceFitMode, ReferencePrepSpec, STAGE_DECODING, STAGE_DENOISING,
    STAGE_ENCODING_PROMPT, STAGE_LOADING_TEXT_ENCODER, StagedPromptEncoding, StandardDiffusionTaps,
    SupportedPolicies, TAP_DECODED_RGB, TAP_FINAL_LATENT, TAP_INIT_NOISE, TAP_PROMPT_EMBEDS,
    check_step_yield_and_cancel, compute_aspect_snapped_size, detect_component_quant_lane,
    emit_standard_diffusion_taps, encode_image_artifact, encode_prompt_pair_with_stages,
    encode_prompt_with_stages, enter_sampler_yield_scope, init_latent_noise_bf16_f32,
    init_latent_noise_f32, planar_f32_neg1_pos1_to_rgb8, planar_f32_neg1_pos1_to_rgba8,
    planar_f32_zero_one_to_rgb8, prepare_reference_image, prepare_reference_pixels,
    resolve_dit_attention_decision, resolve_dit_attention_policy,
    rgb_bytes_to_planar_f32_neg1_pos1, rgb_bytes_to_planar_f32_zero_one,
    rgb_or_rgba_bytes_to_planar_bf16_neg1_pos1, rgba_bytes_to_planar_f32_neg1_pos1,
    validate_author_request_policy, validate_quant_policy,
};
pub use crate::error::{ModelError, Result};
pub use crate::geometry::{CanvasSizeSpec, apply_primary_edit_frame_rgb};
pub use crate::media::{
    DeferredStagedMedia, collect_prompt_and_direct_refs, decode_staged_image_rgb,
};
pub use crate::oracle::{
    DEFAULT_TAP_SKETCH_LEN, OracleComparison, OracleMismatchError, OracleReport, TapDelta,
    TapRecorder, TapSample, compare_against_oracle,
};
pub use crate::output::{
    MuxedVideo, WorkDirGuard, emit_rgb8_image, emit_rgba8_image, finalize_video_output,
    mux_rgb8_mp4,
};
pub use crate::plugin::{
    CompanionSlotSpec, ErasedModelPlugin, ModelPlugin, ModelSession, PrepareMeta,
    PreparedDelegation, PreparedInvocation, StatelessSession, WarmSessionKeySpec,
};
pub use crate::prepare::{NormalizedModelPlugin, check_retired_fields, normalize_reference_maps};
pub use crate::preview::{LatentRgbPreviewer, PreviewFrame};
pub use crate::text_encoder::{
    NullTextEncoder, TextEncodeOutput, TextEncodeRefMedia, TextEncodeRequest, TextEncodeRgbImage,
    TextEncodeVideoClip, TextEncoderService,
};
pub use crate::weights::{
    ACTIVE_LORA_SLOTS_RESOURCE_KEY, ADAPTER_SLOTS_RESOURCE_KEY, AdapterCheckpointSlot,
    BoundWeightSlot, INVOKE_UNBOUND_RESOURCE_KEY, LoadedAdapterSlot, QUANT_POLICY_RESOURCE_KEY,
    VARIANT_NAME_RESOURCE_KEY, VRAM_BUDGET_BYTES_RESOURCE_KEY, VRAM_CAP_BYTES_RESOURCE_KEY,
    WeightSlots,
};

#[cfg(test)]
mod tests {
    mod request_cancel;
    use std::sync::Arc;
    use std::thread;

    use cozy_plugin_spec::{
        ImageArtifact, ImageFormat, ModelInputs, ModelOutput, ModelSpec, OutputKind, PromptingSpec,
        RuntimeKind, entrypoint_spec,
    };
    use serde_json::json;
    use strassen::diffusion::TimestepSchedule;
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

    #[test]
    fn typed_preparation_normalizes_maps_and_refuses_retired_fields() {
        let mut spec = DUMMY_SPEC;
        spec.retired_fields = &[cozy_plugin_spec::RetiredFieldSpec {
            name: "old_seed",
            reason: "use seed",
        }];
        assert!(matches!(
            check_retired_fields(&spec, "generate", &json!({"old_seed":null})),
            Err(ModelError::Schema(
                cozy_plugin_spec::SchemaError::RetiredField { .. }
            ))
        ));
        let normalized = DummyStandalonePlugin
            .normalize_request(
                "generate",
                json!({"prompt":{"references":{"z":"first","a":"last"}}}),
            )
            .unwrap();
        let map = normalized["prompt"]["references"].as_object().unwrap();
        assert_eq!(map.keys().next().unwrap(), "a");
        let mut prepared = PreparedInvocation::new("generate", 41u64);
        assert!(prepared.request_mut::<String>().is_err());
        *prepared.request_mut::<u64>().unwrap() += 1;
        assert_eq!(prepared.into_request::<u64>().unwrap(), 42);
    }

    struct DummyStandalonePlugin;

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
                .with_previewer(LatentRgbPreviewer::identity_rgb());

            // Pre-allocate the fixed-VA latent slot before entering the loop so every step
            // (including Step 0!) reuses the exact same fixed-VA slot.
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
                |_c| Ok(64 * 1024 * 1024),
                |_c| Ok(()),
                |c, slots, step| {
                    let (latent_slot, reused) = slots.allocate_or_reuse(
                        c.step_ctx(),
                        "latent",
                        &[1, 3, 4, 4],
                        DType::F32,
                    )?;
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
                    })
                },
            )?;
            assert_eq!(stats.steps_completed, steps as usize);
            assert_eq!(stats.previews_emitted, steps as usize);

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
    fn standalone_model_plugin_runs_with_zero_cozy_runtime_dependency_and_preempts_via_yield_gate()
    {
        let plugin = DummyStandalonePlugin;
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

    #[test]
    fn ulysses_context_and_binary_packet_roundtrip_bit_exact() {
        let single = UlyssesContext::single();
        assert_eq!(
            (
                single.rank(),
                single.world_size(),
                single.is_distributed(),
                single.is_rank0(),
                single.is_follower()
            ),
            (0, 1, false, true, false)
        );
        let engine = strassen::Engine::cpu(strassen::SmArch::Sm89);
        assert_eq!(
            single.broadcast_host_bytes(&engine, Some(b"ok")).unwrap(),
            b"ok"
        );

        let pg =
            strassen::engine::ProcessGroup::simulated_cpu_with_ranks(2, 1, 7, vec![2, 5]).unwrap();
        let ulysses = UlyssesContext::new(pg);
        assert_eq!(
            (
                ulysses.rank(),
                ulysses.world_size(),
                ulysses.is_distributed(),
                ulysses.is_rank0(),
                ulysses.is_follower()
            ),
            (1, 2, true, false, true)
        );
        assert_eq!(
            (
                ulysses.comm_generation(),
                ulysses.ordered_physical_ranks(),
                ulysses.nccl_version()
            ),
            (7, &[2, 5][..], None)
        );

        let mut harness = LocalRunHarness::new().with_ulysses(ulysses);
        let ctx = harness.ctx().unwrap();
        assert!(ctx.is_ulysses_follower());
        assert_eq!((ctx.ulysses_world_size(), ctx.ulysses_rank()), (2, 1));
        assert!(ctx.process_group().is_some());

        let f32s = [0.0f32, -0.0f32, 1.5f32, f32::MIN_POSITIVE];
        let f64s = [f64::INFINITY, -f64::INFINITY, std::f64::consts::PI];
        let mut w = BinaryPacketWriter::new(&json!({"tag": "stage1", "steps": 8})).unwrap();
        w.push_bytes(b"bf16-raw");
        w.push_f32_slice(&f32s);
        w.push_f64_slice(&f64s);
        let pkt = w.finish();

        let (meta, mut r): (serde_json::Value, _) = BinaryPacketReader::open(&pkt).unwrap();
        assert_eq!(meta["tag"], "stage1");
        assert_eq!(r.next_bytes().unwrap(), b"bf16-raw");
        let got_f32 = r.next_f32_vec().unwrap();
        assert_eq!(
            got_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            f32s.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        let got_f64 = r.next_f64_vec().unwrap();
        assert_eq!(
            got_f64.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            f64s.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        r.finish().unwrap();
        assert!(BinaryPacketReader::open::<serde_json::Value>(&pkt[..2]).is_err());
    }
}
