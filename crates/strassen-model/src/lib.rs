//! Acyclic model-author execution crate for Cozy Strassen (`crates/strassen-model`).
//!
//! Architecture invariants (`cr-402`, `cr-419`, `cr-420`, `Owner decision 2026-12-22`):
//! - Strictly `#![forbid(unsafe_code)]` and `#![deny(unreachable_pub)]`.
//! - Depends ONLY on `cozy-plugin-spec`, `strassen`, `strassen-components`,
//!   `strassen-media`, `varena`, `serde`, `serde_json`, and `thiserror` — **ZERO `cozy-runtime`
//!   or model-crate dependency!**
//! - Exposes declarative [`EntrypointPackage`], [`HostAuthorSession`], [`RunCtx`],
//!   [`TextEncoderService`], and [`WeightSlots`]. Legacy `ModelPlugin` and `ModelSession` are
//!   hard-cut deleted.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

pub mod adapters;
pub mod author_host;
pub mod boundary;
pub mod ctx;
pub mod diffusion;
pub mod entrypoint_pkg;
pub mod error;
pub mod geometry;
pub mod llm_arch;
pub mod llm_entrypoint;
pub mod llm_worker;
pub mod media;
pub mod native_llm;
pub mod pdd;
pub mod prepare;
pub mod text_encoder;
pub mod video_sample;
pub mod weights;

pub use crate::adapters::{
    AdapterStackCache, ComposedCheckpointLora, LoadedComposedPddAdapters, LoadedPddOverlay,
    PDD_HEADS_KEY, PDD_SLOT, PddPlan, PeftParseOptions, assemble_lokr_factor,
    checkpoint_has_pdd_markers, decode_checkpoint_tensor_f32, decode_checkpoint_tensor_i32,
    encode_f32_safetensors, inject_exact_trigger_token, load_checkpoint_lora_component,
    load_composed_checkpoint_loras, load_composed_pdd_adapters, load_pdd_overlay_from_checkpoint,
    load_peft_lora_from_checkpoint, parse_checkpoint_peft_lora, read_pdd_plan,
    safetensors_read_i32,
};
pub use crate::author_host::{
    DEFAULT_VRAM_SAMPLING_INTERVAL_MS, HostAuthorSession, RequestVramTelemetry,
    VramHighWaterMonitor,
};
pub use crate::ctx::{
    BinaryPacketReader, BinaryPacketWriter, BoundReferenceRecord, EmittedImage, EmittedSidecar,
    EmittedVideo, InvokeMeta, LocalRunHarness, LoraLoader, NoopProgressSink, PreviewFrame,
    RecordingProgressSink, RunArtifactMeta, RunCtx, RunProgressSink, UlyssesContext, VramReliever,
};
pub use crate::diffusion::{
    FlowOutpaintDevice, ImageRefPrepPolicy, OUTPAINT_LATENT_CLAMP_FRACTION,
    PreparedImageRefRgba, PreparedImageReferences, STAGE_DECODING, STAGE_DENOISING,
    STAGE_ENCODING_PROMPT, STAGE_LOADING_TEXT_ENCODER, SupportedPolicies,
    apply_flow_outpaint_preds, apply_flow_outpaint_velocity, attach_flow_outpaint_tables,
    blend_flow_outpaint_velocity, bytes_to_vae_bf16_nchw, compute_aspect_snapped_size,
    concat_optional_tensors, decoded_host_tensor_to_rgba8, detect_component_quant_lane,
    enter_text_encode_stage, estimate_reference_tokens, finish_rgba8_webp_output, import_rope_pair,
    is_vram_oom_error, outpaint_early_clamp_steps, planar_f32_neg1_pos1_to_rgba8,
    prepare_flow_outpaint_from_device, prepare_flow_outpaint_from_host,
    prepare_image_reference_rgba, prepare_staged_image_references,
    reference_conditioned_noise_stream, reference_conditioned_seed,
    reference_conditioned_torch_cpu_noise, resize_rgb8_to_canvas, resize_rgba8_and_white_rgb8,
    resolve_image_attention_policy_for_lane, rgb_or_rgba_bytes_to_planar_bf16_neg1_pos1,
    validate_author_request_policy, validate_quant_policy, validate_text_hidden_seq,
};
pub use crate::boundary::{
    BoundaryOverrides, BoundaryWirePolicy, PreparedBoundaryState, PreparedInput, TypedInput,
    TypedPrepareCtx, decode_boundary_request, resolve_boundary_staged,
};
pub use crate::entrypoint_pkg::{
    CompanionSlotSpec, CustomSlotMountFn, EntrypointMountPlan, EntrypointPackage,
    EntrypointPrepareHints, EntrypointSlotMount, ImageDitPrepareSummary, ImageDitVaeKind,
    MountPlanFn, PrepareMeta, RegisteredPackage, ResolveRequestAdaptersFn,
    ResolvedRequestAdapters, SlotConfigExtractFn, SlotMountKind, StagedMediaRegistration,
    StagedVideoRegistration, TypedEntrypointPackage, TypedPrepareFn, WarmSessionKeySpec,
};
pub use crate::llm_arch::{
    CheckpointPromptAssetLoader, CheckpointTurnFormatter, CozytensorsConfigCtx,
    DEFAULT_VIDEO_SAMPLE_FPS, GgufConfigCtx, LLM_RUNTIME_RESOURCE_KEY,
    LlmArchRegistry, LlmArchSpec, LlmSamplingDefaults, LlmWeightKeyMap, MountedArchFacts,
    MountedLlmRuntime, ParsedLlmConfig, register_global_llm_arch, register_global_llm_archs,
    register_global_prompt_asset_loader, with_global_llm_arch_registry,
};
pub use crate::llm_entrypoint::{
    BatchCompletionSummary, DEFAULT_CAPTION_PROMPT, DEFAULT_LLM_MODEL_SLOT, DEFAULT_MAX_TOKENS,
    LlmAskRequest, LlmPromptTurnRequest, LlmResolvedPlan,
    MEDIA_MARKER, PlanMessage, PlanPart, PlanRole, TextBatchOutput, TextOutput,
    VideoSamplingParams, aggregate_finish_reason, build_llm_ask_plan, build_llm_mount_plan,
    build_llm_prompt_turn_plan, finalize_llm_hints, llm_package, opened, parse_draft_policy,
    placed, prepare_llm_ask_hints, prepare_llm_prompt_turn_hints, run_llm_batch_entrypoint,
    run_llm_plan, run_llm_text_entrypoint, stop_reason_wire, summarize_batch_completion,
    usage_wire_json, user_message, validate_llm_before_load,
};
pub use crate::llm_worker::{
    LlmWorkerJob, LlmWorkerOutcome, WorkerLlmHost, WorkerReclaimReport,
};
pub use crate::error::{ModelError, Result};
pub use crate::geometry::{
    CanvasSizeSpec, ConditionedEditFrameRgb, ConditionedEditFrameRgba, ImageCanvasSpec,
    ResolvedBaseCanvas, active_primary_edit_frame, apply_primary_edit_frame_rgb,
    author_edit_frame, patch_token_count, prepare_conditioned_edit_frame_rgb,
    prepare_conditioned_edit_frame_rgb_with_fill, prepare_conditioned_edit_frame_rgba,
    prepare_conditioned_edit_frame_rgba_with_fill, preserve_outpaint_rgb_as_rgba8,
    preserve_outpaint_rgba8,
};
pub use crate::media::{
    MultimodalRefLimits, parse_positive_canvas_pair, parse_quality_profile, parse_sha256_bytes,
    resolve_attention_policy_with_override, staged_media_digest, validate_time_range,
};
pub use crate::pdd::{
    AdalnPrunedHostTables, AdalnTableLayout, PDD_AUDIO_HEAD_PREFIX, PDD_VIDEO_HEAD_PREFIX,
    PddBlockSchedule, PddOutputHeadBank, PddOutputHeads, format_f32_hex, parse_f32_hex,
    pdd_head_plan,
};
pub use crate::prepare::{
    ImageDitGeometryPolicy, ImageDitPlanExtras, ImageDitRequestInput, ImageDitResolvedLayout,
    PlannedImageDitGeometry, ResolvedImageRef, check_retired_fields, image_dit_package,
    normalize_reference_maps, normalize_request_for_spec, plan_image_dit_geometry,
    resolve_prepared_or, resolved_ref_digests,
};
pub use crate::text_encoder::{
    ChatTemplate, NullTextEncoder, TextEncodeOutput, TextEncodeRefMedia, TextEncodeRequest,
    TextEncodeRgbImage, TextEncodeVideoClip, TextEncoderService, encode_text_bf16,
};
pub use crate::video_sample::{
    DecodedResampledVideo, DecodedTemporalWindowSlice, TemporalGatherTimings,
    TemporalSliceStitchOutput, TemporalSliceStitchPipeline, TemporalVaeControl,
    TemporalVaeDecodePacket, UlyssesRowShardPlan, VAE_GATHER_CHUNK_BYTES, build_local_row_runs,
    canonical_f32_bits, center_crop_rgb8_frames, decode_audio_file_stereo_f32,
    decode_video_file_resampled_rgb8, extract_stereo_audio_window,
    gather_and_emit_temporal_window_slices, gather_row_runs_f32, load_safetensors_5d_latents_f32,
    readback_tensor_bf16_bytes, recover_streaming_mp4_writer_on_oom, resample_frame_indices,
    resample_inline_video_rgb8, resolve_work_dir_on_request, retry_streaming_mp4_on_typed_oom,
    scatter_rank_shards_f32, send_temporal_window_slice, stitch_host_tiles,
    trim_stereo_audio_to_frames, ulysses_broadcast_f32_slices, verify_mp4_mux_summary,
};
pub use crate::weights::{
    ACTIVE_LORA_SLOTS_RESOURCE_KEY, ADAPTER_SLOTS_RESOURCE_KEY, AdapterCheckpointSlot,
    BoundWeightSlot, HOST_LATENT_MEMO_MAX_BYTES, HOST_LATENT_MEMO_MAX_ENTRIES, HostLatentMemo,
    INVOKE_UNBOUND_RESOURCE_KEY, LoadedAdapterSlot, QUANT_POLICY_RESOURCE_KEY,
    VARIANT_NAME_RESOURCE_KEY, VRAM_BUDGET_BYTES_RESOURCE_KEY, VRAM_CAP_BYTES_RESOURCE_KEY,
    WeightSlots, align_checkpoint_tensors_on_store, load_checkpoint_tokenizer,
    mount_typed_checkpoint_component, open_component_loader, prefetch_checkpoint_needs,
    serialize_component_tensors_to_safetensors,
};

#[cfg(test)]
mod tests {
    mod request_cancel;
    use std::sync::Arc;
    use std::thread;

    use cozy_plugin_spec::{
        ModelInputs as _, ModelSpec, OutputKind, PromptingSpec, RuntimeKind, entrypoint_spec,
    };
    use serde_json::json;
    use strassen::author::CheckpointWeightStore;
    use strassen::prelude::{
        Grid, HostImage, HostTensor, Image, ImageEncode, ModelInputs, PredictionKind, Request,
        Sampler, SamplerKind, SigmaSpace, entrypoint,
    };
    use strassen::{StepYieldGate, YieldWaitOutcome};

    use super::*;

    #[derive(ModelInputs)]
    #[cozy(entrypoint = "generate", summary = "Standalone dummy entrypoint test")]
    struct DummyInputs {
        prompt: String,
        #[cozy(default = 3, range(1..=8))]
        steps: u32,
        #[cozy(default = 42)]
        seed: u64,
    }

    #[entrypoint(package = "_/dummy-standalone")]
    async fn generate(req: &mut Request<'_>, input: DummyInputs) -> strassen::prelude::Result<Image> {
        let DummyInputsFields {
            prompt,
            steps,
            seed,
        } = input.into_fields();
        let x = req
            .import(HostTensor::from_f32(&[0.5; 4], [1, 4])?)
            .await?;
        let sigmas: Vec<f32> = (0..=steps)
            .map(|i| 1.0 - (i as f32) / (steps as f32))
            .collect();
        let sampler = Sampler::new(
            SamplerKind::Euler,
            Grid::Sigmas {
                sigmas,
                space: SigmaSpace::Flow,
            },
            PredictionKind::Velocity,
        )?;
        let _out = req
            .sample(x, &sampler, &(), |ops, cur, _st, ()| ops.scale(cur, 0.0))
            .await?;
        req.set_output_meta("seed", json!(seed));
        req.set_output_meta("prompt", json!(prompt));
        req.image_from_host(
            HostImage::from_rgb8(4, 4, vec![128u8; 4 * 4 * 3])?,
            &ImageEncode::png(),
        )
        .await
    }

    const DUMMY_ENTRYPOINTS: &[cozy_plugin_spec::EntrypointSpec] =
        &[entrypoint_spec::<DummyInputs>(OutputKind::Image)];

    const DUMMY_SPEC: ModelSpec = ModelSpec {
        id: "_/dummy-standalone",
        aliases: &["dummy-standalone"],
        release: "0.30.0",
        revision: 1,
        updated_at: "2026-12-22",
        title: "Dummy Standalone Entrypoint Package",
        summary: "Proves #[entrypoint] + EntrypointPackage executes with ZERO cozy-runtime dependency",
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
        prompt_guide: None,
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
        let normalized = normalize_request_for_spec(
            &DUMMY_SPEC,
            "generate",
            json!({"prompt":{"references":{"z":"first","a":"last"}}}),
        )
        .unwrap();
        let map = normalized["prompt"]["references"].as_object().unwrap();
        assert_eq!(map.keys().next().unwrap(), "a");
    }

    #[test]
    fn standalone_entrypoint_package_runs_with_yield_gate_and_raii_artifact_cleanup() {
        let pkg = EntrypointPackage {
            spec: &DUMMY_SPEC,
            companion_specs: &[],
            companion_slots: &[],
            entrypoints: &[&GENERATE_REGISTRATION],
            workload: None,
            resolve_alias: None,
            wire_fields: None,
            prepare: |_ep, payload, _meta, _staged| {
                let norm = normalize_request_for_spec(&DUMMY_SPEC, "generate", payload)?;
                Ok(EntrypointPrepareHints::new("generate", norm))
            },
            mount_plan: None,
            validate_before_load: None,
            is_excluded_adapter_slot: None,
            resolve_request_adapters: None,
        };
        let registry = pkg.build_registry().unwrap();
        let gate = StepYieldGate::new_arc();
        let handle = gate.request_yield();
        let waiter = thread::spawn(move || {
            let outcome = handle.wait_until_yielded();
            handle.release_yield();
            outcome
        });

        let mut harness = LocalRunHarness::new().with_yield_gate(Arc::clone(&gate));
        let store = Arc::new(CheckpointWeightStore::new());
        let mut host = HostAuthorSession::open_cpu(Arc::clone(&harness.engine), store).unwrap();
        let hints = pkg
            .prepare_invocation(
                "generate",
                json!({ "prompt": "a crisp mountain lake", "steps": 3, "seed": 7 }),
                &PrepareMeta::default(),
                None,
            )
            .unwrap();

        let (raw_out, _peak) = {
            let mut ctx = harness.ctx().unwrap();
            let out = host
                .run_entrypoint(
                    &mut ctx,
                    &registry,
                    "_/dummy-standalone",
                    "generate",
                    Some(GENERATE.schema_hash()),
                    &hints,
                    Default::default(),
                )
                .expect("standalone entrypoint package must execute cleanly");
            assert_eq!(ctx.emitted_images().len(), 1);
            assert_eq!(ctx.emitted_images()[0].artifact.width, 4);
            assert_eq!(ctx.run_meta().extra_doc_fields["seed"], json!(7));
            out
        };
        assert_eq!(raw_out["width"], json!(4));
        // S3: RAII ArtifactCleanupGuard removed all request-scoped artifacts on completion!
        assert!(
            host.artifact_store().lock().unwrap().snapshot_ids().is_empty(),
            "ArtifactCleanupGuard must release all request-scoped artifacts after run_entrypoint"
        );

        let yield_outcome = waiter.join().unwrap();
        assert_eq!(
            yield_outcome,
            YieldWaitOutcome::Yielded {
                step_idx: 0,
                freed_vram_bytes: 0,
            }
        );
        assert_eq!(harness.sink.progress_events.len(), 3);
        assert_eq!(
            harness
                .sink
                .progress_events
                .iter()
                .map(|(s, t, _)| (*s, *t))
                .collect::<Vec<_>>(),
            vec![(1, 3), (2, 3), (3, 3)]
        );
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
