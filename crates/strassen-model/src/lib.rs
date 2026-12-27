//! Acyclic model-author execution crate for Cozy Strassen (`crates/strassen-model`).
//!
//! Architecture invariants (`cr-402`, `cr-419`, `cr-420`, `Owner decision 2026-12-22`):
//! - Strictly `#![forbid(unsafe_code)]` and `#![deny(unreachable_pub)]`.
//! - Depends ONLY on `cozy-plugin-spec`, `strassen`, `strassen-media`, `varena`, `serde`,
//!   `serde_json`, and `thiserror` — **ZERO `cozy-runtime`, `strassen-components`, or
//!   model-crate dependency!**
//! - Exposes declarative [`EntrypointPackage`], [`HostAuthorSession`], [`InvocationEnv`],
//!   [`ExecOutcome`], [`TextEncoderService`], and [`WeightSlots`].

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

pub mod adapters;
pub mod author_host;
pub mod boundary;
pub mod ctx;
pub mod diffusion;
pub mod entrypoint_pkg;
pub mod error;
pub mod exec_core;
pub mod geometry;
pub mod llm_arch;
pub mod llm_entrypoint;
pub mod llm_worker;
pub mod native_llm;
pub mod prepare;
pub mod staged_media;
pub mod step_checkpoint;
pub mod text_encoder;
pub mod tiled_vae;
pub mod weights;

pub use crate::adapters::{
    AdapterStackCache, ComposedCheckpointLora, LoadedComposedPddAdapters, LoadedPddOverlay,
    LoraRowTransform, PDD_HEADS_KEY, PDD_SLOT, PddPlan, PeftParseOptions, assemble_lokr_factor,
    checkpoint_has_pdd_markers, decode_checkpoint_tensor_f32, decode_checkpoint_tensor_i32,
    encode_f32_safetensors, inject_exact_trigger_token, load_checkpoint_lora_component,
    load_composed_checkpoint_loras, load_composed_pdd_adapters, load_pdd_overlay_from_checkpoint,
    load_peft_lora_from_checkpoint, load_safetensors_5d_latents_f32, parse_checkpoint_peft_lora,
    parse_checkpoint_peft_lora_with_transforms, parse_safetensors_peft_lora,
    read_checkpoint_component_alphas, read_pdd_plan, safetensors_read_i32,
    validate_lora_adapter_against_component, validate_lora_against_component,
};
pub use crate::author_host::{
    DEFAULT_VRAM_SAMPLING_INTERVAL_MS, HostAuthorSession, RequestVramTelemetry,
    VramHighWaterMonitor,
};
pub use crate::ctx::{
    BinaryPacketReader, BinaryPacketWriter, BoundReferenceRecord, EmittedImage, EmittedSidecar,
    EmittedVideo, ExecOutcome, InvocationEnv, InvokeMeta, LocalRunHarness, NoopProgressSink,
    PreviewFrame, RecordingProgressSink, RunArtifactMeta, RunProgressSink, UlyssesContext,
    VramReliever,
};
pub use crate::exec_core::{ExecHostCore, IdleReclaimReport, ResidencyAtomics};
pub use crate::diffusion::{
    FlowOutpaintDevice, ImageRefPrepPolicy, OUTPAINT_LATENT_CLAMP_FRACTION,
    PreparedImageRefRgba, PreparedImageReferences, STAGE_DECODING, STAGE_DENOISING,
    STAGE_ENCODING_PROMPT, STAGE_LOADING_TEXT_ENCODER, StagedRefLatentRank, SupportedPolicies,
    apply_flow_outpaint_preds, apply_flow_outpaint_velocity, attach_flow_outpaint_tables,
    blend_flow_outpaint_velocity, build_rgb8_spatial_guides, bytes_to_vae_bf16_nchw,
    bytes_to_vae_f16_nchw,
    canonical_f32_bits, compress_staged_ref_latents, compute_aspect_snapped_size,
    concat_optional_tensors, decoded_host_tensor_to_rgba8, detect_component_quant_lane,
    encode_image_dit_prompt, enter_text_encode_stage, estimate_reference_tokens,
    finish_rgba8_webp_output, import_rope_pair, is_vram_oom_error, log_spatial_prune_stats,
    outpaint_early_clamp_steps, planar_f32_neg1_pos1_to_rgba8,
    prepare_flow_outpaint_from_device, prepare_flow_outpaint_from_host,
    prepare_image_reference_rgba, prepare_staged_image_references, readback_tensor_bf16_bytes,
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
    EntrypointPrepareHints, EntrypointSlotMount, HeldAdapters, ImageDitPrepareSummary, MountPlanFn,
    PrepareMeta, RegisteredPackage, ResolveRequestAdaptersFn, ResolvedRequestAdapters,
    SlotConfigExtractFn, SlotMountKind, StagedMediaRegistration, StagedVideoRegistration,
    TypedEntrypointPackage, TypedPrepareFn, WarmSessionKeySpec, resolve_vae_checkpoint_component,
    slot_config_extractor, vae_slot_mount,
};
pub use crate::llm_arch::{
    CheckpointPromptAssetLoader, CheckpointTurnFormatter, CozytensorsConfigCtx,
    DEFAULT_VIDEO_SAMPLE_FPS, LLM_RUNTIME_RESOURCE_KEY, LlmArchRegistry, LlmArchSpec,
    LlmSamplingDefaults, LlmWeightKeyMap, MountedArchFacts, MountedLlmRuntime, ParsedLlmConfig,
    register_global_llm_arch, register_global_llm_archs, register_global_prompt_asset_loader,
    with_global_llm_arch_registry,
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
    Heard, LlmWorkerJob, LlmWorkerOutcome, WorkerLlmHost, WorkerReclaimReport,
};
pub use crate::error::{ModelError, Result};
pub use crate::geometry::{
    CanvasSizeSpec, ConditionedEditFrameRgb, ConditionedEditFrameRgba, ImageCanvasSpec,
    InPlaceEditSnapback, ResolvedBaseCanvas, active_primary_edit_frame,
    apply_in_place_edit_snapback_rgb8, apply_in_place_edit_snapback_rgba8,
    apply_primary_edit_frame_rgb, author_edit_frame, catalog_edit_frame, crop_rgba8_box,
    load_full_res_edit_snapback_source, maybe_apply_in_place_edit_snapback_rgb8,
    maybe_apply_in_place_edit_snapback_rgba8, patch_token_count,
    prepare_conditioned_edit_frame_rgb, prepare_conditioned_edit_frame_rgb_with_fill,
    prepare_conditioned_edit_frame_rgba, prepare_conditioned_edit_frame_rgba_with_fill,
    should_apply_in_place_edit_snapback,
};
pub use crate::staged_media::{
    decode_staged_video_rgb8, decode_video_range_resampled_rgb8, emit_mp4_video,
    parse_sha256_bytes, probe_video_resampled_frame_count, resolve_work_dir, staged_media_digest,
};
pub use crate::prepare::{
    ImageDitGeometryPolicy, ImageDitPlanExtras, ImageDitRequestInput, ImageDitResolvedLayout,
    PlannedImageDitGeometry, ResolvedImageRef, StagedImageReferenceBatch, check_retired_fields,
    image_dit_package, normalize_reference_maps, normalize_request_for_spec,
    plan_image_dit_geometry, resolve_prepared_or, resolved_ref_digests, stage_image_references,
};
pub use crate::step_checkpoint::{
    FlowOutpaintHost, StepCheckpointReader, StepCheckpointWriter, TensorDtypeCheck,
    checked_grid_area, expect_flow_outpaint_host, validate_compressed_ref_grids_and_offset,
    validate_ref_grids_tokens,
};
pub use crate::text_encoder::{
    ChatTemplate, NullTextEncoder, TextEncodeOutput, TextEncodeRefMedia, TextEncodeRequest,
    TextEncodeRgbImage, TextEncodeVideoClip, TextEncoderService, encode_text_bf16,
};
pub use crate::tiled_vae::{
    DEFAULT_GATHER_EPHEMERA_HEADROOM_BYTES, DEFAULT_RETAIN_EPHEMERA_HEADROOM_BYTES,
    DistributedMp4Sink, SpatialBlendMode, TiledVaeEncodePlan, TiledVaeOomPolicy, TiledVaePlan,
    decode_spatial_tiled_with_oom_retry, decode_tiled_distributed, decode_tiled_distributed_to_mp4,
    encode_causal_3d_tiled, feather_1d, probe_and_prepare_vram, stitch_host_tiles,
};
/// Host resource key carrying the current attempt's spool directory (`PathBuf`) for weightless
/// composable packages that stage derived inputs (`ChildCall.saved`) for child calls (`cl-1496`).
pub const SPOOL_DIR_RESOURCE_KEY: &str = "__cozy_spool_dir__";

/// Host resource key carrying the full [`cozy_plugin_spec::StagedInputs`] table for weightless
/// composable packages that resolve staged files dynamically from request descriptors (`cl-1496`).
pub const STAGED_INPUTS_RESOURCE_KEY: &str = "__cozy_staged_inputs__";
pub use crate::weights::{
    ACTIVE_LORA_SLOTS_RESOURCE_KEY, ADAPTER_SLOTS_RESOURCE_KEY, AdapterCheckpointSlot,
    BoundWeightSlot, HOST_LATENT_MEMO_MAX_BYTES, HOST_LATENT_MEMO_MAX_ENTRIES, HostLatentMemo,
    INVOKE_UNBOUND_RESOURCE_KEY, LazyResource, LoadedAdapterSlot, QUANT_POLICY_RESOURCE_KEY,
    VARIANT_NAME_RESOURCE_KEY, VRAM_BUDGET_BYTES_RESOURCE_KEY, VRAM_CAP_BYTES_RESOURCE_KEY,
    WORK_DIR_RESOURCE_KEY, WeightSlots, align_checkpoint_tensors_on_store,
    detect_outlier_qk_norm_layers, load_checkpoint_tokenizer, mount_encoded_conv3d_on_store,
    permute_5d_conv3d_cl_to_cf, prefetch_checkpoint_needs,
    serialize_component_tensors_to_safetensors, should_permute_5d_conv3d_cl_to_cf,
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
            ..PromptingSpec::NONE
        },
        prompt_guide: None,
        recipes: &[],
        retired_fields: &[],
        capabilities: cozy_plugin_spec::EntrypointCapabilities::DEFAULT,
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

        let outcome = {
            let mut env = harness.env();
            let out = host
                .run_entrypoint(
                    &mut env,
                    &registry,
                    "_/dummy-standalone",
                    "generate",
                    Some(GENERATE.schema_hash()),
                    &hints,
                    Default::default(),
                )
                .expect("standalone entrypoint package must execute cleanly");
            assert_eq!(out.emitted_images.len(), 1);
            assert_eq!(out.emitted_images[0].artifact.width, 4);
            assert_eq!(out.meta.extra_doc_fields["seed"], json!(7));
            out
        };
        assert_eq!(outcome.value["width"], json!(4));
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
        let env = harness.env();
        assert!(env.is_ulysses_follower());
        assert_eq!((env.ulysses_world_size(), env.ulysses_rank()), (2, 1));
        assert!(env.process_group().is_some());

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

    #[test]
    fn sample_streams_dual_schedules_regime_cache_frozen_stream_and_yield_window() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use strassen::prelude::{MultiStreamSampler, StreamUpdateSchedule};

        let make_shift = |shift: f32, steps: usize| -> (Vec<f32>, Vec<f32>) {
            let sigs: Vec<f32> = (0..=steps)
                .map(|i| {
                    let b = if i == steps {
                        0.0
                    } else {
                        1.0 - (i as f32) / (steps as f32)
                    };
                    (shift * b) / (1.0 + (shift - 1.0) * b)
                })
                .collect();
            let ts: Vec<f32> = sigs[..steps].iter().map(|&s| 1.0 - s).collect();
            (sigs, ts)
        };
        let (v_sigs, v_ts) = make_shift(12.0, 4);
        let (a_sigs, a_ts) = make_shift(3.0, 4);
        let v_sched = StreamUpdateSchedule::from_dataward_euler(&v_sigs, &v_ts).unwrap();
        let a_sched = StreamUpdateSchedule::from_dataward_euler(&a_sigs, &a_ts).unwrap();
        let table_rows: Vec<HostTensor> = (0..4)
            .map(|s| HostTensor::from_f32(&[(s + 1) as f32; 4], [2, 2]).unwrap())
            .collect();

        let sampler = MultiStreamSampler::new(vec![v_sched.clone(), a_sched.clone()])
            .unwrap()
            .with_tensor_table("row", table_rows)
            .unwrap()
            .with_step_regimes(vec![0, 0, 1, 1])
            .unwrap()
            .with_step_window(4, 8)
            .unwrap()
            .with_progress_stage(Some("denoising"));

        let gate = StepYieldGate::new_arc();
        let handle = gate.request_yield();
        let waiter = thread::spawn(move || {
            let outcome = handle.wait_until_yielded();
            handle.release_yield();
            outcome
        });

        let mut harness = LocalRunHarness::new().with_yield_gate(Arc::clone(&gate));
        let mut host = HostAuthorSession::open_cpu(
            Arc::clone(&harness.engine),
            Arc::new(CheckpointWeightStore::new()),
        )
        .unwrap();
        let record_count = Arc::new(AtomicUsize::new(0));
        let record_count_cb = Arc::clone(&record_count);
        let sampler_run = sampler.clone();

        let (out_v, out_a) = {
            let mut env = harness.env();
            host.run_request(&mut env, 8, move |req| {
                Box::pin(async move {
                    let v0 = req
                        .import(HostTensor::from_f32(&[1.0, 2.0, 3.0, 4.0], [2, 2])?)
                        .await?;
                    let a0 = req
                        .import(HostTensor::from_f32(&[-1.0, 0.5], [1, 2])?)
                        .await?;
                    let finals = req
                        .sample_streams(vec![v0, a0], &sampler_run, &(), |ops, xs, st, ()| {
                            record_count_cb.fetch_add(1, Ordering::Relaxed);
                            let mult = if st.regime() == 0 { 1.0_f32 } else { 2.0_f32 };
                            let v_pred = ops.scale(st.tensor("row")?, mult)?;
                            let a_pred = if st.stream_active(1) {
                                Some(ops.scale(xs[1], mult)?)
                            } else {
                                None
                            };
                            Ok(vec![Some(v_pred), a_pred])
                        })
                        .await?;
                    Ok((
                        req.readback(&finals[0]).await?.to_f32()?,
                        req.readback(&finals[1]).await?.to_f32()?,
                    ))
                })
            })
            .unwrap()
        };

        assert_eq!(record_count.load(Ordering::Relaxed), 2);
        assert_eq!(
            harness
                .sink
                .progress_events
                .iter()
                .map(|(s, t, _)| (*s, *t))
                .collect::<Vec<_>>(),
            vec![(5, 8), (6, 8), (7, 8), (8, 8)]
        );
        assert_eq!(
            waiter.join().unwrap(),
            YieldWaitOutcome::Yielded {
                step_idx: 4,
                freed_vram_bytes: 0,
            }
        );

        let mut exp_v = [1.0_f32, 2.0, 3.0, 4.0];
        let mut exp_a = [-1.0_f32, 0.5];
        for s in 0..4 {
            let mult = if s < 2 { 1.0_f32 } else { 2.0_f32 };
            let dt_v = v_sched.dt_at(s).unwrap();
            let dt_a = a_sched.dt_at(s).unwrap();
            let pred_v = ((s + 1) as f32) * mult;
            for x in &mut exp_v {
                *x += dt_v * pred_v;
            }
            for x in &mut exp_a {
                *x += dt_a * (*x * mult);
            }
        }
        assert_eq!(
            out_v.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            exp_v.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            out_a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            exp_a.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );

        let frozen_sampler = MultiStreamSampler::new(vec![
            v_sched.clone(),
            StreamUpdateSchedule::frozen(4).unwrap(),
        ])
        .unwrap()
        .with_progress_stage(None);
        let mut harness2 = LocalRunHarness::new();
        let (fv, fa) = {
            let mut env = harness2.env();
            host.run_request(&mut env, 4, move |req| {
                Box::pin(async move {
                    let v0 = req.import(HostTensor::from_f32(&[2.0, -3.0], [1, 2])?).await?;
                    let a0 = req.import(HostTensor::from_f32(&[7.5, -9.25], [1, 2])?).await?;
                    let finals = req
                        .sample_streams(vec![v0, a0], &frozen_sampler, &(), |ops, xs, st, ()| {
                            assert!(!st.stream_active(1));
                            Ok(vec![Some(ops.scale(xs[0], 0.5)?), None])
                        })
                        .await?;
                    Ok((
                        req.readback(&finals[0]).await?.to_f32()?,
                        req.readback(&finals[1]).await?.to_f32()?,
                    ))
                })
            })
            .unwrap()
        };
        assert!(harness2.sink.progress_events.is_empty());
        assert_eq!(fa, vec![7.5, -9.25]);
        let mut exp_fv = [2.0_f32, -3.0];
        for s in 0..4 {
            let dt = v_sched.dt_at(s).unwrap();
            for x in &mut exp_fv {
                *x += dt * (*x * 0.5);
            }
        }
        assert_eq!(fv, exp_fv);
    }
}
