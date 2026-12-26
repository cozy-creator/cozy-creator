//! Ergonomic `D19` thin-model authoring platform (`strassen::author`).
//!
//! Enables model crates to collapse from thousands of lines of duplicated runner, tiling,
//! weight-inventory, and memory-planning boilerplate down to ~400–800 LOC of pure math:
//! - [`net`]: Scoped PyTorch-familiar [`Net`] & [`Value`] recorder over [`crate::exec::GraphBuilder`]
//!   with named weight derivation, eager shape validation, explicit D17 composites, state
//!   versioning, and multi-slot composition (`net.slot("control")?`).
//! - [`pipeline`]: Single-machine-first [`Request`] / [`ComputeHost`] (`compute` + async `spawn`) seam.
//! - [`child`]: Typed [`Operation`], downward [`CancelToken`], nonblocking [`ChildDispatcher`],
//!   [`Child`], [`Children`], and [`PermitReleaseGuard`].
//! - [`tile`]: Declarative ND [`TilePlan`] policies, windows, and accumulation.
//!
//! Strictly `#![forbid(unsafe_code)]`, zero `cozy-runtime` / `varena` / `cuda_ffi` exposure.

#![forbid(unsafe_code)]

pub mod callbacks;
pub mod child;
pub mod contract;
pub mod facade;
pub mod gguf;
pub mod host_net;
pub mod host_tensor;
mod json_schema;
pub mod kv_cache;
pub mod llm;
pub mod media;
pub mod multi_stream;
pub mod needs;
pub mod net;
pub mod noise;
pub mod ops;
pub mod pending;
pub mod pipeline;
pub mod registry;
pub mod rope;
pub mod sampler;
pub(crate) mod saved_chats;
pub mod session;
pub mod text;
pub mod tile;
mod tool_calls;
pub mod weights;

pub use crate::exec::graph::{FfnAct, GateMode, Moe, MoeKeys, NormKind, Router, RouterScore, WeightEncoding};
pub use callbacks::{NoopCallbacks, RunCallbacks};
pub use child::{
    CancelToken, Child, ChildByteGrant, ChildCompleter, ChildDispatcher, ChildEvent, ChildEvents,
    ChildFuture, ChildGrantBytes, ChildRawOutcome, ChildWaitPermit, Children, NextChildEvent,
    NextCompleted, Operation, PendingChild, PermitReleaseGuard, SharedChildWaitPermit,
    spawn_via_dispatcher,
};
pub use contract::{
    ContractBuilder, ContractWeight, FitMismatch, FitReport, WEIGHT_CONTRACT_SCHEMA_VERSION,
    WeightContract, check_header_fit, check_lora_fit, default_quantizable,
    derive_weight_contract_from_graphs,
};
pub use gguf::{GgufMetadata, GgufMountOptions, GgufValue};
pub use host_net::HostNet;
pub use host_tensor::{
    HostTensor, checked_max_abs_diff_f32, checked_max_abs_diff_tensors, decode_graph_outputs,
    validate_graph_inputs, validate_graph_inputs_map,
};
pub use kv_cache::{
    KvCache, KvCacheConfig, KvCacheNeeds, KvCacheStats, KvLayerInfo, KvResidencyPolicy, KvScaleGranularity,
    KvStorageDType, KvTier,
};
pub use llm::{
    Cache, CallFormFn, Chat, ChatDialectSpec, ChatRenderFn, DeltaNet, DetokenizeOpts, Draft,
    DraftFn, DraftMode, DraftPolicy, ForwardFn, GenerateOptions, Generated, Generating,
    GeneratingFuture, Grammar, HostTableCtx, HostTableGatherFn, HostTableSpec, InPlaceCursor, Kv,
    KvRows, KvView, LlmRuntimeStats, Lm, LmOut, Media, MediaAttention, MediaFn, MediaInfo,
    MediaKind, MediaLayout, MediaLayoutFn, MediaModel, MediaPiece, MediaPositions,
    MediaPositionsFn, MediaRows, MediaSpan, MediaTransform, Part, PatchGrid, Patches, Penalties,
    Pos, PromptBuilder, Reasoning, Room, RoundCostFn, Sampling, Session, SlotFacts, SourceRange, StopReason, Stream,
    TextDelta, ThinkingCutoffFn, Tokens, Toks, Turn, Usage, UserPart, configured_max_context_len,
};
pub use media::{
    AlphaMode, Artifact, ArtifactKind, ArtifactRef, ArtifactStore, Audio, AudioSpec, Bounded,
    CallId, Canvas, EncodedVideoOutput, Enhance, ErrorInfo, HostImage, HostMedia, HostPixelFormat,
    Image, ImageChannels, ImageCodec, ImageEncode, Images, Mask, Outcome, PixelRange, PixelSpec,
    Prompt, RationalFps, SidecarArtifactSpec, StagedVideo, TensorArtifact, TensorSpace, Text, UnpackedVideo, Video, VideoInfo,
    VideoReader, VideoSpec, VideoWriter,
};
pub use multi_stream::{MAX_MULTI_STREAM_COUNT, MultiStreamSampler, StreamUpdateSchedule};
pub use needs::{
    AdapterRef, AdapterSet, AdapterUse, Loras, Needs, RoleNeed, SlotConfig, TokenizeOpts,
};
pub use net::{
    AuthorError, AuthorResult, BiasMode, Index, MemoryWeightResolver, Net, State, Value,
    WeightMeta, WeightResolver, WeightSlot,
};
pub use noise::{NoiseKey, NoiseSpec, NoiseStream, Rng};
pub use ops::{
    Approx, Attn, Bias, Buckets, Causal, Mod, Norm, NormWeight, Ops, Rows, SegKind, Seq, SeqLayout,
    SeqSegSpec, TimeEmbed, TimeEmbedOrder,
};
pub use pending::{Pending, PendingCompleter, PendingFuture};
pub use facade::{
    AttentionPolicyRequest, Distributed, DistributedPlan, DistributedRun, LeaderPrep, MemoryPhase,
    MemorySnapshot, PREPARED_STATE_RESOURCE_KEY, Request, Reusable, SampleOutcome, YieldCheck,
};
pub use pipeline::compile_plan_for;
pub use pipeline::{
    ComputeHost, ComputeOutcome, LocalComputeHost, OperationId, RequestSpec, decode_f32_slice,
    encode_f32_slice,
};
pub use registry::{
    DispatchToken, EntrypointDecodeFn, EntrypointInvokeFn, EntrypointInvokeTypedFn,
    EntrypointNeedsFn, EntrypointResolveStagedFn, MediaRoleSpec, OperationDescriptor,
    OperationOutputKind, OperationRegistration, OperationRegistry, WireSchema,
};
pub use rope::{NdRope, NdRopeTables, NtkByParts, RopeAxisSpec, RopeLayout};
pub use sampler::{
    ApgState, Branches, Dpm2mState, Grid, Guidance, Guided, Interval, Prediction, PredictionKind,
    Preds, Sampler, SamplerKind, SigmaSpace, Step, StepInfo, Truncation, UniPcState,
    apply_guidance_f32, cfg_zero_star_scale_f32, flow_match_shifted, karras_sigmas, log_snr,
    step_dpm_2m_f32, step_euler_f32, step_heun_f32, step_unipc_f32,
};
pub use saved_chats::{drop_saved_chats, forget_saved_chats, saved_chats_bytes};
pub use session::{
    AuthorSession, CompiledForward, ExecReceipt, TargetInfo, WeightInvalidationSummary,
};
pub use tool_calls::{CallForm, Function, ToolChoice, Tools};
pub use text::{
    Encoded, EncodedHostOutput, ImageSpan, LayerPack, Overflow, SpecialTokens, Tap, Taps, Template,
    TextEncode, TextEncoderRole, TextMeta, TokenKind,
};
pub use tile::{Blend, Region, Tile, TilePlan, TilePolicy, Window};
pub use weights::{
    AdapterOverlay, CheckpointMount, CheckpointWeightStore, EncodedWeightMeta, EncodedWeightPart,
    ProbeWeightResolver, SafetensorsMountOptions, WeightKeyFilterFn, WeightKeyMapFn,
    apply_adapter_overlay_bytes, derive_manifest_from_graph, derive_manifest_from_graphs,
    hf_llm_key_parts, hf_llm_to_gguf_key, is_lm_head_key,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::check::verify_schedule;
    use crate::exec::cuda_backend::LiveExecBackend;
    use crate::exec::executor::ExecBackend;
    use crate::exec::graph::{DType, TensorDesc, WeightEncoding};
    use crate::exec::planner::{HardwareBudget, compile_plan_ladder};
    use crate::kernels::SmArch;
    use crate::engine::Engine;

    const MIB: u64 = 1024 * 1024;

    fn deterministic_weights(seed: usize, len: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let x = ((seed * 131 + i * 37 + 17) % 97) as f32 - 48.0;
                x * scale
            })
            .collect()
    }

    fn register_f32_weight(
        resolver: &mut MemoryWeightResolver,
        backend: &mut LiveExecBackend,
        slot: &str,
        key: &str,
        shape: &[usize],
        values: &[f32],
    ) {
        resolver.insert_f32(slot, key, shape).unwrap();
        backend.insert_weight_f32(slot, key, values);
    }

    fn eager_silu(x: &[f32]) -> Vec<f32> {
        x.iter().map(|&v| v / (1.0_f32 + (-v).exp())).collect()
    }

    fn eager_add(a: &[f32], b: &[f32]) -> Vec<f32> {
        a.iter().zip(b.iter()).map(|(&x, &y)| x + y).collect()
    }

    fn eager_linear(
        x: &[f32],
        w: &[f32],
        bias: Option<&[f32]>,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0_f32; rows * out_f];
        for r in 0..rows {
            for c in 0..out_f {
                let mut acc = bias.map_or(0.0, |b| b[c]);
                for k in 0..in_f {
                    acc += x[r * in_f + k] * w[c * in_f + k];
                }
                out[r * out_f + c] = acc;
            }
        }
        out
    }

    // ========================================================================
    // PROOF TEST 3: `InlineControlNetPlusUnet` — two separate `forward()`s
    // composed inside ONE `Net::record`, one shared `ArenaLayout`, + `Request` seam!
    // ========================================================================

    fn control_forward<'p>(net: &Net<'p>, cond: Value<'p>) -> AuthorResult<Vec<Value<'p>>> {
        let s0 = net.silu(net.linear_bias("enc0", cond, 8)?)?;
        let s1 = net.silu(net.linear_bias("enc1", s0, 8)?)?;
        Ok(vec![s0, s1])
    }

    fn unet_forward<'p>(
        net: &Net<'p>,
        x: Value<'p>,
        control_skips: &[Value<'p>],
    ) -> AuthorResult<Value<'p>> {
        let h0 = net.linear_bias("down0", x, 8)?;
        let h1 = net.add(h0, control_skips[0])?;
        let h2 = net.silu(net.linear_bias("mid", h1, 8)?)?;
        let h3 = net.add(h2, control_skips[1])?;
        net.linear_bias("up0", h3, 8)
    }

    #[test]
    fn test_3_inline_controlnet_plus_unet_shared_arena_and_request_seam() {
        let mut resolver = MemoryWeightResolver::new().with_strict_slots(true);
        let mut backend = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));

        let c_w0 = deterministic_weights(1, 64, 0.03);
        let c_b0 = deterministic_weights(2, 8, 0.01);
        let c_w1 = deterministic_weights(3, 64, 0.03);
        let c_b1 = deterministic_weights(4, 8, 0.01);
        let u_wd = deterministic_weights(5, 64, 0.03);
        let u_bd = deterministic_weights(6, 8, 0.01);
        let u_wm = deterministic_weights(7, 64, 0.03);
        let u_bm = deterministic_weights(8, 8, 0.01);
        let u_wu = deterministic_weights(9, 64, 0.03);
        let u_bu = deterministic_weights(10, 8, 0.01);

        register_f32_weight(
            &mut resolver,
            &mut backend,
            "control",
            "enc0.weight",
            &[8, 8],
            &c_w0,
        );
        register_f32_weight(
            &mut resolver,
            &mut backend,
            "control",
            "enc0.bias",
            &[8],
            &c_b0,
        );
        register_f32_weight(
            &mut resolver,
            &mut backend,
            "control",
            "enc1.weight",
            &[8, 8],
            &c_w1,
        );
        register_f32_weight(
            &mut resolver,
            &mut backend,
            "control",
            "enc1.bias",
            &[8],
            &c_b1,
        );
        register_f32_weight(
            &mut resolver,
            &mut backend,
            "base",
            "down0.weight",
            &[8, 8],
            &u_wd,
        );
        register_f32_weight(
            &mut resolver,
            &mut backend,
            "base",
            "down0.bias",
            &[8],
            &u_bd,
        );
        register_f32_weight(
            &mut resolver,
            &mut backend,
            "base",
            "mid.weight",
            &[8, 8],
            &u_wm,
        );
        register_f32_weight(&mut resolver, &mut backend, "base", "mid.bias", &[8], &u_bm);
        register_f32_weight(
            &mut resolver,
            &mut backend,
            "base",
            "up0.weight",
            &[8, 8],
            &u_wu,
        );
        register_f32_weight(&mut resolver, &mut backend, "base", "up0.bias", &[8], &u_bu);

        let rows = 3usize;
        let desc = TensorDesc::contiguous(vec![rows, 8], DType::F32);
        let input_descs = [("x", desc.clone()), ("cond", desc)];

        // Record BOTH forwards into ONE OpGraph and inspect liveness in ONE shared ArenaLayout!
        let mut skip_val_ids = Vec::new();
        let graph = Net::record(&input_descs, &resolver, |net, inputs| {
            let skips = control_forward(&net.slot("control")?, inputs[1])?;
            skip_val_ids.extend(skips.iter().map(|v| v.id()));
            unet_forward(&net.slot("base")?, inputs[0], &skips)
        })
        .expect("ControlNet + UNet inline composition must record cleanly");

        let budget = HardwareBudget {
            usable_vram_bytes: 128 * MIB,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 5.0,
        };
        let ladder = compile_plan_ladder(&graph, backend.target(), &budget).unwrap();
        let plan = ladder.primary().unwrap();
        verify_schedule(&graph, plan).expect("shared ControlNet+UNet arena schedule must verify");

        // Verify both ControlNet skip residuals remain live through their UNet consumers without
        // overlapping each other or any intermediate UNet tensor!
        assert_eq!(skip_val_ids.len(), 2);
        let s0_slice = plan.arena.value_slices[&skip_val_ids[0]];
        let s1_slice = plan.arena.value_slices[&skip_val_ids[1]];
        assert!(
            s0_slice.last_use > s0_slice.first_def,
            "skip 0 must stay live from ControlNet into UNet down0 add"
        );
        assert!(
            s1_slice.last_use > s1_slice.first_def + 2,
            "skip 1 must stay live across UNet mid layer into final add"
        );
        assert!(
            !s0_slice.overlaps_bytes(&s1_slice).unwrap(),
            "simultaneously live ControlNet skip residuals must occupy disjoint arena slices"
        );

        // Execute through the single-machine `Request` / `LocalComputeHost` seam (`r.compute` +
        // async `r.spawn`) and verify exact numerical parity against eager reference!
        let x_vals: Vec<f32> = (0..(rows * 8)).map(|i| (i as f32) * 0.1 - 1.0).collect();
        let cond_vals: Vec<f32> = (0..(rows * 8)).map(|i| ((i as f32) * 0.2).cos()).collect();
        let x_bytes = encode_f32_slice(&x_vals, DType::F32).unwrap();
        let cond_bytes = encode_f32_slice(&cond_vals, DType::F32).unwrap();

        struct AsyncNormDispatcher;
        impl ChildDispatcher for AsyncNormDispatcher {
            fn submit(
                &self,
                id: u64,
                _: &str,
                _: &str,
                payload: String,
                cancel: CancelToken,
            ) -> AuthorResult<PendingChild> {
                let (pending, completer) = PendingChild::channel(id, cancel, || {});
                std::thread::spawn(move || {
                    let raw: Vec<u8> = serde_json::from_str(&payload).unwrap();
                    let norm = decode_f32_slice(&raw, DType::F32)
                        .unwrap()
                        .iter()
                        .map(|v| v * v)
                        .sum::<f32>()
                        .sqrt();
                    completer.complete(Ok(serde_json::to_string(&norm).unwrap()));
                });
                Ok(pending)
            }
        }

        const L2_NORM: Operation<Vec<u8>, f32> = Operation::new("post", "l2_norm");
        let spec = RequestSpec::new(1, OperationId::new("guided", "step"), budget);
        let mut host = LocalComputeHost::new(spec, backend)
            .with_child_dispatcher(std::sync::Arc::new(AsyncNormDispatcher));
        let mut req = crate::author::pipeline::Request::new(&mut host);

        let out1 = req
            .compute(
                &input_descs,
                &[x_bytes.clone(), cond_bytes.clone()],
                &resolver,
                |net, ins| {
                    let skips = control_forward(&net.slot("control")?, ins[1])?;
                    unet_forward(&net.slot("base")?, ins[0], &skips)
                },
            )
            .expect("first Request::compute run");
        assert!(!out1.cache_hit);
        assert_eq!(out1.exec.allocations_during_run, 0);

        // Second call hits the plan cache by GraphFingerprint and moves 0 B for pinned weights!
        let out2 = req
            .compute(
                &input_descs,
                &[x_bytes, cond_bytes],
                &resolver,
                |net, ins| {
                    let skips = control_forward(&net.slot("control")?, ins[1])?;
                    unet_forward(&net.slot("base")?, ins[0], &skips)
                },
            )
            .expect("warm cached Request::compute run");
        assert!(out2.cache_hit);
        assert_eq!(out2.graph_fingerprint, out1.graph_fingerprint);

        // Exercise eager nonblocking `r.spawn` seam for independent post-processing.
        let child = req.spawn(L2_NORM, out2.exec.outputs[&graph.outputs[0]].clone());
        let child_norm = child::block_on(child).expect("async child join");
        assert!(child_norm > 0.0);

        // Exact eager ControlNet + UNet parity check.
        let e_s0 = eager_silu(&eager_linear(&cond_vals, &c_w0, Some(&c_b0), rows, 8, 8));
        let e_s1 = eager_silu(&eager_linear(&e_s0, &c_w1, Some(&c_b1), rows, 8, 8));
        let e_h0 = eager_linear(&x_vals, &u_wd, Some(&u_bd), rows, 8, 8);
        let e_h1 = eager_add(&e_h0, &e_s0);
        let e_h2 = eager_silu(&eager_linear(&e_h1, &u_wm, Some(&u_bm), rows, 8, 8));
        let e_h3 = eager_add(&e_h2, &e_s1);
        let e_out = eager_linear(&e_h3, &u_wu, Some(&u_bu), rows, 8, 8);
        assert_eq!(
            out1.exec.outputs[&graph.outputs[0]],
            encode_f32_slice(&e_out, DType::F32).unwrap()
        );
        assert_eq!(
            out2.exec.outputs[&graph.outputs[0]],
            encode_f32_slice(&e_out, DType::F32).unwrap()
        );
    }

    /// Verify `07-authoring-contract.md` invariant: a changed projection shape must refuse loudly
    /// during recording BEFORE any kernel launch.
    #[test]
    fn test_4_weight_shape_mismatch_and_unknown_slot_refused_at_record_time() {
        let mut resolver = MemoryWeightResolver::new().with_strict_slots(true);
        resolver
            .insert_shaped("model", "proj.weight", vec![16, 4], WeightEncoding::Bf16)
            .unwrap();

        let err = Net::record(
            &[("x", TensorDesc::contiguous(vec![2, 8], DType::Bf16))],
            &resolver,
            |net, ins| net.linear("proj", ins[0], 16),
        )
        .expect_err("shape [16, 4] vs expected [16, 8] must refuse at record time");
        assert!(matches!(
            err,
            AuthorError::WeightShapeMismatch {
                ref expected,
                ref actual,
                ..
            } if expected == &[16, 8] && actual == &[16, 4]
        ));

        let slot_err = Net::record(
            &[("x", TensorDesc::contiguous(vec![2, 8], DType::Bf16))],
            &resolver,
            |net, ins| {
                let bad = net.slot("missing_control")?;
                bad.linear("proj", ins[0], 16)
            },
        )
        .expect_err("unknown slot under strict_slots must refuse");
        assert!(matches!(
            slot_err,
            AuthorError::UnknownSlot { ref slot } if slot == "missing_control"
        ));
    }

    #[test]
    fn declared_output_order_and_aliases_survive_recording_and_striping() {
        use crate::exec::{HardwareBudget, ResidencyMode, ScheduleOp, compile_plan_ladder};
        let record = |alias: bool| {
            let x = TensorDesc::contiguous(vec![2048, 1024], DType::F32);
            Net::record_multi(&[("x", x)], &MemoryWeightResolver::new(), |net, inputs| {
                let y = net.rms_norm("rms", inputs[0], 1e-5)?;
                Ok(if alias { vec![y, y] } else { vec![y] })
            })
            .unwrap()
        };
        let one = record(false);
        let two = record(true);
        assert_eq!(two.outputs, [one.outputs[0], one.outputs[0]]);
        assert_ne!(one.fingerprint, two.fingerprint);
        let budget = HardwareBudget {
            usable_vram_bytes: 4 << 20,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 5.0,
        };
        let plan = |g: &crate::exec::OpGraph| {
            compile_plan_ladder(g, crate::exec::ExecTarget::CpuRef, &budget)
                .unwrap()
                .primary()
                .unwrap()
                .clone()
        };
        let (a, b) = (plan(&one), plan(&two));
        assert!(matches!(
            b.residency_mode,
            ResidencyMode::ActivationStriped { .. }
        ));
        assert_eq!(a.bytes_moved_per_step, b.bytes_moved_per_step);
        let writes = |p: &crate::exec::CompiledPlan| {
            p.schedule
                .iter()
                .filter(|op| matches!(op, ScheduleOp::TileOutputWrite { .. }))
                .count()
        };
        assert!(writes(&b) > 0);
        assert_eq!(writes(&a), writes(&b));
        verify_schedule(&two, &b).expect("one write per unique output and tile");
    }
}
