//! Ergonomic `D19` thin-model authoring platform (`strassen::author`).
//!
//! Enables model crates to collapse from thousands of lines of duplicated runner, tiling,
//! weight-inventory, and memory-planning boilerplate down to ~400–800 LOC of pure math:
//! - [`net`]: Scoped PyTorch-familiar [`Net`] & [`Value`] recorder over [`crate::exec::GraphBuilder`]
//!   with named weight derivation, eager shape validation, explicit D17 composites, state
//!   versioning, and multi-slot composition (`net.slot("control")?`).
//! - [`pipeline`]: Reusable platform execution loops ([`run_tiled_2d`], [`run_diffusion_loop`])
//!   and the single-machine-first [`Request`] / [`ComputeHost`] (`compute` + async `spawn`) seam.
//! - [`child`]: Typed [`Operation`], downward [`CancelToken`], nonblocking [`ChildDispatcher`],
//!   [`Child`], [`Children`], and [`PermitReleaseGuard`].
//! - [`tiling`]: Pure 2D/3D overlapping tile grid geometry, linear feather seam masks, and
//!   OOM-step-down tile halving.
//!
//! Strictly `#![forbid(unsafe_code)]`, zero `cozy-runtime` / `varena` / `cuda_ffi` exposure.

#![forbid(unsafe_code)]

pub mod child;
pub mod contract;
pub mod facade;
pub mod gguf;
pub mod host_tensor;
pub mod llm;
pub mod media;
pub mod needs;
pub mod net;
pub mod noise;
pub mod ops;
pub mod pending;
pub mod pipeline;
pub mod registry;
pub mod rope;
pub mod sampler;
pub mod session;
pub mod speculative;
pub mod text;
pub mod tile;
pub mod tiling;
pub mod weights;

pub use crate::exec::graph::{FfnAct, GateMode, Moe, MoeKeys, NormKind, Router, RouterScore};
pub use child::{
    CancelToken, Child, ChildByteGrant, ChildCompleter, ChildDispatcher, ChildEvent, ChildEvents,
    ChildFuture, ChildRawOutcome, ChildWaitPermit, Children, NextChildEvent, NextCompleted,
    Operation, PendingChild, PermitReleaseGuard, SharedChildWaitPermit, spawn_via_dispatcher,
};
pub use contract::{
    ContractBuilder, ContractWeight, FitMismatch, FitReport, WEIGHT_CONTRACT_SCHEMA_VERSION,
    WeightContract, check_header_fit, check_lora_fit, default_quantizable,
    derive_weight_contract_from_graphs,
};
pub use gguf::{GgufMetadata, GgufMountOptions, GgufValue};
pub use host_tensor::{
    HostTensor, checked_max_abs_diff_f32, checked_max_abs_diff_tensors, decode_graph_outputs,
    validate_graph_inputs, validate_graph_inputs_map,
};
pub use llm::{
    Cache, Chat, DeltaNet, DetokenizeOpts, Draft, DraftFn, DraftMode, DraftPolicy, ForwardFn,
    GenerateOptions, Generated, Generating, GeneratingFuture, Grammar, Kv, KvRows, KvView,
    LlmRuntimeStats, Lm, LmOut, Media, MediaAttention, MediaFn, MediaInfo, MediaKind, MediaLayout,
    MediaLayoutFn, MediaModel, MediaPiece, MediaPositions, MediaRows, MediaSpan, MediaTransform,
    Part, PatchGrid, Patches, Penalties, Pos, Reasoning, Sampling, Session, SlotFacts, SourceRange,
    StopReason, Stream, TextDelta, Tokens, Toks, Turn, Usage, UserPart,
    configured_max_context_len,
};
pub use media::{
    AlphaMode, Artifact, ArtifactKind, ArtifactRef, ArtifactStore, Audio, AudioSpec, Bounded,
    CallId, Canvas, Enhance, ErrorInfo, HostImage, HostPixelFormat, Image, ImageChannels,
    ImageCodec, ImageEncode, Images, Mask, Outcome, PixelRange, PixelSpec, Prompt, RationalFps,
    SidecarArtifactSpec, TensorArtifact, TensorSpace, Text, Video, VideoInfo, VideoReader,
    VideoSpec, VideoWriter,
};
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
pub use facade::{PREPARED_STATE_RESOURCE_KEY, Request, Reusable};
pub use pipeline::compile_plan_for;
pub use pipeline::{
    CfgMode, ComputeHost, ComputeOutcome, DenoiseIntegrator, DenoiseSchedule, DiffusionOutcome,
    DiffusionRunConfig, LocalComputeHost, OperationId, RequestSpec, StepInput, Tiled2dConfig,
    Tiled2dOutcome, decode_f32_slice, encode_f32_slice, run_diffusion_loop, run_tiled_2d,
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
pub use session::{
    AuthorSession, CompiledForward, ExecReceipt, TargetInfo, WeightInvalidationSummary,
};
pub use text::{
    Encoded, EncodedHostOutput, ImageSpan, LayerPack, Overflow, SpecialTokens, Tap, Taps, Template,
    TextEncode, TextEncoderRole, TextMeta, TokenKind,
};
pub use tile::{Accum, Blend, Region, Tile, TilePlan, TilePolicy, Window};
pub use tiling::{
    TileGrid2d, TileGrid3d, TileRect2d, TileRect3d, accumulate_tile_nchw_f32,
    extract_tile_nchw_f32, feather_ramp_1d, feather_weights_2d, feather_weights_3d,
    normalize_accumulated_nchw_f32, tile_spans_1d,
};
pub use weights::{
    AdapterOverlay, CheckpointMount, CheckpointWeightStore, EncodedWeightMeta, EncodedWeightPart,
    ProbeWeightResolver, SafetensorsMountOptions, WeightKeyFilterFn, WeightKeyMapFn,
    apply_adapter_overlay_bytes, derive_manifest_from_graph, derive_manifest_from_graphs,
    hf_llm_to_gguf_key, is_lm_head_key,
};

pub use speculative::{
    DiagnosticDraftOverride, DraftRepairEntry, DraftRepairPlan, PrefixCheckpoint,
    PrefixRestorePlan, RoundPublishReceipt, ShiftedDraftCheckpoint, ShiftedDraftPlane,
    ShiftedOwnKvState, SpecDraftPolicy, SpeculativeError, SpeculativeResult, SpeculativeRound,
    SpeculativeStopReason, SpeculativeUsage, StopStringBuffer, VerifyBatchInput, VerifyPolicy,
    plan_prefix_restore,
};

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::exec::check::verify_schedule;
    use crate::exec::cuda_backend::{LiveBackendConfig, LiveExecBackend};
    use crate::exec::executor::ExecBackend;
    use crate::exec::graph::{AttentionMask, AttentionParams, DType, TensorDesc, WeightEncoding};
    use crate::exec::planner::{
        HardwareBudget, ResidencyMode, VMM_PAGE_GRANULARITY_BYTES, compile_plan_ladder,
    };
    use crate::kernels::SmArch;
    use crate::model::{NoopCallbacks, RunCallbacks};
    use crate::v1::engine::Engine;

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

    fn eager_conv2d_nchw(
        x: &[f32],
        w: &[f32],
        bias: Option<&[f32]>,
        c_in: usize,
        h_in: usize,
        w_in: usize,
        c_out: usize,
        kh: usize,
        kw: usize,
        pad_h: usize,
        pad_w: usize,
    ) -> Vec<f32> {
        let h_out = h_in + 2 * pad_h - kh + 1;
        let w_out = w_in + 2 * pad_w - kw + 1;
        let mut out = vec![0.0_f32; c_out * h_out * w_out];
        for oc in 0..c_out {
            let bv = bias.map_or(0.0, |b| b[oc]);
            for oh in 0..h_out {
                for ow in 0..w_out {
                    let mut acc = bv;
                    for ic in 0..c_in {
                        for ky in 0..kh {
                            let iy = (oh + ky) as isize - pad_h as isize;
                            if iy < 0 || iy >= h_in as isize {
                                continue;
                            }
                            for kx in 0..kw {
                                let ix = (ow + kx) as isize - pad_w as isize;
                                if ix < 0 || ix >= w_in as isize {
                                    continue;
                                }
                                let xv = x[(ic * h_in + iy as usize) * w_in + ix as usize];
                                let wv = w[((oc * c_in + ic) * kh + ky) * kw + kx];
                                acc += xv * wv;
                            }
                        }
                    }
                    out[(oc * h_out + oh) * w_out + ow] = acc;
                }
            }
        }
        out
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

    struct ProgressCounter {
        cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
        calls: Vec<(usize, usize)>,
    }

    impl ProgressCounter {
        fn new() -> Self {
            Self {
                cancel: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
                calls: Vec::new(),
            }
        }
    }

    impl RunCallbacks for ProgressCounter {
        fn on_progress(&mut self, step: usize, total_steps: usize, _sigma: f64) {
            self.calls.push((step, total_steps));
        }

        fn cancel_token(&self) -> std::sync::Arc<std::sync::atomic::AtomicBool> {
            std::sync::Arc::clone(&self.cancel)
        }
    }

    // ========================================================================
    // PROOF TEST 1: `MiniUpscaler` in < 40 lines of pure model math!
    // ========================================================================

    /// Complete multi-layer residual Conv2d upscaler model written in < 20 lines of pure math.
    fn mini_upscaler_forward<'p>(net: &Net<'p>, x: Value<'p>) -> AuthorResult<Value<'p>> {
        let h0 = net.conv2d("conv_in", x, 4, [1, 1], [1, 1], [0, 0])?;
        let res = net.block(0, "res_blocks", |b| {
            let h1 = b.conv2d("conv1", h0, 4, [1, 1], [1, 1], [0, 0])?;
            let h1 = b.silu(h1)?;
            let h2 = b.conv2d("conv2", h1, 4, [1, 1], [1, 1], [0, 0])?;
            b.add(h0, h2)
        })?;
        net.conv2d("conv_out", res, 3, [1, 1], [1, 1], [0, 0])
    }

    #[test]
    fn test_1_mini_upscaler_tiled_2d_exact_parity_zero_allocs_and_oom_tile_halving() {
        let mut resolver = MemoryWeightResolver::new();
        let mut backend = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));

        let w_in = deterministic_weights(1, 4 * 3, 0.02);
        let b_in = deterministic_weights(2, 4, 0.01);
        let w_c1 = deterministic_weights(3, 4 * 4, 0.02);
        let b_c1 = deterministic_weights(4, 4, 0.01);
        let w_c2 = deterministic_weights(5, 4 * 4, 0.02);
        let b_c2 = deterministic_weights(6, 4, 0.01);
        let w_out = deterministic_weights(7, 3 * 4, 0.02);
        let b_out = deterministic_weights(8, 3, 0.01);

        register_f32_weight(
            &mut resolver,
            &mut backend,
            "model",
            "conv_in.weight",
            &[4, 3, 1, 1],
            &w_in,
        );
        register_f32_weight(
            &mut resolver,
            &mut backend,
            "model",
            "conv_in.bias",
            &[4],
            &b_in,
        );
        register_f32_weight(
            &mut resolver,
            &mut backend,
            "model",
            "res_blocks.0.conv1.weight",
            &[4, 4, 1, 1],
            &w_c1,
        );
        register_f32_weight(
            &mut resolver,
            &mut backend,
            "model",
            "res_blocks.0.conv1.bias",
            &[4],
            &b_c1,
        );
        register_f32_weight(
            &mut resolver,
            &mut backend,
            "model",
            "res_blocks.0.conv2.weight",
            &[4, 4, 1, 1],
            &w_c2,
        );
        register_f32_weight(
            &mut resolver,
            &mut backend,
            "model",
            "res_blocks.0.conv2.bias",
            &[4],
            &b_c2,
        );
        register_f32_weight(
            &mut resolver,
            &mut backend,
            "model",
            "conv_out.weight",
            &[3, 4, 1, 1],
            &w_out,
        );
        register_f32_weight(
            &mut resolver,
            &mut backend,
            "model",
            "conv_out.bias",
            &[3],
            &b_out,
        );

        let (c_in, h, w) = (3usize, 10usize, 10usize);
        let image: Vec<f32> = (0..(c_in * h * w))
            .map(|i| ((i as f32) * 0.07).sin() * 0.5)
            .collect();

        // Direct full-image eager reference (pixel-local 1x1 convs guarantee exact parity across
        // overlapping feather-blended tiles!).
        let e_h0 = eager_conv2d_nchw(&image, &w_in, Some(&b_in), 3, h, w, 4, 1, 1, 0, 0);
        let e_h1 = eager_silu(&eager_conv2d_nchw(
            &e_h0,
            &w_c1,
            Some(&b_c1),
            4,
            h,
            w,
            4,
            1,
            1,
            0,
            0,
        ));
        let e_h2 = eager_conv2d_nchw(&e_h1, &w_c2, Some(&b_c2), 4, h, w, 4, 1, 1, 0, 0);
        let e_res = eager_add(&e_h0, &e_h2);
        let eager_out = eager_conv2d_nchw(&e_res, &w_out, Some(&b_out), 4, h, w, 3, 1, 1, 0, 0);

        let budget = HardwareBudget {
            usable_vram_bytes: 256 * MIB,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 5.0,
        };
        let cfg = Tiled2dConfig::new(6, 6, 2, 2, budget).with_min_tile_size(3);
        let mut cb = ProgressCounter::new();

        let outcome = run_tiled_2d(
            &image,
            c_in,
            h,
            w,
            3,
            &cfg,
            &resolver,
            &mut backend,
            &mut cb,
            mini_upscaler_forward,
        )
        .expect("MiniUpscaler tiled 2D run must succeed");

        assert_eq!(outcome.out_height, h);
        assert_eq!(outcome.out_width, w);
        assert_eq!(
            outcome.tiles_processed, 4,
            "10x10 with 6x6 overlap-2 produces 2x2=4 tiles"
        );
        assert_eq!(outcome.total_allocations_during_run, 0);
        assert_eq!(cb.calls.len(), 4);
        assert_eq!(cb.calls.last().copied(), Some((4, 4)));

        let max_err = outcome
            .output
            .iter()
            .zip(eager_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1e-5,
            "tiled MiniUpscaler must match direct eager execution (max_err={max_err})"
        );

        // Verify OOM-triggered tile halving when a large tile's arena exceeds the tight VRAM cap:
        // 128x128x24 F32 input+output = 3 MiB -> 4 MiB VMM arena + 2 MiB pinned weight = 6 MiB > 4 MiB;
        // halving to 64x64 drops arena to 768 KiB -> 2 MiB VMM arena + 2 MiB pinned = 4 MiB <= 4 MiB!
        let mut big_resolver = MemoryWeightResolver::new();
        let mut big_backend = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));
        let (big_c, big_h, big_w) = (24usize, 128usize, 128usize);
        let w_big = deterministic_weights(9, big_c * big_c, 0.005);
        register_f32_weight(
            &mut big_resolver,
            &mut big_backend,
            "model",
            "conv.weight",
            &[big_c, big_c, 1, 1],
            &w_big,
        );
        let big_img = vec![0.1_f32; big_c * big_h * big_w];
        let tight_budget = HardwareBudget {
            usable_vram_bytes: 4 * MIB,
            vram_cap_bytes: Some(4 * MIB),
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 5.0,
        };
        let tight_cfg = Tiled2dConfig::new(128, 128, 4, 4, tight_budget).with_min_tile_size(16);
        let mut noop = NoopCallbacks::new();
        let halved = run_tiled_2d(
            &big_img,
            big_c,
            big_h,
            big_w,
            big_c,
            &tight_cfg,
            &big_resolver,
            &mut big_backend,
            &mut noop,
            |net, x| net.conv2d("conv", x, big_c, [1, 1], [1, 1], [0, 0]),
        )
        .expect("OOM tile halving must shrink 128x128 -> <=64x64 and succeed");
        assert!(
            halved.tile_halvings >= 1,
            "expected at least 1 OOM tile halving, got {}",
            halved.tile_halvings
        );
        assert!(halved.final_tile_height <= 64);
        assert_eq!(halved.total_allocations_during_run, 0);
    }

    // ========================================================================
    // PROOF TEST 2: `MiniDit` (< 60 lines of model code) + PartialResidentPin
    // + Warm 0 B pinned movement + OOM step-down!
    // ========================================================================

    /// Complete multi-block DiT model (RMSNorm + QKV/O Attention + QK-Norm+RoPE + SwiGLU MLP)
    /// written in ~45 lines of pure math!
    fn mini_dit_forward<'p>(
        net: &Net<'p>,
        x: Value<'p>,
        cos: Value<'p>,
        sin: Value<'p>,
        num_blocks: usize,
        heads: usize,
        head_dim: usize,
    ) -> AuthorResult<Value<'p>> {
        let shape = net.shape(x)?;
        let (b, seq, dim) = (shape[0], shape[1], shape[2]);
        let mlp_dim = dim * 2;
        let mut h = x;

        for idx in 0..num_blocks {
            h = net.block(idx, "blocks", |blk| {
                let norm1 = blk.rms_norm_weighted("norm1", h, 1e-6)?;
                let q = blk.reshape(blk.linear("to_q", norm1, dim)?, [b, seq, heads, head_dim])?;
                let k = blk.reshape(blk.linear("to_k", norm1, dim)?, [b, seq, heads, head_dim])?;
                let v = blk.reshape(blk.linear("to_v", norm1, dim)?, [b, seq, heads, head_dim])?;
                let (q, k) = blk.qk_norm_rope(q, k, cos, sin, 1e-6)?;
                let attn = blk.attention(
                    q,
                    k,
                    v,
                    AttentionParams {
                        heads,
                        kv_heads: heads,
                        head_dim,
                        mask: AttentionMask::Dense,
                        scale: None,
                    },
                )?;
                let attn_flat = blk.reshape(attn, [b, seq, dim])?;
                let attn_out = blk.linear("to_out", attn_flat, dim)?;
                let h_mid = blk.add(h, attn_out)?;

                let norm2 = blk.rms_norm_weighted("norm2", h_mid, 1e-6)?;
                let gate = blk.linear("mlp_gate", norm2, mlp_dim)?;
                let up = blk.linear("mlp_up", norm2, mlp_dim)?;
                let act = blk.silu_mul(gate, up)?;
                let mlp_out = blk.linear("mlp_down", act, dim)?;
                blk.add(h_mid, mlp_out)
            })?;
        }

        net.linear("final_proj", h, dim)
    }

    fn populate_mini_dit_weights(
        num_blocks: usize,
        dim: usize,
        head_dim: usize,
    ) -> (MemoryWeightResolver, LiveExecBackend) {
        let mlp_dim = dim * 2;
        let mut resolver = MemoryWeightResolver::new();
        let mut backend = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));

        for idx in 0..num_blocks {
            let p = format!("blocks.{idx}");
            let s = idx + 1;
            register_f32_weight(
                &mut resolver,
                &mut backend,
                "model",
                &format!("{p}.norm1.weight"),
                &[dim],
                &vec![1.0_f32; dim],
            );
            register_f32_weight(
                &mut resolver,
                &mut backend,
                "model",
                &format!("{p}.to_q.weight"),
                &[dim, dim],
                &deterministic_weights(s * 11, dim * dim, 0.01),
            );
            register_f32_weight(
                &mut resolver,
                &mut backend,
                "model",
                &format!("{p}.to_k.weight"),
                &[dim, dim],
                &deterministic_weights(s * 13, dim * dim, 0.01),
            );
            register_f32_weight(
                &mut resolver,
                &mut backend,
                "model",
                &format!("{p}.to_v.weight"),
                &[dim, dim],
                &deterministic_weights(s * 17, dim * dim, 0.01),
            );
            register_f32_weight(
                &mut resolver,
                &mut backend,
                "model",
                &format!("{p}.norm_q.weight"),
                &[head_dim],
                &vec![1.0_f32; head_dim],
            );
            register_f32_weight(
                &mut resolver,
                &mut backend,
                "model",
                &format!("{p}.norm_k.weight"),
                &[head_dim],
                &vec![1.0_f32; head_dim],
            );
            register_f32_weight(
                &mut resolver,
                &mut backend,
                "model",
                &format!("{p}.to_out.weight"),
                &[dim, dim],
                &deterministic_weights(s * 19, dim * dim, 0.01),
            );
            register_f32_weight(
                &mut resolver,
                &mut backend,
                "model",
                &format!("{p}.norm2.weight"),
                &[dim],
                &vec![1.0_f32; dim],
            );
            register_f32_weight(
                &mut resolver,
                &mut backend,
                "model",
                &format!("{p}.mlp_gate.weight"),
                &[mlp_dim, dim],
                &deterministic_weights(s * 23, mlp_dim * dim, 0.01),
            );
            register_f32_weight(
                &mut resolver,
                &mut backend,
                "model",
                &format!("{p}.mlp_up.weight"),
                &[mlp_dim, dim],
                &deterministic_weights(s * 29, mlp_dim * dim, 0.01),
            );
            register_f32_weight(
                &mut resolver,
                &mut backend,
                "model",
                &format!("{p}.mlp_down.weight"),
                &[dim, mlp_dim],
                &deterministic_weights(s * 31, dim * mlp_dim, 0.01),
            );
        }
        register_f32_weight(
            &mut resolver,
            &mut backend,
            "model",
            "final_proj.weight",
            &[dim, dim],
            &deterministic_weights(99, dim * dim, 0.01),
        );
        (resolver, backend)
    }

    fn rope_tables_bytes(seq: usize, head_dim: usize) -> (Vec<u8>, Vec<u8>) {
        let half = head_dim / 2;
        let mut cos = Vec::with_capacity(seq * half);
        let mut sin = Vec::with_capacity(seq * half);
        for s in 0..seq {
            for i in 0..half {
                let freq = 1.0_f64 / 10_000.0_f64.powf((2 * i) as f64 / (head_dim as f64));
                let angle = (s as f64) * freq;
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
        (
            encode_f32_slice(&cos, DType::F32).unwrap(),
            encode_f32_slice(&sin, DType::F32).unwrap(),
        )
    }

    #[test]
    fn test_2_mini_dit_partial_resident_pin_warm_zero_movement_and_oom_stepdown() {
        let (batch, seq, heads, head_dim) = (1usize, 4usize, 2usize, 4usize);
        let dim = heads * head_dim;
        let (cos_bytes, sin_bytes) = rope_tables_bytes(seq, head_dim);
        let extra_descs = [
            (
                "cos",
                TensorDesc::contiguous(vec![seq, head_dim / 2], DType::F32),
            ),
            (
                "sin",
                TensorDesc::contiguous(vec![seq, head_dim / 2], DType::F32),
            ),
        ];

        // Part A: 5-block MiniDit under 12 MiB cap:
        //   arena (2 MiB) + pinned final_proj (2 MiB) + 5 blocks (10 MiB) = 14 MiB (> 12 MiB)
        //   => planner selects PartialResidentPin { pinned_prefix_blocks: 2, tail_ring_slots: 2 }
        //      (2 + 2 + 2*2 + 2*2 = 12 MiB): 2 prefix blocks permanently pinned, tail streamed in
        //      a 2-slot async ring!
        let (resolver_5, mut backend_5) = populate_mini_dit_weights(5, dim, head_dim);
        let budget_partial = HardwareBudget {
            usable_vram_bytes: 6 * VMM_PAGE_GRANULARITY_BYTES, // 12 MiB
            vram_cap_bytes: Some(6 * VMM_PAGE_GRANULARITY_BYTES),
            pcie_h2d_gbps: 25.0,
            steps: 4,
            block_compute_ms_hint: 5.0,
        };
        let cfg_5 = DiffusionRunConfig::new([batch, seq, dim], DType::F32, 42, 4, budget_partial)
            .with_prefix_kv_reuse(true);

        // Cold 4-step run: step 0 uploads pinned prefix blocks once; steps 1..3 reuse them with 0 B!
        let mut cb1 = ProgressCounter::new();
        let run1 = run_diffusion_loop(
            &extra_descs,
            &cfg_5,
            &resolver_5,
            &mut backend_5,
            &mut cb1,
            |net, ins| mini_dit_forward(net, ins[0], ins[1], ins[2], 5, heads, head_dim),
            |_step, extra_ids| {
                let mut m = BTreeMap::new();
                m.insert(extra_ids[0], cos_bytes.clone());
                m.insert(extra_ids[1], sin_bytes.clone());
                Ok(m)
            },
        )
        .expect("cold 4-step PartialResidentPin MiniDit run");

        assert_eq!(run1.steps_completed, 4);
        assert_eq!(run1.total_allocations_during_run, 0);
        assert_eq!(run1.prefix_kv_version, 1);
        assert_eq!(cb1.calls.len(), 4);
        for &mode in &run1.residency_modes {
            assert_eq!(
                mode,
                ResidencyMode::PartialResidentPin {
                    pinned_prefix_blocks: 2,
                    tail_ring_slots: 2,
                }
            );
        }
        assert!(
            backend_5.stats().pinned_bytes_uploaded_total > 0,
            "cold run must upload pinned prefix blocks once"
        );
        assert_eq!(
            backend_5.stats().pinned_bytes_uploaded_last_run,
            0,
            "step 4 must move 0 B for pinned prefix blocks"
        );
        let pinned_after_cold = backend_5.stats().pinned_bytes_uploaded_total;

        // Second WARM 4-step run on the exact same backend: 0 B moved for pinned prefix blocks!
        let mut cb2 = NoopCallbacks::new();
        let run2 = run_diffusion_loop(
            &extra_descs,
            &cfg_5,
            &resolver_5,
            &mut backend_5,
            &mut cb2,
            |net, ins| mini_dit_forward(net, ins[0], ins[1], ins[2], 5, heads, head_dim),
            |_step, extra_ids| {
                let mut m = BTreeMap::new();
                m.insert(extra_ids[0], cos_bytes.clone());
                m.insert(extra_ids[1], sin_bytes.clone());
                Ok(m)
            },
        )
        .expect("warm 4-step PartialResidentPin MiniDit run");

        assert_eq!(
            run2.latent_bytes, run1.latent_bytes,
            "warm run must be bit-identical"
        );
        assert_eq!(run2.total_allocations_during_run, 0);
        assert_eq!(
            backend_5.stats().pinned_bytes_uploaded_total,
            pinned_after_cold,
            "warm second request must move 0 B for pinned prefix blocks!"
        );
        assert_eq!(backend_5.stats().pinned_bytes_uploaded_last_run, 0);
        assert!(backend_5.stats().warm_prepare_hits >= 7);

        // Part B: 4-block MiniDit OOM-catch step-down test!
        // FullResident = arena(2 MiB) + pinned(2 MiB) + 4*2 MiB = 12 MiB.
        // Tier 1 PartialResidentPin { pinned_prefix_blocks: 1, tail_ring_slots: 2 } = 10 MiB.
        // Inject `oom_limit_bytes = 10 MiB` so optimistic FullResident hits OOM, drains cleanly,
        // steps down to PartialResidentPin, and matches unthrottled FullResident bit-for-bit!
        let (resolver_4, mut backend_full) = populate_mini_dit_weights(4, dim, head_dim);
        let budget_open = HardwareBudget {
            usable_vram_bytes: 64 * MIB,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 4,
            block_compute_ms_hint: 5.0,
        };
        let cfg_4 = DiffusionRunConfig::new([batch, seq, dim], DType::F32, 7, 4, budget_open);

        let mut cb_full = NoopCallbacks::new();
        let out_full = run_diffusion_loop(
            &extra_descs,
            &cfg_4,
            &resolver_4,
            &mut backend_full,
            &mut cb_full,
            |net, ins| mini_dit_forward(net, ins[0], ins[1], ins[2], 4, heads, head_dim),
            |_step, extra_ids| {
                let mut m = BTreeMap::new();
                m.insert(extra_ids[0], cos_bytes.clone());
                m.insert(extra_ids[1], sin_bytes.clone());
                Ok(m)
            },
        )
        .expect("4-block FullResident run");
        assert!(
            out_full
                .residency_modes
                .iter()
                .all(|&m| m == ResidencyMode::FullResident)
        );

        let (_, mut backend_oom) = populate_mini_dit_weights(4, dim, head_dim);
        *backend_oom.config_mut() = LiveBackendConfig {
            enable_cuda_graphs: false,
            oom_limit_bytes: Some(5 * VMM_PAGE_GRANULARITY_BYTES), // 10 MiB
        };
        let mut cb_oom = NoopCallbacks::new();
        let out_oom = run_diffusion_loop(
            &extra_descs,
            &cfg_4,
            &resolver_4,
            &mut backend_oom,
            &mut cb_oom,
            |net, ins| mini_dit_forward(net, ins[0], ins[1], ins[2], 4, heads, head_dim),
            |_step, extra_ids| {
                let mut m = BTreeMap::new();
                m.insert(extra_ids[0], cos_bytes.clone());
                m.insert(extra_ids[1], sin_bytes.clone());
                Ok(m)
            },
        )
        .expect("4-block OOM step-down run");

        assert!(
            out_oom.step_downs_total >= 4,
            "each step should step down from FullResident"
        );
        assert!(backend_oom.stats().drain_count >= 1);
        assert_eq!(out_oom.total_allocations_during_run, 0);
        assert!(
            out_oom.residency_modes.iter().all(|m| matches!(
                m,
                ResidencyMode::PartialResidentPin {
                    pinned_prefix_blocks: 1,
                    tail_ring_slots: 2,
                }
            )),
            "expected PartialResidentPin step-down, got {:?}",
            out_oom.residency_modes
        );
        assert_eq!(
            out_oom.latent_bytes, out_full.latent_bytes,
            "OOM step-down must produce bit-identical denoised latent vs FullResident"
        );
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
                .plans
                .remove(0)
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
