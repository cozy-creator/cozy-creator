//! Narrow `cr-434` / `cr-444` model-author prelude (`strassen::prelude`).
//!
//! Ordinary model packages import `use strassen::prelude::*;` and NEVER touch `Engine`,
//! `CudaExecBackend`, `PlanLadder`, `HardwareBudget`, `DispatchToken`, `SessionRequestHost`,
//! `with_request`, `ArtifactStore`, or raw CUDA/VMM internals.
//!
//! # Compile-Fail Author Boundary Proofs (`cr-434` §2, §6, §11; `cr-444` Spec #1)
//!
//! 1. `wrong_request` — cannot pass a [`Tensor`] from request `'b` into [`Request`] `'a`:
//! ```compile_fail
//! use strassen::prelude::*;
//! async fn bad<'a, 'b>(r: &mut Request<'a>, x: Tensor<'b>) -> Result<HostTensor> {
//!     r.readback(&x).await
//! }
//! ```
//!
//! 2. `escaped_value` — recording-local [`Value`] cannot escape to `'static`:
//! ```compile_fail
//! use strassen::prelude::*;
//! fn bad<'g>(x: Value<'g>) -> Value<'static> { x }
//! ```
//!
//! 3. `foreign_value` — cannot mix [`Value`] from recording `'b` into [`Ops`] `'a`:
//! ```compile_fail
//! use strassen::prelude::*;
//! fn bad<'a, 'b>(ops: &Ops<'a>, x: Value<'b>) -> Result<Value<'a>> {
//!     ops.linear("bad", x, 1)
//! }
//! ```
//!
//! 4. `escaped_tensor` — request-local [`Tensor`] cannot escape to `'static`:
//! ```compile_fail
//! use strassen::prelude::*;
//! fn bad<'r>(x: Tensor<'r>) -> Tensor<'static> { x }
//! ```
//!
//! 5. `child_tensor` — cannot pass request-scoped [`Tensor`] into [`Request::spawn`]:
//! ```compile_fail
//! use strassen::prelude::*;
//! const UPSCALE: Operation<Image, Image> = Operation::new("test", "upscale");
//! fn bad<'r>(r: &mut Request<'r>, x: Tensor<'r>) {
//!     let _child = r.spawn(UPSCALE, x);
//! }
//! ```
//!
//! 6. `child_closure` — [`Request::spawn`] rejects arbitrary closures:
//! ```compile_fail
//! use strassen::prelude::*;
//! fn bad(r: &mut Request<'_>) {
//!     let _child = r.spawn(|_| (), ());
//! }
//! ```
//!
//! 7. `clone_state` — mutable versioned [`State`] is NOT `Clone`:
//! ```compile_fail
//! use strassen::prelude::*;
//! fn bad<'r>(s: State<'r>) -> State<'r> { s.clone() }
//! ```
//!
//! 8. `raw_backend` — [`Request`] exposes no mutable backend or device handles:
//! ```compile_fail
//! use strassen::prelude::*;
//! fn bad(r: &mut Request<'_>) { r.backend_mut(); }
//! ```
//!
//! 9. `record_spawn` — synchronous math recorder [`Ops`] cannot spawn child operations:
//! ```compile_fail
//! use strassen::prelude::*;
//! const GENERATE: Operation<(), Image> = Operation::new("test", "generate");
//! fn bad(ops: &Ops<'_>) {
//!     let _child = ops.spawn(GENERATE, ());
//! }
//! ```
//!
//! 10. `partial_step` — coupled `State<'r, (Tensor<'r>, Tensor<'r>)>` rejects partial transition:
//! ```compile_fail
//! use strassen::prelude::*;
//! async fn bad<'r>(req: &mut Request<'r>, a: Tensor<'r>, b: Tensor<'r>, c: Tensor<'r>) -> Result<()> {
//!     let mut s = req.state((a, b)).await?;
//!     req.advance(&mut s, &c, |_, (v, _), _| Ok(v)).await
//! }
//! ```
//!
//! 11. `sealed_entrypoint_bypass` — `#[entrypoint]` emits NO public `<name>_invoke` bypass (`cr-444` `pkg.rs` + `caller.rs`):
//! ```compile_fail
//! mod pkg {
//!     use strassen::prelude::*;
//!     #[entrypoint(package = "probe")]
//!     async fn echo(_req: &mut Request<'_>, n: u32) -> Result<u32> {
//!         Ok(n + 1)
//!     }
//! }
//! async fn bypass(req: &mut strassen::prelude::Request<'_>) -> strassen::prelude::Result<u32> {
//!     pkg::echo_invoke(req, 41).await
//! }
//! ```
//!
//! Positive control for `sealed_entrypoint_bypass` — submitting `pkg::ECHO` through [`Request::spawn`] compiles cleanly:
//! ```no_run
//! mod pkg {
//!     use strassen::prelude::*;
//!     #[entrypoint(package = "probe")]
//!     async fn echo(_req: &mut Request<'_>, n: u32) -> Result<u32> {
//!         Ok(n + 1)
//!     }
//! }
//! async fn intended(req: &mut strassen::prelude::Request<'_>) -> strassen::prelude::Result<u32> {
//!     req.spawn(pkg::ECHO, 41).await
//! }
//! fn main() {
//!     let _ = intended;
//! }
//! ```
//!
//! 12. `no_dispatch_token_in_prelude` — sealed host `DispatchToken` is NEVER exported in prelude:
//! ```compile_fail
//! use strassen::prelude::*;
//! fn forge(_token: DispatchToken) {}
//! ```
//!
//! 13. `borrowed_state` — [`Request::state`] rejects borrowed `&Tensor<'r>` (`cr-444` Spec #3, `API-REVISION` A5):
//! ```compile_fail
//! use strassen::prelude::*;
//! async fn bad<'r>(req: &mut Request<'r>, x: Tensor<'r>) -> Result<()> {
//!     let _s = req.state(&x).await?;
//!     Ok(())
//! }
//! ```
//!
//! 14. `nested_borrowed_state` — [`Request::state`] recursively rejects nested borrows (`(a, &b)`):
//! ```compile_fail
//! use strassen::prelude::*;
//! async fn bad<'r>(req: &mut Request<'r>, a: Tensor<'r>, b: Tensor<'r>) -> Result<()> {
//!     let _s = req.state((a, &b)).await?;
//!     Ok(())
//! }
//! ```
//!
//! 15. `opaque_step_info` — [`StepInfo`] is opaque (constructed only by [`Sampler::steps`]):
//! ```compile_fail
//! use strassen::prelude::*;
//! fn bad() -> StepInfo {
//!     StepInfo { index: 0, schedule_index: 0, total: 1, sigma: 1.0, sigma_next: 0.0 }
//! }
//! ```
//!
//! 16. `hidden_step_from_values` — internal [`Step`] constructors are NOT public in the author API:
//! ```compile_fail
//! use strassen::prelude::*;
//! fn bad<'g>(ops: &Ops<'g>, info: StepInfo, v: Value<'g>) -> Step<'g> {
//!     Step::from_values(ops, info, v, v, v, v)
//! }
//! ```
//!
//! 17. `no_registry_dispatch_bypass` — ordinary model packages cannot construct an
//!     `OperationRegistry` and dispatch another package's registration without a host `DispatchToken`
//!     (`review-5400-delta` §2 #4 & §4 #11):
//! ```compile_fail
//! mod pkg {
//!     use strassen::prelude::*;
//!     #[entrypoint(package = "probe")]
//!     async fn echo(_req: &mut Request<'_>, n: u32) -> Result<u32> {
//!         Ok(n + 1)
//!     }
//! }
//! async fn bypass(req: &mut strassen::prelude::Request<'_>) -> strassen::prelude::Result<u32> {
//!     let mut reg = strassen::author::OperationRegistry::new();
//!     reg.register(&pkg::ECHO_REGISTRATION)?;
//!     reg.dispatch_typed(pkg::ECHO, req, 41).await
//! }
//! ```
//!
//! 18. `seq_no_raw_host_len` — [`Seq`] exposes bound runtime values (`total_len_value` /
//!     `seg_len_value`), NOT raw host `usize` `.len()` (`review-5400-delta` §4 #8):
//! ```compile_fail
//! use strassen::prelude::*;
//! fn bad<'g>(seq: Seq<'g>) -> usize {
//!     seq.len()
//! }
//! ```

//! 13. `unrepresentable_fallback_record_rejected` — plain `#[derive(Serialize, Deserialize)]`
//! structs without `ModelInputs` or `WireSchema` fail at compile time (`Codex #5423` item 1):
//! ```compile_fail
//! use strassen::prelude::*;
//! #[derive(serde::Serialize, serde::Deserialize)]
//! struct Opaque { x: u32 }
//! #[entrypoint(package = "probe")]
//! async fn bad(_req: &mut Request<'_>, x: u32) -> Result<Opaque> {
//!     Ok(Opaque { x })
//! }
//! ```

#![forbid(unsafe_code)]

pub use cozy_inputs_derive::{
    Bindings, StrassenModelChoice as ModelChoice, StrassenModelInputs as ModelInputs, WireSchema,
    entrypoint,
};

pub use crate::author::child::{
    CancelToken, Child, ChildByteGrant, ChildEvent, ChildEvents, Children, Operation,
};
pub use crate::author::facade::{
    AttentionPolicyRequest, Bindings, Conditioning, Distributed, DistributedPlan, DistributedRun,
    LeaderPrep, MemoryPhase, MemorySnapshot, Request, Reusable, SampleOutcome, Seed, State,
    StateBindings, Steps, Tensor, YieldCheck,
};
pub use crate::author::host_tensor::HostTensor;
pub use crate::author::kv_cache::{
    KvCache, KvCacheConfig, KvCacheNeeds, KvCacheStats, KvLayerInfo, KvResidencyPolicy, KvScaleGranularity,
    KvStorageDType, KvTier,
};
pub use crate::author::llm::{
    Cache, CallFormFn, Chat, ChatDialectSpec, ChatRenderFn, DeltaNet, Draft,
    DraftFn, DraftMode, DraftPolicy, ForwardFn, GenerateOptions, Generated, Generating,
    GeneratingFuture, Grammar, HostTableCtx, HostTableGatherFn, HostTableSpec, InPlaceCursor, Kv,
    KvRows, KvView, Lm, LmOut, Media, MediaAttention, MediaFn, MediaInfo, MediaKind, MediaLayout,
    MediaLayoutFn, MediaModel, MediaPiece, MediaPositions, MediaPositionsFn, MediaRows, MediaSpan,
    MediaTransform, Part, PatchGrid, Patches, Penalties, Pos, PromptBuilder, Reasoning, Sampling,
    RoundCostFn, Session, SlotFacts, SourceRange, StopReason, Stream, TextDelta, ThinkingCutoffFn, Tokens, Toks,
    Turn, Usage, UserPart,
};
pub use crate::author::{CallForm, Function, ToolChoice, Tools};
pub use crate::author::media::{
    AlphaMode, Artifact, ArtifactKind, ArtifactRef, Audio, AudioSpec, Bounded, CallId, Canvas,
    EncodedVideoOutput, Enhance, ErrorInfo, HostImage, HostMedia, HostPixelFormat, Image,
    ImageChannels, ImageCodec, ImageEncode, Images, Mask, Outcome, PixelRange, PixelSpec, Prompt,
    RationalFps, SidecarArtifactSpec, TensorArtifact, TensorSpace, Text, Video, VideoInfo,
    VideoReader, VideoSpec, VideoWriter,
};
pub use crate::author::multi_stream::{MultiStreamSampler, StreamUpdateSchedule};
pub use crate::author::needs::{
    AdapterRef, AdapterSet, AdapterUse, Loras, Needs, RoleNeed, SlotConfig, TokenizeOpts,
};
pub use crate::author::net::{AuthorError, AuthorResult, BiasMode, Index, PausedState, Value, WeightSlot};
pub use crate::author::noise::{NoiseKey, NoiseSpec, NoiseStream, Rng};
pub use crate::author::ops::{
    Approx, Attn, Bias, Buckets, Causal, DenseAttention, Mod, Norm, NormWeight, Ops, Rows, SegKind, Seq,
    SeqLayout, SeqSegSpec, TimeEmbed, TimeEmbedOrder,
};
pub use crate::author::pending::{Pending, PendingFuture};
pub use crate::author::registry::{
    MediaRoleSpec, OperationDescriptor, OperationOutputKind, WireSchema,
};
pub use crate::author::rope::{NdRope, NdRopeTables, NtkByParts, RopeAxisSpec, RopeLayout};
pub use crate::author::sampler::{
    Branches, Grid, Guidance, Guided, Interval, Prediction, PredictionKind, Preds, Sampler,
    SamplerKind, SigmaSpace, Step, StepInfo, Truncation,
};
pub use crate::author::text::{
    Encoded, ImageSpan, LayerPack, Overflow, SpecialTokens, Tap, Taps, Template, TextEncode,
    TextMeta, TokenKind,
};
pub use crate::author::tile::{
    Blend, Region, Tile, TilePlan, TilePolicy, Window,
};
pub use crate::exec::graph::{
    DType, FfnAct, GateMode, Layout, Moe, MoeKeys, NormKind, PrecisionReq, Router, RouterScore,
    TensorDesc, WeightEncoding,
};
pub use crate::tokenizer::Tokenizer;
pub use crate::toolkit::diffusion::pcrg::{
    PcrgPruneConfig, PcrgPruneResult, PcrgRgbVideoGuide, prune_static_video_tokens,
    prune_static_video_tokens_2d, prune_static_video_tokens_2d_with_rgb_guide,
};
pub use crate::toolkit::diffusion::spatial_prune::{
    CompressedRefCoords, SpatialRefCompressResult, SpatialRefPruneConfig, SpatialRefPruneStats,
    SpatialRgbGuide, WhiteMarginPruneConfig, WhiteMarginPruneResult, compress_spatial_ref_tokens,
    compress_spatial_ref_tokens_with_rgb_guide, prune_white_margin_tokens_guide,
    prune_white_margin_tokens_rgb, validate_compressed_ref_coords,
};

/// Author-facing result alias matching [`Ops`] and [`Request`] (`cr-434`).
pub type Result<T> = AuthorResult<T>;
