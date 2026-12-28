//! Native LLM & multimodal text-encoder developer API (`f0fb08ccc` §4 & §5, `cr-445`).
//!
//! Defines:
//! - Model export contract (`Lm`, `Draft`, `DraftMode`, `MediaModel`, `ForwardFn`, `MediaLayoutFn`,
//!   `MediaFn`, `DraftFn`, `LmOut`, `Toks`, `Pos`, `MediaAttention`, `Cache`, `Kv`, `KvRows`,
//!   `DeltaNet`, `MediaInfo`, `MediaKind`, `MediaLayout`, `MediaPiece`, `SourceRange`,
//!   `MediaTransform`, `MediaPositions`, `PatchGrid`, `Patches`, `MediaRows`, `SlotFacts`) with
//!   ZERO request capability.
//! - Caller & runtime service vocabulary (`Tokens`, `Media`, `MediaSpan`, `Part`, `UserPart`,
//!   `Turn`, `Chat`, `Reasoning`, `Sampling`, `Penalties`, `Grammar`,
//!   `DraftPolicy`, `Stream`, `GenerateOptions`, `StopReason`, `Usage`, `Generated`, `TextDelta`,
//!   `Session`, `KvView`, `Generating`).
//! - Shared runtime execution engines running headless `Request::encode_text` and lockstep
//!   zero-re-recording `Request::generate` through the ONE shared Strassen `Ops` recorder,
//!   planner, `DeviceTensorStore`, and `AuthorSession` (`Engine` + `varena`).
//!
//! Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

mod contract;
mod encode_text;
mod generate;
mod media_encode;
mod prefix_cache;
mod record;
mod sampling;
mod session;
mod step_exec;
mod template;
mod vocab;
#[cfg(test)]
mod kept_state_tests;
#[cfg(test)]
mod tests;

pub use contract::{
    Cache, CallFormFn, ChatDialectSpec, ChatRenderFn, DeltaNet, Draft, DraftFn, DraftMode,
    ForwardFn, HostTableCtx, HostTableGatherFn, HostTableSpec, InPlaceCursor, KvRows, Lm, LmOut,
    MediaAttention, MediaFn, MediaInfo, MediaKind, MediaLayout, MediaLayoutFn, MediaModel,
    MediaPiece, MediaPositions, MediaPositionsFn, MediaRows, MediaTransform, PatchGrid, Patches,
    RoundCostFn, SlotFacts, SourceRange, ThinkingCutoffFn,
};
pub(crate) use contract::{Drafted, FastGraphInput, RecordedHostTableSpec};
pub(crate) use encode_text::execute_encode_text;
pub(crate) use generate::{GenerateRunner, start_generate};
#[allow(unused_imports)]
pub(crate) use media_encode::{config_json_digest, kv_bucket_capacity};
pub use prefix_cache::LlmRuntimeStats;
#[allow(unused_imports)]
pub(crate) use prefix_cache::{
    CachedPrefixEntry, LlmPrefixCache, LlmPrefixQuery, LlmStatEvent, PrefixCandidate,
    PrefixMediaSpan, SavedLater, validate_reusable_prefix,
};
pub use record::{Kv, Pos, Toks};
pub(crate) use record::{Head, Keep, Kept, ModelState, State, StateKey};
pub use session::{Generating, GeneratingFuture, KvView, Session};
pub(crate) use session::{LmBucketKey, LmRoomKey, RecordedLmGraph};
pub use step_exec::Room;
#[cfg(any(test, feature = "test-hooks"))]
pub use step_exec::recorded_step;
pub(crate) use step_exec::{AUTO_DRAFT_MIN_VRAM_HEADROOM_BYTES, LONGEST_CHAT, room_of};
pub use template::{PromptBuilder, render_chat_template};
pub use vocab::{
    Chat, DraftPolicy, GenerateOptions, Generated, Grammar, MAX_ANSWER_TOKENS, Media, MediaSpan,
    Part, Penalties, Reasoning, Sampling, Schema, StopReason, Stream, TextDelta, Tokens, Turn,
    Usage, UserPart,
};

// Test-only re-exports so untouched `kept_state_tests.rs` and `tests.rs` (`use super::*;`)
// retain 100% of original single-file visibility with zero edits.
#[cfg(test)]
#[allow(unused_imports)]
use crate::author::facade::{HandleRecord, Request, RequestHost, Tensor};
#[cfg(test)]
#[allow(unused_imports)]
use crate::author::host_tensor::HostTensor;
#[cfg(test)]
#[allow(unused_imports)]
use crate::author::json_schema::JsonSchema;
#[cfg(test)]
#[allow(unused_imports)]
use crate::author::media::{Artifact, Audio, Bounded, Image, Video};
#[cfg(test)]
#[allow(unused_imports)]
use crate::author::net::{AuthorError, AuthorResult, Index, Value};
#[cfg(test)]
#[allow(unused_imports)]
use crate::author::ops::{Approx, Attn, Causal, Ops, SegKind, Seq, SeqLayout};
#[cfg(test)]
#[allow(unused_imports)]
use crate::author::pipeline::{decode_f32_slice, encode_f32_slice};
#[cfg(test)]
#[allow(unused_imports)]
use crate::author::text::{
    Encoded, ImageSpan, LayerPack, Overflow, Tap, Template, TextEncode, TextMeta, TokenKind,
};
#[cfg(test)]
#[allow(unused_imports)]
use crate::author::tool_calls::{self, CALL, CALL_END, CallForm, CallReader, Calls, ToolChoice, Tools};
#[cfg(test)]
#[allow(unused_imports)]
use crate::exec::graph::{DType, Layout, OpGraph, PrecisionReq, TensorDesc, WeightEncoding};
#[cfg(test)]
#[allow(unused_imports)]
use crate::exec::tensor_store::DeviceTensorId;
#[cfg(test)]
#[allow(unused_imports)]
use crate::tokenizer::Tokenizer;
#[cfg(test)]
#[allow(unused_imports)]
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
#[cfg(test)]
#[allow(unused_imports)]
use std::sync::{Arc, Mutex};
#[cfg(test)]
#[allow(unused_imports)]
use contract::{COPIES_INPUT, STATE_INPUT, pack_mrope_1d_slice, pack_mrope_planes};
#[cfg(test)]
#[allow(unused_imports)]
use encode_text::pack_tapped_layers;
#[cfg(test)]
#[allow(unused_imports)]
use generate::GeneratePhase;
#[cfg(test)]
#[allow(unused_imports)]
use media_encode::{
    build_raw_tokens_with_media, encode_media_spans_on_device, planned_room, reserved_room,
    video_frame_to_rgb8,
};
#[cfg(test)]
#[allow(unused_imports)]
use record::{KEYS, VALUES};
#[cfg(test)]
#[allow(unused_imports)]
use sampling::{
    Held, RNG_DOMAIN_DRAFT_SAMPLE, RNG_DOMAIN_SPEC_ACCEPT, RNG_DOMAIN_SPEC_RESIDUAL, Rules,
    SampleDistribution, SpeculativeAcceptOutcome, StreamAccumulator, apply_penalties,
    build_filtered_sample_probs, call_tokens, deterministic_u01, deterministic_u01_domain,
    ended_partway, longest_partial_suffix, refuse_nan_and_inf, select_next_token,
    speculative_verify_sampled_step, spells, splitmix64, validate_unmasked_logits,
};
#[cfg(test)]
#[allow(unused_imports)]
use step_exec::{
    AUTO_DRAFT_K, AUTO_DRAFT_MAX_REPREFILL_TOKENS, AutoDraftController,
    DRAFT_PREFIX_MAX_REREAD_TOKENS, MOST_TOKENS_BEHIND, PROMPT_PIECE, SHORT_STEP, Step,
    auto_draft_cost, fit_experts, goes_on_undrafted, most_tokens, most_tokens_now, piece_end, record_step,
    run_step, undrafted_warning,
};
#[cfg(test)]
#[allow(unused_imports)]
use template::{DEFAULT_THOUGHT_CUT, media_to_info, render_generic_chatml};
