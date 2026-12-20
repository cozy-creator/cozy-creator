//! Unified pure-Rust Strassen prefill & atomic rollback decode state machine for all Cozy
//! diffusion text encoders and native LLMs (`cr-401`, `cr-417`, `cr-418`, `cr-421`).
//!
//! Strictly `#![forbid(unsafe_code)]`:
//! - [`config`]: Unified [`QwenLmConfig`] & [`QwenArch`] covering `Qwen25Vl`, `Qwen3`, `Qwen3Vl`,
//!   `Qwen35`, `Qwen35Moe`, `Qwen4Exp`, `Mistral3` (FLUX.2 `[dev]`), and `Gemma4` (LTX-2.5).
//! - [`rope`]: 1D RoPE, partial/proportional RoPE, and 3D M-RoPE (`Contiguous` & `Interleaved`).
//! - [`gdn`]: Gated DeltaNet chunked prefill, depthwise causal Conv1d, and exact single-token
//!   rank-1 recurrence shared with replay rollback.
//! - [`vision`]: [`VisionTower`] trait and [`QwenVisionTower`] patch-embed / ViT / spatial merger
//!   / DeepStack pipeline.
//! - [`model`]: Read-only shared [`QwenLmModel`] weights & Strassen forward building blocks.
//! - [`prefill`]: Stateless [`PrefillOnlyCtx`] text-encoder hidden-state extraction structurally
//!   isolated from chat state (`cr-418`).
//! - [`state_machine`]: Exact `cr-417` [`DecodeStateMachine`] & [`ChatSessionState`] covering
//!   atomic rollback across KV, GDN + conv replay, QSA indexer + pooled keys, PLE conv + n-gram
//!   window, MTP KV + indexer + `pending_h`, constrained grammar masks, and canonical sampling.
//! - [`kv_cache`]: Device-resident fixed-VA VMM KV cache ([`KvCachePlan`], [`DeviceKvCache`])
//!   with 2 MiB chunk growth, `F16`/`BF16`/`Q8_0`/`Q4_0`/`FP8` storage, Gemma4 shared-KV aliasing,
//!   and sliding-window ring indexing (`cr-401` M2B).
//! - [`cuda_decode`]: Canonical GGML quantized weight bank ([`GgmlWeightBank`]), whole-token CUDA
//!   Graph decode cache ([`DecodeGraphKey`], [`DecodeGraphCache`]), and [`QwenDecodeSession`]
//!   driving dense Qwen3.x + full hybrid Qwen4Exp directly onto `cr-417` [`DecodeStateMachine`].
//! - [`te_service`]: Zero-overhead in-process [`NativeTextEncoderService`] implementing
//!   [`strassen_model::TextEncoderService`] strictly isolated from chat KV state.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

pub mod chat_format;
pub mod config;
pub mod cuda_decode;
pub mod gdn;
pub mod kv_cache;
pub mod lora;
pub mod model;
pub mod moe_stream;
pub mod mtp;
pub mod plugin;
pub mod prefill;
pub mod rope;
pub mod selector;
pub mod state_machine;
pub mod te_service;
pub mod tokenizer;
pub mod vision;

#[cfg(test)]
mod tests;

pub use chat_format::{
    ENCODE_ONLY_GEMMA4_DETAIL, H3_IMAGE_PE_CONTENT_RULES_TEMPLATE, H3_IMAGE_PE_EDIT_TASK_ASSET,
    H3_IMAGE_PE_T2I_SYSTEM_ASSET, H3_IMAGE_PE_T2I_TASK_ASSET, H3_IMAGE_PE_XHIGH_PREAMBLE,
    H3ImagePeAssets, PromptTextSegment, SplitThinking, StopStreamBuffer, ThinkStreamFilter,
    concat_prompt_segments, filter_thinking_text, format_chat_segments,
    format_gemma4_chat_segments, format_qwen_chatml_segments, format_qwen_plain_chatml_segments,
    format_qwen4_chatml_segments, is_encode_only_gemma4_unified, llm_seed,
    load_checkpoint_system_prompt, sanitize_llm_seed, split_thinking, strip_thinking,
    tokenize_prompt_segments,
};
pub use llguidance::toktrie::TokEnv;

pub fn build_tok_env(tokenizer: &QwenTokenizer, vocab_size: Option<usize>) -> StateResult<TokEnv> { GrammarState::tok_env(tokenizer, vocab_size) }
pub fn validate_json_value(value: &serde_json::Value, schema: &serde_json::Value) -> std::result::Result<(), String> { GrammarState::validate_json_value(value, schema) }

pub use config::{
    LayerAttentionKind, LayerFfnKind, MropeLayout, MtpConfig, PleConfig, QwenArch, QwenLmConfig,
    VisionTowerConfig,
};
pub use cuda_decode::{
    DecodeGenerateOutput, DecodeGenerateRequest, DecodeGraphBuffers, DecodeGraphCache,
    DecodeGraphKey, DecodeGraphRunOutcome, DecodeGraphStats, DecodeStageProfile, DecodeStepSummary,
    GgmlWeightBank, IncrementalForwardOutput, LoadedWeight, LoadedWeightFormat, MtpSinglePassStep,
    QwenDecodeSession, SharedDecodeStateBuffers, StreamedStepSummary, canonicalize_qwen_tensor_key,
    decode_state_config_from_model, forward_incremental_batch,
    forward_incremental_batch_with_regime, ggml_quant_to_type,
    prefill_hidden_states_cuda, prefill_hidden_states_cuda_with_vision_and_lora,
    record_cuda_whole_token_decode_graph, record_cuda_whole_token_decode_graph_with_lora,
};
pub use gdn::{GatedDeltaNetLayer, GdnSpec, PendingGdnToken, causal_conv1d_silu_step, gdn_chunk_forward, gdn_step_single_token};
pub use kv_cache::{
    DeviceKvCache, KV_CAPACITY_ALIGN, KV_VMM_CHUNK_BYTES, KvCachePlan, KvDType, KvLayerPlan,
    KvLayerRole, KvSlotSpec, KvVmmGrowthPlan,
};
pub use model::gemma4_ple::{self, Gemma4PleGlobal, Gemma4PleLayer};
pub use model::{
    DecoderAttention, DecoderFfn, DenseMlpLayer, FullAttentionLayer, MoeExpertWeights, MoeMlpLayer,
    PleLayerProjection, QsaAttentionLayer, QwenDecoderLayer, QwenLmModel,
};
pub use moe_stream::{
    ExpertSlabFormat, HostExpertSlab, HostExpertStore, HostPleDType, HostPleStats, HostPleTable,
    MemoryRegime, PLE_AUTO_HOST_MIN_BYTES, StreamedExpertPlan, StreamedExpertRuntime,
    StreamedExpertStats, WeightResidencyClass, classify_weight_key,
};
pub use mtp::{
    MAX_MTP_DRAFT_STEPS, MtpDisableReason, MtpGenerateRequest, MtpGenerationReport,
    MtpParityComparison, MtpRefinementBlock, MtpSpeculativeDecoder, MtpStats, MtpWeights,
    mtp_ggml_type_supported,
};
pub use prefill::{
    HiddenStatePacking, PrefillExtractSpec, PrefillOnlyCtx, PrefillOutput, TePrefixKey,
};
pub use plugin::{
    DEFAULT_CAPTION_PROMPT, NativeLlmPlugin, NativeLlmRequest, NativeLlmResponseKind,
    NativeLlmSession, TextDeltaSink, looks_like_qwen_lm_component,
};
pub use rope::{build_layer_rope_table, build_mrope_positions};
pub use selector::{
    D3QualificationProof, GpuVramClass, LlmBackendChoice, LlmModelFamily, NativeLlmSelector,
    QualificationCell, QualificationKey, SelectionDecision, TargetPlatform,
};
pub use state_machine::{
    ChatPrefixKey, ChatSessionState, DecodeStateConfig, DecodeStateMachine, DecodeStepMode,
    DraftPlan, GdnRecurrentSnapshot, GrammarState, KvCacheState, MtpBlockState,
    PenaltyHistogram, PleConvHistory, PleTokenWindow, PrefixSnapshot, QsaIndexerState,
    SamplingParams, StateMachineError, StateResult, TokenMask, VerifyOutcome,
    VerifyTokenOutputs, ple_ngram_hash, sample_canonical,
};
pub use te_service::{
    ChatTemplateMode, DeterministicHashTokenizer, MultimodalEncodeOutput, NativeTextEncoderConfig,
    NativeTextEncoderService, PromptTokenizer, StrassenTokenizerAdapter, TokenizedPrompt,
};
pub use tokenizer::{
    GgufFileHeader, GgufTensorMeta, GgufValue, QwenTokenizer, extract_gguf_tokenizer_metadata,
    map_gguf_tensor_name, map_gguf_tensor_name_with_options, parse_gguf_header,
};
pub use lora::{
    COMPOSED_ADAPTER_GRAPH_ASSET, LlmLoraAdapter, LlmLoraModule, LlmLoraSet,
    canonicalize_llm_lora_target_key, hf_to_ggml_lora_target_key,
};
pub use vision::gemma4v::{
    ClipBounds, Gemma4ClippableLinear, Gemma4VisionBlock, Gemma4VisionConfig, Gemma4VisionTower,
    build_gemma4v_2d_rope_tables, build_gemma4v_prefill_injection, map_gemma4v_tensor_key,
    patch_rgb_hwc_to_planar, preprocess_gemma4v_images,
};
pub use vision::{
    PreprocessedVisionBatch, QwenPatchMerger, QwenVisionBlock, QwenVisionTower, VisionEncodeOutput,
    VisionPatchBatch, VisionPrefillInjection, VisionRgbImage, VisionTower,
    build_multimodal_mrope_positions, build_vision_prefill_injection, map_qwen_vision_tensor_key,
    preprocess_still_images,
};
