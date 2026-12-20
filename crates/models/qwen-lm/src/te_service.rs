//! Zero-overhead native in-process [`strassen_model::TextEncoderService`] backed by
//! [`QwenLmModel`] + stateless [`PrefillOnlyCtx`] (`cr-401` M2B, `cr-418`).
//!
//! Strictly `#![forbid(unsafe_code)]`:
//! - Runs diffusion text encoding (FLUX.2, FLUX.3-Klein, Qwen-Image-2, MiniMax-H3, LTX-2.5,
//!   MOSS-Image, Kandinsky-6, Hy-Nomas, Krea-2, Fibo-2, Ideogram-4.6, Anima, etc.) directly
//!   in-process inside the worker's existing `Engine` / `varena::GpuMemoryManager` with ZERO
//!   `cozy-llama` IPC.
//! - Supports direct loading from TensorFS `.cozytensors` [`tensorfs::store::Checkpoint`]s
//!   (folder, store, or portable single-file) AND standalone `.gguf` files using either
//!   `tokenizer.json` assets or embedded GGUF BPE vocabularies.
//! - Supports BOTH pure-Strassen CPU/GPU prefill ([`PrefillOnlyCtx::encode_hidden_states`]) and
//!   CUDA GGML quantized prefill ([`crate::cuda_decode::prefill_hidden_states_cuda`] via `mmq` /
//!   cuDNN FlashAttention / GDN Tensor Core MMA when a [`GgmlWeightBank`] is attached on CUDA).
//! - Structurally isolated from [`crate::ChatSessionState`] and [`crate::DeviceKvCache`]: holds
//!   ZERO mutable chat KV cache, GDN recurrence, QSA indexer, PLE window, or MTP state!

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufReader, Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use cozytensors::DirectReaderConfig;
use cozytensors::format::{Component as CozyComponent, config_json};
use serde_json::Value as Json;
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::tokenizer::{EncodeOptions, Tokenizer};
use strassen::nn::{GgmlType, copy_into, has_ggml_ops};
use strassen::tensor::{DType, Tensor};
use strassen::weights::WeightLoader;
use strassen::{Error, Result};
use strassen_model::{
    ModelError, TextEncodeOutput, TextEncodeRefMedia, TextEncodeRequest, TextEncoderService,
};
use tensorfs::store::Checkpoint;

use crate::config::{LayerAttentionKind, QwenArch, QwenLmConfig, VisionTowerConfig};
use crate::cuda_decode::{
    GgmlWeightBank, LoadedWeightFormat, is_vision_or_mmproj_tensor_key, parse_layer_scalar_index,
    prefill_selected_cuda_with_vision_and_lora,
};
use crate::lora::LlmLoraSet;
use crate::model::{
    QwenLmModel, hc_init_streams, hc_stream_mean, inject_deepstack_hc_in_place,
    inject_deepstack_in_place, inject_vision_embeds_in_place, next_rope_pos_after_prefill,
};
use crate::moe_stream::{HostPleDType, HostPleTable, PLE_AUTO_HOST_MIN_BYTES};
use crate::model::gemma4_ple::is_gemma4_audio_tensor_key;
use crate::prefill::{
    HiddenStatePacking, LayerCapture, PrefillExtractSpec, PrefillOnlyCtx, PrefillOutput, TePrefixKey,
};
use crate::tokenizer::{
    GgufTensorMeta, GgufValue, QwenTokenizer, map_gguf_tensor_name_with_options, parse_gguf_header,
};
use crate::vision::gemma4v::{
    ClipBounds, Gemma4VisionConfig, Gemma4VisionTower, build_gemma4v_prefill_injection,
    map_gemma4v_tensor_key, patch_rgb_hwc_to_planar, preprocess_gemma4v_images,
};
use crate::vision::{
    QwenVisionTower, VisionPatchBatch, VisionPrefillInjection, VisionRgbImage, VisionTower,
    build_vision_prefill_injection, decode_cozy_float_bytes, format_qwen3vl_timestamp,
    map_qwen_vision_tensor_key, preprocess_still_images, preprocess_video_frames,
    sample_video_condition_frames, strip_base_layer_alias, video_block_timestamps_from_frames,
};

/// Canonical Qwen-Image 2.1 Qwen3-VL system prompt prefix dropped via dynamic `drop_idx`.
pub const QWEN_IMAGE_2_SYS_PREFIX: &str =
    "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";

/// Default multimodal media placeholder marker matching `crates/llm/src/vision.rs`.
pub const DEFAULT_MEDIA_MARKER: &str = "<__media__>";

/// Tokenized prompt + binary attention mask (`1` = real token, `0` = padding).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenizedPrompt {
    pub input_ids: Vec<u32>,
    pub attention_mask: Vec<u8>,
}

/// Model-agnostic thread-safe tokenizer interface for [`NativeTextEncoderService`].
pub trait PromptTokenizer: Send + Sync {
    /// Encode `text` into token IDs and matching attention mask bounded by `max_tokens`.
    fn tokenize(&self, text: &str, max_tokens: usize) -> Result<TokenizedPrompt>;

    /// Encode `text` honoring explicit `add_special_tokens` (BOS/EOS insertion) and
    /// `parse_special` (atomic special-token matching such as `<|im_start|>` / `[INST]`).
    fn tokenize_with_flags(
        &self,
        text: &str,
        max_tokens: usize,
        _add_special_tokens: bool,
        _parse_special: bool,
    ) -> Result<TokenizedPrompt> {
        self.tokenize(text, max_tokens)
    }

    /// Resolve a literal special token string (e.g. `"<|image_pad|>"`) to its token ID.
    fn token_to_id(&self, _token: &str) -> Option<u32> {
        None
    }
}

/// Adapter wrapping Strassen's pure-Rust HuggingFace / GGUF [`Tokenizer`] with exact
/// `add_special_tokens` & `parse_special` control matching `llama_tokenize` / Diffusers.
#[derive(Debug, Clone)]
pub struct StrassenTokenizerAdapter {
    tokenizer: Tokenizer,
    options: EncodeOptions,
}

impl StrassenTokenizerAdapter {
    pub fn new(tokenizer: Tokenizer, options: EncodeOptions) -> Self {
        Self { tokenizer, options }
    }

    /// Construct an adapter with architecture-appropriate BOS/EOS defaults (`Mistral3` & `Gemma4`
    /// add BOS when `add_special_tokens = true`; Qwen families do not unless metadata overrides).
    pub fn for_arch(
        tokenizer: Tokenizer,
        arch: QwenArch,
        add_bos_override: Option<bool>,
        add_eos_override: Option<bool>,
    ) -> Self {
        let add_bos =
            add_bos_override.unwrap_or(matches!(arch, QwenArch::Mistral3 | QwenArch::Gemma4));
        let add_eos = add_eos_override.unwrap_or(false);
        Self {
            tokenizer,
            options: EncodeOptions {
                add_bos,
                add_eos,
                ..EncodeOptions::raw()
            },
        }
    }

    #[inline]
    pub fn inner(&self) -> &Tokenizer {
        &self.tokenizer
    }

    fn encode_body_with_flags(
        &self,
        text: &str,
        max_tokens: usize,
        add_bos: bool,
        add_eos: bool,
        parse_special: bool,
    ) -> Result<TokenizedPrompt> {
        let body = self.tokenizer.encode_with_special_parsing(text, parse_special);
        let bos_id = if add_bos {
            self.tokenizer.special_tokens().bos.as_ref().map(|(_, id)| *id)
        } else {
            None
        };
        let eos_id = if add_eos {
            self.tokenizer.special_tokens().eos.as_ref().map(|(_, id)| *id)
        } else {
            None
        };

        let effective_max = if max_tokens > 0 {
            Some(match self.options.max_length {
                Some(existing) => existing.min(max_tokens),
                None => max_tokens,
            })
        } else {
            self.options.max_length.filter(|_| self.options.truncate)
        };

        let mut ids = Vec::with_capacity(body.len() + 2);
        ids.extend(bos_id);
        ids.extend(body);
        ids.extend(eos_id);
        if ids.is_empty() {
            // Same fallback order as cozy-llama's fallback_empty_hidden_state_tokens.
            ids = self.tokenizer.encode_with_special_parsing(" ", false);
            if ids.is_empty() {
                let specials = self.tokenizer.special_tokens();
                ids.extend(specials.bos.as_ref().or(specials.eos.as_ref()).map(|(_, id)| *id));
            }
        }
        if let Some(cap) = effective_max {
            ids.truncate(cap);
        }

        if ids.is_empty() {
            return Err(Error::TextEncoder(
                "StrassenTokenizerAdapter produced empty token sequence".into(),
            ));
        }

        let real_len = ids.len();
        let mut attention_mask = vec![1u8; real_len];
        if self.options.pad_to_max_length
            && let Some(cap) = effective_max
            && ids.len() < cap
        {
            let pad_id = self
                .tokenizer
                .special_tokens()
                .pad
                .as_ref()
                .or(self.tokenizer.special_tokens().eos.as_ref())
                .map_or(0, |(_, id)| *id);
            let pad_count = cap - ids.len();
            ids.extend(std::iter::repeat_n(pad_id, pad_count));
            attention_mask.extend(std::iter::repeat_n(0u8, pad_count));
        }

        Ok(TokenizedPrompt {
            input_ids: ids,
            attention_mask,
        })
    }
}

impl PromptTokenizer for StrassenTokenizerAdapter {
    fn tokenize(&self, text: &str, max_tokens: usize) -> Result<TokenizedPrompt> {
        let mut opts = self.options;
        if max_tokens > 0 {
            opts.max_length = Some(match opts.max_length {
                Some(existing) => existing.min(max_tokens),
                None => max_tokens,
            });
            opts.truncate = true;
        }
        let encoded = self.tokenizer.encode_with_options(text, opts);
        if encoded.input_ids.is_empty() {
            return Err(Error::TextEncoder(
                "StrassenTokenizerAdapter produced empty token sequence".into(),
            ));
        }
        Ok(TokenizedPrompt {
            input_ids: encoded.input_ids,
            attention_mask: encoded.attention_mask,
        })
    }

    fn tokenize_with_flags(
        &self,
        text: &str,
        max_tokens: usize,
        add_special_tokens: bool,
        parse_special: bool,
    ) -> Result<TokenizedPrompt> {
        let add_bos = add_special_tokens && self.options.add_bos;
        let add_eos = add_special_tokens && self.options.add_eos;
        self.encode_body_with_flags(text, max_tokens, add_bos, add_eos, parse_special)
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.tokenizer.token_to_id(token)
    }
}

/// Deterministic zero-file hash tokenizer mapping whitespace-delimited words into `[1, vocab_size)`
/// for CPU tests, benchmarks, and smoke verification without needing external `tokenizer.json`.
#[derive(Debug, Clone)]
pub struct DeterministicHashTokenizer {
    pub vocab_size: usize,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub pad_token_id: u32,
    pub pad_to_max: bool,
}

impl DeterministicHashTokenizer {
    pub const fn new(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            bos_token_id: None,
            eos_token_id: None,
            pad_token_id: 0,
            pad_to_max: false,
        }
    }

    pub const fn with_padding(mut self, pad_token_id: u32, pad_to_max: bool) -> Self {
        self.pad_token_id = pad_token_id;
        self.pad_to_max = pad_to_max;
        self
    }

    pub const fn with_bos_eos(mut self, bos: Option<u32>, eos: Option<u32>) -> Self {
        self.bos_token_id = bos;
        self.eos_token_id = eos;
        self
    }
}

impl PromptTokenizer for DeterministicHashTokenizer {
    fn tokenize(&self, text: &str, max_tokens: usize) -> Result<TokenizedPrompt> {
        if self.vocab_size <= 1 {
            return Err(Error::Config(
                "DeterministicHashTokenizer requires vocab_size > 1".into(),
            ));
        }
        let cap = if max_tokens == 0 { 512 } else { max_tokens };
        let mut ids = Vec::new();
        if let Some(bos) = self.bos_token_id {
            ids.push(bos % (self.vocab_size as u32));
        }
        for word in text.split_whitespace() {
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for &b in word.as_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            let tok = 1 + ((h as usize) % (self.vocab_size - 1)) as u32;
            ids.push(tok);
        }
        if ids.is_empty() {
            ids.push(1);
        }
        if let Some(eos) = self.eos_token_id {
            let max_body = cap.saturating_sub(1);
            ids.truncate(max_body);
            ids.push(eos % (self.vocab_size as u32));
        } else {
            ids.truncate(cap);
        }
        let real_len = ids.len();
        let mut mask = vec![1u8; real_len];
        if self.pad_to_max && ids.len() < cap {
            let pad_count = cap - ids.len();
            ids.extend(std::iter::repeat_n(
                self.pad_token_id % (self.vocab_size as u32),
                pad_count,
            ));
            mask.extend(std::iter::repeat_n(0u8, pad_count));
        }
        Ok(TokenizedPrompt {
            input_ids: ids,
            attention_mask: mask,
        })
    }
}

/// Optional prompt formatting template applied before tokenization.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ChatTemplateMode {
    /// Feed the raw prompt verbatim (prepending `system_prompt` with a newline if supplied).
    #[default]
    Raw,
    /// Qwen ChatML wrapper (`<|im_start|>system\n...<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n`).
    QwenChatMl {
        default_system_prompt: Option<String>,
    },
}

/// Configuration for [`NativeTextEncoderService`].
#[derive(Debug, Clone)]
pub struct NativeTextEncoderConfig {
    pub default_extract_spec: PrefillExtractSpec,
    pub chat_template: ChatTemplateMode,
    pub include_pooled_last_token: bool,
    pub scratch_capacity_bytes: usize,
    pub te_prefix_key: TePrefixKey,
}

impl Default for NativeTextEncoderConfig {
    fn default() -> Self {
        Self {
            default_extract_spec: PrefillExtractSpec::default(),
            chat_template: ChatTemplateMode::Raw,
            include_pooled_last_token: true,
            scratch_capacity_bytes: 16 * 1024 * 1024,
            te_prefix_key: TePrefixKey {
                model_fingerprint: "qwen-lm-native-te".into(),
                max_layer: 0,
                pad_policy: "none".into(),
                quant_lane: "bf16".into(),
                adapter_id: None,
                extract_spec_tag: "default".into(),
            },
        }
    }
}

/// Output of [`NativeTextEncoderService::encode_multimodal`]: hidden states + MiniMax-H3
/// per-token modality tags (`0` = text, `1` = visual), merged grids, and post-prefill RoPE offset.
#[derive(Debug, Clone)]
pub struct MultimodalEncodeOutput {
    pub output: TextEncodeOutput,
    pub modality_tags: Vec<u8>,
    pub merged_grids: Vec<(usize, usize, usize)>,
    pub next_rope_pos: usize,
}

#[derive(Clone)]
pub(crate) enum LoadedVisionTower {
    Qwen(Arc<QwenVisionTower>),
    Gemma4(Arc<Gemma4VisionTower>),
}

impl LoadedVisionTower {
    #[allow(dead_code)]
    pub(crate) fn encode_and_build_injection(&self, ctx: &StepCtx, token_ids: &[u32], image_pad_id: Option<u32>, video_pad_id: Option<u32>, patch_batch: &VisionPatchBatch) -> Result<VisionPrefillInjection> {
        match self {
            Self::Qwen(vt) => build_vision_prefill_injection(token_ids, image_pad_id, video_pad_id, vt.encode_vision(ctx, patch_batch)?),
            Self::Gemma4(gt) => build_gemma4v_prefill_injection(token_ids, image_pad_id.ok_or_else(|| Error::Unsupported("Gemma-4V requires image token ID".into()))?, gt.encode_patches(ctx, patch_batch)?),
        }
    }
}

enum ActiveVision<'a> { BorrowedQwen(&'a QwenVisionTower), BorrowedGemma4(&'a Gemma4VisionTower), Loaded(LoadedVisionTower) }
impl<'a> ActiveVision<'a> {
    fn as_qwen(&self) -> Option<&QwenVisionTower> {
        match self { Self::BorrowedQwen(v) => Some(v), Self::Loaded(LoadedVisionTower::Qwen(v)) => Some(v), _ => None }
    }
    fn as_gemma4(&self) -> Option<&Gemma4VisionTower> {
        match self { Self::BorrowedGemma4(v) => Some(v), Self::Loaded(LoadedVisionTower::Gemma4(v)) => Some(v), _ => None }
    }
}

#[derive(Clone)]
enum LazyVisionSource {
    Cozytensors { checkpoint: Checkpoint, component: Option<String> },
    GgufDir { gguf_path: PathBuf },
}

/// Zero-overhead in-process [`TextEncoderService`] backed by read-only [`QwenLmModel`] weights
/// and stateless [`PrefillOnlyCtx`] (`cr-401`, `cr-418`).
///
/// Structurally holds ZERO chat state, ZERO KV cache, and ZERO mutable recurrent buffers.
pub struct NativeTextEncoderService {
    engine: Arc<Engine>,
    model: Arc<QwenLmModel>,
    ggml_weights: Option<Arc<GgmlWeightBank>>,
    lora: Option<Arc<LlmLoraSet>>,
    vision_source: Option<LazyVisionSource>,
    lazy_vision: Mutex<Option<LoadedVisionTower>>,
    tokenizer: Arc<dyn PromptTokenizer>,
    config: NativeTextEncoderConfig,
    prefill: PrefillOnlyCtx,
    exec_lock: Mutex<()>,
}

impl std::fmt::Debug for NativeTextEncoderService {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeTextEncoderService")
            .field("arch", &self.model.config.arch)
            .field("num_layers", &self.model.config.num_hidden_layers)
            .field("has_ggml_weights", &self.ggml_weights.is_some())
            .field("has_lora", &self.lora.as_ref().is_some_and(|l| !l.is_empty()))
            .field("has_vision", &self.has_native_vision())
            .field("te_prefix_key", &self.config.te_prefix_key)
            .finish()
    }
}

impl NativeTextEncoderService {
    /// Construct a stateless native [`TextEncoderService`] over shared read-only `model` weights.
    pub fn new(
        engine: Arc<Engine>,
        model: Arc<QwenLmModel>,
        tokenizer: Arc<dyn PromptTokenizer>,
        config: NativeTextEncoderConfig,
    ) -> Self {
        Self {
            engine,
            model,
            ggml_weights: None,
            lora: None,
            vision_source: None,
            lazy_vision: Mutex::new(None),
            tokenizer,
            config,
            prefill: PrefillOnlyCtx::new(),
            exec_lock: Mutex::new(()),
        }
    }

    /// Attach a canonical [`GgmlWeightBank`] so CUDA text-encoder prefill runs natively via
    /// `ggml_mmq` / FlashAttention / GDN Tensor Core MMA with zero GGUF transcoding.
    pub fn with_ggml_weights(mut self, weights: Arc<GgmlWeightBank>) -> Self {
        self.ggml_weights = Some(weights);
        self
    }

    /// Attach an optional runtime PEFT [`LlmLoraSet`] applied during text/multimodal prefill.
    pub fn with_lora(mut self, lora: Arc<LlmLoraSet>) -> Self { self.set_lora(Some(lora)); self }
    /// Replace or clear the attached runtime [`LlmLoraSet`].
    pub fn set_lora(&mut self, lora: Option<Arc<LlmLoraSet>>) {
        let active = lora.filter(|l| !l.is_empty());
        self.config.te_prefix_key.adapter_id = active.as_ref().map(|l| format!("llm_lora:{}", l.len()));
        self.lora = active;
    }
    #[inline] pub fn lora(&self) -> Option<&Arc<LlmLoraSet>> { self.lora.as_ref() }
    /// Pre-attach an already loaded [`QwenVisionTower`] for multimodal encoding.
    pub fn with_qwen_vision(self, vision: Arc<QwenVisionTower>) -> Self {
        *self.lazy_vision.lock().unwrap_or_else(|e| e.into_inner()) = Some(LoadedVisionTower::Qwen(vision));
        self
    }
    /// Pre-attach an already loaded [`Gemma4VisionTower`] for multimodal encoding.
    pub fn with_gemma4_vision(self, vision: Arc<Gemma4VisionTower>) -> Self {
        *self.lazy_vision.lock().unwrap_or_else(|e| e.into_inner()) = Some(LoadedVisionTower::Gemma4(vision));
        self
    }
    /// True if a vision tower is currently resident in memory (eagerly attached or lazily loaded).
    pub fn is_vision_loaded(&self) -> bool {
        self.model.vision.is_some() || self.model.gemma4_vision.is_some()
            || self.lazy_vision.lock().unwrap_or_else(|e| e.into_inner()).is_some()
    }

    /// Inspect a TensorFS `.cozytensors` [`Checkpoint`]'s target text-encoder architecture from
    /// metadata only (zero weight tensor reads / zero GPU allocations).
    pub fn inspect_cozytensors_arch(
        ckpt: &Checkpoint,
        component: Option<&str>,
    ) -> Result<QwenArch> {
        let comp = select_llm_component(ckpt, component)?;
        if comp.tensors.is_empty() {
            return Err(Error::Unsupported(format!(
                "cozytensors component {:?} has 0 tensors (opaque bundled asset; requires cozy-llama)",
                comp.name
            )));
        }
        let (cfg, _) = resolve_cozytensors_config_and_kv(ckpt, comp, false)?;
        Ok(cfg.arch)
    }

    /// Inspect a standalone `.gguf` file's architecture from its header KV metadata only
    /// (zero tensor I/O / zero GPU allocations).
    pub fn inspect_gguf_arch(gguf_path: &Path) -> Result<QwenArch> {
        let file = File::open(gguf_path).map_err(Error::Io)?;
        let mut r = BufReader::new(file);
        let header = parse_gguf_header(&mut r)?;
        let cfg = resolve_gguf_config(gguf_path, &header.kv, &header.tensors)?;
        Ok(cfg.arch)
    }

    /// Load a complete [`NativeTextEncoderService`] directly from a TensorFS `.cozytensors`
    /// [`Checkpoint`] inside `engine`'s existing `varena::GpuMemoryManager` (zero `cozy-llama`
    /// IPC, zero GGUF transcoding).
    ///
    /// Returns [`Error::Unsupported`] cleanly before executing when the checkpoint's format,
    /// architecture, or tokenizer assets are not natively eligible so callers can fall back to
    /// `cozy-llama` safely.
    pub fn from_cozytensors_checkpoint(
        engine: Arc<Engine>,
        ckpt: &Checkpoint,
        component: Option<&str>,
        mut config: NativeTextEncoderConfig,
    ) -> Result<Self> {
        let header = ckpt.header();
        let comp = select_llm_component(ckpt, component)?;
        if comp.tensors.is_empty() {
            return Err(Error::Unsupported(format!(
                "cozytensors component {:?} has 0 tensors (opaque bundled asset; requires cozy-llama)",
                comp.name
            )));
        }

        let (mut cfg, gguf_kv) = resolve_cozytensors_config_and_kv(ckpt, comp, false)?;
        let uses_gguf_keys = comp
            .tensors
            .iter()
            .any(|t| t.key == "token_embd.weight" || t.key.starts_with("blk."));
        if uses_gguf_keys {
            cfg.zero_centered_rmsnorm = false;
        }
        if cfg.arch == QwenArch::Mistral3 {
            // HF `.cozytensors` Mistral-3 is NeoX split-half; GGUF Mistral-3 permutes Q/K to Norm.
            cfg.rope_is_neox = !uses_gguf_keys;
        }

        let (tokenizer, _) = resolve_cozytensors_tokenizer(ckpt, comp, cfg.arch, gguf_kv.as_ref())?;

        let ctx = StepCtx::with_engine(Arc::clone(&engine), config.scratch_capacity_bytes)?;
        let all_chunks_local = !header.chunks.is_empty()
            && (0..header.chunks.len()).all(|i| ckpt.chunk_path(i).is_file());
        let mut bank = if all_chunks_local {
            GgmlWeightBank::load_from_cozytensors_header_with_options(
                &ctx,
                header,
                &comp.name,
                cfg.post_block_norms,
                |chunk_idx| Ok(ckpt.chunk_path(chunk_idx)),
                DirectReaderConfig::default(),
            )?
        } else {
            GgmlWeightBank::load_from_cozytensors_with_reader(
                &ctx,
                header,
                &comp.name,
                cfg.post_block_norms,
                |loc, dst| {
                    ckpt.bytes_into(loc, dst)
                        .map_err(|e| Error::Weights(format!("cozytensors read failed: {e}")))
                },
            )?
        };
        bank.tie_lm_head_to_embed_tokens_if_missing();
        if cfg.arch == QwenArch::Gemma4 && !cfg.attention_k_eq_v {
            let missing_global_v = cfg.layer_attention.iter().enumerate().any(|(i, attn)| {
                matches!(
                    attn,
                    LayerAttentionKind::FullAttention {
                        sliding_window: None,
                        shared_kv_source_layer: None,
                        ..
                    }
                ) && bank.get(&format!("model.layers.{i}.self_attn.k_proj.weight")).is_some()
                    && bank.get(&format!("model.layers.{i}.self_attn.v_proj.weight")).is_none()
            });
            if missing_global_v {
                cfg.attention_k_eq_v = true;
            }
        }

        let loader = WeightLoader::from_persistent_tensors(bank.plain_tensors_map());
        let mut model = QwenLmModel::load(cfg, &loader)?;
        model.ple_scale = bank.ple_scale();
        for (i, layer) in model.layers.iter_mut().enumerate() {
            if layer.layer_scalar.is_none() {
                layer.layer_scalar = bank.layer_scalar(i);
            }
        }
        if has_ggml_ops(&ctx) {
            let _ = bank.fuse_qkv_projections(&ctx, &model.config)?;
        }

        config.te_prefix_key.model_fingerprint = ckpt.id().sha256.clone();
        config.te_prefix_key.max_layer = model.config.num_hidden_layers;
        config.te_prefix_key.quant_lane = bank.quant_summary();

        let mut svc =
            Self::new(engine, Arc::new(model), tokenizer, config).with_ggml_weights(Arc::new(bank));
        svc.vision_source = Some(LazyVisionSource::Cozytensors {
            checkpoint: ckpt.clone(),
            component: component.map(str::to_owned),
        });
        Ok(svc)
    }

    /// Load a complete [`NativeTextEncoderService`] directly from a standalone `.gguf` file
    /// inside `engine`'s existing `varena::GpuMemoryManager` using either a sibling
    /// `tokenizer.json` or the GGUF's embedded BPE vocabulary.
    pub fn from_gguf_file(
        engine: Arc<Engine>,
        gguf_path: &Path,
        mut config: NativeTextEncoderConfig,
    ) -> Result<Self> {
        let file = File::open(gguf_path).map_err(Error::Io)?;
        let mut r = BufReader::new(file);
        let header = parse_gguf_header(&mut r)?;

        let mut cfg = resolve_gguf_config(gguf_path, &header.kv, &header.tensors)?;
        cfg.zero_centered_rmsnorm = false;
        if cfg.arch == QwenArch::Mistral3 {
            // GGUF Mistral-3 Q/K rows are permuted into Norm interleaved order.
            cfg.rope_is_neox = false;
        }

        let (add_bos_kv, add_eos_kv) = (
            header
                .kv
                .get("tokenizer.ggml.add_bos_token")
                .and_then(GgufValue::as_bool),
            header
                .kv
                .get("tokenizer.ggml.add_eos_token")
                .and_then(GgufValue::as_bool),
        );
        let sibling_tok = gguf_path
            .parent()
            .map(|p| p.join("tokenizer.json"))
            .filter(|p| p.is_file())
            .and_then(|p| Tokenizer::from_file(&p).ok());
        let tokenizer: Arc<dyn PromptTokenizer> = if let Some(hf_tok) = sibling_tok {
            let (bos_cfg, eos_cfg) = gguf_path
                .parent()
                .map(|p| p.join("tokenizer_config.json"))
                .filter(|p| p.is_file())
                .and_then(|p| fs::read(&p).ok())
                .map(|b| parse_tokenizer_config_bos_eos(&b))
                .unwrap_or((None, None));
            Arc::new(StrassenTokenizerAdapter::for_arch(
                hf_tok,
                cfg.arch,
                bos_cfg.or(add_bos_kv),
                eos_cfg.or(add_eos_kv),
            ))
        } else if let Ok(qwen_tok) = QwenTokenizer::from_gguf_kv(&header.kv) {
            Arc::new(StrassenTokenizerAdapter::for_arch(
                qwen_tok.inner().clone(),
                cfg.arch,
                add_bos_kv,
                add_eos_kv,
            ))
        } else {
            return Err(Error::Unsupported(format!(
                "GGUF '{}' missing sibling tokenizer.json and embedded GGUF tokenizer metadata",
                gguf_path.display()
            )));
        };

        let ctx = StepCtx::with_engine(Arc::clone(&engine), config.scratch_capacity_bytes)?;
        let mut bank = GgmlWeightBank::new();
        for meta in &header.tensors {
            if is_vision_or_mmproj_tensor_key(&meta.name)
                || meta.name.starts_with("mtp.")
                || is_gemma4_audio_tensor_key(&meta.name)
            {
                continue;
            }
            let gtype = GgmlType::from_raw(meta.ggml_type).ok_or_else(|| {
                Error::Unsupported(format!(
                    "GGUF tensor {:?} uses unsupported ggml_type {}",
                    meta.name, meta.ggml_type
                ))
            })?;
            let mut shape = meta.dims_ggml.clone();
            shape.reverse();
            let ncols = *shape.last().unwrap_or(&1);
            let nrows: usize = shape[..shape.len().saturating_sub(1)]
                .iter()
                .copied()
                .product::<usize>()
                .max(1);
            let row_bytes = gtype.row_bytes(ncols)?;
            let data_bytes = nrows * row_bytes;
            let mut raw = vec![0u8; data_bytes];
            r.seek(SeekFrom::Start(header.data_base + meta.offset))
                .map_err(Error::Io)?;
            r.read_exact(&mut raw).map_err(Error::Io)?;

            let canonical_key = map_gguf_tensor_name_with_options(&meta.name, cfg.post_block_norms);
            if canonical_key == "model.ple_embed.scale"
                && gtype == GgmlType::F32
                && raw.len() >= 4
            {
                let s = f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
                bank.set_ple_scale(s);
                continue;
            }
            if canonical_key == "model.ple_embed.weight"
                && shape.len() == 2
                && (gtype.is_mmvq_mmq_weight()
                    || gtype == GgmlType::F8E4m3
                    || raw.len() > PLE_AUTO_HOST_MIN_BYTES)
            {
                let ple_dt = if gtype.is_mmvq_mmq_weight() {
                    HostPleDType::Ggml(gtype)
                } else {
                    HostPleDType::from_plain_dtype(ggml_plain_dtype(gtype, &meta.name)?)?
                };
                let hp = HostPleTable::new(shape[0], shape[1], ple_dt, bank.ple_scale(), raw)?;
                bank.set_host_ple(hp);
                continue;
            }
            if let Some(prefix) = canonical_key.strip_suffix(".linear_attn.in_proj_ba.weight")
                && shape.len() == 2
                && shape[0].is_multiple_of(2)
            {
                let half_rows = shape[0] / 2;
                let cols = shape[1];
                let half_bytes = half_rows * row_bytes;
                let b_key = format!("{prefix}.linear_attn.in_proj_b.weight");
                let a_key = format!("{prefix}.linear_attn.in_proj_a.weight");
                if gtype.is_mmvq_mmq_weight() {
                    bank.register_ggml_raw(&ctx, b_key, vec![half_rows, cols], gtype, &raw[..half_bytes])?;
                    bank.register_ggml_raw(&ctx, a_key, vec![half_rows, cols], gtype, &raw[half_bytes..2 * half_bytes])?;
                } else {
                    let dt = ggml_plain_dtype(gtype, &meta.name)?;
                    for (k, bytes) in [
                        (b_key, raw[..half_bytes].to_vec()),
                        (a_key, raw[half_bytes..2 * half_bytes].to_vec()),
                    ] {
                        let mut dev = ctx.alloc_persistent([half_rows, cols], dt)?;
                        let host = Tensor::from_host_bytes(bytes, [half_rows, cols], dt)?;
                        copy_into(&ctx, &host, &mut dev)?;
                        bank.register_plain_tensor(k, vec![half_rows, cols], dev)?;
                    }
                }
                continue;
            }
            if let Some(prefix) = canonical_key.strip_suffix(".mlp.experts.gate_up_proj.weight")
                && shape.len() == 3
                && shape[1].is_multiple_of(2)
            {
                let n_exp = shape[0];
                let inter = shape[1] / 2;
                let cols = shape[2];
                let half_exp_bytes = inter * row_bytes;
                let full_exp_bytes = shape[1] * row_bytes;
                let mut gate_raw = vec![0u8; n_exp * half_exp_bytes];
                let mut up_raw = vec![0u8; n_exp * half_exp_bytes];
                for e in 0..n_exp {
                    let src_base = e * full_exp_bytes;
                    let dst_base = e * half_exp_bytes;
                    gate_raw[dst_base..dst_base + half_exp_bytes]
                        .copy_from_slice(&raw[src_base..src_base + half_exp_bytes]);
                    up_raw[dst_base..dst_base + half_exp_bytes].copy_from_slice(
                        &raw[src_base + half_exp_bytes..src_base + full_exp_bytes],
                    );
                }
                let half_shape = vec![n_exp, inter, cols];
                let gate_key = format!("{prefix}.mlp.experts.gate_proj.weight");
                let up_key = format!("{prefix}.mlp.experts.up_proj.weight");
                if gtype.is_mmvq_mmq_weight() {
                    bank.register_ggml_raw_owned(&ctx, gate_key, half_shape.clone(), gtype, gate_raw)?;
                    bank.register_ggml_raw_owned(&ctx, up_key, half_shape, gtype, up_raw)?;
                } else {
                    let dt = ggml_plain_dtype(gtype, &meta.name)?;
                    for (k, bytes) in [(gate_key, gate_raw), (up_key, up_raw)] {
                        let mut dev = ctx.alloc_persistent(half_shape.as_slice(), dt)?;
                        let host = Tensor::from_host_bytes(bytes, half_shape.as_slice(), dt)?;
                        copy_into(&ctx, &host, &mut dev)?;
                        bank.register_plain_tensor(k, half_shape.clone(), dev)?;
                    }
                }
                continue;
            }

            if canonical_key.ends_with(".mlp.shared_expert_gate.weight") && shape.len() == 1 {
                shape = vec![1, shape[0]];
            } else if (canonical_key.ends_with(".linear_attn.conv1d.weight")
                || canonical_key.ends_with(".ple.conv1d.weight"))
                && shape.len() == 3
                && shape[1] == 1
            {
                shape = vec![shape[0], shape[2]];
            } else if shape.len() == 2
                && (canonical_key.ends_with(".hc_attn.norm.weight")
                    || canonical_key.ends_with(".hc_ffn.norm.weight")
                    || canonical_key == "model.output_hc.norm.weight"
                    || canonical_key.ends_with(".nextn.hc_head_norm.weight")
                    || canonical_key.ends_with(".ple.norm_key.weight")
                    || canonical_key.ends_with(".ple.norm_query.weight")
                    || canonical_key.ends_with(".ple.norm_conv.weight"))
            {
                shape = vec![shape[0] * shape[1]];
            } else if canonical_key.ends_with(".layer_scalar") && shape.is_empty() {
                shape = vec![1];
            }

            if gtype.is_mmvq_mmq_weight() && shape.len() >= 2 {
                bank.register_ggml_raw_owned(&ctx, canonical_key, shape, gtype, raw)?;
            } else {
                let dt = ggml_plain_dtype(gtype, &meta.name)?;
                if canonical_key.ends_with(".linear_attn.A_log")
                    && dt == DType::F32
                    && raw.len().is_multiple_of(4)
                {
                    let vals: Vec<f32> = raw
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes(*c))
                        .collect();
                    if !vals.is_empty() && vals.iter().all(|&v| v < 0.0) {
                        let mut converted = Vec::with_capacity(raw.len());
                        for v in vals {
                            let a_log = (-v).max(1e-30_f32).ln();
                            converted.extend_from_slice(&a_log.to_le_bytes());
                        }
                        raw = converted;
                    }
                }
                let mut dev = ctx.alloc_persistent(shape.as_slice(), dt)?;
                let host = Tensor::from_host_bytes(raw, shape.as_slice(), dt)?;
                copy_into(&ctx, &host, &mut dev)?;
                if let Some(layer_idx) = parse_layer_scalar_index(&canonical_key)
                    && let Some(&scalar) = ctx.to_host_f32(&dev)?.first()
                {
                    bank.record_layer_scalar(layer_idx, scalar);
                }
                bank.register_plain_tensor(canonical_key, shape, dev)?;
            }
        }
        bank.tie_lm_head_to_embed_tokens_if_missing();

        let loader = WeightLoader::from_persistent_tensors(bank.plain_tensors_map());
        let mut model = QwenLmModel::load(cfg, &loader)?;
        model.ple_scale = bank.ple_scale();
        for (i, layer) in model.layers.iter_mut().enumerate() {
            if layer.layer_scalar.is_none() {
                layer.layer_scalar = bank.layer_scalar(i);
            }
        }
        if has_ggml_ops(&ctx) {
            let _ = bank.fuse_qkv_projections(&ctx, &model.config)?;
        }

        config.te_prefix_key.model_fingerprint = gguf_path.display().to_string();
        config.te_prefix_key.max_layer = model.config.num_hidden_layers;
        config.te_prefix_key.quant_lane = bank.quant_summary();

        let mut svc =
            Self::new(engine, Arc::new(model), tokenizer, config).with_ggml_weights(Arc::new(bank));
        svc.vision_source = Some(LazyVisionSource::GgufDir {
            gguf_path: gguf_path.to_path_buf(),
        });
        Ok(svc)
    }

    #[inline]
    pub fn model(&self) -> &Arc<QwenLmModel> {
        &self.model
    }

    #[inline]
    pub fn arch(&self) -> QwenArch {
        self.model.config.arch
    }

    pub fn has_native_vision(&self) -> bool {
        self.is_vision_loaded() || match &self.vision_source {
            Some(LazyVisionSource::Cozytensors { checkpoint, .. }) => checkpoint_has_vision_metadata(checkpoint, self.model.config.arch),
            Some(LazyVisionSource::GgufDir { gguf_path }) => find_sibling_mmproj_gguf(gguf_path).is_some(),
            None => false,
        }
    }

    /// True if an attached [`GgmlWeightBank`] holds quantized GGML/FP8/NVFP4 matrices (meaning
    /// `QwenLmModel` contains placeholder linear weights and execution must route via
    /// `prefill_hidden_states_cuda`).
    pub fn has_quantized_ggml_weights(&self) -> bool {
        let Some(ref bank) = self.ggml_weights else {
            return false;
        };
        bank.has_host_ple()
            || bank.keys().any(|k| {
                bank.get(k).is_some_and(|w| {
                    !matches!(w.format, LoadedWeightFormat::Plain { dtype: DType::Bf16 | DType::Fp16 | DType::F32 })
                })
            })
    }

    /// True when this service can execute multimodal image/video prefill injection natively
    /// (supports both Qwen-VL and Gemma-4V towers, lazily loaded on first multimodal call, and
    /// quantized GGML LM weights on CUDA).
    pub fn can_execute_multimodal_natively(&self) -> bool {
        let has_img_tok = self.tokenizer.token_to_id("<|image_pad|>").is_some()
            || self.tokenizer.token_to_id("<|image|>").is_some()
            || self.tokenizer.token_to_id("<image_soft_token>").is_some();
        let weights_ready = !self.has_quantized_ggml_weights() || self.engine.is_cuda() || self.engine.is_metal();
        self.has_native_vision() && has_img_tok && weights_ready
    }

    fn resolve_effective_lora<'a>(&'a self, override_lora: Option<&'a LlmLoraSet>) -> Option<&'a LlmLoraSet> {
        override_lora.or(self.lora.as_deref()).or(self.model.lora.as_deref()).filter(|l| !l.is_empty())
    }

    fn ensure_vision_tower(&self, ctx: &StepCtx) -> Result<ActiveVision<'_>> {
        if let Some(cached) = self.lazy_vision.lock().unwrap_or_else(|e| e.into_inner()).clone() {
            return Ok(ActiveVision::Loaded(cached));
        }
        if let Some(ref v) = self.model.vision { return Ok(ActiveVision::BorrowedQwen(v)); }
        if let Some(ref v) = self.model.gemma4_vision { return Ok(ActiveVision::BorrowedGemma4(v)); }
        let loaded = match &self.vision_source {
            Some(LazyVisionSource::Cozytensors { checkpoint, component }) => {
                load_vision_from_tensorfs_checkpoint(ctx, checkpoint, component.as_deref(), self.model.config.arch)?
            }
            Some(LazyVisionSource::GgufDir { gguf_path }) => {
                let mmproj = find_sibling_mmproj_gguf(gguf_path).ok_or_else(|| {
                    Error::Unsupported("NativeTextEncoderService GGUF has no sibling mmproj*.gguf".into())
                })?;
                if self.model.config.arch == QwenArch::Gemma4 {
                    LoadedVisionTower::Gemma4(Arc::new(Gemma4VisionTower::load_from_mmproj_file(ctx, &mmproj)?))
                } else {
                    LoadedVisionTower::Qwen(Arc::new(QwenVisionTower::load_from_mmproj_file(ctx, &mmproj)?))
                }
            }
            None => return Err(Error::Unsupported("NativeTextEncoderService checkpoint lacks native vision projector weights".into())),
        };
        *self.lazy_vision.lock().unwrap_or_else(|e| e.into_inner()) = Some(loaded.clone());
        Ok(ActiveVision::Loaded(loaded))
    }

    #[inline]
    pub fn total_device_bytes(&self) -> usize {
        self.ggml_weights
            .as_ref()
            .map_or(0, |b| b.total_device_bytes())
    }

    #[inline]
    pub fn te_prefix_key(&self) -> &TePrefixKey {
        &self.config.te_prefix_key
    }

    fn format_prompt(&self, prompt: &str, system_prompt: Option<&str>) -> String {
        match &self.config.chat_template {
            ChatTemplateMode::Raw => match system_prompt {
                Some(sys) if !sys.is_empty() => format!("{sys}\n{prompt}"),
                _ => prompt.to_owned(),
            },
            ChatTemplateMode::QwenChatMl {
                default_system_prompt,
            } => {
                let sys = system_prompt
                    .filter(|s| !s.is_empty())
                    .or(default_system_prompt.as_deref());
                match sys {
                    Some(s) => format!(
                        "<|im_start|>system\n{s}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
                    ),
                    None => format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"),
                }
            }
        }
    }

    fn prepare_text_only_prompt(
        &self,
        req: &TextEncodeRequest,
    ) -> Result<(String, usize, bool, bool)> {
        if let Some(ref mode_raw) = req.qwen3vl_mode {
            match mode_raw.trim().to_ascii_lowercase().as_str() {
                "qwen_image_2" => {
                    let body = if req.prompt.is_empty() {
                        " "
                    } else {
                        req.prompt.as_str()
                    };
                    let formatted = if req.prompt.starts_with(QWEN_IMAGE_2_SYS_PREFIX) {
                        req.prompt.clone()
                    } else {
                        format!(
                            "{QWEN_IMAGE_2_SYS_PREFIX}<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n"
                        )
                    };
                    let drop_idx = if req.drop_idx > 0 {
                        req.drop_idx
                    } else {
                        self.tokenizer
                            .tokenize_with_flags(QWEN_IMAGE_2_SYS_PREFIX, 0, false, true)?
                            .input_ids
                            .len()
                    };
                    return Ok((formatted, drop_idx, false, true));
                }
                "t2va" | "t2va_turbo" | "fl2va" | "fl2va_turbo" | "fl2va_regenerate" | "ref2va"
                | "ref2va_turbo" | "minimax_h3_image" => {
                    let formatted = req.prompt.clone();
                    return Ok((formatted, req.drop_idx, false, true));
                }
                other => {
                    return Err(Error::Unsupported(format!(
                        "unsupported qwen3vl_mode {other:?} in NativeTextEncoderService"
                    )));
                }
            }
        }

        let formatted = self.format_prompt(&req.prompt, req.system_prompt.as_deref());
        Ok((
            formatted,
            req.drop_idx,
            req.add_special_tokens,
            req.parse_special,
        ))
    }

    /// Resolve a [`TextEncodeRequest`] (positive & negative `layer_indices`, HF hidden-state
    /// indexing, `all_layers_count`, `packing`, `include_final_norm`, `pre_final_norm`,
    /// `drop_idx`, `max_layer`, `dtype`) into a concrete [`PrefillExtractSpec`].
    pub fn resolve_extract_spec(&self, req: &TextEncodeRequest) -> Result<PrefillExtractSpec> {
        let n_layers = self.model.config.num_hidden_layers;
        let output_dtype = match req.dtype.as_deref().map(str::trim) {
            None | Some("") | Some("bf16") | Some("BF16") => DType::Bf16,
            Some("f32") | Some("F32") => DType::F32,
            Some(other) => {
                return Err(Error::Unsupported(format!(
                    "NativeTextEncoderService unsupported output dtype {other:?}"
                )));
            }
        };
        let packing = match req.packing.as_deref().map(str::trim) {
            None | Some("") | Some("default") | Some("concat") => HiddenStatePacking::ConcatLastDim,
            Some("gemma_interleaved") => HiddenStatePacking::GemmaInterleaved,
            Some(other) => {
                return Err(Error::Unsupported(format!(
                    "NativeTextEncoderService unsupported packing {other:?}"
                )));
            }
        };

        let mut spec = self.config.default_extract_spec.clone();
        spec.output_dtype = output_dtype;
        spec.drop_prefix_tokens = req.drop_idx;
        spec.packing = packing;

        if req.max_layer == Some(0) || req.pad_multiple == Some(0) {
            return Err(Error::Config(
                "max_layer and pad_multiple must be positive".into(),
            ));
        }
        let explicit = req.all_layers_count.is_some() || !req.layer_indices.is_empty()
            || req.pre_final_norm || req.include_final_norm;
        if let Some(count) = req.all_layers_count {
            if count == 0 || count > n_layers || !req.layer_indices.is_empty() {
                return Err(Error::Config(format!(
                    "all_layers_count must be in 1..={n_layers} and used without layer_indices"
                )));
            }
            spec.extract_embedding = true;
            spec.extract_layers = (0..count).collect();
            spec.hf_hidden_state_index = false;
        } else if !req.layer_indices.is_empty() {
            let limit = n_layers + usize::from(req.hf_hidden_state_index);
            spec.extract_layers = req
                .layer_indices
                .iter()
                .map(|&idx| {
                    let resolved = if idx < 0 {
                        limit.checked_sub(idx.unsigned_abs() as usize)
                    } else {
                        Some(idx as usize).filter(|&i| i < limit)
                    };
                    resolved.ok_or_else(|| {
                        Error::Config(format!(
                            "layer index {idx} out of range for {n_layers}-layer model"
                        ))
                    })
                })
                .collect::<Result<_>>()?;
            spec.extract_embedding = false;
            spec.hf_hidden_state_index = req.hf_hidden_state_index;
        } else if req.pre_final_norm || req.include_final_norm {
            spec.extract_embedding = false;
            spec.extract_layers.clear();
            spec.hf_hidden_state_index = false;
        }
        if explicit {
            spec.include_final_norm = req.include_final_norm;
            spec.pre_final_norm = req.pre_final_norm;
            spec.early_exit_layer = req.max_layer;
        } else if req.max_layer.is_some() {
            spec.early_exit_layer = req.max_layer;
        }
        let plan = LayerCapture::new(&spec, n_layers)?;
        if !req.concat_layers
            && plan.output_count(&spec) > 1
            && spec.packing == HiddenStatePacking::ConcatLastDim
        {
            return Err(Error::Unsupported(
                "NativeTextEncoderService does not support unconcatenated multi-layer row stacking"
                    .into(),
            ));
        }
        spec.early_exit_layer = Some(plan.depth);
        Ok(spec)
    }

    /// Direct stateless prefill from pre-tokenized `token_ids` (+ optional vision injection).
    pub fn encode_with_vision(
        &self,
        token_ids: &[u32],
        vision: Option<&VisionPrefillInjection>,
        spec: &PrefillExtractSpec,
    ) -> Result<PrefillOutput> {
        let _guard = self.exec_lock.lock().unwrap_or_else(|e| e.into_inner());
        let ctx =
            StepCtx::with_engine(Arc::clone(&self.engine), self.config.scratch_capacity_bytes)?;

        let mut out = self.prefill_in(&ctx, token_ids, vision, spec, None)?;
        // The caller cannot retain this private StepCtx. Detach every public tensor
        // before its scratch arena is dropped, reusing the last state when unstacked.
        let persist = |t: &Tensor| -> Result<Tensor> {
            let mut owned = ctx.alloc_persistent(t.dim_vec(), t.dtype())?;
            copy_into(&ctx, t, &mut owned)?;
            Ok(owned)
        };
        for (_, t) in &mut out.per_layer_states {
            *t = persist(t)?;
        }
        out.hidden_states =
            if out.per_layer_states.len() == 1 || spec.packing == HiddenStatePacking::Separate {
                out.per_layer_states
                    .last()
                    .expect("non-empty capture")
                    .1
                    .clone()
            } else {
                persist(&out.hidden_states)?
            };
        Ok(out)
    }

    fn prefill_in(
        &self,
        ctx: &StepCtx,
        token_ids: &[u32],
        vision: Option<&VisionPrefillInjection>,
        spec: &PrefillExtractSpec,
        override_lora: Option<&LlmLoraSet>,
    ) -> Result<PrefillOutput> {
        if token_ids
            .iter()
            .any(|&id| id as usize >= self.model.config.vocab_size)
        {
            return Err(Error::Config(
                "prompt token ID outside model vocabulary".into(),
            ));
        }
        let eff_lora = self.resolve_effective_lora(override_lora);
        if let Some(ref bank) = self.ggml_weights {
            let unsupported = if !has_ggml_ops(ctx) {
                Some("missing GPU GGML backend")
            } else if bank.keys().any(|k| {
                bank.get(k).is_some_and(|w| {
                    matches!(
                        w.format,
                        LoadedWeightFormat::Fp8Rowwise
                            | LoadedWeightFormat::Nvfp4
                            | LoadedWeightFormat::Plain {
                                dtype: DType::Fp8E4m3
                            }
                    )
                })
            }) {
                Some("FP8/NVFP4 weights are unsupported in native TE")
            } else {
                cuda_ggml_prefill_unsupported_reason(&self.model.config, token_ids.len())
            };
            match unsupported {
                None => {
                    return encode_cuda_ggml_prefill(
                        ctx,
                        &self.model,
                        bank,
                        token_ids,
                        vision,
                        eff_lora,
                        spec,
                    );
                }
                Some(reason) if self.has_quantized_ggml_weights() => {
                    return Err(Error::Unsupported(format!(
                        "native text prefill unsupported for {}: {reason}",
                        self.model.config.arch.as_str()
                    )));
                }
                Some(_) => {}
            }
        }
        if let Some(lora) = eff_lora {
            return encode_plain_prefill_with_lora(ctx, &self.model, token_ids, vision, Some(lora), spec);
        }
        self.prefill
            .encode_hidden_states(ctx, &self.model, token_ids, vision, spec)
    }

    /// Encode pre-tokenized `token_ids` into a host [`TextEncodeOutput`] with optional attention mask.
    pub fn encode_tokens(
        &self,
        token_ids: &[u32],
        attention_mask: Option<Vec<u8>>,
        spec: &PrefillExtractSpec,
    ) -> Result<TextEncodeOutput> {
        self.encode_tokens_with_options(
            token_ids,
            attention_mask,
            None,
            spec,
            None,
            false,
            None,
            None,
        )
        .map(|(out, _)| out)
    }

    /// Encode text + optional RGB images into hidden states, MiniMax-H3 modality tags (`0` = text,
    /// `1` = visual), merged grids, and post-prefill decode RoPE offset. Lazily loads vision weights
    /// ONLY when `images` is non-empty (never eagerly on text-only prompts).
    pub fn encode_multimodal(
        &self, text: &str, images: &[VisionRgbImage], spec: &PrefillExtractSpec, lora: Option<Arc<LlmLoraSet>>,
    ) -> Result<MultimodalEncodeOutput> {
        if images.is_empty() {
            let tok = self.tokenizer.tokenize_with_flags(text, 0, true, true)?;
            let (output, _) = self.encode_tokens_with_options(
                &tok.input_ids, Some(tok.attention_mask), None, spec, None, true, None, lora.as_deref(),
            )?;
            let modality_tags = vec![0u8; output.token_count];
            return Ok(MultimodalEncodeOutput { output, modality_tags, merged_grids: Vec::new(), next_rope_pos: tok.input_ids.len() });
        }
        let ctx = StepCtx::with_engine(Arc::clone(&self.engine), self.config.scratch_capacity_bytes)?;
        let tower = self.ensure_vision_tower(&ctx)?;
        let (tok, injection, merged_grids) = if let Some(vt) = tower.as_qwen() {
            self.build_qwen_multimodal_inputs(&ctx, vt, text, images, true)?
        } else {
            self.build_gemma4_multimodal_inputs(&ctx, tower.as_gemma4().expect("vision tower"), text, images, true)?
        };
        let next_rope_pos = next_rope_pos_after_prefill(tok.input_ids.len(), 0, Some(&injection))?;
        let mut full_tags = vec![0u8; tok.input_ids.len()];
        for &idx in &injection.image_pad_indices { if idx < full_tags.len() { full_tags[idx] = 1; } }
        let (output, _) = self.encode_tokens_with_options(
            &tok.input_ids, Some(tok.attention_mask), Some(&injection), spec, None, true, None, lora.as_deref(),
        )?;
        let mut modality_tags = full_tags.get(spec.drop_prefix_tokens..).unwrap_or(&[]).to_vec();
        modality_tags.resize(output.token_count, 0);
        Ok(MultimodalEncodeOutput { output, modality_tags, merged_grids, next_rope_pos })
    }

    fn build_qwen_multimodal_inputs(
        &self, ctx: &StepCtx, vt: &QwenVisionTower, text: &str, images: &[VisionRgbImage], add_special: bool,
    ) -> Result<(TokenizedPrompt, VisionPrefillInjection, Vec<(usize, usize, usize)>)> {
        let image_pad_id = self.tokenizer.token_to_id("<|image_pad|>")
            .ok_or_else(|| Error::Unsupported("tokenizer missing `<|image_pad|>` for Qwen-VL".into()))?;
        let prep = preprocess_still_images(images, vt.config())?;
        let counts: Vec<usize> = prep.merged_grids.iter().map(|&(t, h, w)| t * h * w).collect();
        let expanded = expand_image_placeholders(text, &counts, "<|vision_start|>", "<|image_pad|>", "<|vision_end|>")?;
        let tok = self.tokenizer.tokenize_with_flags(&expanded, 0, add_special, true)?;
        let vis_out = vt.encode_vision(ctx, &prep.patch_batch)?;
        let merged = vis_out.merged_grids.clone();
        let inj = build_vision_prefill_injection(&tok.input_ids, Some(image_pad_id), self.tokenizer.token_to_id("<|video_pad|>"), vis_out)?;
        Ok((tok, inj, merged))
    }

    fn build_gemma4_multimodal_inputs(
        &self, ctx: &StepCtx, gt: &Gemma4VisionTower, text: &str, images: &[VisionRgbImage], add_special: bool,
    ) -> Result<(TokenizedPrompt, VisionPrefillInjection, Vec<(usize, usize, usize)>)> {
        let (img_tok_str, img_tok_id) = self.tokenizer.token_to_id("<|image|>").map(|id| ("<|image|>", id))
            .or_else(|| self.tokenizer.token_to_id("<image_soft_token>").map(|id| ("<image_soft_token>", id)))
            .ok_or_else(|| Error::Unsupported("tokenizer missing `<|image|>` / `<image_soft_token>` for Gemma-4V".into()))?;
        let prep = preprocess_gemma4v_images(images, &gt.config, None)?;
        let counts: Vec<usize> = prep.merged_grids.iter().map(|&(t, h, w)| t * h * w).collect();
        let expanded = expand_image_placeholders(text, &counts, "", img_tok_str, "")?;
        let tok = self.tokenizer.tokenize_with_flags(&expanded, 0, add_special, true)?;
        let vis_out = gt.encode_patches(ctx, &prep.patch_batch)?;
        let merged = vis_out.merged_grids.clone();
        let inj = build_gemma4v_prefill_injection(&tok.input_ids, img_tok_id, vis_out)?;
        Ok((tok, inj, merged))
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_tokens_with_options(
        &self,
        token_ids: &[u32],
        attention_mask: Option<Vec<u8>>,
        vision: Option<&VisionPrefillInjection>,
        spec: &PrefillExtractSpec,
        pad_multiple: Option<usize>,
        return_image_pad_mask: bool,
        max_tokens_cap: Option<usize>,
        override_lora: Option<&LlmLoraSet>,
    ) -> Result<(TextEncodeOutput, Vec<u8>)> {
        let _guard = self.exec_lock.lock().unwrap_or_else(|e| e.into_inner());
        let ctx =
            StepCtx::with_engine(Arc::clone(&self.engine), self.config.scratch_capacity_bytes)?;

        let real_len = if let Some(ref mask) = attention_mask {
            let n = mask.iter().take_while(|&&v| v == 1).count();
            if mask.len() != token_ids.len() || n == 0 || mask[n..].iter().any(|&v| v != 0) {
                return Err(Error::Config(
                    "expected a nonempty right-padded binary attention mask matching token IDs"
                        .into(),
                ));
            }
            n
        } else {
            token_ids.len()
        };
        if vision.is_some() && real_len != token_ids.len() {
            return Err(Error::Unsupported("padded multimodal prefill".into()));
        }
        // Match cozy-llama: truncate real input, pad its full width, then trim the prefix.
        let mult = pad_multiple.unwrap_or(1);
        let padded_len = token_ids
            .len()
            .div_ceil(mult)
            .saturating_mul(mult)
            .min(max_tokens_cap.unwrap_or(usize::MAX));
        if padded_len < real_len || spec.drop_prefix_tokens >= real_len {
            return Err(Error::Config(
                "prefix or token cap leaves no valid conditioning".into(),
            ));
        }
        let prefill_out = self.prefill_in(&ctx, &token_ids[..real_len], vision, spec, override_lora)?;
        let mut shape = prefill_out.hidden_states.shape().to_vec();
        let mut hidden_states = ctx.to_host_f32(&prefill_out.hidden_states)?;
        let out_seq_len = padded_len - spec.drop_prefix_tokens;
        let out_dim = shape[2];
        shape[1] = out_seq_len;
        let len = out_seq_len
            .checked_mul(out_dim)
            .ok_or_else(|| Error::Config("padded output size overflow".into()))?;
        hidden_states
            .try_reserve_exact(len - hidden_states.len())
            .map_err(|_| Error::Config("padded output too large".into()))?;
        hidden_states.resize(len, 0.0);
        let trimmed_mask = (attention_mask.is_some() || pad_multiple.is_some()).then(|| {
            let mut mask = vec![1u8; prefill_out.seq_len];
            mask.resize(out_seq_len, 0);
            mask
        });
        let image_pad_mask = return_image_pad_mask.then(|| {
            let pad_id = self
                .tokenizer
                .token_to_id("<|image_pad|>")
                .or_else(|| self.tokenizer.token_to_id("<|image|>"))
                .or_else(|| self.tokenizer.token_to_id("<image_soft_token>"));
            let mut mask = prefill_out
                .image_pad_mask
                .iter()
                .zip(&token_ids[spec.drop_prefix_tokens..real_len])
                .map(|(&v, &id)| v != 0 || Some(id) == pad_id)
                .collect::<Vec<_>>();
            mask.resize(out_seq_len, false);
            mask
        });

        // Derive per-token modality tags matching `cozy-llama` (`0` = vision, `1` = text):
        // mark all injected vision pad slots AND adjacent `<|vision_start|>`/`<|vision_end|>`
        // boundary delimiters as `0u8`, then slice identically to `drop_prefix_tokens`.
        let mut full_tags = vec![1u8; real_len];
        if let Some(vis) = vision {
            let vision_start_id = self.tokenizer.token_to_id("<|vision_start|>");
            let vision_end_id = self.tokenizer.token_to_id("<|vision_end|>");
            for &idx in &vis.image_pad_indices {
                if idx < real_len {
                    full_tags[idx] = 0;
                }
            }
            for &idx in &vis.image_pad_indices {
                if idx > 0
                    && idx < real_len
                    && vision_start_id.is_some_and(|id| token_ids[idx - 1] == id)
                {
                    full_tags[idx - 1] = 0;
                }
                if idx + 1 < real_len
                    && vision_end_id.is_some_and(|id| token_ids[idx + 1] == id)
                {
                    full_tags[idx + 1] = 0;
                }
            }
        }
        let mut token_tags = full_tags[spec.drop_prefix_tokens..real_len].to_vec();
        token_tags.resize(out_seq_len, 1u8);

        let pooled = self.config.include_pooled_last_token.then(|| {
            let end = prefill_out.seq_len * out_dim;
            hidden_states[end - out_dim..end].to_vec()
        });

        Ok((
            TextEncodeOutput {
                hidden_states,
                hidden_states_bf16: None,
                shape,
                attention_mask: trimmed_mask,
                image_pad_mask,
                pooled,
                token_count: out_seq_len,
            },
            token_tags,
        ))
    }

    fn validate_conditioning(req: &TextEncodeRequest) -> Result<()> {
        if req.negative_prompt.as_ref().is_some_and(|s| !s.is_empty()) {
            return Err(Error::Unsupported(
                "encode negative conditioning separately".into(),
            ));
        }
        if !req.images.is_empty() && (!req.references.is_empty() || req.qwen3vl_mode.is_some()) {
            return Err(Error::Unsupported(
                "inline images cannot be mixed with ordered reference modes".into(),
            ));
        }
        if req.pad_multiple.is_some() && (!req.images.is_empty() || !req.references.is_empty()) {
            return Err(Error::Unsupported(
                "right-padding with visual references".into(),
            ));
        }
        if req.system_prompt.as_deref().is_some_and(|s| !s.is_empty())
            && (req.qwen3vl_mode.is_some() || !req.references.is_empty())
        {
            return Err(Error::Unsupported(
                "system prompt with a fixed multimodal template".into(),
            ));
        }
        if !req.references.is_empty() {
            let mode = req.qwen3vl_mode.as_deref().unwrap_or("ref2va");
            let images_only = req.references.iter().all(|r| matches!(r, TextEncodeRefMedia::Image(_)));
            match mode.trim().to_ascii_lowercase().as_str() {
                "ref2va" | "ref2va_turbo" => {}
                "fl2va" | "fl2va_turbo" | "fl2va_regenerate" | "minimax_h3_image"
                | "qwen_image_2" if images_only => {}
                _ => {
                    return Err(Error::Unsupported(format!(
                        "unsupported reference types for qwen3vl_mode {mode:?}"
                    )));
                }
            }
        }
        Ok(())
    }

    fn encode_multimodal_request(
        &self,
        req: &TextEncodeRequest,
        spec: &PrefillExtractSpec,
    ) -> Result<(TextEncodeOutput, Vec<u8>)> {
        let ctx = StepCtx::with_engine(Arc::clone(&self.engine), self.config.scratch_capacity_bytes)?;
        let tower = self.ensure_vision_tower(&ctx)?;
        if let Some(gt) = tower.as_gemma4() {
            if !req.references.is_empty() {
                return Err(Error::Unsupported("Gemma-4V native TE supports inline images only".into()));
            }
            let rgb_imgs: Vec<VisionRgbImage> = req.images.iter()
                .map(|img| VisionRgbImage::new(img.width, img.height, img.rgb.clone()))
                .collect::<Result<_>>()?;
            let formatted = self.format_prompt(&req.prompt, req.system_prompt.as_deref());
            let (tok, inj, _) = self.build_gemma4_multimodal_inputs(&ctx, gt, &formatted, &rgb_imgs, req.add_special_tokens)?;
            if req.max_tokens > 0 && tok.input_ids.len() > req.max_tokens {
                return Err(Error::Unsupported("multimodal prompt exceeds native token budget".into()));
            }
            return self.encode_tokens_with_options(
                &tok.input_ids, Some(tok.attention_mask), Some(&inj), spec, req.pad_multiple,
                req.return_image_pad_mask, (req.max_tokens > 0).then_some(req.max_tokens), None,
            );
        }
        let vision_tower = tower.as_qwen().expect("Qwen vision tower");
        let Some(image_pad_id) = self.tokenizer.token_to_id("<|image_pad|>") else {
            return Err(Error::Unsupported(
                "NativeTextEncoderService tokenizer missing `<|image_pad|>` token for multimodal injection"
                    .into(),
            ));
        };
        let video_pad_id = self.tokenizer.token_to_id("<|video_pad|>");
        let vcfg = vision_tower.config();
        if req.references.iter().any(|r| matches!(r, TextEncodeRefMedia::Video(vid)
            if video_pad_id.is_none() || vid.temporal_patch != vcfg.temporal_patch_size
        )) {
            return Err(Error::Unsupported("missing video pad token or incompatible temporal patch".into()));
        }

        // Preprocess images / references into a unified VisionPatchBatch + per-item pad-token expansion.
        let mut all_patch_values: Vec<f32> = Vec::new();
        let mut all_grid_thw: Vec<(usize, usize, usize)> = Vec::new();
        let mut merged_counts: Vec<(usize, bool)> = Vec::new(); // (n_merged_tokens, is_video)
        let mut prompt_with_markers = String::new();
        let mut resolved_drop_idx = req.drop_idx;

        if !req.images.is_empty() {
            let rgb_imgs: Vec<VisionRgbImage> = req
                .images
                .iter()
                .map(|img| VisionRgbImage::new(img.width, img.height, img.rgb.clone()))
                .collect::<Result<Vec<_>>>()?;
            let prep = preprocess_still_images(&rgb_imgs, vcfg)?;
            all_patch_values.extend(prep.patch_batch.patch_values);
            all_grid_thw.extend(prep.patch_batch.grid_thw);
            for &(gt, gh, gw) in &prep.merged_grids {
                merged_counts.push((gt * gh * gw, false));
            }
            prompt_with_markers = self.format_prompt(&req.prompt, req.system_prompt.as_deref());
        } else {
            let mode = req
                .qwen3vl_mode
                .as_deref()
                .map(|m| m.trim().to_ascii_lowercase())
                .unwrap_or_else(|| "ref2va".to_owned());
            let mut audio_idx = 0usize;
            let mut pic_idx = 0usize;
            let mut vid_idx = 0usize;

            if mode == "qwen_image_2" {
                prompt_with_markers.push_str(QWEN_IMAGE_2_SYS_PREFIX);
                prompt_with_markers.push_str("<|im_start|>user\n");
                if resolved_drop_idx == 0 {
                    resolved_drop_idx = self
                        .tokenizer
                        .tokenize_with_flags(QWEN_IMAGE_2_SYS_PREFIX, 0, false, true)?
                        .input_ids
                        .len();
                }
            }

            for r in &req.references {
                match r {
                    TextEncodeRefMedia::Audio => {
                        audio_idx += 1;
                        prompt_with_markers.push_str(&format!("<Audio {audio_idx}>: "));
                    }
                    TextEncodeRefMedia::Image(img) => {
                        pic_idx += 1;
                        let rgb = VisionRgbImage::new(img.width, img.height, img.rgb.clone())?;
                        let prep = preprocess_still_images(&[rgb], vcfg)?;
                        all_patch_values.extend(prep.patch_batch.patch_values);
                        all_grid_thw.extend(prep.patch_batch.grid_thw);
                        let (gt, gh, gw) = prep.merged_grids[0];
                        merged_counts.push((gt * gh * gw, false));

                        if mode == "qwen_image_2" {
                            if pic_idx > 1 {
                                prompt_with_markers.push(' ');
                            }
                            prompt_with_markers.push_str(&format!("<image{pic_idx}>{DEFAULT_MEDIA_MARKER}"));
                        } else if mode == "minimax_h3_image" {
                            prompt_with_markers.push_str(&format!("Picture {pic_idx}: {DEFAULT_MEDIA_MARKER}"));
                        } else {
                            prompt_with_markers.push_str(&format!("<Picture {pic_idx}>: {DEFAULT_MEDIA_MARKER}"));
                        }
                    }
                    TextEncodeRefMedia::Video(vid) => {
                        if vid.has_audio {
                            audio_idx += 1;
                            prompt_with_markers.push_str(&format!("<Audio {audio_idx}>: "));
                        }
                        vid_idx += 1;
                        prompt_with_markers.push_str(&format!("<Video {vid_idx}>: "));
                        let rgb_frames: Vec<VisionRgbImage> = vid
                            .frames
                            .iter()
                            .map(|f| VisionRgbImage::new(f.width, f.height, f.rgb.clone()))
                            .collect::<Result<Vec<_>>>()?;
                        let (padded_indices, block_ts) = if let Some(src_fps) = vid.source_fps {
                            let sched = sample_video_condition_frames(
                                rgb_frames.len(),
                                src_fps,
                                vid.sample_fps,
                                vid.temporal_patch,
                            )?;
                            (sched.padded_frame_indices, sched.block_timestamps)
                        } else {
                            video_block_timestamps_from_frames(
                                rgb_frames.len(),
                                vid.sample_fps,
                                vid.temporal_patch,
                                vid.timestamps_sec.as_deref(),
                            )?
                        };
                        let t_p = vid.temporal_patch;
                        for (pair_idx, &ts) in block_ts.iter().enumerate() {
                            let pair_frames = &padded_indices[pair_idx * t_p..(pair_idx + 1) * t_p];
                            let prep = preprocess_video_frames(&rgb_frames, pair_frames, vcfg)?;
                            all_patch_values.extend(prep.patch_batch.patch_values);
                            all_grid_thw.extend(prep.patch_batch.grid_thw);
                            let (gt, gh, gw) = prep.merged_grids[0];
                            merged_counts.push((gt * gh * gw, true));
                            prompt_with_markers.push_str(&format!(
                                "{}{DEFAULT_MEDIA_MARKER}",
                                format_qwen3vl_timestamp(ts)
                            ));
                        }
                    }
                }
            }

            let body = if mode == "qwen_image_2" && req.prompt.is_empty() {
                " "
            } else {
                req.prompt.as_str()
            };
            if mode == "qwen_image_2" {
                prompt_with_markers.push_str(&format!("{body}<|im_end|>\n<|im_start|>assistant\n"));
            } else {
                prompt_with_markers.push_str(body);
            }
        }

        // Expand each `<__media__>` marker into exact `<|vision_start|><|image_pad|>...<|vision_end|>`.
        let mut expanded = String::with_capacity(prompt_with_markers.len() + 256);
        let parts: Vec<&str> = prompt_with_markers.split(DEFAULT_MEDIA_MARKER).collect();
        if parts.len() != merged_counts.len() + 1 {
            return Err(Error::Config(format!(
                "NativeTextEncoderService media marker count ({}) != vision media count ({})",
                parts.len().saturating_sub(1),
                merged_counts.len()
            )));
        }
        for (i, part) in parts.iter().enumerate() {
            expanded.push_str(part);
            if let Some(&(n_vis, is_vid)) = merged_counts.get(i) {
                let pad_tok = if is_vid && video_pad_id.is_some() {
                    "<|video_pad|>"
                } else {
                    "<|image_pad|>"
                };
                expanded.push_str("<|vision_start|>");
                for _ in 0..n_vis {
                    expanded.push_str(pad_tok);
                }
                expanded.push_str("<|vision_end|>");
            }
        }

        // Truncating expanded placeholders can silently remove conditioning.
        let tokenized = self.tokenizer.tokenize_with_flags(
            &expanded, 0, !req.images.is_empty() && req.add_special_tokens, true,
        )?;
        if req.max_tokens > 0 && tokenized.input_ids.len() > req.max_tokens {
            return Err(Error::Unsupported("multimodal prompt exceeds native token budget".into()));
        }
        let vis_out = vision_tower.encode_vision(
            &ctx,
            &VisionPatchBatch {
                patch_values: all_patch_values,
                grid_thw: all_grid_thw,
            },
        )?;
        let injection = build_vision_prefill_injection(
            &tokenized.input_ids,
            Some(image_pad_id),
            video_pad_id,
            vis_out,
        )?;

        let mut eff_spec = spec.clone();
        eff_spec.drop_prefix_tokens = resolved_drop_idx;

        self.encode_tokens_with_options(
            &tokenized.input_ids,
            Some(tokenized.attention_mask),
            Some(&injection),
            &eff_spec,
            req.pad_multiple,
            req.return_image_pad_mask,
            (req.max_tokens > 0).then_some(req.max_tokens),
            None,
        )
    }

    /// Encode `req` returning both hidden states and per-token modality tags (`0` = vision token,
    /// `1` = text token, length == `output.token_count` after `drop_idx` slicing), matching
    /// `cozy-llama`'s `token_tags` contract (`LlmClientTextEncoder::encode_with_tags`, `minimax-h3`).
    pub fn encode_with_tags(
        &self,
        req: &TextEncodeRequest,
    ) -> strassen_model::Result<(TextEncodeOutput, Vec<u8>)> {
        Self::validate_conditioning(req).map_err(ModelError::Strassen)?;
        if req.empty_prompt_zeros && req.prompt.is_empty() && req.images.is_empty() && req.references.is_empty() {
            let dim = req.expected_hidden_dim.unwrap_or(self.model.config.hidden_size);
            return Ok((
                TextEncodeOutput {
                    hidden_states: vec![0.0_f32; dim],
                    hidden_states_bf16: None,
                    shape: vec![1, 1, dim],
                    attention_mask: Some(vec![1u8]),
                    image_pad_mask: req.return_image_pad_mask.then(|| vec![false]),
                    pooled: self
                        .config
                        .include_pooled_last_token
                        .then(|| vec![0.0_f32; dim]),
                    token_count: 1,
                },
                vec![1u8],
            ));
        }

        let mut spec = self
            .resolve_extract_spec(req)
            .map_err(ModelError::Strassen)?;

        let (out, tags) = if !req.images.is_empty() || !req.references.is_empty() {
            self.encode_multimodal_request(req, &spec)
                .map_err(ModelError::Strassen)?
        } else {
            let (formatted, resolved_drop_idx, add_special, parse_special) = self
                .prepare_text_only_prompt(req)
                .map_err(ModelError::Strassen)?;
            spec.drop_prefix_tokens = resolved_drop_idx;
            let tokenized = self
                .tokenizer
                .tokenize_with_flags(&formatted, req.max_tokens, add_special, parse_special)
                .map_err(|e| ModelError::TextEncoder(e.to_string()))?;
            self.encode_tokens_with_options(
                &tokenized.input_ids,
                Some(tokenized.attention_mask),
                None,
                &spec,
                req.pad_multiple,
                req.return_image_pad_mask,
                (req.max_tokens > 0).then_some(req.max_tokens),
                None,
            )
            .map_err(ModelError::Strassen)?
        };

        if let Some(expected_dim) = req.expected_hidden_dim {
            let actual_dim = out.shape.last().copied().unwrap_or(0);
            if actual_dim != expected_dim {
                return Err(ModelError::TextEncoder(format!(
                    "NativeTextEncoderService hidden dim {actual_dim} != expected {expected_dim}"
                )));
            }
        }
        debug_assert_eq!(tags.len(), out.token_count);
        Ok((out, tags))
    }
}

impl TextEncoderService for NativeTextEncoderService {
    fn encode(&self, req: &TextEncodeRequest) -> strassen_model::Result<TextEncodeOutput> {
        NativeTextEncoderService::encode_with_tags(self, req).map(|(out, _)| out)
    }

    fn encode_with_tags(
        &self,
        req: &TextEncodeRequest,
    ) -> strassen_model::Result<(TextEncodeOutput, Vec<u8>)> {
        NativeTextEncoderService::encode_with_tags(self, req)
    }

    fn supports_layer_extraction(&self) -> bool {
        true
    }
}

/// Detect model-config features that `prefill_hidden_states_cuda` does not execute identically yet.
fn cuda_ggml_prefill_unsupported_reason(_cfg: &QwenLmConfig, _seq_len: usize) -> Option<&'static str> {
    None
}

fn encode_cuda_ggml_prefill(
    ctx: &StepCtx, model: &QwenLmModel, bank: &GgmlWeightBank, token_ids: &[u32],
    vision: Option<&VisionPrefillInjection>, lora: Option<&LlmLoraSet>, spec: &PrefillExtractSpec,
) -> Result<PrefillOutput> {
    let seq_len = token_ids.len();
    if seq_len == 0 || spec.drop_prefix_tokens >= seq_len {
        return Err(Error::Config("encode_cuda_ggml_prefill invalid token_ids or drop_prefix_tokens".into()));
    }
    let mut capture = LayerCapture::new(spec, model.layers.len())?;
    let h = prefill_selected_cuda_with_vision_and_lora(ctx, model, bank, token_ids, vision, lora, &mut capture)?;
    let mut mask = vec![0u8; seq_len];
    if let Some(vis) = vision { for &p in &vis.image_pad_indices { if p < seq_len { mask[p] = 1; } } }
    capture.finish(ctx, model, &h, spec, &mask)
}

fn encode_plain_prefill_with_lora(
    ctx: &StepCtx, model: &QwenLmModel, token_ids: &[u32],
    vision: Option<&VisionPrefillInjection>, lora: Option<&LlmLoraSet>, spec: &PrefillExtractSpec,
) -> Result<PrefillOutput> {
    let seq_len = token_ids.len();
    if seq_len == 0 || spec.drop_prefix_tokens >= seq_len {
        return Err(Error::Config("invalid prefill token_ids or drop_prefix_tokens".into()));
    }
    let mut capture = LayerCapture::new(spec, model.layers.len())?;
    let mut h = model.embed_tokens_forward(ctx, token_ids)?;
    let mut mask = vec![0u8; seq_len];
    if let Some(vis) = vision {
        inject_vision_embeds_in_place(ctx, &mut h, vis)?;
        for &p in &vis.image_pad_indices { if p < seq_len { mask[p] = 1; } }
    }
    capture.record(ctx, 0, &h)?;
    let (mut shared_kv, pos3) = (vec![None; model.layers.len()], vision.and_then(|v| v.mrope_positions.as_ref()));
    if model.config.has_hyper_connections() {
        let mut res_hc = hc_init_streams(ctx, &h, model.config.hyper_connection_count)?;
        for i in 0..capture.depth {
            model.forward_layer_prefill_hc_with_lora(ctx, &model.layers[i], &mut res_hc, token_ids, pos3, &mut shared_kv, lora)?;
            if let Some(vis) = vision && let Some(ds) = vis.deepstack_features.get(i) {
                inject_deepstack_hc_in_place(ctx, &mut res_hc, &vis.image_pad_indices, ds)?;
            }
            if capture.wants(i + 1) {
                let mean = hc_stream_mean(ctx, &res_hc)?;
                capture.record(ctx, i + 1, &mean)?;
            }
        }
        return capture.finish(ctx, model, &res_hc, spec, &mask);
    }
    for i in 0..capture.depth {
        model.forward_layer_prefill_with_lora(ctx, &model.layers[i], &mut h, token_ids, pos3, &mut shared_kv, lora)?;
        if let Some(vis) = vision && let Some(ds) = vis.deepstack_features.get(i) {
            inject_deepstack_in_place(ctx, &mut h, &vis.image_pad_indices, ds)?;
        }
        capture.record(ctx, i + 1, &h)?;
    }
    capture.finish(ctx, model, &h, spec, &mask)
}

pub(crate) fn expand_image_placeholders(text: &str, counts: &[usize], prefix: &str, tok: &str, suffix: &str) -> Result<String> {
    let mut out = String::with_capacity(text.len() + 256);
    if text.contains(DEFAULT_MEDIA_MARKER) {
        let parts: Vec<&str> = text.split(DEFAULT_MEDIA_MARKER).collect();
        if parts.len() != counts.len() + 1 {
            return Err(Error::Config(format!("media marker count ({}) != image count ({})", parts.len().saturating_sub(1), counts.len())));
        }
        for (i, part) in parts.iter().enumerate() {
            out.push_str(part);
            if let Some(&n) = counts.get(i) { out.push_str(prefix); for _ in 0..n { out.push_str(tok); } out.push_str(suffix); }
        }
        return Ok(out);
    }
    let (existing, total) = (text.matches(tok).count(), counts.iter().sum::<usize>());
    if existing == total && total > 0 { return Ok(text.to_owned()); }
    if existing == counts.len() && !counts.is_empty() {
        for (i, part) in text.split(tok).enumerate() {
            out.push_str(part);
            if let Some(&n) = counts.get(i) { for _ in 0..n { out.push_str(tok); } }
        }
        return Ok(out);
    }
    for &n in counts { out.push_str(prefix); for _ in 0..n { out.push_str(tok); } out.push_str(suffix); }
    out.push_str(text);
    Ok(out)
}

pub(crate) fn find_sibling_mmproj_gguf(gguf_path: &Path) -> Option<PathBuf> {
    let mut cs: Vec<PathBuf> = fs::read_dir(gguf_path.parent()?).ok()?.filter_map(|e| Some(e.ok()?.path()))
        .filter(|p| p.is_file() && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
            let l = n.to_ascii_lowercase(); l.contains("mmproj") && l.ends_with(".gguf")
        })).collect();
    cs.sort();
    cs.into_iter().next()
}

fn is_mmproj_asset(name: &str) -> bool { let l = name.to_ascii_lowercase(); l.contains("mmproj") && l.ends_with(".gguf") }

pub(crate) fn checkpoint_has_vision_metadata(ckpt: &Checkpoint, arch: QwenArch) -> bool {
    ckpt.components().iter().any(|c| c.assets.keys().any(|k| is_mmproj_asset(k)) || c.tensors.iter().any(|t| {
        if arch == QwenArch::Gemma4 { map_gemma4v_tensor_key(&t.key).is_some() }
        else { let k = strip_base_layer_alias(&t.key); k.starts_with("model.visual.") || k.starts_with("visual.") || k == "v.patch_embd.weight" }
    }))
}

pub(crate) fn load_vision_from_tensorfs_checkpoint(
    ctx: &StepCtx, ckpt: &Checkpoint, comp_name: Option<&str>, arch: QwenArch,
) -> Result<LoadedVisionTower> {
    let comps: Vec<&CozyComponent> = comp_name.and_then(|n| ckpt.component(n).ok()).into_iter().chain(ckpt.components()).collect();
    for c in &comps {
        if let Some(asset) = c.assets.keys().find(|k| is_mmproj_asset(k)) {
            let bytes = ckpt.asset(&c.name, asset).map_err(|e| Error::Weights(format!("mmproj asset read: {e}")))?;
            return Ok(if arch == QwenArch::Gemma4 {
                LoadedVisionTower::Gemma4(Arc::new(Gemma4VisionTower::load_from_mmproj_bytes(ctx, &bytes)?))
            } else {
                LoadedVisionTower::Qwen(Arc::new(QwenVisionTower::load_from_mmproj_bytes(ctx, &bytes)?))
            });
        }
    }
    if arch == QwenArch::Gemma4 {
        let comp = comps.into_iter().find(|c| c.tensors.iter().any(|t| map_gemma4v_tensor_key(&t.key).is_some()))
            .ok_or_else(|| Error::Unsupported("checkpoint lacks Gemma-4V vision weights".into()))?;
        let pos_hint = comp.tensors.iter().find_map(|t| (map_gemma4v_tensor_key(&t.key)?.0 == "patch_embedder.position_embedding_table").then(|| t.shape.get(1).map(|&v| v as usize)).flatten());
        let cfg = Gemma4VisionConfig::from_cozytensors_config(
            &comp.config, pos_hint, comp.tensors.iter().any(|t| t.key.ends_with(".input_max")),
            comp.tensors.iter().any(|t| t.key.ends_with("std_scale") || t.key.ends_with("std_bias")),
        )?;
        let (mut tensors, mut scalars) = (BTreeMap::new(), BTreeMap::new());
        for t in &comp.tensors {
            let Some((canon, needs_planar)) = map_gemma4v_tensor_key(&t.key) else { continue };
            let raw = ckpt.read(&comp.name, &t.key).map_err(|e| Error::Weights(format!("read `{}`: {e}", t.key)))?;
            let vals = decode_cozy_float_bytes(&t.dtype, &raw, &t.key)?;
            let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
            if canon == "patch_embedder.input_proj.weight" {
                let planar = if needs_planar { patch_rgb_hwc_to_planar(&vals, cfg.hidden_size, cfg.patch_size)? } else { vals };
                tensors.insert(canon, ctx.from_host_f32_as_bf16(&planar, [cfg.hidden_size, cfg.patch_in_features()])?);
            } else if [".input_min", ".input_max", ".output_min", ".output_max"].iter().any(|e| canon.ends_with(e)) {
                if let Some(&v) = vals.first() { scalars.insert(canon, v); }
            } else if canon == "std_bias" || canon == "std_scale" {
                tensors.insert(canon, ctx.from_host_f32(&vals, shape)?);
            } else {
                tensors.insert(canon, ctx.from_host_f32_as_bf16(&vals, shape)?);
            }
        }
        let mut bounds = BTreeMap::new();
        if cfg.use_clipped_linears {
            for i in 0..cfg.num_hidden_layers {
                for p in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"] {
                    let base = format!("layers.{i}.{p}");
                    let g = |s: &str| scalars.get(&format!("{base}.{s}")).copied().ok_or_else(|| Error::Weights(format!("Gemma4V missing `{base}.{s}`")));
                    bounds.insert(base.clone(), ClipBounds { input_min: g("input_min")?, input_max: g("input_max")?, output_min: g("output_min")?, output_max: g("output_max")? });
                }
            }
        }
        return Ok(LoadedVisionTower::Gemma4(Arc::new(Gemma4VisionTower::load_with_bounds(cfg, &WeightLoader::from_persistent_tensors(tensors), &bounds)?)));
    }
    let comp = comps.into_iter().find(|c| c.tensors.iter().any(|t| {
        let k = strip_base_layer_alias(&t.key); k.starts_with("model.visual.") || k.starts_with("visual.") || k == "v.patch_embd.weight"
    })).ok_or_else(|| Error::Unsupported("checkpoint lacks Qwen-VL vision weights".into()))?;
    let cfg_obj = if comp.config.contains_key("vision_config") { comp.config.clone() }
        else if let Ok(b) = ckpt.asset(&comp.name, "config.json") { serde_json::from_slice(&b).unwrap_or_default() }
        else { serde_json::Map::new() };
    let vc = cfg_obj.get("vision_config").and_then(Json::as_object).ok_or_else(|| Error::Weights("missing vision_config".into()))?;
    let u = |ks: &[&str]| ks.iter().find_map(|k| vc.get(*k).and_then(Json::as_u64)).map(|v| v as usize);
    let req = |ks: &[&str]| u(ks).ok_or_else(|| Error::Weights(format!("vision_config missing `{}`", ks[0])));
    let out_hidden = u(&["out_hidden_size"]).or_else(|| cfg_obj.get("text_config")?.get("hidden_size")?.as_u64().map(|v| v as usize))
        .ok_or_else(|| Error::Weights("missing vision out_hidden_size".into()))?;
    let ds = vc.get("deepstack_visual_indexes").and_then(Json::as_array).map(|a| a.iter().filter_map(|v| v.as_u64().map(|n| n as usize)).collect()).unwrap_or_default();
    let cfg = VisionTowerConfig {
        in_channels: u(&["in_channels", "in_chans"]).unwrap_or(3), patch_size: req(&["patch_size"])?,
        temporal_patch_size: u(&["temporal_patch_size"]).unwrap_or(2), spatial_merge_size: u(&["spatial_merge_size"]).unwrap_or(2),
        hidden_size: req(&["hidden_size", "width"])?, out_hidden_size: out_hidden, depth: req(&["depth", "num_hidden_layers"])?,
        num_heads: req(&["num_heads", "num_attention_heads"])?, intermediate_size: req(&["intermediate_size"])?,
        num_position_embeddings: u(&["num_position_embeddings"]).unwrap_or(2304), deepstack_visual_indexes: ds,
    };
    let mut tensors = BTreeMap::new();
    for t in &comp.tensors {
        let Some(canon) = map_qwen_vision_tensor_key(&t.key, &cfg.deepstack_visual_indexes) else { continue };
        let raw = ckpt.read(&comp.name, &t.key).map_err(|e| Error::Weights(format!("read `{}`: {e}", t.key)))?;
        let vals = decode_cozy_float_bytes(&t.dtype, &raw, &t.key)?;
        let shape = if canon == "patch_embed.proj.weight" { vec![cfg.hidden_size, cfg.patch_in_features()] } else { t.shape.iter().map(|&d| d as usize).collect() };
        tensors.insert(canon, ctx.from_host_f32_as_bf16(&vals, shape)?);
    }
    Ok(LoadedVisionTower::Qwen(Arc::new(QwenVisionTower::load(cfg, &WeightLoader::from_persistent_tensors(tensors))?)))
}

// ============================================================================
// Pure-Rust Checkpoint / GGUF Metadata & Tokenizer Resolution Helpers
// ============================================================================

fn ggml_plain_dtype(gtype: GgmlType, name: &str) -> Result<DType> {
    match gtype {
        GgmlType::F32 => Ok(DType::F32),
        GgmlType::F16 => Ok(DType::Fp16),
        GgmlType::Bf16 => Ok(DType::Bf16),
        GgmlType::F8E4m3 => Ok(DType::Fp8E4m3),
        GgmlType::I32 => Ok(DType::I32),
        other => Err(Error::Unsupported(format!(
            "GGUF non-matrix tensor {name:?} has unsupported dtype {other:?}"
        ))),
    }
}

pub(crate) fn select_llm_component<'a>(
    ckpt: &'a Checkpoint,
    requested: Option<&str>,
) -> Result<&'a CozyComponent> {
    let header = ckpt.header();
    if let Some(name) = requested.map(str::trim).filter(|s| !s.is_empty()) {
        return header.component(name).ok_or_else(|| {
            Error::Unsupported(format!(
                "cozytensors checkpoint missing requested TE component {name:?}"
            ))
        });
    }
    header
        .components()
        .iter()
        .find(|c| {
            c.tensors.iter().any(|t| {
                t.key == "token_embd.weight"
                    || t.key == "model.embed_tokens.weight"
                    || t.key == "model.language_model.embed_tokens.weight"
            })
        })
        .or_else(|| {
            header.components().iter().find(|c| {
                let n = c.name.to_ascii_lowercase();
                n.contains("text_encoder")
                    || n.contains("llm")
                    || n.contains("language")
                    || n == "model"
            })
        })
        .or_else(|| header.components().first())
        .ok_or_else(|| Error::Unsupported("cozytensors checkpoint contains 0 components".into()))
}

fn json_value_to_gguf_value(val: &serde_json::Value) -> GgufValue {
    match val {
        serde_json::Value::Bool(b) => GgufValue::Bool(*b),
        serde_json::Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                u32::try_from(u)
                    .map(GgufValue::U32)
                    .unwrap_or(GgufValue::U64(u))
            } else if let Some(i) = n.as_i64() {
                i32::try_from(i)
                    .map(GgufValue::I32)
                    .unwrap_or(GgufValue::I64(i))
            } else if let Some(f) = n.as_f64() {
                GgufValue::F32(f as f32)
            } else {
                GgufValue::Other
            }
        }
        serde_json::Value::String(s) => GgufValue::Str(s.clone()),
        serde_json::Value::Array(arr) => {
            if arr.iter().all(|v| v.is_string()) {
                GgufValue::StrArray(
                    arr.iter()
                        .filter_map(|v| v.as_str().map(str::to_owned))
                        .collect(),
                )
            } else if arr
                .iter()
                .all(|v| v.as_i64().and_then(|x| i32::try_from(x).ok()).is_some())
            {
                GgufValue::I32Array(
                    arr.iter()
                        .filter_map(|v| v.as_i64().and_then(|x| i32::try_from(x).ok()))
                        .collect(),
                )
            } else if arr.iter().all(|v| v.as_u64().is_some()) {
                GgufValue::U64Array(arr.iter().filter_map(serde_json::Value::as_u64).collect())
            } else if arr.iter().all(|v| v.is_boolean()) {
                GgufValue::BoolArray(arr.iter().filter_map(serde_json::Value::as_bool).collect())
            } else if arr.iter().all(|v| v.as_f64().is_some()) {
                GgufValue::F32Array(
                    arr.iter()
                        .filter_map(|v| v.as_f64().map(|x| x as f32))
                        .collect(),
                )
            } else {
                GgufValue::Other
            }
        }
        _ => GgufValue::Other,
    }
}

fn json_map_to_gguf_kv(
    obj: &serde_json::Map<String, serde_json::Value>,
) -> BTreeMap<String, GgufValue> {
    obj.iter()
        .map(|(k, v)| (k.clone(), json_value_to_gguf_value(v)))
        .collect()
}

fn is_gguf_kv_json_object(obj: &serde_json::Map<String, serde_json::Value>) -> bool {
    obj.contains_key("general.architecture")
        || obj.keys().any(|k| k.ends_with(".block_count"))
}

fn synthetic_gguf_metas_from_component(comp: &CozyComponent) -> Vec<GgufTensorMeta> {
    comp.tensors
        .iter()
        .map(|t| {
            let mut dims_ggml: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
            dims_ggml.reverse();
            GgufTensorMeta {
                name: t.key.clone(),
                dims_ggml,
                ggml_type: 0,
                offset: 0,
            }
        })
        .collect()
}

fn qwen_config_from_gguf_kv(
    kv: &BTreeMap<String, GgufValue>,
    tensors: &[GgufTensorMeta],
) -> Result<QwenLmConfig> { qwen_config_from_gguf_kv_opt(kv, tensors, false) }

fn qwen_config_from_gguf_kv_opt(
    kv: &BTreeMap<String, GgufValue>,
    tensors: &[GgufTensorMeta],
    keep_mtp: bool,
) -> Result<QwenLmConfig> {
    let arch_str = kv
        .get("general.architecture")
        .and_then(GgufValue::as_str)
        .ok_or_else(|| Error::Unsupported("GGUF metadata missing `general.architecture`".into()))?;
    let arch_lc = arch_str.to_ascii_lowercase();
    let supported = arch_lc.starts_with("qwen")
        || arch_lc.starts_with("gemma4")
        || arch_lc.contains("mistral3")
        || arch_lc.contains("ministral3");
    if !supported {
        return Err(Error::Unsupported(format!(
            "GGUF architecture {arch_str:?} is not supported by NativeTextEncoderService"
        )));
    }
    let mut cfg = QwenLmConfig::from_gguf_kv(kv, tensors)?;
    if !keep_mtp { cfg.mtp = None; }
    Ok(cfg)
}

#[cfg(test)]
fn parse_config_from_json_value(
    val: &serde_json::Value,
    synthetic_tensors: &[GgufTensorMeta],
) -> Result<(QwenLmConfig, Option<BTreeMap<String, GgufValue>>)> { parse_config_from_json_value_opt(val, synthetic_tensors, false) }

fn parse_config_from_json_value_opt(
    val: &serde_json::Value,
    synthetic_tensors: &[GgufTensorMeta],
    keep_mtp: bool,
) -> Result<(QwenLmConfig, Option<BTreeMap<String, GgufValue>>)> {
    if let Some(obj) = val.as_object()
        && is_gguf_kv_json_object(obj)
    {
        let kv = json_map_to_gguf_kv(obj);
        let cfg = qwen_config_from_gguf_kv_opt(&kv, synthetic_tensors, keep_mtp)?;
        return Ok((cfg, Some(kv)));
    }
    let mut cfg = QwenLmConfig::from_hf_json(val)
        .map_err(|e| Error::Unsupported(format!("unsupported HF text encoder config: {e}")))?;
    if !keep_mtp { cfg.mtp = None; }
    Ok((cfg, None))
}

fn resolve_gguf_config(
    gguf_path: &Path,
    kv: &BTreeMap<String, GgufValue>,
    tensors: &[GgufTensorMeta],
) -> Result<QwenLmConfig> {
    if let Some(parent) = gguf_path.parent()
        && parent.join("config.json").is_file()
    {
        let raw = fs::read_to_string(parent.join("config.json")).map_err(Error::Io)?;
        let val: serde_json::Value = serde_json::from_str(&raw)
            .map_err(|e| Error::Config(format!("invalid sibling config.json: {e}")))?;
        return QwenLmConfig::from_hf_json(&val)
            .map_err(|e| Error::Unsupported(format!("unsupported HF config.json: {e}")));
    }
    qwen_config_from_gguf_kv(kv, tensors)
}

pub(crate) fn resolve_cozytensors_config_and_kv(
    ckpt: &Checkpoint,
    comp: &CozyComponent,
    keep_mtp: bool,
) -> Result<(QwenLmConfig, Option<BTreeMap<String, GgufValue>>)> {
    let synthetic_tensors = synthetic_gguf_metas_from_component(comp);

    let direct_cfg_bytes = if let Ok(bytes) = ckpt.asset(&comp.name, "config.json") {
        Some(bytes)
    } else if comp.config_name() != "config.json"
        && let Ok(bytes) = ckpt.asset(&comp.name, comp.config_name())
    {
        Some(bytes)
    } else {
        None
    };
    if let Some(bytes) = direct_cfg_bytes {
        let cfg_val: serde_json::Value = serde_json::from_slice(&bytes)
            .map_err(|e| Error::Config(format!("invalid component config.json: {e}")))?;
        return parse_config_from_json_value_opt(&cfg_val, &synthetic_tensors, keep_mtp);
    }

    if !comp.config.is_empty() {
        let cfg_bytes = config_json(&comp.config);
        if let Ok(cfg_val) = serde_json::from_slice::<serde_json::Value>(&cfg_bytes)
            && let Ok(parsed) = parse_config_from_json_value_opt(&cfg_val, &synthetic_tensors, keep_mtp)
        {
            return Ok(parsed);
        }
    }

    for asset_name in comp.assets.keys() {
        let lower = asset_name.to_ascii_lowercase();
        let is_gguf_json = matches!(
            lower.as_str(),
            "gguf_kv.json" | "gguf_metadata.json" | "metadata.json"
        ) || (lower.contains("gguf") && lower.ends_with(".json"));
        if is_gguf_json
            && let Ok(bytes) = ckpt.asset(&comp.name, asset_name)
            && let Ok(val) = serde_json::from_slice::<serde_json::Value>(&bytes)
            && let Ok(parsed) = parse_config_from_json_value_opt(&val, &synthetic_tensors, keep_mtp)
        {
            return Ok(parsed);
        }
    }

    let gguf_assets: Vec<&String> = comp
        .assets
        .keys()
        .filter(|name| {
            let lower = name.to_ascii_lowercase();
            // Never read multi-GB bundled `mmproj*.gguf` vision projectors during LM config probing!
            !lower.contains("mmproj") && (lower.ends_with(".gguf") || lower.contains("gguf"))
        })
        .collect();
    for asset_name in gguf_assets {
        if let Ok(bytes) = ckpt.asset(&comp.name, asset_name)
            && bytes.starts_with(b"GGUF")
        {
            let mut cur = Cursor::new(bytes.as_slice());
            if let Ok(hdr) = parse_gguf_header(&mut cur) {
                let tensors_ref = if hdr.tensors.is_empty() {
                    synthetic_tensors.as_slice()
                } else {
                    hdr.tensors.as_slice()
                };
                if let Ok(cfg) = qwen_config_from_gguf_kv_opt(&hdr.kv, tensors_ref, keep_mtp) {
                    return Ok((cfg, Some(hdr.kv)));
                }
            }
        }
    }

    Err(Error::Unsupported(format!(
        "cozytensors component {:?} has no supported HF config.json or GGUF KV metadata",
        comp.name
    )))
}

fn parse_tokenizer_config_bos_eos(bytes: &[u8]) -> (Option<bool>, Option<bool>) {
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(bytes) else {
        return (None, None);
    };
    let add_bos = val.get("add_bos_token").and_then(serde_json::Value::as_bool);
    let add_eos = val.get("add_eos_token").and_then(serde_json::Value::as_bool);
    (add_bos, add_eos)
}

pub(crate) fn resolve_cozytensors_tokenizer(
    ckpt: &Checkpoint,
    comp: &CozyComponent,
    arch: QwenArch,
    gguf_kv: Option<&BTreeMap<String, GgufValue>>,
) -> Result<(Arc<dyn PromptTokenizer>, bool)> {
    let header = ckpt.header();
    let tok_cfg_bytes = ckpt
        .asset(&comp.name, "tokenizer_config.json")
        .ok()
        .or_else(|| {
            header
                .components()
                .iter()
                .find_map(|c| ckpt.asset(&c.name, "tokenizer_config.json").ok())
        });
    let (bos_cfg, eos_cfg) = tok_cfg_bytes
        .as_deref()
        .map(parse_tokenizer_config_bos_eos)
        .unwrap_or((None, None));
    let bos_kv = gguf_kv.and_then(|kv| {
        kv.get("tokenizer.ggml.add_bos_token")
            .and_then(GgufValue::as_bool)
    });
    let eos_kv = gguf_kv.and_then(|kv| {
        kv.get("tokenizer.ggml.add_eos_token")
            .and_then(GgufValue::as_bool)
    });

    let hf_tok = ckpt
        .asset(&comp.name, "tokenizer.json")
        .ok()
        .or_else(|| {
            header
                .components()
                .iter()
                .find_map(|c| ckpt.asset(&c.name, "tokenizer.json").ok())
        })
        .and_then(|bytes| Tokenizer::from_json_bytes(&bytes).ok());
    if let Some(tok) = hf_tok {
        return Ok((
            Arc::new(StrassenTokenizerAdapter::for_arch(
                tok,
                arch,
                bos_cfg.or(bos_kv),
                eos_cfg.or(eos_kv),
            )),
            true,
        ));
    }

    if let Some(kv) = gguf_kv
        && let Ok(qwen_tok) = QwenTokenizer::from_gguf_kv(kv)
    {
        return Ok((
            Arc::new(StrassenTokenizerAdapter::for_arch(
                qwen_tok.inner().clone(),
                arch,
                bos_cfg.or(bos_kv),
                eos_cfg.or(eos_kv),
            )),
            false,
        ));
    }

    Err(Error::Unsupported(format!(
        "cozytensors component {:?} missing tokenizer.json and embedded GGUF tokenizer metadata",
        comp.name
    )))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use strassen::weights::WeightLoader;
    use strassen::{QuantLane, SmArch};
    use strassen_model::TextEncodeRgbImage;

    use super::*;

    fn tiny_service(arch: QwenArch, seed: u64) -> NativeTextEncoderService {
        let engine = Engine::cpu(SmArch::Sm120);
        let cfg = QwenLmConfig::tiny_for_arch(arch);
        let vocab = cfg.vocab_size;
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, seed);
        let model = loader
            .pinned_group("te_service_test", |g| QwenLmModel::load(cfg, g))
            .unwrap()
            .into_inner();
        let tok = Arc::new(DeterministicHashTokenizer::new(vocab));
        NativeTextEncoderService::new(
            engine,
            Arc::new(model),
            tok,
            NativeTextEncoderConfig::default(),
        )
    }

    #[test]
    fn c2_capture_matches_independent_early_exits() {
        let svc = tiny_service(QwenArch::Qwen3, 27);
        let ctx = StepCtx::with_engine(Arc::clone(&svc.engine), 4 * 1024 * 1024).unwrap();
        let bank = GgmlWeightBank::new();
        let tokens = [2, 6, 9, 13];
        let run = |depth| {
            ctx.scope(|s| {
                let states = crate::prefill_hidden_states_cuda(s, &svc.model, &bank, &tokens, depth)?;
                states
                    .iter()
                    .map(|t| s.to_host_bytes(t))
                    .collect::<Result<Vec<_>>>()
            })
            .unwrap()
        };
        let all = run(3);
        let first = run(1);
        assert_ne!(
            first[0], all[2],
            "fixture must distinguish early and late layers"
        );
        assert_eq!(all[0], first[0]);
        assert_eq!(all[1], run(2)[1]);
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA, COZY_QWEN_TE_GGUF and COZY_QWEN_TE_SIDECAR"]
    fn c2_cuda_real_gguf_early_exit_parity() {
        use strassen::engine::EngineConfig;
        let sidecar = std::env::var("COZY_QWEN_TE_SIDECAR").unwrap();
        let gguf = std::env::var("COZY_QWEN_TE_GGUF").unwrap();
        let engine =
            Engine::cuda(EngineConfig::new().with_sidecar_path(Path::new(&sidecar))).unwrap();
        let svc = NativeTextEncoderService::from_gguf_file(
            engine,
            Path::new(&gguf),
            NativeTextEncoderConfig::default(),
        )
        .unwrap();
        assert!(svc.has_quantized_ggml_weights());
        let n = svc.model.layers.len() as i32;
        assert!(n >= 3);
        let indices = [n - 1, 0, n / 2];
        let req = TextEncodeRequest::new("A red kite in a blue sky", 64).with_dtype("f32");
        let all = svc
            .encode(&req.clone().with_layer_indices(indices.to_vec()))
            .unwrap();
        let d = svc.model.config.hidden_size;
        assert!(all.hidden_states.iter().all(|v| v.is_finite()));
        assert_ne!(all.hidden_states[..d], all.hidden_states[d..2 * d]);
        for (i, idx) in indices.into_iter().enumerate() {
            let single = svc
                .encode(
                    &req.clone()
                        .with_layer_indices(vec![idx])
                        .with_max_layer(idx as usize + 1),
                )
                .unwrap();
            assert_eq!(single.token_count, all.token_count);
            for (actual, expected) in all
                .hidden_states
                .chunks_exact(3 * d)
                .zip(single.hidden_states.chunks_exact(d))
            {
                assert_eq!(&actual[i * d..(i + 1) * d], expected, "layer {idx}");
            }
        }
    }

    #[test]
    fn c2_vision_results_outlive_private_scratch() {
        let svc = tiny_service(QwenArch::Qwen3, 28);
        let tokens = [1, 3, 7];
        let spec = PrefillExtractSpec::layers_concat(vec![0, 2]);
        let ctx = StepCtx::with_engine(Arc::clone(&svc.engine), 4 * 1024 * 1024).unwrap();
        let d = svc.model.config.hidden_size;
        let vis = VisionPrefillInjection {
            image_pad_indices: vec![1],
            merged_grids: vec![(1, 1, 1)],
            visual_embeds: ctx.from_host_f32(&vec![0.25; d], [1, d]).unwrap(),
            deepstack_features: Vec::new(),
            mrope_positions: None,
        };
        let expected = svc
            .prefill
            .encode_hidden_states(&ctx, &svc.model, &tokens, Some(&vis), &spec)
            .unwrap();
        let actual = svc.encode_with_vision(&tokens, Some(&vis), &spec).unwrap();
        let _other = svc.encode_with_vision(&[4, 5, 6], None, &spec).unwrap();
        assert_eq!(
            ctx.to_host_bytes(&actual.hidden_states).unwrap(),
            ctx.to_host_bytes(&expected.hidden_states).unwrap()
        );
        for ((name, t), (reference, r)) in actual
            .per_layer_states
            .iter()
            .zip(&expected.per_layer_states)
        {
            assert_eq!(name, reference);
            assert_eq!(ctx.to_host_bytes(t).unwrap(), ctx.to_host_bytes(r).unwrap());
        }
    }

    #[test]
    fn c2_hf_embedding_keeps_its_requested_position_and_initial_values() {
        let svc = tiny_service(QwenArch::Qwen3, 29);
        let encode = |indices| {
            svc.encode(
                &TextEncodeRequest::new("red fox", 16)
                    .with_hf_hidden_state_index(true)
                    .with_layer_indices(indices),
            )
            .unwrap()
        };
        let layers = [3, 0, 1].map(|i| encode(vec![i]));
        let combined = encode(vec![3, 0, 1]);
        let d = svc.model.config.hidden_size;
        for t in 0..2 {
            for (i, single) in layers.iter().enumerate() {
                let start = (t * 3 + i) * d;
                assert_eq!(
                    &combined.hidden_states[start..start + d],
                    &single.hidden_states[t * d..(t + 1) * d],
                    "token {t}, target {i}"
                );
            }
        }
    }

    #[test]
    fn c2_precedes_final_norm_and_honors_all_layers_with_norm() {
        let svc = tiny_service(QwenArch::Qwen3, 30);
        let req = TextEncodeRequest::new("test", 16);
        let pre = svc.encode(&req.clone().with_pre_final_norm(true)).unwrap();
        let post = svc.encode(&req).unwrap();
        let both = svc
            .encode(
                &req.clone()
                    .with_pre_final_norm(true)
                    .with_include_final_norm(true),
            )
            .unwrap();
        assert_eq!(
            both.hidden_states,
            [pre.hidden_states, post.hidden_states].concat()
        );
        let all = svc
            .encode(&req.with_all_layers_count(2).with_include_final_norm(true))
            .unwrap();
        assert_eq!(all.shape[2], 4 * svc.model.config.hidden_size);
    }

    #[test]
    fn c2_pads_before_prefix_drop() {
        let svc = tiny_service(QwenArch::Qwen3, 31);
        let req = TextEncodeRequest::new("one two three four five", 20)
            .with_pad_multiple(4)
            .with_drop_idx(1)
            .with_return_image_pad_mask(true);
        let out = svc.encode(&req).unwrap();
        assert_eq!(out.token_count, 7);
        assert_eq!(out.attention_mask.unwrap(), [1, 1, 1, 1, 0, 0, 0]);
        assert_eq!(out.image_pad_mask.unwrap(), [false; 7]);
    }

    #[test]
    fn c2_zeros_tokenizer_padding() {
        let svc = tiny_service(QwenArch::Qwen3, 31);
        let padded = svc
            .encode_tokens(
                &[2, 6, 0],
                Some(vec![1, 1, 0]),
                &PrefillExtractSpec::default(),
            )
            .unwrap();
        assert!(
            padded.hidden_states[2 * svc.model.config.hidden_size..]
                .iter()
                .all(|&v| v == 0.0)
        );
    }

    #[test]
    fn c2_refuses_unrepresentable_or_ambiguous_requests() {
        let svc = tiny_service(QwenArch::Qwen3, 32);
        let req = TextEncodeRequest::new("test", 16);
        for bad in [
            req.clone().with_max_layer(0),
            req.clone().with_pad_multiple(0),
            req.clone().with_negative_prompt("avoid"),
            req.clone()
                .with_all_layers_count(2)
                .with_concat_layers(false),
            req.clone()
                .with_all_layers_count(2)
                .with_layer_indices(vec![1]),
            req.clone()
                .with_pre_final_norm(true)
                .with_include_final_norm(true)
                .with_concat_layers(false),
            req.clone().with_layer_indices(vec![1, 1]),
        ] {
            assert!(svc.encode(&bad).is_err(), "silently accepted {bad:?}");
        }
    }

    #[test]
    fn c2_rejects_incompatible_multimodal_fields_before_execution() {
        let mut svc = tiny_service(QwenArch::Qwen3Vl, 34);
        svc.tokenizer = Arc::new(MultimodalTestTokenizer::new());
        let img = TextEncodeRgbImage::new(4, 4, vec![128; 48], None);
        let inline =
            TextEncodeRequest::new(DEFAULT_MEDIA_MARKER, 64).with_images(vec![img.clone()]);
        let refs = TextEncodeRequest::new("hello", 64)
            .with_references(vec![TextEncodeRefMedia::Image(img)]);
        for bad in [
            inline.clone().with_references(refs.references.clone()),
            inline.with_pad_multiple(8),
            refs.clone().with_qwen3vl_mode("t2va"),
            refs.clone().with_qwen3vl_mode("unknown"),
            refs.with_qwen3vl_mode("qwen_image_2")
                .with_references(vec![TextEncodeRefMedia::Audio]),
        ] {
            assert!(
                matches!(
                    svc.encode(&bad),
                    Err(ModelError::Strassen(Error::Unsupported(_)))
                ),
                "expected unsupported: {bad:?}"
            );
        }
    }

    #[test]
    fn c2_text_literal_image_pad_survives_trimming() {
        let mut svc = tiny_service(QwenArch::Qwen3Vl, 40);
        svc.tokenizer = Arc::new(MultimodalTestTokenizer::new());
        let req = TextEncodeRequest::new("a <|image_pad|> b", 8)
            .with_chat_template_tokens(false, true)
            .with_drop_idx(1)
            .with_return_image_pad_mask(true);
        assert_eq!(
            svc.encode(&req).unwrap().image_pad_mask.unwrap(),
            [true, false]
        );
    }

    #[test]
    fn c2_empty_prompt_fallback_and_tokenizer_truncation() {
        use strassen::tokenizer::GgufTokenizerMetadata;
        let tok = Tokenizer::from_gguf_metadata(&GgufTokenizerMetadata {
            model: "gpt2".to_string(),
            pre: Some("qwen2".to_string()),
            tokens: ["Ġ", "a", "<|im_end|>"].map(str::to_owned).to_vec(),
            token_types: vec![1, 1, 3],
            eos_token_id: Some(2),
            ..GgufTokenizerMetadata::default()
        })
        .unwrap();
        let tok = StrassenTokenizerAdapter::for_arch(tok, QwenArch::Qwen3, None, Some(true));
        assert_eq!(
            tok.tokenize_with_flags("", 10, false, false)
                .unwrap()
                .input_ids,
            [0]
        );
        // The reference truncates the fully tokenized sequence, without reserving an EOS slot.
        assert_eq!(
            tok.tokenize_with_flags("aa", 2, true, false)
                .unwrap()
                .input_ids,
            [1, 1]
        );
    }

    #[test]
    fn c2_visual_embeddings_are_isolated_across_images() {
        let svc = tiny_service(QwenArch::Qwen3Vl, 36);
        let tower = svc.model.vision.as_ref().unwrap();
        let ctx = StepCtx::with_engine(Arc::clone(&svc.engine), 4 * 1024 * 1024).unwrap();
        let images = [0, 255].map(|v| VisionRgbImage::new(4, 4, vec![v; 48]).unwrap());
        let run = |images: &[VisionRgbImage]| {
            let patches = preprocess_still_images(images, tower.config()).unwrap();
            let out = tower.encode_vision(&ctx, &patches.patch_batch).unwrap();
            ctx.to_host_bytes(&out.visual_embeds).unwrap()
        };
        assert_eq!(
            run(&images),
            [run(&images[..1]), run(&images[1..])].concat()
        );
    }

    #[test]
    fn c2_full_norm_is_never_computed_from_a_partial_depth() {
        let svc = tiny_service(QwenArch::Qwen3, 38);
        let req = TextEncodeRequest::new("hello", 16);
        for request in [req.clone(), req.with_pre_final_norm(true)] {
            let normal = svc.encode(&request).unwrap();
            let capped = svc.encode(&request.with_max_layer(1)).unwrap();
            assert_eq!(normal, capped);
        }
    }

    #[test]
    fn c2_ggml_extracts_sparse_hf_layers_in_request_order() {
        let svc = tiny_service(QwenArch::Qwen3, 39);
        let ctx = StepCtx::with_engine(Arc::clone(&svc.engine), 4 * 1024 * 1024).unwrap();
        let bank = GgmlWeightBank::new();
        let tokens = [2, 6, 9, 13];
        let run = |indices| {
            let req = TextEncodeRequest::new("", 16)
                .with_layer_indices(indices)
                .with_hf_hidden_state_index(true);
            let spec = svc.resolve_extract_spec(&req).unwrap();
            let out = encode_cuda_ggml_prefill(&ctx, &svc.model, &bank, &tokens, None, None, &spec).unwrap();
            out.per_layer_states
                .iter()
                .map(|(label, t)| (label.clone(), ctx.to_host_bytes(t).unwrap()))
                .collect::<Vec<_>>()
        };
        let indices = [3, 0, 1];
        let single = indices.map(|i| run(vec![i]).remove(0));
        assert_eq!(run(indices.to_vec()), single);
    }

    #[test]
    fn c2_rejects_invalid_token_and_mask_bounds() {
        let svc = tiny_service(QwenArch::Qwen3, 37);
        let spec = PrefillExtractSpec::default();
        for mask in [vec![1], vec![0, 1], vec![0, 0], vec![1, 2]] {
            assert!(svc.encode_tokens(&[2, 3], Some(mask), &spec).is_err());
        }
        assert!(
            svc.resolve_extract_spec(
                &TextEncodeRequest::new("test", 16).with_layer_indices(vec![i32::MIN])
            )
            .is_err()
        );
    }

    #[test]
    fn c2_detects_quantization_in_late_layers_before_plain_dispatch() {
        let mut svc = tiny_service(QwenArch::Qwen3, 35);
        let ctx = StepCtx::with_engine(Arc::clone(&svc.engine), 4 * 1024 * 1024).unwrap();
        let mut bank = GgmlWeightBank::new();
        let ty = GgmlType::Q8_0;
        bank.register_ggml_raw(
            &ctx,
            "model.layers.2.self_attn.v_proj.weight",
            vec![8, 32],
            ty,
            &vec![0; ty.row_bytes(32).unwrap() * 8],
        )
        .unwrap();
        svc = svc.with_ggml_weights(Arc::new(bank));
        assert!(svc.has_quantized_ggml_weights());
        assert!(matches!(
            svc.encode(&TextEncodeRequest::new("test", 16)),
            Err(ModelError::Strassen(Error::Unsupported(_)))
        ));
    }

    /// Minimal tokenizer supporting special `<|image_pad|>` / `<|vision_start|>` / `<|vision_end|>`
    /// tokens for deterministic CPU multimodal tests.
    struct MultimodalTestTokenizer {
        specials: BTreeMap<&'static str, u32>,
    }

    impl MultimodalTestTokenizer {
        fn new() -> Self {
            let mut specials = BTreeMap::new();
            specials.insert("<|vision_start|>", 50);
            specials.insert("<|vision_end|>", 51);
            specials.insert("<|image_pad|>", 55);
            specials.insert("<|video_pad|>", 56);
            Self { specials }
        }
    }

    impl PromptTokenizer for MultimodalTestTokenizer {
        fn tokenize(&self, text: &str, max_tokens: usize) -> Result<TokenizedPrompt> {
            let mut ids = Vec::new();
            let mut rest = text;
            while !rest.is_empty() {
                if let Some((tok_str, &id)) = self
                    .specials
                    .iter()
                    .find(|&(s, _)| rest.starts_with(s))
                {
                    ids.push(id);
                    rest = &rest[tok_str.len()..];
                } else {
                    let next_special = self
                        .specials
                        .keys()
                        .filter_map(|s| rest.find(s))
                        .min()
                        .unwrap_or(rest.len());
                    let chunk = &rest[..next_special];
                    for word in chunk.split_whitespace() {
                        let tok = 1 + (word.bytes().fold(0usize, |a, b| a + usize::from(b)) % 40) as u32;
                        ids.push(tok);
                    }
                    rest = &rest[next_special..];
                }
            }
            if ids.is_empty() {
                ids.push(1);
            }
            if max_tokens > 0 {
                ids.truncate(max_tokens);
            }
            let len = ids.len();
            Ok(TokenizedPrompt {
                input_ids: ids,
                attention_mask: vec![1u8; len],
            })
        }

        fn token_to_id(&self, token: &str) -> Option<u32> {
            self.specials.get(token).copied()
        }
    }

    #[test]
    fn resolve_extract_spec_covers_all_14_diffusion_te_patterns() {
        let svc = tiny_service(QwenArch::Qwen3, 10); // 3 layers (0, 1, 2)

        // 1. Negative + positive indices in arbitrary order (`[-1, 0, -2]` -> `[2, 0, 1]`).
        let req_neg = TextEncodeRequest::new("hello world", 64).with_layer_indices(vec![-1, 0, -2]);
        let spec_neg = svc.resolve_extract_spec(&req_neg).unwrap();
        assert_eq!(spec_neg.extract_layers, vec![2, 0, 1]);
        assert!(!spec_neg.include_final_norm);
        assert_eq!(spec_neg.early_exit_layer, Some(3));

        // 2. HF 1-based indexing (FLUX.3-Klein pattern: `[1, 3]` -> `l_out-0`, `l_out-2`).
        let req_hf = TextEncodeRequest::new("hello", 64)
            .with_layer_indices(vec![1, 3])
            .with_hf_hidden_state_index(true)
            .with_max_layer(3);
        let spec_hf = svc.resolve_extract_spec(&req_hf).unwrap();
        assert!(spec_hf.hf_hidden_state_index);
        assert_eq!(spec_hf.extract_layers, vec![1, 3]);
        assert_eq!(spec_hf.early_exit_layer, Some(3));

        // 3. P-H3-Image pattern: intermediate layers + appended post-final-norm.
        let req_ph3 = TextEncodeRequest::new("hello", 64)
            .with_layer_indices(vec![0, 1])
            .with_include_final_norm(true);
        let spec_ph3 = svc.resolve_extract_spec(&req_ph3).unwrap();
        assert_eq!(spec_ph3.extract_layers, vec![0, 1]);
        assert!(spec_ph3.include_final_norm);

        // 4. Qwen-Image 2.1 pattern: `pre_final_norm = true` with empty layers.
        let req_qi2 = TextEncodeRequest::new("hello", 0).with_pre_final_norm(true);
        let spec_qi2 = svc.resolve_extract_spec(&req_qi2).unwrap();
        assert!(spec_qi2.pre_final_norm);
        assert!(!spec_qi2.include_final_norm);

        // 5. LTX-2.5 Gemma4 pattern: `all_layers_count` + `gemma_interleaved`.
        let req_ltx = TextEncodeRequest::new("hello", 128)
            .with_all_layers_count(3)
            .with_packing("gemma_interleaved");
        let spec_ltx = svc.resolve_extract_spec(&req_ltx).unwrap();
        assert!(spec_ltx.extract_embedding);
        assert_eq!(spec_ltx.extract_layers, vec![0, 1, 2]);
        assert_eq!(spec_ltx.packing, HiddenStatePacking::GemmaInterleaved);

        // 6. Fibo 2.0 pattern: `dtype = "f32"`.
        let req_fibo = TextEncodeRequest::new("hello", 64)
            .with_layer_indices(vec![0, 2])
            .with_dtype("f32");
        let spec_fibo = svc.resolve_extract_spec(&req_fibo).unwrap();
        assert_eq!(spec_fibo.output_dtype, DType::F32);
    }

    #[test]
    fn right_padding_preserves_real_tokens_and_exact_attention_mask() {
        let svc = tiny_service(QwenArch::Qwen3, 22);
        let d = svc.model().config.hidden_size;

        // 3 words -> real_len=3, pad_multiple=8 -> padded_len=8, mask=[1,1,1,0,0,0,0,0].
        let req_unpadded =
            TextEncodeRequest::new("red fox snow", 64).with_layer_indices(vec![0, 2]);
        let req_padded = TextEncodeRequest::new("red fox snow", 64)
            .with_layer_indices(vec![0, 2])
            .with_pad_multiple(8);

        let out_unpadded = svc.encode(&req_unpadded).unwrap();
        let out_padded = svc.encode(&req_padded).unwrap();

        assert_eq!(out_unpadded.token_count, 3);
        assert_eq!(out_padded.token_count, 8);
        assert_eq!(out_padded.shape, vec![1, 8, 2 * d]);
        assert_eq!(
            out_padded.attention_mask,
            Some(vec![1, 1, 1, 0, 0, 0, 0, 0])
        );
        // Real token rows match unpadded bit-for-bit; padded tail rows are exact zeros.
        let real_elems = 3 * 2 * d;
        assert_eq!(
            &out_padded.hidden_states[..real_elems],
            &out_unpadded.hidden_states[..real_elems]
        );
        assert!(out_padded.hidden_states[real_elems..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn empty_prompt_zeros_and_pre_vs_post_norm_and_gemma_interleaved_work_end_to_end() {
        let svc = tiny_service(QwenArch::Gemma4, 33);
        let d = svc.model().config.hidden_size;
        let n_layers = svc.model().config.num_hidden_layers;

        // Anima empty-prompt-zeros contract.
        let empty_req = TextEncodeRequest::new("", 64)
            .with_empty_prompt_zeros(true)
            .with_expected_hidden_dim(d);
        let empty_out = svc.encode(&empty_req).unwrap();
        assert_eq!(empty_out.shape, vec![1, 1, d]);
        assert!(empty_out.hidden_states.iter().all(|&v| v == 0.0));

        // Pre-norm vs post-norm differ.
        let pre = svc
            .encode(&TextEncodeRequest::new("ocean breeze sunset", 64).with_pre_final_norm(true))
            .unwrap();
        let post = svc
            .encode(
                &TextEncodeRequest::new("ocean breeze sunset", 64).with_include_final_norm(true),
            )
            .unwrap();
        assert_ne!(pre.hidden_states, post.hidden_states);

        // Gemma interleaved all-layers shape = [1, S, (n_layers + 1) * d].
        let gemma_req = TextEncodeRequest::new("ocean breeze sunset", 64)
            .with_all_layers_count(n_layers)
            .with_packing("gemma_interleaved");
        let gemma_out = svc.encode(&gemma_req).unwrap();
        assert_eq!(gemma_out.shape, vec![1, 3, (n_layers + 1) * d]);
    }

    #[test]
    fn multimodal_vision_prefill_succeeds_with_tower_and_returns_unsupported_without() {
        // 1. Qwen3 (text-only, vision == None) must refuse multimodal request with `Error::Unsupported`.
        let text_only = tiny_service(QwenArch::Qwen3, 44);
        let img = TextEncodeRgbImage::new(4, 4, vec![128u8; 4 * 4 * 3], None);
        let mm_req = TextEncodeRequest::new("Picture 1: <__media__> describe", 64)
            .with_images(vec![img.clone()])
            .with_return_image_pad_mask(true);
        let err = text_only.encode(&mm_req).unwrap_err();
        assert!(
            matches!(err, ModelError::Strassen(Error::Unsupported(_))),
            "expected explicit Unsupported error when vision weights are absent, got {err:?}"
        );

        // 2. Qwen3-VL with native vision tower executes multimodal image prefill end-to-end!
        let engine = Engine::cpu(SmArch::Sm120);
        let cfg = QwenLmConfig::tiny_for_arch(QwenArch::Qwen3Vl);
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 55);
        let model = loader
            .pinned_group("qwen3vl_mm_test", |g| QwenLmModel::load(cfg, g))
            .unwrap()
            .into_inner();
        let mm_svc = NativeTextEncoderService::new(
            engine,
            Arc::new(model),
            Arc::new(MultimodalTestTokenizer::new()),
            NativeTextEncoderConfig::default(),
        );
        assert!(mm_svc.can_execute_multimodal_natively());
        let out = mm_svc.encode(&mm_req).unwrap();
        assert!(out.token_count >= 4);
        let mask = out.image_pad_mask.expect("return_image_pad_mask requested");
        assert_eq!(mask.len(), out.token_count);
        assert_eq!(mask.iter().filter(|&&b| b).count(), 1);
    }

    #[test]
    fn encode_with_tags_marks_vision_zero_text_one_and_slices_with_drop_idx() {
        let engine = Engine::cpu(SmArch::Sm120);
        let cfg = QwenLmConfig::tiny_for_arch(QwenArch::Qwen3Vl);
        let d = cfg.hidden_size;
        let model = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 56)
            .pinned_group("qwen3vl_tags_test", |g| QwenLmModel::load(cfg, g))
            .unwrap()
            .into_inner();
        let svc = NativeTextEncoderService::new(
            engine, Arc::new(model), Arc::new(MultimodalTestTokenizer::new()), NativeTextEncoderConfig::default(),
        );

        // 1. Text-only prompt: all `1u8`, length == token_count even with pad + drop_idx.
        let (text_out, text_tags) = svc.encode_with_tags(
            &TextEncodeRequest::new("one two three four", 32).with_pad_multiple(4).with_drop_idx(1),
        ).unwrap();
        assert_eq!(text_tags, vec![1u8; text_out.token_count]);

        // 2. Multimodal inline image: ["Picture"(1), "1:"(1), vision_start(0), image_pad(0), vision_end(0), "describe"(1)]
        let img = TextEncodeRgbImage::new(4, 4, vec![128u8; 4 * 4 * 3], None);
        let mm_req = TextEncodeRequest::new("Picture 1: <__media__> describe", 64)
            .with_images(vec![img.clone()])
            .with_return_image_pad_mask(true);
        let (full_out, full_tags) = svc.encode_with_tags(&mm_req).unwrap();
        assert_eq!((full_out.token_count, full_tags.as_slice()), (6, &[1, 1, 0, 0, 0, 1][..]));
        assert_eq!(full_out.image_pad_mask.as_deref(), Some(&[false, false, false, true, false, false][..]));

        // 3. `drop_idx` slices `token_tags` identically to `hidden_states`.
        let (sliced_out, sliced_tags) = svc.encode_with_tags(&mm_req.with_drop_idx(2)).unwrap();
        assert_eq!((sliced_out.token_count, sliced_tags.as_slice()), (4, &full_tags[2..]));
        assert_eq!(sliced_out.hidden_states, full_out.hidden_states[2 * d..]);

        // 4. Trait dispatch on MiniMax-H3 `minimax_h3_image` ordered references with `drop_idx = 1`.
        let h3_req = TextEncodeRequest::new("edit scene", 64)
            .with_qwen3vl_mode("minimax_h3_image")
            .with_references(vec![TextEncodeRefMedia::Image(img)])
            .with_drop_idx(1);
        let dyn_te: &dyn TextEncoderService = &svc;
        let (h3_out, h3_tags) = dyn_te.encode_with_tags(&h3_req).unwrap();
        assert_eq!((h3_out.token_count, h3_tags.as_slice()), (6, &[1, 0, 0, 0, 1, 1][..]));
    }

    #[test]
    fn te_service_support_gate_accepts_mistral3_and_gemma4_beyond_sliding_window() {
        let mut m3 = QwenLmConfig::tiny_for_arch(QwenArch::Mistral3);
        m3.attention_temperature_beta = Some(0.1);
        assert_eq!(cuda_ggml_prefill_unsupported_reason(&m3, 64), None);

        let mut g4 = QwenLmConfig::tiny_for_arch(QwenArch::Gemma4);
        g4.attention_k_eq_v = true;
        g4.final_logit_softcapping = Some(30.0);
        g4.gemma4_ple_dim = Some(8);
        assert_eq!(cuda_ggml_prefill_unsupported_reason(&g4, 64), None);
    }

    #[test]
    fn pr_l5b_gemma4_vision_multimodal_prefill_lazy_cozytensors_and_lora() {
        use crate::cuda_decode::{QwenDecodeSession, is_vision_or_mmproj_tensor_key};
        use crate::kv_cache::KvDType;
        use crate::lora::{LlmLoraAdapter, LlmLoraSet};
        use crate::state_machine::DecodeStepMode;
        use crate::vision::gemma4v::Gemma4VisionConfig;
        use crate::vision::write_test_cozy_folder;
        use cozytensors::format::Config;

        let engine = Engine::cpu(SmArch::Sm120);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).unwrap();

        // 1. Tiny Gemma-4V vision tower + Gemma-4 LM -> `QwenDecodeSession::prefill_multimodal` (`<|image|>`).
        let mut g4_cfg = QwenLmConfig::tiny_for_arch(QwenArch::Gemma4);
        g4_cfg.num_hidden_layers = 1;
        g4_cfg.layer_attention.truncate(1);
        g4_cfg.layer_ffn.truncate(1);
        let vcfg = Gemma4VisionConfig {
            hidden_size: 16, intermediate_size: 32, num_hidden_layers: 1, num_attention_heads: 2,
            head_dim: 8, patch_size: 2, position_embedding_size: 8, pooling_kernel_size: 2,
            out_hidden_size: g4_cfg.hidden_size, rms_norm_eps: 1e-6, rope_theta: 100.0,
            use_clipped_linears: false, standardize: false, default_output_length: 1,
        };
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 77);
        let tower = loader.pinned_group("g4v_test", |g| Gemma4VisionTower::load(vcfg.clone(), g)).unwrap().into_inner();
        let model = loader.pinned_group("g4_lm_test", |g| QwenLmModel::load(g4_cfg.clone(), g)).unwrap().into_inner()
            .with_gemma4_vision(tower.clone());

        let rgb_4x4 = VisionRgbImage::new(4, 4, (0..4 * 4 * 3).map(|i| ((i * 19 + 30) % 255) as u8).collect()).unwrap();
        let prompt_ids = [1u32, 58, 2]; // 1 pooled soft token for 4x4 (patch=2, pool=2)
        let mut s_txt = QwenDecodeSession::new(&ctx, &model, "t", 1, DecodeStepMode::SingleStepOverlap, KvDType::F16, 16, None, false).unwrap();
        let mut s_mm = QwenDecodeSession::new(&ctx, &model, "m", 1, DecodeStepMode::SingleStepOverlap, KvDType::F16, 16, None, false).unwrap();
        let logits_txt = s_txt.prefill_prompt(&ctx, &model, None, &prompt_ids).unwrap();
        let logits_mm = s_mm.prefill_multimodal(&ctx, &model, None, &prompt_ids, &[rgb_4x4.clone()], 58, None, None).unwrap();
        assert_eq!(s_mm.decode_pos_offset(), prompt_ids.len(), "Gemma-4V must use 1D text positions");
        let max_vis_diff = logits_txt.iter().zip(&logits_mm).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_vis_diff > 1e-3, "Gemma-4V visual injection must alter LM logits (diff={max_vis_diff})");

        // 2. Real `.cozytensors` checkpoint lazy loading: text-only MUST NOT load vision tower!
        let (d, q_out, kv_out, inter, vocab) = (
            g4_cfg.hidden_size, g4_cfg.num_attention_heads * g4_cfg.head_dim,
            g4_cfg.num_key_value_heads * g4_cfg.head_dim, g4_cfg.intermediate_size, g4_cfg.vocab_size,
        );
        let det = |seed: usize, n: usize, sc: f32| -> Vec<f32> {
            (0..n).map(|i| ((((i.wrapping_mul(31).wrapping_add(seed * 97)) % 89) as f32) / 44.5 - 1.0) * sc).collect()
        };
        let ones = |n: usize| vec![1.0f32; n];
        let cfg_json: Config = serde_json::from_value(serde_json::json!({
            "model_type": "gemma4",
            "text_config": {
                "vocab_size": vocab, "hidden_size": d, "num_hidden_layers": 1,
                "num_attention_heads": g4_cfg.num_attention_heads, "num_key_value_heads": g4_cfg.num_key_value_heads,
                "head_dim": g4_cfg.head_dim, "intermediate_size": inter, "rms_norm_eps": 1e-6,
                "max_position_embeddings": 64, "sliding_window": 4, "layer_types": ["sliding_attention"],
                "tie_word_embeddings": true
            },
            "vision_config": {
                "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1,
                "num_attention_heads": 2, "head_dim": 8, "patch_size": 2,
                "position_embedding_size": 8, "pooling_kernel_size": 2, "default_output_length": 1,
                "rms_norm_eps": 1e-6, "rope_parameters": { "rope_theta": 100.0 }
            }
        })).unwrap();

        let (t_emb, t_norm) = (det(1, vocab * d, 0.25), ones(d));
        let (t_q, t_k, t_v, t_o) = (det(2, q_out * d, 0.2), det(3, kv_out * d, 0.2), det(4, kv_out * d, 0.2), det(5, d * q_out, 0.2));
        let (t_g, t_u, t_dn) = (det(6, inter * d, 0.2), det(7, inter * d, 0.2), det(8, d * inter, 0.2));
        let (t_n1, t_n2, t_n3, t_n4, t_qn, t_kn) = (ones(d), ones(d), ones(d), ones(d), ones(g4_cfg.head_dim), ones(g4_cfg.head_dim));
        // Vision tensors (HF `model.vision_tower.*` + `model.embed_vision.*`).
        let (v_in, v_pos) = (det(20, 16 * 12, 0.2), det(21, 2 * 8 * 16, 0.1));
        let (v_q, v_k, v_v, v_o) = (det(22, 16 * 16, 0.2), det(23, 16 * 16, 0.2), det(24, 16 * 16, 0.2), det(25, 16 * 16, 0.2));
        let (v_g, v_u, v_dn, v_proj) = (det(26, 32 * 16, 0.2), det(27, 32 * 16, 0.2), det(28, 16 * 32, 0.2), det(29, d * 16, 0.2));
        let (v_n1, v_n2, v_n3, v_n4, v_qn, v_kn) = (ones(16), ones(16), ones(16), ones(16), ones(8), ones(8));
        let tok_json = serde_json::json!({
            "version": "1.0",
            "added_tokens": [
                {"id": 0, "content": "<pad>", "special": true},
                {"id": 1, "content": "<bos>", "special": true},
                {"id": 2, "content": "<|image|>", "special": true}
            ],
            "model": {
                "type": "WordLevel",
                "vocab": {"<pad>": 0, "<bos>": 1, "<|image|>": 2, "hi": 3, "bye": 4, "hello": 5},
                "unk_token": "<pad>"
            },
            "pre_tokenizer": {"type": "WhitespaceSplit"}
        });
        let tok_bytes = serde_json::to_vec(&tok_json).unwrap();
        let tensor_rows: Vec<(&str, Vec<u64>, &[f32])> = vec![
            ("model.language_model.embed_tokens.weight", vec![vocab as u64, d as u64], &t_emb),
            ("model.language_model.norm.weight", vec![d as u64], &t_norm),
            ("model.language_model.layers.0.input_layernorm.weight", vec![d as u64], &t_n1),
            ("model.language_model.layers.0.post_attention_layernorm.weight", vec![d as u64], &t_n2),
            ("model.language_model.layers.0.pre_feedforward_layernorm.weight", vec![d as u64], &t_n3),
            ("model.language_model.layers.0.post_feedforward_layernorm.weight", vec![d as u64], &t_n4),
            ("model.language_model.layers.0.self_attn.q_proj.weight", vec![q_out as u64, d as u64], &t_q),
            ("model.language_model.layers.0.self_attn.k_proj.weight", vec![kv_out as u64, d as u64], &t_k),
            ("model.language_model.layers.0.self_attn.v_proj.weight", vec![kv_out as u64, d as u64], &t_v),
            ("model.language_model.layers.0.self_attn.o_proj.weight", vec![d as u64, q_out as u64], &t_o),
            ("model.language_model.layers.0.self_attn.q_norm.weight", vec![g4_cfg.head_dim as u64], &t_qn),
            ("model.language_model.layers.0.self_attn.k_norm.weight", vec![g4_cfg.head_dim as u64], &t_kn),
            ("model.language_model.layers.0.mlp.gate_proj.weight", vec![inter as u64, d as u64], &t_g),
            ("model.language_model.layers.0.mlp.up_proj.weight", vec![inter as u64, d as u64], &t_u),
            ("model.language_model.layers.0.mlp.down_proj.weight", vec![d as u64, inter as u64], &t_dn),
            ("model.vision_tower.patch_embedder.input_proj.weight", vec![16, 12], &v_in),
            ("model.vision_tower.patch_embedder.position_embedding_table", vec![2, 8, 16], &v_pos),
            ("model.vision_tower.encoder.layers.0.input_layernorm.weight", vec![16], &v_n1),
            ("model.vision_tower.encoder.layers.0.post_attention_layernorm.weight", vec![16], &v_n2),
            ("model.vision_tower.encoder.layers.0.pre_feedforward_layernorm.weight", vec![16], &v_n3),
            ("model.vision_tower.encoder.layers.0.post_feedforward_layernorm.weight", vec![16], &v_n4),
            ("model.vision_tower.encoder.layers.0.self_attn.q_proj.weight", vec![16, 16], &v_q),
            ("model.vision_tower.encoder.layers.0.self_attn.k_proj.weight", vec![16, 16], &v_k),
            ("model.vision_tower.encoder.layers.0.self_attn.v_proj.weight", vec![16, 16], &v_v),
            ("model.vision_tower.encoder.layers.0.self_attn.o_proj.weight", vec![16, 16], &v_o),
            ("model.vision_tower.encoder.layers.0.self_attn.q_norm.weight", vec![8], &v_qn),
            ("model.vision_tower.encoder.layers.0.self_attn.k_norm.weight", vec![8], &v_kn),
            ("model.vision_tower.encoder.layers.0.mlp.gate_proj.weight", vec![32, 16], &v_g),
            ("model.vision_tower.encoder.layers.0.mlp.up_proj.weight", vec![32, 16], &v_u),
            ("model.vision_tower.encoder.layers.0.mlp.down_proj.weight", vec![16, 32], &v_dn),
            ("model.embed_vision.embedding_projection.weight", vec![d as u64, 16], &v_proj),
        ];
        let (dir, _) = write_test_cozy_folder("pr_l5b_g4v_lazy", cfg_json, &tensor_rows, &[("tokenizer.json", &tok_bytes)]);
        let tfs_ckpt = Checkpoint::folder(&dir, None).unwrap();
        let svc = NativeTextEncoderService::from_cozytensors_checkpoint(
            Arc::clone(&engine), &tfs_ckpt, Some("model"), NativeTextEncoderConfig::default(),
        ).unwrap();
        assert!(!svc.is_vision_loaded(), "vision tower must NEVER load eagerly on cold start");
        assert!(svc.has_native_vision(), "metadata must detect bundled Gemma-4V vision weights");
        assert!(svc.ggml_weights.as_ref().unwrap().keys().all(|k| !is_vision_or_mmproj_tensor_key(k)));

        let spec = PrefillExtractSpec { extract_layers: vec![0], output_dtype: DType::F32, ..PrefillExtractSpec::default() };
        let txt_only = svc.encode_multimodal("hi <|image|> bye", &[], &spec, None).unwrap();
        assert!(!svc.is_vision_loaded(), "text-only encode_multimodal must keep vision unloaded");
        assert!(txt_only.modality_tags.iter().all(|&t| t == 0));

        let mm_out = svc.encode_multimodal("hi <|image|> bye", &[rgb_4x4], &spec, None).unwrap();
        assert!(svc.is_vision_loaded(), "multimodal encode must lazily load Gemma4VisionTower");
        assert_eq!(mm_out.next_rope_pos, mm_out.output.token_count);
        assert_eq!(mm_out.modality_tags.iter().filter(|&&t| t == 1).count(), 1);
        let mm_diff = txt_only.output.hidden_states.iter().zip(&mm_out.output.hidden_states)
            .map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(mm_diff > 1e-3, "Gemma-4V encode_multimodal must alter hidden states (diff={mm_diff})");

        // 3. `NativeTextEncoderService` runtime `LlmLoraSet` support (+ 0.0 diff for strength=0.0).
        let (a, b) = (det(40, 2 * inter, 0.25), det(41, d * 2, 0.25));
        let (mut st_hdr, mut st_data) = (serde_json::Map::new(), Vec::<u8>::new());
        for (k, sh, vals) in [
            ("model.layers.0.mlp.down_proj.lora_A.weight", vec![2, inter], &a),
            ("model.layers.0.mlp.down_proj.lora_B.weight", vec![d, 2], &b),
        ] {
            let s = st_data.len();
            for &v in vals { st_data.extend_from_slice(&v.to_le_bytes()); }
            st_hdr.insert(k.into(), serde_json::json!({ "dtype": "F32", "shape": sh, "data_offsets": [s, st_data.len()] }));
        }
        let hb = serde_json::to_vec(&st_hdr).unwrap();
        let mut st_bytes = (hb.len() as u64).to_le_bytes().to_vec();
        st_bytes.extend_from_slice(&hb);
        st_bytes.extend_from_slice(&st_data);
        let lora = Arc::new(LlmLoraSet::new().with_adapter(
            LlmLoraAdapter::from_safetensors_bytes(&ctx, "magic_prompt", &st_bytes, Some(4.0), false, 0.5).unwrap(),
        ));
        let lora_zero = Arc::new(LlmLoraSet::new().with_adapter(
            LlmLoraAdapter::from_safetensors_bytes(&ctx, "zero", &st_bytes, Some(4.0), false, 0.0).unwrap(),
        ));
        let out_lora = svc.encode_multimodal("hello", &[], &spec, Some(Arc::clone(&lora))).unwrap();
        let out_base = svc.encode_multimodal("hello", &[], &spec, None).unwrap();
        let out_zero = svc.encode_multimodal("hello", &[], &spec, Some(lora_zero)).unwrap();
        assert_eq!(out_base.output.hidden_states, out_zero.output.hidden_states, "strength=0.0 must have exact 0.0 diff");
        let lora_diff = out_base.output.hidden_states.iter().zip(&out_lora.output.hidden_states)
            .map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(lora_diff > 1e-3, "TE LoRA must change hidden states (diff={lora_diff})");

        let _ = fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod block_count_tests;
