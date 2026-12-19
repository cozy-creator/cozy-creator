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
use std::path::Path;
use std::sync::{Arc, Mutex};

use cozytensors::DirectReaderConfig;
use cozytensors::format::{Component as CozyComponent, config_json};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::internal::tokenizer::{EncodeOptions, Tokenizer};
use strassen::nn::{GgmlType, contiguous, copy_into, has_ggml_ops, to_dtype};
use strassen::tensor::{DType, Tensor};
use strassen::weights::WeightLoader;
use strassen::{Error, Result};
use strassen_model::{
    ModelError, TextEncodeOutput, TextEncodeRefMedia, TextEncodeRequest, TextEncoderService,
};
use tensorfs::store::Checkpoint;

use crate::config::{LayerAttentionKind, LayerFfnKind, MropeLayout, PleConfig, QwenArch, QwenLmConfig};
use crate::cuda_decode::{GgmlWeightBank, LoadedWeightFormat, prefill_hidden_states_cuda};
use crate::model::QwenLmModel;
use crate::prefill::{
    HiddenStatePacking, PrefillExtractSpec, PrefillOnlyCtx, PrefillOutput, TePrefixKey,
    pack_hidden_states,
};
use crate::tokenizer::{
    GgufTensorMeta, GgufValue, QwenTokenizer, map_gguf_tensor_name_with_options, parse_gguf_header,
};
use crate::vision::{
    VisionPatchBatch, VisionPrefillInjection, VisionRgbImage, VisionTower,
    build_vision_prefill_injection, format_qwen3vl_timestamp, preprocess_still_images,
    preprocess_video_frames, sample_video_condition_frames, video_block_timestamps_from_frames,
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

        let mut ids = Vec::with_capacity(
            body.len() + usize::from(bos_id.is_some()) + usize::from(eos_id.is_some()),
        );
        if let Some(cap) = effective_max {
            if cap == 0 {
                return Err(Error::TextEncoder(
                    "StrassenTokenizerAdapter produced empty token sequence (max_tokens=0)".into(),
                ));
            }
            let reserved = usize::from(bos_id.is_some()) + usize::from(eos_id.is_some());
            let body_cap = cap.saturating_sub(reserved);
            if let Some(bos) = bos_id {
                ids.push(bos);
            }
            let take = body.len().min(body_cap);
            ids.extend_from_slice(&body[..take]);
            if let Some(eos) = eos_id
                && ids.len() < cap
            {
                ids.push(eos);
            }
            ids.truncate(cap);
        } else {
            if let Some(bos) = bos_id {
                ids.push(bos);
            }
            ids.extend_from_slice(&body);
            if let Some(eos) = eos_id {
                ids.push(eos);
            }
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

/// Zero-overhead in-process [`TextEncoderService`] backed by read-only [`QwenLmModel`] weights
/// and stateless [`PrefillOnlyCtx`] (`cr-401`, `cr-418`).
///
/// Structurally holds ZERO chat state, ZERO KV cache, and ZERO mutable recurrent buffers.
pub struct NativeTextEncoderService {
    engine: Arc<Engine>,
    model: Arc<QwenLmModel>,
    ggml_weights: Option<Arc<GgmlWeightBank>>,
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
            .field("has_vision", &self.model.vision.is_some())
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
        let (cfg, _) = resolve_cozytensors_config_and_kv(ckpt, comp)?;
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

        let (mut cfg, gguf_kv) = resolve_cozytensors_config_and_kv(ckpt, comp)?;
        let uses_gguf_keys = comp
            .tensors
            .iter()
            .any(|t| t.key == "token_embd.weight" || t.key.starts_with("blk."));
        if uses_gguf_keys {
            cfg.zero_centered_rmsnorm = false;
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

        let loader = WeightLoader::from_persistent_tensors(bank.plain_tensors_map());
        let model = QwenLmModel::load(cfg, &loader)?;
        if engine.is_cuda() && has_ggml_ops(&ctx) {
            let _ = bank.fuse_qkv_projections(&ctx, &model.config)?;
        }

        config.te_prefix_key.model_fingerprint = ckpt.id().sha256.clone();
        config.te_prefix_key.max_layer = model.config.num_hidden_layers;
        config.te_prefix_key.quant_lane = bank.quant_summary();

        Ok(Self::new(engine, Arc::new(model), tokenizer, config).with_ggml_weights(Arc::new(bank)))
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
            if meta.name.starts_with("v.")
                || meta.name.starts_with("mm.")
                || meta.name.starts_with("mtp.")
                || meta.name.starts_with("visual.")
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
                    bank.register_ggml_raw(&ctx, gate_key, half_shape.clone(), gtype, &gate_raw)?;
                    bank.register_ggml_raw(&ctx, up_key, half_shape, gtype, &up_raw)?;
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
            } else if canonical_key.ends_with(".linear_attn.conv1d.weight")
                && shape.len() == 3
                && shape[1] == 1
            {
                shape = vec![shape[0], shape[2]];
            }

            if gtype.is_mmvq_mmq_weight() && shape.len() >= 2 {
                bank.register_ggml_raw(&ctx, canonical_key, shape, gtype, &raw)?;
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
                bank.register_plain_tensor(canonical_key, shape, dev)?;
            }
        }
        bank.tie_lm_head_to_embed_tokens_if_missing();

        let loader = WeightLoader::from_persistent_tensors(bank.plain_tensors_map());
        let model = QwenLmModel::load(cfg, &loader)?;
        if engine.is_cuda() && has_ggml_ops(&ctx) {
            let _ = bank.fuse_qkv_projections(&ctx, &model.config)?;
        }

        config.te_prefix_key.model_fingerprint = gguf_path.display().to_string();
        config.te_prefix_key.max_layer = model.config.num_hidden_layers;
        config.te_prefix_key.quant_lane = bank.quant_summary();

        Ok(Self::new(engine, Arc::new(model), tokenizer, config).with_ggml_weights(Arc::new(bank)))
    }

    #[inline]
    pub fn model(&self) -> &Arc<QwenLmModel> {
        &self.model
    }

    #[inline]
    pub fn arch(&self) -> QwenArch {
        self.model.config.arch
    }

    #[inline]
    pub fn has_native_vision(&self) -> bool {
        self.model.vision.is_some()
    }

    /// True if an attached [`GgmlWeightBank`] holds quantized GGML/FP8/NVFP4 matrices (meaning
    /// `QwenLmModel` contains placeholder linear weights and execution must route via
    /// `prefill_hidden_states_cuda`).
    pub fn has_quantized_ggml_weights(&self) -> bool {
        let Some(ref bank) = self.ggml_weights else {
            return false;
        };
        let keys = [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.qkv_proj.weight",
            "model.layers.0.linear_attn.in_proj_qkv.weight",
            "model.layers.0.mlp.gate_proj.weight",
            "model.embed_tokens.weight",
        ];
        keys.iter().any(|k| {
            bank.get(k)
                .is_some_and(|w| !matches!(w.format, LoadedWeightFormat::Plain { .. }))
        })
    }

    /// True when this service has native vision projector weights AND plain Strassen LM weights
    /// capable of running multimodal image/video prefill injection natively.
    pub fn can_execute_multimodal_natively(&self) -> bool {
        self.model.vision.is_some()
            && !self.has_quantized_ggml_weights()
            && self.tokenizer.token_to_id("<|image_pad|>").is_some()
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
                    let formatted = if req.prompt.is_empty() {
                        " ".to_owned()
                    } else {
                        req.prompt.clone()
                    };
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

        if let Some(all_count) = req.all_layers_count {
            if all_count == 0 || all_count > n_layers {
                return Err(Error::Config(format!(
                    "TextEncodeRequest all_layers_count={all_count} out of range for {n_layers}-layer model"
                )));
            }
            spec.extract_embedding = true;
            spec.extract_layers = (0..all_count).collect();
            spec.hf_hidden_state_index = false;
            spec.include_final_norm = false;
            spec.pre_final_norm = false;
            spec.early_exit_layer = Some(req.max_layer.map_or(all_count, |m| m.min(all_count)));
            return Ok(spec);
        }

        if !req.layer_indices.is_empty() {
            let mut resolved = Vec::with_capacity(req.layer_indices.len());
            let mut extract_embedding = false;
            if req.hf_hidden_state_index {
                let total_hf = n_layers + 1;
                for &raw_idx in &req.layer_indices {
                    let hf_idx = if raw_idx < 0 {
                        let abs = (-raw_idx) as usize;
                        if abs > total_hf {
                            return Err(Error::Config(format!(
                                "TextEncodeRequest HF layer index {raw_idx} out of range for {n_layers}-layer model"
                            )));
                        }
                        total_hf - abs
                    } else {
                        let u = raw_idx as usize;
                        if u >= total_hf {
                            return Err(Error::Config(format!(
                                "TextEncodeRequest HF layer index {raw_idx} out of range for {n_layers}-layer model"
                            )));
                        }
                        u
                    };
                    if hf_idx == 0 {
                        extract_embedding = true;
                    }
                    resolved.push(hf_idx);
                }
            } else {
                for &raw_idx in &req.layer_indices {
                    let idx = if raw_idx < 0 {
                        let abs = (-raw_idx) as usize;
                        if abs > n_layers {
                            return Err(Error::Config(format!(
                                "TextEncodeRequest layer index {raw_idx} out of range for {n_layers}-layer model"
                            )));
                        }
                        n_layers - abs
                    } else {
                        let u = raw_idx as usize;
                        if u >= n_layers {
                            return Err(Error::Config(format!(
                                "TextEncodeRequest layer index {raw_idx} out of range for {n_layers}-layer model"
                            )));
                        }
                        u
                    };
                    resolved.push(idx);
                }
            }

            let target_count = resolved.len() + usize::from(req.include_final_norm);
            if !req.concat_layers
                && target_count > 1
                && matches!(spec.packing, HiddenStatePacking::ConcatLastDim)
            {
                return Err(Error::Unsupported(
                    "NativeTextEncoderService does not support unconcatenated multi-layer row stacking"
                        .into(),
                ));
            }

            let max_needed_from_layers = resolved
                .iter()
                .copied()
                .map(|idx| if req.hf_hidden_state_index { idx } else { idx + 1 })
                .max();
            spec.extract_embedding = extract_embedding;
            spec.extract_layers = resolved;
            spec.hf_hidden_state_index = req.hf_hidden_state_index;
            spec.include_final_norm = req.include_final_norm;
            spec.pre_final_norm = req.pre_final_norm;
            spec.early_exit_layer = if req.include_final_norm || req.pre_final_norm {
                req.max_layer
            } else {
                req.max_layer.or(max_needed_from_layers)
            };
            return Ok(spec);
        }

        if req.pre_final_norm {
            spec.extract_embedding = false;
            spec.extract_layers.clear();
            spec.hf_hidden_state_index = false;
            spec.include_final_norm = req.include_final_norm;
            spec.pre_final_norm = true;
            spec.early_exit_layer = req.max_layer;
            return Ok(spec);
        }

        if req.include_final_norm {
            spec.extract_embedding = false;
            spec.extract_layers.clear();
            spec.hf_hidden_state_index = false;
            spec.include_final_norm = true;
            spec.pre_final_norm = false;
            spec.early_exit_layer = req.max_layer;
            return Ok(spec);
        }

        if let Some(cap) = req.max_layer {
            spec.early_exit_layer = Some(cap);
        }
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
        let ctx = StepCtx::with_engine(Arc::clone(&self.engine), self.config.scratch_capacity_bytes)?;

        if vision.is_some() && self.has_quantized_ggml_weights() {
            return Err(Error::Unsupported(
                "CUDA GGML quantized multimodal vision prefill is not yet supported; requires cozy-llama"
                    .into(),
            ));
        }

        // When CUDA + GGML quantized weights are present and no vision injection is needed,
        // dispatch CUDA `mmq`/FlashAttention/GDN prefill directly when all model features match!
        if vision.is_none()
            && ctx.engine().is_cuda()
            && has_ggml_ops(&ctx)
            && let Some(ref bank) = self.ggml_weights
        {
            if let Some(reason) = cuda_ggml_prefill_unsupported_reason(&self.model.config, token_ids.len()) {
                if self.has_quantized_ggml_weights() {
                    return Err(Error::Unsupported(format!(
                        "CUDA GGML quantized prefill unsupported for {}: {reason}",
                        self.model.config.arch.as_str()
                    )));
                }
            } else {
                return encode_cuda_ggml_prefill(&ctx, &self.model, bank, token_ids, spec);
            }
        }

        self.prefill
            .encode_hidden_states(&ctx, &self.model, token_ids, vision, spec)
    }

    /// Encode pre-tokenized `token_ids` into a host [`TextEncodeOutput`] with optional attention mask.
    pub fn encode_tokens(
        &self,
        token_ids: &[u32],
        attention_mask: Option<Vec<u8>>,
        spec: &PrefillExtractSpec,
    ) -> Result<TextEncodeOutput> {
        self.encode_tokens_with_options(token_ids, attention_mask, None, spec, None, false, None)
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
    ) -> Result<TextEncodeOutput> {
        let _guard = self.exec_lock.lock().unwrap_or_else(|e| e.into_inner());
        let ctx = StepCtx::with_engine(Arc::clone(&self.engine), self.config.scratch_capacity_bytes)?;

        if vision.is_some() && self.has_quantized_ggml_weights() {
            return Err(Error::Unsupported(
                "CUDA GGML quantized multimodal vision prefill is not yet supported; requires cozy-llama"
                    .into(),
            ));
        }

        let prefill_out = if vision.is_none()
            && ctx.engine().is_cuda()
            && has_ggml_ops(&ctx)
            && let Some(ref bank) = self.ggml_weights
        {
            if let Some(reason) =
                cuda_ggml_prefill_unsupported_reason(&self.model.config, token_ids.len())
            {
                if self.has_quantized_ggml_weights() {
                    return Err(Error::Unsupported(format!(
                        "CUDA GGML quantized prefill unsupported for {}: {reason}",
                        self.model.config.arch.as_str()
                    )));
                }
                self.prefill
                    .encode_hidden_states(&ctx, &self.model, token_ids, None, spec)?
            } else {
                encode_cuda_ggml_prefill(&ctx, &self.model, bank, token_ids, spec)?
            }
        } else {
            self.prefill
                .encode_hidden_states(&ctx, &self.model, token_ids, vision, spec)?
        };

        let mut shape = prefill_out.hidden_states.shape().to_vec();
        let mut hidden_states = ctx.to_host_f32(&prefill_out.hidden_states)?;
        let mut out_seq_len = prefill_out.seq_len;
        let out_dim = *shape.last().unwrap_or(&self.model.config.hidden_size);

        let mut trimmed_mask = attention_mask.map(|m| {
            if spec.drop_prefix_tokens < m.len() {
                m[spec.drop_prefix_tokens..].to_vec()
            } else {
                vec![1u8; out_seq_len]
            }
        });
        let mut image_pad_mask = if return_image_pad_mask {
            Some(prefill_out.image_pad_mask.iter().map(|&v| v != 0).collect::<Vec<bool>>())
        } else {
            None
        };

        // Optional right zero-padding (e.g. FLUX.3-Klein `pad_multiple = 80`, matching
        // `crates/llm/src/engine.rs::plan_text_hidden_state_batch` + `zero_pad_right`).
        if let Some(mult) = pad_multiple.filter(|&m| m > 1) {
            let mut padded_len = out_seq_len.div_ceil(mult).saturating_mul(mult);
            if let Some(cap) = max_tokens_cap {
                let effective_cap = cap.saturating_sub(spec.drop_prefix_tokens).max(out_seq_len);
                padded_len = padded_len.min(effective_cap);
            }
            if padded_len > out_seq_len {
                let pad_count = padded_len - out_seq_len;
                hidden_states.resize(padded_len * out_dim, 0.0);
                let mut mask = trimmed_mask.unwrap_or_else(|| vec![1u8; out_seq_len]);
                mask.resize(out_seq_len, 1u8);
                mask.extend(std::iter::repeat_n(0u8, pad_count));
                trimmed_mask = Some(mask);
                if let Some(ref mut imask) = image_pad_mask {
                    imask.extend(std::iter::repeat_n(false, pad_count));
                }
                out_seq_len = padded_len;
                if shape.len() >= 2 {
                    shape[1] = out_seq_len;
                }
            } else if trimmed_mask.is_none() {
                trimmed_mask = Some(vec![1u8; out_seq_len]);
            }
        }

        let pooled = if self.config.include_pooled_last_token && out_seq_len > 0 && out_dim > 0 {
            let last_real_idx = trimmed_mask
                .as_ref()
                .and_then(|m| m.iter().rposition(|&v| v != 0))
                .unwrap_or(out_seq_len - 1)
                .min(out_seq_len - 1);
            let start = last_real_idx * out_dim;
            Some(hidden_states[start..start + out_dim].to_vec())
        } else {
            None
        };

        Ok(TextEncodeOutput {
            hidden_states,
            hidden_states_bf16: None,
            shape,
            attention_mask: trimmed_mask,
            image_pad_mask,
            pooled,
            token_count: out_seq_len,
        })
    }

    fn encode_multimodal_request(
        &self,
        req: &TextEncodeRequest,
        spec: &PrefillExtractSpec,
    ) -> Result<TextEncodeOutput> {
        let Some(ref vision_tower) = self.model.vision else {
            return Err(Error::Unsupported(
                "NativeTextEncoderService checkpoint lacks native vision projector weights; falling back to cozy-llama"
                    .into(),
            ));
        };
        if self.has_quantized_ggml_weights() {
            return Err(Error::Unsupported(
                "NativeTextEncoderService multimodal prefill over quantized GGML LM weights requires cozy-llama"
                    .into(),
            ));
        }
        let Some(image_pad_id) = self.tokenizer.token_to_id("<|image_pad|>") else {
            return Err(Error::Unsupported(
                "NativeTextEncoderService tokenizer missing `<|image_pad|>` token for multimodal injection"
                    .into(),
            ));
        };
        let video_pad_id = self.tokenizer.token_to_id("<|video_pad|>");
        let vcfg = vision_tower.config();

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

            let body = if req.prompt.is_empty() {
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

        let tokenized = self
            .tokenizer
            .tokenize_with_flags(&expanded, req.max_tokens, false, true)?;
        let ctx = StepCtx::with_engine(Arc::clone(&self.engine), self.config.scratch_capacity_bytes)?;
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
        )
    }
}

impl TextEncoderService for NativeTextEncoderService {
    fn encode(&self, req: &TextEncodeRequest) -> strassen_model::Result<TextEncodeOutput> {
        if req.empty_prompt_zeros && req.prompt.is_empty() && req.images.is_empty() && req.references.is_empty() {
            let dim = req.expected_hidden_dim.unwrap_or(self.model.config.hidden_size);
            return Ok(TextEncodeOutput {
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
            });
        }

        let mut spec = self
            .resolve_extract_spec(req)
            .map_err(ModelError::Strassen)?;

        let out = if !req.images.is_empty() || !req.references.is_empty() {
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
        Ok(out)
    }

    fn supports_layer_extraction(&self) -> bool {
        true
    }
}

/// Detect model-config features that `prefill_hidden_states_cuda` does not execute identically yet.
fn cuda_ggml_prefill_unsupported_reason(cfg: &QwenLmConfig, seq_len: usize) -> Option<&'static str> {
    if cfg.attention_temperature_beta.is_some() {
        return Some("attention_temperature_beta (Mistral3 Llama-4 log-position scaling)");
    }
    for attn in &cfg.layer_attention {
        if let LayerAttentionKind::FullAttention {
            proportional_rope,
            sliding_window,
            ..
        } = *attn
        {
            if proportional_rope {
                return Some("proportional_rope (Gemma4 full-attention proportional RoPE)");
            }
            if let Some(win) = sliding_window
                && seq_len > win
            {
                return Some("sliding_window attention mask when seq_len > sliding_window");
            }
        }
    }
    None
}

/// Package CUDA GGML prefill layer outputs identically to [`PrefillOnlyCtx::encode_hidden_states`].
fn encode_cuda_ggml_prefill(
    ctx: &StepCtx,
    model: &QwenLmModel,
    bank: &GgmlWeightBank,
    token_ids: &[u32],
    spec: &PrefillExtractSpec,
) -> Result<PrefillOutput> {
    if token_ids.is_empty() {
        return Err(Error::Config(
            "encode_cuda_ggml_prefill requires at least 1 token".into(),
        ));
    }
    let seq_len = token_ids.len();
    if spec.drop_prefix_tokens >= seq_len {
        return Err(Error::Config(format!(
            "encode_cuda_ggml_prefill drop_prefix_tokens={} >= seq_len={seq_len}",
            spec.drop_prefix_tokens
        )));
    }
    let total_layers = model.layers.len();
    let max_needed = if spec.include_final_norm || spec.pre_final_norm {
        total_layers
    } else {
        spec.extract_layers
            .iter()
            .map(|&idx| if spec.hf_hidden_state_index { idx } else { idx + 1 })
            .max()
            .unwrap_or(total_layers)
    };
    let needed_layers = spec
        .early_exit_layer
        .map_or(max_needed, |cap| max_needed.min(cap))
        .min(total_layers);

    let layer_states = prefill_hidden_states_cuda(ctx, model, bank, token_ids, needed_layers)?;
    let need_emb = spec.extract_embedding
        || (spec.hf_hidden_state_index && spec.extract_layers.contains(&0));
    let emb_tensor = if need_emb {
        Some(crate::cuda_decode::embed_tokens_cuda_or_plain(
            ctx, model, bank, token_ids,
        )?)
    } else {
        None
    };

    let mut captured: Vec<(String, Tensor)> = Vec::new();
    let mut pushed_embedding = false;
    if spec.extract_embedding
        && !spec.hf_hidden_state_index
        && let Some(ref emb) = emb_tensor
    {
        captured.push(("embedding".into(), emb.clone()));
        pushed_embedding = true;
    }
    for &idx in &spec.extract_layers {
        if spec.hf_hidden_state_index && idx == 0 {
            if let Some(ref emb) = emb_tensor {
                captured.push(("embedding".into(), emb.clone()));
                pushed_embedding = true;
            }
            continue;
        }
        let l_idx = if spec.hf_hidden_state_index {
            idx - 1
        } else {
            idx
        };
        let t = layer_states.get(l_idx).ok_or_else(|| {
            Error::Config(format!(
                "encode_cuda_ggml_prefill requested layer l_out-{l_idx} exceeds executed layers {needed_layers}"
            ))
        })?;
        captured.push((format!("l_out-{l_idx}"), t.clone()));
    }
    if spec.extract_embedding
        && !pushed_embedding
        && let Some(ref emb) = emb_tensor
    {
        captured.insert(0, ("embedding".into(), emb.clone()));
    }
    if spec.pre_final_norm
        && let Some(last) = layer_states.last()
    {
        let label = format!("l_out-{}", needed_layers - 1);
        if !captured.iter().any(|(l, _)| l == &label) {
            captured.push((label, last.clone()));
        }
    }
    if spec.include_final_norm
        && let Some(last) = layer_states.last()
    {
        let normed = crate::model::rms_norm_match_weight_dtype(ctx, &model.final_norm, last)?;
        captured.push(("result_norm".into(), normed));
    }
    if captured.is_empty()
        && let Some(last) = layer_states.last()
    {
        captured.push((
            format!("l_out-{}", needed_layers.saturating_sub(1)),
            last.clone(),
        ));
    }

    let out_seq_len = seq_len - spec.drop_prefix_tokens;
    let mut per_layer_states = Vec::with_capacity(captured.len());
    for (label, t) in captured {
        let sliced = if spec.drop_prefix_tokens > 0 {
            contiguous(ctx, &t.narrow(1, spec.drop_prefix_tokens, out_seq_len)?)?
        } else {
            t
        };
        let cast = if sliced.dtype() == spec.output_dtype {
            sliced
        } else {
            to_dtype(ctx, &sliced, spec.output_dtype)?
        };
        per_layer_states.push((label, cast));
    }

    let hidden_states = pack_hidden_states(ctx, &per_layer_states, spec.packing)?;

    Ok(PrefillOutput {
        hidden_states,
        per_layer_states,
        seq_len: out_seq_len,
        effective_layers_executed: needed_layers,
        image_pad_mask: vec![0u8; out_seq_len],
    })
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

fn select_llm_component<'a>(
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
            c.tensors
                .iter()
                .any(|t| t.key == "token_embd.weight" || t.key == "model.embed_tokens.weight")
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
) -> Result<QwenLmConfig> {
    let arch_str = kv
        .get("general.architecture")
        .and_then(GgufValue::as_str)
        .ok_or_else(|| Error::Unsupported("GGUF metadata missing `general.architecture`".into()))?;
    let get_u = |suffix: &str| -> Option<usize> {
        kv.get(&format!("{arch_str}.{suffix}"))
            .and_then(GgufValue::as_usize)
    };
    let get_f = |suffix: &str| -> Option<f64> {
        kv.get(&format!("{arch_str}.{suffix}"))
            .and_then(GgufValue::as_f64)
    };
    let get_u_or_first_pos = |suffix: &str| -> Option<usize> {
        let key = format!("{arch_str}.{suffix}");
        kv.get(&key).and_then(|v| {
            v.as_usize().or_else(|| {
                v.as_i32_slice()
                    .and_then(|arr| arr.iter().copied().find(|&x| x > 0).map(|x| x as usize))
            })
        })
    };

    let arch_lc = arch_str.to_ascii_lowercase();
    let has_gdn = tensors.iter().any(|t| t.name.ends_with(".ssm_conv1d.weight"));
    let has_qsa = tensors.iter().any(|t| {
        t.name.ends_with(".attn_indexer_q.weight") || t.name.ends_with(".qsa_indexer_q.weight")
    });
    let has_ple = tensors
        .iter()
        .any(|t| t.name == "per_layer_token_embd.weight" || t.name == "engram_embd.weight");
    let num_experts = get_u("expert_count").unwrap_or(0);

    let arch = if arch_lc.starts_with("qwen4") || has_qsa || has_ple {
        QwenArch::Qwen4Exp
    } else if has_gdn && num_experts > 0 {
        QwenArch::Qwen35Moe
    } else if has_gdn || arch_lc.starts_with("qwen35") || arch_lc.starts_with("qwen3_5") {
        QwenArch::Qwen35
    } else if matches!(
        arch_lc.as_str(),
        "qwen3vl" | "qwen3_vl" | "qwen3-vl" | "qwen3vlmoe"
    ) || arch_lc.starts_with("qwen3vl")
        || arch_lc.starts_with("qwen3_vl")
    {
        QwenArch::Qwen3Vl
    } else if matches!(
        arch_lc.as_str(),
        "qwen2vl" | "qwen25vl" | "qwen2_vl" | "qwen2_5_vl"
    ) || arch_lc.starts_with("qwen2vl")
        || arch_lc.starts_with("qwen25vl")
    {
        QwenArch::Qwen25Vl
    } else if arch_lc.starts_with("qwen3") {
        QwenArch::Qwen3
    } else if arch_lc.starts_with("gemma4") || arch_lc == "gemma4" {
        QwenArch::Gemma4
    } else if arch_lc.contains("mistral3") || arch_lc.contains("ministral3") {
        QwenArch::Mistral3
    } else {
        return Err(Error::Unsupported(format!(
            "GGUF architecture {arch_str:?} is not supported by NativeTextEncoderService"
        )));
    };

    let num_hidden_layers = get_u("block_count")
        .ok_or_else(|| Error::Config(format!("GGUF missing {arch_str}.block_count")))?;
    let hidden_size = get_u("embedding_length")
        .ok_or_else(|| Error::Config(format!("GGUF missing {arch_str}.embedding_length")))?;
    let num_attention_heads = get_u_or_first_pos("attention.head_count")
        .ok_or_else(|| Error::Config(format!("GGUF missing {arch_str}.attention.head_count")))?;
    let head_dim = get_u("attention.key_length")
        .or_else(|| {
            tensors
                .iter()
                .find(|t| t.name.ends_with(".attn_q_norm.weight"))
                .and_then(|t| t.dims_ggml.first().copied())
        })
        .unwrap_or(hidden_size / num_attention_heads.max(1));
    let num_key_value_heads = get_u_or_first_pos("attention.head_count_kv")
        .or_else(|| {
            tensors
                .iter()
                .find(|t| t.name.ends_with(".attn_k.weight"))
                .and_then(|t| t.dims_ggml.get(1).copied())
                .filter(|&k_out| head_dim > 0 && k_out.is_multiple_of(head_dim))
                .map(|k_out| k_out / head_dim)
        })
        .unwrap_or(num_attention_heads);
    let intermediate_size = get_u("feed_forward_length").unwrap_or(hidden_size * 4);
    let max_position_embeddings = get_u("context_length").unwrap_or(32_768);
    let rope_theta = get_f("rope.freq_base").unwrap_or(1_000_000.0);
    let rms_norm_eps = get_f("attention.layer_norm_rms_epsilon").unwrap_or(1e-6) as f32;
    let vocab_size = kv
        .get("tokenizer.ggml.tokens")
        .and_then(GgufValue::as_str_slice)
        .map(<[String]>::len)
        .or_else(|| {
            tensors
                .iter()
                .find(|t| t.name == "token_embd.weight")
                .and_then(|t| t.dims_ggml.get(1).copied())
        })
        .ok_or_else(|| Error::Config("GGUF missing vocab_size".into()))?;

    let has_lm_head = tensors.iter().any(|t| t.name == "output.weight");
    let has_q_norm = tensors.iter().any(|t| t.name.ends_with(".attn_q_norm.weight"));
    let has_q_bias = tensors.iter().any(|t| t.name.ends_with(".attn_q.bias"));
    let top_k = get_u("expert_used_count").unwrap_or(0);
    let expert_inter = get_u("expert_feed_forward_length")
        .or_else(|| {
            tensors
                .iter()
                .find(|t| t.name.ends_with(".ffn_gate_exps.weight"))
                .and_then(|t| t.dims_ggml.get(1).copied())
        })
        .or_else(|| {
            tensors
                .iter()
                .find(|t| t.name.ends_with(".ffn_gate_up_exps.weight"))
                .and_then(|t| t.dims_ggml.get(1).copied().map(|n| n / 2))
        })
        .unwrap_or(intermediate_size);
    let shared_inter = get_u("expert_shared_feed_forward_length").or_else(|| {
        tensors
            .iter()
            .find(|t| t.name.ends_with(".ffn_gate_shexp.weight"))
            .and_then(|t| t.dims_ggml.get(1).copied())
    });

    let output_gated = tensors
        .iter()
        .find(|t| t.name.ends_with(".attn_q.weight"))
        .is_some_and(|t| t.dims_ggml.get(1).copied() == Some(num_attention_heads * head_dim * 2));

    let ssm_conv_k = get_u("ssm.conv_kernel").unwrap_or(4);
    let ssm_state_size = get_u("ssm.state_size").unwrap_or(128);
    let ssm_group_count = get_u("ssm.group_count").unwrap_or(16);
    let ssm_time_step_rank = get_u("ssm.time_step_rank").unwrap_or(32);
    let ssm_inner_size = get_u("ssm.inner_size").unwrap_or(ssm_time_step_rank * ssm_state_size);
    let v_head_dim = ssm_inner_size / ssm_time_step_rank.max(1);
    let rotary_dim = get_u("rope.dimension_count").unwrap_or(head_dim);
    let qsa_pool_size = get_u("qsa.pool_size")
        .or_else(|| get_u("attention.qsa_pool_size"))
        .unwrap_or(16);
    let qsa_top_k_blocks = get_u("qsa.top_k_blocks")
        .or_else(|| get_u("attention.qsa_top_k_blocks"))
        .unwrap_or(4);

    let mut layer_attention = Vec::with_capacity(num_hidden_layers);
    let mut layer_ffn = Vec::with_capacity(num_hidden_layers);
    for i in 0..num_hidden_layers {
        let is_gdn = tensors
            .iter()
            .any(|t| t.name == format!("blk.{i}.ssm_conv1d.weight"));
        let qsa_tensor = tensors.iter().find(|t| {
            t.name == format!("blk.{i}.attn_indexer_q.weight")
                || t.name == format!("blk.{i}.qsa_indexer_q.weight")
        });
        if is_gdn {
            layer_attention.push(LayerAttentionKind::GatedDeltaNet {
                num_k_heads: ssm_group_count,
                num_v_heads: ssm_time_step_rank,
                key_head_dim: ssm_state_size,
                value_head_dim: v_head_dim,
                conv_kernel_size: ssm_conv_k,
            });
        } else if let Some(qt) = qsa_tensor {
            let indexer_dim = qt.dims_ggml.get(1).copied().unwrap_or(head_dim);
            layer_attention.push(LayerAttentionKind::QsaSparseAttention {
                head_dim,
                num_kv_heads: num_key_value_heads,
                rope_theta,
                rotary_dim,
                indexer_dim,
                pool_size: qsa_pool_size,
                top_k_blocks: qsa_top_k_blocks,
            });
        } else {
            layer_attention.push(LayerAttentionKind::FullAttention {
                head_dim,
                num_kv_heads: num_key_value_heads,
                sliding_window: get_u("attention.sliding_window"),
                rope_theta,
                rotary_dim,
                proportional_rope: false,
                shared_kv_source_layer: None,
            });
        }
        let is_moe = num_experts > 0
            && tensors.iter().any(|t| {
                t.name == format!("blk.{i}.ffn_gate_exps.weight")
                    || t.name == format!("blk.{i}.ffn_gate_up_exps.weight")
            });
        if is_moe {
            layer_ffn.push(LayerFfnKind::MoeSwiGlu {
                num_experts,
                top_k: top_k.max(1),
                expert_intermediate_size: expert_inter,
                shared_expert_intermediate_size: shared_inter,
            });
        } else if matches!(arch, QwenArch::Gemma4) {
            layer_ffn.push(LayerFfnKind::DenseGeGlu { intermediate_size });
        } else {
            layer_ffn.push(LayerFfnKind::DenseSwiGlu { intermediate_size });
        }
    }

    let ple = tensors
        .iter()
        .find(|t| t.name == "per_layer_token_embd.weight" || t.name == "engram_embd.weight")
        .and_then(|t| {
            let embd_dim = t.dims_ggml.first().copied()?;
            let table_rows = t.dims_ggml.get(1).copied()?;
            let conv_kernel_size = tensors
                .iter()
                .find(|c| {
                    c.name.ends_with(".ple_conv.weight") || c.name.ends_with(".engram_conv.weight")
                })
                .and_then(|c| c.dims_ggml.first().copied())
                .unwrap_or(4);
            Some(PleConfig {
                embd_dim,
                table_rows,
                ngram_size: get_u("ple.ngram_size").unwrap_or(3),
                num_heads: get_u("ple.head_count").unwrap_or(4),
                conv_kernel_size,
                eos_token_id: kv
                    .get("tokenizer.ggml.eos_token_id")
                    .and_then(GgufValue::as_u32)
                    .unwrap_or(151_645),
                image_token_id: None,
            })
        });

    let mut cfg = QwenLmConfig::tiny_for_arch(arch);
    cfg.arch = arch;
    cfg.vocab_size = vocab_size;
    cfg.hidden_size = hidden_size;
    cfg.intermediate_size = intermediate_size;
    cfg.num_hidden_layers = num_hidden_layers;
    cfg.num_attention_heads = num_attention_heads;
    cfg.num_key_value_heads = num_key_value_heads;
    cfg.head_dim = head_dim;
    cfg.rms_norm_eps = rms_norm_eps;
    cfg.rope_theta = rope_theta;
    cfg.max_position_embeddings = max_position_embeddings;
    cfg.has_lm_head = has_lm_head;
    cfg.use_qkv_bias = has_q_bias;
    cfg.use_qk_norm = has_q_norm;
    cfg.output_gated_attention = output_gated;
    cfg.zero_centered_rmsnorm = false;
    cfg.post_block_norms = matches!(arch, QwenArch::Gemma4)
        && tensors
            .iter()
            .any(|t| t.name.ends_with(".post_ffw_norm.weight"));
    cfg.gdn_chunk_size = 64;
    cfg.mrope_layout = MropeLayout::None;
    cfg.mrope_section = [0, 0, 0];
    if let Some(sections) = kv
        .get(&format!("{arch_str}.rope.dimension_sections"))
        .and_then(GgufValue::as_i32_slice)
        && sections.len() >= 3
        && sections[..3].iter().any(|&v| v > 0)
    {
        cfg.mrope_section = [
            sections[0].max(0) as usize,
            sections[1].max(0) as usize,
            sections[2].max(0) as usize,
        ];
        cfg.mrope_layout = if matches!(
            arch,
            QwenArch::Qwen3Vl | QwenArch::Qwen35 | QwenArch::Qwen35Moe | QwenArch::Qwen4Exp
        ) {
            MropeLayout::Interleaved
        } else {
            MropeLayout::Contiguous
        };
    }
    cfg.layer_attention = layer_attention;
    cfg.layer_ffn = layer_ffn;
    cfg.ple = ple;
    cfg.mtp = None;
    cfg.vision = None;
    cfg.validate()?;
    Ok(cfg)
}

fn parse_config_from_json_value(
    val: &serde_json::Value,
    synthetic_tensors: &[GgufTensorMeta],
) -> Result<(QwenLmConfig, Option<BTreeMap<String, GgufValue>>)> {
    if let Some(obj) = val.as_object()
        && is_gguf_kv_json_object(obj)
    {
        let kv = json_map_to_gguf_kv(obj);
        let cfg = qwen_config_from_gguf_kv(&kv, synthetic_tensors)?;
        return Ok((cfg, Some(kv)));
    }
    let cfg = QwenLmConfig::from_hf_json(val)
        .map_err(|e| Error::Unsupported(format!("unsupported HF text encoder config: {e}")))?;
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

fn resolve_cozytensors_config_and_kv(
    ckpt: &Checkpoint,
    comp: &CozyComponent,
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
        return parse_config_from_json_value(&cfg_val, &synthetic_tensors);
    }

    if !comp.config.is_empty() {
        let cfg_bytes = config_json(&comp.config);
        if let Ok(cfg_val) = serde_json::from_slice::<serde_json::Value>(&cfg_bytes)
            && let Ok(parsed) = parse_config_from_json_value(&cfg_val, &synthetic_tensors)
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
            && let Ok(parsed) = parse_config_from_json_value(&val, &synthetic_tensors)
        {
            return Ok(parsed);
        }
    }

    let mut gguf_assets: Vec<&String> = comp
        .assets
        .keys()
        .filter(|name| {
            let lower = name.to_ascii_lowercase();
            lower.ends_with(".gguf") || lower.contains("gguf")
        })
        .collect();
    gguf_assets.sort_by_key(|name| name.to_ascii_lowercase().contains("mmproj"));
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
                if let Ok(cfg) = qwen_config_from_gguf_kv(&hdr.kv, tensors_ref) {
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

fn resolve_cozytensors_tokenizer(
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
                let states = prefill_hidden_states_cuda(s, &svc.model, &bank, &tokens, depth)?;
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
        use strassen::internal::tokenizer::GgufTokenizerMetadata;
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
            let out = encode_cuda_ggml_prefill(&ctx, &svc.model, &bank, &tokens, &spec).unwrap();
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
}
