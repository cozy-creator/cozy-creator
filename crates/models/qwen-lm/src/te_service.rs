//! Zero-overhead native in-process [`strassen_model::TextEncoderService`] backed by
//! [`QwenLmModel`] + stateless [`PrefillOnlyCtx`] (`cr-401` M2B, `cr-418`).
//!
//! Strictly `#![forbid(unsafe_code)]`:
//! - Runs diffusion text encoding (FLUX.2, FLUX.3-Klein, Qwen-Image-2, MiniMax-H3, LTX-2.5,
//!   MOSS-Image, Kandinsky-6, etc.) directly in-process with ZERO `cozy-llama` IPC.
//! - Supports BOTH pure-Strassen CPU/GPU prefill ([`PrefillOnlyCtx::encode_hidden_states`]) and
//!   CUDA GGML quantized prefill ([`crate::cuda_decode::prefill_hidden_states_cuda`] via `mmq` /
//!   cuDNN FlashAttention / GDN Tensor Core MMA when a [`GgmlWeightBank`] is attached on CUDA).
//! - Structurally isolated from [`crate::ChatSessionState`] and [`crate::DeviceKvCache`]: holds
//!   ZERO mutable chat KV cache, GDN recurrence, QSA indexer, PLE window, or MTP state!

#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::internal::tokenizer::{EncodeOptions, Tokenizer};
use strassen::nn::{cat, contiguous, has_ggml_ops, to_dtype};
use strassen::tensor::{DType, Tensor};
use strassen::{Error, Result};
use strassen_model::{ModelError, TextEncodeOutput, TextEncodeRequest, TextEncoderService};

use crate::cuda_decode::{GgmlWeightBank, prefill_hidden_states_cuda};
use crate::model::QwenLmModel;
use crate::prefill::{
    HiddenStatePacking, PrefillExtractSpec, PrefillOnlyCtx, PrefillOutput, TePrefixKey,
};
use crate::vision::VisionPrefillInjection;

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
}

/// Adapter wrapping Strassen's pure-Rust HuggingFace `tokenizer.json` [`Tokenizer`].
#[derive(Debug, Clone)]
pub struct StrassenTokenizerAdapter {
    tokenizer: Tokenizer,
    options: EncodeOptions,
}

impl StrassenTokenizerAdapter {
    pub fn new(tokenizer: Tokenizer, options: EncodeOptions) -> Self {
        Self { tokenizer, options }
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

    #[inline]
    pub fn model(&self) -> &Arc<QwenLmModel> {
        &self.model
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

    /// Resolve a [`TextEncodeRequest`]'s `layer_indices` (supporting Python-style negative indices
    /// like `-1` = last layer, `-2` = penultimate) into a concrete [`PrefillExtractSpec`].
    pub fn resolve_extract_spec(&self, req: &TextEncodeRequest) -> Result<PrefillExtractSpec> {
        let mut spec = self.config.default_extract_spec.clone();
        if !req.layer_indices.is_empty() {
            let n_layers = self.model.config.num_hidden_layers;
            let mut resolved = Vec::with_capacity(req.layer_indices.len());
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
            let max_layer = resolved.iter().copied().max().map(|m| m + 1);
            spec.extract_layers = resolved;
            spec.hf_hidden_state_index = false;
            spec.include_final_norm = false;
            spec.pre_final_norm = false;
            spec.early_exit_layer = max_layer;
            spec.packing = HiddenStatePacking::ConcatLastDim;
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

        // When CUDA + GGML quantized weights are present and no vision injection is needed,
        // dispatch CUDA `mmq`/FlashAttention/GDN prefill directly!
        if vision.is_none()
            && ctx.engine().is_cuda()
            && has_ggml_ops(&ctx)
            && let Some(ref bank) = self.ggml_weights
        {
            return encode_cuda_ggml_prefill(&ctx, &self.model, bank, token_ids, spec);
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
        let _guard = self.exec_lock.lock().unwrap_or_else(|e| e.into_inner());
        let ctx = StepCtx::with_engine(Arc::clone(&self.engine), self.config.scratch_capacity_bytes)?;

        let prefill_out = if ctx.engine().is_cuda()
            && has_ggml_ops(&ctx)
            && let Some(ref bank) = self.ggml_weights
        {
            encode_cuda_ggml_prefill(&ctx, &self.model, bank, token_ids, spec)?
        } else {
            self.prefill
                .encode_hidden_states(&ctx, &self.model, token_ids, None, spec)?
        };

        let shape = prefill_out.hidden_states.shape().to_vec();
        let hidden_states = ctx.to_host_f32(&prefill_out.hidden_states)?;
        let out_seq_len = prefill_out.seq_len;
        let out_dim = *shape.last().unwrap_or(&self.model.config.hidden_size);

        let trimmed_mask = attention_mask.map(|m| {
            if spec.drop_prefix_tokens < m.len() {
                m[spec.drop_prefix_tokens..].to_vec()
            } else {
                vec![1u8; out_seq_len]
            }
        });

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
            image_pad_mask: None,
            pooled,
            token_count: out_seq_len,
        })
    }
}

impl TextEncoderService for NativeTextEncoderService {
    fn encode(&self, req: &TextEncodeRequest) -> strassen_model::Result<TextEncodeOutput> {
        let formatted = self.format_prompt(&req.prompt, req.system_prompt.as_deref());
        let tokenized = self
            .tokenizer
            .tokenize(&formatted, req.max_tokens)
            .map_err(|e| ModelError::TextEncoder(e.to_string()))?;
        let spec = self
            .resolve_extract_spec(req)
            .map_err(|e| ModelError::TextEncoder(e.to_string()))?;
        self.encode_tokens(&tokenized.input_ids, Some(tokenized.attention_mask), &spec)
            .map_err(ModelError::Strassen)
    }

    fn supports_layer_extraction(&self) -> bool {
        true
    }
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
    let mut captured: Vec<(String, Tensor)> = Vec::new();
    if spec.extract_embedding {
        let emb = crate::cuda_decode::embed_tokens_cuda_or_plain(ctx, model, bank, token_ids)?;
        captured.push(("embedding".into(), emb));
    }
    for &idx in &spec.extract_layers {
        let l_idx = if spec.hf_hidden_state_index {
            if idx == 0 {
                continue;
            }
            idx - 1
        } else {
            idx
        };
        if let Some(t) = layer_states.get(l_idx) {
            captured.push((format!("l_out-{l_idx}"), t.clone()));
        }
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
        captured.push((format!("l_out-{}", needed_layers.saturating_sub(1)), last.clone()));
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

    let hidden_states = match spec.packing {
        HiddenStatePacking::Separate => per_layer_states
            .last()
            .ok_or_else(|| Error::Config("no hidden states captured".into()))?
            .1
            .clone(),
        HiddenStatePacking::ConcatLastDim | HiddenStatePacking::GemmaInterleaved => {
            if per_layer_states.len() == 1 {
                per_layer_states[0].1.clone()
            } else {
                let refs: Vec<&Tensor> = per_layer_states.iter().map(|(_, t)| t).collect();
                cat(ctx, &refs, 2)?
            }
        }
    };
    let _ = DType::Bf16;

    Ok(PrefillOutput {
        hidden_states,
        per_layer_states,
        seq_len: out_seq_len,
        effective_layers_executed: needed_layers,
        image_pad_mask: vec![0u8; out_seq_len],
    })
}
