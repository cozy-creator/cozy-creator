//! Shared HuggingFace CLIP ByteLevel `</w>` BPE tokenizer (`cr-362`), CLIP text encoders
//! (`CLIPTextModel` ViT-L/14, `CLIPTextModelWithProjection` OpenCLIP-G/14, Kandinsky CLIP-L),
//! and CLIP vision encoders (`CLIPVisionModelWithProjection` ViT-H/14 / ViT-L/14).

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use strassen::ctx::StepCtx;
use strassen::internal::tokenizer::Tokenizer;
use strassen::nn::{
    self, Attention, AttnSpec, Conv2d, Conv2dConfig, LayerNorm, Linear, UlyssesMode,
};
use strassen::Layout;
use strassen::tensor::Tensor;
use strassen::manifest::WeightManifest;
use strassen::weights::{PinnedModule, WeightLoader, WeightTensor};

use crate::{Error, Result};

/// Standard CLIP `<|startoftext|>` token ID (`49406`).
pub const CLIP_BOS_TOKEN_ID: u32 = 49406;
/// Standard CLIP `<|endoftext|>` token ID (`49407`).
pub const CLIP_EOS_TOKEN_ID: u32 = 49407;
/// CLIP ViT-L pad token ID (`<|endoftext|>` = `49407`).
pub const CLIP_1_PAD_TOKEN_ID: u32 = 49407;
/// OpenCLIP ViT-bigG pad token ID (`"!"` = `0`).
pub const CLIP_2_PAD_TOKEN_ID: u32 = 0;
/// Standard CLIP sequence length (`77` tokens including BOS & EOS).
pub const CLIP_MAX_SEQUENCE_LENGTH: usize = 77;

/// Build a single HuggingFace CLIP ByteLevel `</w>` BPE [`Tokenizer`] directly from
/// `vocab.json` + `merges.txt` bytes with `unk_token` and `TemplateProcessing` post-processor
/// intact, returning `(tokenizer, bos_id, eos_id, pad_id)`.
pub fn build_clip_bpe_tokenizer(
    vocab_bytes: &[u8],
    merges_bytes: &[u8],
    pad_token: &str,
    default_pad_id: u32,
) -> Result<(Tokenizer, u32, u32, u32)> {
    let vocab_val: Value = serde_json::from_slice(vocab_bytes)
        .map_err(|e| Error::Config(format!("failed to parse CLIP vocab.json: {e}")))?;
    let vocab_obj = vocab_val
        .as_object()
        .ok_or_else(|| Error::Config("CLIP vocab.json root must be a JSON object".into()))?;

    let lookup_id = |tok: &str| -> Option<u32> {
        vocab_obj
            .get(tok)
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
    };
    let bos_id = lookup_id("<|startoftext|>").unwrap_or(CLIP_BOS_TOKEN_ID);
    let eos_id = lookup_id("<|endoftext|>").unwrap_or(CLIP_EOS_TOKEN_ID);
    let pad_id = lookup_id(pad_token).unwrap_or(default_pad_id);

    let merges_str = std::str::from_utf8(merges_bytes)
        .map_err(|e| Error::Config(format!("CLIP merges.txt is not valid UTF-8: {e}")))?;
    let mut merges_json = Vec::new();
    for raw_line in merges_str.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() || line.starts_with("#version") {
            continue;
        }
        if let Some((a, b)) = line.split_once(' ') {
            merges_json.push(json!([a, b]));
        }
    }

    let mut vocab_clone: Map<String, Value> = vocab_obj.clone();
    vocab_clone
        .entry("<|startoftext|>".to_owned())
        .or_insert_with(|| json!(bos_id));
    vocab_clone
        .entry("<|endoftext|>".to_owned())
        .or_insert_with(|| json!(eos_id));

    let doc = json!({
        "version": "1.0",
        "truncation": { "max_length": CLIP_MAX_SEQUENCE_LENGTH },
        "padding": {
            "length": CLIP_MAX_SEQUENCE_LENGTH,
            "pad_id": pad_id,
            "pad_token": pad_token,
        },
        "added_tokens": [
            { "id": bos_id, "content": "<|startoftext|>", "special": true },
            { "id": eos_id, "content": "<|endoftext|>", "special": true },
        ],
        "normalizer": { "type": "Lowercase" },
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "use_regex": true,
        },
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                { "SpecialToken": { "id": "<|startoftext|>", "type_id": 0 } },
                { "Sequence": { "id": "A", "type_id": 0 } },
                { "SpecialToken": { "id": "<|endoftext|>", "type_id": 0 } },
            ],
            "special_tokens": {
                "<|startoftext|>": { "id": "<|startoftext|>", "ids": [bos_id], "tokens": ["<|startoftext|>"] },
                "<|endoftext|>": { "id": "<|endoftext|>", "ids": [eos_id], "tokens": ["<|endoftext|>"] },
            }
        },
        "model": {
            "type": "BPE",
            "end_of_word_suffix": "</w>",
            "unk_token": "<|endoftext|>",
            "vocab": Value::Object(vocab_clone),
            "merges": Value::Array(merges_json),
        }
    });

    let tok = Tokenizer::from_json_value(&doc)
        .map_err(|e| Error::Config(format!("failed to build CLIP BPE tokenizer: {e}")))?;
    Ok((tok, bos_id, eos_id, pad_id))
}

/// Build a single HuggingFace CLIP ByteLevel `</w>` BPE [`Tokenizer`] directly from
/// `vocab.json` + `merges.txt` bytes.
pub fn load_clip_bpe_tokenizer(
    vocab_bytes: &[u8],
    merges_bytes: &[u8],
    pad_token: &str,
    default_pad_id: u32,
) -> Result<Tokenizer> {
    let (tok, _, _, _) =
        build_clip_bpe_tokenizer(vocab_bytes, merges_bytes, pad_token, default_pad_id)?;
    Ok(tok)
}

/// Pack raw body token IDs into `[BOS, body[..max_len-2], EOS, PAD...]` of exact length `max_len`.
///
/// Returns `(input_ids, eos_pos, truncated)`.
pub fn pack_clip_sequence(
    body: &[u32],
    bos: u32,
    eos: u32,
    pad: u32,
    max_len: usize,
) -> (Vec<u32>, usize, bool) {
    let body_cap = max_len.saturating_sub(2);
    let truncated = body.len() > body_cap;
    let kept = &body[..body.len().min(body_cap)];
    let mut ids = Vec::with_capacity(max_len);
    ids.push(bos);
    ids.extend_from_slice(kept);
    let eos_pos = ids.len();
    ids.push(eos);
    ids.resize(max_len, pad);
    (ids, eos_pos, truncated)
}

/// Unified single-tower CLIP BPE tokenizer producing exact length-77 padded token IDs and EOS
/// positions (`<|startoftext|>` BOS, `<|endoftext|>` EOS, configurable pad token).
#[derive(Debug, Clone)]
pub struct ClipTokenizer {
    inner: Tokenizer,
    bos_id: u32,
    eos_id: u32,
    pad_id: u32,
    max_len: usize,
}

impl ClipTokenizer {
    /// Parse from a HuggingFace `tokenizer.json` buffer (defaults `pad_id = eos_id`).
    pub fn from_tokenizer_json(raw: &[u8]) -> Result<Self> {
        let tok = Tokenizer::from_json_bytes(raw)
            .map_err(|e| Error::Config(format!("failed to parse CLIP tokenizer.json: {e}")))?;
        Ok(Self::from_tokenizer(tok))
    }

    /// Wrap an already-parsed [`Tokenizer`] using its special BOS/EOS tokens (`pad_id = eos_id`).
    pub fn from_tokenizer(tok: Tokenizer) -> Self {
        let bos_id = tok
            .special_tokens()
            .bos
            .as_ref()
            .map(|(_, id)| *id)
            .or_else(|| tok.token_to_id("<|startoftext|>"))
            .unwrap_or(CLIP_BOS_TOKEN_ID);
        let eos_id = tok
            .special_tokens()
            .eos
            .as_ref()
            .map(|(_, id)| *id)
            .or_else(|| tok.token_to_id("<|endoftext|>"))
            .unwrap_or(CLIP_EOS_TOKEN_ID);
        Self {
            inner: tok,
            bos_id,
            eos_id,
            pad_id: eos_id,
            max_len: CLIP_MAX_SEQUENCE_LENGTH,
        }
    }

    /// Build from CLIP `vocab.json` + `merges.txt` bytes with `<|endoftext|>` padding
    /// (standard OpenAI CLIP ViT-L/14, used by SDXL `tokenizer` and Kandinsky 6).
    pub fn from_vocab_and_merges(vocab_bytes: &[u8], merges_bytes: &[u8]) -> Result<Self> {
        Self::from_vocab_and_merges_with_pad(
            vocab_bytes,
            merges_bytes,
            "<|endoftext|>",
            CLIP_1_PAD_TOKEN_ID,
        )
    }

    /// Build from CLIP `vocab.json` + `merges.txt` bytes with an explicit pad token
    /// (e.g. `"!"` / `0` for OpenCLIP ViT-bigG).
    pub fn from_vocab_and_merges_with_pad(
        vocab_bytes: &[u8],
        merges_bytes: &[u8],
        pad_token: &str,
        default_pad_id: u32,
    ) -> Result<Self> {
        let (inner, bos_id, eos_id, pad_id) =
            build_clip_bpe_tokenizer(vocab_bytes, merges_bytes, pad_token, default_pad_id)?;
        Ok(Self {
            inner,
            bos_id,
            eos_id,
            pad_id,
            max_len: CLIP_MAX_SEQUENCE_LENGTH,
        })
    }

    /// Override `max_len` (default `77`; must be `>= 2` to fit BOS and EOS).
    pub fn with_max_len(mut self, max_len: usize) -> Result<Self> {
        if max_len < 2 {
            return Err(Error::Config(format!(
                "CLIP max_len must be >= 2 (BOS + EOS), got {max_len}"
            )));
        }
        self.max_len = max_len;
        Ok(self)
    }

    #[inline]
    pub fn inner(&self) -> &Tokenizer {
        &self.inner
    }

    #[inline]
    pub fn bos_id(&self) -> u32 {
        self.bos_id
    }

    #[inline]
    pub fn eos_id(&self) -> u32 {
        self.eos_id
    }

    #[inline]
    pub fn pad_id(&self) -> u32 {
        self.pad_id
    }

    #[inline]
    pub fn max_len(&self) -> usize {
        self.max_len
    }

    /// Encode `prompt` into `(input_ids [max_len], eos_pos)`.
    pub fn encode(&self, prompt: &str) -> (Vec<u32>, usize) {
        let (ids, eos_pos, _) = self.encode_with_truncation(prompt);
        (ids, eos_pos)
    }

    /// Encode `prompt` into `(input_ids [max_len], eos_pos, truncated)`.
    pub fn encode_with_truncation(&self, prompt: &str) -> (Vec<u32>, usize, bool) {
        let body = self.inner.encode(prompt);
        pack_clip_sequence(&body, self.bos_id, self.eos_id, self.pad_id, self.max_len)
    }
}

/// Standard CLIP LayerNorm epsilon (`1e-5`).
pub const CLIP_LAYER_NORM_EPS: f32 = 1e-5;

/// MLP hidden activation used by CLIP / SigLIP2 transformer encoders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClipActivation {
    /// OpenAI CLIP `QuickGELU`: `x * sigmoid(1.702 * x)`.
    QuickGelu,
    /// OpenCLIP exact `GELU(erf)`: `0.5 * x * (1 + erf(x / sqrt(2)))`.
    GeluErf,
    /// Approximate `GELU(tanh)` (used by SigLIP2).
    GeluTanh,
}

/// Apply [`ClipActivation`] on CPU/CUDA/Metal with zero host round-trips.
pub fn apply_clip_activation(ctx: &StepCtx, x: &Tensor, act: ClipActivation) -> Result<Tensor> {
    match act {
        ClipActivation::GeluErf => nn::gelu(ctx, x),
        ClipActivation::GeluTanh => nn::gelu_tanh(ctx, x),
        ClipActivation::QuickGelu => {
            let x_c = x.contiguous(ctx)?;
            ctx.scoped_out(x_c.dim_vec(), x_c.dtype(), |s, out| {
                let mut gate = s.alloc_like(&x_c)?;
                nn::copy_into(s, &x_c, &mut gate)?;
                nn::scale_in_place(s, &mut gate, 1.702)?;
                nn::copy_into(s, &nn::sigmoid_mul(s, &x_c, &gate)?, out)
            })
        }
    }
}

/// First index attaining the maximum token ID (`0` if empty; matches HF `input_ids.argmax(-1)`).
#[inline]
pub fn argmax_token_pos(input_ids: &[u32]) -> usize {
    input_ids
        .iter()
        .enumerate()
        .fold((0usize, 0u32), |(bi, bv), (i, &v)| if i == 0 || v > bv { (i, v) } else { (bi, bv) })
        .0
}

#[derive(Debug, Clone)]
pub(crate) struct PreNormEncoderLayer {
    layer_norm1: LayerNorm,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    layer_norm2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    attn: Attention,
    activation: ClipActivation,
    causal: bool,
}

impl PreNormEncoderLayer {
    #[allow(clippy::too_many_arguments)]
    fn load(w: &WeightLoader, d: usize, inter: usize, heads: usize, eps: f32, activation: ClipActivation, causal: bool, quantizable: bool) -> Result<Self> {
        let lin = |pw: &WeightLoader, name: &str, i: usize, o: usize| {
            if quantizable { pw.linear_bias(name, i, o) } else { pw.linear_bias_no_quant(name, i, o) }
        };
        let (sa, mlp) = (w.pp("self_attn"), w.pp("mlp"));
        Ok(Self {
            layer_norm1: w.layer_norm("layer_norm1", d, eps, true)?,
            q_proj: lin(&sa, "q_proj", d, d)?, k_proj: lin(&sa, "k_proj", d, d)?,
            v_proj: lin(&sa, "v_proj", d, d)?, out_proj: lin(&sa, "out_proj", d, d)?,
            layer_norm2: w.layer_norm("layer_norm2", d, eps, true)?,
            fc1: lin(&mlp, "fc1", d, inter)?, fc2: lin(&mlp, "fc2", inter, d)?,
            attn: Attention::new(heads, d / heads), activation, causal,
        })
    }

    pub(crate) fn forward_in_place(&self, ctx: &StepCtx, x: &mut Tensor, layer_idx: usize, valid_kv: Option<usize>) -> Result<()> {
        let (b, seq, d) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
        let (h, hd) = (self.attn.heads, self.attn.head_dim);
        let attn_delta = ctx.scoped_out([b, seq, d], x.dtype(), |s, out| {
            let xn = self.layer_norm1.forward(s, x)?;
            let q = self.q_proj.forward(s, &xn)?.view([b, seq, h, hd])?;
            let mut k = self.k_proj.forward(s, &xn)?.view([b, seq, h, hd])?;
            let mut v = self.v_proj.forward(s, &xn)?.view([b, seq, h, hd])?;
            if let Some(vl) = valid_kv { k = k.narrow(1, 0, vl)?; v = v.narrow(1, 0, vl)?; }
            let spec = AttnSpec::new().with_layer(layer_idx).with_causal(self.causal).with_ulysses(UlyssesMode::Disabled).with_exact_layer(true);
            let a = self.attn.forward(s, &q, &k, &v, spec)?.view([b, seq, d])?;
            self.out_proj.forward_into(s, &a, out)
        })?;
        nn::add_in_place(ctx, x, &attn_delta)?;
        let mlp_delta = ctx.scoped_out([b, seq, d], x.dtype(), |s, out| {
            let xn = self.layer_norm2.forward(s, x)?;
            let act = apply_clip_activation(s, &self.fc1.forward(s, &xn)?, self.activation)?;
            self.fc2.forward_into(s, &act, out)
        })?;
        nn::add_in_place(ctx, x, &mlp_delta)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn load_encoder_layers(
    w: &WeightLoader, n: usize, d: usize, inter: usize, heads: usize, eps: f32, act: ClipActivation, causal: bool, quantizable: bool,
) -> Result<Vec<PreNormEncoderLayer>> {
    (0..n).map(|i| PreNormEncoderLayer::load(&w.pp(i.to_string()), d, inter, heads, eps, act, causal, quantizable)).collect()
}

fn tile_batch(ctx: &StepCtx, single: Tensor, batch: usize) -> Result<Tensor> {
    if batch == 1 { Ok(single) } else { Tensor::cat(ctx, &vec![&single; batch], 0) }
}

fn run_layers_with_penultimate(ctx: &StepCtx, layers: &[PreNormEncoderLayer], hidden: &mut Tensor) -> Result<Tensor> {
    let mut pen = ctx.alloc_like(hidden)?;
    for (idx, layer) in layers.iter().enumerate() {
        if idx + 1 == layers.len() { nn::copy_into(ctx, hidden, &mut pen)?; }
        layer.forward_in_place(ctx, hidden, idx, None)?;
    }
    Ok(pen)
}

/// Configuration for [`ClipTextEncoder`] (CLIP-L/14, OpenCLIP-G/14, Kandinsky CLIP-L).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipTextConfig {
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub layer_norm_eps: f32,
    pub activation: ClipActivation,
    pub with_projection: bool,
    pub projection_dim: usize,
    pub key_prefix: String,
}

impl ClipTextConfig {
    pub fn clip_l_14() -> Self {
        Self {
            vocab_size: 49_408, max_position_embeddings: CLIP_MAX_SEQUENCE_LENGTH, hidden_size: 768,
            intermediate_size: 3072, num_hidden_layers: 12, num_attention_heads: 12,
            layer_norm_eps: CLIP_LAYER_NORM_EPS, activation: ClipActivation::QuickGelu,
            with_projection: false, projection_dim: 768, key_prefix: "text_model.".to_owned(),
        }
    }
    pub fn openclip_g_14() -> Self {
        Self {
            hidden_size: 1280, intermediate_size: 5120, num_hidden_layers: 32, num_attention_heads: 20,
            activation: ClipActivation::GeluErf, with_projection: true, projection_dim: 1280, ..Self::clip_l_14()
        }
    }
    pub fn kandinsky_clip_l() -> Self { Self { key_prefix: String::new(), ..Self::clip_l_14() } }
    #[inline] pub fn head_dim(&self) -> usize { self.hidden_size / self.num_attention_heads }

    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0 || self.max_position_embeddings == 0 || self.hidden_size == 0
            || self.intermediate_size == 0 || self.num_hidden_layers == 0 || self.num_attention_heads == 0
            || !self.hidden_size.is_multiple_of(self.num_attention_heads) || (self.with_projection && self.projection_dim == 0)
        {
            return Err(Error::Config(format!("invalid ClipTextConfig: {self:?}")));
        }
        Ok(())
    }
}

/// Output of [`ClipTextEncoder::forward`] (`penultimate`, `last_hidden_state`, `pooled_output`).
#[derive(Debug)]
pub struct ClipTextOutput {
    pub penultimate_hidden_state: Tensor,
    pub last_hidden_state: Tensor,
    pub pooled_output: Tensor,
    pub pooled_token_indices: Vec<usize>,
}

#[derive(Debug, Clone)]
struct ClipTextInner {
    token_embedding: WeightTensor,
    position_embedding: WeightTensor,
    layers: Vec<PreNormEncoderLayer>,
    final_layer_norm: LayerNorm,
    text_projection: Option<Linear>,
}

/// Reusable CLIP text encoder on `strassen::v1` (CPU & CUDA).
#[derive(Debug, Clone)]
pub struct ClipTextEncoder {
    config: ClipTextConfig,
    inner: PinnedModule<ClipTextInner>,
    manifest: WeightManifest,
}

impl ClipTextEncoder {
    pub fn load(config: ClipTextConfig, w: &WeightLoader) -> Result<Self> {
        config.validate()?;
        let prefix = config.key_prefix.trim_end_matches('.');
        let inner = w.pinned_group("clip_text_encoder", |g| {
            let base = if prefix.is_empty() { g.clone() } else { g.pp(prefix) };
            let emb = base.pp("embeddings");
            let token_embedding = emb.tensor("token_embedding.weight", [config.vocab_size, config.hidden_size])?;
            let position_embedding = emb.tensor("position_embedding.weight", [config.max_position_embeddings, config.hidden_size])?;
            let layers = load_encoder_layers(
                &base.pp("encoder").pp("layers"), config.num_hidden_layers, config.hidden_size,
                config.intermediate_size, config.num_attention_heads, config.layer_norm_eps, config.activation, true, true,
            )?;
            let final_layer_norm = base.layer_norm("final_layer_norm", config.hidden_size, config.layer_norm_eps, true)?;
            let text_projection = if config.with_projection { Some(g.linear_no_quant("text_projection", config.hidden_size, config.projection_dim)?) } else { None };
            Ok(ClipTextInner { token_embedding, position_embedding, layers, final_layer_norm, text_projection })
        })?;
        Ok(Self { config, inner, manifest: w.finish_manifest() })
    }

    pub fn config(&self) -> &ClipTextConfig { &self.config }
    pub fn manifest(&self) -> &WeightManifest { &self.manifest }

    /// Run CLIP text encoder on batched `input_ids` (`[B][S]`) with optional explicit `eos_positions`.
    pub fn forward(&self, ctx: &StepCtx, input_ids: &[&[u32]], eos_positions: Option<&[usize]>) -> Result<ClipTextOutput> {
        let (batch, seq) = (input_ids.len(), input_ids.first().map_or(0, |r| r.len()));
        if batch == 0 || seq == 0 || seq > self.config.max_position_embeddings || input_ids.iter().any(|r| r.len() != seq) {
            return Err(Error::Config("ClipTextEncoder::forward invalid batch or sequence length".into()));
        }
        let d = self.config.hidden_size;
        let pooled_token_indices: Vec<usize> = input_ids.iter().enumerate()
            .map(|(b, ids)| eos_positions.and_then(|p| p.get(b).copied()).unwrap_or_else(|| argmax_token_pos(ids)).min(seq - 1))
            .collect();
        let flat_ids: Vec<u32> = input_ids.iter().flat_map(|r| r.iter().copied()).collect();
        self.inner.with_pinned(ctx, |m| {
            let mut hidden = nn::embedding_lookup(ctx, &m.token_embedding, &flat_ids)?.view([batch, seq, d])?;
            let pos = tile_batch(ctx, m.position_embedding.as_tensor().narrow(0, 0, seq)?.view([1, seq, d])?, batch)?;
            nn::add_in_place(ctx, &mut hidden, &pos)?;
            let penultimate = run_layers_with_penultimate(ctx, &m.layers, &mut hidden)?;
            let last_hidden_state = m.final_layer_norm.forward(ctx, &hidden)?;
            let pooled_dim = if self.config.with_projection { self.config.projection_dim } else { d };
            let pooled_output = ctx.scoped_out([batch, pooled_dim], m.token_embedding.dtype, |s, out| {
                let mut rows = Vec::with_capacity(batch);
                for (b, &p) in pooled_token_indices.iter().enumerate() {
                    rows.push(last_hidden_state.narrow(0, b, 1)?.narrow(1, p, 1)?.contiguous(s)?.view([1, d])?);
                }
                let gathered = if batch == 1 { rows[0].clone() } else { Tensor::cat(s, &rows.iter().collect::<Vec<_>>(), 0)? };
                if let Some(ref proj) = m.text_projection { proj.forward_into(s, &gathered, out) } else { nn::copy_into(s, &gathered, out) }
            })?;
            Ok(ClipTextOutput { penultimate_hidden_state: penultimate, last_hidden_state, pooled_output, pooled_token_indices })
        })
    }
}

/// Configuration for [`ClipVisionEncoder`] (OpenCLIP ViT-H/14 for IP-Adapter, OpenAI CLIP ViT-L/14).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipVisionConfig {
    pub image_size: usize,
    pub patch_size: usize,
    pub num_channels: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub layer_norm_eps: f32,
    pub activation: ClipActivation,
    pub with_projection: bool,
    pub projection_dim: usize,
    pub key_prefix: String,
}

impl ClipVisionConfig {
    pub fn openclip_vit_h_14() -> Self {
        Self {
            image_size: 224, patch_size: 14, num_channels: 3, hidden_size: 1280, intermediate_size: 5120,
            num_hidden_layers: 32, num_attention_heads: 16, layer_norm_eps: CLIP_LAYER_NORM_EPS,
            activation: ClipActivation::GeluErf, with_projection: true, projection_dim: 1024,
            key_prefix: "vision_model.".to_owned(),
        }
    }
    pub fn clip_vit_l_14() -> Self {
        Self { hidden_size: 1024, intermediate_size: 4096, num_hidden_layers: 24, activation: ClipActivation::QuickGelu, projection_dim: 768, ..Self::openclip_vit_h_14() }
    }
    #[inline] pub fn num_patches(&self) -> usize { let g = self.image_size / self.patch_size; g * g }
    #[inline] pub fn num_tokens(&self) -> usize { self.num_patches() + 1 }

    pub fn validate(&self) -> Result<()> {
        if self.image_size == 0 || self.patch_size == 0 || !self.image_size.is_multiple_of(self.patch_size)
            || self.num_channels == 0 || self.hidden_size == 0 || self.intermediate_size == 0
            || self.num_hidden_layers == 0 || self.num_attention_heads == 0
            || !self.hidden_size.is_multiple_of(self.num_attention_heads) || (self.with_projection && self.projection_dim == 0)
        {
            return Err(Error::Config(format!("invalid ClipVisionConfig: {self:?}")));
        }
        Ok(())
    }
}

/// Output of [`ClipVisionEncoder::forward`].
#[derive(Debug)]
pub struct ClipVisionOutput {
    pub penultimate_hidden_state: Tensor,
    pub last_hidden_state: Tensor,
    pub pooled_output: Tensor,
    pub image_embeds: Option<Tensor>,
}

#[derive(Debug, Clone)]
struct ClipVisionInner {
    class_embedding: WeightTensor,
    patch_embedding: Conv2d,
    position_embedding: WeightTensor,
    pre_layrnorm: LayerNorm,
    layers: Vec<PreNormEncoderLayer>,
    post_layernorm: LayerNorm,
    visual_projection: Option<Linear>,
}

/// Reusable CLIP vision encoder (`CLIPVisionModel` / `CLIPVisionModelWithProjection`).
#[derive(Debug, Clone)]
pub struct ClipVisionEncoder {
    config: ClipVisionConfig,
    inner: PinnedModule<ClipVisionInner>,
    manifest: WeightManifest,
}

impl ClipVisionEncoder {
    pub fn load(config: ClipVisionConfig, w: &WeightLoader) -> Result<Self> {
        config.validate()?;
        let prefix = config.key_prefix.trim_end_matches('.');
        let inner = w.pinned_group("clip_vision_encoder", |g| {
            let vm = if prefix.is_empty() { g.clone() } else { g.pp(prefix) };
            let emb = vm.pp("embeddings");
            let class_embedding = emb.tensor("class_embedding", [config.hidden_size])?;
            let patch_embedding = emb.conv2d(
                "patch_embedding",
                Conv2dConfig::new(config.num_channels, config.hidden_size, (config.patch_size, config.patch_size))
                    .with_stride((config.patch_size, config.patch_size))
                    .with_bias(false),
            )?;
            let position_embedding = emb.tensor("position_embedding.weight", [config.num_tokens(), config.hidden_size])?;
            let pre_layrnorm = vm.layer_norm("pre_layrnorm", config.hidden_size, config.layer_norm_eps, true)?;
            let layers = load_encoder_layers(
                &vm.pp("encoder").pp("layers"), config.num_hidden_layers, config.hidden_size,
                config.intermediate_size, config.num_attention_heads, config.layer_norm_eps, config.activation, false, true,
            )?;
            let post_layernorm = vm.layer_norm("post_layernorm", config.hidden_size, config.layer_norm_eps, true)?;
            let visual_projection = if config.with_projection { Some(g.linear_no_quant("visual_projection", config.hidden_size, config.projection_dim)?) } else { None };
            Ok(ClipVisionInner { class_embedding, patch_embedding, position_embedding, pre_layrnorm, layers, post_layernorm, visual_projection })
        })?;
        Ok(Self { config, inner, manifest: w.finish_manifest() })
    }

    pub fn config(&self) -> &ClipVisionConfig { &self.config }
    pub fn manifest(&self) -> &WeightManifest { &self.manifest }

    /// Encode `[N, C, image_size, image_size]` NCHW `pixel_values`.
    pub fn forward(&self, ctx: &StepCtx, pixel_values: &Tensor) -> Result<ClipVisionOutput> {
        pixel_values.validate_live()?;
        if pixel_values.ndim() != 4 || pixel_values.dim(0)? == 0 || pixel_values.dim(1)? != self.config.num_channels
            || pixel_values.dim(2)? != self.config.image_size || pixel_values.dim(3)? != self.config.image_size
        {
            return Err(Error::Config(format!("ClipVisionEncoder::forward invalid shape {:?}", pixel_values.shape())));
        }
        let (n, d, nt, np) = (pixel_values.dim(0)?, self.config.hidden_size, self.config.num_tokens(), self.config.num_patches());
        self.inner.with_pinned(ctx, |m| {
            let dt = m.class_embedding.dtype;
            let px = if pixel_values.dtype() == dt { pixel_values.clone() } else { nn::to_dtype(ctx, pixel_values, dt)?.with_layout(pixel_values.layout()) };
            let mut hidden = ctx.scoped_out([n, nt, d], dt, |s, out| {
                let patches = m.patch_embedding.forward(s, &px)?.to_layout(s, Layout::Nhwc)?.view([n, np, d])?;
                let cls = tile_batch(s, m.class_embedding.as_tensor().view([1, 1, d])?, n)?;
                let mut emb = Tensor::cat(s, &[&cls, &patches], 1)?;
                let pos = tile_batch(s, m.position_embedding.as_tensor().view([1, nt, d])?, n)?;
                nn::add_in_place(s, &mut emb, &pos)?;
                nn::copy_into(s, &m.pre_layrnorm.forward(s, &emb)?, out)
            })?;
            let penultimate = run_layers_with_penultimate(ctx, &m.layers, &mut hidden)?;
            let pooled_output = ctx.scoped_out([n, d], dt, |s, out| {
                let cls = hidden.narrow(1, 0, 1)?.contiguous(s)?.view([n, d])?;
                nn::copy_into(s, &m.post_layernorm.forward(s, &cls)?, out)
            })?;
            let image_embeds = match m.visual_projection { Some(ref p) => Some(p.forward(ctx, &pooled_output)?), None => None };
            Ok(ClipVisionOutput { penultimate_hidden_state: penultimate, last_hidden_state: hidden, pooled_output, image_embeds })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_vocab_and_merges() -> (Vec<u8>, Vec<u8>) {
        let vocab = json!({
            "!": 0,
            "c": 1,
            "a": 2,
            "t": 3,
            "t</w>": 4,
            "ca": 5,
            "cat</w>": 6,
            "d": 7,
            "o": 8,
            "g</w>": 9,
            "do": 10,
            "dog</w>": 11,
            "<|startoftext|>": CLIP_BOS_TOKEN_ID,
            "<|endoftext|>": CLIP_EOS_TOKEN_ID,
        });
        let merges = "#version: 0.2\nc a\nca t</w>\nd o\ndo g</w>\n";
        (serde_json::to_vec(&vocab).unwrap(), merges.as_bytes().to_vec())
    }

    #[test]
    fn shared_clip_tokenizer_sets_special_tokens_unk_and_exact_ids_for_vit_l_and_bigg() {
        let (vocab, merges) = fixture_vocab_and_merges();

        // ViT-L (SDXL tokenizer_1 & Kandinsky 6): pad = <|endoftext|> (49407)
        let vit_l = ClipTokenizer::from_vocab_and_merges(&vocab, &merges).unwrap();
        assert_eq!(vit_l.bos_id(), CLIP_BOS_TOKEN_ID);
        assert_eq!(vit_l.eos_id(), CLIP_EOS_TOKEN_ID);
        assert_eq!(vit_l.pad_id(), CLIP_1_PAD_TOKEN_ID);
        // TemplateProcessing post-processor populates BOS/EOS on the underlying Tokenizer.
        assert_eq!(
            vit_l.inner().special_tokens().bos.as_ref().map(|(_, id)| *id),
            Some(CLIP_BOS_TOKEN_ID)
        );
        assert_eq!(
            vit_l.inner().special_tokens().eos.as_ref().map(|(_, id)| *id),
            Some(CLIP_EOS_TOKEN_ID)
        );

        let (ids_l, eos_pos_l) = vit_l.encode("CAT dog");
        assert_eq!(ids_l.len(), CLIP_MAX_SEQUENCE_LENGTH);
        assert_eq!(ids_l[0], CLIP_BOS_TOKEN_ID);
        assert_eq!(ids_l[1], 6); // "cat</w>" (lowercased)
        assert_eq!(ids_l[2], 11); // "dog</w>"
        assert_eq!(eos_pos_l, 3);
        assert_eq!(ids_l[3], CLIP_EOS_TOKEN_ID);
        assert!(ids_l[4..].iter().all(|&id| id == CLIP_1_PAD_TOKEN_ID));

        // OpenCLIP ViT-bigG (SDXL tokenizer_2): pad = "!" (0)
        let bigg = ClipTokenizer::from_vocab_and_merges_with_pad(
            &vocab,
            &merges,
            "!",
            CLIP_2_PAD_TOKEN_ID,
        )
        .unwrap();
        assert_eq!(bigg.pad_id(), 0);
        let (ids_g, eos_pos_g) = bigg.encode("CAT dog");
        assert_eq!(ids_g[..4], ids_l[..4]);
        assert_eq!(eos_pos_g, 3);
        assert!(ids_g[4..].iter().all(|&id| id == 0));

        // Unseen characters fall back cleanly to `unk_token` (`<|endoftext|>` = 49407) instead of
        // silently dropping the token.
        let (unk_ids, unk_eos) = vit_l.encode("zzz");
        assert_eq!(unk_ids[0], CLIP_BOS_TOKEN_ID);
        assert!(
            unk_eos > 1 && unk_ids[1..unk_eos].contains(&CLIP_EOS_TOKEN_ID),
            "expected unk_token (<|endoftext|>) to be emitted for OOV input, got {:?}",
            &unk_ids[..=unk_eos]
        );
    }

    #[test]
    fn shared_clip_tokenizer_truncates_at_max_len_minus_two() {
        let (vocab, merges) = fixture_vocab_and_merges();
        let tok = ClipTokenizer::from_vocab_and_merges(&vocab, &merges)
            .unwrap()
            .with_max_len(4)
            .unwrap();
        let (ids, eos_pos, truncated) = tok.encode_with_truncation("cat dog cat dog");
        assert!(truncated);
        assert_eq!(ids, vec![CLIP_BOS_TOKEN_ID, 6, 11, CLIP_EOS_TOKEN_ID]);
        assert_eq!(eos_pos, 3);
    }

    #[test]
    fn clip_text_and_vision_encoders_tiny_cpu_forward_shapes_and_finite() {
        use std::sync::Arc;
        use strassen::engine::Engine;
        use strassen::kernels::{QuantLane, SmArch};
        use strassen::DType;

        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).unwrap();

        for (act, with_proj, prefix) in [
            (ClipActivation::QuickGelu, false, ""),
            (ClipActivation::GeluErf, true, "text_model."),
        ] {
            let cfg = ClipTextConfig {
                vocab_size: 32,
                max_position_embeddings: 8,
                hidden_size: 12,
                intermediate_size: 24,
                num_hidden_layers: 2,
                num_attention_heads: 2,
                layer_norm_eps: CLIP_LAYER_NORM_EPS,
                activation: act,
                with_projection: with_proj,
                projection_dim: 10,
                key_prefix: prefix.to_owned(),
            };
            let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 17);
            let enc = ClipTextEncoder::load(cfg, &loader).unwrap();
            let out = enc.forward(&ctx, &[&[1, 5, 31, 0], &[2, 31, 0, 0]], None).unwrap();
            assert_eq!(out.penultimate_hidden_state.shape(), &[2, 4, 12]);
            assert_eq!(out.last_hidden_state.shape(), &[2, 4, 12]);
            assert_eq!(out.pooled_output.shape(), &[2, if with_proj { 10 } else { 12 }]);
            assert_eq!(out.pooled_token_indices, vec![2, 1]);
            assert!(ctx.to_host_f32(&out.pooled_output).unwrap().iter().all(|v| v.is_finite()));
        }

        let vcfg = ClipVisionConfig {
            image_size: 8,
            patch_size: 4,
            num_channels: 3,
            hidden_size: 12,
            intermediate_size: 24,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            layer_norm_eps: CLIP_LAYER_NORM_EPS,
            activation: ClipActivation::GeluErf,
            with_projection: true,
            projection_dim: 8,
            key_prefix: "vision_model.".to_owned(),
        };
        let vloader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 29);
        let venc = ClipVisionEncoder::load(vcfg, &vloader).unwrap();
        let px_vals: Vec<f32> = (0..(2 * 3 * 8 * 8)).map(|i| (i as f32 * 0.11).sin() * 0.5).collect();
        let px = ctx.from_host_f32_as_bf16(&px_vals, [2, 3, 8, 8]).unwrap().with_layout(Layout::Nchw);
        let vout = venc.forward(&ctx, &px).unwrap();
        assert_eq!(vout.penultimate_hidden_state.shape(), &[2, 5, 12]);
        assert_eq!(vout.last_hidden_state.shape(), &[2, 5, 12]);
        assert_eq!(vout.pooled_output.shape(), &[2, 12]);
        assert_eq!(vout.image_embeds.as_ref().unwrap().shape(), &[2, 8]);
        assert_eq!(vout.last_hidden_state.dtype(), DType::Bf16);
        assert!(ctx.to_host_f32(vout.image_embeds.as_ref().unwrap()).unwrap().iter().all(|v| v.is_finite()));
    }
}
