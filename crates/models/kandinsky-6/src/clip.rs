//! CLIP ViT-L/14 text encoder (`CLIPTextModel`, 196 tensors) and BPE tokenizer for Kandinsky 6.0's
//! `text_encoder_2` / `tokenizer_2` pooled 768-dim text embeddings (`pooler_output`).
//!
//! Supports both Diffusers bare keys (`embeddings.*`, `encoder.layers.*`, `final_layer_norm.*`)
//! and full-CLIP prefixed keys (`text_model.embeddings.*`, `text_model.encoder.layers.*`,
//! `text_model.final_layer_norm.*`), strictly `#![forbid(unsafe_code)]`.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use strassen::ctx::StepCtx;
use strassen::nn::{self, AttnSpec, Attention, LayerNorm, Linear, UlyssesMode};
use strassen::scheduler::f32_to_bf16_bits;
use strassen::tensor::{DType, Tensor};
use strassen::weights::{PinnedModule, WeightLoader, WeightManifest, WeightTensor};
pub use strassen_components::clip::{
    CLIP_BOS_TOKEN_ID, CLIP_EOS_TOKEN_ID, CLIP_MAX_SEQUENCE_LENGTH, ClipTokenizer,
};
use tensorfs::format::Component;

use crate::{Kandinsky6Error, Result};

/// Exact safetensors key count of CLIP ViT-L/14 `CLIPTextModel`.
pub const CLIP_VIT_L_TENSOR_COUNT: usize = 196;

/// Configuration for CLIP ViT-L/14 (`text_encoder_2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipTextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub max_position_embeddings: usize,
    pub layer_norm_eps: f32,
    /// Optional prefix (`""` for Diffusers `CLIPTextModel`, `"text_model."` for full CLIP).
    pub key_prefix: String,
}

impl Default for ClipTextConfig {
    fn default() -> Self {
        Self::vit_l_14()
    }
}

impl ClipTextConfig {
    pub fn vit_l_14() -> Self {
        Self {
            vocab_size: 49_408,
            hidden_size: 768,
            intermediate_size: 3072,
            num_hidden_layers: 12,
            num_attention_heads: 12,
            max_position_embeddings: CLIP_MAX_SEQUENCE_LENGTH,
            layer_norm_eps: 1e-5,
            key_prefix: String::new(),
        }
    }

    pub fn tiny_for_test() -> Self {
        Self {
            vocab_size: 64,
            hidden_size: 12,
            intermediate_size: 24,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            max_position_embeddings: 16,
            layer_norm_eps: 1e-5,
            key_prefix: String::new(),
        }
    }

    pub fn from_component(component: &Component) -> Result<Self> {
        let mut cfg = Self::vit_l_14();
        let json: Value = serde_json::from_slice(&tensorfs::format::config_json(&component.config))
            .unwrap_or_else(|_| Value::Object(Default::default()));
        let get_usize = |k: &str| json.get(k).and_then(Value::as_u64).map(|v| v as usize);
        if let Some(v) = get_usize("vocab_size") {
            cfg.vocab_size = v;
        }
        if let Some(v) = get_usize("hidden_size") {
            cfg.hidden_size = v;
        }
        if let Some(v) = get_usize("intermediate_size") {
            cfg.intermediate_size = v;
        }
        if let Some(v) = get_usize("num_hidden_layers") {
            cfg.num_hidden_layers = v;
        }
        if let Some(v) = get_usize("num_attention_heads") {
            cfg.num_attention_heads = v;
        }
        if let Some(v) = get_usize("max_position_embeddings") {
            cfg.max_position_embeddings = v;
        }
        if let Some(eps) = json.get("layer_norm_eps").and_then(Value::as_f64) {
            cfg.layer_norm_eps = eps as f32;
        }
        if component
            .tensors
            .iter()
            .any(|t| t.key.starts_with("text_model."))
        {
            cfg.key_prefix = "text_model.".to_owned();
        }
        Ok(cfg)
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads.max(1)
    }
}

/// QuickGELU scalar: `x * sigmoid(1.702 * x)`.
#[inline]
fn quick_gelu_f32(x: f32) -> f32 {
    let xf = f64::from(x);
    let z = 1.702 * xf;
    let sig = if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    };
    (xf * sig) as f32
}

fn apply_quick_gelu(ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
    let x_c = x.contiguous(ctx)?;
    let dtype = x_c.dtype();
    let shape = x_c.dim_vec();
    ctx.scoped_out(shape, dtype, |s, out| {
        let vals = s.to_host_f32(&x_c)?;
        let act: Vec<f32> = vals.into_iter().map(quick_gelu_f32).collect();
        let host = match dtype {
            DType::Bf16 => {
                let mut bytes = Vec::with_capacity(act.len() * 2);
                for &v in &act {
                    bytes.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                }
                Tensor::from_host_bf16(&bytes, shape)?
            }
            DType::F32 => Tensor::from_host_f32(&act, shape)?,
            other => {
                return Err(strassen::Error::Unsupported(format!(
                    "CLIP QuickGELU expects BF16 or F32, got {other}"
                )));
            }
        };
        nn::copy_into(s, &host, out)
    })
}

/// Single CLIP encoder layer.
#[derive(Debug, Clone)]
struct ClipEncoderLayer {
    layer_norm1: LayerNorm,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    layer_norm2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    attn: Attention,
    hidden_size: usize,
    heads: usize,
    head_dim: usize,
}

impl ClipEncoderLayer {
    fn load(w: &WeightLoader, cfg: &ClipTextConfig) -> strassen::Result<Self> {
        let d = cfg.hidden_size;
        let ff = cfg.intermediate_size;
        let eps = cfg.layer_norm_eps;
        let sa = w.pp("self_attn");
        let mlp = w.pp("mlp");
        Ok(Self {
            layer_norm1: w.layer_norm("layer_norm1", d, eps, true)?,
            q_proj: sa.linear_bias("q_proj", d, d)?,
            k_proj: sa.linear_bias("k_proj", d, d)?,
            v_proj: sa.linear_bias("v_proj", d, d)?,
            out_proj: sa.linear_bias("out_proj", d, d)?,
            layer_norm2: w.layer_norm("layer_norm2", d, eps, true)?,
            fc1: mlp.linear_bias("fc1", d, ff)?,
            fc2: mlp.linear_bias("fc2", ff, d)?,
            attn: Attention::new(cfg.num_attention_heads, cfg.head_dim()),
            hidden_size: d,
            heads: cfg.num_attention_heads,
            head_dim: cfg.head_dim(),
        })
    }

    fn forward_in_place(&self, ctx: &StepCtx, x: &mut Tensor, layer_idx: usize) -> strassen::Result<()> {
        let (b, s) = (x.dim(0)?, x.dim(1)?);
        let dtype = x.dtype();
        let attn_out = ctx.scoped_out([b, s, self.hidden_size], dtype, |sc, out| {
            let h = self.layer_norm1.forward(sc, x)?;
            let q = self.q_proj.forward(sc, &h)?.view([b, s, self.heads, self.head_dim])?;
            let k = self.k_proj.forward(sc, &h)?.view([b, s, self.heads, self.head_dim])?;
            let v = self.v_proj.forward(sc, &h)?.view([b, s, self.heads, self.head_dim])?;
            let a = self.attn.forward(
                sc,
                &q,
                &k,
                &v,
                AttnSpec::new()
                    .with_layer(layer_idx)
                    .with_causal(true)
                    .with_ulysses(UlyssesMode::Disabled)
                    .with_exact_layer(true),
            )?;
            let flat = a.view([b, s, self.hidden_size])?;
            let proj = self.out_proj.forward(sc, &flat)?;
            nn::copy_into(sc, &proj, out)
        })?;
        nn::add_in_place(ctx, x, &attn_out)?;

        let mlp_out = ctx.scoped_out([b, s, self.hidden_size], dtype, |sc, out| {
            let h = self.layer_norm2.forward(sc, x)?;
            let h = self.fc1.forward(sc, &h)?;
            let h = apply_quick_gelu(sc, &h)?;
            let h = self.fc2.forward(sc, &h)?;
            nn::copy_into(sc, &h, out)
        })?;
        nn::add_in_place(ctx, x, &mlp_out)?;
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct ClipTextInner {
    token_embedding: WeightTensor,
    position_embedding: WeightTensor,
    layers: Vec<ClipEncoderLayer>,
    final_layer_norm: LayerNorm,
}

/// Kandinsky 6.0 CLIP ViT-L/14 text encoder returning `[B, 768]` `pooler_output`.
pub struct ClipTextEncoder {
    config: ClipTextConfig,
    inner: PinnedModule<ClipTextInner>,
    manifest: WeightManifest,
}

impl ClipTextEncoder {
    pub fn load(config: &ClipTextConfig, w: WeightLoader) -> Result<Self> {
        let prefix = config.key_prefix.trim_end_matches('.');
        let inner = w.pinned_group("clip_text_encoder", |g| {
            let base = if prefix.is_empty() {
                g.clone()
            } else {
                g.pp(prefix)
            };
            let emb = base.pp("embeddings");
            let token_embedding = emb.tensor("token_embedding.weight", [config.vocab_size, config.hidden_size])?;
            let position_embedding =
                emb.tensor("position_embedding.weight", [config.max_position_embeddings, config.hidden_size])?;
            let enc = base.pp("encoder").pp("layers");
            let mut layers = Vec::with_capacity(config.num_hidden_layers);
            for i in 0..config.num_hidden_layers {
                layers.push(ClipEncoderLayer::load(&enc.pp(i.to_string()), config)?);
            }
            let final_layer_norm =
                base.layer_norm("final_layer_norm", config.hidden_size, config.layer_norm_eps, true)?;
            Ok(ClipTextInner {
                token_embedding,
                position_embedding,
                layers,
                final_layer_norm,
            })
        })?;
        let manifest = w.finish_manifest();
        Ok(Self {
            config: config.clone(),
            inner,
            manifest,
        })
    }

    pub fn config(&self) -> &ClipTextConfig {
        &self.config
    }

    pub fn manifest(&self) -> &WeightManifest {
        &self.manifest
    }

    /// Run CLIP ViT-L/14 on `input_ids` (`[B][S]`, `S <= max_position_embeddings`) and return
    /// `(last_hidden_state [B, S, D], pooler_output [B, D])` where `pooler_output` is gathered at
    /// the EOS token position (`eos_positions[b]`, or `argmax(input_ids[b])` when `None`).
    pub fn forward(
        &self,
        ctx: &StepCtx,
        input_ids: &[Vec<u32>],
        eos_positions: Option<&[usize]>,
    ) -> Result<(Tensor, Tensor)> {
        if input_ids.is_empty() {
            return Err(Kandinsky6Error::Config("CLIP input_ids batch cannot be empty".into()));
        }
        let batch = input_ids.len();
        let seq = input_ids[0].len();
        if seq == 0 || seq > self.config.max_position_embeddings {
            return Err(Kandinsky6Error::Config(format!(
                "CLIP sequence length ({seq}) must be in 1..={}",
                self.config.max_position_embeddings
            )));
        }
        for (b, row) in input_ids.iter().enumerate() {
            if row.len() != seq {
                return Err(Kandinsky6Error::Config(format!(
                    "CLIP batch row {b} len ({}) != {seq}",
                    row.len()
                )));
            }
        }
        let d = self.config.hidden_size;

        self.inner
            .with_pinned(ctx, |m| {
                let tok_table = ctx.to_host_f32(m.token_embedding.as_tensor())?;
                let pos_table = ctx.to_host_f32(m.position_embedding.as_tensor())?;
                let work_dtype = m.token_embedding.dtype;
                let mut embedded = vec![0.0f32; batch * seq * d];

                for (b, ids) in input_ids.iter().enumerate() {
                    for (s, &tid) in ids.iter().enumerate() {
                        let idx = (tid as usize).min(self.config.vocab_size.saturating_sub(1));
                        let t_row = &tok_table[idx * d..(idx + 1) * d];
                        let p_row = &pos_table[s * d..(s + 1) * d];
                        let dst = &mut embedded[(b * seq + s) * d..(b * seq + s + 1) * d];
                        for c in 0..d {
                            dst[c] = t_row[c] + p_row[c];
                        }
                    }
                }

                let mut hidden = match work_dtype {
                    DType::Bf16 => ctx.from_host_f32_as_bf16(&embedded, [batch, seq, d])?,
                    _ => ctx.from_host_f32(&embedded, [batch, seq, d])?,
                };

                for (idx, layer) in m.layers.iter().enumerate() {
                    layer.forward_in_place(ctx, &mut hidden, idx)?;
                }
                let last_hidden = m.final_layer_norm.forward(ctx, &hidden)?;
                let last_f32 = ctx.to_host_f32(&last_hidden)?;

                let mut pooled_f32 = vec![0.0f32; batch * d];
                for (b, ids) in input_ids.iter().enumerate() {
                    let eos_pos = eos_positions
                        .and_then(|p| p.get(b).copied())
                        .unwrap_or_else(|| first_eos_or_argmax(ids))
                        .min(seq - 1);
                    let src = &last_f32[(b * seq + eos_pos) * d..(b * seq + eos_pos + 1) * d];
                    pooled_f32[b * d..(b + 1) * d].copy_from_slice(src);
                }
                let pooled = match work_dtype {
                    DType::Bf16 => ctx.from_host_f32_as_bf16(&pooled_f32, [batch, d])?,
                    _ => ctx.from_host_f32(&pooled_f32, [batch, d])?,
                };
                Ok((last_hidden, pooled))
            })
            .map_err(Kandinsky6Error::from)
    }
}

/// Locate the first EOS (`49407`) or argmax token position (matches HuggingFace `CLIPTextModel` pooling).
#[inline]
pub fn first_eos_or_argmax(input_ids: &[u32]) -> usize {
    if let Some(pos) = input_ids.iter().position(|&id| id == CLIP_EOS_TOKEN_ID) {
        return pos;
    }
    let mut best_idx = 0usize;
    let mut best_val = 0u32;
    for (idx, &id) in input_ids.iter().enumerate() {
        if idx == 0 || id > best_val {
            best_val = id;
            best_idx = idx;
        }
    }
    best_idx
}
