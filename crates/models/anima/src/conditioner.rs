//! Executable `AnimaTextConditioner` (118-tensor LLM adapter on `strassen::v1`).
//!
//! Maps Qwen3-0.6B `FinalNorm` hidden states (`[1, S_src, 1024]`) and T5 Unigram token IDs
//! (`[S_t5]`) into Cosmos text conditioning embeddings (`[1, max(S_t5, 512), 1024]` BF16):
//! 1. Gather `embed[t5_input_ids]` (`32128 × 1024`) on host (or weight tensor fallback) → BF16.
//! 2. Optional `in_proj` when `model_dim != target_dim` (identity on Anima Base 1.0).
//! 3. 1D SplitHalf RoPE (`dim = head_dim = 64, theta = 10000`) built for BOTH `pos_t`
//!    (`0..S_t5`, applied to self-attn Q/K and cross-attn Q) and `pos_s` (`0..S_src`, applied
//!    to cross-attn K).
//! 4. 6 `AnimaTextConditionerBlock` layers: pre-norm self-attn + pre-norm cross-attn (both with
//!    per-head `RMSNorm(eps=1e-6)` QK norm + SplitHalf RoPE) + pre-norm MLP (`1024 -> 4096 ->
//!    1024`, bias=True, exact `GELU_erf` via `nn::gelu`).
//! 5. `out_proj` (`bias=True`) + `RMSNorm(target_dim, eps=1e-6)`.
//! 6. Right zero-pad along sequence dim to `max(S_t5, min_sequence_length)` (`>= 512`).

use strassen::ctx::StepCtx;
use strassen::nn::{
    self, AttnSpec, Attention, LayerNorm, Linear, RMSNorm, RopeLayout, RopeTable,
};
use strassen::scheduler::f32_to_bf16_bits;
use strassen::tensor::{DType, Tensor};
use strassen::weights::{PinnedModule, WeightLoader, WeightManifest, WeightTensor};
use strassen::{Error, Result};

use crate::config::{ANIMA_CONDITIONER_COMPONENT, AnimaTextConditionerConfig};

#[derive(Debug)]
enum CondNorm {
    Rms(Box<RMSNorm>),
    Layer(Box<LayerNorm>),
}

impl CondNorm {
    fn load(w: &WeightLoader, name: &str, dim: usize, eps: f32, use_layer_norm: bool) -> Result<Self> {
        if use_layer_norm {
            Ok(Self::Layer(Box::new(w.layer_norm(name, dim, eps, true)?)))
        } else {
            Ok(Self::Rms(Box::new(w.rms_norm(name, dim, eps)?)))
        }
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Rms(n) => n.forward(ctx, x),
            Self::Layer(n) => n.forward(ctx, x),
        }
    }
}

#[derive(Debug)]
struct ConditionerAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: RMSNorm,
    k_norm: RMSNorm,
    num_heads: usize,
    head_dim: usize,
}

impl ConditionerAttention {
    fn load(
        w: &WeightLoader,
        query_dim: usize,
        context_dim: usize,
        num_heads: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<Self> {
        let inner = num_heads * head_dim;
        let q_proj = w.linear_no_quant("q_proj", query_dim, inner)?;
        let k_proj = w.linear_no_quant("k_proj", context_dim, inner)?;
        let v_proj = w.linear_no_quant("v_proj", context_dim, inner)?;
        let o_proj = w.linear_no_quant("o_proj", inner, query_dim)?;
        let q_norm = w.rms_norm("q_norm", head_dim, eps)?;
        let k_norm = w.rms_norm("k_norm", head_dim, eps)?;
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            num_heads,
            head_dim,
        })
    }

    fn forward(
        &self,
        ctx: &StepCtx,
        hidden: &Tensor,
        encoder_hidden: Option<&Tensor>,
        q_rope: &RopeTable,
        k_rope: &RopeTable,
        layer_idx: usize,
    ) -> Result<Tensor> {
        let context = encoder_hidden.unwrap_or(hidden);
        let b = hidden.dim(0)?;
        let sq = hidden.dim(1)?;
        let sk = context.dim(1)?;
        let h = self.num_heads;
        let d = self.head_dim;

        let mut q = self.q_proj.forward(ctx, hidden)?.view([b, sq, h, d])?;
        let mut k = self.k_proj.forward(ctx, context)?.view([b, sk, h, d])?;
        let v = self.v_proj.forward(ctx, context)?.view([b, sk, h, d])?;

        if encoder_hidden.is_none() {
            q_rope.apply_qk_in_place(ctx, &mut q, &mut k, Some(&self.q_norm), Some(&self.k_norm))?;
        } else {
            q_rope.apply_in_place(ctx, &mut q, Some(&self.q_norm))?;
            k_rope.apply_in_place(ctx, &mut k, Some(&self.k_norm))?;
        }

        let attn = Attention::new(h, d);
        let spec = AttnSpec::new().with_layer(layer_idx).with_exact_layer(true);
        let out = attn.forward(ctx, &q, &k, &v, spec)?;
        let flat = out.view([b, sq, h * d])?;
        self.o_proj.forward(ctx, &flat)
    }
}

#[derive(Debug)]
struct AnimaTextConditionerBlock {
    norm_self_attn: Option<CondNorm>,
    self_attn: Option<ConditionerAttention>,
    norm_cross_attn: CondNorm,
    cross_attn: ConditionerAttention,
    norm_mlp: CondNorm,
    mlp_0: Linear,
    mlp_2: Linear,
}

impl AnimaTextConditionerBlock {
    fn load(w: &WeightLoader, cfg: &AnimaTextConditionerConfig) -> Result<Self> {
        let md = cfg.model_dim;
        let sd = cfg.source_dim;
        let heads = cfg.num_attention_heads;
        let hd = cfg.head_dim();
        let mlp_h = cfg.mlp_hidden_dim();
        let eps = cfg.rms_norm_eps;

        let (norm_self_attn, self_attn) = if cfg.use_self_attention {
            (
                Some(CondNorm::load(
                    w,
                    "norm_self_attn",
                    md,
                    eps,
                    cfg.use_layer_norm,
                )?),
                Some(ConditionerAttention::load(
                    &w.pp("self_attn"),
                    md,
                    md,
                    heads,
                    hd,
                    eps,
                )?),
            )
        } else {
            (None, None)
        };

        let norm_cross_attn = CondNorm::load(w, "norm_cross_attn", md, eps, cfg.use_layer_norm)?;
        let cross_attn = ConditionerAttention::load(
            &w.pp("cross_attn"),
            md,
            sd,
            heads,
            hd,
            eps,
        )?;
        let norm_mlp = CondNorm::load(w, "norm_mlp", md, eps, cfg.use_layer_norm)?;
        let mlp = w.pp("mlp");
        let mlp_0 = mlp.linear_bias_no_quant("0", md, mlp_h)?;
        let mlp_2 = mlp.linear_bias_no_quant("2", mlp_h, md)?;

        Ok(Self {
            norm_self_attn,
            self_attn,
            norm_cross_attn,
            cross_attn,
            norm_mlp,
            mlp_0,
            mlp_2,
        })
    }

    fn forward_in_place(
        &self,
        ctx: &StepCtx,
        hidden: &mut Tensor,
        source: &Tensor,
        rope_t: &RopeTable,
        rope_s: &RopeTable,
        layer_idx: usize,
    ) -> Result<()> {
        if let (Some(norm_sa), Some(sa)) = (&self.norm_self_attn, &self.self_attn) {
            ctx.scope(|s| {
                let h_norm = norm_sa.forward(s, hidden)?;
                let delta = sa.forward(s, &h_norm, None, rope_t, rope_t, layer_idx)?;
                nn::add_in_place(s, hidden, &delta)
            })?;
        }
        ctx.scope(|s| {
            let h_norm = self.norm_cross_attn.forward(s, hidden)?;
            let delta = self
                .cross_attn
                .forward(s, &h_norm, Some(source), rope_t, rope_s, layer_idx)?;
            nn::add_in_place(s, hidden, &delta)
        })?;
        ctx.scope(|s| {
            let h_norm = self.norm_mlp.forward(s, hidden)?;
            let up = self.mlp_0.forward(s, &h_norm)?;
            let act = nn::gelu(s, &up)?;
            let delta = self.mlp_2.forward(s, &act)?;
            nn::add_in_place(s, hidden, &delta)
        })
    }
}

#[derive(Debug)]
struct ConditionerInner {
    embed: WeightTensor,
    in_proj: Option<Linear>,
    blocks: Vec<AnimaTextConditionerBlock>,
    out_proj: Linear,
    norm: RMSNorm,
}

impl ConditionerInner {
    fn load(cfg: &AnimaTextConditionerConfig, w: &WeightLoader) -> Result<Self> {
        let embed = w.tensor("embed.weight", [cfg.target_vocab_size, cfg.target_dim])?;
        let in_proj = if cfg.model_dim != cfg.target_dim {
            Some(w.linear_bias_no_quant("in_proj", cfg.target_dim, cfg.model_dim)?)
        } else {
            None
        };
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            blocks.push(AnimaTextConditionerBlock::load(
                &w.pp(format!("blocks.{i}")),
                cfg,
            )?);
        }
        let out_proj = w.linear_bias_no_quant("out_proj", cfg.model_dim, cfg.target_dim)?;
        let norm = w.rms_norm("norm", cfg.target_dim, cfg.rms_norm_eps)?;
        Ok(Self {
            embed,
            in_proj,
            blocks,
            out_proj,
            norm,
        })
    }
}

/// Executable `AnimaTextConditioner` on `strassen::v1` (CPU & CUDA).
#[derive(Debug)]
pub struct AnimaTextConditioner {
    pub config: AnimaTextConditionerConfig,
    inner: PinnedModule<ConditionerInner>,
    pub manifest: WeightManifest,
    /// Optional host-resident BF16 copy of `embed.weight` (`[vocab, target_dim]`) for O(S)
    /// host gather + single upload on live checkpoints.
    host_embed_bf16: Option<Vec<u8>>,
}

impl AnimaTextConditioner {
    /// Load `AnimaTextConditioner` from any [`WeightLoader`].
    pub fn load(config: AnimaTextConditionerConfig, w: &WeightLoader) -> Result<Self> {
        config.validate()?;
        let inner = w.pinned_group(ANIMA_CONDITIONER_COMPONENT, |g| {
            ConditionerInner::load(&config, g)
        })?;
        let manifest = w.finish_manifest();
        Ok(Self {
            config,
            inner,
            manifest,
            host_embed_bf16: None,
        })
    }

    /// Attach a host-resident BF16 copy of `embed.weight` (`target_vocab_size * target_dim * 2` B)
    /// so token embedding gathers execute in O(S) on host with one contiguous upload.
    pub fn with_host_embed_bf16(mut self, bytes: Vec<u8>) -> Result<Self> {
        let expected = self.config.target_vocab_size * self.config.target_dim * 2;
        if bytes.len() != expected {
            return Err(Error::Config(format!(
                "AnimaTextConditioner host embed.weight length {} != expected {} B ({}x{} BF16)",
                bytes.len(),
                expected,
                self.config.target_vocab_size,
                self.config.target_dim
            )));
        }
        self.host_embed_bf16 = Some(bytes);
        Ok(self)
    }

    /// Run `AnimaTextConditioner` on Qwen3 `FinalNorm` hidden states (`[1, S_src, source_dim]` BF16)
    /// and T5 Unigram token IDs (`&[u32]`), returning `[1, max(S_t5, min_sequence_length), target_dim]` BF16.
    pub fn forward(
        &self,
        ctx: &StepCtx,
        source_hidden_states: &Tensor,
        target_input_ids: &[u32],
    ) -> Result<Tensor> {
        source_hidden_states.validate_live()?;
        if target_input_ids.is_empty() {
            return Err(Error::Config(
                "AnimaTextConditioner requires at least one T5 token ID".into(),
            ));
        }
        if source_hidden_states.ndim() != 3 {
            return Err(Error::Config(format!(
                "AnimaTextConditioner expects 3D [B, S_src, D] source_hidden_states, got {:?}",
                source_hidden_states.shape()
            )));
        }
        let batch = source_hidden_states.dim(0)?;
        let s_src = source_hidden_states.dim(1)?;
        let src_dim = source_hidden_states.dim(2)?;
        if batch != 1 || src_dim != self.config.source_dim {
            return Err(Error::Config(format!(
                "AnimaTextConditioner expects [1, S_src, {}] source_hidden_states, got {:?}",
                self.config.source_dim,
                source_hidden_states.shape()
            )));
        }
        for &id in target_input_ids {
            if (id as usize) >= self.config.target_vocab_size {
                return Err(Error::Config(format!(
                    "AnimaTextConditioner token id {id} out of vocab range 0..{}",
                    self.config.target_vocab_size
                )));
            }
        }

        let s_t5 = target_input_ids.len();
        let out_seq = s_t5.max(self.config.min_sequence_length);
        let mut out = ctx.alloc([1, out_seq, self.config.target_dim], DType::Bf16)?;

        self.inner.with_pinned(ctx, |cond| {
            ctx.scope(|s| {
                let embedded = self.gather_embeddings(s, cond, target_input_ids)?;
                let mut h = match &cond.in_proj {
                    Some(proj) => proj.forward(s, &embedded)?,
                    None => embedded,
                };

                let head_dim = self.config.head_dim();
                let rope_t = RopeTable::from_1d(
                    s,
                    s_t5,
                    head_dim,
                    self.config.rope_theta,
                    RopeLayout::SplitHalf,
                )?;
                let rope_s = RopeTable::from_1d(
                    s,
                    s_src,
                    head_dim,
                    self.config.rope_theta,
                    RopeLayout::SplitHalf,
                )?;

                for (layer_idx, block) in cond.blocks.iter().enumerate() {
                    block.forward_in_place(
                        s,
                        &mut h,
                        source_hidden_states,
                        &rope_t,
                        &rope_s,
                        layer_idx,
                    )?;
                }

                let proj = cond.out_proj.forward(s, &h)?;
                let normed = cond.norm.forward(s, &proj)?;

                if s_t5 < out_seq {
                    let pad_len = out_seq - s_t5;
                    let pad_bytes = vec![0u8; pad_len * self.config.target_dim * 2];
                    let pad = s.from_host_bf16(&pad_bytes, [1, pad_len, self.config.target_dim])?;
                    let padded = nn::cat(s, &[&normed, &pad], 1)?;
                    nn::copy_into(s, &padded, &mut out)
                } else {
                    nn::copy_into(s, &normed, &mut out)
                }
            })
        })?;

        Ok(out)
    }

    fn gather_embeddings(
        &self,
        ctx: &StepCtx,
        cond: &ConditionerInner,
        target_input_ids: &[u32],
    ) -> Result<Tensor> {
        let s_t5 = target_input_ids.len();
        let td = self.config.target_dim;

        if let Some(ref host_table) = self.host_embed_bf16 {
            let row_bytes = td * 2;
            let mut gathered = Vec::with_capacity(s_t5 * row_bytes);
            for &id in target_input_ids {
                let start = (id as usize) * row_bytes;
                gathered.extend_from_slice(&host_table[start..start + row_bytes]);
            }
            return ctx.from_host_bf16(&gathered, [1, s_t5, td]);
        }

        if ctx.engine().is_cuda() {
            let table = cond.embed.as_tensor();
            let mut rows = Vec::with_capacity(s_t5);
            for &id in target_input_ids {
                rows.push(table.narrow(0, id as usize, 1)?);
            }
            let row_refs: Vec<&Tensor> = rows.iter().collect();
            let cat = nn::cat(ctx, &row_refs, 0)?;
            return cat.view([1, s_t5, td]);
        }

        let table_f32 = ctx.to_host_f32(cond.embed.as_tensor())?;
        let mut gathered = Vec::with_capacity(s_t5 * td * 2);
        for &id in target_input_ids {
            let base = (id as usize) * td;
            for &v in &table_f32[base..base + td] {
                gathered.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
        }
        ctx.from_host_bf16(&gathered, [1, s_t5, td])
    }
}
