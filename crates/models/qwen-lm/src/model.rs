//! Unified read-only Strassen model definition & forward building blocks for Qwen2.5-VL, Qwen3,
//! Qwen3-VL, Qwen3.5, Qwen3.5-MoE, Qwen4Exp, Mistral3, and Gemma4 (`cr-401`, `cr-418`).
//!
//! Weights inside [`QwenLmModel`] are strictly read-only so text-encoder [`crate::PrefillOnlyCtx`]
//! runs and autoregressive [`crate::ChatSessionState`] runs share the exact same weight residency
//! without ever sharing or mutating sequence state.

#![forbid(unsafe_code)]

#[path = "gemma4_ple.rs"]
pub mod gemma4_ple;

use std::sync::Arc;

use strassen::ctx::StepCtx;
use strassen::nn::{
    AttnSpec, Attention, GgmlRopeMode, GgmlRopeParams, Linear, RMSNorm, RopeLayout, UlyssesMode,
    UnaryOp, add_in_place, broadcast_channel_add_in_place, cat, contiguous, copy_into,
    dilated_causal_conv1d_silu_f32, embedding_lookup, gelu_tanh, ggml_argsort_f32,
    ggml_grouped_rms_norm_q8_1_into, ggml_hc_post_add_into, ggml_hc_pre_gated,
    ggml_lightning_indexer, ggml_qsa_build_mask_from_topk, ggml_qsa_scatter_and_pool_norm,
    ggml_qsa_scatter_pooled, ggml_rope_mrope_in_place, moe_combine_scatter_add, moe_gather_rows,
    moe_route_topk, mul, ple_gate_value_f32, scale_in_place, scatter_rows_in_place, sigmoid_mul,
    silu, swiglu_split, to_dtype, unary,
};
use strassen::tensor::{DType, Layout, Tensor};
use strassen::weights::{WeightLoader, WeightTensor};
use strassen::{Error, Result};

use crate::config::{LayerAttentionKind, LayerFfnKind, MropeLayout, PleConfig, QwenArch, QwenLmConfig};
use crate::gdn::{GatedDeltaNetLayer, GdnSpec};
use crate::lora::LlmLoraSet;
use crate::model::gemma4_ple::{Gemma4PleGlobal, Gemma4PleLayer};
use crate::rope::build_layer_rope_table_with_layout;
use crate::state_machine::PleTokenWindow;
use crate::vision::gemma4v::Gemma4VisionTower;
use crate::vision::{QwenVisionTower, VisionPrefillInjection};

/// Standard or output-gated causal GQA attention layer weights.
#[derive(Debug, Clone)]
pub struct FullAttentionLayer {
    pub q_proj: Linear,
    /// Optional K/V projections (`None` on Gemma4 shared-KV layers that reuse an earlier layer's K/V).
    pub k_proj: Option<Linear>,
    pub v_proj: Option<Linear>,
    pub o_proj: Linear,
    pub q_norm: Option<RMSNorm>,
    pub k_norm: Option<RMSNorm>,
    /// Gemma-4 parameterless RMSNorm applied to V after `v_proj` (or after K=V reuse).
    pub v_norm: Option<RMSNorm>,
    /// Gemma-4 global full-attention K=V tying (`v_proj` omitted; V reuses pre-norm K).
    pub k_eq_v: bool,
    pub attn: Attention,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub sliding_window: Option<usize>,
    pub rope_theta: f64,
    pub rotary_dim: usize,
    pub proportional_rope: bool,
    pub output_gated: bool,
    pub shared_kv_source_layer: Option<usize>,
}

/// Qwen4Exp QSA (Query-Sparse Attention) weights with multi-head lightning indexer Q/K projections & norms.
#[derive(Debug, Clone)]
pub struct QsaAttentionLayer {
    pub full: FullAttentionLayer,
    pub indexer_q_proj: Linear,
    pub indexer_k_proj: Linear,
    pub indexer_q_norm: RMSNorm,
    pub indexer_k_norm: RMSNorm,
    pub indexer_num_heads: usize,
    pub indexer_dim: usize,
    pub pool_size: usize,
    pub top_k_blocks: usize,
}

/// Qwen4Exp low-rank gated Hyper-Connection mixer (`hc_attn` or `hc_ffn`, `qwen4exp.cpp:360-456`).
#[derive(Debug, Clone)]
pub struct HcBlock {
    /// Per-stream grouped RMSNorm weight `[hc * d]` (zero-centered when `zero_centered_rmsnorm`).
    pub norm: WeightTensor,
    /// Optional merged `[hc_lr + hc, hc * d]` projection (`hc_*_down_inject.weight`).
    pub down_inject: Option<Linear>,
    /// Separate `[hc_lr, hc * d]` bottleneck projection (`hc_*_down.weight`).
    pub down: Option<Linear>,
    /// Separate `[hc, hc * d]` scatter-gate projection (`hc_*_inject.weight`).
    pub inject: Option<Linear>,
    /// Low-rank gate up-projection `[hc * d, hc_lr]` (`hc_*_up.weight`).
    pub up: Linear,
}

/// Qwen4Exp output Hyper-Connection head (`output_hc_{norm,down,up}`, no `inject`).
#[derive(Debug, Clone)]
pub struct HcHead {
    pub norm: WeightTensor,
    pub down: Linear,
    pub up: Linear,
}

/// Per-layer sequence-mixing module.
#[derive(Debug, Clone)]
pub enum DecoderAttention {
    Full(Box<FullAttentionLayer>),
    GatedDeltaNet(Box<GatedDeltaNetLayer>),
    Qsa(Box<QsaAttentionLayer>),
}

/// Dense SwiGLU / GeGLU MLP weights.
#[derive(Debug, Clone)]
pub struct DenseMlpLayer {
    pub gate_proj: Linear,
    pub up_proj: Linear,
    pub down_proj: Linear,
    pub use_geglu: bool,
}

/// Single routed MoE expert SwiGLU weights.
#[derive(Debug, Clone)]
pub struct MoeExpertWeights {
    pub gate_proj: Linear,
    pub up_proj: Linear,
    pub down_proj: Linear,
}

/// Sparse top-k MoE SwiGLU + optional gated shared expert.
#[derive(Debug, Clone)]
pub struct MoeMlpLayer {
    pub router_weight: WeightTensor,
    pub experts: Vec<MoeExpertWeights>,
    pub top_k: usize,
    pub shared_expert: Option<DenseMlpLayer>,
    pub shared_expert_gate: Option<Linear>,
}

/// Per-layer FFN module.
#[derive(Debug, Clone)]
pub enum DecoderFfn {
    Dense(Box<DenseMlpLayer>),
    Moe(Box<MoeMlpLayer>),
}

/// Optional Qwen4Exp Per-Layer Embedding (PLE) projection & dilated causal Conv1d weights
/// (`qwen4exp.cpp:1563-1647`, placed ONLY on `ple.layer_idx` before `hc_attn`).
#[derive(Debug, Clone)]
pub struct PleLayerProjection {
    pub key_proj: Linear,
    pub value_proj: Linear,
    pub norm_key: WeightTensor,
    pub norm_query: WeightTensor,
    pub norm_conv: WeightTensor,
    pub conv_weight: WeightTensor,
}

/// One unified transformer decoder block.
#[derive(Debug, Clone)]
pub struct QwenDecoderLayer {
    pub layer_idx: usize,
    pub input_layernorm: RMSNorm,
    pub post_attention_layernorm: RMSNorm,
    /// Qwen4Exp low-rank gated Hyper-Connection mixer replacing `input_layernorm`.
    pub hc_attn: Option<HcBlock>,
    /// Qwen4Exp low-rank gated Hyper-Connection mixer replacing `post_attention_layernorm`.
    pub hc_ffn: Option<HcBlock>,
    /// Gemma4 post-attention residual norm (`post_attention_layernorm` applied to attn output before residual add).
    pub post_attn_out_norm: Option<RMSNorm>,
    /// Gemma4 post-FFN residual norm (`post_feedforward_layernorm` applied to MLP output before residual add).
    pub post_ffn_out_norm: Option<RMSNorm>,
    pub attention: DecoderAttention,
    pub ffn: DecoderFfn,
    pub ple_proj: Option<PleLayerProjection>,
    /// Optional Gemma-4 E2B Per-Layer Input per-block weights (`inp_gate`, `proj`, `post_norm`).
    pub gemma4_ple: Option<Gemma4PleLayer>,
    /// Optional Gemma-4 per-block residual output scalar (`blk.{bid}.layer_output_scale.weight` / `layer_scalar`).
    pub layer_scalar: Option<f32>,
}

/// Unified read-only Strassen model serving all Qwen2.5-VL / Qwen3 / Qwen3-VL / Qwen3.5 /
/// Qwen3.5-MoE / Qwen4Exp / Mistral3 / Gemma4 text encoders and LLMs.
#[derive(Debug, Clone)]
pub struct QwenLmModel {
    pub config: QwenLmConfig,
    pub embed_tokens: WeightTensor,
    pub layers: Vec<QwenDecoderLayer>,
    pub final_norm: RMSNorm,
    /// Qwen4Exp output Hyper-Connection head (`output_hc_{norm,down,up}`) replacing `final_norm`.
    pub output_hc: Option<HcHead>,
    pub lm_head: Option<Linear>,
    pub vision: Option<QwenVisionTower>,
    /// Optional Gemma-4V native vision encoder tower (loaded lazily on demand, never eagerly on text-only prompts).
    pub gemma4_vision: Option<Gemma4VisionTower>,
    pub ple_table: Option<WeightTensor>,
    /// Optional scalar multiplier applied to `ple_table` rows (e.g. FP8 `per_layer_token_embd.scale`).
    pub ple_scale: f32,
    /// Optional Gemma-4 E2B Per-Layer Input global embedding/projection/norm weights.
    pub gemma4_ple: Option<Gemma4PleGlobal>,
    /// Optional runtime PEFT LoRA adapter set applied across projections with zero overhead when `None`.
    pub lora: Option<Arc<LlmLoraSet>>,
}

fn load_rms_norm(
    g: &WeightLoader,
    name: &str,
    dim: usize,
    eps: f32,
    zero_center: bool,
) -> Result<RMSNorm> {
    if zero_center {
        g.rms_norm_zero_center(name, dim, eps)
    } else {
        g.rms_norm(name, dim, eps)
    }
}

fn load_linear(
    g: &WeightLoader,
    name: &str,
    in_dim: usize,
    out_dim: usize,
    bias: bool,
) -> Result<Linear> {
    if bias {
        g.linear_bias(name, in_dim, out_dim)
    } else {
        g.linear(name, in_dim, out_dim)
    }
}

/// Add a 1D `[N]` bias to every row of a contiguous 2D `[M, N]` tensor in-place (casting bias to
/// match `y_2d.dtype()` when needed). 100% CUDA-graph-safe across CPU, Metal, and CUDA.
pub(crate) fn add_bias_2d_in_place(ctx: &StepCtx, y_2d: &mut Tensor, bias: &Tensor) -> Result<()> {
    let m = y_2d.dim(0)?;
    let n = y_2d.dim(1)?;
    ctx.scope(|s| {
        let b_cast = if bias.dtype() == y_2d.dtype() {
            bias.clone()
        } else {
            to_dtype(s, bias, y_2d.dtype())?
        };
        let mut y_nhwc = y_2d.view([1, m, 1, n])?.with_layout(Layout::Nhwc);
        let b_2d = b_cast.view([1, n])?;
        broadcast_channel_add_in_place(s, &mut y_nhwc, &b_2d)
    })
}

/// Execute `RMSNorm` on `x`, promoting/casting `x` to match `norm.weight`'s dtype when they differ
/// (e.g., real GGUF checkpoints store 1D norm weights in `DType::F32` while CUDA prefill
/// activations are `DType::Bf16`, or incremental decode runs in `DType::F32` against `DType::Bf16`
/// safetensors weights) and casting the normalized result back to `x.dtype()`.
pub(crate) fn rms_norm_match_weight_dtype(
    ctx: &StepCtx,
    norm: &RMSNorm,
    x: &Tensor,
) -> Result<Tensor> {
    let orig_dtype = x.dtype();
    let target_dtype = norm.weight.as_ref().map_or(orig_dtype, |w| w.dtype);
    if target_dtype == orig_dtype {
        return norm.forward(ctx, x);
    }
    ctx.scoped_out(x.dim_vec(), orig_dtype, |s, out| {
        let x_cast = to_dtype(s, x, target_dtype)?;
        let y_cast = norm.forward(s, &x_cast)?;
        let y_back = to_dtype(s, &y_cast, orig_dtype)?;
        copy_into(s, &y_back, out)
    })
}

/// Execute dense unquantized `Linear` (`F32` / `Fp16` / `Bf16`) on `x`, casting `x` to
/// `linear.weight.dtype` when they differ (e.g., real GGUF `F32`/`Fp16` projections such as
/// `ssm_alpha`, `ssm_beta`, `lm_head`, or `shared_expert_gate` called with `Bf16` prefill or
/// `F32` decode activations), handling mixed-dtype bias cleanly, and casting back to `x.dtype()`.
pub(crate) fn linear_forward_match_weight_dtype(
    ctx: &StepCtx,
    linear: &Linear,
    x: &Tensor,
) -> Result<Tensor> {
    let orig_dtype = x.dtype();
    let w_dtype = linear.weight.dtype;
    let is_plain_float_w = matches!(w_dtype, DType::F32 | DType::Fp16 | DType::Bf16);
    let bias_mismatch = linear
        .bias
        .as_ref()
        .is_some_and(|b| is_plain_float_w && b.dtype != w_dtype);
    if !is_plain_float_w || (w_dtype == orig_dtype && !bias_mismatch) {
        return linear.forward(ctx, x);
    }
    let rank = x.ndim();
    if rank == 0 {
        return Err(Error::Config(
            "linear_forward_match_weight_dtype expects rank >= 1".into(),
        ));
    }
    let mut out_shape = x.dim_vec();
    out_shape.as_mut_slice()[rank - 1] = linear.out_features;
    ctx.scoped_out(out_shape, orig_dtype, |s, out| {
        let x_cast = if orig_dtype == w_dtype {
            x.clone()
        } else {
            to_dtype(s, x, w_dtype)?
        };
        let y_w = if bias_mismatch {
            let no_bias = Linear {
                bias: None,
                ..linear.clone()
            };
            no_bias.forward(s, &x_cast)?
        } else {
            linear.forward(s, &x_cast)?
        };
        if bias_mismatch
            && let Some(ref b) = linear.bias
        {
            let m = y_w.numel() / linear.out_features.max(1);
            let mut y_2d = y_w.view([m, linear.out_features])?;
            add_bias_2d_in_place(s, &mut y_2d, b.as_tensor())?;
        }
        let y_back = if y_w.dtype() == orig_dtype {
            y_w
        } else {
            to_dtype(s, &y_w, orig_dtype)?
        };
        copy_into(s, &y_back, out)
    })
}

impl QwenLmModel {
    /// Declaratively construct [`QwenLmModel`] from any Strassen [`WeightLoader`]
    /// (`WeightLoader::synthetic_on`, `from_safetensors`, `from_checkpoint`, etc.).
    pub fn load(config: QwenLmConfig, g: &WeightLoader) -> Result<Self> {
        config.validate()?;
        let d = config.hidden_size;
        let eps = config.rms_norm_eps;
        let zc = config.zero_centered_rmsnorm;
        let has_hc = config.has_hyper_connections();
        let hc = config.hyper_connection_count.max(1);
        let hc_lr = config.hyper_connection_low_rank;
        let hc_dim = hc * d;
        let lm = g.pp("model");

        let embed_tokens = lm.tensor("embed_tokens.weight", [config.vocab_size, d])?;

        let load_hc_block = |parent: &WeightLoader, name: &str| -> Result<HcBlock> {
            let hcg = parent.pp(name);
            let norm = hcg.tensor("norm.weight", [hc_dim])?;
            let down_inject = hcg.optional_linear("down_inject", hc_dim, hc_lr + hc)?;
            let (down, inject) = if down_inject.is_some() {
                (None, None)
            } else {
                (
                    Some(hcg.linear("down", hc_dim, hc_lr)?),
                    Some(hcg.linear("inject", hc_dim, hc)?),
                )
            };
            let up = hcg.linear("up", hc_lr, hc_dim)?;
            Ok(HcBlock {
                norm,
                down_inject,
                down,
                inject,
                up,
            })
        };

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let lg = lm.pp(format!("layers.{i}"));
            let (input_layernorm, post_attention_layernorm, hc_attn, hc_ffn) = if has_hc {
                (
                    RMSNorm::no_affine(d, eps),
                    RMSNorm::no_affine(d, eps),
                    Some(load_hc_block(&lg, "hc_attn")?),
                    Some(load_hc_block(&lg, "hc_ffn")?),
                )
            } else {
                let in_ln = load_rms_norm(&lg, "input_layernorm", d, eps, zc)?;
                let post_ln = if config.post_block_norms {
                    load_rms_norm(&lg, "pre_feedforward_layernorm", d, eps, zc)?
                } else {
                    load_rms_norm(&lg, "post_attention_layernorm", d, eps, zc)?
                };
                (in_ln, post_ln, None, None)
            };
            let post_attn_out_norm = if config.post_block_norms {
                Some(load_rms_norm(&lg, "post_attention_layernorm", d, eps, zc)?)
            } else {
                None
            };
            let post_ffn_out_norm = if config.post_block_norms {
                Some(load_rms_norm(&lg, "post_feedforward_layernorm", d, eps, zc)?)
            } else {
                None
            };

            let attention = match &config.layer_attention[i] {
                LayerAttentionKind::FullAttention {
                    head_dim,
                    num_kv_heads,
                    sliding_window,
                    rope_theta,
                    rotary_dim,
                    proportional_rope,
                    shared_kv_source_layer,
                } => {
                    let sa = lg.pp("self_attn");
                    let q_out = if config.output_gated_attention {
                        config.num_attention_heads * head_dim * 2
                    } else {
                        config.num_attention_heads * head_dim
                    };
                    let kv_out = num_kv_heads * head_dim;
                    let q_proj = load_linear(&sa, "q_proj", d, q_out, config.use_qkv_bias)?;
                    let k_eq_v = config.attention_k_eq_v
                        && sliding_window.is_none()
                        && shared_kv_source_layer.is_none();
                    let (k_proj, v_proj) = if shared_kv_source_layer.is_some() {
                        (None, None)
                    } else if k_eq_v {
                        (
                            Some(load_linear(&sa, "k_proj", d, kv_out, config.use_qkv_bias)?),
                            None,
                        )
                    } else {
                        (
                            Some(load_linear(&sa, "k_proj", d, kv_out, config.use_qkv_bias)?),
                            Some(load_linear(&sa, "v_proj", d, kv_out, config.use_qkv_bias)?),
                        )
                    };
                    let o_proj = sa.linear("o_proj", config.num_attention_heads * head_dim, d)?;
                    let (q_norm, k_norm) = if config.use_qk_norm {
                        (
                            Some(load_rms_norm(&sa, "q_norm", *head_dim, eps, zc)?),
                            if shared_kv_source_layer.is_none() {
                                Some(load_rms_norm(&sa, "k_norm", *head_dim, eps, zc)?)
                            } else {
                                None
                            },
                        )
                    } else {
                        (None, None)
                    };
                    let v_norm = if config.use_v_norm && shared_kv_source_layer.is_none() {
                        Some(RMSNorm::no_affine(*head_dim, eps))
                    } else {
                        None
                    };
                    DecoderAttention::Full(Box::new(FullAttentionLayer {
                        q_proj,
                        k_proj,
                        v_proj,
                        o_proj,
                        q_norm,
                        k_norm,
                        v_norm,
                        k_eq_v,
                        attn: Attention::gqa(config.num_attention_heads, *num_kv_heads, *head_dim)?,
                        num_heads: config.num_attention_heads,
                        num_kv_heads: *num_kv_heads,
                        head_dim: *head_dim,
                        sliding_window: *sliding_window,
                        rope_theta: *rope_theta,
                        rotary_dim: *rotary_dim,
                        proportional_rope: *proportional_rope,
                        output_gated: config.output_gated_attention,
                        shared_kv_source_layer: *shared_kv_source_layer,
                    }))
                }
                LayerAttentionKind::GatedDeltaNet {
                    num_k_heads,
                    num_v_heads,
                    key_head_dim,
                    value_head_dim,
                    conv_kernel_size,
                } => {
                    let gdn_spec = GdnSpec {
                        hidden_size: d,
                        num_k_heads: *num_k_heads,
                        num_v_heads: *num_v_heads,
                        key_head_dim: *key_head_dim,
                        value_head_dim: *value_head_dim,
                        conv_kernel_size: *conv_kernel_size,
                        rms_norm_eps: eps,
                        use_sigmoid_output_gate: config.arch == QwenArch::Qwen4Exp,
                    };
                    let gdn = GatedDeltaNetLayer::load(gdn_spec, &lg.pp("linear_attn"))?;
                    DecoderAttention::GatedDeltaNet(Box::new(gdn))
                }
                LayerAttentionKind::QsaSparseAttention {
                    head_dim,
                    num_kv_heads,
                    rope_theta,
                    rotary_dim,
                    indexer_num_heads,
                    indexer_dim,
                    pool_size,
                    top_k_blocks,
                } => {
                    let sa = lg.pp("self_attn");
                    let q_out = if config.output_gated_attention {
                        config.num_attention_heads * head_dim * 2
                    } else {
                        config.num_attention_heads * head_dim
                    };
                    let kv_out = num_kv_heads * head_dim;
                    let full = FullAttentionLayer {
                        q_proj: load_linear(&sa, "q_proj", d, q_out, config.use_qkv_bias)?,
                        k_proj: Some(load_linear(&sa, "k_proj", d, kv_out, config.use_qkv_bias)?),
                        v_proj: Some(load_linear(&sa, "v_proj", d, kv_out, config.use_qkv_bias)?),
                        o_proj: sa.linear("o_proj", config.num_attention_heads * head_dim, d)?,
                        q_norm: Some(load_rms_norm(&sa, "q_norm", *head_dim, eps, zc)?),
                        k_norm: Some(load_rms_norm(&sa, "k_norm", *head_dim, eps, zc)?),
                        v_norm: None,
                        k_eq_v: false,
                        attn: Attention::gqa(config.num_attention_heads, *num_kv_heads, *head_dim)?,
                        num_heads: config.num_attention_heads,
                        num_kv_heads: *num_kv_heads,
                        head_dim: *head_dim,
                        sliding_window: None,
                        rope_theta: *rope_theta,
                        rotary_dim: *rotary_dim,
                        proportional_rope: false,
                        output_gated: config.output_gated_attention,
                        shared_kv_source_layer: None,
                    };
                    let indexer_q_proj =
                        sa.linear_no_quant("indexer_q_proj", d, *indexer_num_heads * *indexer_dim)?;
                    let indexer_k_proj = sa.linear_no_quant("indexer_k_proj", d, *indexer_dim)?;
                    let indexer_q_norm = load_rms_norm(&sa, "indexer_q_norm", *indexer_dim, eps, zc)?;
                    let indexer_k_norm = load_rms_norm(&sa, "indexer_k_norm", *indexer_dim, eps, zc)?;
                    DecoderAttention::Qsa(Box::new(QsaAttentionLayer {
                        full,
                        indexer_q_proj,
                        indexer_k_proj,
                        indexer_q_norm,
                        indexer_k_norm,
                        indexer_num_heads: *indexer_num_heads,
                        indexer_dim: *indexer_dim,
                        pool_size: *pool_size,
                        top_k_blocks: *top_k_blocks,
                    }))
                }
            };

            let ffn = match &config.layer_ffn[i] {
                LayerFfnKind::DenseSwiGlu { intermediate_size } => {
                    let mg = lg.pp("mlp");
                    DecoderFfn::Dense(Box::new(DenseMlpLayer {
                        gate_proj: mg.linear("gate_proj", d, *intermediate_size)?,
                        up_proj: mg.linear("up_proj", d, *intermediate_size)?,
                        down_proj: mg.linear("down_proj", *intermediate_size, d)?,
                        use_geglu: false,
                    }))
                }
                LayerFfnKind::DenseGeGlu { intermediate_size } => {
                    let mg = lg.pp("mlp");
                    DecoderFfn::Dense(Box::new(DenseMlpLayer {
                        gate_proj: mg.linear("gate_proj", d, *intermediate_size)?,
                        up_proj: mg.linear("up_proj", d, *intermediate_size)?,
                        down_proj: mg.linear("down_proj", *intermediate_size, d)?,
                        use_geglu: true,
                    }))
                }
                LayerFfnKind::MoeSwiGlu {
                    num_experts,
                    top_k,
                    expert_intermediate_size,
                    shared_expert_intermediate_size,
                } => {
                    let mg = lg.pp("mlp");
                    let router_weight = mg.tensor("gate.weight", [*num_experts, d])?;
                    let mut experts = Vec::with_capacity(*num_experts);
                    for e in 0..*num_experts {
                        let eg = mg.pp(format!("experts.{e}"));
                        experts.push(MoeExpertWeights {
                            gate_proj: eg.linear("gate_proj", d, *expert_intermediate_size)?,
                            up_proj: eg.linear("up_proj", d, *expert_intermediate_size)?,
                            down_proj: eg.linear("down_proj", *expert_intermediate_size, d)?,
                        });
                    }
                    let (shared_expert, shared_expert_gate) =
                        if let Some(shared_ff) = shared_expert_intermediate_size {
                            let sg = mg.pp("shared_expert");
                            (
                                Some(DenseMlpLayer {
                                    gate_proj: sg.linear("gate_proj", d, *shared_ff)?,
                                    up_proj: sg.linear("up_proj", d, *shared_ff)?,
                                    down_proj: sg.linear("down_proj", *shared_ff, d)?,
                                    use_geglu: false,
                                }),
                                Some(mg.linear_no_quant("shared_expert_gate", d, 1)?),
                            )
                        } else {
                            (None, None)
                        };
                    DecoderFfn::Moe(Box::new(MoeMlpLayer {
                        router_weight,
                        experts,
                        top_k: *top_k,
                        shared_expert,
                        shared_expert_gate,
                    }))
                }
            };

            let ple_proj = if let Some(ref ple) = config.ple
                && i == ple.layer_idx
            {
                let pg = lg.pp("ple");
                let ple_in = ple.concat_dim();
                Some(PleLayerProjection {
                    key_proj: pg.linear("key", ple_in, hc_dim)?,
                    value_proj: pg.linear("value", ple_in, d)?,
                    norm_key: pg.tensor("norm_key.weight", [hc_dim])?,
                    norm_query: pg.tensor("norm_query.weight", [hc_dim])?,
                    norm_conv: pg.tensor("norm_conv.weight", [hc_dim])?,
                    conv_weight: pg.tensor("conv1d.weight", [hc_dim, ple.conv_kernel_size])?,
                })
            } else {
                None
            };

            let gemma4_ple = if let Some(d_ple) = config.gemma4_ple_dim {
                Some(Gemma4PleLayer::load(d, d_ple, eps, &lg)?)
            } else {
                None
            };
            let layer_scalar = if config.arch == QwenArch::Gemma4 {
                lg.tensor_dtype("layer_scalar", [1], DType::F32)
                    .ok()
                    .and_then(|wt| wt.host_f32())
                    .and_then(|vals| vals.first().copied())
            } else {
                None
            };

            layers.push(QwenDecoderLayer {
                layer_idx: i,
                input_layernorm,
                post_attention_layernorm,
                hc_attn,
                hc_ffn,
                post_attn_out_norm,
                post_ffn_out_norm,
                attention,
                ffn,
                ple_proj,
                gemma4_ple,
                layer_scalar,
            });
        }

        let (final_norm, output_hc) = if has_hc {
            let ohc = lm.pp("output_hc");
            (
                RMSNorm::no_affine(d, eps),
                Some(HcHead {
                    norm: ohc.tensor("norm.weight", [hc_dim])?,
                    down: ohc.linear("down", hc_dim, hc_lr)?,
                    up: ohc.linear("up", hc_lr, hc_dim)?,
                }),
            )
        } else {
            (load_rms_norm(&lm, "norm", d, eps, zc)?, None)
        };
        let lm_head = if config.has_lm_head {
            Some(g.linear_no_quant("lm_head", d, config.vocab_size)?)
        } else {
            None
        };
        let vision = if let Some(ref vcfg) = config.vision {
            Some(QwenVisionTower::load(vcfg.clone(), &g.pp("model.visual"))?)
        } else {
            None
        };
        let ple_table = if let Some(ref ple) = config.ple {
            Some(lm.tensor("ple_embed.weight", [ple.table_rows, ple.embd_dim])?)
        } else {
            None
        };
        let gemma4_ple = if let Some(d_ple) = config.gemma4_ple_dim {
            Some(Gemma4PleGlobal::load(&config, d_ple, &lm)?)
        } else {
            None
        };

        Ok(Self {
            config,
            embed_tokens,
            layers,
            final_norm,
            output_hc,
            lm_head,
            vision,
            gemma4_vision: None,
            ple_table,
            ple_scale: 1.0,
            gemma4_ple,
            lora: None,
        })
    }

    /// Attach a native [`Gemma4VisionTower`] for Gemma-4V multimodal prefill.
    pub fn with_gemma4_vision(mut self, tower: Gemma4VisionTower) -> Self { self.gemma4_vision = Some(tower); self }
    /// Attach a runtime [`LlmLoraSet`] (zero overhead when `None` or empty).
    pub fn with_lora(mut self, lora: Arc<LlmLoraSet>) -> Self { self.lora = Some(lora); self }
    /// Replace or clear the runtime [`LlmLoraSet`].
    pub fn set_lora(&mut self, lora: Option<Arc<LlmLoraSet>>) { self.lora = lora; }

    /// Full-model prefill with optional multimodal [`VisionPrefillInjection`] (embedding scatter,
    /// 3D M-RoPE, DeepStack residual injection) and optional runtime [`LlmLoraSet`] deltas.
    pub fn forward_prefill_with_vision(&self, ctx: &StepCtx, token_ids: &[u32], vision: Option<&VisionPrefillInjection>) -> Result<Tensor> {
        self.forward_prefill_with_vision_and_lora(ctx, token_ids, vision, None)
    }

    pub fn forward_prefill_with_vision_and_lora(
        &self, ctx: &StepCtx, token_ids: &[u32], vision: Option<&VisionPrefillInjection>, lora: Option<&LlmLoraSet>,
    ) -> Result<Tensor> {
        if token_ids.is_empty() { return Err(Error::Config("forward_prefill_with_vision requires >= 1 token".into())); }
        let mut h = self.embed_tokens_forward(ctx, token_ids)?;
        if let Some(vis) = vision { inject_vision_embeds_in_place(ctx, &mut h, vis)?; }
        let eff_lora = lora.or(self.lora.as_deref()).filter(|l| !l.is_empty());
        let positions_3d = vision.and_then(|v| v.mrope_positions.as_ref());
        let mut shared_kv = vec![None; self.layers.len()];
        if self.config.has_hyper_connections() {
            let mut res_hc = hc_init_streams(ctx, &h, self.config.hyper_connection_count)?;
            for (i, layer) in self.layers.iter().enumerate() {
                self.forward_layer_prefill_hc_with_lora(
                    ctx, layer, &mut res_hc, token_ids, positions_3d, &mut shared_kv, eff_lora,
                )?;
                if let Some(vis) = vision && let Some(ds) = vis.deepstack_features.get(i) {
                    inject_deepstack_hc_in_place(ctx, &mut res_hc, &vis.image_pad_indices, ds)?;
                }
            }
            if let Some(ref ohc) = self.output_hc {
                return hc_head_mix_plain(
                    ctx, &res_hc, ohc, self.config.rms_norm_eps, self.config.zero_centered_rmsnorm,
                );
            }
            return hc_stream_mean(ctx, &res_hc);
        }
        for (i, layer) in self.layers.iter().enumerate() {
            self.forward_layer_prefill_with_lora(ctx, layer, &mut h, token_ids, positions_3d, &mut shared_kv, eff_lora)?;
            if let Some(vis) = vision && let Some(ds) = vis.deepstack_features.get(i) {
                inject_deepstack_in_place(ctx, &mut h, &vis.image_pad_indices, ds)?;
            }
        }
        Ok(h)
    }

    /// Project post-final-norm hidden states `[M, hidden_size]` into vocabulary logits
    /// `[M, vocab_size]`, applying `final_logit_softcapping` (`softcap * tanh(x / softcap)`) when set.
    pub fn lm_head_forward(&self, ctx: &StepCtx, h_final_2d: &Tensor) -> Result<Tensor> {
        let mut logits = if let Some(ref lm_head) = self.lm_head {
            linear_forward_match_weight_dtype(ctx, lm_head, h_final_2d)?
        } else {
            let h_f32 = to_dtype(ctx, h_final_2d, DType::F32)?;
            let emb_f32 = to_dtype(ctx, self.embed_tokens.as_tensor(), DType::F32)?;
            strassen::nn::bmm_nt_f32(ctx, &h_f32, &emb_f32)?
        };
        if let Some(l) = self.lora.as_deref().filter(|l| !l.is_empty()) {
            l.apply_delta(ctx, "output", h_final_2d, &mut logits)?;
        }
        if let Some(softcap) = self.config.final_logit_softcapping {
            apply_logit_softcapping(ctx, &mut logits, softcap, None)?;
        }
        Ok(logits)
    }

    /// Embed `token_ids` into `[1, seq_len, hidden_size]` (applying Gemma4 `sqrt(hidden_size)`
    /// scaling when configured).
    pub(crate) fn embed_tokens_forward(&self, ctx: &StepCtx, token_ids: &[u32]) -> Result<Tensor> {
        let seq_len = token_ids.len();
        let mut emb = embedding_lookup(ctx, &self.embed_tokens, token_ids)?;
        if self.config.scale_embeddings {
            scale_in_place(ctx, &mut emb, (self.config.hidden_size as f32).sqrt())?;
        }
        emb.view([1, seq_len, self.config.hidden_size])
    }

    /// Execute one decoder layer during stateless prefill, updating `h` (`[1, seq, hidden_size]`)
    /// in-place and caching K/V into `shared_kv_cache` for Gemma4 shared-KV consumers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_layer_prefill(
        &self, ctx: &StepCtx, layer: &QwenDecoderLayer, h: &mut Tensor, token_ids: &[u32],
        positions_3d: Option<&[Vec<i64>; 3]>, shared_kv_cache: &mut [Option<(Tensor, Tensor)>],
    ) -> Result<()> {
        self.forward_layer_prefill_with_lora(
            ctx, layer, h, token_ids, positions_3d, shared_kv_cache,
            self.lora.as_deref().filter(|l| !l.is_empty()),
        )
    }

    /// Execute one Qwen4Exp Hyper-Connection decoder layer during stateless prefill, updating
    /// `res_hc` (`[seq, hc, hidden_size]`) in-place (`qwen4exp.cpp:505-545`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_layer_prefill_hc_with_lora(
        &self,
        ctx: &StepCtx,
        layer: &QwenDecoderLayer,
        res_hc: &mut Tensor,
        token_ids: &[u32],
        positions_3d: Option<&[Vec<i64>; 3]>,
        shared_kv_cache: &mut [Option<(Tensor, Tensor)>],
        lora: Option<&LlmLoraSet>,
    ) -> Result<()> {
        let seq_len = res_hc.dim(0)?;
        let hidden = self.config.hidden_size;
        let eps = self.config.rms_norm_eps;
        let add_one = self.config.zero_centered_rmsnorm;

        // 1. Optional PLE runs BEFORE `hc_attn` ONLY on `ple.layer_idx` (`qwen4exp.cpp:513`).
        if let (Some(ple_cfg), Some(ple_table), Some(ple_proj)) =
            (&self.config.ple, &self.ple_table, &layer.ple_proj)
        {
            forward_ple_prefill_hc(
                ctx,
                res_hc,
                token_ids,
                ple_cfg,
                ple_table,
                self.ple_scale,
                ple_proj,
                eps,
                add_one,
                None,
                None,
            )?;
        }

        // 2. Pre-attention HC mix (`hc_attn`) + Sequence mixing + post-block HC combine.
        let hc_attn = layer.hc_attn.as_ref().ok_or_else(|| {
            Error::Config(format!("HC layer {} missing hc_attn", layer.layer_idx))
        })?;
        let (x_norm, attn_inject) = hc_mix_plain(ctx, res_hc, hc_attn, eps, add_one)?;
        let attn_out = match &layer.attention {
            DecoderAttention::Full(full) => self.forward_full_attn_prefill(
                ctx,
                layer.layer_idx,
                full,
                &x_norm,
                positions_3d,
                shared_kv_cache,
                None,
                lora,
            )?,
            DecoderAttention::GatedDeltaNet(gdn) => {
                gdn.forward_prefill_chunked(ctx, &x_norm, self.config.gdn_chunk_size)?
            }
            DecoderAttention::Qsa(qsa) => self.forward_qsa_prefill_tiled(
                ctx,
                layer.layer_idx,
                qsa,
                &x_norm,
                positions_3d,
                shared_kv_cache,
                lora,
            )?,
        };
        hc_combine_in_place(ctx, res_hc, &attn_out, &attn_inject)?;

        // 3. Pre-FFN HC mix (`hc_ffn`) + Dense/MoE FFN + post-block HC combine.
        let hc_ffn = layer.hc_ffn.as_ref().ok_or_else(|| {
            Error::Config(format!("HC layer {} missing hc_ffn", layer.layer_idx))
        })?;
        let (x_ffn, ffn_inject) = hc_mix_plain(ctx, res_hc, hc_ffn, eps, add_one)?;
        let ffn_out = match &layer.ffn {
            DecoderFfn::Dense(dense) => {
                forward_dense_mlp(ctx, layer.layer_idx, dense, &x_ffn, seq_len, hidden, lora)?
            }
            DecoderFfn::Moe(moe) => forward_moe_mlp(ctx, moe, &x_ffn, seq_len, hidden)?,
        };
        hc_combine_in_place(ctx, res_hc, &ffn_out, &ffn_inject)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_layer_prefill_with_lora(
        &self,
        ctx: &StepCtx,
        layer: &QwenDecoderLayer,
        h: &mut Tensor,
        token_ids: &[u32],
        positions_3d: Option<&[Vec<i64>; 3]>,
        shared_kv_cache: &mut [Option<(Tensor, Tensor)>],
        lora: Option<&LlmLoraSet>,
    ) -> Result<()> {
        let seq_len = h.dim(1)?;
        let hidden = self.config.hidden_size;

        // 0. Non-HC PLE fallback (runs before attention on `ple.layer_idx` when hc == 1).
        if let (Some(ple_cfg), Some(ple_table), Some(ple_proj)) =
            (&self.config.ple, &self.ple_table, &layer.ple_proj)
        {
            let mut h_hc1 = h.view([seq_len, 1, hidden])?;
            forward_ple_prefill_hc(
                ctx,
                &mut h_hc1,
                token_ids,
                ple_cfg,
                ple_table,
                self.ple_scale,
                ple_proj,
                self.config.rms_norm_eps,
                self.config.zero_centered_rmsnorm,
                None,
                None,
            )?;
        }

        // 1. Pre-attention RMSNorm + Sequence mixing (Full GQA / Gated DeltaNet / QSA Sparse).
        let x_norm = rms_norm_match_weight_dtype(ctx, &layer.input_layernorm, h)?;
        let attn_out = match &layer.attention {
            DecoderAttention::Full(full) => self.forward_full_attn_prefill(
                ctx,
                layer.layer_idx,
                full,
                &x_norm,
                positions_3d,
                shared_kv_cache,
                None,
                lora,
            )?,
            DecoderAttention::GatedDeltaNet(gdn) => {
                gdn.forward_prefill_chunked(ctx, &x_norm, self.config.gdn_chunk_size)?
            }
            DecoderAttention::Qsa(qsa) => self.forward_qsa_prefill_tiled(
                ctx,
                layer.layer_idx,
                qsa,
                &x_norm,
                positions_3d,
                shared_kv_cache,
                lora,
            )?,
        };

        let attn_resid = if let Some(ref post_norm) = layer.post_attn_out_norm {
            rms_norm_match_weight_dtype(ctx, post_norm, &attn_out)?
        } else {
            attn_out
        };
        add_in_place(ctx, h, &attn_resid)?;

        // 2. Post-attention / pre-FFN RMSNorm + Dense SwiGLU / GeGLU / MoE SwiGLU.
        let x_ffn = rms_norm_match_weight_dtype(ctx, &layer.post_attention_layernorm, h)?;
        let ffn_out = match &layer.ffn {
            DecoderFfn::Dense(dense) => {
                forward_dense_mlp(ctx, layer.layer_idx, dense, &x_ffn, seq_len, hidden, lora)?
            }
            DecoderFfn::Moe(moe) => forward_moe_mlp(ctx, moe, &x_ffn, seq_len, hidden)?,
        };

        let ffn_resid = if let Some(ref post_norm) = layer.post_ffn_out_norm {
            rms_norm_match_weight_dtype(ctx, post_norm, &ffn_out)?
        } else {
            ffn_out
        };
        add_in_place(ctx, h, &ffn_resid)?;

        // 4. Optional Gemma-4 E2B Per-Layer Input residual injection.
        if let (Some(gple), Some(lple)) = (&self.gemma4_ple, &layer.gemma4_ple) {
            let h0_2d = self
                .embed_tokens_forward(ctx, token_ids)?
                .view([seq_len, hidden])?;
            let all_ple = gple.compute_per_layer_inputs(ctx, token_ids, &h0_2d)?;
            let ple_l = gple.slice_layer(ctx, &all_ple, layer.layer_idx)?;
            let ple_delta = lple
                .forward_residual(ctx, &h.view([seq_len, hidden])?, &ple_l)?
                .view([1, seq_len, hidden])?;
            let ple_cast = if ple_delta.dtype() == h.dtype() {
                ple_delta
            } else {
                to_dtype(ctx, &ple_delta, h.dtype())?
            };
            add_in_place(ctx, h, &ple_cast)?;
        }

        // 5. Optional Gemma-4 per-block output scalar (`layer_scalar`).
        if let Some(scalar) = layer.layer_scalar
            && scalar != 1.0
        {
            scale_in_place(ctx, h, scalar)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_full_attn_prefill(
        &self,
        ctx: &StepCtx,
        layer_idx: usize,
        full: &FullAttentionLayer,
        x_norm: &Tensor,
        positions_3d: Option<&[Vec<i64>; 3]>,
        shared_kv_cache: &mut [Option<(Tensor, Tensor)>],
        extra_row_bias: Option<&Tensor>,
        lora: Option<&LlmLoraSet>,
    ) -> Result<Tensor> {
        let seq_len = x_norm.dim(1)?;
        let hidden = self.config.hidden_size;
        let x_2d = x_norm.view([seq_len, hidden])?;

        // 1. Q projection (plus optional output gate split for Qwen3.5 / Qwen4).
        let mut q_lin = linear_forward_match_weight_dtype(ctx, &full.q_proj, &x_2d)?;
        apply_layer_lora(ctx, lora, layer_idx, "attn_q", &x_2d, &mut q_lin)?;
        let (mut q, attn_gate) = if full.output_gated {
            let qg_3d = q_lin.view([seq_len, full.num_heads, full.head_dim * 2])?;
            let q_only = contiguous(ctx, &qg_3d.narrow(2, 0, full.head_dim)?)?
                .view([1, seq_len, full.num_heads, full.head_dim])?;
            let gate = contiguous(ctx, &qg_3d.narrow(2, full.head_dim, full.head_dim)?)?
                .view([1, seq_len, full.num_heads * full.head_dim])?;
            (q_only, Some(gate))
        } else {
            (
                q_lin.view([1, seq_len, full.num_heads, full.head_dim])?,
                None,
            )
        };

        let rope_layout = if self.config.rope_is_neox {
            RopeLayout::SplitHalf
        } else {
            RopeLayout::Interleaved
        };
        let rope = build_layer_rope_table_with_layout(
            ctx,
            seq_len,
            full.head_dim,
            full.rotary_dim,
            full.rope_theta,
            full.proportional_rope,
            self.config.mrope_layout,
            self.config.mrope_section,
            positions_3d,
            rope_layout,
        )?;

        let norm_needs_separate = |n: Option<&RMSNorm>, dt: DType| {
            n.is_some_and(|nm| {
                nm.zero_center
                    || (ctx.engine().is_cuda() && dt == DType::Fp16)
                    || nm.weight.as_ref().is_some_and(|w| w.dtype != dt)
            })
        };

        // 2. K, V projections (or reuse from Gemma4 `shared_kv_source_layer`).
        let (k, v) = if let Some(src_idx) = full.shared_kv_source_layer {
            let sep_q = norm_needs_separate(full.q_norm.as_ref(), q.dtype());
            if sep_q
                && let Some(ref qn) = full.q_norm
            {
                q = rms_norm_match_weight_dtype(ctx, qn, &q)?;
            }
            let rope_q_norm = if sep_q { None } else { full.q_norm.as_ref() };
            if ctx.engine().is_cuda() && q.dtype() == DType::Fp16 {
                let mut q_f32 = to_dtype(ctx, &q, DType::F32)?;
                rope.apply_in_place(ctx, &mut q_f32, None)?;
                q = to_dtype(ctx, &q_f32, DType::Fp16)?;
            } else {
                rope.apply_in_place(ctx, &mut q, rope_q_norm)?;
            }
            let (cached_k, cached_v) = shared_kv_cache
                .get(src_idx)
                .and_then(|slot| slot.as_ref())
                .ok_or_else(|| {
                    Error::Config(format!(
                        "layer {layer_idx} requested shared KV from layer {src_idx}, which was not populated"
                    ))
                })?;
            (cached_k.clone(), cached_v.clone())
        } else {
            let k_proj = full
                .k_proj
                .as_ref()
                .ok_or_else(|| Error::Config(format!("layer {layer_idx} missing k_proj")))?;
            let mut k_raw = linear_forward_match_weight_dtype(ctx, k_proj, &x_2d)?;
            apply_layer_lora(ctx, lora, layer_idx, "attn_k", &x_2d, &mut k_raw)?;
            let mut k = k_raw.view([1, seq_len, full.num_kv_heads, full.head_dim])?;
            let mut v = if full.k_eq_v || full.v_proj.is_none() {
                if full.v_norm.is_some() {
                    k_raw.view([1, seq_len, full.num_kv_heads, full.head_dim])?
                } else {
                    let mut v_copy = ctx.alloc_like(&k)?;
                    copy_into(ctx, &k, &mut v_copy)?;
                    v_copy
                }
            } else {
                let v_proj = full.v_proj.as_ref().expect("checked above");
                let mut v_raw = linear_forward_match_weight_dtype(ctx, v_proj, &x_2d)?;
                apply_layer_lora(ctx, lora, layer_idx, "attn_v", &x_2d, &mut v_raw)?;
                v_raw.view([1, seq_len, full.num_kv_heads, full.head_dim])?
            };
            if let Some(ref vn) = full.v_norm {
                v = rms_norm_match_weight_dtype(ctx, vn, &v)?;
            }
            let sep_q = norm_needs_separate(full.q_norm.as_ref(), q.dtype());
            let sep_k = norm_needs_separate(full.k_norm.as_ref(), k.dtype());
            if sep_q
                && let Some(ref qn) = full.q_norm
            {
                q = rms_norm_match_weight_dtype(ctx, qn, &q)?;
            }
            if sep_k
                && let Some(ref kn) = full.k_norm
            {
                k = rms_norm_match_weight_dtype(ctx, kn, &k)?;
            }
            let rope_q_norm = if sep_q { None } else { full.q_norm.as_ref() };
            let rope_k_norm = if sep_k { None } else { full.k_norm.as_ref() };
            if ctx.engine().is_cuda() && q.dtype() == DType::Fp16 {
                let mut q_f32 = to_dtype(ctx, &q, DType::F32)?;
                let mut k_f32 = to_dtype(ctx, &k, DType::F32)?;
                rope.apply_qk_in_place(ctx, &mut q_f32, &mut k_f32, None, None)?;
                q = to_dtype(ctx, &q_f32, DType::Fp16)?;
                k = to_dtype(ctx, &k_f32, DType::Fp16)?;
            } else {
                rope.apply_qk_in_place(ctx, &mut q, &mut k, rope_q_norm, rope_k_norm)?;
            }
            if layer_idx < shared_kv_cache.len() {
                shared_kv_cache[layer_idx] = Some((k.clone(), v.clone()));
            }
            (k, v)
        };

        // 3. Optional Mistral3 Llama-4 style log-position Q temperature scaling.
        if let Some(beta) = self.config.attention_temperature_beta {
            apply_mistral_temperature_scaling(
                ctx,
                &mut q,
                seq_len,
                beta,
                self.config.attention_temperature_floor,
            )?;
        }

        // 4. Optional causal sliding-window mask (Mistral3 / Gemma4 SWA) or QSA sparse block mask.
        let swa_bias = if let Some(window) = full.sliding_window {
            Some(build_sliding_window_bias(ctx, seq_len, window)?)
        } else {
            None
        };
        let row_bias = extra_row_bias.or(swa_bias.as_ref());

        let mut spec = AttnSpec::new()
            .with_layer(layer_idx)
            .with_causal(true)
            .with_ulysses(UlyssesMode::Disabled);
        if let Some(bias) = row_bias {
            spec = spec.with_row_bias(bias);
        }
        let attn = if ctx.engine().is_cuda() && q.dtype() == DType::F32 {
            let q_bf = to_dtype(ctx, &q, DType::Bf16)?;
            let k_bf = to_dtype(ctx, &k, DType::Bf16)?;
            let v_bf = to_dtype(ctx, &v, DType::Bf16)?;
            let a_bf = full.attn.forward(ctx, &q_bf, &k_bf, &v_bf, spec)?;
            to_dtype(ctx, &a_bf, DType::F32)?
        } else {
            full.attn.forward(ctx, &q, &k, &v, spec)?
        };
        let mut attn_flat = attn.view([1, seq_len, full.num_heads * full.head_dim])?;
        if let Some(ref gate) = attn_gate {
            attn_flat = sigmoid_mul(ctx, &attn_flat, gate)?;
        }
        let attn_2d = attn_flat.view([seq_len, full.num_heads * full.head_dim])?;
        let mut out_2d = linear_forward_match_weight_dtype(ctx, &full.o_proj, &attn_2d)?;
        apply_layer_lora(ctx, lora, layer_idx, "attn_output", &attn_2d, &mut out_2d)?;
        out_2d.view([1, seq_len, hidden])
    }

    /// Faithful Qwen4Exp QSA sparse prefill (`qwen4exp.cpp:895-1214`):
    /// - Fast-path dense causal SDPA for prefix `0..min(seq_len, (n_top_pool + 1) * kpool - 1)`
    ///   (mathematically identical to QSA when `total_complete_pools <= n_top_pool`).
    /// - Sparse tiled path (`TILE = 512`) using `ggml_qsa_scatter_and_pool_norm`, RoPE at `p * kpool`,
    ///   `ggml_qsa_scatter_pooled`, `ggml_lightning_indexer`, `ggml_argsort_f32(..., descending=true)`,
    ///   and `ggml_qsa_build_mask_from_topk` (`n_tail = (pos + 1) % kpool`).
    #[allow(clippy::too_many_arguments)]
    fn forward_qsa_prefill_tiled(
        &self,
        ctx: &StepCtx,
        layer_idx: usize,
        qsa: &QsaAttentionLayer,
        x_norm: &Tensor,
        positions_3d: Option<&[Vec<i64>; 3]>,
        shared_kv_cache: &mut [Option<(Tensor, Tensor)>],
        lora: Option<&LlmLoraSet>,
    ) -> Result<Tensor> {
        let seq_len = x_norm.dim(1)?;
        let kpool = qsa.pool_size.max(1);
        let n_top_pool = qsa.top_k_blocks.max(1);
        let dense_prefix = seq_len.min((n_top_pool + 1).saturating_mul(kpool).saturating_sub(1));
        if dense_prefix >= seq_len {
            return self.forward_full_attn_prefill(
                ctx,
                layer_idx,
                &qsa.full,
                x_norm,
                positions_3d,
                shared_kv_cache,
                None,
                lora,
            );
        }

        let full = &qsa.full;
        let hidden = self.config.hidden_size;
        let x_2d = x_norm.view([seq_len, hidden])?;
        let eps = self.config.rms_norm_eps;
        let add_one = self.config.zero_centered_rmsnorm;

        // 1. Project Q/K/V and apply attention QK-norm + RoPE once for all tokens.
        let mut q_lin = linear_forward_match_weight_dtype(ctx, &full.q_proj, &x_2d)?;
        apply_layer_lora(ctx, lora, layer_idx, "attn_q", &x_2d, &mut q_lin)?;
        let (mut q, attn_gate) = if full.output_gated {
            let qg_3d = q_lin.view([seq_len, full.num_heads, full.head_dim * 2])?;
            let q_only = contiguous(ctx, &qg_3d.narrow(2, 0, full.head_dim)?)?
                .view([1, seq_len, full.num_heads, full.head_dim])?;
            let gate = contiguous(ctx, &qg_3d.narrow(2, full.head_dim, full.head_dim)?)?
                .view([1, seq_len, full.num_heads * full.head_dim])?;
            (q_only, Some(gate))
        } else {
            (q_lin.view([1, seq_len, full.num_heads, full.head_dim])?, None)
        };
        let k_proj = full
            .k_proj
            .as_ref()
            .ok_or_else(|| Error::Config(format!("QSA layer {layer_idx} missing k_proj")))?;
        let v_proj = full
            .v_proj
            .as_ref()
            .ok_or_else(|| Error::Config(format!("QSA layer {layer_idx} missing v_proj")))?;
        let mut k_raw = linear_forward_match_weight_dtype(ctx, k_proj, &x_2d)?;
        apply_layer_lora(ctx, lora, layer_idx, "attn_k", &x_2d, &mut k_raw)?;
        let mut k = k_raw.view([1, seq_len, full.num_kv_heads, full.head_dim])?;
        let mut v_raw = linear_forward_match_weight_dtype(ctx, v_proj, &x_2d)?;
        apply_layer_lora(ctx, lora, layer_idx, "attn_v", &x_2d, &mut v_raw)?;
        let v = v_raw.view([1, seq_len, full.num_kv_heads, full.head_dim])?;

        if let Some(ref qn) = full.q_norm {
            q = rms_norm_match_weight_dtype(ctx, qn, &q)?;
        }
        if let Some(ref kn) = full.k_norm {
            k = rms_norm_match_weight_dtype(ctx, kn, &k)?;
        }
        let rope_layout = if self.config.rope_is_neox {
            RopeLayout::SplitHalf
        } else {
            RopeLayout::Interleaved
        };
        let rope = build_layer_rope_table_with_layout(
            ctx,
            seq_len,
            full.head_dim,
            full.rotary_dim,
            full.rope_theta,
            false,
            self.config.mrope_layout,
            self.config.mrope_section,
            positions_3d,
            rope_layout,
        )?;
        rope.apply_qk_in_place(ctx, &mut q, &mut k, None, None)?;

        // 2. Build pooled QSA indexer keys & multi-head indexer queries.
        let idx_dim = qsa.indexer_dim;
        let n_idx_h = qsa.indexer_num_heads;
        let n_pools = seq_len / kpool;
        let idx_k_raw = to_dtype(
            ctx,
            &linear_forward_match_weight_dtype(ctx, &qsa.indexer_k_proj, &x_2d)?,
            DType::F32,
        )?;
        let pos_all: Vec<i32> = (0..seq_len as i32).collect();
        let d_pos_all = i32_slice_to_tensor(ctx, &pos_all, [seq_len])?;
        let mut key_cache = ctx.alloc([seq_len, idx_dim], DType::F32)?;
        let mut new_pool_scratch = ctx.alloc([seq_len, idx_dim], DType::F32)?;
        let mut new_pool_ids = ctx.alloc([seq_len], DType::I32)?;
        let mut new_pool_pos4 = ctx.alloc([4 * seq_len], DType::I32)?;
        let mut pooled_keys = ctx.alloc([n_pools, idx_dim], DType::F32)?;
        ggml_qsa_scatter_and_pool_norm(
            ctx,
            &idx_k_raw,
            &d_pos_all,
            qsa.indexer_k_norm.weight.as_ref().map(WeightTensor::as_tensor),
            eps,
            add_one,
            &mut key_cache,
            &mut new_pool_scratch,
            &mut new_pool_ids,
            &mut new_pool_pos4,
            kpool,
        )?;
        let idx_rotary_dim = full.rotary_dim.min(idx_dim) & !1;
        apply_qsa_rope_in_place(
            ctx,
            &mut new_pool_scratch.view([seq_len, 1, idx_dim])?,
            &new_pool_pos4,
            None,
            &self.config,
            idx_dim,
            1,
            idx_rotary_dim,
            full.rope_theta,
        )?;
        ggml_qsa_scatter_pooled(ctx, &new_pool_scratch, &new_pool_ids, &mut pooled_keys)?;

        let idx_q_raw = to_dtype(
            ctx,
            &linear_forward_match_weight_dtype(ctx, &qsa.indexer_q_proj, &x_2d)?,
            DType::F32,
        )?;
        let mut idx_q = rms_norm_match_weight_dtype(
            ctx,
            &qsa.indexer_q_norm,
            &idx_q_raw.view([1, seq_len, n_idx_h, idx_dim])?,
        )?;
        let idx_rope = build_layer_rope_table_with_layout(
            ctx,
            seq_len,
            idx_dim,
            idx_rotary_dim,
            full.rope_theta,
            false,
            self.config.mrope_layout,
            self.config.mrope_section,
            positions_3d,
            rope_layout,
        )?;
        idx_rope.apply_in_place(ctx, &mut idx_q, None)?;
        let idx_q_3d = idx_q.view([seq_len, n_idx_h, idx_dim])?;

        // 3. Fast-path dense causal prefix [0..dense_prefix), then sparse tiles [dense_prefix..seq_len).
        const QSA_TILE: usize = 512;
        let run_sdpa = |q_t: &Tensor, k_t: &Tensor, v_t: &Tensor, causal: bool, bias: Option<&Tensor>| -> Result<Tensor> {
            let mut spec = AttnSpec::new()
                .with_layer(layer_idx)
                .with_causal(causal)
                .with_ulysses(UlyssesMode::Disabled);
            if let Some(b) = bias {
                spec = spec.with_row_bias(b);
            }
            if ctx.engine().is_cuda() && q_t.dtype() == DType::F32 {
                let a_bf = full.attn.forward(
                    ctx,
                    &to_dtype(ctx, q_t, DType::Bf16)?,
                    &to_dtype(ctx, k_t, DType::Bf16)?,
                    &to_dtype(ctx, v_t, DType::Bf16)?,
                    spec,
                )?;
                to_dtype(ctx, &a_bf, DType::F32)
            } else {
                full.attn.forward(ctx, q_t, k_t, v_t, spec)
            }
        };

        let mut attn_chunks: Vec<Tensor> = Vec::new();
        if dense_prefix > 0 {
            let q_d = contiguous(ctx, &q.narrow(1, 0, dense_prefix)?)?;
            let k_d = contiguous(ctx, &k.narrow(1, 0, dense_prefix)?)?;
            let v_d = contiguous(ctx, &v.narrow(1, 0, dense_prefix)?)?;
            attn_chunks.push(run_sdpa(&q_d, &k_d, &v_d, true, None)?);
        }
        let mut start = dense_prefix;
        while start < seq_len {
            let tile_len = (seq_len - start).min(QSA_TILE);
            let kv_len = start + tile_len;
            let q_tile = contiguous(ctx, &q.narrow(1, start, tile_len)?)?;
            let k_pref = contiguous(ctx, &k.narrow(1, 0, kv_len)?)?;
            let v_pref = contiguous(ctx, &v.narrow(1, 0, kv_len)?)?;
            let idx_q_tile = contiguous(ctx, &idx_q_3d.narrow(0, start, tile_len)?)?;
            let tile_pos: Vec<i32> = (start..start + tile_len).map(|p| p as i32).collect();
            let d_pos_tile = i32_slice_to_tensor(ctx, &tile_pos, [tile_len])?;
            let mut scores = ctx.alloc([tile_len, n_pools], DType::F32)?;
            ggml_lightning_indexer(ctx, &idx_q_tile, &pooled_keys, &d_pos_tile, &mut scores, kpool)?;
            let mut topk_ids = ctx.alloc([tile_len, n_pools], DType::I32)?;
            qsa_argsort_descending_i32(ctx, &scores, &mut topk_ids)?;
            let mut mask = ctx.alloc([tile_len, kv_len], DType::F32)?;
            ggml_qsa_build_mask_from_topk(
                ctx, &topk_ids, &scores, &d_pos_tile, &mut mask, n_top_pool, kpool,
            )?;
            attn_chunks.push(run_sdpa(&q_tile, &k_pref, &v_pref, false, Some(&mask))?);
            start += tile_len;
        }
        let attn = if attn_chunks.len() == 1 {
            attn_chunks.pop().expect("non-empty")
        } else {
            let refs: Vec<&Tensor> = attn_chunks.iter().collect();
            cat(ctx, &refs, 1)?
        };
        let mut attn_flat = attn.view([1, seq_len, full.num_heads * full.head_dim])?;
        if let Some(ref gate) = attn_gate {
            attn_flat = sigmoid_mul(ctx, &attn_flat, gate)?;
        }
        let attn_2d = attn_flat.view([seq_len, full.num_heads * full.head_dim])?;
        let mut out_2d = linear_forward_match_weight_dtype(ctx, &full.o_proj, &attn_2d)?;
        apply_layer_lora(ctx, lora, layer_idx, "attn_output", &attn_2d, &mut out_2d)?;
        out_2d.view([1, seq_len, hidden])
    }
}

#[inline]
pub(crate) fn apply_layer_lora(
    ctx: &StepCtx, lora: Option<&LlmLoraSet>, layer_idx: usize, suffix: &str, x: &Tensor, out: &mut Tensor,
) -> Result<()> {
    if let Some(l) = lora { l.apply_delta(ctx, &format!("blk.{layer_idx}.{suffix}"), x, out)?; }
    Ok(())
}

/// Replace `vis.image_pad_indices` rows of `[1, seq_len, hidden]` token embeddings `h` in-place.
pub(crate) fn inject_vision_embeds_in_place(ctx: &StepCtx, h: &mut Tensor, vis: &VisionPrefillInjection) -> Result<()> {
    let (seq_len, hidden) = (h.dim(1)?, h.dim(2)?);
    if vis.image_pad_indices.len() != vis.visual_embeds.dim(0)? || vis.visual_embeds.dim(1)? != hidden {
        return Err(Error::Config(format!(
            "VisionPrefillInjection shape {:?} != [{}, {hidden}]",
            vis.visual_embeds.shape(), vis.image_pad_indices.len()
        )));
    }
    if vis.image_pad_indices.is_empty() { return Ok(()); }
    ctx.scope(|s| {
        let vis_cast = if vis.visual_embeds.dtype() == h.dtype() { vis.visual_embeds.clone() }
            else { to_dtype(s, &vis.visual_embeds, h.dtype())? };
        let mut h_2d = h.view([seq_len, hidden])?;
        scatter_rows_in_place(s, &mut h_2d, &vis.image_pad_indices, &vis_cast)
    })
}

/// Add DeepStack residual `ds_feat` (`[K, hidden]`) into every stream of `res_hc` (`[seq, hc, hidden]`)
/// ONLY at `image_pad_indices`.
pub(crate) fn inject_deepstack_hc_in_place(
    ctx: &StepCtx, res_hc: &mut Tensor, image_pad_indices: &[usize], ds_feat: &Tensor,
) -> Result<()> {
    if image_pad_indices.is_empty() { return Ok(()); }
    let (seq_len, hc, hidden) = (res_hc.dim(0)?, res_hc.dim(1)?, res_hc.dim(2)?);
    if ds_feat.dim(0)? != image_pad_indices.len() || ds_feat.dim(1)? != hidden {
        return Err(Error::Config(format!(
            "DeepStack HC shape {:?} != [{}, {hidden}]", ds_feat.shape(), image_pad_indices.len()
        )));
    }
    ctx.scope(|s| {
        let ds_cast = if ds_feat.dtype() == res_hc.dtype() { ds_feat.clone() } else { to_dtype(s, ds_feat, res_hc.dtype())? };
        let mut delta_2d = s.alloc([seq_len, hidden], res_hc.dtype())?;
        let zero = Tensor::from_host_bytes(vec![0u8; seq_len * hidden * res_hc.dtype().byte_size()], [seq_len, hidden], res_hc.dtype())?;
        copy_into(s, &zero, &mut delta_2d)?;
        scatter_rows_in_place(s, &mut delta_2d, image_pad_indices, &ds_cast)?;
        let delta_hc = hc_init_streams(s, &delta_2d.view([1, seq_len, hidden])?, hc)?;
        add_in_place(s, res_hc, &delta_hc)
    })
}

/// Initialize `[T, hc, d]` Hyper-Connection streams by repeating `[1, T, d]` token embeddings `hc` times.
pub(crate) fn hc_init_streams(ctx: &StepCtx, emb_1td: &Tensor, hc: usize) -> Result<Tensor> {
    let seq_len = emb_1td.dim(1)?;
    let hidden = emb_1td.dim(2)?;
    let one = emb_1td.view([seq_len, 1, hidden])?;
    if hc <= 1 {
        let mut out = ctx.alloc([seq_len, 1, hidden], emb_1td.dtype())?;
        copy_into(ctx, &one, &mut out)?;
        return Ok(out);
    }
    let slices = vec![one; hc];
    let refs: Vec<&Tensor> = slices.iter().collect();
    cat(ctx, &refs, 1)
}

/// Mean across the `hc` Hyper-Connection streams: `[T, hc, d]` -> `[1, T, d]` (used for TE layer capture).
pub(crate) fn hc_stream_mean(ctx: &StepCtx, res_hc: &Tensor) -> Result<Tensor> {
    let seq_len = res_hc.dim(0)?;
    let hc = res_hc.dim(1)?;
    let hidden = res_hc.dim(2)?;
    let mut acc = contiguous(ctx, &res_hc.narrow(1, 0, 1)?)?.view([seq_len, hidden])?;
    for s in 1..hc {
        let sl = contiguous(ctx, &res_hc.narrow(1, s, 1)?)?.view([seq_len, hidden])?;
        add_in_place(ctx, &mut acc, &sl)?;
    }
    if hc > 1 {
        scale_in_place(ctx, &mut acc, 1.0_f32 / (hc as f32))?;
    }
    acc.view([1, seq_len, hidden])
}

/// Low-rank gated Hyper-Connection pre-block mixer (`qwen4exp.cpp:360-427`).
/// Returns `(mixed: [1, T, d], raw_inject: [T, hc] F32)`.
pub(crate) fn hc_mix_plain(
    ctx: &StepCtx,
    res_hc: &Tensor,
    hc_block: &HcBlock,
    eps: f32,
    add_one: bool,
) -> Result<(Tensor, Tensor)> {
    let orig_dtype = res_hc.dtype();
    let seq_len = res_hc.dim(0)?;
    let hc = res_hc.dim(1)?;
    let hidden = res_hc.dim(2)?;
    let hc_dim = hc * hidden;
    let inv_hc = 1.0_f32 / (hc as f32);

    let x_f32 = if orig_dtype == DType::F32 {
        res_hc.clone()
    } else {
        to_dtype(ctx, res_hc, DType::F32)?
    };
    let mut xn = ctx.alloc([seq_len, hc, hidden], DType::F32)?;
    ggml_grouped_rms_norm_q8_1_into(
        ctx,
        &x_f32,
        Some(hc_block.norm.as_tensor()),
        eps,
        add_one,
        None,
        Some(&mut xn),
    )?;
    let xn_2d = xn.view([seq_len, hc_dim])?;
    let (lo, inject) = if let Some(ref di) = hc_block.down_inject {
        let hc_lr = di.out_features.checked_sub(hc).ok_or_else(|| {
            Error::Config(format!(
                "hc down_inject out_features={} < hc={hc}",
                di.out_features
            ))
        })?;
        let mut lo_inj = linear_forward_match_weight_dtype(ctx, di, &xn_2d)?;
        scale_in_place(ctx, &mut lo_inj, inv_hc)?;
        let lo = contiguous(ctx, &lo_inj.narrow(1, 0, hc_lr)?)?;
        let inj = contiguous(ctx, &lo_inj.narrow(1, hc_lr, hc)?)?;
        (lo, inj)
    } else {
        let down = hc_block
            .down
            .as_ref()
            .ok_or_else(|| Error::Config("HcBlock missing down projection".into()))?;
        let inj_lin = hc_block
            .inject
            .as_ref()
            .ok_or_else(|| Error::Config("HcBlock missing inject projection".into()))?;
        let mut lo = linear_forward_match_weight_dtype(ctx, down, &xn_2d)?;
        scale_in_place(ctx, &mut lo, inv_hc)?;
        let mut inj = linear_forward_match_weight_dtype(ctx, inj_lin, &xn_2d)?;
        scale_in_place(ctx, &mut inj, inv_hc)?;
        (lo, inj)
    };
    let lo_silu = silu(ctx, &lo)?;
    let gate = linear_forward_match_weight_dtype(ctx, &hc_block.up, &lo_silu)?
        .view([seq_len, hc, hidden])?;
    let mixed_f32 = ggml_hc_pre_gated(ctx, &xn, &gate, inv_hc)?;
    let mixed = if orig_dtype == DType::F32 {
        mixed_f32
    } else {
        to_dtype(ctx, &mixed_f32, orig_dtype)?
    };
    Ok((mixed.view([1, seq_len, hidden])?, inject))
}

/// Low-rank gated Hyper-Connection post-block scatter-add (`qwen4exp.cpp:430-456`):
/// `res_hc[t, s, c] += block_out[t, c] * (2.0 * sigmoid(raw_inject[t, s]))`.
pub(crate) fn hc_combine_in_place(
    ctx: &StepCtx,
    res_hc: &mut Tensor,
    block_out_1td: &Tensor,
    raw_inject: &Tensor,
) -> Result<()> {
    let orig_dtype = res_hc.dtype();
    let seq_len = res_hc.dim(0)?;
    let hidden = res_hc.dim(2)?;
    if orig_dtype == DType::F32 && block_out_1td.dtype() == DType::F32 {
        return ggml_hc_post_add_into(
            ctx,
            &block_out_1td.view([seq_len, hidden])?,
            None,
            raw_inject,
            2.0_f32,
            res_hc,
        );
    }
    let mut res_f32 = to_dtype(ctx, res_hc, DType::F32)?;
    let blk_f32 = to_dtype(ctx, &block_out_1td.view([seq_len, hidden])?, DType::F32)?;
    ggml_hc_post_add_into(ctx, &blk_f32, None, raw_inject, 2.0_f32, &mut res_f32)?;
    let res_back = to_dtype(ctx, &res_f32, orig_dtype)?;
    copy_into(ctx, &res_back, res_hc)
}

/// Output Hyper-Connection mixer (`output_hc_{norm,down,up}`, no `inject`, `qwen4exp.cpp:549-555`).
pub(crate) fn hc_head_mix_plain(
    ctx: &StepCtx,
    res_hc: &Tensor,
    head: &HcHead,
    eps: f32,
    add_one: bool,
) -> Result<Tensor> {
    let orig_dtype = res_hc.dtype();
    let seq_len = res_hc.dim(0)?;
    let hc = res_hc.dim(1)?;
    let hidden = res_hc.dim(2)?;
    let hc_dim = hc * hidden;
    let inv_hc = 1.0_f32 / (hc as f32);

    let x_f32 = if orig_dtype == DType::F32 {
        res_hc.clone()
    } else {
        to_dtype(ctx, res_hc, DType::F32)?
    };
    let mut xn = ctx.alloc([seq_len, hc, hidden], DType::F32)?;
    ggml_grouped_rms_norm_q8_1_into(
        ctx,
        &x_f32,
        Some(head.norm.as_tensor()),
        eps,
        add_one,
        None,
        Some(&mut xn),
    )?;
    let xn_2d = xn.view([seq_len, hc_dim])?;
    let mut lo = linear_forward_match_weight_dtype(ctx, &head.down, &xn_2d)?;
    scale_in_place(ctx, &mut lo, inv_hc)?;
    let lo_silu = silu(ctx, &lo)?;
    let gate = linear_forward_match_weight_dtype(ctx, &head.up, &lo_silu)?
        .view([seq_len, hc, hidden])?;
    let mixed_f32 = ggml_hc_pre_gated(ctx, &xn, &gate, inv_hc)?;
    let mixed = if orig_dtype == DType::F32 {
        mixed_f32
    } else {
        to_dtype(ctx, &mixed_f32, orig_dtype)?
    };
    mixed.view([1, seq_len, hidden])
}

/// Descending row-wise argsort `[m, n_cols]` (`F32` -> `I32`). Uses Strassen's zero-sync CUDA
/// `ggml_argsort_f32(..., descending=true)` on CUDA and an exact deterministic host sort on CPU.
pub(crate) fn qsa_argsort_descending_i32(
    ctx: &StepCtx,
    scores: &Tensor,
    dst: &mut Tensor,
) -> Result<()> {
    if ctx.engine().is_cuda() {
        return ggml_argsort_f32(ctx, scores, dst, true);
    }
    if ctx.is_capturing() {
        // CPU mock graph-capture forbids `to_host_f32`; `dst` already holds valid pool indices.
        return Ok(());
    }
    let shape = scores.shape();
    if shape.len() != 2 || dst.shape() != shape {
        return Err(Error::Config(format!(
            "qsa_argsort_descending_i32 expects matching 2D shapes, got {:?} vs {:?}",
            shape,
            dst.shape()
        )));
    }
    let (m, n_cols) = (shape[0], shape[1]);
    let host_scores = ctx.to_host_f32(scores)?;
    let mut order = Vec::with_capacity(m * n_cols);
    let mut row_idx: Vec<usize> = (0..n_cols).collect();
    for r in 0..m {
        let row = &host_scores[r * n_cols..(r + 1) * n_cols];
        for (i, slot) in row_idx.iter_mut().enumerate() {
            *slot = i;
        }
        row_idx.sort_by(|&a, &b| {
            let va = row[a];
            let vb = row[b];
            match (va.is_nan(), vb.is_nan()) {
                (true, true) => a.cmp(&b),
                (true, false) => std::cmp::Ordering::Greater,
                (false, true) => std::cmp::Ordering::Less,
                (false, false) => vb
                    .partial_cmp(&va)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.cmp(&b)),
            }
        });
        for &idx in &row_idx {
            order.push(idx as i32);
        }
    }
    let tmp = i32_slice_to_tensor(ctx, &order, [m, n_cols])?;
    copy_into(ctx, &tmp, dst)
}

/// Convert a host `&[i32]` slice into a device/CPU `DType::I32` tensor.
pub(crate) fn i32_slice_to_tensor(
    ctx: &StepCtx,
    vals: &[i32],
    shape: impl AsRef<[usize]>,
) -> Result<Tensor> {
    let shape = shape.as_ref();
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let host = Tensor::from_host_bytes(bytes, shape, DType::I32)?;
    let mut dev = ctx.alloc(host.dim_vec(), DType::I32)?;
    copy_into(ctx, &host, &mut dev)?;
    Ok(dev)
}

/// Apply RoPE to a QSA indexer tensor `[m, n_heads, idx_dim]` at positions `pos4` (`[4 * m]` I32)
/// on CUDA via `ggml_rope_mrope_in_place`, or on CPU via `build_layer_rope_table_with_layout`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_qsa_rope_in_place(
    ctx: &StepCtx,
    x: &mut Tensor,
    pos4: &Tensor,
    host_positions: Option<&[i64]>,
    cfg: &QwenLmConfig,
    idx_dim: usize,
    n_heads: usize,
    idx_rotary_dim: usize,
    rope_theta: f64,
) -> Result<()> {
    let m = x.dim(0)?;
    if idx_rotary_dim < 2 || m == 0 {
        return Ok(());
    }
    if ctx.engine().is_cuda() {
        let mode = match cfg.mrope_layout {
            MropeLayout::Interleaved => GgmlRopeMode::IMRope,
            MropeLayout::Contiguous => GgmlRopeMode::MRope,
            MropeLayout::None => {
                if cfg.rope_is_neox {
                    GgmlRopeMode::Neox
                } else {
                    GgmlRopeMode::Normal
                }
            }
        };
        let mut params = GgmlRopeParams::contiguous(
            mode,
            idx_dim,
            n_heads,
            m,
            1,
            idx_rotary_dim,
            cfg.max_position_embeddings,
            rope_theta as f32,
        );
        params.sections = [
            cfg.mrope_section[0] as i32,
            cfg.mrope_section[1] as i32,
            cfg.mrope_section[2] as i32,
            0,
        ];
        params.inplace = true;
        return ggml_rope_mrope_in_place(ctx, x, pos4, None, &params);
    }
    let pos_i64: Vec<i64> = if let Some(hp) = host_positions {
        hp.to_vec()
    } else {
        let raw = ctx.to_host_bytes(pos4)?;
        (0..m)
            .map(|i| {
                let b = &raw[i * 4..i * 4 + 4];
                i64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            })
            .collect()
    };
    let pos3 = [pos_i64.clone(), pos_i64.clone(), pos_i64];
    let layout = if cfg.rope_is_neox {
        RopeLayout::SplitHalf
    } else {
        RopeLayout::Interleaved
    };
    let rope = build_layer_rope_table_with_layout(
        ctx,
        m,
        idx_dim,
        idx_rotary_dim,
        rope_theta,
        false,
        cfg.mrope_layout,
        cfg.mrope_section,
        Some(&pos3),
        layout,
    )?;
    let mut x_4d = x.view([1, m, n_heads, idx_dim])?;
    rope.apply_in_place(ctx, &mut x_4d, None)
}
/// Add DeepStack residual `ds_feat` (`[K, hidden]`) into `h` ONLY at `image_pad_indices`.
pub(crate) fn inject_deepstack_in_place(
    ctx: &StepCtx, h: &mut Tensor, image_pad_indices: &[usize], ds_feat: &Tensor,
) -> Result<()> {
    if image_pad_indices.is_empty() { return Ok(()); }
    let (seq_len, hidden) = (h.dim(1)?, h.dim(2)?);
    if ds_feat.dim(0)? != image_pad_indices.len() || ds_feat.dim(1)? != hidden {
        return Err(Error::Config(format!(
            "DeepStack shape {:?} != [{}, {hidden}]", ds_feat.shape(), image_pad_indices.len()
        )));
    }
    ctx.scope(|s| {
        let ds_cast = if ds_feat.dtype() == h.dtype() { ds_feat.clone() } else { to_dtype(s, ds_feat, h.dtype())? };
        let mut delta = s.alloc([seq_len, hidden], h.dtype())?;
        let zero = Tensor::from_host_bytes(vec![0u8; seq_len * hidden * h.dtype().byte_size()], [seq_len, hidden], h.dtype())?;
        copy_into(s, &zero, &mut delta)?;
        scatter_rows_in_place(s, &mut delta, image_pad_indices, &ds_cast)?;
        add_in_place(s, h, &delta.view([1, seq_len, hidden])?)
    })
}

/// Next autoregressive RoPE position after a prefill chunk (`start + max(t,h,w) + 1` for 3D M-RoPE,
/// or `start + seq_len` for 1D RoPE).
pub(crate) fn next_rope_pos_after_prefill(
    seq_len: usize, start_rope_pos: usize, vision: Option<&VisionPrefillInjection>,
) -> Result<usize> {
    let Some(pos3) = vision.and_then(|v| v.mrope_positions.as_ref()) else {
        return Ok(start_rope_pos.saturating_add(seq_len));
    };
    if pos3.iter().any(|a| a.len() != seq_len) {
        return Err(Error::Config(format!("VisionPrefillInjection mrope_positions len != {seq_len}")));
    }
    let max_pos = pos3.iter().flatten().copied().max().unwrap_or(-1);
    Ok(start_rope_pos.saturating_add((max_pos + 1).max(0) as usize))
}

fn forward_dense_mlp(
    ctx: &StepCtx,
    layer_idx: usize,
    mlp: &DenseMlpLayer,
    x: &Tensor,
    seq_len: usize,
    hidden: usize,
    lora: Option<&LlmLoraSet>,
) -> Result<Tensor> {
    let x_2d = x.view([seq_len, hidden])?;
    let mut gate = linear_forward_match_weight_dtype(ctx, &mlp.gate_proj, &x_2d)?;
    apply_layer_lora(ctx, lora, layer_idx, "ffn_gate", &x_2d, &mut gate)?;
    let mut up = linear_forward_match_weight_dtype(ctx, &mlp.up_proj, &x_2d)?;
    apply_layer_lora(ctx, lora, layer_idx, "ffn_up", &x_2d, &mut up)?;
    let act = if mlp.use_geglu {
        let g = gelu_tanh(ctx, &gate)?;
        mul(ctx, &g, &up)?
    } else {
        swiglu_split(ctx, &gate, &up)?
    };
    let mut out_2d = linear_forward_match_weight_dtype(ctx, &mlp.down_proj, &act)?;
    apply_layer_lora(ctx, lora, layer_idx, "ffn_down", &act, &mut out_2d)?;
    out_2d.view([1, seq_len, hidden])
}

fn forward_moe_mlp(
    ctx: &StepCtx,
    moe: &MoeMlpLayer,
    x: &Tensor,
    seq_len: usize,
    hidden: usize,
) -> Result<Tensor> {
    let x_2d = x.view([seq_len, hidden])?;
    let routing = moe_route_topk(ctx, &x_2d, &moe.router_weight, moe.top_k)?;
    let total_assignments = routing.sorted_token_indices.len();
    let gathered = moe_gather_rows(ctx, &x_2d, &routing.sorted_token_indices)?;
    let expert_outputs = ctx.alloc([total_assignments, hidden], x.dtype())?;

    for e in routing.active_experts() {
        let count = routing.counts[e];
        let offset = routing.offsets[e];
        let slice_in = contiguous(ctx, &gathered.narrow(0, offset, count)?)?;
        let exp = &moe.experts[e];
        let gate = linear_forward_match_weight_dtype(ctx, &exp.gate_proj, &slice_in)?;
        let up = linear_forward_match_weight_dtype(ctx, &exp.up_proj, &slice_in)?;
        let act = swiglu_split(ctx, &gate, &up)?;
        let exp_out = linear_forward_match_weight_dtype(ctx, &exp.down_proj, &act)?;
        let mut dst_slice = expert_outputs.narrow(0, offset, count)?;
        copy_into(ctx, &exp_out, &mut dst_slice)?;
    }

    let mut combined = moe_combine_scatter_add(ctx, &expert_outputs, &routing)?;
    if let Some(ref shared) = moe.shared_expert {
        let shared_out = forward_dense_mlp(ctx, 0, shared, x, seq_len, hidden, None)?.view([seq_len, hidden])?;
        if let Some(ref gate_lin) = moe.shared_expert_gate {
            let gate_logits = linear_forward_match_weight_dtype(ctx, gate_lin, &x_2d)?;
            let gate_f32 = ctx.to_host_f32(&gate_logits)?;
            let mut sh_vals = ctx.to_host_f32(&shared_out)?;
            for t in 0..seq_len {
                let s = 1.0_f32 / (1.0_f32 + (-gate_f32[t]).exp());
                for c in 0..hidden {
                    sh_vals[t * hidden + c] *= s;
                }
            }
            let gated_t = to_dtype(ctx, &ctx.from_host_f32(&sh_vals, [seq_len, hidden])?, combined.dtype())?;
            add_in_place(ctx, &mut combined, &gated_t)?;
        } else {
            add_in_place(ctx, &mut combined, &shared_out)?;
        }
    }
    combined.view([1, seq_len, hidden])
}

/// Build an additive causal sliding-window bias `[seq_len, seq_len]` masking keys strictly older
/// than `window` steps (`-1e9` outside the causal window).
pub(crate) fn build_sliding_window_bias(
    ctx: &StepCtx,
    seq_len: usize,
    window: usize,
) -> Result<Tensor> {
    let mut vals = vec![0.0_f32; seq_len * seq_len];
    let w = window.max(1);
    for i in 0..seq_len {
        let min_j = i.saturating_sub(w - 1);
        for j in 0..min_j {
            vals[i * seq_len + j] = -1e9_f32;
        }
    }
    ctx.from_host_f32(&vals, [seq_len, seq_len])
}

/// Mistral-3 Llama-4 style log-position query temperature scale.
#[inline]
pub fn mistral_attention_temp_scale(pos: usize, beta: f32, floor_scale: f32) -> f32 {
    1.0_f32 + beta * (((pos as f32) / floor_scale.max(1.0)).floor() + 1.0_f32).ln()
}

/// Apply Gemma-4 final logit softcapping (`softcap * tanh(x / softcap)`) in-place on host F32.
#[inline]
pub fn apply_logit_softcapping_host(logits: &mut [f32], softcap: f32) {
    if softcap <= 0.0 { return; }
    let inv = 1.0_f32 / softcap;
    for v in logits { *v = softcap * (*v * inv).tanh(); }
}

/// Graph-safe FP32 logit softcapping via `softcap * (2 * sigmoid(2x / softcap) - 1)`.
pub fn apply_logit_softcapping(ctx: &StepCtx, logits: &mut Tensor, softcap: f32, neg_one: Option<&Tensor>) -> Result<()> {
    if softcap <= 0.0 || logits.numel() == 0 { return Ok(()); }
    let (orig_dtype, numel) = (logits.dtype(), logits.numel());
    ctx.scope(|s| {
        let mut f32_buf = if orig_dtype == DType::F32 { contiguous(s, logits)? } else { to_dtype(s, logits, DType::F32)? };
        scale_in_place(s, &mut f32_buf, 2.0_f32 / softcap)?;
        let mut t = unary(s, &f32_buf, UnaryOp::TwoSigmoid)?;
        let owned;
        let no = match neg_one { Some(n) => n, None => { owned = s.from_host_f32(&[-1.0_f32], [1, 1])?; &owned } };
        broadcast_channel_add_in_place(s, &mut t.view([1, 1, 1, numel])?, no)?;
        scale_in_place(s, &mut t, softcap)?;
        let shaped = t.view(logits.dim_vec())?;
        let out = if orig_dtype == DType::F32 { shaped } else { to_dtype(s, &shaped, orig_dtype)? };
        copy_into(s, &out, logits)
    })
}

/// Apply Mistral3 Llama-4 log-position attention temperature scaling to `q` (`[1, S, H, D]`):
/// `scale(pos) = 1.0 + beta * ln(floor(pos / floor_scale) + 1)`.
fn apply_mistral_temperature_scaling(
    ctx: &StepCtx,
    q: &mut Tensor,
    seq_len: usize,
    beta: f32,
    floor_scale: f32,
) -> Result<()> {
    let shape = q.dim_vec();
    let dtype = q.dtype();
    let mut vals = ctx.to_host_f32(q)?;
    let row_elems = vals.len() / seq_len.max(1);
    for pos in 0..seq_len {
        let scale = mistral_attention_temp_scale(pos, beta, floor_scale);
        let base = pos * row_elems;
        for v in &mut vals[base..base + row_elems] {
            *v *= scale;
        }
    }
    let scaled_f32 = ctx.from_host_f32(&vals, shape)?;
    let scaled = if dtype == DType::F32 {
        scaled_f32
    } else {
        to_dtype(ctx, &scaled_f32, dtype)?
    };
    copy_into(ctx, &scaled, q)
}

/// Faithful Qwen4Exp Per-Layer Embedding (PLE) block (`qwen4exp.cpp:1540-1647`),
/// running BEFORE `hc_attn` on `ple.layer_idx` with concatenated heads, signed-sqrt dot gate,
/// dilated causal Conv1d+SiLU (`dilation = ngram_size`), and `res_hc += gated + conv_out`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_ple_prefill_hc(
    ctx: &StepCtx,
    res_hc: &mut Tensor,
    token_ids: &[u32],
    ple_cfg: &PleConfig,
    ple_table: &WeightTensor,
    ple_scale: f32,
    ple_proj: &PleLayerProjection,
    eps: f32,
    add_one: bool,
    hist_in: Option<&Tensor>,
    hist_out: Option<&mut Tensor>,
) -> Result<()> {
    let seq_len = token_ids.len();
    let hc = res_hc.dim(1)?;
    let hidden = res_hc.dim(2)?;
    let hc_dim = hc * hidden;
    let d_head = ple_cfg.embd_dim;
    let n_heads = ple_cfg.num_heads;
    let concat_dim = n_heads * d_head;
    let orig_dtype = res_hc.dtype();

    // 1. Exact 64-bit prime-multiplier n-gram hash + row gather, CONCATENATED across heads into `[T, n_heads * d_head]`.
    let window = PleTokenWindow::from_ple_config(ple_cfg);
    let per_tok_rows = window.hash_candidates(token_ids);
    let flat_ids: Vec<u32> = per_tok_rows
        .iter()
        .flat_map(|rows| rows.iter().map(|&r| r as u32))
        .collect();
    let mut emb_raw = embedding_lookup(ctx, ple_table, &flat_ids)?;
    if (ple_scale - 1.0_f32).abs() > 1e-7 {
        scale_in_place(ctx, &mut emb_raw, ple_scale)?;
    }
    let emb_f32 = to_dtype(ctx, &emb_raw.view([seq_len, concat_dim])?, DType::F32)?;

    // 2. Project key `[T, hc*d]` & value `[T, d]`, grouped RMSNorm on key & query (`res_hc`).
    let key_raw = linear_forward_match_weight_dtype(ctx, &ple_proj.key_proj, &emb_f32)?;
    let value = linear_forward_match_weight_dtype(ctx, &ple_proj.value_proj, &emb_f32)?;
    let mut key = ctx.alloc([seq_len, hc, hidden], DType::F32)?;
    ggml_grouped_rms_norm_q8_1_into(
        ctx,
        &key_raw.view([seq_len, hc, hidden])?,
        Some(ple_proj.norm_key.as_tensor()),
        eps,
        add_one,
        None,
        Some(&mut key),
    )?;
    let x_f32 = if orig_dtype == DType::F32 {
        res_hc.clone()
    } else {
        to_dtype(ctx, res_hc, DType::F32)?
    };
    let mut query = ctx.alloc([seq_len, hc, hidden], DType::F32)?;
    ggml_grouped_rms_norm_q8_1_into(
        ctx,
        &x_f32,
        Some(ple_proj.norm_query.as_tensor()),
        eps,
        add_one,
        None,
        Some(&mut query),
    )?;

    // 3. Signed-sqrt per-stream dot gate broadcast onto `value`.
    let mut gated = ctx.alloc([seq_len, hc, hidden], DType::F32)?;
    ple_gate_value_f32(ctx, &key, &query, &value, &mut gated)?;

    // 4. Grouped RMSNorm + dilated causal depthwise Conv1d + SiLU (`dilation = ngram_size`).
    let mut normed = ctx.alloc([seq_len, hc, hidden], DType::F32)?;
    ggml_grouped_rms_norm_q8_1_into(
        ctx,
        &gated,
        Some(ple_proj.norm_conv.as_tensor()),
        eps,
        add_one,
        None,
        Some(&mut normed),
    )?;
    let conv_w_f32 = to_dtype(ctx, ple_proj.conv_weight.as_tensor(), DType::F32)?;
    let mut conv_out = ctx.alloc([seq_len, hc_dim], DType::F32)?;
    dilated_causal_conv1d_silu_f32(
        ctx,
        &normed.view([seq_len, hc_dim])?,
        &conv_w_f32,
        hist_in,
        &mut conv_out,
        hist_out,
        ple_cfg.conv_kernel_size,
        ple_cfg.ngram_size,
    )?;

    // 5. Residual update: `res_hc += gated + conv_out`.
    add_in_place(ctx, &mut gated, &conv_out.view([seq_len, hc, hidden])?)?;
    let delta = if orig_dtype == DType::F32 {
        gated
    } else {
        to_dtype(ctx, &gated, orig_dtype)?
    };
    add_in_place(ctx, res_hc, &delta)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use strassen::{QuantLane, SmArch, engine::Engine};
    use super::*;

    fn run_layer(ctx: &StepCtx, m: &QwenLmModel, idx: usize, ids: &[u32]) -> Vec<f32> {
        let mut h = m.embed_tokens_forward(ctx, ids).unwrap();
        let mut sk = vec![None; m.layers.len()];
        m.forward_layer_prefill(ctx, &m.layers[idx], &mut h, ids, None, &mut sk).unwrap();
        ctx.to_host_f32(&h).unwrap()
    }

    #[test]
    fn gemma4_v_norm_k_eq_v_layer_scalar_softcap_and_mistral3_parity() {
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 1 << 22).unwrap();
        let ids = [1u32, 3, 5, 7];

        // 1. final_logit_softcapping: 30.0 * tanh(x / 30.0).
        let raw = vec![-120.0_f32, -30.0, -5.0, 0.0, 15.0, 30.0, 200.0];
        let mut host = raw.clone();
        apply_logit_softcapping_host(&mut host, 30.0);
        let mut t = ctx.from_host_f32(&raw, [1, raw.len()]).unwrap();
        apply_logit_softcapping(&ctx, &mut t, 30.0, None).unwrap();
        for ((&x, &h), g) in raw.iter().zip(&host).zip(ctx.to_host_f32(&t).unwrap()) {
            let exp = 30.0_f32 * (x / 30.0_f32).tanh();
            assert!((h - exp).abs() < 1e-6 && (g - exp).abs() < 1e-5);
        }

        // 2. v_norm + layer_scalar.
        let cfg_vn = QwenLmConfig::tiny_for_arch(QwenArch::Gemma4);
        let mut cfg_no = cfg_vn.clone();
        cfg_no.use_v_norm = false;
        let m_vn = QwenLmModel::load(cfg_vn, &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 11)).unwrap();
        let m_no = QwenLmModel::load(cfg_no, &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 11)).unwrap();
        let (v_vn, v_no) = (run_layer(&ctx, &m_vn, 0, &ids), run_layer(&ctx, &m_no, 0, &ids));
        assert_ne!(v_vn, v_no);
        let mut m_sc = m_vn.clone();
        m_sc.layers[0].layer_scalar = Some(0.25);
        for (a, b) in v_vn.iter().zip(run_layer(&ctx, &m_sc, 0, &ids)) {
            assert!((a * 0.25 - b).abs() < 1e-2);
        }

        // 3. k_eq_v omits v_proj on global layer 1 and matches explicit v_proj = k_proj bit-for-bit.
        let mut cfg_kev = QwenLmConfig::tiny_for_arch(QwenArch::Gemma4);
        cfg_kev.attention_k_eq_v = true;
        let m_kev = QwenLmModel::load(cfg_kev, &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 17)).unwrap();
        let mut m_exp = m_kev.clone();
        if let DecoderAttention::Full(ref f0) = m_kev.layers[0].attention { assert!(!f0.k_eq_v && f0.v_proj.is_some()); }
        if let DecoderAttention::Full(ref mut f1) = m_exp.layers[1].attention {
            assert!(f1.k_eq_v && f1.v_proj.is_none());
            f1.v_proj = f1.k_proj.clone();
            f1.k_eq_v = false;
        }
        assert_eq!(run_layer(&ctx, &m_kev, 1, &ids), run_layer(&ctx, &m_exp, 1, &ids));

        // 4. Mistral-3 attention_temperature_beta + HF NeoX vs GGUF Norm RoPE.
        assert!((mistral_attention_temp_scale(729, 0.1, 730.0) - 1.0).abs() < 1e-7);
        assert!((mistral_attention_temp_scale(730, 0.1, 730.0) - (1.0 + 0.1 * 2.0_f32.ln())).abs() < 1e-6);
        let cfg_neox = QwenLmConfig::tiny_for_arch(QwenArch::Mistral3);
        let mut cfg_norm = cfg_neox.clone();
        cfg_norm.rope_is_neox = false;
        let m_neox = QwenLmModel::load(cfg_neox, &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 23)).unwrap();
        let m_norm = QwenLmModel::load(cfg_norm, &WeightLoader::synthetic_on(engine, QuantLane::Bf16, 23)).unwrap();
        assert_ne!(run_layer(&ctx, &m_neox, 0, &[2, 4, 6, 8, 10]), run_layer(&ctx, &m_norm, 0, &[2, 4, 6, 8, 10]));
    }
}
