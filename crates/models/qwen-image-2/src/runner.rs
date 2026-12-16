//! Strassen v1 Qwen-Image 2.1 (`QwenImage21Transformer2DModel`) model weights, 32-block MMDiT
//! forward pass, `strassen::model::Pipeline`, and unified CPU/CUDA benchmark runner.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use strassen::adapter::{AttentionPolicy, LoraSet, QuantPolicy};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::QuantLane;
use strassen::model::{GenerateOutput, GenerateRequest, Pipeline, RunCallbacks, TaskKind};
use strassen::nn::{
    AttnSpec, Attention, GateMode, KvCacheOp, LayerNorm, Linear, RMSNorm, RopeLayout, RopeTable,
    cat, copy_into, euler_step_in_place, gate_residual_in_place_with_mode, gelu_tanh, silu,
    to_dtype,
};
use strassen::internal::ops::{AttnBackend, BenchWeightLane};
use strassen::scheduler::f32_to_bf16_bits;
use strassen::internal::tensor::{LatentStats, summarize_bf16_latent};
use strassen::graph::{StepGraph, geometry_hash};
use strassen::tensor::{DType, Tensor};
use strassen::weights::{PinnedModule, StreamedBlocks, WeightLoader};

use crate::keep::{KeepUnchangedConfig, Kept, SourceImage, keep_unchanged_with_config};
use crate::pdd::{
    BoundPddOutputHeads, PddOutputHeads, Qwen2AdapterStack, pdd_euler_step_f32_in_place,
};
use crate::vae::{
    DecodedImage, QwenImage21Vae, RowStripConfig, postprocess_decoded_nchw_f32,
    preprocess_rgba8_to_nchw_f32,
};
use crate::{
    PrefixKvCacheSpec, PrefixKvPlacement, PrefixScatterRun, PrefixSegment, QWEN2_FUN_ACC_SIGMAS,
    QWEN2_SIZE_MULTIPLE, QWEN2_VAE_SCALE_FACTOR, QwenImage2Config, QwenImage2Error,
    QwenImage2Model, QwenImage2SchedulerConfig, Result, blend_img2img_start_bf16,
    block_causal_sdpa_segment_bf16, build_joint_layout, build_qwen2_schedule,
    qwen2_model_timestep, timestep_sinusoidal_bf16, truncate_img2img_schedule,
};

// ============================================================================
// Declarative v1 Model Weights & 32-Block MMDiT Forward Pass
// ============================================================================

/// Pinned shared embedders, modulation projections, and output head (9 tensors).
#[derive(Debug, Clone)]
pub struct QwenImage2Pinned {
    pub img_in: Linear,
    pub modulation: Linear,
    pub t_linear_1: Linear,
    pub t_linear_2: Linear,
    pub txt_in_layer: Linear,
    pub txt_out_layer: Linear,
    pub txt_norm: RMSNorm,
    pub norm_out_linear: Linear,
    pub proj_out: Linear,
}

/// One uniform `QwenImage21TransformerBlock` (9 tensors: Q/K/V/O, Q/K norms, SwiGLU MLP).
#[derive(Debug, Clone)]
pub struct QwenImage2Block {
    pub norm_k: RMSNorm,
    pub norm_q: RMSNorm,
    pub to_k: Linear,
    pub to_out: Linear,
    pub to_q: Linear,
    pub to_v: Linear,
    pub gate_layer: Linear,
    pub mlp_out: Linear,
    pub mlp_proj: Linear,
    pub attn: Attention,
    pub hidden_dim: usize,
    pub eps: f32,
}

/// Complete declarative Qwen-Image 2.1 weights (`1` pinned group + `N` streamed blocks).
pub struct QwenImage2Weights {
    pub config: QwenImage2Config,
    pub pinned: PinnedModule<QwenImage2Pinned>,
    pub blocks: StreamedBlocks<QwenImage2Block>,
}

impl QwenImage2Weights {
    /// Load (or dry-run manifest) all 297 Qwen-Image 2.1 tensors via [`WeightLoader`].
    pub fn load(cfg: &QwenImage2Config, loader: &WeightLoader) -> strassen::Result<Self> {
        let d = cfg.hidden_dim() as usize;
        let ff = cfg.mlp_hidden_dim() as usize;
        let heads = cfg.num_attention_heads as usize;
        let hd = cfg.attention_head_dim as usize;
        let in_c = cfg.packed_in_channels() as usize;
        let out_c = cfg.packed_out_channels() as usize;
        let ctx_c = cfg.context_in_dim as usize;
        let t_c = cfg.timestep_embed_dim as usize;
        let eps = cfg.eps;

        let pinned = loader.pinned_group("pinned_shared", |g| {
            let te = g.pp("time_text_embed.timestep_embedder");
            let txt = g.pp("txt_in");
            Ok(QwenImage2Pinned {
                img_in: g.linear_no_quant("img_in", in_c, d)?,
                modulation: g.pp("modulation").linear_no_quant("1", d, 4 * d)?,
                t_linear_1: te.linear_no_quant("linear_1", t_c, d)?,
                t_linear_2: te.linear_no_quant("linear_2", d, d)?,
                txt_in_layer: txt.linear_no_quant("in_layer", ctx_c, d)?,
                txt_out_layer: txt.linear_no_quant("out_layer", d, d)?,
                txt_norm: txt.rms_norm_zero_center("text_norm", ctx_c, eps)?,
                norm_out_linear: g.pp("norm_out").linear_no_quant("linear", d, d)?,
                proj_out: g.linear_no_quant("proj_out", d, out_c)?,
            })
        })?;

        let blocks = loader.streamed_blocks(
            cfg.num_layers,
            |i| format!("transformer_blocks.{i}"),
            |i, g| {
                let b = g.pp(format!("transformer_blocks.{i}"));
                let attn = b.pp("attn");
                let mlp = b.pp("img_mlp");
                Ok(QwenImage2Block {
                    norm_k: attn.rms_norm("norm_k", hd, eps)?,
                    norm_q: attn.rms_norm("norm_q", hd, eps)?,
                    to_k: attn.linear("to_k", d, d)?,
                    to_out: attn.pp("to_out").linear("0", d, d)?,
                    to_q: attn.linear("to_q", d, d)?,
                    to_v: attn.linear("to_v", d, d)?,
                    gate_layer: mlp.linear("gate_layer", d, ff)?,
                    mlp_out: mlp.linear("out", ff, d)?,
                    mlp_proj: mlp.linear("proj", d, ff)?,
                    attn: Attention::new(heads, hd),
                    hidden_dim: d,
                    eps,
                })
            },
        )?;

        Ok(Self {
            config: cfg.clone(),
            pinned,
            blocks,
        })
    }
}

/// Per-step target/prefix modulation vectors (`[D]` each).
struct StepModulation {
    scale1_t: Tensor,
    gate1_t: Tensor,
    scale2_t: Tensor,
    gate2_t: Tensor,
    scale1_p: Tensor,
    gate1_p: Tensor,
    scale2_p: Tensor,
    gate2_p: Tensor,
    norm_out_scale: Tensor,
}

impl QwenImage2Block {
    /// Compute exact block-causal prefix attention over `prefix_segments`:
    /// - Reference image segments (`!seg.is_text`) attend **bidirectionally** to `0..seg.end`
    ///   (running natively via `self.attn.forward` on GPU/CPU whenever `key_valid` is `None`).
    /// - Text segments (`seg.is_text`) attend **causally** (`pos -> 0..=pos`).
    /// - When `key_valid` is `Some`, masked-out padded text keys receive `-inf` attention logit.
    #[allow(clippy::too_many_arguments)]
    fn forward_prefix_segments(
        &self,
        s: &StepCtx,
        idx: usize,
        step_idx: usize,
        total_steps: usize,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        prefix_segments: &[PrefixSegment],
        key_valid: Option<&[bool]>,
    ) -> strassen::Result<Tensor> {
        let p_len = prefix_segments.last().map_or(0, |seg| seg.end);
        let native_causal_avail = !s.engine().is_cuda() || s.engine().has_cudnn_sdpa_causal();
        let mut host_qkv: Option<(Vec<u8>, Vec<u8>, Vec<u8>)> = None;

        let mut seg_outs = Vec::with_capacity(prefix_segments.len());
        for &seg in prefix_segments {
            let seg_len = seg.end - seg.start;
            if seg_len == 0 {
                continue;
            }
            let out_seg = if key_valid.is_none() && !seg.is_text {
                // Bidirectional reference-image segment over `0..seg.end` (100% GPU-native on CUDA & CPU!).
                let q_seg = q.narrow(1, seg.start, seg_len)?;
                let k_seg = k.narrow(1, 0, seg.end)?;
                let v_seg = v.narrow(1, 0, seg.end)?;
                self.attn.forward(
                    s,
                    &q_seg,
                    &k_seg,
                    &v_seg,
                    AttnSpec::new()
                        .with_layer(idx)
                        .with_step(step_idx)
                        .with_total_steps(total_steps),
                )?
            } else if key_valid.is_none() && seg.is_text && native_causal_avail {
                // Bottom-right causal text segment over `0..seg.end` (handles both `seg.start == 0`
                // and offset `seg.start > 0` natively on cuDNN 9 GPU & CPU without host D2H!).
                let q_seg = q.narrow(1, seg.start, seg_len)?;
                let k_seg = k.narrow(1, 0, seg.end)?;
                let v_seg = v.narrow(1, 0, seg.end)?;
                match self.attn.forward(
                    s,
                    &q_seg,
                    &k_seg,
                    &v_seg,
                    AttnSpec::new()
                        .with_layer(idx)
                        .with_step(step_idx)
                        .with_total_steps(total_steps)
                        .with_causal(true),
                ) {
                    Ok(t) => t,
                    Err(strassen::Error::Unsupported(_)) => {
                        if host_qkv.is_none() {
                            let q_p = q.narrow(1, 0, p_len)?;
                            let k_p = k.narrow(1, 0, p_len)?;
                            let v_p = v.narrow(1, 0, p_len)?;
                            host_qkv = Some((
                                q_p.contiguous(s)?.to_host_bytes(s)?,
                                k_p.contiguous(s)?.to_host_bytes(s)?,
                                v_p.contiguous(s)?.to_host_bytes(s)?,
                            ));
                        }
                        let (q_b, k_b, v_b) = host_qkv.as_ref().expect("host_qkv initialized");
                        let out_b = block_causal_sdpa_segment_bf16(
                            q_b,
                            k_b,
                            v_b,
                            seg.start,
                            seg.end,
                            seg.end,
                            self.attn.heads,
                            self.attn.head_dim,
                            seg.is_text,
                            key_valid,
                        );
                        s.from_host_bf16(&out_b, [1, seg_len, self.attn.heads, self.attn.head_dim])?
                    }
                    Err(err) => return Err(err),
                }
            } else {
                // Older CUDA sidecar without causal cuDNN SDPA, or padded-prompt `key_valid`.
                if host_qkv.is_none() {
                    let q_p = q.narrow(1, 0, p_len)?;
                    let k_p = k.narrow(1, 0, p_len)?;
                    let v_p = v.narrow(1, 0, p_len)?;
                    host_qkv = Some((
                        q_p.contiguous(s)?.to_host_bytes(s)?,
                        k_p.contiguous(s)?.to_host_bytes(s)?,
                        v_p.contiguous(s)?.to_host_bytes(s)?,
                    ));
                }
                let (q_b, k_b, v_b) = host_qkv.as_ref().expect("host_qkv initialized");
                let out_b = block_causal_sdpa_segment_bf16(
                    q_b,
                    k_b,
                    v_b,
                    seg.start,
                    seg.end,
                    seg.end,
                    self.attn.heads,
                    self.attn.head_dim,
                    seg.is_text,
                    key_valid,
                );
                s.from_host_bf16(&out_b, [1, seg_len, self.attn.heads, self.attn.head_dim])?
            };
            seg_outs.push(out_seg);
        }

        if seg_outs.len() == 1 {
            Ok(seg_outs.pop().expect("single segment"))
        } else {
            let refs: Vec<&Tensor> = seg_outs.iter().collect();
            cat(s, &refs, 1)
        }
    }

    /// Step-0 joint `[prefix; target]` block forward pass with block-causal prefix attention and
    /// prefix K/V cache extraction.
    #[allow(clippy::too_many_arguments)]
    fn forward_extract(
        &self,
        ctx: &StepCtx,
        idx: usize,
        total_steps: usize,
        h_prefix: &mut Tensor,
        h_target: &mut Tensor,
        m: &StepModulation,
        rope_full: &RopeTable,
        prefix_segments: &[PrefixSegment],
        k_cache_out: &mut Tensor,
        v_cache_out: &mut Tensor,
    ) -> strassen::Result<()> {
        let p_len = h_prefix.dim(0)?;
        let t_len = h_target.dim(0)?;
        let s_total = p_len + t_len;
        let ln = LayerNorm::no_affine(self.hidden_dim, self.eps);

        ctx.scope(|s| {
            let n_p = ln.forward_adaln_opt(s, h_prefix, None, &m.scale1_p)?;
            let n_t = ln.forward_adaln_opt(s, h_target, None, &m.scale1_t)?;
            let n_all = cat(s, &[&n_p, &n_t], 0)?;

            let prep_qkv =
                Linear::prepare_int8_input(s, &n_all, &[&self.to_q, &self.to_k, &self.to_v])?;
            let mut q = self
                .to_q
                .forward_prepared(s, &prep_qkv)?
                .view([1, s_total, self.attn.heads, self.attn.head_dim])?;
            let mut k = self
                .to_k
                .forward_prepared(s, &prep_qkv)?
                .view([1, s_total, self.attn.heads, self.attn.head_dim])?;
            let v = self
                .to_v
                .forward_prepared(s, &prep_qkv)?
                .view([1, s_total, self.attn.heads, self.attn.head_dim])?;
            rope_full.apply_qk_in_place(s, &mut q, &mut k, Some(&self.norm_q), Some(&self.norm_k))?;

            // Extract full prefix K/V once on device (zero host copy when GpuResident).
            let k_p = k.narrow(1, 0, p_len)?;
            let v_p = v.narrow(1, 0, p_len)?;
            copy_into(s, &k_p, k_cache_out)?;
            copy_into(s, &v_p, v_cache_out)?;

            // Block-causal prefix attention (text segments causal, ref image segments bidirectional).
            let attn_p = self.forward_prefix_segments(
                s,
                idx,
                0,
                total_steps,
                &q,
                &k,
                &v,
                prefix_segments,
                None,
            )?;

            // Target attends bidirectionally to full `[prefix; target]` sequence.
            let q_t = q.narrow(1, p_len, t_len)?;
            let attn_t = self.attn.forward(
                s,
                &q_t,
                &k,
                &v,
                AttnSpec::new()
                    .with_layer(idx)
                    .with_step(0)
                    .with_total_steps(total_steps),
            )?;
            let attn_all = cat(s, &[&attn_p, &attn_t], 1)?.view([s_total, self.hidden_dim])?;
            let proj = self.to_out.forward(s, &attn_all)?;

            gate_residual_in_place_with_mode(
                s,
                h_prefix,
                &proj.narrow(0, 0, p_len)?,
                Some(&m.gate1_p),
                GateMode::Tanh,
            )?;
            gate_residual_in_place_with_mode(
                s,
                h_target,
                &proj.narrow(0, p_len, t_len)?,
                Some(&m.gate1_t),
                GateMode::Tanh,
            )?;

            // SwiGLU MLP branch (separate gate_layer & proj -> zero-copy swiglu_split).
            let m_p = ln.forward_adaln_opt(s, h_prefix, None, &m.scale2_p)?;
            let m_t = ln.forward_adaln_opt(s, h_target, None, &m.scale2_t)?;
            let m_all = cat(s, &[&m_p, &m_t], 0)?;
            let prep_mlp =
                Linear::prepare_int8_input(s, &m_all, &[&self.gate_layer, &self.mlp_proj])?;
            let gate = self.gate_layer.forward_prepared(s, &prep_mlp)?;
            let up = self.mlp_proj.forward_prepared(s, &prep_mlp)?;
            let mlp = self.mlp_out.forward_swiglu_split(s, &gate, &up)?;

            gate_residual_in_place_with_mode(
                s,
                h_prefix,
                &mlp.narrow(0, 0, p_len)?,
                Some(&m.gate2_p),
                GateMode::Tanh,
            )?;
            gate_residual_in_place_with_mode(
                s,
                h_target,
                &mlp.narrow(0, p_len, t_len)?,
                Some(&m.gate2_t),
                GateMode::Tanh,
            )
        })
    }

    /// Full joint `[prefix; target]` pass with `key_valid` padding mask (padded-prompt fallback,
    /// executed every step with NO prefix KV-cache, matching `_prepared.py::Transformer::_joint`).
    #[allow(clippy::too_many_arguments)]
    fn forward_joint(
        &self,
        ctx: &StepCtx,
        idx: usize,
        step_idx: usize,
        total_steps: usize,
        h_prefix: &mut Tensor,
        h_target: &mut Tensor,
        m: &StepModulation,
        rope_full: &RopeTable,
        prefix_segments: &[PrefixSegment],
        key_valid: &[bool],
    ) -> strassen::Result<()> {
        let p_len = h_prefix.dim(0)?;
        let t_len = h_target.dim(0)?;
        let s_total = p_len + t_len;
        let ln = LayerNorm::no_affine(self.hidden_dim, self.eps);

        ctx.scope(|s| {
            let n_p = ln.forward_adaln_opt(s, h_prefix, None, &m.scale1_p)?;
            let n_t = ln.forward_adaln_opt(s, h_target, None, &m.scale1_t)?;
            let n_all = cat(s, &[&n_p, &n_t], 0)?;

            let prep_qkv =
                Linear::prepare_int8_input(s, &n_all, &[&self.to_q, &self.to_k, &self.to_v])?;
            let mut q = self
                .to_q
                .forward_prepared(s, &prep_qkv)?
                .view([1, s_total, self.attn.heads, self.attn.head_dim])?;
            let mut k = self
                .to_k
                .forward_prepared(s, &prep_qkv)?
                .view([1, s_total, self.attn.heads, self.attn.head_dim])?;
            let v = self
                .to_v
                .forward_prepared(s, &prep_qkv)?
                .view([1, s_total, self.attn.heads, self.attn.head_dim])?;
            rope_full.apply_qk_in_place(s, &mut q, &mut k, Some(&self.norm_q), Some(&self.norm_k))?;

            let attn_p = self.forward_prefix_segments(
                s,
                idx,
                step_idx,
                total_steps,
                &q,
                &k,
                &v,
                prefix_segments,
                Some(key_valid),
            )?;

            let q_b = q.contiguous(s)?.to_host_bytes(s)?;
            let k_b = k.contiguous(s)?.to_host_bytes(s)?;
            let v_b = v.contiguous(s)?.to_host_bytes(s)?;
            let attn_t_bytes = block_causal_sdpa_segment_bf16(
                &q_b,
                &k_b,
                &v_b,
                p_len,
                s_total,
                s_total,
                self.attn.heads,
                self.attn.head_dim,
                false,
                Some(key_valid),
            );
            let attn_t =
                s.from_host_bf16(&attn_t_bytes, [1, t_len, self.attn.heads, self.attn.head_dim])?;

            let attn_all = cat(s, &[&attn_p, &attn_t], 1)?.view([s_total, self.hidden_dim])?;
            let proj = self.to_out.forward(s, &attn_all)?;

            gate_residual_in_place_with_mode(
                s,
                h_prefix,
                &proj.narrow(0, 0, p_len)?,
                Some(&m.gate1_p),
                GateMode::Tanh,
            )?;
            gate_residual_in_place_with_mode(
                s,
                h_target,
                &proj.narrow(0, p_len, t_len)?,
                Some(&m.gate1_t),
                GateMode::Tanh,
            )?;

            let m_p = ln.forward_adaln_opt(s, h_prefix, None, &m.scale2_p)?;
            let m_t = ln.forward_adaln_opt(s, h_target, None, &m.scale2_t)?;
            let m_all = cat(s, &[&m_p, &m_t], 0)?;
            let prep_mlp =
                Linear::prepare_int8_input(s, &m_all, &[&self.gate_layer, &self.mlp_proj])?;
            let gate = self.gate_layer.forward_prepared(s, &prep_mlp)?;
            let up = self.mlp_proj.forward_prepared(s, &prep_mlp)?;
            let mlp = self.mlp_out.forward_swiglu_split(s, &gate, &up)?;

            gate_residual_in_place_with_mode(
                s,
                h_prefix,
                &mlp.narrow(0, 0, p_len)?,
                Some(&m.gate2_p),
                GateMode::Tanh,
            )?;
            gate_residual_in_place_with_mode(
                s,
                h_target,
                &mlp.narrow(0, p_len, t_len)?,
                Some(&m.gate2_t),
                GateMode::Tanh,
            )
        })
    }

    /// Cached Steps `1..N-1` target-only block forward pass (100% `StepGraph` capturable).
    #[allow(clippy::too_many_arguments)]
    fn forward_cached(
        &self,
        ctx: &StepCtx,
        idx: usize,
        step_idx: usize,
        total_steps: usize,
        h_target: &mut Tensor,
        m: &StepModulation,
        rope_target: &RopeTable,
        k_prefix: &Tensor,
        v_prefix: &Tensor,
    ) -> strassen::Result<()> {
        let t_len = h_target.dim(0)?;
        let ln = LayerNorm::no_affine(self.hidden_dim, self.eps);

        ctx.scope(|s| {
            let n = ln.forward_adaln_opt(s, h_target, None, &m.scale1_t)?;
            let prep_qkv =
                Linear::prepare_int8_input(s, &n, &[&self.to_q, &self.to_k, &self.to_v])?;
            let mut q = self
                .to_q
                .forward_prepared(s, &prep_qkv)?
                .view([1, t_len, self.attn.heads, self.attn.head_dim])?;
            let mut k = self
                .to_k
                .forward_prepared(s, &prep_qkv)?
                .view([1, t_len, self.attn.heads, self.attn.head_dim])?;
            let v = self
                .to_v
                .forward_prepared(s, &prep_qkv)?
                .view([1, t_len, self.attn.heads, self.attn.head_dim])?;
            rope_target.apply_qk_in_place(
                s,
                &mut q,
                &mut k,
                Some(&self.norm_q),
                Some(&self.norm_k),
            )?;

            let attn_out = self
                .attn
                .forward(
                    s,
                    &q,
                    &k,
                    &v,
                    AttnSpec::new()
                        .with_layer(idx)
                        .with_step(step_idx)
                        .with_total_steps(total_steps)
                        .with_kv_cache(KvCacheOp::StaticPrefix { k_prefix, v_prefix }),
                )?
                .view([t_len, self.hidden_dim])?;
            let proj = self.to_out.forward(s, &attn_out)?;
            gate_residual_in_place_with_mode(s, h_target, &proj, Some(&m.gate1_t), GateMode::Tanh)?;

            let n2 = ln.forward_adaln_opt(s, h_target, None, &m.scale2_t)?;
            let prep_mlp =
                Linear::prepare_int8_input(s, &n2, &[&self.gate_layer, &self.mlp_proj])?;
            let gate = self.gate_layer.forward_prepared(s, &prep_mlp)?;
            let up = self.mlp_proj.forward_prepared(s, &prep_mlp)?;
            let mlp = self.mlp_out.forward_swiglu_split(s, &gate, &up)?;
            gate_residual_in_place_with_mode(s, h_target, &mlp, Some(&m.gate2_t), GateMode::Tanh)
        })
    }
}

// ============================================================================
// Standard `strassen::model::Pipeline` Implementation (`QwenImage2Pipeline`)
// ============================================================================

/// Optional I2I reference-image, padded-prompt, img2img, Fun Acc PDD, and stacked-LoRA options
/// for [`QwenImage2Pipeline::denoise_with_options`].
#[derive(Debug, Clone)]
pub struct Qwen2DenoiseOptions<'a> {
    /// Concatenated reference image latents (`[sum(ref_h * ref_w), in_channels]` BF16).
    pub reference_latents_bf16: Option<&'a [u8]>,
    /// Per-reference latent grids `[(ref_h / 16, ref_w / 16), ...]`.
    pub reference_grids: &'a [(u32, u32)],
    /// Vision-language `image_pad_mask` aligned to `prompt_embeds` (`true` per 2×2 reference slot).
    pub image_pad_mask: Option<&'a [bool]>,
    /// Optional prompt key-validity mask (`true` = real token, `false` = padding). When `Some`,
    /// disables prefix KV-cache and executes the full joint pass every step.
    pub encoder_hidden_states_mask: Option<&'a [bool]>,
    /// Optional clean canvas latents for img2img (`[img_tokens, in_channels]` BF16).
    pub start_latents_bf16: Option<&'a [u8]>,
    /// Img2img denoising strength in `0.0..=1.0` (only used when `start_latents_bf16` is `Some`).
    pub strength: f64,
    /// Optional per-step PDD output heads override (defaults to pipeline's attached `turbo_lora`).
    pub pdd_heads: Option<&'a PddOutputHeads>,
    /// Optional stacked `LoraSet` override (defaults to pipeline's `adapters.compose_lora_set()`).
    pub loras: Option<Arc<LoraSet>>,
    /// Force host-offloaded prefix KV-cache even on high-VRAM GPUs (useful for testing/low-VRAM).
    pub force_host_kv_offload: bool,
    /// Synchronize the compute stream at the end of every denoising step for exact per-step GPU
    /// timing telemetry (used by `bench_qwen2`; production defaults to `false` to avoid per-step
    /// host-device pipeline stalls, syncing once at the end of the denoising loop instead).
    pub sync_per_step: bool,
}

impl Default for Qwen2DenoiseOptions<'_> {
    fn default() -> Self {
        Self {
            reference_latents_bf16: None,
            reference_grids: &[],
            image_pad_mask: None,
            encoder_hidden_states_mask: None,
            start_latents_bf16: None,
            strength: 1.0,
            pdd_heads: None,
            loras: None,
            force_host_kv_offload: false,
            sync_per_step: false,
        }
    }
}

/// Encoded reference image latent grids `[(H/16, W/16), ...]` and concatenated BF16 latent bytes.
pub type EncodedReferences = (Vec<(u32, u32)>, Vec<u8>);

/// Prefix K/V storage strategy (GPU-resident vs 1-layer staging + host RAM offload).
enum PrefixKvStore {
    GpuResident {
        k: Vec<Tensor>,
        v: Vec<Tensor>,
    },
    HostOffloaded {
        k_host: Vec<Vec<u8>>,
        v_host: Vec<Vec<u8>>,
        k_staging: Box<Tensor>,
        v_staging: Box<Tensor>,
    },
}

/// End-to-end Qwen-Image 2.1 pipeline built cleanly on `strassen::v1` (CPU & CUDA), supporting
/// T2I, multi-reference I2I editing, img2img, Fun Acc 4-step PDD FP32 heads, stacked LoRAs,
/// wired `QwenImage21Vae`, and `keep_unchanged` post-processing.
pub struct QwenImage2Pipeline {
    engine: Arc<Engine>,
    weights: QwenImage2Weights,
    vae: Option<Arc<QwenImage21Vae>>,
    adapters: Qwen2AdapterStack,
    composed_loras: Arc<LoraSet>,
    variant_label: String,
    use_graphs: bool,
    scratch_bytes: usize,
}

impl QwenImage2Pipeline {
    pub fn new(engine: Arc<Engine>, weights: QwenImage2Weights, use_graphs: bool) -> Self {
        let model = QwenImage2Model::new(weights.config.clone());
        let variant_label = strassen::internal::models::DitArchitecture::variant_name(&model);
        Self {
            engine,
            weights,
            vae: None,
            adapters: Qwen2AdapterStack::empty(),
            composed_loras: Arc::new(LoraSet::empty()),
            variant_label,
            use_graphs,
            scratch_bytes: 64 * 1024 * 1024,
        }
    }

    /// Construct a synthetic pipeline on `engine` (works on both `Engine::cpu` and CUDA).
    pub fn synthetic(
        engine: Arc<Engine>,
        config: QwenImage2Config,
        lane: QuantLane,
        seed: u64,
        use_graphs: bool,
    ) -> strassen::Result<Self> {
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), lane, seed);
        let weights = QwenImage2Weights::load(&config, &loader)?;
        Ok(Self::new(engine, weights, use_graphs))
    }

    pub fn with_scratch_bytes(mut self, bytes: usize) -> Self {
        self.scratch_bytes = bytes;
        self
    }

    /// Wire a loaded [`QwenImage21Vae`] onto this pipeline for reference encoding, img2img start
    /// canvas encoding, and row-strip tiled decoding.
    pub fn with_vae(mut self, vae: Arc<QwenImage21Vae>) -> Self {
        self.vae = Some(vae);
        self
    }

    /// Attach a stacked adapter configuration (`turbo_lora` + `restore_lora` + caller LoRAs).
    pub fn with_adapters(mut self, adapters: Qwen2AdapterStack) -> Self {
        self.composed_loras = adapters.compose_lora_set();
        self.adapters = adapters;
        self
    }

    /// Hot-swap the active [`Qwen2AdapterStack`] in-place without reloading base DiT or VAE weights.
    pub fn set_adapters(&mut self, adapters: Qwen2AdapterStack) {
        self.composed_loras = adapters.compose_lora_set();
        self.adapters = adapters;
    }

    /// Swap out the active `(Qwen2AdapterStack, Arc<LoraSet>)` in O(1) without cloning adapter
    /// weights, leaving an empty adapter state installed.
    pub fn take_adapter_state(&mut self) -> (Qwen2AdapterStack, Arc<LoraSet>) {
        let adapters = std::mem::take(&mut self.adapters);
        let composed = std::mem::replace(&mut self.composed_loras, Arc::new(LoraSet::empty()));
        (adapters, composed)
    }

    /// Install a pre-parsed `(Qwen2AdapterStack, Arc<LoraSet>)` pair in O(1) (zero weight cloning).
    pub fn set_adapter_state(&mut self, adapters: Qwen2AdapterStack, composed_loras: Arc<LoraSet>) {
        self.adapters = adapters;
        self.composed_loras = composed_loras;
    }

    pub fn vae(&self) -> Option<&Arc<QwenImage21Vae>> {
        self.vae.as_ref()
    }

    pub fn adapters(&self) -> &Qwen2AdapterStack {
        &self.adapters
    }

    pub fn config(&self) -> &QwenImage2Config {
        &self.weights.config
    }

    pub fn engine(&self) -> &Arc<Engine> {
        &self.engine
    }

    /// Encode one or more reference images via the wired [`QwenImage21Vae`] into DiT-ready
    /// concatenated BF16 latents and per-reference latent grids `[(H/16, W/16), ...]`.
    pub fn encode_reference_images(
        &self,
        images: &[&SourceImage],
    ) -> Result<EncodedReferences> {
        let vae = self.vae.as_ref().ok_or_else(|| {
            QwenImage2Error::Config("QwenImage2Pipeline has no wired QwenImage21Vae".into())
        })?;
        let scale = vae.config.spatial_scale_factor();
        let ctx = StepCtx::with_engine(Arc::clone(&self.engine), self.scratch_bytes)?;
        let mut grids = Vec::with_capacity(images.len());
        let mut concat_bf16 = Vec::new();
        for img in images {
            let (w, h) = (img.width as u32, img.height as u32);
            if w == 0 || h == 0 || !w.is_multiple_of(scale) || !h.is_multiple_of(scale) {
                return Err(QwenImage2Error::Config(format!(
                    "reference image ({w}x{h}) must be non-zero multiples of VAE scale {scale}"
                )));
            }
            let rgba = source_to_rgba8_bytes(img);
            let nchw_f32 = preprocess_rgba8_to_nchw_f32(&rgba, img.width, img.height)?;
            let nchw_bf16: Vec<u8> = nchw_f32
                .iter()
                .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
                .collect();
            let bytes = ctx.scope(|s| {
                let pixels = s.from_host_bf16(&nchw_bf16, [1, 4, img.height, img.width])?;
                let packed = vae
                    .encode_and_pack(s, &pixels)
                    .map_err(|e| strassen::Error::Config(e.to_string()))?;
                packed.to_host_bytes(s)
            })?;
            concat_bf16.extend_from_slice(&bytes);
            grids.push((h / scale, w / scale));
        }
        Ok((grids, concat_bf16))
    }

    /// Encode a canvas-sized [`SourceImage`] via the wired [`QwenImage21Vae`] as img2img `start`
    /// BF16 latents.
    pub fn encode_canvas(&self, image: &SourceImage) -> Result<Vec<u8>> {
        let (_grids, bytes) = self.encode_reference_images(&[image])?;
        Ok(bytes)
    }

    fn decode_latents_raw_f32(
        &self,
        latents: &Tensor,
        width: u32,
        height: u32,
        strip_cfg: Option<&RowStripConfig>,
    ) -> Result<(Vec<f32>, usize)> {
        let vae = self.vae.as_ref().ok_or_else(|| {
            QwenImage2Error::Config("QwenImage2Pipeline has no wired QwenImage21Vae".into())
        })?;
        let ctx = StepCtx::with_engine(Arc::clone(&self.engine), self.scratch_bytes)?;
        let out_c = vae.config.out_channels;
        let lat_3d = if latents.ndim() == 2 {
            latents.view([1, latents.dim(0)?, latents.dim(1)?])?
        } else {
            latents.clone()
        };
        let lat_bf16 = to_dtype(&ctx, &lat_3d, DType::Bf16)?;
        let decoded = vae.unpack_and_decode(&ctx, &lat_bf16, width, height, strip_cfg)?;
        let raw_f32 = decoded.to_host_f32(&ctx)?;
        Ok((raw_f32, out_c))
    }

    /// Decode packed DiT latents (`[tokens, z_dim]` or `[1, tokens, z_dim]`, BF16 or F32) via the
    /// wired [`QwenImage21Vae`], returning the raw `[out_c, H, W]` F32 canvas and post-processed
    /// [`DecodedImage`] (with NaN integrity gate & RGBA alpha snap).
    pub fn decode_latents(
        &self,
        latents: &Tensor,
        width: u32,
        height: u32,
        strip_cfg: Option<&RowStripConfig>,
    ) -> Result<(DecodedImage, Vec<f32>)> {
        let (raw_f32, out_c) = self.decode_latents_raw_f32(latents, width, height, strip_cfg)?;
        let image = postprocess_decoded_nchw_f32(&raw_f32, out_c, height as usize, width as usize)?;
        Ok((image, raw_f32))
    }

    /// Decode packed DiT latents via the wired [`QwenImage21Vae`] and optionally run
    /// [`keep_unchanged_with_config`] against `source_picture` before final RGBA/RGB quantization.
    pub fn decode_with_keep_unchanged(
        &self,
        latents: &Tensor,
        width: u32,
        height: u32,
        source_picture: Option<&SourceImage>,
        keep_cfg: Option<&KeepUnchangedConfig>,
        strip_cfg: Option<&RowStripConfig>,
    ) -> Result<(DecodedImage, Option<Kept>)> {
        let (raw_f32, out_c) = self.decode_latents_raw_f32(latents, width, height, strip_cfg)?;
        let Some(src) = source_picture else {
            let decoded_img =
                postprocess_decoded_nchw_f32(&raw_f32, out_c, height as usize, width as usize)?;
            return Ok((decoded_img, None));
        };
        let default_cfg = KeepUnchangedConfig::default();
        let cfg = keep_cfg.unwrap_or(&default_cfg);
        let (blended, kept) = keep_unchanged_with_config(
            src,
            &raw_f32,
            out_c,
            height as usize,
            width as usize,
            cfg,
        )?;
        let final_img = postprocess_decoded_nchw_f32(&blended, out_c, height as usize, width as usize)?;
        Ok((final_img, Some(kept)))
    }

    /// Run a complete multi-step T2I denoising pass with explicit initial latents, prompt
    /// embeddings, and sigma schedule, returning final denoised latents plus per-step timing
    /// telemetry.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise(
        &mut self,
        latents_bf16: &[u8],
        prompt_embeds_bf16: &[u8],
        width: u32,
        height: u32,
        txt_tokens: usize,
        sigmas: &[f64],
        quant_policy: QuantPolicy,
        attn_policy: AttentionPolicy,
        cb: &mut dyn RunCallbacks,
    ) -> strassen::Result<(Tensor, Vec<f64>, strassen::ctx::StepTelemetry, PrefixKvCacheSpec)> {
        self.denoise_with_options(
            latents_bf16,
            prompt_embeds_bf16,
            width,
            height,
            txt_tokens,
            sigmas,
            quant_policy,
            attn_policy,
            &Qwen2DenoiseOptions::default(),
            cb,
        )
    }

    /// Full-parity Qwen-Image 2.1 denoising supporting:
    /// - Interleaved text + multi-reference image prefix (`image_pad_mask` + `reference_latents`)
    /// - Exact block-causal KV-cache (Step 0 extract -> Steps `1..N-1` cached, GPU or host-offloaded)
    /// - Padded-prompt fallback (`encoder_hidden_states_mask` -> full joint pass every step)
    /// - Img2Img `start` + `strength` schedule truncation & FP32 noising
    /// - Fun Acc 4-step PDD with per-step `proj_out.heads` & **FP32 latent state**
    /// - Simultaneous stacked `LoraSet` (`turbo_lora` + `restore_lora` + caller LoRAs)
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_with_options(
        &mut self,
        latents_bf16: &[u8],
        prompt_embeds_bf16: &[u8],
        width: u32,
        height: u32,
        prompt_tokens: usize,
        sigmas: &[f64],
        quant_policy: QuantPolicy,
        attn_policy: AttentionPolicy,
        opts: &Qwen2DenoiseOptions<'_>,
        cb: &mut dyn RunCallbacks,
    ) -> strassen::Result<(Tensor, Vec<f64>, strassen::ctx::StepTelemetry, PrefixKvCacheSpec)> {
        let (rows, cols) = validate_canvas_dimensions(width, height)
            .map_err(|e| strassen::Error::Config(e.to_string()))?;
        let img_tokens = (rows as usize) * (cols as usize);
        let cfg = self.weights.config.clone();
        let d = cfg.hidden_dim() as usize;
        let in_c = cfg.packed_in_channels() as usize;
        let ctx_c = cfg.context_in_dim as usize;
        let t_c = cfg.timestep_embed_dim as usize;
        let heads = cfg.num_attention_heads as usize;
        let hd = cfg.attention_head_dim as usize;

        // 1. Resolve img2img schedule truncation & initial latent blending.
        let (first_step, active_sigmas, init_latents_bf16): (usize, Vec<f64>, Vec<u8>) =
            if let Some(start_bf16) = opts.start_latents_bf16 {
                let (first, trunc) = truncate_img2img_schedule(sigmas, opts.strength)
                    .map_err(|e| strassen::Error::Config(e.to_string()))?;
                let blended = blend_img2img_start_bf16(start_bf16, latents_bf16, trunc[0])
                    .map_err(|e| strassen::Error::Config(e.to_string()))?;
                (first, trunc, blended)
            } else {
                if sigmas.len() < 2 {
                    return Err(strassen::Error::Config(format!(
                        "sigma schedule must have at least 2 entries, got {}",
                        sigmas.len()
                    )));
                }
                (0, sigmas.to_vec(), latents_bf16.to_vec())
            };

        // 2. Resolve active stacked LoraSet & optional PDD output heads (O(1) Arc clone).
        let active_loras = opts
            .loras
            .clone()
            .unwrap_or_else(|| Arc::clone(&self.composed_loras));
        let pdd_heads_opt = opts.pdd_heads.or_else(|| self.adapters.pdd_heads());
        let bound_pdd: Option<BoundPddOutputHeads> = match pdd_heads_opt {
            Some(h) => {
                let needed = first_step + active_sigmas.len().saturating_sub(1);
                if h.steps < needed {
                    return Err(strassen::Error::Config(format!(
                        "PDD output heads provide {} steps, but schedule needs index up to {}",
                        h.steps, needed
                    )));
                }
                if h.out_channels != cfg.packed_out_channels() as usize || h.hidden_dim != d {
                    return Err(strassen::Error::Config(format!(
                        "PDD heads shape [{}, {}, {}] != model proj_out [{}, {d}]",
                        h.steps,
                        h.out_channels,
                        h.hidden_dim,
                        cfg.packed_out_channels()
                    )));
                }
                Some(
                    h.bind_on_engine(Arc::clone(&self.engine))
                        .map_err(|e| strassen::Error::Config(e.to_string()))?,
                )
            }
            None => None,
        };

        // 3. Build joint `[prefix; target]` sequence layout, scatter runs & 3-axis M-RoPE once.
        let layout = build_joint_layout(
            prompt_tokens,
            (rows, cols),
            opts.reference_grids,
            opts.image_pad_mask,
            opts.encoder_hidden_states_mask,
            cfg.axes_dims_rope,
        )
        .map_err(|e| strassen::Error::Config(e.to_string()))?;

        let prefix_len = layout.prefix_len;
        let s_total = layout.total_len;

        if layout.reference_tokens > 0 {
            let expected_ref_bytes = layout.reference_tokens * in_c * 2;
            let got = opts.reference_latents_bf16.map_or(0, <[u8]>::len);
            if got != expected_ref_bytes {
                return Err(strassen::Error::Config(format!(
                    "reference_latents_bf16 has {got} B, expected {expected_ref_bytes} B for {} reference tokens",
                    layout.reference_tokens
                )));
            }
        }

        let mut ctx = StepCtx::with_engine(Arc::clone(&self.engine), self.scratch_bytes)?
            .with_quant_policy(quant_policy)
            .with_attn_policy(attn_policy)
            .with_loras(active_loras)
            .with_cancel(cb.cancel_token());

        // Under PDD, authoritative latent state is FP32 (`native_time_fp32_state`).
        let mut latents = {
            let init_bf16 = ctx.from_host_bf16(&init_latents_bf16, [img_tokens, in_c])?;
            if bound_pdd.is_some() {
                let mut f32_buf = ctx.alloc_persistent([img_tokens, in_c], DType::F32)?;
                ctx.scope(|s| {
                    let cast = to_dtype(s, &init_bf16, DType::F32)?;
                    copy_into(s, &cast, &mut f32_buf)
                })?;
                f32_buf
            } else {
                init_bf16
            }
        };

        let rope_full = RopeTable::from_cos_sin(
            ctx.from_host_f32(&layout.rope_cos, [s_total, hd / 2])?,
            ctx.from_host_f32(&layout.rope_sin, [s_total, hd / 2])?,
            hd,
            RopeLayout::Interleaved,
        )?;
        let rope_target = rope_full.slice(prefix_len..s_total)?;

        // 4. Assemble interleaved prefix (`txt_in(prompt_embeds)` + `img_in(reference_latents)`)
        //    using `RMSNorm::zero_center` (single-pass CUDA kernel from #4201) + `nn::cat`.
        let mut h_prefix = ctx.alloc_persistent([prefix_len, d], DType::Bf16)?;
        {
            #[cfg(feature = "cuda")]
            let _pin = self.weights.pinned.acquire_pin(&ctx)?;
            let x_txt = ctx.from_host_bf16(prompt_embeds_bf16, [prompt_tokens, ctx_c])?;
            let x_ref = if layout.reference_tokens > 0 {
                let raw = opts
                    .reference_latents_bf16
                    .expect("validated reference_latents_bf16");
                Some(ctx.from_host_bf16(raw, [layout.reference_tokens, in_c])?)
            } else {
                None
            };
            ctx.scope(|s| {
                let normed = self.weights.pinned.txt_norm.forward(s, &x_txt)?;
                let h1 = self.weights.pinned.txt_in_layer.forward(s, &normed)?;
                let h2 = gelu_tanh(s, &h1)?;
                let txt_proj = self.weights.pinned.txt_out_layer.forward(s, &h2)?;
                let ref_proj = match &x_ref {
                    Some(xr) => Some(self.weights.pinned.img_in.forward(s, xr)?),
                    None => None,
                };

                if layout.prefix_runs.len() == 1
                    && matches!(layout.prefix_runs[0], PrefixScatterRun::Text { src_start: 0, len } if len == prompt_tokens)
                {
                    copy_into(s, &txt_proj, &mut h_prefix)
                } else {
                    let mut slices = Vec::with_capacity(layout.prefix_runs.len());
                    for &run in &layout.prefix_runs {
                        match run {
                            PrefixScatterRun::Text { src_start, len } => {
                                slices.push(txt_proj.narrow(0, src_start, len)?);
                            }
                            PrefixScatterRun::ReferenceImage { src_start, len } => {
                                let rp = ref_proj.as_ref().expect("reference_latents projected");
                                slices.push(rp.narrow(0, src_start, len)?);
                            }
                        }
                    }
                    let refs: Vec<&Tensor> = slices.iter().collect();
                    let assembled = cat(s, &refs, 0)?;
                    copy_into(s, &assembled, &mut h_prefix)
                }
            })?;
        }

        // For padded prompts (`key_valid.is_some()`), keep a clean copy of initial `h_prefix` so
        // every joint step starts from identical projected prefix embeddings.
        let h_prefix_init = if layout.key_valid.is_some() {
            let mut saved = ctx.alloc_persistent([prefix_len, d], DType::Bf16)?;
            copy_into(&ctx, &h_prefix, &mut saved)?;
            Some(saved)
        } else {
            None
        };

        let mut h_target = ctx.alloc_persistent([img_tokens, d], DType::Bf16)?;
        let mut mod_buf = ctx.alloc_persistent([2, 4 * d], DType::Bf16)?;
        let mut norm_out_all = ctx.alloc_persistent([2, d], DType::Bf16)?;

        const GIB: u64 = 1024 * 1024 * 1024;
        let mut kv_spec =
            PrefixKvCacheSpec::for_config(&cfg, prefix_len, Some(self.engine.vram_budget_bytes()));
        let live_free_insufficient = self.engine.is_cuda()
            && self.engine.mem_info().is_some_and(|(used, total)| {
                let free_vram = total.saturating_sub(used);
                free_vram < kv_spec.total_bytes.saturating_add(4 * GIB)
            });
        let use_host_offload = opts.force_host_kv_offload
            || (self.engine.is_cuda()
                && (live_free_insufficient || kv_spec.placement == PrefixKvPlacement::HostOffloaded)
                && kv_spec.total_bytes > 64 * 1024 * 1024);
        kv_spec.placement = if use_host_offload {
            PrefixKvPlacement::HostOffloaded
        } else {
            PrefixKvPlacement::GpuResident
        };

        let mut kv_store = if layout.key_valid.is_some() {
            None
        } else {
            let store = match kv_spec.placement {
                PrefixKvPlacement::GpuResident => {
                    let k = (0..cfg.num_layers)
                        .map(|_| ctx.alloc_persistent([1, prefix_len, heads, hd], DType::Bf16))
                        .collect::<strassen::Result<_>>()?;
                    let v = (0..cfg.num_layers)
                        .map(|_| ctx.alloc_persistent([1, prefix_len, heads, hd], DType::Bf16))
                        .collect::<strassen::Result<_>>()?;
                    PrefixKvStore::GpuResident { k, v }
                }
                PrefixKvPlacement::HostOffloaded => PrefixKvStore::HostOffloaded {
                    k_host: vec![Vec::new(); cfg.num_layers],
                    v_host: vec![Vec::new(); cfg.num_layers],
                    k_staging: Box::new(ctx.alloc_persistent([1, prefix_len, heads, hd], DType::Bf16)?),
                    v_staging: Box::new(ctx.alloc_persistent([1, prefix_len, heads, hd], DType::Bf16)?),
                },
            };
            Some(store)
        };

        let mut step_graph = StepGraph::new(self.use_graphs);
        let _plan_guard = self.engine.denoise_plan_guard();
        let gh = geometry_hash(&[1, img_tokens, prefix_len, d]);
        let num_steps = active_sigmas.len().saturating_sub(1);
        let t_sin_table = if num_steps > 0 {
            let mut all_t_sin = Vec::with_capacity(num_steps * 2 * t_c * 2);
            for win in active_sigmas.windows(2) {
                let t_model = qwen2_model_timestep(win[0]);
                all_t_sin.extend_from_slice(&timestep_sinusoidal_bf16(&[t_model, 0.0], t_c));
            }
            let mut table = ctx.alloc_persistent([num_steps, 2, t_c], DType::Bf16)?;
            ctx.upload_bf16_into(&mut table, &all_t_sin)?;
            Some(table)
        } else {
            None
        };
        let mut per_step_ms = Vec::with_capacity(num_steps);
        let prefix_segments = &layout.token_metadata.prefix_segments;

        for (step_idx, win) in active_sigmas.windows(2).enumerate() {
            ctx.check_cancelled()?;
            let step_t0 = Instant::now();
            ctx.begin_step();

            let (sigma, sigma_next) = (win[0], win[1]);
            let dt = (sigma_next - sigma) as f32;

            // Step prefix: timestep MLP -> persistent `mod_buf` & `norm_out_all` (stable VAs).
            let step_mod = {
                #[cfg(feature = "cuda")]
                let _pin = self.weights.pinned.acquire_pin(&ctx)?;

                let t_sin = t_sin_table
                    .as_ref()
                    .expect("t_sin_table allocated for num_steps > 0")
                    .narrow(0, step_idx, 1)?
                    .squeeze(0)?;
                ctx.scope(|s| {
                    let t1 = silu(s, &self.weights.pinned.t_linear_1.forward(s, &t_sin)?)?;
                    let t2 = silu(s, &self.weights.pinned.t_linear_2.forward(s, &t1)?)?;
                    self.weights
                        .pinned
                        .modulation
                        .forward_into(s, &t2, &mut mod_buf)?;
                    self.weights
                        .pinned
                        .norm_out_linear
                        .forward_into(s, &t2, &mut norm_out_all)?;

                    // Under PDD, `latents` is FP32; cast to BF16 for the DiT trunk!
                    let lat_bf16 = to_dtype(s, &latents, DType::Bf16)?;
                    self.weights
                        .pinned
                        .img_in
                        .forward_into(s, &lat_bf16, &mut h_target)
                })?;

                let row0 = mod_buf.narrow(0, 0, 1)?.squeeze(0)?;
                let row1 = mod_buf.narrow(0, 1, 1)?.squeeze(0)?;
                let norm_out_scale = norm_out_all.narrow(0, 0, 1)?.squeeze(0)?;

                StepModulation {
                    scale1_t: row0.narrow(0, 0, d)?,
                    gate1_t: row0.narrow(0, d, d)?,
                    scale2_t: row0.narrow(0, 2 * d, d)?,
                    gate2_t: row0.narrow(0, 3 * d, d)?,
                    scale1_p: row1.narrow(0, 0, d)?,
                    gate1_p: row1.narrow(0, d, d)?,
                    scale2_p: row1.narrow(0, 2 * d, d)?,
                    gate2_p: row1.narrow(0, 3 * d, d)?,
                    norm_out_scale,
                }
            };

            if let Some(ref kv_valid) = layout.key_valid {
                // Padded-prompt fallback: full joint pass every step, NO KV cache.
                let saved = h_prefix_init.as_ref().expect("h_prefix_init saved");
                copy_into(&ctx, saved, &mut h_prefix)?;
                self.weights.blocks.for_each(&mut ctx, None, |c, idx, blk| {
                    blk.forward_joint(
                        c,
                        idx,
                        step_idx,
                        num_steps,
                        &mut h_prefix,
                        &mut h_target,
                        &step_mod,
                        &rope_full,
                        prefix_segments,
                        kv_valid,
                    )
                })?;
            } else if step_idx == 0 {
                // Step 0: extract per-layer prefix K/V into GPU-resident or host-offloaded store.
                let store = kv_store.as_mut().expect("kv_store initialized");
                self.weights.blocks.for_each(&mut ctx, None, |c, idx, blk| match store {
                    PrefixKvStore::GpuResident { k, v } => blk.forward_extract(
                        c,
                        idx,
                        num_steps,
                        &mut h_prefix,
                        &mut h_target,
                        &step_mod,
                        &rope_full,
                        prefix_segments,
                        &mut k[idx],
                        &mut v[idx],
                    ),
                    PrefixKvStore::HostOffloaded {
                        k_host,
                        v_host,
                        k_staging,
                        v_staging,
                    } => {
                        blk.forward_extract(
                            c,
                            idx,
                            num_steps,
                            &mut h_prefix,
                            &mut h_target,
                            &step_mod,
                            &rope_full,
                            prefix_segments,
                            k_staging,
                            v_staging,
                        )?;
                        k_host[idx] = k_staging.to_host_bytes(c)?;
                        v_host[idx] = v_staging.to_host_bytes(c)?;
                        Ok(())
                    }
                })?;
            } else {
                // Steps 1..N-1: target-only cached pass.
                let store = kv_store.as_mut().expect("kv_store initialized");
                match store {
                    PrefixKvStore::GpuResident { k, v } => {
                        self.weights.blocks.for_each_with_geometry(
                            &mut ctx,
                            gh,
                            Some(&mut step_graph),
                            |c, idx, blk| {
                                blk.forward_cached(
                                    c,
                                    idx,
                                    step_idx,
                                    num_steps,
                                    &mut h_target,
                                    &step_mod,
                                    &rope_target,
                                    &k[idx],
                                    &v[idx],
                                )
                            },
                        )?;
                    }
                    PrefixKvStore::HostOffloaded {
                        k_host,
                        v_host,
                        k_staging,
                        v_staging,
                    } => {
                        // Upload one layer's prefix K/V directly into persistent staging buffers
                        // (zero per-layer cuMemAlloc/cuMemFree, bounded O(1 layer) VRAM).
                        self.weights.blocks.for_each(&mut ctx, None, |c, idx, blk| {
                            c.upload_bf16_into(k_staging, &k_host[idx])?;
                            c.upload_bf16_into(v_staging, &v_host[idx])?;
                            blk.forward_cached(
                                c,
                                idx,
                                step_idx,
                                num_steps,
                                &mut h_target,
                                &step_mod,
                                &rope_target,
                                k_staging,
                                v_staging,
                            )
                        })?;
                    }
                }
            }

            // Final scale-only LayerNorm + `proj_out` (or per-step PDD F32 head) + Euler step.
            {
                #[cfg(feature = "cuda")]
                let _pin = self.weights.pinned.acquire_pin(&ctx)?;
                let head_step = first_step + step_idx;
                ctx.scope(|s| {
                    let ln_out = LayerNorm::no_affine(d, cfg.eps);
                    let normed =
                        ln_out.forward_adaln_opt(s, &h_target, None, &step_mod.norm_out_scale)?;
                    if let Some(ref pdd) = bound_pdd {
                        let pred_f32 = pdd
                            .project_step_f32(s, head_step, &normed)
                            .map_err(|e| strassen::Error::Config(e.to_string()))?;
                        pdd_euler_step_f32_in_place(s, &mut latents, &pred_f32, dt)
                            .map_err(|e| strassen::Error::Config(e.to_string()))
                    } else {
                        let pred = self.weights.pinned.proj_out.forward(s, &normed)?;
                        euler_step_in_place(s, &mut latents, &pred, dt)
                    }
                })?;
            }

            if opts.sync_per_step {
                self.engine.sync_compute()?;
            }
            if ctx.scratch().cursor() != 0 {
                return Err(strassen::Error::Schedule(format!(
                    "Qwen-Image-2 scratch arena leaked {} bytes at end of step {step_idx}",
                    ctx.scratch().cursor()
                )));
            }
            per_step_ms.push(step_t0.elapsed().as_secs_f64() * 1000.0);
            cb.on_progress(step_idx, num_steps, sigma);
        }
        if !opts.sync_per_step && num_steps > 0 {
            self.engine.sync_compute()?;
        }

        Ok((latents, per_step_ms, ctx.telemetry(), kv_spec))
    }
}

fn source_to_rgba8_bytes(img: &SourceImage) -> Vec<u8> {
    if img.channels == 4 {
        return img.pixels.clone();
    }
    let mut out = Vec::with_capacity(img.width * img.height * 4);
    for px in img.pixels.as_chunks::<3>().0 {
        out.extend_from_slice(&[px[0], px[1], px[2], 255]);
    }
    out
}

impl Pipeline for QwenImage2Pipeline {
    fn family(&self) -> &'static str {
        "qwen-image-2"
    }

    fn variant(&self) -> &str {
        &self.variant_label
    }

    fn supported_tasks(&self) -> &[TaskKind] {
        &[TaskKind::TextToImage, TaskKind::ImageEdit]
    }

    fn generate(
        &mut self,
        req: &GenerateRequest,
        cb: &mut dyn RunCallbacks,
    ) -> strassen::Result<GenerateOutput> {
        if !self.supports_task(req.task) {
            return Err(strassen::Error::Unsupported(format!(
                "QwenImage2Pipeline does not support task {:?}",
                req.task
            )));
        }
        let (rows, cols) = validate_canvas_dimensions(req.width, req.height)
            .map_err(|e| strassen::Error::Config(e.to_string()))?;
        let img_tokens = (rows as usize) * (cols as usize);
        let in_c = self.weights.config.packed_in_channels() as usize;
        let ctx_c = self.weights.config.context_in_dim as usize;

        let latents_bf16 = deterministic_bf16_vec(req.seed, img_tokens * in_c, 1.0);
        let (prompt_bf16, txt_tokens) = match &req.prompt_embeds {
            Some(pe) => {
                let toks = pe.dim(0)?;
                let raw = pe.host_bytes()?.to_vec();
                (raw, toks)
            }
            None => {
                let toks = 16usize;
                (deterministic_bf16_vec(req.seed ^ 0xA5A5, toks * ctx_c, 0.25), toks)
            }
        };
        let sigmas = if req.turbo {
            self.adapters
                .pdd_plan()
                .map_or_else(|| QWEN2_FUN_ACC_SIGMAS.to_vec(), |p| p.sigmas.clone())
        } else {
            build_qwen2_schedule(
                &QwenImage2SchedulerConfig::base_21(),
                req.steps.max(1),
                img_tokens,
            )
        };
        let (latents, _, telemetry, _) = self.denoise(
            &latents_bf16,
            &prompt_bf16,
            req.width,
            req.height,
            txt_tokens,
            &sigmas,
            req.quant_policy.clone(),
            req.attn_policy.clone(),
            cb,
        )?;
        Ok(GenerateOutput::new(telemetry).with_latents(latents))
    }
}

// ============================================================================
// Benchmark & Parity Configuration, Input Loader, and Report
// ============================================================================

#[derive(Debug, Clone)]
pub struct Qwen2BenchConfig {
    pub store_path: Option<PathBuf>,
    pub synthetic: bool,
    pub sidecar_path: PathBuf,
    pub load_inputs: Option<PathBuf>,
    pub dump_latent: Option<PathBuf>,
    pub device: i32,
    pub width: u32,
    pub height: u32,
    pub text_tokens: u32,
    pub steps: usize,
    pub turbo: bool,
    pub seed: u64,
    pub vram_limit_bytes: Option<u64>,
    pub use_vmm: bool,
    pub use_graphs: bool,
    pub weight_lane: BenchWeightLane,
    pub attn_backend: AttnBackend,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ParityInputMeta {
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub txt_tokens: Option<usize>,
    pub dtype: Option<String>,
}

#[derive(Debug, Clone)]
pub struct LoadedParityInputs {
    pub latents_bf16: Vec<u8>,
    pub prompt_embeds_bf16: Vec<u8>,
    pub txt_tokens: usize,
    pub sigmas_override: Option<Vec<f64>>,
}

pub fn load_parity_inputs(
    dir: &Path,
    img_tokens: usize,
    in_channels: usize,
    context_in_dim: usize,
    default_txt_tokens: usize,
) -> Result<LoadedParityInputs> {
    let meta: ParityInputMeta = {
        let p = dir.join("meta.json");
        if p.exists() {
            serde_json::from_slice(&fs::read(&p)?)?
        } else {
            ParityInputMeta::default()
        }
    };
    let find = |stems: &[&str]| -> Result<PathBuf> {
        stems
            .iter()
            .map(|s| dir.join(s))
            .find(|p| p.exists())
            .ok_or_else(|| {
                QwenImage2Error::Config(format!("missing tensor in {}: {stems:?}", dir.display()))
            })
    };
    let lat_path = find(&["latents.bf16", "latents.f32", "latents.bin"])?;
    let lat_raw = fs::read(&lat_path)?;
    let latents_bf16 = decode_tensor_to_bf16(
        &lat_raw,
        img_tokens * in_channels,
        &lat_path,
        meta.dtype.as_deref(),
    )?;

    let txt_path = find(&["prompt_embeds.bf16", "prompt_embeds.f32", "prompt_embeds.bin"])?;
    let txt_raw = fs::read(&txt_path)?;
    let eb = infer_elem_bytes(&txt_path, meta.dtype.as_deref(), &txt_raw, context_in_dim)?;
    let txt_tokens = meta.txt_tokens.unwrap_or_else(|| {
        let rb = context_in_dim * eb;
        if rb == 0 || !txt_raw.len().is_multiple_of(rb) {
            default_txt_tokens
        } else {
            (txt_raw.len() / rb).max(1)
        }
    });
    let prompt_embeds_bf16 = decode_tensor_to_bf16(
        &txt_raw,
        txt_tokens * context_in_dim,
        &txt_path,
        meta.dtype.as_deref(),
    )?;

    let sigmas_path = dir.join("sigmas.json");
    let sigmas_override = if sigmas_path.exists() {
        let s: Vec<f64> = serde_json::from_slice(&fs::read(&sigmas_path)?)?;
        if s.len() < 2 {
            return Err(QwenImage2Error::Config(
                "sigmas.json must contain at least 2 entries".into(),
            ));
        }
        Some(s)
    } else {
        None
    };
    Ok(LoadedParityInputs {
        latents_bf16,
        prompt_embeds_bf16,
        txt_tokens,
        sigmas_override,
    })
}

fn infer_elem_bytes(path: &Path, hint: Option<&str>, raw: &[u8], row_elems: usize) -> Result<usize> {
    if let Some(d) = hint {
        return match d.to_ascii_lowercase().as_str() {
            "bf16" | "bfloat16" => Ok(2),
            "f32" | "float32" => Ok(4),
            other => Err(QwenImage2Error::Config(format!("unsupported dtype {other:?}"))),
        };
    }
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        if ext.eq_ignore_ascii_case("bf16") {
            return Ok(2);
        }
        if ext.eq_ignore_ascii_case("f32") {
            return Ok(4);
        }
    }
    Ok(if row_elems > 0 && raw.len().is_multiple_of(row_elems * 4) { 4 } else { 2 })
}

fn decode_tensor_to_bf16(
    raw: &[u8],
    expected_elems: usize,
    path: &Path,
    hint: Option<&str>,
) -> Result<Vec<u8>> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    if raw.len() == expected_elems * 2
        && !ext.eq_ignore_ascii_case("f32")
        && !matches!(hint, Some("f32" | "float32"))
    {
        return Ok(raw.to_vec());
    }
    if raw.len() == expected_elems * 4
        && !ext.eq_ignore_ascii_case("bf16")
        && !matches!(hint, Some("bf16" | "bfloat16"))
    {
        let mut out = Vec::with_capacity(expected_elems * 2);
        for chunk in raw.as_chunks::<4>().0 {
            out.extend_from_slice(&f32_to_bf16_bits(f32::from_le_bytes(*chunk)).to_le_bytes());
        }
        return Ok(out);
    }
    Err(QwenImage2Error::Config(format!(
        "{}: unexpected byte length {} for {} elements",
        path.display(),
        raw.len(),
        expected_elems
    )))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen2BenchReport {
    pub model: String,
    pub sm_code: u32,
    pub weight_lane: String,
    pub attn_backend: String,
    pub synthetic_weights: bool,
    pub use_vmm: bool,
    pub use_graphs: bool,
    pub width: u32,
    pub height: u32,
    pub img_tokens: usize,
    pub txt_tokens: usize,
    pub steps: usize,
    pub turbo: bool,
    pub blocks: usize,
    pub weight_bytes: u64,
    pub activation_bytes: u64,
    pub kv_cache_bytes: u64,
    pub kv_cache_on_gpu: bool,
    pub process_init_ms: f64,
    pub disk_load_ms: f64,
    pub disk_bytes_read: u64,
    pub disk_gbps: f64,
    pub initial_upload_ms: f64,
    pub graph_capture_ms: f64,
    pub per_step_ms: Vec<f64>,
    pub step0_ms: f64,
    pub steady_step_ms: f64,
    pub mean_block_ms: f64,
    pub total_denoise_ms: f64,
    pub h2d_bytes_moved: u64,
    pub h2d_bytes_per_step: Vec<u64>,
    pub evictions: u64,
    pub prefetch_stall_ms: f64,
    pub peak_vram_bytes: u64,
    pub peak_vram_gib: f64,
    pub total_vram_bytes: u64,
    pub peak_host_rss_bytes: u64,
    pub non_finite_count: usize,
    pub latent_l2_norm: f64,
    pub latent_stats: LatentStats,
    pub dumped_latent_path: Option<String>,
}

pub fn read_peak_host_rss_bytes() -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(status) = fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("VmHWM:") {
                    return rest
                        .split_whitespace()
                        .next()
                        .and_then(|t| t.parse::<u64>().ok())
                        .unwrap_or(0)
                        .saturating_mul(1024);
                }
            }
        }
        0
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}

pub fn validate_canvas_dimensions(width: u32, height: u32) -> Result<(u32, u32)> {
    if width == 0
        || height == 0
        || !width.is_multiple_of(QWEN2_SIZE_MULTIPLE)
        || !height.is_multiple_of(QWEN2_SIZE_MULTIPLE)
    {
        return Err(QwenImage2Error::Config(format!(
            "width ({width}) and height ({height}) must be non-zero multiples of {QWEN2_SIZE_MULTIPLE}"
        )));
    }
    Ok((height / QWEN2_VAE_SCALE_FACTOR, width / QWEN2_VAE_SCALE_FACTOR))
}

pub fn summarize_qwen2_latent(raw: &[u8]) -> (Vec<f32>, LatentStats) {
    summarize_bf16_latent(raw)
}

pub use strassen_components::fixture::deterministic_bf16_vec_xor as deterministic_bf16_vec;

/// Run Qwen-Image 2.1 benchmark on a live CUDA `Engine` (zero raw pointers, 100% `strassen::v1`).
#[cfg(feature = "cuda")]
pub fn run_cuda_benchmark(cfg: &Qwen2BenchConfig) -> Result<Qwen2BenchReport> {
    use std::fs::File;
    use std::io::Write;

    use strassen::adapter::AttentionBackend;
    use strassen::engine::EngineConfig;
    use strassen::model::NoopCallbacks;
    use tensorfs::store::Checkpoint;

    let init_t0 = Instant::now();
    if !cfg.synthetic && cfg.store_path.is_none() {
        return Err(QwenImage2Error::Config(
            "specify either --store <PATH> or --synthetic".into(),
        ));
    }
    let mut eng_cfg = EngineConfig::new()
        .with_device(cfg.device)
        .with_sidecar_path(cfg.sidecar_path.clone())
        .with_vmm_streaming(cfg.use_vmm);
    if let Some(lim) = cfg.vram_limit_bytes {
        eng_cfg = eng_cfg.with_vram_budget_bytes(lim);
    }
    let engine = Engine::cuda(eng_cfg)?;
    let process_init_ms = init_t0.elapsed().as_secs_f64() * 1000.0;

    let quant_policy = match cfg.weight_lane {
        BenchWeightLane::Auto => QuantPolicy::auto(),
        BenchWeightLane::Bf16 => QuantPolicy::force_bf16(),
        BenchWeightLane::Int8 => QuantPolicy::force_int8(),
    };
    let attn_policy = match cfg.attn_backend {
        AttnBackend::Auto => AttentionPolicy::auto(),
        AttnBackend::Cudnn => AttentionPolicy::auto().with_backend(AttentionBackend::Cudnn9),
        AttnBackend::Fa2 | AttnBackend::Scalar => {
            AttentionPolicy::auto().with_backend(AttentionBackend::Fa2)
        }
    };

    let load_t0 = Instant::now();
    let (model_cfg, loader) = if let Some(ref store) = cfg.store_path {
        let ck = Arc::new(Checkpoint::folder(store, None).map_err(strassen::Error::from)?);
        let comp = ck.component("transformer").map_err(strassen::Error::from)?;
        let mcfg = QwenImage2Config::from_component(comp)?;
        let ldr = WeightLoader::from_checkpoint_live(
            Arc::clone(&engine),
            ck,
            "transformer",
            quant_policy.clone(),
        )?;
        (mcfg, ldr)
    } else {
        let lane = match cfg.weight_lane {
            BenchWeightLane::Int8 => QuantLane::Int8ConvRot,
            _ => QuantLane::Bf16,
        };
        (
            QwenImage2Config::base_21(),
            WeightLoader::synthetic_on(Arc::clone(&engine), lane, cfg.seed),
        )
    };
    let weights = QwenImage2Weights::load(&model_cfg, &loader)?;
    let manifest = loader.finish_manifest();
    let initial_upload_ms = load_t0.elapsed().as_secs_f64() * 1000.0;

    let (rows, cols) = validate_canvas_dimensions(cfg.width, cfg.height)?;
    let img_tokens = (rows as usize) * (cols as usize);
    let in_c = model_cfg.packed_in_channels() as usize;
    let ctx_c = model_cfg.context_in_dim as usize;

    let (latents_bf16, prompt_bf16, txt_tokens, sigmas_override) = if let Some(ref dir) = cfg.load_inputs {
        let l = load_parity_inputs(dir, img_tokens, in_c, ctx_c, cfg.text_tokens as usize)?;
        (l.latents_bf16, l.prompt_embeds_bf16, l.txt_tokens, l.sigmas_override)
    } else {
        let tt = cfg.text_tokens as usize;
        (
            deterministic_bf16_vec(cfg.seed, img_tokens * in_c, 1.0),
            deterministic_bf16_vec(cfg.seed ^ 0xA5A5, tt * ctx_c, 0.25),
            tt,
            None,
        )
    };

    let sigmas = sigmas_override.unwrap_or_else(|| {
        if cfg.turbo {
            QWEN2_FUN_ACC_SIGMAS.to_vec()
        } else {
            build_qwen2_schedule(
                &QwenImage2SchedulerConfig::base_21(),
                cfg.steps.max(1),
                img_tokens,
            )
        }
    });

    let mut pipe = QwenImage2Pipeline::new(Arc::clone(&engine), weights, cfg.use_graphs);
    let mut cb = NoopCallbacks::new();
    let bench_opts = Qwen2DenoiseOptions {
        sync_per_step: true,
        ..Qwen2DenoiseOptions::default()
    };
    let (final_lat, per_step_ms, telemetry, kv_spec) = pipe.denoise_with_options(
        &latents_bf16,
        &prompt_bf16,
        cfg.width,
        cfg.height,
        txt_tokens,
        &sigmas,
        quant_policy,
        attn_policy,
        &bench_opts,
        &mut cb,
    )?;

    let dl_ctx = StepCtx::with_engine(Arc::clone(&engine), 4096)?;
    let final_bytes = final_lat.to_host_bytes(&dl_ctx)?;
    let (f32_vals, latent_stats) = summarize_qwen2_latent(&final_bytes);
    let dumped_latent_path = if let Some(ref path) = cfg.dump_latent {
        let mut f = File::create(path)?;
        for v in &f32_vals {
            f.write_all(&v.to_le_bytes())?;
        }
        Some(path.display().to_string())
    } else {
        None
    };

    let total_denoise_ms: f64 = per_step_ms.iter().sum();
    let step0_ms = per_step_ms.first().copied().unwrap_or(0.0);
    let steady_step_ms = if per_step_ms.len() > 1 {
        per_step_ms[1..].iter().sum::<f64>() / ((per_step_ms.len() - 1) as f64)
    } else {
        step0_ms
    };
    let mean_block_ms = steady_step_ms / (model_cfg.num_layers.max(1) as f64);
    let gib = 1024.0 * 1024.0 * 1024.0;
    let peak_vram_bytes = telemetry.scratch_high_water_bytes as u64 + manifest.pinned_bytes();

    Ok(Qwen2BenchReport {
        model: pipe.variant().to_owned(),
        sm_code: engine.arch().sm_code(),
        weight_lane: format!("{:?}", cfg.weight_lane),
        attn_backend: format!("{:?}", cfg.attn_backend),
        synthetic_weights: cfg.synthetic,
        use_vmm: cfg.use_vmm,
        use_graphs: cfg.use_graphs,
        width: cfg.width,
        height: cfg.height,
        img_tokens,
        txt_tokens,
        steps: per_step_ms.len(),
        turbo: cfg.turbo,
        blocks: model_cfg.num_layers,
        weight_bytes: manifest.total_logical_bytes(),
        activation_bytes: telemetry.scratch_high_water_bytes as u64,
        kv_cache_bytes: kv_spec.total_bytes,
        kv_cache_on_gpu: kv_spec.placement == PrefixKvPlacement::GpuResident,
        process_init_ms,
        disk_load_ms: 0.0,
        disk_bytes_read: 0,
        disk_gbps: 0.0,
        initial_upload_ms,
        graph_capture_ms: 0.0,
        per_step_ms,
        step0_ms,
        steady_step_ms,
        mean_block_ms,
        total_denoise_ms,
        h2d_bytes_moved: 0,
        h2d_bytes_per_step: Vec::new(),
        evictions: 0,
        prefetch_stall_ms: 0.0,
        peak_vram_bytes,
        peak_vram_gib: peak_vram_bytes as f64 / gib,
        total_vram_bytes: engine.vram_budget_bytes(),
        peak_host_rss_bytes: read_peak_host_rss_bytes(),
        non_finite_count: latent_stats.non_finite,
        latent_l2_norm: latent_stats.l2_norm,
        latent_stats,
        dumped_latent_path,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;

    use strassen::SmArch;
    use strassen::model::NoopCallbacks;

    use super::*;
    use crate::QwenImage2Variant;

    fn mini_qwen2_config() -> QwenImage2Config {
        QwenImage2Config {
            variant: QwenImage2Variant::Custom,
            patch_size: 1,
            in_channels: 8,
            out_channels: 8,
            num_layers: 2,
            num_attention_heads: 2,
            attention_head_dim: 16,
            context_in_dim: 32,
            timestep_embed_dim: 16,
            mlp_ratio: 2,
            axes_dims_rope: [4, 6, 6],
            eps: 1e-6,
            causal_condition: true,
        }
    }

    #[test]
    fn validate_canvas_dimensions_enforces_multiple_of_32() {
        assert_eq!(validate_canvas_dimensions(1024, 1024).unwrap(), (64, 64));
        assert_eq!(validate_canvas_dimensions(2048, 2048).unwrap(), (128, 128));
        assert!(validate_canvas_dimensions(1008, 1024).is_err());
        assert!(validate_canvas_dimensions(0, 1024).is_err());
    }

    #[test]
    fn load_parity_inputs_handles_f32_and_bf16_and_sigmas() {
        let dir = std::env::temp_dir().join(format!("qwen2_parity_input_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let (img_tokens, in_c, txt_tokens, txt_c) = (4usize, 64usize, 3usize, 16usize);
        let lat_f32: Vec<u8> = (0..(img_tokens * in_c))
            .flat_map(|i| ((i as f32) * 0.01).to_le_bytes())
            .collect();
        fs::write(dir.join("latents.f32"), &lat_f32).unwrap();

        let txt_bf16: Vec<u8> = (0..(txt_tokens * txt_c))
            .flat_map(|i| f32_to_bf16_bits((i as f32) * -0.02).to_le_bytes())
            .collect();
        fs::write(dir.join("prompt_embeds.bf16"), &txt_bf16).unwrap();
        fs::write(dir.join("sigmas.json"), b"[1.0, 0.5, 0.0]").unwrap();

        let loaded = load_parity_inputs(&dir, img_tokens, in_c, txt_c, 8).unwrap();
        assert_eq!(loaded.latents_bf16.len(), img_tokens * in_c * 2);
        assert_eq!(loaded.txt_tokens, txt_tokens);
        assert_eq!(loaded.prompt_embeds_bf16, txt_bf16);
        assert_eq!(loaded.sigmas_override.as_deref(), Some(&[1.0, 0.5, 0.0][..]));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cpu_e2e_mini_qwen2_pipeline_deterministic_rewind_and_cancellation() {
        let cfg = mini_qwen2_config();
        let model = QwenImage2Model::new(cfg.clone());
        let manifest = model.manifest();
        assert_eq!(manifest.weights.len(), 9 + 2 * 9);
        assert_eq!(manifest.groups.len(), 1 + 2);

        let engine = Engine::cpu(SmArch::Sm89);
        let req = GenerateRequest::text_to_image(32, 32, 4).with_seed(123);

        let mut p1 = QwenImage2Pipeline::synthetic(Arc::clone(&engine), cfg.clone(), QuantLane::Bf16, 77, true)
            .unwrap()
            .with_scratch_bytes(4 * 1024 * 1024);
        assert_eq!(p1.family(), "qwen-image-2");
        assert!(p1.supports_task(TaskKind::TextToImage));
        assert!(p1.supports_task(TaskKind::ImageEdit));

        let mut cb1 = NoopCallbacks::new();
        let out1 = p1.generate(&req, &mut cb1).unwrap();
        let lat1 = out1.latents.as_ref().unwrap();
        assert_eq!(lat1.shape(), &[4, 8]); // 32x32 / 16 = 2x2 = 4 tokens, 8 channels
        let ctx_read = StepCtx::with_engine(Arc::clone(&engine), 4096).unwrap();
        let vals1 = lat1.to_host_f32(&ctx_read).unwrap();
        assert!(vals1.iter().all(|v| v.is_finite()));
        // 4 steps: step 0 extract (eager), step 1 warmup, step 2 capture, step 3 replay!
        assert_eq!(out1.telemetry.graph_captures, 2);
        assert_eq!(out1.telemetry.graph_replays, 2);
        assert_eq!(out1.telemetry.blocks_executed, 8);

        // Determinism check against a fresh pipeline instance.
        let mut p2 = QwenImage2Pipeline::synthetic(Arc::clone(&engine), cfg.clone(), QuantLane::Bf16, 77, true)
            .unwrap()
            .with_scratch_bytes(4 * 1024 * 1024);
        let mut cb2 = NoopCallbacks::new();
        let out2 = p2.generate(&req, &mut cb2).unwrap();
        let vals2 = out2.latents.as_ref().unwrap().to_host_f32(&ctx_read).unwrap();
        assert_eq!(vals1, vals2);

        // Cooperative cancellation stops execution immediately.
        let cancel = Arc::new(AtomicBool::new(true));
        let mut cb_cancel = NoopCallbacks::with_cancel(cancel);
        assert!(p2.generate(&req, &mut cb_cancel).is_err());
    }

    #[test]
    fn interleaved_reference_prefix_block_causal_kv_cache_and_padded_prompt_parity() {
        let cfg = mini_qwen2_config();
        let engine = Engine::cpu(SmArch::Sm89);
        let in_c = cfg.packed_in_channels() as usize;
        let ctx_c = cfg.context_in_dim as usize;

        // Prompt has 5 slots: [text0, text1, img_pad(ref0 2x2=4 toks), text3, img_pad(ref1 2x2=4 toks), text5]
        let image_pad_mask = [false, false, true, false, true, false];
        let prompt_tokens = image_pad_mask.len();
        let ref_grids = [(2u32, 2u32), (2u32, 2u32)]; // 4 + 4 = 8 reference latent tokens
        let target_grid = (2u32, 2u32); // 32x32 -> 4 target tokens

        // Verify layout scatter runs & block-causal segments.
        let layout = build_joint_layout(
            prompt_tokens,
            target_grid,
            &ref_grids,
            Some(&image_pad_mask),
            None,
            cfg.axes_dims_rope,
        )
        .unwrap();
        assert_eq!(layout.prefix_len, 2 + 4 + 1 + 4 + 1); // 12 prefix tokens
        assert_eq!(layout.total_len, 16);
        assert_eq!(
            layout.prefix_runs,
            vec![
                PrefixScatterRun::Text { src_start: 0, len: 2 },
                PrefixScatterRun::ReferenceImage { src_start: 0, len: 4 },
                PrefixScatterRun::Text { src_start: 3, len: 1 },
                PrefixScatterRun::ReferenceImage { src_start: 4, len: 4 },
                PrefixScatterRun::Text { src_start: 5, len: 1 },
            ]
        );
        assert_eq!(
            layout.token_metadata.prefix_segments,
            vec![
                PrefixSegment { start: 0, end: 2, is_text: true },
                PrefixSegment { start: 2, end: 6, is_text: false },
                PrefixSegment { start: 6, end: 7, is_text: true },
                PrefixSegment { start: 7, end: 11, is_text: false },
                PrefixSegment { start: 11, end: 12, is_text: true },
            ]
        );

        let lat_bf16 = deterministic_bf16_vec(101, 4 * in_c, 0.8);
        let prompt_bf16 = deterministic_bf16_vec(202, prompt_tokens * ctx_c, 0.3);
        let refs_bf16 = deterministic_bf16_vec(303, 8 * in_c, 0.5);
        let sigmas = [1.0, 0.6, 0.25, 0.0];

        // 1. Unpadded GPU-resident KV-cache run.
        let mut p_gpu = QwenImage2Pipeline::synthetic(Arc::clone(&engine), cfg.clone(), QuantLane::Bf16, 42, true)
            .unwrap()
            .with_scratch_bytes(4 * 1024 * 1024);
        let mut cb = NoopCallbacks::new();
        let (out_gpu, _, _, kv_gpu) = p_gpu
            .denoise_with_options(
                &lat_bf16,
                &prompt_bf16,
                32,
                32,
                prompt_tokens,
                &sigmas,
                QuantPolicy::force_bf16(),
                AttentionPolicy::auto(),
                &Qwen2DenoiseOptions {
                    reference_latents_bf16: Some(&refs_bf16),
                    reference_grids: &ref_grids,
                    image_pad_mask: Some(&image_pad_mask),
                    ..Qwen2DenoiseOptions::default()
                },
                &mut cb,
            )
            .unwrap();
        assert_eq!(kv_gpu.prefix_len, 12);

        // 2. Host-offloaded KV-cache run must match GPU-resident bit-for-bit!
        let mut p_off = QwenImage2Pipeline::synthetic(Arc::clone(&engine), cfg.clone(), QuantLane::Bf16, 42, true)
            .unwrap()
            .with_scratch_bytes(4 * 1024 * 1024);
        let (out_off, _, _, kv_off) = p_off
            .denoise_with_options(
                &lat_bf16,
                &prompt_bf16,
                32,
                32,
                prompt_tokens,
                &sigmas,
                QuantPolicy::force_bf16(),
                AttentionPolicy::auto(),
                &Qwen2DenoiseOptions {
                    reference_latents_bf16: Some(&refs_bf16),
                    reference_grids: &ref_grids,
                    image_pad_mask: Some(&image_pad_mask),
                    force_host_kv_offload: true,
                    ..Qwen2DenoiseOptions::default()
                },
                &mut cb,
            )
            .unwrap();
        assert_eq!(kv_off.placement, PrefixKvPlacement::HostOffloaded);

        // 3. Padded-prompt fallback (`encoder_hidden_states_mask = all true`) runs full joint pass
        //    every step and must match unpadded KV-cache within BF16 rounding!
        let all_valid = [true; 6];
        let mut p_joint = QwenImage2Pipeline::synthetic(Arc::clone(&engine), cfg.clone(), QuantLane::Bf16, 42, true)
            .unwrap()
            .with_scratch_bytes(4 * 1024 * 1024);
        let (out_joint, _, tel_joint, _) = p_joint
            .denoise_with_options(
                &lat_bf16,
                &prompt_bf16,
                32,
                32,
                prompt_tokens,
                &sigmas,
                QuantPolicy::force_bf16(),
                AttentionPolicy::auto(),
                &Qwen2DenoiseOptions {
                    reference_latents_bf16: Some(&refs_bf16),
                    reference_grids: &ref_grids,
                    image_pad_mask: Some(&image_pad_mask),
                    encoder_hidden_states_mask: Some(&all_valid),
                    ..Qwen2DenoiseOptions::default()
                },
                &mut cb,
            )
            .unwrap();
        assert_eq!(tel_joint.graph_captures, 0);

        let ctx_read = StepCtx::with_engine(Arc::clone(&engine), 4096).unwrap();
        let v_gpu = out_gpu.to_host_f32(&ctx_read).unwrap();
        let v_off = out_off.to_host_f32(&ctx_read).unwrap();
        let v_joint = out_joint.to_host_f32(&ctx_read).unwrap();
        assert_eq!(v_gpu, v_off);
        for (a, b) in v_gpu.iter().zip(v_joint.iter()) {
            assert!((a - b).abs() < 1e-2, "KV-cache vs full joint mismatch: {a} vs {b}");
        }

        // 4. Masking out a padded text slot (`text5` -> false) must make target output invariant
        //    to arbitrary garbage placed in `prompt_embeds[5]`!
        let masked_valid = [true, true, true, true, true, false];
        let mut prompt_mutated = prompt_bf16.clone();
        let row5_start = 5 * ctx_c * 2;
        for byte_pair in prompt_mutated[row5_start..row5_start + ctx_c * 2]
            .as_chunks_mut::<2>()
            .0
        {
            *byte_pair = f32_to_bf16_bits(42.0).to_le_bytes();
        }
        let (out_m1, _, _, _) = p_joint
            .denoise_with_options(
                &lat_bf16,
                &prompt_bf16,
                32,
                32,
                prompt_tokens,
                &sigmas,
                QuantPolicy::force_bf16(),
                AttentionPolicy::auto(),
                &Qwen2DenoiseOptions {
                    reference_latents_bf16: Some(&refs_bf16),
                    reference_grids: &ref_grids,
                    image_pad_mask: Some(&image_pad_mask),
                    encoder_hidden_states_mask: Some(&masked_valid),
                    ..Qwen2DenoiseOptions::default()
                },
                &mut cb,
            )
            .unwrap();
        let (out_m2, _, _, _) = p_joint
            .denoise_with_options(
                &lat_bf16,
                &prompt_mutated,
                32,
                32,
                prompt_tokens,
                &sigmas,
                QuantPolicy::force_bf16(),
                AttentionPolicy::auto(),
                &Qwen2DenoiseOptions {
                    reference_latents_bf16: Some(&refs_bf16),
                    reference_grids: &ref_grids,
                    image_pad_mask: Some(&image_pad_mask),
                    encoder_hidden_states_mask: Some(&masked_valid),
                    ..Qwen2DenoiseOptions::default()
                },
                &mut cb,
            )
            .unwrap();
        let vm1 = out_m1.to_host_f32(&ctx_read).unwrap();
        let vm2 = out_m2.to_host_f32(&ctx_read).unwrap();
        assert_eq!(vm1, vm2, "masked padded text token leaked into target prediction");

        // 5. Verify reference image segment is bidirectional (token 2 attends to token 5), while
        //    text segment is strictly causal (token 0 does NOT attend to token 1).
        let to_bf16 = |vals: &[f32]| -> Vec<u8> {
            vals.iter().flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes()).collect()
        };
        let from_bf16 = |raw: &[u8]| -> Vec<f32> {
            raw.as_chunks::<2>()
                .0
                .iter()
                .map(|&c| strassen::scheduler::bf16_bits_to_f32(u16::from_le_bytes(c)))
                .collect()
        };
        // 4 tokens, 1 head, head_dim=2: [tok0, tok1, tok2, tok3].
        // Query at tok0 and tok2 is [1, 0]; keys strongly prefer later token [10, 0] with value [99, 0].
        let q = to_bf16(&[1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
        let k = to_bf16(&[0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0, 0.0]);
        let v = to_bf16(&[1.0, 0.0, 99.0, 0.0, 2.0, 0.0, 77.0, 0.0]);
        // Text segment [0..2] (causal): tok0 cannot see tok1 -> value must be 1.0!
        let text_out = from_bf16(&block_causal_sdpa_segment_bf16(&q, &k, &v, 0, 2, 2, 1, 2, true, None));
        assert!((text_out[0] - 1.0).abs() < 0.05);
        // Reference image segment [2..4] (bidirectional over 0..4): tok2 CAN see tok3 (and tok1)!
        let ref_out = from_bf16(&block_causal_sdpa_segment_bf16(&q, &k, &v, 2, 4, 4, 1, 2, false, None));
        assert!(ref_out[0] > 50.0, "reference image token failed to attend bidirectionally: {}", ref_out[0]);
    }

    #[test]
    fn img2img_start_strength_truncation_and_fun_acc_pdd_stacked_loras_e2e() {
        let cfg = mini_qwen2_config();
        let engine = Engine::cpu(SmArch::Sm89);
        let in_c = cfg.packed_in_channels() as usize;
        let ctx_c = cfg.context_in_dim as usize;
        let d = cfg.hidden_dim() as usize;

        // 1. Verify exact img2img schedule truncation rules.
        let base_sigmas = [1.0, 0.75, 0.5, 0.25, 0.0];
        let (first_full, s_full) = truncate_img2img_schedule(&base_sigmas, 1.0).unwrap();
        assert_eq!(first_full, 0);
        assert_eq!(s_full, base_sigmas);

        let (first_mid, s_mid) = truncate_img2img_schedule(&base_sigmas, 0.6).unwrap();
        assert_eq!(first_mid, 1);
        assert_eq!(s_mid, vec![0.6, 0.5, 0.25, 0.0]);

        let (first_zero, s_zero) = truncate_img2img_schedule(&base_sigmas, 0.0).unwrap();
        assert_eq!(first_zero, 3);
        assert_eq!(s_zero, vec![0.0, 0.0]);
        assert!(truncate_img2img_schedule(&base_sigmas, 1.5).is_err());

        // 2. Build Fun Acc 4-step PDD overlay + Restore LoRA (with unfit `proj_out`) + caller LoRA!
        let fun_acc = crate::pdd::FunAccPddOverlay::synthetic(&cfg, 2, 2.0, 1.0, 901).unwrap();
        let restore_raw = strassen::adapter::LoraAdapter::from_layers(
            "restore",
            strassen::adapter::LoraFormat::StandardLora,
            0.75,
            vec![
                strassen::adapter::LoraLayerDelta::new(
                    "transformer_blocks.0.attn.to_q",
                    d,
                    d,
                    2,
                    2.0,
                    vec![0.05_f32; 2 * d],
                    vec![0.05_f32; d * 2],
                    None,
                    strassen::adapter::LoraFormat::StandardLora,
                )
                .unwrap(),
                strassen::adapter::LoraLayerDelta::new(
                    "proj_out",
                    d,
                    in_c,
                    2,
                    2.0,
                    vec![0.05_f32; 2 * d],
                    vec![0.05_f32; in_c * 2],
                    None,
                    strassen::adapter::LoraFormat::StandardLora,
                )
                .unwrap(),
            ],
        );
        let restore = crate::pdd::RestoreLoraOverlay::from_adapter_filtered(
            crate::pdd::QWEN2_RESTORE_LORA_DEFAULT_REF,
            restore_raw,
            &cfg,
        )
        .unwrap();
        assert_eq!(restore.unfit, vec!["proj_out".to_owned()]);
        assert_eq!(restore.warnings.len(), 1);

        let caller = strassen::adapter::LoraAdapter::from_layers(
            "caller",
            strassen::adapter::LoraFormat::StandardLora,
            0.5,
            vec![
                strassen::adapter::LoraLayerDelta::new(
                    "transformer_blocks.1.img_mlp.out",
                    cfg.mlp_hidden_dim() as usize,
                    d,
                    2,
                    2.0,
                    vec![0.04_f32; 2 * cfg.mlp_hidden_dim() as usize],
                    vec![0.04_f32; d * 2],
                    None,
                    strassen::adapter::LoraFormat::StandardLora,
                )
                .unwrap(),
            ],
        );

        let stack = Qwen2AdapterStack::empty()
            .with_turbo(fun_acc)
            .with_restore(restore)
            .with_caller_lora(caller);
        assert_eq!(stack.compose_lora_set().len(), 3);

        let mut pipe_pdd = QwenImage2Pipeline::synthetic(Arc::clone(&engine), cfg.clone(), QuantLane::Bf16, 55, true)
            .unwrap()
            .with_scratch_bytes(4 * 1024 * 1024)
            .with_adapters(stack);
        let mut pipe_base = QwenImage2Pipeline::synthetic(Arc::clone(&engine), cfg.clone(), QuantLane::Bf16, 55, true)
            .unwrap()
            .with_scratch_bytes(4 * 1024 * 1024);

        let noise_bf16 = deterministic_bf16_vec(701, 4 * in_c, 0.8);
        let start_bf16 = deterministic_bf16_vec(702, 4 * in_c, 0.4);
        let prompt_bf16 = deterministic_bf16_vec(703, 6 * ctx_c, 0.25);
        let mut cb = NoopCallbacks::new();

        // Full 4-step PDD run returns DType::F32 latent state and diverges cleanly from unadapted base!
        let (pdd_lat, pdd_ms, _, _) = pipe_pdd
            .denoise_with_options(
                &noise_bf16,
                &prompt_bf16,
                32,
                32,
                6,
                &QWEN2_FUN_ACC_SIGMAS,
                QuantPolicy::force_bf16(),
                AttentionPolicy::auto(),
                &Qwen2DenoiseOptions::default(),
                &mut cb,
            )
            .unwrap();
        assert_eq!(pdd_lat.dtype(), DType::F32);
        assert_eq!(pdd_ms.len(), 4);

        let (base_lat, _, _, _) = pipe_base
            .denoise(
                &noise_bf16,
                &prompt_bf16,
                32,
                32,
                6,
                &QWEN2_FUN_ACC_SIGMAS,
                QuantPolicy::force_bf16(),
                AttentionPolicy::auto(),
                &mut cb,
            )
            .unwrap();
        assert_eq!(base_lat.dtype(), DType::Bf16);

        let ctx_read = StepCtx::with_engine(Arc::clone(&engine), 4096).unwrap();
        let v_pdd = pdd_lat.to_host_f32(&ctx_read).unwrap();
        let v_base = base_lat.to_host_f32(&ctx_read).unwrap();
        assert!(v_pdd.iter().all(|v| v.is_finite()));
        assert_ne!(v_pdd, v_base, "PDD heads + stacked LoRAs must alter output");

        // Img2Img with `strength = 0.8` on Fun Acc sigmas skips step 0 (`1.0 > 0.8`), runs 3 steps
        // starting at head index `first = 0` or `1` (`first = max(2 - 1, 0) = 1` for 0.8 since 1.0 & 0.917 > 0.8!).
        let (img2img_lat, img2img_ms, _, _) = pipe_pdd
            .denoise_with_options(
                &noise_bf16,
                &prompt_bf16,
                32,
                32,
                6,
                &QWEN2_FUN_ACC_SIGMAS,
                QuantPolicy::force_bf16(),
                AttentionPolicy::auto(),
                &Qwen2DenoiseOptions {
                    start_latents_bf16: Some(&start_bf16),
                    strength: 0.8,
                    ..Qwen2DenoiseOptions::default()
                },
                &mut cb,
            )
            .unwrap();
        assert_eq!(img2img_lat.dtype(), DType::F32);
        assert_eq!(img2img_ms.len(), 3);
        assert!(img2img_lat.to_host_f32(&ctx_read).unwrap().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn wired_qwen_image_21_vae_encode_denoise_decode_and_keep_unchanged() {
        use crate::vae::{QwenImage21VaeConfig, QwenImageVaeVariant};

        let engine = Engine::cpu(SmArch::Sm89);
        // Tiny 2-stage residual RGBA VAE (`scale = 2x2 = 4`, `z_dim = 8`) paired with mini DiT (`in_c = 8`).
        let vae_cfg = QwenImage21VaeConfig {
            variant: QwenImageVaeVariant::Custom,
            in_channels: 4,
            out_channels: 4,
            z_dim: 8,
            base_dim: 8,
            decoder_base_dim: 8,
            dim_mult: vec![1, 2, 2],
            num_res_blocks: 1,
            temperal_downsample: vec![false, false],
            is_residual: true,
            conv_weights_2d: true,
            patch_size: None,
            norm_eps: crate::QWEN2_VAE_RMS_NORM_EPS,
            latents_mean: vec![0.0; 8],
            latents_std: vec![1.0; 8],
        };
        let vae_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 33);
        let vae = Arc::new(QwenImage21Vae::load(vae_cfg, &vae_loader).unwrap());

        let dit_cfg = mini_qwen2_config();
        let mut pipe = QwenImage2Pipeline::synthetic(Arc::clone(&engine), dit_cfg.clone(), QuantLane::Bf16, 44, false)
            .unwrap()
            .with_scratch_bytes(8 * 1024 * 1024)
            .with_vae(vae);

        // 8x8 RGBA reference image (VAE scale=4 -> 2x2=4 latent tokens, matching 32x32 DiT canvas 2x2=4 tokens!).
        let src = SourceImage::rgb8(8, 8, vec![180u8; 8 * 8 * 3]).unwrap();
        let (ref_grids, ref_latents) = pipe.encode_reference_images(&[&src]).unwrap();
        assert_eq!(ref_grids, vec![(2, 2)]);
        assert_eq!(ref_latents.len(), 4 * 8 * 2);

        let start_lat = pipe.encode_canvas(&src).unwrap();
        assert_eq!(start_lat, ref_latents);

        let noise = deterministic_bf16_vec(55, 4 * 8, 0.5);
        let prompt = deterministic_bf16_vec(56, 3 * 32, 0.2);
        let mut cb = NoopCallbacks::new();
        let (lat, _, _, _) = pipe
            .denoise_with_options(
                &noise,
                &prompt,
                32,
                32,
                3,
                &[1.0, 0.5, 0.0],
                QuantPolicy::force_bf16(),
                AttentionPolicy::auto(),
                &Qwen2DenoiseOptions {
                    reference_latents_bf16: Some(&ref_latents),
                    reference_grids: &ref_grids,
                    image_pad_mask: Some(&[false, true, false]),
                    start_latents_bf16: Some(&start_lat),
                    strength: 0.7,
                    ..Qwen2DenoiseOptions::default()
                },
                &mut cb,
            )
            .unwrap();

        let (decoded, kept) = pipe
            .decode_with_keep_unchanged(
                &lat,
                8,
                8,
                Some(&src),
                Some(&KeepUnchangedConfig {
                    measure_side: 16,
                    ..KeepUnchangedConfig::default()
                }),
                None,
            )
            .unwrap();
        assert_eq!((decoded.width, decoded.height), (8, 8));
        assert!(kept.is_some());
    }

    #[test]
    fn qwen2_mlp_swiglu_split_prologue_matches_unfused_exact() {
        let engine = Engine::cpu(SmArch::Sm89);
        let cfg = mini_qwen2_config();
        let pipe = QwenImage2Pipeline::synthetic(Arc::clone(&engine), cfg.clone(), QuantLane::Bf16, 77, false)
            .unwrap()
            .with_scratch_bytes(4 * 1024 * 1024);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap();

        let d = cfg.hidden_dim() as usize;
        let x_bytes = deterministic_bf16_vec(88, 6 * d, 0.5);
        let x = ctx.from_host_bf16(&x_bytes, [6, d]).unwrap();

        let blk = pipe.weights.blocks.get(0).unwrap();
        let prep = Linear::prepare_int8_input(&ctx, &x, &[&blk.gate_layer, &blk.mlp_proj]).unwrap();
        let gate_p = blk.gate_layer.forward_prepared(&ctx, &prep).unwrap();
        let up_p = blk.mlp_proj.forward_prepared(&ctx, &prep).unwrap();
        let fused = blk
            .mlp_out
            .forward_swiglu_split(&ctx, &gate_p, &up_p)
            .unwrap()
            .to_host_f32(&ctx)
            .unwrap();

        let gate = blk.gate_layer.forward(&ctx, &x).unwrap();
        let up = blk.mlp_proj.forward(&ctx, &x).unwrap();
        let act = strassen::nn::swiglu_split(&ctx, &gate, &up).unwrap();
        let unfused = blk.mlp_out.forward(&ctx, &act).unwrap().to_host_f32(&ctx).unwrap();

        assert_eq!(fused, unfused);
    }
}
