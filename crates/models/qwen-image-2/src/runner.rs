//! Strassen v1 Qwen-Image 2.1 (`QwenImage21Transformer2DModel`) model weights, 32-block MMDiT
//! forward pass, `strassen::model::Pipeline`, and unified CPU/CUDA benchmark runner.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use strassen::adapter::{AttentionPolicy, QuantPolicy};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::kernels::QuantLane;
use strassen::model::{GenerateOutput, GenerateRequest, Pipeline, RunCallbacks, TaskKind};
use strassen::models::ModelFamily;
use strassen::nn::{
    AttnSpec, Attention, GateMode, KvCacheOp, LayerNorm, Linear, RMSNorm, RopeLayout, RopeTable,
    add_in_place, cat, euler_step_in_place, gate_residual_in_place_with_mode, gelu_tanh, silu,
    swiglu,
};
use strassen::ops::{AttnBackend, BenchWeightLane};
use strassen::scheduler::f32_to_bf16_bits;
use strassen::tensor::{LatentStats, summarize_bf16_latent};
use strassen::v1::graph::{StepGraph, geometry_hash};
use strassen::v1::tensor::{DType, Tensor};
use strassen::v1::weights::{PinnedModule, StreamedBlocks, WeightLoader};

use crate::{
    PrefixKvCacheSpec, QWEN2_FUN_ACC_SIGMAS, QWEN2_SIZE_MULTIPLE, QWEN2_VAE_SCALE_FACTOR,
    QwenImage2Config, QwenImage2Error, QwenImage2Model, QwenImage2SchedulerConfig, Result,
    build_qwen2_schedule, build_t2i_layout_and_rope, causal_sdpa_segment_bf16,
    qwen2_model_timestep, tanh_bf16_inplace, timestep_sinusoidal_bf16, zero_center_rms_norm_bf16,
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
                txt_norm: txt.rms_norm("text_norm", ctx_c, eps)?,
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

/// Per-step target/prefix modulation vectors (`[D]` each) plus shared zero shift `[D]`.
struct StepModulation {
    zero_shift: Tensor,
    scale1_t: Tensor,
    gate1_t: Tensor,
    scale2_t: Tensor,
    gate2_t: Tensor,
    scale1_p: Tensor,
    gate1_p: Tensor,
    scale2_p: Tensor,
    gate2_p: Tensor,
    norm_out_scale: Tensor,
    gate_mode: GateMode,
}

impl QwenImage2Block {
    /// Step-0 joint `[prefix; target]` block forward pass with prefix K/V cache extraction.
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
        k_cache_out: &mut Tensor,
        v_cache_out: &mut Tensor,
    ) -> strassen::Result<()> {
        let p_len = h_prefix.dim(0)?;
        let t_len = h_target.dim(0)?;
        let s_total = p_len + t_len;
        let ln = LayerNorm::no_affine(self.hidden_dim, self.eps);

        ctx.scope(|s| {
            let n_p = ln.forward_adaln(s, h_prefix, &m.zero_shift, &m.scale1_p)?;
            let n_t = ln.forward_adaln(s, h_target, &m.zero_shift, &m.scale1_t)?;
            let n_all = cat(s, &[&n_p, &n_t], 0)?;

            let mut q = self
                .to_q
                .forward(s, &n_all)?
                .view([1, s_total, self.attn.heads, self.attn.head_dim])?;
            let mut k = self
                .to_k
                .forward(s, &n_all)?
                .view([1, s_total, self.attn.heads, self.attn.head_dim])?;
            let v = self
                .to_v
                .forward(s, &n_all)?
                .view([1, s_total, self.attn.heads, self.attn.head_dim])?;
            rope_full.apply_qk_in_place(s, &mut q, &mut k, Some(&self.norm_q), Some(&self.norm_k))?;

            let q_p = q.narrow(1, 0, p_len)?;
            let k_p = k.narrow(1, 0, p_len)?;
            let v_p = v.narrow(1, 0, p_len)?;

            // Causal prefix attention + prefix K/V cache extraction.
            let attn_p = if s.engine().is_cuda() {
                // CUDA sidecar lacks causal SDPA mask: run exact host causal SDPA on short prefix.
                let q_b = q_p.contiguous(s)?.to_host_bytes(s)?;
                let k_b = k_p.contiguous(s)?.to_host_bytes(s)?;
                let v_b = v_p.contiguous(s)?.to_host_bytes(s)?;
                *k_cache_out = s.from_host_bf16(&k_b, k_p.dim_vec())?;
                *v_cache_out = s.from_host_bf16(&v_b, v_p.dim_vec())?;
                let out_b = causal_sdpa_segment_bf16(
                    &q_b,
                    &k_b,
                    &v_b,
                    0,
                    p_len,
                    self.attn.heads,
                    self.attn.head_dim,
                );
                s.from_host_bf16(&out_b, [1, p_len, self.attn.heads, self.attn.head_dim])?
            } else {
                self.attn.forward(
                    s,
                    &q_p,
                    &k_p,
                    &v_p,
                    AttnSpec::new()
                        .with_layer(idx)
                        .with_step(0)
                        .with_total_steps(total_steps)
                        .with_causal(true)
                        .with_kv_cache(KvCacheOp::Extract {
                            k_out: k_cache_out,
                            v_out: v_cache_out,
                        }),
                )?
            };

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
                m.gate_mode,
            )?;
            gate_residual_in_place_with_mode(
                s,
                h_target,
                &proj.narrow(0, p_len, t_len)?,
                Some(&m.gate1_t),
                m.gate_mode,
            )?;

            // SwiGLU MLP branch (separate gate_layer & proj -> cat -> swiglu).
            let m_p = ln.forward_adaln(s, h_prefix, &m.zero_shift, &m.scale2_p)?;
            let m_t = ln.forward_adaln(s, h_target, &m.zero_shift, &m.scale2_t)?;
            let m_all = cat(s, &[&m_p, &m_t], 0)?;
            let gate = self.gate_layer.forward(s, &m_all)?;
            let up = self.mlp_proj.forward(s, &m_all)?;
            let act = swiglu(s, &cat(s, &[&gate, &up], -1)?, true)?;
            let mlp = self.mlp_out.forward(s, &act)?;

            gate_residual_in_place_with_mode(
                s,
                h_prefix,
                &mlp.narrow(0, 0, p_len)?,
                Some(&m.gate2_p),
                m.gate_mode,
            )?;
            gate_residual_in_place_with_mode(
                s,
                h_target,
                &mlp.narrow(0, p_len, t_len)?,
                Some(&m.gate2_t),
                m.gate_mode,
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
            let n = ln.forward_adaln(s, h_target, &m.zero_shift, &m.scale1_t)?;
            let mut q = self
                .to_q
                .forward(s, &n)?
                .view([1, t_len, self.attn.heads, self.attn.head_dim])?;
            let mut k = self
                .to_k
                .forward(s, &n)?
                .view([1, t_len, self.attn.heads, self.attn.head_dim])?;
            let v = self
                .to_v
                .forward(s, &n)?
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
            gate_residual_in_place_with_mode(s, h_target, &proj, Some(&m.gate1_t), m.gate_mode)?;

            let n2 = ln.forward_adaln(s, h_target, &m.zero_shift, &m.scale2_t)?;
            let gate = self.gate_layer.forward(s, &n2)?;
            let up = self.mlp_proj.forward(s, &n2)?;
            let act = swiglu(s, &cat(s, &[&gate, &up], -1)?, true)?;
            let mlp = self.mlp_out.forward(s, &act)?;
            gate_residual_in_place_with_mode(s, h_target, &mlp, Some(&m.gate2_t), m.gate_mode)
        })
    }
}

// ============================================================================
// Standard `strassen::model::Pipeline` Implementation (`QwenImage2Pipeline`)
// ============================================================================

/// End-to-end Qwen-Image 2.1 pipeline built cleanly on `strassen::v1` (CPU & CUDA).
pub struct QwenImage2Pipeline {
    engine: Arc<Engine>,
    weights: QwenImage2Weights,
    variant_label: String,
    use_graphs: bool,
    scratch_bytes: usize,
}

impl QwenImage2Pipeline {
    pub fn new(engine: Arc<Engine>, weights: QwenImage2Weights, use_graphs: bool) -> Self {
        let model = QwenImage2Model::new(weights.config.clone());
        let variant_label = strassen::models::DitArchitecture::variant_name(&model);
        Self {
            engine,
            weights,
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

    pub fn config(&self) -> &QwenImage2Config {
        &self.weights.config
    }

    /// Run a complete multi-step denoising pass with explicit initial latents, prompt embeddings,
    /// and sigma schedule, returning final denoised latents plus per-step timing telemetry.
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

        let mut ctx = StepCtx::with_engine(Arc::clone(&self.engine), self.scratch_bytes)?
            .with_quant_policy(quant_policy)
            .with_attn_policy(attn_policy)
            .with_cancel(cb.cancel_token());

        let mut latents = ctx.from_host_bf16(latents_bf16, [img_tokens, in_c])?;
        let (_, cos_vec, sin_vec) = build_t2i_layout_and_rope(txt_tokens, rows, cols, cfg.axes_dims_rope)
            .map_err(|e| strassen::Error::Config(e.to_string()))?;
        let s_total = txt_tokens + img_tokens;
        let rope_full = RopeTable::from_cos_sin(
            ctx.from_host_f32(&cos_vec, [s_total, hd / 2])?,
            ctx.from_host_f32(&sin_vec, [s_total, hd / 2])?,
            hd,
            RopeLayout::Interleaved,
        )?;
        let rope_target = rope_full.slice(txt_tokens..s_total)?;

        // Project text prefix once on Step 0 (`ZeroCenterRMSNorm -> in_layer -> GELU(tanh) -> out_layer`).
        let mut h_prefix = ctx.alloc_persistent([txt_tokens, d], DType::Bf16)?;
        {
            #[cfg(feature = "cuda")]
            let _pin = self.weights.pinned.acquire_pin(&ctx)?;
            if ctx.engine().is_cuda() {
                let w_bytes = self
                    .weights
                    .pinned
                    .txt_norm
                    .weight
                    .as_ref()
                    .unwrap()
                    .as_tensor()
                    .to_host_bytes(&ctx)?;
                let normed = zero_center_rms_norm_bf16(
                    prompt_embeds_bf16,
                    &w_bytes,
                    txt_tokens,
                    ctx_c,
                    cfg.eps,
                );
                let txt_normed_t = ctx.from_host_bf16(&normed, [txt_tokens, ctx_c])?;
                ctx.scope(|s| {
                    let h1 = self.weights.pinned.txt_in_layer.forward(s, &txt_normed_t)?;
                    let h2 = gelu_tanh(s, &h1)?;
                    self.weights
                        .pinned
                        .txt_out_layer
                        .forward_into(s, &h2, &mut h_prefix)
                })?;
            } else {
                let x_txt = ctx.from_host_bf16(prompt_embeds_bf16, [txt_tokens, ctx_c])?;
                ctx.scope(|s| {
                    let mut combined = self.weights.pinned.txt_norm.forward(s, &x_txt)?;
                    let unit = RMSNorm::no_affine(ctx_c, cfg.eps).forward(s, &x_txt)?;
                    add_in_place(s, &mut combined, &unit)?;
                    let h1 = self.weights.pinned.txt_in_layer.forward(s, &combined)?;
                    let h2 = gelu_tanh(s, &h1)?;
                    self.weights
                        .pinned
                        .txt_out_layer
                        .forward_into(s, &h2, &mut h_prefix)
                })?;
            }
        }

        let mut h_target = ctx.alloc_persistent([img_tokens, d], DType::Bf16)?;
        let mut mod_buf = ctx.alloc_persistent([2, 4 * d], DType::Bf16)?;
        let mut norm_out_all = ctx.alloc_persistent([2, d], DType::Bf16)?;
        let zero_shift = ctx.from_host_f32_as_bf16(&vec![0.0f32; d], [d])?;
        let mut k_caches: Vec<Tensor> = (0..cfg.num_layers)
            .map(|_| ctx.alloc_persistent([1, txt_tokens, heads, hd], DType::Bf16))
            .collect::<strassen::Result<_>>()?;
        let mut v_caches: Vec<Tensor> = (0..cfg.num_layers)
            .map(|_| ctx.alloc_persistent([1, txt_tokens, heads, hd], DType::Bf16))
            .collect::<strassen::Result<_>>()?;

        let mut step_graph = StepGraph::new(self.use_graphs);
        let gh = geometry_hash(&[1, img_tokens, txt_tokens, d]);
        let num_steps = sigmas.len().saturating_sub(1);
        let mut per_step_ms = Vec::with_capacity(num_steps);

        for (step_idx, win) in sigmas.windows(2).enumerate() {
            ctx.check_cancelled()?;
            let step_t0 = Instant::now();
            ctx.begin_step();

            let (sigma, sigma_next) = (win[0], win[1]);
            let t_model = qwen2_model_timestep(sigma);
            let dt = (sigma_next - sigma) as f32;
            let is_extract = step_idx == 0;

            // Step prefix: timestep MLP -> fixed persistent `mod_buf` & `norm_out_all` (stable VAs for StepGraph).
            let step_mod = {
                #[cfg(feature = "cuda")]
                let _pin = self.weights.pinned.acquire_pin(&ctx)?;

                let t_sin_bytes = timestep_sinusoidal_bf16(&[t_model, 0.0], t_c);
                let t_sin = ctx.from_host_bf16(&t_sin_bytes, [2, t_c])?;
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
                        .forward_into(s, &t2, &mut norm_out_all)
                })?;

                let row0 = mod_buf.narrow(0, 0, 1)?.squeeze(0)?;
                let row1 = mod_buf.narrow(0, 1, 1)?.squeeze(0)?;
                let gate_mode = if ctx.engine().is_cuda() {
                    // Replace only the 4 gate `[d]` slices in-place with exact `bf16(tanh(gate))`
                    // (zero each slice via `euler_step(-1.0)` then add exact tanh) to avoid BF16
                    // catastrophic cancellation while keeping `mod_buf`'s fixed VA for StepGraph.
                    let raw = mod_buf.to_host_bytes(&ctx)?;
                    let (rb, cb_len) = (4 * d * 2, d * 2);
                    for (row_idx, row_view) in [(0usize, &row0), (1usize, &row1)] {
                        let base = row_idx * rb;
                        for (col_off, byte_off) in [(d, cb_len), (3 * d, 3 * cb_len)] {
                            let mut slice_bytes =
                                raw[base + byte_off..base + byte_off + cb_len].to_vec();
                            tanh_bf16_inplace(&mut slice_bytes);
                            let exact_tanh = ctx.from_host_bf16(&slice_bytes, [d])?;
                            let mut gate_slice = row_view.narrow(0, col_off, d)?;
                            let prev_gate = gate_slice.clone();
                            euler_step_in_place(&ctx, &mut gate_slice, &prev_gate, -1.0)?;
                            add_in_place(&ctx, &mut gate_slice, &exact_tanh)?;
                        }
                    }
                    GateMode::Linear
                } else {
                    GateMode::Tanh
                };

                let norm_out_scale = norm_out_all.narrow(0, 0, 1)?.squeeze(0)?;
                self.weights
                    .pinned
                    .img_in
                    .forward_into(&ctx, &latents, &mut h_target)?;

                StepModulation {
                    zero_shift: zero_shift.clone(),
                    scale1_t: row0.narrow(0, 0, d)?,
                    gate1_t: row0.narrow(0, d, d)?,
                    scale2_t: row0.narrow(0, 2 * d, d)?,
                    gate2_t: row0.narrow(0, 3 * d, d)?,
                    scale1_p: row1.narrow(0, 0, d)?,
                    gate1_p: row1.narrow(0, d, d)?,
                    scale2_p: row1.narrow(0, 2 * d, d)?,
                    gate2_p: row1.narrow(0, 3 * d, d)?,
                    norm_out_scale,
                    gate_mode,
                }
            };

            if is_extract {
                self.weights.blocks.for_each(&mut ctx, None, |c, idx, blk| {
                    blk.forward_extract(
                        c,
                        idx,
                        num_steps,
                        &mut h_prefix,
                        &mut h_target,
                        &step_mod,
                        &rope_full,
                        &mut k_caches[idx],
                        &mut v_caches[idx],
                    )
                })?;
            } else {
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
                            &k_caches[idx],
                            &v_caches[idx],
                        )
                    },
                )?;
            }

            // Final scale-only LayerNorm + `proj_out` + Euler step.
            {
                #[cfg(feature = "cuda")]
                let _pin = self.weights.pinned.acquire_pin(&ctx)?;
                ctx.scope(|s| {
                    let ln_out = LayerNorm::no_affine(d, cfg.eps);
                    let normed = ln_out.forward_adaln(
                        s,
                        &h_target,
                        &step_mod.zero_shift,
                        &step_mod.norm_out_scale,
                    )?;
                    let pred = self.weights.pinned.proj_out.forward(s, &normed)?;
                    euler_step_in_place(s, &mut latents, &pred, dt)
                })?;
            }

            self.engine.sync_compute()?;
            if ctx.scratch().cursor() != 0 {
                return Err(strassen::Error::Schedule(format!(
                    "Qwen-Image-2 scratch arena leaked {} bytes at end of step {step_idx}",
                    ctx.scratch().cursor()
                )));
            }
            per_step_ms.push(step_t0.elapsed().as_secs_f64() * 1000.0);
            cb.on_progress(step_idx, num_steps, sigma);
        }

        let kv_spec =
            PrefixKvCacheSpec::for_config(&cfg, txt_tokens, Some(self.engine.vram_budget_bytes()));
        Ok((latents, per_step_ms, ctx.telemetry(), kv_spec))
    }
}

impl Pipeline for QwenImage2Pipeline {
    fn family(&self) -> ModelFamily {
        ModelFamily::QwenImage2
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
            QWEN2_FUN_ACC_SIGMAS.to_vec()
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

pub fn deterministic_bf16_vec(seed: u64, count: usize, scale: f32) -> Vec<u8> {
    let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut out = Vec::with_capacity(count * 2);
    for _ in 0..count {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let x = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
        let u = ((x >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
        out.extend_from_slice(&f32_to_bf16_bits(u * scale).to_le_bytes());
    }
    out
}

/// Run Qwen-Image 2.1 benchmark on a live CUDA `Engine` (zero raw pointers, 100% `strassen::v1`).
#[cfg(feature = "cuda")]
pub fn run_cuda_benchmark(cfg: &Qwen2BenchConfig) -> Result<Qwen2BenchReport> {
    use std::fs::File;
    use std::io::Write;

    use strassen::adapter::AttentionBackend;
    use strassen::engine::EngineConfig;
    use strassen::model::NoopCallbacks;
    use tensorfs::store::Checkpoint;

    use crate::PrefixKvPlacement;

    let init_t0 = Instant::now();
    if !cfg.synthetic && cfg.store_path.is_none() {
        return Err(QwenImage2Error::Config(
            "specify either --store <PATH> or --synthetic".into(),
        ));
    }
    if !cfg.use_vmm {
        return Err(strassen::Error::Unsupported(
            "--no-vmm requires EngineConfig::with_vmm_streaming (pending strassen v1 rename)".into(),
        )
        .into());
    }

    let mut eng_cfg = EngineConfig::new()
        .with_device(cfg.device)
        .with_sidecar_path(cfg.sidecar_path.clone());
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
    let (final_lat, per_step_ms, telemetry, kv_spec) = pipe.denoise(
        &latents_bf16,
        &prompt_bf16,
        cfg.width,
        cfg.height,
        txt_tokens,
        &sigmas,
        quant_policy,
        attn_policy,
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

    use strassen::kernels::SmArch;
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
        assert_eq!(p1.family(), ModelFamily::QwenImage2);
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
}
