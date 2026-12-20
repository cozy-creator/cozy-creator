//! HiDream-O1-Image declarative Strassen v1 weights & decoder forward pass (`758` loaded keys).
//!
//! Weight residency partition:
//! 1. `embed_tokens` (`1` key, `1.16 GiB`): stage-scoped [`PinnedModule`] — pinned only during
//!    prefix embedding lookup, unpinned before denoising.
//! 2. `visual` (`351` keys, `1.07 GiB`): optional stage-scoped [`PinnedModule`] — never loaded
//!    on T2I, pinned only during reference vision encoding on I2I.
//! 3. `denoise_heads` (`10` keys, `0.07 GiB`): [`PinnedModule`] holding `norm`, `t_embedder1`,
//!    `x_embedder`, and `final_layer2`.
//! 4. `layers` (`396` keys, `36` layers): [`StreamedBlocks<HiDreamLayer>`] with
//!    `PreparedInt8Input` on `q_proj`/`k_proj` and `gate_proj`/`up_proj`, fused Q/K RMSNorm +
//!    SplitHalf M-RoPE, GQA `32Q:8KV` (`head_dim = 128`), `KvCacheOp::Extract` (causal prefix)
//!    and `KvCacheOp::StaticPrefix` (non-causal denoise, 100% `StepGraph` capturable!).

use strassen::ctx::StepCtx;
use strassen::nn::{
    AttnSpec, Attention, KvCacheOp, Linear, RMSNorm, RopeTable, UlyssesMode, add_in_place, cat,
    copy_into, silu,
};
use strassen::diffusion::f32_to_bf16_bits;
use strassen::nn::linear::PreparedInt8Input;
use strassen::tensor::{DType, Tensor};
use strassen::weights::{PinnedModule, StreamedBlocks, WeightLoader, WeightTensor};
use strassen::{Error, Result};

use crate::config::HiDreamO1Config;
use crate::vision::Qwen3VlVision;

/// Stage-scoped token embedding table (`model.language_model.embed_tokens.weight`, 1 key).
#[derive(Debug, Clone)]
pub struct HiDreamEmbedTokens {
    pub weight: WeightTensor,
    pub vocab_size: usize,
    pub hidden_size: usize,
}

impl HiDreamEmbedTokens {
    pub fn load(cfg: &HiDreamO1Config, g: &WeightLoader) -> Result<Self> {
        let weight = g.tensor(
            "model.language_model.embed_tokens.weight",
            [cfg.text.vocab_size, cfg.text.hidden_size],
        )?;
        Ok(Self {
            weight,
            vocab_size: cfg.text.vocab_size,
            hidden_size: cfg.text.hidden_size,
        })
    }

    /// Look up `[1, ids.len(), hidden_size]` BF16 embeddings for `ids`.
    /// Must be called inside `embed_tokens.with_pinned(ctx, ...)`.
    pub fn forward(&self, ctx: &StepCtx, ids: &[u32], out: &mut Tensor) -> Result<()> {
        for (pos, &id) in ids.iter().enumerate() {
            if (id as usize) >= self.vocab_size {
                return Err(Error::Config(format!(
                    "HiDreamEmbedTokens: token id {id} at pos {pos} >= vocab_size {}",
                    self.vocab_size
                )));
            }
        }
        let seq_len = ids.len();
        if ctx.engine().is_cuda() || ctx.engine().is_dry_run() {
            return ctx.scope(|s| {
                let table = self.weight.as_tensor();
                let mut rows = Vec::with_capacity(seq_len);
                for &id in ids {
                    rows.push(table.narrow(0, id as usize, 1)?);
                }
                let refs: Vec<&Tensor> = rows.iter().collect();
                let gathered = cat(s, &refs, 0)?.view([1, seq_len, self.hidden_size])?;
                copy_into(s, &gathered, out)
            });
        }

        // CPU fast path: gather rows directly from the weight table.
        let table_f32 = ctx.to_host_f32(self.weight.as_tensor())?;
        let d = self.hidden_size;
        let mut bytes = Vec::with_capacity(seq_len * d * 2);
        for &id in ids {
            let row = &table_f32[(id as usize) * d..(id as usize + 1) * d];
            for &v in row {
                bytes.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
        }
        ctx.upload_bf16_into(out, &bytes)
    }
}

/// Pinned denoise heads (`norm`, `t_embedder1`, `x_embedder`, `final_layer2`; 10 keys total).
#[derive(Debug, Clone)]
pub struct HiDreamDenoiseHeads {
    pub norm: RMSNorm,
    pub t_mlp_0: Linear,
    pub t_mlp_2: Linear,
    pub x_proj1: Linear,
    pub x_proj2: Linear,
    pub final_linear: Linear,
    pub timestep_frequencies: usize,
    pub hidden_size: usize,
    pub patch_dim: usize,
}

impl HiDreamDenoiseHeads {
    pub fn load(cfg: &HiDreamO1Config, g: &WeightLoader) -> Result<Self> {
        let d = cfg.text.hidden_size;
        let bn = cfg.x_bottleneck_dim;
        let patch_dim = cfg.patch_dim();
        let t_freq = cfg.timestep_frequencies;
        let m = g.pp("model");
        let lm = m.pp("language_model");
        let t_mlp = m.pp("t_embedder1.mlp");
        let x_emb = m.pp("x_embedder");
        let fl = m.pp("final_layer2");

        Ok(Self {
            norm: lm.rms_norm("norm", d, cfg.text.rms_norm_eps)?,
            t_mlp_0: t_mlp.linear_bias_no_quant("0", t_freq, d)?,
            t_mlp_2: t_mlp.linear_bias_no_quant("2", d, d)?,
            x_proj1: x_emb.linear_no_quant("proj1", patch_dim, bn)?,
            x_proj2: x_emb.linear_bias_no_quant("proj2", bn, d)?,
            final_linear: fl.linear_bias_no_quant("linear", d, patch_dim)?,
            timestep_frequencies: t_freq,
            hidden_size: d,
            patch_dim,
        })
    }

    /// Compute HiDream's sinusoidal timestep embedding (`cos` first, then `sin`, scaled by `1000`)
    /// matching `packages/hidream-o1/hidream_o1/model.py::TimestepEmbedder.forward`.
    pub fn sinusoidal_bf16(&self, t_input: f32) -> Vec<u8> {
        let half = self.timestep_frequencies / 2;
        let log_10000 = 10000.0_f64.ln();
        let scaled = f64::from(t_input) * 1000.0;
        let mut cos_vals = Vec::with_capacity(half);
        let mut sin_vals = Vec::with_capacity(half);
        for i in 0..half {
            let freq = (-log_10000 * (i as f64) / (half as f64)).exp();
            let arg = (scaled * freq) as f32;
            cos_vals.push(arg.cos());
            sin_vals.push(arg.sin());
        }
        let mut out = Vec::with_capacity(self.timestep_frequencies * 2);
        for v in cos_vals.into_iter().chain(sin_vals) {
            out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        out
    }

    /// Embed timestep `t_input` (`1.0 - t`) into `[1, 1, hidden_size]` BF16.
    pub fn embed_timestep(&self, ctx: &StepCtx, t_sin_bf16: &Tensor) -> Result<Tensor> {
        ctx.scoped_out([1, 1, self.hidden_size], DType::Bf16, |s, out| {
            let h1 = self.t_mlp_0.forward(s, t_sin_bf16)?;
            let act = silu(s, &h1)?;
            let mut out_2d = out.view([1, self.hidden_size])?;
            self.t_mlp_2.forward_into(s, &act, &mut out_2d)
        })
    }

    /// Embed patch rows `[1, N, patch_dim]` through `proj1 -> proj2` into `[1, N, hidden_size]`.
    pub fn embed_patches(&self, ctx: &StepCtx, patches: &Tensor) -> Result<Tensor> {
        let n = patches.dim(1)?;
        ctx.scoped_out([1, n, self.hidden_size], DType::Bf16, |s, out| {
            let h1 = self.x_proj1.forward(s, patches)?;
            self.x_proj2.forward_into(s, &h1, out)
        })
    }

    /// Apply final RMSNorm + pixel linear head to `h[:, 1..1+n]` -> `[1, n, patch_dim]` BF16.
    pub fn project_pixels(&self, ctx: &StepCtx, h_target: &Tensor, out: &mut Tensor) -> Result<()> {
        ctx.scope(|s| {
            let normed = self.norm.forward(s, h_target)?;
            self.final_linear.forward_into(s, &normed, out)
        })
    }
}

/// One Qwen3-VL decoder layer (`model.language_model.layers.{i}.*`, 11 tensors).
#[derive(Debug, Clone)]
pub struct HiDreamLayer {
    pub input_layernorm: RMSNorm,
    pub post_attention_layernorm: RMSNorm,
    pub q_norm: RMSNorm,
    pub k_norm: RMSNorm,
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    pub gate_proj: Linear,
    pub up_proj: Linear,
    pub down_proj: Linear,
    pub attn: Attention,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
}

impl HiDreamLayer {
    fn load(cfg: &HiDreamO1Config, g: &WeightLoader) -> Result<Self> {
        let d = cfg.text.hidden_size;
        let q_dim = cfg.text.q_dim();
        let kv_dim = cfg.text.kv_dim();
        let ff = cfg.text.intermediate_size;
        let hd = cfg.text.head_dim;
        let eps = cfg.text.rms_norm_eps;
        let sa = g.pp("self_attn");
        let mlp = g.pp("mlp");
        Ok(Self {
            input_layernorm: g.rms_norm("input_layernorm", d, eps)?,
            post_attention_layernorm: g.rms_norm("post_attention_layernorm", d, eps)?,
            q_norm: sa.rms_norm("q_norm", hd, eps)?,
            k_norm: sa.rms_norm("k_norm", hd, eps)?,
            // Exact quantize.py recipe: q/k/gate/up quantizable, v/o/down BF16.
            q_proj: sa.linear("q_proj", d, q_dim)?,
            k_proj: sa.linear("k_proj", d, kv_dim)?,
            v_proj: sa.linear_no_quant("v_proj", d, kv_dim)?,
            o_proj: sa.linear_no_quant("o_proj", q_dim, d)?,
            gate_proj: mlp.linear("gate_proj", d, ff)?,
            up_proj: mlp.linear("up_proj", d, ff)?,
            down_proj: mlp.linear_no_quant("down_proj", ff, d)?,
            attn: Attention::gqa(cfg.text.num_attention_heads, cfg.text.num_key_value_heads, hd)?,
            hidden_size: d,
            num_heads: cfg.text.num_attention_heads,
            num_kv_heads: cfg.text.num_key_value_heads,
            head_dim: hd,
        })
    }

    /// Stage 1: causal prefix forward pass with `KvCacheOp::Extract` into `(k_out, v_out)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prefix(
        &self,
        ctx: &StepCtx,
        layer_idx: usize,
        h: &mut Tensor,
        rope_prefix: &RopeTable,
        k_out: &mut Tensor,
        v_out: &mut Tensor,
    ) -> Result<()> {
        let seq = h.dim(1)?;
        ctx.scope(|s| {
            let x = self.input_layernorm.forward(s, h)?;
            let prep_qk = PreparedInt8Input::for_linears(s, &x, &[&self.q_proj, &self.k_proj])?;
            let mut q = self
                .q_proj
                .forward_prepared(s, &prep_qk)?
                .view([1, seq, self.num_heads, self.head_dim])?;
            let mut k = self
                .k_proj
                .forward_prepared(s, &prep_qk)?
                .view([1, seq, self.num_kv_heads, self.head_dim])?;
            let v = self
                .v_proj
                .forward(s, &x)?
                .view([1, seq, self.num_kv_heads, self.head_dim])?;

            rope_prefix.apply_qk_in_place(s, &mut q, &mut k, Some(&self.q_norm), Some(&self.k_norm))?;

            let attn_out = self
                .attn
                .forward(
                    s,
                    &q,
                    &k,
                    &v,
                    AttnSpec::new()
                        .with_layer(layer_idx)
                        .with_causal(true)
                        .with_ulysses(UlyssesMode::Disabled)
                        .with_kv_cache(KvCacheOp::Extract { k_out, v_out }),
                )?
                .view([1, seq, self.num_heads * self.head_dim])?;

            let o = self.o_proj.forward(s, &attn_out)?;
            add_in_place(s, h, &o)?;

            let x2 = self.post_attention_layernorm.forward(s, h)?;
            let prep_mlp =
                PreparedInt8Input::for_linears(s, &x2, &[&self.gate_proj, &self.up_proj])?;
            let gate = self.gate_proj.forward_prepared(s, &prep_mlp)?;
            let up = self.up_proj.forward_prepared(s, &prep_mlp)?;
            let mlp_out = self.down_proj.forward_swiglu_split(s, &gate, &up)?;
            add_in_place(s, h, &mlp_out)
        })
    }

    /// Stage 2: non-causal denoising layer pass with `KvCacheOp::StaticPrefix`
    /// (100% `StepGraph` capturable).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_denoise(
        &self,
        ctx: &StepCtx,
        layer_idx: usize,
        step_idx: usize,
        total_steps: usize,
        h: &mut Tensor,
        rope_denoise: &RopeTable,
        k_prefix: &Tensor,
        v_prefix: &Tensor,
    ) -> Result<()> {
        let seq = h.dim(1)?;
        ctx.scope(|s| {
            let x = self.input_layernorm.forward(s, h)?;
            let prep_qk = PreparedInt8Input::for_linears(s, &x, &[&self.q_proj, &self.k_proj])?;
            let mut q = self
                .q_proj
                .forward_prepared(s, &prep_qk)?
                .view([1, seq, self.num_heads, self.head_dim])?;
            let mut k = self
                .k_proj
                .forward_prepared(s, &prep_qk)?
                .view([1, seq, self.num_kv_heads, self.head_dim])?;
            let v = self
                .v_proj
                .forward(s, &x)?
                .view([1, seq, self.num_kv_heads, self.head_dim])?;

            rope_denoise.apply_qk_in_place(
                s,
                &mut q,
                &mut k,
                Some(&self.q_norm),
                Some(&self.k_norm),
            )?;

            let attn_out = self
                .attn
                .forward(
                    s,
                    &q,
                    &k,
                    &v,
                    AttnSpec::new()
                        .with_layer(layer_idx)
                        .with_step(step_idx)
                        .with_total_steps(total_steps)
                        .with_causal(false)
                        .with_ulysses(UlyssesMode::Disabled)
                        .with_kv_cache(KvCacheOp::StaticPrefix { k_prefix, v_prefix }),
                )?
                .view([1, seq, self.num_heads * self.head_dim])?;

            let o = self.o_proj.forward(s, &attn_out)?;
            add_in_place(s, h, &o)?;

            let x2 = self.post_attention_layernorm.forward(s, h)?;
            let prep_mlp =
                PreparedInt8Input::for_linears(s, &x2, &[&self.gate_proj, &self.up_proj])?;
            let gate = self.gate_proj.forward_prepared(s, &prep_mlp)?;
            let up = self.up_proj.forward_prepared(s, &prep_mlp)?;
            let mlp_out = self.down_proj.forward_swiglu_split(s, &gate, &up)?;
            add_in_place(s, h, &mlp_out)
        })
    }
}

/// Complete declarative HiDream-O1-Image weights (`758` loaded keys across 4 residency groups).
pub struct HiDreamO1Weights {
    pub config: HiDreamO1Config,
    /// Stage-scoped token embedding table (`1` key, pinned only during prefix pass).
    pub embed_tokens: PinnedModule<HiDreamEmbedTokens>,
    /// Stage-scoped Qwen3-VL ViT vision tower (`351` keys, `None` when loaded T2I-only and
    /// lazily attached on first reference request; pinned only during vision encoding).
    pub visual: Option<PinnedModule<Qwen3VlVision>>,
    /// Pinned denoise heads (`10` keys: `norm`, `t_embedder1`, `x_embedder`, `final_layer2`).
    pub heads: PinnedModule<HiDreamDenoiseHeads>,
    /// 36 streamed decoder layers (`396` keys, `StepGraph` capturable).
    pub layers: StreamedBlocks<HiDreamLayer>,
}

impl HiDreamO1Weights {
    /// Load all `758` HiDream-O1 tensors (including the stage-scoped `visual` group).
    /// Used by manifest generation, offline tests, and eager full loads.
    pub fn load(cfg: &HiDreamO1Config, loader: &WeightLoader) -> Result<Self> {
        cfg.validate()?;
        let embed_tokens = loader.pinned_group("embed_tokens", |g| HiDreamEmbedTokens::load(cfg, g))?;
        let visual = Self::load_vision(cfg, loader)?;
        let heads = loader.pinned_group("denoise_heads", |g| HiDreamDenoiseHeads::load(cfg, g))?;
        let layers = Self::load_layers(cfg, loader)?;
        Ok(Self {
            config: cfg.clone(),
            embed_tokens,
            visual: Some(visual),
            heads,
            layers,
        })
    }

    /// Load core T2I weights (`embed_tokens` + `denoise_heads` + `36` decoder layers = `407` keys)
    /// without loading `model.visual.*` (`351` keys, `1.07 GiB`). Call [`Self::attach_vision`]
    /// lazily if a request supplies reference images.
    pub fn load_without_vision(cfg: &HiDreamO1Config, loader: &WeightLoader) -> Result<Self> {
        cfg.validate()?;
        let embed_tokens = loader.pinned_group("embed_tokens", |g| HiDreamEmbedTokens::load(cfg, g))?;
        let heads = loader.pinned_group("denoise_heads", |g| HiDreamDenoiseHeads::load(cfg, g))?;
        let layers = Self::load_layers(cfg, loader)?;
        Ok(Self {
            config: cfg.clone(),
            embed_tokens,
            visual: None,
            heads,
            layers,
        })
    }

    /// Load the stage-scoped `visual` group (`351` keys) from a [`WeightLoader`].
    pub fn load_vision(
        cfg: &HiDreamO1Config,
        loader: &WeightLoader,
    ) -> Result<PinnedModule<Qwen3VlVision>> {
        loader.pinned_group("visual", |g| Qwen3VlVision::load(&cfg.vision, g))
    }

    /// Attach a lazily loaded `visual` group onto `self`.
    pub fn attach_vision(&mut self, visual: PinnedModule<Qwen3VlVision>) {
        self.visual = Some(visual);
    }

    fn load_layers(cfg: &HiDreamO1Config, loader: &WeightLoader) -> Result<StreamedBlocks<HiDreamLayer>> {
        loader.streamed_blocks(
            cfg.text.num_hidden_layers,
            |i| format!("language_model.layers.{i}"),
            |i, g| {
                let layer_g = g.pp(format!("model.language_model.layers.{i}"));
                HiDreamLayer::load(cfg, &layer_g)
            },
        )
    }

    /// Execute one real values-free HiDream-O1 denoise step on `Engine::dry_run` (`cr-415`),
    /// declaring Full HiDream-O1's limited-interval CFG regime transition automatically.
    pub fn dry_run_step(
        cfg: &HiDreamO1Config,
        ctx: &mut StepCtx,
        height: u32,
        width: u32,
        text_tokens: u32,
        ref_tokens: u32,
        loader: &WeightLoader,
    ) -> Result<()> {
        let patch = cfg.patch_size.max(1) as u32;
        let img_tokens = ((height.div_ceil(patch)) as usize)
            .saturating_mul((width.div_ceil(patch)) as usize)
            .max(1);
        let denoise_seq = 1usize
            .saturating_add(img_tokens)
            .saturating_add(ref_tokens as usize);
        let prefix_tokens = (text_tokens.max(64)) as usize;
        let mut weights = Self::load_without_vision(cfg, loader)?;
        let mut h = ctx.alloc_persistent([1, denoise_seq, cfg.text.hidden_size], DType::Bf16)?;
        let _patch_buf = ctx.alloc_persistent([img_tokens, cfg.patch_dim()], DType::F32)?;
        let mut k_prefix = Vec::with_capacity(cfg.text.num_hidden_layers);
        let mut v_prefix = Vec::with_capacity(cfg.text.num_hidden_layers);
        let mut single_branch_kv_bytes = 0u64;
        for _ in 0..cfg.text.num_hidden_layers {
            let k = ctx.alloc_persistent(
                [1, prefix_tokens, cfg.text.num_key_value_heads, cfg.text.head_dim],
                DType::Bf16,
            )?;
            let v = ctx.alloc_persistent(
                [1, prefix_tokens, cfg.text.num_key_value_heads, cfg.text.head_dim],
                DType::Bf16,
            )?;
            single_branch_kv_bytes = single_branch_kv_bytes
                .saturating_add(k.byte_len() as u64)
                .saturating_add(v.byte_len() as u64);
            k_prefix.push(k);
            v_prefix.push(v);
        }
        if cfg.variant != crate::config::HiDreamO1Variant::Dev {
            let transition_step =
                (crate::config::HIDREAM_O1_GUIDED * (crate::config::HIDREAM_O1_FULL_STEPS as f64))
                    .round_ties_even() as usize;
            ctx.declare_dynamic_bound(strassen::plan::DynamicBound::RegimeTransition {
                regime_name: "limited_interval_cfg_2branch".into(),
                transition_step,
                worst_case_batch: 2,
                extra_bytes: single_branch_kv_bytes,
            });
        }
        let rope_denoise = RopeTable::from_1d(
            ctx,
            denoise_seq,
            cfg.text.head_dim,
            cfg.text.rope_theta,
            strassen::nn::RopeLayout::SplitHalf,
        )?;
        weights.layers.for_each(ctx, None, |s, idx, layer| {
            layer.forward_denoise(s, idx, 0, 50, &mut h, &rope_denoise, &k_prefix[idx], &v_prefix[idx])
        })?;
        weights.heads.with_pinned(ctx, |heads| {
            let _ = heads.norm.forward(ctx, &h)?;
            Ok(())
        })
    }
}
