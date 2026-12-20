//! `HyNomasDiT` (`CPTHYNomasDiffusionTransformer` / `HyNomasTransformer3DModel`, 8.553B,
//! 2,268 canonical tensors, `#![forbid(unsafe_code)]`).
//!
//! Architecture:
//! - **Pinned shared group (`54` tensors):**
//!   - `img_in.proj` (`Conv3d(32 -> 2048, k=(1,1,1), bias=true)`)
//!   - `time_in` (`Sinusoidal(256, max_period=10000, cos-first) -> Linear(256->2048) -> SiLU -> Linear(2048->2048)`)
//!   - `txt_in` (`SingleTokenRefinerPerBlock`: `t_embedder`, `c_embedder`, `input_embedder`,
//!     2× `IndividualTokenRefinerBlock` with affine `LayerNorm`, fused `self_attn_qkv`, `SiLU` MLP,
//!     and `(gate_msa, gate_mlp)` modulation)
//!   - `extrinsics_embedding_camctrl` (`64->64`) + residual `c2ws_hidden_states_layer{1,2}` (`64->64`)
//!   - `final_layer` (`LayerNorm(no_affine, 1e-6)` + `adaLN_modulation.1 (2048->4096)` + `linear (2048->32)`)
//! - **`54` streamed `HyNomasLayerBlock`s (`StreamedBlocks`, `41` tensors/block = `2,214`):**
//!   - `double_blocks.{i}` (`32` tensors): `MMDoubleStreamBlock` with AdaLN6, separate
//!     `img_attn_{q,k,v,proj}` & `txt_attn_{q,k,v,proj}`, `RMSNorm(128)` on Q/K, 3D interleaved
//!     RoPE `[16, 56, 56]` (`theta = 256.0`, shifted by `global_frame_counter`) on `img_q`/`img_k`
//!     only, joint attention over `[k_hist, cur_img_k, cur_txt_k]` (with **zero `row_bias`** on
//!     CUDA via exact valid-token slicing + KV cache pre-filtering!), and `gelu_tanh` FFN.
//!   - `action_modules.{i}` (`9` tensors, unquantized BF16): SE(3) camera cross-attention
//!     (`img_attn_q: 2048->1024`, `keyboard_embed: 64->128->128`, `keyboard_attn_kv: 128->2048`,
//!     `key_attn_{q,k}_norm: RMSNorm(64)`, 1D temporal RoPE `[8, 28, 28]` `theta=256.0`,
//!     per-frame or segment cross-attention without `row_bias`, `proj_keyboard: 1024->2048`).
//!
//! Uses `ctx.scope` per streamed block, `PreparedInt8Input::for_linears` for shared Q/K/V
//! ConvRot quantization, and `StepGraph::with_slot_namespace` support during denoising steps.

use strassen::ctx::StepCtx;
use strassen::graph::{StepGraph, geometry_hash};
use strassen::nn::linear::PreparedInt8Input;
use strassen::nn::{
    self, Attention, AttnSpec, Conv3d, Conv3dConfig, LayerNorm, Linear, RMSNorm, RopeLayout,
    RopeTable,
};
use strassen::tensor::{DType, Tensor};
use strassen::weights::{PinnedModule, StreamedBlocks, WeightLoader};
use strassen::{Error, Result};

use crate::config::HyNomasConfig;
use crate::kv_cache::HyNomasKvCache;

/// Compute Hy-Nomas cos-first sinusoidal timestep embedding (`max_period = 10000.0`) in FP32.
pub fn hy_nomas_sinusoidal_embedding_f32(timesteps: &[f32], dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let max_period = 10_000.0_f64;
    let freqs: Vec<f64> = (0..half)
        .map(|k| (-max_period.ln() * (k as f64) / (half as f64)).exp())
        .collect();
    let mut out = vec![0.0_f32; timesteps.len() * dim];
    for (b, &t) in timesteps.iter().enumerate() {
        let tf = f64::from(t);
        let row = b * dim;
        for (k, &f) in freqs.iter().enumerate() {
            let angle = tf * f;
            out[row + k] = angle.cos() as f32;
            out[row + half + k] = angle.sin() as f32;
        }
    }
    out
}

/// Build 3D interleaved RoPE table (`axes_dims = [16, 56, 56]`, `theta = 256.0`) over `(T, H, W)`
/// with temporal positions shifted by `time_offset = global_frame_counter`.
pub fn build_hy_nomas_3d_rope(
    ctx: &StepCtx,
    t_len: usize,
    h_len: usize,
    w_len: usize,
    time_offset: usize,
    axes_dim: [usize; 3],
    theta: f64,
) -> Result<RopeTable> {
    let mut positions = Vec::with_capacity(t_len * h_len * w_len);
    for t in 0..t_len {
        let tf = (t + time_offset) as f32;
        for h in 0..h_len {
            let hf = h as f32;
            for w in 0..w_len {
                positions.push(vec![tf, hf, w as f32]);
            }
        }
    }
    RopeTable::from_nd_axes(ctx, &positions, &axes_dim, theta, RopeLayout::Interleaved)
}

/// Build 1D temporal camera RoPE table (`axes_dim = [8, 28, 28]`, `theta = 256.0`, spatial `(0, 0)`)
/// for `t_len` latent frames (`time_offset = 0` by default unless `use_global_camera_rope_offset`).
pub fn build_camera_temporal_rope(
    ctx: &StepCtx,
    t_len: usize,
    time_offset: usize,
    axes_dim: [usize; 3],
    theta: f64,
) -> Result<RopeTable> {
    let positions: Vec<Vec<f32>> = (0..t_len)
        .map(|t| vec![(t + time_offset) as f32, 0.0_f32, 0.0_f32])
        .collect();
    RopeTable::from_nd_axes(ctx, &positions, &axes_dim, theta, RopeLayout::Interleaved)
}

/// Build spatial-expanded camera temporal RoPE (`[t_len * h_len * w_len, cam_head_dim/2]`)
/// where every spatial token of frame `t` shares temporal coordinate `t + time_offset` and `(0, 0)`.
pub fn build_camera_img_rope(
    ctx: &StepCtx,
    t_len: usize,
    hw: usize,
    time_offset: usize,
    axes_dim: [usize; 3],
    theta: f64,
) -> Result<RopeTable> {
    let mut positions = Vec::with_capacity(t_len * hw);
    for t in 0..t_len {
        let tf = (t + time_offset) as f32;
        for _ in 0..hw {
            positions.push(vec![tf, 0.0_f32, 0.0_f32]);
        }
    }
    RopeTable::from_nd_axes(ctx, &positions, &axes_dim, theta, RopeLayout::Interleaved)
}

/// Sinusoidal + 2-layer MLP timestep embedder (`time_in` / `txt_in.t_embedder`).
#[derive(Debug, Clone)]
pub struct TimestepEmbedder {
    pub freq_dim: usize,
    pub mlp_0: Linear,
    pub mlp_2: Linear,
}

impl TimestepEmbedder {
    fn load(loader: &WeightLoader, freq_dim: usize, hidden_size: usize) -> Result<Self> {
        let mlp = loader.pp("mlp");
        Ok(Self {
            freq_dim,
            mlp_0: mlp.linear_bias_no_quant("0", freq_dim, hidden_size)?,
            mlp_2: mlp.linear_bias_no_quant("2", hidden_size, hidden_size)?,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, timesteps: &[f32], dtype: DType) -> Result<Tensor> {
        let emb_f32 = hy_nomas_sinusoidal_embedding_f32(timesteps, self.freq_dim);
        let t_freq = upload_2d_f32(ctx, &emb_f32, timesteps.len(), self.freq_dim, dtype)?;
        let h = self.mlp_0.forward(ctx, &t_freq)?;
        let h = nn::silu(ctx, &h)?;
        self.mlp_2.forward(ctx, &h)
    }
}

/// Pooled text MLP embedder (`txt_in.c_embedder`).
#[derive(Debug, Clone)]
pub struct TextPooledEmbedder {
    pub linear_1: Linear,
    pub linear_2: Linear,
}

impl TextPooledEmbedder {
    fn load(loader: &WeightLoader, in_dim: usize, hidden_size: usize) -> Result<Self> {
        Ok(Self {
            linear_1: loader.linear_bias_no_quant("linear_1", in_dim, hidden_size)?,
            linear_2: loader.linear_bias_no_quant("linear_2", hidden_size, hidden_size)?,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, pooled: &Tensor) -> Result<Tensor> {
        let h = self.linear_1.forward(ctx, pooled)?;
        let h = nn::silu(ctx, &h)?;
        self.linear_2.forward(ctx, &h)
    }
}

/// One `IndividualTokenRefinerBlock` inside `SingleTokenRefinerPerBlock`.
#[derive(Debug, Clone)]
pub struct IndividualTokenRefinerBlock {
    pub num_heads: usize,
    pub head_dim: usize,
    pub norm1: LayerNorm,
    pub norm2: LayerNorm,
    pub self_attn_qkv: Linear,
    pub self_attn_proj: Linear,
    pub mlp_fc1: Linear,
    pub mlp_fc2: Linear,
    pub adaln_mod: Linear,
}

impl IndividualTokenRefinerBlock {
    fn load(loader: &WeightLoader, cfg: &HyNomasConfig) -> Result<Self> {
        let d = cfg.hidden_size;
        let ff = cfg.mlp_hidden_size;
        let attn = if cfg.flat_attn_keys {
            loader.clone()
        } else {
            loader.pp("attn")
        };
        let mlp = loader.pp("mlp");
        Ok(Self {
            num_heads: cfg.num_heads,
            head_dim: cfg.head_dim,
            norm1: loader.layer_norm("norm1", d, cfg.norm_eps, true)?,
            norm2: loader.layer_norm("norm2", d, cfg.norm_eps, true)?,
            self_attn_qkv: attn.linear_bias("self_attn_qkv", d, 3 * d)?,
            self_attn_proj: attn.linear_bias("self_attn_proj", d, d)?,
            mlp_fc1: mlp.linear_bias("fc1", d, ff)?,
            mlp_fc2: mlp.linear_bias("fc2", ff, d)?,
            adaln_mod: loader.linear_bias_no_quant("adaLN_modulation.1", d, 2 * d)?,
        })
    }

    /// Forward on `[B, S_valid, D]` (already sliced to valid tokens `>= 1` -> zero `row_bias`!).
    pub fn forward_in_place(&self, ctx: &StepCtx, x: &mut Tensor, c: &Tensor) -> Result<()> {
        let (b, s, d) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
        let c_silu = nn::silu(ctx, c)?;
        let gates = self.adaln_mod.forward(ctx, &c_silu)?; // [B, 2*D]

        // 1. Self-attention (NO QK-norm, NO RoPE, zero row_bias).
        let normed1 = self.norm1.forward(ctx, x)?;
        let qkv = self.self_attn_qkv.forward(ctx, &normed1)?; // [B, S, 3*D]
        let q = qkv
            .narrow(2, 0, d)?
            .contiguous(ctx)?
            .view([b, s, self.num_heads, self.head_dim])?;
        let k = qkv
            .narrow(2, d, d)?
            .contiguous(ctx)?
            .view([b, s, self.num_heads, self.head_dim])?;
        let v = qkv
            .narrow(2, 2 * d, d)?
            .contiguous(ctx)?
            .view([b, s, self.num_heads, self.head_dim])?;
        let attn = Attention::new(self.num_heads, self.head_dim);
        let attn_out = attn
            .forward(ctx, &q, &k, &v, AttnSpec::new().with_exact_layer(true))?
            .view([b, s, d])?;
        let proj = self.self_attn_proj.forward(ctx, &attn_out)?;
        apply_batch_gate_residual(ctx, x, &proj, &gates, 0, d)?;

        // 2. SiLU MLP.
        let normed2 = self.norm2.forward(ctx, x)?;
        let h = self.mlp_fc1.forward(ctx, &normed2)?;
        let h = nn::silu(ctx, &h)?;
        let mlp_out = self.mlp_fc2.forward(ctx, &h)?;
        apply_batch_gate_residual(ctx, x, &mlp_out, &gates, d, d)?;
        Ok(())
    }
}

/// 2-layer text token refiner (`txt_in: SingleTokenRefinerPerBlock`).
#[derive(Debug, Clone)]
pub struct SingleTokenRefinerPerBlock {
    pub t_embedder: TimestepEmbedder,
    pub c_embedder: TextPooledEmbedder,
    pub input_embedder: Linear,
    pub blocks: Vec<IndividualTokenRefinerBlock>,
}

impl SingleTokenRefinerPerBlock {
    fn load(loader: &WeightLoader, cfg: &HyNomasConfig) -> Result<Self> {
        let mut blocks = Vec::with_capacity(cfg.refiner_depth);
        let blocks_pp = loader.pp("individual_token_refiner.blocks");
        for i in 0..cfg.refiner_depth {
            blocks.push(IndividualTokenRefinerBlock::load(
                &blocks_pp.pp(i.to_string()),
                cfg,
            )?);
        }
        Ok(Self {
            t_embedder: TimestepEmbedder::load(
                &loader.pp("t_embedder"),
                cfg.time_freq_dim,
                cfg.hidden_size,
            )?,
            c_embedder: TextPooledEmbedder::load(
                &loader.pp("c_embedder"),
                cfg.text_embed_dim,
                cfg.hidden_size,
            )?,
            input_embedder: loader.linear_bias_no_quant(
                "input_embedder",
                cfg.text_embed_dim,
                cfg.hidden_size,
            )?,
            blocks,
        })
    }

    /// Refine valid text hidden states (`[B, L_valid, 3584]`, `L_valid >= 1`) into `[B, L_valid, D]`.
    pub fn forward(
        &self,
        ctx: &StepCtx,
        txt_valid: &Tensor,
        timesteps: &[f32],
    ) -> Result<Tensor> {
        let dtype = txt_valid.dtype();
        let (b, l_valid, c_dim) = (txt_valid.dim(0)?, txt_valid.dim(1)?, txt_valid.dim(2)?);
        if l_valid == 0 {
            return Err(Error::Config(
                "SingleTokenRefinerPerBlock requires at least 1 valid text token (mask[:, 0] forced true)"
                    .into(),
            ));
        }

        // Masked mean across the valid sequence `[B, L_valid, C] -> [B, C]`.
        let pooled = mean_over_seq(ctx, txt_valid, b, l_valid, c_dim, dtype)?;
        let t_emb = self.t_embedder.forward(ctx, timesteps, dtype)?;
        let mut c = self.c_embedder.forward(ctx, &pooled)?;
        nn::add_in_place(ctx, &mut c, &t_emb)?;

        let mut x = self.input_embedder.forward(ctx, txt_valid)?;
        for blk in &self.blocks {
            blk.forward_in_place(ctx, &mut x, &c)?;
        }
        Ok(x)
    }
}

/// Final AdaLN output head (`final_layer`).
#[derive(Debug, Clone)]
pub struct HyNomasFinalLayer {
    pub norm_final: LayerNorm,
    pub adaln_mod: Linear,
    pub linear: Linear,
}

impl HyNomasFinalLayer {
    fn load(loader: &WeightLoader, cfg: &HyNomasConfig) -> Result<Self> {
        Ok(Self {
            norm_final: LayerNorm::no_affine(cfg.hidden_size, cfg.norm_eps),
            adaln_mod: loader.linear_bias_no_quant(
                "adaLN_modulation.1",
                cfg.hidden_size,
                2 * cfg.hidden_size,
            )?,
            linear: loader.linear_bias_no_quant("linear", cfg.hidden_size, cfg.out_channels)?,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, img: &Tensor, vec: &Tensor) -> Result<Tensor> {
        let d = img.dim(2)?;
        let v_silu = nn::silu(ctx, vec)?;
        let mod_raw = self.adaln_mod.forward(ctx, &v_silu)?; // [B, 2*D] -> (shift, scale)
        let normed = apply_batch_adaln_ln(ctx, &self.norm_final, img, &mod_raw, 0, d, d)?;
        self.linear.forward(ctx, &normed)
    }
}

/// Pinned shared modules (`54` tensors) loaded once and kept resident.
pub struct HyNomasPinned {
    pub img_in: Conv3d,
    pub time_in: TimestepEmbedder,
    pub txt_in: SingleTokenRefinerPerBlock,
    pub extrinsics_embedding_camctrl: Linear,
    pub c2ws_hidden_states_layer1: Linear,
    pub c2ws_hidden_states_layer2: Linear,
    pub final_layer: HyNomasFinalLayer,
}

impl HyNomasPinned {
    /// Preprocess packed camera extrinsics `[B, T_lat, 64] -> [B, T_lat, 64]`
    /// matching `_preprocess_camera`: `e = lin(e); e = e + l2(silu(l1(e)))`.
    pub fn preprocess_camera(&self, ctx: &StepCtx, packed_ext: &Tensor) -> Result<Tensor> {
        let mut e = self.extrinsics_embedding_camctrl.forward(ctx, packed_ext)?;
        let h = self.c2ws_hidden_states_layer1.forward(ctx, &e)?;
        let h = nn::silu(ctx, &h)?;
        let delta = self.c2ws_hidden_states_layer2.forward(ctx, &h)?;
        nn::add_in_place(ctx, &mut e, &delta)?;
        Ok(e)
    }
}

/// One `MMDoubleStreamBlock` (`32` tensors).
#[derive(Debug, Clone)]
pub struct MMDoubleStreamBlock {
    pub layer_idx: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub norm_eps: f32,
    pub img_mod: Linear,
    pub txt_mod: Linear,
    pub img_attn_q: Linear,
    pub img_attn_k: Linear,
    pub img_attn_v: Linear,
    pub img_attn_q_norm: RMSNorm,
    pub img_attn_k_norm: RMSNorm,
    pub img_attn_proj: Linear,
    pub txt_attn_q: Linear,
    pub txt_attn_k: Linear,
    pub txt_attn_v: Linear,
    pub txt_attn_q_norm: RMSNorm,
    pub txt_attn_k_norm: RMSNorm,
    pub txt_attn_proj: Linear,
    pub img_mlp_fc1: Linear,
    pub img_mlp_fc2: Linear,
    pub txt_mlp_fc1: Linear,
    pub txt_mlp_fc2: Linear,
}

impl MMDoubleStreamBlock {
    fn load(loader: &WeightLoader, layer_idx: usize, cfg: &HyNomasConfig) -> Result<Self> {
        let d = cfg.hidden_size;
        let ff = cfg.mlp_hidden_size;
        let hd = cfg.head_dim;
        let attn = if cfg.flat_attn_keys {
            loader.clone()
        } else {
            loader.pp("attn")
        };
        let img_mlp = loader.pp("img_mlp");
        let txt_mlp = loader.pp("txt_mlp");
        Ok(Self {
            layer_idx,
            num_heads: cfg.num_heads,
            head_dim: hd,
            norm_eps: cfg.norm_eps,
            img_mod: loader.linear_bias("img_mod.linear", d, 6 * d)?,
            txt_mod: loader.linear_bias("txt_mod.linear", d, 6 * d)?,
            img_attn_q: attn.linear_bias("img_attn_q", d, d)?,
            img_attn_k: attn.linear_bias("img_attn_k", d, d)?,
            img_attn_v: attn.linear_bias("img_attn_v", d, d)?,
            img_attn_q_norm: attn.rms_norm("img_attn_q_norm", hd, cfg.norm_eps)?,
            img_attn_k_norm: attn.rms_norm("img_attn_k_norm", hd, cfg.norm_eps)?,
            img_attn_proj: attn.linear_bias("img_attn_proj", d, d)?,
            txt_attn_q: attn.linear_bias("txt_attn_q", d, d)?,
            txt_attn_k: attn.linear_bias("txt_attn_k", d, d)?,
            txt_attn_v: attn.linear_bias("txt_attn_v", d, d)?,
            txt_attn_q_norm: attn.rms_norm("txt_attn_q_norm", hd, cfg.norm_eps)?,
            txt_attn_k_norm: attn.rms_norm("txt_attn_k_norm", hd, cfg.norm_eps)?,
            txt_attn_proj: attn.linear_bias("txt_attn_proj", d, d)?,
            img_mlp_fc1: img_mlp.linear_bias("fc1", d, ff)?,
            img_mlp_fc2: img_mlp.linear_bias("fc2", ff, d)?,
            txt_mlp_fc1: txt_mlp.linear_bias("fc1", d, ff)?,
            txt_mlp_fc2: txt_mlp.linear_bias("fc2", ff, d)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_in_place(
        &self,
        ctx: &StepCtx,
        img: &mut Tensor,
        txt: &mut Tensor,
        vec_silu: &Tensor,
        img_rope: &RopeTable,
        kv_cache: Option<&mut HyNomasKvCache>,
        update_cache: bool,
        step_idx: usize,
        total_steps: usize,
    ) -> Result<()> {
        let (b, l_img, d) = (img.dim(0)?, img.dim(1)?, img.dim(2)?);
        let l_txt = txt.dim(1)?;
        let ln_no_affine = LayerNorm::no_affine(d, self.norm_eps);

        let img_mods = self.img_mod.forward(ctx, vec_silu)?; // [B, 6*D]
        let txt_mods = self.txt_mod.forward(ctx, vec_silu)?; // [B, 6*D]

        // 1-3. Scoped pre-attention AdaLN -> QKV -> joint attention -> output proj + residual.
        ctx.scope(|s| {
            let img_n1 = apply_batch_adaln_ln(s, &ln_no_affine, img, &img_mods, 0, d, d)?;
            let txt_n1 = apply_batch_adaln_ln(s, &ln_no_affine, txt, &txt_mods, 0, d, d)?;

            let img_prep = PreparedInt8Input::for_linears(
                s,
                &img_n1,
                &[&self.img_attn_q, &self.img_attn_k, &self.img_attn_v],
            )?;
            let mut img_q = self
                .img_attn_q
                .forward_prepared(s, &img_prep)?
                .view([b, l_img, self.num_heads, self.head_dim])?;
            let mut img_k = self
                .img_attn_k
                .forward_prepared(s, &img_prep)?
                .view([b, l_img, self.num_heads, self.head_dim])?;
            let img_v = self
                .img_attn_v
                .forward_prepared(s, &img_prep)?
                .view([b, l_img, self.num_heads, self.head_dim])?;

            let txt_prep = PreparedInt8Input::for_linears(
                s,
                &txt_n1,
                &[&self.txt_attn_q, &self.txt_attn_k, &self.txt_attn_v],
            )?;
            let txt_q_raw = self
                .txt_attn_q
                .forward_prepared(s, &txt_prep)?
                .view([b, l_txt, self.num_heads, self.head_dim])?;
            let txt_k_raw = self
                .txt_attn_k
                .forward_prepared(s, &txt_prep)?
                .view([b, l_txt, self.num_heads, self.head_dim])?;
            let txt_v = self
                .txt_attn_v
                .forward_prepared(s, &txt_prep)?
                .view([b, l_txt, self.num_heads, self.head_dim])?;

            // 2. Per-head QK-RMSNorm + 3D RoPE on img_q/img_k ONLY; RMSNorm (no RoPE) on txt_q/txt_k.
            img_rope.apply_qk_in_place(
                s,
                &mut img_q,
                &mut img_k,
                Some(&self.img_attn_q_norm),
                Some(&self.img_attn_k_norm),
            )?;
            let txt_q = self.txt_attn_q_norm.forward(s, &txt_q_raw)?;
            let txt_k = self.txt_attn_k_norm.forward(s, &txt_k_raw)?;

            // 3. Joint attention over [history_kv | cur_img_kv | cur_txt_kv] (ZERO row_bias!).
            let q_cur = nn::cat(s, &[&img_q, &txt_q], 1)?;
            let k_cur = nn::cat(s, &[&img_k, &txt_k], 1)?;
            let v_cur = nn::cat(s, &[&img_v, &txt_v], 1)?;

            let (k_full, v_full) = match kv_cache {
                Some(cache) => {
                    let hist = cache.read_layer_history(s, self.layer_idx, k_cur.dtype())?;
                    if update_cache {
                        cache.stage_layer_kv(s, self.layer_idx, &k_cur, &v_cur)?;
                    }
                    match hist {
                        Some((kh, vh)) => (
                            nn::cat(s, &[&kh, &k_cur], 1)?,
                            nn::cat(s, &[&vh, &v_cur], 1)?,
                        ),
                        None => (k_cur, v_cur),
                    }
                }
                None => (k_cur, v_cur),
            };

            let attn = Attention::new(self.num_heads, self.head_dim);
            let spec = AttnSpec::new()
                .with_layer(self.layer_idx)
                .with_step(step_idx)
                .with_total_steps(total_steps);
            let attn_out = attn
                .forward(s, &q_cur, &k_full, &v_full, spec)?
                .view([b, l_img + l_txt, d])?;

            let img_attn_slice = attn_out.narrow(1, 0, l_img)?.contiguous(s)?;
            let txt_attn_slice = attn_out.narrow(1, l_img, l_txt)?.contiguous(s)?;

            let img_proj = self.img_attn_proj.forward(s, &img_attn_slice)?;
            let txt_proj = self.txt_attn_proj.forward(s, &txt_attn_slice)?;
            apply_batch_gate_residual(s, img, &img_proj, &img_mods, 2 * d, d)?;
            apply_batch_gate_residual(s, txt, &txt_proj, &txt_mods, 2 * d, d)
        })?;

        // 4. Scoped pre-MLP AdaLN + gelu_tanh FFN + gated residual.
        ctx.scope(|s| {
            let img_n2 = apply_batch_adaln_ln(s, &ln_no_affine, img, &img_mods, 3 * d, 4 * d, d)?;
            let img_h = self.img_mlp_fc1.forward(s, &img_n2)?;
            let img_h = nn::gelu_tanh(s, &img_h)?;
            let img_mlp_out = self.img_mlp_fc2.forward(s, &img_h)?;
            apply_batch_gate_residual(s, img, &img_mlp_out, &img_mods, 5 * d, d)
        })?;

        ctx.scope(|s| {
            let txt_n2 = apply_batch_adaln_ln(s, &ln_no_affine, txt, &txt_mods, 3 * d, 4 * d, d)?;
            let txt_h = self.txt_mlp_fc1.forward(s, &txt_n2)?;
            let txt_h = nn::gelu_tanh(s, &txt_h)?;
            let txt_mlp_out = self.txt_mlp_fc2.forward(s, &txt_h)?;
            apply_batch_gate_residual(s, txt, &txt_mlp_out, &txt_mods, 5 * d, d)
        })?;

        Ok(())
    }
}

/// Per-block SE(3) camera cross-attention module (`action_modules.{i}`, `9` BF16 tensors).
#[derive(Debug, Clone)]
pub struct ActionModule {
    pub layer_idx: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub per_chunk_camera_attn: bool,
    pub img_attn_q: Linear,
    pub keyboard_embed_0: Linear,
    pub keyboard_embed_2: Linear,
    pub keyboard_attn_kv: Linear,
    pub key_attn_q_norm: RMSNorm,
    pub key_attn_k_norm: RMSNorm,
    pub proj_keyboard: Linear,
}

impl ActionModule {
    fn load(loader: &WeightLoader, layer_idx: usize, cfg: &HyNomasConfig) -> Result<Self> {
        let d = cfg.hidden_size;
        let cam_d = cfg.camera_attention_dim;
        let cam_e = cfg.camera_embed_dim;
        let cam_hd = cfg.camera_head_dim();
        let kb = loader.pp("keyboard_embed");
        Ok(Self {
            layer_idx,
            num_heads: cfg.camera_num_heads,
            head_dim: cam_hd,
            per_chunk_camera_attn: cfg.per_chunk_camera_attn,
            img_attn_q: loader.linear_no_quant("img_attn_q", d, cam_d)?,
            keyboard_embed_0: kb.linear_bias_no_quant("0", 64, cam_e)?,
            keyboard_embed_2: kb.linear_bias_no_quant("2", cam_e, cam_e)?,
            keyboard_attn_kv: loader.linear_no_quant("keyboard_attn_kv", cam_e, 2 * cam_d)?,
            key_attn_q_norm: loader.rms_norm("key_attn_q_norm", cam_hd, cfg.norm_eps)?,
            key_attn_k_norm: loader.rms_norm("key_attn_k_norm", cam_hd, cfg.norm_eps)?,
            proj_keyboard: loader.linear_no_quant("proj_keyboard", cam_d, d)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_in_place(
        &self,
        ctx: &StepCtx,
        img: &mut Tensor,
        cam_emb: &Tensor,
        t_lat: usize,
        hw: usize,
        cam_img_rope: &RopeTable,
        cam_kb_rope: &RopeTable,
    ) -> Result<()> {
        let (b, l_img, _d) = (img.dim(0)?, img.dim(1)?, img.dim(2)?);
        let cam_d = self.num_heads * self.head_dim;

        let mut img_q = self
            .img_attn_q
            .forward(ctx, img)?
            .view([b, l_img, self.num_heads, self.head_dim])?;

        let kb_h = self.keyboard_embed_0.forward(ctx, cam_emb)?;
        let kb_h = nn::silu(ctx, &kb_h)?;
        let kb_h = self.keyboard_embed_2.forward(ctx, &kb_h)?;
        let kb_kv = self.keyboard_attn_kv.forward(ctx, &kb_h)?; // [B, T_lat, 2*cam_d]

        let mut kb_k = kb_kv
            .narrow(2, 0, cam_d)?
            .contiguous(ctx)?
            .view([b, t_lat, self.num_heads, self.head_dim])?;
        let kb_v = kb_kv
            .narrow(2, cam_d, cam_d)?
            .contiguous(ctx)?
            .view([b, t_lat, self.num_heads, self.head_dim])?;

        // Per-head RMSNorm(64) + 1D temporal camera RoPE `[8, 28, 28]`.
        cam_img_rope.apply_in_place(ctx, &mut img_q, Some(&self.key_attn_q_norm))?;
        cam_kb_rope.apply_in_place(ctx, &mut kb_k, Some(&self.key_attn_k_norm))?;

        let attn = Attention::new(self.num_heads, self.head_dim);
        let attn_out = if self.per_chunk_camera_attn {
            // Exact per-frame cross-attention (`camera_chunk_size = 1`): frame `t`'s spatial
            // tokens `[B, H*W, 16, 64]` attend exclusively to `kb[t]` (`[B, 1, 16, 64]`).
            // Zero `row_bias`, mathematically exact, and O(L_img * 1)!
            let out = ctx.alloc([b, l_img, self.num_heads, self.head_dim], img_q.dtype())?;
            for t in 0..t_lat {
                let q_t = img_q.narrow(1, t * hw, hw)?.contiguous(ctx)?;
                let k_t = kb_k.narrow(1, t, 1)?.contiguous(ctx)?;
                let v_t = kb_v.narrow(1, t, 1)?.contiguous(ctx)?;
                let mut o_t = out.narrow(1, t * hw, hw)?;
                attn.forward_into(
                    ctx,
                    &q_t,
                    &k_t,
                    &v_t,
                    AttnSpec::new().with_exact_layer(true),
                    &mut o_t,
                )?;
            }
            out.view([b, l_img, cam_d])?
        } else {
            attn.forward(ctx, &img_q, &kb_k, &kb_v, AttnSpec::new().with_exact_layer(true))?
                .view([b, l_img, cam_d])?
        };

        let cam_out = self.proj_keyboard.forward(ctx, &attn_out)?;
        nn::add_in_place(ctx, img, &cam_out)?;
        Ok(())
    }
}

/// Paired streamed layer (`double_blocks.{i}` + `action_modules.{i}`, `41` tensors total).
#[derive(Debug, Clone)]
pub struct HyNomasLayerBlock {
    pub double: MMDoubleStreamBlock,
    pub action: ActionModule,
}

impl HyNomasLayerBlock {
    fn load(loader: &WeightLoader, layer_idx: usize, cfg: &HyNomasConfig) -> Result<Self> {
        let double = MMDoubleStreamBlock::load(
            &loader.pp(format!("double_blocks.{layer_idx}")),
            layer_idx,
            cfg,
        )?;
        let action = ActionModule::load(
            &loader.pp(format!("action_modules.{layer_idx}")),
            layer_idx,
            cfg,
        )?;
        Ok(Self { double, action })
    }
}

/// Inputs to one [`HyNomasDiT::forward`] call (denoising step OR post-segment KV write).
pub struct HyNomasForwardInput<'a> {
    /// Latent video `[B, C_in, T_lat, H_lat, W_lat]` (canonical `C_in = 32`).
    pub latents: &'a Tensor,
    /// Valid text hidden states from `Qwen2.5-VL-7B` `l_out-25` (`[B, L_txt_valid, 3584]`).
    pub text_hidden_states: &'a Tensor,
    /// Per-batch scalar timesteps in `[0.0, 1000.0]` (`len == B`).
    pub timesteps: &'a [f32],
    /// Optional packed normalized camera extrinsics `[B, T_lat, 64]` (when `None`, `ActionModule` is skipped).
    pub camera_extrinsics: Option<&'a Tensor>,
    /// Global latent frame counter from prior committed turns (3D RoPE temporal offset).
    pub global_frame_counter: usize,
    /// When `true`, stages current segment `[img_k, txt_k]` / `[img_v, txt_v]` into `kv_cache`.
    pub update_cache: bool,
    /// Current denoising step index (for attention telemetry/policy).
    pub step_idx: usize,
    /// Total denoising steps.
    pub total_steps: usize,
}

/// Complete 8.553B `HyNomasDiT` (`2,268` tensors).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct HyNomasRopeCacheKey {
    t_lat: usize,
    h_lat: usize,
    w_lat: usize,
    global_frame_counter: usize,
    has_cam: bool,
    cam_offset: usize,
}

pub struct HyNomasDiT {
    pub config: HyNomasConfig,
    pub pinned: PinnedModule<HyNomasPinned>,
    pub layers: StreamedBlocks<HyNomasLayerBlock>,
    cached_ropes: Option<(HyNomasRopeCacheKey, RopeTable, Option<(RopeTable, RopeTable)>)>,
}

impl HyNomasDiT {
    /// Load (or dry-run manifest) all `2,268` canonical tensors of `HyNomasDiT`.
    pub fn load(config: &HyNomasConfig, loader: &WeightLoader) -> Result<Self> {
        config.validate()?;
        let pinned = loader.pinned_group("pinned_shared", |g| {
            let img_in_cfg = Conv3dConfig::symmetric(
                config.in_channels,
                config.hidden_size,
                (
                    config.patch_size[0],
                    config.patch_size[1],
                    config.patch_size[2],
                ),
                (0, 0, 0),
            )
            .with_bias(true);
            Ok(HyNomasPinned {
                img_in: g.conv3d("img_in.proj", img_in_cfg)?,
                time_in: TimestepEmbedder::load(
                    &g.pp("time_in"),
                    config.time_freq_dim,
                    config.hidden_size,
                )?,
                txt_in: SingleTokenRefinerPerBlock::load(&g.pp("txt_in"), config)?,
                extrinsics_embedding_camctrl: g.linear_bias_no_quant(
                    "extrinsics_embedding_camctrl",
                    64,
                    64,
                )?,
                c2ws_hidden_states_layer1: g.linear_bias_no_quant(
                    "c2ws_hidden_states_layer1",
                    64,
                    64,
                )?,
                c2ws_hidden_states_layer2: g.linear_bias_no_quant(
                    "c2ws_hidden_states_layer2",
                    64,
                    64,
                )?,
                final_layer: HyNomasFinalLayer::load(&g.pp("final_layer"), config)?,
            })
        })?;

        let layers = loader.streamed_blocks(
            config.num_layers,
            |i| format!("double_blocks.{i}"),
            |i, g| HyNomasLayerBlock::load(g, i, config),
        )?;

        Ok(Self {
            config: config.clone(),
            pinned,
            layers,
            cached_ropes: None,
        })
    }

    /// Drop any cached persistent 3D/camera RoPE tables (e.g. on session scratch release).
    pub fn clear_cached_ropes(&mut self) {
        self.cached_ropes = None;
    }

    /// Execute one real values-free Hy-Nomas DiT forward step on `Engine::dry_run` (`cr-415`),
    /// declaring `DynamicBound::KvGrowthBound` and allocating persistent N-layer KV tensors.
    pub fn dry_run_step(
        cfg: &HyNomasConfig,
        ctx: &mut StepCtx,
        req: &crate::config::HyNomasTurnMemoryRequest,
        loader: &WeightLoader,
    ) -> Result<()> {
        let b = req.batch.max(1) as usize;
        let lat_h = ((req.height / crate::config::HY_NOMAS_SPATIAL_COMPRESSION).max(1)) as usize;
        let lat_w = ((req.width / crate::config::HY_NOMAS_SPATIAL_COMPRESSION).max(1)) as usize;
        let lat_t = ((req.frames / crate::config::HY_NOMAS_TEMPORAL_COMPRESSION).max(1)) as usize;
        let img_tokens = lat_t * lat_h * lat_w;
        let txt_tokens = (req.text_tokens as usize).clamp(1, crate::config::HY_NOMAS_MAX_TEXT_TOKENS);
        let total = img_tokens + txt_tokens;
        let retained_frames = req.committed_history_frames.min(cfg.past_frames);
        let hist_tokens =
            (retained_frames * lat_h * lat_w).saturating_add(req.retained_text_tokens as usize);
        let elem_bytes = match req.active_dtype {
            DType::F32 => 4u64,
            DType::Bf16 | DType::Fp16 => 2u64,
            _ => 1u64,
        };
        let bytes_per_kv_token =
            (b as u64) * (cfg.num_heads as u64) * (cfg.head_dim as u64) * 2 * elem_bytes;

        ctx.declare_dynamic_bound(strassen::plan::DynamicBound::KvGrowthBound {
            initial_tokens: total,
            max_tokens: hist_tokens.saturating_add(total),
            bytes_per_token: bytes_per_kv_token,
        });

        let mut dit = Self::load(cfg, loader)?;
        let latents =
            ctx.alloc_persistent([b, cfg.in_channels, lat_t, lat_h, lat_w], req.active_dtype)?;
        let text =
            ctx.alloc_persistent([b, txt_tokens, cfg.text_embed_dim], req.active_dtype)?;
        let cam = ctx.alloc_persistent([b, lat_t, 64], req.active_dtype)?;
        if hist_tokens > 0 {
            match req.kv_storage {
                crate::kv_cache::KvStorageDtype::Float => {
                    for _ in 0..cfg.num_layers {
                        let _k = ctx.alloc_persistent(
                            [b, hist_tokens, cfg.num_heads, cfg.head_dim],
                            req.active_dtype,
                        )?;
                        let _v = ctx.alloc_persistent(
                            [b, hist_tokens, cfg.num_heads, cfg.head_dim],
                            req.active_dtype,
                        )?;
                    }
                }
                crate::kv_cache::KvStorageDtype::Int8 => {
                    let _k_stg = ctx.alloc_persistent(
                        [b, hist_tokens, cfg.num_heads, cfg.head_dim],
                        req.active_dtype,
                    )?;
                    let _v_stg = ctx.alloc_persistent(
                        [b, hist_tokens, cfg.num_heads, cfg.head_dim],
                        req.active_dtype,
                    )?;
                }
            }
        }
        let timesteps = vec![500.0_f32; b];
        let input = HyNomasForwardInput {
            latents: &latents,
            text_hidden_states: &text,
            timesteps: &timesteps,
            camera_extrinsics: Some(&cam),
            global_frame_counter: 0,
            update_cache: false,
            step_idx: 0,
            total_steps: 8,
        };
        let _ = dit.forward(ctx, &input, None, None)?;
        Ok(())
    }

    /// Execute one DiT forward pass predicting velocity `[B, C_out, T_lat, H_lat, W_lat]`.
    ///
    /// - Uses `ctx.scope` per streamed layer so scratch stays bounded across all 54 blocks.
    /// - Uses `StepGraph` (with caller-supplied `slot_namespace` via [`StepGraph::with_slot_namespace`])
    ///   when `graph` is provided and `input.update_cache == false`.
    pub fn forward(
        &mut self,
        ctx: &mut StepCtx,
        input: &HyNomasForwardInput<'_>,
        mut kv_cache: Option<&mut HyNomasKvCache>,
        graph: Option<&mut StepGraph>,
    ) -> Result<Tensor> {
        let lat = input.latents;
        if lat.ndim() != 5 {
            return Err(Error::Config(format!(
                "HyNomasDiT expects 5D latents [B, C, T, H, W], got {:?}",
                lat.shape()
            )));
        }
        let (b, c, t_lat, h_lat, w_lat) = (
            lat.dim(0)?,
            lat.dim(1)?,
            lat.dim(2)?,
            lat.dim(3)?,
            lat.dim(4)?,
        );
        if c != self.config.in_channels {
            return Err(Error::Config(format!(
                "HyNomasDiT latent channels {c} != configured {}",
                self.config.in_channels
            )));
        }
        if input.timesteps.len() != b {
            return Err(Error::Config(format!(
                "HyNomasDiT timesteps len {} != batch {b}",
                input.timesteps.len()
            )));
        }
        let dtype = lat.dtype();
        if let Some(cache) = kv_cache.as_deref_mut() {
            cache.ensure_active_ready(ctx, dtype)?;
        }
        let hw = h_lat * w_lat;
        let l_img = t_lat * hw;
        let l_txt = input.text_hidden_states.dim(1)?;
        let hist_len = kv_cache.as_deref().map_or(0, HyNomasKvCache::active_token_len);
        let kv_gen = kv_cache.as_deref().map_or(0u64, HyNomasKvCache::buffer_generation);

        // 1. Pinned shared prologue: scope every temporary (`img_5d`, refiner intermediates,
        //    camera MLP intermediates) via `ctx.scoped_out` so only compact outputs stay in scratch.
        let (mut img, mut txt, vec_emb, vec_silu, cam_emb) = self.pinned.with_pinned(ctx, |p| {
            let img_tok = ctx.scoped_out([b, l_img, self.config.hidden_size], dtype, |s, out| {
                let img_5d = p.img_in.forward(s, lat)?;
                let tok = img_5d
                    .permute(&[0, 2, 3, 4, 1])?
                    .contiguous(s)?
                    .view([b, l_img, self.config.hidden_size])?;
                nn::copy_into(s, &tok, out)
            })?;

            let vec = ctx.scoped_out([b, self.config.hidden_size], dtype, |s, out| {
                let v = p.time_in.forward(s, input.timesteps, dtype)?;
                nn::copy_into(s, &v, out)
            })?;
            let vec_silu = nn::silu(ctx, &vec)?;

            let txt_tok = ctx.scoped_out([b, l_txt, self.config.hidden_size], dtype, |s, out| {
                let t = p
                    .txt_in
                    .forward(s, input.text_hidden_states, input.timesteps)?;
                nn::copy_into(s, &t, out)
            })?;

            let cam_emb = match input.camera_extrinsics {
                Some(ext) => {
                    if ext.dim(0)? != b || ext.dim(1)? != t_lat || ext.dim(2)? != 64 {
                        return Err(Error::Config(format!(
                            "HyNomasDiT camera_extrinsics shape {:?} != [{b}, {t_lat}, 64]",
                            ext.shape()
                        )));
                    }
                    Some(ctx.scoped_out([b, t_lat, 64], dtype, |s, out| {
                        let ce = p.preprocess_camera(s, ext)?;
                        nn::copy_into(s, &ce, out)
                    })?)
                }
                None => None,
            };

            Ok((img_tok, txt_tok, vec, vec_silu, cam_emb))
        })?;

        // 2. Reuse or build cached persistent 3D RoPE + optional camera 1D temporal RoPE so
        //    multi-step `StepGraph` replay never reads freed per-step RoPE GPU memory (`Xid 31`).
        let has_cam = cam_emb.is_some();
        let cam_offset = if has_cam && self.config.use_global_camera_rope_offset {
            input.global_frame_counter
        } else {
            0
        };
        let rope_key = HyNomasRopeCacheKey {
            t_lat,
            h_lat,
            w_lat,
            global_frame_counter: input.global_frame_counter,
            has_cam,
            cam_offset,
        };
        let (img_rope, cam_ropes) = if let Some((ck, r_img, r_cam)) = self.cached_ropes.as_ref()
            && ck == &rope_key
        {
            (r_img.clone(), r_cam.clone())
        } else {
            let r_img = build_hy_nomas_3d_rope(
                ctx,
                t_lat,
                h_lat,
                w_lat,
                input.global_frame_counter,
                self.config.rope_axes_dim,
                self.config.rope_theta,
            )?;
            let r_cam = if has_cam {
                let cam_img_rope = build_camera_img_rope(
                    ctx,
                    t_lat,
                    hw,
                    cam_offset,
                    self.config.camera_rope_axes_dim,
                    self.config.rope_theta,
                )?;
                let cam_kb_rope = build_camera_temporal_rope(
                    ctx,
                    t_lat,
                    cam_offset,
                    self.config.camera_rope_axes_dim,
                    self.config.rope_theta,
                )?;
                Some((cam_img_rope, cam_kb_rope))
            } else {
                None
            };
            self.cached_ropes = Some((rope_key, r_img.clone(), r_cam.clone()));
            (r_img, r_cam)
        };

        // 3. Stream all 54 paired (MMDoubleStreamBlock + ActionModule) blocks.
        // Only capture/replay CUDA graphs during pure denoising (`!update_cache` and float/no KV
        // host reads); INT8 KV dequant reads host buffers so runs eagerly inside `ctx.scope`.
        let can_graph = graph.is_some()
            && !input.update_cache
            && kv_cache.as_deref().is_none_or(|c| {
                c.active_token_len() == 0
                    || matches!(c.config().storage, crate::kv_cache::KvStorageDtype::Float)
            });
        let kv_gen_lo = (kv_gen & 0xFFFF_FFFF) as usize;
        let kv_gen_hi = (kv_gen >> 32) as usize;
        let lora_fp = ctx.loras().fingerprint();
        let attn_fp = {
            const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
            const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
            let repr = format!("{:?}", ctx.attn_policy());
            let mut h = FNV_OFFSET;
            for &b in repr.as_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(FNV_PRIME);
            }
            h
        };
        let r_img_cos = img_rope.cos().storage_va_fingerprint();
        let r_img_sin = img_rope.sin().storage_va_fingerprint();
        let (r_ci_cos, r_ci_sin, r_ck_cos, r_ck_sin) = match cam_ropes.as_ref() {
            Some((ci, ck)) => (
                ci.cos().storage_va_fingerprint(),
                ci.sin().storage_va_fingerprint(),
                ck.cos().storage_va_fingerprint(),
                ck.sin().storage_va_fingerprint(),
            ),
            None => (0, 0, 0, 0),
        };
        let geom_hash = geometry_hash(&[
            b,
            t_lat,
            h_lat,
            w_lat,
            l_txt,
            hist_len,
            usize::from(cam_emb.is_some()),
            input.global_frame_counter,
            kv_gen_lo,
            kv_gen_hi,
            ctx.loras().len(),
            (lora_fp & 0xffff_ffff) as usize,
            (lora_fp >> 32) as usize,
            (attn_fp & 0xffff_ffff) as usize,
            (attn_fp >> 32) as usize,
            (r_img_cos & 0xffff_ffff) as usize,
            (r_img_cos >> 32) as usize,
            (r_img_sin & 0xffff_ffff) as usize,
            (r_img_sin >> 32) as usize,
            (r_ci_cos & 0xffff_ffff) as usize,
            (r_ci_cos >> 32) as usize,
            (r_ci_sin & 0xffff_ffff) as usize,
            (r_ci_sin >> 32) as usize,
            (r_ck_cos & 0xffff_ffff) as usize,
            (r_ck_cos >> 32) as usize,
            (r_ck_sin & 0xffff_ffff) as usize,
            (r_ck_sin >> 32) as usize,
        ]);

        let active_graph = if can_graph { graph } else { None };
        self.layers.for_each_with_geometry(
            ctx,
            geom_hash,
            active_graph,
            |s, _layer_idx, blk| {
                s.scope(|sc| {
                    blk.double.forward_in_place(
                        sc,
                        &mut img,
                        &mut txt,
                        &vec_silu,
                        &img_rope,
                        kv_cache.as_deref_mut(),
                        input.update_cache,
                        input.step_idx,
                        input.total_steps,
                    )?;
                    if let (Some(ce), Some((ci_rope, ck_rope))) =
                        (cam_emb.as_ref(), cam_ropes.as_ref())
                    {
                        blk.action.forward_in_place(
                            sc, &mut img, ce, t_lat, hw, ci_rope, ck_rope,
                        )?;
                    }
                    Ok(())
                })
            },
        )?;

        // 4. Final AdaLN + linear projection -> unpatchify [B, C_out, T_lat, H_lat, W_lat].
        self.pinned.with_pinned(ctx, |p| {
            ctx.scoped_out([b, self.config.out_channels, t_lat, h_lat, w_lat], dtype, |s, out| {
                let out_tokens = p.final_layer.forward(s, &img, &vec_emb)?;
                let out_5d = out_tokens
                    .view([b, t_lat, h_lat, w_lat, self.config.out_channels])?
                    .permute(&[0, 4, 1, 2, 3])?
                    .contiguous(s)?;
                nn::copy_into(s, &out_5d, out)
            })
        })
    }
}

// ============================================================================
// Internal helpers (zero unsafe, CUDA-graph-safe on B=1 and B>1)
// ============================================================================

fn upload_2d_f32(
    ctx: &StepCtx,
    vals: &[f32],
    rows: usize,
    cols: usize,
    dtype: DType,
) -> Result<Tensor> {
    match dtype {
        DType::Bf16 => ctx.from_host_f32_as_bf16(vals, [rows, cols]),
        DType::F32 => ctx.from_host_f32(vals, [rows, cols]),
        other => {
            let tmp = ctx.from_host_f32(vals, [rows, cols])?;
            nn::to_dtype(ctx, &tmp, other)
        }
    }
}

fn mean_over_seq(
    ctx: &StepCtx,
    x: &Tensor,
    b: usize,
    seq: usize,
    dim: usize,
    dtype: DType,
) -> Result<Tensor> {
    if b == 0 || dim == 0 {
        return ctx.alloc([b, dim], dtype);
    }
    if seq == 0 {
        return upload_2d_f32(ctx, &vec![0.0_f32; b * dim], b, dim, dtype);
    }
    ctx.scoped_out([b, dim], dtype, |s, dst| {
        if s.engine().is_dry_run() {
            return Ok(());
        }
        let x_c = nn::contiguous(s, x)?;
        let x_nchw = nn::contiguous(s, &x_c.view([b, seq, dim])?.permute(&[0, 2, 1])?)?
            .view([b, dim, seq, 1])?;
        let pooled = nn::adaptive_avg_pool2d_1x1(s, &x_nchw)?.view([b, dim])?;
        let out = nn::to_dtype(s, &pooled, dtype)?;
        nn::copy_into(s, &out, dst)
    })
}

fn apply_batch_adaln_ln(
    ctx: &StepCtx,
    ln: &LayerNorm,
    x: &Tensor,
    mod_raw: &Tensor,
    shift_offset: usize,
    scale_offset: usize,
    d: usize,
) -> Result<Tensor> {
    let b = x.dim(0)?;
    if b == 1 {
        let row = mod_raw.view([mod_raw.dim(1)?])?;
        let shift = row.narrow(0, shift_offset, d)?;
        let scale = row.narrow(0, scale_offset, d)?;
        return ln.forward_adaln(ctx, x, &shift, &scale);
    }
    let seq = x.dim(1)?;
    let out = ctx.alloc([b, seq, d], x.dtype())?;
    for bi in 0..b {
        let xb = x.narrow(0, bi, 1)?;
        let mb = mod_raw.narrow(0, bi, 1)?.view([mod_raw.dim(1)?])?;
        let shift = mb.narrow(0, shift_offset, d)?;
        let scale = mb.narrow(0, scale_offset, d)?;
        let nb = ln.forward_adaln(ctx, &xb, &shift, &scale)?;
        let mut ob = out.narrow(0, bi, 1)?;
        nn::copy_into(ctx, &nb, &mut ob)?;
    }
    Ok(out)
}

fn apply_batch_gate_residual(
    ctx: &StepCtx,
    x: &mut Tensor,
    delta: &Tensor,
    mod_raw: &Tensor,
    gate_offset: usize,
    d: usize,
) -> Result<()> {
    let b = x.dim(0)?;
    if b == 1 {
        let row = mod_raw.view([mod_raw.dim(1)?])?;
        let gate = row.narrow(0, gate_offset, d)?;
        return nn::gate_residual_in_place(ctx, x, delta, Some(&gate));
    }
    for bi in 0..b {
        let mut xb = x.narrow(0, bi, 1)?;
        let db = delta.narrow(0, bi, 1)?;
        let mb = mod_raw.narrow(0, bi, 1)?.view([mod_raw.dim(1)?])?;
        let gate = mb.narrow(0, gate_offset, d)?;
        nn::gate_residual_in_place(ctx, &mut xb, &db, Some(&gate))?;
    }
    Ok(())
}
