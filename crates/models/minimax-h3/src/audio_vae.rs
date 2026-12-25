//! Strict-FP32 MiniMax-H3 Audio VAE (`AutoencoderKLMiniMaxH3Audio`) as pure stateless `Ops<'g>`
//! networks on the Strassen Developer API (1,087 FP32 checkpoint tensors, 32 kHz stereo,
//! `hop = 800`, 40 Hz latent rate, zero legacy `v1`).
//!
//! Folds PyTorch `weight_norm` (`weight_g`/`weight_v` -> folded `weight`) via
//! [`fold_weight_norm_dim0`] when mounting into [`strassen::author::CheckpointWeightStore`].

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use strassen::author::CheckpointWeightStore;
use strassen::author::net::BiasMode;
use strassen::prelude::*;
use strassen_components::fixture::convert_bytes_to_f32;
use tensorfs::store::Checkpoint;

pub use strassen_media::audio::kaiser_sinc_filter1d;

/// Fold PyTorch `torch.nn.utils.weight_norm(..., dim=0)` at load time:
/// `w[i, ...] = (weight_g[i] / ||weight_v[i, ...]||_2) * weight_v[i, ...]`.
pub fn fold_weight_norm_dim0(
    weight_g: &[f32],
    weight_v: &[f32],
    dim0: usize,
    inner_stride: usize,
) -> strassen::Result<Vec<f32>> {
    let expected_v = dim0
        .checked_mul(inner_stride)
        .ok_or_else(|| strassen::Error::Config("fold_weight_norm_dim0: size overflow".into()))?;
    if weight_g.len() != dim0 || weight_v.len() != expected_v {
        return Err(strassen::Error::Config(format!(
            "fold_weight_norm_dim0: len mismatch g={} (exp {dim0}), v={} (exp {expected_v})",
            weight_g.len(),
            weight_v.len()
        )));
    }
    let mut folded = vec![0.0f32; expected_v];
    for i in 0..dim0 {
        let row = &weight_v[i * inner_stride..(i + 1) * inner_stride];
        let norm = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
        let scale = if norm > 0.0 { f64::from(weight_g[i]) / norm } else { 0.0 };
        for (o, &v) in folded[i * inner_stride..(i + 1) * inner_stride].iter_mut().zip(row) {
            *o = (f64::from(v) * scale) as f32;
        }
    }
    Ok(folded)
}

use crate::{H3_AUDIO_LATENTS_PER_SECOND, H3_AUDIO_SAMPLING_RATE, MinimaxH3Error, Result};

/// Exact canonical tensor count of `AutoencoderKLMiniMaxH3Audio`.
pub const H3_AUDIO_VAE_CANONICAL_TENSOR_COUNT: usize = 1087;
/// Default weight slot for mounted folded Audio VAE weights.
pub const H3_AUDIO_VAE_SLOT: &str = "audio_vae";

const LAYER_NORM_EPS: f32 = 1e-5;

/// Official 32-channel per-channel audio latent means (`model-config.json`).
pub const H3_AUDIO_LATENTS_MEAN: [f32; 32] = [
    -0.020_211_687, 0.387_646_65, -0.043_982_798, -0.285_915_14, 0.081_796_86, -0.357_826_4,
    0.040_623_81, -0.015_525_345, -0.223_362_48, 0.182_100_68, 0.294_177_86, -0.079_011_68,
    -0.056_815_074, -0.369_902_82, -0.316_163_15, 0.590_595_1, -0.052_139_57, 0.013_673_16,
    -0.036_916_48, 0.097_326_61, -0.339_466_24, -0.306_856_78, -0.245_045_99, -0.034_698_524,
    0.028_680_322, -0.212_177_8, -0.167_826_31, 0.322_128_8, -0.122_305_59, 0.435_660_5,
    -0.050_259_92, 0.397_925_82,
];

/// Official 32-channel per-channel audio latent standard deviations (`model-config.json`).
pub const H3_AUDIO_LATENTS_STD: [f32; 32] = [
    1.689_552_4, 2.762_637_4, 1.794_534_4, 1.680_168_2, 1.639_022_7, 2.778_829_8, 1.765_909,
    1.619_975_8, 2.633_652_4, 1.853_935_7, 2.505_649_8, 1.811_019_2, 1.957_965_8, 1.668_549_8,
    1.492_247, 3.298_670_3, 1.949_180_5, 1.872_000_3, 1.833_408, 1.648_807, 1.617_695_8,
    1.913_145, 1.569_524_5, 1.694_366, 1.831_842_1, 1.554_063_8, 1.934_493, 1.599_198_2,
    1.718_046, 1.630_722, 1.866_122_6, 1.561_376_8,
];

/// Complete structural hyperparameters of `AutoencoderKLMiniMaxH3Audio`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct H3AudioVaeConfig {
    pub sampling_rate: u32,
    pub encoder_dim: usize,
    pub encoder_rates: Vec<usize>,
    pub latent_dim: usize,
    pub latent_channels: usize,
    pub num_attention_heads: usize,
    pub mlp_ratio: usize,
    pub decoder_dim: usize,
    pub decoder_rates: Vec<usize>,
    pub decoder_kernel_sizes: Vec<usize>,
    pub resblock_kernel_sizes: Vec<usize>,
    pub resblock_dilation_sizes: Vec<Vec<usize>>,
    pub activation_upsample_ratio: usize,
    pub activation_kernel_size: usize,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
}

impl Default for H3AudioVaeConfig {
    fn default() -> Self {
        Self::canonical()
    }
}

impl H3AudioVaeConfig {
    pub fn canonical() -> Self {
        Self {
            sampling_rate: H3_AUDIO_SAMPLING_RATE,
            encoder_dim: 64,
            encoder_rates: vec![2, 4, 4, 5, 5],
            latent_dim: 2048,
            latent_channels: 32,
            num_attention_heads: 8,
            mlp_ratio: 2,
            decoder_dim: 1024,
            decoder_rates: vec![5, 5, 2, 2, 2, 2, 2],
            decoder_kernel_sizes: vec![9, 9, 4, 4, 4, 4, 4],
            resblock_kernel_sizes: vec![3, 7, 11],
            resblock_dilation_sizes: vec![vec![1, 3, 5], vec![1, 3, 5], vec![1, 3, 5]],
            activation_upsample_ratio: 2,
            activation_kernel_size: 12,
            latents_mean: H3_AUDIO_LATENTS_MEAN.to_vec(),
            latents_std: H3_AUDIO_LATENTS_STD.to_vec(),
        }
    }

    #[inline]
    pub fn hop_length(&self) -> usize {
        self.encoder_rates.iter().copied().product()
    }

    #[inline]
    pub fn latents_per_second(&self) -> u32 {
        self.sampling_rate
            .checked_div(self.hop_length() as u32)
            .unwrap_or(H3_AUDIO_LATENTS_PER_SECOND)
    }

    #[inline]
    pub fn decoder_final_channels(&self) -> usize {
        self.decoder_dim >> self.decoder_rates.len()
    }

    pub fn validate(&self) -> Result<()> {
        let enc_hop: usize = self.encoder_rates.iter().copied().product();
        let dec_hop: usize = self.decoder_rates.iter().copied().product();
        if self.sampling_rate == 0
            || self.encoder_dim == 0
            || self.decoder_dim == 0
            || enc_hop == 0
            || enc_hop != dec_hop
            || self.latent_dim == 0
            || self.latent_channels == 0
            || !self.latent_dim.is_multiple_of(self.latent_channels)
            || self.num_attention_heads == 0
            || !self.latent_dim.is_multiple_of(self.num_attention_heads)
            || self.latents_mean.len() != self.latent_channels
            || self.latents_std.len() != self.latent_channels
            || self.latents_std.iter().any(|&s| !s.is_finite() || s <= 0.0)
        {
            return Err(MinimaxH3Error::Config("invalid H3AudioVaeConfig".into()));
        }
        Ok(())
    }
}

/// Mount all 1,087 strict-FP32 Audio VAE tensors from `checkpoint`'s `"audio_vae"` component onto
/// `store` under `slot`, folding `weight_g`/`weight_v` via [`fold_weight_norm_dim0`] and packing
/// `pre_block.attn.qkv.bias` + pooling helpers once at load time.
pub fn mount_h3_audio_vae_checkpoint(
    cfg: &H3AudioVaeConfig,
    checkpoint: &Checkpoint,
    store: &CheckpointWeightStore,
    slot: &str,
) -> Result<()> {
    cfg.validate()?;
    let comp = checkpoint
        .component("audio_vae")
        .map_err(|e| MinimaxH3Error::Config(format!("missing `audio_vae` component: {e}")))?;

    let mut raw_f32: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for tensor in &comp.tensors {
        let raw = checkpoint
            .read("audio_vae", &tensor.key)
            .map_err(|e| MinimaxH3Error::Config(format!("read audio_vae.{}: {e}", tensor.key)))?;
        let dtype_str = match &tensor.dtype {
            tensorfs::format::Dtype::F32 => "F32",
            tensorfs::format::Dtype::BF16 => "BF16",
            tensorfs::format::Dtype::F16 => "F16",
            other => {
                return Err(MinimaxH3Error::Config(format!(
                    "unsupported audio_vae tensor {} dtype {other:?}",
                    tensor.key
                )));
            }
        };
        let vals = convert_bytes_to_f32(dtype_str, &raw)
            .map_err(|e| MinimaxH3Error::Config(format!("decode audio_vae.{}: {e}", tensor.key)))?;
        raw_f32.insert(tensor.key.clone(), vals);
    }

    let get = |k: &str| -> Result<&[f32]> {
        raw_f32
            .get(k)
            .map(Vec::as_slice)
            .ok_or_else(|| MinimaxH3Error::Config(format!("missing audio_vae tensor {k:?}")))
    };
    let ins = |k: &str, shape: &[usize], vals: &[f32]| -> Result<()> {
        store
            .insert_f32(slot, k, shape.to_vec(), vals)
            .map_err(|e| MinimaxH3Error::Runtime(e.to_string()))?;
        Ok(())
    };
    let fold_c1d = |prefix: &str, out_c: usize, in_c: usize, k: usize, has_bias: bool| -> Result<()> {
        let weight_key = format!("{prefix}.weight");
        if let Some(pre_folded) = raw_f32.get(&weight_key) {
            ins(&weight_key, &[out_c, in_c, k], pre_folded)?;
        } else {
            let folded = fold_weight_norm_dim0(
                get(&format!("{prefix}.weight_g"))?,
                get(&format!("{prefix}.weight_v"))?,
                out_c,
                in_c * k,
            )
            .map_err(|e| MinimaxH3Error::Config(e.to_string()))?;
            ins(&weight_key, &[out_c, in_c, k], &folded)?;
        }
        if has_bias {
            ins(&format!("{prefix}.bias"), &[out_c], get(&format!("{prefix}.bias"))?)?;
        }
        Ok(())
    };
    let fold_ct1d = |prefix: &str, in_c: usize, out_c: usize, k: usize| -> Result<()> {
        let weight_key = format!("{prefix}.weight");
        if let Some(pre_folded) = raw_f32.get(&weight_key) {
            ins(&weight_key, &[in_c, out_c, k], pre_folded)?;
        } else {
            let folded = fold_weight_norm_dim0(
                get(&format!("{prefix}.weight_g"))?,
                get(&format!("{prefix}.weight_v"))?,
                in_c,
                out_c * k,
            )
            .map_err(|e| MinimaxH3Error::Config(e.to_string()))?;
            ins(&weight_key, &[in_c, out_c, k], &folded)?;
        }
        ins(&format!("{prefix}.bias"), &[out_c], get(&format!("{prefix}.bias"))?)
    };

    // 1. DAC Encoder
    fold_c1d("encoder.block.0", cfg.encoder_dim, 1, 7, true)?;
    let mut ch = cfg.encoder_dim;
    for (stage_idx, &stride) in cfg.encoder_rates.iter().enumerate() {
        let block_idx = stage_idx + 1;
        let out_c = ch * 2;
        for res_idx in 0..3 {
            let base = format!("encoder.block.{block_idx}.block.{res_idx}.block");
            ins(&format!("{base}.0.alpha"), &[1, ch, 1], get(&format!("{base}.0.alpha"))?)?;
            fold_c1d(&format!("{base}.1"), ch, ch, 7, true)?;
            ins(&format!("{base}.2.alpha"), &[1, ch, 1], get(&format!("{base}.2.alpha"))?)?;
            fold_c1d(&format!("{base}.3"), ch, ch, 1, true)?;
        }
        ins(
            &format!("encoder.block.{block_idx}.block.3.alpha"),
            &[1, ch, 1],
            get(&format!("encoder.block.{block_idx}.block.3.alpha"))?,
        )?;
        fold_c1d(&format!("encoder.block.{block_idx}.block.4"), out_c, ch, 2 * stride, true)?;
        ch = out_c;
    }
    let post_snake = cfg.encoder_rates.len() + 1;
    let post_conv = cfg.encoder_rates.len() + 2;
    ins(
        &format!("encoder.block.{post_snake}.alpha"),
        &[1, ch, 1],
        get(&format!("encoder.block.{post_snake}.alpha"))?,
    )?;
    fold_c1d(&format!("encoder.block.{post_conv}"), cfg.latent_dim, ch, 3, true)?;

    // 2. pre_block + latent projections
    let (ld, lc, mlp_h) = (cfg.latent_dim, cfg.latent_channels, cfg.latent_channels * cfg.mlp_ratio);
    for (k, sh) in [
        ("pre_block.norm1.weight", vec![ld]),
        ("pre_block.norm1.bias", vec![ld]),
        ("pre_block.attn.qkv.weight", vec![3 * ld, ld]),
        ("pre_block.attn.proj.weight", vec![lc, lc]),
        ("pre_block.attn.proj.bias", vec![lc]),
        ("pre_block.proj.weight", vec![lc, ld]),
        ("pre_block.proj.bias", vec![lc]),
        ("pre_block.norm3.weight", vec![ld]),
        ("pre_block.norm3.bias", vec![ld]),
        ("pre_block.norm2.weight", vec![lc]),
        ("pre_block.norm2.bias", vec![lc]),
        ("pre_block.mlp.norm.weight", vec![lc]),
        ("pre_block.mlp.norm.bias", vec![lc]),
        ("pre_block.mlp.w0.weight", vec![mlp_h, lc]),
        ("pre_block.mlp.w0.bias", vec![mlp_h]),
        ("pre_block.mlp.w1.weight", vec![mlp_h, lc]),
        ("pre_block.mlp.w1.bias", vec![mlp_h]),
        ("pre_block.mlp.w2.weight", vec![lc, mlp_h]),
        ("pre_block.mlp.w2.bias", vec![lc]),
        ("mean_proj.weight", vec![lc, lc, 1]),
        ("mean_proj.bias", vec![lc]),
        ("dec_in_proj.weight", vec![ld, lc, 1]),
        ("dec_in_proj.bias", vec![ld]),
    ] {
        ins(k, &sh, get(k)?)?;
    }
    if let Some(pre_cat) = raw_f32.get("pre_block.attn.qkv.bias") {
        ins("pre_block.attn.qkv.bias", &[3 * ld], pre_cat)?;
    } else {
        let mut qkv_bias = Vec::with_capacity(3 * ld);
        qkv_bias.extend_from_slice(get("pre_block.attn.q_bias")?);
        qkv_bias.extend_from_slice(get("pre_block.attn.zero_k_bias")?);
        qkv_bias.extend_from_slice(get("pre_block.attn.v_bias")?);
        ins("pre_block.attn.qkv.bias", &[3 * ld], &qkv_bias)?;
    }

    // Uniform head-mean & adaptive-avg-pool projection matrix `[lc, ld]` (combines head mean-pool
    // across `num_attention_heads` with `adaptive_avg_pool1d(head_dim -> lc)` in one F32 linear!).
    let hd = ld / cfg.num_attention_heads;
    let inv_h = 1.0_f64 / (cfg.num_attention_heads as f64);
    let mut pool_w = vec![0.0_f32; lc * ld];
    for o in 0..lc {
        let d_start = (o * hd) / lc;
        let d_end = ((o + 1) * hd).div_ceil(lc).min(hd);
        let coeff = (inv_h / ((d_end - d_start).max(1) as f64)) as f32;
        for h in 0..cfg.num_attention_heads {
            for d in d_start..d_end {
                pool_w[o * ld + h * hd + d] = coeff;
            }
        }
    }
    ins("pre_block.attn.pool.weight", &[lc, ld], &pool_w)?;

    // 3. BigVGAN Decoder
    fold_c1d("decoder.conv_pre", cfg.decoder_dim, ld, 7, true)?;
    let num_kernels = cfg.resblock_kernel_sizes.len();
    let act_k = cfg.activation_kernel_size;
    let ins_act = |prefix: &str, channels: usize| -> Result<()> {
        ins(&format!("{prefix}.act.alpha"), &[channels], get(&format!("{prefix}.act.alpha"))?)?;
        ins(&format!("{prefix}.act.beta"), &[channels], get(&format!("{prefix}.act.beta"))?)?;
        ins(&format!("{prefix}.upsample.filter"), &[act_k], get(&format!("{prefix}.upsample.filter"))?)?;
        ins(
            &format!("{prefix}.downsample.lowpass.filter"),
            &[act_k],
            get(&format!("{prefix}.downsample.lowpass.filter"))?,
        )
    };
    for (i, &k_up) in cfg.decoder_kernel_sizes.iter().enumerate() {
        let in_c = cfg.decoder_dim >> i;
        let out_c = cfg.decoder_dim >> (i + 1);
        fold_ct1d(&format!("decoder.ups.{i}.0"), in_c, out_c, k_up)?;
        for j in 0..num_kernels {
            let rb_idx = i * num_kernels + j;
            let rk = cfg.resblock_kernel_sizes[j];
            let num_dil = cfg.resblock_dilation_sizes[j].len();
            for d_idx in 0..num_dil {
                fold_c1d(&format!("decoder.resblocks.{rb_idx}.convs1.{d_idx}"), out_c, out_c, rk, true)?;
                fold_c1d(&format!("decoder.resblocks.{rb_idx}.convs2.{d_idx}"), out_c, out_c, rk, true)?;
                ins_act(&format!("decoder.resblocks.{rb_idx}.activations.{}", 2 * d_idx), out_c)?;
                ins_act(&format!("decoder.resblocks.{rb_idx}.activations.{}", 2 * d_idx + 1), out_c)?;
            }
        }
    }
    let final_c = cfg.decoder_final_channels();
    ins_act("decoder.activation_post", final_c)?;
    fold_c1d("decoder.conv_post", 1, final_c, 7, false)?;
    Ok(())
}

/// Build an additive causal attention mask `[1, 1, seq, seq]` (`0.0` for `k <= q`, `-1e9` for `k > q`).
pub fn build_causal_attn_mask_f32(seq: usize) -> Vec<f32> {
    let mut mask = vec![0.0_f32; seq * seq];
    for q in 0..seq {
        for k in (q + 1)..seq {
            mask[q * seq + k] = -1.0e9_f32;
        }
    }
    mask
}

/// Pure stateless `Ops<'g>` strict-FP32 DAC + `pre_block` + `mean_proj` audio encoder.
///
/// Input: `pcm` `[B, 1, L_padded]` (where `L_padded` is a positive multiple of `cfg.hop_length()`),
/// `causal_mask` `[1, 1, T, T]` (`T = L_padded / hop_length`).
/// Output: raw unnormalized posterior mode `[B, latent_channels, T]` (`DType::F32`).
pub fn forward_h3_audio_encode<'g>(
    ops: &Ops<'g>,
    cfg: &H3AudioVaeConfig,
    pcm: Value<'g>,
    causal_mask: Value<'g>,
) -> AuthorResult<Value<'g>> {
    let shape = ops.shape(pcm)?;
    let (batch, seq_len) = (shape[0], shape[2] / cfg.hop_length());

    let mut h = ops.conv1d("encoder.block.0", pcm, cfg.encoder_dim, 7, 1, 3, 3, 1, 1, 0, BiasMode::Required)?;
    let mut ch = cfg.encoder_dim;
    for (stage_idx, &stride) in cfg.encoder_rates.iter().enumerate() {
        let block_idx = stage_idx + 1;
        let out_c = ch * 2;
        for (res_idx, dilation) in [1usize, 3, 9].into_iter().enumerate() {
            let base = format!("encoder.block.{block_idx}.block.{res_idx}.block");
            let pad = 3 * dilation;
            let r = ops.snake1d(&format!("{base}.0"), h, &format!("{base}.0.alpha"), &[1, ch, 1], false)?;
            let r = ops.conv1d(&format!("{base}.1"), r, ch, 7, 1, pad, pad, dilation, 1, 0, BiasMode::Required)?;
            let r = ops.snake1d(&format!("{base}.2"), r, &format!("{base}.2.alpha"), &[1, ch, 1], false)?;
            let r = ops.conv1d(&format!("{base}.3"), r, ch, 1, 1, 0, 0, 1, 1, 0, BiasMode::Required)?;
            h = ops.add(h, r)?;
        }
        let p = stride.div_ceil(2);
        let h_s = ops.snake1d(
            &format!("encoder.block.{block_idx}.block.3"),
            h,
            &format!("encoder.block.{block_idx}.block.3.alpha"),
            &[1, ch, 1],
            false,
        )?;
        h = ops.conv1d(
            &format!("encoder.block.{block_idx}.block.4"),
            h_s,
            out_c,
            2 * stride,
            stride,
            p,
            p,
            1,
            1,
            0,
            BiasMode::Required,
        )?;
        ch = out_c;
    }
    let post_snake = cfg.encoder_rates.len() + 1;
    let post_conv = cfg.encoder_rates.len() + 2;
    h = ops.snake1d(
        &format!("encoder.block.{post_snake}"),
        h,
        &format!("encoder.block.{post_snake}.alpha"),
        &[1, ch, 1],
        false,
    )?;
    h = ops.conv1d(
        &format!("encoder.block.{post_conv}"),
        h,
        cfg.latent_dim,
        3,
        1,
        1,
        1,
        1,
        1,
        0,
        BiasMode::Required,
    )?;

    // `pre_block` in `[B, T, latent_dim]` strict F32
    let pb = ops.sub("pre_block");
    let x_btc = ops.permute(h, &[0, 2, 1])?; // [B, T, ld]
    let (ld, lc, heads, hd) = (
        cfg.latent_dim,
        cfg.latent_channels,
        cfg.num_attention_heads,
        cfg.latent_dim / cfg.num_attention_heads,
    );
    let n3 = pb.layer_norm("norm3", x_btc, LAYER_NORM_EPS, true)?;
    let shortcut = pb.linear_bias("proj", n3, lc)?;

    let n1 = pb.layer_norm("norm1", x_btc, LAYER_NORM_EPS, true)?;
    let qkv = pb.linear_bias("attn.qkv", n1, 3 * ld)?;
    let q = ops.slice(qkv, 2, 0, ld)?;
    let k = ops.slice(qkv, 2, ld, ld)?;
    let v = ops.slice(qkv, 2, 2 * ld, ld)?;
    let q = ops.permute(ops.reshape(q, [batch, seq_len, heads, hd])?, &[0, 2, 1, 3])?;
    let k = ops.permute(ops.reshape(k, [batch, seq_len, heads, hd])?, &[0, 2, 1, 3])?;
    let v_t = ops.permute(ops.reshape(v, [batch, seq_len, heads, hd])?, &[0, 2, 3, 1])?; // [B, H, hd, T]
    let scores = ops.scale(ops.bmm_nt(q, k)?, (hd as f32).recip().sqrt())?;
    let mask_exp = ops.expand(causal_mask, &[batch, heads, seq_len, seq_len])?;
    let scores = ops.add(scores, mask_exp)?;
    let probs = ops.scale_softmax_rows(scores, None)?;
    let ctx_bhtd = ops.bmm_nt(probs, v_t)?; // [B, H, T, hd]
    let ctx_flat = ops.reshape(ops.permute(ctx_bhtd, &[0, 2, 1, 3])?, [batch, seq_len, ld])?;
    let pooled = pb.linear("attn.pool", ctx_flat, lc)?;
    let attn_out = pb.linear_bias("attn.proj", pooled, lc)?;
    let h1 = ops.add(shortcut, attn_out)?;

    let n2 = pb.layer_norm("norm2", h1, LAYER_NORM_EPS, true)?;
    let mn = pb.layer_norm("mlp.norm", n2, LAYER_NORM_EPS, true)?;
    let mlp_h = lc * cfg.mlp_ratio;
    let g = ops.gelu(pb.linear_bias("mlp.w0", mn, mlp_h)?)?;
    let u = pb.linear_bias("mlp.w1", mn, mlp_h)?;
    let mlp_out = pb.linear_bias("mlp.w2", ops.mul(g, u)?, lc)?;
    let h_out = ops.permute(ops.add(h1, mlp_out)?, &[0, 2, 1])?; // [B, lc, T]

    ops.conv1d("mean_proj", h_out, lc, 1, 1, 0, 0, 1, 1, 0, BiasMode::Required)
}

fn activation1d_snake_beta<'g>(
    ops: &Ops<'g>,
    prefix: &str,
    x: Value<'g>,
    channels: usize,
    ratio: usize,
    kernel_size: usize,
) -> AuthorResult<Value<'g>> {
    let up = ops.kaiser_sinc_resample1d(
        &format!("{prefix}.up"),
        x,
        &format!("{prefix}.upsample.filter"),
        kernel_size,
        ratio,
        true,
    )?;
    let act = ops.snake_beta(
        &format!("{prefix}.act"),
        up,
        &format!("{prefix}.act.alpha"),
        &format!("{prefix}.act.beta"),
        &[channels],
        true,
    )?;
    ops.kaiser_sinc_resample1d(
        &format!("{prefix}.down"),
        act,
        &format!("{prefix}.downsample.lowpass.filter"),
        kernel_size,
        ratio,
        false,
    )
}

/// Pure stateless `Ops<'g>` strict-FP32 BigVGAN waveform decoder.
///
/// Input: denormalized audio latents `[B, latent_channels, N_aud]` (`DType::F32`).
/// Output: 32 kHz PCM `[B, 1, N_aud * hop_length]` clamped to `[-1.0, 1.0]` (`DType::F32`).
pub fn forward_h3_audio_decode<'g>(
    ops: &Ops<'g>,
    cfg: &H3AudioVaeConfig,
    latents: Value<'g>,
) -> AuthorResult<Value<'g>> {
    let mut h = ops.conv1d("dec_in_proj", latents, cfg.latent_dim, 1, 1, 0, 0, 1, 1, 0, BiasMode::Required)?;
    h = ops.conv1d("decoder.conv_pre", h, cfg.decoder_dim, 7, 1, 3, 3, 1, 1, 0, BiasMode::Required)?;

    let num_kernels = cfg.resblock_kernel_sizes.len();
    let inv_k = 1.0_f32 / (num_kernels as f32);
    let (act_r, act_k) = (cfg.activation_upsample_ratio, cfg.activation_kernel_size);

    for (i, (&rate, &k_up)) in cfg
        .decoder_rates
        .iter()
        .zip(cfg.decoder_kernel_sizes.iter())
        .enumerate()
    {
        let out_c = cfg.decoder_dim >> (i + 1);
        let pad = (k_up - rate) / 2;
        let up_h = ops.conv_transpose1d(
            &format!("decoder.ups.{i}.0"),
            h,
            out_c,
            k_up,
            rate,
            pad,
            0,
            1,
            1,
            BiasMode::Required,
        )?;

        let mut acc: Option<Value<'g>> = None;
        for j in 0..num_kernels {
            let rb_idx = i * num_kernels + j;
            let rk = cfg.resblock_kernel_sizes[j];
            let dils = &cfg.resblock_dilation_sizes[j];
            let mut rb_h = up_h;
            for (d_idx, &d) in dils.iter().enumerate() {
                let p1 = (rk * d - d) / 2;
                let p2 = (rk - 1) / 2;
                let r = activation1d_snake_beta(
                    ops,
                    &format!("decoder.resblocks.{rb_idx}.activations.{}", 2 * d_idx),
                    rb_h,
                    out_c,
                    act_r,
                    act_k,
                )?;
                let r = ops.conv1d(
                    &format!("decoder.resblocks.{rb_idx}.convs1.{d_idx}"),
                    r,
                    out_c,
                    rk,
                    1,
                    p1,
                    p1,
                    d,
                    1,
                    0,
                    BiasMode::Required,
                )?;
                let r = activation1d_snake_beta(
                    ops,
                    &format!("decoder.resblocks.{rb_idx}.activations.{}", 2 * d_idx + 1),
                    r,
                    out_c,
                    act_r,
                    act_k,
                )?;
                let r = ops.conv1d(
                    &format!("decoder.resblocks.{rb_idx}.convs2.{d_idx}"),
                    r,
                    out_c,
                    rk,
                    1,
                    p2,
                    p2,
                    1,
                    1,
                    0,
                    BiasMode::Required,
                )?;
                rb_h = ops.add(rb_h, r)?;
            }
            acc = Some(match acc {
                None => rb_h,
                Some(prev) => ops.add(prev, rb_h)?,
            });
        }
        h = ops.scale(acc.expect("at least one resblock kernel"), inv_k)?;
    }

    let final_c = cfg.decoder_final_channels();
    h = activation1d_snake_beta(ops, "decoder.activation_post", h, final_c, act_r, act_k)?;
    h = ops.conv1d("decoder.conv_post", h, 1, 7, 1, 3, 3, 1, 1, 0, BiasMode::None)?;
    ops.clamp(h, -1.0, 1.0)
}

/// Normalize `[2, C, T]` audio latents and pack channel-major stereo `[2 * T, C]`.
pub fn normalize_and_pack_stereo_audio_latents(
    cfg: &H3AudioVaeConfig,
    raw_2ct: &[f32],
    ticks: usize,
) -> Vec<f32> {
    let lc = cfg.latent_channels;
    let mut out = vec![0.0_f32; 2 * ticks * lc];
    for ch in 0..2 {
        for t in 0..ticks {
            let row = ch * ticks + t;
            for c in 0..lc {
                let v = raw_2ct[(ch * lc + c) * ticks + t];
                out[row * lc + c] = (v - cfg.latents_mean[c]) / cfg.latents_std[c];
            }
        }
    }
    out
}

/// Unpack channel-major stereo `[2 * T, C]` audio latents and denormalize into `[2, C, T]`.
pub fn unpack_and_denormalize_stereo_audio_latents(
    cfg: &H3AudioVaeConfig,
    packed_rows: &[f32],
    ticks: usize,
) -> Vec<f32> {
    let lc = cfg.latent_channels;
    let mut out = vec![0.0_f32; 2 * lc * ticks];
    for ch in 0..2 {
        for t in 0..ticks {
            let row = ch * ticks + t;
            for c in 0..lc {
                let v = packed_rows[row * lc + c];
                out[(ch * lc + c) * ticks + t] = v * cfg.latents_std[c] + cfg.latents_mean[c];
            }
        }
    }
    out
}
