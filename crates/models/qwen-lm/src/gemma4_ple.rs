//! Gemma-4 E2B Per-Layer Input (PLE) module & audio-tower tensor filter (`cr-401`, `cr-418`).

#![forbid(unsafe_code)]

use strassen::ctx::StepCtx;
use strassen::nn::{
    Linear, RMSNorm, add_in_place, contiguous, embedding_lookup, gelu_tanh, mul, scale_in_place,
    to_dtype,
};
use strassen::tensor::Tensor;
use strassen::weights::{WeightLoader, WeightTensor};
use strassen::Result;

use crate::config::QwenLmConfig;
use crate::model::{linear_forward_match_weight_dtype, rms_norm_match_weight_dtype};

/// Returns `true` for Gemma-4 E2B `audio_tower.*` / `audio_model.*` tensors (including 0D scalars).
#[inline]
pub fn is_gemma4_audio_tensor_key(key: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "model.audio_tower.", "audio_tower.", "model.audio_model.",
        "audio_model.", "model.embed_audio.", "embed_audio.",
    ];
    PREFIXES.iter().any(|p| key.starts_with(p))
}

/// Model-level Gemma-4 E2B Per-Layer Input weights shared across all decoder layers.
#[derive(Debug, Clone)]
pub struct Gemma4PleGlobal {
    pub embed_tokens_per_layer: WeightTensor,
    pub per_layer_model_projection: Linear,
    pub per_layer_projection_norm: RMSNorm,
    pub vocab_size: usize,
    pub num_layers: usize,
    pub d_ple: usize,
    pub hidden_size: usize,
}

/// Per-layer Gemma-4 E2B Per-Layer Input gating, up-projection, and post-norm weights.
#[derive(Debug, Clone)]
pub struct Gemma4PleLayer {
    pub inp_gate: Linear,
    pub proj: Linear,
    pub post_norm: RMSNorm,
}

impl Gemma4PleGlobal {
    pub fn load(config: &QwenLmConfig, d_ple: usize, lm: &WeightLoader) -> Result<Self> {
        let (vocab_size, num_layers) = (config.gemma4_ple_vocab_size.unwrap_or(config.vocab_size), config.num_hidden_layers);
        let total = num_layers * d_ple;
        Ok(Self {
            embed_tokens_per_layer: lm.tensor("embed_tokens_per_layer.weight", [vocab_size, total])?,
            per_layer_model_projection: lm.linear("per_layer_model_projection", config.hidden_size, total)?,
            per_layer_projection_norm: lm.rms_norm("per_layer_projection_norm", d_ple, config.rms_norm_eps)?,
            vocab_size, num_layers, d_ple, hidden_size: config.hidden_size,
        })
    }

    /// `(RMSNorm(proj * hidden^-0.5) + tok * sqrt(d_ple)) * 2^-0.5` -> `[S, L, D_ple]`.
    pub fn combine_per_layer_inputs(&self, ctx: &StepCtx, mut tok_2d: Tensor, mut proj_2d: Tensor, seq_len: usize) -> Result<Tensor> {
        scale_in_place(ctx, &mut tok_2d, (self.d_ple as f32).sqrt())?;
        scale_in_place(ctx, &mut proj_2d, (self.hidden_size as f32).powf(-0.5))?;
        let mut out = rms_norm_match_weight_dtype(ctx, &self.per_layer_projection_norm, &proj_2d.view([seq_len, self.num_layers, self.d_ple])?)?;
        let tok_c = if tok_2d.dtype() == out.dtype() { tok_2d } else { to_dtype(ctx, &tok_2d, out.dtype())? };
        add_in_place(ctx, &mut out, &tok_c.view([seq_len, self.num_layers, self.d_ple])?)?;
        scale_in_place(ctx, &mut out, std::f32::consts::FRAC_1_SQRT_2)?;
        Ok(out)
    }

    pub fn compute_per_layer_inputs(&self, ctx: &StepCtx, token_ids: &[u32], h0_2d: &Tensor) -> Result<Tensor> {
        let tok = embedding_lookup(ctx, &self.embed_tokens_per_layer, token_ids)?;
        let proj = linear_forward_match_weight_dtype(ctx, &self.per_layer_model_projection, h0_2d)?;
        self.combine_per_layer_inputs(ctx, tok, proj, token_ids.len())
    }

    pub fn slice_layer(&self, ctx: &StepCtx, all_ple: &Tensor, layer_idx: usize) -> Result<Tensor> {
        contiguous(ctx, &all_ple.narrow(1, layer_idx, 1)?)?.view([all_ple.dim(0)?, self.d_ple])
    }
}

impl Gemma4PleLayer {
    pub fn load(hidden_size: usize, d_ple: usize, eps: f32, lg: &WeightLoader) -> Result<Self> {
        Ok(Self {
            inp_gate: lg.linear("per_layer_input_gate", hidden_size, d_ple)?,
            proj: lg.linear("per_layer_projection", d_ple, hidden_size)?,
            post_norm: lg.rms_norm("post_per_layer_input_norm", hidden_size, eps)?,
        })
    }

    /// `post_norm(proj(gelu_tanh(inp_gate(h_2d)) * ple_l))`.
    pub fn forward_residual(&self, ctx: &StepCtx, h_2d: &Tensor, ple_l: &Tensor) -> Result<Tensor> {
        let gate_act = gelu_tanh(ctx, &linear_forward_match_weight_dtype(ctx, &self.inp_gate, h_2d)?)?;
        let ple_c = if ple_l.dtype() == gate_act.dtype() { ple_l.clone() } else { to_dtype(ctx, ple_l, gate_act.dtype())? };
        let proj = linear_forward_match_weight_dtype(ctx, &self.proj, &mul(ctx, &gate_act, &ple_c)?)?;
        rms_norm_match_weight_dtype(ctx, &self.post_norm, &proj)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use strassen::{SmArch, ctx::StepCtx, engine::Engine, tensor::DType, weights::WeightLoader};
    use super::*;
    use crate::config::QwenArch;

    #[test]
    fn gemma4_ple_forward_and_audio_key_skip_match_upstream() {
        assert!(is_gemma4_audio_tensor_key("model.audio_tower.layers.11.feed_forward1.ffw_layer_1.input_max"));
        assert!(is_gemma4_audio_tensor_key("audio_model.norm.weight"));
        assert!(!is_gemma4_audio_tensor_key("model.language_model.embed_tokens.weight"));

        let ctx = StepCtx::with_engine(Engine::cpu(SmArch::Sm89), 1 << 20).unwrap();
        let mut cfg = QwenLmConfig::tiny_for_arch(QwenArch::Gemma4);
        (cfg.vocab_size, cfg.hidden_size, cfg.num_hidden_layers, cfg.gemma4_ple_dim) = (4, 4, 2, Some(4));
        let mut map = BTreeMap::new();
        let mut put = |k: &str, v: &[f32], s: &[usize]| {
            let mut t = ctx.alloc_persistent(s, DType::F32).unwrap();
            ctx.upload_f32_into(&mut t, v).unwrap();
            map.insert(k.to_owned(), t);
        };
        let (mut tok_tbl, mut mproj, mut eye, mut two_eye) = (vec![0.0; 32], vec![0.0; 32], vec![0.0; 16], vec![0.0; 16]);
        for c in 0..8 { tok_tbl[8 + c] = (c + 1) as f32 * 0.25; mproj[c * 4 + (c % 4)] = if c < 4 { 1.0 } else { 2.0 }; }
        for i in 0..4 { eye[i * 4 + i] = 1.0; two_eye[i * 4 + i] = 2.0; }
        let (pn_w, post_w) = ([1.0_f32, 0.5, 1.5, 2.0], [0.5_f32, 1.0, 1.5, 2.0]);
        for (k, v, s) in [
            ("model.embed_tokens_per_layer.weight", &tok_tbl[..], &[4usize, 8][..]),
            ("model.per_layer_model_projection.weight", &mproj[..], &[8, 4]),
            ("model.per_layer_projection_norm.weight", &pn_w[..], &[4]),
            ("model.layers.1.per_layer_input_gate.weight", &eye[..], &[4, 4]),
            ("model.layers.1.per_layer_projection.weight", &two_eye[..], &[4, 4]),
            ("model.layers.1.post_per_layer_input_norm.weight", &post_w[..], &[4]),
        ] { put(k, v, s); }

        let loader = WeightLoader::from_persistent_tensors(map);
        let global = Gemma4PleGlobal::load(&cfg, 4, &loader.pp("model")).unwrap();
        let layer1 = Gemma4PleLayer::load(4, 4, cfg.rms_norm_eps, &loader.pp("model.layers.1")).unwrap();
        let (h0_v, h_in_v) = ([1.0_f32, -2.0, 0.5, 4.0], [0.25_f32, -0.5, 1.0, -1.5]);
        let all_ple = global.compute_per_layer_inputs(&ctx, &[1], &ctx.from_host_f32(&h0_v, [1, 4]).unwrap()).unwrap();
        let ple1 = global.slice_layer(&ctx, &all_ple, 1).unwrap();
        let got = ctx.to_host_f32(&layer1.forward_residual(&ctx, &ctx.from_host_f32(&h_in_v, [1, 4]).unwrap(), &ple1).unwrap()).unwrap();

        let rms = |x: &[f32], w: &[f32]| -> Vec<f32> {
            let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + cfg.rms_norm_eps).sqrt();
            x.iter().zip(w).map(|(&xi, &wi)| xi * inv * wi).collect()
        };
        let gelu = |x: f32| 0.5 * x * (1.0 + ((2.0_f32 / std::f32::consts::PI).sqrt() * (x + 0.044_715 * x * x * x)).tanh());
        let proj_n = rms(&h0_v.map(|v| v * 2.0 * 0.5), &pn_w);
        let ple1_ref: Vec<f32> = proj_n.iter().enumerate().map(|(i, &p)| (p + (i + 5) as f32 * 0.5) * std::f32::consts::FRAC_1_SQRT_2).collect();
        let gated: Vec<f32> = h_in_v.iter().zip(&ple1_ref).map(|(&h, &p)| gelu(h) * p * 2.0).collect();
        for (g, e) in got.iter().zip(rms(&gated, &post_w)) { assert!((g - e).abs() < 1e-4, "got={got:?}"); }
    }
}
