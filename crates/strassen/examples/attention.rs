//! Multi-head `nn::Attention` + `nn::RMSNorm` forward pass on `Engine::cpu()`.
//!
//! Run with: `cargo run -p strassen --example attention`

#![forbid(unsafe_code)]

use std::sync::Arc;

use strassen::tensor::Tensor;
use strassen::{Engine, QuantLane, Result, SmArch, StepCtx, WeightLoader, nn};

struct SelfAttentionBlock {
    norm: nn::RMSNorm,
    q_proj: nn::Linear,
    k_proj: nn::Linear,
    v_proj: nn::Linear,
    out_proj: nn::Linear,
    attn: nn::Attention,
    heads: usize,
    head_dim: usize,
}

impl SelfAttentionBlock {
    fn load(wl: &WeightLoader, heads: usize, head_dim: usize) -> Result<Self> {
        let dim = heads * head_dim;
        Ok(Self {
            norm: wl.rms_norm("norm", dim, 1e-6)?,
            q_proj: wl.linear("q_proj", dim, dim)?,
            k_proj: wl.linear("k_proj", dim, dim)?,
            v_proj: wl.linear("v_proj", dim, dim)?,
            out_proj: wl.linear("out_proj", dim, dim)?,
            attn: nn::Attention::new(heads, head_dim),
            heads,
            head_dim,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let (batch, seq_len, dim) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
        ctx.scoped_out([batch, seq_len, dim], x.dtype(), |s, out| {
            let h = self.norm.forward(s, x)?;
            let q =
                self.q_proj
                    .forward(s, &h)?
                    .view([batch, seq_len, self.heads, self.head_dim])?;
            let k =
                self.k_proj
                    .forward(s, &h)?
                    .view([batch, seq_len, self.heads, self.head_dim])?;
            let v =
                self.v_proj
                    .forward(s, &h)?
                    .view([batch, seq_len, self.heads, self.head_dim])?;

            let ctx_out = self
                .attn
                .forward(s, &q, &k, &v, nn::AttnSpec::new().with_causal(true))?
                .view([batch, seq_len, dim])?;
            self.out_proj.forward_into(s, &ctx_out, out)
        })
    }
}

fn main() -> Result<()> {
    let heads = 4;
    let head_dim = 8;
    let dim = heads * head_dim;
    let batch = 1;
    let seq_len = 6;

    let engine = Engine::cpu(SmArch::Sm89);
    let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 7);
    let block = loader.pinned_group("attn_block", |g| {
        SelfAttentionBlock::load(g, heads, head_dim)
    })?;

    let ctx = StepCtx::with_engine(engine, 1024 * 1024)?;
    ctx.begin_step();

    let input_vals: Vec<f32> = (0..(batch * seq_len * dim))
        .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
        .collect();
    let x = ctx.from_host_f32_as_bf16(&input_vals, [batch, seq_len, dim])?;

    let y = block.with_pinned(&ctx, |b| b.forward(&ctx, &x))?;
    let out = ctx.to_host_f32(&y)?;

    println!("Attention input shape:  {:?}", x.shape());
    println!("Attention output shape: {:?}", y.shape());
    println!("First token[..4]:       {:?}", &out[..4]);
    Ok(())
}
