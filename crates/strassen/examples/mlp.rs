//! 2-layer MLP forward pass on `Engine::cpu()` using `strassen::prelude::*`.
//!
//! Run with: `cargo run -p strassen --example mlp`

#![forbid(unsafe_code)]

use std::sync::Arc;

use strassen::tensor::Tensor;
use strassen::{Engine, QuantLane, Result, SmArch, StepCtx, WeightLoader, nn};

struct Mlp {
    fc1: nn::Linear,
    fc2: nn::Linear,
}

impl Mlp {
    fn load(wl: &WeightLoader, in_dim: usize, hidden_dim: usize, out_dim: usize) -> Result<Self> {
        Ok(Self {
            fc1: wl.linear_bias("fc1", in_dim, hidden_dim)?,
            fc2: wl.linear_bias("fc2", hidden_dim, out_dim)?,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        ctx.scoped_out([x.dim(0)?, self.fc2.out_features], x.dtype(), |s, out| {
            let h = self.fc1.forward(s, x)?;
            let act = nn::silu(s, &h)?;
            self.fc2.forward_into(s, &act, out)
        })
    }
}

fn main() -> Result<()> {
    let engine = Engine::cpu(SmArch::Sm89);
    let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 42);
    let mlp = loader.pinned_group("mlp", |g| Mlp::load(g, 8, 16, 4))?;

    let ctx = StepCtx::with_engine(engine, 1024 * 1024)?;
    ctx.begin_step();

    let input_vals: Vec<f32> = (0..16).map(|i| (i as f32 - 8.0) * 0.1).collect();
    let x = ctx.from_host_f32_as_bf16(&input_vals, [2, 8])?;

    let y = mlp.with_pinned(&ctx, |m| m.forward(&ctx, &x))?;
    let out = ctx.to_host_f32(&y)?;

    println!("MLP input shape:  {:?}", x.shape());
    println!("MLP output shape: {:?}", y.shape());
    println!("MLP output[0]:    {:?}", &out[..4]);
    Ok(())
}
