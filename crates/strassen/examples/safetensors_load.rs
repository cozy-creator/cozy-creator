//! Build an in-memory HuggingFace `.safetensors` buffer, load it via
//! `WeightLoader::from_safetensors_bytes`, and run a `Linear` forward pass on `Engine::cpu()`.
//!
//! Run with: `cargo run -p strassen --example safetensors_load`

#![forbid(unsafe_code)]

use std::sync::Arc;

use serde_json::json;
use strassen::{Engine, Result, SmArch, StepCtx, WeightLoader};

/// Encode a tiny `.safetensors` binary buffer containing F32 tensors.
fn build_safetensors_f32(tensors: &[(&str, &[usize], &[f32])]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    header.insert(
        "__metadata__".to_owned(),
        json!({ "format": "pt", "source": "strassen-example" }),
    );
    let mut payload = Vec::new();
    for &(name, shape, values) in tensors {
        let start = payload.len();
        for &v in values {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let end = payload.len();
        header.insert(
            name.to_owned(),
            json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))
        .expect("serializing safetensors header");
    let mut buf = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    buf.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    buf.extend_from_slice(&header_bytes);
    buf.extend_from_slice(&payload);
    buf
}

fn main() -> Result<()> {
    // 2x4 weight matrix + 2-element bias stored as F32 in a `.safetensors` buffer:
    //   y[0] = 1*x0 + 2*x1 + 0*x2 + 0*x3 + 0.5
    //   y[1] = 0*x0 + 0*x1 + 3*x2 - 1*x3 - 0.25
    let w: [f32; 8] = [1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 3.0, -1.0];
    let b: [f32; 2] = [0.5, -0.25];
    let st_bytes = build_safetensors_f32(&[("proj.weight", &[2, 4], &w), ("proj.bias", &[2], &b)]);

    let engine = Engine::cpu(SmArch::Sm89);
    let loader = WeightLoader::from_safetensors_bytes(Arc::clone(&engine), &st_bytes)?;
    let proj = loader.pinned_group("proj", |g| g.linear_bias("proj", 4, 2))?;

    let ctx = StepCtx::with_engine(engine, 256 * 1024)?;
    ctx.begin_step();

    // Input [2, 4]: row 0 = [1, 2, 3, 4], row 1 = [2, -1, 0, 5]
    let x = ctx.from_host_f32_as_bf16(&[1.0, 2.0, 3.0, 4.0, 2.0, -1.0, 0.0, 5.0], [2, 4])?;
    let y = proj.with_pinned(&ctx, |layer| layer.forward(&ctx, &x))?;
    let out = ctx.to_host_f32(&y)?;

    println!("Safetensors buffer size: {} bytes", st_bytes.len());
    println!("Output shape:            {:?}", y.shape());
    println!("Output values:           {out:?}");
    Ok(())
}
