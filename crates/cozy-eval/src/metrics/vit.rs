//! Pieces shared by the CLIP and DINOv2 metrics: host weights, pixel input and self-attention.

use std::sync::Arc;

use strassen::author::{
    AuthorError, AuthorResult, CheckpointWeightStore, HostTensor, Net, Value, WeightSlot, decode_f32_slice,
    encode_f32_slice,
};
use strassen::exec::{AttentionMask, AttentionParams, WeightEncoding};
use strassen::{DType, Engine, Layout};

use crate::metrics::face_id::TensorMap;
use crate::{EvalError, Result};

/// CPU runs in F32 to match upstream references; CUDA runs in BF16.
pub(crate) fn compute_dtype(engine: &Engine) -> DType {
    if engine.is_cuda() { DType::Bf16 } else { DType::F32 }
}

/// Cast every floating-point tensor in `map` to `dtype` (`F32` or `Bf16`).
pub(crate) fn cast_float_tensors(map: &mut TensorMap, dtype: DType) -> Result<()> {
    for (key, (bytes, _shape, from)) in map.iter_mut() {
        if *from == dtype || !matches!(*from, DType::F32 | DType::Bf16 | DType::Fp16) {
            continue;
        }
        let cast = decode_f32_slice(bytes, *from).and_then(|v| encode_f32_slice(&v, dtype));
        *bytes = cast.map_err(|e| EvalError::Config(format!("cannot cast weight `{key}` to {dtype}: {e}")))?;
        *from = dtype;
    }
    Ok(())
}

/// Move the floating-point tensors of `map` into a weight store.
pub(crate) fn weight_store(map: TensorMap) -> Result<Arc<CheckpointWeightStore>> {
    let store = CheckpointWeightStore::new();
    for (key, (bytes, shape, dtype)) in map {
        let encoding = match dtype {
            DType::F32 => WeightEncoding::F32,
            DType::Bf16 => WeightEncoding::Bf16,
            DType::Fp16 => WeightEncoding::F16,
            _ => continue,
        };
        store
            .insert_bytes(WeightSlot::DEFAULT, key, shape.to_vec(), encoding, bytes)
            .map_err(author_err("load weights"))?;
    }
    Ok(Arc::new(store))
}

pub(crate) fn author_err(what: &'static str) -> impl Fn(AuthorError) -> EvalError {
    move |e| EvalError::Metric(format!("failed to {what}: {e}"))
}

/// One planar image as a `[1, channels, side, side]` tensor.
pub(crate) fn pixel_tensor(chw: &[f32], channels: usize, side: usize, dtype: DType) -> Result<HostTensor> {
    HostTensor::from_f32_as(chw, vec![1, channels, side, side], dtype)
        .map(|t| t.with_layout(Layout::Nchw))
        .map_err(author_err("pack pixels"))
}

/// Multi-head self-attention over `[1, seq, hidden]`, before the output projection.
pub(crate) fn self_attention<'p>(
    net: &Net<'p>,
    [q, k, v]: [&str; 3],
    x: Value<'p>,
    heads: usize,
    bias: bool,
) -> AuthorResult<Value<'p>> {
    let shape = net.shape(x)?;
    let (seq, hidden) = (shape[1], shape[2]);
    let head_dim = hidden / heads;
    let split = |name: &str| {
        let projected = if bias { net.linear_bias(name, x, hidden)? } else { net.linear(name, x, hidden)? };
        net.reshape(projected, [1, seq, heads, head_dim])
    };
    let params = AttentionParams { heads, kv_heads: heads, head_dim, mask: AttentionMask::Dense, scale: None };
    let attended = net.attention(split(q)?, split(k)?, split(v)?, params)?;
    net.reshape(attended, [1, seq, hidden])
}
