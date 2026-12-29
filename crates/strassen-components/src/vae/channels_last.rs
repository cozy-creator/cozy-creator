//! Pictures as `[N, 1, H, W, C]`, the way [`Ops::causal_conv3d`] takes them.

use strassen::author::{AuthorError, AuthorResult, CausalConv3d, Value};
use strassen::prelude::Ops;

pub(super) fn shape<'g>(ops: &Ops<'g>, x: Value<'g>) -> AuthorResult<[usize; 5]> {
    let shape = ops.shape(x)?;
    match shape.as_slice() {
        &[n, 1, h, w, c] => Ok([n, 1, h, w, c]),
        _ => Err(AuthorError::InvalidShape { op: "channels_last".into(), detail: format!("expected [N, 1, H, W, C], got {shape:?}") }),
    }
}

/// `[N, C, H, W]` to `[N, 1, H, W, C]`.
pub(super) fn from_nchw<'g>(ops: &Ops<'g>, x: Value<'g>) -> AuthorResult<Value<'g>> {
    let shape = ops.shape(x)?;
    let &[n, c, h, w] = shape.as_slice() else {
        return Err(AuthorError::InvalidShape { op: "channels_last".into(), detail: format!("expected [N, C, H, W], got {shape:?}") });
    };
    ops.reshape(ops.permute(x, &[0, 2, 3, 1])?, [n, 1, h, w, c])
}

pub(super) fn to_nchw<'g>(ops: &Ops<'g>, x: Value<'g>) -> AuthorResult<Value<'g>> {
    let [n, _, h, w, c] = shape(ops, x)?;
    ops.permute(ops.reshape(x, [n, h, w, c])?, &[0, 3, 1, 2])
}

/// A square convolution of pictures, with whatever `with` says goes with it.
pub(super) fn conv<'g>(ops: &Ops<'g>, name: &str, x: Value<'g>, out_c: usize, side: usize, with: CausalConv3d<'g, '_>) -> AuthorResult<Value<'g>> {
    Ok(ops.causal_conv3d(name, x, out_c, [1, side, side], with)?.0)
}

/// Each pixel four times.
pub(super) fn nearest_2x<'g>(ops: &Ops<'g>, x: Value<'g>) -> AuthorResult<Value<'g>> {
    let [n, _, h, w, c] = shape(ops, x)?;
    let twice = ops.expand(ops.reshape(x, [n, h, 1, w, 1, c])?, &[n, h, 2, w, 2, c])?;
    ops.reshape(twice, [n, 1, 2 * h, 2 * w, c])
}
