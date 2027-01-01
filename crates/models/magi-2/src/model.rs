//! The transformer that computes picture and sound together.
//!
//! From Sand.ai's `inference/model/magi2_preview.py`, with its names; an import stores a weight of each kind of row under the kind's name,
//! the gates of an MLP before its other half, and each head's experts as a group. The rows lie by kind: picture, sound, text.

use strassen::exec::graph::CanonicalF32;
use strassen::prelude::*;

use crate::config::{STREAMS, TransformerConfig};
use crate::positions::Rows;

const KINDS: [&str; 3] = ["video", "audio", "text"];
const EPS: f32 = 1e-6;
/// Rows whose four streams are normed in 32 bits at once.
const NORMED: usize = 8192;

/// One pass over the rows of a clip with its words. Guidance takes two, with different words.
#[derive(Clone, Copy)]
pub struct Branch<'g> {
    /// `[1, rows, channels]` in F32 for each kind.
    pub given: [Value<'g>; 3],
    /// From [`Rows::turns`].
    pub turns: [Value<'g>; 2],
    pub rows: Rows,
}

/// `of` the rows of each kind with that kind's own weight of this name.
fn by_kind<'g>(b: &Ops<'g>, rows: &Rows, name: &str, x: Value<'g>, of: impl Fn(&str, Value<'g>) -> Result<Value<'g>>) -> Result<Value<'g>> {
    let mut from = 0;
    let mut made = Vec::with_capacity(3);
    for (kind, count) in KINDS.iter().zip(rows.by_kind()).filter(|(_, count)| *count > 0) {
        made.push(of(&format!("{name}.{kind}"), b.slice(x, 1, from, count)?)?);
        from += count;
    }
    b.concat(&made, 1)
}

/// A layer's part, attention or MLP, at one branch.
struct Part<'g, 'a> {
    b: &'a Ops<'g>,
    c: &'a TransformerConfig,
    rows: &'a Rows,
    /// The kinds have weights of their own in it.
    outer: bool,
    /// As the hyper-connections' weights call it.
    name: &'static str,
}

/// What a part reads, `[rows, width]`, and how its result goes back into the streams: gates and mixing matrices, before their functions.
struct Read<'g> {
    x: Value<'g>,
    gate: Value<'g>,
    mix: Value<'g>,
}

impl<'g> Part<'g, '_> {
    fn weighted(&self, outer: bool, b: &Ops<'g>, name: &str, x: Value<'g>, of: impl Fn(&str, Value<'g>) -> Result<Value<'g>>) -> Result<Value<'g>> {
        if outer { by_kind(b, self.rows, name, x, of) } else { of(name, x) }
    }

    fn norm(&self, outer: bool, b: &Ops<'g>, name: &str, x: Value<'g>) -> Result<Value<'g>> {
        self.weighted(outer, b, name, x, |name, x| b.rms_norm_zero_centered(name, x, EPS))
    }

    fn linear(&self, outer: bool, b: &Ops<'g>, name: &str, x: Value<'g>, out: usize) -> Result<Value<'g>> {
        self.weighted(outer, b, name, x, |name, x| b.linear(name, x, out))
    }

    /// `streams` are `[rows, 4, width]`.
    fn read(&self, streams: Value<'g>) -> Result<Read<'g>> {
        let (b, rows, all) = (self.b, self.rows.total(), STREAMS * self.c.width);
        let flat = b.reshape(streams, [1, rows, all])?;
        let of = |norm: &str, x: Value<'g>| -> Result<Value<'g>> {
            let count = b.shape(x)?[1];
            let pieces = (0..count).step_by(NORMED).map(|from| {
                let wide = b.cast(b.slice(x, 1, from, NORMED.min(count - from))?, DType::F32)?;
                b.linear(&format!("mhc_phi_fused_{}", self.name), b.rms_norm_zero_centered(norm, wide, EPS)?, 2 * STREAMS + STREAMS * STREAMS)
            });
            b.concat(&pieces.collect::<Result<Vec<_>>>()?, 1)
        };
        let said = self.weighted(self.outer, b, "mhc_norm", flat, of)?;
        let said = b.scale(b.reshape(said, [rows, 2 * STREAMS + STREAMS * STREAMS])?, 1.0 / (all as f32).sqrt())?;
        // Each in its own strength and from its own start.
        let line = |what: &str, from: usize, shape: &[usize]| {
            let count = shape.iter().product();
            let strength = b.weight_tensor(&format!("mhc_alpha_{what}_{}", self.name), &[1], DType::F32)?;
            let start = b.weight_tensor(&format!("mhc_bias_{what}_{}", self.name), shape, DType::F32)?;
            let start = b.expand(b.reshape(start, [1, count])?, &[rows, count])?;
            b.add(b.scale_by(b.slice(said, 1, from, count)?, strength)?, start)
        };
        Ok(Read {
            x: b.gated_stream_sum(streams, line("pre", 0, &[STREAMS])?, 1.0)?,
            gate: line("post", STREAMS, &[STREAMS])?,
            mix: b.reshape(line("res", 2 * STREAMS, &[STREAMS, STREAMS])?, [rows, STREAMS, STREAMS])?,
        })
    }

    fn write(&self, streams: Value<'g>, read: &Read<'g>, made: Value<'g>) -> Result<Value<'g>> {
        let made = self.b.reshape(made, [self.rows.total(), self.c.width])?;
        self.b.mixed_stream_add(streams, made, read.gate, read.mix, 2.0, 20)
    }

    fn attention(&self, x: Value<'g>, turns: [Value<'g>; 2], kernel: impl Fn(&Ops<'g>, Value<'g>, (Value<'g>, Value<'g>), Value<'g>) -> Result<Value<'g>>) -> Result<Value<'g>> {
        let (b, c, rows, outer) = (self.b.sub("attention"), self.c, self.rows.total(), self.outer);
        let (heads, kv_heads, dim) = (c.heads(), c.kv_heads, c.head_dim);
        let n = self.norm(outer, &b, "pre_norm", x)?;
        let qkv = self.linear(outer, &b, "linear_qkv", n, (heads + 2 * kv_heads) * dim)?;
        let split = |from: usize, heads: usize| b.reshape(b.slice(qkv, 2, from * dim, heads * dim)?, [1, rows, heads, dim]);
        let turned = |name: &str, x: Value<'g>| -> Result<Value<'g>> {
            let x = self.norm(outer, &b, name, x)?;
            let part = 3 * dim / 4;
            let front = b.rope(b.slice(x, 3, 0, part)?, turns[0], turns[1], false, 10_000.0)?;
            b.concat(&[front, b.slice(x, 3, part, dim - part)?], 3)
        };
        let q = turned("q_norm", split(0, heads)?)?;
        let k = turned("k_norm", split(heads, kv_heads)?)?;
        let sinks = b.weight_tensor("sinks", &[1, heads], DType::F32)?;
        let read = kernel(&b, q, (k, split(heads + kv_heads, kv_heads)?), b.reshape(sinks, [heads])?)?;
        let gate = b.sigmoid(self.linear(outer, &b, "linear_g", n, heads)?)?;
        let gate = b.expand(b.reshape(gate, [1, rows, heads, 1])?, &[1, rows, heads, dim])?;
        self.linear(outer, &b, "linear_proj", b.reshape(b.mul(read, gate)?, [1, rows, heads * dim])?, c.width)
    }

    /// Gates and the other half side by side.
    fn mlp(&self, outer: bool, b: &Ops<'g>, [up, down]: [&str; 2], x: Value<'g>, hidden: usize) -> Result<Value<'g>> {
        let half = b.clamped_swiglu_packed(self.linear(outer, b, up, x, 2 * hidden)?, true)?;
        self.linear(outer, b, down, half, self.c.width)
    }

    fn dense(&self, x: Value<'g>) -> Result<Value<'g>> {
        let b = self.b.sub("mlp");
        let n = self.norm(true, &b, "pre_norm", x)?;
        self.mlp(true, &b, ["up_gate_proj", "down_proj"], n, self.c.dense_hidden)
    }

    /// The two MLPs beside the experts, and what the experts read, `[1, rows, width]` both.
    fn beside_experts(&self, x: Value<'g>) -> Result<[Value<'g>; 2]> {
        let (b, hidden) = (self.b.sub("mlp"), self.c.experts.shared_hidden);
        let n = self.norm(true, &b, "pre_norm", x)?;
        let for_all = self.mlp(false, &b, ["shared_expert_fc1", "shared_expert_fc2"], n, hidden)?;
        let own = self.mlp(true, &b, ["modality_specific_shared_expert_fc1", "modality_specific_shared_expert_fc2"], n, hidden)?;
        Ok([b.add(for_all, own)?, b.linear("split_linear", n, self.c.width)?])
    }
}

/// A head's experts read its slice of the rows. `x` is `[1, rows, width / heads]`.
fn experts<'g>(b: &Ops<'g>, c: &TransformerConfig, x: Value<'g>) -> Result<Value<'g>> {
    let e = &c.experts;
    let router = Router { score: RouterScore::Sigmoid, renorm: true, scale: CanonicalF32::new(e.scale), ..Router::default() };
    let keys = MoeKeys { router: "gate".into(), shared_prefix: None, packed_experts: true, pick_bias: Some("expert_bias".into()), ..MoeKeys::default() };
    b.moe("", x, &Moe { experts: e.count, top_k: e.top_k, shared: 0, hidden: e.hidden, act: FfnAct::SwiGlu7, router, keys })
}

/// Something of each branch, in their order.
fn each<'g>(branches: &[Branch<'g>], mut made: impl FnMut(usize, &Branch<'g>) -> Result<Value<'g>>) -> Result<Vec<Value<'g>>> {
    branches.iter().enumerate().map(|(i, branch)| made(i, branch)).collect()
}

/// One step: the velocities of picture and sound of each branch, `[1, rows, channels]` in F32. `noise` is the step's, `[1]` in F32, 1 at the
/// start. Weights are read once for all branches, and each head's experts are a block of their own, as a layer of them is large.
pub fn transformer<'g>(
    ops: &Ops<'g>,
    c: &TransformerConfig,
    branches: &[Branch<'g>],
    noise: Value<'g>,
    kernel: impl Fn(&Ops<'g>, Value<'g>, (Value<'g>, Value<'g>), Value<'g>) -> Result<Value<'g>>,
) -> Result<Vec<[Value<'g>; 2]>> {
    let all = STREAMS * c.width;

    let time = |noise: Value<'g>| ops.timestep_embedding(noise, c.time_channels, TimeEmbed::DIFFUSERS_X1000);
    // Words are never noisy.
    let times = [time(noise)?, time(ops.scale(noise, 0.0)?)?];
    let o = ops.sub("pre_adapter");
    let mut streams = each(branches, |_, branch| {
        let kinds = KINDS.iter().zip(branch.given).zip(branch.rows.by_kind()).enumerate().filter(|(_, (_, count))| *count > 0);
        let rows = kinds.map(|(kind, ((name, given), count))| {
            let wide = o.linear_bias(&format!("{name}_embedder"), given, all)?;
            let time = o.expand(o.reshape(times[kind / 2], [1, 1, c.time_channels])?, &[1, count, c.time_channels])?;
            o.cast(o.concat(&[time, o.slice(wide, 2, c.time_channels, all - c.time_channels)?], 2)?, DType::Bf16)
        });
        o.reshape(o.concat(&rows.collect::<Result<Vec<_>>>()?, 1)?, [branch.rows.total(), STREAMS, c.width])
    })?;

    // On the check branch only. FEW=n: the first n - 2 layers and the last two. NO_EXPERTS: their rows go on as they are.
    let few = std::env::var("FEW").ok().and_then(|n| n.parse().ok()).unwrap_or(c.layers);
    let bare = std::env::var_os("NO_EXPERTS").is_some();
    for layer in (0..few - c.outer).chain(c.layers - c.outer..c.layers) {
        let outer = !c.has_experts(layer);
        let mut waiting = Vec::with_capacity(branches.len());
        streams = ops.block(layer, "block.layers", |b| {
            each(branches, |i, branch| {
                let row = [1, branch.rows.total(), c.width];
                let attention = Part { b, c, rows: &branch.rows, outer, name: "attn" };
                let read = attention.read(streams[i])?;
                let streams = attention.write(streams[i], &read, attention.attention(b.reshape(read.x, row)?, branch.turns, &kernel)?)?;
                let mlp = Part { b, c, rows: &branch.rows, outer, name: "mlp" };
                let read = mlp.read(streams)?;
                let x = b.reshape(read.x, row)?;
                if outer {
                    return mlp.write(streams, &read, mlp.dense(x)?);
                }
                waiting.push((read, mlp.beside_experts(x)?));
                Ok(streams)
            })
        })?;
        if outer {
            continue;
        }
        let slice = c.width / c.experts.heads;
        let mut heads = vec![Vec::with_capacity(c.experts.heads); branches.len()];
        for head in 0..c.experts.heads {
            if bare {
                for (i, heads) in heads.iter_mut().enumerate() {
                    heads.push(ops.slice(waiting[i].1[1], 2, head * slice, slice)?);
                }
                continue;
            }
            let made = ops.block(layer * c.experts.heads + head, "block.heads", |b| each(branches, |i, _| experts(b, c, b.slice(waiting[i].1[1], 2, head * slice, slice)?)))?;
            heads.iter_mut().zip(made).for_each(|(heads, made)| heads.push(made));
        }
        streams = ops.block(layer, "block.merges", |b| {
            each(branches, |i, branch| {
                let (read, [beside, _]) = &waiting[i];
                let made = b.linear("merge_linear", b.concat(&heads[i], 2)?, c.width)?;
                Part { b, c, rows: &branch.rows, outer, name: "mlp" }.write(streams[i], read, b.add(made, *beside)?)
            })
        })?;
    }

    let o = ops.sub("post_adapter");
    let ends = branches.iter().zip(streams).map(|(branch, streams)| {
        let [picture, sound, _] = branch.rows.by_kind();
        let flat = o.reshape(streams, [1, branch.rows.total(), all])?;
        let end = |kind: usize, from: usize, count: usize| {
            let wide = o.cast(o.slice(flat, 1, from, count)?, DType::F32)?;
            o.linear(&format!("final_linear_{}", KINDS[kind]), o.rms_norm_zero_centered(&format!("final_norm_{}", KINDS[kind]), wide, EPS)?, c.channels[kind])
        };
        Ok([end(0, 0, picture)?, end(1, picture, sound)?])
    });
    ends.collect()
}
