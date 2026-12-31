//! The network that finds things in one picture by a name: the picture is read once, and each name once; then the two are brought
//! together, 200 queries look for the thing, and those that found one draw its outline.
//!
//! From Meta's `sam3` at `8a0d491` (`vitdet.py`, `necks.py`, `text_encoder_ve.py`, `encoder.py`, `decoder.py`,
//! `maskformer_segmentation.py`), with the checkpoint's own names. Every tensor has a batch of one.

use strassen::prelude::*;

use crate::config::{GRID, HEADS, PATCH, QUERIES, Sam3Config, WIDTH, WINDOW};

const EPS: f32 = 1e-5;
const TOKENS: usize = GRID * GRID;

fn norm<'g>(b: &Ops<'g>, name: &str, x: Value<'g>) -> Result<Value<'g>> {
    b.layer_norm(name, x, EPS, true)
}

/// A linear layer in its weight's own precision, its result in F32.
fn half<'g>(b: &Ops<'g>, name: &str, x: Value<'g>, out: usize) -> Result<Value<'g>> {
    b.cast_if_needed(b.linear_bias_auto_cast(name, x, out)?, DType::F32)
}

/// `q` reads `k` and `v`, `[1, rows, width]` each, in half precision.
fn read<'g>(b: &Ops<'g>, [q, k, v]: [Value<'g>; 3], heads: usize, causal: Causal) -> Result<Value<'g>> {
    let shape = b.shape(q)?;
    let [batch, _, width] = shape[..] else { return Err(AuthorError::InvalidShape { op: "sam3".into(), detail: format!("{shape:?}") }) };
    let split = |x: Value<'g>| {
        let rows = b.shape(x)?[1];
        b.reshape(b.cast_if_needed(x, DType::Bf16)?, [batch, rows, heads, width / heads])
    };
    let with = Attn { causal, ..Attn::new(heads, heads, width / heads) };
    b.reshape(b.attention(split(q)?, &[(split(k)?, split(v)?)], &with)?, shape)
}

/// Attention with a layer of its own for queries, keys, values and the result, in F32 around it.
fn attention<'g>(b: Ops<'g>, q: Value<'g>, k: Value<'g>, v: Value<'g>) -> Result<Value<'g>> {
    let made = [("q_proj", q), ("k_proj", k), ("v_proj", v)].map(|(name, x)| b.linear_bias(name, x, WIDTH));
    let [q, k, v] = made;
    b.linear_bias("out_proj", b.cast(read(&b, [q?, k?, v?], HEADS, Causal::None)?, DType::F32)?, WIDTH)
}

/// The same with a number for each head, query and key that is added to how well they fit, `[HEADS, queries, keys]`.
fn attention_drawn_to<'g>(b: Ops<'g>, q: Value<'g>, k: Value<'g>, v: Value<'g>, drawn: Value<'g>) -> Result<Value<'g>> {
    let each = WIDTH / HEADS;
    let split = |name, x| {
        let rows = b.shape(x)?[1];
        b.permute(b.reshape(b.linear_bias(name, x, WIDTH)?, [rows, HEADS, each])?, &[1, 0, 2])
    };
    let fits = b.scale(b.bmm_nt(split("q_proj", q)?, split("k_proj", k)?)?, (each as f32).powf(-0.5))?;
    let shape = b.shape(fits)?;
    let fits = b.reshape(b.add(fits, drawn)?, [1, shape[0], shape[1], shape[2]])?;
    let share = b.reshape(b.scale_softmax_rows(fits, None)?, shape.clone())?;
    let made = b.bmm_nt(share, b.permute(split("v_proj", v)?, &[0, 2, 1])?)?;
    b.linear_bias("out_proj", b.reshape(b.permute(made, &[1, 0, 2])?, [1, shape[1], WIDTH])?, WIDTH)
}

/// Linear layers of these widths with ReLU between them.
fn layers<'g>(b: &Ops<'g>, name: &str, mut x: Value<'g>, widths: &[usize]) -> Result<Value<'g>> {
    let b = b.sub(name);
    for (i, width) in widths.iter().enumerate() {
        x = b.linear_bias(&format!("layers.{i}"), if i > 0 { b.relu(x)? } else { x }, *width)?;
    }
    Ok(x)
}

fn feed_forward<'g>(b: &Ops<'g>, x: Value<'g>) -> Result<Value<'g>> {
    b.linear_bias("linear2", b.relu(b.linear_bias("linear1", x, 8 * WIDTH)?)?, WIDTH)
}

fn to_plane<'g>(b: &Ops<'g>, x: Value<'g>, side: usize) -> Result<Value<'g>> {
    let width = b.shape(x)?[2];
    b.reshape(b.permute(x, &[0, 2, 1])?, [1, width, side, side])
}

fn to_rows<'g>(b: &Ops<'g>, x: Value<'g>) -> Result<Value<'g>> {
    let shape = b.shape(x)?;
    b.permute(b.reshape(x, [1, shape[1], shape[2] * shape[3]])?, &[0, 2, 1])
}

/// Cosine and sine for the tokens of the whole picture, or of a window.
pub type Turns<'g> = [Value<'g>; 2];

/// What the picture `[1, 3, 1008, 1008]` holds, `[1, tokens, 1024]`.
pub fn picture<'g>(ops: &Ops<'g>, c: &Sam3Config, rgb: Value<'g>, whole: Turns<'g>, window: Turns<'g>) -> Result<Value<'g>> {
    const WIDE: usize = 1024;
    const OLD: usize = 24;
    let o = ops.sub("backbone.vision_backbone.trunk");
    let patches = o.conv2d_grouped("patch_embed.proj", o.cast_if_needed(rgb, DType::Bf16)?, WIDE, [PATCH; 2], [PATCH; 2], [0; 2], 1, BiasMode::None)?;
    let patches = o.cast(to_rows(&o, patches)?, DType::F32)?;
    // The places were learned for a picture of 24 tokens a side and stand here three times each way. The first is that of a token it no longer has.
    let places = o.reshape(o.slice(o.weight_tensor_cast("pos_embed", &[1, OLD * OLD + 1, WIDE], DType::F32)?, 1, 1, OLD * OLD)?, [OLD, OLD, WIDE])?;
    let across = o.concat(&[places; GRID / OLD], 1)?;
    let places = o.reshape(o.concat(&[across; GRID / OLD], 0)?, [1, TOKENS, WIDE])?;
    let mut x = norm(&o, "ln_pre", o.add(patches, places)?)?;
    for layer in 0..c.picture {
        x = o.block(layer, "blocks", |b| {
            let (heads, all) = (16, c.sees_all(layer));
            let y = norm(b, "norm1", x)?;
            let y = if all { y } else { b.window_partition_shift(y, GRID, GRID, GRID, GRID, WINDOW, WINDOW, 0, 0)? };
            let a = b.sub("attn");
            let shape = a.shape(y)?;
            let qkv = a.reshape(a.linear_bias_auto_cast("qkv", y, 3 * WIDE)?, [shape[0], shape[1], 3, WIDE])?;
            let [cos, sin] = if all { whole } else { window };
            let part = |n| -> Result<Value<'g>> { a.reshape(a.slice(qkv, 2, n, 1)?, shape.clone()) };
            let turned = |n| a.reshape(a.rope(a.reshape(part(n)?, [shape[0], shape[1], heads, WIDE / heads])?, cos, sin, true, 10_000.0)?, shape.clone());
            let y = half(&a, "proj", read(&a, [turned(0)?, turned(1)?, part(2)?], heads, Causal::None)?, WIDE)?;
            let y = if all { y } else { b.window_unpartition_unshift(y, 1, GRID, GRID, GRID, GRID, WINDOW, WINDOW, 0, 0)? };
            let x = b.add(x, y)?;
            // On a card the makers' fused step (`_addmm_activation`) computes GELU by tanh, here alone.
            let m = b.sub("mlp");
            b.add(x, half(&m, "fc2", m.gelu(m.linear_bias_auto_cast("fc1", norm(b, "norm2", x)?, 4736)?)?, WIDE)?)
        })?;
    }
    Ok(x)
}

/// Twice the size: each place of `x` `[1, tokens, in]` makes four of `out` channels.
fn doubled<'g>(b: &Ops<'g>, name: &str, x: Value<'g>, side: usize, out: usize) -> Result<Value<'g>> {
    let width = b.shape(x)?[2];
    let weight = b.reshape(b.weight_tensor_cast(&format!("{name}.weight"), &[width, out, 2, 2], DType::F32)?, [1, width, 4 * out])?;
    let four = b.bmm_nt(x, b.permute(weight, &[0, 2, 1])?)?;
    let larger = b.pixel_shuffle_2d(to_plane(b, four, side)?, 2)?;
    let bias = b.reshape(b.weight_tensor_cast(&format!("{name}.bias"), &[out], DType::F32)?, [1, out, 1, 1])?;
    b.add(larger, b.expand(bias, &[1, out, 2 * side, 2 * side])?)
}

/// The picture at 288, 144 and 72 places a side, `[1, WIDTH, side, side]`, for finding things in it.
pub fn sizes<'g>(ops: &Ops<'g>, x: Value<'g>) -> Result<[Value<'g>; 3]> {
    let o = ops.sub("backbone.vision_backbone.convs");
    let last = |level: usize, x| -> Result<Value<'g>> {
        let b = o.sub(level.to_string());
        let x = b.conv2d("conv_1x1", b.cast_if_needed(x, DType::Bf16)?, WIDTH, [1; 2], [1; 2], [0; 2])?;
        b.conv2d("conv_3x3", x, WIDTH, [3; 2], [1; 2], [1; 2])
    };
    let b = o.sub("0");
    let larger = b.gelu_erf(doubled(&b, "dconv_2x2_0", x, GRID, 512)?)?;
    Ok([
        last(0, doubled(&b, "dconv_2x2_1", to_rows(&b, larger)?, 2 * GRID, 256)?)?,
        last(1, doubled(&o.sub("1"), "dconv_2x2", x, GRID, 512)?)?,
        last(2, to_plane(&o, x, GRID)?)?,
    ])
}

/// A name's tokens `[1, words]` as `[1, words, WIDTH]`.
pub fn name<'g>(ops: &Ops<'g>, c: &Sam3Config, tokens: Value<'g>) -> Result<Value<'g>> {
    const WIDE: usize = 1024;
    let words = ops.shape(tokens)?[1];
    let o = ops.sub("backbone.language_backbone.encoder");
    let places = o.slice(o.weight_tensor_cast("positional_embedding", &[crate::config::WORDS, WIDE], DType::F32)?, 0, 0, words)?;
    let mut x = o.add(o.cast_if_needed(o.embedding("token_embedding", tokens)?, DType::F32)?, o.reshape(places, [1, words, WIDE])?)?;
    for layer in 0..c.text {
        x = o.block(layer, "transformer.resblocks", |b| {
            let a = b.sub("attn");
            let qkv = a.linear_with_keys("in_proj", "in_proj_weight", Some("in_proj_bias"), a.cast(norm(b, "ln_1", x)?, DType::Bf16)?, 3 * WIDE)?;
            let part = |n| a.slice(qkv, 2, n * WIDE, WIDE);
            let x = b.add(x, half(&a, "out_proj", read(&a, [part(0)?, part(1)?, part(2)?], 16, Causal::BottomRight)?, WIDE)?)?;
            let m = b.sub("mlp");
            b.add(x, half(&m, "c_proj", m.gelu_erf(m.linear_bias_auto_cast("c_fc", norm(b, "ln_2", x)?, 4 * WIDE)?)?, WIDE)?)
        })?;
    }
    ops.linear_bias("backbone.language_backbone.resizer", norm(&o, "ln_final", x)?, WIDTH)
}

/// The picture's tokens as the parts below read them, and where each is: `[1, tokens, WIDTH]` both.
#[derive(Clone, Copy)]
pub struct Seen<'g> {
    pub tokens: Value<'g>,
    pub places: Value<'g>,
}

/// What is asked for: a name's words, and behind them the picture as somebody sees it who was shown no example in it.
pub fn asked<'g>(ops: &Ops<'g>, c: &Sam3Config, name: Value<'g>, seen: Seen<'g>) -> Result<Value<'g>> {
    let o = ops.sub("geometry_encoder");
    let none = o.weight_tensor_cast("cls_embed.weight", &[1, WIDTH], DType::F32)?;
    let mut x = norm(&o, "norm", o.linear_bias("final_proj", o.reshape(none, [1, 1, WIDTH])?, WIDTH)?)?;
    let keys = o.add(seen.tokens, seen.places)?;
    for layer in 0..c.geometry {
        x = o.block(layer, "encode", |b| {
            let y = norm(b, "norm1", x)?;
            let x = b.add(x, attention(b.sub("self_attn"), y, y, y)?)?;
            let x = b.add(x, attention(b.sub("cross_attn_image"), norm(b, "norm2", x)?, keys, seen.tokens)?)?;
            b.add(x, feed_forward(b, norm(b, "norm3", x)?)?)
        })?;
    }
    ops.concat(&[name, norm(&o, "encode_norm", x)?], 1)
}

/// The picture's tokens again, now with what is `asked` for in mind.
pub fn minded<'g>(ops: &Ops<'g>, c: &Sam3Config, seen: Seen<'g>, asked: Value<'g>) -> Result<Value<'g>> {
    let o = ops.sub("transformer.encoder");
    let mut x = seen.tokens;
    for layer in 0..c.encoder {
        x = o.block(layer, "layers", |b| {
            let y = norm(b, "norm1", x)?;
            let placed = b.add(y, seen.places)?;
            let x = b.add(x, attention(b.sub("self_attn"), placed, placed, y)?)?;
            let x = b.add(x, attention(b.sub("cross_attn_image"), norm(b, "norm2", x)?, asked, asked)?)?;
            b.add(x, feed_forward(b, norm(b, "norm3", x)?)?)
        })?;
    }
    Ok(x)
}

/// What the decoder begins with, `[1, 1 + QUERIES, WIDTH]`: a token that says whether the thing is there at all, then the queries.
pub fn queries<'g>(ops: &Ops<'g>) -> Result<Value<'g>> {
    let o = ops.sub("transformer.decoder");
    let rows = o.concat(&[o.weight_tensor_cast("presence_token.weight", &[1, WIDTH], DType::F32)?, o.weight_tensor_cast("query_embed.weight", &[QUERIES, WIDTH], DType::F32)?], 0)?;
    o.reshape(rows, [1, 1 + QUERIES, WIDTH])
}

/// Where the queries look first, before the sigmoid, `[QUERIES, 4]`.
pub fn first_boxes<'g>(ops: &Ops<'g>) -> Result<Value<'g>> {
    ops.sub("transformer.decoder").weight_tensor_cast("reference_points.weight", &[QUERIES, 4], DType::F32)
}

/// Where the queries look now, from [`crate::places::Boxes`].
#[derive(Clone, Copy)]
pub struct Looks<'g> {
    pub waves: Value<'g>,
    pub across: Value<'g>,
    pub down: Value<'g>,
}

/// One layer of the decoder. Gives the queries, and by how much each box moves, `[QUERIES, 4]`.
pub fn step<'g>(ops: &Ops<'g>, layer: usize, x: Value<'g>, looks: Looks<'g>, minded: Seen<'g>, asked: Value<'g>) -> Result<[Value<'g>; 2]> {
    let o = ops.sub("transformer.decoder");
    let places = layers(&o, "ref_point_head", o.reshape(looks.waves, [1, QUERIES, 2 * WIDTH])?, &[WIDTH; 2])?;
    let places = o.pad(places, &[(0, 0), (1, 0), (0, 0)])?;
    // A query is drawn to the tokens in its box; the first token isn't drawn anywhere.
    let side = |name, near| o.permute(layers(&o, name, o.reshape(near, [QUERIES, GRID, 2])?, &[WIDTH, HEADS])?, &[2, 0, 1]);
    let all = [HEADS, QUERIES, GRID, GRID];
    let across = o.expand(o.reshape(side("boxRPB_embed_x", looks.across)?, [HEADS, QUERIES, 1, GRID])?, &all)?;
    let down = o.expand(o.reshape(side("boxRPB_embed_y", looks.down)?, [HEADS, QUERIES, GRID, 1])?, &all)?;
    let drawn = o.pad(o.reshape(o.add(down, across)?, [HEADS, QUERIES, TOKENS])?, &[(0, 0), (1, 0), (0, 0)])?;
    let keys = o.add(minded.tokens, minded.places)?;
    let x = o.block(layer, "layers", |b| {
        let placed = b.add(x, places)?;
        let x = norm(b, "norm2", b.add(x, attention(b.sub("self_attn"), placed, placed, x)?)?)?;
        let x = norm(b, "catext_norm", b.add(x, attention(b.sub("ca_text"), b.add(x, places)?, asked, asked)?)?)?;
        let x = norm(b, "norm1", b.add(x, attention_drawn_to(b.sub("cross_attn"), b.add(x, places)?, keys, minded.tokens, drawn)?)?)?;
        norm(b, "norm3", b.add(x, feed_forward(b, x)?)?)
    })?;
    let found = norm(&o, "norm", o.slice(x, 1, 1, QUERIES)?)?;
    Ok([x, o.reshape(layers(&o, "bbox_embed", found, &[WIDTH, WIDTH, 4])?, [QUERIES, 4])?])
}

/// After the last step, before the sigmoid: whether the thing is there at all, `[1]`, and how well each query fits it, `[QUERIES]`.
/// And what a query has to draw its outline with, `[1, QUERIES, WIDTH]`.
pub fn found<'g>(ops: &Ops<'g>, x: Value<'g>, asked: Value<'g>) -> Result<[Value<'g>; 3]> {
    let o = ops.sub("transformer.decoder");
    let there = layers(&o, "presence_token_head", norm(&o, "presence_token_out_norm", o.slice(x, 1, 0, 1)?)?, &[WIDTH, WIDTH, 1])?;
    let found = norm(&o, "norm", o.slice(x, 1, 1, QUERIES)?)?;
    let s = ops.sub("dot_prod_scoring");
    let words = s.shape(asked)?[1];
    let read = norm(&s, "prompt_mlp.out_norm", s.add(layers(&s, "prompt_mlp", asked, &[8 * WIDTH, WIDTH])?, asked)?)?;
    let rows = (0..words).map(|n| s.slice(read, 1, n, 1)).collect::<Result<Vec<_>>>()?;
    let mut sum = rows[0];
    for row in &rows[1..] {
        sum = s.add(sum, *row)?;
    }
    let mean = s.linear_bias("prompt_proj", s.scale(sum, 1.0 / words as f32)?, WIDTH)?;
    let fits = s.scale(s.bmm_nt(s.linear_bias("hs_proj", found, WIDTH)?, mean)?, (WIDTH as f32).powf(-0.5))?;
    let outline = layers(&ops.sub("segmentation_head.mask_predictor"), "mask_embed", found, &[WIDTH; 3])?;
    Ok([o.reshape(there, [1])?, s.reshape(s.clamp(fits, -12.0, 12.0)?, [QUERIES])?, outline])
}

/// The outlines of `some` queries, `[1, some, WIDTH]` from [`found`], before the sigmoid: `[some, 288, 288]`.
pub fn outlines<'g>(ops: &Ops<'g>, minded: Value<'g>, asked: Value<'g>, [large, middle]: [Value<'g>; 2], some: Value<'g>) -> Result<Value<'g>> {
    let o = ops.sub("segmentation_head");
    let read = attention(o.sub("cross_attend_prompt"), norm(&o, "cross_attn_norm", minded)?, asked, asked)?;
    let mut x = o.cast(to_plane(&o, o.add(minded, read)?, GRID)?, DType::Bf16)?;
    let d = o.sub("pixel_decoder");
    for (level, finer) in [middle, large].into_iter().enumerate() {
        let sum = d.add(finer, d.upsample_nearest_2x(x)?)?;
        let made = d.conv2d(&format!("conv_layers.{level}"), sum, WIDTH, [3; 2], [1; 2], [1; 2])?;
        x = d.relu(d.group_norm(&format!("norms.{level}"), made, 8, EPS)?)?;
    }
    let pixels = o.cast(o.conv2d("instance_seg_head", x, WIDTH, [1; 2], [1; 2], [0; 2])?, DType::F32)?;
    let count = o.shape(some)?[1];
    o.reshape(o.bmm_nt(some, to_rows(&o, pixels)?)?, [count, 4 * GRID, 4 * GRID])
}
