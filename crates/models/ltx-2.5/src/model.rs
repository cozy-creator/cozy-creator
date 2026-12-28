//! The connectors, which make a prompt's states readable, and the transformer that computes picture and sound together.
//!
//! From Lightricks' `ltx_core` 1.6.3 (`model/transformer`, `text_encoders/gemma`), with the names of Diffusers'
//! `LTX2VideoTransformer3DModel` and `LTX2TextConnectors`, which our checkpoints have.

use strassen::prelude::*;

use crate::config::{ConnectorsConfig, LATENT_CHANNELS, Stream, TransformerConfig};
use crate::positions::Turns;

/// The rows of text that both streams read. Behind the words stand learned registers.
pub const TEXT_ROWS: usize = 1024;

/// Consecutive tokens of one stream that are equally noisy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Part {
    pub tokens: usize,
    /// How much of the step's noise they have: 1 for what is made, 0 for what is given.
    pub noise: f32,
}

/// One stream's part of a step.
#[derive(Clone, Copy)]
pub struct Side<'g, 'a> {
    /// `[1, tokens, 128]`
    pub latents: Value<'g>,
    /// From [`connectors`], `[1, TEXT_ROWS, width]`.
    pub text: Value<'g>,
    pub parts: &'a [Part],
    /// For its own attention, and along time, for the attention between the streams.
    pub turns: Turns<'g>,
    pub time_turns: Turns<'g>,
}

fn tokens(parts: &[Part]) -> usize {
    parts.iter().map(|part| part.tokens).sum()
}

struct Attention<'a> {
    stream: Stream,
    out: usize,
    eps: f32,
    theta: f32,
    layer: usize,
    kernel: &'a DenseAttention,
    /// Of the queries, and of the keys.
    stripes: [usize; 2],
}

impl Attention<'_> {
    /// `q` reads `kv`. Queries and keys are normed over all heads at once, and each head has a gate of its own.
    fn of<'g>(&self, b: Ops<'g>, q: Value<'g>, kv: Value<'g>, turns: Option<[Turns<'g>; 2]>) -> Result<Value<'g>> {
        let Stream { heads, head_dim } = self.stream;
        let inner = self.stream.width();
        let split = |y, count, turned: Option<[Value<'g>; 2]>| match turned {
            // Heads turn by different angles, so each head of a token is a row of its own here.
            Some([cos, sin]) => {
                let y = b.reshape(y, [1, count * heads, 1, head_dim])?;
                b.reshape(b.rope(y, cos, sin, false, self.theta)?, [1, count, heads, head_dim])
            }
            None => b.reshape(y, [1, count, heads, head_dim]),
        };
        let turned = |side: usize, from, rows| turns.map(|turns| turns[side].rows(&b, from, rows)).transpose();
        let key = in_stripes(&b, kv, self.stripes[1], |kv, from| {
            let rows = b.shape(kv)?[1];
            split(b.rms_norm_weighted("norm_k", b.linear_bias("to_k", kv, inner)?, self.eps)?, rows, turned(1, from, rows)?)
        })?;
        let value = split(b.linear_bias("to_v", kv, inner)?, b.shape(kv)?[1], None)?;
        in_stripes(&b, q, self.stripes[0], |q, from| {
            let rows = b.shape(q)?[1];
            let query = split(b.rms_norm_weighted("norm_q", b.linear_bias("to_q", q, inner)?, self.eps)?, rows, turned(0, from, rows)?)?;
            let read = self.kernel.apply(&b, self.layer, query, &[(key, value)])?;
            let gate = b.two_sigmoid(b.linear_bias("to_gate_logits", q, heads)?)?;
            let gate = b.expand(b.reshape(gate, [1, rows, heads, 1])?, &[1, rows, heads, head_dim])?;
            b.sub("to_out").linear_bias("0", b.reshape(b.mul(read, gate)?, [1, rows, inner])?, self.out)
        })
    }
}

/// `of` the tokens of `x` in `stripes` parts, one after the other, with the first token of each: for what gives each token a result
/// of its own and needs much room for it.
fn in_stripes<'g>(b: &Ops<'g>, x: Value<'g>, stripes: usize, of: impl Fn(Value<'g>, usize) -> Result<Value<'g>>) -> Result<Value<'g>> {
    let rows = b.shape(x)?[1];
    if stripes < 2 || rows < stripes {
        return of(x, 0);
    }
    let step = rows.div_ceil(stripes);
    let made = (0..rows).step_by(step).map(|from| of(b.slice(x, 1, from, step.min(rows - from))?, from)).collect::<Result<Vec<_>>>()?;
    b.concat(&made, 1)
}

fn feed_forward<'g>(b: Ops<'g>, x: Value<'g>, bias: bool, stripes: usize) -> Result<Value<'g>> {
    let width = b.shape(x)?[2];
    let linear = |name, x, out| if bias { b.linear_bias(name, x, out) } else { b.linear(name, x, out) };
    in_stripes(&b, x, stripes, |x, _| linear("net.2", b.gelu(linear("net.0.proj", x, 4 * width)?)?, width))
}

/// Text for picture and for sound, `[1, TEXT_ROWS, width]` each, from all states of `words` tokens, `[1, states, words, width]`.
/// The makers norm the result; the transformer's own first step does that here ([`Block::reads_text`]).
pub fn connectors<'g>(ops: &Ops<'g>, c: &ConnectorsConfig, states: Value<'g>, turns: [Turns<'g>; 2], kernel: &DenseAttention) -> Result<[Value<'g>; 2]> {
    let words = ops.shape(states)?[2];
    let normed = ops.reshape(ops.rms_norm("states_norm", states, 1e-6)?, [c.text_states, words, c.text_width])?;
    // Of each word, its first number in every state, then its second in every state, and so on.
    let words_wide = ops.reshape(ops.permute(normed, &[1, 2, 0])?, [1, words, c.text_width * c.text_states])?;
    let one = |name: &str, stream: Stream, turns| -> Result<Value<'g>> {
        let width = stream.width();
        let scaled = ops.scale(words_wide, (width as f32 / c.text_width as f32).sqrt())?;
        let words_in = ops.linear_bias(&format!("{name}_text_proj_in"), scaled, width)?;
        let o = ops.sub(format!("{name}_connector"));
        let dtype = o.dtype(words_in)?;
        let registers = o.reshape(o.weight_tensor_cast("learnable_registers", &[c.registers, width], dtype)?, [1, c.registers, width])?;
        let mut rows = vec![words_in];
        let mut at = words;
        while at < TEXT_ROWS {
            let from = at % c.registers;
            let count = (c.registers - from).min(TEXT_ROWS - at);
            rows.push(o.slice(registers, 1, from, count)?);
            at += count;
        }
        let mut x = if rows.len() == 1 { words_in } else { o.concat(&rows, 1)? };
        for layer in 0..c.layers {
            x = o.block(layer, "transformer_blocks", |b| {
                let attention = Attention { stream, out: width, eps: 1e-6, theta: c.rope_theta as f32, layer, kernel, stripes: [1; 2] };
                let n = b.rms_norm("norm1", x, 1e-6)?;
                let x = b.add(x, attention.of(b.sub("attn1"), n, n, Some([turns; 2]))?)?;
                b.add(x, feed_forward(b.sub("ff"), b.rms_norm("norm2", x, 1e-6)?, true, 1)?)
            })?;
        }
        Ok(x)
    };
    Ok([one("video", c.video, turns[0])?, one("audio", c.audio, turns[1])?])
}

/// `count` rows of numbers for each kind of noise: `[kinds, count * width]`, and the time itself, `[kinds, width]`.
fn time<'g>(ops: &Ops<'g>, name: &str, noise: Value<'g>, width: usize, count: usize, dtype: DType) -> Result<[Value<'g>; 2]> {
    let o = ops.sub(name);
    let e = o.sub("emb.timestep_embedder");
    let waves = e.cast(e.timestep_embedding(noise, 256, TimeEmbed::DIFFUSERS_X1000)?, dtype)?;
    let time = e.linear_bias("linear_2", e.silu(e.linear_bias("linear_1", waves, width)?)?, width)?;
    Ok([o.linear_bias("linear", o.silu(time)?, count * width)?, time])
}

/// A block's own table on top of what the time says, for one stream.
struct Table<'g, 'a> {
    /// `[kinds, count * width]`
    values: Value<'g>,
    width: usize,
    parts: &'a [Part],
}

impl<'g, 'a> Table<'g, 'a> {
    /// Rows `from..from + count` of the block's table `name`, which has `of` rows.
    fn new(b: &Ops<'g>, name: &str, of: usize, (from, count): (usize, usize), time: Value<'g>, width: usize, parts: &'a [Part]) -> Result<Self> {
        let own = b.slice(b.weight_tensor_cast(name, &[of, width], b.dtype(time)?)?, 0, from, count)?;
        let own = b.reshape(own, [1, count * width])?;
        let kinds = b.shape(time)?[0];
        let own = if kinds == 1 { own } else { b.expand(own, &[kinds, count * width])? };
        Ok(Self { values: b.add(own, time)?, width, parts })
    }

    /// One row for all tokens, or one for each.
    fn row(&self, b: &Ops<'g>, which: usize) -> Result<Value<'g>> {
        let of_kind = |kind| b.slice(b.slice(self.values, 0, kind, 1)?, 1, which * self.width, self.width);
        match self.parts {
            [] | [_] => of_kind(0),
            parts => {
                let rows = parts.iter().enumerate().map(|(kind, part)| b.expand(of_kind(kind)?, &[part.tokens, self.width]));
                b.concat(&rows.collect::<Result<Vec<_>>>()?, 0)
            }
        }
    }

    fn rows(&self) -> Rows<'g> {
        if self.parts.len() > 1 { Rows::Full } else { Rows::PerBatch }
    }

    /// `x`, normed, scaled and shifted by these rows of the table.
    fn placed(&self, b: &Ops<'g>, x: Value<'g>, shift: usize, scale: usize, norm: Norm, eps: f32) -> Result<Value<'g>> {
        b.modulate(x, &Mod { shift: Some(self.row(b, shift)?), scale: self.row(b, scale)?, rows: self.rows() }, norm, eps)
    }

    fn add(&self, b: &Ops<'g>, x: Value<'g>, made: Value<'g>, gate: usize) -> Result<Value<'g>> {
        b.gate_residual(x, made, self.row(b, gate)?, self.rows(), GateMode::Linear)
    }
}

/// What the time says to one stream in every block.
struct Times<'g> {
    own: Value<'g>,
    last: Value<'g>,
    text: Value<'g>,
    between: Value<'g>,
    /// By the other stream's noise.
    gate: Value<'g>,
}

struct Block<'g, 'a> {
    b: &'a Ops<'g>,
    c: &'a TransformerConfig,
    layer: usize,
    kernel: &'a DenseAttention,
    stripes: usize,
}

impl<'g> Block<'g, '_> {
    fn attention(&self, name: &str, stream: Stream, out: usize, q: Value<'g>, kv: Value<'g>, turns: Option<[Turns<'g>; 2]>) -> Result<Value<'g>> {
        // Only the picture has many tokens. Text has no turns.
        let picture = self.c.video.width();
        let parts = |many: bool| if many { self.stripes } else { 1 };
        let stripes = [parts(out == picture), parts(turns.is_some() && self.b.shape(kv)?[2] == picture)];
        let attention = Attention { stream, out, eps: self.c.eps, theta: self.c.rope_theta as f32, layer: self.layer, kernel: self.kernel, stripes };
        attention.of(self.b.sub(name), q, kv, turns)
    }

    /// A stream reads itself, then the text.
    fn reads_text(&self, x: Value<'g>, prefix: &str, stream: Stream, side: &Side<'g, '_>, table: &Table<'g, '_>, times: &Times<'g>) -> Result<Value<'g>> {
        let (b, width, eps) = (self.b, stream.width(), self.c.eps);
        let n = table.placed(b, x, 0, 1, Norm::RMS, eps)?;
        let x = table.add(b, x, self.attention(&format!("{prefix}attn1"), stream, width, n, n, Some([side.turns; 2]))?, 2)?;
        let n = table.placed(b, x, 6, 7, Norm::RMS, eps)?;
        let of_text = Table::new(b, &format!("{prefix}prompt_scale_shift_table"), 2, (0, 2), times.text, width, &[])?;
        let text = of_text.placed(b, side.text, 0, 1, Norm::RMS, 1e-6)?;
        table.add(b, x, self.attention(&format!("{prefix}attn2"), stream, width, n, text, None)?, 8)
    }

    fn run(&self, [video, audio]: [Value<'g>; 2], sides: &[Side<'g, '_>; 2], times: &[Times<'g>; 2]) -> Result<[Value<'g>; 2]> {
        let (b, c, eps) = (self.b, self.c, self.c.eps);
        let widths = [c.video.width(), c.audio.width()];
        let table = |name: &str, side: usize| Table::new(b, name, 9, (0, 9), times[side].own, widths[side], sides[side].parts);
        let tables = [table("scale_shift_table", 0)?, table("audio_scale_shift_table", 1)?];
        let video = self.reads_text(video, "", c.video, &sides[0], &tables[0], &times[0])?;
        let audio = self.reads_text(audio, "audio_", c.audio, &sides[1], &tables[1], &times[1])?;

        // Each reads the other as it was before either had.
        let names = ["video_a2v_cross_attn_scale_shift_table", "audio_a2v_cross_attn_scale_shift_table"];
        let [of_video, of_audio] = [0, 1].map(|side| Table::new(b, names[side], 5, (0, 4), times[side].between, widths[side], sides[side].parts));
        let (of_video, of_audio) = (of_video?, of_audio?);
        let gate = |side: usize| Table::new(b, names[side], 5, (4, 1), times[side].gate, widths[side], &[]);
        let along_time = |q: usize, kv: usize| Some([sides[q].time_turns, sides[kv].time_turns]);
        let to_video = self.attention(
            "audio_to_video_attn", c.audio, widths[0],
            of_video.placed(b, video, 1, 0, Norm::RMS, eps)?, of_audio.placed(b, audio, 1, 0, Norm::RMS, eps)?, along_time(0, 1),
        )?;
        let to_audio = self.attention(
            "video_to_audio_attn", c.audio, widths[1],
            of_audio.placed(b, audio, 3, 2, Norm::RMS, eps)?, of_video.placed(b, video, 3, 2, Norm::RMS, eps)?, along_time(1, 0),
        )?;
        let video = gate(0)?.add(b, video, to_video, 0)?;
        let audio = gate(1)?.add(b, audio, to_audio, 0)?;

        let ends = |x, side: usize, name, bias| {
            let table: &Table<'g, '_> = &tables[side];
            table.add(b, x, feed_forward(b.sub(name), table.placed(b, x, 3, 4, Norm::RMS, eps)?, bias, if side == 0 { self.stripes } else { 1 })?, 5)
        };
        Ok([ends(video, 0, "ff", false)?, ends(audio, 1, "audio_ff", true)?])
    }
}

/// What a step of so many tokens of picture needs on a card at least beside its weights, with what it reads, by the planner with the
/// tokens in 8 parts. `tests/card.rs` compares them.
pub fn least_step_bytes(tokens: usize) -> u64 {
    tokens as u64 * 50_400 + (48 << 20)
}

/// One step: the velocities of picture and sound, `[1, tokens, 128]` each. `noise` is the step's, `[1]` in F32. The first
/// `first_frame` tokens of the picture are its first latent frame, which stands for one frame and not for eight. Its tokens
/// go through MLPs, queries and keys in `stripes` parts, for a card with little memory.
pub fn transformer<'g>(ops: &Ops<'g>, c: &TransformerConfig, sides: [Side<'g, '_>; 2], noise: Value<'g>, first_frame: usize, kernel: &DenseAttention, stripes: usize) -> Result<[Value<'g>; 2]> {
    let streams = [c.video, c.audio];
    let dtype = ops.dtype(sides[0].latents)?;
    let prefix = ["", "audio_"];

    let mut hidden = [sides[0].latents, sides[1].latents];
    for side in 0..2 {
        hidden[side] = ops.linear_bias(&format!("{}proj_in", prefix[side]), hidden[side], streams[side].width())?;
    }
    let (width, all) = (c.video.width(), tokens(sides[0].parts));
    let mark = ops.weight_tensor_cast("keyframes_abs_pos_embedding", &[1, width], dtype)?;
    let mark = ops.expand(ops.reshape(mark, [1, 1, width])?, &[1, first_frame, width])?;
    let first = ops.add(ops.slice(hidden[0], 1, 0, first_frame)?, mark)?;
    hidden[0] = if first_frame == all { first } else { ops.concat(&[first, ops.slice(hidden[0], 1, first_frame, all - first_frame)?], 1)? };

    let names = [["av_cross_attn_video_scale_shift", "av_cross_attn_video_a2v_gate"], ["av_cross_attn_audio_scale_shift", "av_cross_attn_audio_v2a_gate"]];
    let times = [0, 1].map(|side| -> Result<Times<'g>> {
        let width = streams[side].width();
        let of_parts = sides[side].parts.iter().map(|part| ops.scale(noise, part.noise)).collect::<Result<Vec<_>>>()?;
        let kinds = if of_parts.len() == 1 { of_parts[0] } else { ops.concat(&of_parts, 0)? };
        let [own, last] = time(ops, &format!("{}time_embed", prefix[side]), kinds, width, 9, dtype)?;
        let [text, _] = time(ops, &format!("{}prompt_adaln", prefix[side]), noise, width, 2, dtype)?;
        let [between, _] = time(ops, names[side][0], kinds, width, 4, dtype)?;
        let [gate, _] = time(ops, names[side][1], noise, width, 1, dtype)?;
        Ok(Times { own, last, text, between, gate })
    });
    let [video, audio] = times;
    let times = [video?, audio?];

    for layer in 0..c.layers {
        hidden = ops.block(layer, "transformer_blocks", |b| Block { b, c, layer, kernel, stripes }.run(hidden, &sides, &times))?;
    }
    let ends = |side: usize| {
        let width = streams[side].width();
        let time = ops.concat(&[times[side].last, times[side].last], 1)?;
        let table = Table::new(ops, &format!("{}scale_shift_table", prefix[side]), 2, (0, 2), time, width, sides[side].parts)?;
        let n = table.placed(ops, hidden[side], 0, 1, Norm::LAYER, c.eps)?;
        ops.linear_bias(&format!("{}proj_out", prefix[side]), n, LATENT_CHANNELS)
    };
    Ok([ends(0)?, ends(1)?])
}
