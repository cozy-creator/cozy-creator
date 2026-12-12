//! `WanVSR` (834-tensor one-step distilled Wan2.2-TI2V-5B keyframe denoiser) on `strassen::v1`.
//!
//! Converts a 4× bilinearly upsampled frame `[B, 3, H, W]` in `[-1, 1]` and Gaussian noise
//! `[B, 48, H/16, W/16]` into a 48-channel keyframe latent `[B, 48, H/16, W/16]` in a single
//! step (`t = 1000.0`, `latent = noise - velocity`), attending to the last `ring_keyframes` (`4`)
//! keyframes through an unrotated KV ring cache (`KvRingCache`) and shifted-inward 2D
//! [`window_attention`].

use std::collections::{BTreeMap, HashMap};

use strassen::v1::ctx::StepCtx;
use strassen::v1::graph::{GraphStats, StepGraph, geometry_hash};
use strassen::v1::nn::{
    self, AttnSpec, Attention, Conv2d, Conv2dConfig, Conv3d, Conv3dConfig, LayerNorm, Linear,
    LinearPrologue, RMSNorm, RMSNorm2d, RopeLayout, RopeTable, UlyssesMode,
};
use strassen::v1::tensor::{DType, Layout, Tensor};
use strassen::v1::weights::{PinnedModule, StreamedBlocks, WeightLoader, WeightTensor};
use strassen::{Error, Result};

use crate::attention::{persist_tensor, upload_f32_in_dtype, window_attention};
use crate::config::{WAN_LQ_UNSHUFFLE_FACTOR, WanVsrConfig};

/// Cached static prompt conditioning + per-layer cross-attention `(K, V)` reused across all
/// keyframes in a video stream (`prompt_embeds` and `fixed_timestep` are invariant per stream).
#[derive(Debug, Clone)]
struct StaticPromptKvCache {
    batch: usize,
    dtype: DType,
    temb: Tensor,
    projected: Tensor,
    cross_kv: Vec<(Tensor, Tensor)>,
}

/// Exclusive `StepGraph` slot-namespace base for [`WanKeyframeCache`] (`0x8000..=0xFFFF`),
/// disjoint from `FlashDecodeCache` (`0x0000..0x4000`) and `FlashConditionCache` (`0x4000..0x8000`).
const WAN_KEYFRAME_NS_BASE: u16 = 0x8000;

/// Geometry key identifying a fixed-VA [`WanKeyframeState`] allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct WanKeyframeGeomKey {
    batch: usize,
    ph: usize,
    pw: usize,
    dtype: DType,
}

/// Field declaration order is safety-critical: `graphs` MUST drop before persistent tensors so
/// `cuGraphExecDestroy` always runs before freeing any device VAs baked into the graphs.
#[derive(Debug)]
struct WanKeyframeState {
    graphs: HashMap<usize, StepGraph>,
    key: WanKeyframeGeomKey,
    x: Tensor,
    /// Up to `context - 1` fixed-VA ring slots (`[slot][block_idx] -> (k, v)`).
    prev_slots: Vec<Vec<(Tensor, Tensor)>>,
    /// Fixed-VA output buffer for the current keyframe's unrotated `(k, v)` per block.
    cur_slot: Vec<(Tensor, Tensor)>,
    /// Fixed-VA 1-frame query RoPE table updated in-place before graph execution.
    q_rope: RopeTable,
    /// Fixed-VA `num_slots`-frame key RoPE tables updated in-place before graph execution.
    k_ropes: HashMap<usize, RopeTable>,
    /// Global keyframe indices currently stored in `prev_slots[0..prev_frame_ids.len()]`.
    prev_frame_ids: Vec<usize>,
    /// Ring cursor for overwriting the oldest entry in `prev_slots` once full.
    next_evict_slot: usize,
    /// Global keyframe counter within the active video stream.
    count: usize,
}

/// Persistent fixed-VA state, static prompt KV cache, and per-ring-depth `StepGraph` cache for
/// [`WanVsr::keyframe_cached`].
///
/// Retains `context` (`4`) fixed-VA ring slot buffers (identical total VRAM to eager
/// [`KvRingCache`], zero per-keyframe `cuMemAlloc`/`cuMemFree` churn) and captures one CUDA
/// graph per active ring depth `num_slots in 1..=context`, so steady-state keyframes (`f >= 3`)
/// capture once and replay on every subsequent keyframe and warm video invoke.
///
/// Field declaration order is safety-critical: `state` (owning `StepGraph`s) drops BEFORE
/// `static_prompt` (whose fixed VAs are read inside captured graphs).
#[derive(Debug)]
pub struct WanKeyframeCache {
    state: Option<WanKeyframeState>,
    static_prompt: Option<StaticPromptKvCache>,
    context: usize,
    use_graphs: bool,
}

impl WanKeyframeCache {
    /// Create a fresh keyframe cache retaining at most `context` (`4`) keyframes.
    pub fn new(context: usize, use_graphs: bool) -> Result<Self> {
        if context == 0 {
            return Err(Error::Config(
                "WanKeyframeCache context must be >= 1".into(),
            ));
        }
        Ok(Self {
            state: None,
            static_prompt: None,
            context,
            use_graphs,
        })
    }

    /// True when no persistent GPU state or static prompt KV is currently cached.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.state.is_none() && self.static_prompt.is_none()
    }

    /// Number of completed keyframes generated in the current video stream.
    #[inline]
    pub fn count(&self) -> usize {
        self.state.as_ref().map_or(0, |st| st.count)
    }

    /// Reset per-video streaming state (`count = 0`, empty ring history) WITHOUT dropping
    /// persistent fixed-VA buffers, static prompt KV, or captured `StepGraph`s so warm requests
    /// at matching resolution immediately reuse them.
    pub fn reset_stream(&mut self) {
        if let Some(ref mut st) = self.state {
            st.prev_frame_ids.clear();
            st.next_evict_slot = 0;
            st.count = 0;
        }
    }

    /// Invalidate all captured `StepGraph`s and release all persistent GPU buffers cleanly.
    pub fn clear(&mut self) {
        if let Some(ref mut st) = self.state {
            for g in st.graphs.values_mut() {
                g.invalidate_all();
            }
            st.graphs.clear();
        }
        self.state = None;
        self.static_prompt = None;
    }

    /// Return aggregate `StepGraph` statistics for `num_slots` (`1..=context`), if allocated.
    pub fn graph_stats(&self, num_slots: usize) -> Option<GraphStats> {
        self.state
            .as_ref()
            .and_then(|st| st.graphs.get(&num_slots))
            .map(StepGraph::stats)
    }

    /// Return the unique `StepGraph` slot namespace assigned to `num_slots`, if allocated.
    pub fn slot_namespace(&self, num_slots: usize) -> Option<u16> {
        self.state
            .as_ref()
            .and_then(|st| st.graphs.get(&num_slots))
            .map(StepGraph::slot_namespace)
    }

    fn ensure_state(
        &mut self,
        ctx: &StepCtx,
        cfg: &WanVsrConfig,
        key: WanKeyframeGeomKey,
        num_slots: usize,
    ) -> Result<()> {
        let needs_rebuild = match self.state.as_ref() {
            Some(st) => st.key != key,
            None => true,
        };
        if needs_rebuild {
            if self.state.is_some() {
                if ctx.engine().is_cuda() {
                    ctx.engine().sync_compute()?;
                }
                if let Some(ref mut st) = self.state {
                    for g in st.graphs.values_mut() {
                        g.invalidate_all();
                    }
                    st.graphs.clear();
                }
                self.state = None;
            }
            let seq_len = key.ph * key.pw;
            let x = ctx.alloc_persistent([key.batch, seq_len, cfg.dim], key.dtype)?;
            let mut cur_slot = Vec::with_capacity(cfg.num_layers);
            for _ in 0..cfg.num_layers {
                cur_slot.push((
                    ctx.alloc_persistent(
                        [key.batch, seq_len, cfg.num_heads, cfg.head_dim],
                        key.dtype,
                    )?,
                    ctx.alloc_persistent(
                        [key.batch, seq_len, cfg.num_heads, cfg.head_dim],
                        key.dtype,
                    )?,
                ));
            }
            let q_rope = ctx.scope(|s| {
                let r = build_wan_rope_table(s, cfg.rope_spans, key.ph, key.pw, &[0])?;
                strassen_components::rope::persist_rope(s, &r)
            })?;
            self.state = Some(WanKeyframeState {
                graphs: HashMap::new(),
                key,
                x,
                prev_slots: Vec::with_capacity(self.context.saturating_sub(1)),
                cur_slot,
                q_rope,
                k_ropes: HashMap::new(),
                prev_frame_ids: Vec::with_capacity(self.context.saturating_sub(1)),
                next_evict_slot: 0,
                count: 0,
            });
        }

        let st = self.state.as_mut().expect("WanKeyframeState ensured");
        if !st.k_ropes.contains_key(&num_slots) {
            let zero_frames = vec![0usize; num_slots];
            let kr = ctx.scope(|s| {
                let r = build_wan_rope_table(s, cfg.rope_spans, key.ph, key.pw, &zero_frames)?;
                strassen_components::rope::persist_rope(s, &r)
            })?;
            st.k_ropes.insert(num_slots, kr);
        }
        if !st.graphs.contains_key(&num_slots) {
            let offset = u16::try_from(num_slots.saturating_sub(1)).map_err(|_| {
                Error::Schedule("WanKeyframeCache num_slots exceeds u16 namespace range".into())
            })?;
            let ns = WAN_KEYFRAME_NS_BASE.checked_add(offset).ok_or_else(|| {
                Error::Schedule("WanKeyframeCache exhausted StepGraph slot namespaces".into())
            })?;
            st.graphs
                .insert(num_slots, StepGraph::with_slot_namespace(self.use_graphs, ns));
        }
        Ok(())
    }

    fn advance_ring(&mut self, ctx: &StepCtx, cfg: &WanVsrConfig, seq_len: usize) -> Result<()> {
        let max_prev = self.context.saturating_sub(1);
        let st = self.state.as_mut().expect("WanKeyframeState present");
        let f = st.count;
        if max_prev > 0 {
            if st.prev_frame_ids.len() < max_prev {
                let slot_idx = st.prev_frame_ids.len();
                if st.prev_slots.len() <= slot_idx {
                    let mut slot_kv = Vec::with_capacity(cfg.num_layers);
                    for _ in 0..cfg.num_layers {
                        slot_kv.push((
                            ctx.alloc_persistent(
                                [st.key.batch, seq_len, cfg.num_heads, cfg.head_dim],
                                st.key.dtype,
                            )?,
                            ctx.alloc_persistent(
                                [st.key.batch, seq_len, cfg.num_heads, cfg.head_dim],
                                st.key.dtype,
                            )?,
                        ));
                    }
                    st.prev_slots.push(slot_kv);
                }
                for (dst, src) in st.prev_slots[slot_idx].iter_mut().zip(st.cur_slot.iter()) {
                    nn::copy_into(ctx, &src.0, &mut dst.0)?;
                    nn::copy_into(ctx, &src.1, &mut dst.1)?;
                }
                st.prev_frame_ids.push(f);
            } else {
                let target = st.next_evict_slot;
                for (dst, src) in st.prev_slots[target].iter_mut().zip(st.cur_slot.iter()) {
                    nn::copy_into(ctx, &src.0, &mut dst.0)?;
                    nn::copy_into(ctx, &src.1, &mut dst.1)?;
                }
                st.prev_frame_ids[target] = f;
                st.next_evict_slot = (target + 1) % max_prev;
            }
        }
        st.count += 1;
        Ok(())
    }
}

/// Unrotated key/value ring cache holding up to `context` (`4`) recent keyframes across all
/// `WanVSR` transformer layers, matching upstream's slot-ordered ring (`f % context`).
#[derive(Debug, Clone)]
pub struct KvRingCache {
    context: usize,
    /// Map from global keyframe index -> per-block persistent `(k, v)` tensors `[B, N, H, D]`.
    frames: BTreeMap<usize, Vec<(Tensor, Tensor)>>,
    count: usize,
    static_prompt_kv: Option<StaticPromptKvCache>,
}

impl KvRingCache {
    /// Create an empty KV ring cache retaining at most `context` keyframes (current included).
    pub fn new(context: usize) -> Result<Self> {
        if context == 0 {
            return Err(Error::Config(
                "KvRingCache context must be >= 1".into(),
            ));
        }
        Ok(Self {
            context,
            frames: BTreeMap::new(),
            count: 0,
            static_prompt_kv: None,
        })
    }

    /// Maximum keyframes retained (current keyframe included).
    #[inline]
    pub fn context(&self) -> usize {
        self.context
    }

    /// Number of completed keyframes pushed so far (also the index of the keyframe being generated).
    #[inline]
    pub fn count(&self) -> usize {
        self.count
    }

    /// Number of previously generated keyframes currently stored in the ring.
    #[inline]
    pub fn stored_frames(&self) -> usize {
        self.frames.len()
    }

    /// Keyframe indices participating in attention for the keyframe currently being generated
    /// (in upstream slot order `0..min(f + 1, context)`).
    pub fn slots(&self) -> Vec<usize> {
        let f = self.count;
        let len = (f + 1).min(self.context);
        (0..len)
            .map(|slot| f - ((f - slot) % self.context))
            .collect()
    }

    /// Borrow persistent unrotated `(k, v)` for cached keyframe `frame` and layer `block`.
    pub fn kv(&self, frame: usize, block: usize) -> Result<(&Tensor, &Tensor)> {
        let per_block = self.frames.get(&frame).ok_or_else(|| {
            Error::Config(format!(
                "KvRingCache missing cached keyframe {frame} (count={})",
                self.count
            ))
        })?;
        let (k, v) = per_block.get(block).ok_or_else(|| {
            Error::Config(format!(
                "KvRingCache keyframe {frame} missing block {block} (blocks={})",
                per_block.len()
            ))
        })?;
        Ok((k, v))
    }

    /// Store the newly generated keyframe's persistent per-block `(k, v)` pairs and evict any
    /// keyframe that has left the `context` window.
    pub fn keep(&mut self, kv: Vec<(Tensor, Tensor)>) {
        let f = self.count;
        self.frames.insert(f, kv);
        if f >= self.context {
            let cutoff = f - self.context;
            self.frames.retain(|&idx, _| idx > cutoff);
        }
        self.count += 1;
    }

    /// Drop all retained keyframe tensors and reset the counter.
    pub fn clear(&mut self) {
        self.frames.clear();
        self.count = 0;
        self.static_prompt_kv = None;
    }
}

/// Build `WanVSR`'s 3D interleaved RoPE table (`spans = [44, 42, 42]`, `theta = 10000.0`) for
/// `frames`, `0..height`, `0..width`.
pub fn build_wan_rope_table(
    ctx: &StepCtx,
    rope_spans: [usize; 3],
    height: usize,
    width: usize,
    frames: &[usize],
) -> Result<RopeTable> {
    let frames_f32: Vec<f32> = frames.iter().map(|&t| t as f32).collect();
    strassen_components::rope::build_3d_grid_rope(
        ctx,
        &frames_f32,
        height,
        width,
        rope_spans,
        10_000.0,
        RopeLayout::Interleaved,
    )
}

/// Low-quality frame token projection (`lq_proj`):
/// `pixel_unshuffle_2d(16)` -> `conv1(1×1)` -> `norm1(RMSNorm2d)` -> `silu`
/// -> `conv2(3×3, stride=2, pad=1)` -> `norm2(RMSNorm2d)` -> `silu` -> `out_proj`.
#[derive(Debug)]
pub struct WanLqProj {
    pub conv1: Conv2d,
    pub norm1: RMSNorm2d,
    pub conv2: Conv2d,
    pub norm2: RMSNorm2d,
    pub out_proj: Linear,
}

impl WanLqProj {
    fn load(loader: &WeightLoader, cfg: &WanVsrConfig) -> Result<Self> {
        let l = loader.pp("lq_proj");
        let unshuffled_c = 3usize
            .checked_mul(WAN_LQ_UNSHUFFLE_FACTOR)
            .and_then(|v| v.checked_mul(WAN_LQ_UNSHUFFLE_FACTOR))
            .ok_or_else(|| Error::Config("WanLqProj unshuffled channels overflow".into()))?;
        let conv1 = l.conv2d(
            "conv1",
            Conv2dConfig::new(unshuffled_c, cfg.lq_proj_hidden_dim1, (1, 1))
                .with_stride((1, 1))
                .with_padding((0, 0))
                .with_bias(true),
        )?;
        let norm1_w = l.tensor("norm1.weight", [cfg.lq_proj_hidden_dim1, 1, 1])?;
        let norm1 = RMSNorm2d::from_weight(norm1_w, cfg.lq_proj_hidden_dim1, cfg.eps)?;
        let conv2 = l.conv2d(
            "conv2",
            Conv2dConfig::new(cfg.lq_proj_hidden_dim1, cfg.lq_proj_hidden_dim2, (3, 3))
                .with_stride((2, 2))
                .with_padding((1, 1))
                .with_bias(true),
        )?;
        let norm2_w = l.tensor("norm2.weight", [cfg.lq_proj_hidden_dim2, 1, 1])?;
        let norm2 = RMSNorm2d::from_weight(norm2_w, cfg.lq_proj_hidden_dim2, cfg.eps)?;
        let out_proj = l.linear_bias_no_quant("out_proj", cfg.lq_proj_hidden_dim2, cfg.dim)?;
        Ok(Self {
            conv1,
            norm1,
            conv2,
            norm2,
            out_proj,
        })
    }

    /// Forward pass: `[B, 3, H, W]` -> `[B, (H/32)*(W/32), dim]` plus spatial `(ph, pw)`.
    pub fn forward(&self, ctx: &StepCtx, frame: &Tensor) -> Result<(Tensor, usize, usize)> {
        frame.validate_live()?;
        if frame.ndim() != 4 || frame.dim(1)? != 3 {
            return Err(Error::Config(format!(
                "WanLqProj expects 4D [B, 3, H, W] frame, got {:?}",
                frame.shape()
            )));
        }
        let batch = frame.dim(0)?;
        let x = nn::pixel_unshuffle_2d(ctx, frame, WAN_LQ_UNSHUFFLE_FACTOR)?;
        let x = self.conv1.forward(ctx, &x)?;
        let x = self.norm1.forward(ctx, &x)?;
        let x = nn::silu(ctx, &x)?;
        let x = self.conv2.forward(ctx, &x)?;
        let x = self.norm2.forward(ctx, &x)?;
        let x = nn::silu(ctx, &x)?;
        let (c_out, ph, pw) = (x.dim(1)?, x.dim(2)?, x.dim(3)?);
        let tokens = ph
            .checked_mul(pw)
            .ok_or_else(|| Error::Config("WanLqProj ph * pw overflow".into()))?;
        let flat = nn::contiguous(ctx, &x.view([batch, c_out, tokens])?.transpose(1, 2)?)?;
        let out = self.out_proj.forward(ctx, &flat)?;
        Ok((out, ph, pw))
    }
}

/// Timestep + static prompt embedder (`condition_embedder`).
#[derive(Debug)]
pub struct WanConditionEmbedder {
    pub freq_dim: usize,
    pub dim: usize,
    pub time_linear_1: Linear,
    pub time_linear_2: Linear,
    pub time_proj: Linear,
    pub text_linear_1: Linear,
    pub text_linear_2: Linear,
}

impl WanConditionEmbedder {
    fn load(loader: &WeightLoader, cfg: &WanVsrConfig) -> Result<Self> {
        let ce = loader.pp("condition_embedder");
        let te = ce.pp("time_embedder");
        let time_linear_1 = te.linear_bias_no_quant("linear_1", cfg.freq_dim, cfg.dim)?;
        let time_linear_2 = te.linear_bias_no_quant("linear_2", cfg.dim, cfg.dim)?;
        let mod_dim = cfg
            .dim
            .checked_mul(6)
            .ok_or_else(|| Error::Config("WanConditionEmbedder 6 * dim overflow".into()))?;
        let time_proj = ce.linear_bias_no_quant("time_proj", cfg.dim, mod_dim)?;
        let txe = ce.pp("text_embedder");
        let text_linear_1 = txe.linear_bias_no_quant("linear_1", cfg.text_dim, cfg.dim)?;
        let text_linear_2 = txe.linear_bias_no_quant("linear_2", cfg.dim, cfg.dim)?;
        Ok(Self {
            freq_dim: cfg.freq_dim,
            dim: cfg.dim,
            time_linear_1,
            time_linear_2,
            time_proj,
            text_linear_1,
            text_linear_2,
        })
    }

    /// Compute `(temb [1, 1, dim], projected [1, 6, dim], text [1, text_tokens, dim])` at `timestep`.
    pub fn forward(
        &self,
        ctx: &StepCtx,
        prompt: &Tensor,
        timestep: f64,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let dtype = prompt.dtype();
        let half = self.freq_dim / 2;
        let ln_10000 = 10_000.0_f64.ln();
        let mut steps_f32 = vec![0.0f32; self.freq_dim];
        for i in 0..half {
            let exp_val = (-ln_10000 * (i as f64) / (half as f64)).exp();
            let angle = timestep * exp_val;
            // flip_sin_to_cos: cosine half first, sine half second.
            steps_f32[i] = angle.cos() as f32;
            steps_f32[half + i] = angle.sin() as f32;
        }
        let steps = upload_f32_in_dtype(ctx, &steps_f32, &[1, 1, self.freq_dim], dtype)?;
        let h = nn::silu(ctx, &self.time_linear_1.forward(ctx, &steps)?)?;
        let temb = self.time_linear_2.forward(ctx, &h)?;
        let proj_flat = self.time_proj.forward(ctx, &nn::silu(ctx, &temb)?)?;
        let projected = proj_flat.view([1, 6, self.dim])?;

        let tx_h = nn::gelu_tanh(ctx, &self.text_linear_1.forward(ctx, prompt)?)?;
        let text = self.text_linear_2.forward(ctx, &tx_h)?;
        Ok((temb, projected, text))
    }
}

/// Full-width QK-RMSNorm attention module (`attn1` self-attention or `attn2` cross-attention).
#[derive(Debug)]
pub struct WanAttention {
    pub heads: usize,
    pub head_dim: usize,
    pub to_q: Linear,
    pub to_k: Linear,
    pub to_v: Linear,
    pub to_out: Linear,
    pub norm_q: RMSNorm,
    pub norm_k: RMSNorm,
}

impl WanAttention {
    fn load(loader: &WeightLoader, name: &str, cfg: &WanVsrConfig) -> Result<Self> {
        let l = loader.pp(name);
        let to_q = l.linear_bias("to_q", cfg.dim, cfg.dim)?;
        let to_k = l.linear_bias("to_k", cfg.dim, cfg.dim)?;
        let to_v = l.linear_bias("to_v", cfg.dim, cfg.dim)?;
        let to_out = l.pp("to_out").linear_bias("0", cfg.dim, cfg.dim)?;
        let norm_q = l.rms_norm("norm_q", cfg.dim, cfg.eps)?;
        let norm_k = l.rms_norm("norm_k", cfg.dim, cfg.eps)?;
        Ok(Self {
            heads: cfg.num_heads,
            head_dim: cfg.head_dim,
            to_q,
            to_k,
            to_v,
            to_out,
            norm_q,
            norm_k,
        })
    }

    /// Project and full-width RMSNorm queries -> `[B, N, heads, head_dim]`.
    fn query(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let (b, n) = (x.dim(0)?, x.dim(1)?);
        let q = self.to_q.forward(ctx, x)?;
        let q = self.norm_q.forward(ctx, &q)?;
        q.view([b, n, self.heads, self.head_dim])
    }

    /// Project and full-width RMSNorm self-attention Q/K/V sharing one ConvRot-256 INT8 activation
    /// quantization across `to_q`, `to_k`, `to_v` (zero overhead on BF16/FP8/CPU).
    fn qkv(&self, ctx: &StepCtx, x: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let (b, n) = (x.dim(0)?, x.dim(1)?);
        let prep = Linear::prepare_int8_input(ctx, x, &[&self.to_q, &self.to_k, &self.to_v])?;
        let q = self.to_q.forward_prepared(ctx, &prep)?;
        let q = self.norm_q.forward(ctx, &q)?;
        let k = self.to_k.forward_prepared(ctx, &prep)?;
        let k = self.norm_k.forward(ctx, &k)?;
        let v = self.to_v.forward_prepared(ctx, &prep)?;
        Ok((
            q.view([b, n, self.heads, self.head_dim])?,
            k.view([b, n, self.heads, self.head_dim])?,
            v.view([b, n, self.heads, self.head_dim])?,
        ))
    }

    /// Project and full-width RMSNorm keys + values -> `([B, N, heads, head_dim], [B, N, heads, head_dim])`.
    fn keys_values(&self, ctx: &StepCtx, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let (b, n) = (x.dim(0)?, x.dim(1)?);
        let prep = Linear::prepare_int8_input(ctx, x, &[&self.to_k, &self.to_v])?;
        let k = self.to_k.forward_prepared(ctx, &prep)?;
        let k = self.norm_k.forward(ctx, &k)?;
        let v = self.to_v.forward_prepared(ctx, &prep)?;
        Ok((
            k.view([b, n, self.heads, self.head_dim])?,
            v.view([b, n, self.heads, self.head_dim])?,
        ))
    }

    fn out_proj(&self, ctx: &StepCtx, y: &Tensor) -> Result<Tensor> {
        let (b, n) = (y.dim(0)?, y.dim(1)?);
        let dim = self.heads * self.head_dim;
        let flat = nn::contiguous(ctx, y)?.view([b, n, dim])?;
        self.to_out.forward(ctx, &flat)
    }
}

/// One `WanVSR` transformer block (`blocks.{i}`, 27 tensors).
#[derive(Debug)]
pub struct WanBlock {
    pub norm1: LayerNorm,
    pub attn1: WanAttention,
    pub attn2: WanAttention,
    pub norm2: LayerNorm,
    pub ffn_proj: Linear,
    pub ffn_out: Linear,
    pub norm3: LayerNorm,
    pub scale_shift_table: WeightTensor,
}

impl WanBlock {
    fn load(loader: &WeightLoader, cfg: &WanVsrConfig) -> Result<Self> {
        let norm1 = LayerNorm::no_affine(cfg.dim, cfg.eps);
        let attn1 = WanAttention::load(loader, "attn1", cfg)?;
        let attn2 = WanAttention::load(loader, "attn2", cfg)?;
        let norm2 = loader.layer_norm("norm2", cfg.dim, cfg.eps, true)?;
        let ffn = loader.pp("ffn").pp("net");
        let ffn_proj = ffn.pp("0").linear_bias("proj", cfg.dim, cfg.ffn_dim)?;
        let ffn_out = ffn.linear_bias("2", cfg.ffn_dim, cfg.dim)?;
        let norm3 = LayerNorm::no_affine(cfg.dim, cfg.eps);
        let scale_shift_table = loader.tensor("scale_shift_table", [1, 6, cfg.dim])?;
        Ok(Self {
            norm1,
            attn1,
            attn2,
            norm2,
            ffn_proj,
            ffn_out,
            norm3,
            scale_shift_table,
        })
    }
}

/// Pinned non-block shared modules of `WanVSR` (24 tensors).
#[derive(Debug)]
pub struct WanShared {
    pub patch_embedding: Conv3d,
    pub condition_embedder: WanConditionEmbedder,
    pub lq_proj: WanLqProj,
    pub norm_out: LayerNorm,
    pub proj_out: Linear,
    pub scale_shift_table: WeightTensor,
    pub prompt_embeds: WeightTensor,
}

/// Complete 834-tensor `WanVSR` keyframe denoiser.
#[derive(Debug)]
pub struct WanVsr {
    pub config: WanVsrConfig,
    pub shared: PinnedModule<WanShared>,
    pub blocks: StreamedBlocks<WanBlock>,
}

impl WanVsr {
    /// Load `WanVSR` weights through `strassen::v1::weights::WeightLoader` (exact 834 tensors
    /// for [`WanVsrConfig::canonical`]).
    pub fn load(loader: &WeightLoader, config: &WanVsrConfig) -> Result<Self> {
        config.validate()?;
        let proj_out_dim = config.proj_out_dim()?;
        let [pt, ph, pw] = config.patch_size;

        let shared = loader.pinned_group("wan_shared", |l| {
            let patch_embedding = l.conv3d(
                "patch_embedding",
                Conv3dConfig::symmetric(config.in_channels, config.dim, (pt, ph, pw), (0, 0, 0))
                    .with_stride((pt, ph, pw))
                    .with_bias(true),
            )?;
            let condition_embedder = WanConditionEmbedder::load(l, config)?;
            let lq_proj = WanLqProj::load(l, config)?;
            let norm_out = LayerNorm::no_affine(config.dim, config.eps);
            let proj_out = l.linear_bias_no_quant("proj_out", config.dim, proj_out_dim)?;
            let scale_shift_table = l.tensor("scale_shift_table", [1, 2, config.dim])?;
            let prompt_embeds =
                l.tensor("prompt_embeds", [1, config.text_tokens, config.text_dim])?;
            Ok(WanShared {
                patch_embedding,
                condition_embedder,
                lq_proj,
                norm_out,
                proj_out,
                scale_shift_table,
                prompt_embeds,
            })
        })?;

        let blocks = loader.streamed_blocks(
            config.num_layers,
            |i| format!("blocks.{i}"),
            |i, l| WanBlock::load(&l.pp(format!("blocks.{i}")), config),
        )?;

        Ok(Self {
            config: config.clone(),
            shared,
            blocks,
        })
    }

    /// Create a fresh [`KvRingCache`] sized to `config.ring_keyframes`.
    pub fn new_ring(&self) -> Result<KvRingCache> {
        KvRingCache::new(self.config.ring_keyframes)
    }

    /// Run one-step distilled `WanVSR` inference for a single keyframe:
    ///
    /// - `upsampled`: 4× bilinearly upsampled RGB frame `[B, 3, H, W]` in `[-1, 1]`
    ///   (`H` and `W` positive multiples of `32`).
    /// - `noise`: Gaussian noise `[B, in_channels, H/16, W/16]`.
    /// - `ring`: mutable 4-keyframe unrotated KV ring cache (updated in-place with the new
    ///   keyframe's persistent per-block `(k, v)` pairs).
    ///
    /// Returns denoised keyframe latent `[B, out_channels, H/16, W/16]` in `upsampled.dtype()`.
    pub fn keyframe(
        &mut self,
        ctx: &mut StepCtx,
        upsampled: &Tensor,
        noise: &Tensor,
        ring: &mut KvRingCache,
    ) -> Result<Tensor> {
        upsampled.validate_live()?;
        noise.validate_live()?;
        if upsampled.ndim() != 4 || noise.ndim() != 4 {
            return Err(Error::Config(format!(
                "WanVsr::keyframe expects 4D upsampled and noise tensors, got upsampled={:?}, noise={:?}",
                upsampled.shape(),
                noise.shape()
            )));
        }
        let (batch, c_img, h_img, w_img) = (
            upsampled.dim(0)?,
            upsampled.dim(1)?,
            upsampled.dim(2)?,
            upsampled.dim(3)?,
        );
        let (bn, c_noise, lh, lw) = (noise.dim(0)?, noise.dim(1)?, noise.dim(2)?, noise.dim(3)?);
        if batch == 0 || bn != batch {
            return Err(Error::Config(format!(
                "WanVsr::keyframe batch mismatch: upsampled={batch}, noise={bn}"
            )));
        }
        if c_img != 3 {
            return Err(Error::Config(format!(
                "WanVsr::keyframe upsampled must have 3 RGB channels, got {c_img}"
            )));
        }
        if c_noise != self.config.in_channels {
            return Err(Error::Config(format!(
                "WanVsr::keyframe noise channels {c_noise} != configured {}",
                self.config.in_channels
            )));
        }
        if h_img == 0
            || w_img == 0
            || !h_img.is_multiple_of(WAN_LQ_UNSHUFFLE_FACTOR)
            || !w_img.is_multiple_of(WAN_LQ_UNSHUFFLE_FACTOR)
        {
            return Err(Error::Config(format!(
                "WanVsr::keyframe upsampled spatial size ({h_img}, {w_img}) must be positive multiples of {WAN_LQ_UNSHUFFLE_FACTOR}"
            )));
        }
        if lh != h_img / WAN_LQ_UNSHUFFLE_FACTOR || lw != w_img / WAN_LQ_UNSHUFFLE_FACTOR {
            return Err(Error::Config(format!(
                "WanVsr::keyframe noise spatial size ({lh}, {lw}) != upsampled/{WAN_LQ_UNSHUFFLE_FACTOR} ({}, {})",
                h_img / WAN_LQ_UNSHUFFLE_FACTOR,
                w_img / WAN_LQ_UNSHUFFLE_FACTOR
            )));
        }
        let [_, patch_h, patch_w] = self.config.patch_size;
        if !lh.is_multiple_of(patch_h) || !lw.is_multiple_of(patch_w) {
            return Err(Error::Config(format!(
                "WanVsr::keyframe latent spatial size ({lh}, {lw}) must be divisible by patch_size ({patch_h}, {patch_w})"
            )));
        }
        let ph = lh / patch_h;
        let pw = lw / patch_w;
        let seq_len = ph
            .checked_mul(pw)
            .ok_or_else(|| Error::Config("WanVsr::keyframe ph * pw overflow".into()))?;
        let dtype = upsampled.dtype();
        let dim = self.config.dim;

        // 1. Pinned embedders + patch_embedding + lq_proj (reusing cached static `temb`/`projected`
        //    and per-layer cross-attention K/V when `(batch, dtype)` match across keyframes!).
        let cached_static = ring.static_prompt_kv.as_ref().and_then(|c| {
            (c.batch == batch && c.dtype == dtype && c.cross_kv.len() == self.config.num_layers)
                .then_some(c)
        });
        let mut x = ctx.alloc([batch, seq_len, dim], dtype)?;
        let (temb, projected, text_b_opt) = self.shared.with_pinned(ctx, |shared| {
            let (temb, projected, text_b_opt) = if let Some(cached) = cached_static {
                (cached.temb.clone(), cached.projected.clone(), None)
            } else {
                let prompt_cast = nn::to_dtype(ctx, shared.prompt_embeds.as_tensor(), dtype)?;
                let (temb_s, proj_s, text_1) = shared.condition_embedder.forward(
                    ctx,
                    &prompt_cast,
                    self.config.fixed_timestep,
                )?;
                let text_b = if batch == 1 {
                    text_1
                } else {
                    let reps: Vec<&Tensor> = vec![&text_1; batch];
                    nn::cat(ctx, &reps, 0)?
                };
                (
                    persist_tensor(ctx, &temb_s)?,
                    persist_tensor(ctx, &proj_s)?,
                    Some(text_b),
                )
            };

            let noise_cast = nn::to_dtype(ctx, noise, dtype)?;
            let noise_5d = nn::contiguous(ctx, &noise_cast)?.view([batch, c_noise, 1, lh, lw])?;
            let patched = shared.patch_embedding.forward(ctx, &noise_5d)?;
            let patched_tokens = nn::contiguous(
                ctx,
                &patched.view([batch, dim, seq_len])?.transpose(1, 2)?,
            )?;

            let (lq_tokens, lq_ph, lq_pw) = shared.lq_proj.forward(ctx, upsampled)?;
            if lq_ph != ph || lq_pw != pw {
                return Err(Error::Config(format!(
                    "WanVsr::keyframe lq_proj grid ({lq_ph}, {lq_pw}) != patch grid ({ph}, {pw})"
                )));
            }
            nn::copy_into(ctx, &patched_tokens, &mut x)?;
            nn::add_in_place(ctx, &mut x, &lq_tokens)?;
            Ok((temb, projected, text_b_opt))
        })?;

        // 2. Build 3D RoPE tables for current query keyframe and slot-ordered ring keyframes.
        let f = ring.count();
        let slots = ring.slots();
        let origin = f.saturating_sub(self.config.temporal_rope_training_frames.saturating_sub(1));
        let q_rel = f.checked_sub(origin).ok_or_else(|| {
            Error::Config(format!(
                "WanVsr::keyframe temporal RoPE underflow: frame={f} < origin={origin}"
            ))
        })?;
        let q_frames = [q_rel];
        let k_frames: Vec<usize> = slots
            .iter()
            .map(|&s| {
                s.checked_sub(origin).ok_or_else(|| {
                    Error::Config(format!(
                        "WanVsr::keyframe temporal RoPE underflow: slot={s} < origin={origin} (ring.context={}, temporal_rope_training_frames={})",
                        ring.context(),
                        self.config.temporal_rope_training_frames
                    ))
                })
            })
            .collect::<Result<Vec<usize>>>()?;
        let q_rope = build_wan_rope_table(ctx, self.config.rope_spans, ph, pw, &q_frames)?;
        let k_rope = build_wan_rope_table(ctx, self.config.rope_spans, ph, pw, &k_frames)?;

        let eff_window = [
            self.config.window_size[0].min(ph),
            self.config.window_size[1].min(pw),
        ];
        let heads = self.config.num_heads;
        let head_dim = self.config.head_dim;
        let cross_attn = Attention::new(heads, head_dim);

        // 3. Streamed transformer blocks with bounded per-block scratch via `s.scope(...)`.
        let mut made: Vec<(Tensor, Tensor)> = Vec::with_capacity(self.config.num_layers);
        let mut made_cross_kv: Option<Vec<(Tensor, Tensor)>> = text_b_opt
            .as_ref()
            .map(|_| Vec::with_capacity(self.config.num_layers));
        self.blocks.for_each(ctx, None, |s, block_idx, block| {
            s.scope(|bs| {
                // Six AdaLN modulation vectors: shift, scale, gate, c_shift, c_scale, c_gate.
                let mut mod6 = bs.alloc([1, 6, dim], dtype)?;
                nn::copy_into(bs, &projected, &mut mod6)?;
                let table = nn::to_dtype(bs, block.scale_shift_table.as_tensor(), dtype)?;
                nn::add_in_place(bs, &mut mod6, &table)?;
                let chunks = mod6.chunk(6, 1)?;
                let mod_vec = |idx: usize| -> Result<Tensor> {
                    if chunks[idx].is_contiguous() {
                        chunks[idx].view([1, dim])
                    } else {
                        nn::contiguous(bs, &chunks[idx])?.view([1, dim])
                    }
                };
                let shift = mod_vec(0)?;
                let scale = mod_vec(1)?;
                let gate = mod_vec(2)?;
                let c_shift = mod_vec(3)?;
                let c_scale = mod_vec(4)?;
                let c_gate = mod_vec(5)?;

                // Self-attention with shared QKV pre-quantization + unrotated ring KV cache + 3D RoPE + 2D window attention.
                let h1 = block.norm1.forward_adaln(bs, &x, &shift, &scale)?;
                let (mut q, k_cur, v_cur) = block.attn1.qkv(bs, &h1)?;
                // Persist unrotated (k_cur, v_cur) before applying RoPE.
                made.push((persist_tensor(bs, &k_cur)?, persist_tensor(bs, &v_cur)?));

                let mut k_parts: Vec<&Tensor> = Vec::with_capacity(slots.len());
                let mut v_parts: Vec<&Tensor> = Vec::with_capacity(slots.len());
                for &slot_frame in &slots {
                    if slot_frame == f {
                        k_parts.push(&k_cur);
                        v_parts.push(&v_cur);
                    } else {
                        let (rk, rv) = ring.kv(slot_frame, block_idx)?;
                        k_parts.push(rk);
                        v_parts.push(rv);
                    }
                }
                let mut k_all = if k_parts.len() == 1 {
                    nn::contiguous(bs, k_parts[0])?
                } else {
                    nn::cat(bs, &k_parts, 1)?
                };
                let v_all = if v_parts.len() == 1 {
                    nn::contiguous(bs, v_parts[0])?
                } else {
                    nn::cat(bs, &v_parts, 1)?
                };

                q_rope.apply_in_place(bs, &mut q, None)?;
                k_rope.apply_in_place(bs, &mut k_all, None)?;

                let y_self = window_attention(bs, &q, &k_all, &v_all, ph, pw, eff_window)?;
                let attn1_out = block.attn1.out_proj(bs, &y_self)?;
                nn::gate_residual_in_place(bs, &mut x, &attn1_out, Some(&gate))?;

                // Dense cross-attention against static `prompt_embeds` (reusing cached K/V!).
                let h2 = block.norm2.forward(bs, &x)?;
                let q_cross = block.attn2.query(bs, &h2)?;
                let (ck, cv) = if let Some(ref text_b) = text_b_opt {
                    let (ck, cv) = block.attn2.keys_values(bs, text_b)?;
                    let pk = persist_tensor(bs, &ck)?;
                    let pv = persist_tensor(bs, &cv)?;
                    if let Some(ref mut vec) = made_cross_kv {
                        vec.push((pk.clone(), pv.clone()));
                    }
                    (pk, pv)
                } else {
                    let cached = cached_static.expect("static prompt KV cache present");
                    let (k, v) = &cached.cross_kv[block_idx];
                    (k.clone(), v.clone())
                };
                let y_cross = cross_attn.forward(
                    bs,
                    &q_cross,
                    &ck,
                    &cv,
                    AttnSpec::new().with_ulysses(UlyssesMode::Disabled),
                )?;
                let attn2_out = block.attn2.out_proj(bs, &y_cross)?;
                nn::add_in_place(bs, &mut x, &attn2_out)?;

                // Modulated GELU(tanh) FFN (fused AdaLN + GELU(tanh) prologues on quantized lanes).
                let ff = block.ffn_proj.forward_with_prologue(
                    bs,
                    &x,
                    LinearPrologue::AdaLnLayerNorm {
                        shift: &c_shift,
                        scale: &c_scale,
                        eps: block.norm3.eps,
                    },
                )?;
                let ff = block
                    .ffn_out
                    .forward_with_prologue(bs, &ff, LinearPrologue::GeluTanh)?;
                nn::gate_residual_in_place(bs, &mut x, &ff, Some(&c_gate))?;
                Ok(())
            })
        })?;

        if let Some(cross_kv) = made_cross_kv {
            ring.static_prompt_kv = Some(StaticPromptKvCache {
                batch,
                dtype,
                temb: temb.clone(),
                projected: projected.clone(),
                cross_kv,
            });
        }

        ring.keep(made);

        // 4. Final output modulation, unpatchify, and one-step denoising (noise - velocity).
        let out_channels = self.config.out_channels;
        self.shared.with_pinned(ctx, |shared| {
            ctx.scoped_out([batch, out_channels, lh, lw], dtype, |s, out| {
                let mut out_mod = nn::cat(s, &[&temb, &temb], 1)?;
                let table = nn::to_dtype(s, shared.scale_shift_table.as_tensor(), dtype)?;
                nn::add_in_place(s, &mut out_mod, &table)?;
                let chunks = out_mod.chunk(2, 1)?;
                let shift = nn::contiguous(s, &chunks[0])?.view([1, dim])?;
                let scale = nn::contiguous(s, &chunks[1])?.view([1, dim])?;

                let h_out = shared.norm_out.forward_adaln(s, &x, &shift, &scale)?;
                let proj = shared.proj_out.forward(s, &h_out)?;
                let unpatched = proj
                    .view([batch, ph, pw, patch_h, patch_w, out_channels])?
                    .permute(&[0, 5, 1, 3, 2, 4])?;
                let velocity =
                    nn::contiguous(s, &unpatched)?.view([batch, out_channels, lh, lw])?;

                // One-step rectified flow at t = 1000.0 (sigma = 1.0): latent = noise - velocity.
                let noise_cast = nn::to_dtype(s, noise, dtype)?;
                nn::copy_into(s, &nn::contiguous(s, &noise_cast)?, out)?;
                nn::euler_step_in_place(s, out, &velocity, -1.0)
            })
            .map(|t| t.with_layout(Layout::Nchw))
        })
    }

    /// Run one-step distilled `WanVSR` inference for a single keyframe using a reusable
    /// [`WanKeyframeCache`] (persistent static prompt KV across streams, fixed-VA ring slots with
    /// zero per-keyframe `cuMemAlloc` churn, and per-ring-depth `StepGraph` CUDA graph
    /// capture/replay).
    pub fn keyframe_cached(
        &mut self,
        ctx: &mut StepCtx,
        upsampled: &Tensor,
        noise: &Tensor,
        cache: &mut WanKeyframeCache,
    ) -> Result<Tensor> {
        upsampled.validate_live()?;
        noise.validate_live()?;
        if upsampled.ndim() != 4 || noise.ndim() != 4 {
            return Err(Error::Config(format!(
                "WanVsr::keyframe_cached expects 4D upsampled and noise tensors, got upsampled={:?}, noise={:?}",
                upsampled.shape(),
                noise.shape()
            )));
        }
        let (batch, c_img, h_img, w_img) = (
            upsampled.dim(0)?,
            upsampled.dim(1)?,
            upsampled.dim(2)?,
            upsampled.dim(3)?,
        );
        let (bn, c_noise, lh, lw) = (noise.dim(0)?, noise.dim(1)?, noise.dim(2)?, noise.dim(3)?);
        if batch == 0 || bn != batch {
            return Err(Error::Config(format!(
                "WanVsr::keyframe_cached batch mismatch: upsampled={batch}, noise={bn}"
            )));
        }
        if c_img != 3 {
            return Err(Error::Config(format!(
                "WanVsr::keyframe_cached upsampled must have 3 RGB channels, got {c_img}"
            )));
        }
        if c_noise != self.config.in_channels {
            return Err(Error::Config(format!(
                "WanVsr::keyframe_cached noise channels {c_noise} != configured {}",
                self.config.in_channels
            )));
        }
        if h_img == 0
            || w_img == 0
            || !h_img.is_multiple_of(WAN_LQ_UNSHUFFLE_FACTOR)
            || !w_img.is_multiple_of(WAN_LQ_UNSHUFFLE_FACTOR)
        {
            return Err(Error::Config(format!(
                "WanVsr::keyframe_cached upsampled spatial size ({h_img}, {w_img}) must be positive multiples of {WAN_LQ_UNSHUFFLE_FACTOR}"
            )));
        }
        if lh != h_img / WAN_LQ_UNSHUFFLE_FACTOR || lw != w_img / WAN_LQ_UNSHUFFLE_FACTOR {
            return Err(Error::Config(format!(
                "WanVsr::keyframe_cached noise spatial size ({lh}, {lw}) != upsampled/{WAN_LQ_UNSHUFFLE_FACTOR} ({}, {})",
                h_img / WAN_LQ_UNSHUFFLE_FACTOR,
                w_img / WAN_LQ_UNSHUFFLE_FACTOR
            )));
        }
        let [_, patch_h, patch_w] = self.config.patch_size;
        if !lh.is_multiple_of(patch_h) || !lw.is_multiple_of(patch_w) {
            return Err(Error::Config(format!(
                "WanVsr::keyframe_cached latent spatial size ({lh}, {lw}) must be divisible by patch_size ({patch_h}, {patch_w})"
            )));
        }
        let ph = lh / patch_h;
        let pw = lw / patch_w;
        let seq_len = ph
            .checked_mul(pw)
            .ok_or_else(|| Error::Config("WanVsr::keyframe_cached ph * pw overflow".into()))?;
        let dtype = upsampled.dtype();
        let dim = self.config.dim;

        let geom_key = WanKeyframeGeomKey {
            batch,
            ph,
            pw,
            dtype,
        };
        let prev_count = cache
            .state
            .as_ref()
            .filter(|st| st.key == geom_key)
            .map_or(0, |st| st.prev_frame_ids.len());
        let num_slots = prev_count + 1;
        cache.ensure_state(ctx, &self.config, geom_key, num_slots)?;

        // Check whether static prompt KV matches `(batch, dtype)`.
        let has_static_prompt = cache.static_prompt.as_ref().is_some_and(|c| {
            c.batch == batch && c.dtype == dtype && c.cross_kv.len() == self.config.num_layers
        });

        // 1. Pinned embedders + patch_embedding + lq_proj -> fixed-VA `state.x` inside a bounded
        //    scratch scope so the scratch cursor entering `for_each_with_geometry` is invariant.
        let (temb, projected, text_b_opt) = self.shared.with_pinned(ctx, |shared| {
            ctx.scope(|s| {
                let (temb, projected, text_b_opt) = if has_static_prompt {
                    let cached = cache.static_prompt.as_ref().expect("checked");
                    (cached.temb.clone(), cached.projected.clone(), None)
                } else {
                    let prompt_cast = nn::to_dtype(s, shared.prompt_embeds.as_tensor(), dtype)?;
                    let (temb_s, proj_s, text_1) = shared.condition_embedder.forward(
                        s,
                        &prompt_cast,
                        self.config.fixed_timestep,
                    )?;
                    let text_b = if batch == 1 {
                        text_1
                    } else {
                        let reps: Vec<&Tensor> = vec![&text_1; batch];
                        nn::cat(s, &reps, 0)?
                    };
                    (
                        persist_tensor(s, &temb_s)?,
                        persist_tensor(s, &proj_s)?,
                        Some(persist_tensor(s, &text_b)?),
                    )
                };

                let noise_cast = nn::to_dtype(s, noise, dtype)?;
                let noise_5d =
                    nn::contiguous(s, &noise_cast)?.view([batch, c_noise, 1, lh, lw])?;
                let patched = shared.patch_embedding.forward(s, &noise_5d)?;
                let patched_tokens = nn::contiguous(
                    s,
                    &patched.view([batch, dim, seq_len])?.transpose(1, 2)?,
                )?;

                let (lq_tokens, lq_ph, lq_pw) = shared.lq_proj.forward(s, upsampled)?;
                if lq_ph != ph || lq_pw != pw {
                    return Err(Error::Config(format!(
                        "WanVsr::keyframe_cached lq_proj grid ({lq_ph}, {lq_pw}) != patch grid ({ph}, {pw})"
                    )));
                }
                let st = cache.state.as_mut().expect("WanKeyframeState ensured");
                nn::copy_into(s, &patched_tokens, &mut st.x)?;
                nn::add_in_place(s, &mut st.x, &lq_tokens)?;
                Ok((temb, projected, text_b_opt))
            })
        })?;

        // 2. Update fixed-VA `q_rope` and `k_rope` tables in-place for current temporal positions
        //    inside a bounded scratch scope (zero VA changes!).
        {
            let st = cache.state.as_mut().expect("WanKeyframeState ensured");
            let f = st.count;
            let origin =
                f.saturating_sub(self.config.temporal_rope_training_frames.saturating_sub(1));
            let q_rel = f.checked_sub(origin).ok_or_else(|| {
                Error::Config(format!(
                    "WanVsr::keyframe_cached temporal RoPE underflow: frame={f} < origin={origin}"
                ))
            })?;
            let mut k_frames: Vec<usize> = Vec::with_capacity(num_slots);
            for &prev_f in &st.prev_frame_ids {
                let rel = prev_f.checked_sub(origin).ok_or_else(|| {
                    Error::Config(format!(
                        "WanVsr::keyframe_cached temporal RoPE underflow: prev={prev_f} < origin={origin}"
                    ))
                })?;
                k_frames.push(rel);
            }
            k_frames.push(q_rel);
            ctx.scope(|s| {
                let qr_tmp = build_wan_rope_table(s, self.config.rope_spans, ph, pw, &[q_rel])?;
                let kr_tmp = build_wan_rope_table(s, self.config.rope_spans, ph, pw, &k_frames)?;
                st.q_rope.copy_from(s, &qr_tmp)?;
                st.k_ropes
                    .get_mut(&num_slots)
                    .expect("k_rope ensured")
                    .copy_from(s, &kr_tmp)
            })?;
        }

        let eff_window = [
            self.config.window_size[0].min(ph),
            self.config.window_size[1].min(pw),
        ];
        let heads = self.config.num_heads;
        let head_dim = self.config.head_dim;
        let cross_attn = Attention::new(heads, head_dim);

        // 3. Streamed transformer blocks:
        //    - When `static_prompt` is not yet populated (very first keyframe for this `(batch, dtype)`),
        //      run eagerly once while caching `static_prompt.cross_kv` and populating `cur_slot`.
        //    - Otherwise (all subsequent keyframes and warm requests), execute through `StepGraph`
        //      over 100% fixed-VA persistent tensors (`x`, `projected`, `cross_kv`, `prev_slots`,
        //      `cur_slot`, `q_rope`, `k_rope`).
        if let Some(ref text_b) = text_b_opt {
            let st = cache.state.as_mut().expect("WanKeyframeState ensured");
            // Invalidate any stale graphs since `static_prompt` VAs are being freshly allocated.
            for g in st.graphs.values_mut() {
                g.invalidate_all();
            }
            let mut made_cross_kv: Vec<(Tensor, Tensor)> =
                Vec::with_capacity(self.config.num_layers);
            let state_x = &mut st.x;
            let prev_slots = &st.prev_slots;
            let cur_slot = &mut st.cur_slot;
            let q_rope = &st.q_rope;
            let k_rope = st.k_ropes.get(&num_slots).expect("k_rope ensured");

            self.blocks.for_each(ctx, None, |s, block_idx, block| {
                s.scope(|bs| {
                    let mut mod6 = bs.alloc([1, 6, dim], dtype)?;
                    nn::copy_into(bs, &projected, &mut mod6)?;
                    let table = nn::to_dtype(bs, block.scale_shift_table.as_tensor(), dtype)?;
                    nn::add_in_place(bs, &mut mod6, &table)?;
                    let chunks = mod6.chunk(6, 1)?;
                    let mod_vec = |idx: usize| -> Result<Tensor> {
                        if chunks[idx].is_contiguous() {
                            chunks[idx].view([1, dim])
                        } else {
                            nn::contiguous(bs, &chunks[idx])?.view([1, dim])
                        }
                    };
                    let shift = mod_vec(0)?;
                    let scale = mod_vec(1)?;
                    let gate = mod_vec(2)?;
                    let c_shift = mod_vec(3)?;
                    let c_scale = mod_vec(4)?;
                    let c_gate = mod_vec(5)?;

                    let h1 = block.norm1.forward_adaln(bs, state_x, &shift, &scale)?;
                    let (mut q, k_cur, v_cur) = block.attn1.qkv(bs, &h1)?;
                    nn::copy_into(bs, &k_cur, &mut cur_slot[block_idx].0)?;
                    nn::copy_into(bs, &v_cur, &mut cur_slot[block_idx].1)?;

                    let mut k_parts: Vec<&Tensor> = Vec::with_capacity(num_slots);
                    let mut v_parts: Vec<&Tensor> = Vec::with_capacity(num_slots);
                    for slot in prev_slots.iter().take(prev_count) {
                        k_parts.push(&slot[block_idx].0);
                        v_parts.push(&slot[block_idx].1);
                    }
                    k_parts.push(&k_cur);
                    v_parts.push(&v_cur);
                    let mut k_all = if k_parts.len() == 1 {
                        nn::contiguous(bs, k_parts[0])?
                    } else {
                        nn::cat(bs, &k_parts, 1)?
                    };
                    let v_all = if v_parts.len() == 1 {
                        nn::contiguous(bs, v_parts[0])?
                    } else {
                        nn::cat(bs, &v_parts, 1)?
                    };

                    q_rope.apply_in_place(bs, &mut q, None)?;
                    k_rope.apply_in_place(bs, &mut k_all, None)?;

                    let y_self = window_attention(bs, &q, &k_all, &v_all, ph, pw, eff_window)?;
                    let attn1_out = block.attn1.out_proj(bs, &y_self)?;
                    nn::gate_residual_in_place(bs, state_x, &attn1_out, Some(&gate))?;

                    let h2 = block.norm2.forward(bs, state_x)?;
                    let q_cross = block.attn2.query(bs, &h2)?;
                    let (ck, cv) = block.attn2.keys_values(bs, text_b)?;
                    let pk = persist_tensor(bs, &ck)?;
                    let pv = persist_tensor(bs, &cv)?;
                    made_cross_kv.push((pk.clone(), pv.clone()));
                    let y_cross = cross_attn.forward(
                        bs,
                        &q_cross,
                        &pk,
                        &pv,
                        AttnSpec::new().with_ulysses(UlyssesMode::Disabled),
                    )?;
                    let attn2_out = block.attn2.out_proj(bs, &y_cross)?;
                    nn::add_in_place(bs, state_x, &attn2_out)?;

                    let ff = block.ffn_proj.forward_with_prologue(
                        bs,
                        state_x,
                        LinearPrologue::AdaLnLayerNorm {
                            shift: &c_shift,
                            scale: &c_scale,
                            eps: block.norm3.eps,
                        },
                    )?;
                    let ff = block
                        .ffn_out
                        .forward_with_prologue(bs, &ff, LinearPrologue::GeluTanh)?;
                    nn::gate_residual_in_place(bs, state_x, &ff, Some(&c_gate))?;
                    Ok(())
                })
            })?;

            cache.static_prompt = Some(StaticPromptKvCache {
                batch,
                dtype,
                temb: temb.clone(),
                projected: projected.clone(),
                cross_kv: made_cross_kv,
            });
        } else {
            let static_prompt = cache
                .static_prompt
                .as_ref()
                .expect("static_prompt present in graph path");
            let st = cache.state.as_mut().expect("WanKeyframeState ensured");
            let cross_kv = &static_prompt.cross_kv;
            let proj_ref = &static_prompt.projected;
            let arena_id = ctx.scratch().arena_id();
            let geom = geometry_hash(&[
                (arena_id & 0xffff_ffff) as usize,
                (arena_id >> 32) as usize,
                ctx.scratch().capacity_bytes(),
                ctx.scratch().cursor(),
                batch,
                ph,
                pw,
                num_slots,
                dim,
                self.config.num_layers,
            ]);

            let state_x = &mut st.x;
            let prev_slots = &st.prev_slots;
            let cur_slot = &mut st.cur_slot;
            let q_rope = &st.q_rope;
            let k_rope = st.k_ropes.get(&num_slots).expect("k_rope ensured");
            let graph = st.graphs.get_mut(&num_slots).expect("graph ensured");

            self.blocks
                .for_each_with_geometry(ctx, geom, Some(graph), |s, block_idx, block| {
                    s.scope(|bs| {
                        let mut mod6 = bs.alloc([1, 6, dim], dtype)?;
                        nn::copy_into(bs, proj_ref, &mut mod6)?;
                        let table = nn::to_dtype(bs, block.scale_shift_table.as_tensor(), dtype)?;
                        nn::add_in_place(bs, &mut mod6, &table)?;
                        let chunks = mod6.chunk(6, 1)?;
                        let mod_vec = |idx: usize| -> Result<Tensor> {
                            if chunks[idx].is_contiguous() {
                                chunks[idx].view([1, dim])
                            } else {
                                nn::contiguous(bs, &chunks[idx])?.view([1, dim])
                            }
                        };
                        let shift = mod_vec(0)?;
                        let scale = mod_vec(1)?;
                        let gate = mod_vec(2)?;
                        let c_shift = mod_vec(3)?;
                        let c_scale = mod_vec(4)?;
                        let c_gate = mod_vec(5)?;

                        let h1 = block.norm1.forward_adaln(bs, state_x, &shift, &scale)?;
                        let (mut q, k_cur, v_cur) = block.attn1.qkv(bs, &h1)?;
                        nn::copy_into(bs, &k_cur, &mut cur_slot[block_idx].0)?;
                        nn::copy_into(bs, &v_cur, &mut cur_slot[block_idx].1)?;

                        let mut k_parts: Vec<&Tensor> = Vec::with_capacity(num_slots);
                        let mut v_parts: Vec<&Tensor> = Vec::with_capacity(num_slots);
                        for slot in prev_slots.iter().take(prev_count) {
                            k_parts.push(&slot[block_idx].0);
                            v_parts.push(&slot[block_idx].1);
                        }
                        k_parts.push(&k_cur);
                        v_parts.push(&v_cur);
                        let mut k_all = if k_parts.len() == 1 {
                            nn::contiguous(bs, k_parts[0])?
                        } else {
                            nn::cat(bs, &k_parts, 1)?
                        };
                        let v_all = if v_parts.len() == 1 {
                            nn::contiguous(bs, v_parts[0])?
                        } else {
                            nn::cat(bs, &v_parts, 1)?
                        };

                        q_rope.apply_in_place(bs, &mut q, None)?;
                        k_rope.apply_in_place(bs, &mut k_all, None)?;

                        let y_self = window_attention(bs, &q, &k_all, &v_all, ph, pw, eff_window)?;
                        let attn1_out = block.attn1.out_proj(bs, &y_self)?;
                        nn::gate_residual_in_place(bs, state_x, &attn1_out, Some(&gate))?;

                        let h2 = block.norm2.forward(bs, state_x)?;
                        let q_cross = block.attn2.query(bs, &h2)?;
                        let (ref ck, ref cv) = cross_kv[block_idx];
                        let y_cross = cross_attn.forward(
                            bs,
                            &q_cross,
                            ck,
                            cv,
                            AttnSpec::new().with_ulysses(UlyssesMode::Disabled),
                        )?;
                        let attn2_out = block.attn2.out_proj(bs, &y_cross)?;
                        nn::add_in_place(bs, state_x, &attn2_out)?;

                        let ff = block.ffn_proj.forward_with_prologue(
                            bs,
                            state_x,
                            LinearPrologue::AdaLnLayerNorm {
                                shift: &c_shift,
                                scale: &c_scale,
                                eps: block.norm3.eps,
                            },
                        )?;
                        let ff = block
                            .ffn_out
                            .forward_with_prologue(bs, &ff, LinearPrologue::GeluTanh)?;
                        nn::gate_residual_in_place(bs, state_x, &ff, Some(&c_gate))?;
                        Ok(())
                    })
                })?;
        }

        // 4. Advance ring buffer (async D2D copy of `cur_slot` -> next `prev_slots` entry).
        cache.advance_ring(ctx, &self.config, seq_len)?;

        // 5. Final output modulation, unpatchify, and one-step denoising (noise - velocity).
        let out_channels = self.config.out_channels;
        let state_x = &cache.state.as_ref().expect("WanKeyframeState present").x;
        self.shared.with_pinned(ctx, |shared| {
            ctx.scoped_out([batch, out_channels, lh, lw], dtype, |s, out| {
                let mut out_mod = nn::cat(s, &[&temb, &temb], 1)?;
                let table = nn::to_dtype(s, shared.scale_shift_table.as_tensor(), dtype)?;
                nn::add_in_place(s, &mut out_mod, &table)?;
                let chunks = out_mod.chunk(2, 1)?;
                let shift = nn::contiguous(s, &chunks[0])?.view([1, dim])?;
                let scale = nn::contiguous(s, &chunks[1])?.view([1, dim])?;

                let h_out = shared.norm_out.forward_adaln(s, state_x, &shift, &scale)?;
                let proj = shared.proj_out.forward(s, &h_out)?;
                let unpatched = proj
                    .view([batch, ph, pw, patch_h, patch_w, out_channels])?
                    .permute(&[0, 5, 1, 3, 2, 4])?;
                let velocity =
                    nn::contiguous(s, &unpatched)?.view([batch, out_channels, lh, lw])?;

                let noise_cast = nn::to_dtype(s, noise, dtype)?;
                nn::copy_into(s, &nn::contiguous(s, &noise_cast)?, out)?;
                nn::euler_step_in_place(s, out, &velocity, -1.0)
            })
            .map(|t| t.with_layout(Layout::Nchw))
        })
    }
}
