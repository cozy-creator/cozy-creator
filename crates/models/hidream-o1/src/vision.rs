//! Qwen3-VL ViT vision tower (`model.visual.*`) with 2D RoPE, 27 ViT blocks, 3 DeepStack
//! mergers (`layers 8, 16, 24`, post-shuffle `LayerNorm(4608)` + exact `gelu`), and final
//! `merger` (pre-shuffle `LayerNorm(1152)` + exact `gelu`).
//!
//! Stage-scoped [`strassen::v1::weights::PinnedModule`]: only pinned (and on live CUDA,
//! lazily loaded) when a request supplies reference images; never touched on T2I.

use strassen::ctx::StepCtx;
use strassen::nn::{
    AttnSpec, Attention, LayerNorm, Linear, RopeLayout, RopeTable, UlyssesMode, add_in_place, cat,
    contiguous, gelu, gelu_tanh,
};
use strassen::scheduler::f32_to_bf16_bits;
use strassen::tensor::Tensor;
use strassen::weights::{WeightLoader, WeightTensor};
use strassen::{Error, Result};
use strassen_media::image::RgbImage;

use crate::config::HiDreamO1VisionConfig;

/// Preprocessed vision-tower patch batch for one or more condition images.
#[derive(Debug, Clone)]
pub struct VisionInputs {
    /// Flattened patch vectors `[N_total, C * T_p * P * P]` in `[-1, 1]` FP32, arranged in
    /// Qwen3-VL spatial merge order (`(grid_t, h/m, w/m, m, m, C, T_p, P, P)`).
    pub pixel_values: Vec<f32>,
    /// Per-image pre-merge patch grids `(grid_t, grid_h, grid_w)`.
    pub grid_thw: Vec<(usize, usize, usize)>,
    /// Per-image post-merge grids `(grid_t, grid_h / merge, grid_w / merge)` for `build_sequence`.
    pub merged_grids: Vec<(usize, usize, usize)>,
    /// Total number of pre-merge patch tokens (`sum(t * h * w)`).
    pub total_patches: usize,
}

/// Output of [`Qwen3VlVision::forward`]: final merged tokens (`pooler_output`) and per-DeepStack
/// intermediate merged features (`deepstack_features`, injected after decoder layers `0, 1, 2`).
#[derive(Debug)]
pub struct VisionOutputs {
    /// `[N_merged, out_hidden_size]` BF16 visual tokens replacing `<|image_pad|>` in prefix.
    pub pooler_output: Tensor,
    /// `Vec<[N_merged, out_hidden_size]>` BF16 DeepStack features (3 entries canonically).
    pub deepstack_features: Vec<Tensor>,
}

/// Preprocess condition RGB images into Qwen3-VL patch vectors (`Qwen2VLImageProcessor`).
///
/// Each image's `(width, height)` must be positive multiples of `patch_size * spatial_merge_size`
/// (`32` canonically). Single images are duplicated across `temporal_patch_size` (`2`) frames.
pub fn preprocess_condition_images(
    images: &[RgbImage],
    cfg: &HiDreamO1VisionConfig,
) -> Result<VisionInputs> {
    let p = cfg.patch_size;
    let t_p = cfg.temporal_patch_size;
    let m = cfg.spatial_merge_size;
    let step = p * m;
    let patch_dim = cfg.patch_in_features();

    let mut pixel_values = Vec::new();
    let mut grid_thw = Vec::with_capacity(images.len());
    let mut merged_grids = Vec::with_capacity(images.len());
    let mut total_patches = 0usize;

    for (idx, img) in images.iter().enumerate() {
        if img.width == 0
            || img.height == 0
            || !img.width.is_multiple_of(step)
            || !img.height.is_multiple_of(step)
        {
            return Err(Error::Config(format!(
                "condition image #{idx} ({}x{}) must be non-zero multiples of {step}",
                img.width, img.height
            )));
        }
        let grid_t = 1usize;
        let grid_h = img.height / p;
        let grid_w = img.width / p;
        let hm = grid_h / m;
        let wm = grid_w / m;
        let n_img = grid_t * grid_h * grid_w;
        pixel_values.reserve(n_img * patch_dim);

        // Emit in exact HF Qwen3-VL order:
        // (grid_t, hm, wm, mh, mw, C, T_p, ph, pw).
        for bh in 0..hm {
            for bw in 0..wm {
                for mh in 0..m {
                    for mw in 0..m {
                        let py0 = (bh * m + mh) * p;
                        let px0 = (bw * m + mw) * p;
                        for c in 0..cfg.in_channels {
                            for _ti in 0..t_p {
                                for dy in 0..p {
                                    let y = py0 + dy;
                                    for dx in 0..p {
                                        let x = px0 + dx;
                                        let byte = img.data[(y * img.width + x) * 3 + c];
                                        pixel_values.push((f32::from(byte) / 255.0 - 0.5) / 0.5);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        grid_thw.push((grid_t, grid_h, grid_w));
        merged_grids.push((grid_t, hm, wm));
        total_patches += n_img;
    }

    Ok(VisionInputs {
        pixel_values,
        grid_thw,
        merged_grids,
        total_patches,
    })
}

/// Bilinearly interpolate `[side * side, D]` learned vision positional embeddings into exact
/// Qwen3-VL merge-ordered `[N_total, D]` FP32 vectors (`fast_pos_embed_interpolate`).
pub fn fast_pos_embed_interpolate(
    pos_embed: &[f32],
    num_grid_per_side: usize,
    hidden_size: usize,
    merge_size: usize,
    grid_thw: &[(usize, usize, usize)],
) -> Result<Vec<f32>> {
    let expected = num_grid_per_side * num_grid_per_side * hidden_size;
    if pos_embed.len() != expected {
        return Err(Error::Config(format!(
            "fast_pos_embed_interpolate: pos_embed len {} != expected {expected}",
            pos_embed.len()
        )));
    }
    let total_patches: usize = grid_thw.iter().map(|&(t, h, w)| t * h * w).sum();
    let mut out = vec![0.0_f32; total_patches * hidden_size];
    let mut dst_tok = 0usize;
    let max_idx = num_grid_per_side.saturating_sub(1);

    let linspace = |n: usize| -> Vec<f64> {
        if n <= 1 {
            vec![0.0; n]
        } else {
            let step = (max_idx as f64) / ((n - 1) as f64);
            (0..n).map(|i| (i as f64) * step).collect()
        }
    };

    for &(t, h, w) in grid_thw {
        if !h.is_multiple_of(merge_size) || !w.is_multiple_of(merge_size) {
            return Err(Error::Config(format!(
                "fast_pos_embed_interpolate: grid ({h}, {w}) not divisible by merge_size {merge_size}"
            )));
        }
        let h_idxs = linspace(h);
        let w_idxs = linspace(w);
        let hm = h / merge_size;
        let wm = w / merge_size;

        // First compute interpolated grid in (h, w, D), then emit in merge order for each t.
        let mut grid_emb = vec![0.0_f32; h * w * hidden_size];
        for (r, &h_idx) in h_idxs.iter().enumerate().take(h) {
            let hf = h_idx.floor() as usize;
            let hc = (hf + 1).min(max_idx);
            let dh = (h_idx - (hf as f64)) as f32;
            let one_m_dh = 1.0 - dh;
            for (c, &w_idx) in w_idxs.iter().enumerate().take(w) {
                let wf = w_idx.floor() as usize;
                let wc = (wf + 1).min(max_idx);
                let dw = (w_idx - (wf as f64)) as f32;
                let one_m_dw = 1.0 - dw;

                let w00 = one_m_dh * one_m_dw;
                let w01 = one_m_dh * dw;
                let w10 = dh * one_m_dw;
                let w11 = dh * dw;

                let p00 = (hf * num_grid_per_side + wf) * hidden_size;
                let p01 = (hf * num_grid_per_side + wc) * hidden_size;
                let p10 = (hc * num_grid_per_side + wf) * hidden_size;
                let p11 = (hc * num_grid_per_side + wc) * hidden_size;
                let dst = (r * w + c) * hidden_size;
                for d in 0..hidden_size {
                    grid_emb[dst + d] = w00 * pos_embed[p00 + d]
                        + w01 * pos_embed[p01 + d]
                        + w10 * pos_embed[p10 + d]
                        + w11 * pos_embed[p11 + d];
                }
            }
        }

        for _ti in 0..t {
            for bh in 0..hm {
                for bw in 0..wm {
                    for mh in 0..merge_size {
                        for mw in 0..merge_size {
                            let r = bh * merge_size + mh;
                            let c = bw * merge_size + mw;
                            let src = (r * w + c) * hidden_size;
                            let dst = dst_tok * hidden_size;
                            out[dst..dst + hidden_size]
                                .copy_from_slice(&grid_emb[src..src + hidden_size]);
                            dst_tok += 1;
                        }
                    }
                }
            }
        }
    }

    Ok(out)
}

/// Build 2D vision RoPE `(cos, sin)` FP32 tables of shape `[N_total, head_dim / 2]` for
/// `RopeLayout::SplitHalf` (`Qwen3VLVisionModel.rot_pos_emb`).
pub fn build_vision_2d_rope_cos_sin(
    cfg: &HiDreamO1VisionConfig,
    grid_thw: &[(usize, usize, usize)],
) -> (Vec<f32>, Vec<f32>) {
    let head_dim = cfg.head_dim();
    let half = head_dim / 2; // 36 canonically (18 row + 18 col)
    let axis_freqs = half / 2; // 18
    let inv: Vec<f64> = (0..axis_freqs)
        .map(|i| 1.0 / cfg.rope_theta.powf((2 * i) as f64 / (half as f64)))
        .collect();

    let total_patches: usize = grid_thw.iter().map(|&(t, h, w)| t * h * w).sum();
    let mut cos_out = Vec::with_capacity(total_patches * half);
    let mut sin_out = Vec::with_capacity(total_patches * half);
    let m = cfg.spatial_merge_size;

    for &(t, h, w) in grid_thw {
        let hm = h / m;
        let wm = w / m;
        for _ti in 0..t {
            for bh in 0..hm {
                for bw in 0..wm {
                    for mh in 0..m {
                        for mw in 0..m {
                            let row = (bh * m + mh) as f64;
                            let col = (bw * m + mw) as f64;
                            for &f in &inv {
                                let a = row * f;
                                cos_out.push(a.cos() as f32);
                                sin_out.push(a.sin() as f32);
                            }
                            for &f in &inv {
                                let a = col * f;
                                cos_out.push(a.cos() as f32);
                                sin_out.push(a.sin() as f32);
                            }
                        }
                    }
                }
            }
        }
    }
    (cos_out, sin_out)
}

/// One Qwen3-VL ViT block (`model.visual.blocks.{i}.*`, 12 tensors).
#[derive(Debug, Clone)]
pub struct Qwen3VlVisionBlock {
    pub norm1: LayerNorm,
    pub norm2: LayerNorm,
    pub qkv: Linear,
    pub proj: Linear,
    pub fc1: Linear,
    pub fc2: Linear,
    pub attn: Attention,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub head_dim: usize,
}

impl Qwen3VlVisionBlock {
    fn load(cfg: &HiDreamO1VisionConfig, g: &WeightLoader) -> Result<Self> {
        let d = cfg.hidden_size;
        let ff = cfg.intermediate_size;
        let eps = cfg.layer_norm_eps;
        let attn_g = g.pp("attn");
        let mlp_g = g.pp("mlp");
        Ok(Self {
            norm1: g.layer_norm("norm1", d, eps, true)?,
            norm2: g.layer_norm("norm2", d, eps, true)?,
            qkv: attn_g.linear_bias_no_quant("qkv", d, 3 * d)?,
            proj: attn_g.linear_bias_no_quant("proj", d, d)?,
            fc1: mlp_g.linear_bias_no_quant("linear_fc1", d, ff)?,
            fc2: mlp_g.linear_bias_no_quant("linear_fc2", ff, d)?,
            attn: Attention::new(cfg.num_heads, cfg.head_dim()),
            hidden_size: d,
            num_heads: cfg.num_heads,
            head_dim: cfg.head_dim(),
        })
    }

    fn forward(
        &self,
        ctx: &StepCtx,
        x: &mut Tensor,
        rope: &RopeTable,
        img_spans: &[(usize, usize)],
    ) -> Result<()> {
        let total = x.dim(0)?;
        let d = self.hidden_size;
        ctx.scope(|s| {
            let n1 = self.norm1.forward(s, x)?;
            let qkv = self.qkv.forward(s, &n1)?;
            // HF `qkv(x).reshape(N, 3, H, D_h).permute(1, 0, 2, 3)`:
            // for each token `n`, `[q(D), k(D), v(D)]`.
            let mut q = contiguous(s, &qkv.narrow(1, 0, d)?)?
                .view([1, total, self.num_heads, self.head_dim])?;
            let mut k = contiguous(s, &qkv.narrow(1, d, d)?)?
                .view([1, total, self.num_heads, self.head_dim])?;
            let v = contiguous(s, &qkv.narrow(1, 2 * d, d)?)?
                .view([1, total, self.num_heads, self.head_dim])?;

            rope.apply_qk_in_place(s, &mut q, &mut k, None, None)?;

            let attn_out = if img_spans.len() == 1 {
                self.attn.forward(
                    s,
                    &q,
                    &k,
                    &v,
                    AttnSpec::new()
                        .with_ulysses(UlyssesMode::Disabled)
                        .with_exact_layer(true),
                )?
            } else {
                let mut outs = Vec::with_capacity(img_spans.len());
                for &(start, len) in img_spans {
                    let qs = contiguous(s, &q.narrow(1, start, len)?)?;
                    let ks = contiguous(s, &k.narrow(1, start, len)?)?;
                    let vs = contiguous(s, &v.narrow(1, start, len)?)?;
                    outs.push(self.attn.forward(
                        s,
                        &qs,
                        &ks,
                        &vs,
                        AttnSpec::new()
                            .with_ulysses(UlyssesMode::Disabled)
                            .with_exact_layer(true),
                    )?);
                }
                let refs: Vec<&Tensor> = outs.iter().collect();
                cat(s, &refs, 1)?
            };

            let attn_flat = attn_out.view([total, d])?;
            let proj_out = self.proj.forward(s, &attn_flat)?;
            add_in_place(s, x, &proj_out)?;

            let n2 = self.norm2.forward(s, x)?;
            let h1 = self.fc1.forward(s, &n2)?;
            let act = gelu_tanh(s, &h1)?;
            let mlp_out = self.fc2.forward(s, &act)?;
            add_in_place(s, x, &mlp_out)
        })
    }
}

/// Qwen3-VL spatial patch merger (`model.visual.merger` or `deepstack_merger_list.{0..2}`).
#[derive(Debug, Clone)]
pub struct Qwen3VlPatchMerger {
    pub use_postshuffle_norm: bool,
    pub norm: LayerNorm,
    pub fc1: Linear,
    pub fc2: Linear,
    pub merged_dim: usize,
}

impl Qwen3VlPatchMerger {
    fn load(
        cfg: &HiDreamO1VisionConfig,
        g: &WeightLoader,
        use_postshuffle_norm: bool,
    ) -> Result<Self> {
        let merged = cfg.merged_hidden_size();
        let norm_dim = if use_postshuffle_norm {
            merged
        } else {
            cfg.hidden_size
        };
        Ok(Self {
            use_postshuffle_norm,
            norm: g.layer_norm("norm", norm_dim, cfg.layer_norm_eps, true)?,
            fc1: g.linear_bias_no_quant("linear_fc1", merged, merged)?,
            fc2: g.linear_bias_no_quant("linear_fc2", merged, cfg.out_hidden_size)?,
            merged_dim: merged,
        })
    }

    /// Merge `[N, D_v]` into `[N / merge^2, out_hidden_size]` using exact `nn::gelu`.
    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let n = x.dim(0)?;
        let d_v = x.dim(1)?;
        let merge_sq = self.merged_dim / d_v;
        if !n.is_multiple_of(merge_sq) {
            return Err(Error::Config(format!(
                "Qwen3VlPatchMerger: token count {n} not divisible by merge^2 ({merge_sq})"
            )));
        }
        let n_merged = n / merge_sq;
        let out_dim = self.fc2.out_features;
        ctx.scoped_out([n_merged, out_dim], x.dtype(), |s, out| {
            let h = if self.use_postshuffle_norm {
                let reshaped = x.view([n_merged, self.merged_dim])?;
                self.norm.forward(s, &reshaped)?
            } else {
                let normed = self.norm.forward(s, x)?;
                normed.view([n_merged, self.merged_dim])?
            };
            let h1 = self.fc1.forward(s, &h)?;
            let act = gelu(s, &h1)?;
            self.fc2.forward_into(s, &act, out)
        })
    }
}

/// Complete Qwen3-VL ViT vision tower (`model.visual.*`, 351 tensors canonically).
#[derive(Debug, Clone)]
pub struct Qwen3VlVision {
    pub config: HiDreamO1VisionConfig,
    /// `Conv3d(3 -> 1152, kernel=(2,16,16), stride=(2,16,16))` reshaped as `Linear(1536 -> 1152)`
    /// while preserving its exact 5D `[1152, 3, 2, 16, 16]` checkpoint shape in the manifest.
    pub patch_embed: Linear,
    pub pos_embed: WeightTensor,
    pub blocks: Vec<Qwen3VlVisionBlock>,
    pub merger: Qwen3VlPatchMerger,
    pub deepstack_mergers: Vec<Qwen3VlPatchMerger>,
}

impl Qwen3VlVision {
    /// Load all 351 `model.visual.*` tensors inside an active `WeightLoader` group.
    pub fn load(cfg: &HiDreamO1VisionConfig, g: &WeightLoader) -> Result<Self> {
        let vis = g.pp("model.visual");
        let pe_g = vis.pp("patch_embed");
        let pe_weight = pe_g.tensor(
            "proj.weight",
            [
                cfg.hidden_size,
                cfg.in_channels,
                cfg.temporal_patch_size,
                cfg.patch_size,
                cfg.patch_size,
            ],
        )?;
        let pe_bias = pe_g.tensor("proj.bias", [cfg.hidden_size])?;
        let patch_embed = Linear {
            weight: pe_weight,
            bias: Some(pe_bias),
            in_features: cfg.patch_in_features(),
            out_features: cfg.hidden_size,
            quantizable: false,
            lora_target: "model.visual.patch_embed.proj".to_owned(),
        };

        let pos_embed = vis.tensor(
            "pos_embed.weight",
            [cfg.num_position_embeddings, cfg.hidden_size],
        )?;

        let mut blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            blocks.push(Qwen3VlVisionBlock::load(cfg, &vis.pp(format!("blocks.{i}")))?);
        }

        let merger = Qwen3VlPatchMerger::load(cfg, &vis.pp("merger"), false)?;

        let mut deepstack_mergers = Vec::with_capacity(cfg.deepstack_visual_indexes.len());
        for i in 0..cfg.deepstack_visual_indexes.len() {
            deepstack_mergers.push(Qwen3VlPatchMerger::load(
                cfg,
                &vis.pp(format!("deepstack_merger_list.{i}")),
                true,
            )?);
        }

        Ok(Self {
            config: cfg.clone(),
            patch_embed,
            pos_embed,
            blocks,
            merger,
            deepstack_mergers,
        })
    }

    /// Encode preprocessed condition image patches into persistent BF16 `pooler_output`
    /// and `deepstack_features` tensors. Must be called inside `visual.with_pinned(ctx, ...)`.
    pub fn forward(&self, ctx: &StepCtx, inputs: &VisionInputs) -> Result<VisionOutputs> {
        let n_total = inputs.total_patches;
        let patch_dim = self.config.patch_in_features();
        let d_v = self.config.hidden_size;
        let merge_sq = self.config.spatial_merge_size * self.config.spatial_merge_size;
        let n_merged = n_total / merge_sq;

        // Upload patch inputs as BF16 `[N_total, 1536]`.
        let pv_bf16: Vec<u8> = inputs
            .pixel_values
            .iter()
            .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
            .collect();
        let patches_t = ctx.from_host_bf16(&pv_bf16, [n_total, patch_dim])?;

        // Bilinearly interpolate `[48*48, 1152]` pos_embed -> `[N_total, 1152]` BF16.
        let pos_table_f32 = ctx.to_host_f32(self.pos_embed.as_tensor())?;
        let pos_interp_f32 = fast_pos_embed_interpolate(
            &pos_table_f32,
            self.config.num_grid_per_side(),
            d_v,
            self.config.spatial_merge_size,
            &inputs.grid_thw,
        )?;
        let pos_bf16: Vec<u8> = pos_interp_f32
            .iter()
            .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
            .collect();
        let pos_t = ctx.from_host_bf16(&pos_bf16, [n_total, d_v])?;

        // Build 2D vision RoPE table `[N_total, head_dim / 2]` FP32 (SplitHalf).
        let (cos_f32, sin_f32) = build_vision_2d_rope_cos_sin(&self.config, &inputs.grid_thw);
        let head_dim = self.config.head_dim();
        let rope = RopeTable::from_cos_sin(
            ctx.from_host_f32(&cos_f32, [n_total, head_dim / 2])?,
            ctx.from_host_f32(&sin_f32, [n_total, head_dim / 2])?,
            head_dim,
            RopeLayout::SplitHalf,
        )?;

        // Per-image contiguous token spans so multi-image batches never cross-attend.
        let mut img_spans = Vec::with_capacity(inputs.grid_thw.len());
        let mut cursor = 0usize;
        for &(t, h, w) in &inputs.grid_thw {
            let len = t * h * w;
            img_spans.push((cursor, len));
            cursor += len;
        }

        // Run patch_embed + pos_embed + 27 ViT blocks + DeepStack mergers + final merger.
        let mut x = self.patch_embed.forward(ctx, &patches_t)?;
        add_in_place(ctx, &mut x, &pos_t)?;

        let mut deepstack_features = Vec::with_capacity(self.deepstack_mergers.len());
        for (layer_idx, block) in self.blocks.iter().enumerate() {
            block.forward(ctx, &mut x, &rope, &img_spans)?;
            if let Some(ds_pos) = self
                .config
                .deepstack_visual_indexes
                .iter()
                .position(|&idx| idx == layer_idx)
            {
                let feat_scratch = self.deepstack_mergers[ds_pos].forward(ctx, &x)?;
                let mut feat_persist =
                    ctx.alloc_persistent([n_merged, self.config.out_hidden_size], feat_scratch.dtype())?;
                strassen::nn::copy_into(ctx, &feat_scratch, &mut feat_persist)?;
                deepstack_features.push(feat_persist);
            }
        }

        let pool_scratch = self.merger.forward(ctx, &x)?;
        let mut pooler_output =
            ctx.alloc_persistent([n_merged, self.config.out_hidden_size], pool_scratch.dtype())?;
        strassen::nn::copy_into(ctx, &pool_scratch, &mut pooler_output)?;

        Ok(VisionOutputs {
            pooler_output,
            deepstack_features,
        })
    }
}
