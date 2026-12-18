//! `SigLIP2-SO400M-NaFlex` vision encoder + `LightProjector` (`vision_aligner`) for
//! `Hunyuan-Image-3`.
//!
//! Strictly `#![forbid(unsafe_code)]`:
//! - 27 encoder layers, `hidden_size = 1152`, `num_heads = 16`, `head_dim = 72`, `gelu_tanh` MLP.
//! - Antialiased bilinear 2D positional embedding resize (`[16, 16] -> [h_p, w_p]` in FP32, matching
//!   PyTorch `F.interpolate(..., mode="bilinear", align_corners=False, antialias=True)`).
//! - Valid patches are strictly a contiguous prefix `0..h_p*w_p`, so attention narrows K/V to
//!   `0..valid_len` with zero 4D mask kernel (bit-identical to `-inf` padding mask).
//! - Stage-scoped `PinnedModule` loaded only when reference pictures are supplied.

use strassen::nn::{
    Attention, AttnSpec, LayerNorm, Linear, UlyssesMode, add_in_place, gelu, gelu_tanh,
};
use strassen::ctx::StepCtx;
use strassen::tensor::{DType, Tensor};
use strassen::weights::{PinnedModule, WeightLoader, WeightTensor};
use strassen::{Error, Result};

use crate::config::{LightProjectorConfig, Siglip2Config};

/// Preprocessed SigLIP2 NaFlex patch tensor ready for [`Siglip2VisionTower::forward`].
#[derive(Debug, Clone)]
pub struct Siglip2PreprocessedImage {
    /// Flattened patches of shape `[max_num_patches, 3 * patch_size * patch_size]` in FP32,
    /// normalized to `[-1, 1]` with padding rows `valid_len..max_num_patches` set to `0.0`.
    pub pixel_values: Vec<f32>,
    /// Number of valid vertical patches (`h_p`).
    pub token_height: usize,
    /// Number of valid horizontal patches (`w_p`).
    pub token_width: usize,
    /// Total padded sequence length (`max_num_patches`, e.g. `256`).
    pub max_num_patches: usize,
    /// Original image width before resizing.
    pub orig_width: usize,
    /// Original image height before resizing.
    pub orig_height: usize,
}

impl Siglip2PreprocessedImage {
    #[inline]
    pub fn valid_len(&self) -> usize {
        self.token_height * self.token_width
    }
}

/// Compute the `(token_height, token_width)` patch grid for an image `(height, width)` under
/// `Siglip2ImageProcessorFast` NaFlex (`h_p * w_p <= max_num_patches`, preserving aspect ratio).
pub fn na_flex_patch_grid(
    orig_height: usize,
    orig_width: usize,
    patch_size: usize,
    max_num_patches: usize,
) -> (usize, usize) {
    let h = orig_height.max(1) as f64;
    let w = orig_width.max(1) as f64;
    let p = patch_size.max(1) as f64;
    let max_p = max_num_patches.max(1) as f64;

    // Binary search largest scale factor `s` such that floor(h*s/p) * floor(w*s/p) <= max_p.
    let mut lo = 0.0f64;
    let mut hi = (max_p.sqrt() * p / h.min(w)).max(1.0) * 2.0;
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        let hp = ((h * mid) / p).floor().max(1.0);
        let wp = ((w * mid) / p).floor().max(1.0);
        if hp * wp <= max_p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mut hp = ((h * lo) / p).floor().max(1.0) as usize;
    let mut wp = ((w * lo) / p).floor().max(1.0) as usize;
    while hp * wp > max_num_patches {
        if hp >= wp && hp > 1 {
            hp -= 1;
        } else if wp > 1 {
            wp -= 1;
        } else {
            break;
        }
    }
    (hp.max(1), wp.max(1))
}

/// Preprocess an RGB `u8` HWC image `(orig_height, orig_width)` into SigLIP2 NaFlex patches.
pub fn preprocess_siglip2_image(
    rgb: &[u8],
    orig_width: usize,
    orig_height: usize,
    cfg: &Siglip2Config,
) -> Result<Siglip2PreprocessedImage> {
    if rgb.len() != orig_width * orig_height * 3 {
        return Err(Error::Config(format!(
            "preprocess_siglip2_image: rgb len {} != {orig_width}*{orig_height}*3",
            rgb.len()
        )));
    }
    let (h_p, w_p) = na_flex_patch_grid(orig_height, orig_width, cfg.patch_size, cfg.max_num_patches);
    let target_h = h_p * cfg.patch_size;
    let target_w = w_p * cfg.patch_size;

    // Convert HWC u8 -> CHW f32 in [-1, 1] and resize via antialiased bilinear.
    let mut chw = vec![0.0f32; 3 * orig_height * orig_width];
    let hw_in = orig_height * orig_width;
    for y in 0..orig_height {
        for x in 0..orig_width {
            let idx = (y * orig_width + x) * 3;
            let pix = y * orig_width + x;
            chw[pix] = (f32::from(rgb[idx]) / 255.0 - 0.5) / 0.5;
            chw[hw_in + pix] = (f32::from(rgb[idx + 1]) / 255.0 - 0.5) / 0.5;
            chw[2 * hw_in + pix] = (f32::from(rgb[idx + 2]) / 255.0 - 0.5) / 0.5;
        }
    }
    let resized = resize_chw_bilinear_antialias(
        &chw,
        3,
        orig_height,
        orig_width,
        target_h,
        target_w,
    );

    // Patchify `[3, h_p*p, w_p*p]` -> `[max_num_patches, p*p*3]` in `[P, P, C]` order
    // (`[dy, dx, c]` per patch), matching HF `Siglip2ImageProcessorFast::convert_image_to_patches`.
    let p = cfg.patch_size;
    let patch_dim = cfg.patch_input_dim();
    let mut pixel_values = vec![0.0f32; cfg.max_num_patches * patch_dim];
    let hw_out = target_h * target_w;
    for py in 0..h_p {
        for px in 0..w_p {
            let patch_idx = py * w_p + px;
            let dst = &mut pixel_values[patch_idx * patch_dim..(patch_idx + 1) * patch_dim];
            let mut k = 0usize;
            for dy in 0..p {
                let y = py * p + dy;
                let row_base = y * target_w + px * p;
                for dx in 0..p {
                    let pix = row_base + dx;
                    for c in 0..3 {
                        dst[k] = resized[c * hw_out + pix];
                        k += 1;
                    }
                }
            }
        }
    }

    Ok(Siglip2PreprocessedImage {
        pixel_values,
        token_height: h_p,
        token_width: w_p,
        max_num_patches: cfg.max_num_patches,
        orig_width,
        orig_height,
    })
}

/// 1D filter tap weights for PyTorch `F.interpolate(..., mode="bilinear", align_corners=False, antialias=True)`.
fn bilinear_aa_1d_weights(in_size: usize, out_size: usize) -> Vec<(usize, Vec<f32>)> {
    let scale = (in_size as f64) / (out_size.max(1) as f64);
    let (invscale, support) = if scale >= 1.0 {
        (1.0 / scale, scale)
    } else {
        (1.0, 1.0)
    };
    let mut table = Vec::with_capacity(out_size);
    for i in 0..out_size {
        let center = (i as f64 + 0.5) * scale;
        let xmin = ((center - support + 0.5).floor() as isize).max(0) as usize;
        let xmax = ((center + support + 0.5).floor() as isize)
            .min(in_size as isize)
            .max(0) as usize;
        let mut ws = Vec::with_capacity(xmax.saturating_sub(xmin));
        let mut sum = 0.0f64;
        for j in xmin..xmax {
            let x = ((j as f64 + 0.5) - center) * invscale;
            let w = (1.0 - x.abs()).max(0.0);
            ws.push(w);
            sum += w;
        }
        let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        let ws_f32: Vec<f32> = ws.into_iter().map(|w| (w * inv_sum) as f32).collect();
        table.push((xmin, ws_f32));
    }
    table
}

/// Exact pure-Rust FP32 antialiased bilinear 2D resize on CHW data (`[C, H_in, W_in]` -> `[C, H_out, W_out]`),
/// matching PyTorch `F.interpolate(x, size=(out_h, out_w), mode="bilinear", align_corners=False, antialias=True)`.
pub fn resize_chw_bilinear_antialias(
    src: &[f32],
    channels: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
) -> Vec<f32> {
    debug_assert_eq!(src.len(), channels * in_h * in_w);
    if in_h == out_h && in_w == out_w {
        return src.to_vec();
    }
    let y_weights = bilinear_aa_1d_weights(in_h, out_h);
    let x_weights = bilinear_aa_1d_weights(in_w, out_w);

    // Horizontal pass: [C, in_h, out_w]
    let mut tmp = vec![0.0f32; channels * in_h * out_w];
    let in_plane = in_h * in_w;
    let tmp_plane = in_h * out_w;
    let out_plane = out_h * out_w;

    for c in 0..channels {
        let s_base = c * in_plane;
        let t_base = c * tmp_plane;
        for y in 0..in_h {
            let s_row = &src[s_base + y * in_w..s_base + (y + 1) * in_w];
            let t_row = &mut tmp[t_base + y * out_w..t_base + (y + 1) * out_w];
            for (ox, (xmin, ws)) in x_weights.iter().enumerate() {
                let mut acc = 0.0f32;
                for (k, &w) in ws.iter().enumerate() {
                    acc += s_row[xmin + k] * w;
                }
                t_row[ox] = acc;
            }
        }
    }

    // Vertical pass: [C, out_h, out_w]
    let mut out = vec![0.0f32; channels * out_h * out_w];
    for c in 0..channels {
        let t_base = c * tmp_plane;
        let o_base = c * out_plane;
        for (oy, (ymin, ws)) in y_weights.iter().enumerate() {
            let o_row = &mut out[o_base + oy * out_w..o_base + (oy + 1) * out_w];
            for (k, &w) in ws.iter().enumerate() {
                if w == 0.0 {
                    continue;
                }
                let t_row = &tmp[t_base + (ymin + k) * out_w..t_base + (ymin + k + 1) * out_w];
                for ox in 0..out_w {
                    o_row[ox] += t_row[ox] * w;
                }
            }
        }
    }

    out
}

/// Resize SigLIP2 positional embeddings `[src_h, src_w, D]` -> `[max_len, D]` with FP32
/// antialiased bilinear interpolation and padding filled with `resized[0]` (matching
/// `Siglip2VisionEmbeddings.resize_positional_embeddings`).
pub fn resize_siglip2_pos_embed(
    pos_embed_hwc: &[f32],
    src_h: usize,
    src_w: usize,
    embed_dim: usize,
    target_h: usize,
    target_w: usize,
    max_length: usize,
) -> Result<Vec<f32>> {
    if pos_embed_hwc.len() != src_h * src_w * embed_dim {
        return Err(Error::Config(format!(
            "resize_siglip2_pos_embed len {} != {src_h}*{src_w}*{embed_dim}",
            pos_embed_hwc.len()
        )));
    }
    let valid_len = target_h * target_w;
    if valid_len > max_length {
        return Err(Error::Config(format!(
            "resize_siglip2_pos_embed valid_len {valid_len} > max_length {max_length}"
        )));
    }

    // Transpose HWC -> CHW for 2D antialiased bilinear resize.
    let src_hw = src_h * src_w;
    let mut chw = vec![0.0f32; embed_dim * src_hw];
    for pos in 0..src_hw {
        let row = &pos_embed_hwc[pos * embed_dim..(pos + 1) * embed_dim];
        for c in 0..embed_dim {
            chw[c * src_hw + pos] = row[c];
        }
    }

    let resized_chw =
        resize_chw_bilinear_antialias(&chw, embed_dim, src_h, src_w, target_h, target_w);

    // Transpose CHW -> [max_length, embed_dim] and pad tail with token 0.
    let mut out = vec![0.0f32; max_length * embed_dim];
    for pos in 0..valid_len {
        let dst = &mut out[pos * embed_dim..(pos + 1) * embed_dim];
        for c in 0..embed_dim {
            dst[c] = resized_chw[c * valid_len + pos];
        }
    }
    if valid_len > 0 && valid_len < max_length {
        let first = out[..embed_dim].to_vec();
        for pos in valid_len..max_length {
            out[pos * embed_dim..(pos + 1) * embed_dim].copy_from_slice(&first);
        }
    }
    Ok(out)
}

/// One `SigLIP2` Transformer encoder layer (`layer_norm1`, `self_attn`, `layer_norm2`, `mlp`).
#[derive(Debug, Clone)]
pub struct Siglip2EncoderLayer {
    pub layer_norm1: LayerNorm,
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub out_proj: Linear,
    pub layer_norm2: LayerNorm,
    pub fc1: Linear,
    pub fc2: Linear,
    pub num_heads: usize,
    pub head_dim: usize,
}

impl Siglip2EncoderLayer {
    pub fn load(wl: &WeightLoader, cfg: &Siglip2Config) -> Result<Self> {
        let d = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let attn = wl.pp("self_attn");
        let mlp = wl.pp("mlp");
        Ok(Self {
            layer_norm1: wl.layer_norm("layer_norm1", d, cfg.layer_norm_eps, true)?,
            q_proj: attn.linear_bias_no_quant("q_proj", d, d)?,
            k_proj: attn.linear_bias_no_quant("k_proj", d, d)?,
            v_proj: attn.linear_bias_no_quant("v_proj", d, d)?,
            out_proj: attn.linear_bias_no_quant("out_proj", d, d)?,
            layer_norm2: wl.layer_norm("layer_norm2", d, cfg.layer_norm_eps, true)?,
            fc1: mlp.linear_bias_no_quant("fc1", d, inter)?,
            fc2: mlp.linear_bias_no_quant("fc2", inter, d)?,
            num_heads: cfg.num_attention_heads,
            head_dim: cfg.head_dim(),
        })
    }

    /// Forward one SigLIP2 encoder layer with valid-prefix attention (`k`/`v` narrowed to
    /// `0..valid_len`, zero 4D mask kernel!).
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor, valid_len: usize) -> Result<Tensor> {
        let (b, seq_len, d) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
        let mut h = x.clone();

        // Pre-norm self-attention with prefix-only K/V.
        let attn_delta = ctx.scoped_out([b, seq_len, d], x.dtype(), |s, out| {
            let xn = self.layer_norm1.forward(s, &h)?;
            let q = self
                .q_proj
                .forward(s, &xn)?
                .view([b, seq_len, self.num_heads, self.head_dim])?;
            let k_full = self
                .k_proj
                .forward(s, &xn)?
                .view([b, seq_len, self.num_heads, self.head_dim])?;
            let v_full = self
                .v_proj
                .forward(s, &xn)?
                .view([b, seq_len, self.num_heads, self.head_dim])?;
            let k = k_full.narrow(1, 0, valid_len)?;
            let v = v_full.narrow(1, 0, valid_len)?;
            let attn = Attention::new(self.num_heads, self.head_dim).forward(
                s,
                &q,
                &k,
                &v,
                AttnSpec::new()
                    .with_ulysses(UlyssesMode::Disabled)
                    .with_exact_layer(true),
            )?;
            let flat = attn.view([b, seq_len, d])?;
            self.out_proj.forward_into(s, &flat, out)
        })?;
        add_in_place(ctx, &mut h, &attn_delta)?;

        // Pre-norm MLP (`gelu_pytorch_tanh`).
        let mlp_delta = ctx.scoped_out([b, seq_len, d], x.dtype(), |s, out| {
            let xn = self.layer_norm2.forward(s, &h)?;
            let up = self.fc1.forward(s, &xn)?;
            let act = gelu_tanh(s, &up)?;
            self.fc2.forward_into(s, &act, out)
        })?;
        add_in_place(ctx, &mut h, &mlp_delta)?;
        Ok(h)
    }
}

/// `LightProjector` (`vision_aligner.layers.{0,2}`, exact `nn::gelu`).
#[derive(Debug, Clone)]
pub struct LightProjector {
    pub layers: Vec<Linear>,
}

impl LightProjector {
    pub fn load(wl: &WeightLoader, cfg: &LightProjectorConfig) -> Result<Self> {
        let p = wl.pp("layers");
        let mut layers = Vec::with_capacity(cfg.depth);
        layers.push(p.linear_bias_no_quant("0", cfg.input_dim, cfg.n_embed)?);
        for d in 1..cfg.depth {
            layers.push(p.linear_bias_no_quant(&format!("{}", d * 2), cfg.n_embed, cfg.n_embed)?);
        }
        Ok(Self { layers })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let mut h = self.layers[0].forward(ctx, x)?;
        for layer in &self.layers[1..] {
            let act = gelu(ctx, &h)?;
            h = layer.forward(ctx, &act)?;
        }
        Ok(h)
    }
}

/// Inner weights of `SigLIP2-SO400M-NaFlex` + `LightProjector` (wrapped in a stage-scoped
/// [`PinnedModule`] so it is only pinned on GPU when reference pictures are present).
#[derive(Debug, Clone)]
pub struct Siglip2VisionInner {
    pub config: Siglip2Config,
    pub patch_embedding: Linear,
    pub position_embedding: WeightTensor,
    pub layers: Vec<Siglip2EncoderLayer>,
    pub post_layernorm: LayerNorm,
    pub aligner: LightProjector,
}

/// Stage-scoped `PinnedModule` holding the `SigLIP2-SO400M-NaFlex` vision encoder and
/// `LightProjector` (`vision_model.*` + `vision_aligner.*`, 441 active keys).
#[derive(Debug, Clone)]
pub struct Siglip2VisionTower {
    pub module: PinnedModule<Siglip2VisionInner>,
}

impl Siglip2VisionTower {
    pub fn load(
        wl: &WeightLoader,
        vit_cfg: &Siglip2Config,
        aligner_cfg: &LightProjectorConfig,
    ) -> Result<Self> {
        let module = wl.stage_group("hunyuan_vision_tower", |g| {
            let vm = g.pp("vision_model");
            let emb = vm.pp("embeddings");
            let patch_embedding = emb.linear_bias_no_quant(
                "patch_embedding",
                vit_cfg.patch_input_dim(),
                vit_cfg.hidden_size,
            )?;
            let position_embedding =
                emb.tensor("position_embedding.weight", [vit_cfg.num_patches, vit_cfg.hidden_size])?;

            let enc = vm.pp("encoder").pp("layers");
            let mut layers = Vec::with_capacity(vit_cfg.num_hidden_layers);
            for i in 0..vit_cfg.num_hidden_layers {
                layers.push(Siglip2EncoderLayer::load(&enc.pp(i.to_string()), vit_cfg)?);
            }
            let post_layernorm =
                vm.layer_norm("post_layernorm", vit_cfg.hidden_size, vit_cfg.layer_norm_eps, true)?;
            let aligner = LightProjector::load(&g.pp("vision_aligner"), aligner_cfg)?;
            Ok(Siglip2VisionInner {
                config: vit_cfg.clone(),
                patch_embedding,
                position_embedding,
                layers,
                post_layernorm,
                aligner,
            })
        })?;
        Ok(Self { module })
    }

    /// Encode one preprocessed reference image into projected transformer tokens
    /// `[1, max_num_patches, aligner.n_embed]` (BF16).
    pub fn encode_image(
        &self,
        ctx: &StepCtx,
        img: &Siglip2PreprocessedImage,
    ) -> Result<Tensor> {
        self.module.with_pinned(ctx, |inner| {
            let cfg = &inner.config;
            let seq_len = img.max_num_patches;
            let valid_len = img.valid_len().min(seq_len).max(1);
            let patch_dim = cfg.patch_input_dim();

            let px = ctx.from_host_f32_as_bf16(&img.pixel_values, [1, seq_len, patch_dim])?;
            let mut hidden = inner.patch_embedding.forward(ctx, &px)?;

            // Read position_embedding `[num_patches, hidden_size]` as FP32 (tiny 1.1 MB), resize
            // via FP32 antialiased bilinear to `[h_p, w_p]` + pad to `seq_len`, upload BF16 & add.
            let pos_host = ctx.to_host_f32(inner.position_embedding.as_tensor())?;
            let src_side = cfg.pos_grid_side();
            let resized_pos = resize_siglip2_pos_embed(
                &pos_host,
                src_side,
                src_side,
                cfg.hidden_size,
                img.token_height,
                img.token_width,
                seq_len,
            )?;
            let pos_t = ctx.from_host_f32_as_bf16(&resized_pos, [1, seq_len, cfg.hidden_size])?;
            add_in_place(ctx, &mut hidden, &pos_t)?;

            for layer in &inner.layers {
                hidden = layer.forward(ctx, &hidden, valid_len)?;
            }
            let normed = inner.post_layernorm.forward(ctx, &hidden)?;
            inner.aligner.forward(ctx, &normed)
        })
    }

    /// Encode raw RGB bytes `(width, height)` end-to-end into `[1, max_num_patches, n_embed]` BF16
    /// plus its `(token_height, token_width)`.
    pub fn encode_rgb(
        &self,
        ctx: &StepCtx,
        rgb: &[u8],
        width: usize,
        height: usize,
    ) -> Result<(Tensor, Siglip2PreprocessedImage)> {
        let prep = preprocess_siglip2_image(rgb, width, height, &self.module.config)?;
        let embeds = self.encode_image(ctx, &prep)?;
        Ok((embeds, prep))
    }

    /// Declare `DType::Bf16` helper for tests.
    #[allow(dead_code)]
    pub(crate) fn output_dtype() -> DType {
        DType::Bf16
    }
}
