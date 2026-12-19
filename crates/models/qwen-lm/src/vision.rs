//! Vision patch-embed & spatial merger tower interface for Qwen2.5-VL / Qwen3-VL / Qwen3.5-VL
//! (`cr-401`, `cr-418`).

#![forbid(unsafe_code)]

use strassen::ctx::StepCtx;
use strassen::nn::{
    AttnSpec, Attention, LayerNorm, Linear, RopeLayout, RopeTable, UlyssesMode, add_in_place,
    gelu, gelu_tanh,
};
use strassen::tensor::{DType, Tensor};
use strassen::weights::{WeightLoader, WeightTensor};
use strassen::{Error, Result};

use crate::config::VisionTowerConfig;

/// Pre-merged patch tensor input for [`VisionTower::encode_vision`].
#[derive(Debug, Clone)]
pub struct VisionPatchBatch {
    /// Flattened patches `[total_patches, C * T_p * P * P]` in spatial-merge order.
    pub patch_values: Vec<f32>,
    /// Pre-merge grids `(grid_t, grid_h, grid_w)` per image/video.
    pub grid_thw: Vec<(usize, usize, usize)>,
}

/// Output of a vision tower, ready to inject into [`crate::PrefillOnlyCtx`].
#[derive(Debug, Clone)]
pub struct VisionPrefillInjection {
    /// Merged visual tokens `[N_merged, lm_hidden_size]` replacing `<|image_pad|>` rows.
    pub visual_embeds: Tensor,
    /// Post-merge `(grid_t, grid_h / merge, grid_w / merge)` grids matching `visual_embeds`.
    pub merged_grids: Vec<(usize, usize, usize)>,
    /// Token positions in the text+vision sequence where `visual_embeds` are scattered.
    pub image_pad_indices: Vec<usize>,
    /// Optional 3D M-RoPE `[pos_t, pos_h, pos_w]` coordinates (`len == seq_len` each).
    pub mrope_positions: Option<[Vec<i64>; 3]>,
    /// Optional DeepStack intermediate merged features injected residually after decoder layers
    /// `0..deepstack_features.len()` at `image_pad_indices` (Qwen3-VL).
    pub deepstack_features: Vec<Tensor>,
}

/// Raw output of [`VisionTower::encode_vision`].
#[derive(Debug, Clone)]
pub struct VisionEncodeOutput {
    /// Merged visual embeddings `[N_merged, out_hidden_size]`.
    pub visual_embeds: Tensor,
    /// Optional DeepStack intermediate merged features.
    pub deepstack_features: Vec<Tensor>,
    /// Post-merge `(grid_t, grid_h / merge, grid_w / merge)` grids.
    pub merged_grids: Vec<(usize, usize, usize)>,
}

/// Trait abstracting vision patch-embed / ViT / spatial-merger towers across multimodal LLMs.
pub trait VisionTower {
    /// Vision tower hyperparameters.
    fn config(&self) -> &VisionTowerConfig;

    /// Encode patch vectors into merged visual embeddings and optional DeepStack features.
    fn encode_vision(&self, ctx: &StepCtx, batch: &VisionPatchBatch) -> Result<VisionEncodeOutput>;
}

/// One ViT transformer block inside [`QwenVisionTower`].
#[derive(Debug, Clone)]
pub struct QwenVisionBlock {
    pub norm1: LayerNorm,
    pub norm2: LayerNorm,
    pub qkv: Linear,
    pub proj: Linear,
    pub fc1: Linear,
    pub fc2: Linear,
    pub attn: Attention,
    pub num_heads: usize,
    pub head_dim: usize,
}

/// Spatial patch merger (`merge_size^2 * hidden_size -> out_hidden_size`).
#[derive(Debug, Clone)]
pub struct QwenPatchMerger {
    pub norm: LayerNorm,
    pub fc1: Linear,
    pub fc2: Linear,
    pub pre_shuffle_norm: bool,
    pub hidden_size: usize,
    pub merged_dim: usize,
}

impl QwenPatchMerger {
    /// Load a merger (`pre_shuffle_norm = true` for final merger, `false` for DeepStack mergers).
    pub fn load(
        cfg: &VisionTowerConfig,
        g: &WeightLoader,
        pre_shuffle_norm: bool,
    ) -> Result<Self> {
        let merged_dim = cfg.merged_in_features();
        let norm_dim = if pre_shuffle_norm {
            cfg.hidden_size
        } else {
            merged_dim
        };
        Ok(Self {
            norm: g.layer_norm("norm", norm_dim, 1e-6, true)?,
            fc1: g.linear_bias_no_quant("linear_fc1", merged_dim, merged_dim)?,
            fc2: g.linear_bias_no_quant("linear_fc2", merged_dim, cfg.out_hidden_size)?,
            pre_shuffle_norm,
            hidden_size: cfg.hidden_size,
            merged_dim,
        })
    }

    /// Merge `[N_patches, vis_hidden]` -> `[N_patches / m^2, lm_hidden]`.
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let total = x.dim(0)?;
        let factor = self.merged_dim / self.hidden_size;
        if !total.is_multiple_of(factor) {
            return Err(Error::Config(format!(
                "QwenPatchMerger: patch count {total} not divisible by merge factor {factor}"
            )));
        }
        let n_merged = total / factor;
        let h = if self.pre_shuffle_norm {
            let normed = self.norm.forward(ctx, x)?;
            normed.view([n_merged, self.merged_dim])?
        } else {
            let grouped = x.view([n_merged, self.merged_dim])?;
            self.norm.forward(ctx, &grouped)?
        };
        let fc1_out = self.fc1.forward(ctx, &h)?;
        let act = gelu(ctx, &fc1_out)?;
        self.fc2.forward(ctx, &act)
    }
}

/// Concrete Qwen2.5-VL / Qwen3-VL / Qwen3.5-VL vision patch-embed + ViT + merger tower on Strassen.
#[derive(Debug, Clone)]
pub struct QwenVisionTower {
    pub config: VisionTowerConfig,
    pub patch_embed: Linear,
    pub pos_embed: WeightTensor,
    pub blocks: Vec<QwenVisionBlock>,
    pub merger: QwenPatchMerger,
    pub deepstack_mergers: Vec<(usize, QwenPatchMerger)>,
}

impl QwenVisionTower {
    /// Declaratively load vision tower weights via Strassen [`WeightLoader`].
    pub fn load(cfg: VisionTowerConfig, g: &WeightLoader) -> Result<Self> {
        let head_dim = cfg.hidden_size / cfg.num_heads.max(1);
        if cfg.num_heads == 0 || !cfg.hidden_size.is_multiple_of(cfg.num_heads) || !head_dim.is_multiple_of(2) {
            return Err(Error::Config(format!(
                "QwenVisionTower invalid head geometry: hidden={}, heads={}",
                cfg.hidden_size, cfg.num_heads
            )));
        }
        let patch_embed =
            g.linear_bias_no_quant("patch_embed.proj", cfg.patch_in_features(), cfg.hidden_size)?;
        let pos_embed = g.tensor(
            "pos_embed.weight",
            [cfg.num_position_embeddings, cfg.hidden_size],
        )?;
        let mut blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            let bg = g.pp(format!("blocks.{i}"));
            blocks.push(QwenVisionBlock {
                norm1: bg.layer_norm("norm1", cfg.hidden_size, 1e-6, true)?,
                norm2: bg.layer_norm("norm2", cfg.hidden_size, 1e-6, true)?,
                qkv: bg.linear_bias_no_quant("attn.qkv", cfg.hidden_size, cfg.hidden_size * 3)?,
                proj: bg.linear_bias_no_quant("attn.proj", cfg.hidden_size, cfg.hidden_size)?,
                fc1: bg.linear_bias_no_quant("mlp.linear_fc1", cfg.hidden_size, cfg.intermediate_size)?,
                fc2: bg.linear_bias_no_quant("mlp.linear_fc2", cfg.intermediate_size, cfg.hidden_size)?,
                attn: Attention::new(cfg.num_heads, head_dim),
                num_heads: cfg.num_heads,
                head_dim,
            });
        }
        let merger = QwenPatchMerger::load(&cfg, &g.pp("merger"), true)?;
        let mut deepstack_mergers = Vec::with_capacity(cfg.deepstack_visual_indexes.len());
        for (ds_idx, &layer_idx) in cfg.deepstack_visual_indexes.iter().enumerate() {
            let ds = QwenPatchMerger::load(
                &cfg,
                &g.pp(format!("deepstack_merger_list.{ds_idx}")),
                false,
            )?;
            deepstack_mergers.push((layer_idx, ds));
        }
        Ok(Self {
            config: cfg,
            patch_embed,
            pos_embed,
            blocks,
            merger,
            deepstack_mergers,
        })
    }
}

impl VisionTower for QwenVisionTower {
    fn config(&self) -> &VisionTowerConfig {
        &self.config
    }

    fn encode_vision(&self, ctx: &StepCtx, batch: &VisionPatchBatch) -> Result<VisionEncodeOutput> {
        let m = self.config.spatial_merge_size;
        let patch_dim = self.config.patch_in_features();
        let total_patches: usize = batch.grid_thw.iter().map(|&(t, h, w)| t * h * w).sum();
        if total_patches == 0 {
            return Err(Error::Config("VisionPatchBatch has 0 patches".into()));
        }
        if batch.patch_values.len() != total_patches * patch_dim {
            return Err(Error::Config(format!(
                "VisionPatchBatch patch_values len {} != expected {} ({total_patches} * {patch_dim})",
                batch.patch_values.len(),
                total_patches * patch_dim
            )));
        }
        let mut merged_grids = Vec::with_capacity(batch.grid_thw.len());
        for &(t, h, w) in &batch.grid_thw {
            if !h.is_multiple_of(m) || !w.is_multiple_of(m) {
                return Err(Error::Config(format!(
                    "VisionPatchBatch grid ({t},{h},{w}) not divisible by spatial_merge_size={m}"
                )));
            }
            merged_grids.push((t, h / m, w / m));
        }

        let x_f32 = ctx.from_host_f32(&batch.patch_values, [total_patches, patch_dim])?;
        let x_in = strassen::nn::to_dtype(ctx, &x_f32, DType::Bf16)?;
        let mut h = self.patch_embed.forward(ctx, &x_in)?;

        // Add learned 2D position embeddings (modulo table rows for arbitrary grid sizes).
        let pos_table = ctx.to_host_f32(self.pos_embed.as_tensor())?;
        let d = self.config.hidden_size;
        let n_pos = self.config.num_position_embeddings.max(1);
        let mut pos_add = vec![0.0_f32; total_patches * d];
        for tok in 0..total_patches {
            let src = (tok % n_pos) * d;
            pos_add[tok * d..(tok + 1) * d].copy_from_slice(&pos_table[src..src + d]);
        }
        let pos_t = strassen::nn::to_dtype(ctx, &ctx.from_host_f32(&pos_add, [total_patches, d])?, h.dtype())?;
        add_in_place(ctx, &mut h, &pos_t)?;

        let head_dim = self.config.hidden_size / self.config.num_heads;
        let rope = RopeTable::from_1d(ctx, total_patches, head_dim, 10_000.0, RopeLayout::SplitHalf)?;

        let mut deepstack_features = Vec::with_capacity(self.deepstack_mergers.len());
        for (idx, blk) in self.blocks.iter().enumerate() {
            let x1 = blk.norm1.forward(ctx, &h)?;
            let qkv = blk.qkv.forward(ctx, &x1)?;
            let (q, k, v) = rope.split_qkv_norm_rope(
                ctx,
                &qkv,
                blk.num_heads,
                blk.num_heads,
                blk.head_dim,
                None,
                None,
            )?;
            let attn_out = blk.attn.forward(
                ctx,
                &q,
                &k,
                &v,
                AttnSpec::new()
                    .with_layer(idx)
                    .with_causal(false)
                    .with_ulysses(UlyssesMode::Disabled),
            )?;
            let attn_2d = attn_out.view([total_patches, d])?;
            let proj_out = blk.proj.forward(ctx, &attn_2d)?;
            add_in_place(ctx, &mut h, &proj_out)?;

            let x2 = blk.norm2.forward(ctx, &h)?;
            let f1 = blk.fc1.forward(ctx, &x2)?;
            let act = gelu_tanh(ctx, &f1)?;
            let f2 = blk.fc2.forward(ctx, &act)?;
            add_in_place(ctx, &mut h, &f2)?;

            for (ds_layer, ds_merger) in &self.deepstack_mergers {
                if *ds_layer == idx {
                    deepstack_features.push(ds_merger.forward(ctx, &h)?);
                }
            }
        }

        let merged = self.merger.forward(ctx, &h)?;
        Ok(VisionEncodeOutput {
            visual_embeds: merged,
            deepstack_features,
            merged_grids,
        })
    }
}
