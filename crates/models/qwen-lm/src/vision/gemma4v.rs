//! Native pure-Rust Gemma-4V Vision Tower (`cr-401`, `cr-418`).
//!
//! Loads directly from `.cozytensors` (`model.vision_tower.*` / `vision_tower.*` +
//! `model.embed_vision.embedding_projection.weight`) OR bundled/standalone `mmproj` GGUF
//! (`v.*` / `mm.input_projection.weight`), matching `crates/llm/src/mmproj.rs` and HF `Gemma4VisionModel`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Cursor, Read, Seek};
use std::path::Path;

use cozytensors::Checkpoint as CozyCheckpoint;
use serde::{Deserialize, Serialize};
use serde_json::Value as Json;
use strassen::ctx::StepCtx;
use strassen::nn::{
    AttnSpec, Attention, Linear, RMSNorm, RopeLayout, RopeTable, UlyssesMode, add_in_place, cat,
    clamp_in_place, contiguous, copy_into, gelu_tanh, mul, to_dtype,
};
use strassen::tensor::{DType, Tensor};
use strassen::weights::{WeightLoader, WeightTensor};
use strassen::{Error, Result};

use crate::tokenizer::{GgufFileHeader, GgufValue, parse_gguf_header};
use crate::vision::{
    PreprocessedVisionBatch, RawFloatMap, VisionEncodeOutput, VisionPatchBatch,
    VisionPrefillInjection, VisionRgbImage, read_bundled_mmproj_bytes, read_cozy_f32_map,
    read_gguf_f32_map, resolve_vision_component, strip_base_layer_alias,
};

/// Hyperparameters for [`Gemma4VisionTower`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Gemma4VisionConfig {
    pub hidden_size: usize, pub intermediate_size: usize, pub num_hidden_layers: usize,
    pub num_attention_heads: usize, pub head_dim: usize, pub patch_size: usize,
    pub position_embedding_size: usize, pub pooling_kernel_size: usize, pub out_hidden_size: usize,
    pub rms_norm_eps: f32, pub rope_theta: f64, pub use_clipped_linears: bool,
    pub standardize: bool, pub default_output_length: usize,
}

impl Gemma4VisionConfig {
    pub const fn patch_in_features(&self) -> usize { 3 * self.patch_size * self.patch_size }

    pub fn validate(&self) -> Result<()> {
        if self.hidden_size == 0 || self.num_attention_heads == 0 || self.out_hidden_size == 0
            || self.patch_size == 0 || self.pooling_kernel_size == 0 || self.position_embedding_size == 0
            || self.num_attention_heads * self.head_dim != self.hidden_size
            || self.head_dim < 4 || !self.head_dim.is_multiple_of(4)
        {
            return Err(Error::Config(format!("invalid Gemma4VisionConfig: h={}, heads={}, d={}", self.hidden_size, self.num_attention_heads, self.head_dim)));
        }
        Ok(())
    }

    pub fn from_cozytensors_config(root: &serde_json::Map<String, Json>, pos_hint: Option<usize>, has_clipped: bool, has_std: bool) -> Result<Self> {
        let vc = root.get("vision_config").and_then(Json::as_object).ok_or_else(|| Error::Weights("Gemma4V missing vision_config".into()))?;
        let u = |k: &str| vc.get(k).and_then(Json::as_u64).map(|v| v as usize);
        let req = |k: &str| u(k).ok_or_else(|| Error::Weights(format!("Gemma4V missing `{k}`")));
        let (hidden_size, num_attention_heads) = (req("hidden_size")?, req("num_attention_heads")?);
        let out_hidden_size = root.get("text_config").and_then(|t| t.get("hidden_size")).and_then(Json::as_u64).map(|v| v as usize)
            .or_else(|| u("out_hidden_size")).ok_or_else(|| Error::Weights("Gemma4V missing text_config.hidden_size".into()))?;
        let cfg = Self {
            hidden_size, intermediate_size: req("intermediate_size")?, num_hidden_layers: req("num_hidden_layers")?,
            num_attention_heads, head_dim: u("head_dim").unwrap_or(hidden_size / num_attention_heads.max(1)),
            patch_size: req("patch_size")?,
            position_embedding_size: u("position_embedding_size").or(pos_hint).ok_or_else(|| Error::Weights("Gemma4V missing position_embedding_size".into()))?,
            pooling_kernel_size: u("pooling_kernel_size").unwrap_or(3), out_hidden_size,
            rms_norm_eps: vc.get("rms_norm_eps").or_else(|| vc.get("layer_norm_eps")).and_then(Json::as_f64).map_or(1e-6, |v| v as f32),
            rope_theta: vc.get("rope_parameters").and_then(|r| r.get("rope_theta")).and_then(Json::as_f64).unwrap_or(100.0),
            use_clipped_linears: vc.get("use_clipped_linears").and_then(Json::as_bool).unwrap_or(false) || has_clipped,
            standardize: vc.get("standardize").and_then(Json::as_bool).unwrap_or(false) || has_std,
            default_output_length: u("default_output_length").unwrap_or(280),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn from_gguf_header(h: &GgufFileHeader) -> Result<Self> {
        let req = |k: &str| h.kv.get(k).and_then(GgufValue::as_usize).ok_or_else(|| Error::Weights(format!("Gemma4V mmproj missing `{k}`")));
        let (hidden_size, num_attention_heads) = (req("clip.vision.embedding_length")?, req("clip.vision.attention.head_count")?);
        let position_embedding_size = h.tensors.iter().find(|t| t.name == "v.position_embd.weight").and_then(|t| t.dims_ggml.get(1).copied())
            .ok_or_else(|| Error::Weights("Gemma4V mmproj missing `v.position_embd.weight`".into()))?;
        let cfg = Self {
            hidden_size, intermediate_size: req("clip.vision.feed_forward_length")?, num_hidden_layers: req("clip.vision.block_count")?,
            num_attention_heads, head_dim: hidden_size / num_attention_heads.max(1), patch_size: req("clip.vision.patch_size")?,
            position_embedding_size, pooling_kernel_size: h.kv.get("clip.vision.projector.scale_factor").and_then(GgufValue::as_usize).unwrap_or(3),
            out_hidden_size: req("clip.vision.projection_dim")?,
            rms_norm_eps: h.kv.get("clip.vision.attention.layer_norm_epsilon").and_then(GgufValue::as_f64).map_or(1e-6, |v| v as f32),
            rope_theta: 100.0, use_clipped_linears: h.tensors.iter().any(|t| t.name.ends_with(".input_max")),
            standardize: h.tensors.iter().any(|t| t.name == "v.std_scale" || t.name == "v.std_bias"), default_output_length: 280,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

/// Scalar input/output clamp bounds for Gemma-4V clipped linears.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClipBounds { pub input_min: f32, pub input_max: f32, pub output_min: f32, pub output_max: f32 }

/// Linear projection with optional Gemma-4V input/output clamping (never mutating caller `x`).
#[derive(Debug, Clone)]
pub struct Gemma4ClippableLinear { pub linear: Linear, pub bounds: Option<ClipBounds> }

impl Gemma4ClippableLinear {
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let Some(b) = self.bounds else { return self.linear.forward(ctx, x); };
        let mut inp = ctx.alloc_like(x)?;
        copy_into(ctx, x, &mut inp)?;
        clamp_in_place(ctx, &mut inp, b.input_min, b.input_max)?;
        let mut out = self.linear.forward(ctx, &inp)?;
        clamp_in_place(ctx, &mut out, b.output_min, b.output_max)?;
        Ok(out)
    }
}

/// One 4-norm ViT encoder block inside [`Gemma4VisionTower`] (Q/K/V RMSNorm, 2D RoPE, GeGLU).
#[derive(Debug, Clone)]
pub struct Gemma4VisionBlock {
    pub input_layernorm: RMSNorm, pub post_attention_layernorm: RMSNorm,
    pub pre_feedforward_layernorm: RMSNorm, pub post_feedforward_layernorm: RMSNorm,
    pub q_norm: RMSNorm, pub k_norm: RMSNorm, pub v_norm: RMSNorm,
    pub q_proj: Gemma4ClippableLinear, pub k_proj: Gemma4ClippableLinear,
    pub v_proj: Gemma4ClippableLinear, pub o_proj: Gemma4ClippableLinear,
    pub gate_proj: Gemma4ClippableLinear, pub up_proj: Gemma4ClippableLinear,
    pub down_proj: Gemma4ClippableLinear, pub attn: Attention,
}

/// Native Strassen Gemma-4V vision encoder + spatial pooler + `embed_vision` projector.
#[derive(Debug, Clone)]
pub struct Gemma4VisionTower {
    pub config: Gemma4VisionConfig, pub patch_embed: Linear, pub pos_embed: WeightTensor,
    pub blocks: Vec<Gemma4VisionBlock>, pub std_bias: Option<WeightTensor>,
    pub std_scale: Option<WeightTensor>, pub pre_proj_norm: RMSNorm, pub embedding_projection: Linear,
}

/// Permute HF Gemma-4V `patch_embedder.input_proj.weight` rows from HWC `(py, px, c)` to planar CHW.
pub fn patch_rgb_hwc_to_planar(weights: &[f32], hidden: usize, patch_size: usize) -> Result<Vec<f32>> {
    let sp = patch_size.checked_mul(patch_size).ok_or_else(|| Error::Config("patch_size overflow".into()))?;
    let w = sp.checked_mul(3).ok_or_else(|| Error::Config("patch width overflow".into()))?;
    if w == 0 || weights.len() != hidden.saturating_mul(w) { return Err(Error::Weights(format!("patch_rgb_hwc_to_planar len {} != {hidden}*{w}", weights.len()))); }
    let mut out = vec![0.0_f32; weights.len()];
    for (src, dst) in weights.chunks_exact(w).zip(out.chunks_exact_mut(w)) {
        for (px, rgb) in src.as_chunks::<3>().0.iter().enumerate() { for c in 0..3 { dst[c * sp + px] = rgb[c]; } }
    }
    Ok(out)
}

/// Map a Gemma-4V tensor key from HF `.cozytensors` or `mmproj` GGUF (`v.*`/`mm.*`) to `(canonical, needs_hwc_to_planar)`.
pub fn map_gemma4v_tensor_key(raw: &str) -> Option<(String, bool)> {
    const BLK: &[(&str, &str)] = &[
        ("ln1", "input_layernorm"), ("ln2", "pre_feedforward_layernorm"), ("attn_post_norm", "post_attention_layernorm"),
        ("ffn_post_norm", "post_feedforward_layernorm"), ("attn_q_norm", "self_attn.q_norm"), ("attn_k_norm", "self_attn.k_norm"),
        ("attn_q", "self_attn.q_proj"), ("attn_k", "self_attn.k_proj"), ("attn_v", "self_attn.v_proj"), ("attn_out", "self_attn.o_proj"),
        ("ffn_gate", "mlp.gate_proj"), ("ffn_up", "mlp.up_proj"), ("ffn_down", "mlp.down_proj"),
    ];
    let stripped = strip_base_layer_alias(raw);
    let key = stripped.strip_prefix("model.").unwrap_or(&stripped);
    match key {
        "v.patch_embd.weight" => return Some(("patch_embedder.input_proj.weight".into(), false)),
        "v.position_embd.weight" => return Some(("patch_embedder.position_embedding_table".into(), false)),
        "mm.input_projection.weight" | "embed_vision.embedding_projection.weight" => return Some(("embed_vision.embedding_projection.weight".into(), false)),
        "v.std_bias" | "vision_tower.std_bias" => return Some(("std_bias".into(), false)),
        "v.std_scale" | "vision_tower.std_scale" => return Some(("std_scale".into(), false)),
        _ => {}
    }
    if let Some(rest) = key.strip_prefix("vision_tower.") {
        let norm = rest.replace(".linear.weight", ".weight");
        if norm.contains(".lora_") || norm.ends_with("_scale") || norm.ends_with(".scale") { return None; }
        if norm == "patch_embedder.input_proj.weight" { return Some((norm, true)); }
        if norm == "patch_embedder.position_embedding_table" { return Some((norm, false)); }
        return norm.strip_prefix("encoder.layers.")
            .filter(|r| [".weight", ".input_min", ".input_max", ".output_min", ".output_max"].iter().any(|s| r.ends_with(s)))
            .map(|r| (format!("layers.{r}"), false));
    }
    let (idx, tail) = key.strip_prefix("v.blk.")?.split_once('.')?;
    let (stem, suf) = tail.split_once('.').filter(|&(_, s)| matches!(s, "weight" | "input_min" | "input_max" | "output_min" | "output_max"))?;
    BLK.iter().find(|&&(g, _)| g == stem).map(|&(_, c)| (format!("layers.{idx}.{c}.{suf}"), false))
}

/// Resize (aspect-preserving bilinear when needed) and patchify RGB24 image(s) into planar CHW `[-1, 1]` patches.
pub fn preprocess_gemma4v_images(images: &[VisionRgbImage], cfg: &Gemma4VisionConfig, max_soft_tokens: Option<usize>) -> Result<PreprocessedVisionBatch> {
    cfg.validate()?;
    let (p, k, budget) = (cfg.patch_size, cfg.pooling_kernel_size, max_soft_tokens.unwrap_or(cfg.default_output_length));
    let step = p * k;
    let (mut patch_values, mut grid_thw, mut merged_grids, mut total_patches) = (Vec::new(), Vec::with_capacity(images.len()), Vec::with_capacity(images.len()), 0);
    for img in images {
        let (sw, sh) = (img.width as usize, img.height as usize);
        let (mut dh, mut dw) = if sh.is_multiple_of(step) && sw.is_multiple_of(step) { (sh, sw) } else { (sh.div_ceil(step).max(1) * step, sw.div_ceil(step).max(1) * step) };
        if budget > 0 && (dh / step) * (dw / step) > budget {
            let sc = ((budget as f64) * (step as f64).powi(2) / ((sh * sw) as f64)).sqrt();
            dh = (((sh as f64 * sc) / step as f64).floor().max(1.0) as usize) * step;
            dw = (((sw as f64 * sc) / step as f64).floor().max(1.0) as usize) * step;
            while (dh / step) * (dw / step) > budget && (dh > step || dw > step) { if dh >= dw && dh > step { dh -= step; } else { dw -= step; } }
        }
        let resized;
        let rgb: &[u8] = if dh == sh && dw == sw { &img.rgb } else { resized = resize_rgb_bilinear(&img.rgb, sh, sw, dh, dw); &resized };
        let (gh, gw) = (dh / p, dw / p);
        patch_values.reserve(gh * gw * cfg.patch_in_features());
        for py in 0..gh { for px in 0..gw { for c in 0..3 { for dy in 0..p { for dx in 0..p {
            patch_values.push(2.0 * (f32::from(rgb[((py * p + dy) * dw + px * p + dx) * 3 + c]) / 255.0) - 1.0);
        }}}}}
        grid_thw.push((1, gh, gw));
        merged_grids.push((1, gh / k, gw / k));
        total_patches += gh * gw;
    }
    Ok(PreprocessedVisionBatch { patch_batch: VisionPatchBatch { patch_values, grid_thw }, merged_grids, total_patches })
}

fn resize_rgb_bilinear(src: &[u8], sh: usize, sw: usize, dh: usize, dw: usize) -> Vec<u8> {
    let mut out = vec![0u8; dh * dw * 3];
    for y in 0..dh {
        let fy = if dh > 1 { (y as f32) * ((sh - 1) as f32) / ((dh - 1) as f32) } else { 0.0 };
        let (y0, wy, y1) = (fy.floor() as usize, fy - fy.floor(), (fy.floor() as usize + 1).min(sh - 1));
        for x in 0..dw {
            let fx = if dw > 1 { (x as f32) * ((sw - 1) as f32) / ((dw - 1) as f32) } else { 0.0 };
            let (x0, wx, x1) = (fx.floor() as usize, fx - fx.floor(), (fx.floor() as usize + 1).min(sw - 1));
            for c in 0..3 {
                let px = |r, col| f32::from(src[(r * sw + col) * 3 + c]);
                let top = px(y0, x0) * (1.0 - wx) + px(y0, x1) * wx;
                let bot = px(y1, x0) * (1.0 - wx) + px(y1, x1) * wx;
                out[(y * dw + x) * 3 + c] = (top * (1.0 - wy) + bot * wy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// Build Gemma-4V split-axis 2D NEOX RoPE tables `(rope_x, rope_y)` (`rotary_dim = head_dim / 2`).
pub fn build_gemma4v_2d_rope_tables(ctx: &StepCtx, grid_thw: &[(usize, usize, usize)], head_dim: usize, theta: f64) -> Result<(RopeTable, RopeTable)> {
    if head_dim < 4 || !head_dim.is_multiple_of(4) { return Err(Error::Config(format!("Gemma4V 2D RoPE requires head_dim % 4 == 0, got {head_dim}"))); }
    let (axis_dim, axis_freqs) = (head_dim / 2, head_dim / 4);
    let inv: Vec<f64> = (0..axis_freqs).map(|i| 1.0 / theta.powf((2 * i) as f64 / (axis_dim as f64))).collect();
    let total: usize = grid_thw.iter().map(|&(t, h, w)| t * h * w).sum();
    let (mut cx, mut sx, mut cy, mut sy) = (Vec::with_capacity(total * axis_freqs), Vec::with_capacity(total * axis_freqs), Vec::with_capacity(total * axis_freqs), Vec::with_capacity(total * axis_freqs));
    for &(t, gh, gw) in grid_thw {
        for _ in 0..t { for y in 0..gh { for x in 0..gw { for &f in &inv {
            let (ax, ay) = ((x as f64) * f, (y as f64) * f);
            cx.push(ax.cos() as f32); sx.push(ax.sin() as f32); cy.push(ay.cos() as f32); sy.push(ay.sin() as f32);
        }}}}
    }
    Ok((
        RopeTable::from_cos_sin(ctx.from_host_f32(&cx, [total, axis_freqs])?, ctx.from_host_f32(&sx, [total, axis_freqs])?, axis_dim, RopeLayout::SplitHalf)?,
        RopeTable::from_cos_sin(ctx.from_host_f32(&cy, [total, axis_freqs])?, ctx.from_host_f32(&sy, [total, axis_freqs])?, axis_dim, RopeLayout::SplitHalf)?,
    ))
}

impl Gemma4VisionTower {
    pub fn load(cfg: Gemma4VisionConfig, g: &WeightLoader) -> Result<Self> { Self::load_with_bounds(cfg, g, &BTreeMap::new()) }

    pub fn load_with_bounds(cfg: Gemma4VisionConfig, g: &WeightLoader, explicit: &BTreeMap<String, ClipBounds>) -> Result<Self> {
        cfg.validate()?;
        let (h, ff, d, eps) = (cfg.hidden_size, cfg.intermediate_size, cfg.head_dim, cfg.rms_norm_eps);
        let clip = |bg: &WeightLoader, pfx: &str, name: &str, i_d: usize, o_d: usize| -> Result<Gemma4ClippableLinear> {
            let linear = bg.linear_no_quant(name, i_d, o_d)?;
            let bounds = if !cfg.use_clipped_linears { None } else if let Some(&b) = explicit.get(&format!("{pfx}.{name}")) { Some(b) } else {
                let s = |k: &str, def: f32| -> Result<f32> { Ok(g.read_weight_f32(&bg.tensor_dtype(&format!("{name}.{k}"), [1], DType::F32)?).and_then(|v| v.first().copied()).unwrap_or(def)) };
                let (i0, i1, o0, o1) = (s("input_min", -6.0)?, s("input_max", 6.0)?, s("output_min", -6.0)?, s("output_max", 6.0)?);
                Some(ClipBounds { input_min: i0.min(i1), input_max: i0.max(i1), output_min: o0.min(o1), output_max: o0.max(o1) })
            };
            Ok(Gemma4ClippableLinear { linear, bounds })
        };
        let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let (pfx, bg) = (format!("layers.{i}"), g.pp(format!("layers.{i}")));
            blocks.push(Gemma4VisionBlock {
                input_layernorm: bg.rms_norm("input_layernorm", h, eps)?, post_attention_layernorm: bg.rms_norm("post_attention_layernorm", h, eps)?,
                pre_feedforward_layernorm: bg.rms_norm("pre_feedforward_layernorm", h, eps)?, post_feedforward_layernorm: bg.rms_norm("post_feedforward_layernorm", h, eps)?,
                q_norm: bg.rms_norm("self_attn.q_norm", d, eps)?, k_norm: bg.rms_norm("self_attn.k_norm", d, eps)?, v_norm: RMSNorm::no_affine(d, eps),
                q_proj: clip(&bg, &pfx, "self_attn.q_proj", h, h)?, k_proj: clip(&bg, &pfx, "self_attn.k_proj", h, h)?,
                v_proj: clip(&bg, &pfx, "self_attn.v_proj", h, h)?, o_proj: clip(&bg, &pfx, "self_attn.o_proj", h, h)?,
                gate_proj: clip(&bg, &pfx, "mlp.gate_proj", h, ff)?, up_proj: clip(&bg, &pfx, "mlp.up_proj", h, ff)?,
                down_proj: clip(&bg, &pfx, "mlp.down_proj", ff, h)?, attn: Attention::new(cfg.num_attention_heads, d),
            });
        }
        let (std_bias, std_scale) = if cfg.standardize { (Some(g.tensor_dtype("std_bias", [h], DType::F32)?), Some(g.tensor_dtype("std_scale", [h], DType::F32)?)) } else { (None, None) };
        Ok(Self {
            patch_embed: g.linear_no_quant("patch_embedder.input_proj", cfg.patch_in_features(), h)?,
            pos_embed: g.tensor("patch_embedder.position_embedding_table", [2, cfg.position_embedding_size, h])?,
            blocks, std_bias, std_scale, pre_proj_norm: RMSNorm::no_affine(h, eps),
            embedding_projection: g.linear_no_quant("embed_vision.embedding_projection", h, cfg.out_hidden_size)?, config: cfg,
        })
    }

    pub fn load_from_mmproj_reader<R: Read + Seek>(ctx: &StepCtx, reader: &mut R) -> Result<Self> {
        let header = parse_gguf_header(reader)?;
        let cfg = Gemma4VisionConfig::from_gguf_header(&header)?;
        Self::from_raw_map(ctx, cfg, read_gguf_f32_map(reader, &header, |k| map_gemma4v_tensor_key(k).map(|(c, _)| (c, false)))?)
    }
    pub fn load_from_mmproj_bytes(ctx: &StepCtx, bytes: &[u8]) -> Result<Self> { Self::load_from_mmproj_reader(ctx, &mut Cursor::new(bytes)) }
    pub fn load_from_mmproj_file(ctx: &StepCtx, path: &Path) -> Result<Self> { Self::load_from_mmproj_reader(ctx, &mut BufReader::new(File::open(path).map_err(Error::Io)?)) }

    pub fn load_from_cozytensors(ctx: &StepCtx, ck: &CozyCheckpoint, comp_name: Option<&str>) -> Result<Self> {
        if let Some(bytes) = read_bundled_mmproj_bytes(ck, comp_name)? { return Self::load_from_mmproj_bytes(ctx, &bytes); }
        let comp = resolve_vision_component(ck, comp_name, |c| c.tensors.iter().any(|t| map_gemma4v_tensor_key(&t.key).is_some()))?;
        let pos_hint = comp.tensors.iter().find_map(|t| (map_gemma4v_tensor_key(&t.key)?.0 == "patch_embedder.position_embedding_table").then(|| t.shape.get(1).map(|&v| v as usize)).flatten());
        let cfg = Gemma4VisionConfig::from_cozytensors_config(&comp.config, pos_hint, comp.tensors.iter().any(|t| t.key.ends_with(".input_max")), comp.tensors.iter().any(|t| t.key.ends_with("std_scale") || t.key.ends_with("std_bias")))?;
        Self::from_raw_map(ctx, cfg, read_cozy_f32_map(ck, comp, map_gemma4v_tensor_key)?)
    }

    fn from_raw_map(ctx: &StepCtx, cfg: Gemma4VisionConfig, mut raw: RawFloatMap) -> Result<Self> {
        let (pw, _, needs_planar) = raw.remove("patch_embedder.input_proj.weight").ok_or_else(|| Error::Weights("Gemma4V missing patch_embedder.input_proj.weight".into()))?;
        let planar = if needs_planar { patch_rgb_hwc_to_planar(&pw, cfg.hidden_size, cfg.patch_size)? } else { pw };
        let mut tensors = BTreeMap::from([("patch_embedder.input_proj.weight".into(), ctx.from_host_f32_as_bf16(&planar, [cfg.hidden_size, cfg.patch_in_features()])?)]);
        let mut scalars = BTreeMap::new();
        for (k, (v, s, _)) in raw {
            if [".input_min", ".input_max", ".output_min", ".output_max"].iter().any(|e| k.ends_with(e)) {
                scalars.insert(k.clone(), *v.first().ok_or_else(|| Error::Weights(format!("empty clip `{k}`")))?);
            } else if k == "std_bias" || k == "std_scale" { tensors.insert(k, ctx.from_host_f32(&v, s)?); }
            else { tensors.insert(k, ctx.from_host_f32_as_bf16(&v, s)?); }
        }
        for req in ["patch_embedder.position_embedding_table", "embed_vision.embedding_projection.weight"] {
            if !tensors.contains_key(req) { return Err(Error::Weights(format!("Gemma4V missing `{req}`"))); }
        }
        let mut bounds_map = BTreeMap::new();
        if cfg.use_clipped_linears {
            for i in 0..cfg.num_hidden_layers {
                for p in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"] {
                    let base = format!("layers.{i}.{p}");
                    let g = |s: &str| scalars.get(&format!("{base}.{s}")).copied().ok_or_else(|| Error::Weights(format!("Gemma4V missing `{base}.{s}`")));
                    let b = ClipBounds { input_min: g("input_min")?, input_max: g("input_max")?, output_min: g("output_min")?, output_max: g("output_max")? };
                    bounds_map.insert(base, b);
                }
            }
        }
        Self::load_with_bounds(cfg, &WeightLoader::from_persistent_tensors(tensors), &bounds_map)
    }

    /// Encode preprocessed planar patches into pooled & projected visual tokens `[N_soft, out_hidden]`.
    pub fn encode_patches(&self, ctx: &StepCtx, batch: &VisionPatchBatch) -> Result<VisionEncodeOutput> {
        let (h_dim, k, d, heads) = (self.config.hidden_size, self.config.pooling_kernel_size, self.config.head_dim, self.config.num_attention_heads);
        let (mut total, mut merged_grids) = (0usize, Vec::with_capacity(batch.grid_thw.len()));
        for &(t, gh, gw) in &batch.grid_thw {
            if t != 1 || gh == 0 || gw == 0 || !gh.is_multiple_of(k) || !gw.is_multiple_of(k) || gh > self.config.position_embedding_size || gw > self.config.position_embedding_size {
                return Err(Error::Config(format!("Gemma4V invalid grid ({t},{gh},{gw}) for pool={k}")));
            }
            total += gh * gw;
            merged_grids.push((1, gh / k, gw / k));
        }
        let patch_in = self.config.patch_in_features();
        if total == 0 || batch.patch_values.len() != total * patch_in { return Err(Error::Config("Gemma4V patch_values length mismatch".into())); }
        let mut h = self.patch_embed.forward(ctx, &ctx.from_host_f32_as_bf16(&batch.patch_values, [total, patch_in])?)?;
        let (pos_tbl, stride, mut pos_add, mut tok) = (ctx.to_host_f32(self.pos_embed.as_tensor())?, self.config.position_embedding_size * h_dim, vec![0.0_f32; total * h_dim], 0usize);
        for &(_, gh, gw) in &batch.grid_thw {
            for y in 0..gh { for x in 0..gw { for c in 0..h_dim { pos_add[tok * h_dim + c] = pos_tbl[x * h_dim + c] + pos_tbl[stride + y * h_dim + c]; } tok += 1; }}
        }
        let pos_t = to_dtype(ctx, &ctx.from_host_f32(&pos_add, [total, h_dim])?, h.dtype())?;
        add_in_place(ctx, &mut h, &pos_t)?;

        let ((rope_x, rope_y), half) = (build_gemma4v_2d_rope_tables(ctx, &batch.grid_thw, d, self.config.rope_theta)?, d / 2);
        for (idx, blk) in self.blocks.iter().enumerate() {
            let hn = blk.input_layernorm.forward(ctx, &h)?;
            let q0 = blk.q_norm.forward(ctx, &blk.q_proj.forward(ctx, &hn)?.view([1, total, heads, d])?)?;
            let k0 = blk.k_norm.forward(ctx, &blk.k_proj.forward(ctx, &hn)?.view([1, total, heads, d])?)?;
            let v = blk.v_norm.forward(ctx, &blk.v_proj.forward(ctx, &hn)?.view([1, total, heads, d])?)?;
            let (mut qx, mut qy) = (contiguous(ctx, &q0.narrow(3, 0, half)?)?, contiguous(ctx, &q0.narrow(3, half, half)?)?);
            let (mut kx, mut ky) = (contiguous(ctx, &k0.narrow(3, 0, half)?)?, contiguous(ctx, &k0.narrow(3, half, half)?)?);
            rope_x.apply_qk_in_place(ctx, &mut qx, &mut kx, None, None)?;
            rope_y.apply_qk_in_place(ctx, &mut qy, &mut ky, None, None)?;
            let (q, kr) = (cat(ctx, &[&qx, &qy], 3)?, cat(ctx, &[&kx, &ky], 3)?);
            let spec = || AttnSpec::new().with_layer(idx).with_causal(false).with_scale(1.0).with_ulysses(UlyssesMode::Disabled);
            let attn_out = if batch.grid_thw.len() == 1 { blk.attn.forward(ctx, &q, &kr, &v, spec())? } else {
                let (mut chunks, mut off) = (Vec::new(), 0usize);
                for &(_, gh, gw) in &batch.grid_thw {
                    let n = gh * gw;
                    let sl = |t: &Tensor| contiguous(ctx, &t.narrow(1, off, n)?);
                    chunks.push(blk.attn.forward(ctx, &sl(&q)?, &sl(&kr)?, &sl(&v)?, spec())?);
                    off += n;
                }
                cat(ctx, &chunks.iter().collect::<Vec<_>>(), 1)?
            };
            add_in_place(ctx, &mut h, &blk.post_attention_layernorm.forward(ctx, &blk.o_proj.forward(ctx, &attn_out.view([total, h_dim])?)?)?)?;
            let fn_in = blk.pre_feedforward_layernorm.forward(ctx, &h)?;
            let act = mul(ctx, &gelu_tanh(ctx, &blk.gate_proj.forward(ctx, &fn_in)?)?, &blk.up_proj.forward(ctx, &fn_in)?)?;
            add_in_place(ctx, &mut h, &blk.post_feedforward_layernorm.forward(ctx, &blk.down_proj.forward(ctx, &act)?)?)?;
        }

        let (h_f32, n_pooled, scale) = (ctx.to_host_f32(&h)?, merged_grids.iter().map(|&(_, oh, ow)| oh * ow).sum::<usize>(), (h_dim as f32).sqrt() / ((k * k) as f32));
        let (mut pooled, mut src_base, mut dst_tok) = (vec![0.0_f32; n_pooled * h_dim], 0usize, 0usize);
        for &(_, gh, gw) in &batch.grid_thw {
            for oh in 0..(gh / k) { for ow in 0..(gw / k) {
                let dst = &mut pooled[dst_tok * h_dim..(dst_tok + 1) * h_dim];
                for ky in 0..k { for kx in 0..k { let s = &h_f32[(src_base + (oh * k + ky) * gw + ow * k + kx) * h_dim..]; for c in 0..h_dim { dst[c] += s[c]; } }}
                for v in dst.iter_mut() { *v *= scale; }
                dst_tok += 1;
            }}
            src_base += gh * gw;
        }
        if let (Some(b_w), Some(s_w)) = (&self.std_bias, &self.std_scale) {
            let (bias, sc) = (ctx.to_host_f32(b_w.as_tensor())?, ctx.to_host_f32(s_w.as_tensor())?);
            for row in pooled.chunks_exact_mut(h_dim) { for c in 0..h_dim { row[c] = (row[c] - bias[c]) * sc[c]; } }
        }
        let normed = self.pre_proj_norm.forward(ctx, &ctx.from_host_f32_as_bf16(&pooled, [n_pooled, h_dim])?)?;
        Ok(VisionEncodeOutput { visual_embeds: self.embedding_projection.forward(ctx, &normed)?, deepstack_features: Vec::new(), merged_grids })
    }

    pub fn encode_images(&self, ctx: &StepCtx, images: &[VisionRgbImage], max_soft_tokens: Option<usize>) -> Result<VisionEncodeOutput> {
        self.encode_patches(ctx, &preprocess_gemma4v_images(images, &self.config, max_soft_tokens)?.patch_batch)
    }
    pub fn encode_image(&self, ctx: &StepCtx, image: &VisionRgbImage, max_soft_tokens: Option<usize>) -> Result<VisionEncodeOutput> {
        self.encode_images(ctx, std::slice::from_ref(image), max_soft_tokens)
    }
}

/// Assemble a [`VisionPrefillInjection`] replacing `<|image|>` placeholder tokens.
pub fn build_gemma4v_prefill_injection(token_ids: &[u32], image_token_id: u32, vis_out: VisionEncodeOutput) -> Result<VisionPrefillInjection> {
    let indices: Vec<usize> = token_ids.iter().enumerate().filter_map(|(i, &t)| (t == image_token_id).then_some(i)).collect();
    if indices.len() != vis_out.visual_embeds.dim(0)? {
        return Err(Error::Config(format!("Gemma4V injection found {} <|image|> tokens, expected {}", indices.len(), vis_out.visual_embeds.dim(0)?)));
    }
    Ok(VisionPrefillInjection { visual_embeds: vis_out.visual_embeds, merged_grids: vis_out.merged_grids, image_pad_indices: indices, mrope_positions: None, deepstack_features: Vec::new() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use cozytensors::format::Config;
    use strassen::{QuantLane, SmArch, engine::Engine};
    use crate::vision::write_test_cozy_folder;

    fn tiny_cfg() -> Gemma4VisionConfig {
        Gemma4VisionConfig {
            hidden_size: 4, intermediate_size: 8, num_hidden_layers: 1, num_attention_heads: 1,
            head_dim: 4, patch_size: 2, position_embedding_size: 8, pooling_kernel_size: 2,
            out_hidden_size: 6, rms_norm_eps: 1e-6, rope_theta: 100.0, use_clipped_linears: true, standardize: true, default_output_length: 16,
        }
    }

    fn build_gemma4v_gguf(cfg: &Gemma4VisionConfig, tensors: &[(String, Vec<u64>, Vec<f32>)]) -> Vec<u8> {
        let mut buf = Vec::from(*b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        let kvs = [
            ("clip.vision.embedding_length", 4u32, (cfg.hidden_size as u32).to_le_bytes()),
            ("clip.vision.feed_forward_length", 4, (cfg.intermediate_size as u32).to_le_bytes()),
            ("clip.vision.block_count", 4, (cfg.num_hidden_layers as u32).to_le_bytes()),
            ("clip.vision.attention.head_count", 4, (cfg.num_attention_heads as u32).to_le_bytes()),
            ("clip.vision.projection_dim", 4, (cfg.out_hidden_size as u32).to_le_bytes()),
            ("clip.vision.patch_size", 4, (cfg.patch_size as u32).to_le_bytes()),
            ("clip.vision.projector.scale_factor", 4, (cfg.pooling_kernel_size as u32).to_le_bytes()),
            ("clip.vision.attention.layer_norm_epsilon", 6, cfg.rms_norm_eps.to_le_bytes()),
        ];
        buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, ty, v) in kvs { buf.extend_from_slice(&(k.len() as u64).to_le_bytes()); buf.extend_from_slice(k.as_bytes()); buf.extend_from_slice(&ty.to_le_bytes()); buf.extend_from_slice(&v); }
        let mut data = Vec::new();
        for (name, ne, vals) in tensors {
            data.resize(data.len().next_multiple_of(32), 0);
            let off = data.len() as u64;
            for &v in vals { data.extend_from_slice(&v.to_le_bytes()); }
            buf.extend_from_slice(&(name.len() as u64).to_le_bytes()); buf.extend_from_slice(name.as_bytes());
            buf.extend_from_slice(&(ne.len() as u32).to_le_bytes());
            for &d in ne { buf.extend_from_slice(&d.to_le_bytes()); }
            buf.extend_from_slice(&0u32.to_le_bytes()); buf.extend_from_slice(&off.to_le_bytes());
        }
        buf.resize(buf.len().next_multiple_of(32), 0);
        buf.extend_from_slice(&data);
        buf
    }

    #[test]
    fn gemma4v_forward_clipped_linear_and_patch_projection() {
        let eng = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(Arc::clone(&eng), 8 * 1024 * 1024).unwrap();
        let cfg = tiny_cfg();
        let tower = Gemma4VisionTower::load(cfg.clone(), &WeightLoader::synthetic_on(Arc::clone(&eng), QuantLane::Bf16, 42)).unwrap();
        let out = tower.encode_image(&ctx, &VisionRgbImage::new(4, 8, (0..96).map(|i| ((i * 29 + 17) % 256) as u8).collect()).unwrap(), Some(16)).unwrap();
        assert_eq!(out.visual_embeds.shape(), &[2, cfg.out_hidden_size]);
        assert_eq!(out.merged_grids, vec![(1, 2, 1)]);
        let vals = ctx.to_host_f32(&out.visual_embeds).unwrap();
        assert!(vals.iter().all(|v| v.is_finite()) && vals.iter().any(|&v| v.abs() > 1e-4));
        let inj = build_gemma4v_prefill_injection(&[1, 255, 255, 2], 255, out).unwrap();
        assert_eq!(inj.image_pad_indices, vec![1, 2]);
        assert!(inj.mrope_positions.is_none());
        let planar = patch_rgb_hwc_to_planar(&(0..24).map(|i| i as f32).collect::<Vec<_>>(), 2, 2).unwrap();
        assert_eq!(&planar[..12], &[0.0, 3.0, 6.0, 9.0, 1.0, 4.0, 7.0, 10.0, 2.0, 5.0, 8.0, 11.0]);
        let w = ctx.from_host_f32_as_bf16(&[1.0, 1.0, 2.0, -1.0], [2, 2]).unwrap();
        let cl = Gemma4ClippableLinear {
            linear: WeightLoader::from_persistent_tensors(BTreeMap::from([("p.weight".into(), w)])).linear_no_quant("p", 2, 2).unwrap(),
            bounds: Some(ClipBounds { input_min: -1.0, input_max: 2.0, output_min: -0.5, output_max: 2.5 }),
        };
        let x = ctx.from_host_f32_as_bf16(&[5.0, -3.0], [1, 2]).unwrap();
        let y = ctx.to_host_f32(&cl.forward(&ctx, &x).unwrap()).unwrap();
        assert!((y[0] - 1.0).abs() < 1e-2 && (y[1] - 2.5).abs() < 1e-2 && ctx.to_host_f32(&x).unwrap() == vec![5.0, -3.0]);
    }

    #[test]
    fn gemma4v_cozytensors_and_mmproj_key_resolution_parity() {
        let ctx = StepCtx::with_engine(Engine::cpu(SmArch::Sm89), 8 * 1024 * 1024).unwrap();
        let cfg = tiny_cfg();
        assert_eq!(map_gemma4v_tensor_key("model.vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight"), Some(("layers.0.self_attn.q_proj.weight".into(), false)));
        assert_eq!(map_gemma4v_tensor_key("v.blk.0.attn_q.weight"), Some(("layers.0.self_attn.q_proj.weight".into(), false)));
        assert_eq!(map_gemma4v_tensor_key("model.vision_tower.patch_embedder.input_proj.weight"), Some(("patch_embedder.input_proj.weight".into(), true)));
        let patch_hwc: Vec<f32> = (0..48).map(|i| ((i as f32) - 24.0) * 0.05).collect();
        let (pos, proj) = ((0..64).map(|i| (i as f32) * 0.01).collect::<Vec<_>>(), (0..24).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect::<Vec<_>>());
        let (std_b, std_s) = (vec![0.1, -0.2, 0.3, -0.1], vec![1.1, 0.9, 1.05, 0.95]);
        let mut cozy = vec![
            ("model.vision_tower.patch_embedder.input_proj.weight".into(), vec![4, 12], patch_hwc.clone()),
            ("model.vision_tower.patch_embedder.position_embedding_table".into(), vec![2, 8, 4], pos.clone()),
            ("model.embed_vision.embedding_projection.weight".into(), vec![6, 4], proj.clone()),
            ("model.vision_tower.std_bias".into(), vec![4], std_b.clone()), ("model.vision_tower.std_scale".into(), vec![4], std_s.clone()),
        ];
        let mut gguf = vec![
            ("v.patch_embd.weight".into(), vec![2, 2, 3, 4], patch_rgb_hwc_to_planar(&patch_hwc, 4, 2).unwrap()),
            ("v.position_embd.weight".into(), vec![4, 8, 2], pos), ("mm.input_projection.weight".into(), vec![4, 6], proj),
            ("v.std_bias".into(), vec![4], std_b), ("v.std_scale".into(), vec![4], std_s),
        ];
        for (hf, gg) in [("input_layernorm", "ln1"), ("pre_feedforward_layernorm", "ln2"), ("post_attention_layernorm", "attn_post_norm"), ("post_feedforward_layernorm", "ffn_post_norm"), ("self_attn.q_norm", "attn_q_norm"), ("self_attn.k_norm", "attn_k_norm")] {
            cozy.push((format!("model.vision_tower.encoder.layers.0.{hf}.weight"), vec![4], vec![1.0; 4]));
            gguf.push((format!("v.blk.0.{gg}.weight"), vec![4], vec![1.0; 4]));
        }
        for (hf, gg, r, c) in [("self_attn.q_proj", "attn_q", 4, 4), ("self_attn.k_proj", "attn_k", 4, 4), ("self_attn.v_proj", "attn_v", 4, 4), ("self_attn.o_proj", "attn_out", 4, 4), ("mlp.gate_proj", "ffn_gate", 8, 4), ("mlp.up_proj", "ffn_up", 8, 4), ("mlp.down_proj", "ffn_down", 4, 8)] {
            let w: Vec<f32> = (0..r * c).map(|i| ((i as f32) * 0.07).sin() * 0.25).collect();
            cozy.push((format!("model.vision_tower.encoder.layers.0.{hf}.linear.weight"), vec![r as u64, c as u64], w.clone()));
            gguf.push((format!("v.blk.0.{gg}.weight"), vec![c as u64, r as u64], w));
            for (b, v) in [("input_min", -3.0), ("input_max", 3.0), ("output_min", -4.0), ("output_max", 4.0)] {
                cozy.push((format!("model.vision_tower.encoder.layers.0.{hf}.{b}"), vec![], vec![v]));
                gguf.push((format!("v.blk.0.{gg}.{b}"), vec![1], vec![v]));
            }
        }
        let mut comp_cfg = Config::new();
        comp_cfg.insert("text_config".into(), serde_json::json!({ "hidden_size": 6 }));
        comp_cfg.insert("vision_config".into(), serde_json::json!({
            "hidden_size": 4, "intermediate_size": 8, "num_hidden_layers": 1, "num_attention_heads": 1, "head_dim": 4,
            "patch_size": 2, "position_embedding_size": 8, "pooling_kernel_size": 2, "use_clipped_linears": true, "standardize": true
        }));
        let refs: Vec<(&str, Vec<u64>, &[f32])> = cozy.iter().map(|(k, s, v)| (k.as_str(), s.clone(), v.as_slice())).collect();
        let (dir, ck) = write_test_cozy_folder("gemma4v", comp_cfg, &refs, &[]);
        let img = VisionRgbImage::new(4, 4, (0..48).map(|i| (i * 5) as u8).collect()).unwrap();
        let from_cozy = Gemma4VisionTower::load_from_cozytensors(&ctx, &ck, Some("model")).unwrap();
        let from_gguf = Gemma4VisionTower::load_from_mmproj_bytes(&ctx, &build_gemma4v_gguf(&cfg, &gguf)).unwrap();
        let y_cozy = ctx.to_host_f32(&from_cozy.encode_image(&ctx, &img, None).unwrap().visual_embeds).unwrap();
        let y_gguf = ctx.to_host_f32(&from_gguf.encode_image(&ctx, &img, None).unwrap().visual_embeds).unwrap();
        assert_eq!(y_cozy.len(), 6);
        assert_eq!(y_cozy, y_gguf);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
