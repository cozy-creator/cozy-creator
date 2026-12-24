//! Qwen-Image 2.1 (`QwenImage21Transformer2DModel`) 4 MP DiT authored purely on
//! `strassen::prelude::*` `#[entrypoint]` + `req.sample` + `Ops<'g>`, `qwen_lm::qwen3_vl`,
//! and unified `strassen_components::vae::qwen_image_net` with ZERO `ModelPlugin` / `ModelSession`.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod entrypoints;
pub mod model;
pub mod pdd;

pub use entrypoints::{
    GENERATE, GENERATE_REGISTRATION, GENERATE_TURBO, GENERATE_TURBO_REGISTRATION, IMAGE,
    IMAGE_REGISTRATION, QWEN2_MAX_REFERENCES, QWEN2_OUTPAINT_BLEND, QWEN2_OUTPAINT_STRATEGY,
    QWEN2_UPSCALE_MAX_EXTRA_REFERENCES, QWEN_IMAGE_2_SYS_PREFIX, Qwen2ResolvedLayout,
    Qwen2ResolvedRef, UPSCALE, UPSCALE_REGISTRATION, calculate_qwen2_reference_dimensions,
    default_steps, estimate_qwen2_text_tokens, format_qwen_image_2_prompt, package,
    qwen_image_2_encode, qwen_image_2_raw_encode, qwen_image_2_taps,
    qwen_image_2_text_encode_request, qwen2_latent_noise_spec,
    resolve_qwen_image_2_size,
};
pub use model::{forward_prefix, forward_step};
pub use pdd::{
    LoadedComposedAdapters, LoadedPddOverlay, QWEN2_PDD_HEADS_KEY, QWEN2_PDD_SLOT,
    load_composed_view_adapters, load_lora_from_checkpoint, load_pdd_overlay_from_checkpoint,
};
pub use strassen_components::vae::qwen_image::{
    QWEN2_VAE_SCALE_FACTOR, QwenImage21VaeConfig, postprocess_decoded_nchw_f32,
};
pub use strassen_model::{PddPlan, read_pdd_plan};

use serde::{Deserialize, Serialize};
use strassen::diffusion::quantize_bf16;
use strassen::models::{BlockGroupSpec, DitArchitecture, ExpectedTensor};
use strassen::prelude::{NdRope, NdRopeTables, RopeAxisSpec, RopeLayout};
use strassen::manifest::WeightManifest;
use tensorfs::format::Component;

pub const QWEN2_SIZE_MULTIPLE: u32 = 32;
pub const QWEN2_IMG_TOKENS_PER_SLOT: usize = 4;
pub const QWEN2_ROPE_THETA: f64 = 10000.0;
pub const QWEN2_ROPE_AXES_DIMS: [usize; 3] = [16, 56, 56];
pub const QWEN2_ROPE_POS_POSITIONS: usize = 8192;
pub const QWEN2_ROPE_NEG_POSITIONS: usize = 1024;
pub const QWEN2_DEFAULT_STEPS: usize = 40;
pub const QWEN2_NORM_EPS: f32 = 1e-6;
pub const QWEN2_TIMESTEP_TIME_FACTOR: f64 = 1000.0;
pub const QWEN2_EXPECTED_TRANSFORMER_TENSORS: usize = 297;
pub const QWEN2_FUN_ACC_SIGMAS: [f64; 5] = [
    1.0,
    0.916_986_703_872_680_7,
    0.786_157_906_055_450_4,
    0.549_490_988_254_547_1,
    0.0,
];

#[derive(Debug, thiserror::Error)]
pub enum QwenImage2Error {
    #[error("invalid Qwen-Image 2.1 configuration: {0}")]
    Config(String),
    #[error("invalid Qwen-Image 2.1 layout / M-RoPE input: {0}")]
    Layout(String),
    #[error("invalid PDD turbo plan: {0}")]
    Pdd(String),
    #[error("executor error: {0}")]
    Executor(#[from] strassen::Error),
    #[error("media error: {0}")]
    Media(#[from] strassen_media::MediaError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, QwenImage2Error>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum QwenImage2Variant {
    Base21,
    Custom,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QwenImage2Config {
    pub variant: QwenImage2Variant,
    pub patch_size: u64,
    pub in_channels: u64,
    pub out_channels: u64,
    pub num_layers: usize,
    pub num_attention_heads: u64,
    pub attention_head_dim: u64,
    pub context_in_dim: u64,
    pub timestep_embed_dim: u64,
    pub mlp_ratio: u64,
    pub axes_dims_rope: [usize; 3],
    pub eps: f32,
    pub causal_condition: bool,
}

impl QwenImage2Config {
    pub fn base_21() -> Self {
        Self {
            variant: QwenImage2Variant::Base21,
            patch_size: 1,
            in_channels: 64,
            out_channels: 64,
            num_layers: 32,
            num_attention_heads: 32,
            attention_head_dim: 128,
            context_in_dim: 4096,
            timestep_embed_dim: 256,
            mlp_ratio: 3,
            axes_dims_rope: QWEN2_ROPE_AXES_DIMS,
            eps: QWEN2_NORM_EPS,
            causal_condition: true,
        }
    }

    #[inline]
    pub fn hidden_dim(&self) -> u64 {
        self.num_attention_heads * self.attention_head_dim
    }
    #[inline]
    pub fn mlp_hidden_dim(&self) -> u64 {
        self.hidden_dim() * self.mlp_ratio
    }
    #[inline]
    pub fn packed_in_channels(&self) -> u64 {
        self.in_channels * self.patch_size * self.patch_size
    }
    #[inline]
    pub fn packed_out_channels(&self) -> u64 {
        self.out_channels * self.patch_size * self.patch_size
    }

    pub fn from_component(component: &Component) -> Result<Self> {
        let mut cfg = Self::base_21();
        let json: serde_json::Value = component
            .config_as()
            .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));
        let get_u64 = |k: &str| json.get(k).and_then(serde_json::Value::as_u64);
        let (mut max_blk, mut img_h, mut img_c, mut out_c) = (None, None, None, None);
        let (mut txt_c, mut t_c, mut hd_norm, mut ratio_out) = (None, None, None, None);

        for t in &component.tensors {
            let key = strassen::weights::canonical_component_tensor_key(component, &t.key);
            if let Some(rest) = key.strip_prefix("transformer_blocks.")
                && let Some((idx_s, _)) = rest.split_once('.')
                && let Ok(idx) = idx_s.parse::<usize>()
            {
                max_blk = Some(max_blk.map_or(idx, |m: usize| m.max(idx)));
            }
            match key.as_ref() {
                "img_in.weight" if t.shape.len() == 2 => {
                    img_h = Some(t.shape[0]);
                    img_c = Some(t.shape[1]);
                }
                "proj_out.weight" if t.shape.len() == 2 => out_c = Some(t.shape[0]),
                "txt_in.in_layer.weight" if t.shape.len() == 2 => txt_c = Some(t.shape[1]),
                "time_text_embed.timestep_embedder.linear_1.weight" if t.shape.len() == 2 => {
                    t_c = Some(t.shape[1]);
                }
                "transformer_blocks.0.attn.norm_q.weight" if t.shape.len() == 1 => {
                    hd_norm = Some(t.shape[0]);
                }
                "transformer_blocks.0.img_mlp.out.weight"
                    if t.shape.len() == 2
                        && t.shape[0] > 0
                        && t.shape[1].is_multiple_of(t.shape[0]) =>
                {
                    ratio_out = Some(t.shape[1] / t.shape[0]);
                }
                _ => {}
            }
        }

        if let Some(v) = get_u64("patch_size") {
            cfg.patch_size = v;
        }
        let p2 = cfg.patch_size.saturating_mul(cfg.patch_size).max(1);
        if let Some(v) = get_u64("in_channels").or_else(|| img_c.map(|c| c / p2)) {
            cfg.in_channels = v;
        }
        cfg.out_channels = get_u64("out_channels")
            .or_else(|| out_c.map(|c| c / p2))
            .unwrap_or(cfg.in_channels);
        if let Some(v) = get_u64("context_in_dim").or(txt_c) {
            cfg.context_in_dim = v;
        }
        if let Some(v) = t_c {
            cfg.timestep_embed_dim = v;
        }
        if let Some(v) = get_u64("attention_head_dim").or(hd_norm) {
            cfg.attention_head_dim = v;
        }
        if let Some(v) = get_u64("num_attention_heads") {
            cfg.num_attention_heads = v;
        } else if let Some(hidden) = img_h {
            if cfg.attention_head_dim == 0 || !hidden.is_multiple_of(cfg.attention_head_dim) {
                return Err(QwenImage2Error::Config(format!(
                    "img_in hidden_dim ({hidden}) not divisible by head_dim ({})",
                    cfg.attention_head_dim
                )));
            }
            cfg.num_attention_heads = hidden / cfg.attention_head_dim;
        }
        if let Some(v) = get_u64("num_layers").or_else(|| max_blk.map(|m| (m + 1) as u64)) {
            cfg.num_layers = v as usize;
        }
        if let Some(v) = get_u64("mlp_ratio").or(ratio_out) {
            cfg.mlp_ratio = v;
        }
        if let Some(axes) = json
            .get("axes_dims_rope")
            .and_then(serde_json::Value::as_array)
            && axes.len() == 3
            && let (Some(a0), Some(a1), Some(a2)) =
                (axes[0].as_u64(), axes[1].as_u64(), axes[2].as_u64())
        {
            cfg.axes_dims_rope = [a0 as usize, a1 as usize, a2 as usize];
        }
        if let Some(eps) = json.get("eps").and_then(serde_json::Value::as_f64) {
            cfg.eps = eps as f32;
        }
        if let Some(cc) = json
            .get("causal_condition")
            .and_then(serde_json::Value::as_bool)
        {
            cfg.causal_condition = cc;
        }
        if !cfg.causal_condition {
            return Err(QwenImage2Error::Config(
                "Qwen-Image 2.1 requires `causal_condition: true`".into(),
            ));
        }
        if cfg.num_layers == 0 || cfg.hidden_dim() == 0 || cfg.attention_head_dim == 0 {
            return Err(QwenImage2Error::Config(
                "invalid QwenImage21Transformer2DModel dimensions in checkpoint".into(),
            ));
        }
        let rope_sum: usize = cfg.axes_dims_rope.iter().sum();
        if rope_sum as u64 != cfg.attention_head_dim && json.get("axes_dims_rope").is_none() {
            let hd = cfg.attention_head_dim as usize;
            if hd.is_multiple_of(2) {
                let f = ((hd / 8) & !1).max(2);
                let rem = hd.saturating_sub(f);
                let h = (rem / 2) & !1;
                cfg.axes_dims_rope = [f, h, rem.saturating_sub(h)];
            }
        }
        let base = Self::base_21();
        cfg.variant = if cfg.patch_size == base.patch_size
            && cfg.in_channels == base.in_channels
            && cfg.out_channels == base.out_channels
            && cfg.num_layers == base.num_layers
            && cfg.num_attention_heads == base.num_attention_heads
            && cfg.attention_head_dim == base.attention_head_dim
            && cfg.context_in_dim == base.context_in_dim
            && cfg.timestep_embed_dim == base.timestep_embed_dim
            && cfg.mlp_ratio == base.mlp_ratio
            && cfg.axes_dims_rope == base.axes_dims_rope
        {
            QwenImage2Variant::Base21
        } else {
            QwenImage2Variant::Custom
        };
        Ok(cfg)
    }
}

pub fn looks_like_qwen_image_2_component(component: &Component) -> bool {
    let has = |k: &str| strassen::weights::resolve_component_tensor(component, k).is_some();
    has("img_in.weight")
        && has("modulation.1.weight")
        && has("txt_in.text_norm.weight")
        && has("transformer_blocks.0.img_mlp.gate_layer.weight")
}

pub(crate) fn is_quantizable_block_linear(key: &str) -> bool {
    key.starts_with("transformer_blocks.")
        && (key.ends_with(".attn.to_q.weight")
            || key.ends_with(".attn.to_k.weight")
            || key.ends_with(".attn.to_v.weight")
            || key.ends_with(".attn.to_out.0.weight")
            || key.ends_with(".img_mlp.gate_layer.weight")
            || key.ends_with(".img_mlp.proj.weight")
            || key.ends_with(".img_mlp.out.weight"))
}

/// Qwen-Image 2.1 DiT model topology derived directly from recording `model::{forward_prefix,
/// forward_step}`.
#[derive(Debug, Clone)]
pub struct QwenImage2Model {
    pub config: QwenImage2Config,
}

impl QwenImage2Model {
    pub fn new(config: QwenImage2Config) -> Self {
        Self { config }
    }
    pub fn base_21() -> Self {
        Self::new(QwenImage2Config::base_21())
    }
    pub fn from_component(component: &Component) -> Result<Self> {
        Ok(Self::new(QwenImage2Config::from_component(component)?))
    }
    pub fn manifest(&self) -> WeightManifest {
        model::derive_manifest(&self.config).expect("valid QwenImage2Config manifest")
    }
}

impl DitArchitecture for QwenImage2Model {
    fn family(&self) -> &'static str {
        "qwen-image-2"
    }
    fn variant_name(&self) -> String {
        match self.config.variant {
            QwenImage2Variant::Base21 => "qwen-image-2.1".into(),
            QwenImage2Variant::Custom => format!(
                "qwen-image-2.1-custom-{}l-h{}",
                self.config.num_layers,
                self.config.hidden_dim()
            ),
        }
    }
    fn component_name(&self) -> &'static str {
        "transformer"
    }
    fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        self.manifest().to_expected_tensors()
    }
    fn block_groups(&self) -> Vec<BlockGroupSpec> {
        self.manifest().to_block_group_specs()
    }
}

// ============================================================================
// Interleaved 3-Axis M-RoPE (`NdRope`) & Block-Causal Token Metadata
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixSegment {
    pub start: usize,
    pub end: usize,
    pub is_text: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenMetadata {
    pub image_ids: Vec<i32>,
    pub target_token_mask: Vec<bool>,
    pub prefix_len: usize,
    pub prefix_segments: Vec<PrefixSegment>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrefixScatterRun {
    Text { src_start: usize, len: usize },
    ReferenceImage { src_start: usize, len: usize },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Qwen2JointLayout {
    pub expanded_image_mask: Vec<bool>,
    pub token_metadata: TokenMetadata,
    pub prefix_runs: Vec<PrefixScatterRun>,
    pub total_len: usize,
    pub prefix_len: usize,
    pub target_len: usize,
    pub reference_tokens: usize,
    pub rope: NdRopeTables,
}

pub fn expand_image_pad_mask(vlm_img_mask: &[bool]) -> Vec<bool> {
    let mut expanded = Vec::with_capacity(vlm_img_mask.len() * 2);
    for &is_img in vlm_img_mask {
        if is_img {
            expanded.extend([true; QWEN2_IMG_TOKENS_PER_SLOT]);
        } else {
            expanded.push(false);
        }
    }
    expanded
}

pub fn build_token_metadata(
    expanded_image_mask: &[bool],
    img_shapes: &[(u32, u32, u32)],
) -> Result<TokenMetadata> {
    if img_shapes.is_empty() {
        return Err(QwenImage2Error::Layout(
            "img_shapes must contain at least the target image".into(),
        ));
    }
    let image_positions: Vec<usize> = expanded_image_mask
        .iter()
        .enumerate()
        .filter_map(|(i, &b)| b.then_some(i))
        .collect();
    let block_lengths: Vec<usize> = img_shapes
        .iter()
        .map(|&(f, h, w)| (f as usize) * (h as usize) * (w as usize))
        .collect();
    let total_img: usize = block_lengths.iter().sum();
    if total_img != image_positions.len() {
        return Err(QwenImage2Error::Layout(format!(
            "img_shapes accounts for {total_img} image tokens, but expanded_image_mask marks {}",
            image_positions.len()
        )));
    }
    let seq_len = expanded_image_mask.len();
    let mut image_ids = vec![-1_i32; seq_len];
    let mut cursor = 0usize;
    for (block_id, &len) in block_lengths.iter().enumerate() {
        for &tok_idx in &image_positions[cursor..cursor + len] {
            image_ids[tok_idx] = block_id as i32;
        }
        cursor += len;
    }
    let target_len = *block_lengths.last().unwrap_or(&0);
    let mut target_token_mask = vec![false; seq_len];
    for &tok_idx in &image_positions[image_positions.len() - target_len..] {
        target_token_mask[tok_idx] = true;
    }
    let prefix_len = target_token_mask.iter().filter(|&&b| !b).count();
    let mut prefix_segments = Vec::new();
    if prefix_len > 0 {
        let mut start = 0usize;
        for idx in 1..=prefix_len {
            if idx == prefix_len || image_ids[idx] != image_ids[start] {
                prefix_segments.push(PrefixSegment {
                    start,
                    end: idx,
                    is_text: image_ids[start] < 0,
                });
                start = idx;
            }
        }
    }
    Ok(TokenMetadata {
        image_ids,
        target_token_mask,
        prefix_len,
        prefix_segments,
    })
}

/// Build 3-axis centered integer M-RoPE IDs with optional per-block `(h_offset, w_offset)`
/// spatial shifts (used by [`OutpaintStrategy::UnpaddedShiftedRope`]).
pub fn build_qwen2_rope_ids_with_offsets(
    img_shapes: &[(u32, u32, u32)],
    expanded_image_mask: &[bool],
    spatial_offsets: &[(i32, i32)],
) -> Result<Vec<[i32; 3]>> {
    let total_len = expanded_image_mask.len();
    let mut frame_index = Vec::with_capacity(total_len);
    let (mut img_h, mut img_w) = (Vec::new(), Vec::new());
    let (mut cursor, mut position) = (0usize, 0i32);

    for (block_idx, &(_f, h, w)) in img_shapes.iter().enumerate() {
        let block_start = expanded_image_mask[cursor..]
            .iter()
            .position(|&b| b)
            .map(|rel| cursor + rel)
            .ok_or_else(|| {
                QwenImage2Error::Layout(format!(
                    "expected image block ({h}x{w}) at or after token {cursor}, none found"
                ))
            })?;
        let text_len = block_start - cursor;
        for k in 0..text_len {
            frame_index.push(position + k as i32);
        }
        position += text_len as i32;
        let block_tokens = (h as usize) * (w as usize);
        if block_start + block_tokens > total_len {
            return Err(QwenImage2Error::Layout(format!(
                "image block ({h}x{w}) overflows expanded_image_mask (len {total_len})"
            )));
        }
        frame_index.resize(frame_index.len() + block_tokens, position);
        position += h.max(w) as i32;
        cursor = block_start + block_tokens;

        let (h_off, w_off) = spatial_offsets.get(block_idx).copied().unwrap_or((0, 0));
        let (h_i, w_i) = (h as i32, w as i32);
        for r in -(h_i - h_i / 2)..(h_i / 2) {
            for c in -(w_i - w_i / 2)..(w_i / 2) {
                img_h.push(r + h_off);
                img_w.push(c + w_off);
            }
        }
    }
    for k in 0..(total_len - cursor) {
        frame_index.push(position + k as i32);
    }
    if frame_index.len() != total_len
        || expanded_image_mask.iter().filter(|&&b| b).count() != img_h.len()
    {
        return Err(QwenImage2Error::Layout(
            "expanded_image_mask and img_shapes length mismatch".into(),
        ));
    }

    let mut coords = Vec::with_capacity(total_len);
    let mut ic = 0usize;
    for (tok, &is_img) in expanded_image_mask.iter().enumerate() {
        let f = frame_index[tok];
        let coord = if is_img {
            let c = [f, img_h[ic], img_w[ic]];
            ic += 1;
            c
        } else {
            [f, f, f]
        };
        if coord.iter().any(|&v| {
            v >= QWEN2_ROPE_POS_POSITIONS as i32 || v < -(QWEN2_ROPE_NEG_POSITIONS as i32)
        }) {
            return Err(QwenImage2Error::Layout(format!(
                "token {tok} coord {coord:?} out of QwenImage21Rope bounds [-{QWEN2_ROPE_NEG_POSITIONS}, {QWEN2_ROPE_POS_POSITIONS})"
            )));
        }
        coords.push(coord);
    }
    Ok(coords)
}

pub fn build_qwen2_rope_ids(
    img_shapes: &[(u32, u32, u32)],
    expanded_image_mask: &[bool],
) -> Result<Vec<[i32; 3]>> {
    build_qwen2_rope_ids_with_offsets(img_shapes, expanded_image_mask, &[])
}

pub fn build_joint_layout(
    prompt_len: usize,
    target_grid: (u32, u32),
    reference_grids: &[(u32, u32)],
    image_pad_mask: Option<&[bool]>,
    has_padded_tokens: bool,
    axes_dims: [usize; 3],
) -> Result<Qwen2JointLayout> {
    build_joint_layout_with_ref_offsets(
        prompt_len, target_grid, reference_grids, &[], image_pad_mask, has_padded_tokens, axes_dims,
    )
}

/// Build Qwen-Image 2.1 joint prefix+target layout with optional per-reference `(h_off, w_off)`
/// sub-rectangle RoPE offsets relative to the target grid's centered origin.
pub fn build_joint_layout_with_ref_offsets(
    prompt_len: usize,
    target_grid: (u32, u32),
    reference_grids: &[(u32, u32)],
    ref_spatial_offsets: &[(i32, i32)],
    image_pad_mask: Option<&[bool]>,
    has_padded_tokens: bool,
    axes_dims: [usize; 3],
) -> Result<Qwen2JointLayout> {
    let target_len = (target_grid.0 as usize) * (target_grid.1 as usize);
    if target_len == 0 || !target_len.is_multiple_of(QWEN2_IMG_TOKENS_PER_SLOT) {
        return Err(QwenImage2Error::Layout(format!(
            "target latent grid {target_grid:?} ({target_len} tokens) must be a non-zero multiple of {QWEN2_IMG_TOKENS_PER_SLOT}"
        )));
    }
    let mut reference_tokens = 0usize;
    for &(rh, rw) in reference_grids {
        let rt = (rh as usize) * (rw as usize);
        if rt == 0 || !rt.is_multiple_of(QWEN2_IMG_TOKENS_PER_SLOT) {
            return Err(QwenImage2Error::Layout(format!(
                "reference latent grid ({rh}, {rw}) ({rt} tokens) must be a non-zero multiple of {QWEN2_IMG_TOKENS_PER_SLOT}"
            )));
        }
        reference_tokens = reference_tokens
            .checked_add(rt)
            .ok_or_else(|| QwenImage2Error::Layout("reference token count overflow".into()))?;
    }
    if has_padded_tokens {
        return Err(QwenImage2Error::Layout(
            "padded prompt masks (`encoder_hidden_states_mask` with pad entries) are not supported"
                .into(),
        ));
    }

    let slots: Vec<bool> = match image_pad_mask {
        Some(mask) => {
            if mask.len() != prompt_len {
                return Err(QwenImage2Error::Layout(format!(
                    "image_pad_mask length ({}) != prompt_embeds length ({prompt_len})",
                    mask.len()
                )));
            }
            let mut slot_runs = Vec::new();
            let mut cursor = 0usize;
            while cursor < mask.len() {
                if mask[cursor] {
                    let start = cursor;
                    while cursor < mask.len() && mask[cursor] {
                        cursor += 1;
                    }
                    slot_runs.push(cursor - start);
                } else {
                    cursor += 1;
                }
            }
            if slot_runs.len() != reference_grids.len() {
                return Err(QwenImage2Error::Layout(format!(
                    "image_pad_mask has {} picture runs, but reference_grids has {} pictures",
                    slot_runs.len(),
                    reference_grids.len()
                )));
            }
            for (pic_idx, (&run_slots, &(rh, rw))) in
                slot_runs.iter().zip(reference_grids.iter()).enumerate()
            {
                let (vlm_tok, vae_tok) = (
                    run_slots * QWEN2_IMG_TOKENS_PER_SLOT,
                    (rh as usize) * (rw as usize),
                );
                if vlm_tok != vae_tok {
                    return Err(QwenImage2Error::Layout(format!(
                        "picture {}: image_pad_mask has {run_slots} slots ({vlm_tok} tokens), \
                         but VAE grid is {rh}×{rw} ({vae_tok} tokens)",
                        pic_idx + 1
                    )));
                }
            }
            mask.to_vec()
        }
        None => {
            if reference_tokens != 0 {
                return Err(QwenImage2Error::Layout(format!(
                    "reference_grids has {reference_tokens} tokens but image_pad_mask was omitted"
                )));
            }
            vec![false; prompt_len]
        }
    };

    let mut img_mask = Vec::with_capacity(slots.len() + target_len / QWEN2_IMG_TOKENS_PER_SLOT);
    img_mask.extend_from_slice(&slots);
    img_mask.resize(slots.len() + target_len / QWEN2_IMG_TOKENS_PER_SLOT, true);

    let expanded = expand_image_pad_mask(&img_mask);
    let mut img_shapes: Vec<(u32, u32, u32)> =
        reference_grids.iter().map(|&(h, w)| (1u32, h, w)).collect();
    img_shapes.push((1u32, target_grid.0, target_grid.1));

    let token_metadata = build_token_metadata(&expanded, &img_shapes)?;
    let total_len = expanded.len();
    let prefix_len = token_metadata.prefix_len;
    if prefix_len + target_len != total_len
        || token_metadata.target_token_mask[..prefix_len]
            .iter()
            .any(|&b| b)
        || token_metadata.target_token_mask[prefix_len..]
            .iter()
            .any(|&b| !b)
    {
        return Err(QwenImage2Error::Layout(
            "target image tokens must form a contiguous trailing block after prefix".into(),
        ));
    }

    let mut prefix_runs = Vec::new();
    let (mut i, mut ref_cursor) = (0usize, 0usize);
    while i < slots.len() {
        let is_img = slots[i];
        let start = i;
        while i < slots.len() && slots[i] == is_img {
            i += 1;
        }
        let run_slots = i - start;
        if is_img {
            let len = run_slots * QWEN2_IMG_TOKENS_PER_SLOT;
            prefix_runs.push(PrefixScatterRun::ReferenceImage {
                src_start: ref_cursor,
                len,
            });
            ref_cursor += len;
        } else {
            prefix_runs.push(PrefixScatterRun::Text {
                src_start: start,
                len: run_slots,
            });
        }
    }

    let mut block_offsets = Vec::with_capacity(img_shapes.len());
    for i in 0..reference_grids.len() {
        block_offsets.push(ref_spatial_offsets.get(i).copied().unwrap_or((0, 0)));
    }
    block_offsets.push((0, 0));
    let coords_f32: Vec<[f32; 3]> =
        build_qwen2_rope_ids_with_offsets(&img_shapes, &expanded, &block_offsets)?
            .into_iter()
            .map(|[f, h, w]| [f as f32, h as f32, w as f32])
            .collect();
    let axes = [
        RopeAxisSpec::new(axes_dims[0], QWEN2_ROPE_THETA),
        RopeAxisSpec::new(axes_dims[1], QWEN2_ROPE_THETA),
        RopeAxisSpec::new(axes_dims[2], QWEN2_ROPE_THETA),
    ];
    let rope = NdRope::tables(&axes, &coords_f32, RopeLayout::Interleaved)
        .map_err(|e| QwenImage2Error::Layout(e.to_string()))?;

    Ok(Qwen2JointLayout {
        expanded_image_mask: expanded,
        token_metadata,
        prefix_runs,
        total_len,
        prefix_len,
        target_len,
        reference_tokens,
        rope,
    })
}

// ============================================================================
// Shifted Flow-Matching Schedule & Fun-Acc 4-Step PDD Plan
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimeShiftType {
    Exponential,
    Linear,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QwenImage2SchedulerConfig {
    pub num_train_timesteps: f64,
    pub base_image_seq_len: usize,
    pub max_image_seq_len: usize,
    pub base_shift: f64,
    pub max_shift: f64,
    pub use_dynamic_shifting: bool,
    pub shift: f64,
    pub shift_terminal: Option<f64>,
    pub time_shift_type: TimeShiftType,
}

impl QwenImage2SchedulerConfig {
    pub fn base_21() -> Self {
        Self {
            num_train_timesteps: 1000.0,
            base_image_seq_len: 256,
            max_image_seq_len: 8192,
            base_shift: 0.5,
            max_shift: 0.9,
            use_dynamic_shifting: true,
            shift: 1.0,
            shift_terminal: Some(0.02),
            time_shift_type: TimeShiftType::Exponential,
        }
    }
}

pub fn build_qwen2_schedule(
    cfg: &QwenImage2SchedulerConfig,
    steps: usize,
    image_seq_len: usize,
) -> Vec<f64> {
    let shift = if cfg.use_dynamic_shifting {
        strassen::diffusion::FlowMatchShiftKind::SeqLinear {
            base_len: cfg.base_image_seq_len,
            max_len: cfg.max_image_seq_len,
            base: cfg.base_shift,
            max: cfg.max_shift,
            exponential: cfg.time_shift_type == TimeShiftType::Exponential,
        }
    } else if (cfg.shift - 1.0).abs() > f64::EPSILON {
        strassen::diffusion::FlowMatchShiftKind::Rational(cfg.shift)
    } else {
        strassen::diffusion::FlowMatchShiftKind::None
    };
    strassen::diffusion::FlowMatch {
        grid: strassen::diffusion::FlowMatchGrid::DiffusersLinspace,
        shift,
        terminal: cfg.shift_terminal,
        append_zero: true,
        precision: strassen::diffusion::FlowMatchPrecision::F64RoundedToF32,
    }
    .sigmas(steps, image_seq_len)
}

#[inline]
pub fn qwen2_model_timestep(sigma: f64) -> f32 {
    let t_bf16 = quantize_bf16((sigma * QWEN2_TIMESTEP_TIME_FACTOR) as f32);
    quantize_bf16(t_bf16 / (QWEN2_TIMESTEP_TIME_FACTOR as f32))
}

pub fn timestep_sinusoidal_bf16(values: &[f32], dim: usize) -> Vec<u8> {
    strassen::diffusion::sinusoidal_timestep_embedding_bf16(
        values,
        dim,
        strassen::diffusion::SinusoidalTimestepConfig::scaled_1000_f32_padded(),
    )
    .expect("qwen-image-2 timestep_sinusoidal_bf16 requires finite timesteps and non-zero dim")
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    #[test]
    fn qwen2_keys_and_shapes_match_tensorfs_family_100_percent() {
        let family_json: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tensorfs-tools/families/qwen-image-2.json"
        ))
        .expect("valid qwen-image-2.json family spec");
        let canonical: BTreeMap<String, Vec<u64>> =
            family_json["components"]["transformer"]["keys"]
                .as_array()
                .expect("transformer keys array")
                .iter()
                .map(|entry| {
                    let pair = entry.as_array().unwrap();
                    let shape = pair[1]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_u64().unwrap())
                        .collect();
                    (pair[0].as_str().unwrap().to_owned(), shape)
                })
                .collect();

        let model = QwenImage2Model::base_21();
        let expected = model.expected_tensors();
        assert_eq!(expected.len(), QWEN2_EXPECTED_TRANSFORMER_TENSORS);
        let rust_map: BTreeMap<String, Vec<u64>> =
            expected.into_iter().map(|t| (t.key, t.shape)).collect();
        assert_eq!(rust_map, canonical);
        assert_eq!(model.block_groups().len(), 1 + 32);
    }

    #[test]
    fn interleaved_mrope_and_block_causal_prefix_scatter_geometry() {
        let img_pad = [false, false, true, false];
        let layout = build_joint_layout(
            4,
            (2, 4),
            &[(2, 2)],
            Some(&img_pad),
            false,
            QWEN2_ROPE_AXES_DIMS,
        )
        .unwrap();
        assert_eq!(layout.prefix_len, 7);
        assert_eq!(layout.target_len, 8);
        assert_eq!(
            layout.token_metadata.prefix_segments,
            vec![
                PrefixSegment {
                    start: 0,
                    end: 2,
                    is_text: true
                },
                PrefixSegment {
                    start: 2,
                    end: 6,
                    is_text: false
                },
                PrefixSegment {
                    start: 6,
                    end: 7,
                    is_text: true
                },
            ]
        );
        assert_eq!(
            layout.prefix_runs,
            vec![
                PrefixScatterRun::Text {
                    src_start: 0,
                    len: 2
                },
                PrefixScatterRun::ReferenceImage {
                    src_start: 0,
                    len: 4
                },
                PrefixScatterRun::Text {
                    src_start: 3,
                    len: 1
                },
            ]
        );
        let ids =
            build_qwen2_rope_ids(&[(1, 2, 2), (1, 2, 4)], &layout.expanded_image_mask).unwrap();
        assert_eq!(ids[0], [0, 0, 0]);
        assert_eq!(ids[2], [2, -1, -1]);
        assert_eq!(ids[6], [4, 4, 4]);
        assert_eq!(ids[7], [5, -1, -2]);
        assert_eq!(ids[14], [5, 0, 1]);
        assert_eq!(layout.rope.seq_len, 15);
        for (&c, &s) in layout.rope.cos_f32.iter().zip(&layout.rope.sin_f32) {
            assert!((c * c + s * s - 1.0).abs() < 1e-5);
        }
    }
}
