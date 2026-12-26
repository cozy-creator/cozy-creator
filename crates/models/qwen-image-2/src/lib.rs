//! Qwen-Image 2.1 (`QwenImage21Transformer2DModel`) 4 MP DiT authored purely on
//! `strassen::prelude::*` `#[entrypoint]` + `req.sample` + `Ops<'g>`, `qwen_lm::qwen3_vl`,
//! and unified `strassen_components::vae::qwen_image_net`.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod entrypoints;
pub mod model;

pub use entrypoints::package;

use serde::{Deserialize, Serialize};
use strassen::diffusion::quantize_bf16;
use strassen::prelude::{NdRope, NdRopeTables, RopeAxisSpec, RopeLayout};
use tensorfs::format::{COZY_ARCH_QWEN_IMAGE_2_DIT, Component, Header, V2_REQUIRED_ERROR};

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

fn default_qwen_image_2_variant() -> QwenImage2Variant {
    QwenImage2Variant::Custom
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QwenImage2Config {
    #[serde(default = "default_qwen_image_2_variant")]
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

    /// Canonical variant label for this validated configuration.
    pub fn variant_name(&self) -> String {
        match self.variant {
            QwenImage2Variant::Base21 => "qwen-image-2.1".into(),
            QwenImage2Variant::Custom => format!(
                "qwen-image-2.1-custom-{}l-h{}",
                self.num_layers,
                self.hidden_dim()
            ),
        }
    }

    /// Deserialize and validate [`QwenImage2Config`] directly from a `cozytensors/2` component's
    /// canonical typed `config` JSON (zero tensor-shape heuristics, `tfs-324` Phase 3).
    pub fn from_config(component: &Component) -> Result<Self> {
        let mut cfg: Self = component.config_as().map_err(|e| {
            QwenImage2Error::Config(format!(
                "invalid QwenImage2Config in cozytensors/2 component {:?}: {e}",
                component.name
            ))
        })?;
        if !cfg.causal_condition {
            return Err(QwenImage2Error::Config(
                "Qwen-Image 2.1 requires `causal_condition: true`".into(),
            ));
        }
        if cfg.num_layers == 0 || cfg.hidden_dim() == 0 || cfg.attention_head_dim == 0 {
            return Err(QwenImage2Error::Config(
                "invalid QwenImage21Transformer2DModel dimensions in checkpoint config".into(),
            ));
        }
        let rope_sum: usize = cfg.axes_dims_rope.iter().sum();
        if rope_sum as u64 != cfg.attention_head_dim {
            return Err(QwenImage2Error::Config(format!(
                "axes_dims_rope {:?} sum ({rope_sum}) != attention_head_dim ({})",
                cfg.axes_dims_rope, cfg.attention_head_dim
            )));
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

    /// Validate a `cozytensors/2` header's `arch` tag (`cozy.qwen_image_2.dit/1`) and deserialize
    /// [`QwenImage2Config`] from `component_name`.
    pub fn from_v2_header(header: &Header, component_name: &str) -> Result<Self> {
        if !header.is_v2() {
            return Err(QwenImage2Error::Config(V2_REQUIRED_ERROR.to_owned()));
        }
        let arch = header.component_arch(component_name);
        if arch != Some(COZY_ARCH_QWEN_IMAGE_2_DIT) {
            return Err(QwenImage2Error::Config(format!(
                "component {component_name:?}: expected arch {COZY_ARCH_QWEN_IMAGE_2_DIT:?}, found {arch:?}"
            )));
        }
        let comp = header.component(component_name).ok_or_else(|| {
            QwenImage2Error::Config(format!("missing component {component_name:?}"))
        })?;
        Self::from_config(comp)
    }
}

#[cfg(test)]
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

fn build_token_metadata_with_lengths(
    expanded_image_mask: &[bool],
    block_lengths: &[usize],
) -> Result<TokenMetadata> {
    if block_lengths.is_empty() {
        return Err(QwenImage2Error::Layout(
            "img_shapes must contain at least the target image".into(),
        ));
    }
    let image_positions: Vec<usize> = expanded_image_mask
        .iter()
        .enumerate()
        .filter_map(|(i, &b)| b.then_some(i))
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

pub fn build_token_metadata(
    expanded_image_mask: &[bool],
    img_shapes: &[(u32, u32, u32)],
) -> Result<TokenMetadata> {
    let block_lengths: Vec<usize> = img_shapes
        .iter()
        .map(|&(f, h, w)| (f as usize) * (h as usize) * (w as usize))
        .collect();
    build_token_metadata_with_lengths(expanded_image_mask, &block_lengths)
}

/// Optional spatially compressed `(y, x)` coordinates for a single reference image (`None` =
/// uncompressed full integer grid; `Some(coords)` = compressed 1×1 / 2×2 centroid coords).
pub type CompressedRefCoords = Option<Vec<(f32, f32)>>;

/// Build 3-axis centered floating-point M-RoPE coordinates supporting spatially compressed
/// reference images (`cr-612`):
/// - Uncompressed blocks emit exact centered integer coordinates `-(h - h/2)..(h/2)`.
/// - Compressed reference blocks emit exact `y - (h - h/2)` / `x - (w - w/2)` coordinates
///   (exact integer match for 1×1 detail patches and exact `+0.5` midpoint for 2×2 pooled centroids).
/// - Every reference block advances the frame axis by `h.max(w)` using its ORIGINAL grid
///   dimensions so subsequent text, references, and target image tokens keep bit-identical M-RoPE.
fn build_qwen2_rope_coords_f32(
    img_shapes: &[(u32, u32, u32)],
    block_lengths: &[usize],
    expanded_image_mask: &[bool],
    spatial_offsets: &[(i32, i32)],
    ref_compressed_coords: Option<&[CompressedRefCoords]>,
) -> Result<Vec<[f32; 3]>> {
    if img_shapes.len() != block_lengths.len() {
        return Err(QwenImage2Error::Layout(format!(
            "img_shapes len ({}) != block_lengths len ({})",
            img_shapes.len(),
            block_lengths.len()
        )));
    }
    let total_len = expanded_image_mask.len();
    let mut frame_index = Vec::with_capacity(total_len);
    let (mut img_h, mut img_w) = (Vec::new(), Vec::new());
    let (mut cursor, mut position) = (0usize, 0i32);

    for (block_idx, (&(_f, h, w), &block_tokens)) in
        img_shapes.iter().zip(block_lengths.iter()).enumerate()
    {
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
        if block_start + block_tokens > total_len {
            return Err(QwenImage2Error::Layout(format!(
                "image block ({h}x{w}, {block_tokens} tokens) overflows expanded_image_mask (len {total_len})"
            )));
        }
        frame_index.resize(frame_index.len() + block_tokens, position);
        position += h.max(w) as i32;
        cursor = block_start + block_tokens;

        let (h_off, w_off) = spatial_offsets.get(block_idx).copied().unwrap_or((0, 0));
        let (h_i, w_i) = (h as i32, w as i32);
        let h_origin = (h_i - h_i / 2) as f32;
        let w_origin = (w_i - w_i / 2) as f32;

        let is_ref_block = block_idx + 1 < img_shapes.len();
        let compressed = is_ref_block
            .then(|| ref_compressed_coords.and_then(|s| s.get(block_idx)).and_then(|o| o.as_deref()))
            .flatten();
        if let Some(coords_yx) = compressed {
            if coords_yx.len() != block_tokens {
                return Err(QwenImage2Error::Layout(format!(
                    "compressed reference {block_idx} coords len ({}) != block_tokens ({block_tokens})",
                    coords_yx.len()
                )));
            }
            for &(y, x) in coords_yx {
                if !y.is_finite()
                    || !x.is_finite()
                    || y < 0.0
                    || x < 0.0
                    || y >= h as f32
                    || x >= w as f32
                {
                    return Err(QwenImage2Error::Layout(format!(
                        "compressed reference {block_idx} coord ({y}, {x}) out of grid bounds [0, {h})×[0, {w})"
                    )));
                }
                img_h.push(y - h_origin + h_off as f32);
                img_w.push(x - w_origin + w_off as f32);
            }
        } else {
            let expected = (h as usize) * (w as usize);
            if expected != block_tokens {
                return Err(QwenImage2Error::Layout(format!(
                    "uncompressed image block {block_idx} ({h}x{w}) expected {expected} tokens, got {block_tokens}"
                )));
            }
            for r in -(h_i - h_i / 2)..(h_i / 2) {
                for c in -(w_i - w_i / 2)..(w_i / 2) {
                    img_h.push((r + h_off) as f32);
                    img_w.push((c + w_off) as f32);
                }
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

    let neg_bound = -(QWEN2_ROPE_NEG_POSITIONS as f32);
    let pos_bound = QWEN2_ROPE_POS_POSITIONS as f32;
    let mut coords = Vec::with_capacity(total_len);
    let mut ic = 0usize;
    for (tok, &is_img) in expanded_image_mask.iter().enumerate() {
        let f = frame_index[tok] as f32;
        let coord = if is_img {
            let c = [f, img_h[ic], img_w[ic]];
            ic += 1;
            c
        } else {
            [f, f, f]
        };
        if coord
            .iter()
            .any(|&v| !v.is_finite() || v >= pos_bound || v < neg_bound)
        {
            return Err(QwenImage2Error::Layout(format!(
                "token {tok} coord {coord:?} out of QwenImage21Rope bounds [-{QWEN2_ROPE_NEG_POSITIONS}, {QWEN2_ROPE_POS_POSITIONS})"
            )));
        }
        coords.push(coord);
    }
    Ok(coords)
}

/// Build 3-axis centered integer M-RoPE IDs with optional per-block `(h_offset, w_offset)`
/// spatial shifts.
pub fn build_qwen2_rope_ids_with_offsets(
    img_shapes: &[(u32, u32, u32)],
    expanded_image_mask: &[bool],
    spatial_offsets: &[(i32, i32)],
) -> Result<Vec<[i32; 3]>> {
    let block_lengths: Vec<usize> = img_shapes
        .iter()
        .map(|&(_f, h, w)| (h as usize) * (w as usize))
        .collect();
    let coords = build_qwen2_rope_coords_f32(
        img_shapes,
        &block_lengths,
        expanded_image_mask,
        spatial_offsets,
        None,
    )?;
    Ok(coords
        .into_iter()
        .map(|[f, h, w]| [f as i32, h as i32, w as i32])
        .collect())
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
    build_joint_layout_with_compressed_refs(
        prompt_len,
        target_grid,
        reference_grids,
        ref_spatial_offsets,
        None,
        image_pad_mask,
        has_padded_tokens,
        axes_dims,
    )
}

/// Build Qwen-Image 2.1 joint prefix+target layout supporting optional per-reference spatially
/// compressed `(y, x)` coordinates from `strassen::diffusion::spatial_prune` (`cr-612`).
///
/// Each entry in `ref_compressed_coords` corresponds 1:1 with `reference_grids`: `Some(coords)`
/// emits `coords.len()` DiT tokens using exact `(y, x)` coordinates (integer for 1×1 detail
/// patches, `(y + 0.5, x + 0.5)` for 2×2 pooled centroids) while keeping the original grid's
/// M-RoPE frame-axis advance `rh.max(rw)` so trailing text and target tokens remain invariant.
#[allow(clippy::too_many_arguments)]
pub fn build_joint_layout_with_compressed_refs(
    prompt_len: usize,
    target_grid: (u32, u32),
    reference_grids: &[(u32, u32)],
    ref_spatial_offsets: &[(i32, i32)],
    ref_compressed_coords: Option<&[CompressedRefCoords]>,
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
    if let Some(comp) = ref_compressed_coords
        && comp.len() != reference_grids.len()
    {
        return Err(QwenImage2Error::Layout(format!(
            "ref_compressed_coords length ({}) != reference_grids length ({})",
            comp.len(),
            reference_grids.len()
        )));
    }

    let mut raw_reference_tokens = 0usize;
    let mut ref_emitted_lengths = Vec::with_capacity(reference_grids.len());
    for (pic_idx, &(rh, rw)) in reference_grids.iter().enumerate() {
        let rt = (rh as usize) * (rw as usize);
        if rt == 0 || !rt.is_multiple_of(QWEN2_IMG_TOKENS_PER_SLOT) {
            return Err(QwenImage2Error::Layout(format!(
                "reference latent grid ({rh}, {rw}) ({rt} tokens) must be a non-zero multiple of {QWEN2_IMG_TOKENS_PER_SLOT}"
            )));
        }
        raw_reference_tokens = raw_reference_tokens
            .checked_add(rt)
            .ok_or_else(|| QwenImage2Error::Layout("reference token count overflow".into()))?;
        let emitted = match ref_compressed_coords.and_then(|c| c[pic_idx].as_deref()) {
            Some(coords) => {
                if coords.is_empty() || coords.len() > rt {
                    return Err(QwenImage2Error::Layout(format!(
                        "compressed reference {} has {} tokens, expected in 1..={rt}",
                        pic_idx + 1,
                        coords.len()
                    )));
                }
                coords.len()
            }
            None => rt,
        };
        ref_emitted_lengths.push(emitted);
    }
    let reference_tokens: usize = ref_emitted_lengths
        .iter()
        .try_fold(0usize, |acc, &n| acc.checked_add(n))
        .ok_or_else(|| QwenImage2Error::Layout("compressed reference token count overflow".into()))?;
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
                // The vision encoder may have had the picture smaller: its slots only say where the VAE's tokens go.
                if vlm_tok > vae_tok {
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
            if raw_reference_tokens != 0 {
                return Err(QwenImage2Error::Layout(format!(
                    "reference_grids has {raw_reference_tokens} tokens but image_pad_mask was omitted"
                )));
            }
            vec![false; prompt_len]
        }
    };

    let mut expanded = Vec::with_capacity(prompt_len + reference_tokens + target_len);
    let mut prefix_runs = Vec::new();
    let (mut i, mut ref_cursor, mut pic_idx) = (0usize, 0usize, 0usize);
    while i < slots.len() {
        let is_img = slots[i];
        let start = i;
        while i < slots.len() && slots[i] == is_img {
            i += 1;
        }
        let run_slots = i - start;
        if is_img {
            let len = ref_emitted_lengths[pic_idx];
            expanded.resize(expanded.len() + len, true);
            prefix_runs.push(PrefixScatterRun::ReferenceImage {
                src_start: ref_cursor,
                len,
            });
            ref_cursor += len;
            pic_idx += 1;
        } else {
            expanded.resize(expanded.len() + run_slots, false);
            prefix_runs.push(PrefixScatterRun::Text {
                src_start: start,
                len: run_slots,
            });
        }
    }
    expanded.resize(expanded.len() + target_len, true);

    let mut img_shapes: Vec<(u32, u32, u32)> =
        reference_grids.iter().map(|&(h, w)| (1u32, h, w)).collect();
    img_shapes.push((1u32, target_grid.0, target_grid.1));
    let mut block_lengths = ref_emitted_lengths;
    block_lengths.push(target_len);

    let token_metadata = build_token_metadata_with_lengths(&expanded, &block_lengths)?;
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

    let mut block_offsets = Vec::with_capacity(img_shapes.len());
    for i in 0..reference_grids.len() {
        block_offsets.push(ref_spatial_offsets.get(i).copied().unwrap_or((0, 0)));
    }
    block_offsets.push((0, 0));
    let coords_f32 = build_qwen2_rope_coords_f32(
        &img_shapes,
        &block_lengths,
        &expanded,
        &block_offsets,
        ref_compressed_coords,
    )?;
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

        let manifest = model::derive_manifest(&QwenImage2Config::base_21())
            .expect("valid QwenImage2Config manifest");
        assert_eq!(manifest.weights.len(), QWEN2_EXPECTED_TRANSFORMER_TENSORS);
        let rust_map: BTreeMap<String, Vec<u64>> = manifest
            .weights
            .iter()
            .map(|t| (t.key.clone(), t.shape.to_u64_vec()))
            .collect();
        assert_eq!(rust_map, canonical);
        assert_eq!(manifest.groups.len(), 1 + 32);
    }

    /// The prefix is the same as if the vision encoder had had it in the VAE's size: only where the last words lie in what it said moves.
    #[test]
    fn a_picture_that_the_vision_encoder_had_smaller_takes_the_vaes_place() {
        let layout = |slots: usize| {
            let pad = [vec![false; 2], vec![true; slots], vec![false; 3]].concat();
            build_joint_layout(pad.len(), (4, 4), &[(8, 8)], Some(&pad), false, QWEN2_ROPE_AXES_DIMS)
        };
        let (small, full) = (layout(4).unwrap(), layout(16).unwrap());
        assert_eq!(small.expanded_image_mask, full.expanded_image_mask);
        assert_eq!(small.rope, full.rope);
        let picture = PrefixScatterRun::ReferenceImage { src_start: 0, len: 64 };
        let words = |src_start, len| PrefixScatterRun::Text { src_start, len };
        assert_eq!(small.prefix_runs, [words(0, 2), picture, words(6, 3)]);
        assert_eq!(full.prefix_runs, [words(0, 2), picture, words(18, 3)]);
        assert!(layout(17).is_err());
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

    #[test]
    fn compressed_reference_mrope_preserves_exact_1x1_coords_centroid_half_coords_and_target_invariance() {
        // 2 text tokens + 4×4 ref (4 VLM slots = 16 VAE tokens) + 1 trailing text token + 2×4 target.
        let img_pad = [false, false, true, true, true, true, false];
        let full = build_joint_layout(
            img_pad.len(),
            (2, 4),
            &[(4, 4)],
            Some(&img_pad),
            false,
            QWEN2_ROPE_AXES_DIMS,
        )
        .unwrap();

        // Compress the 4×4 reference down to 3 tokens:
        // - exact 1×1 detail patches (0, 0) and (3, 2)
        // - 2×2 pooled centroid (0.5, 2.5)
        let comp_coords = vec![Some(vec![(0.0_f32, 0.0_f32), (0.5_f32, 2.5_f32), (3.0_f32, 2.0_f32)])];
        let comp = build_joint_layout_with_compressed_refs(
            img_pad.len(),
            (2, 4),
            &[(4, 4)],
            &[],
            Some(&comp_coords),
            Some(&img_pad),
            false,
            QWEN2_ROPE_AXES_DIMS,
        )
        .unwrap();

        assert_eq!(comp.reference_tokens, 3);
        assert_eq!(comp.prefix_len, 2 + 3 + 1);
        assert_eq!(comp.target_len, 8);
        assert_eq!(
            comp.token_metadata.prefix_segments,
            vec![
                PrefixSegment { start: 0, end: 2, is_text: true },
                PrefixSegment { start: 2, end: 5, is_text: false },
                PrefixSegment { start: 5, end: 6, is_text: true },
            ]
        );
        assert_eq!(
            comp.prefix_runs,
            vec![
                PrefixScatterRun::Text { src_start: 0, len: 2 },
                PrefixScatterRun::ReferenceImage { src_start: 0, len: 3 },
                PrefixScatterRun::Text { src_start: 6, len: 1 },
            ]
        );

        let half = comp.rope.half_dim();
        fn rope_row<'a>(tables: &'a NdRopeTables, tok: usize, half: usize) -> (&'a [f32], &'a [f32]) {
            (
                &tables.cos_f32[tok * half..(tok + 1) * half],
                &tables.sin_f32[tok * half..(tok + 1) * half],
            )
        }
        // Full-res ref patch (0, 0) -> full token index 2 + 0; (3, 2) -> full token index 2 + 14.
        assert_eq!(rope_row(&comp.rope, 2, half), rope_row(&full.rope, 2, half));
        assert_eq!(rope_row(&comp.rope, 4, half), rope_row(&full.rope, 2 + 3 * 4 + 2, half));
        // Trailing text token and ALL 8 target image tokens MUST keep bit-exact M-RoPE tables!
        assert_eq!(rope_row(&comp.rope, 5, half), rope_row(&full.rope, 2 + 16, half));
        for t in 0..8 {
            assert_eq!(
                rope_row(&comp.rope, comp.prefix_len + t, half),
                rope_row(&full.rope, full.prefix_len + t, half),
                "target token {t} M-RoPE must be invariant to reference compression"
            );
        }
        // Pooled centroid (0.5, 2.5) on 4×4 grid maps to centered [f=2.0, y=-1.5, x=0.5].
        let axes = [
            RopeAxisSpec::new(QWEN2_ROPE_AXES_DIMS[0], QWEN2_ROPE_THETA),
            RopeAxisSpec::new(QWEN2_ROPE_AXES_DIMS[1], QWEN2_ROPE_THETA),
            RopeAxisSpec::new(QWEN2_ROPE_AXES_DIMS[2], QWEN2_ROPE_THETA),
        ];
        let expected_centroid = NdRope::tables(&axes, &[[2.0_f32, -1.5_f32, 0.5_f32]], RopeLayout::Interleaved).unwrap();
        assert_eq!(rope_row(&comp.rope, 3, half), rope_row(&expected_centroid, 0, half));
    }
}
