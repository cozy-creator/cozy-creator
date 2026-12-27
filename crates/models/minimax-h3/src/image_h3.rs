//! `minimax-h3-image` — 4-for-1 MiniMax-H3 Image Model (`MiniMaxH3ImageTransformer2DModel` +
//! shared `H3VaeEncoder` + shared `H3ViTDecoder(Image2d)`) on the unified Strassen Developer API.

use std::ops::Range;

use serde::{Deserialize, Serialize};
use strassen::adapter::AttentionPolicy;
use strassen::author::{ProbeWeightResolver, derive_manifest_from_graphs};
use strassen::prelude::*;
use strassen::manifest::WeightManifest;
use tensorfs::format::Component;

use crate::pdd::AdalnTableLayout;
use crate::ref2va::{GaussianRng, frame_position_grid};
use crate::runner::{
    H3DitBlockSpec, H3PackRun, H3PackedSegment, H3Ref2VaStepSpec, forward_h3_adaln_block_proj,
    forward_h3_adaln_time_embed, forward_h3_ref2va_dit_velocities, forward_h3_token_refiner,
};
use crate::video_vae::decoder::{H3DecoderMode, H3ViTDecoderConfig};
use crate::video_vae::encoder::{H3VaeEncoderConfig, encode_h3_vae_clip_f32};
use crate::video_vae::tiling::{
    normalize_rgb8_frames_to_ncthw, round_trip_f16_slice, slice_axis_f32,
};
use crate::{
    H3_CANVAS_MULTIPLE, H3_KEYFRAME_NOISE_AUG, H3_PATCH_SIZE, H3_TEXT_TAG,
    H3_VAE_SPATIAL_COMPRESSION, H3_VIDEO_TAG, MinimaxH3Config, MinimaxH3Error,
    MinimaxH3Modulation, Result, patchify_video_latents,
};

pub const H3_IMAGE_DEFAULT_REF: &str = "minimaxai/minimax-h3-image@0.1.1";
pub const H3_IMAGE_TEXT_ENCODER_REF: &str = "minimaxai/minimax-h3@1.0.0-rc.8";
pub const H3_IMAGE_EXPANDER_REF: &str = "minimaxai/minimax-h3-image-pe@0.1.0";

pub const H3_IMAGE_MAX_PICTURES: usize = 16;
pub const H3_IMAGE_GRID: u32 = H3_CANVAS_MULTIPLE;
pub const H3_IMAGE_MIN_SIDE: u32 = 512;
pub const H3_IMAGE_MAX_SIDE: u32 = 8192;
pub const H3_IMAGE_MIN_MEGAPIXELS: f64 = 4.0;
pub const H3_IMAGE_MAX_MEGAPIXELS: f64 = 20.0;
pub const H3_IMAGE_DEFAULT_MEGAPIXELS: f64 = strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS;
pub const H3_IMAGE_MIN_ASPECT: f64 = 9.0 / 21.0;
pub const H3_IMAGE_MAX_ASPECT: f64 = 21.0 / 9.0;
pub const H3_IMAGE_MEGAPIXEL: f64 = (1u32 << 20) as f64;

pub const H3_IMAGE_LATENT_CHANNELS: usize = 24;
pub const H3_IMAGE_PATCH_SIZE: [u32; 3] = H3_PATCH_SIZE;
pub const H3_IMAGE_NOISE_AUG: f32 = H3_KEYFRAME_NOISE_AUG;
pub const H3_IMAGE_TEXT_LAYER: usize = 50;
pub const H3_IMAGE_MAX_TOKENS: usize = 4096;
pub const H3_IMAGE_VAE_SHORT_EDGES: (u32, u32) = (1024, 2048);
pub const H3_IMAGE_VISION_SHORT_EDGES: (u32, u32) = (1024, 1024);

pub const H3_IMAGE_TAG: u8 = H3_VIDEO_TAG;
pub const H3_IMAGE_TEXT_TAG: u8 = H3_TEXT_TAG;

pub const H3_IMAGE_STEPS: usize = 6;
pub const H3_IMAGE_SIGMAS: [f64; 7] = [
    1.0,
    0.967_523_694_038_391_1,
    0.887_548_506_259_918_2,
    0.75,
    0.532_773_911_952_972_4,
    0.232_008_874_416_351_32,
    0.0,
];

// ============================================================================
// MiniMax-H3-Image-PE Prompt Expander Constants, Formatting & Parsing
// ============================================================================

pub const H3_IMAGE_PE_TEMPERATURE: f32 = 1.0;
pub const H3_IMAGE_PE_TOP_P: f32 = 0.95;
pub const H3_IMAGE_PE_TOP_K: i32 = 20;
pub const H3_IMAGE_PE_PRESENCE_PENALTY: f32 = 0.0;
pub const H3_IMAGE_PE_MAX_TOKENS: u32 = 4096;
pub const H3_IMAGE_PE_VISION_PIXELS: u64 = 1 << 20;
pub const H3_IMAGE_PE_ATTEMPTS: usize = 2;
pub const H3_IMAGE_PE_STOP_TOKENS: &[&str] = &["<|im_end|>", "<|endoftext|>"];
pub const H3_IMAGE_PE_MEDIA_MARKER: &str = "<__media__>";
pub const H3_IMAGE_PE_T2I_SYSTEM_ASSET: &str = "prompt/t2i/system_prompt.txt";
pub const H3_IMAGE_PE_T2I_TASK_ASSET: &str = "prompt/t2i/task_prompt.txt";
pub const H3_IMAGE_PE_EDIT_TASK_ASSET: &str = "prompt/edit/task_prompt.txt";

/// Loaded from `assets/pe_content_rules.txt` via [`crate::assets::MINIMAX_H3_ASSETS`].
pub const H3_IMAGE_PE_CONTENT_RULES_TEMPLATE: &str = crate::assets::PE_CONTENT_RULES;
/// Loaded from `assets/pe_xhigh_preamble.txt` via [`crate::assets::MINIMAX_H3_ASSETS`].
pub const H3_IMAGE_PE_XHIGH_PREAMBLE: &str = crate::assets::PE_XHIGH_PREAMBLE;

fn format_python_single_placeholder(template: &str, arg: &str) -> String {
    let mut out = String::with_capacity(template.len() + arg.len());
    let mut chars = template.chars().peekable();
    let mut substituted = false;
    while let Some(ch) = chars.next() {
        match ch {
            '{' => match chars.peek().copied() {
                Some('{') => { chars.next(); out.push('{'); }
                Some('}') => { chars.next(); out.push_str(arg); substituted = true; }
                _ => out.push('{'),
            },
            '}' => {
                if chars.peek().copied() == Some('}') { chars.next(); }
                out.push('}');
            }
            _ => out.push(ch),
        }
    }
    if !substituted {
        out.push('\n');
        out.push_str(arg);
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H3ImageExpansion {
    pub caption: String,
    pub ratio: Option<String>,
}

pub fn reduced_aspect_ratio(width: u32, height: u32) -> String {
    if width == 0 || height == 0 { return "1:1".to_owned(); }
    let (mut a, mut b) = (width, height);
    while b != 0 { let r = a % b; a = b; b = r; }
    let g = a.max(1);
    format!("{}:{}", width / g, height / g)
}

pub fn bound_pe_vision_size(width: u32, height: u32) -> (u32, u32) {
    let pixels = u64::from(width) * u64::from(height);
    if width == 0 || height == 0 || pixels <= H3_IMAGE_PE_VISION_PIXELS {
        return (width, height);
    }
    let scale = (H3_IMAGE_PE_VISION_PIXELS as f64 / pixels as f64).sqrt();
    (
        ((f64::from(width) * scale).round() as u32).max(1),
        ((f64::from(height) * scale).round() as u32).max(1),
    )
}

pub fn format_h3_image_pe_prompt(
    request: &str,
    picture_sizes: &[(u32, u32)],
    aspect_ratio: Option<&str>,
    t2i_system: &str,
    t2i_task: &str,
    edit_task: &str,
) -> (String, &'static str) {
    let preamble = H3_IMAGE_PE_XHIGH_PREAMBLE.trim();
    let rules_tpl = H3_IMAGE_PE_CONTENT_RULES_TEMPLATE.trim();
    if picture_sizes.is_empty() {
        let rules = rules_tpl.replace("{}", "input_text");
        let system = format!("{preamble}\n\n{}\n\n{rules}", t2i_system.trim());
        let user = format_python_single_placeholder(t2i_task, request);
        let chat = format!(
            "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
        return (chat, "aspect_ratio");
    }
    let system = format!("{preamble}\n\n{}", rules_tpl.replace("{}", "the User Editing Instruction"));
    let count = picture_sizes.len();
    let mut user = String::new();
    user.push_str(edit_task);
    user.push_str(&format!(
        "Reference Image Count:\n{count} input image(s), labeled <Picture 1> through <Picture {count}>."
    ));
    for (idx, &(w, h)) in picture_sizes.iter().enumerate() {
        user.push_str(&format!(
            "Reference Media:\n- <Picture {}> [aspect_ratio {}]{}",
            idx + 1,
            reduced_aspect_ratio(w, h),
            H3_IMAGE_PE_MEDIA_MARKER
        ));
    }
    let json_req = serde_json::to_string(request).unwrap_or_else(|_| format!("{request:?}"));
    let ratio_sel = aspect_ratio.map(str::trim).filter(|s| !s.is_empty()).unwrap_or("adaptive");
    user.push_str(&format!(
        "\nUser Editing Instruction (JSON string):\n{json_req}\n\n\
         User Aspect Ratio Selection:\n{ratio_sel}\n\n\
         Apply the instructions above to the supplied inputs and reference images. \
         Output only the required two-field JSON object."
    ));
    let chat = format!(
        "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    );
    (chat, "target_aspect_ratio")
}

fn parse_positive_ratio(raw: &str) -> Option<String> {
    let (lhs, rhs) = raw.trim().split_once(':')?;
    let (w, h): (u32, u32) = (lhs.trim().parse().ok()?, rhs.trim().parse().ok()?);
    (w > 0 && h > 0).then(|| format!("{w}:{h}"))
}

fn balanced_json_spans(answer: &str) -> Vec<&str> {
    let (mut spans, mut depth, mut start, mut quoted, mut escaped) = (Vec::new(), 0, 0, false, false);
    for (i, ch) in answer.char_indices() {
        if quoted {
            if escaped { escaped = false; }
            else if ch == '\\' { escaped = true; }
            else if ch == '"' { quoted = false; }
            continue;
        }
        match ch {
            '"' => quoted = true,
            '{' => { if depth == 0 { start = i; } depth += 1; }
            '}' if depth > 0 => { depth -= 1; if depth == 0 { spans.push(&answer[start..=i]); } }
            _ => {}
        }
    }
    spans
}

fn parse_loose_pe_fields(answer: &str) -> Option<H3ImageExpansion> {
    let cap_key = "\"expanded_caption\"";
    let cap_pos = answer.find(cap_key)?;
    let after = &answer[cap_pos + cap_key.len()..];
    let body_start = after[after.find(':')? + 1..].trim_start().strip_prefix('"')?;
    let ratio_pos = body_start.rfind("\"target_aspect_ratio\"").or_else(|| body_start.rfind("\"aspect_ratio\""))?;
    let before = body_start[..ratio_pos].trim_end();
    let before = before.strip_suffix(',').unwrap_or(before).trim_end();
    let caption = before.strip_suffix('"')?.replace("\\\"", "\"").replace("\\n", "\n").trim().to_owned();
    if caption.is_empty() { return None; }
    let after_r = &body_start[ratio_pos..];
    let ratio = after_r[after_r.find(':')? + 1..]
        .trim_start()
        .strip_prefix('"')
        .and_then(|s| s.split_once('"').map(|(r, _)| r))
        .and_then(parse_positive_ratio);
    Some(H3ImageExpansion { caption, ratio })
}

pub fn parse_h3_image_pe_answer(
    raw_output: &str,
    ratio_key: &str,
    prompt_opened_think: bool,
) -> Option<H3ImageExpansion> {
    let answer = if let Some((_, after)) = raw_output.split_once("</think>") {
        after
    } else if prompt_opened_think || raw_output.contains("<think>") {
        return None;
    } else {
        raw_output
    };
    for span in balanced_json_spans(answer).into_iter().rev() {
        if let Ok(serde_json::Value::Object(map)) = serde_json::from_str::<serde_json::Value>(span)
            && let Some(cap) = map.get("expanded_caption").and_then(serde_json::Value::as_str)
        {
            let trimmed = cap.trim();
            if !trimmed.is_empty() {
                let ratio = map
                    .get(ratio_key)
                    .or_else(|| map.get("target_aspect_ratio"))
                    .or_else(|| map.get("aspect_ratio"))
                    .and_then(serde_json::Value::as_str)
                    .and_then(parse_positive_ratio);
                return Some(H3ImageExpansion { caption: trimmed.to_owned(), ratio });
            }
        }
    }
    if let Some(loose) = parse_loose_pe_fields(answer) { return Some(loose); }
    let bare = answer.trim();
    if !bare.is_empty() && !bare.contains('{') && !bare.contains("expanded_caption") {
        return Some(H3ImageExpansion { caption: bare.to_owned(), ratio: None });
    }
    None
}

// ============================================================================
// Configuration, Canvas Snapping & Reference Sizing
// ============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MinimaxH3ImageConfig {
    pub dit: MinimaxH3Config,
    pub num_pdd_heads: usize,
    pub max_pictures: usize,
    pub grid: u32,
    pub min_side: u32,
    pub max_side: u32,
    pub min_megapixels: f64,
    pub max_megapixels: f64,
    pub default_megapixels: f64,
    pub min_aspect: f64,
    pub max_aspect: f64,
    pub noise_aug: f32,
    pub vae_short_edges: (u32, u32),
    pub vision_short_edges: (u32, u32),
    pub vae_encoder: H3VaeEncoderConfig,
    pub vae_decoder: H3ViTDecoderConfig,
    #[serde(default)]
    pub adaln_table_layout: Option<AdalnTableLayout>,
}

impl Default for MinimaxH3ImageConfig {
    fn default() -> Self { Self::canonical() }
}

impl MinimaxH3ImageConfig {
    pub fn canonical() -> Self {
        let mut dit = MinimaxH3Config::fl2va();
        dit.audio_in_channels = 0;
        Self {
            dit,
            num_pdd_heads: H3_IMAGE_STEPS,
            max_pictures: H3_IMAGE_MAX_PICTURES,
            grid: H3_IMAGE_GRID,
            min_side: H3_IMAGE_MIN_SIDE,
            max_side: H3_IMAGE_MAX_SIDE,
            min_megapixels: H3_IMAGE_MIN_MEGAPIXELS,
            max_megapixels: H3_IMAGE_MAX_MEGAPIXELS,
            default_megapixels: H3_IMAGE_DEFAULT_MEGAPIXELS,
            min_aspect: H3_IMAGE_MIN_ASPECT,
            max_aspect: H3_IMAGE_MAX_ASPECT,
            noise_aug: H3_IMAGE_NOISE_AUG,
            vae_short_edges: H3_IMAGE_VAE_SHORT_EDGES,
            vision_short_edges: H3_IMAGE_VISION_SHORT_EDGES,
            vae_encoder: H3VaeEncoderConfig::canonical(),
            vae_decoder: H3ViTDecoderConfig::image_2d(),
            adaln_table_layout: None,
        }
    }

    /// Canonical variant label for this validated image DiT configuration.
    pub fn variant_name(&self) -> String {
        let c = Self::canonical().dit;
        if self.dit.hidden_size == c.hidden_size
            && self.dit.num_layers == c.num_layers
            && self.dit.num_attention_heads == c.num_attention_heads
        {
            "minimax-h3-image".into()
        } else {
            format!(
                "minimax-h3-image-custom-{}L-d{}",
                self.dit.num_layers, self.dit.hidden_size
            )
        }
    }

    /// Parse and validate [`MinimaxH3ImageConfig`] directly from a `cozytensors/2` component's
    /// canonical typed `config` JSON (zero tensor-shape heuristics, `tfs-324` Phase 3).
    pub fn from_config(component: &Component) -> Result<Self> {
        let mut cfg = Self::canonical();
        let mut dit = MinimaxH3Config::from_config(component)?;
        dit.audio_in_channels = 0;
        let json: serde_json::Value = component.config_as().map_err(|e| {
            MinimaxH3Error::Config(format!(
                "invalid MinimaxH3ImageConfig JSON in component {:?}: {e}",
                component.name
            ))
        })?;
        if let Some(n) = json.get("num_pdd_heads").and_then(serde_json::Value::as_u64) {
            cfg.num_pdd_heads = n as usize;
        }
        cfg.adaln_table_layout = if dit.modulation == MinimaxH3Modulation::AdalnPruned {
            Some(AdalnTableLayout::from_config_json(&json).or_else(|_| h3_image_adaln_table_layout())?)
        } else {
            None
        };
        cfg.dit = dit;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn effective_adaln_table_layout(&self) -> Result<AdalnTableLayout> {
        match self.adaln_table_layout {
            Some(ref layout) => Ok(layout.clone()),
            None => h3_image_adaln_table_layout(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.num_pdd_heads != H3_IMAGE_STEPS || self.max_pictures == 0
            || self.grid == 0 || !self.grid.is_multiple_of(H3_VAE_SPATIAL_COMPRESSION)
            || self.min_side == 0 || self.min_side > self.max_side
            || self.vae_decoder.mode != H3DecoderMode::Image2d
        {
            return Err(MinimaxH3Error::Config("invalid MinimaxH3ImageConfig".into()));
        }
        self.vae_encoder.validate()?;
        self.vae_decoder.validate()
    }

    fn aspect_grid_spec(&self) -> strassen_media::aspect::AspectGridSpec {
        strassen_media::aspect::AspectGridSpec {
            grid: self.grid,
            min_side: self.min_side,
            max_side: self.max_side,
            min_megapixels: self.min_megapixels,
            max_megapixels: self.max_megapixels,
            min_aspect: self.min_aspect,
            max_aspect: self.max_aspect,
        }
    }

    pub fn snap_canvas(&self, aspect_w: f64, aspect_h: f64, megapixels: f64) -> Result<(u32, u32)> {
        self.aspect_grid_spec()
            .snap_canvas(aspect_w, aspect_h, megapixels)
            .map_err(|e| MinimaxH3Error::InvalidRequest(format!("minimax-h3-image {e}")))
    }

    pub fn fit_canvas(&self, aspect_w: f64, aspect_h: f64, megapixels: f64) -> Result<(u32, u32)> {
        self.aspect_grid_spec()
            .fit_canvas(aspect_w, aspect_h, megapixels)
            .map_err(|e| MinimaxH3Error::InvalidRequest(format!("minimax-h3-image {e}")))
    }
}

pub fn bound_short_edge(width: u32, height: u32, edges: (u32, u32)) -> Result<(u32, u32)> {
    Ok(strassen_media::aspect::bound_short_edge(width, height, edges, H3_IMAGE_GRID)?)
}

pub fn reference_latent_grid(width: u32, height: u32) -> Result<(u32, u32)> {
    let (bw, bh) = bound_short_edge(width, height, H3_IMAGE_VAE_SHORT_EDGES)?;
    let (lat_h, lat_w) = (bh / H3_VAE_SPATIAL_COMPRESSION, bw / H3_VAE_SPATIAL_COMPRESSION);
    if lat_h < 2 || lat_w < 2 {
        return Err(MinimaxH3Error::Geometry(format!(
            "reference image ({width}x{height} -> {bw}x{bh}) produces latent grid ({lat_h}x{lat_w}) < 2x2"
        )));
    }
    Ok((lat_h, lat_w))
}

// ============================================================================
// Schedule, Packed Layout, RNG & Pure Stateless `Ops<'g>` Image DiT Forward
// ============================================================================

pub fn h3_image_timesteps() -> [f32; H3_IMAGE_STEPS] {
    let mut out = [0.0f32; H3_IMAGE_STEPS];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = (1.0f64 - H3_IMAGE_SIGMAS[i]) as f32;
    }
    out
}

pub fn h3_image_sigmas_f32() -> [f32; H3_IMAGE_STEPS + 1] {
    let ts = h3_image_timesteps();
    let mut out = [0.0f32; H3_IMAGE_STEPS + 1];
    for i in 0..H3_IMAGE_STEPS { out[i] = 1.0f32 - ts[i]; }
    out[H3_IMAGE_STEPS] = 0.0f32;
    out
}

pub fn h3_image_adaln_table_layout() -> Result<AdalnTableLayout> {
    Ok(AdalnTableLayout::from_dual_schedule(
        &h3_image_timesteps(),
        &[],
        Some(H3_IMAGE_NOISE_AUG),
        None,
    )?)
}

/// Shared packed-image sequence core produced by [`build_h3_packed_image_layout`] for both
/// `minimax-h3-image` (no audio tokens) and `p-h3-image` (coupled dummy stereo audio tokens).
#[derive(Debug, Clone, PartialEq)]
pub struct H3PackedImageLayoutCore {
    pub position_ids: Vec<[f64; 3]>,
    pub token_tags: Vec<u8>,
    pub text_len: usize,
    pub ref_rows: usize,
    pub audio_rows: usize,
    pub target_rows: usize,
    pub total_tokens: usize,
}

/// Evaluate MiniMax-H3's exact continuous aspect-normalized spatial rotary coordinate for an
/// arbitrary floating-point patch index `patch_coord` (`y` or `x` in `[0, latent_dim / patch)`):
/// - Exact integer `i as f64` matches `spatial_position_grid(latent_dim, patch, sqrt_area)[i]` bit-for-bit.
/// - 2×2 pooled centroid `i as f64 + 0.5` evaluates the exact unquantized midpoint between patches `i` and `i + 1`.
#[inline]
fn continuous_h3_spatial_coord(
    latent_dim: u32,
    patch: u32,
    sqrt_area: f64,
    patch_coord: f64,
) -> f64 {
    let count = (latent_dim / patch) as f64;
    let ratio = f64::from(latent_dim) / sqrt_area;
    let left = (1.0 - ratio) / 2.0;
    let step = ratio / count;
    (left + patch_coord * step) * crate::H3_ROPE_SPATIAL_SCALE
}

/// Unified checked packed-image layout builder shared by `minimax-h3-image` and `p-h3-image`,
/// supporting optional per-reference `(patch_row_off, patch_col_off)` sub-rectangle RoPE offsets
/// and optional coupled dummy audio `(channels, latents_per_channel)` tokens.
#[allow(clippy::too_many_arguments)]
pub fn build_h3_packed_image_layout(
    label: &str,
    text_tags: &[u8],
    max_text_tag: u8,
    ref_specs: &[(u32, u32, Option<(u32, u32)>)],
    max_pictures: usize,
    patch_hw: (u32, u32),
    target_latent_h: u32,
    target_latent_w: u32,
    dummy_audio: Option<(usize, usize)>,
) -> Result<H3PackedImageLayoutCore> {
    build_h3_packed_image_layout_with_compressed_refs(
        label,
        text_tags,
        max_text_tag,
        ref_specs,
        None,
        max_pictures,
        patch_hw,
        target_latent_h,
        target_latent_w,
        dummy_audio,
    )
}

/// Unified checked packed-image layout builder supporting optional per-reference spatially
/// compressed `(y, x)` coordinates from `strassen::diffusion::spatial_prune` (`cr-612`).
///
/// Kept 1×1 patches emit bit-identical FP64 spatial coordinates to `frame_position_grid`, 2×2
/// pooled centroids emit exact continuous `(y + 0.5, x + 0.5)` midpoints with zero quantized
/// rounding, and every reference advances the temporal axis by `+1.0` so target (and dummy audio)
/// RoPE coordinates remain bit-for-bit invariant.
#[allow(clippy::too_many_arguments)]
pub fn build_h3_packed_image_layout_with_compressed_refs(
    label: &str,
    text_tags: &[u8],
    max_text_tag: u8,
    ref_specs: &[(u32, u32, Option<(u32, u32)>)],
    ref_compressed_coords: Option<&[CompressedRefCoords]>,
    max_pictures: usize,
    patch_hw: (u32, u32),
    target_latent_h: u32,
    target_latent_w: u32,
    dummy_audio: Option<(usize, usize)>,
) -> Result<H3PackedImageLayoutCore> {
    if text_tags.is_empty() || text_tags.iter().any(|&t| t > max_text_tag) {
        return Err(MinimaxH3Error::InvalidRequest(format!("invalid {label} text_tags")));
    }
    if ref_specs.len() > max_pictures {
        return Err(MinimaxH3Error::InvalidRequest(format!(
            "{label} supports at most {max_pictures} references, got {}",
            ref_specs.len()
        )));
    }
    if let Some(comp) = ref_compressed_coords
        && comp.len() != ref_specs.len()
    {
        return Err(MinimaxH3Error::Geometry(format!(
            "{label} ref_compressed_coords len ({}) != ref_specs len ({})",
            comp.len(),
            ref_specs.len()
        )));
    }
    let (ph, pw) = patch_hw;
    if target_latent_h == 0
        || target_latent_w == 0
        || !target_latent_h.is_multiple_of(ph)
        || !target_latent_w.is_multiple_of(pw)
    {
        return Err(MinimaxH3Error::Geometry(format!(
            "{label} target latent grid ({target_latent_h}x{target_latent_w}) must be positive even multiples"
        )));
    }
    let mut ref_rows = 0usize;
    for (idx, &(rh, rw, _)) in ref_specs.iter().enumerate() {
        if rh == 0 || rw == 0 || !rh.is_multiple_of(ph) || !rw.is_multiple_of(pw) {
            return Err(MinimaxH3Error::Geometry(format!(
                "{label} reference latent grid ({rh}x{rw}) must be positive even multiples"
            )));
        }
        let (gh, gw) = (rh / ph, rw / pw);
        let orig_rows = usize::try_from(gh)
            .ok()
            .and_then(|h| usize::try_from(gw).ok().and_then(|w| h.checked_mul(w)))
            .ok_or_else(|| {
                MinimaxH3Error::Geometry(format!("{label} reference latent grid ({rh}x{rw}) overflows usize"))
            })?;
        let r_rows = match ref_compressed_coords.and_then(|c| c[idx].as_deref()) {
            Some(coords) => {
                if coords.is_empty() || coords.len() > orig_rows {
                    return Err(MinimaxH3Error::Geometry(format!(
                        "{label} compressed reference {idx} has {} tokens, expected 1..={orig_rows}",
                        coords.len()
                    )));
                }
                let (gh_f, gw_f) = (gh as f32, gw as f32);
                for &(y, x) in coords {
                    if !y.is_finite() || !x.is_finite() || y < 0.0 || x < 0.0 || y >= gh_f || x >= gw_f {
                        return Err(MinimaxH3Error::Geometry(format!(
                            "{label} compressed reference {idx} coord ({y}, {x}) out of [0, {gh})×[0, {gw})"
                        )));
                    }
                }
                coords.len()
            }
            None => orig_rows,
        };
        ref_rows = ref_rows
            .checked_add(r_rows)
            .ok_or_else(|| MinimaxH3Error::Geometry(format!("{label} reference rows overflow usize")))?;
    }
    let texts = text_tags.len();
    let audio_rows = dummy_audio.map_or(0, |(ch, lats)| ch * lats);
    let target_rows = usize::try_from(target_latent_h / ph)
        .ok()
        .and_then(|h| usize::try_from(target_latent_w / pw).ok().and_then(|w| h.checked_mul(w)))
        .ok_or_else(|| {
            MinimaxH3Error::Geometry(format!(
                "{label} target latent grid ({target_latent_h}x{target_latent_w}) overflows usize"
            ))
        })?;
    let total_tokens = texts
        .checked_add(ref_rows)
        .and_then(|v| v.checked_add(audio_rows))
        .and_then(|v| v.checked_add(target_rows))
        .ok_or_else(|| MinimaxH3Error::Geometry(format!("{label} total_tokens overflows usize")))?;
    const MAX_H3_IMAGE_PACKED_TOKENS: usize = 4_000_000;
    if total_tokens > MAX_H3_IMAGE_PACKED_TOKENS {
        return Err(MinimaxH3Error::Geometry(format!(
            "{label} total_tokens ({total_tokens}) exceeds bound {MAX_H3_IMAGE_PACKED_TOKENS}"
        )));
    }
    let mut position_ids = vec![[0.0f64; 3]; total_tokens];
    for (i, slot) in position_ids.iter_mut().enumerate().take(texts) {
        slot[0] = i as f64;
    }
    let (mut cursor, mut time) = (texts, texts as f64);
    for (idx, &(rh, rw, offset)) in ref_specs.iter().enumerate() {
        let compressed = ref_compressed_coords.and_then(|c| c[idx].as_deref());
        if let Some(coords_yx) = compressed {
            match offset {
                Some((ro, co)) => {
                    let sqrt_area = (f64::from(target_latent_h) * f64::from(target_latent_w)).sqrt();
                    let max_y = f64::from((target_latent_h / ph).saturating_sub(1));
                    let max_x = f64::from((target_latent_w / pw).saturating_sub(1));
                    for &(y, x) in coords_yx {
                        let hv = continuous_h3_spatial_coord(
                            target_latent_h,
                            ph,
                            sqrt_area,
                            (f64::from(ro) + f64::from(y)).min(max_y),
                        );
                        let wv = continuous_h3_spatial_coord(
                            target_latent_w,
                            pw,
                            sqrt_area,
                            (f64::from(co) + f64::from(x)).min(max_x),
                        );
                        position_ids[cursor] = [time, hv, wv];
                        cursor += 1;
                    }
                }
                None => {
                    let sqrt_area = (f64::from(rh) * f64::from(rw)).sqrt();
                    for &(y, x) in coords_yx {
                        let hv = continuous_h3_spatial_coord(rh, ph, sqrt_area, f64::from(y));
                        let wv = continuous_h3_spatial_coord(rw, pw, sqrt_area, f64::from(x));
                        position_ids[cursor] = [time, hv, wv];
                        cursor += 1;
                    }
                }
            }
        } else {
            let grid = match offset {
                Some((ro, co)) => crate::ref2va::subrect_frame_position_grid(
                    rh, rw, ro, co, target_latent_h, target_latent_w, ph, pw,
                ),
                None => frame_position_grid(rh, rw, ph, pw).0,
            };
            for &(hv, wv) in &grid {
                position_ids[cursor] = [time, hv, wv];
                cursor += 1;
            }
        }
        time += 1.0;
    }
    let audio_start = cursor;
    let video_start = audio_start + audio_rows;
    let (target_grid, width_grid) = frame_position_grid(target_latent_h, target_latent_w, ph, pw);
    if let Some((audio_channels, audio_latents)) = dummy_audio {
        let w_left = width_grid.first().copied().unwrap_or(0.0);
        let w_right = width_grid.last().copied().unwrap_or(w_left);
        for ch in 0..audio_channels {
            let w_coord = if ch == 0 { w_left } else { w_right };
            let base = audio_start + ch * audio_latents;
            for i in 0..audio_latents {
                position_ids[base + i] = [time + i as f64, 0.0, w_coord];
            }
        }
    }
    for (idx, &(hv, wv)) in target_grid.iter().enumerate() {
        position_ids[video_start + idx] = [time, hv, wv];
    }
    let mut token_tags = vec![H3_IMAGE_TAG; total_tokens];
    token_tags[..texts].copy_from_slice(text_tags);
    if audio_rows > 0 {
        token_tags[audio_start..video_start].fill(crate::H3_AUDIO_TAG);
    }
    Ok(H3PackedImageLayoutCore {
        position_ids,
        token_tags,
        text_len: texts,
        ref_rows,
        audio_rows,
        target_rows,
        total_tokens,
    })
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct H3ImagePackedLayout {
    pub position_ids: Vec<[f64; 3]>,
    pub token_tags: Vec<u8>,
    pub text_indices: Range<usize>,
    pub image_indices: Range<usize>,
    pub output_indices: Range<usize>,
    pub reference_rows: usize,
    pub target_rows: usize,
    pub total_tokens: usize,
}

pub fn build_h3_image_packed_layout(
    text_tags: &[u8],
    ref_latent_grids: &[(u32, u32)],
    target_latent_h: u32,
    target_latent_w: u32,
) -> Result<H3ImagePackedLayout> {
    let specs: Vec<(u32, u32, Option<(u32, u32)>)> =
        ref_latent_grids.iter().map(|&(h, w)| (h, w, None)).collect();
    build_h3_image_packed_layout_with_offsets(text_tags, &specs, target_latent_h, target_latent_w)
}

/// Build MiniMax-H3-Image packed layout with optional per-reference `(patch_row_off, patch_col_off)`
/// sub-rectangle RoPE offsets inside the target canvas coordinate frame.
pub fn build_h3_image_packed_layout_with_offsets(
    text_tags: &[u8],
    ref_specs: &[(u32, u32, Option<(u32, u32)>)],
    target_latent_h: u32,
    target_latent_w: u32,
) -> Result<H3ImagePackedLayout> {
    build_h3_image_packed_layout_with_compressed_refs(
        text_tags,
        ref_specs,
        None,
        target_latent_h,
        target_latent_w,
    )
}

/// Build MiniMax-H3-Image packed layout supporting optional per-reference spatially compressed
/// `(y, x)` coordinates from `strassen::diffusion::spatial_prune` (`cr-612`).
pub fn build_h3_image_packed_layout_with_compressed_refs(
    text_tags: &[u8],
    ref_specs: &[(u32, u32, Option<(u32, u32)>)],
    ref_compressed_coords: Option<&[CompressedRefCoords]>,
    target_latent_h: u32,
    target_latent_w: u32,
) -> Result<H3ImagePackedLayout> {
    let core = build_h3_packed_image_layout_with_compressed_refs(
        "minimax-h3-image",
        text_tags,
        H3_IMAGE_TEXT_TAG,
        ref_specs,
        ref_compressed_coords,
        H3_IMAGE_MAX_PICTURES,
        (H3_IMAGE_PATCH_SIZE[1], H3_IMAGE_PATCH_SIZE[2]),
        target_latent_h,
        target_latent_w,
        None,
    )?;
    Ok(H3ImagePackedLayout {
        position_ids: core.position_ids,
        token_tags: core.token_tags,
        text_indices: 0..core.text_len,
        image_indices: core.text_len..core.total_tokens,
        output_indices: (core.text_len + core.ref_rows)..core.total_tokens,
        reference_rows: core.ref_rows,
        target_rows: core.target_rows,
        total_tokens: core.total_tokens,
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct H3ImageRngDraws {
    pub posterior_noise: Vec<(u32, u32, Vec<f32>)>,
    pub target_noise: Vec<f32>,
    pub reference_noise: Vec<(u32, u32, Vec<f32>)>,
}

pub fn draw_h3_image_rng<R: GaussianRng>(
    rng: &mut R,
    ref_raw_latent_grids: &[(u32, u32)],
    target_latent_h: u32,
    target_latent_w: u32,
) -> Result<H3ImageRngDraws> {
    if ref_raw_latent_grids.len() > H3_IMAGE_MAX_PICTURES {
        return Err(MinimaxH3Error::InvalidRequest("too many reference pictures".into()));
    }
    let mut posterior_noise = Vec::with_capacity(ref_raw_latent_grids.len());
    for (idx, &(rh, rw)) in ref_raw_latent_grids.iter().enumerate() {
        let vals = rng.draw_normal(&format!("ref_{idx}_posterior"), &[1, H3_IMAGE_LATENT_CHANNELS, rh as usize, rw as usize]);
        posterior_noise.push((rh, rw, vals));
    }
    let target_noise = rng.draw_normal(
        "target_image",
        &[1, H3_IMAGE_LATENT_CHANNELS, 1, target_latent_h as usize, target_latent_w as usize],
    );
    let mut reference_noise = Vec::with_capacity(ref_raw_latent_grids.len());
    for (idx, &(rh, rw)) in ref_raw_latent_grids.iter().enumerate() {
        let (eh, ew) = ((rh / 2) * 2, (rw / 2) * 2);
        let vals = rng.draw_normal(&format!("ref_{idx}_noise"), &[1, H3_IMAGE_LATENT_CHANNELS, eh as usize, ew as usize]);
        reference_noise.push((eh, ew, vals));
    }
    Ok(H3ImageRngDraws { posterior_noise, target_noise, reference_noise })
}

/// Per-reference log record emitted when border-connected pure-white studio margin pruning
/// (`cr-677`) activates on a non-edit reference image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WhiteMarginRefPruneLog {
    pub ref_idx: usize,
    pub kept_tokens: usize,
    pub total_tokens: usize,
    pub dropped_tokens: usize,
}

impl WhiteMarginRefPruneLog {
    #[inline]
    pub fn dropped_pct(self) -> f64 {
        if self.total_tokens == 0 {
            0.0
        } else {
            (self.dropped_tokens as f64 / self.total_tokens as f64) * 100.0
        }
    }
}

/// Packed condition + target patch rows together with optional spatial reference compression
/// metadata produced by [`pack_h3_image_condition_and_target_latents_with_prune`] and
/// [`pack_h3_image_condition_and_target_latents_with_pruning`].
#[derive(Debug, Clone)]
pub struct PackedH3ImageLatents {
    pub cond_rows: Option<Vec<f32>>,
    pub target_rows: Vec<f32>,
    pub cond_row_count: usize,
    pub ref_compressed_coords: Option<Vec<CompressedRefCoords>>,
    pub spatial_stats: SpatialRefPruneStats,
    pub white_margin_pruned: Vec<WhiteMarginRefPruneLog>,
}

/// Mix reference conditioning latents with Gaussian `noise_aug` and patchify condition + target
/// latents for both `minimax-h3-image` and `p-h3-image`, returning `(cond_rows, target_rows, cond_row_count)`.
pub fn pack_h3_image_condition_and_target_latents(
    references: &[(u32, u32, &[f32])],
    reference_noise: &[(u32, u32, &[f32])],
    target_init: &[f32],
    target_latent_h: u32,
    target_latent_w: u32,
    noise_aug: f32,
) -> Result<(Option<Vec<f32>>, Vec<f32>, usize)> {
    let packed = pack_h3_image_condition_and_target_latents_with_prune(
        references,
        reference_noise,
        target_init,
        target_latent_h,
        target_latent_w,
        noise_aug,
        None,
        None,
        false,
    )?;
    Ok((packed.cond_rows, packed.target_rows, packed.cond_row_count))
}

/// Mix reference conditioning latents with Gaussian `noise_aug`, patchify, and optionally apply
/// `strassen::diffusion::spatial_prune::compress_spatial_ref_tokens_with_rgb_guide` to
/// `<Picture 1..N>` (`cr-612`).
///
/// When `rgb_guides` is `Some(guides)`, patch energy & border background detection run in clean
/// normalized sRGB space (separating flat studio margins from fine foreground detail cleanly even
/// under unit-variance `H3VaeEncoder` latents); otherwise scoring falls back to the noiseless
/// patchified VAE latent. In both modes, emitted tokens carry the exact `noise_aug`-mixed 1×1
/// patches (bit-identical to unpruned!) and F64-averaged 2×2 pooled mixed patches at exact
/// `(y + 0.5, x + 0.5)` centroid coordinates. Target image latents are NEVER pruned.
///
/// A lone reference stays whole: it's mostly the picture to change, whether or not the request says so.
#[allow(clippy::too_many_arguments)]
pub fn pack_h3_image_condition_and_target_latents_with_prune(
    references: &[(u32, u32, &[f32])],
    reference_noise: &[(u32, u32, &[f32])],
    target_init: &[f32],
    target_latent_h: u32,
    target_latent_w: u32,
    noise_aug: f32,
    prune_cfg: Option<&SpatialRefPruneConfig>,
    rgb_guides: Option<&[SpatialRgbGuide]>,
    protect_first_ref: bool,
) -> Result<PackedH3ImageLatents> {
    pack_h3_image_condition_and_target_latents_with_pruning(
        references,
        reference_noise,
        target_init,
        target_latent_h,
        target_latent_w,
        noise_aug,
        prune_cfg,
        None,
        rgb_guides,
        protect_first_ref,
    )
}

/// Mix reference conditioning latents with Gaussian `noise_aug`, patchify, and apply:
/// 1. Targeted post-VAE border-connected pure-white studio-margin pruning (`white_margin_cfg`,
///    `cr-677`) on non-edit references (`!(idx == 0 && protect_first_ref)`) that trigger the
///    pure-white sheet detector (`>= 25%` border-connected flat white), keeping 100% of
///    foreground + interior white + 1-token safety halo at exact 1×1 integer RoPE coords with
///    `border_anchor_stride = 0`;
/// 2. Optional general [`SpatialRefPruneConfig`] compression (`prune_cfg`, `cr-612`) on
///    remaining non-lone secondary references that did not activate white-margin pruning.
///
/// Target image latents and edit/outpaint/upscale `<Picture 1>` (`protect_first_ref == true`)
/// are NEVER pruned.
#[allow(clippy::too_many_arguments)]
pub fn pack_h3_image_condition_and_target_latents_with_pruning(
    references: &[(u32, u32, &[f32])],
    reference_noise: &[(u32, u32, &[f32])],
    target_init: &[f32],
    target_latent_h: u32,
    target_latent_w: u32,
    noise_aug: f32,
    prune_cfg: Option<&SpatialRefPruneConfig>,
    white_margin_cfg: Option<&WhiteMarginPruneConfig>,
    rgb_guides: Option<&[SpatialRgbGuide]>,
    protect_first_ref: bool,
) -> Result<PackedH3ImageLatents> {
    if references.len() != reference_noise.len() {
        return Err(MinimaxH3Error::Geometry("references/noise len mismatch".into()));
    }
    if let Some(gs) = rgb_guides
        && gs.len() != references.len()
    {
        return Err(MinimaxH3Error::Geometry(format!(
            "rgb_guides len ({}) != references len ({})",
            gs.len(),
            references.len()
        )));
    }
    let patch_dim = H3_IMAGE_LATENT_CHANNELS * 4;
    let (level, inv_level) = (noise_aug, 1.0f32 - noise_aug);
    let (mut cond_rows, mut ref_row_count) = (Vec::new(), 0usize);
    let mut coords_per_ref: Vec<CompressedRefCoords> = Vec::with_capacity(references.len());
    let mut stats = SpatialRefPruneStats::default();
    let mut white_margin_pruned: Vec<WhiteMarginRefPruneLog> = Vec::new();
    let mut any_compressed = false;
    let protect_first_general = protect_first_ref || references.len() == 1;

    for (idx, (&(rh, rw, r_vals), &(nh, nw, n_vals))) in
        references.iter().zip(reference_noise.iter()).enumerate()
    {
        if rh != nh || rw != nw || r_vals.len() != n_vals.len() {
            return Err(MinimaxH3Error::Geometry("reference latent/noise shape mismatch".into()));
        }
        let mixed: Vec<f32> = r_vals
            .iter()
            .zip(n_vals.iter())
            .map(|(&l, &e)| level * l + inv_level * e)
            .collect();
        let mixed_patched =
            patchify_video_latents(&mixed, H3_IMAGE_LATENT_CHANNELS, 1, rh as usize, rw as usize)?;
        let (gh, gw) = ((rh / 2) as usize, (rw / 2) as usize);
        let orig_tokens = gh * gw;

        // 1. Targeted border-connected white-margin pruning on non-edit character references.
        if let Some(wm_cfg) = white_margin_cfg
            && !(idx == 0 && protect_first_ref)
            && let Some(guide) = rgb_guides.map(|gs| &gs[idx])
        {
            let wm_res = prune_white_margin_tokens_guide(guide, wm_cfg)
                .map_err(|e| MinimaxH3Error::Geometry(format!("h3 white_margin_prune ref {idx}: {e}")))?;
            if wm_res.activated {
                let filtered_mixed = wm_res
                    .filter_patch_rows(&mixed_patched, patch_dim)
                    .map_err(|e| MinimaxH3Error::Geometry(format!("h3 white_margin_prune ref {idx}: {e}")))?;
                stats.refs_compressed += 1;
                stats.tokens_before = stats.tokens_before.saturating_add(wm_res.total_tokens);
                stats.tokens_after = stats.tokens_after.saturating_add(wm_res.kept_tokens);
                stats.full_res_tokens = stats.full_res_tokens.saturating_add(wm_res.kept_tokens);
                stats.dropped_uniform_tokens =
                    stats.dropped_uniform_tokens.saturating_add(wm_res.dropped_tokens);
                white_margin_pruned.push(WhiteMarginRefPruneLog {
                    ref_idx: idx,
                    kept_tokens: wm_res.kept_tokens,
                    total_tokens: wm_res.total_tokens,
                    dropped_tokens: wm_res.dropped_tokens,
                });
                ref_row_count += wm_res.kept_tokens;
                cond_rows.extend_from_slice(&filtered_mixed);
                coords_per_ref.push(Some(wm_res.kept_coords_yx));
                any_compressed = true;
                continue;
            }
        }

        // 2. General spatial reference compression (Fast / Aggressive profiles) on non-lone refs.
        if let Some(cfg) = prune_cfg
            && !(idx == 0 && protect_first_general)
        {
            let clean_patched = patchify_video_latents(
                r_vals,
                H3_IMAGE_LATENT_CHANNELS,
                1,
                rh as usize,
                rw as usize,
            )?;
            let res = compress_spatial_ref_tokens_with_rgb_guide(
                &clean_patched,
                gh,
                gw,
                patch_dim,
                None,
                rgb_guides.map(|gs| &gs[idx]),
                cfg,
            )
            .map_err(|e| MinimaxH3Error::Geometry(format!("h3 spatial_prune ref {idx}: {e}")))?;
            if stats.record_result(&res) {
                let mut compressed_mixed = Vec::with_capacity(res.kept_tokens * patch_dim);
                for (&(cy, cx), &wt) in res.coords_yx.iter().zip(&res.weights) {
                    if wt == 1 {
                        let (yi, xi) = (cy as usize, cx as usize);
                        let off = (yi * gw + xi) * patch_dim;
                        compressed_mixed.extend_from_slice(&mixed_patched[off..off + patch_dim]);
                    } else {
                        let y0 = (cy - 0.5).round() as usize;
                        let x0 = (cx - 0.5).round() as usize;
                        let c00 = (y0 * gw + x0) * patch_dim;
                        let c01 = (y0 * gw + x0 + 1) * patch_dim;
                        let c10 = ((y0 + 1) * gw + x0) * patch_dim;
                        let c11 = ((y0 + 1) * gw + x0 + 1) * patch_dim;
                        for d in 0..patch_dim {
                            let avg = (f64::from(mixed_patched[c00 + d])
                                + f64::from(mixed_patched[c01 + d])
                                + f64::from(mixed_patched[c10 + d])
                                + f64::from(mixed_patched[c11 + d]))
                                * 0.25;
                            compressed_mixed.push(avg as f32);
                        }
                    }
                }
                ref_row_count += res.kept_tokens;
                cond_rows.extend_from_slice(&compressed_mixed);
                coords_per_ref.push(Some(res.coords_yx));
                any_compressed = true;
            } else {
                ref_row_count += orig_tokens;
                cond_rows.extend_from_slice(&mixed_patched);
                coords_per_ref.push(None);
            }
        } else {
            stats.record_uncompressed(orig_tokens);
            ref_row_count += orig_tokens;
            cond_rows.extend_from_slice(&mixed_patched);
            coords_per_ref.push(None);
        }
    }

    let target_rows = patchify_video_latents(
        target_init,
        H3_IMAGE_LATENT_CHANNELS,
        1,
        target_latent_h as usize,
        target_latent_w as usize,
    )?;
    Ok(PackedH3ImageLatents {
        cond_rows: (ref_row_count > 0).then_some(cond_rows),
        target_rows,
        cond_row_count: ref_row_count,
        ref_compressed_coords: any_compressed.then_some(coords_per_ref),
        spatial_stats: stats,
        white_margin_pruned,
    })
}

pub fn unpatchify_h3_image_rows(rows: &[f32], latent_h: u32, latent_w: u32) -> Result<Vec<f32>> {
    let (lh, lw) = (latent_h as usize, latent_w as usize);
    if lh == 0 || lw == 0 || !lh.is_multiple_of(2) || !lw.is_multiple_of(2) {
        return Err(MinimaxH3Error::Geometry(format!("expected positive even latent dims, got ({lh}x{lw})")));
    }
    let (gh, gw, patch_dim) = (lh / 2, lw / 2, H3_IMAGE_LATENT_CHANNELS * 4);
    if rows.len() != gh * gw * patch_dim {
        return Err(MinimaxH3Error::Geometry(format!("unpatchify_h3_image_rows len {} != {}", rows.len(), gh * gw * patch_dim)));
    }
    let mut out = vec![0.0f32; H3_IMAGE_LATENT_CHANNELS * lh * lw];
    for py in 0..gh {
        for px in 0..gw {
            let tok = &rows[(py * gw + px) * patch_dim..(py * gw + px + 1) * patch_dim];
            for c in 0..H3_IMAGE_LATENT_CHANNELS {
                for dy in 0..2 {
                    for dx in 0..2 {
                        out[(c * lh + py * 2 + dy) * lw + px * 2 + dx] = tok[c * 4 + dy * 2 + dx];
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Encode one reference RGB8 image through the shared 4-for-1 `H3VaeEncoder` using caller-supplied
/// `posterior_noise`, FP16 round-trip, even-patch cropping, and `(z - mean) / std`.
#[allow(clippy::too_many_arguments)]
pub async fn encode_h3_image_reference_rgb8(
    req: &mut Request<'_>,
    vae_slot: &str,
    enc_cfg: &H3VaeEncoderConfig,
    rgb8: &[u8],
    width: usize,
    height: usize,
    posterior_noise: &[f32],
    act_dtype: DType,
    use_tiling: bool,
) -> Result<(Vec<f32>, u32, u32)> {
    let ratio = enc_cfg.spatial_compression_ratio();
    let (crop_h, crop_w) = ((height / ratio) * ratio, (width / ratio) * ratio);
    if crop_h < 2 * ratio || crop_w < 2 * ratio {
        return Err(MinimaxH3Error::Geometry(format!("reference ({width}x{height}) too small")));
    }
    let mut cropped = Vec::with_capacity(crop_h * crop_w * 3);
    for y in 0..crop_h {
        let start = y * width * 3;
        cropped.extend_from_slice(&rgb8[start..start + crop_w * 3]);
    }
    let norm_px = normalize_rgb8_frames_to_ncthw(&cropped, 1, crop_h, crop_w)?;
    let (moments, msh) =
        encode_h3_vae_clip_f32(req, vae_slot, enc_cfg, &norm_px, [1, 3, 1, crop_h, crop_w], act_dtype, use_tiling).await?;
    let (lc, lat_h, lat_w) = (enc_cfg.latent_channels, msh[3], msh[4]);
    let expected = lc * lat_h * lat_w;
    if posterior_noise.len() != expected {
        return Err(MinimaxH3Error::Geometry(format!("posterior_noise len {} != {expected}", posterior_noise.len())));
    }
    let (mu, logvar) = moments.split_at(expected);
    let mut sampled: Vec<f32> = (0..expected)
        .map(|i| mu[i] + (0.5 * logvar[i].clamp(-30.0, 20.0)).exp() * posterior_noise[i])
        .collect();
    round_trip_f16_slice(&mut sampled);
    let (even_h, even_w) = ((lat_h / 2) * 2, (lat_w / 2) * 2);
    let (ch, csh) = slice_axis_f32(&sampled, &[1, lc, 1, lat_h, lat_w], 3, 0, even_h)?;
    let (mut cw, _) = slice_axis_f32(&ch, &csh, 4, 0, even_w)?;
    enc_cfg.latent_stats()?.normalize_slice_in_place(&mut cw, 1)?;
    Ok((cw, even_h as u32, even_w as u32))
}

/// Derive the single-source-of-truth [`WeightManifest`] for `MiniMaxH3ImageTransformer2DModel`
/// purely from `Ops::record` using the shared [`forward_h3_ref2va_dit_velocities`] forward pass
/// (with `fold_norm_weights: false` so `norm1.weight`/`norm2.weight` stay in the derived manifest).
pub fn h3_image_dit_weight_manifest(config: &MinimaxH3ImageConfig) -> Result<WeightManifest> {
    config.validate()?;
    let probe = ProbeWeightResolver;
    let h = config.dit.hidden_size as usize;
    let t_dim = config.dit.text_dim as usize;
    let patch_dim = config.dit.video_patch_dim() as usize;
    let half = config.dit.rotary_dim() / 2;

    let refiner_g = Ops::record(
        &[("text", TensorDesc::contiguous(vec![2, t_dim], DType::Bf16))],
        &probe,
        |ops, xs| forward_h3_token_refiner(ops, &config.dit, xs[0]),
    )
    .map_err(|e| MinimaxH3Error::Config(e.to_string()))?;

    let mut graphs = vec![refiner_g];
    let blocks = H3DitBlockSpec {
        segments: vec![
            H3PackedSegment { start: 0, len: 2, t_slot: 0, tag: H3_IMAGE_TEXT_TAG },
            H3PackedSegment { start: 2, len: 2, t_slot: 0, tag: H3_IMAGE_TAG },
        ],
        step_idx: 0,
        total_steps: config.num_pdd_heads,
        global_seq_len: 4,
        protected_prefix: 2,
        attn_policy: AttentionPolicy::default(),
        outlier_key_blocks: vec![false; config.dit.num_layers],
        sequence_parallel: false,
        ff_stripes: 1,
        fold_norm_weights: false,
    };
    for step_idx in 0..config.num_pdd_heads {
        let step_spec = H3Ref2VaStepSpec {
            blocks: blocks.clone(),
            pack_runs: vec![
                H3PackRun::Static { offset: 0, len: 2 },
                H3PackRun::TargetVideo { offset: 0, len: 2 },
            ],
            target_video_len: 2,
            target_audio_len: 0,
            update_video: true,
            update_audio: false,
            video_proj_name: Some(format!("pdd_proj_out.{step_idx}")),
        };
        let g = Ops::record(
            &[
                ("target", TensorDesc::contiguous(vec![2, patch_dim], DType::F32)),
                ("text", TensorDesc::contiguous(vec![2, h], DType::Bf16)),
                ("adaln", TensorDesc::contiguous(vec![config.dit.num_layers, 2, 6, h], DType::Bf16)),
                ("norm_out", TensorDesc::contiguous(vec![1, 2, h], DType::Bf16)),
                ("cos", TensorDesc::contiguous(vec![4, half], DType::F32)),
                ("sin", TensorDesc::contiguous(vec![4, half], DType::F32)),
            ],
            &probe,
            |ops, xs| {
                let (vp, _) = forward_h3_ref2va_dit_velocities(
                    ops, &config.dit, &step_spec, xs[0], None, Some(xs[1]), None, xs[2], xs[3], xs[4], xs[5], None, None,
                )?;
                Ok(vp.expect("video velocity"))
            },
        )
        .map_err(|e| MinimaxH3Error::Config(e.to_string()))?;
        graphs.push(g);
    }

    if config.dit.modulation == MinimaxH3Modulation::Full {
        let adaln_g = Ops::record_multi(
            &[("sin", TensorDesc::contiguous(vec![1, config.dit.freq_dim as usize], DType::F32))],
            &probe,
            |ops, xs| {
                let (temb, norm_out) = forward_h3_adaln_time_embed(ops, &config.dit, xs[0])?;
                let mut outs = vec![norm_out];
                for i in 0..config.dit.num_layers {
                    outs.push(forward_h3_adaln_block_proj(ops, &config.dit, i, temb)?);
                }
                Ok(outs)
            },
        )
        .map_err(|e| MinimaxH3Error::Config(e.to_string()))?;
        graphs.push(adaln_g);
    } else {
        let layout = config.effective_adaln_table_layout()?;
        let t_rows = layout.num_timesteps();
        let b_rows = layout.num_block_rows();
        let tbl_g = Ops::record_multi(
            &[],
            &probe,
            |ops, _| {
                let mut outs = vec![ops.weight_tensor("norm_out.table", &[t_rows, 2, h], DType::Bf16)?];
                for i in 0..config.dit.num_layers {
                    outs.push(ops.weight_tensor(
                        &format!("transformer_blocks.{i}.adaln_proj.table"),
                        &[b_rows, 6, h],
                        DType::Bf16,
                    )?);
                }
                Ok(outs)
            },
        )
        .map_err(|e| MinimaxH3Error::Config(e.to_string()))?;
        graphs.push(tbl_g);
    }

    let refs: Vec<&strassen::exec::OpGraph> = graphs.iter().collect();
    derive_manifest_from_graphs(&refs, Some("model"), |key| {
        key == "context_embedder.weight"
            || (key.starts_with("token_refiner.refiner_blocks.")
                && key.ends_with(".weight")
                && (key.contains(".attn.to_") || key.contains(".ff.net.")))
            || (key.starts_with("transformer_blocks.")
                && key.ends_with(".weight")
                && (key.contains(".attn.to_") || key.contains(".ff.net.")))
    })
    .map_err(|e| MinimaxH3Error::Config(e.to_string()))
}

// ============================================================================
// Checkpoint-Bundled MiniMax-H3-Image-PE Prompt Assets & LLM Prompt Loader
// ============================================================================

const H3_IMAGE_PE_ASPECT_PREFIX: &str = "User Aspect Ratio Selection: ";

/// Verbatim prompt assets loaded from a `minimaxai/minimax-h3-image-pe` checkpoint
/// (`prompt/t2i/system_prompt.txt`, `prompt/t2i/task_prompt.txt`, `prompt/edit/task_prompt.txt`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct H3ImagePeAssets {
    pub t2i_system: String,
    pub t2i_task: String,
    pub edit_task: String,
}

impl H3ImagePeAssets {
    /// Format one MiniMax-H3-Image-PE turn into `(system_prompt, user_prompt)` matching the
    /// authors' verbatim `expander.py` / [`format_h3_image_pe_prompt`] T2I and Edit layouts.
    pub fn format_turn(&self, text: &str, media_sizes: &[(u32, u32)]) -> (String, String) {
        let preamble = H3_IMAGE_PE_XHIGH_PREAMBLE.trim();
        let rules_tpl = H3_IMAGE_PE_CONTENT_RULES_TEMPLATE.trim();
        if media_sizes.is_empty() {
            let sys = format!(
                "{preamble}\n\n{}\n\n{}",
                self.t2i_system.trim(),
                rules_tpl.replace("{}", "input_text")
            );
            return (sys, format_python_single_placeholder(&self.t2i_task, text));
        }
        let sys = format!(
            "{preamble}\n\n{}",
            rules_tpl.replace("{}", "the User Editing Instruction")
        );
        let (ratio_sel, raw_instr) = text
            .strip_prefix(H3_IMAGE_PE_ASPECT_PREFIX)
            .and_then(|r| r.split_once("\n\n"))
            .map(|(r, b)| {
                (
                    if r.trim().is_empty() { "adaptive" } else { r.trim() },
                    b,
                )
            })
            .unwrap_or(("adaptive", text));
        let count = media_sizes.len();
        let mut user = format!(
            "{}Reference Image Count:\n{count} input image(s), labeled <Picture 1> through <Picture {count}>.",
            self.edit_task
        );
        for (i, &(w, h)) in media_sizes.iter().enumerate() {
            user.push_str(&format!(
                "Reference Media:\n- <Picture {}> [aspect_ratio {}]{H3_IMAGE_PE_MEDIA_MARKER}",
                i + 1,
                reduced_aspect_ratio(w, h)
            ));
        }
        let json_req =
            serde_json::to_string(raw_instr).unwrap_or_else(|_| format!("{raw_instr:?}"));
        user.push_str(&format!(
            "\nUser Editing Instruction (JSON string):\n{json_req}\n\n\
             User Aspect Ratio Selection:\n{ratio_sel}\n\n\
             Apply the instructions above to the supplied inputs and reference images. \
             Output only the required two-field JSON object."
        ));
        (sys, user)
    }
}

impl strassen_model::CheckpointTurnFormatter for H3ImagePeAssets {
    fn format_turn(&self, text: &str, media_sizes: &[(u32, u32)]) -> (String, String) {
        H3ImagePeAssets::format_turn(self, text, media_sizes)
    }
}

fn load_h3_image_pe_assets_from_components(
    ckpt: &tensorfs::store::Checkpoint,
    search_components: &[&Component],
) -> Option<H3ImagePeAssets> {
    let required = [
        H3_IMAGE_PE_T2I_SYSTEM_ASSET,
        H3_IMAGE_PE_T2I_TASK_ASSET,
        H3_IMAGE_PE_EDIT_TASK_ASSET,
    ];
    let comp = search_components
        .iter()
        .copied()
        .find(|c| required.iter().all(|asset| c.assets.contains_key(*asset)))?;
    let read = |asset: &str| {
        ckpt.asset(&comp.name, asset)
            .ok()
            .and_then(|b| String::from_utf8(b).ok())
            .filter(|s| !s.trim().is_empty())
    };
    Some(H3ImagePeAssets {
        t2i_system: read(H3_IMAGE_PE_T2I_SYSTEM_ASSET)?.trim().to_owned(),
        t2i_task: read(H3_IMAGE_PE_T2I_TASK_ASSET)?,
        edit_task: read(H3_IMAGE_PE_EDIT_TASK_ASSET)?,
    })
}

/// Optional checkpoint-bundled MiniMax-H3-Image-PE prompt assets (`prompt/t2i/system_prompt.txt`,
/// `prompt/t2i/task_prompt.txt`, `prompt/edit/task_prompt.txt`) read verbatim from checkpoint
/// assets (zero weight I/O).
pub fn load_checkpoint_h3_image_pe_assets(
    ckpt: &tensorfs::store::Checkpoint,
    component: Option<&str>,
) -> Option<H3ImagePeAssets> {
    let comps = strassen_model::native_llm::prompt_asset_search_components(ckpt, component);
    load_h3_image_pe_assets_from_components(ckpt, &comps)
}

/// [`strassen_model::CheckpointPromptAssetLoader`] wiring `minimaxai/minimax-h3-image-pe`
/// checkpoints transparently into the generic Strassen LLM runtime (`cr-470`).
pub struct H3ImagePePromptLoader;

impl strassen_model::CheckpointPromptAssetLoader for H3ImagePePromptLoader {
    fn id(&self) -> &'static str {
        "minimax_h3_image_pe"
    }

    fn load(
        &self,
        ckpt: &tensorfs::store::Checkpoint,
        search_components: &[&Component],
    ) -> Option<std::sync::Arc<dyn strassen_model::CheckpointTurnFormatter>> {
        load_h3_image_pe_assets_from_components(ckpt, search_components)
            .map(|assets| std::sync::Arc::new(assets) as std::sync::Arc<dyn strassen_model::CheckpointTurnFormatter>)
    }
}

/// Register MiniMax-H3's [`H3ImagePePromptLoader`] onto `registry` (idempotent).
pub fn register_llm_prompt_loaders(registry: &mut strassen_model::LlmArchRegistry) {
    registry.register_prompt_loader(std::sync::Arc::new(H3ImagePePromptLoader));
}

/// Register MiniMax-H3's [`H3ImagePePromptLoader`] onto the process-wide default
/// [`strassen_model::LlmArchRegistry`] (idempotent).
pub fn register_global_llm_prompt_loaders() {
    strassen_model::register_global_prompt_asset_loader(std::sync::Arc::new(H3ImagePePromptLoader));
}

#[cfg(test)]
mod pe_asset_tests {
    use std::collections::BTreeMap;

    use strassen_model::native_llm::{
        LlmArchRegistry, load_checkpoint_prompt_formatter_with_registry,
        load_checkpoint_system_prompt,
    };
    use tensorfs::format::{Body, ClassRef, Config, Dtype, Header, Location, Metadata, Tensor};
    use tensorfs::store::Store;

    use super::*;

    fn dummy_tensor(key: &str, slot: u64) -> Tensor {
        Tensor {
            key: key.to_owned(),
            dtype: Dtype::BF16,
            shape: vec![4, 4],
            body: Body::Data(Location {
                chunk: 0,
                offset: slot * tensorfs::format::ALIGN,
                length: 32,
            }),
        }
    }

    #[test]
    fn h3_image_pe_assets_load_verbatim_and_format_t2i_and_edit_turns() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let chunk_ref = store
            .put_bytes(&vec![0u8; (4 * tensorfs::format::ALIGN) as usize])
            .unwrap();

        let mut h3_assets = BTreeMap::new();
        h3_assets.insert(
            H3_IMAGE_PE_T2I_SYSTEM_ASSET.into(),
            store.put_bytes(b"  Verbatim T2I system rules.  \n").unwrap(),
        );
        h3_assets.insert(
            H3_IMAGE_PE_T2I_TASK_ASSET.into(),
            store
                .put_bytes(b"JSON schema: {{\"expanded_caption\": \"...\"}}\nInput: {}")
                .unwrap(),
        );
        h3_assets.insert(
            H3_IMAGE_PE_EDIT_TASK_ASSET.into(),
            store.put_bytes(b"Verbatim Edit task header.\n").unwrap(),
        );
        let hdr_h3 = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::new("transformers", "5", "Qwen3_5ForConditionalGeneration"),
                config: Config::new(),
                tensors: vec![
                    dummy_tensor("model.language_model.embed_tokens.weight", 0),
                    dummy_tensor("lm_head.weight", 1),
                ],
                assets: h3_assets,
                config_file: None,
            }],
            Metadata::new(),
        )
        .unwrap();
        let href = store.put_bytes(&hdr_h3.to_cbor().unwrap()).unwrap();
        let ck_h3 = store.checkpoint(&href).unwrap();

        assert_eq!(load_checkpoint_system_prompt(&ck_h3, Some("model")), None);
        let pe = load_checkpoint_h3_image_pe_assets(&ck_h3, Some("model"))
            .expect("must load MiniMax-H3-Image-PE assets from model component");
        assert_eq!(pe.t2i_system, "Verbatim T2I system rules.");

        // Also verify round-trip through generic LlmArchRegistry prompt loader!
        let mut reg = LlmArchRegistry::new();
        register_llm_prompt_loaders(&mut reg);
        let fmt = load_checkpoint_prompt_formatter_with_registry(&reg, &ck_h3, Some("model"))
            .expect("registry prompt loader must match H3-Image-PE checkpoint");

        let (t2i_sys, t2i_usr) = fmt.format_turn("a glass fox at dusk", &[]);
        assert!(t2i_sys.contains(H3_IMAGE_PE_XHIGH_PREAMBLE));
        assert!(t2i_sys.contains("Verbatim T2I system rules."));
        assert!(t2i_sys.contains("Depict exactly what input_text asks for"));
        assert_eq!(
            t2i_usr,
            "JSON schema: {\"expanded_caption\": \"...\"}\nInput: a glass fox at dusk"
        );

        let (edit_sys, edit_usr) = fmt.format_turn(
            "User Aspect Ratio Selection: 16:9\n\nreplace the mug with a brass lantern",
            &[(1024, 576), (800, 800)],
        );
        assert!(edit_sys.contains(H3_IMAGE_PE_XHIGH_PREAMBLE));
        // Its spec says so (`says_content_rule`), so it isn't told again.
        for system in [&t2i_sys, &edit_sys] {
            assert!(system.contains(cozy_plugin_spec::content_rule::NOBODY));
        }
        assert!(edit_sys.contains("Depict exactly what the User Editing Instruction asks for"));
        assert!(edit_usr.starts_with(
            "Verbatim Edit task header.\nReference Image Count:\n2 input image(s), labeled <Picture 1> through <Picture 2>."
        ));
        assert!(edit_usr.contains("- <Picture 1> [aspect_ratio 16:9]<__media__>"));
        assert!(edit_usr.contains("- <Picture 2> [aspect_ratio 1:1]<__media__>"));
        assert!(edit_usr.contains("\"replace the mug with a brass lantern\""));
        assert!(edit_usr.contains("User Aspect Ratio Selection:\n16:9"));

        // Verify end-to-end `opened()` placement of attached images into H3-Image-PE edit turns.
        let edit_conv = strassen_model::user_message(vec![
            strassen_model::PlanPart::Image {
                artifact_id: "llm:images.0".into(),
            },
            strassen_model::PlanPart::Image {
                artifact_id: "llm:images.1".into(),
            },
            strassen_model::PlanPart::Text {
                text: "User Aspect Ratio Selection: 16:9\n\nchange sky to sunset".into(),
            },
        ]);
        let (opened_sys, opened_conv) = strassen_model::opened(
            "",
            "",
            None,
            Some(fmt.as_ref()),
            &edit_conv,
            |part| {
                Ok(match part {
                    strassen_model::PlanPart::Image { artifact_id }
                        if artifact_id.ends_with(".0") =>
                    {
                        (1024, 576)
                    }
                    _ => (800, 800),
                })
            },
        )
        .unwrap();
        assert!(opened_sys.contains(H3_IMAGE_PE_XHIGH_PREAMBLE));
        let rendered: String = opened_conv[0]
            .parts
            .iter()
            .map(|p| match p {
                strassen_model::PlanPart::Text { text } => text.clone(),
                strassen_model::PlanPart::Image { artifact_id }
                | strassen_model::PlanPart::Video { artifact_id, .. } => {
                    format!("[{}]", artifact_id.rsplit('.').next().unwrap())
                }
            })
            .collect();
        assert!(rendered.contains("- <Picture 1> [aspect_ratio 16:9][0]"), "{rendered}");
        assert!(rendered.contains("- <Picture 2> [aspect_ratio 1:1][1]"), "{rendered}");
    }
}
