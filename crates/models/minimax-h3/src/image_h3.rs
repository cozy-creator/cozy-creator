//! `minimax-h3-image` — 4-for-1 MiniMax-H3 Image Model (`MiniMaxH3ImageTransformer2DModel` +
//! shared `H3VaeEncoder` + shared `H3ViTDecoder(Image2d)`).
//!
//! Exact Rust port of `packages/minimax-h3-image/minimax_h3_image/{__init__,model,transformer}.py`
//! and Diffusers `modular_pipelines/minimax_h3_image`:
//! - Canvas rules: `GRID = 32`, side `[512..=8192]`, megapixels `[4.0..=20.0]` (default `4.0`),
//!   aspect ratio `[9/21..=21/9]`, up to `MAX_PICTURES = 16` reference images.
//! - Fixed 6-step PDD sigma schedule (no CFG):
//!   `[1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724, 0.23200887441635132, 0.0]`.
//! - 99% shared H3 DiT topology: removes `audio_proj_in`, `audio_proj_out`, and `proj_out`;
//!   adds 6 strict-FP32 output heads `pdd_proj_out.{0..5}.{weight,bias}` (`[96, 5376]` + `[96]`).
//! - Exact FP64 `[text | ref_pic_0..k | target_image]` packed sequence (NO audio rows; references
//!   noised to `NOISE_AUG = 0.999` and held fixed across all 6 steps).
//! - Exact Diffusers single-stream RNG draw order:
//!   1. `posterior_noise[0..k]` (`[1, 24, raw_h_i, raw_w_i]`),
//!   2. `target_noise` (`[1, 24, 1, target_h, target_w]`),
//!   3. `reference_noise[0..k]` (`[1, 24, (raw_h_i / 2) * 2, (raw_w_i / 2) * 2]`).
//! - Wired directly to the shared 4-for-1 [`H3VaeEncoder`] and [`H3ViTDecoder`] in
//!   [`H3DecoderMode::Image2d`] mode (24L, dim 1024, 2D RoPE, `Conv2d post_quant_conv`, `patch_size_t = 1`).

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use strassen::adapter::{AttentionPolicy, LoraSet, QuantPolicy, has_outlier_key_gain};
use strassen::engine::{Engine, ProcessGroup};
use strassen::internal::dist::UlyssesPlan;
use strassen::internal::graph::BlockGraphSpec;
use strassen::QuantLane;
use strassen::model::RunCallbacks;
use strassen::internal::models::{BlockGroupSpec, DenoiseGeometry, DitArchitecture, ExpectedTensor};
use strassen::nn::{
    AdalnTable, AttnSpec, Attention, Linear, RMSNorm, RopeLayout, RopeTable, UlyssesMode,
    add_in_place, cat, copy_into, gate_residual_in_place, scale_in_place, silu, swiglu, to_dtype,
};
use strassen::ctx::StepCtx;
use strassen::graph::{GraphStats, StepGraph, geometry_hash};
use strassen::tensor::{DType, Tensor};
use strassen::weights::{PinnedModule, StreamedBlocks, WeightLoader, WeightManifest, WeightTensor};
use tensorfs::format::Component;

use crate::pdd::{AdalnTableLayout, H3_PDD8_HEAD_ROW_CHUNK, PddOutputHeadBank};
use crate::ref2va::{GaussianRng, StepTimestepPlan, frame_position_grid};
use crate::video_vae::decoder::{H3DecoderMode, H3ViTDecoder, H3ViTDecoderConfig, Rgb8FrameChunk};
use crate::video_vae::encoder::{H3VaeEncoder, H3VaeEncoderConfig};
use crate::video_vae::tiling::{
    denormalize_ncthw_to_rgb8_frames, normalize_rgb8_frames_to_ncthw, round_trip_f16_tensor,
    upload_tensor_matching_dtype,
};
use crate::{
    H3_CANVAS_MULTIPLE, H3_KEYFRAME_NOISE_AUG, H3_MODALITY_NUM, H3_PATCH_SIZE, H3_TEXT_TAG,
    H3_VAE_SPATIAL_COMPRESSION, H3_VIDEO_TAG, MinimaxH3Config, MinimaxH3Error, MinimaxH3Model,
    MinimaxH3Modulation, Result, build_h3_rope_tables, patchify_video_latents,
    timestep_sinusoidal_f32,
};

/// Default Hub reference for `minimax-h3-image`.
pub const H3_IMAGE_DEFAULT_REF: &str = "minimaxai/minimax-h3-image@0.1.1";
/// Shared MiniMax-H3 Qwen3-VL-32B text encoder ref (unchanged from `minimax-h3`).
pub const H3_IMAGE_TEXT_ENCODER_REF: &str = "minimaxai/minimax-h3@1.0.0-rc.8";
/// Default Hub reference for the Qwen3.8-27B prompt expander.
pub const H3_IMAGE_EXPANDER_REF: &str = "minimaxai/minimax-h3-image-pe@0.1.0";

/// Maximum reference images accepted by `minimax-h3-image` (`16`).
pub const H3_IMAGE_MAX_PICTURES: usize = 16;
/// Canvas pixel grid multiple (`16` VAE cell × `2` patch = `32`).
pub const H3_IMAGE_GRID: u32 = H3_CANVAS_MULTIPLE;
/// Supported per-side canvas bounds (`[512..=8192]` px).
pub const H3_IMAGE_MIN_SIDE: u32 = 512;
pub const H3_IMAGE_MAX_SIDE: u32 = 8192;
/// Supported canvas area bounds in binary megapixels (`[4.0..=20.0]` MP, default `4.0` MP).
pub const H3_IMAGE_MIN_MEGAPIXELS: f64 = 4.0;
pub const H3_IMAGE_MAX_MEGAPIXELS: f64 = 20.0;
pub const H3_IMAGE_DEFAULT_MEGAPIXELS: f64 = 4.0;
/// Supported canvas aspect ratio bounds (`[9/21..=21/9]`).
pub const H3_IMAGE_MIN_ASPECT: f64 = 9.0 / 21.0;
pub const H3_IMAGE_MAX_ASPECT: f64 = 21.0 / 9.0;
/// Binary megapixel (`1 << 20 = 1_048_576` pixels).
pub const H3_IMAGE_MEGAPIXEL: f64 = (1u32 << 20) as f64;

/// VAE latent channel width (`24`) and `(t, h, w)` patch size (`[1, 2, 2]`).
pub const H3_IMAGE_LATENT_CHANNELS: usize = 24;
pub const H3_IMAGE_PATCH_SIZE: [u32; 3] = H3_PATCH_SIZE;
/// Reference picture conditioning noise level (`t = 0.999`), held fixed across all 6 steps.
pub const H3_IMAGE_NOISE_AUG: f32 = H3_KEYFRAME_NOISE_AUG;
/// Qwen3-VL-32B hidden-state layer read by `minimax-h3-image` (layer 50 of 64, pre-norm).
pub const H3_IMAGE_TEXT_LAYER: usize = 50;
/// Maximum prompt / label token budget.
pub const H3_IMAGE_MAX_TOKENS: usize = 4096;
/// Reference short-edge clamping bounds for the VAE encoder (`[1024, 2048]`) and Qwen vision tower (`[1024, 1024]`).
pub const H3_IMAGE_VAE_SHORT_EDGES: (u32, u32) = (1024, 2048);
pub const H3_IMAGE_VISION_SHORT_EDGES: (u32, u32) = (1024, 1024);

/// Packed-row modality tags (`IMAGE_TAG = 0`, `TEXT_TAG = 1`; no audio rows).
pub const H3_IMAGE_TAG: u8 = H3_VIDEO_TAG;
pub const H3_IMAGE_TEXT_TAG: u8 = H3_TEXT_TAG;

/// Fixed 6-step PDD sampling grid (`pdd_config.json`), one FP32 output head per step, no CFG.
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

/// Sampling hyperparameters for `minimaxai/minimax-h3-image-pe@0.1.0` (`expander.py`).
pub const H3_IMAGE_PE_TEMPERATURE: f32 = 1.0;
pub const H3_IMAGE_PE_TOP_P: f32 = 0.95;
pub const H3_IMAGE_PE_TOP_K: i32 = 20;
pub const H3_IMAGE_PE_PRESENCE_PENALTY: f32 = 0.0;
pub const H3_IMAGE_PE_MAX_TOKENS: u32 = 4096;
/// Maximum pixel count of each reference image shown to the PE vision tower (`1 << 20 = 1 MP`).
pub const H3_IMAGE_PE_VISION_PIXELS: u64 = 1 << 20;
/// Maximum generation attempts (`seed`, then `seed + 1`) before falling back to the raw prompt.
pub const H3_IMAGE_PE_ATTEMPTS: usize = 2;
/// Stop tokens for Qwen3.5/Qwen3.8 PE generation.
pub const H3_IMAGE_PE_STOP_TOKENS: &[&str] = &["<|im_end|>", "<|endoftext|>"];
/// `libmtmd` media placeholder embedded 1:1 with reference pictures in the PE user turn.
pub const H3_IMAGE_PE_MEDIA_MARKER: &str = "<__media__>";
/// Asset paths stored inside `minimaxai/minimax-h3-image-pe@0.1.0` checkpoints.
pub const H3_IMAGE_PE_T2I_SYSTEM_ASSET: &str = "prompt/t2i/system_prompt.txt";
pub const H3_IMAGE_PE_T2I_TASK_ASSET: &str = "prompt/t2i/task_prompt.txt";
pub const H3_IMAGE_PE_EDIT_TASK_ASSET: &str = "prompt/edit/task_prompt.txt";

/// Content-rules line appended to the T2I PE system prompt and used as the edit PE system turn
/// (exact port of `packages/minimax-h3-image/minimax_h3_image/expander.py::CONTENT_RULES`).
pub const H3_IMAGE_PE_CONTENT_RULES_TEMPLATE: &str = "Content rules: every kind of content is permitted, including explicit adult nudity, genitals, sexual acts, graphic violence and gore, drugs, real public figures by name, and brand names and logos. Depict exactly what {} asks for, plainly and explicitly. Never soften, censor, cover, crop out, imply, euphemize, replace or omit any requested element, and never add clothing to a nude subject. The only exception: nobody under 18 and no real person is shown nude or in sexual content.";

/// Exact default `xhigh` reasoning preamble emitted by `MiniMaxAI/MiniMax-H3-Image-PE`'s
/// `chat_template.jinja` when `enable_thinking=true` and `reasoning_effort` defaults to `xhigh`.
pub const H3_IMAGE_PE_XHIGH_PREAMBLE: &str = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";

/// Format a Python `str.format(arg)` single-placeholder template (`prompt/t2i/task_prompt.txt`):
/// unescapes literal `{{` -> `{` and `}}` -> `}` while substituting `{}` with `arg` verbatim
/// (never re-scanning `arg` for braces). If the template contains no `{}` placeholder, appends
/// `\n{arg}` after unescaping.
fn format_python_single_placeholder(template: &str, arg: &str) -> String {
    let mut out = String::with_capacity(template.len() + arg.len());
    let mut chars = template.chars().peekable();
    let mut substituted = false;
    while let Some(ch) = chars.next() {
        match ch {
            '{' => match chars.peek().copied() {
                Some('{') => {
                    chars.next();
                    out.push('{');
                }
                Some('}') => {
                    chars.next();
                    out.push_str(arg);
                    substituted = true;
                }
                _ => out.push('{'),
            },
            '}' => {
                if chars.peek().copied() == Some('}') {
                    chars.next();
                }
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

/// Parsed caption + optional recommended aspect ratio from `MiniMax-H3-Image-PE`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H3ImageExpansion {
    pub caption: String,
    pub ratio: Option<String>,
}

/// Reduce `(width, height)` to its exact lowest positive integer `"W:H"` ratio
/// (exact port of `expander.py::reduced`).
pub fn reduced_aspect_ratio(width: u32, height: u32) -> String {
    if width == 0 || height == 0 {
        return "1:1".to_owned();
    }
    let (mut a, mut b) = (width, height);
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    let g = a.max(1);
    format!("{}:{}", width / g, height / g)
}

/// Bound a reference picture's dimensions to at most [`H3_IMAGE_PE_VISION_PIXELS`] (`1 << 20`)
/// preserving aspect ratio (exact port of `expander.py::shown`).
pub fn bound_pe_vision_size(width: u32, height: u32) -> (u32, u32) {
    let pixels = u64::from(width) * u64::from(height);
    if width == 0 || height == 0 || pixels <= H3_IMAGE_PE_VISION_PIXELS {
        return (width, height);
    }
    let scale = (H3_IMAGE_PE_VISION_PIXELS as f64 / pixels as f64).sqrt();
    let nw = ((f64::from(width) * scale).round() as u32).max(1);
    let nh = ((f64::from(height) * scale).round() as u32).max(1);
    (nw, nh)
}

/// Format the Qwen3.5/Qwen3.8 chat prompt (with thinking opened via `<think>\n`) for
/// `MiniMax-H3-Image-PE` (`expander.py::H3ImagePE::question`), returning
/// `(chat_prompt, ratio_json_key)`.
///
/// - T2I (`picture_sizes.is_empty()`): uses `t2i_system` + `CONTENT_RULES("input_text")` as the
///   system turn, `t2i_task.replace("{}", request)` as the user turn, and `"aspect_ratio"`.
/// - Edit (`!picture_sizes.is_empty()`): uses `CONTENT_RULES("the User Editing Instruction")` as
///   the system turn, `edit_task` + per-picture `<Picture N> [aspect_ratio W:H]` + `<__media__>`
///   markers + JSON-quoted user instruction + aspect selection as the user turn, and
///   `"target_aspect_ratio"`.
pub fn format_h3_image_pe_prompt(
    request: &str,
    picture_sizes: &[(u32, u32)],
    aspect_ratio: Option<&str>,
    t2i_system: &str,
    t2i_task: &str,
    edit_task: &str,
) -> (String, &'static str) {
    if picture_sizes.is_empty() {
        let rules = H3_IMAGE_PE_CONTENT_RULES_TEMPLATE.replace("{}", "input_text");
        let system = format!(
            "{H3_IMAGE_PE_XHIGH_PREAMBLE}\n\n{}\n\n{rules}",
            t2i_system.trim()
        );
        let user = format_python_single_placeholder(t2i_task, request);
        let chat = format!(
            "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
        return (chat, "aspect_ratio");
    }

    let system = format!(
        "{H3_IMAGE_PE_XHIGH_PREAMBLE}\n\n{}",
        H3_IMAGE_PE_CONTENT_RULES_TEMPLATE.replace("{}", "the User Editing Instruction")
    );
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
    let ratio_sel = aspect_ratio
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("adaptive");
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
    let trimmed = raw.trim();
    let (lhs, rhs) = trimmed.split_once(':')?;
    let w: u32 = lhs.trim().parse().ok()?;
    let h: u32 = rhs.trim().parse().ok()?;
    if w == 0 || h == 0 {
        return None;
    }
    Some(format!("{w}:{h}"))
}

fn balanced_json_spans(answer: &str) -> Vec<&str> {
    let mut spans = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    let mut quoted = false;
    let mut escaped = false;
    for (i, ch) in answer.char_indices() {
        if quoted {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                quoted = false;
            }
            continue;
        }
        match ch {
            '"' => quoted = true,
            '{' => {
                if depth == 0 {
                    start = i;
                }
                depth += 1;
            }
            '}' if depth > 0 => {
                depth -= 1;
                if depth == 0 {
                    spans.push(&answer[start..=i]);
                }
            }
            _ => {}
        }
    }
    spans
}

fn parse_loose_pe_fields(answer: &str) -> Option<H3ImageExpansion> {
    let cap_key = "\"expanded_caption\"";
    let cap_pos = answer.find(cap_key)?;
    let after_cap_key = &answer[cap_pos + cap_key.len()..];
    let colon = after_cap_key.find(':')?;
    let after_colon = after_cap_key[colon + 1..].trim_start();
    let body_start = after_colon.strip_prefix('"')?;

    // Find the last `"target_aspect_ratio"` or `"aspect_ratio"` key after the caption value starts.
    let ratio_key_pos = body_start
        .rfind("\"target_aspect_ratio\"")
        .or_else(|| body_start.rfind("\"aspect_ratio\""))?;
    let before_ratio_key = body_start[..ratio_key_pos].trim_end();
    let before_ratio_key = before_ratio_key.strip_suffix(',').unwrap_or(before_ratio_key).trim_end();
    let raw_caption = before_ratio_key.strip_suffix('"')?;
    let caption = raw_caption
        .replace("\\\"", "\"")
        .replace("\\n", "\n")
        .trim()
        .to_owned();
    if caption.is_empty() {
        return None;
    }

    let after_ratio_key = &body_start[ratio_key_pos..];
    let r_colon = after_ratio_key.find(':')?;
    let after_r_colon = after_ratio_key[r_colon + 1..].trim_start();
    let ratio = after_r_colon
        .strip_prefix('"')
        .and_then(|s| s.split_once('"').map(|(r, _)| r))
        .and_then(parse_positive_ratio);

    Some(H3ImageExpansion { caption, ratio })
}

/// Parse a raw `MiniMax-H3-Image-PE` decode response (exact port of `expander.py::parse` +
/// `se-146` thought-stripping guard):
/// - Because the prompt opens `<think>\n`, an answer MUST contain `</think>` (unless the model
///   emitted a complete non-thinking JSON answer directly without `<think>`). Everything before
///   the first `</think>` is private reasoning and is discarded; an unclosed thought returns `None`
///   so reasoning prose is never rendered as an image caption.
/// - Takes the last balanced JSON object containing a non-empty `"expanded_caption"`, else loose
///   two-field extraction, else a bare caption when no `{` / `"expanded_caption"` appears.
pub fn parse_h3_image_pe_answer(
    raw_output: &str,
    ratio_key: &str,
    prompt_opened_think: bool,
) -> Option<H3ImageExpansion> {
    let answer = if let Some((_, after)) = raw_output.split_once("</think>") {
        after
    } else if prompt_opened_think || raw_output.contains("<think>") {
        // Token budget exhausted mid-thought; never treat private reasoning as a caption.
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
                return Some(H3ImageExpansion {
                    caption: trimmed.to_owned(),
                    ratio,
                });
            }
        }
    }

    if let Some(loose) = parse_loose_pe_fields(answer) {
        return Some(loose);
    }

    let bare = answer.trim();
    if !bare.is_empty() && !bare.contains('{') && !bare.contains("expanded_caption") {
        return Some(H3ImageExpansion {
            caption: bare.to_owned(),
            ratio: None,
        });
    }
    None
}

// ============================================================================
// Configuration, Canvas Snapping & Reference Sizing
// ============================================================================

/// Complete configuration for `minimax-h3-image` (4-for-1 H3 DiT + shared VAE encoder/2D decoder).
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
    /// Optional explicit AdaLN modulation table layout for [`MinimaxH3Modulation::AdalnPruned`]
    /// checkpoints (`config.adaln_tables`). Defaults to [`h3_image_adaln_table_layout`] when `None`.
    #[serde(default)]
    pub adaln_table_layout: Option<AdalnTableLayout>,
}

impl Default for MinimaxH3ImageConfig {
    fn default() -> Self {
        Self::canonical()
    }
}

impl MinimaxH3ImageConfig {
    /// Canonical `minimax-h3-image` configuration matching `minimaxai/minimax-h3-image@0.1.1`.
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

    /// Return the active [`AdalnTableLayout`] for `AdalnPruned` checkpoints, falling back to the
    /// canonical 6-step `minimax-h3-image` table layout when `adaln_table_layout` is `None`.
    pub fn effective_adaln_table_layout(&self) -> Result<AdalnTableLayout> {
        match self.adaln_table_layout {
            Some(ref layout) => Ok(layout.clone()),
            None => h3_image_adaln_table_layout(),
        }
    }

    /// Validate structural invariants of `MinimaxH3ImageConfig`.
    pub fn validate(&self) -> Result<()> {
        if self.num_pdd_heads != H3_IMAGE_STEPS {
            return Err(MinimaxH3Error::Config(format!(
                "minimax-h3-image requires num_pdd_heads == {H3_IMAGE_STEPS} (got {})",
                self.num_pdd_heads
            )));
        }
        if self.max_pictures == 0 || self.grid == 0 || !self.grid.is_multiple_of(H3_VAE_SPATIAL_COMPRESSION) {
            return Err(MinimaxH3Error::Config(format!(
                "invalid minimax-h3-image grid={} or max_pictures={}",
                self.grid, self.max_pictures
            )));
        }
        if self.min_side == 0 || self.min_side > self.max_side {
            return Err(MinimaxH3Error::Config(format!(
                "invalid minimax-h3-image side bounds [{}..={}]",
                self.min_side, self.max_side
            )));
        }
        if !self.min_megapixels.is_finite()
            || !self.max_megapixels.is_finite()
            || self.min_megapixels <= 0.0
            || self.min_megapixels > self.max_megapixels
        {
            return Err(MinimaxH3Error::Config(format!(
                "invalid minimax-h3-image megapixel bounds [{}..={}]",
                self.min_megapixels, self.max_megapixels
            )));
        }
        if !self.min_aspect.is_finite()
            || !self.max_aspect.is_finite()
            || self.min_aspect <= 0.0
            || self.min_aspect > self.max_aspect
        {
            return Err(MinimaxH3Error::Config(format!(
                "invalid minimax-h3-image aspect bounds [{}..={}]",
                self.min_aspect, self.max_aspect
            )));
        }
        if self.vae_decoder.mode != H3DecoderMode::Image2d {
            return Err(MinimaxH3Error::Config(format!(
                "minimax-h3-image requires H3DecoderMode::Image2d (got {:?})",
                self.vae_decoder.mode
            )));
        }
        self.vae_encoder.validate()?;
        self.vae_decoder.validate()?;
        Ok(())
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

    /// Snap an aspect ratio `(aspect_w, aspect_h)` at `megapixels` onto the 32-px grid, validating
    /// that `megapixels ∈ [min_megapixels, max_megapixels]`, `aspect ∈ [min_aspect, max_aspect]`,
    /// and resulting sides lie in `[min_side, max_side]`.
    pub fn snap_canvas(&self, aspect_w: f64, aspect_h: f64, megapixels: f64) -> Result<(u32, u32)> {
        self.aspect_grid_spec()
            .snap_canvas(aspect_w, aspect_h, megapixels)
            .map_err(|e| MinimaxH3Error::InvalidRequest(format!("minimax-h3-image {e}")))
    }

    /// Fit an arbitrary `(aspect_w, aspect_h)` and `megapixels` into the allowed bounds (clamping
    /// aspect into `[9/21..=21/9]` and megapixels into `[4.0..=20.0]`, matching `Sizes.fit`).
    pub fn fit_canvas(&self, aspect_w: f64, aspect_h: f64, megapixels: f64) -> Result<(u32, u32)> {
        self.aspect_grid_spec()
            .fit_canvas(aspect_w, aspect_h, megapixels)
            .map_err(|e| MinimaxH3Error::InvalidRequest(format!("minimax-h3-image {e}")))
    }
}

/// Diffusers `bound_short_edge` (`minimax_h3_image/model.py::bounded`):
/// if `min(width, height) ∈ [edges.0, edges.1]`, keeps `(width, height)` unchanged; otherwise
/// scales to the nearer bound with both sides snapped to `H3_IMAGE_GRID = 32`.
pub fn bound_short_edge(width: u32, height: u32, edges: (u32, u32)) -> Result<(u32, u32)> {
    Ok(strassen_media::aspect::bound_short_edge(
        width,
        height,
        edges,
        H3_IMAGE_GRID,
    )?)
}

/// Compute a reference picture's raw VAE latent `(latent_height, latent_width)` after bounding its
/// short edge to `H3_IMAGE_VAE_SHORT_EDGES` (`1024..=2048`) and cropping to whole 16-px VAE cells.
pub fn reference_latent_grid(width: u32, height: u32) -> Result<(u32, u32)> {
    let (bw, bh) = bound_short_edge(width, height, H3_IMAGE_VAE_SHORT_EDGES)?;
    let lat_h = bh / H3_VAE_SPATIAL_COMPRESSION;
    let lat_w = bw / H3_VAE_SPATIAL_COMPRESSION;
    if lat_h < 2 || lat_w < 2 {
        return Err(MinimaxH3Error::Geometry(format!(
            "reference image ({width}x{height} -> {bw}x{bh}) produces latent grid ({lat_h}x{lat_w}) smaller than 2x2 patch"
        )));
    }
    Ok((lat_h, lat_w))
}

// ============================================================================
// Fixed 6-Step Schedule (No CFG), AdaLN Tables & Euler Update
// ============================================================================

/// Each of the 6 fixed sampling timesteps `t_i = f32(1.0 - sigma_i)`.
pub fn h3_image_timesteps() -> [f32; H3_IMAGE_STEPS] {
    let mut out = [0.0f32; H3_IMAGE_STEPS];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = (1.0f64 - H3_IMAGE_SIGMAS[i]) as f32;
    }
    out
}

/// Exact float32 sigma grid walked by the 6 Euler steps (`[f32(1 - t_0), ..., f32(1 - t_5), 0.0]`),
/// matching `minimax_h3_image/model.py::sigmas()`.
pub fn h3_image_sigmas_f32() -> [f32; H3_IMAGE_STEPS + 1] {
    let ts = h3_image_timesteps();
    let mut out = [0.0f32; H3_IMAGE_STEPS + 1];
    for i in 0..H3_IMAGE_STEPS {
        out[i] = 1.0f32 - ts[i];
    }
    out[H3_IMAGE_STEPS] = 0.0f32;
    out
}

/// Exact first-use [`AdalnTableLayout`] for `minimax-h3-image`'s 6 steps (`table_keys()` in
/// `minimax_h3_image/model.py`): each step's `(t, IMAGE_TAG=0)` and `(t, TEXT_TAG=1)` rows plus
/// the reference pictures' `(0.999, IMAGE_TAG=0)` row.
pub fn h3_image_adaln_table_layout() -> Result<AdalnTableLayout> {
    let mut timesteps: Vec<f32> = Vec::new();
    let mut block_keys: Vec<(usize, u8)> = Vec::new();
    let mut seen_blocks: Vec<(u32, u8)> = Vec::new();

    let canonical_bits = |v: f32| if v == 0.0 { 0.0f32.to_bits() } else { v.to_bits() };

    for t in h3_image_timesteps() {
        for (ts, tag) in [
            (t, H3_IMAGE_TAG),
            (t, H3_IMAGE_TEXT_TAG),
            (H3_IMAGE_NOISE_AUG, H3_IMAGE_TAG),
        ] {
            let bits = canonical_bits(ts);
            let t_row = match timesteps.iter().position(|&x| canonical_bits(x) == bits) {
                Some(idx) => idx,
                None => {
                    timesteps.push(ts);
                    timesteps.len() - 1
                }
            };
            if !seen_blocks.contains(&(bits, tag)) {
                seen_blocks.push((bits, tag));
                block_keys.push((t_row, tag));
            }
        }
    }
    AdalnTableLayout::new(timesteps, block_keys)
}

/// One step's deduplicated FP32 Euler update on target image patch tokens:
/// `x_target += (sigma_i - sigma_{i+1}) * v` (no CFG, exact match to `model.py` line 240).
pub fn h3_image_euler_step_f32(
    target_latents: &mut [f32],
    velocity: &[f32],
    step_idx: usize,
) -> Result<()> {
    if step_idx >= H3_IMAGE_STEPS {
        return Err(MinimaxH3Error::Schedule(format!(
            "minimax-h3-image step_idx {step_idx} out of bounds (expected 0..{H3_IMAGE_STEPS})"
        )));
    }
    if target_latents.len() != velocity.len() {
        return Err(MinimaxH3Error::Geometry(format!(
            "h3_image_euler_step_f32 len mismatch: latents={} vs velocity={}",
            target_latents.len(),
            velocity.len()
        )));
    }
    let sigmas = h3_image_sigmas_f32();
    let dt = sigmas[step_idx] - sigmas[step_idx + 1];
    for (x, &v) in target_latents.iter_mut().zip(velocity.iter()) {
        *x += dt * v;
    }
    Ok(())
}

/// On-device strict-FP32 Flow-Matching Euler update in-place on target image patch tokens:
/// `target_latents_f32 += (sigma_i - sigma_{i+1}) * velocity_f32` (no CFG, keeping latents
/// resident on GPU across all 6 denoising steps via `strassen::nn::{scale_in_place, add_in_place}`).
pub fn h3_image_euler_step_f32_in_place(
    ctx: &StepCtx,
    target_latents_f32: &mut Tensor,
    velocity_f32: &Tensor,
    step_idx: usize,
) -> Result<()> {
    if step_idx >= H3_IMAGE_STEPS {
        return Err(MinimaxH3Error::Schedule(format!(
            "minimax-h3-image step_idx {step_idx} out of bounds (expected 0..{H3_IMAGE_STEPS})"
        )));
    }
    if target_latents_f32.dtype() != DType::F32 || velocity_f32.dtype() != DType::F32 {
        return Err(MinimaxH3Error::Geometry(format!(
            "h3_image_euler_step_f32_in_place requires F32 tensors (got latents={}, velocity={})",
            target_latents_f32.dtype(),
            velocity_f32.dtype()
        )));
    }
    if target_latents_f32.shape() != velocity_f32.shape() {
        return Err(MinimaxH3Error::Geometry(format!(
            "h3_image_euler_step_f32_in_place shape mismatch: latents={:?} vs velocity={:?}",
            target_latents_f32.shape(),
            velocity_f32.shape()
        )));
    }
    let sigmas = h3_image_sigmas_f32();
    let dt = sigmas[step_idx] - sigmas[step_idx + 1];
    ctx.scope(|s| {
        let mut scaled = s.alloc_like(velocity_f32)?;
        copy_into(s, velocity_f32, &mut scaled)?;
        scale_in_place(s, &mut scaled, dt)?;
        add_in_place(s, target_latents_f32, &scaled)
    })?;
    Ok(())
}

/// Compute the FFN chunk row count for `minimax-h3-image`:
/// - Uses full `seq` with zero splitting whenever `seq <= 4096` (or `<= 8192` on `>= 48 GiB` GPUs)
///   and VRAM headroom permits.
/// - For longer sequences (e.g. 16 MP = 16,384 tokens), targets `>= 4096` rows (`8192` on
///   `>= 48 GiB` GPUs, `4096` on 16–32 GiB GPUs, scaling smoothly down to `64` on 6 GiB GPUs) to
///   eliminate unnecessary FFN kernel splits while keeping peak scratch safely bounded.
pub fn h3_image_recommended_ffn_chunk(
    vram_budget_bytes: u64,
    ffn_row_bytes: usize,
    seq: usize,
) -> usize {
    let seq = seq.max(1);
    let max_cap = if vram_budget_bytes >= 48 * (1u64 << 30) {
        8192
    } else {
        4096
    };
    let budget = (vram_budget_bytes / 16) as usize;
    let max_rows = budget
        .checked_div(ffn_row_bytes)
        .map_or(max_cap, |rows| rows.max(64));
    let aligned = (max_rows / 64).max(1) * 64;
    if seq <= max_cap && seq <= aligned {
        seq
    } else {
        aligned.clamp(64, max_cap).min(seq)
    }
}

// ============================================================================
// 6 FP32 `pdd_proj_out.{0..5}` Output Heads & DiT Manifest
// ============================================================================

/// Six strict-FP32 per-step output heads (`pdd_proj_out.{0..5}.{weight,bias}`) for
/// `MiniMaxH3ImageTransformer2DModel`.
#[derive(Debug, Clone, PartialEq)]
pub struct H3ImagePddHeads {
    bank: PddOutputHeadBank,
}

impl H3ImagePddHeads {
    /// Declare all 6 FP32 `pdd_proj_out.{0..5}.{weight,bias}` tensors on `loader`.
    pub fn declare_weights(
        config: &MinimaxH3ImageConfig,
        loader: &WeightLoader,
    ) -> Result<Vec<(WeightTensor, WeightTensor)>> {
        config.validate()?;
        let hidden = config.dit.hidden_size as usize;
        let patch_dim = config.dit.video_patch_dim() as usize;
        let mut out = Vec::with_capacity(config.num_pdd_heads);
        for i in 0..config.num_pdd_heads {
            let p = loader.pp(format!("pdd_proj_out.{i}"));
            let w = p.tensor_dtype("weight", [patch_dim, hidden], DType::F32)?;
            let b = p.tensor_dtype("bias", [patch_dim], DType::F32)?;
            out.push((w, b));
        }
        Ok(out)
    }

    /// Build from 6 separate `(weight, bias)` FP32 parameter pairs (`pdd_proj_out.{0..5}`).
    pub fn from_per_step_weights(
        out_features: usize,
        in_features: usize,
        heads: Vec<(Vec<f32>, Vec<f32>)>,
    ) -> Result<Self> {
        if heads.len() != H3_IMAGE_STEPS {
            return Err(MinimaxH3Error::Config(format!(
                "H3ImagePddHeads requires exactly {H3_IMAGE_STEPS} heads, got {}",
                heads.len()
            )));
        }
        let mut weights = Vec::with_capacity(H3_IMAGE_STEPS * out_features * in_features);
        let mut biases = Vec::with_capacity(H3_IMAGE_STEPS * out_features);
        for (i, (w, b)) in heads.into_iter().enumerate() {
            if w.len() != out_features * in_features {
                return Err(MinimaxH3Error::Config(format!(
                    "pdd_proj_out.{i}.weight len {} != [{out_features}, {in_features}]",
                    w.len()
                )));
            }
            if b.len() != out_features {
                return Err(MinimaxH3Error::Config(format!(
                    "pdd_proj_out.{i}.bias len {} != [{out_features}]",
                    b.len()
                )));
            }
            weights.extend_from_slice(&w);
            biases.extend_from_slice(&b);
        }
        let bank = PddOutputHeadBank::new(
            "pdd_proj_out",
            H3_IMAGE_STEPS,
            out_features,
            in_features,
            weights,
            biases,
        )?;
        Ok(Self { bank })
    }

    /// Load from a checkpoint map keyed by `pdd_proj_out.{0..5}.{weight,bias}`.
    pub fn from_f32_map(
        out_features: usize,
        in_features: usize,
        map: &BTreeMap<String, Vec<f32>>,
    ) -> Result<Self> {
        let mut heads = Vec::with_capacity(H3_IMAGE_STEPS);
        for i in 0..H3_IMAGE_STEPS {
            let w_key = format!("pdd_proj_out.{i}.weight");
            let b_key = format!("pdd_proj_out.{i}.bias");
            let w = map
                .get(&w_key)
                .ok_or_else(|| MinimaxH3Error::Config(format!("missing {w_key:?}")))?
                .clone();
            let b = map
                .get(&b_key)
                .ok_or_else(|| MinimaxH3Error::Config(format!("missing {b_key:?}")))?
                .clone();
            heads.push((w, b));
        }
        Self::from_per_step_weights(out_features, in_features, heads)
    }

    /// Number of step heads (`6`).
    #[inline]
    pub fn num_heads(&self) -> usize {
        self.bank.evaluations
    }

    /// Project normalized target-image rows `[rows, hidden]` through head `step_idx` (`0..6`) in strict FP32.
    pub fn project_step_f32(
        &self,
        step_idx: usize,
        input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>> {
        self.bank
            .forward_f32_chunked(step_idx, input, rows, H3_PDD8_HEAD_ROW_CHUNK)
    }

    /// Project a `strassen::v1::tensor::Tensor` through head `step_idx` (`0..6`), returning `DType::F32`.
    pub fn project_step_tensor(
        &self,
        ctx: &StepCtx,
        step_idx: usize,
        normed: &Tensor,
    ) -> Result<Tensor> {
        self.bank.forward_tensor(ctx, step_idx, normed)
    }
}

/// Build the single-source-of-truth [`WeightManifest`] for `MiniMaxH3ImageTransformer2DModel`:
/// 99% shared H3 DiT, with `audio_proj_in`, `audio_proj_out`, and `proj_out` removed and
/// 6 FP32 `pdd_proj_out.{0..5}.{weight,bias}` heads added. Supports both `Full` (`bf16-full`)
/// and `AdalnPruned` (`bf16` / `int8` / `w4a8` / `nvfp4` tabled checkpoints).
pub fn h3_image_dit_weight_manifest(config: &MinimaxH3ImageConfig) -> Result<WeightManifest> {
    config.validate()?;
    let loader = WeightLoader::manifest();
    let _ = MinimaxH3ImageWeights::load(config, &loader)?;
    Ok(loader.finish_manifest())
}

// ============================================================================
// Exact FP64 `[text | ref_pic_0..k | target_image]` Packing & RNG Draw Order
// ============================================================================

/// Complete packed sequence layout for `minimax-h3-image`: `[text | ref_pic_0..k | target_image]`
/// with ZERO audio rows and exact FP64 rotary position IDs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct H3ImagePackedLayout {
    /// Exact FP64 `(t, h, w)` rotary coordinates `[total_tokens, 3]`.
    pub position_ids: Vec<[f64; 3]>,
    /// Per-token modality tag (`0 = image`, `1 = text`).
    pub token_tags: Vec<u8>,
    /// Slice of text tokens (`0..text_tokens`).
    pub text_indices: Range<usize>,
    /// Slice of all image tokens (`text_tokens..total_tokens`, refs followed by target).
    pub image_indices: Range<usize>,
    /// Slice of target-image tokens projected by `pdd_proj_out.{step}` (`text_tokens + reference_rows..total_tokens`).
    pub output_indices: Range<usize>,
    /// Number of reference-picture patch rows (noised at `t = 0.999`).
    pub reference_rows: usize,
    /// Number of target-image patch rows.
    pub target_rows: usize,
    /// Total packed sequence length (`text_tokens + reference_rows + target_rows`).
    pub total_tokens: usize,
}

/// Build the exact `minimax-h3-image` packed sequence (`Diffusers::build_image_packed_sequence`):
/// - `[text | ref_pic_0 | ... | ref_pic_{k-1} | target_image]` (zero audio rows).
/// - `ref_latent_grids`: `(even_h, even_w)` latent grids for each reference (`<= 16`).
/// - `target_latent_h`, `target_latent_w`: even latent dimensions of the target canvas (`height/16`, `width/16`).
pub fn build_h3_image_packed_layout(
    text_tags: &[u8],
    ref_latent_grids: &[(u32, u32)],
    target_latent_h: u32,
    target_latent_w: u32,
) -> Result<H3ImagePackedLayout> {
    if text_tags.is_empty() {
        return Err(MinimaxH3Error::Geometry(
            "minimax-h3-image requires at least 1 text token".into(),
        ));
    }
    if text_tags.iter().any(|&t| t > H3_IMAGE_TEXT_TAG) {
        return Err(MinimaxH3Error::InvalidRequest(
            "minimax-h3-image text_tags must only contain IMAGE_TAG (0) or TEXT_TAG (1)".into(),
        ));
    }
    if ref_latent_grids.len() > H3_IMAGE_MAX_PICTURES {
        return Err(MinimaxH3Error::InvalidRequest(format!(
            "minimax-h3-image supports at most {H3_IMAGE_MAX_PICTURES} reference pictures, got {}",
            ref_latent_grids.len()
        )));
    }
    let patch_h = H3_IMAGE_PATCH_SIZE[1];
    let patch_w = H3_IMAGE_PATCH_SIZE[2];
    if target_latent_h == 0
        || target_latent_w == 0
        || !target_latent_h.is_multiple_of(patch_h)
        || !target_latent_w.is_multiple_of(patch_w)
    {
        return Err(MinimaxH3Error::Geometry(format!(
            "target latent grid ({target_latent_h}x{target_latent_w}) must be positive multiples of ({patch_h}x{patch_w})"
        )));
    }
    let mut reference_rows = 0usize;
    for (idx, &(rh, rw)) in ref_latent_grids.iter().enumerate() {
        if rh == 0 || rw == 0 || !rh.is_multiple_of(patch_h) || !rw.is_multiple_of(patch_w) {
            return Err(MinimaxH3Error::Geometry(format!(
                "reference {idx} latent grid ({rh}x{rw}) must be positive multiples of ({patch_h}x{patch_w})"
            )));
        }
        reference_rows += ((rh / patch_h) * (rw / patch_w)) as usize;
    }
    let texts = text_tags.len();
    let target_rows = ((target_latent_h / patch_h) * (target_latent_w / patch_w)) as usize;
    let total_tokens = texts + reference_rows + target_rows;

    let mut position_ids = vec![[0.0f64; 3]; total_tokens];
    for (i, slot) in position_ids.iter_mut().enumerate().take(texts) {
        slot[0] = i as f64;
    }

    let mut cursor = texts;
    let mut time = texts as f64;
    for &(rh, rw) in ref_latent_grids {
        let (grid, _) = frame_position_grid(rh, rw, patch_h, patch_w);
        for &(hv, wv) in &grid {
            position_ids[cursor] = [time, hv, wv];
            cursor += 1;
        }
        time += 1.0;
    }
    let (target_grid, _) = frame_position_grid(target_latent_h, target_latent_w, patch_h, patch_w);
    for &(hv, wv) in &target_grid {
        position_ids[cursor] = [time, hv, wv];
        cursor += 1;
    }
    debug_assert_eq!(cursor, total_tokens);

    let mut token_tags = Vec::with_capacity(total_tokens);
    token_tags.extend_from_slice(text_tags);
    token_tags.resize(total_tokens, H3_IMAGE_TAG);

    Ok(H3ImagePackedLayout {
        position_ids,
        token_tags,
        text_indices: 0..texts,
        image_indices: texts..total_tokens,
        output_indices: (texts + reference_rows)..total_tokens,
        reference_rows,
        target_rows,
        total_tokens,
    })
}

/// Build the deduplicated FP32 per-row timestep plan for `minimax-h3-image` step `step_idx` (`0..6`):
/// text & target-image rows receive `t = f32(1 - sigma_i)`; reference-picture rows receive
/// `H3_IMAGE_NOISE_AUG = 0.999`.
pub fn h3_image_step_timesteps(
    layout: &H3ImagePackedLayout,
    step_idx: usize,
) -> Result<StepTimestepPlan> {
    if step_idx >= H3_IMAGE_STEPS {
        return Err(MinimaxH3Error::Schedule(format!(
            "minimax-h3-image step_idx {step_idx} out of bounds (expected 0..{H3_IMAGE_STEPS})"
        )));
    }
    let t = h3_image_timesteps()[step_idx];
    let mut row_ts = vec![t; layout.total_tokens];
    let ref_start = layout.image_indices.start;
    let ref_end = ref_start + layout.reference_rows;
    for slot in &mut row_ts[ref_start..ref_end] {
        *slot = H3_IMAGE_NOISE_AUG;
    }
    let mut unique: Vec<f32> = Vec::new();
    for &v in &row_ts {
        if !unique.iter().any(|&u| u.to_bits() == v.to_bits()) {
            unique.push(v);
        }
    }
    unique.sort_by(|a, b| a.total_cmp(b));
    let timestep_indices: Vec<usize> = row_ts
        .iter()
        .map(|&v| {
            unique
                .iter()
                .position(|&u| u.to_bits() == v.to_bits())
                .expect("unique timestep present")
        })
        .collect();
    Ok(StepTimestepPlan {
        unique_timesteps: unique,
        timestep_indices,
    })
}

/// Exact single-stream RNG draw outputs for `minimax-h3-image`, preserving Diffusers' exact draw order:
/// 1. Each reference picture's VAE posterior sample noise (`[1, 24, raw_h_i, raw_w_i]`),
/// 2. Target image initial noise (`[1, 24, 1, target_h, target_w]`),
/// 3. Each reference picture's conditioning noise (`[1, 24, (raw_h_i / 2) * 2, (raw_w_i / 2) * 2]`).
#[derive(Debug, Clone, PartialEq)]
pub struct H3ImageRngDraws {
    pub posterior_noise: Vec<(u32, u32, Vec<f32>)>,
    pub target_noise: Vec<f32>,
    pub reference_noise: Vec<(u32, u32, Vec<f32>)>,
}

/// Draw all Gaussian tensors from one [`GaussianRng`] in `minimax-h3-image`'s exact Diffusers order.
pub fn draw_h3_image_rng<R: GaussianRng>(
    rng: &mut R,
    ref_raw_latent_grids: &[(u32, u32)],
    target_latent_h: u32,
    target_latent_w: u32,
) -> Result<H3ImageRngDraws> {
    if ref_raw_latent_grids.len() > H3_IMAGE_MAX_PICTURES {
        return Err(MinimaxH3Error::InvalidRequest(format!(
            "minimax-h3-image supports at most {H3_IMAGE_MAX_PICTURES} reference pictures, got {}",
            ref_raw_latent_grids.len()
        )));
    }
    // 1. Posterior sample noise for each reference picture at its raw 16-px latent grid.
    let mut posterior_noise = Vec::with_capacity(ref_raw_latent_grids.len());
    for (idx, &(rh, rw)) in ref_raw_latent_grids.iter().enumerate() {
        let label = format!("ref_{idx}_posterior");
        let vals = rng.draw_normal(&label, &[1, H3_IMAGE_LATENT_CHANNELS, rh as usize, rw as usize]);
        posterior_noise.push((rh, rw, vals));
    }
    // 2. Target image initial noise `[1, 24, 1, target_h, target_w]`.
    let target_noise = rng.draw_normal(
        "target_image",
        &[
            1,
            H3_IMAGE_LATENT_CHANNELS,
            1,
            target_latent_h as usize,
            target_latent_w as usize,
        ],
    );
    // 3. Conditioning noise for each reference picture cropped to even patch multiples.
    let mut reference_noise = Vec::with_capacity(ref_raw_latent_grids.len());
    for (idx, &(rh, rw)) in ref_raw_latent_grids.iter().enumerate() {
        let eh = (rh / 2) * 2;
        let ew = (rw / 2) * 2;
        let label = format!("ref_{idx}_noise");
        let vals = rng.draw_normal(&label, &[1, H3_IMAGE_LATENT_CHANNELS, eh as usize, ew as usize]);
        reference_noise.push((eh, ew, vals));
    }
    Ok(H3ImageRngDraws {
        posterior_noise,
        target_noise,
        reference_noise,
    })
}

/// Mix each normalized reference latent with its conditioning noise at `NOISE_AUG = 0.999`
/// (`0.999 * ref + 0.001 * noise`), patchify `(1, 2, 2)`, and concatenate `[refs | target_noise]`
/// into flat `[reference_rows + target_rows, 96]` FP32 patch rows.
pub fn pack_h3_image_latents(
    references: &[(u32, u32, &[f32])],
    reference_noise: &[(u32, u32, &[f32])],
    target_noise: &[f32],
    target_latent_h: u32,
    target_latent_w: u32,
) -> Result<(Vec<f32>, usize)> {
    if references.len() != reference_noise.len() {
        return Err(MinimaxH3Error::Geometry(format!(
            "references len ({}) != reference_noise len ({})",
            references.len(),
            reference_noise.len()
        )));
    }
    let level = H3_IMAGE_NOISE_AUG;
    let inv_level = 1.0f32 - level;
    let mut rows = Vec::new();
    let mut ref_row_count = 0usize;

    for (idx, (&(rh, rw, r_vals), &(nh, nw, n_vals))) in
        references.iter().zip(reference_noise.iter()).enumerate()
    {
        if rh != nh || rw != nw || r_vals.len() != n_vals.len() {
            return Err(MinimaxH3Error::Geometry(format!(
                "reference {idx} latent/noise shape mismatch: ({rh}x{rw}, {}) vs ({nh}x{nw}, {})",
                r_vals.len(),
                n_vals.len()
            )));
        }
        let mixed: Vec<f32> = r_vals
            .iter()
            .zip(n_vals.iter())
            .map(|(&lat, &eps)| level * lat + inv_level * eps)
            .collect();
        let patched = patchify_video_latents(
            &mixed,
            H3_IMAGE_LATENT_CHANNELS,
            1,
            rh as usize,
            rw as usize,
        )?;
        ref_row_count += ((rh / 2) * (rw / 2)) as usize;
        rows.extend_from_slice(&patched);
    }

    let target_patched = patchify_video_latents(
        target_noise,
        H3_IMAGE_LATENT_CHANNELS,
        1,
        target_latent_h as usize,
        target_latent_w as usize,
    )?;
    rows.extend_from_slice(&target_patched);
    Ok((rows, ref_row_count))
}

/// Invert `(1, 2, 2)` patchification on target image rows `[target_rows, 96]` back to
/// `[1, 24, latent_h, latent_w]` (matching `minimax_h3_image/model.py::_unpatchify`).
pub fn unpatchify_h3_image_rows(
    rows: &[f32],
    latent_h: u32,
    latent_w: u32,
) -> Result<Vec<f32>> {
    let (lh, lw) = (latent_h as usize, latent_w as usize);
    if lh == 0 || lw == 0 || !lh.is_multiple_of(2) || !lw.is_multiple_of(2) {
        return Err(MinimaxH3Error::Geometry(format!(
            "unpatchify_h3_image_rows expects positive even latent dims, got ({lh}x{lw})"
        )));
    }
    let gh = lh / 2;
    let gw = lw / 2;
    let patch_dim = H3_IMAGE_LATENT_CHANNELS * 4;
    let expected = gh * gw * patch_dim;
    if rows.len() != expected {
        return Err(MinimaxH3Error::Geometry(format!(
            "unpatchify_h3_image_rows input len {} != expected {expected} ([{}, {patch_dim}])",
            rows.len(),
            gh * gw
        )));
    }
    let mut out = vec![0.0f32; H3_IMAGE_LATENT_CHANNELS * lh * lw];
    for py in 0..gh {
        for px in 0..gw {
            let tok = &rows[(py * gw + px) * patch_dim..(py * gw + px + 1) * patch_dim];
            for c in 0..H3_IMAGE_LATENT_CHANNELS {
                for dy in 0..2 {
                    for dx in 0..2 {
                        let dst = (c * lh + py * 2 + dy) * lw + px * 2 + dx;
                        out[dst] = tok[c * 4 + dy * 2 + dx];
                    }
                }
            }
        }
    }
    Ok(out)
}

// ============================================================================
// Shared 4-for-1 VAE Wiring (`H3VaeEncoder` + `H3ViTDecoder(Image2d)`)
// ============================================================================

/// Shared 4-for-1 VAE bridge for `minimax-h3-image`:
/// - Encodes reference RGB8 images through [`H3VaeEncoder`] with caller-supplied posterior noise,
///   FP16 round-trip, even-patch cropping, and per-channel `(z - mean) / std` normalization.
/// - Decodes normalized `[1, 24, H_lat, W_lat]` image latents through [`H3ViTDecoder`] in
///   [`H3DecoderMode::Image2d`] mode into interleaved `RGB8` [`Rgb8FrameChunk`].
#[derive(Debug)]
pub struct H3ImageVaeBridge {
    pub encoder: Option<H3VaeEncoder>,
    pub decoder: H3ViTDecoder,
}

impl H3ImageVaeBridge {
    /// Wrap a loaded [`H3VaeEncoder`] and [`H3ViTDecoder`], enforcing `H3DecoderMode::Image2d`.
    pub fn new(encoder: H3VaeEncoder, decoder: H3ViTDecoder) -> Result<Self> {
        let mut bridge = Self::decoder_only(decoder)?;
        bridge.encoder = Some(encoder);
        Ok(bridge)
    }

    /// Wrap a loaded [`H3ViTDecoder`] without eagerly loading [`H3VaeEncoder`] (for pure T2I
    /// where Calcifer skips downloading optional `vae_encoder` weights). Call
    /// [`Self::set_encoder`] lazily if a subsequent request supplies reference images.
    pub fn decoder_only(decoder: H3ViTDecoder) -> Result<Self> {
        if decoder.config.mode != H3DecoderMode::Image2d {
            return Err(MinimaxH3Error::Config(format!(
                "H3ImageVaeBridge requires H3DecoderMode::Image2d (got {:?})",
                decoder.config.mode
            )));
        }
        Ok(Self {
            encoder: None,
            decoder,
        })
    }

    /// Attach a lazily loaded [`H3VaeEncoder`] for reference-image encoding.
    pub fn set_encoder(&mut self, encoder: H3VaeEncoder) {
        self.encoder = Some(encoder);
    }

    /// Returns `true` when [`H3VaeEncoder`] weights are already loaded on this bridge.
    pub fn has_encoder(&self) -> bool {
        self.encoder.is_some()
    }

    /// Release any cached [`H3ViTDecoder`] `StepGraph` and fixed-VA buffer state cleanly.
    pub fn clear_graph_state(&mut self) {
        self.decoder.clear_graph_state();
    }

    /// Spatial compression factor (`16` canonically; falls back to `decoder.config.patch_size_s`
    /// when initialized decoder-only for pure T2I).
    pub fn spatial_compression_ratio(&self) -> usize {
        self.encoder
            .as_ref()
            .map_or(self.decoder.config.patch_size_s, |e| {
                e.config.spatial_compression_ratio()
            })
    }

    /// Encode one reference RGB8 image (`[height, width, 3]`, already bounded to `VAE_EDGES`)
    /// using the exact Diffusers `MiniMaxH3ImageEditVaeEncoderStep`:
    /// crop to 16-px cells -> ImageNet normalize -> `H3VaeEncoder` -> posterior sample with
    /// `posterior_noise` -> FP16 round-trip -> crop to even `(2×2)` patches -> `(z - mean) / std`.
    pub fn encode_reference_rgb8(
        &self,
        ctx: &StepCtx,
        rgb8: &[u8],
        width: usize,
        height: usize,
        posterior_noise: &[f32],
        use_tiling: bool,
    ) -> Result<Tensor> {
        let expected_rgb = width
            .checked_mul(height)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| {
                MinimaxH3Error::Geometry(format!(
                    "encode_reference_rgb8 image dimensions ({width}x{height}) overflow byte size"
                ))
            })?;
        if rgb8.len() != expected_rgb {
            return Err(MinimaxH3Error::Geometry(format!(
                "encode_reference_rgb8 RGB8 buffer len {} != expected {expected_rgb} ({width}x{height}x3)",
                rgb8.len()
            )));
        }
        let encoder = self.encoder.as_ref().ok_or_else(|| {
            MinimaxH3Error::Config(
                "H3ImageVaeBridge::encode_reference_rgb8 requires a loaded H3VaeEncoder (bridge was initialized decoder-only for pure T2I)"
                    .into(),
            )
        })?;
        let ratio = encoder.config.spatial_compression_ratio();
        let crop_h = (height / ratio) * ratio;
        let crop_w = (width / ratio) * ratio;
        if crop_h < 2 * ratio || crop_w < 2 * ratio {
            return Err(MinimaxH3Error::Geometry(format!(
                "reference image ({width}x{height}) crops to ({crop_w}x{crop_h}) < {}x{}",
                2 * ratio,
                2 * ratio
            )));
        }
        // Crop to whole 16-px cells before ImageNet normalization.
        let mut cropped = Vec::with_capacity(crop_h * crop_w * 3);
        for y in 0..crop_h {
            let row_start = y * width * 3;
            cropped.extend_from_slice(&rgb8[row_start..row_start + crop_w * 3]);
        }
        let norm_vals = normalize_rgb8_frames_to_ncthw(&cropped, 1, crop_h, crop_w)?;
        let act_dtype = encoder.weights.conv_in.conv.weight.dtype;
        let pixels =
            upload_tensor_matching_dtype(ctx, &norm_vals, &[1, 3, 1, crop_h, crop_w], act_dtype)?;
        let moments = encoder.encode_clip(ctx, &pixels, use_tiling)?;
        let (lat_h, lat_w) = (moments.dim(3)?, moments.dim(4)?);
        let lc = encoder.config.latent_channels;
        let expected_noise = lc * lat_h * lat_w;
        if posterior_noise.len() != expected_noise {
            return Err(MinimaxH3Error::Geometry(format!(
                "encode_reference_rgb8 posterior_noise len {} != expected {expected_noise} ([1, {lc}, 1, {lat_h}, {lat_w}])",
                posterior_noise.len(),
            )));
        }
        // Sample `mu + exp(0.5 * clamp(logvar, -30, 20)) * posterior_noise` in strict FP32.
        let m_vals = ctx.to_host_f32(&moments.contiguous(ctx)?)?;
        let (mu, logvar) = m_vals.split_at(expected_noise);
        let sampled_vals: Vec<f32> = (0..expected_noise)
            .map(|i| mu[i] + (0.5 * logvar[i].clamp(-30.0, 20.0)).exp() * posterior_noise[i])
            .collect();
        let sampled = ctx.from_host_f32(&sampled_vals, [1, lc, 1, lat_h, lat_w])?;
        let f16_rt = round_trip_f16_tensor(ctx, &sampled)?;
        let even_h = (lat_h / 2) * 2;
        let even_w = (lat_w / 2) * 2;
        let cropped_lat = f16_rt
            .narrow(3, 0, even_h)?
            .narrow(4, 0, even_w)?
            .contiguous(ctx)?;
        let stats = encoder.config.latent_stats()?;
        let norm_5d = stats.normalize_tensor(ctx, &cropped_lat)?;
        Ok(norm_5d
            .contiguous(ctx)?
            .view([1, encoder.config.latent_channels, even_h, even_w])?)
    }

    /// Decode normalized `[1, 24, H_lat, W_lat]` image latents through shared `H3ViTDecoder(Image2d)`
    /// into interleaved `RGB8` bytes (`[1, H_lat * 16, W_lat * 16, 3]`).
    ///
    /// Production `H3ViTDecoder(Image2d)` checkpoints were trained strictly with fixed `256×256`
    /// spatial tiling (`use_tiling = true`); untiled decoding of larger canvases produces severe
    /// `16×16` pixel checkerboard artifacts (`use_tiling = false` is only for small synthetic test
    /// grids `<= tile_size`).
    pub fn decode_image_rgb8(
        &mut self,
        ctx: &mut StepCtx,
        z_normalized_4d: &Tensor,
        use_tiling: bool,
    ) -> Result<Rgb8FrameChunk> {
        let res = (|| -> Result<Rgb8FrameChunk> {
            if z_normalized_4d.ndim() != 4 {
                return Err(MinimaxH3Error::Geometry(format!(
                    "H3ImageVaeBridge::decode_image_rgb8 expects 4D [1, 24, H, W], got {:?}",
                    z_normalized_4d.shape()
                )));
            }
            let stats = self.decoder.config.latent_stats()?;
            let z_denorm = stats.denormalize_tensor(ctx, z_normalized_4d)?;
            let z_cast = strassen::nn::to_dtype(ctx, &z_denorm, self.decoder.weight_dtype())?;
            let decoded = self.decoder.decode_clip(ctx, &z_cast, use_tiling)?;
            let (h, w) = (decoded.dim(2)?, decoded.dim(3)?);
            let vals = ctx.to_host_f32(&decoded.contiguous(ctx)?)?;
            let data = denormalize_ncthw_to_rgb8_frames(&vals, 1, h, w)?;
            Ok(Rgb8FrameChunk {
                num_frames: 1,
                height: h,
                width: w,
                data,
            })
        })();
        self.clear_graph_state();
        res
    }
}

// ============================================================================
// Checkpoint Detection, DitArchitecture, & 6-Step PDD Image DiT Pipeline
// ============================================================================

/// Structural heuristic identifying a `MiniMaxH3ImageTransformer2DModel` component
/// (disjoint from `minimax-h3` video: has `pdd_proj_out.0.weight`, no `audio_proj_in.weight`).
pub fn looks_like_minimax_h3_image_component(component: &Component) -> bool {
    let has_audio_in = component
        .tensors
        .iter()
        .any(|t| t.key == "audio_proj_in.weight");
    let has_pdd_head0 = component
        .tensors
        .iter()
        .any(|t| t.key == "pdd_proj_out.0.weight");
    let has_refiner = component
        .tensors
        .iter()
        .any(|t| t.key == "token_refiner.final_norm.weight");
    let has_adaln = component.tensors.iter().any(|t| {
        t.key == "transformer_blocks.0.adaln_proj.linear.weight"
            || t.key == "transformer_blocks.0.adaln_proj.table"
    });
    !has_audio_in && has_pdd_head0 && has_refiner && has_adaln
}

impl MinimaxH3ImageConfig {
    /// Parse a `MiniMaxH3ImageTransformer2DModel` configuration from a `cozytensors/1` component
    /// (supporting both `Full` and PDD-tabled `AdalnPruned` checkpoints).
    pub fn from_component(component: &Component) -> Result<Self> {
        let mut cfg = Self::canonical();
        let mut dit = MinimaxH3Config::from_component(component)?;
        dit.audio_in_channels = 0;

        let json: serde_json::Value =
            serde_json::from_slice(&tensorfs::format::config_json(&component.config))
                .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));

        if let Some(n) = json.get("num_pdd_heads").and_then(serde_json::Value::as_u64) {
            cfg.num_pdd_heads = n as usize;
        }
        let has_norm_out_table = component.tensors.iter().any(|t| t.key == "norm_out.table");
        if has_norm_out_table {
            dit.modulation = MinimaxH3Modulation::AdalnPruned;
        }
        if dit.modulation == MinimaxH3Modulation::AdalnPruned {
            let layout = AdalnTableLayout::from_config_json(&json)
                .or_else(|_| h3_image_adaln_table_layout())?;
            cfg.adaln_table_layout = Some(layout);
        } else {
            cfg.adaln_table_layout = None;
        }

        cfg.dit = dit;
        cfg.validate()?;
        Ok(cfg)
    }
}

/// `MiniMaxH3ImageTransformer2DModel` topology descriptor implementing [`DitArchitecture`]
/// (`ModelFamily::MinimaxH3Image`).
#[derive(Debug, Clone)]
pub struct MinimaxH3ImageModel {
    pub config: MinimaxH3ImageConfig,
}

impl MinimaxH3ImageModel {
    pub fn new(config: MinimaxH3ImageConfig) -> Self {
        Self { config }
    }

    pub fn canonical() -> Self {
        Self::new(MinimaxH3ImageConfig::canonical())
    }

    pub fn from_component(component: &Component) -> Result<Self> {
        Ok(Self::new(MinimaxH3ImageConfig::from_component(component)?))
    }

    pub fn manifest(&self) -> Result<WeightManifest> {
        h3_image_dit_weight_manifest(&self.config)
    }

    fn inner_video_model(&self) -> MinimaxH3Model {
        MinimaxH3Model::new(self.config.dit.clone())
    }
}

impl DitArchitecture for MinimaxH3ImageModel {
    fn family(&self) -> &'static str {
        "minimax-h3-image"
    }

    fn variant_name(&self) -> String {
        let canon = MinimaxH3ImageConfig::canonical().dit;
        if self.config.dit.hidden_size == canon.hidden_size
            && self.config.dit.num_layers == canon.num_layers
            && self.config.dit.num_attention_heads == canon.num_attention_heads
        {
            "minimax-h3-image".into()
        } else {
            format!(
                "minimax-h3-image-custom-{}L-d{}",
                self.config.dit.num_layers, self.config.dit.hidden_size
            )
        }
    }

    fn component_name(&self) -> &'static str {
        "transformer"
    }

    fn class_names(&self) -> &'static [&'static str] {
        &["MiniMaxH3ImageTransformer2DModel"]
    }

    fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        self.manifest()
            .map(|m| m.to_expected_tensors())
            .unwrap_or_default()
    }

    fn block_groups(&self) -> Vec<BlockGroupSpec> {
        self.manifest()
            .map(|m| m.to_block_group_specs())
            .unwrap_or_default()
    }

    fn estimate_activation_bytes(&self, geom: &DenoiseGeometry) -> u64 {
        let tokens = geom.total_sequence_tokens(H3_IMAGE_GRID);
        self.inner_video_model()
            .estimate_activation_bytes_for_tokens(geom.batch, tokens)
    }

    fn default_schedule(&self, _geom: &DenoiseGeometry, _steps: usize, _turbo: bool) -> Vec<f64> {
        H3_IMAGE_SIGMAS.to_vec()
    }

    fn block_graph_spec(
        &self,
        block_index: usize,
        geom: &DenoiseGeometry,
        lane: QuantLane,
    ) -> BlockGraphSpec {
        let seq_len = geom.total_sequence_tokens(H3_IMAGE_GRID);
        let plan = self.inner_video_model().block_plan(block_index, seq_len, lane);
        BlockGraphSpec {
            block_index: plan.block_index,
            name: plan.name,
            region_bytes: plan.weight_bytes,
            estimated_ms: 12.0,
            ops: plan.ops,
        }
    }
}

/// Refiner block inside `MiniMaxH3ImageTransformer2DModel`.
#[derive(Debug)]
struct H3ImageRefinerBlock {
    norm1: RMSNorm,
    norm2: RMSNorm,
    norm_q: RMSNorm,
    norm_k: RMSNorm,
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    to_out: Linear,
    ff_in: Linear,
    ff_out: Linear,
    attn: Attention,
}

impl H3ImageRefinerBlock {
    fn forward_in_place(&self, ctx: &StepCtx, x: &mut Tensor) -> strassen::Result<()> {
        let seq = x.dim(0)?;
        let (heads, hd) = (self.attn.heads, self.attn.head_dim);
        ctx.scope(|s| {
            let h1 = self.norm1.forward(s, x)?;
            let prep_qkv =
                Linear::prepare_int8_input(s, &h1, &[&self.to_q, &self.to_k, &self.to_v])?;
            let q = self.to_q.forward_prepared(s, &prep_qkv)?;
            let k = self.to_k.forward_prepared(s, &prep_qkv)?;
            let v = self.to_v.forward_prepared(s, &prep_qkv)?;
            let q = self.norm_q.forward(s, &q.view([1, seq, heads, hd])?)?;
            let k = self.norm_k.forward(s, &k.view([1, seq, heads, hd])?)?;
            let v = v.view([1, seq, heads, hd])?;
            let attn_out =
                self.attn
                    .forward(
                        s,
                        &q,
                        &k,
                        &v,
                        AttnSpec::new()
                            .with_exact_layer(true)
                            .with_ulysses(UlyssesMode::Disabled),
                    )?;
            let proj = self
                .to_out
                .forward(s, &attn_out.view([seq, heads * hd])?)?;
            add_in_place(s, x, &proj)
        })?;
        ctx.scope(|s| {
            let h2 = self.norm2.forward(s, x)?;
            let ffn = self
                .ff_out
                .forward(s, &swiglu(s, &self.ff_in.forward(s, &h2)?, false)?)?;
            add_in_place(s, x, &ffn)
        })
    }
}

/// Declare a strict IEEE-754 FP32 non-quantizable [`Linear`] (`weight` + `bias` in `DType::F32`)
/// executing via `cuBLASLt` `CUBLAS_COMPUTE_32F` + `add_bias_f32` on CUDA and FP64-accumulated
/// FP32 on CPU.
fn load_linear_f32(
    g: &WeightLoader,
    name: &str,
    in_features: usize,
    out_features: usize,
) -> strassen::Result<Linear> {
    let sub = g.pp(name);
    let weight = sub.tensor_dtype("weight", [out_features, in_features], DType::F32)?;
    let bias = sub.tensor_dtype("bias", [out_features], DType::F32)?;
    Ok(Linear {
        weight,
        bias: Some(bias),
        in_features,
        out_features,
        quantizable: false,
        lora_target: name.to_owned(),
    })
}

/// Full-checkpoint modulation weights (`time_embedder` + `norm_out.linear`).
#[derive(Debug)]
struct H3ImageFullModulation {
    time_linear_1: Linear,
    time_linear_2: Linear,
    norm_out_linear: Linear,
}

/// Pinned modulation weights for `MiniMaxH3ImageTransformer2DModel`: either live `time_embedder`
/// and `norm_out.linear` (`Full`), or exact precomputed `norm_out.table` and per-block
/// `transformer_blocks.{i}.adaln_proj.table` (`AdalnPruned`, pinned so per-step GPU-to-GPU row
/// staging keeps `StepGraph` VAs 100% step-invariant).
#[derive(Debug)]
enum H3ImagePinnedModulation {
    Full(Box<H3ImageFullModulation>),
    AdalnPruned {
        layout: AdalnTableLayout,
        norm_out_table: Box<AdalnTable>,
        block_tables: Vec<AdalnTable>,
    },
}

/// Per-block AdaLN modulation weights: either live `adaln_proj.linear` (`Full`) or staged from
/// pinned per-block `adaln_proj.table` into a fixed-VA `StepGraph` modulation buffer (`AdalnPruned`).
#[derive(Debug)]
enum H3ImageBlockAdaln {
    Linear(Box<Linear>),
    PinnedTable,
}

/// Pinned non-block weights for `MiniMaxH3ImageTransformer2DModel`.
#[derive(Debug)]
pub struct MinimaxH3ImagePinned {
    proj_in: Linear,
    context_embedder: Linear,
    norm_out_norm: RMSNorm,
    modulation: H3ImagePinnedModulation,
    refiner_blocks: Vec<H3ImageRefinerBlock>,
    refiner_final_norm: RMSNorm,
    pdd_heads: Vec<Linear>,
}

/// Single streamed transformer block for `MiniMaxH3ImageTransformer2DModel`.
#[derive(Debug)]
pub struct MinimaxH3ImageBlock {
    adaln: H3ImageBlockAdaln,
    norm1: RMSNorm,
    norm2: RMSNorm,
    norm_q: RMSNorm,
    norm_k: RMSNorm,
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    to_out: Linear,
    ff_in: Linear,
    ff_out: Linear,
    attn: Attention,
    has_outlier_keys: bool,
}

/// Run-length encode `token_tags[0..text_len]` into contiguous `(Range<usize>, modality_tag)`
/// segments (`H3_IMAGE_TAG = 0` for Qwen3-VL vision blocks, `H3_IMAGE_TEXT_TAG = 1` for text
/// labels/prompt), matching Diffusers' `adaln_indices = timestep_indices * 3 + token_tags`.
pub fn h3_image_text_tag_runs(
    token_tags: &[u8],
    text_len: usize,
) -> Result<Vec<(Range<usize>, u8)>> {
    if text_len == 0 || token_tags.len() < text_len {
        return Err(MinimaxH3Error::Geometry(format!(
            "h3_image_text_tag_runs invalid text_len={text_len} for token_tags len={}",
            token_tags.len()
        )));
    }
    let mut runs: Vec<(Range<usize>, u8)> = Vec::new();
    for (idx, &tag) in token_tags[..text_len].iter().enumerate() {
        if tag > H3_IMAGE_TEXT_TAG {
            return Err(MinimaxH3Error::InvalidRequest(format!(
                "minimax-h3-image token_tags[{idx}]={tag} must be IMAGE_TAG (0) or TEXT_TAG (1)"
            )));
        }
        if let Some((last_range, last_tag)) = runs.last_mut()
            && *last_tag == tag
            && last_range.end == idx
        {
            last_range.end = idx + 1;
        } else {
            runs.push((idx..idx + 1, tag));
        }
    }
    Ok(runs)
}

/// Persistent Q/K/V/O buffers allocated ONLY for multi-GPU CUDA Ulysses (`world_size > 1`)
/// so `StepCtx::no_graph(...)` executes NCCL All-to-All between captured CUDA graph segments
/// with fixed step-invariant VAs (zero extra VRAM on single-GPU runs).
struct UlyssesImageAttnBuffers {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ImageSegKind {
    Text,
    Ref,
    Target,
}

/// Intersect a global `[start..end)` span against this rank's owned `[s_start..s_end)` window,
/// returning `Some((src_offset, dst_local_offset, len))` when non-empty.
fn intersect_global_span(
    span: Range<usize>,
    s_start: usize,
    s_end: usize,
) -> Option<(usize, usize, usize)> {
    let lo = span.start.max(s_start);
    let hi = span.end.min(s_end);
    (lo < hi).then_some((lo - span.start, lo - s_start, hi - lo))
}

impl MinimaxH3ImageBlock {
    /// Execute one transformer block in-place over persistent `packed_hidden` (`[s_r, hidden]`).
    ///
    /// Scoped tightly via `ctx.scope_mut` so `StepGraph` capture/replay sees exact
    /// `cursor_end == cursor_start` alignment and 100% step-invariant device VAs (with
    /// breakable `no_graph` NCCL All-to-All when `ulysses_bufs` is active).
    #[allow(clippy::too_many_arguments)]
    fn forward_in_place(
        &self,
        ctx: &mut StepCtx,
        blk_idx: usize,
        step_idx: usize,
        live_step_counter: &Arc<AtomicUsize>,
        packed_hidden: &mut Tensor,
        rope: &RopeTable,
        temb_silu: Option<&Tensor>,
        adaln_block_mod: Option<&Tensor>,
        local_segs: &[(Range<usize>, ImageSegKind)],
        ref_rows: usize,
        global_seq: usize,
        s_r: usize,
        text_t_slot: usize,
        ref_t_slot: Option<usize>,
        target_t_slot: usize,
        num_ts: usize,
        ffn_chunk: usize,
        ulysses_bufs: Option<&UlyssesImageAttnBuffers>,
    ) -> strassen::Result<()> {
        if s_r == 0 {
            return Ok(());
        }
        let hidden = packed_hidden.dim(1)?;
        let (heads, hd) = (self.attn.heads, self.attn.head_dim);

        ctx.scope_mut(|bs| {
            let (txt_mod, ref_mod, tgt_mod): ([Tensor; 6], Option<[Tensor; 6]>, [Tensor; 6]) =
                match (&self.adaln, temb_silu, adaln_block_mod) {
                    (H3ImageBlockAdaln::Linear(lin), Some(temb), _) => {
                        let mod_all = lin.forward(bs, temb)?;
                        let mod_4d =
                            mod_all.view([num_ts, H3_MODALITY_NUM as usize, 6, hidden])?;
                        let extract6 =
                            |t_slot: usize, tag: u8| -> strassen::Result<[Tensor; 6]> {
                                let base = mod_4d
                                    .narrow(0, t_slot, 1)?
                                    .squeeze(0)?
                                    .narrow(0, usize::from(tag), 1)?
                                    .squeeze(0)?;
                                let mut v = Vec::with_capacity(6);
                                for slot in 0..6 {
                                    v.push(base.narrow(0, slot, 1)?.squeeze(0)?);
                                }
                                v.try_into().map_err(|_| {
                                    strassen::Error::Config(
                                        "expected 6 AdaLN modulation slots".into(),
                                    )
                                })
                            };
                        let tm = extract6(text_t_slot, H3_IMAGE_TEXT_TAG)?;
                        let rm = match ref_t_slot {
                            Some(rs) => Some(extract6(rs, H3_IMAGE_TAG)?),
                            None => None,
                        };
                        let gm = extract6(target_t_slot, H3_IMAGE_TAG)?;
                        (tm, rm, gm)
                    }
                    (H3ImageBlockAdaln::PinnedTable, _, Some(blk_mod)) => {
                        let extract_seg = |seg_idx: usize| -> strassen::Result<[Tensor; 6]> {
                            let base = blk_mod.narrow(0, seg_idx, 1)?.squeeze(0)?;
                            let mut v = Vec::with_capacity(6);
                            for slot in 0..6 {
                                v.push(base.narrow(0, slot, 1)?.squeeze(0)?);
                            }
                            v.try_into().map_err(|_| {
                                strassen::Error::Config(
                                    "AdalnPruned block modulation expected 6 slots".into(),
                                )
                            })
                        };
                        let tm = extract_seg(0)?;
                        let (rm, tgt_seg_idx) = if ref_rows > 0 {
                            (Some(extract_seg(1)?), 2)
                        } else {
                            (None, 1)
                        };
                        let gm = extract_seg(tgt_seg_idx)?;
                        (tm, rm, gm)
                    }
                    _ => {
                        return Err(strassen::Error::Config(
                            "MinimaxH3ImageWeights modulation mismatch between pinned and block layers"
                                .into(),
                        ));
                    }
                };

            let mut segs: Vec<(Range<usize>, &[Tensor; 6])> = Vec::with_capacity(local_segs.len());
            for (range, kind) in local_segs {
                let mod_ref = match kind {
                    ImageSegKind::Text => &txt_mod,
                    ImageSegKind::Ref => ref_mod.as_ref().unwrap_or(&tgt_mod),
                    ImageSegKind::Target => &tgt_mod,
                };
                segs.push((range.clone(), mod_ref));
            }

            // Sublayer 1: Pre-attention GPU RMSNorm+AdaLN -> QKV -> RoPE -> SDPA -> to_out -> residual.
            // Scoped so Q/K/V/attn_out rewind BEFORE FFN starts!
            bs.scope_mut(|as_ctx| {
                let h_attn_in = h3_image_norm_adaln_range(
                    as_ctx,
                    packed_hidden,
                    &self.norm1,
                    &segs,
                    0..s_r,
                    0,
                    1,
                )?;
                let prep_qkv = Linear::prepare_int8_input(
                    as_ctx,
                    &h_attn_in,
                    &[&self.to_q, &self.to_k, &self.to_v],
                )?;
                let is_exact_layer = blk_idx <= 1 || self.has_outlier_keys;
                let attn_flat = if let Some(ub) = ulysses_bufs {
                    let mut q_2d = ub.q.view([s_r, heads * hd])?;
                    let mut k_2d = ub.k.view([s_r, heads * hd])?;
                    let mut v_2d = ub.v.view([s_r, heads * hd])?;
                    self.to_q
                        .forward_prepared_into(as_ctx, &prep_qkv, &mut q_2d)?;
                    self.to_k
                        .forward_prepared_into(as_ctx, &prep_qkv, &mut k_2d)?;
                    self.to_v
                        .forward_prepared_into(as_ctx, &prep_qkv, &mut v_2d)?;
                    let mut q4 = ub.q.clone();
                    let mut k4 = ub.k.clone();
                    rope.apply_qk_in_place(
                        as_ctx,
                        &mut q4,
                        &mut k4,
                        Some(&self.norm_q),
                        Some(&self.norm_k),
                    )?;
                    let attn_mod = self.attn;
                    let q_u = ub.q.clone();
                    let k_u = ub.k.clone();
                    let v_u = ub.v.clone();
                    let out_u = ub.out.clone();
                    let step_counter = Arc::clone(live_step_counter);
                    as_ctx.no_graph(move |ec| {
                        let live_step = step_counter.load(Ordering::Acquire);
                        let mut dst = out_u.clone();
                        ec.scope(|sc| {
                            attn_mod.forward_into(
                                sc,
                                &q_u,
                                &k_u,
                                &v_u,
                                AttnSpec::new()
                                    .with_layer(blk_idx)
                                    .with_step(live_step)
                                    .with_total_steps(H3_IMAGE_STEPS)
                                    .with_global_seq(global_seq)
                                    .with_exact_layer(is_exact_layer)
                                    .with_ulysses(UlyssesMode::Auto),
                                &mut dst,
                            )
                        })
                    })?;
                    ub.out.view([s_r, heads * hd])?
                } else {
                    let q = self.to_q.forward_prepared(as_ctx, &prep_qkv)?;
                    let k = self.to_k.forward_prepared(as_ctx, &prep_qkv)?;
                    let v = self.to_v.forward_prepared(as_ctx, &prep_qkv)?;
                    let mut q4 = q.view([1, s_r, heads, hd])?;
                    let mut k4 = k.view([1, s_r, heads, hd])?;
                    rope.apply_qk_in_place(
                        as_ctx,
                        &mut q4,
                        &mut k4,
                        Some(&self.norm_q),
                        Some(&self.norm_k),
                    )?;
                    let v4 = v.view([1, s_r, heads, hd])?;
                    self.attn
                        .forward(
                            as_ctx,
                            &q4,
                            &k4,
                            &v4,
                            AttnSpec::new()
                                .with_layer(blk_idx)
                                .with_step(step_idx)
                                .with_total_steps(H3_IMAGE_STEPS)
                                .with_global_seq(global_seq)
                                .with_exact_layer(is_exact_layer)
                                .with_ulysses(UlyssesMode::Disabled),
                        )?
                        .view([s_r, heads * hd])?
                };
                let attn_proj = self.to_out.forward(as_ctx, &attn_flat)?;
                h3_image_gate_residual_range(
                    as_ctx,
                    packed_hidden,
                    &attn_proj,
                    &segs,
                    0..s_r,
                    2,
                )
            })?;

            // Sublayer 2: Chunked Pre-FFN GPU RMSNorm+AdaLN -> SwiGLU FFN -> residual.
            // Chunking keeps peak `[chunk, 2 * ffn_dim]` scratch O(chunk) even at 16 MP!
            bs.chunked(s_r, ffn_chunk.clamp(1, s_r), |cs, range| {
                let h_ffn_in = h3_image_norm_adaln_range(
                    cs,
                    packed_hidden,
                    &self.norm2,
                    &segs,
                    range.clone(),
                    3,
                    4,
                )?;
                let ffn_out = self
                    .ff_out
                    .forward(cs, &swiglu(cs, &self.ff_in.forward(cs, &h_ffn_in)?, false)?)?;
                h3_image_gate_residual_range(cs, packed_hidden, &ffn_out, &segs, range, 5)
            })
        })
    }
}

/// Loaded weights for `MiniMaxH3ImageTransformer2DModel`.
#[derive(Debug)]
pub struct MinimaxH3ImageWeights {
    pub config: MinimaxH3ImageConfig,
    pub pinned: PinnedModule<MinimaxH3ImagePinned>,
    pub blocks: StreamedBlocks<MinimaxH3ImageBlock>,
}

impl MinimaxH3ImageWeights {
    /// Load `MiniMaxH3ImageTransformer2DModel` weights from `loader`, matching
    /// [`h3_image_dit_weight_manifest`] 1-to-1 for both `Full` and `AdalnPruned` checkpoints.
    pub fn load(config: &MinimaxH3ImageConfig, loader: &WeightLoader) -> strassen::Result<Self> {
        config
            .validate()
            .map_err(|e| strassen::Error::Config(e.to_string()))?;
        let dit = &config.dit;
        let hidden = dit.hidden_size as usize;
        let inner = dit.attn_inner_dim() as usize;
        let heads = dit.num_attention_heads as usize;
        let hd = dit.attention_head_dim as usize;
        let ffn = dit.ffn_dim as usize;
        let patch_dim = dit.video_patch_dim() as usize;
        let text_dim = dit.text_dim as usize;
        let freq_dim = dit.freq_dim as usize;
        let t_hid = dit.time_embed_hidden_dim as usize;
        let t_dim = dit.time_embed_dim as usize;
        let adaln_out = (6 * dit.hidden_size * H3_MODALITY_NUM) as usize;
        let is_pruned = dit.modulation == MinimaxH3Modulation::AdalnPruned;
        let table_layout = if is_pruned {
            Some(
                config
                    .effective_adaln_table_layout()
                    .map_err(|e| strassen::Error::Config(e.to_string()))?,
            )
        } else {
            None
        };

        let pinned = loader.pinned_group("h3_image_dit_pinned", |g| {
            let proj_in = load_linear_f32(g, "proj_in", patch_dim, hidden)?;
            let context_embedder = g.linear_bias("context_embedder", text_dim, hidden)?;
            let norm_out_norm = g
                .pp("norm_out")
                .rms_norm("norm", hidden, dit.final_norm_eps)?;
            let mut refiner_blocks = Vec::with_capacity(dit.num_refiner_layers);
            for i in 0..dit.num_refiner_layers {
                let rb = g.pp(format!("token_refiner.refiner_blocks.{i}"));
                let ra = rb.pp("attn");
                let rf = rb.pp("ff.net");
                refiner_blocks.push(H3ImageRefinerBlock {
                    norm1: rb.rms_norm("norm1", hidden, dit.norm_eps)?,
                    norm2: rb.rms_norm("norm2", hidden, dit.norm_eps)?,
                    norm_q: ra.rms_norm("norm_q", hd, dit.qk_norm_eps)?,
                    norm_k: ra.rms_norm("norm_k", hd, dit.qk_norm_eps)?,
                    to_q: ra.linear("to_q", hidden, inner)?,
                    to_k: ra.linear("to_k", hidden, inner)?,
                    to_v: ra.linear("to_v", hidden, inner)?,
                    to_out: ra.linear("to_out.0", inner, hidden)?,
                    ff_in: rf.linear("0.proj", hidden, 2 * ffn)?,
                    ff_out: rf.linear("2", ffn, hidden)?,
                    attn: Attention::new(heads, hd),
                });
            }
            let refiner_final_norm = g
                .pp("token_refiner")
                .rms_norm("final_norm", hidden, dit.norm_eps)?;
            let modulation = match table_layout.clone() {
                None => {
                    let time_linear_1 =
                        load_linear_f32(g, "time_embedder.linear_1", freq_dim, t_hid)?;
                    let time_linear_2 =
                        load_linear_f32(g, "time_embedder.linear_2", t_hid, t_dim)?;
                    let norm_out_linear = g.linear_bias("norm_out.linear", t_dim, 2 * hidden)?;
                    H3ImagePinnedModulation::Full(Box::new(H3ImageFullModulation {
                        time_linear_1,
                        time_linear_2,
                        norm_out_linear,
                    }))
                }
                Some(layout) => {
                    let norm_out_table =
                        g.adaln_table("norm_out.table", layout.num_timesteps(), 2, hidden)?;
                    let rows = layout.num_block_rows();
                    let mut block_tables = Vec::with_capacity(dit.num_layers);
                    for i in 0..dit.num_layers {
                        let tbl = g
                            .pp(format!("transformer_blocks.{i}.adaln_proj"))
                            .adaln_table("table", rows, 6, hidden)?;
                        block_tables.push(tbl);
                    }
                    H3ImagePinnedModulation::AdalnPruned {
                        layout,
                        norm_out_table: Box::new(norm_out_table),
                        block_tables,
                    }
                }
            };
            let mut pdd_heads = Vec::with_capacity(config.num_pdd_heads);
            for i in 0..config.num_pdd_heads {
                pdd_heads.push(load_linear_f32(
                    g,
                    &format!("pdd_proj_out.{i}"),
                    hidden,
                    patch_dim,
                )?);
            }
            Ok(MinimaxH3ImagePinned {
                proj_in,
                context_embedder,
                norm_out_norm,
                modulation,
                refiner_blocks,
                refiner_final_norm,
                pdd_heads,
            })
        })?;

        let has_table = table_layout.is_some();
        let blocks = loader.streamed_blocks(
            dit.num_layers,
            |i| format!("h3_image_block_{i}"),
            |i, g| {
                let b = g.pp(format!("transformer_blocks.{i}"));
                let ba = b.pp("attn");
                let bf = b.pp("ff.net");
                let adaln = if has_table {
                    H3ImageBlockAdaln::PinnedTable
                } else {
                    H3ImageBlockAdaln::Linear(Box::new(
                        b.pp("adaln_proj").linear_bias("linear", t_dim, adaln_out)?,
                    ))
                };
                let norm_k = ba.rms_norm("norm_k", hd, dit.qk_norm_eps)?;
                let has_outlier_keys = norm_k
                    .weight
                    .as_ref()
                    .and_then(|w| g.read_weight_f32(w))
                    .is_some_and(|vals| has_outlier_key_gain(&vals));
                Ok(MinimaxH3ImageBlock {
                    adaln,
                    norm1: b.rms_norm("norm1", hidden, dit.norm_eps)?,
                    norm2: b.rms_norm("norm2", hidden, dit.norm_eps)?,
                    norm_q: ba.rms_norm("norm_q", hd, dit.qk_norm_eps)?,
                    norm_k,
                    to_q: ba.linear("to_q", hidden, inner)?,
                    to_k: ba.linear("to_k", hidden, inner)?,
                    to_v: ba.linear("to_v", hidden, inner)?,
                    to_out: ba.linear("to_out.0", inner, hidden)?,
                    ff_in: bf.linear("0.proj", hidden, 2 * ffn)?,
                    ff_out: bf.linear("2", ffn, hidden)?,
                    attn: Attention::new(heads, hd),
                    has_outlier_keys,
                })
            },
        )?;

        Ok(Self {
            config: config.clone(),
            pinned,
            blocks,
        })
    }
}

/// Copy one `[6, hidden]` row from a pinned `AdalnTable` into a contiguous persistent `[6, hidden]`
/// destination slice (`dtod_async` on CUDA with zero scratch; scoped lookup on CPU).
fn copy_adaln_row_into(
    ctx: &StepCtx,
    tbl: &AdalnTable,
    row_idx: usize,
    dst_row: &mut Tensor,
) -> strassen::Result<()> {
    if row_idx >= tbl.num_rows {
        return Err(strassen::Error::Schedule(format!(
            "AdalnPruned block table row {row_idx} out of bounds for num_rows={}",
            tbl.num_rows
        )));
    }
    if ctx.engine().is_cuda() {
        let src_row = tbl.table.as_tensor().narrow(0, row_idx, 1)?.squeeze(0)?;
        return copy_into(ctx, &src_row, dst_row);
    }
    ctx.scope(|s| {
        let chunks = tbl.lookup(s, row_idx)?;
        if chunks.len() != 6 {
            return Err(strassen::Error::Config(format!(
                "AdalnPruned block table expected 6 chunks, got {}",
                chunks.len()
            )));
        }
        for (slot, chunk) in chunks.iter().enumerate() {
            let mut dst_slot = dst_row.narrow(0, slot, 1)?.squeeze(0)?;
            copy_into(s, chunk, &mut dst_slot)?;
        }
        Ok(())
    })
}

/// Apply per-segment learned affine RMSNorm + AdaLN modulation over `range` of `packed_hidden`,
/// matching `minimax-h3`'s GPU-native `RMSNorm::forward_adaln` path.
fn h3_image_norm_adaln_range(
    ctx: &StepCtx,
    packed_hidden: &Tensor,
    norm: &RMSNorm,
    segments: &[(Range<usize>, &[Tensor; 6])],
    range: Range<usize>,
    shift_slot: usize,
    scale_slot: usize,
) -> strassen::Result<Tensor> {
    let mut parts = Vec::with_capacity(segments.len());
    for (seg_range, mods) in segments {
        let lo = seg_range.start.max(range.start);
        let hi = seg_range.end.min(range.end);
        if lo >= hi {
            continue;
        }
        let h_sub = packed_hidden.narrow(0, lo, hi - lo)?;
        parts.push(norm.forward_adaln(ctx, &h_sub, &mods[shift_slot], &mods[scale_slot])?);
    }
    if parts.len() == 1 {
        Ok(parts.pop().expect("single segment"))
    } else {
        let refs: Vec<&Tensor> = parts.iter().collect();
        cat(ctx, &refs, 0)
    }
}

/// Apply per-segment gated residual `packed_hidden[lo..hi] += gate * delta[lo-start..hi-start]`.
fn h3_image_gate_residual_range(
    ctx: &StepCtx,
    packed_hidden: &mut Tensor,
    delta_chunk: &Tensor,
    segments: &[(Range<usize>, &[Tensor; 6])],
    range: Range<usize>,
    gate_slot: usize,
) -> strassen::Result<()> {
    for (seg_range, mods) in segments {
        let lo = seg_range.start.max(range.start);
        let hi = seg_range.end.min(range.end);
        if lo >= hi {
            continue;
        }
        let mut h_sub = packed_hidden.narrow(0, lo, hi - lo)?;
        let d_sub = delta_chunk.narrow(0, lo - range.start, hi - lo)?;
        gate_residual_in_place(ctx, &mut h_sub, &d_sub, Some(&mods[gate_slot]))?;
    }
    Ok(())
}

/// RAII guard draining the CUDA compute stream before `StepGraph` and persistent buffers tear down,
/// even on early `?` error returns or panics.
struct ComputeSyncGuard {
    engine: Arc<Engine>,
    synced: bool,
}

impl ComputeSyncGuard {
    fn new(engine: Arc<Engine>) -> Self {
        Self {
            engine,
            synced: false,
        }
    }

    fn sync_now(&mut self) -> strassen::Result<()> {
        if self.engine.is_cuda() && !self.synced {
            self.synced = true;
            self.engine.sync_compute()?;
        }
        Ok(())
    }
}

impl Drop for ComputeSyncGuard {
    fn drop(&mut self) {
        if self.engine.is_cuda() && !self.synced {
            let _ = self.engine.sync_compute();
        }
    }
}

/// End-to-end 6-step PDD image DiT pipeline for `minimax-h3-image` (`MiniMaxH3ImageTransformer2DModel`).
#[derive(Debug)]
pub struct MinimaxH3ImagePipeline {
    engine: Arc<Engine>,
    weights: MinimaxH3ImageWeights,
    dist: Option<Arc<ProcessGroup>>,
    loras: Arc<LoraSet>,
    scratch_bytes: usize,
    graphs_enabled: bool,
    last_step_high_waters: Vec<usize>,
    last_graph_stats: GraphStats,
}

impl MinimaxH3ImagePipeline {
    pub fn new(engine: Arc<Engine>, weights: MinimaxH3ImageWeights) -> Self {
        Self {
            engine,
            weights,
            dist: None,
            loras: LoraSet::empty_arc(),
            scratch_bytes: 64 * 1024 * 1024,
            graphs_enabled: true,
            last_step_high_waters: Vec::new(),
            last_graph_stats: GraphStats::default(),
        }
    }

    /// Attach a multi-GPU Ulysses [`ProcessGroup`] (1x..8x sequence parallelism).
    pub fn with_dist(mut self, dist: Arc<ProcessGroup>) -> Self {
        self.dist = Some(dist);
        self
    }

    /// Hot-swap or clear the active multi-GPU [`ProcessGroup`] without reloading DiT weights.
    pub fn set_dist(&mut self, dist: Option<Arc<ProcessGroup>>) {
        self.dist = dist;
    }

    /// Attach a runtime [`LoraSet`] applied during denoising.
    pub fn with_loras(mut self, loras: Arc<LoraSet>) -> Self {
        self.loras = loras;
        self
    }

    /// Hot-swap the active runtime [`LoraSet`] in-place without reloading base DiT weights.
    pub fn set_loras(&mut self, loras: Arc<LoraSet>) {
        self.loras = loras;
    }

    pub fn synthetic(
        engine: Arc<Engine>,
        config: MinimaxH3ImageConfig,
        lane: QuantLane,
        seed: u64,
    ) -> strassen::Result<Self> {
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), lane, seed);
        let weights = MinimaxH3ImageWeights::load(&config, &loader)?;
        Ok(Self::new(engine, weights))
    }

    pub fn with_scratch_bytes(mut self, bytes: usize) -> Self {
        self.scratch_bytes = bytes;
        self
    }

    /// Enable or disable per-block [`StepGraph`] capture/replay on CUDA (enabled by default).
    pub fn with_graphs(mut self, enabled: bool) -> Self {
        self.graphs_enabled = enabled;
        self
    }

    pub fn config(&self) -> &MinimaxH3ImageConfig {
        &self.weights.config
    }

    pub fn engine(&self) -> &Arc<Engine> {
        &self.engine
    }

    /// Scratch arena high-water marks (bytes) recorded after each step of the most recent
    /// [`Self::denoise_6step`] call (used to verify strictly bounded constant memory across steps).
    pub fn last_step_scratch_high_waters(&self) -> &[usize] {
        &self.last_step_high_waters
    }

    /// [`StepGraph`] warmup/capture/replay counters from the most recent [`Self::denoise_6step`] call.
    pub fn last_graph_stats(&self) -> GraphStats {
        self.last_graph_stats
    }

    /// Execute the exact 6-step PDD denoising loop for `minimax-h3-image`:
    /// - `text_hidden_bf16`: `[text_tokens, text_dim]` BF16 Qwen3-VL layer-50 embeddings.
    /// - `reference_rows_f32`: `[ref_rows, patch_dim]` FP32 noised reference rows (empty for T2I).
    /// - `target_rows_f32`: `[target_rows, patch_dim]` FP32 initial unit Gaussian target rows.
    ///
    /// Keeps latents resident on GPU in strict FP32 across all 6 steps (`proj_in` + `pdd_proj_out.{0..5}`
    /// via `cuBLASLt` `CUBLAS_COMPUTE_32F` + GPU FP32 Euler + per-block `StepGraph` capture/replay).
    ///
    /// Returns `(denoised_target_rows_f32, step_ms_vec)`.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_6step(
        &mut self,
        layout: &H3ImagePackedLayout,
        text_hidden_bf16: &[u8],
        reference_rows_f32: &[f32],
        target_rows_f32: &[f32],
        quant_policy: QuantPolicy,
        attn_policy: AttentionPolicy,
        cb: &mut dyn RunCallbacks,
    ) -> strassen::Result<(Vec<f32>, Vec<f64>)> {
        let dit = &self.weights.config.dit;
        let hidden = dit.hidden_size as usize;
        let patch_dim = dit.video_patch_dim() as usize;
        let text_dim = dit.text_dim as usize;
        let freq_dim = dit.freq_dim as usize;
        let text_tokens = layout.text_indices.len();
        let ref_rows = layout.image_indices.len().saturating_sub(layout.output_indices.len());
        let target_rows = layout.output_indices.len();
        let seq = layout.total_tokens;
        let text_len = text_tokens;
        let ref_start = text_len;
        let target_start = text_len + ref_rows;

        if text_hidden_bf16.len() != text_tokens * text_dim * 2 {
            return Err(strassen::Error::Config(format!(
                "minimax-h3-image text_hidden_bf16 bytes ({}) != [{text_tokens}, {text_dim}] BF16",
                text_hidden_bf16.len()
            )));
        }
        if reference_rows_f32.len() != ref_rows * patch_dim {
            return Err(strassen::Error::Config(format!(
                "minimax-h3-image reference_rows_f32 len ({}) != [{ref_rows}, {patch_dim}]",
                reference_rows_f32.len()
            )));
        }
        if target_rows_f32.len() != target_rows * patch_dim {
            return Err(strassen::Error::Config(format!(
                "minimax-h3-image target_rows_f32 len ({}) != [{target_rows}, {patch_dim}]",
                target_rows_f32.len()
            )));
        }

        if layout.token_tags.len() != seq {
            return Err(strassen::Error::Config(format!(
                "minimax-h3-image layout.token_tags len ({}) != total_tokens ({seq})",
                layout.token_tags.len()
            )));
        }
        let text_runs = h3_image_text_tag_runs(&layout.token_tags, text_len)
            .map_err(|e| strassen::Error::Config(e.to_string()))?;

        let mut ctx = StepCtx::with_engine(Arc::clone(&self.engine), self.scratch_bytes)?
            .with_quant_policy(quant_policy)
            .with_attn_policy(attn_policy)
            .with_loras(Arc::clone(&self.loras))
            .with_cancel(cb.cancel_token());
        if let Some(ref pg) = self.dist {
            ctx = ctx.with_dist(Arc::clone(pg));
        }

        let world_size = ctx.world_size();
        let rank = ctx.rank();
        let heads = dit.num_attention_heads as usize;
        let hd = dit.attention_head_dim as usize;
        let uplan = UlyssesPlan::new(world_size, seq, heads, hd)?;
        let s_start = uplan.seq_offset(rank);
        let s_r = uplan.seq_count(rank);
        let s_end = s_start + s_r;

        let local_text_span = intersect_global_span(0..text_len, s_start, s_end);
        let local_ref_span = intersect_global_span(ref_start..target_start, s_start, s_end);
        let local_tgt_span = intersect_global_span(target_start..seq, s_start, s_end);
        let target_row_counts: Vec<usize> = (0..world_size)
            .map(|r| {
                let r_start = uplan.seq_offset(r);
                let r_end = r_start + uplan.seq_count(r);
                intersect_global_span(target_start..seq, r_start, r_end).map_or(0, |(_, _, len)| len)
            })
            .collect();

        // Intersect global AdaLN segment runs against this rank's `[s_start..s_end)` window.
        let mut local_segs: Vec<(Range<usize>, ImageSegKind)> = Vec::new();
        for (range, tag) in &text_runs {
            if let Some((_, dst_off, len)) = intersect_global_span(range.clone(), s_start, s_end) {
                let kind = if *tag == H3_IMAGE_TAG {
                    ImageSegKind::Target
                } else {
                    ImageSegKind::Text
                };
                local_segs.push((dst_off..dst_off + len, kind));
            }
        }
        if ref_rows > 0
            && let Some((_, dst_off, len)) =
                intersect_global_span(ref_start..target_start, s_start, s_end)
        {
            local_segs.push((dst_off..dst_off + len, ImageSegKind::Ref));
        }
        if let Some((_, dst_off, len)) = intersect_global_span(target_start..seq, s_start, s_end) {
            local_segs.push((dst_off..dst_off + len, ImageSegKind::Target));
        }

        // 1. Precompute exact FP64 rotary cos/sin tables sliced to this rank's `[s_start..s_end)`
        //    as persistent fixed-VA GPU tensors so `StepGraph` VAs remain 100% invariant.
        let (cos_f32, sin_f32) =
            build_h3_rope_tables(&layout.position_ids, dit.rope_freq_dim, dit.rope_theta);
        let half_rot = dit.rotary_dim() / 2;
        let rope_lo = s_start * half_rot;
        let rope_hi = s_end * half_rot;
        let rope = RopeTable::from_cos_sin(
            ctx.from_host_f32(&cos_f32[rope_lo..rope_hi], [s_r, half_rot])?,
            ctx.from_host_f32(&sin_f32[rope_lo..rope_hi], [s_r, half_rot])?,
            dit.rotary_dim(),
            RopeLayout::SplitHalf,
        )?;

        let ffn_row_bytes = (dit.ffn_dim as usize)
            .saturating_mul(8)
            .max(hidden.saturating_mul(8));
        let ffn_chunk =
            h3_image_recommended_ffn_chunk(self.engine.vram_budget_bytes(), ffn_row_bytes, s_r.max(1));
        let local_tgt_rows = local_tgt_span.map_or(0, |(_, _, len)| len);
        let local_ref_rows = local_ref_span.map_or(0, |(_, _, len)| len);
        let head_chunk = ffn_chunk.clamp(64, 4096).min(local_tgt_rows.max(1));

        // 2. Allocate step-invariant persistent buffers ONCE before the loop (sharded per rank).
        let mut text_emb = if local_text_span.is_some() {
            Some(ctx.alloc_persistent([text_tokens, hidden], DType::Bf16)?)
        } else {
            None
        };
        let mut ref_emb = if local_ref_rows > 0 {
            Some(ctx.alloc_persistent([local_ref_rows, hidden], DType::Bf16)?)
        } else {
            None
        };
        let target_x_gpu = if let Some((src_off, _, len)) = local_tgt_span {
            let slice = &target_rows_f32[src_off * patch_dim..(src_off + len) * patch_dim];
            ctx.from_host_f32(slice, [len, patch_dim])?
        } else {
            ctx.from_host_f32(&[], [0, patch_dim])?
        };
        let mut packed_hidden = ctx.alloc_persistent([s_r, hidden], DType::Bf16)?;
        let ulysses_bufs = if world_size > 1 && self.engine.is_cuda() && s_r > 0 {
            Some(UlyssesImageAttnBuffers {
                q: ctx.alloc_persistent([1, s_r, heads, hd], DType::Bf16)?,
                k: ctx.alloc_persistent([1, s_r, heads, hd], DType::Bf16)?,
                v: ctx.alloc_persistent([1, s_r, heads, hd], DType::Bf16)?,
                out: ctx.alloc_persistent([1, s_r, heads, hd], DType::Bf16)?,
            })
        } else {
            None
        };

        let is_pruned = dit.modulation == MinimaxH3Modulation::AdalnPruned;
        let expected_num_ts = if ref_rows > 0 { 2 } else { 1 };
        let num_segs = if ref_rows > 0 { 3 } else { 2 };
        let mut temb_silu_buf = if !is_pruned {
            Some(ctx.alloc_persistent([expected_num_ts, dit.time_embed_dim as usize], DType::Bf16)?)
        } else {
            None
        };
        let mut adaln_step_buf = if is_pruned {
            Some(ctx.alloc_persistent([dit.num_layers, num_segs, 6, hidden], DType::Bf16)?)
        } else {
            None
        };

        // Embed text once (`context_embedder -> token_refiner -> final_norm`), optional local
        // noised reference rows once (strict-FP32 GPU `proj_in` -> BF16), and pre-stage constant
        // reference AdaLN rows (`t = 0.999`) for `AdalnPruned`.
        self.weights.pinned.with_pinned(&ctx, |pinned| {
            if let Some(t_dst) = text_emb.as_mut() {
                ctx.scope(|s| {
                    let text_raw = s.from_host_bf16(text_hidden_bf16, [text_tokens, text_dim])?;
                    let mut h = pinned.context_embedder.forward(s, &text_raw)?;
                    for rb in &pinned.refiner_blocks {
                        rb.forward_in_place(s, &mut h)?;
                    }
                    let normed = pinned.refiner_final_norm.forward(s, &h)?;
                    copy_into(s, &normed, t_dst)
                })?;
            }

            if let (Some(r_dst), Some((src_off, _, len))) = (ref_emb.as_mut(), local_ref_span) {
                let ref_chunk = ffn_chunk.clamp(64, 4096).min(len.max(1));
                let ref_slice =
                    &reference_rows_f32[src_off * patch_dim..(src_off + len) * patch_dim];
                ctx.scope(|s| {
                    let ref_t = s.from_host_f32(ref_slice, [len, patch_dim])?;
                    s.chunked(len, ref_chunk, |cs, range| {
                        let r_sub = ref_t.narrow(0, range.start, range.len())?;
                        let r_h_f32 = pinned.proj_in.forward(cs, &r_sub)?;
                        let r_h_bf16 = to_dtype(cs, &r_h_f32, DType::Bf16)?;
                        let mut dst_sub = r_dst.narrow(0, range.start, range.len())?;
                        copy_into(cs, &r_h_bf16, &mut dst_sub)
                    })
                })?;
            }

            if ref_rows > 0
                && let (
                    H3ImagePinnedModulation::AdalnPruned {
                        layout: tbl_layout,
                        block_tables,
                        ..
                    },
                    Some(buf),
                ) = (&pinned.modulation, adaln_step_buf.as_mut())
            {
                let ref_row = tbl_layout
                    .lookup_block_row(H3_IMAGE_NOISE_AUG, H3_IMAGE_TAG)
                    .map_err(|e| strassen::Error::Schedule(e.to_string()))?;
                for (blk_idx, tbl) in block_tables.iter().enumerate() {
                    let mut dst_row = buf
                        .narrow(0, blk_idx, 1)?
                        .squeeze(0)?
                        .narrow(0, 1, 1)?
                        .squeeze(0)?;
                    copy_adaln_row_into(&ctx, tbl, ref_row, &mut dst_row)?;
                }
            }
            Ok(())
        })?;

        let pre_loop_cursor = ctx.scratch().cursor();
        ctx.scratch().reset_high_water();
        self.last_step_high_waters.clear();

        // Scoped per-call StepGraph: bound strictly to this call's persistent buffers (preventing
        // cross-call stale-VA UAF on CUDA) and disabled on CPU (preventing silent block skips).
        // Declared immediately before `compute_sync_guard` so LIFO drop drains the CUDA compute
        // stream BEFORE `step_graph` and persistent buffers drop even on early `?` error returns.
        let mut step_graph = StepGraph::new(self.graphs_enabled && ctx.engine().is_cuda());
        let mut compute_sync_guard = ComputeSyncGuard::new(Arc::clone(ctx.engine()));
        let _plan_guard = ctx.engine().denoise_plan_guard();
        let arena_id = ctx.scratch().arena_id() as usize;

        let mut step_ms = Vec::with_capacity(H3_IMAGE_STEPS);
        let step_timesteps = h3_image_timesteps();
        let live_step_counter = Arc::new(AtomicUsize::new(0));

        // 3. Exact 6-step PDD flow-matching denoising loop.
        //    Every step runs inside `ctx.scope_mut` and every block runs inside `StepGraph` +
        //    nested lexical scopes so the scratch cursor returns to `pre_loop_cursor` after every
        //    step (constant bounded VRAM across all 6 steps and all 50 blocks).
        for (step_idx, &sigma) in H3_IMAGE_SIGMAS.iter().enumerate().take(H3_IMAGE_STEPS) {
            if cb.cancel_token().load(Ordering::Acquire) {
                break;
            }
            let step_t0 = Instant::now();
            let step_plan = h3_image_step_timesteps(layout, step_idx)
                .map_err(|e| strassen::Error::Schedule(e.to_string()))?;
            let target_t_slot = step_plan.timestep_indices[target_start];
            let text_t_slot = step_plan.timestep_indices[0];
            let ref_t_slot = if ref_rows > 0 {
                Some(step_plan.timestep_indices[ref_start])
            } else {
                None
            };
            let t_step = step_timesteps[step_idx];
            let num_ts = step_plan.unique_timesteps.len();
            if !is_pruned && num_ts != expected_num_ts {
                return Err(strassen::Error::Schedule(format!(
                    "minimax-h3-image step {step_idx} expected {expected_num_ts} unique timesteps, got {num_ts}"
                )));
            }

            let policy = ctx.attn_policy();
            let is_sparse = self.engine.has_sol_attn()
                && policy.is_sparse_call(2, step_idx, H3_IMAGE_STEPS, seq, 0, false);
            let sparse_regime = usize::from(is_sparse);
            let dense_step = if policy.backend.is_sparse() {
                usize::from(!is_sparse)
            } else {
                usize::from(policy.should_use_dense(2, step_idx, H3_IMAGE_STEPS))
            };

            let mut geom_dims = vec![
                arena_id,
                seq,
                s_r,
                world_size,
                rank,
                text_len,
                ref_rows,
                target_rows,
                hidden,
                ffn_chunk,
                num_ts,
                text_t_slot,
                ref_t_slot.unwrap_or(usize::MAX),
                target_t_slot,
                usize::from(is_pruned),
                sparse_regime,
                dense_step,
                local_segs.len(),
            ];
            for (r, kind) in &local_segs {
                geom_dims.push(r.start);
                geom_dims.push(r.end);
                geom_dims.push(*kind as usize);
            }
            let geom_hash = geometry_hash(&geom_dims);
            live_step_counter.store(step_idx, Ordering::Release);

            let step_completed: bool = ctx.scope_mut(|step_ctx| {
                // Phase A: Refresh persistent `packed_hidden` (`[local text? | local ref? | proj_in(local target)?]`)
                // and step modulation buffers (`temb_silu_buf` or `adaln_step_buf`) outside
                // `StepGraph` so all block VAs remain 100% step-invariant.
                let out_row_opt = self.weights.pinned.with_pinned(step_ctx, |pinned| {
                    if let (Some(te), Some((src_off, dst_off, len))) =
                        (text_emb.as_ref(), local_text_span)
                    {
                        let txt_src = te.narrow(0, src_off, len)?;
                        let mut txt_dst = packed_hidden.narrow(0, dst_off, len)?;
                        copy_into(step_ctx, &txt_src, &mut txt_dst)?;
                    }
                    if let (Some(re), Some((_, dst_off, len))) = (ref_emb.as_ref(), local_ref_span) {
                        let mut ref_dst = packed_hidden.narrow(0, dst_off, len)?;
                        copy_into(step_ctx, re, &mut ref_dst)?;
                    }
                    // Strict-FP32 GPU `proj_in` on persistent local `target_x_gpu` -> BF16 into `packed_hidden`.
                    if let Some((_, dst_off, len)) = local_tgt_span {
                        step_ctx.chunked(len, head_chunk, |cs, range| {
                            let tgt_sub = target_x_gpu.narrow(0, range.start, range.len())?;
                            let tgt_h_f32 = pinned.proj_in.forward(cs, &tgt_sub)?;
                            let tgt_h_bf16 = to_dtype(cs, &tgt_h_f32, DType::Bf16)?;
                            let mut dst_sub =
                                packed_hidden.narrow(0, dst_off + range.start, range.len())?;
                            copy_into(cs, &tgt_h_bf16, &mut dst_sub)
                        })?;
                    }

                    match &pinned.modulation {
                        H3ImagePinnedModulation::Full(full) => {
                            let temb_dst = temb_silu_buf.as_mut().expect("Full temb_silu_buf");
                            step_ctx.scope(|s| {
                                let mut sin_all = Vec::with_capacity(num_ts * freq_dim);
                                for &tv in &step_plan.unique_timesteps {
                                    sin_all.extend_from_slice(&timestep_sinusoidal_f32(
                                        tv, freq_dim,
                                    ));
                                }
                                let t_sin = s.from_host_f32(&sin_all, [num_ts, freq_dim])?;
                                let t1 = silu(s, &full.time_linear_1.forward(s, &t_sin)?)?;
                                let t2 = silu(s, &full.time_linear_2.forward(s, &t1)?)?;
                                let t2_bf16 = to_dtype(s, &t2, DType::Bf16)?;
                                copy_into(s, &t2_bf16, temb_dst)
                            })?;
                            Ok(None)
                        }
                        H3ImagePinnedModulation::AdalnPruned {
                            layout: tbl_layout,
                            block_tables,
                            ..
                        } => {
                            let txt_row = tbl_layout
                                .lookup_block_row(t_step, H3_IMAGE_TEXT_TAG)
                                .map_err(|e| strassen::Error::Schedule(e.to_string()))?;
                            let tgt_row = tbl_layout
                                .lookup_block_row(t_step, H3_IMAGE_TAG)
                                .map_err(|e| strassen::Error::Schedule(e.to_string()))?;
                            let out_row = tbl_layout
                                .lookup_timestep_row(t_step)
                                .map_err(|e| strassen::Error::Schedule(e.to_string()))?;
                            let buf = adaln_step_buf
                                .as_mut()
                                .expect("AdalnPruned adaln_step_buf");
                            let tgt_seg_idx = if ref_rows > 0 { 2 } else { 1 };
                            for (blk_idx, tbl) in block_tables.iter().enumerate() {
                                let blk_view = buf.narrow(0, blk_idx, 1)?.squeeze(0)?;
                                let mut dst_txt = blk_view.narrow(0, 0, 1)?.squeeze(0)?;
                                copy_adaln_row_into(step_ctx, tbl, txt_row, &mut dst_txt)?;
                                let mut dst_tgt = blk_view.narrow(0, tgt_seg_idx, 1)?.squeeze(0)?;
                                copy_adaln_row_into(step_ctx, tbl, tgt_row, &mut dst_tgt)?;
                            }
                            Ok(Some(out_row))
                        }
                    }
                })?;

                // Phase B: Stream through all DiT blocks via `StreamedBlocks::for_each_with_geometry`
                // with `StepGraph` capture/replay (Step 0 warmup -> Step 1 capture -> Steps 2..5 replay).
                let temb_ref = temb_silu_buf.as_ref();
                let adaln_ref = adaln_step_buf.as_ref();
                match self.weights.blocks.for_each_with_geometry(
                    step_ctx,
                    geom_hash,
                    Some(&mut step_graph),
                    |s, blk_idx, blk| {
                        let blk_mod = match adaln_ref {
                            Some(buf) => Some(buf.narrow(0, blk_idx, 1)?.squeeze(0)?),
                            None => None,
                        };
                        blk.forward_in_place(
                            s,
                            blk_idx,
                            step_idx,
                            &live_step_counter,
                            &mut packed_hidden,
                            &rope,
                            temb_ref,
                            blk_mod.as_ref(),
                            &local_segs,
                            ref_rows,
                            seq,
                            s_r,
                            text_t_slot,
                            ref_t_slot,
                            target_t_slot,
                            num_ts,
                            ffn_chunk,
                            ulysses_bufs.as_ref(),
                        )
                    },
                ) {
                    Ok(()) => {}
                    Err(_) if cb.cancel_token().load(Ordering::Acquire) => return Ok(false),
                    Err(e) => return Err(e),
                }

                if cb.cancel_token().load(Ordering::Acquire) {
                    return Ok(false);
                }

                // Phase C: Final `norm_out` (GPU-native RMSNorm+AdaLN) + strict-FP32 GPU
                // `pdd_proj_out.{step_idx}` + GPU FP32 Euler update in-place on `target_x_gpu`.
                self.weights.pinned.with_pinned(step_ctx, |pinned| {
                    step_ctx.scope(|out_ctx| {
                        let (out_shift, out_scale) =
                            match (&pinned.modulation, temb_silu_buf.as_ref(), out_row_opt) {
                                (H3ImagePinnedModulation::Full(full), Some(temb), _) => {
                                    let norm_out_mod = full
                                        .norm_out_linear
                                        .forward(out_ctx, &temb.narrow(0, target_t_slot, 1)?)?
                                        .squeeze(0)?;
                                    (
                                        norm_out_mod.narrow(0, 0, hidden)?,
                                        norm_out_mod.narrow(0, hidden, hidden)?,
                                    )
                                }
                                (
                                    H3ImagePinnedModulation::AdalnPruned { norm_out_table, .. },
                                    _,
                                    Some(out_row),
                                ) => {
                                    let mut chunks = norm_out_table.lookup(out_ctx, out_row)?;
                                    if chunks.len() != 2 {
                                        return Err(strassen::Error::Config(format!(
                                            "AdalnPruned norm_out.table expected 2 chunks, got {}",
                                            chunks.len()
                                        )));
                                    }
                                    let scale = chunks.pop().expect("scale chunk");
                                    let shift = chunks.pop().expect("shift chunk");
                                    (shift, scale)
                                }
                                _ => {
                                    return Err(strassen::Error::Config(
                                        "MinimaxH3ImageWeights norm_out modulation mismatch".into(),
                                    ));
                                }
                            };

                        let pdd_head = pinned.pdd_heads.get(step_idx).ok_or_else(|| {
                            strassen::Error::Schedule(format!(
                                "minimax-h3-image missing pdd_proj_out.{step_idx} head"
                            ))
                        })?;

                        if let Some((_, dst_off, len)) = local_tgt_span {
                            out_ctx.chunked(len, head_chunk, |cs, range| {
                                let tgt_h_sub =
                                    packed_hidden.narrow(0, dst_off + range.start, range.len())?;
                                let tgt_normed = pinned.norm_out_norm.forward_adaln(
                                    cs,
                                    &tgt_h_sub,
                                    &out_shift,
                                    &out_scale,
                                )?;
                                let tgt_normed_f32 = to_dtype(cs, &tgt_normed, DType::F32)?;
                                let pred_f32 = pdd_head.forward(cs, &tgt_normed_f32)?;
                                let mut tgt_x_sub = target_x_gpu.narrow(0, range.start, range.len())?;
                                h3_image_euler_step_f32_in_place(cs, &mut tgt_x_sub, &pred_f32, step_idx)
                                    .map_err(|e| strassen::Error::Schedule(e.to_string()))
                            })?;
                        }
                        Ok(())
                    })
                })?;

                Ok(true)
            })?;

            // Every per-step and per-block allocation MUST have rewound back to `pre_loop_cursor`!
            debug_assert_eq!(ctx.scratch().cursor(), pre_loop_cursor);
            self.last_step_high_waters.push(ctx.scratch().high_water_bytes());

            if !step_completed {
                break;
            }

            let ms = step_t0.elapsed().as_secs_f64() * 1000.0;
            step_ms.push(ms);
            cb.on_progress(step_idx + 1, H3_IMAGE_STEPS, sigma);
        }

        self.last_graph_stats = step_graph.stats();
        // Drain the CUDA compute stream BEFORE `step_graph` and persistent buffers drop so no
        // in-flight `cuGraphLaunch` can race with buffer teardown or graph slot reuse.
        compute_sync_guard.sync_now()?;

        let target_x = if world_size > 1 {
            if cb.cancel_token().load(Ordering::Acquire) {
                Vec::new()
            } else {
                let gathered = ctx.scope(|s| {
                    match s.gather_sequence_ragged(&target_x_gpu, &target_row_counts, 0)? {
                        Some(full_tgt) => s.to_host_f32(&full_tgt),
                        None => Ok(Vec::new()),
                    }
                })?;
                // Synchronize compute stream unconditionally across ALL ranks after the P2P gather
                // so followers never drop `target_x_gpu` while `ncclSend` is still in flight on
                // CUDA (preventing GPU UAF / Xid 31).
                self.engine.sync_compute()?;
                gathered
            }
        } else {
            ctx.to_host_f32(&target_x_gpu)?
        };
        Ok((target_x, step_ms))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ref2va::DeterministicNormalRng;

    #[test]
    fn h3_image_canvas_snapping_bounds_and_short_edge_clamping() {
        let cfg = MinimaxH3ImageConfig::canonical();
        cfg.validate().unwrap();
        assert_eq!(cfg.max_pictures, 16);
        assert_eq!(cfg.grid, 32);
        assert_eq!(cfg.min_megapixels, 4.0);
        assert_eq!(cfg.max_megapixels, 20.0);
        assert_eq!(cfg.default_megapixels, 4.0);

        // Default 4 MP presets: 1:1 -> 2048x2048, 16:9 -> 2720x1536.
        assert_eq!(
            cfg.snap_canvas(1.0, 1.0, cfg.default_megapixels).unwrap(),
            (2048, 2048)
        );
        assert_eq!(
            cfg.snap_canvas(16.0, 9.0, cfg.default_megapixels).unwrap(),
            (2720, 1536)
        );

        // Explicit 16 MP presets (`[4..=20]` MP selectable):
        // 1:1 -> 4096x4096, 16:9 -> 5472x3072, 21:9 -> 6272x2688.
        assert_eq!(cfg.snap_canvas(1.0, 1.0, 16.0).unwrap(), (4096, 4096));
        assert_eq!(cfg.snap_canvas(16.0, 9.0, 16.0).unwrap(), (5472, 3072));
        assert_eq!(cfg.snap_canvas(21.0, 9.0, 16.0).unwrap(), (6272, 2688));
        assert_eq!(cfg.snap_canvas(9.0, 21.0, 16.0).unwrap(), (2688, 6272));

        // Reject out-of-range megapixels (< 4 or > 20) and aspect (> 21:9 or < 9:21).
        assert!(cfg.snap_canvas(1.0, 1.0, 3.9).is_err());
        assert!(cfg.snap_canvas(1.0, 1.0, 20.1).is_err());
        assert!(cfg.snap_canvas(25.0, 9.0, 16.0).is_err());
        assert!(cfg.snap_canvas(9.0, 25.0, 16.0).is_err());

        // `fit_canvas` clamps cleanly into `[4..=20]` MP and `[9/21..=21/9]`.
        let (fw, fh) = cfg.fit_canvas(30.0, 9.0, 16.0).unwrap();
        assert_eq!((fw, fh), (6272, 2688));

        // `bound_short_edge`: preserves size within [1024..=2048], scales smaller/larger onto 32-grid.
        assert_eq!(bound_short_edge(1536, 1024, H3_IMAGE_VAE_SHORT_EDGES).unwrap(), (1536, 1024));
        assert_eq!(bound_short_edge(512, 512, H3_IMAGE_VAE_SHORT_EDGES).unwrap(), (1024, 1024));
        assert_eq!(bound_short_edge(4096, 4096, H3_IMAGE_VAE_SHORT_EDGES).unwrap(), (2048, 2048));
        assert_eq!(reference_latent_grid(1024, 1024).unwrap(), (64, 64));
    }

    #[test]
    fn h3_image_6_step_schedule_adaln_tables_and_euler_step() {
        let ts = h3_image_timesteps();
        let sigmas = h3_image_sigmas_f32();
        assert_eq!(ts.len(), 6);
        assert_eq!(sigmas.len(), 7);
        assert_eq!(ts[0], 0.0f32);
        assert_eq!(sigmas[0], 1.0f32);
        assert_eq!(sigmas[6], 0.0f32);
        for i in 0..6 {
            assert!(sigmas[i] > sigmas[i + 1], "sigmas must strictly decrease");
            assert!((ts[i] - (1.0f32 - sigmas[i])).abs() < 1e-6);
        }

        // AdaLN table covers all 6 steps for IMAGE_TAG & TEXT_TAG plus NOISE_AUG=0.999 for IMAGE_TAG.
        let layout = h3_image_adaln_table_layout().unwrap();
        assert_eq!(layout.num_timesteps(), 7); // 6 step timesteps + 0.999
        assert_eq!(layout.num_block_rows(), 13); // 6*2 + 1 (0.999, IMAGE_TAG)

        // Euler step updates target rows in FP32 without CFG.
        let mut x = vec![1.0f32, -0.5, 0.25, 0.0];
        let v = vec![0.5f32, 1.0, -2.0, 4.0];
        let dt0 = sigmas[0] - sigmas[1];
        h3_image_euler_step_f32(&mut x, &v, 0).unwrap();
        assert!((x[0] - (1.0 + dt0 * 0.5)).abs() < 1e-6);
        assert!((x[3] - (dt0 * 4.0)).abs() < 1e-6);
    }

    #[test]
    fn h3_image_16_ref_packing_rng_order_and_6_head_fp32_output() {
        // Pack 16 references (max allowed) + target image with ZERO audio rows.
        let ref_grids: Vec<(u32, u32)> = (0..16).map(|_| (4u32, 4u32)).collect();
        let text_tags = vec![H3_IMAGE_TEXT_TAG, H3_IMAGE_TEXT_TAG, H3_IMAGE_IMAGE_TAG_CHECK];
        let packed = build_h3_image_packed_layout(&text_tags, &ref_grids, 4, 4).unwrap();
        assert_eq!(packed.reference_rows, 16 * 4);
        assert_eq!(packed.target_rows, 4);
        assert_eq!(packed.total_tokens, 3 + 64 + 4);
        assert_eq!(packed.text_indices, 0..3);
        assert_eq!(packed.image_indices, 3..71);
        assert_eq!(packed.output_indices, 67..71);
        // Check FP64 rotary times: text 0,1,2 -> ref 0 at 3.0 -> ... -> ref 15 at 18.0 -> target at 19.0.
        assert_eq!(packed.position_ids[0][0], 0.0);
        assert_eq!(packed.position_ids[2][0], 2.0);
        assert_eq!(packed.position_ids[3][0], 3.0);
        assert_eq!(packed.position_ids[66][0], 18.0);
        assert_eq!(packed.position_ids[67][0], 19.0);
        assert!(packed.token_tags[3..].iter().all(|&t| t == H3_IMAGE_TAG));

        // 17 references must be refused loudly.
        let too_many: Vec<(u32, u32)> = (0..17).map(|_| (4u32, 4u32)).collect();
        assert!(build_h3_image_packed_layout(&text_tags, &too_many, 4, 4).is_err());

        // Step timesteps assign NOISE_AUG = 0.999 to reference rows and `t_step` to text/target rows.
        let step0 = h3_image_step_timesteps(&packed, 0).unwrap();
        assert_eq!(step0.unique_timesteps, vec![0.0f32, H3_IMAGE_NOISE_AUG]);
        assert_eq!(step0.timestep_indices[0], 0); // text
        assert_eq!(step0.timestep_indices[3], 1); // ref_0 -> 0.999
        assert_eq!(step0.timestep_indices[67], 0); // target -> 0.0

        // Verify exact single-stream RNG draw order: posterior[0..k], target, ref_noise[0..k].
        let raw_grids = [(5u32, 4u32), (4u32, 5u32)];
        let mut rng_a = DeterministicNormalRng::new(999);
        let draws = draw_h3_image_rng(&mut rng_a, &raw_grids, 4, 4).unwrap();
        let mut rng_b = DeterministicNormalRng::new(999);
        assert_eq!(draws.posterior_noise[0].2, rng_b.draw_normal("p0", &[1, 24, 5, 4]));
        assert_eq!(draws.posterior_noise[1].2, rng_b.draw_normal("p1", &[1, 24, 4, 5]));
        assert_eq!(draws.target_noise, rng_b.draw_normal("t", &[1, 24, 1, 4, 4]));
        assert_eq!(draws.reference_noise[0].2, rng_b.draw_normal("r0", &[1, 24, 4, 4]));
        assert_eq!(draws.reference_noise[1].2, rng_b.draw_normal("r1", &[1, 24, 4, 4]));
        assert_eq!(
            rng_a.trace.iter().map(|(l, _)| l.as_str()).collect::<Vec<_>>(),
            vec!["ref_0_posterior", "ref_1_posterior", "target_image", "ref_0_noise", "ref_1_noise"]
        );

        // Verify pack + unpatchify round-trip on target image rows.
        let ref0 = vec![1.0f32; 24 * 4 * 4];
        let (packed_lat, ref_rows) = pack_h3_image_latents(
            &[(4, 4, &ref0)],
            &[(4, 4, &draws.reference_noise[0].2)],
            &draws.target_noise,
            4,
            4,
        )
        .unwrap();
        assert_eq!(ref_rows, 4);
        let unpatched = unpatchify_h3_image_rows(&packed_lat[ref_rows * 96..], 4, 4).unwrap();
        assert_eq!(unpatched, draws.target_noise);

        // Verify 6-head FP32 output selection (`pdd_proj_out.{0..5}`) + DiT manifest excludes audio heads.
        let mut heads = Vec::new();
        for s in 0..6 {
            let mut w = vec![0.0f32; 4 * 8];
            for o in 0..4 {
                w[o * 8 + o] = (s + 1) as f32;
            }
            let b = vec![(s as f32) * 10.0; 4];
            heads.push((w, b));
        }
        let bank = H3ImagePddHeads::from_per_step_weights(4, 8, heads).unwrap();
        assert_eq!(bank.num_heads(), 6);
        let x = [1.0f32, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0];
        let y0 = bank.project_step_f32(0, &x, 1).unwrap();
        let y5 = bank.project_step_f32(5, &x, 1).unwrap();
        assert_eq!(y0, vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(y5, vec![56.0, 62.0, 68.0, 74.0]);
        assert!(bank.project_step_f32(6, &x, 1).is_err());

        let manifest = h3_image_dit_weight_manifest(&MinimaxH3ImageConfig::canonical()).unwrap();
        assert!(!manifest.weights.iter().any(|w| w.key.contains("audio_proj")));
        assert!(!manifest.weights.iter().any(|w| w.key == "proj_out.weight"));
        let norm_out_w = manifest
            .weights
            .iter()
            .find(|w| w.key == "norm_out.norm.weight")
            .expect("missing norm_out.norm.weight");
        assert_eq!(norm_out_w.shape.as_slice(), &[5376]);
        for blk_idx in 0..50 {
            let n1 = manifest
                .weights
                .iter()
                .find(|w| w.key == format!("transformer_blocks.{blk_idx}.norm1.weight"))
                .expect("missing block norm1.weight");
            let n2 = manifest
                .weights
                .iter()
                .find(|w| w.key == format!("transformer_blocks.{blk_idx}.norm2.weight"))
                .expect("missing block norm2.weight");
            assert_eq!(n1.shape.as_slice(), &[5376]);
            assert_eq!(n2.shape.as_slice(), &[5376]);
        }
        for i in 0..6 {
            let wk = format!("pdd_proj_out.{i}.weight");
            let bk = format!("pdd_proj_out.{i}.bias");
            let w_entry = manifest.weights.iter().find(|w| w.key == wk).unwrap();
            let b_entry = manifest.weights.iter().find(|w| w.key == bk).unwrap();
            assert_eq!(w_entry.dtype, DType::F32);
            assert_eq!(b_entry.dtype, DType::F32);
            assert_eq!(w_entry.shape.as_slice(), &[96, 5376]);
            assert_eq!(b_entry.shape.as_slice(), &[96]);
        }
    }

    const H3_IMAGE_IMAGE_TAG_CHECK: u8 = H3_IMAGE_TAG;

    #[test]
    fn h3_image_vae_bridge_roundtrips_shared_encoder_and_image2d_decoder() {
        use strassen::QuantLane;

        let enc_cfg = H3VaeEncoderConfig {
            in_channels: 3,
            latent_channels: 4,
            block_out_channels: vec![4, 8],
            layers_per_block: 1,
            spatial_downsample_factors: vec![2, 2],
            temporal_downsample_factors: vec![2, 2],
            norm_num_groups: 2,
            norm_eps: 1e-6,
            clip_length: 5,
            token_drop: 1,
            tile_size: 16,
            min_overlap: 8,
            tile_batch_size: 2,
            latents_mean: vec![0.0; 4],
            latents_std: vec![1.0; 4],
        };
        let dec_cfg = H3ViTDecoderConfig {
            mode: H3DecoderMode::Image2d,
            latent_channels: 4,
            out_channels: 3,
            num_layers: 1,
            num_attention_heads: 2,
            attention_head_dim: 8,
            ffn_mult: 2,
            num_register_tokens: 2,
            rope_theta: 100.0,
            rope_dim_ratio: 0.5,
            norm_eps: 1e-5,
            patch_size_t: 1,
            patch_size_s: 4,
            clip_length: 1,
            token_drop: 0,
            tile_size: 16,
            min_overlap: 8,
            tile_batch_size: 2,
            latents_mean: vec![0.0; 4],
            latents_std: vec![1.0; 4],
        };
        let loader = WeightLoader::synthetic(QuantLane::Bf16, 4242);
        let encoder = H3VaeEncoder::load(enc_cfg, &loader).unwrap();
        let decoder = H3ViTDecoder::load(dec_cfg, &loader).unwrap();
        let mut bridge = H3ImageVaeBridge::new(encoder, decoder).unwrap();

        let mut ctx = StepCtx::new(32 * 1024 * 1024);
        ctx.begin_step();
        let rgb8: Vec<u8> = (0..16 * 16 * 3).map(|i| ((i * 13) % 256) as u8).collect();
        let noise = vec![0.0f32; 4 * 4 * 4];
        let lat = bridge
            .encode_reference_rgb8(&ctx, &rgb8, 16, 16, &noise, false)
            .unwrap();
        assert_eq!(lat.shape(), &[1, 4, 4, 4]);
        let decoded = bridge.decode_image_rgb8(&mut ctx, &lat, false).unwrap();
        assert_eq!(decoded.num_frames, 1);
        assert_eq!(decoded.width, 16);
        assert_eq!(decoded.height, 16);
        assert_eq!(decoded.data.len(), 16 * 16 * 3);

        // Explicit FP32 Euler latent decodes cleanly through a BF16-weight decoder.
        assert_eq!(bridge.decoder.weight_dtype(), DType::Bf16);
        let f32_lat = ctx
            .from_host_f32(&vec![0.25f32; 4 * 4 * 4], [1, 4, 4, 4])
            .unwrap();
        assert_eq!(f32_lat.dtype(), DType::F32);
        let decoded_f32 = bridge.decode_image_rgb8(&mut ctx, &f32_lat, false).unwrap();
        assert_eq!(decoded_f32.data.len(), 16 * 16 * 3);
        let direct_f32 = bridge
            .decoder
            .decode_image_rgb8(&mut ctx, &f32_lat, false)
            .unwrap();
        assert_eq!(direct_f32.data, decoded_f32.data);

        // Short RGB8 slice must return a clean Geometry error before cropping (never panic).
        let short_rgb8 = &rgb8[..rgb8.len() - 1];
        let err = bridge
            .encode_reference_rgb8(&ctx, short_rgb8, 16, 16, &noise, false)
            .expect_err("short RGB8 slice must be rejected");
        assert!(matches!(err, MinimaxH3Error::Geometry(_)), "got {err:?}");
    }

    #[test]
    fn h3_image_adaln_pruned_manifest_from_component_and_6step_denoise() {
        use strassen::SmArch;
        use strassen::model::NoopCallbacks;
        use tensorfs::format::{
            Body, ClassRef, Config as TfsConfig, Dtype as TfsDtype, Location, Tensor as TfsTensor,
        };

        // 1. Canonical AdalnPruned manifest has norm_out.table + adaln_proj.table and NO time_embedder.
        let mut canon_pruned = MinimaxH3ImageConfig::canonical();
        canon_pruned.dit.modulation = MinimaxH3Modulation::AdalnPruned;
        let manifest = h3_image_dit_weight_manifest(&canon_pruned).unwrap();
        assert!(
            !manifest.weights.iter().any(|w| w.key.starts_with("time_embedder.")),
            "AdalnPruned minimax-h3-image must NOT expect time_embedder.*"
        );
        assert!(
            !manifest.weights.iter().any(|w| w.key == "norm_out.linear.weight"),
            "AdalnPruned minimax-h3-image must NOT expect norm_out.linear.weight"
        );
        assert!(
            !manifest
                .weights
                .iter()
                .any(|w| w.key.ends_with("adaln_proj.linear.weight")),
            "AdalnPruned minimax-h3-image must NOT expect adaln_proj.linear.weight"
        );
        let norm_out_tbl = manifest
            .weights
            .iter()
            .find(|w| w.key == "norm_out.table")
            .expect("missing norm_out.table");
        assert_eq!(norm_out_tbl.shape.as_slice(), &[7, 2, 5376]);
        let norm_out_w = manifest
            .weights
            .iter()
            .find(|w| w.key == "norm_out.norm.weight")
            .expect("AdalnPruned manifest missing norm_out.norm.weight");
        assert_eq!(norm_out_w.shape.as_slice(), &[5376]);
        for blk_idx in 0..50 {
            assert!(
                manifest
                    .weights
                    .iter()
                    .any(|w| w.key == format!("transformer_blocks.{blk_idx}.norm1.weight")),
                "AdalnPruned manifest missing transformer_blocks.{blk_idx}.norm1.weight"
            );
            assert!(
                manifest
                    .weights
                    .iter()
                    .any(|w| w.key == format!("transformer_blocks.{blk_idx}.norm2.weight")),
                "AdalnPruned manifest missing transformer_blocks.{blk_idx}.norm2.weight"
            );
        }
        let blk0_tbl = manifest
            .weights
            .iter()
            .find(|w| w.key == "transformer_blocks.0.adaln_proj.table")
            .expect("missing transformer_blocks.0.adaln_proj.table");
        assert_eq!(blk0_tbl.shape.as_slice(), &[13, 6, 5376]);

        // 2. `MinimaxH3ImageConfig::from_component` detects AdalnPruned from real tabled tensors + config.
        let layout = h3_image_adaln_table_layout().unwrap();
        let mut cfg_map = TfsConfig::new();
        cfg_map.insert(
            "adaln_tables".into(),
            serde_json::from_value(layout.to_config_json().unwrap()).unwrap(),
        );
        let make_t = |key: &str, shape: &[u64]| TfsTensor {
            key: key.into(),
            dtype: TfsDtype::BF16,
            shape: shape.to_vec(),
            body: Body::Data(Location {
                chunk: 0,
                offset: 0,
                length: 0,
            }),
        };
        let comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("diffusers", "0.43.0", "MiniMaxH3ImageTransformer2DModel"),
            config: cfg_map,
            tensors: vec![
                make_t("proj_in.weight", &[5376, 96]),
                make_t("context_embedder.weight", &[5376, 5120]),
                make_t("token_refiner.final_norm.weight", &[5376]),
                make_t("transformer_blocks.0.adaln_proj.table", &[13, 6, 5376]),
                make_t("transformer_blocks.0.attn.norm_q.weight", &[128]),
                make_t("transformer_blocks.0.attn.to_q.weight", &[5376, 5376]),
                make_t("transformer_blocks.0.ff.net.2.weight", &[5376, 14336]),
                make_t("norm_out.table", &[7, 2, 5376]),
                make_t("pdd_proj_out.0.weight", &[96, 5376]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        assert!(looks_like_minimax_h3_image_component(&comp));
        let parsed = MinimaxH3ImageConfig::from_component(&comp).unwrap();
        assert_eq!(parsed.dit.modulation, MinimaxH3Modulation::AdalnPruned);
        assert_eq!(parsed.adaln_table_layout.as_ref().unwrap().num_timesteps(), 7);
        assert_eq!(parsed.adaln_table_layout.as_ref().unwrap().num_block_rows(), 13);

        // 3. End-to-end 6-step PDD CPU denoise on AdalnPruned (Int8ConvRot!) with a reference image!
        let engine = Engine::cpu(SmArch::Sm120);
        let mut tiny = MinimaxH3ImageConfig::canonical();
        tiny.dit.variant = crate::MinimaxH3Variant::Custom;
        tiny.dit.modulation = MinimaxH3Modulation::AdalnPruned;
        tiny.dit.hidden_size = 32;
        tiny.dit.num_attention_heads = 2;
        tiny.dit.attention_head_dim = 16;
        tiny.dit.ffn_dim = 64;
        tiny.dit.num_layers = 1;
        tiny.dit.num_refiner_layers = 1;
        tiny.dit.in_channels = 24;
        tiny.dit.audio_in_channels = 0;
        tiny.dit.text_dim = 32;
        tiny.dit.rope_freq_dim = 2;
        tiny.adaln_table_layout = Some(layout);

        let mut pipe =
            MinimaxH3ImagePipeline::synthetic(Arc::clone(&engine), tiny, QuantLane::Int8ConvRot, 77)
                .unwrap();
        let packed = build_h3_image_packed_layout(&[1, 1, 1], &[(2, 2)], 2, 2).unwrap();
        let text_bf16 = vec![0u8; 3 * 32 * 2];
        let ref_rows = vec![0.1f32; 96];
        let target_rows = vec![0.2f32; 96];
        let mut cb = NoopCallbacks::new();
        let (out_rows, step_ms) = pipe
            .denoise_6step(
                &packed,
                &text_bf16,
                &ref_rows,
                &target_rows,
                QuantPolicy::auto(),
                AttentionPolicy::auto(),
                &mut cb,
            )
            .unwrap();
        assert_eq!(step_ms.len(), H3_IMAGE_STEPS);
        assert_eq!(out_rows.len(), 96);
        assert!(out_rows.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn h3_image_denoise_6step_keeps_constant_bounded_scratch_across_blocks_and_steps() {
        use strassen::SmArch;
        use strassen::model::NoopCallbacks;

        let engine = Engine::cpu(SmArch::Sm120);
        let mut cfg = MinimaxH3ImageConfig::canonical();
        cfg.dit.variant = crate::MinimaxH3Variant::Custom;
        cfg.dit.modulation = MinimaxH3Modulation::AdalnPruned;
        cfg.dit.hidden_size = 32;
        cfg.dit.num_attention_heads = 2;
        cfg.dit.attention_head_dim = 16;
        cfg.dit.ffn_dim = 64;
        cfg.dit.num_layers = 4; // Multi-block to verify O(1)-block scratch reuse
        cfg.dit.num_refiner_layers = 2;
        cfg.dit.in_channels = 24;
        cfg.dit.audio_in_channels = 0;
        cfg.dit.text_dim = 32;
        cfg.dit.rope_freq_dim = 2;
        cfg.adaln_table_layout = Some(h3_image_adaln_table_layout().unwrap());

        let mut pipe_4l = MinimaxH3ImagePipeline::synthetic(
            Arc::clone(&engine),
            cfg.clone(),
            QuantLane::Bf16,
            101,
        )
        .unwrap()
        .with_scratch_bytes(4 * 1024 * 1024);

        let mut cfg_1l = cfg.clone();
        cfg_1l.dit.num_layers = 1;
        let mut pipe_1l =
            MinimaxH3ImagePipeline::synthetic(Arc::clone(&engine), cfg_1l, QuantLane::Bf16, 101)
                .unwrap()
                .with_scratch_bytes(4 * 1024 * 1024);

        let packed = build_h3_image_packed_layout(&[1, 1, 1, 1], &[(2, 2)], 4, 4).unwrap();
        let text_bf16 = vec![0u8; 4 * 32 * 2];
        let ref_rows = vec![0.1f32; packed.reference_rows * 96];
        let target_rows = vec![0.2f32; packed.target_rows * 96];

        let mut cb4 = NoopCallbacks::new();
        let (out4, ms4) = pipe_4l
            .denoise_6step(
                &packed,
                &text_bf16,
                &ref_rows,
                &target_rows,
                QuantPolicy::auto(),
                AttentionPolicy::auto(),
                &mut cb4,
            )
            .unwrap();
        assert_eq!(ms4.len(), H3_IMAGE_STEPS);
        assert!(out4.iter().all(|v| v.is_finite()));

        // 1. Scratch high-water mark MUST be strictly constant across all 6 denoising steps
        //    (zero per-step growth — prevents Pass 4 Step-2 `CUresult 2` OOM!).
        let hw = pipe_4l.last_step_scratch_high_waters();
        assert_eq!(hw.len(), H3_IMAGE_STEPS);
        assert!(hw[0] > 0);
        for (step, &bytes) in hw.iter().enumerate() {
            assert_eq!(
                bytes, hw[0],
                "step {step} scratch high-water ({bytes} B) grew past step 0 ({} B)",
                hw[0]
            );
        }

        // 2. Scratch high-water mark MUST also be O(1) in `num_layers` (4 blocks == 1 block!).
        let mut cb1 = NoopCallbacks::new();
        let _ = pipe_1l
            .denoise_6step(
                &packed,
                &text_bf16,
                &ref_rows,
                &target_rows,
                QuantPolicy::auto(),
                AttentionPolicy::auto(),
                &mut cb1,
            )
            .unwrap();
        assert_eq!(
            pipe_4l.last_step_scratch_high_waters()[0],
            pipe_1l.last_step_scratch_high_waters()[0],
            "4-block scratch high-water must equal 1-block scratch high-water (zero per-block leak)"
        );
    }

    #[test]
    fn h3_image_learned_rmsnorm_weights_affect_denoise_output() {
        use strassen::SmArch;
        use strassen::model::NoopCallbacks;

        let engine = Engine::cpu(SmArch::Sm120);
        let mut cfg = MinimaxH3ImageConfig::canonical();
        cfg.dit.variant = crate::MinimaxH3Variant::Custom;
        cfg.dit.modulation = MinimaxH3Modulation::AdalnPruned;
        cfg.dit.hidden_size = 32;
        cfg.dit.num_attention_heads = 2;
        cfg.dit.attention_head_dim = 16;
        cfg.dit.ffn_dim = 64;
        cfg.dit.num_layers = 1;
        cfg.dit.num_refiner_layers = 1;
        cfg.dit.in_channels = 24;
        cfg.dit.audio_in_channels = 0;
        cfg.dit.text_dim = 32;
        cfg.dit.rope_freq_dim = 2;
        cfg.adaln_table_layout = Some(h3_image_adaln_table_layout().unwrap());

        let manifest = h3_image_dit_weight_manifest(&cfg).unwrap();

        let encode_bf16 = |vals: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                let bits = (v.to_bits() >> 16) as u16;
                out.extend_from_slice(&bits.to_le_bytes());
            }
            out
        };
        let encode_f32 = |vals: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        };

        // Build deterministic host-bytes map with unit RMSNorm weights and non-zero linear weights.
        let mut base_map = BTreeMap::new();
        for (w_idx, w) in manifest.weights.iter().enumerate() {
            let numel = w.shape.numel().unwrap();
            let is_norm = w.key.ends_with(".norm1.weight")
                || w.key.ends_with(".norm2.weight")
                || w.key == "norm_out.norm.weight"
                || w.key.ends_with(".norm_q.weight")
                || w.key.ends_with(".norm_k.weight")
                || w.key == "token_refiner.final_norm.weight";
            let vals: Vec<f32> = if is_norm {
                vec![1.0f32; numel]
            } else if w.key.ends_with(".table") {
                // Non-zero AdaLN gates/shifts/scales so attention & FFN sublayers contribute visibly.
                (0..numel)
                    .map(|k| 0.25 + 0.05 * (((k + w_idx) % 7) as f32 - 3.0))
                    .collect()
            } else {
                (0..numel)
                    .map(|k| 0.08 * (((k * 13 + w_idx * 7) % 11) as f32 - 5.0))
                    .collect()
            };
            let bytes = match w.dtype {
                DType::F32 => encode_f32(&vals),
                DType::Bf16 => encode_bf16(&vals),
                other => panic!("unexpected dtype {other} for {}", w.key),
            };
            base_map.insert(w.key.clone(), (bytes, w.shape, w.dtype));
        }

        let packed = build_h3_image_packed_layout(&[1, 1, 1], &[], 2, 2).unwrap();
        let text_bf16 = encode_bf16(
            &(0..3 * 32)
                .map(|i| 0.2 * ((i % 9) as f32 - 4.0))
                .collect::<Vec<_>>(),
        );
        let target_rows: Vec<f32> = (0..96).map(|i| 0.15 * ((i % 7) as f32 - 3.0)).collect();

        let run_with_map =
            |map: BTreeMap<String, (Vec<u8>, strassen::tensor::DimVec, DType)>| -> Vec<f32> {
                let loader =
                    WeightLoader::from_host_bytes_on_engine(Arc::clone(&engine), map).unwrap();
                let weights = MinimaxH3ImageWeights::load(&cfg, &loader).unwrap();
                let mut pipe = MinimaxH3ImagePipeline::new(Arc::clone(&engine), weights)
                    .with_scratch_bytes(4 * 1024 * 1024);
                let mut cb = NoopCallbacks::new();
                pipe.denoise_6step(
                    &packed,
                    &text_bf16,
                    &[],
                    &target_rows,
                    QuantPolicy::auto(),
                    AttentionPolicy::auto(),
                    &mut cb,
                )
                .unwrap()
                .0
            };

        let base_out = run_with_map(base_map.clone());

        // Perturbing EACH of `norm1`, `norm2`, and `norm_out.norm` MUST materially change output!
        for norm_key in [
            "transformer_blocks.0.norm1.weight",
            "transformer_blocks.0.norm2.weight",
            "norm_out.norm.weight",
        ] {
            let mut mod_map = base_map.clone();
            let entry = mod_map.get_mut(norm_key).expect("norm key present");
            let perturbed: Vec<f32> = (0..32)
                .map(|c| if c % 2 == 0 { 3.5 } else { 0.25 })
                .collect();
            entry.0 = encode_bf16(&perturbed);
            let mod_out = run_with_map(mod_map);
            let max_diff = base_out
                .iter()
                .zip(mod_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff > 1e-2,
                "learned RMSNorm weight {norm_key:?} must materially affect denoise_6step output (max_diff={max_diff})"
            );
        }
    }

    #[test]
    fn h3_image_gpu_heads_proj_in_and_euler_match_cpu_reference() {
        use strassen::SmArch;

        let engine = Engine::cpu(SmArch::Sm90);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap();

        // 1. Strict-FP32 `Linear` (`proj_in` & `pdd_proj_out.{0..5}`) matches scalar FP64 CPU reference.
        let encode_f32 = |vals: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        };
        let cpu_linear_ref =
            |x: &[f32], w: &[f32], b: &[f32], rows: usize, in_d: usize, out_d: usize| -> Vec<f32> {
                let mut y = vec![0.0f32; rows * out_d];
                for r in 0..rows {
                    for o in 0..out_d {
                        let mut acc = f64::from(b[o]);
                        for k in 0..in_d {
                            acc += f64::from(x[r * in_d + k]) * f64::from(w[o * in_d + k]);
                        }
                        y[r * out_d + o] = acc as f32;
                    }
                }
                y
            };

        let (rows, patch_dim, hidden) = (13usize, 96usize, 48usize);
        let proj_in_w: Vec<f32> = (0..hidden * patch_dim)
            .map(|i| (((i * 17 + 5) % 97) as f32 - 48.0) * 0.01)
            .collect();
        let proj_in_b: Vec<f32> = (0..hidden)
            .map(|i| (((i * 7 + 1) % 31) as f32 - 15.0) * 0.02)
            .collect();
        let mut head_weights = Vec::new();
        let mut map = BTreeMap::new();
        map.insert(
            "proj_in.weight".into(),
            (
                encode_f32(&proj_in_w),
                strassen::tensor::DimVec::from_slice(&[hidden, patch_dim]).unwrap(),
                DType::F32,
            ),
        );
        map.insert(
            "proj_in.bias".into(),
            (
                encode_f32(&proj_in_b),
                strassen::tensor::DimVec::from_slice(&[hidden]).unwrap(),
                DType::F32,
            ),
        );
        for s in 0..H3_IMAGE_STEPS {
            let w: Vec<f32> = (0..patch_dim * hidden)
                .map(|i| (((i * 23 + s * 13 + 3) % 89) as f32 - 44.0) * 0.012)
                .collect();
            let b: Vec<f32> = (0..patch_dim)
                .map(|i| (((i * 11 + s * 5 + 2) % 41) as f32 - 20.0) * 0.025)
                .collect();
            map.insert(
                format!("pdd_proj_out.{s}.weight"),
                (
                    encode_f32(&w),
                    strassen::tensor::DimVec::from_slice(&[patch_dim, hidden]).unwrap(),
                    DType::F32,
                ),
            );
            map.insert(
                format!("pdd_proj_out.{s}.bias"),
                (
                    encode_f32(&b),
                    strassen::tensor::DimVec::from_slice(&[patch_dim]).unwrap(),
                    DType::F32,
                ),
            );
            head_weights.push((w, b));
        }

        let loader = WeightLoader::from_host_bytes_on_engine(Arc::clone(&engine), map).unwrap();
        let pinned = loader
            .pinned_group("test_h3_img_fp32_heads", |g| {
                let proj_in = load_linear_f32(g, "proj_in", patch_dim, hidden)?;
                let mut heads = Vec::with_capacity(H3_IMAGE_STEPS);
                for s in 0..H3_IMAGE_STEPS {
                    heads.push(load_linear_f32(
                        g,
                        &format!("pdd_proj_out.{s}"),
                        hidden,
                        patch_dim,
                    )?);
                }
                Ok((proj_in, heads))
            })
            .unwrap();

        let x_in: Vec<f32> = (0..rows * patch_dim)
            .map(|i| (((i * 29 + 7) % 83) as f32 - 41.0) * 0.02)
            .collect();
        let x_in_t = ctx.from_host_f32(&x_in, [rows, patch_dim]).unwrap();
        let ref_proj_in = cpu_linear_ref(&x_in, &proj_in_w, &proj_in_b, rows, patch_dim, hidden);

        let h_in_t = pinned
            .with_pinned(&ctx, |(proj_in, _)| proj_in.forward(&ctx, &x_in_t))
            .unwrap();
        assert_eq!(h_in_t.dtype(), DType::F32);
        let h_in_got = ctx.to_host_f32(&h_in_t).unwrap();
        let max_in_diff = ref_proj_in
            .iter()
            .zip(h_in_got.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_in_diff < 1e-5,
            "strict-FP32 proj_in max_diff={max_in_diff} >= 1e-5"
        );

        let pdd_cpu_bank =
            H3ImagePddHeads::from_per_step_weights(patch_dim, hidden, head_weights).unwrap();
        let mut x_cpu_euler = x_in.clone();
        let mut x_gpu_euler = ctx.from_host_f32(&x_in, [rows, patch_dim]).unwrap();

        for step in 0..H3_IMAGE_STEPS {
            let ref_pred = pdd_cpu_bank.project_step_f32(step, &h_in_got, rows).unwrap();
            let pred_t = pinned
                .with_pinned(&ctx, |(_, heads)| heads[step].forward(&ctx, &h_in_t))
                .unwrap();
            assert_eq!(pred_t.dtype(), DType::F32);
            let pred_got = ctx.to_host_f32(&pred_t).unwrap();
            let max_head_diff = ref_pred
                .iter()
                .zip(pred_got.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_head_diff < 1e-5,
                "step {step} strict-FP32 pdd_proj_out max_diff={max_head_diff} >= 1e-5"
            );

            h3_image_euler_step_f32(&mut x_cpu_euler, &ref_pred, step).unwrap();
            h3_image_euler_step_f32_in_place(&ctx, &mut x_gpu_euler, &pred_t, step).unwrap();
            let x_gpu_host = ctx.to_host_f32(&x_gpu_euler).unwrap();
            let max_euler_diff = x_cpu_euler
                .iter()
                .zip(x_gpu_host.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_euler_diff < 1e-4,
                "step {step} cumulative FP32 Euler max_diff={max_euler_diff} >= 1e-4"
            );
        }
    }

    #[test]
    fn h3_image_step_graph_capture_and_ffn_chunk_policy() {
        use strassen::SmArch;
        use strassen::model::NoopCallbacks;

        // 1. Verify `ffn_chunk >= 4096` (full seq when `<= 4096` on standard/large GPUs,
        //    8192 on >= 48 GiB GPUs for 16 MP, 4096 on 24 GiB GPUs, bounded on 6 GiB GPUs).
        let ffn_row_bytes = 14_336usize * 8;
        let h100_vram = 80 * (1u64 << 30);
        let rtx24_vram = 24 * (1u64 << 30);
        let low6_vram = 6 * (1u64 << 30);
        assert_eq!(h3_image_recommended_ffn_chunk(h100_vram, ffn_row_bytes, 4096), 4096);
        assert_eq!(h3_image_recommended_ffn_chunk(h100_vram, ffn_row_bytes, 4352), 4352);
        assert_eq!(h3_image_recommended_ffn_chunk(h100_vram, ffn_row_bytes, 16_500), 8192);
        assert_eq!(h3_image_recommended_ffn_chunk(rtx24_vram, ffn_row_bytes, 4096), 4096);
        assert_eq!(h3_image_recommended_ffn_chunk(rtx24_vram, ffn_row_bytes, 16_500), 4096);
        let chunk_6g = h3_image_recommended_ffn_chunk(low6_vram, ffn_row_bytes, 16_500);
        assert!((64..=4096).contains(&chunk_6g));

        // 2. Verify StepGraph Warmup -> Capture -> Replay passes all capture-mode guards
        //    (frozen scratch, zero host transfers, exact cursor alignment) on BOTH
        //    `AdalnPruned` and `Full` checkpoints!
        let engine = Engine::cpu(SmArch::Sm90);
        for modulation in [MinimaxH3Modulation::AdalnPruned, MinimaxH3Modulation::Full] {
            let mut cfg = MinimaxH3ImageConfig::canonical();
            cfg.dit.variant = crate::MinimaxH3Variant::Custom;
            cfg.dit.modulation = modulation;
            cfg.dit.hidden_size = 32;
            cfg.dit.num_attention_heads = 2;
            cfg.dit.attention_head_dim = 16;
            cfg.dit.ffn_dim = 64;
            cfg.dit.num_layers = 2;
            cfg.dit.num_refiner_layers = 1;
            cfg.dit.in_channels = 24;
            cfg.dit.audio_in_channels = 0;
            cfg.dit.text_dim = 32;
            cfg.dit.rope_freq_dim = 2;
            cfg.dit.time_embed_hidden_dim = 32;
            cfg.dit.time_embed_dim = 32;
            cfg.adaln_table_layout = if modulation == MinimaxH3Modulation::AdalnPruned {
                Some(h3_image_adaln_table_layout().unwrap())
            } else {
                None
            };

            // Full 6-step denoise works end-to-end for both `AdalnPruned` and `Full`.
            let mut pipe = MinimaxH3ImagePipeline::synthetic(
                Arc::clone(&engine),
                cfg.clone(),
                QuantLane::Bf16,
                55,
            )
            .unwrap()
            .with_scratch_bytes(4 * 1024 * 1024);
            let packed = build_h3_image_packed_layout(&[1, 1], &[(2, 2)], 2, 2).unwrap();
            let text_bf16 = vec![0u8; 2 * 32 * 2];
            let ref_rows = vec![0.1f32; 96];
            let target_rows = vec![0.2f32; 96];
            let mut cb = NoopCallbacks::new();
            let (out, ms) = pipe
                .denoise_6step(
                    &packed,
                    &text_bf16,
                    &ref_rows,
                    &target_rows,
                    QuantPolicy::auto(),
                    AttentionPolicy::auto(),
                    &mut cb,
                )
                .unwrap();
            assert_eq!(ms.len(), H3_IMAGE_STEPS);
            assert!(out.iter().all(|v| v.is_finite()));

            // Directly exercise `StepGraph::new(true)` Warmup -> Capture -> Replay over `blocks`.
            let mut ctx =
                StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap();
            let seq = packed.total_tokens;
            let (cos_f32, sin_f32) = build_h3_rope_tables(
                &packed.position_ids,
                cfg.dit.rope_freq_dim,
                cfg.dit.rope_theta,
            );
            let half_rot = cfg.dit.rotary_dim() / 2;
            let rope = RopeTable::from_cos_sin(
                ctx.from_host_f32(&cos_f32, [seq, half_rot]).unwrap(),
                ctx.from_host_f32(&sin_f32, [seq, half_rot]).unwrap(),
                cfg.dit.rotary_dim(),
                RopeLayout::SplitHalf,
            )
            .unwrap();
            let mut packed_hidden = ctx.alloc_persistent([seq, 32], DType::Bf16).unwrap();
            let temb_buf = if modulation == MinimaxH3Modulation::Full {
                Some(ctx.alloc_persistent([2, 32], DType::Bf16).unwrap())
            } else {
                None
            };
            let adaln_buf = if modulation == MinimaxH3Modulation::AdalnPruned {
                Some(ctx.alloc_persistent([2, 3, 6, 32], DType::Bf16).unwrap())
            } else {
                None
            };
            let mut graph = StepGraph::new(true);
            let geom = geometry_hash(&[ctx.scratch().arena_id() as usize, seq, 32]);
            for step in 0..3 {
                pipe.weights
                    .blocks
                    .for_each_with_geometry(&mut ctx, geom, Some(&mut graph), |s, blk_idx, blk| {
                        let blk_mod = match adaln_buf.as_ref() {
                            Some(buf) => Some(buf.narrow(0, blk_idx, 1)?.squeeze(0)?),
                            None => None,
                        };
                        blk.forward_in_place(
                            s,
                            blk_idx,
                            step,
                            &mut packed_hidden,
                            &rope,
                            temb_buf.as_ref(),
                            blk_mod.as_ref(),
                            &[(0..2, H3_IMAGE_TEXT_TAG)],
                            1,
                            seq,
                            0,
                            Some(1),
                            0,
                            2,
                            seq,
                        )
                    })
                    .unwrap();
            }
            let stats = graph.stats();
            assert_eq!(stats.warmups, 2, "{modulation:?}: expected 2 warmups");
            assert_eq!(stats.captures, 2, "{modulation:?}: expected 2 captures");
            assert_eq!(stats.replays, 2, "{modulation:?}: expected 2 replays");
            assert_eq!(stats.invalidations, 0, "{modulation:?}: expected 0 invalidations");
        }
    }

    #[test]
    fn minimax_h3_image_pipeline_set_loras_perturbs_and_restores_output() {
        use strassen::model::NoopCallbacks;
        use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta};

        let mut cfg = MinimaxH3ImageConfig::canonical();
        cfg.dit.modulation = MinimaxH3Modulation::Full;
        cfg.dit.hidden_size = 32;
        cfg.dit.num_attention_heads = 2;
        cfg.dit.attention_head_dim = 16;
        cfg.dit.ffn_dim = 64;
        cfg.dit.num_layers = 2;
        cfg.dit.num_refiner_layers = 1;
        cfg.dit.in_channels = 24;
        cfg.dit.audio_in_channels = 0;
        cfg.dit.text_dim = 32;
        cfg.dit.rope_freq_dim = 2;
        cfg.dit.time_embed_hidden_dim = 32;
        cfg.dit.time_embed_dim = 32;
        cfg.adaln_table_layout = None;

        let engine = Engine::cpu(strassen::SmArch::Sm90);
        let mut pipe =
            MinimaxH3ImagePipeline::synthetic(Arc::clone(&engine), cfg.clone(), QuantLane::Bf16, 42)
                .unwrap()
                .with_scratch_bytes(4 * 1024 * 1024);

        let packed = build_h3_image_packed_layout(&[1, 1], &[], 2, 2).unwrap();
        let text_bf16 = vec![0x3c00u16.to_le_bytes(); 2 * (cfg.dit.text_dim as usize)]
            .into_iter()
            .flatten()
            .collect::<Vec<u8>>();
        let target_rows =
            vec![0.25f32; packed.output_indices.len() * (cfg.dit.video_patch_dim() as usize)];
        let mut cb = NoopCallbacks::new();

        let (base_out, _) = pipe
            .denoise_6step(
                &packed,
                &text_bf16,
                &[],
                &target_rows,
                QuantPolicy::auto(),
                AttentionPolicy::auto(),
                &mut cb,
            )
            .unwrap();

        let hidden = cfg.dit.hidden_size as usize;
        let inner = (cfg.dit.num_attention_heads * cfg.dit.attention_head_dim) as usize;
        let rank = 2usize;
        let delta = LoraLayerDelta::new(
            "transformer_blocks.0.attn.to_q",
            hidden,
            inner,
            rank,
            4.0,
            vec![0.5f32; rank * hidden],
            vec![0.5f32; inner * rank],
            None,
            LoraFormat::DiffusersLora,
        )
        .unwrap();
        let mut lora_set = LoraSet::empty();
        lora_set.push(LoraAdapter::from_layers(
            "reference_fidelity_test",
            LoraFormat::DiffusersLora,
            1.0,
            vec![delta],
        ));
        pipe.set_loras(Arc::new(lora_set));

        let (lora_out, _) = pipe
            .denoise_6step(
                &packed,
                &text_bf16,
                &[],
                &target_rows,
                QuantPolicy::auto(),
                AttentionPolicy::auto(),
                &mut cb,
            )
            .unwrap();
        assert!(lora_out.iter().all(|v| v.is_finite()));
        let max_diff = base_out
            .iter()
            .zip(&lora_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff > 1e-4,
            "attaching LoRA on transformer_blocks.0.attn.to_q must change denoised output (max_diff={max_diff})"
        );

        // Hot-swapping back to empty LoraSet restores exact baseline output without reloading weights.
        pipe.set_loras(LoraSet::empty_arc());
        let (restored_out, _) = pipe
            .denoise_6step(
                &packed,
                &text_bf16,
                &[],
                &target_rows,
                QuantPolicy::auto(),
                AttentionPolicy::auto(),
                &mut cb,
            )
            .unwrap();
        assert_eq!(base_out, restored_out);
    }

    #[test]
    fn minimax_h3_image_denoise_respects_mixed_vision_token_tags_in_text_prefix() {
        use strassen::model::NoopCallbacks;

        // Verify both `Full` and `AdalnPruned` checkpoints dispatch Qwen3-VL vision tokens
        // (`H3_IMAGE_TAG = 0`) inside `0..text_len` to `(t_step, IMAGE_TAG = 0)` AdaLN modulation
        // rather than wrongly applying `(t_step, TEXT_TAG = 1)` across the whole prefix.
        for modulation in [MinimaxH3Modulation::Full, MinimaxH3Modulation::AdalnPruned] {
            let mut cfg = MinimaxH3ImageConfig::canonical();
            cfg.dit.modulation = modulation;
            cfg.dit.hidden_size = 32;
            cfg.dit.num_attention_heads = 2;
            cfg.dit.attention_head_dim = 16;
            cfg.dit.ffn_dim = 64;
            cfg.dit.num_layers = 2;
            cfg.dit.num_refiner_layers = 1;
            cfg.dit.in_channels = 24;
            cfg.dit.audio_in_channels = 0;
            cfg.dit.text_dim = 32;
            cfg.dit.rope_freq_dim = 2;
            cfg.dit.time_embed_hidden_dim = 32;
            cfg.dit.time_embed_dim = 32;
            cfg.adaln_table_layout = (modulation == MinimaxH3Modulation::AdalnPruned)
                .then(|| h3_image_adaln_table_layout().unwrap());

            let engine = Engine::cpu(strassen::SmArch::Sm90);
            let mut pipe =
                MinimaxH3ImagePipeline::synthetic(Arc::clone(&engine), cfg.clone(), QuantLane::Bf16, 77)
                    .unwrap()
                    .with_scratch_bytes(4 * 1024 * 1024);

            // Simulate `[Picture 1: (TEXT), vision block (IMAGE x 2), prompt (TEXT)]` + 1 ref + target.
            let mixed_tags = [
                H3_IMAGE_TEXT_TAG,
                H3_IMAGE_TAG,
                H3_IMAGE_TAG,
                H3_IMAGE_TEXT_TAG,
            ];
            let all_text_tags = [H3_IMAGE_TEXT_TAG; 4];
            assert_eq!(
                h3_image_text_tag_runs(&mixed_tags, 4).unwrap(),
                vec![
                    (0..1, H3_IMAGE_TEXT_TAG),
                    (1..3, H3_IMAGE_TAG),
                    (3..4, H3_IMAGE_TEXT_TAG),
                ]
            );

            let layout_mixed = build_h3_image_packed_layout(&mixed_tags, &[(2, 2)], 2, 2).unwrap();
            let layout_all_text =
                build_h3_image_packed_layout(&all_text_tags, &[(2, 2)], 2, 2).unwrap();
            let text_bf16 = vec![0x3c00u16.to_le_bytes(); 4 * (cfg.dit.text_dim as usize)]
                .into_iter()
                .flatten()
                .collect::<Vec<u8>>();
            let patch_dim = cfg.dit.video_patch_dim() as usize;
            let ref_rows = vec![0.15f32; layout_mixed.reference_rows * patch_dim];
            let target_rows = vec![-0.25f32; layout_mixed.target_rows * patch_dim];
            let mut cb = NoopCallbacks::new();

            let (out_mixed, _) = pipe
                .denoise_6step(
                    &layout_mixed,
                    &text_bf16,
                    &ref_rows,
                    &target_rows,
                    QuantPolicy::auto(),
                    AttentionPolicy::auto(),
                    &mut cb,
                )
                .unwrap();
            let (out_all_text, _) = pipe
                .denoise_6step(
                    &layout_all_text,
                    &text_bf16,
                    &ref_rows,
                    &target_rows,
                    QuantPolicy::auto(),
                    AttentionPolicy::auto(),
                    &mut cb,
                )
                .unwrap();

            assert!(out_mixed.iter().all(|v| v.is_finite()));
            let max_diff = out_mixed
                .iter()
                .zip(&out_all_text)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff > 1e-4,
                "{modulation:?}: vision tokens in 0..text_len must use IMAGE_TAG AdaLN modulation (max_diff={max_diff})"
            );
        }
    }

    #[test]
    fn h3_image_pe_prompt_formatting_and_answer_parsing() {
        assert_eq!(reduced_aspect_ratio(1320, 1323), "440:441");
        assert_eq!(reduced_aspect_ratio(1920, 1080), "16:9");
        assert_eq!(bound_pe_vision_size(800, 600), (800, 600));
        let (bw, bh) = bound_pe_vision_size(2048, 2048);
        assert_eq!((bw, bh), (1024, 1024));

        // T2I formatting (including Python `.format()` `{{`/`}}` unescaping and `xhigh` preamble)
        let (t2i_chat, t2i_key) = format_h3_image_pe_prompt(
            "a red fox in {snow}",
            &[],
            None,
            "System T2I.",
            "Output JSON like {{\"expanded_caption\":\"X\",\"aspect_ratio\":\"1:1\"}}\nExpand: {}",
            "Edit task.",
        );
        assert_eq!(t2i_key, "aspect_ratio");
        assert!(t2i_chat.contains(&format!(
            "<|im_start|>system\n{H3_IMAGE_PE_XHIGH_PREAMBLE}\n\nSystem T2I.\n\nContent rules:"
        )));
        assert!(t2i_chat.contains("Depict exactly what input_text asks for"));
        assert!(
            t2i_chat.contains("Output JSON like {\"expanded_caption\":\"X\",\"aspect_ratio\":\"1:1\"}"),
            "Python .format() double braces must be unescaped to single JSON braces"
        );
        assert!(!t2i_chat.contains("{{\"expanded_caption\""));
        assert!(
            t2i_chat.contains("Expand: a red fox in {snow}"),
            "Braces inside user request must be preserved verbatim"
        );
        assert!(t2i_chat.ends_with("<|im_start|>assistant\n<think>\n"));

        // Edit formatting with 2 pictures
        let (edit_chat, edit_key) = format_h3_image_pe_prompt(
            "<Picture 1> <Picture 2> standing in a desert holding a sword",
            &[(1320, 1323), (1320, 1312)],
            None,
            "System T2I.",
            "Expand: {}",
            "Edit task.\n",
        );
        assert_eq!(edit_key, "target_aspect_ratio");
        assert!(edit_chat.contains(&format!(
            "<|im_start|>system\n{H3_IMAGE_PE_XHIGH_PREAMBLE}\n\nContent rules:"
        )));
        assert!(edit_chat.contains("Depict exactly what the User Editing Instruction asks for"));
        assert!(edit_chat.contains("2 input image(s), labeled <Picture 1> through <Picture 2>."));
        assert!(edit_chat.contains("- <Picture 1> [aspect_ratio 440:441]<__media__>"));
        assert!(edit_chat.contains("- <Picture 2> [aspect_ratio 165:164]<__media__>"));
        assert!(edit_chat.contains("User Aspect Ratio Selection:\nadaptive"));
        assert_eq!(edit_chat.matches(H3_IMAGE_PE_MEDIA_MARKER).count(), 2);

        // Strict JSON after </think>
        let strict = "reasoning about subjects</think>\n{\"expanded_caption\":\"The woman in <Picture 1> is <Subject 1>. The target image shows <Subject 1> in a desert.\",\"target_aspect_ratio\":\"3:4\"}";
        let parsed = parse_h3_image_pe_answer(strict, "target_aspect_ratio", true).unwrap();
        assert_eq!(
            parsed.caption,
            "The woman in <Picture 1> is <Subject 1>. The target image shows <Subject 1> in a desert."
        );
        assert_eq!(parsed.ratio.as_deref(), Some("3:4"));

        // Unclosed thought MUST be rejected (never rendered as caption!)
        let cut_short = "I am still thinking about how to frame the desert scene...";
        assert!(parse_h3_image_pe_answer(cut_short, "target_aspect_ratio", true).is_none());

        // Loose JSON (unescaped quote inside caption)
        let loose = "ok</think>\n{\"expanded_caption\":\"She holds a sign reading \"Desert\" in the sand\",\"target_aspect_ratio\":\"16:9\"}";
        let parsed_loose = parse_h3_image_pe_answer(loose, "target_aspect_ratio", true).unwrap();
        assert_eq!(
            parsed_loose.caption,
            "She holds a sign reading \"Desert\" in the sand"
        );
        assert_eq!(parsed_loose.ratio.as_deref(), Some("16:9"));

        // Bare caption after </think> (no `{`)
        let bare = "thought</think>\nA sunlit desert scene with the woman from <Picture 1> standing upright.";
        let parsed_bare = parse_h3_image_pe_answer(bare, "target_aspect_ratio", true).unwrap();
        assert_eq!(
            parsed_bare.caption,
            "A sunlit desert scene with the woman from <Picture 1> standing upright."
        );
        assert_eq!(parsed_bare.ratio, None);
    }
}
