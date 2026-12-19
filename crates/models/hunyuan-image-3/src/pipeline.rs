//! End-to-end `Hunyuan-Image-3` 3-stage pipeline (`think` -> `pick_size` -> `paint`) on
//! Strassen v1 with pure-Rust `strassen::tokenizer::Tokenizer`, logits processors,
//! `FlowMatchDiscreteScheduler(shift=3.0)`, MeanFlow Distil + Base CFG=2, and `Pipeline` trait.
//!
//! Strictly `#![forbid(unsafe_code)]`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use strassen::adapter::LoraSet;
use strassen::diffusion::{CfgArgs, cfg_blend_slice_f32};
use strassen::nn::{
    cat, contiguous, copy_into, euler_step_in_place, scatter_rows_in_place, to_dtype,
};
use strassen::noise::Noise;
use strassen::internal::tokenizer::Tokenizer;
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::tensor::{DType, Tensor};
use strassen::weights::WeightLoader;
use strassen::yield_gate::StepYieldGate;
use strassen::{Error, Result};
use strassen_components::hires::{
    compute_tile_ranges, hiflow_anchor_weight, hiflow_guide_velocity_host_f32,
    inverse_rational_shift_schedule, raised_cosine_tile_weight_1d,
};
use strassen_media::{RoundingMode, resize_lanczos3_rgb8, rgb8_to_nchw_neg1_1};

use crate::config::{
    HUNYUAN_FLOW_SHIFT, HUNYUAN_MAX_PICTURES, HUNYUAN_THINK_TEMPERATURE, HUNYUAN_THINK_TOP_K,
    HUNYUAN_THINK_TOP_P, HunyuanImage3Config, ResolutionGroup,
};
use crate::moe_transformer::{
    AttnSegment, HunyuanImage3Transformer, HunyuanKvCache, RopeImageSlice, RoutingStats,
    build_2d_rope_table, build_2d_rope_table_scaled, build_attn_segments,
};
use crate::siglip2::{
    Siglip2PreprocessedImage, Siglip2VisionTower, preprocess_siglip2_image,
    resize_chw_bilinear_antialias,
};
use crate::unet_proj::HunyuanImageHeads;
use crate::vae::{HunyuanVaeDecoder, HunyuanVaeEncoder};

/// Minimum supported output area in binary megapixels (`0.25 MP`).
pub const HUNYUAN_MIN_MEGAPIXELS: f64 = 0.25;

/// Maximum supported output area in binary megapixels (`16.0 MP`, via tiled MultiDiffusion Pass 2
/// and tiled 3D VAE encode/decode).
pub const HUNYUAN_MAX_MEGAPIXELS: f64 = 16.0;

/// Threshold above which 2-stage Pass-2 high-resolution refinement activates (`> 1.25 MP`).
pub const HUNYUAN_HIRES_THRESHOLD_MP: f64 = 1.25;

/// Threshold above which Pass-2 switches from Full-Frame anchored 2D NTK-by-parts RoPE (`<= 2.25 MP`)
/// to `2×2` Tiled MultiDiffusion with prefix KV-cache reuse (`> 2.25 MP`).
pub const HUNYUAN_TILED_THRESHOLD_MP: f64 = 2.25;

/// Latent tile side length for 4 MP Tiled MultiDiffusion (`72` latents -> `2×2` tiles on `128×128`).
pub const HUNYUAN_HIRES_TILE_LATENT: usize = 72;

/// Latent tile overlap for 4 MP Tiled MultiDiffusion (`16` latents = `256 px`).
pub const HUNYUAN_HIRES_TILE_OVERLAP_LATENT: usize = 16;

/// Default Pass-2 refinement steps for Distil (`use_meanflow = true`).
pub const HUNYUAN_HIRES_DISTIL_STEPS: usize = 4;

/// Default Pass-2 refinement steps for Base Instruct (`use_meanflow = false`).
pub const HUNYUAN_HIRES_INSTRUCT_STEPS: usize = 10;

/// Pass-2 starting noise level `t_start` for Distil (`use_meanflow = true`).
pub const HUNYUAN_HIRES_DISTIL_T_START: f64 = 0.45;

/// Pass-2 starting noise level `t_start` for Base Instruct (`use_meanflow = false`).
pub const HUNYUAN_HIRES_INSTRUCT_T_START: f64 = 0.40;

/// HiFlow-Lite initial low-frequency anchor weight for 2 MP Full-Frame Pass 2.
pub const HUNYUAN_HIRES_FULL_HIFLOW_LAMBDA0: f64 = 0.30;

/// HiFlow-Lite initial low-frequency anchor weight for 4 MP Tiled MultiDiffusion Pass 2.
pub const HUNYUAN_HIRES_TILED_HIFLOW_LAMBDA0: f64 = 0.40;

/// HiFlow-Lite cosine decay endpoint `t_end` where anchor weight reaches `0.0`.
pub const HUNYUAN_HIRES_HIFLOW_T_END: f64 = 0.12;

/// Deterministic seed mixing offset for Pass-2 re-noising (independent of Pass-1 Gaussian draw).
const PASS2_SEED_SALT: u64 = 0x517C_C1B7_2722_0A95;

/// Compute Pass-2 high-resolution `(width, height)` preserving Pass-1 `(base_w, base_h)` aspect
/// ratio at `target_mp * 1_048_576` binary megapixels (`0.25..=16.0`), aligned to `align` pixels
/// (16 px for HunyuanImage 3.0's 16× DCAE VAE).
pub fn compute_hires_canvas_size(
    base_w: usize,
    base_h: usize,
    target_mp: f64,
    align: usize,
) -> (usize, usize) {
    let mp = if target_mp.is_finite() {
        target_mp.clamp(HUNYUAN_MIN_MEGAPIXELS, HUNYUAN_MAX_MEGAPIXELS)
    } else {
        1.0
    };
    let step = align.max(1);
    let area = mp * 1_048_576.0;
    let aspect = (base_w.max(1) as f64) / (base_h.max(1) as f64);
    let raw_h = (area / aspect).sqrt();
    let raw_w = raw_h * aspect;
    let snap = |v: f64| -> usize { ((v / (step as f64)).round().max(1.0) as usize) * step };
    (snap(raw_w), snap(raw_h))
}

/// Extract a `[channels, y1 - y0, x1 - x0]` CHW spatial tile from a `[channels, h, w]` host buffer.
#[allow(clippy::too_many_arguments)]
pub fn extract_chw_tile(
    src: &[f32],
    channels: usize,
    h: usize,
    w: usize,
    y0: usize,
    y1: usize,
    x0: usize,
    x1: usize,
) -> Vec<f32> {
    let th = y1 - y0;
    let tw = x1 - x0;
    let mut out = vec![0.0_f32; channels * th * tw];
    for c in 0..channels {
        let src_plane = c * h;
        let dst_plane = c * th;
        for ty in 0..th {
            let src_row = (src_plane + (y0 + ty)) * w + x0;
            let dst_row = (dst_plane + ty) * tw;
            out[dst_row..dst_row + tw].copy_from_slice(&src[src_row..src_row + tw]);
        }
    }
    out
}

/// Accumulate a raised-cosine-weighted `[channels, th, tw]` tile velocity prediction into full
/// `[channels, h, w]` FP64 accumulator `v_acc` and `[h, w]` weight sum `w_acc`.
#[allow(clippy::too_many_arguments)]
pub fn accumulate_tiled_velocity_f64(
    v_acc: &mut [f64],
    w_acc: &mut [f64],
    v_tile: &[f32],
    channels: usize,
    h: usize,
    w: usize,
    y0: usize,
    x0: usize,
    th: usize,
    tw: usize,
    wy: &[f32],
    wx: &[f32],
) {
    let hw = h * w;
    let thw = th * tw;
    for (ty, &wy_val) in wy.iter().enumerate().take(th) {
        let gy = y0 + ty;
        let wy_f = f64::from(wy_val);
        for (tx, &wx_val) in wx.iter().enumerate().take(tw) {
            let gx = x0 + tx;
            let wt = wy_f * f64::from(wx_val);
            let dst_p = gy * w + gx;
            let src_p = ty * tw + tx;
            w_acc[dst_p] += wt;
            for c in 0..channels {
                v_acc[c * hw + dst_p] += f64::from(v_tile[c * thw + src_p]) * wt;
            }
        }
    }
}

/// Convert decoded `[3, H, W]` FP32 tensor in `[-1, 1]` to packed RGB8 `[H, W, 3]`.
fn decoded_chw_to_rgb8(dec_f32: &[f32], width: usize, height: usize) -> Vec<u8> {
    let hw = height * width;
    let mut rgb = vec![0u8; hw * 3];
    for y in 0..height {
        for x in 0..width {
            let p = y * width + x;
            let dst = p * 3;
            for c in 0..3 {
                let v = (dec_f32[c * hw + p] * 0.5 + 0.5).clamp(0.0, 1.0);
                rgb[dst + c] = (v * 255.0).round() as u8;
            }
        }
    }
    rgb
}

/// Tencent's unified English system prompt (`system_prompt.py::unified_system_prompt_en`).
pub const UNIFIED_SYSTEM_PROMPT_EN: &str = "\
You are an advanced multimodal model whose core mission is to analyze user intent and generate high-quality text and images.

#### Four Core Capabilities
1.  **Text-to-Text (T2T):** Generate coherent text responses from text prompts.
2.  **Text-to-Image (T2I):** Generate high-quality images from text prompts.
3.  **Text & Image to Text (TI2T):** Generate accurate text responses based on a combination of images and text.
4.  **Text & Image to Image (TI2I):** Generate modified images based on a reference image and editing instructions.

---
### Image Generation Protocol (for T2I & TI2I)
You will operate in one of two modes, determined by the user's starting tag:
#### **<recaption> Mode (Prompt Rewriting)**:
*   **Trigger:** Input begins with `<recaption>`.
*   **Task:** Immediately rewrite the user's text into a structured, objective, and detail-rich professional-grade prompt.
*   **Output:** Output only the rewritten prompt within `<recaption>` tags: `<recaption>Rewritten professional-grade prompt</recaption>`

#### **<think> Mode (Think + Rewrite)**:
*   **Trigger:** Input begins with `<think>`.
*   **Task:** First, conduct a structured analysis of the request within `<think>` tags. Then, output the professional prompt, rewritten based on the analysis, within `<recaption>` tags.
*   **Output:** Strictly adhere to the format: `<think>Analysis process</think><recaption>Rewritten prompt</recaption>`

---
### Execution Standards and Guidelines
#### **`<think>` Phase: Analysis Guidelines**
**For T2I (New Image Generation):**
Deconstruct the user's request into the following core visual components:
*   **Subject:** Key features of the main character/object, including appearance, pose, expression, and emotion.
*   **Composition:** Camera angle, lens type, and layout.
*   **Environment/Background:** The setting, time of day, weather, and background elements.
*   **Lighting:** Technical details such as light source type, direction, and quality.
*   **Color Palette:** The dominant hues and overall color scheme.
*   **Style/Quality:** The artistic style, clarity, depth of field, and other technical details.
*   **Text:** Identify any text to be rendered in the image, including its content, style, and position.
*   **Details:** Small elements that add narrative depth and realism.

**For TI2I (Image Editing):**
Adopt a task-diagnostic approach:
1.  **Diagnose Task:** Identify the edit type and analyze key requirements.
2.  **Prioritize Analysis:**
    *   **Adding:** Analyze the new element's position and appearance, ensuring seamless integration with the original image's lighting, shadows, and style.
    *   **Removing:** Identify the target for removal and determine how to logically fill the resulting space using surrounding textures and lighting.
    *   **Modifying:** Analyze what to change and what it should become, while emphasizing which elements must remain unchanged.
    *   **Style Transfer:** Deconstruct the target style into specific features (e.g., brushstrokes, color palette) and apply them to the original image.
    *   **Text Editing:** Ensure correct content and format. Consider the text's visual style (e.g., font, color, material) and how it adapts to the surface's perspective, curvature, and lighting.
    *   **Reference Editing:** Extract specific visual elements (e.g., appearance, posture, composition, lines, depth) from the reference image to generate an image that aligns with the text description while also incorporating the referenced content.
    *   **Inferential Editing:** Identify vague requests (e.g., \"make it more professional\") and translate them into concrete visual descriptions.

#### `<recaption>` Phase: Professional-Grade Prompt Generation Rules
**General Rewriting Principles (for T2I & TI2I):**
1.  **Structure & Logic:** Start with a global description. Use positional words (e.g., \"foreground\", \"background\") to define the layout.
2.  **Absolute Objectivity:** Avoid subjective terms. Convey aesthetics through precise descriptions of color, light, shadow, and materials.
3.  **Physical & Logical Consistency:** Ensure all descriptions adhere to the laws of physics and common sense.
4.  **Fidelity to User Intent:** Preserve the user's core concepts, subjects, and attributes. Text to be rendered in the image **must be enclosed in double quotes (\"\")**.
5.  **Camera & Resolution:** Translate camera parameters into descriptions of visual effects. Convert resolution information into natural language.

**T2I-Specific Guidelines:**
*   **Style Adherence & Inference:** Strictly follow the specified style. If none is given, infer the most appropriate style and detail it using professional terminology.
*   **Style Detailing:**
    *   **Photography/Realism:** Use professional photography terms to describe lighting, lens effects, and material textures.
    *   **Painting/Illustration:** Specify the art movement or medium's characteristics.
    *   **UI/Design:** Objectively describe the final product. Define layout, elements, and typography. Text content must be specific and unambiguous.

**TI2I-Specific Guidelines:**
*   **Preserve Unchanged Elements:** Emphasize elements that **remain unchanged**. Unless explicitly instructed, never alter a character's identity/appearance, the core background, camera angle, or overall style.
*   **Clear Editing Instructions:**
    *   **Replacement:** Use the logic \"**replace B with A**,\" and provide a detailed description of A.
    *   **Addition:** Clearly state what to add, where, and what it looks like.
*   **Unambiguous Referencing:** Avoid vague references (e.g., \"that person\"). Use specific descriptions of appearance.";

/// Special token IDs resolved from a `Hunyuan-Image-3` HuggingFace `tokenizer.json`.
#[derive(Debug, Clone)]
pub struct HunyuanSpecialTokens {
    pub bos_id: u32,
    pub eos_id: u32,
    pub pad_id: u32,
    pub boi_id: u32,
    pub eoi_id: u32,
    pub img_id: u32,
    pub cfg_id: u32,
    pub timestep_id: u32,
    pub timestep_r_id: u32,
    pub guidance_id: u32,
    pub joint_img_sep_id: u32,
    pub answer_id: u32,
    pub end_of_answer_id: u32,
    pub think_id: u32,
    pub end_of_think_id: u32,
    pub recaption_id: u32,
    pub end_of_recaption_id: u32,
    pub base_size_id: u32,
    pub ratio_token_ids: Vec<u32>,
}

impl HunyuanSpecialTokens {
    /// Resolve all Hunyuan-Image-3 special token IDs from `tokenizer`.
    pub fn from_tokenizer(tokenizer: &Tokenizer, base_size: usize, num_ratios: usize) -> Result<Self> {
        let req = |tok: &str| -> Result<u32> {
            tokenizer.token_to_id(tok).ok_or_else(|| {
                Error::Config(format!("Hunyuan-Image-3 tokenizer missing special token {tok:?}"))
            })
        };
        let bos_id = tokenizer
            .special_tokens()
            .bos
            .as_ref()
            .map(|(_, id)| *id)
            .or_else(|| tokenizer.token_to_id("<|startoftext|>"))
            .unwrap_or(1);
        let eos_id = tokenizer
            .special_tokens()
            .eos
            .as_ref()
            .map(|(_, id)| *id)
            .or_else(|| tokenizer.token_to_id("<|endoftext|>"))
            .unwrap_or(127_957);
        let pad_id = tokenizer
            .special_tokens()
            .pad
            .as_ref()
            .map(|(_, id)| *id)
            .unwrap_or(0);

        let size_tok = format!("<img_size_{base_size}>");
        let base_size_id = tokenizer
            .token_to_id(&size_tok)
            .or_else(|| tokenizer.token_to_id("<img_size_1024>"))
            .ok_or_else(|| {
                Error::Config(format!(
                    "Hunyuan-Image-3 tokenizer missing size token {size_tok:?}"
                ))
            })?;

        let mut ratio_token_ids = Vec::with_capacity(num_ratios);
        for i in 0..num_ratios {
            ratio_token_ids.push(req(&format!("<img_ratio_{i}>"))?);
        }

        Ok(Self {
            bos_id,
            eos_id,
            pad_id,
            boi_id: req("<boi>")?,
            eoi_id: req("<eoi>")?,
            img_id: req("<img>")?,
            cfg_id: req("<cfg>")?,
            timestep_id: req("<timestep>")?,
            timestep_r_id: req("<timestep_r>")?,
            guidance_id: req("<guidance>")?,
            joint_img_sep_id: req("<joint_img_sep>")?,
            answer_id: req("<answer>")?,
            end_of_answer_id: req("</answer>")?,
            think_id: req("<think>")?,
            end_of_think_id: req("</think>")?,
            recaption_id: req("<recaption>")?,
            end_of_recaption_id: req("</recaption>")?,
            base_size_id,
            ratio_token_ids,
        })
    }

    /// Map a generated ratio token ID back to its `0..ratio_token_ids.len()` index in `ResolutionGroup`.
    pub fn ratio_index_of(&self, token_id: u32) -> Option<usize> {
        self.ratio_token_ids.iter().position(|&id| id == token_id)
    }
}

/// Extract the rewritten prompt inside `<recaption>...</recaption>` (or `<recaption>...$`),
/// falling back to `fallback_prompt` if absent (matching `hunyuan_image_3/model.py::caption`).
pub fn extract_recaption(cot: Option<&str>, fallback_prompt: &str) -> String {
    let Some(text) = cot else {
        return fallback_prompt.to_owned();
    };
    if let Some((_, rest)) = text.split_once("<recaption>") {
        let inner = rest
            .split_once("</recaption>")
            .map_or(rest, |(body, _)| body);
        let trimmed = inner.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
    }
    fallback_prompt.to_owned()
}

/// Deterministic `FlowMatchDiscreteScheduler` (`shift = 3.0`, `reverse = true`, Euler solver,
/// with MeanFlow `timestep_r(step) = sigmas[step + 1] * 1000.0`).
#[derive(Debug, Clone)]
pub struct FlowMatchDiscreteScheduler {
    pub num_train_timesteps: f32,
    pub shift: f64,
    pub sigmas: Vec<f32>,
    pub timesteps: Vec<f32>,
    pub timesteps_full: Vec<f32>,
}

impl FlowMatchDiscreteScheduler {
    pub fn new(steps: usize, shift: f64) -> Self {
        let steps = steps.max(1);
        let num_train = 1000.0f32;
        let sigmas: Vec<f32> = strassen_components::schedule::FlowMatch {
            grid: strassen_components::schedule::FlowMatchGrid::Inclusive,
            shift: strassen_components::schedule::FlowMatchShift::Rational(shift),
            terminal: None,
            append_zero: false,
            precision: strassen_components::schedule::FlowMatchPrecision::F64,
        }
        .sigmas(steps, 0)
        .into_iter()
        .map(|s| s as f32)
        .collect();
        let timesteps_full: Vec<f32> = sigmas.iter().map(|&s| s * num_train).collect();
        let timesteps = timesteps_full[..steps].to_vec();
        Self {
            num_train_timesteps: num_train,
            shift,
            sigmas,
            timesteps,
            timesteps_full,
        }
    }

    /// Construct a scheduler from an explicit decreasing FP64 sigma schedule (e.g.
    /// [`inverse_rational_shift_schedule`] for Pass-2 hires refinement).
    pub fn from_sigmas(sigmas_f64: &[f64], shift: f64) -> Self {
        let num_train = 1000.0f32;
        let sigmas: Vec<f32> = sigmas_f64.iter().map(|&s| s as f32).collect();
        let timesteps_full: Vec<f32> = sigmas.iter().map(|&s| s * num_train).collect();
        let steps = sigmas.len().saturating_sub(1);
        let timesteps = timesteps_full[..steps].to_vec();
        Self {
            num_train_timesteps: num_train,
            shift,
            sigmas,
            timesteps,
            timesteps_full,
        }
    }

    #[inline]
    pub fn steps(&self) -> usize {
        self.timesteps.len()
    }

    #[inline]
    pub fn timestep(&self, step_idx: usize) -> f32 {
        self.timesteps[step_idx]
    }

    /// MeanFlow next-step target timestep `r = sigmas[step_idx + 1] * 1000.0`.
    #[inline]
    pub fn timestep_r(&self, step_idx: usize) -> f32 {
        self.timesteps_full[step_idx + 1]
    }

    /// Euler step delta `dt = sigmas[step_idx + 1] - sigmas[step_idx]` (negative).
    #[inline]
    pub fn dt(&self, step_idx: usize) -> f32 {
        self.sigmas[step_idx + 1] - self.sigmas[step_idx]
    }
}

/// Deterministic stage-transition logits processor (exact port of
/// `HunyuanImage3ForCausalMM._StageTransitionLogitsProcessor`).
#[derive(Debug, Clone)]
pub struct StageTransitionProcessor {
    transitions: HashMap<u32, Vec<u32>>,
    pending: VecDeque<u32>,
    completed: HashSet<u32>,
}

impl StageTransitionProcessor {
    pub fn new(stage_transitions: Vec<(u32, Vec<u32>)>) -> Self {
        let transitions = stage_transitions.into_iter().collect();
        Self {
            transitions,
            pending: VecDeque::new(),
            completed: HashSet::new(),
        }
    }

    /// Mutate FP32 `scores` in-place based on `last_token`.
    pub fn apply(&mut self, last_token: u32, scores: &mut [f32]) {
        if self.pending.front().copied() == Some(last_token) {
            self.pending.pop_front();
        }
        if let Some(&forced) = self.pending.front() {
            scores.fill(f32::NEG_INFINITY);
            if (forced as usize) < scores.len() {
                scores[forced as usize] = 0.0;
            }
            return;
        }
        if !self.completed.contains(&last_token)
            && let Some(next_tokens) = self.transitions.get(&last_token)
        {
            self.completed.insert(last_token);
            if !next_tokens.is_empty() {
                self.pending.extend(next_tokens.iter().copied());
                let forced = self.pending[0];
                scores.fill(f32::NEG_INFINITY);
                if (forced as usize) < scores.len() {
                    scores[forced as usize] = 0.0;
                }
            }
        }
    }
}

/// Conditional vocabulary slicer + optional greedy argmax (exact port of
/// `HunyuanImage3ForCausalMM._ConditionalSliceVocabLogitsProcessor`).
#[derive(Debug, Clone)]
pub struct ConditionalSliceVocabProcessor {
    pub trigger_tokens: HashSet<u32>,
    pub allowed_tokens: Vec<u32>,
    pub force_greedy: bool,
}

impl ConditionalSliceVocabProcessor {
    pub fn new(trigger_tokens: Vec<u32>, allowed_tokens: Vec<u32>, force_greedy: bool) -> Self {
        Self {
            trigger_tokens: trigger_tokens.into_iter().collect(),
            allowed_tokens,
            force_greedy,
        }
    }

    pub fn apply(&self, last_token: u32, scores: &mut [f32]) {
        if !self.trigger_tokens.contains(&last_token) {
            return;
        }
        let mut best_id = None;
        let mut best_val = f32::NEG_INFINITY;
        let mut kept: Vec<(usize, f32)> = Vec::with_capacity(self.allowed_tokens.len());
        for &tok in &self.allowed_tokens {
            let idx = tok as usize;
            if idx < scores.len() {
                let v = scores[idx];
                kept.push((idx, v));
                if best_id.is_none() || v > best_val {
                    best_val = v;
                    best_id = Some(idx);
                }
            }
        }
        scores.fill(f32::NEG_INFINITY);
        if self.force_greedy {
            if let Some(id) = best_id {
                scores[id] = 0.0;
            }
        } else {
            for (idx, v) in kept {
                scores[idx] = v;
            }
        }
    }
}

/// Deterministic SplitMix64 PRNG for seeded Box-Muller Gaussian latents and multinomial token draws.
#[derive(Debug, Clone)]
pub struct SeededRng {
    state: u64,
}

impl SeededRng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `(0, 1)`.
    pub fn next_f64(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        u.clamp(1e-12, 1.0 - 1e-12)
    }

    /// Standard normal `N(0, 1)` vector via Box-Muller transform.
    pub fn randn_f32(&mut self, len: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            let u1 = self.next_f64();
            let u2 = self.next_f64();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f64::consts::PI * u2;
            out.push((r * theta.cos()) as f32);
            if out.len() < len {
                out.push((r * theta.sin()) as f32);
            }
        }
        out
    }
}

/// Apply `Temperature(temp)` -> `TopK(top_k)` -> `TopP(top_p)` -> softmax -> seeded multinomial draw.
pub fn sample_next_token(
    scores: &mut [f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut SeededRng,
) -> u32 {
    let vocab = scores.len();
    if vocab == 0 {
        return 0;
    }

    // 1. Temperature scaling.
    if temperature > 0.0 && (temperature - 1.0).abs() > 1e-6 {
        let inv_t = 1.0 / temperature;
        for s in scores.iter_mut() {
            if s.is_finite() {
                *s *= inv_t;
            }
        }
    }

    // Collect finite candidates.
    let mut cands: Vec<(usize, f32)> = scores
        .iter()
        .enumerate()
        .filter(|&(_, &v)| v.is_finite())
        .map(|(i, &v)| (i, v))
        .collect();
    if cands.is_empty() {
        return 0;
    }
    cands.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });

    // 2. Top-K filter (keep at least 1).
    let k = top_k.max(1).min(cands.len());
    cands.truncate(k);

    // 3. Softmax over surviving top-K candidates.
    let max_v = cands[0].1;
    let mut probs: Vec<(usize, f64)> = Vec::with_capacity(cands.len());
    let mut sum = 0.0f64;
    for &(idx, v) in &cands {
        let p = f64::from(v - max_v).exp();
        probs.push((idx, p));
        sum += p;
    }
    let inv_sum = if sum > 0.0 { 1.0 / sum } else { 1.0 };
    for (_, p) in &mut probs {
        *p *= inv_sum;
    }

    // 4. Top-P nucleus filter (keep at least 1 token, including the boundary token that crosses top_p).
    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f64;
        let mut keep = probs.len();
        for (i, &(_, p)) in probs.iter().enumerate() {
            cum += p;
            if cum >= f64::from(top_p) {
                keep = (i + 1).max(1);
                break;
            }
        }
        probs.truncate(keep);
    }

    // 5. Renormalize and draw from multinomial.
    let total: f64 = probs.iter().map(|&(_, p)| p).sum();
    let u = rng.next_f64() * total;
    let mut acc = 0.0f64;
    for &(idx, p) in &probs {
        acc += p;
        if acc >= u {
            return idx as u32;
        }
    }
    probs.last().map_or(0, |&(idx, _)| idx as u32)
}

/// Pre-encoded conditioning reference image (VAE latent + SigLIP2 projected embeddings).
pub struct EncodedReferenceImage {
    pub vae_latent: Tensor,       // [1, latent_channels, vae_h, vae_w] BF16
    pub vae_token_h: usize,
    pub vae_token_w: usize,
    pub vae_ratio_idx: usize,
    pub vit_embeds: Tensor,       // [1, max_num_patches, hidden_size] BF16
    pub vit_token_h: usize,
    pub vit_token_w: usize,
    pub vit_max_patches: usize,
}

/// Assembled multimodal sequence metadata ready for embedding scatter, 2D RoPE, and hybrid attention.
#[derive(Debug, Clone)]
pub struct BuiltSequence {
    /// Conditional token IDs (`[S]`).
    pub cond_tokens: Vec<u32>,
    /// Optional unconditional token IDs (`[S]`) for Base Instruct CFG (`batch = 2`).
    pub uncond_tokens: Option<Vec<u32>>,
    /// Reference VAE image slices (`(range, (h, w))`).
    pub cond_vae_slices: Vec<(Range<usize>, (usize, usize))>,
    /// Reference ViT image slices (`(range, (h, w))`).
    pub cond_vit_slices: Vec<(Range<usize>, (usize, usize))>,
    /// Reference `<timestep>` indices (always `t = 0.0`).
    pub cond_timestep_indices: Vec<usize>,
    /// Generated image slice (`(range, (h, w))`) when in `paint` mode.
    pub gen_image_slice: Option<(Range<usize>, (usize, usize))>,
    /// Generated image `<timestep>` index.
    pub gen_timestep_index: Option<usize>,
    /// Generated image `<guidance>` index (Distil).
    pub guidance_index: Option<usize>,
    /// Generated image `<timestep_r>` index (MeanFlow Distil).
    pub gen_timestep_r_index: Option<usize>,
    /// All 2D RoPE image slices in sequence order.
    pub rope_slices: Vec<RopeImageSlice>,
    /// Hybrid attention segments partitioning `0..cond_tokens.len()`.
    pub attn_segments: Vec<AttnSegment>,
}

/// Build the token sequence + slice indices matching `HunyuanImage3TokenizerFast.apply_chat_template`.
#[allow(clippy::too_many_arguments)]
pub fn build_multimodal_sequence(
    tokenizer: &Tokenizer,
    sp: &HunyuanSpecialTokens,
    cfg: &HunyuanImage3Config,
    system_prompt: Option<&str>,
    prompt: &str,
    refs: &[EncodedReferenceImage],
    cot_text: Option<&str>,
    mode: SequenceMode,
    include_uncond: bool,
) -> Result<BuiltSequence> {
    let mut cond = Vec::with_capacity(512);
    let mut uncond = Vec::with_capacity(512);
    let mut cond_vae_slices = Vec::new();
    let mut cond_vit_slices = Vec::new();
    let mut cond_timestep_indices = Vec::new();
    let mut gen_image_slice = None;
    let mut gen_timestep_index = None;
    let mut guidance_index = None;
    let mut gen_timestep_r_index = None;
    let mut rope_slices = Vec::new();
    let mut full_attn_slices = Vec::new();

    let push_fixed = |toks: &[u32], cond: &mut Vec<u32>, uncond: &mut Vec<u32>| {
        cond.extend_from_slice(toks);
        uncond.extend_from_slice(toks);
    };
    let push_text = |text: &str, droppable: bool, cond: &mut Vec<u32>, uncond: &mut Vec<u32>| {
        if text.is_empty() {
            return;
        }
        let ids = tokenizer.encode(text);
        cond.extend_from_slice(&ids);
        if droppable {
            uncond.resize(uncond.len() + ids.len(), sp.cfg_id);
        } else {
            uncond.extend_from_slice(&ids);
        }
    };

    // BOS
    push_fixed(&[sp.bos_id], &mut cond, &mut uncond);

    // 1. System prompt (never dropped in uncond).
    if let Some(sys) = system_prompt
        && !sys.is_empty()
    {
        push_text(sys, false, &mut cond, &mut uncond);
        push_text("\n\n", false, &mut cond, &mut uncond);
    }

    // 2. User section: "User: " + [cond_joint_image...] + prompt + "\n\n"
    push_text("User: ", false, &mut cond, &mut uncond);
    for r in refs {
        let ratio_id = sp
            .ratio_token_ids
            .get(r.vae_ratio_idx)
            .copied()
            .unwrap_or(sp.ratio_token_ids[0]);
        push_fixed(&[sp.boi_id, sp.base_size_id, ratio_id], &mut cond, &mut uncond);
        let ts_idx = cond.len();
        cond_timestep_indices.push(ts_idx);
        push_fixed(&[sp.timestep_id], &mut cond, &mut uncond);

        let vae_len = r.vae_token_h * r.vae_token_w;
        let vae_start = cond.len();
        cond.resize(vae_start + vae_len, sp.img_id);
        uncond.resize(vae_start + vae_len, sp.img_id);
        let vae_range = vae_start..vae_start + vae_len;
        cond_vae_slices.push((vae_range.clone(), (r.vae_token_h, r.vae_token_w)));
        rope_slices.push(RopeImageSlice {
            range: vae_range.clone(),
            grid_hw: (r.vae_token_h, r.vae_token_w),
        });
        full_attn_slices.push(vae_range);

        push_fixed(&[sp.joint_img_sep_id], &mut cond, &mut uncond);

        let vit_len = r.vit_max_patches;
        let vit_start = cond.len();
        cond.resize(vit_start + vit_len, sp.img_id);
        uncond.resize(vit_start + vit_len, sp.img_id);
        let vit_range = vit_start..vit_start + vit_len;
        cond_vit_slices.push((vit_range.clone(), (r.vit_token_h, r.vit_token_w)));
        rope_slices.push(RopeImageSlice {
            range: vit_range.clone(),
            grid_hw: (r.vit_token_h, r.vit_token_w),
        });
        full_attn_slices.push(vit_range);

        push_fixed(&[sp.eoi_id], &mut cond, &mut uncond);
    }
    push_text(prompt, true, &mut cond, &mut uncond);
    push_text("\n\n", false, &mut cond, &mut uncond);

    // 3. Assistant section.
    match mode {
        SequenceMode::Think => {
            push_text("Assistant: ", false, &mut cond, &mut uncond);
            push_fixed(&[sp.think_id], &mut cond, &mut uncond);
        }
        SequenceMode::PickSize => {
            push_text("Assistant: ", false, &mut cond, &mut uncond);
            push_fixed(&[sp.answer_id, sp.boi_id, sp.base_size_id], &mut cond, &mut uncond);
        }
        SequenceMode::Paint {
            gen_h,
            gen_w,
            ratio_idx,
        } => {
            push_text("Assistant: ", false, &mut cond, &mut uncond);
            if let Some(cot) = cot_text
                && !cot.is_empty()
            {
                emit_cot_tokens(tokenizer, sp, cot, &mut cond, &mut uncond);
            }
            push_fixed(&[sp.answer_id, sp.boi_id, sp.base_size_id], &mut cond, &mut uncond);
            let ratio_id = sp
                .ratio_token_ids
                .get(ratio_idx)
                .copied()
                .unwrap_or(sp.ratio_token_ids[0]);
            push_fixed(&[ratio_id], &mut cond, &mut uncond);

            gen_timestep_index = Some(cond.len());
            push_fixed(&[sp.timestep_id], &mut cond, &mut uncond);

            if cfg.cfg_distilled {
                guidance_index = Some(cond.len());
                push_fixed(&[sp.guidance_id], &mut cond, &mut uncond);
            }
            if cfg.use_meanflow {
                gen_timestep_r_index = Some(cond.len());
                push_fixed(&[sp.timestep_r_id], &mut cond, &mut uncond);
            }

            let gen_len = gen_h * gen_w;
            let gen_start = cond.len();
            cond.resize(gen_start + gen_len, sp.img_id);
            uncond.resize(gen_start + gen_len, sp.img_id);
            let gen_range = gen_start..gen_start + gen_len;
            gen_image_slice = Some((gen_range.clone(), (gen_h, gen_w)));
            rope_slices.push(RopeImageSlice {
                range: gen_range.clone(),
                grid_hw: (gen_h, gen_w),
            });
            full_attn_slices.push(gen_range);

            push_fixed(&[sp.eoi_id, sp.end_of_answer_id], &mut cond, &mut uncond);
            push_text("\n\n", false, &mut cond, &mut uncond);
        }
    }

    let attn_segments = build_attn_segments(cond.len(), &full_attn_slices);
    Ok(BuiltSequence {
        cond_tokens: cond,
        uncond_tokens: include_uncond.then_some(uncond),
        cond_vae_slices,
        cond_vit_slices,
        cond_timestep_indices,
        gen_image_slice,
        gen_timestep_index,
        guidance_index,
        gen_timestep_r_index,
        rope_slices,
        attn_segments,
    })
}

fn emit_cot_tokens(
    tokenizer: &Tokenizer,
    sp: &HunyuanSpecialTokens,
    cot: &str,
    cond: &mut Vec<u32>,
    uncond: &mut Vec<u32>,
) {
    let mut rest = cot;
    if let Some((before, after_open)) = rest.split_once("<think>")
        && let Some((body, after_close)) = after_open.split_once("</think>")
    {
        if !before.is_empty() {
            let ids = tokenizer.encode(before);
            cond.extend_from_slice(&ids);
            uncond.resize(uncond.len() + ids.len(), sp.cfg_id);
        }
        cond.push(sp.think_id);
        uncond.push(sp.think_id);
        let body_ids = tokenizer.encode(body);
        cond.extend_from_slice(&body_ids);
        uncond.resize(uncond.len() + body_ids.len(), sp.cfg_id);
        cond.push(sp.end_of_think_id);
        uncond.push(sp.end_of_think_id);
        rest = after_close;
    }
    if let Some((before, after_open)) = rest.split_once("<recaption>")
        && let Some((body, after_close)) = after_open.split_once("</recaption>")
    {
        if !before.is_empty() {
            let ids = tokenizer.encode(before);
            cond.extend_from_slice(&ids);
            uncond.resize(uncond.len() + ids.len(), sp.cfg_id);
        }
        cond.push(sp.recaption_id);
        uncond.push(sp.recaption_id);
        let body_ids = tokenizer.encode(body);
        cond.extend_from_slice(&body_ids);
        uncond.resize(uncond.len() + body_ids.len(), sp.cfg_id);
        cond.push(sp.end_of_recaption_id);
        uncond.push(sp.end_of_recaption_id);
        rest = after_close;
    }
    if !rest.is_empty() {
        let ids = tokenizer.encode(rest);
        cond.extend_from_slice(&ids);
        uncond.resize(uncond.len() + ids.len(), sp.cfg_id);
    }
}

/// Mode for [`build_multimodal_sequence`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SequenceMode {
    Think,
    PickSize,
    Paint {
        gen_h: usize,
        gen_w: usize,
        ratio_idx: usize,
    },
}

/// High-level request options for [`HunyuanImage3Pipeline::generate_image`].
#[derive(Debug, Clone)]
pub struct HunyuanGenerateOptions {
    pub prompt: String,
    pub pictures: Vec<HunyuanPictureInput>,
    pub target_size: Option<(usize, usize)>,
    /// Optional target output area in binary megapixels (`0.25..=4.0`).
    /// When `None` or `<= 1.25`, runs the native 1 MP single-pass path unchanged.
    /// When `> 1.25`, runs Pass-1 1 MP generation followed by Pass-2 hires refinement
    /// (Full-Frame with anchored 2D NTK-by-parts RoPE at `<= 2.25 MP`, or `2×2` Tiled
    /// MultiDiffusion with prefix KV-cache reuse at `> 2.25 MP`).
    pub target_megapixels: Option<f64>,
    pub steps: usize,
    pub guidance: f32,
    pub seed: u64,
    pub prompt_upsampling: bool,
    pub max_new_tokens: usize,
}

/// One raw RGB reference picture (`u8` HWC) with optional mention name (`<Name>` -> `图1..图3`).
#[derive(Debug, Clone)]
pub struct HunyuanPictureInput {
    pub name: String,
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

/// Output of [`HunyuanImage3Pipeline::generate_image`].
#[derive(Debug, Clone)]
pub struct HunyuanGenerateOutput {
    pub rgb: Vec<u8>,
    pub width: usize,
    pub height: usize,
    pub seed: u64,
    pub caption: String,
    pub cot: Option<String>,
    pub think_routing: RoutingStats,
    pub denoise_routing: RoutingStats,
}

/// Copy a scratch or strided tensor into an engine-backed persistent buffer that survives
/// [`StepCtx::scope`] exits and [`StepCtx::begin_step`] resets.
fn persist_tensor(ctx: &StepCtx, src: &Tensor) -> Result<Tensor> {
    let mut dst = ctx.alloc_persistent(src.dim_vec(), src.dtype())?;
    copy_into(ctx, src, &mut dst)?;
    Ok(dst)
}

/// Initial latent noise PRNG source for Hunyuan-Image-3 (`cr-402` / `cr-420`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HunyuanNoiseSource {
    /// Existing SplitMix64 + Box-Muller [`SeededRng`] (default, preserving exact legacy parity).
    #[default]
    SplitMix64Legacy,
    /// Exact PyTorch CPU `MT19937` + ATen Box-Muller (`Noise::torch_cpu`, `--parity` mode).
    TorchCpu,
}

/// Optional parity-oracle tap snapshots captured during [`HunyuanImage3Pipeline::paint_with_hires_taps`].
#[derive(Debug, Clone, Default)]
pub struct HunyuanParityTaps {
    pub v_step0: Option<(Vec<usize>, Vec<f32>)>,
    pub latent_final: Option<(Vec<usize>, Vec<f32>)>,
}

/// Complete `Hunyuan-Image-3` pure-Rust Strassen pipeline holding:
/// - `transformer`: pinned `decoder_dense` + `ExpertBank` (2,048 per-expert regions) + stage-scoped `wte`/`lm_head`
/// - `image_heads`: stage-scoped `UNetDown`/`UNetUp`/`TimestepEmbedder`s
/// - `vision`: stage-scoped `SigLIP2-SO400M-NaFlex` + `LightProjector` (pinned ONLY when refs present)
/// - `vae_encoder`: stage-scoped `vae.encoder.*` (pinned ONLY when refs present)
/// - `vae_decoder`: stage-scoped `vae.decoder.*` (pinned ONLY after denoising completes)
pub struct HunyuanImage3Pipeline {
    pub config: HunyuanImage3Config,
    pub resolution_group: ResolutionGroup,
    pub transformer: HunyuanImage3Transformer,
    pub image_heads: HunyuanImageHeads,
    pub vision: Siglip2VisionTower,
    pub vae_encoder: HunyuanVaeEncoder,
    pub vae_decoder: HunyuanVaeDecoder,
    pub tokenizer: Option<Tokenizer>,
    pub special_tokens: Option<HunyuanSpecialTokens>,
    loras: Option<Arc<LoraSet>>,
    yield_gate: Option<Arc<StepYieldGate>>,
    noise_source: HunyuanNoiseSource,
    variant_name: String,
    engine: Option<Arc<Engine>>,
}

impl HunyuanImage3Pipeline {
    pub fn variant(&self) -> &str {
        &self.variant_name
    }

    /// Load every module of `Hunyuan-Image-3` from `wl` (works for `manifest`, `synthetic`,
    /// `from_host_bytes_map`, and live CUDA `from_checkpoint_live`!).
    pub fn load(wl: &WeightLoader, cfg: &HunyuanImage3Config) -> Result<Self> {
        cfg.validate()?;
        let transformer = HunyuanImage3Transformer::load(wl, cfg)?;
        let image_heads = HunyuanImageHeads::load(wl, cfg)?;
        let vision = Siglip2VisionTower::load(wl, &cfg.vit, &cfg.vit_aligner)?;
        let vae_encoder = HunyuanVaeEncoder::load(wl, &cfg.vae)?;
        let vae_decoder = HunyuanVaeDecoder::load(wl, &cfg.vae)?;
        let resolution_group = cfg.resolution_group();
        let variant_name = cfg.variant_name();
        Ok(Self {
            config: cfg.clone(),
            resolution_group,
            transformer,
            image_heads,
            vision,
            vae_encoder,
            vae_decoder,
            tokenizer: None,
            special_tokens: None,
            loras: None,
            yield_gate: None,
            noise_source: HunyuanNoiseSource::SplitMix64Legacy,
            variant_name,
            engine: None,
        })
    }

    /// Dry-run manifest helper used by [`crate::config::HunyuanImage3Model::full_manifest`].
    pub(crate) fn load_manifest_only(wl: &WeightLoader, cfg: &HunyuanImage3Config) -> Result<()> {
        let _ = Self::load(wl, cfg)?;
        Ok(())
    }

    /// Attach a pure-Rust [`Tokenizer`] (parsed from checkpoint `tokenizer.json`).
    pub fn with_tokenizer(mut self, tokenizer: Tokenizer) -> Result<Self> {
        let sp = HunyuanSpecialTokens::from_tokenizer(
            &tokenizer,
            self.config.image_base_size,
            self.resolution_group.len(),
        )?;
        self.special_tokens = Some(sp);
        self.tokenizer = Some(tokenizer);
        Ok(self)
    }

    /// Bind an [`Engine`] for [`Pipeline::generate`] invocations.
    pub fn with_engine(mut self, engine: Arc<Engine>) -> Self {
        self.engine = Some(engine);
        self
    }

    /// Attach a runtime [`LoraSet`] targeting `model.layers.*.self_attn.{qkv_proj,o_proj}`.
    pub fn with_loras(mut self, loras: Arc<LoraSet>) -> Self {
        self.loras = Some(loras);
        self
    }

    /// Hot-swap (or clear) the runtime [`LoraSet`] without reloading base model weights.
    pub fn set_loras(&mut self, loras: Option<Arc<LoraSet>>) {
        self.loras = loras;
    }

    /// Borrow the currently attached runtime [`LoraSet`], if any.
    pub fn loras(&self) -> Option<&Arc<LoraSet>> {
        self.loras.as_ref()
    }

    /// Attach a cooperative Tier 2 [`StepYieldGate`] (`xs-262`) checked lock-free between denoise
    /// and autoregressive think steps so an interactive request can pause and reclaim 80B MoE
    /// Strassen VMM weight slabs without losing latent or KV-cache progress.
    pub fn with_yield_gate(mut self, gate: Arc<StepYieldGate>) -> Self {
        self.yield_gate = Some(gate);
        self
    }

    /// Replace or clear the attached [`StepYieldGate`] on this pipeline.
    pub fn set_yield_gate(&mut self, gate: Option<Arc<StepYieldGate>>) {
        self.yield_gate = gate;
    }

    /// Return the pipeline-level [`StepYieldGate`], if attached.
    pub fn yield_gate(&self) -> Option<&Arc<StepYieldGate>> {
        self.yield_gate.as_ref()
    }

    /// Select the initial latent noise PRNG (`SplitMix64Legacy` default vs `TorchCpu` parity).
    pub fn set_noise_source(&mut self, source: HunyuanNoiseSource) {
        self.noise_source = source;
    }

    fn sample_latent_noise(&self, seed: u64, len: usize) -> Vec<f32> {
        match self.noise_source {
            HunyuanNoiseSource::SplitMix64Legacy => SeededRng::new(seed).randn_f32(len),
            HunyuanNoiseSource::TorchCpu => Noise::torch_cpu(seed).randn_f32(len),
        }
    }

    /// Cooperative Tier 2 step-boundary yield point (`xs-262`). Every `HunyuanImage3Transformer`
    /// `PinnedModule` and `ExpertBank` per-expert region is unpinned between steps, so
    /// `sync_compute` + `reclaim_own_vmm_weights` reclaims all unpinned MoE weight slabs cleanly
    /// while leaving persistent latents and KV cache intact.
    #[inline]
    fn maybe_yield_at_step(&self, ctx: &StepCtx, step_idx: usize) -> Result<()> {
        if let Some(ref gate) = self.yield_gate {
            let engine = ctx.engine();
            gate.maybe_yield_at_step_boundary(
                step_idx,
                Some(ctx.cancel_token().as_ref()),
                || {
                    engine.sync_compute()?;
                    Ok(engine.reclaim_own_vmm_weights() as u64)
                },
                || Ok(()),
            )?;
        }
        Ok(())
    }

    fn require_tokenizer(&self) -> Result<(&Tokenizer, &HunyuanSpecialTokens)> {
        match (&self.tokenizer, &self.special_tokens) {
            (Some(t), Some(sp)) => Ok((t, sp)),
            _ => Err(Error::Config(
                "HunyuanImage3Pipeline requires a loaded Tokenizer (`with_tokenizer`)".into(),
            )),
        }
    }

    /// Encode all reference pictures (`0..=3`) using stage-scoped `vae_encoder` + `vision` tower.
    /// Both `PinnedModule`s are immediately unpinned once this call returns!
    pub fn encode_references(
        &self,
        ctx: &StepCtx,
        pictures: &[HunyuanPictureInput],
        seed: u64,
    ) -> Result<Vec<EncodedReferenceImage>> {
        if pictures.len() > HUNYUAN_MAX_PICTURES {
            return Err(Error::Config(format!(
                "Hunyuan-Image-3 supports at most {HUNYUAN_MAX_PICTURES} pictures (got {})",
                pictures.len()
            )));
        }
        if pictures.is_empty() {
            return Ok(Vec::new());
        }
        let mut rng = SeededRng::new(seed);
        let mut encoded = Vec::with_capacity(pictures.len());
        let (down_h, down_w) = self.config.vae_downsample_factor;

        for pic in pictures {
            // 1. VAE resize (`infer_align_image_size = true` -> direct resize to nearest ResolutionGroup size).
            let (target_w, target_h) = self
                .resolution_group
                .get_target_size(pic.width, pic.height);
            let (_, vae_ratio_idx) = self
                .resolution_group
                .get_base_size_and_ratio_index(target_w, target_h);

            let mut chw = vec![0.0f32; 3 * pic.height * pic.width];
            let hw = pic.height * pic.width;
            for y in 0..pic.height {
                for x in 0..pic.width {
                    let i = (y * pic.width + x) * 3;
                    let p = y * pic.width + x;
                    chw[p] = (f32::from(pic.rgb[i]) / 255.0 - 0.5) / 0.5;
                    chw[hw + p] = (f32::from(pic.rgb[i + 1]) / 255.0 - 0.5) / 0.5;
                    chw[2 * hw + p] = (f32::from(pic.rgb[i + 2]) / 255.0 - 0.5) / 0.5;
                }
            }
            let resized = resize_chw_bilinear_antialias(
                &chw,
                3,
                pic.height,
                pic.width,
                target_h,
                target_w,
            );
            let lat_h = target_h / down_h;
            let lat_w = target_w / down_w;
            let (vae_latent, vit_embeds, prep_token_h, prep_token_w, prep_max_patches) =
                ctx.scope(|s| {
                    let vae_in = s.from_host_f32_as_bf16(&resized, [1, 3, target_h, target_w])?;
                    let lat_noise_vals =
                        rng.randn_f32(self.config.vae.latent_channels * lat_h * lat_w);
                    let lat_noise = s.from_host_f32_as_bf16(
                        &lat_noise_vals,
                        [1, self.config.vae.latent_channels, 1, lat_h, lat_w],
                    )?;
                    let vae_lat_scratch = self.vae_encoder.encode(s, &vae_in, Some(&lat_noise))?;
                    let vae_latent = persist_tensor(s, &vae_lat_scratch)?;

                    // 2. SigLIP2-NaFlex + LightProjector.
                    let prep: Siglip2PreprocessedImage =
                        preprocess_siglip2_image(&pic.rgb, pic.width, pic.height, &self.config.vit)?;
                    let vit_scratch = self.vision.encode_image(s, &prep)?;
                    let vit_embeds = persist_tensor(s, &vit_scratch)?;
                    Ok((
                        vae_latent,
                        vit_embeds,
                        prep.token_height,
                        prep.token_width,
                        prep.max_num_patches,
                    ))
                })?;

            encoded.push(EncodedReferenceImage {
                vae_latent,
                vae_token_h: lat_h / self.config.patch_size,
                vae_token_w: lat_w / self.config.patch_size,
                vae_ratio_idx,
                vit_embeds,
                vit_token_h: prep_token_h,
                vit_token_w: prep_token_w,
                vit_max_patches: prep_max_patches,
            });
        }
        Ok(encoded)
    }

    /// Scatter reference VAE/ViT image embeddings & `t=0` conditioning timesteps into `hidden`
    /// (`[B, S, D]`).
    fn inject_reference_tokens(
        &self,
        ctx: &StepCtx,
        hidden: &mut Tensor,
        seq: &BuiltSequence,
        refs: &[EncodedReferenceImage],
    ) -> Result<()> {
        if refs.is_empty() {
            return Ok(());
        }
        let (b, s, d) = (hidden.dim(0)?, hidden.dim(1)?, hidden.dim(2)?);
        self.image_heads.module.with_pinned(ctx, |heads| {
            let zero_ts = vec![0.0f32; refs.len()];
            let cond_t_emb_patch = heads.time_embed.forward_scalars(ctx, &zero_ts)?;
            let cond_t_emb_tok = heads.timestep_emb.forward_scalars(ctx, &zero_ts)?;

            let mut vae_seqs = Vec::with_capacity(refs.len());
            for (idx, r) in refs.iter().enumerate() {
                let t_i = cond_t_emb_patch.narrow(0, idx, 1)?;
                let (v_seq, _, _) = heads.patch_embed.forward(ctx, &r.vae_latent, &t_i)?;
                vae_seqs.push(v_seq.view([r.vae_token_h * r.vae_token_w, d])?);
            }

            for bi in 0..b {
                let mut row = hidden.narrow(0, bi, 1)?.view([s, d])?;
                for (idx, r) in refs.iter().enumerate() {
                    let vae_range = &seq.cond_vae_slices[idx].0;
                    let vae_indices: Vec<usize> = vae_range.clone().collect();
                    scatter_rows_in_place(ctx, &mut row, &vae_indices, &vae_seqs[idx])?;

                    let vit_range = &seq.cond_vit_slices[idx].0;
                    let vit_indices: Vec<usize> = vit_range.clone().collect();
                    let vit_2d = r.vit_embeds.view([r.vit_max_patches, d])?;
                    scatter_rows_in_place(ctx, &mut row, &vit_indices, &vit_2d)?;

                    let ts_pos = seq.cond_timestep_indices[idx];
                    let ts_row = cond_t_emb_tok.narrow(0, idx, 1)?;
                    scatter_rows_in_place(ctx, &mut row, &[ts_pos], &ts_row)?;
                }
            }
            Ok(())
        })
    }

    /// Stage 1: Autoregressive think-then-recaption (`bot_task = "think_recaption"`), optionally
    /// predicting the output aspect-ratio index when `pick_size == true`.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn think(
        &self,
        ctx: &StepCtx,
        prompt: &str,
        refs: &[EncodedReferenceImage],
        seed: u64,
        pick_size: bool,
        max_new_tokens: usize,
        on_token: impl FnMut(usize),
    ) -> Result<(String, Option<(usize, usize)>, RoutingStats)> {
        self.think_with_sampling(
            ctx,
            prompt,
            refs,
            seed,
            pick_size,
            max_new_tokens,
            true,
            HUNYUAN_THINK_TEMPERATURE,
            HUNYUAN_THINK_TOP_K,
            HUNYUAN_THINK_TOP_P,
            on_token,
        )
    }

    /// Stage 1 with explicit `(thinking, temperature, top_k, top_p)` sampling parameters.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn think_with_sampling(
        &self,
        ctx: &StepCtx,
        prompt: &str,
        refs: &[EncodedReferenceImage],
        seed: u64,
        pick_size: bool,
        max_new_tokens: usize,
        thinking: bool,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        mut on_token: impl FnMut(usize),
    ) -> Result<(String, Option<(usize, usize)>, RoutingStats)> {
        let (tokenizer, sp) = self.require_tokenizer()?;
        let mut seq = build_multimodal_sequence(
            tokenizer,
            sp,
            &self.config,
            Some(UNIFIED_SYSTEM_PROMPT_EN.trim()),
            prompt,
            refs,
            None,
            SequenceMode::Think,
            false,
        )?;
        if !thinking
            && let Some(last) = seq.cond_tokens.last_mut()
            && *last == sp.think_id
        {
            *last = sp.recaption_id;
        }

        let prompt_len = seq.cond_tokens.len();
        let max_len = prompt_len + max_new_tokens + 8;
        let rope_full = build_2d_rope_table(
            ctx,
            max_len,
            self.config.attention_head_dim,
            self.config.rope_theta,
            &seq.rope_slices,
        )?;

        let mut kv_cache = HunyuanKvCache::allocate(
            ctx,
            self.config.num_hidden_layers,
            1,
            max_len,
            self.config.num_key_value_heads,
            self.config.attention_head_dim,
            DType::Bf16,
        )?;

        // Stage transitions: `</think>` -> `<recaption>`, and if `pick_size`:
        // `</recaption>` -> `[<answer>, <boi>, <img_size_{base_size}>]`.
        let mut transitions = vec![(sp.end_of_think_id, vec![sp.recaption_id])];
        let mut stop_tokens: HashSet<u32> = HashSet::new();
        let ratio_slicer = if pick_size {
            transitions.push((
                sp.end_of_recaption_id,
                vec![sp.answer_id, sp.boi_id, sp.base_size_id],
            ));
            for &rid in &sp.ratio_token_ids {
                stop_tokens.insert(rid);
            }
            Some(ConditionalSliceVocabProcessor::new(
                vec![sp.base_size_id],
                sp.ratio_token_ids.clone(),
                true,
            ))
        } else {
            stop_tokens.insert(sp.end_of_recaption_id);
            None
        };
        let mut stage_proc = StageTransitionProcessor::new(transitions);
        let mut rng = SeededRng::new(seed);
        let mut stats = RoutingStats::default();

        // Prefill pass (scoped so all prefill scratch is reclaimed before decode loop).
        let mut scores = ctx.scope(|s| {
            let mut hidden = self.transformer.embed_tokens(s, &[&seq.cond_tokens])?;
            self.inject_reference_tokens(s, &mut hidden, &seq, refs)?;
            let rope_prefill = rope_full.slice(0..prompt_len)?;
            let out_h = self.transformer.forward_hidden(
                s,
                &hidden,
                &rope_prefill,
                Some(&mut kv_cache),
                0,
                &seq.attn_segments,
                Some(&mut stats),
            )?;
            self.transformer.project_last_logits(s, &out_h)
        })?;

        let mut generated: Vec<u32> = Vec::with_capacity(max_new_tokens.min(256));
        let mut last_token = *seq.cond_tokens.last().unwrap_or(&sp.think_id);
        let _yield_loop_guard = self.yield_gate.as_ref().map(|g| g.enter_loop());

        for step in 0..max_new_tokens {
            ctx.check_cancelled()?;
            if let Some(ref slicer) = ratio_slicer {
                slicer.apply(last_token, &mut scores);
            }
            stage_proc.apply(last_token, &mut scores);
            let next_tok = sample_next_token(
                &mut scores,
                temperature,
                top_k,
                top_p,
                &mut rng,
            );
            generated.push(next_tok);
            last_token = next_tok;
            on_token(step);

            if stop_tokens.contains(&next_tok) {
                break;
            }
            if step + 1 >= max_new_tokens {
                break;
            }
            self.maybe_yield_at_step(ctx, step)?;

            let cur_pos = prompt_len + step;
            scores = ctx.scope(|s| {
                let tok_emb = self.transformer.embed_tokens(s, &[&[next_tok]])?;
                let rope_step = rope_full.slice(cur_pos..cur_pos + 1)?;
                let step_h = self.transformer.forward_hidden(
                    s,
                    &tok_emb,
                    &rope_step,
                    Some(&mut kv_cache),
                    cur_pos,
                    &[],
                    Some(&mut stats),
                )?;
                self.transformer.project_last_logits(s, &step_h)
            })?;
        }
        drop(_yield_loop_guard);

        // Extract `<think>...` up to `</recaption>` (inclusive).
        let cot_slice = if let Some(end_pos) = generated
            .iter()
            .position(|&id| id == sp.end_of_recaption_id)
        {
            &generated[..=end_pos]
        } else {
            &generated[..]
        };
        let cot_decoded = tokenizer.decode(cot_slice, false);
        let cot = if thinking {
            format!("<think>{cot_decoded}")
        } else {
            format!("<recaption>{cot_decoded}")
        };

        let picked_size = if pick_size {
            generated
                .last()
                .and_then(|&id| sp.ratio_index_of(id))
                .and_then(|idx| self.resolution_group.get(idx))
                .map(|r| (r.width, r.height))
        } else {
            None
        };

        Ok((cot, picked_size, stats))
    }

    /// Stage 2 (fallback when `prompt_upsampling == false` or `think` hit max tokens without a
    /// ratio token): one greedy step over the 37 ratio tokens (`bot_task = "img_ratio"`).
    pub fn pick_size(
        &self,
        ctx: &StepCtx,
        prompt: &str,
        refs: &[EncodedReferenceImage],
    ) -> Result<(usize, usize)> {
        let (tokenizer, sp) = self.require_tokenizer()?;
        let seq = build_multimodal_sequence(
            tokenizer,
            sp,
            &self.config,
            Some(UNIFIED_SYSTEM_PROMPT_EN.trim()),
            prompt,
            refs,
            None,
            SequenceMode::PickSize,
            false,
        )?;
        let prompt_len = seq.cond_tokens.len();
        let rope = build_2d_rope_table(
            ctx,
            prompt_len,
            self.config.attention_head_dim,
            self.config.rope_theta,
            &seq.rope_slices,
        )?;
        let scores = ctx.scope(|s| {
            let mut hidden = self.transformer.embed_tokens(s, &[&seq.cond_tokens])?;
            self.inject_reference_tokens(s, &mut hidden, &seq, refs)?;
            let out_h = self.transformer.forward_hidden(
                s,
                &hidden,
                &rope,
                None,
                0,
                &seq.attn_segments,
                None,
            )?;
            self.transformer.project_last_logits(s, &out_h)
        })?;

        let mut best_ratio_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, &tok_id) in sp.ratio_token_ids.iter().enumerate() {
            if let Some(&v) = scores.get(tok_id as usize)
                && v > best_val
            {
                best_val = v;
                best_ratio_idx = idx;
            }
        }
        let res = self
            .resolution_group
            .get(best_ratio_idx)
            .unwrap_or(self.resolution_group.data[0]);
        Ok((res.width, res.height))
    }

    /// Stage 3: Flow-matching denoising (`Distil`: 8-step MeanFlow CFG-free `batch=1`; `Base`:
    /// 50-step CFG `batch=2` sharing every streamed expert load!) + stage-scoped 3D VAE decode.
    #[allow(clippy::too_many_arguments)]
    pub fn paint(
        &self,
        ctx: &StepCtx,
        prompt: &str,
        refs: &[EncodedReferenceImage],
        cot: Option<&str>,
        size: (usize, usize),
        steps: usize,
        guidance: f32,
        seed: u64,
        on_step: impl FnMut(usize, usize, f64),
    ) -> Result<(Vec<u8>, usize, usize, RoutingStats)> {
        self.paint_with_hires(ctx, prompt, refs, cot, size, None, steps, guidance, seed, on_step)
    }

    /// Stage 3 (+ optional Stage 4 Pass-2 hires refinement when `target_megapixels > Some(1.25)`):
    /// - Pass 1 always generates at the native 1 MP `ResolutionGroup` size (preserving `think` /
    ///   `pick_size` auto-aspect).
    /// - When `target_megapixels` is `None` or `<= 1.25`, returns Pass-1 directly with zero extra
    ///   overhead.
    /// - When `target_megapixels > Some(1.25)`:
    ///   - Decodes Pass-1 latents at 1 MP, Lanczos-3 upscales RGB8 to `(hi_w, hi_h)` aligned to
    ///     16 px, and encodes deterministically via `vae_encoder.encode_tiled(..., None)` -> `z_0_up`.
    ///   - `<= 2.25 MP`: Pass-2 Full-Frame with anchored 2D NTK-by-parts RoPE + HiFlow-Lite.
    ///   - `> 2.25 MP`: Pass-2 `2×2` Tiled MultiDiffusion (`tile_lat=72, overlap_lat=16`) with
    ///     prefix KV-cache reuse + raised-cosine seam blending + HiFlow-Lite.
    ///   - Final decode via `vae_decoder.decode_tiled_to_host_f32`.
    #[allow(clippy::too_many_arguments)]
    pub fn paint_with_hires(
        &self,
        ctx: &StepCtx,
        prompt: &str,
        refs: &[EncodedReferenceImage],
        cot: Option<&str>,
        size: (usize, usize),
        target_megapixels: Option<f64>,
        steps: usize,
        guidance: f32,
        seed: u64,
        on_step: impl FnMut(usize, usize, f64),
    ) -> Result<(Vec<u8>, usize, usize, RoutingStats)> {
        self.paint_with_hires_taps(
            ctx,
            prompt,
            refs,
            cot,
            size,
            target_megapixels,
            steps,
            guidance,
            seed,
            None,
            on_step,
        )
    }

    /// Stage 3/4 paint entrypoint with optional [`HunyuanParityTaps`] recording (`cr-420`).
    #[allow(clippy::too_many_arguments)]
    pub fn paint_with_hires_taps(
        &self,
        ctx: &StepCtx,
        prompt: &str,
        refs: &[EncodedReferenceImage],
        cot: Option<&str>,
        size: (usize, usize),
        target_megapixels: Option<f64>,
        steps: usize,
        guidance: f32,
        seed: u64,
        mut parity_taps: Option<&mut HunyuanParityTaps>,
        mut on_step: impl FnMut(usize, usize, f64),
    ) -> Result<(Vec<u8>, usize, usize, RoutingStats)> {
        let (tokenizer, sp) = self.require_tokenizer()?;
        let clamped_mp = target_megapixels
            .filter(|mp| mp.is_finite())
            .map(|mp| mp.clamp(HUNYUAN_MIN_MEGAPIXELS, HUNYUAN_MAX_MEGAPIXELS));
        let run_hires = clamped_mp.is_some_and(|mp| mp > HUNYUAN_HIRES_THRESHOLD_MP);
        let pass2_steps = if run_hires {
            if self.config.use_meanflow {
                HUNYUAN_HIRES_DISTIL_STEPS
            } else {
                HUNYUAN_HIRES_INSTRUCT_STEPS
            }
        } else {
            0
        };

        let (target_w, target_h) = self.resolution_group.get_target_size(size.0, size.1);
        let (_, ratio_idx) = self
            .resolution_group
            .get_base_size_and_ratio_index(target_w, target_h);
        let (down_h, down_w) = self.config.vae_downsample_factor;
        let lat_h = target_h / down_h;
        let lat_w = target_w / down_w;
        let gen_h = lat_h / self.config.patch_size;
        let gen_w = lat_w / self.config.patch_size;
        let gen_len = gen_h * gen_w;
        let lat_c = self.config.vae.latent_channels;
        let d = self.config.hidden_size;

        let cfg_distilled = self.config.cfg_distilled;
        let cfg_factor = if cfg_distilled { 1usize } else { 2usize };

        let seq = build_multimodal_sequence(
            tokenizer,
            sp,
            &self.config,
            Some(UNIFIED_SYSTEM_PROMPT_EN.trim()),
            prompt,
            refs,
            cot,
            SequenceMode::Paint {
                gen_h,
                gen_w,
                ratio_idx,
            },
            !cfg_distilled,
        )?;

        let full_len = seq.cond_tokens.len();
        let gen_ts_idx = seq.gen_timestep_index.expect("paint has gen_timestep_index");
        let gen_range = seq
            .gen_image_slice
            .as_ref()
            .expect("paint has gen_image_slice")
            .0
            .clone();
        let num_special = gen_range.start - gen_ts_idx;
        let tail_len = num_special + gen_len;

        let rope_full = build_2d_rope_table(
            ctx,
            full_len,
            self.config.attention_head_dim,
            self.config.rope_theta,
            &seq.rope_slices,
        )?;
        let rope_tail = rope_full.slice(gen_ts_idx..gen_range.end)?;
        let tail_segments = vec![
            AttnSegment {
                start: 0,
                end: num_special,
                bidirectional: false,
            },
            AttnSegment {
                start: num_special,
                end: tail_len,
                bidirectional: true,
            },
        ];

        let mut kv_cache = HunyuanKvCache::allocate(
            ctx,
            self.config.num_hidden_layers,
            cfg_factor,
            full_len,
            self.config.num_key_value_heads,
            self.config.attention_head_dim,
            DType::Bf16,
        )?;

        // Initial Gaussian latents `[1, C, lat_h, lat_w]` in FP32 (matching PyTorch scheduler precision).
        let init_noise = self.sample_latent_noise(seed, lat_c * lat_h * lat_w);
        let mut latents_f32 = ctx.from_host_f32(&init_noise, [1, lat_c, lat_h, lat_w])?;

        // Build base prefix embeddings once and persist so `wte` + ref scratch is freed before step 0!
        let base_hidden = ctx.scope(|s| {
            let mut bh = if cfg_factor == 1 {
                self.transformer.embed_tokens(s, &[&seq.cond_tokens])?
            } else {
                let uncond = seq.uncond_tokens.as_deref().unwrap();
                self.transformer
                    .embed_tokens(s, &[&seq.cond_tokens, uncond])?
            };
            self.inject_reference_tokens(s, &mut bh, &seq, refs)?;
            persist_tensor(s, &bh)
        })?;

        let scheduler = FlowMatchDiscreteScheduler::new(steps, HUNYUAN_FLOW_SHIFT);
        let pass1_steps = scheduler.steps();
        let total_steps = pass1_steps + pass2_steps;
        let mut stats = RoutingStats::default();
        let _yield_loop_guard = self.yield_gate.as_ref().map(|g| g.enter_loop());

        for step_idx in 0..pass1_steps {
            ctx.check_cancelled()?;
            let step_t0 = Instant::now();
            ctx.scope(|s| {
                let t_val = scheduler.timestep(step_idx);
                let ts_batch = vec![t_val; cfg_factor];
                let ts_r_batch = self
                    .config
                    .use_meanflow
                    .then(|| vec![scheduler.timestep_r(step_idx); cfg_factor]);
                let guidance_batch = cfg_distilled.then(|| vec![1000.0 * guidance; cfg_factor]);

                let lat_bf16 = to_dtype(s, &latents_f32, DType::Bf16)?;
                let lat_in = if cfg_factor == 1 {
                    lat_bf16
                } else {
                    cat(s, &[&lat_bf16, &lat_bf16], 0)?
                };

                // Run image input heads (patch_embed + timestep/guidance/timestep_r).
                let (t_tok, g_tok, tr_tok, img_seq) =
                    self.image_heads.module.with_pinned(s, |heads| {
                        let t_patch = heads.time_embed.forward_scalars(s, &ts_batch)?;
                        let (img_seq, _, _) = heads.patch_embed.forward(s, &lat_in, &t_patch)?;
                        let t_tok = heads
                            .timestep_emb
                            .forward_scalars(s, &ts_batch)?
                            .view([cfg_factor, 1, d])?;
                        let g_tok = match (&heads.guidance_emb, &guidance_batch) {
                            (Some(ge), Some(gv)) => {
                                Some(ge.forward_scalars(s, gv)?.view([cfg_factor, 1, d])?)
                            }
                            _ => None,
                        };
                        let tr_tok = match (&heads.timestep_r_emb, &ts_r_batch) {
                            (Some(tre), Some(trv)) => {
                                Some(tre.forward_scalars(s, trv)?.view([cfg_factor, 1, d])?)
                            }
                            _ => None,
                        };
                        Ok((t_tok, g_tok, tr_tok, img_seq))
                    })?;

                // Transformer forward: step 0 = full sequence prefill; steps > 0 = active tail only!
                let hidden_out = if step_idx == 0 {
                    let h_step0 = contiguous(s, &base_hidden)?;
                    let gen_indices: Vec<usize> = gen_range.clone().collect();
                    for bi in 0..cfg_factor {
                        let mut row = h_step0.narrow(0, bi, 1)?.view([full_len, d])?;
                        let t_row = t_tok.narrow(0, bi, 1)?.view([1, d])?;
                        scatter_rows_in_place(s, &mut row, &[gen_ts_idx], &t_row)?;
                        if let (Some(gi), Some(gt)) = (seq.guidance_index, &g_tok) {
                            let g_row = gt.narrow(0, bi, 1)?.view([1, d])?;
                            scatter_rows_in_place(s, &mut row, &[gi], &g_row)?;
                        }
                        if let (Some(tri), Some(trt)) = (seq.gen_timestep_r_index, &tr_tok) {
                            let tr_row = trt.narrow(0, bi, 1)?.view([1, d])?;
                            scatter_rows_in_place(s, &mut row, &[tri], &tr_row)?;
                        }
                        let img_row = img_seq.narrow(0, bi, 1)?.view([gen_len, d])?;
                        scatter_rows_in_place(s, &mut row, &gen_indices, &img_row)?;
                    }
                    self.transformer.forward_hidden(
                        s,
                        &h_step0,
                        &rope_full,
                        Some(&mut kv_cache),
                        0,
                        &seq.attn_segments,
                        Some(&mut stats),
                    )?
                } else {
                    let mut cat_parts: Vec<&Tensor> = Vec::with_capacity(4);
                    cat_parts.push(&t_tok);
                    if let Some(ref gt) = g_tok {
                        cat_parts.push(gt);
                    }
                    if let Some(ref trt) = tr_tok {
                        cat_parts.push(trt);
                    }
                    cat_parts.push(&img_seq);
                    let tail_in = cat(s, &cat_parts, 1)?;
                    self.transformer.forward_hidden(
                        s,
                        &tail_in,
                        &rope_tail,
                        Some(&mut kv_cache),
                        gen_ts_idx,
                        &tail_segments,
                        Some(&mut stats),
                    )?
                };

                // Slice generated image tokens and run `final_layer` (`UNetUp`).
                let img_hidden = if step_idx == 0 {
                    hidden_out.narrow(1, gen_range.start, gen_len)?.contiguous(s)?
                } else {
                    hidden_out.narrow(1, num_special, gen_len)?.contiguous(s)?
                };
                let pred_bf16 = self.image_heads.module.with_pinned(s, |heads| {
                    let t2 = heads.time_embed_2.forward_scalars(s, &ts_batch)?;
                    heads.final_layer.forward(s, &img_hidden, &t2, gen_h, gen_w)
                })?;
                let pred_f32 = to_dtype(s, &pred_bf16, DType::F32)?;

                let v_pred = if cfg_distilled {
                    pred_f32
                } else {
                    let chunks = pred_f32.chunk(2, 0)?;
                    let pred_cond = chunks[0].contiguous(s)?;
                    let pred_uncond = chunks[1].contiguous(s)?;
                    // Named `CfgArgs` blend (`uncond + guidance * (cond - uncond)`) in strict FP32.
                    let c_vals = s.to_host_f32(&pred_cond)?;
                    let u_vals = s.to_host_f32(&pred_uncond)?;
                    let mut blended = vec![0.0_f32; c_vals.len()];
                    cfg_blend_slice_f32(
                        CfgArgs {
                            cond: &c_vals,
                            uncond: &u_vals,
                            scale: guidance,
                        },
                        &mut blended,
                    )?;
                    s.from_host_f32(&blended, [1, lat_c, lat_h, lat_w])?
                };
                if step_idx == 0
                    && let Some(taps) = parity_taps.as_deref_mut()
                {
                    let v0 = s.to_host_f32(&v_pred)?;
                    taps.v_step0 = Some((vec![1, lat_c, lat_h, lat_w], v0));
                }

                euler_step_in_place(s, &mut latents_f32, &v_pred, scheduler.dt(step_idx))?;
                Ok(())
            })?;
            let step_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
            on_step(step_idx, total_steps, step_ms);
            if step_idx + 1 < pass1_steps {
                self.maybe_yield_at_step(ctx, step_idx)?;
            }
        }
        drop(_yield_loop_guard);

        // Drop KV cache, base_hidden, and RoPE tables, reset scratch arena, and release ephemeral
        // buffers / unpin streamed MoE weights so Strassen's VMM allocator can demand-reclaim only if the 3D VAE
        // decoder needs VRAM (preserving resident 80B MoE weights on 180 GiB B200s).
        drop(kv_cache);
        drop(base_hidden);
        drop(rope_full);
        drop(rope_tail);
        ctx.begin_step();
        ctx.engine().release_ephemeral_buffers();

        // Stage 4: Stage-scoped 3D VAE decode of Pass-1 (1 MP -> RGB u8 HWC).
        if let Some(taps) = parity_taps {
            let lat_vals = ctx.to_host_f32(&latents_f32)?;
            taps.latent_final = Some((vec![1, lat_c, lat_h, lat_w], lat_vals));
        }
        let dec_f32 = ctx.scope(|s| {
            let lat_final_bf16 = to_dtype(s, &latents_f32, DType::Bf16)?;
            let decoded = self.vae_decoder.decode(s, &lat_final_bf16)?;
            s.to_host_f32(&decoded)
        })?;
        drop(latents_f32);
        let base_rgb = decoded_chw_to_rgb8(&dec_f32, target_w, target_h);

        let Some(mp) = clamped_mp.filter(|&mp| mp > HUNYUAN_HIRES_THRESHOLD_MP) else {
            return Ok((base_rgb, target_w, target_h, stats));
        };

        // Pass 2: Upscale Pass-1 RGB8 with Lanczos-3 -> tiled deterministic 3D VAE encode ->
        // Full-Frame NTK-by-parts RoPE (<= 2.25 MP) or 2×2 Tiled MultiDiffusion (> 2.25 MP).
        let align = down_w.max(down_h);
        let (hi_w, hi_h) = compute_hires_canvas_size(target_w, target_h, mp, align);
        if hi_w == target_w && hi_h == target_h {
            return Ok((base_rgb, target_w, target_h, stats));
        }

        let hi_rgb = resize_lanczos3_rgb8(
            &base_rgb,
            target_w,
            target_h,
            hi_w,
            hi_h,
            RoundingMode::HalfAwayFromZero,
        )
        .map_err(|e| Error::Config(format!("Hunyuan hires Lanczos-3 upscale failed: {e}")))?;
        let hi_chw = rgb8_to_nchw_neg1_1(&hi_rgb, hi_w as u32, hi_h as u32)
            .map_err(|e| Error::Config(format!("Hunyuan hires RGB->NCHW failed: {e}")))?;

        ctx.begin_step();
        let z0_up_host = ctx.scope(|s| {
            let hi_in = s.from_host_f32_as_bf16(&hi_chw, [1, 3, hi_h, hi_w])?;
            let z0_bf16 = self.vae_encoder.encode_tiled(s, &hi_in, None)?;
            s.to_host_f32(&z0_bf16)
        })?;
        ctx.begin_step();
        ctx.engine().release_ephemeral_buffers();

        let (final_rgb, out_w, out_h) = if mp <= HUNYUAN_TILED_THRESHOLD_MP {
            self.refine_pass2_full_frame(
                ctx,
                prompt,
                refs,
                cot,
                ratio_idx,
                (gen_h, gen_w),
                hi_w,
                hi_h,
                &z0_up_host,
                guidance,
                seed,
                pass1_steps,
                total_steps,
                &mut stats,
                &mut on_step,
            )?
        } else {
            self.refine_pass2_tiled_multidiffusion(
                ctx,
                prompt,
                refs,
                cot,
                ratio_idx,
                hi_w,
                hi_h,
                &z0_up_host,
                guidance,
                seed,
                pass1_steps,
                total_steps,
                &mut stats,
                &mut on_step,
            )?
        };

        Ok((final_rgb, out_w, out_h, stats))
    }

    /// Pass 2 @ 2 MP (`<= 2.25 MiP`): Full-Frame refinement with anchored 2D NTK-by-parts RoPE
    /// (`base_gen_hw = Some((base_h, base_w))`), resolution-scaled rational shift schedule, and
    /// HiFlow-Lite low-frequency velocity anchoring (`lambda0 = 0.30, t_end = 0.12`).
    #[allow(clippy::too_many_arguments)]
    fn refine_pass2_full_frame(
        &self,
        ctx: &StepCtx,
        prompt: &str,
        refs: &[EncodedReferenceImage],
        cot: Option<&str>,
        ratio_idx: usize,
        base_gen_hw: (usize, usize),
        hi_w: usize,
        hi_h: usize,
        z0_up_host: &[f32],
        guidance: f32,
        seed: u64,
        pass1_steps: usize,
        total_steps: usize,
        stats: &mut RoutingStats,
        on_step: &mut impl FnMut(usize, usize, f64),
    ) -> Result<(Vec<u8>, usize, usize)> {
        let (tokenizer, sp) = self.require_tokenizer()?;
        let (down_h, down_w) = self.config.vae_downsample_factor;
        let hi_lat_h = hi_h / down_h;
        let hi_lat_w = hi_w / down_w;
        let hi_gen_h = hi_lat_h / self.config.patch_size;
        let hi_gen_w = hi_lat_w / self.config.patch_size;
        let gen_len = hi_gen_h * hi_gen_w;
        let lat_c = self.config.vae.latent_channels;
        let d = self.config.hidden_size;
        let cfg_distilled = self.config.cfg_distilled;
        let cfg_factor = if cfg_distilled { 1usize } else { 2usize };

        let (t_start, refine_steps) = if self.config.use_meanflow {
            (HUNYUAN_HIRES_DISTIL_T_START, HUNYUAN_HIRES_DISTIL_STEPS)
        } else {
            (HUNYUAN_HIRES_INSTRUCT_T_START, HUNYUAN_HIRES_INSTRUCT_STEPS)
        };
        let shift_hi = HUNYUAN_FLOW_SHIFT * ((gen_len as f64) / 4096.0).max(1.0).sqrt();
        let sigmas_hi = inverse_rational_shift_schedule(t_start, shift_hi, refine_steps);
        let sched_hi = FlowMatchDiscreteScheduler::from_sigmas(&sigmas_hi, shift_hi);

        let seq = build_multimodal_sequence(
            tokenizer,
            sp,
            &self.config,
            Some(UNIFIED_SYSTEM_PROMPT_EN.trim()),
            prompt,
            refs,
            cot,
            SequenceMode::Paint {
                gen_h: hi_gen_h,
                gen_w: hi_gen_w,
                ratio_idx,
            },
            !cfg_distilled,
        )?;
        let full_len = seq.cond_tokens.len();
        let gen_ts_idx = seq.gen_timestep_index.expect("paint has gen_timestep_index");
        let gen_range = seq
            .gen_image_slice
            .as_ref()
            .expect("paint has gen_image_slice")
            .0
            .clone();
        let num_special = gen_range.start - gen_ts_idx;
        let tail_len = num_special + gen_len;

        let rope_full = build_2d_rope_table_scaled(
            ctx,
            full_len,
            self.config.attention_head_dim,
            self.config.rope_theta,
            &seq.rope_slices,
            Some(base_gen_hw),
        )?;
        let rope_tail = rope_full.slice(gen_ts_idx..gen_range.end)?;
        let tail_segments = vec![
            AttnSegment {
                start: 0,
                end: num_special,
                bidirectional: false,
            },
            AttnSegment {
                start: num_special,
                end: tail_len,
                bidirectional: true,
            },
        ];

        let mut kv_cache = HunyuanKvCache::allocate(
            ctx,
            self.config.num_hidden_layers,
            cfg_factor,
            full_len,
            self.config.num_key_value_heads,
            self.config.attention_head_dim,
            DType::Bf16,
        )?;

        // Forward-noise upscaled latent `z_{t_start} = (1 - t_start) * z_0_up + t_start * eps`.
        let eps_hi = self.sample_latent_noise(seed.wrapping_add(PASS2_SEED_SALT), lat_c * hi_lat_h * hi_lat_w);
        let t0 = sched_hi.sigmas[0];
        let one_minus_t0 = 1.0 - t0;
        let z_init: Vec<f32> = z0_up_host
            .iter()
            .zip(eps_hi.iter())
            .map(|(&z0, &e)| one_minus_t0 * z0 + t0 * e)
            .collect();
        let mut latents_f32 = ctx.from_host_f32(&z_init, [1, lat_c, hi_lat_h, hi_lat_w])?;

        let base_hidden = ctx.scope(|s| {
            let mut bh = if cfg_factor == 1 {
                self.transformer.embed_tokens(s, &[&seq.cond_tokens])?
            } else {
                let uncond = seq.uncond_tokens.as_deref().unwrap();
                self.transformer
                    .embed_tokens(s, &[&seq.cond_tokens, uncond])?
            };
            self.inject_reference_tokens(s, &mut bh, &seq, refs)?;
            persist_tensor(s, &bh)
        })?;

        let _yield_loop_guard = self.yield_gate.as_ref().map(|g| g.enter_loop());
        for step_idx in 0..sched_hi.steps() {
            ctx.check_cancelled()?;
            let step_t0 = Instant::now();
            ctx.scope(|s| {
                let t_val = sched_hi.timestep(step_idx);
                let ts_batch = vec![t_val; cfg_factor];
                let ts_r_batch = self
                    .config
                    .use_meanflow
                    .then(|| vec![sched_hi.timestep_r(step_idx); cfg_factor]);
                let guidance_batch = cfg_distilled.then(|| vec![1000.0 * guidance; cfg_factor]);

                let lat_bf16 = to_dtype(s, &latents_f32, DType::Bf16)?;
                let lat_in = if cfg_factor == 1 {
                    lat_bf16
                } else {
                    cat(s, &[&lat_bf16, &lat_bf16], 0)?
                };

                let (t_tok, g_tok, tr_tok, img_seq) =
                    self.image_heads.module.with_pinned(s, |heads| {
                        let t_patch = heads.time_embed.forward_scalars(s, &ts_batch)?;
                        let (img_seq, _, _) = heads.patch_embed.forward(s, &lat_in, &t_patch)?;
                        let t_tok = heads
                            .timestep_emb
                            .forward_scalars(s, &ts_batch)?
                            .view([cfg_factor, 1, d])?;
                        let g_tok = match (&heads.guidance_emb, &guidance_batch) {
                            (Some(ge), Some(gv)) => {
                                Some(ge.forward_scalars(s, gv)?.view([cfg_factor, 1, d])?)
                            }
                            _ => None,
                        };
                        let tr_tok = match (&heads.timestep_r_emb, &ts_r_batch) {
                            (Some(tre), Some(trv)) => {
                                Some(tre.forward_scalars(s, trv)?.view([cfg_factor, 1, d])?)
                            }
                            _ => None,
                        };
                        Ok((t_tok, g_tok, tr_tok, img_seq))
                    })?;

                let hidden_out = if step_idx == 0 {
                    let h_step0 = contiguous(s, &base_hidden)?;
                    let gen_indices: Vec<usize> = gen_range.clone().collect();
                    for bi in 0..cfg_factor {
                        let mut row = h_step0.narrow(0, bi, 1)?.view([full_len, d])?;
                        let t_row = t_tok.narrow(0, bi, 1)?.view([1, d])?;
                        scatter_rows_in_place(s, &mut row, &[gen_ts_idx], &t_row)?;
                        if let (Some(gi), Some(gt)) = (seq.guidance_index, &g_tok) {
                            let g_row = gt.narrow(0, bi, 1)?.view([1, d])?;
                            scatter_rows_in_place(s, &mut row, &[gi], &g_row)?;
                        }
                        if let (Some(tri), Some(trt)) = (seq.gen_timestep_r_index, &tr_tok) {
                            let tr_row = trt.narrow(0, bi, 1)?.view([1, d])?;
                            scatter_rows_in_place(s, &mut row, &[tri], &tr_row)?;
                        }
                        let img_row = img_seq.narrow(0, bi, 1)?.view([gen_len, d])?;
                        scatter_rows_in_place(s, &mut row, &gen_indices, &img_row)?;
                    }
                    self.transformer.forward_hidden(
                        s,
                        &h_step0,
                        &rope_full,
                        Some(&mut kv_cache),
                        0,
                        &seq.attn_segments,
                        Some(&mut *stats),
                    )?
                } else {
                    let mut cat_parts: Vec<&Tensor> = Vec::with_capacity(4);
                    cat_parts.push(&t_tok);
                    if let Some(ref gt) = g_tok {
                        cat_parts.push(gt);
                    }
                    if let Some(ref trt) = tr_tok {
                        cat_parts.push(trt);
                    }
                    cat_parts.push(&img_seq);
                    let tail_in = cat(s, &cat_parts, 1)?;
                    self.transformer.forward_hidden(
                        s,
                        &tail_in,
                        &rope_tail,
                        Some(&mut kv_cache),
                        gen_ts_idx,
                        &tail_segments,
                        Some(&mut *stats),
                    )?
                };

                let img_hidden = if step_idx == 0 {
                    hidden_out.narrow(1, gen_range.start, gen_len)?.contiguous(s)?
                } else {
                    hidden_out.narrow(1, num_special, gen_len)?.contiguous(s)?
                };
                let pred_bf16 = self.image_heads.module.with_pinned(s, |heads| {
                    let t2 = heads.time_embed_2.forward_scalars(s, &ts_batch)?;
                    heads
                        .final_layer
                        .forward(s, &img_hidden, &t2, hi_gen_h, hi_gen_w)
                })?;
                let pred_f32 = to_dtype(s, &pred_bf16, DType::F32)?;

                let t_cur = f64::from(sched_hi.sigmas[step_idx]);
                let lambda = hiflow_anchor_weight(
                    t_cur,
                    t_start,
                    HUNYUAN_HIRES_HIFLOW_T_END,
                    HUNYUAN_HIRES_FULL_HIFLOW_LAMBDA0,
                );

                let v_pred = if cfg_distilled {
                    if lambda > 0.0 {
                        let v_hi_host = s.to_host_f32(&pred_f32)?;
                        let z_t_host = s.to_host_f32(&latents_f32)?;
                        let guided = hiflow_guide_velocity_host_f32(
                            &v_hi_host,
                            &z_t_host,
                            z0_up_host,
                            lat_c,
                            hi_lat_h,
                            hi_lat_w,
                            t_cur,
                            lambda,
                            0.0,
                        );
                        s.from_host_f32(&guided, [1, lat_c, hi_lat_h, hi_lat_w])?
                    } else {
                        pred_f32
                    }
                } else {
                    let chunks = pred_f32.chunk(2, 0)?;
                    let pred_cond = chunks[0].contiguous(s)?;
                    let pred_uncond = chunks[1].contiguous(s)?;
                    let c_vals = s.to_host_f32(&pred_cond)?;
                    let u_vals = s.to_host_f32(&pred_uncond)?;
                    let mut blended = vec![0.0_f32; c_vals.len()];
                    cfg_blend_slice_f32(
                        CfgArgs {
                            cond: &c_vals,
                            uncond: &u_vals,
                            scale: guidance,
                        },
                        &mut blended,
                    )?;
                    if lambda > 0.0 {
                        let z_t_host = s.to_host_f32(&latents_f32)?;
                        blended = hiflow_guide_velocity_host_f32(
                            &blended,
                            &z_t_host,
                            z0_up_host,
                            lat_c,
                            hi_lat_h,
                            hi_lat_w,
                            t_cur,
                            lambda,
                            0.0,
                        );
                    }
                    s.from_host_f32(&blended, [1, lat_c, hi_lat_h, hi_lat_w])?
                };

                euler_step_in_place(s, &mut latents_f32, &v_pred, sched_hi.dt(step_idx))?;
                Ok(())
            })?;
            let step_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
            on_step(pass1_steps + step_idx, total_steps, step_ms);
            if step_idx + 1 < sched_hi.steps() {
                self.maybe_yield_at_step(ctx, pass1_steps + step_idx)?;
            }
        }
        drop(_yield_loop_guard);

        // Drop KV cache, base_hidden, and RoPE tables and release ephemeral buffers before tiled
        // 3D VAE decode (leaving resident MoE weights intact when VRAM headroom suffices).
        drop(kv_cache);
        drop(base_hidden);
        drop(rope_full);
        drop(rope_tail);
        ctx.begin_step();
        ctx.engine().release_ephemeral_buffers();

        let dec_f32 = ctx.scope(|s| {
            let lat_final_bf16 = to_dtype(s, &latents_f32, DType::Bf16)?;
            self.vae_decoder.decode_tiled_to_host_f32(s, &lat_final_bf16)
        })?;
        Ok((decoded_chw_to_rgb8(&dec_f32, hi_w, hi_h), hi_w, hi_h))
    }

    /// Pass 2 @ 4 MP (`> 2.25 MiP`): `2×2` Tiled MultiDiffusion (`tile_lat = 72, overlap_lat = 16`)
    /// with prefix KV-cache reuse, per-step raised-cosine velocity blending, and HiFlow-Lite
    /// (`lambda0 = 0.40, t_end = 0.12`).
    #[allow(clippy::too_many_arguments)]
    fn refine_pass2_tiled_multidiffusion(
        &self,
        ctx: &StepCtx,
        prompt: &str,
        refs: &[EncodedReferenceImage],
        cot: Option<&str>,
        ratio_idx: usize,
        hi_w: usize,
        hi_h: usize,
        z0_up_host: &[f32],
        guidance: f32,
        seed: u64,
        pass1_steps: usize,
        total_steps: usize,
        stats: &mut RoutingStats,
        on_step: &mut impl FnMut(usize, usize, f64),
    ) -> Result<(Vec<u8>, usize, usize)> {
        let (tokenizer, sp) = self.require_tokenizer()?;
        let (down_h, down_w) = self.config.vae_downsample_factor;
        let hi_lat_h = hi_h / down_h;
        let hi_lat_w = hi_w / down_w;
        let lat_c = self.config.vae.latent_channels;
        let d = self.config.hidden_size;
        let cfg_distilled = self.config.cfg_distilled;
        let cfg_factor = if cfg_distilled { 1usize } else { 2usize };

        let (t_start, refine_steps) = if self.config.use_meanflow {
            (HUNYUAN_HIRES_DISTIL_T_START, HUNYUAN_HIRES_DISTIL_STEPS)
        } else {
            (HUNYUAN_HIRES_INSTRUCT_T_START, HUNYUAN_HIRES_INSTRUCT_STEPS)
        };
        let sigmas_hi = inverse_rational_shift_schedule(t_start, HUNYUAN_FLOW_SHIFT, refine_steps);
        let sched_hi = FlowMatchDiscreteScheduler::from_sigmas(&sigmas_hi, HUNYUAN_FLOW_SHIFT);

        let y_ranges = compute_tile_ranges(
            hi_lat_h,
            HUNYUAN_HIRES_TILE_LATENT,
            HUNYUAN_HIRES_TILE_OVERLAP_LATENT,
        );
        let x_ranges = compute_tile_ranges(
            hi_lat_w,
            HUNYUAN_HIRES_TILE_LATENT,
            HUNYUAN_HIRES_TILE_OVERLAP_LATENT,
        );
        let max_tile_h = y_ranges.iter().map(|&(a, b)| b - a).max().unwrap_or(hi_lat_h);
        let max_tile_w = x_ranges.iter().map(|&(a, b)| b - a).max().unwrap_or(hi_lat_w);
        let max_tile_tokens = max_tile_h * max_tile_w;

        // Build template sequence to locate prefix `[0..gen_ts_idx]` and special token count.
        let seq_tpl = build_multimodal_sequence(
            tokenizer,
            sp,
            &self.config,
            Some(UNIFIED_SYSTEM_PROMPT_EN.trim()),
            prompt,
            refs,
            cot,
            SequenceMode::Paint {
                gen_h: max_tile_h,
                gen_w: max_tile_w,
                ratio_idx,
            },
            !cfg_distilled,
        )?;
        let gen_ts_idx = seq_tpl
            .gen_timestep_index
            .expect("paint has gen_timestep_index");
        let gen_start = seq_tpl
            .gen_image_slice
            .as_ref()
            .expect("paint has gen_image_slice")
            .0
            .start;
        let num_special = gen_start - gen_ts_idx;

        let prefix_rope_slices: Vec<RopeImageSlice> = seq_tpl
            .rope_slices
            .iter()
            .filter(|sl| sl.range.end <= gen_ts_idx)
            .cloned()
            .collect();
        let prefix_full_attn: Vec<Range<usize>> =
            prefix_rope_slices.iter().map(|sl| sl.range.clone()).collect();
        let prefix_segments = build_attn_segments(gen_ts_idx, &prefix_full_attn);
        let rope_prefix = build_2d_rope_table(
            ctx,
            gen_ts_idx,
            self.config.attention_head_dim,
            self.config.rope_theta,
            &prefix_rope_slices,
        )?;

        // Pre-build per-tile-shape tail RoPE tables once (for 2×2 on 128×128, only 1 entry: 72×72!).
        let mut tile_rope_tables = HashMap::new();
        for &(y0, y1) in &y_ranges {
            let th = y1 - y0;
            for &(x0, x1) in &x_ranges {
                let tw = x1 - x0;
                if tile_rope_tables.contains_key(&(th, tw)) {
                    continue;
                }
                let tile_tokens = th * tw;
                let tail_end = gen_ts_idx + num_special + tile_tokens;
                let mut tile_slices = prefix_rope_slices.clone();
                tile_slices.push(RopeImageSlice {
                    range: (gen_ts_idx + num_special)..tail_end,
                    grid_hw: (th, tw),
                });
                let rope_full_tile = build_2d_rope_table(
                    ctx,
                    tail_end,
                    self.config.attention_head_dim,
                    self.config.rope_theta,
                    &tile_slices,
                )?;
                let rope_tail = rope_full_tile.slice(gen_ts_idx..tail_end)?;
                tile_rope_tables.insert((th, tw), rope_tail);
            }
        }

        // Allocate ONE KV cache and prefill `[0..gen_ts_idx]` ONCE before the refine loop!
        let max_cache_len = gen_ts_idx + num_special + max_tile_tokens;
        let mut kv_cache = HunyuanKvCache::allocate(
            ctx,
            self.config.num_hidden_layers,
            cfg_factor,
            max_cache_len,
            self.config.num_key_value_heads,
            self.config.attention_head_dim,
            DType::Bf16,
        )?;
        ctx.scope(|s| {
            let mut prefix_hidden = if cfg_factor == 1 {
                self.transformer
                    .embed_tokens(s, &[&seq_tpl.cond_tokens[..gen_ts_idx]])?
            } else {
                let uncond = seq_tpl.uncond_tokens.as_deref().unwrap();
                self.transformer.embed_tokens(
                    s,
                    &[&seq_tpl.cond_tokens[..gen_ts_idx], &uncond[..gen_ts_idx]],
                )?
            };
            self.inject_reference_tokens(s, &mut prefix_hidden, &seq_tpl, refs)?;
            let _ = self.transformer.forward_hidden(
                s,
                &prefix_hidden,
                &rope_prefix,
                Some(&mut kv_cache),
                0,
                &prefix_segments,
                Some(&mut *stats),
            )?;
            Ok(())
        })?;

        // Forward-noise full 4 MP latent `z_{t_start} = (1 - t_start) * z_0_up + t_start * eps`.
        let eps_hi = self.sample_latent_noise(seed.wrapping_add(PASS2_SEED_SALT), lat_c * hi_lat_h * hi_lat_w);
        let t0 = sched_hi.sigmas[0];
        let one_minus_t0 = 1.0 - t0;
        let mut latents_host: Vec<f32> = z0_up_host
            .iter()
            .zip(eps_hi.iter())
            .map(|(&z0, &e)| one_minus_t0 * z0 + t0 * e)
            .collect();

        let hw = hi_lat_h * hi_lat_w;
        let _yield_loop_guard = self.yield_gate.as_ref().map(|g| g.enter_loop());
        for step_idx in 0..sched_hi.steps() {
            ctx.check_cancelled()?;
            let step_t0 = Instant::now();
            let t_val = sched_hi.timestep(step_idx);
            let ts_batch = vec![t_val; cfg_factor];
            let ts_r_batch = self
                .config
                .use_meanflow
                .then(|| vec![sched_hi.timestep_r(step_idx); cfg_factor]);
            let guidance_batch = cfg_distilled.then(|| vec![1000.0 * guidance; cfg_factor]);
            let t_cur = f64::from(sched_hi.sigmas[step_idx]);
            let lambda = hiflow_anchor_weight(
                t_cur,
                t_start,
                HUNYUAN_HIRES_HIFLOW_T_END,
                HUNYUAN_HIRES_TILED_HIFLOW_LAMBDA0,
            );

            let mut v_acc = vec![0.0_f64; lat_c * hw];
            let mut w_acc = vec![0.0_f64; hw];

            for (yi, &(y0, y1)) in y_ranges.iter().enumerate() {
                let th = y1 - y0;
                let top_ov = if yi > 0 {
                    y_ranges[yi - 1].1.saturating_sub(y0)
                } else {
                    0
                };
                let bot_ov = if yi + 1 < y_ranges.len() {
                    y1.saturating_sub(y_ranges[yi + 1].0)
                } else {
                    0
                };
                let wy = raised_cosine_tile_weight_1d(th, top_ov, bot_ov);

                for (xi, &(x0, x1)) in x_ranges.iter().enumerate() {
                    ctx.check_cancelled()?;
                    let tw = x1 - x0;
                    let left_ov = if xi > 0 {
                        x_ranges[xi - 1].1.saturating_sub(x0)
                    } else {
                        0
                    };
                    let right_ov = if xi + 1 < x_ranges.len() {
                        x1.saturating_sub(x_ranges[xi + 1].0)
                    } else {
                        0
                    };
                    let wx = raised_cosine_tile_weight_1d(tw, left_ov, right_ov);

                    let tile_tokens = th * tw;
                    let tail_len = num_special + tile_tokens;
                    let tail_segments = [
                        AttnSegment {
                            start: 0,
                            end: num_special,
                            bidirectional: false,
                        },
                        AttnSegment {
                            start: num_special,
                            end: tail_len,
                            bidirectional: true,
                        },
                    ];
                    let rope_tail = &tile_rope_tables[&(th, tw)];

                    let tile_zt = extract_chw_tile(
                        &latents_host,
                        lat_c,
                        hi_lat_h,
                        hi_lat_w,
                        y0,
                        y1,
                        x0,
                        x1,
                    );
                    let mut v_tile = ctx.scope(|s| {
                        let lat_bf16 = s.from_host_f32_as_bf16(&tile_zt, [1, lat_c, th, tw])?;
                        let lat_in = if cfg_factor == 1 {
                            lat_bf16
                        } else {
                            cat(s, &[&lat_bf16, &lat_bf16], 0)?
                        };

                        let (t_tok, g_tok, tr_tok, img_seq) =
                            self.image_heads.module.with_pinned(s, |heads| {
                                let t_patch = heads.time_embed.forward_scalars(s, &ts_batch)?;
                                let (img_seq, _, _) =
                                    heads.patch_embed.forward(s, &lat_in, &t_patch)?;
                                let t_tok = heads
                                    .timestep_emb
                                    .forward_scalars(s, &ts_batch)?
                                    .view([cfg_factor, 1, d])?;
                                let g_tok = match (&heads.guidance_emb, &guidance_batch) {
                                    (Some(ge), Some(gv)) => {
                                        Some(ge.forward_scalars(s, gv)?.view([cfg_factor, 1, d])?)
                                    }
                                    _ => None,
                                };
                                let tr_tok = match (&heads.timestep_r_emb, &ts_r_batch) {
                                    (Some(tre), Some(trv)) => Some(
                                        tre.forward_scalars(s, trv)?.view([cfg_factor, 1, d])?,
                                    ),
                                    _ => None,
                                };
                                Ok((t_tok, g_tok, tr_tok, img_seq))
                            })?;

                        let mut cat_parts: Vec<&Tensor> = Vec::with_capacity(4);
                        cat_parts.push(&t_tok);
                        if let Some(ref gt) = g_tok {
                            cat_parts.push(gt);
                        }
                        if let Some(ref trt) = tr_tok {
                            cat_parts.push(trt);
                        }
                        cat_parts.push(&img_seq);
                        let tail_in = cat(s, &cat_parts, 1)?;

                        // Reuse prefilled prefix `[0..gen_ts_idx]`, writing ONLY `[gen_ts_idx..]`!
                        let hidden_out = self.transformer.forward_hidden(
                            s,
                            &tail_in,
                            rope_tail,
                            Some(&mut kv_cache),
                            gen_ts_idx,
                            &tail_segments,
                            Some(&mut *stats),
                        )?;
                        let img_hidden = hidden_out
                            .narrow(1, num_special, tile_tokens)?
                            .contiguous(s)?;
                        let pred_bf16 = self.image_heads.module.with_pinned(s, |heads| {
                            let t2 = heads.time_embed_2.forward_scalars(s, &ts_batch)?;
                            heads.final_layer.forward(s, &img_hidden, &t2, th, tw)
                        })?;
                        let pred_f32 = to_dtype(s, &pred_bf16, DType::F32)?;

                        if cfg_distilled {
                            s.to_host_f32(&pred_f32)
                        } else {
                            let chunks = pred_f32.chunk(2, 0)?;
                            let pred_cond = chunks[0].contiguous(s)?;
                            let pred_uncond = chunks[1].contiguous(s)?;
                            let c_vals = s.to_host_f32(&pred_cond)?;
                            let u_vals = s.to_host_f32(&pred_uncond)?;
                            let mut blended = vec![0.0_f32; c_vals.len()];
                            cfg_blend_slice_f32(
                                CfgArgs {
                                    cond: &c_vals,
                                    uncond: &u_vals,
                                    scale: guidance,
                                },
                                &mut blended,
                            )?;
                            Ok(blended)
                        }
                    })?;

                    if lambda > 0.0 {
                        let tile_z0 = extract_chw_tile(
                            z0_up_host,
                            lat_c,
                            hi_lat_h,
                            hi_lat_w,
                            y0,
                            y1,
                            x0,
                            x1,
                        );
                        v_tile = hiflow_guide_velocity_host_f32(
                            &v_tile,
                            &tile_zt,
                            &tile_z0,
                            lat_c,
                            th,
                            tw,
                            t_cur,
                            lambda,
                            0.0,
                        );
                    }

                    accumulate_tiled_velocity_f64(
                        &mut v_acc,
                        &mut w_acc,
                        &v_tile,
                        lat_c,
                        hi_lat_h,
                        hi_lat_w,
                        y0,
                        x0,
                        th,
                        tw,
                        &wy,
                        &wx,
                    );
                }
            }

            // FP32 Euler update on the full blended velocity field `v_acc / w_acc`.
            let dt = sched_hi.dt(step_idx);
            for c in 0..lat_c {
                let plane = c * hw;
                for p in 0..hw {
                    let v_blended = (v_acc[plane + p] / w_acc[p]) as f32;
                    latents_host[plane + p] += dt * v_blended;
                }
            }
            let step_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
            on_step(pass1_steps + step_idx, total_steps, step_ms);
            if step_idx + 1 < sched_hi.steps() {
                self.maybe_yield_at_step(ctx, pass1_steps + step_idx)?;
            }
        }
        drop(_yield_loop_guard);

        // Drop KV cache and RoPE tables and release ephemeral buffers before tiled 3D VAE decode.
        drop(kv_cache);
        drop(tile_rope_tables);
        drop(rope_prefix);
        ctx.begin_step();
        ctx.engine().release_ephemeral_buffers();

        let dec_f32 = ctx.scope(|s| {
            let lat_final_bf16 =
                s.from_host_f32_as_bf16(&latents_host, [1, lat_c, hi_lat_h, hi_lat_w])?;
            self.vae_decoder.decode_tiled_to_host_f32(s, &lat_final_bf16)
        })?;
        Ok((decoded_chw_to_rgb8(&dec_f32, hi_w, hi_h), hi_w, hi_h))
    }

    /// Execute the full 3-stage `Hunyuan-Image-3` pipeline (`think` -> `pick_size` -> `paint`).
    pub fn generate_image(
        &self,
        ctx: &StepCtx,
        opts: &HunyuanGenerateOptions,
        on_token: impl FnMut(usize),
        on_step: impl FnMut(usize, usize, f64),
    ) -> Result<HunyuanGenerateOutput> {
        self.generate_image_with_taps(ctx, opts, None, on_token, on_step)
    }

    /// Execute the full 3-stage pipeline with optional [`HunyuanParityTaps`] capture (`cr-420`).
    pub fn generate_image_with_taps(
        &self,
        ctx: &StepCtx,
        opts: &HunyuanGenerateOptions,
        parity_taps: Option<&mut HunyuanParityTaps>,
        mut on_token: impl FnMut(usize),
        mut on_step: impl FnMut(usize, usize, f64),
    ) -> Result<HunyuanGenerateOutput> {
        let rendered_prompt = opts.prompt.clone();
        let refs = self.encode_references(ctx, &opts.pictures, opts.seed)?;
        ctx.begin_step();

        let mut size = opts.target_size;
        let mut cot = None;
        let mut think_routing = RoutingStats::default();

        if opts.prompt_upsampling {
            let (cot_text, picked, t_stats) = self.think(
                ctx,
                &rendered_prompt,
                &refs,
                opts.seed,
                size.is_none(),
                opts.max_new_tokens,
                &mut on_token,
            )?;
            think_routing = t_stats;
            if size.is_none() {
                size = picked;
            }
            cot = Some(cot_text);
            ctx.begin_step();
        }

        let final_size = match size {
            Some(sz) => sz,
            None => {
                let picked = self.pick_size(ctx, &rendered_prompt, &refs)?;
                ctx.begin_step();
                picked
            }
        };

        let (rgb, width, height, denoise_routing) = self.paint_with_hires_taps(
            ctx,
            &rendered_prompt,
            &refs,
            cot.as_deref(),
            final_size,
            opts.target_megapixels,
            opts.steps,
            opts.guidance,
            opts.seed,
            parity_taps,
            &mut on_step,
        )?;
        let caption = extract_recaption(cot.as_deref(), &rendered_prompt);
        Ok(HunyuanGenerateOutput {
            rgb,
            width,
            height,
            seed: opts.seed,
            caption,
            cot,
            think_routing,
            denoise_routing,
        })
    }
}
