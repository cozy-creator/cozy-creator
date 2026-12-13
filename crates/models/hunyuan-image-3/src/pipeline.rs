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
use strassen::model::{GenerateOutput, GenerateRequest, Pipeline, RunCallbacks, TaskKind};
use strassen::models::ModelFamily;
use strassen::nn::{
    cat, contiguous, copy_into, euler_step_in_place, scatter_rows_in_place, to_dtype,
};
use strassen::tokenizer::Tokenizer;
use strassen::v1::ctx::StepCtx;
use strassen::v1::engine::Engine;
use strassen::v1::tensor::{DType, Tensor};
use strassen::v1::weights::WeightLoader;
use strassen::{Error, Result};

use crate::config::{
    HUNYUAN_DEFAULT_GUIDANCE, HUNYUAN_DISTIL_STEPS, HUNYUAN_FLOW_SHIFT, HUNYUAN_INSTRUCT_STEPS,
    HUNYUAN_MAX_NEW_TOKENS, HUNYUAN_MAX_PICTURES, HUNYUAN_THINK_TEMPERATURE, HUNYUAN_THINK_TOP_K,
    HUNYUAN_THINK_TOP_P, HunyuanImage3Config, ResolutionGroup,
};
use crate::moe_transformer::{
    AttnSegment, HunyuanImage3Transformer, HunyuanKvCache, RopeImageSlice, RoutingStats,
    build_2d_rope_table, build_attn_segments,
};
use crate::siglip2::{
    Siglip2PreprocessedImage, Siglip2VisionTower, preprocess_siglip2_image,
    resize_chw_bilinear_antialias,
};
use crate::unet_proj::HunyuanImageHeads;
use crate::vae::{HunyuanVaeDecoder, HunyuanVaeEncoder};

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

/// Replace `<Name>` picture mentions in `prompt` with Hunyuan-Image-3's `图1`..`图3` labels
/// (1-indexed in picture order, matching `hunyuan_image_3/__init__.py`).
pub fn render_picture_mentions(prompt: &str, picture_names: &[String]) -> String {
    let mut out = prompt.to_owned();
    for (i, name) in picture_names.iter().enumerate() {
        if !name.is_empty() {
            let needle = format!("<{name}>");
            let label = format!("图{}", i + 1);
            out = out.replace(&needle, &label);
        }
    }
    out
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
        let mut sigmas = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            let t = 1.0 - (i as f64) / (steps as f64);
            let shifted = if (shift - 1.0).abs() > 1e-12 {
                (shift * t) / (1.0 + (shift - 1.0) * t)
            } else {
                t
            };
            sigmas.push(shifted as f32);
        }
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
    variant_name: String,
    engine: Option<Arc<Engine>>,
}

impl HunyuanImage3Pipeline {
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
    #[allow(clippy::too_many_arguments)]
    pub fn think(
        &self,
        ctx: &StepCtx,
        prompt: &str,
        refs: &[EncodedReferenceImage],
        seed: u64,
        pick_size: bool,
        max_new_tokens: usize,
        mut on_token: impl FnMut(usize),
    ) -> Result<(String, Option<(usize, usize)>, RoutingStats)> {
        let (tokenizer, sp) = self.require_tokenizer()?;
        let seq = build_multimodal_sequence(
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

        for step in 0..max_new_tokens {
            ctx.check_cancelled()?;
            if let Some(ref slicer) = ratio_slicer {
                slicer.apply(last_token, &mut scores);
            }
            stage_proc.apply(last_token, &mut scores);
            let next_tok = sample_next_token(
                &mut scores,
                HUNYUAN_THINK_TEMPERATURE,
                HUNYUAN_THINK_TOP_K,
                HUNYUAN_THINK_TOP_P,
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
        let cot = format!("<think>{cot_decoded}");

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
        mut on_step: impl FnMut(usize, usize, f64),
    ) -> Result<(Vec<u8>, usize, usize, RoutingStats)> {
        let (tokenizer, sp) = self.require_tokenizer()?;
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
        let mut rng = SeededRng::new(seed);
        let init_noise = rng.randn_f32(lat_c * lat_h * lat_w);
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
        let mut stats = RoutingStats::default();

        for step_idx in 0..scheduler.steps() {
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
                    // `pred = pred_uncond + guidance * (pred_cond - pred_uncond)` in FP32.
                    let c_vals = s.to_host_f32(&pred_cond)?;
                    let u_vals = s.to_host_f32(&pred_uncond)?;
                    let blended: Vec<f32> = u_vals
                        .iter()
                        .zip(c_vals.iter())
                        .map(|(&u, &c)| u + guidance * (c - u))
                        .collect();
                    s.from_host_f32(&blended, [1, lat_c, lat_h, lat_w])?
                };

                euler_step_in_place(s, &mut latents_f32, &v_pred, scheduler.dt(step_idx))?;
                Ok(())
            })?;
            let step_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
            on_step(step_idx, scheduler.steps(), step_ms);
        }

        // Drop KV cache, base_hidden, and RoPE tables, reset scratch arena, and reclaim streamed
        // 80B MoE weights from varena idle pages before pinning the 3D VAE decoder!
        drop(kv_cache);
        drop(base_hidden);
        drop(rope_full);
        drop(rope_tail);
        ctx.begin_step();
        ctx.engine().release_ephemeral_buffers();
        ctx.engine().reclaim_driver_room();

        // Stage 4: Stage-scoped 3D VAE decode (BF16 -> RGB u8 HWC).
        let dec_f32 = ctx.scope(|s| {
            let lat_final_bf16 = to_dtype(s, &latents_f32, DType::Bf16)?;
            let decoded = self.vae_decoder.decode(s, &lat_final_bf16)?;
            s.to_host_f32(&decoded)
        })?;
        let hw = target_h * target_w;
        let mut rgb = vec![0u8; hw * 3];
        for y in 0..target_h {
            for x in 0..target_w {
                let p = y * target_w + x;
                let dst = p * 3;
                for c in 0..3 {
                    let v = (dec_f32[c * hw + p] * 0.5 + 0.5).clamp(0.0, 1.0);
                    rgb[dst + c] = (v * 255.0).round() as u8;
                }
            }
        }

        Ok((rgb, target_w, target_h, stats))
    }

    /// Execute the full 3-stage `Hunyuan-Image-3` pipeline (`think` -> `pick_size` -> `paint`).
    pub fn generate_image(
        &self,
        ctx: &StepCtx,
        opts: &HunyuanGenerateOptions,
        mut on_token: impl FnMut(usize),
        mut on_step: impl FnMut(usize, usize, f64),
    ) -> Result<HunyuanGenerateOutput> {
        let names: Vec<String> = opts.pictures.iter().map(|p| p.name.clone()).collect();
        let rendered_prompt = render_picture_mentions(&opts.prompt, &names);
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

        let (rgb, width, height, denoise_routing) = self.paint(
            ctx,
            &rendered_prompt,
            &refs,
            cot.as_deref(),
            final_size,
            opts.steps,
            opts.guidance,
            opts.seed,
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

impl Pipeline for HunyuanImage3Pipeline {
    fn family(&self) -> ModelFamily {
        ModelFamily::HunyuanImage3
    }

    fn variant(&self) -> &str {
        &self.variant_name
    }

    fn supported_tasks(&self) -> &[TaskKind] {
        &[TaskKind::TextToImage, TaskKind::ImageEdit]
    }

    fn generate(
        &mut self,
        req: &GenerateRequest,
        cb: &mut dyn RunCallbacks,
    ) -> Result<GenerateOutput> {
        let engine = self.engine.clone().ok_or_else(|| {
            Error::Config(
                "HunyuanImage3Pipeline::generate requires an attached Engine (`with_engine`)".into(),
            )
        })?;
        let mut ctx = StepCtx::with_engine(engine, 256 * 1024 * 1024)?;
        if let Some(ref loras) = self.loras {
            ctx = ctx.with_loras(Arc::clone(loras));
        }
        let default_steps = if self.config.cfg_distilled {
            HUNYUAN_DISTIL_STEPS
        } else {
            HUNYUAN_INSTRUCT_STEPS
        };
        let steps = if req.steps == 0 { default_steps } else { req.steps };
        let guidance = if req.guidance <= 0.0 {
            HUNYUAN_DEFAULT_GUIDANCE
        } else {
            req.guidance
        };
        let target_size = if req.width > 0 && req.height > 0 {
            Some((req.width as usize, req.height as usize))
        } else {
            None
        };
        let mut pictures = Vec::new();
        for (idx, r) in req.references.iter().enumerate() {
            if let (Some(w), Some(h)) = (r.width, r.height) {
                let expected = (w as usize) * (h as usize) * 3;
                if r.bytes.len() == expected {
                    pictures.push(HunyuanPictureInput {
                        name: r
                            .label
                            .clone()
                            .unwrap_or_else(|| format!("Image{}", idx + 1)),
                        width: w as usize,
                        height: h as usize,
                        rgb: r.bytes.clone(),
                    });
                }
            }
        }
        let opts = HunyuanGenerateOptions {
            prompt: req.prompt.clone().unwrap_or_default(),
            pictures,
            target_size,
            steps,
            guidance,
            seed: req.seed,
            prompt_upsampling: false,
            max_new_tokens: HUNYUAN_MAX_NEW_TOKENS,
        };
        let scheduler = FlowMatchDiscreteScheduler::new(steps, HUNYUAN_FLOW_SHIFT);
        let out = self.generate_image(
            &ctx,
            &opts,
            |_| {},
            |step_idx, total, _step_ms| {
                cb.on_progress(step_idx + 1, total, f64::from(scheduler.sigmas[step_idx]));
            },
        )?;
        let img_tensor = Tensor::from_host_bytes(out.rgb, [out.height, out.width, 3], DType::U8)?;
        Ok(GenerateOutput::new(ctx.telemetry()).with_image(img_tensor))
    }
}
