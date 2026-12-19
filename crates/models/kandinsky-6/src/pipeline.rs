//! End-to-end Kandinsky 6.0 generation pipeline supporting all 5 conditioning modes:
//! - **T2AV**: Text-to-Audio+Video (synchronized 24 fps video + 44.1 kHz audio)
//! - **T2V**: Text-to-Video (`x_audio = None`)
//! - **I2AV / FLF2AV**: Image-to-Audio+Video & First+Last Frame (`tail_cond_first_frame` with
//!   `visual_token_type_embeddings`, appended frame-0 / `[0, T_gen-1]` RoPE, restored after every step)
//! - **A2V (Lip-Sync)**: Audio-Driven Video (`t_a = 0.0`, clean encoded audio latent, video-only updates)
//! - **V2A (Foley)**: Video-Driven Audio (`t_v = 0.0`, clean encoded video latent, audio-only updates)
//!
//! Uses `Qwen2.5-VL-7B` (`hidden_states[-1][:, 129:]`, preserving exact upstream prompt template) +
//! `CLIP ViT-L/14` (`pooler_output` `[B, 768]`), supporting both Base SFT (50-step FlowMatch Euler
//! with CFG) and PiFlow Distill (10-step CFG-free `PiflowScheduler`).

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use strassen::adapter::LoraSet;
use strassen::ctx::StepCtx;
use strassen::graph::StepGraph;
use strassen::tensor::Tensor;
use strassen::yield_gate::StepYieldGate;

use crate::audio::{MelConverter44k, MmaudioBigVganVocoder, MmaudioVae};
use crate::config::{
    KANDINSKY6_AUDIO_SAMPLE_RATE, KANDINSKY6_DEFAULT_FRAMES, KANDINSKY6_DEFAULT_HEIGHT,
    KANDINSKY6_DEFAULT_WIDTH, KANDINSKY6_FPS, KANDINSKY6_SPATIAL_STRIDE,
    KANDINSKY6_VAE_SPATIAL_STRIDE, KANDINSKY6_VAE_TEMPORAL_STRIDE, audio_latent_frames,
    snap_video_frames, video_latent_frames,
};
use crate::dit::{
    Kandinsky6Dit, build_audio_1d_rope, build_text_1d_rope, build_text_attn_bias,
    build_video_3d_rope,
};
use crate::scheduler::{FlowMatchEulerScheduler, PiflowScheduler};
use crate::video_vae::AutoencoderKLHunyuanVideo;
use crate::{Kandinsky6Error, Result};

/// Exact Kandinsky 6.0 Qwen2.5-VL system+user prompt template (`text_embedder.py` L20-30).
/// Preserves exact upstream spelling (`"promt"`, `"scren"`) for token-position parity (`crop = 129`).
pub const KANDINSKY6_QWEN_SYSTEM_PROMPT: &str = concat!(
    "<|im_start|>system\n",
    "You are a promt engineer. Describe the video in detail.\n",
    "Describe how the camera moves or shakes, describe the zoom and view angle, whether it follows the objects.\n",
    "Describe the location of the video, main characters or objects and their action.\n",
    "Describe the dynamism of the video and presented actions.\n",
    "Name the visual style of the video: whether it is a professional footage, user generated content, ",
    "some kind of animation, video game or scren content.\n",
    "Describe the visual effects, postprocessing and transitions if they are presented in the video.\n",
    "Pay attention to the order of key actions shown in the scene.<|im_end|>\n",
    "<|im_start|>user\n"
);

/// Format a user prompt with Kandinsky 6.0's exact Qwen2.5-VL chat template (`crop_start = 129`).
pub fn format_kandinsky6_qwen_prompt(prompt: &str) -> String {
    format!("{KANDINSKY6_QWEN_SYSTEM_PROMPT}{prompt}<|im_end|>")
}

/// Prompt expansion mode for Kandinsky 6.0's built-in Qwen2.5-VL beautifier
/// (`kandinsky/core/components/beautifier/qwen25.py`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kandinsky6ExpandMode {
    T2v,
    T2va,
    I2va,
}

/// Multimodal placeholder marker consumed by `cozy-llama` (`mtmd`).
pub const KANDINSKY6_EXPAND_MEDIA_MARKER: &str = "<__media__>";
/// Default max new tokens for Qwen2.5-VL prompt expansion (`text_embedder.max_length = 1024`).
pub const KANDINSKY6_EXPAND_MAX_TOKENS: u32 = 1024;
/// Stop tokens for Qwen2.5-VL prompt expansion.
pub const KANDINSKY6_EXPAND_STOP_TOKENS: [&str; 2] = ["<|im_end|>", "<|endoftext|>"];

/// Exact verbatim `_t2v_instruction` from `kandinsky/core/components/beautifier/qwen25.py`.
pub fn kandinsky6_expand_instruction_t2v(prompt: &str) -> String {
    format!(
        concat!(
            "You are a prompt beautifier that transforms short user video descriptions into rich, detailed English prompts specifically optimized for video generation models.\n",
            "        Here are some example descriptions from the dataset that the model was trained:\n",
            "        1. \"In a dimly lit room with a cluttered background, papers are pinned to the wall and various objects rest on a desk. Three men stand present: one wearing a red sweater, another in a black sweater, and the third in a gray shirt. The man in the gray shirt speaks and makes hand gestures, while the other two men look forward. The camera remains stationary, focusing on the three men throughout the sequence. A gritty and realistic visual style prevails, marked by a greenish tint that contributes to a moody atmosphere. Low lighting casts shadows, enhancing the tense mood of the scene.\"\n",
            "        2. \"In an office setting, a man sits at a desk wearing a gray sweater and seated in a black office chair. A wooden cabinet with framed pictures stands beside him, alongside a small plant and a lit desk lamp. Engaged in a conversation, he makes various hand gestures to emphasize his points. His hands move in different positions, indicating different ideas or points. The camera remains stationary, focusing on the man throughout. Warm lighting creates a cozy atmosphere. The man appears to be explaining something. The overall visual style is professional and polished, suitable for a business or educational context.\"\n",
            "        3. \"A person works on a wooden object resembling a sunburst pattern, holding it in their left hand while using their right hand to insert a thin wire into the gaps between the wooden pieces. The background features a natural outdoor setting with greenery and a tree trunk visible. The camera stays focused on the hands and the wooden object throughout, capturing the detailed process of assembling the wooden structure. The person carefully threads the wire through the gaps, ensuring the wooden pieces are securely fastened together. The scene unfolds with a naturalistic and instructional style, emphasizing the craftsmanship and the methodical steps taken to complete the task.\"\n",
            "        IImportantly! These are just examples from a large training dataset of 200 million videos.\n",
            "        Rewrite Prompt: \"{prompt}\" to get high-quality video generation. Answer only with expanded prompt."
        ),
        prompt = prompt
    )
}

/// Exact verbatim `_t2va_instruction` from `kandinsky/core/components/beautifier/qwen25.py`.
pub fn kandinsky6_expand_instruction_t2va(prompt: &str) -> String {
    format!(
        concat!(
            "You are a prompt beautifier that transforms short user video+audio descriptions into rich, detailed English prompt specifically optimized for video+audio generation models.\n",
            "    Here are some example descriptions from the dataset that the model was trained:\n",
            "    1. \"An extreme close-up of dark, out-of-focus tree branches fills the frame. The shallow depth of field renders them as soft, indistinct shapes against a blurred background of muted greens and grays. As the camera performs a slow pedestal-down movement, more of the surrounding foliage comes into view, revealing the dense forest setting. The focus remains intentionally soft throughout. The camera then executes another pedestal-down motion combined with a smooth tracking shot forward, bringing into clearer view a person partially obscured behind the trees. They are wearing a light-colored jacket or shirt and appear to be crouching low to the ground. Their head is slightly bowed, and their posture suggests they might be hiding or cautiously observing something off-screen. The ambient lighting is dim and diffused, consistent with being deep within a wooded area during overcast conditions or twilight hours. <AUDCAP>The gentle, melancholic melody of a solo piano plays softly in the background, its notes echoing faintly as if in a large, empty space. The music creates a somber and reflective mood that complements the mysterious atmosphere of the forest.<ENDAUDCAP>\"\n",
            "    2. \"A woman with short brown hair styled into a neat updo sits facing slightly right of the camera. She wears a dark red sleeveless top, small dangling earrings featuring clear stones, and a thin silver necklace. Her makeup includes defined eyebrows, eyeliner, and neutral-toned lipstick. The background consists of out-of-focus wooden bookshelves filled with books and decorative items, suggesting an indoor setting like a study or library. The lighting is soft and warm, illuminating her face evenly from the front-left. Initially, she smiles gently as she speaks, her expression shifting subtly as she talks. Her head turns slightly toward the camera before returning to its previous angle. A man\u{2019}s voice responds briefly after her initial statement. The shot remains static throughout, maintaining focus on her upper body and facial expressions. <S>I'm glad we've found common ground.<E> The woman speaks calmly and warmly, her voice carrying a gentle, inviting tone. <S>Maybe some tea, or coffee?<E> She repeats the phrase more slowly, her intonation light and suggestive, accompanied by a faint smile. <S>I'm glad we've found common ground.<E> Her voice returns, now softer and reflective, delivered with sincerity. <AUDCAP> Soft instrumental music plays in the background, creating a cozy ambiance. Gentle piano notes are audible beneath the dialogue, adding warmth to the intimate exchange.<ENDAUDCAP>\"\n",
            "    3. \"A paraglider soars through the air above a vast landscape of rolling hills and forests during golden hour. The pilot, wearing a black jacket, tan pants, and a red helmet with goggles pushed up, sits securely within a blue circular harness suspended beneath a large, vibrant orange-red canopy. The canopy features subtle yellow and dark blue accents near its trailing edge and displays white lettering reading \"\"OZONE\"\" along its upper surface. The pilot holds control toggles in both hands and gestures upward with their right hand as they fly. Below, the terrain consists of brown fields, clusters of trees, scattered buildings including two long white-roofed structures, and a winding river visible in the distance under a pale sky streaked with soft clouds. <AUDCAP> A low, continuous rushing sound of wind fills the background, suggesting high altitude flight. There are no other discernible environmental noises or music.<ENDAUDCAP>\"\"\n",
            "    Importantly! These are just examples from a large training dataset of 20 mln videos.\n",
            "    Rewrite Prompt: \"{prompt}\" to get high-quality text to video+audio generation. Make general audio part between <AUDCAP> <ENDAUDCAP>. Direct speech between <S> <E>.If initial prompt contains direct speech between <S> and <E>, then don't change it. If initial prompt contain request for speaking in some language without concrete direct speech,\n",
            "    then add concrete direct speech between tags <S> and <E>. \n",
            "    Make prompt dynamic. Answer only with expanded prompt."
        ),
        prompt = prompt
    )
}

/// Exact verbatim `_i2va_instruction` from `kandinsky/core/components/beautifier/qwen25.py`.
pub fn kandinsky6_expand_instruction_i2va(prompt: &str) -> String {
    format!(
        concat!(
            "You are a prompt beautifier that transforms a short user video+audio description and a provided reference image into a rich, detailed English prompt optimized for video+audio generation.\n",
            "    Rewrite Prompt: \"{prompt}\" to get high-quality image to video+audio generation.\n",
            "    The reference image is the ground truth for the initial scene. Keep every visible fact that you mention consistent with it. Do not mainly describe the image: focus on the requested actions, motion, interactions, camera changes, speech, and audio, explaining the changes relative to the initial image. Add only details that are compatible with the reference image; never invent conflicting objects, identities, colors, locations, or actions.\n",
            "    Preserve any direct speech between <S> and <E> exactly as written. If the prompt requests speech without exact words, add suitable direct speech between those tags. Put general audio descriptions between <AUDCAP> and <ENDAUDCAP>. Make the prompt dynamic and describe how the scene evolves from the provided image. Answer only with the expanded prompt."
        ),
        prompt = prompt
    )
}

/// Format a Qwen2.5-VL chat prompt for Kandinsky 6.0 `expand_prompts=True`, matching
/// `kandinsky/core/components/beautifier/qwen25.py::build_expand_messages` + `apply_chat_template`.
pub fn format_kandinsky6_expand_prompt(
    prompt: &str,
    mode: Kandinsky6ExpandMode,
    has_image: bool,
) -> String {
    let instruction = match mode {
        Kandinsky6ExpandMode::T2v => kandinsky6_expand_instruction_t2v(prompt),
        Kandinsky6ExpandMode::T2va => kandinsky6_expand_instruction_t2va(prompt),
        Kandinsky6ExpandMode::I2va => kandinsky6_expand_instruction_i2va(prompt),
    };
    let media_prefix = if has_image {
        KANDINSKY6_EXPAND_MEDIA_MARKER
    } else {
        ""
    };
    // Qwen2.5-VL default chat template (no explicit system message -> default system preamble
    // omitted or included; single user turn + assistant generation prompt).
    format!(
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n\
         <|im_start|>user\n{media_prefix}{instruction}<|im_end|>\n\
         <|im_start|>assistant\n"
    )
}

/// Conditioning mode for Kandinsky 6.0 generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kandinsky6Mode {
    /// Synchronized Text-to-Audio+Video.
    T2av,
    /// Video-only Text-to-Video (`x_audio = None`).
    T2v,
    /// Image-to-Audio+Video (`tail_cond_first_frame` with 1 reference frame).
    I2av,
    /// First+Last-Frame-to-Audio+Video (`tail_cond_first_frame` with 2 reference frames).
    Flf2av,
    /// Audio-to-Video / Lip-Sync (clean audio held at `t_a = 0.0`, denoise video).
    A2v,
    /// Video-to-Audio / Foley (clean video held at `t_v = 0.0`, denoise audio).
    V2a,
}

/// Pre-encoded text conditioning (from `cozy-llama` Qwen2.5-VL-7B + `ClipTextEncoder` ViT-L/14).
#[derive(Debug, Clone)]
pub struct Kandinsky6TextConditioning {
    /// Qwen2.5-VL `hidden_states[-1][:, 129:]` (`[1, S_txt, 3584]`).
    pub qwen_embeds: Tensor,
    /// CLIP ViT-L/14 `pooler_output` (`[1, 768]`).
    pub clip_pooled: Tensor,
    /// Optional boolean validity mask (`[1][S_txt]`; `true` = valid token).
    pub attention_mask: Option<Vec<Vec<bool>>>,
    /// Optional unconditional embeddings for Base SFT CFG (`guidance_scale > 1.0`).
    pub neg_qwen_embeds: Option<Tensor>,
    pub neg_clip_pooled: Option<Tensor>,
    pub neg_attention_mask: Option<Vec<Vec<bool>>>,
}

/// Generation parameters for [`Kandinsky6Pipeline::generate`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Kandinsky6GenerateParams {
    pub mode: Kandinsky6Mode,
    pub width: u32,
    pub height: u32,
    pub num_frames: u32,
    pub fps: f64,
    pub steps: usize,
    pub guidance_scale: f32,
    pub shift: f64,
    pub seed: u64,
    pub decode_video: bool,
    pub decode_audio: bool,
}

impl Default for Kandinsky6GenerateParams {
    fn default() -> Self {
        Self {
            mode: Kandinsky6Mode::T2av,
            width: KANDINSKY6_DEFAULT_WIDTH,
            height: KANDINSKY6_DEFAULT_HEIGHT,
            num_frames: KANDINSKY6_DEFAULT_FRAMES,
            fps: KANDINSKY6_FPS,
            steps: 10,
            guidance_scale: 1.0,
            shift: 5.0,
            seed: 42,
            decode_video: true,
            decode_audio: true,
        }
    }
}

/// Optional reference media tensors for I2AV / FLF2AV / A2V / V2A modes.
#[derive(Debug, Default)]
pub struct Kandinsky6ConditioningMedia {
    /// Encoded reference image latents (`[1, R, H_lat, W_lat, C_v]`, `R = 1` for I2AV, `R = 2` for FLF2AV),
    /// OR raw RGB frames `[1, 3, R, H, W]` in `[-1, 1]` encoded via `video_vae` if pre-encoded latents are absent.
    pub ref_image_latents: Option<Tensor>,
    pub ref_images_rgb: Option<Tensor>,
    /// Pre-encoded audio latent `[1, A, C_a]` OR raw mono 44.1 kHz waveform for A2V lip-sync.
    pub ref_audio_latent: Option<Tensor>,
    pub ref_audio_waveform: Option<Vec<f32>>,
    /// Pre-encoded video latent `[1, T_lat, H_lat, W_lat, C_v]` OR raw RGB video `[1, 3, T, H, W]` for V2A.
    pub ref_video_latent: Option<Tensor>,
    pub ref_video_rgb: Option<Tensor>,
}

/// Output of [`Kandinsky6Pipeline::generate`].
#[derive(Debug, Clone)]
pub struct Kandinsky6Output {
    /// Final denoised video latents `[1, T_gen, H_lat, W_lat, C_v]` (F32).
    pub video_latents: Vec<f32>,
    pub video_latent_shape: [usize; 5],
    /// Final denoised audio latents `[1, A, C_a]` (F32) when audio was active.
    pub audio_latents: Option<Vec<f32>>,
    pub audio_latent_shape: Option<[usize; 3]>,
    /// Decoded RGB8 video frames (`T * H * W * 3` bytes) when `decode_video` and `video_vae` are present.
    pub video_rgb8: Option<Vec<u8>>,
    pub video_width: u32,
    pub video_height: u32,
    pub video_frames: u32,
    /// Decoded mono 44.1 kHz F32 waveform (`[-1.0, 1.0]`) when `decode_audio`, `audio_vae`, and `vocoder` are present.
    pub audio_pcm_f32: Option<Vec<f32>>,
    pub audio_sample_rate: u32,
    pub fps: f64,
    pub seed: u64,
}

/// Deterministic Box-Muller standard Gaussian noise generator (`seed` for video, `seed + 1` for audio).
pub fn seeded_gaussian_f32(seed: u64, count: usize) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut next_uniform = || -> f64 {
        let bits = next_u64() >> 11;
        ((bits as f64) + 0.5) / ((1u64 << 53) as f64)
    };
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        let u1 = next_uniform().max(1e-12);
        let u2 = next_uniform();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        out.push((r * theta.cos()) as f32);
        if out.len() < count {
            out.push((r * theta.sin()) as f32);
        }
    }
    out
}

/// Build the 33-channel (or `2*C+1`) visual conditioning input `[1, T_total, H_lat, W_lat, 2*C+1]`
/// (`cat([latent, zeros, mask], dim=-1)`) with `mask[:, -ref_count:] = 1.0` for `tail_cond_first_frame`.
pub fn build_visual_cond_input(
    latents_thwc: &[f32],
    t_total: usize,
    h_lat: usize,
    w_lat: usize,
    c: usize,
    ref_count: usize,
    visual_cond: bool,
) -> Vec<f32> {
    if !visual_cond {
        return latents_thwc.to_vec();
    }
    let out_c = 2 * c + 1;
    let spatial = h_lat * w_lat;
    let mut out = vec![0.0f32; t_total * spatial * out_c];
    for t in 0..t_total {
        let is_ref = ref_count > 0 && t >= t_total - ref_count;
        let mask_val = if is_ref { 1.0f32 } else { 0.0f32 };
        for sp in 0..spatial {
            let src_base = (t * spatial + sp) * c;
            let dst_base = (t * spatial + sp) * out_c;
            out[dst_base..dst_base + c].copy_from_slice(&latents_thwc[src_base..src_base + c]);
            // auxiliary cond channels stay 0.0; final channel is mask
            out[dst_base + 2 * c] = mask_val;
        }
    }
    out
}

/// Restore clean reference tail frames `[ref_count, H_lat, W_lat, C]` into the trailing frames of
/// `video_latents` (`[T_gen + ref_count, H_lat, W_lat, C]`) after each denoising step.
pub fn restore_tail_references_in_place(
    video_latents: &mut [f32],
    refs_thwc: &[f32],
    t_total: usize,
    h_lat: usize,
    w_lat: usize,
    c: usize,
    ref_count: usize,
) {
    if ref_count == 0 {
        return;
    }
    let frame_elems = h_lat * w_lat * c;
    let start = (t_total - ref_count) * frame_elems;
    video_latents[start..start + ref_count * frame_elems]
        .copy_from_slice(&refs_thwc[..ref_count * frame_elems]);
}

/// Convert `[1, 3, T, H, W]` F32 video in `[-1.0, 1.0]` into packed RGB8 `[T, H, W, 3]`.
pub fn video_ncthw_f32_to_rgb8(video_f32: &[f32], t: usize, h: usize, w: usize) -> Vec<u8> {
    let mut rgb = vec![0u8; t * h * w * 3];
    let hw = h * w;
    let thw = t * hw;
    for ti in 0..t {
        for hi in 0..h {
            for wi in 0..w {
                let off = ti * hw + hi * w + wi;
                let dst = off * 3;
                for ch in 0..3 {
                    let v = video_f32[ch * thw + off];
                    let px = ((v.clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0).round() as u8;
                    rgb[dst + ch] = px;
                }
            }
        }
    }
    rgb
}

/// Compact `B == 1` padded text embeddings `[1, S, D]` by slicing only valid (`mask == true`)
/// tokens so `text_attn_bias` stays `None` on CUDA (avoiding dense `row_bias` unsupported path).
fn compact_text_for_cuda(
    ctx: &StepCtx,
    embeds: &Tensor,
    mask: Option<&[Vec<bool>]>,
) -> Result<(Tensor, Option<Tensor>)> {
    let Some(m) = mask else {
        return Ok((embeds.clone(), None));
    };
    let b = embeds.dim(0)?;
    let s = embeds.dim(1)?;
    let d = embeds.dim(2)?;
    if b == 1 && m.len() == 1 && m[0].len() == s {
        let valid_indices: Vec<usize> = m[0]
            .iter()
            .enumerate()
            .filter_map(|(i, &ok)| ok.then_some(i))
            .collect();
        if valid_indices.len() == s {
            return Ok((embeds.clone(), None));
        }
        let kept = if valid_indices.is_empty() {
            vec![0usize]
        } else {
            valid_indices
        };
        let host = ctx.to_host_f32(embeds)?;
        let mut compacted = Vec::with_capacity(kept.len() * d);
        for &idx in &kept {
            compacted.extend_from_slice(&host[idx * d..(idx + 1) * d]);
        }
        let t = ctx.from_host_f32_as_bf16(&compacted, [1, kept.len(), d])?;
        return Ok((t, None));
    }
    let bias = build_text_attn_bias(ctx, m)?;
    Ok((embeds.clone(), bias))
}

/// End-to-end Kandinsky 6.0 Pipeline owning the CrossDiT + optional Video VAE, Audio VAE, Vocoder,
/// and Mel Converter.
pub struct Kandinsky6Pipeline {
    pub dit: Kandinsky6Dit,
    pub video_vae: Option<AutoencoderKLHunyuanVideo>,
    pub audio_vae: Option<MmaudioVae>,
    pub vocoder: Option<MmaudioBigVganVocoder>,
    pub mel_converter: Option<MelConverter44k>,
    pub use_graphs: bool,
    loras: Arc<LoraSet>,
    yield_gate: Option<Arc<StepYieldGate>>,
}

impl Kandinsky6Pipeline {
    pub fn new(
        dit: Kandinsky6Dit,
        video_vae: Option<AutoencoderKLHunyuanVideo>,
        audio_vae: Option<MmaudioVae>,
        vocoder: Option<MmaudioBigVganVocoder>,
        mel_converter: Option<MelConverter44k>,
        enable_step_graph: bool,
    ) -> Self {
        Self {
            dit,
            video_vae,
            audio_vae,
            vocoder,
            mel_converter,
            use_graphs: enable_step_graph,
            loras: LoraSet::empty_arc(),
            yield_gate: None,
        }
    }

    /// Attach a runtime [`LoraSet`] applied to `transformer` during denoising.
    pub fn with_loras(mut self, loras: Arc<LoraSet>) -> Self {
        self.loras = loras;
        self
    }

    /// Hot-swap the active runtime [`LoraSet`] in-place without reloading base DiT weights.
    pub fn set_loras(&mut self, loras: Arc<LoraSet>) {
        self.loras = loras;
    }

    /// Return the active runtime [`LoraSet`].
    pub fn loras(&self) -> &Arc<LoraSet> {
        &self.loras
    }

    /// Attach a cooperative Tier 2 [`StepYieldGate`] (`xs-262`) checked lock-free between denoise
    /// steps so an interactive request can pause and reclaim DiT VMM weight slabs without losing
    /// latent progress.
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

    /// Run end-to-end Kandinsky 6.0 generation (T2AV / T2V / I2AV / FLF2AV / A2V / V2A) with
    /// optional per-step progress callback `on_step(step_idx_1based, total_steps)`.
    pub fn generate<F>(
        &mut self,
        ctx: &mut StepCtx,
        params: &Kandinsky6GenerateParams,
        text: &Kandinsky6TextConditioning,
        media: &Kandinsky6ConditioningMedia,
        mut on_step: F,
    ) -> Result<Kandinsky6Output>
    where
        F: FnMut(usize, usize),
    {
        if !params.width.is_multiple_of(KANDINSKY6_SPATIAL_STRIDE)
            || !params.height.is_multiple_of(KANDINSKY6_SPATIAL_STRIDE)
        {
            return Err(Kandinsky6Error::Config(format!(
                "width ({}) and height ({}) must be multiples of {KANDINSKY6_SPATIAL_STRIDE}",
                params.width, params.height
            )));
        }

        let cfg = self.dit.config().clone();
        let snapped_frames = snap_video_frames(params.num_frames);
        let mut t_gen = video_latent_frames(snapped_frames);
        let mut h_lat = (params.height / KANDINSKY6_VAE_SPATIAL_STRIDE) as usize;
        let mut w_lat = (params.width / KANDINSKY6_VAE_SPATIAL_STRIDE) as usize;
        let c_v = cfg.in_visual_dim;
        let c_a = cfg.in_audio_dim;

        let sample_video = params.mode != Kandinsky6Mode::V2a;
        let use_audio = params.mode != Kandinsky6Mode::T2v;
        let sample_audio = use_audio && params.mode != Kandinsky6Mode::A2v;

        // 1. Resolve reference frames for I2AV / FLF2AV (`tail_cond_first_frame`).
        let (refs_thwc, ref_count) = match params.mode {
            Kandinsky6Mode::I2av | Kandinsky6Mode::Flf2av => {
                let lat_t = if let Some(ref pre) = media.ref_image_latents {
                    pre.clone()
                } else if let Some(ref rgb) = media.ref_images_rgb {
                    let vae = self.video_vae.as_ref().ok_or_else(|| {
                        Kandinsky6Error::Config("I2AV/FLF2AV requires video_vae to encode ref_images_rgb".into())
                    })?;
                    // Encode each reference frame independently (1-frame video -> 1 latent frame)
                    // and stack to [1, R, H_lat, W_lat, C_v].
                    let r = rgb.dim(2)?;
                    let mut stacked = Vec::new();
                    for idx in 0..r {
                        let single = rgb.narrow(2, idx, 1)?.contiguous(ctx)?;
                        let enc = vae.encode(ctx, &single)?; // [1, C_v, 1, H_lat, W_lat]
                        let thwc = enc.permute(&[0, 2, 3, 4, 1])?.contiguous(ctx)?;
                        stacked.extend_from_slice(&ctx.to_host_f32(&thwc)?);
                    }
                    ctx.from_host_f32(&stacked, [1, r, h_lat, w_lat, c_v])?
                } else {
                    return Err(Kandinsky6Error::Config(
                        "I2AV/FLF2AV mode requires ref_image_latents or ref_images_rgb".into(),
                    ));
                };
                let r = lat_t.dim(1)?;
                (Some(ctx.to_host_f32(&lat_t)?), r)
            }
            _ => (None, 0),
        };

        // 2. Initialize video latent state (`seed`, or clean encoded video for V2A).
        let mut video_latents: Vec<f32> = if params.mode == Kandinsky6Mode::V2a {
            let lat_t = if let Some(ref pre) = media.ref_video_latent {
                pre.clone()
            } else if let Some(ref rgb) = media.ref_video_rgb {
                let vae = self.video_vae.as_ref().ok_or_else(|| {
                    Kandinsky6Error::Config("V2A mode requires video_vae to encode ref_video_rgb".into())
                })?;
                let enc = vae.encode(ctx, rgb)?;
                enc.permute(&[0, 2, 3, 4, 1])?.contiguous(ctx)?
            } else {
                return Err(Kandinsky6Error::Config(
                    "V2A mode requires ref_video_latent or ref_video_rgb".into(),
                ));
            };
            t_gen = lat_t.dim(1)?;
            h_lat = lat_t.dim(2)?;
            w_lat = lat_t.dim(3)?;
            ctx.to_host_f32(&lat_t)?
        } else {
            let t_total_init = t_gen + ref_count;
            let mut noise = seeded_gaussian_f32(params.seed, t_total_init * h_lat * w_lat * c_v);
            if let Some(ref refs) = refs_thwc {
                restore_tail_references_in_place(&mut noise, refs, t_total_init, h_lat, w_lat, c_v, ref_count);
            }
            noise
        };

        let hp = h_lat / cfg.patch_size[1];
        let wp = w_lat / cfg.patch_size[2];
        let t_total = t_gen + ref_count;
        let token_type_ids: Option<Vec<usize>> = if ref_count > 0 {
            let mut ids = vec![0usize; t_total];
            for slot in ids.iter_mut().skip(t_gen) {
                *slot = 1;
            }
            Some(ids)
        } else {
            None
        };

        // 3. Initialize audio latent state (`seed + 1`, or clean encoded audio for A2V lip-sync).
        let (mut audio_latents, a_len): (Option<Vec<f32>>, usize) = if !use_audio {
            (None, 0)
        } else if params.mode == Kandinsky6Mode::A2v {
            let lat_t = if let Some(ref pre) = media.ref_audio_latent {
                pre.clone()
            } else if let Some(ref wav) = media.ref_audio_waveform {
                let avae = self.audio_vae.as_ref().ok_or_else(|| {
                    Kandinsky6Error::Config("A2V mode requires audio_vae to encode ref_audio_waveform".into())
                })?;
                let mel_conv = self
                    .mel_converter
                    .as_ref()
                    .cloned()
                    .unwrap_or_else(MelConverter44k::analytical_44k);
                let (mel_vals, t_mel) = mel_conv.waveform_to_log_mel(wav)?;
                let mel_t = ctx.from_host_f32(&mel_vals, [1, mel_conv.num_mels, t_mel])?;
                avae.encode_mel(ctx, &mel_t)?
            } else {
                return Err(Kandinsky6Error::Config(
                    "A2V mode requires ref_audio_latent or ref_audio_waveform".into(),
                ));
            };
            let al = lat_t.dim(1)?;
            (Some(ctx.to_host_f32(&lat_t)?), al)
        } else {
            let al = audio_latent_frames(t_gen, params.fps);
            let noise = seeded_gaussian_f32(params.seed.wrapping_add(1), al * c_a);
            (Some(noise), al)
        };

        // 4. Precompute RoPE tables, attention mask bias, and cached text projections once.
        let vis_rope = build_video_3d_rope(
            ctx,
            t_gen,
            hp,
            wp,
            cfg.axes_dims,
            cfg.scale_factor,
            ref_count,
        )?;
        let aud_rope = if use_audio {
            Some(build_audio_1d_rope(
                ctx,
                a_len,
                cfg.head_dim_a(),
                cfg.audio_freqs_scaling,
            )?)
        } else {
            None
        };
        let (cond_q_compact, text_bias) =
            compact_text_for_cuda(ctx, &text.qwen_embeds, text.attention_mask.as_deref())?;
        let s_txt = cond_q_compact.dim(1)?;
        let text_rope_v = build_text_1d_rope(ctx, s_txt, cfg.head_dim())?;
        let text_rope_a = build_text_1d_rope(ctx, s_txt, cfg.head_dim_a())?;

        // Apply active transformer LoRAs strictly across CrossDiT text projection & denoising,
        // restoring the caller's previous LoRA set before VAE / audio decoding.
        let prev_loras = Arc::clone(ctx.loras());
        ctx.set_loras(Arc::clone(&self.loras));
        let denoise_res: Result<()> = (|| {
        let proj_cond = self.dit.project_text(ctx, &cond_q_compact, &text.clip_pooled)?;

        let v_tokens = (t_total / cfg.patch_size[0]) * hp * wp;
        let mut cond_work = self.dit.alloc_step_work(ctx, 1, v_tokens, a_len, s_txt)?;
        let mut cond_graph = StepGraph::with_slot_namespace(self.use_graphs, 0);

        let use_cfg = !cfg.is_piflow() && params.guidance_scale > 1.0001;
        let mut uncond_state = if use_cfg {
            let neg_q = text.neg_qwen_embeds.as_ref().ok_or_else(|| {
                Kandinsky6Error::Config("Base CFG > 1.0 requires neg_qwen_embeds".into())
            })?;
            let neg_c = text.neg_clip_pooled.as_ref().ok_or_else(|| {
                Kandinsky6Error::Config("Base CFG > 1.0 requires neg_clip_pooled".into())
            })?;
            let (neg_q_compact, nb) =
                compact_text_for_cuda(ctx, neg_q, text.neg_attention_mask.as_deref())?;
            let s_neg = neg_q_compact.dim(1)?;
            let neg_rope_v = build_text_1d_rope(ctx, s_neg, cfg.head_dim())?;
            let neg_rope_a = build_text_1d_rope(ctx, s_neg, cfg.head_dim_a())?;
            let pu = self.dit.project_text(ctx, &neg_q_compact, neg_c)?;
            let uw = self.dit.alloc_step_work(ctx, 1, v_tokens, a_len, s_neg)?;
            let ug = StepGraph::with_slot_namespace(self.use_graphs, 1);
            Some((pu, nb, neg_rope_v, neg_rope_a, uw, ug))
        } else {
            None
        };

        let steps = params.steps.max(1);
        let _plan_guard = ctx.engine().denoise_plan_guard();
        let active_yield_gate = self.yield_gate.clone();
        let _yield_loop_guard = active_yield_gate.as_ref().map(|g| g.enter_loop());
        let cancel_token = Arc::clone(ctx.cancel_token());

        // 5. Denoising loop: PiFlow (10-step CFG-free) vs Base SFT (50-step FlowMatch Euler + CFG).
        if let Some(n_grid) = cfg.piflow_n_grid {
            let sched = PiflowScheduler {
                shift: params.shift,
                ..PiflowScheduler::default_kandinsky6()
            };
            let segments = sched.segments(steps)?;
            for (i, seg) in segments.iter().enumerate() {
                ctx.check_cancelled()?;
                ctx.begin_step();
                let cond_in = build_visual_cond_input(
                    &video_latents,
                    t_total,
                    h_lat,
                    w_lat,
                    c_v,
                    ref_count,
                    cfg.visual_cond,
                );
                let x_v_t = ctx.from_host_f32(&cond_in, [1, t_total, h_lat, w_lat, cfg.visual_input_channels()])?;
                let x_a_t = match &audio_latents {
                    Some(a) => Some(ctx.from_host_f32(a, [1, a_len, c_a])?),
                    None => None,
                };
                let t_v = if sample_video { seg.dit_timestep } else { 0.0 };
                let t_a = if sample_audio { seg.dit_timestep } else { 0.0 };

                let out = self.dit.forward_with_work(
                    ctx,
                    Some(&x_v_t),
                    x_a_t.as_ref(),
                    &proj_cond,
                    &[t_v],
                    &[t_a],
                    Some(&vis_rope),
                    aud_rope.as_ref(),
                    &text_rope_v,
                    &text_rope_a,
                    text_bias.as_ref(),
                    token_type_ids.as_deref(),
                    Some(&mut cond_work),
                    Some(&mut cond_graph),
                )?;

                if sample_video
                    && let Some(ref v_grid_t) = out.video
                {
                    let u_v = ctx.to_host_f32(v_grid_t)?;
                    sched.step_segment(&mut video_latents, &u_v, n_grid, seg)?;
                    if let Some(ref refs) = refs_thwc {
                        restore_tail_references_in_place(
                            &mut video_latents,
                            refs,
                            t_total,
                            h_lat,
                            w_lat,
                            c_v,
                            ref_count,
                        );
                    }
                }
                if sample_audio
                    && let (Some(a_lat), Some(a_grid_t)) = (audio_latents.as_mut(), out.audio.as_ref())
                {
                    let u_a = ctx.to_host_f32(a_grid_t)?;
                    sched.step_segment(a_lat, &u_a, n_grid, seg)?;
                }
                on_step(i + 1, steps);
                if let Some(ref gate) = active_yield_gate
                    && i + 1 < steps
                {
                    let allow_plan_activate = !self.use_graphs || i >= 1;
                    let engine = Arc::clone(ctx.engine());
                    let loras = Arc::clone(ctx.loras());
                    gate.maybe_yield_at_step_boundary_with(
                        i,
                        Some(&cancel_token),
                        &mut self.dit,
                        |dit| {
                            engine.sync_compute()?;
                            dit.deactivate_plan();
                            Ok(engine.reclaim_own_vmm_weights() as u64)
                        },
                        |dit| dit.resume_plan(&loras, allow_plan_activate),
                    )?;
                }
            }
        } else {
            let sched = FlowMatchEulerScheduler {
                shift: params.shift,
                ..FlowMatchEulerScheduler::default_kandinsky6()
            };
            let sigmas = sched.sigmas(steps);
            for i in 0..steps {
                ctx.check_cancelled()?;
                ctx.begin_step();
                let sigma_cur = sigmas[i];
                let sigma_next = sigmas[i + 1];
                let ts = sched.timestep_from_sigma(sigma_cur);
                let t_v = if sample_video { ts } else { 0.0 };
                let t_a = if sample_audio { ts } else { 0.0 };

                let cond_in = build_visual_cond_input(
                    &video_latents,
                    t_total,
                    h_lat,
                    w_lat,
                    c_v,
                    ref_count,
                    cfg.visual_cond,
                );
                let x_v_t = ctx.from_host_f32(&cond_in, [1, t_total, h_lat, w_lat, cfg.visual_input_channels()])?;
                let x_a_t = match &audio_latents {
                    Some(a) => Some(ctx.from_host_f32(a, [1, a_len, c_a])?),
                    None => None,
                };

                let out_cond = self.dit.forward_with_work(
                    ctx,
                    Some(&x_v_t),
                    x_a_t.as_ref(),
                    &proj_cond,
                    &[t_v],
                    &[t_a],
                    Some(&vis_rope),
                    aud_rope.as_ref(),
                    &text_rope_v,
                    &text_rope_a,
                    text_bias.as_ref(),
                    token_type_ids.as_deref(),
                    Some(&mut cond_work),
                    Some(&mut cond_graph),
                )?;

                let out_uncond = if let Some((pu, nb, nrv, nra, uw, ug)) = uncond_state.as_mut() {
                    Some(self.dit.forward_with_work(
                        ctx,
                        Some(&x_v_t),
                        x_a_t.as_ref(),
                        pu,
                        &[t_v],
                        &[t_a],
                        Some(&vis_rope),
                        aud_rope.as_ref(),
                        nrv,
                        nra,
                        nb.as_ref(),
                        token_type_ids.as_deref(),
                        Some(uw),
                        Some(ug),
                    )?)
                } else {
                    None
                };

                if sample_video
                    && let Some(ref v_c) = out_cond.video
                {
                    let vc_f32 = ctx.to_host_f32(v_c)?;
                    let vel = if let Some(vu_t) = out_uncond.as_ref().and_then(|u| u.video.as_ref()) {
                        let vu_f32 = ctx.to_host_f32(vu_t)?;
                        FlowMatchEulerScheduler::cfg_blend_named(strassen::diffusion::CfgArgs {
                            cond: &vc_f32,
                            uncond: &vu_f32,
                            scale: params.guidance_scale,
                        })?
                    } else {
                        vc_f32
                    };
                    FlowMatchEulerScheduler::step_in_place(&mut video_latents, &vel, sigma_cur, sigma_next)?;
                    if let Some(ref refs) = refs_thwc {
                        restore_tail_references_in_place(
                            &mut video_latents,
                            refs,
                            t_total,
                            h_lat,
                            w_lat,
                            c_v,
                            ref_count,
                        );
                    }
                }

                if sample_audio
                    && let (Some(a_lat), Some(a_c)) = (audio_latents.as_mut(), out_cond.audio.as_ref())
                {
                    let ac_f32 = ctx.to_host_f32(a_c)?;
                    let vel = if let Some(au_t) = out_uncond.as_ref().and_then(|u| u.audio.as_ref()) {
                        let au_f32 = ctx.to_host_f32(au_t)?;
                        FlowMatchEulerScheduler::cfg_blend_named(strassen::diffusion::CfgArgs {
                            cond: &ac_f32,
                            uncond: &au_f32,
                            scale: params.guidance_scale,
                        })?
                    } else {
                        ac_f32
                    };
                    FlowMatchEulerScheduler::step_in_place(a_lat, &vel, sigma_cur, sigma_next)?;
                }
                on_step(i + 1, steps);
                if let Some(ref gate) = active_yield_gate
                    && i + 1 < steps
                {
                    let allow_plan_activate = !self.use_graphs || i >= 1;
                    let engine = Arc::clone(ctx.engine());
                    let loras = Arc::clone(ctx.loras());
                    gate.maybe_yield_at_step_boundary_with(
                        i,
                        Some(&cancel_token),
                        &mut self.dit,
                        |dit| {
                            engine.sync_compute()?;
                            dit.deactivate_plan();
                            Ok(engine.reclaim_own_vmm_weights() as u64)
                        },
                        |dit| dit.resume_plan(&loras, allow_plan_activate),
                    )?;
                }
            }
        }
        drop(_yield_loop_guard);
        drop(_plan_guard);
        Ok(())
        })();
        ctx.set_loras(prev_loras);
        denoise_res?;

        // 6. Crop tail reference frames before VAE decode (`[:, :T_gen]`).
        let gen_elems = t_gen * h_lat * w_lat * c_v;
        video_latents.truncate(gen_elems);

        // 7. Decode video RGB8 frames on rank 0 only (followers hold DiT-only and skip VAE decode).
        let is_rank0 = ctx.rank() == 0;
        let video_rgb8 = if is_rank0
            && params.decode_video
            && let Some(ref vae) = self.video_vae
        {
            let v_thwc = ctx.from_host_f32(&video_latents, [1, t_gen, h_lat, w_lat, c_v])?;
            let v_ncthw = v_thwc.permute(&[0, 4, 1, 2, 3])?.contiguous(ctx)?;
            let dec = vae.decode(ctx, &v_ncthw)?;
            let (dt, dh, dw) = (dec.dim(2)?, dec.dim(3)?, dec.dim(4)?);
            let dec_f32 = ctx.to_host_f32(&dec)?;
            Some(video_ncthw_f32_to_rgb8(&dec_f32, dt, dh, dw))
        } else {
            None
        };

        // 8. Decode 44.1 kHz mono audio waveform on rank 0 only.
        let audio_pcm_f32 = if is_rank0
            && params.decode_audio
            && let (Some(a_lat), Some(avae), Some(voc)) =
                (&audio_latents, &self.audio_vae, &self.vocoder)
        {
            let a_t = ctx.from_host_f32(a_lat, [1, a_len, c_a])?;
            let mel = avae.decode_to_mel(ctx, &a_t)?;
            let wav = voc.forward(ctx, &mel)?;
            Some(ctx.to_host_f32(&wav)?)
        } else {
            None
        };

        let out_frames = if t_gen > 0 {
            ((t_gen - 1) * (KANDINSKY6_VAE_TEMPORAL_STRIDE as usize) + 1) as u32
        } else {
            snapped_frames
        };
        let out_width = (w_lat * KANDINSKY6_VAE_SPATIAL_STRIDE as usize) as u32;
        let out_height = (h_lat * KANDINSKY6_VAE_SPATIAL_STRIDE as usize) as u32;

        Ok(Kandinsky6Output {
            video_latents,
            video_latent_shape: [1, t_gen, h_lat, w_lat, c_v],
            audio_latent_shape: audio_latents.as_ref().map(|_| [1, a_len, c_a]),
            audio_latents,
            video_rgb8,
            video_width: out_width,
            video_height: out_height,
            video_frames: out_frames,
            audio_pcm_f32,
            audio_sample_rate: KANDINSKY6_AUDIO_SAMPLE_RATE,
            fps: params.fps,
            seed: params.seed,
        })
    }
}
