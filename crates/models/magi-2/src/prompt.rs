//! Qwen3.5-27B joint prompt and reference conditioning builder for MAGI-2.
//!
//! Reuses `crates/models/qwen-lm` (`qwen_lm::qwen3_5::MODEL`) and `strassen-model`'s shared
//! text-encoder infrastructure with zero duplicated LLM loader.
//!
//! Verified verbatim against:
//! - `SandAI-org/MAGI-2/inference/model/text_encoder.py` (`RULES`, `USER_PROMPT_LABEL`,
//!   `USER_PROMPT_MARKER`, `AUDIO_PLACEHOLDER`, `FEATURE_LAYER = 61`, `FEATURE_DIM = 5120`,
//!   split `"\n"` BPE suffix reconstruction)
//! - `mesmerlord/ComfyUI-MAGI2Wrapper/backend/text.py` (`_tokens`, `_rebuild_prompt_suffix`)

use std::collections::BTreeMap;
use std::path::Path;

use qwen_lm::qwen3_5::{self, Qwen35Config};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use strassen::adapter::SafetensorsArchive;
use strassen::prelude::{LayerPack, Media, Overflow, Tap, Taps, TextEncode, Tokenizer};
use strassen_model::{TextEncodeRequest, TextEncoderService, encode_f32_safetensors};

use crate::config::{Magi2Error, Result};

/// Verbatim Chinese reference-slot conditioning header from `SandAI-org/MAGI-2/inference/model/text_encoder.py`.
///
/// **Do not translate or edit whitespace:** changing even one character shifts Qwen3.5's
/// layer-61 hidden states across the prompt suffix.
pub const MAGI2_PROMPT_RULES: &str = concat!(
    "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n",
    "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n",
    "请结合参考素材理解后面的 User Prompt。\n\n",
);

/// Verbatim prompt boundary label before the split newline delimiter.
pub const USER_PROMPT_LABEL: &str = "User Prompt:";

/// Verbatim newline delimiter that MUST be tokenized separately from the prompt body.
pub const USER_PROMPT_DELIMITER: &str = "\n";

/// Verbatim full marker (`"User Prompt:\n"`).
pub const USER_PROMPT_MARKER: &str = "User Prompt:\n";

/// Verbatim audio reference placeholder seen by Qwen3.5 (audio waveform enters via EAR_VAE).
pub const AUDIO_PLACEHOLDER: &str = "[音频素材]";

/// Qwen3.5-27B decoder layer tapped for MAGI-2 conditioning (`hidden_states[-3]` of 64 layers =
/// 0-based transformer block index `61`, skipping layers 62-63 and final RMSNorm).
pub const FEATURE_LAYER: usize = 61;

/// Qwen3.5-27B total decoder layers.
pub const QWEN35_27B_NUM_LAYERS: usize = 64;

/// Qwen3.5-27B hidden width fed into `PreAdapter::text_embedder`.
pub const FEATURE_DIM: usize = 5120;

/// The Flagship refuses a longer prompt.
pub const MAX_PROMPT_TOKENS: usize = 16_384;

/// The Preview cuts a prompt here.
pub const PREVIEW_MAX_PROMPT_TOKENS: usize = 7_000;

/// Qwen3.5 R2V reference video sampling rate (frames/sec) and cap.
pub const QWEN_VIDEO_FPS: f64 = 2.0;
pub const QWEN_MAX_VIDEO_FRAMES: usize = 768;

/// ChatML delimiters used by Qwen3.5's chat template.
pub const QWEN_IM_START: &str = "<|im_start|>";
pub const QWEN_IM_END: &str = "<|im_end|>";

/// Media placeholder sentinel used by Strassen's native multimodal VLM encoder (`qwen-lm`).
pub const STRASSEN_MEDIA_PLACEHOLDER: &str = "<__media__>";

/// Verbatim default negative prompt used by `SandAI-org/MAGI-2-preview/inference/pipeline/inference_engine.py`
/// when `use_negative_prompt = true` for CFG-merged Preview 114B / Refiner 7B sampling.
pub const DEFAULT_PREVIEW_NEGATIVE_PROMPT: &str = concat!(
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, ",
    "overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly ",
    "drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy ",
    "background, three legs, many people in the background, walking backwards",
    ", low quality, worst quality, poor quality, noise, background noise, hiss, hum, buzz, crackle, static, ",
    "compression artifacts, MP3 artifacts, digital clipping, distortion, muffled, muddy, unclear, echo, reverb, ",
    "room echo, over-reverberated, hollow sound, distant, washed out, harsh, shrill, piercing, grating, tinny, ",
    "thin sound, boomy, bass-heavy, flat EQ, over-compressed, abrupt cut, jarring transition, sudden silence, ",
    "looping artifact, music, instrumental, sirens, alarms, crowd noise, unrelated sound effects, chaotic, ",
    "disorganized, messy, cheap sound",
    ", emotionless, flat delivery, deadpan, lifeless, apathetic, robotic, mechanical, monotone, flat intonation, ",
    "undynamic, boring, reading from a script, AI voice, synthetic, text-to-speech, TTS, insincere, fake emotion, ",
    "exaggerated, overly dramatic, melodramatic, cheesy, cringey, hesitant, unconfident, tired, weak voice, ",
    "stuttering, stammering, mumbling, slurred speech, mispronounced, bad articulation, lisp, vocal fry, creaky ",
    "voice, mouth clicks, lip smacks, wet mouth sounds, heavy breathing, audible inhales, plosives, p-pops, ",
    "coughing, clearing throat, sneezing, speaking too fast, rushed, speaking too slow, dragged out, unnatural ",
    "pauses, awkward silence, choppy, disconnected, multiple speakers, two voices, background talking, out of tune, ",
    "off-key, autotune artifacts"
);

/// Canonical safetensors key for positive MAGI-2 prompt embeddings `[seq_len, 5120]`.
pub const PROMPT_EMBEDS_KEY: &str = "prompt_embeds";

/// Canonical safetensors key for unconditional / negative MAGI-2 prompt embeddings `[null_seq_len, 5120]`.
pub const NULL_PROMPT_EMBEDS_KEY: &str = "null_prompt_embeds";

/// Encoded or preloaded MAGI-2 Qwen3.5-27B layer-61 text embeddings (`hidden_dim == 5120`).
#[derive(Debug, Clone, PartialEq)]
pub struct Magi2PromptEmbeds {
    /// Positive prompt suffix hidden states `[seq_len, hidden_dim]` F32.
    pub prompt_embeds: Vec<f32>,
    pub seq_len: usize,
    pub hidden_dim: usize,
    /// Optional unconditional / negative prompt hidden states `[null_seq_len, hidden_dim]` F32
    /// (populated for CFG variants such as `Preview114B` / `Refiner7B`).
    pub null_prompt_embeds: Option<Vec<f32>>,
    pub null_seq_len: usize,
    /// Origin telemetry string (`"safetensors:<path>"` or `"qwen3.5-27b:live"`).
    pub source: String,
}

/// Options controlling [`encode_prompt_or_load_file`].
pub struct PromptEncodeOptions<'a> {
    /// Precomputed `.safetensors` prompt embedding file (`--prompt-embeds`). When set, bypasses
    /// live Qwen3.5-27B encoding and loads exact deterministic `[seq_len, 5120]` tensors in ~50 ms.
    pub prompt_embeds_path: Option<&'a Path>,
    /// Optional output `.safetensors` path (`--save-prompt-embeds`) to persist encoded embeddings
    /// for subsequent single-GPU vs multi-GPU benchmark runs.
    pub save_prompt_embeds_path: Option<&'a Path>,
    /// Live `qwen-lm`-backed [`TextEncoderService`] (tapping `FEATURE_LAYER = 61`, width `5120`).
    pub text_encoder: Option<&'a dyn TextEncoderService>,
    /// Optional tokenizer used to compute exact split-`"\n"` `prompt_start` before invoking
    /// `text_encoder`; when `None`, falls back to `drop_prefix` on the verbatim header string.
    pub tokenizer: Option<&'a dyn SplitBpeTokenizer>,
    /// Whether an unconditional / negative prompt embedding is also required (CFG variants).
    pub include_uncond: bool,
    /// When `true` (`MAGI-2-preview` / `Refiner 7B`, verbatim `qwen35.py::Qwen35TextEncoder.encode`),
    /// encode the raw prompt text directly at layer 61 without Flagship's Chinese ChatML header.
    pub raw_prompt: bool,
}

/// Load deterministic MAGI-2 prompt embeddings (`[seq_len, 5120]` or `[1, seq_len, 5120]`) from a
/// `.safetensors` file (accepting `prompt_embeds`, `text_embeds`, or `txt_feat`, plus optional
/// `null_prompt_embeds` / `uncond_prompt_embeds`).
///
/// Features saved for the other model are refused: the two read the prompt in different forms.
pub fn load_prompt_embeds_safetensors(path: &Path, raw_prompt: bool) -> Result<Magi2PromptEmbeds> {
    let archive = SafetensorsArchive::from_file(path)
        .map_err(|e| Magi2Error::Prompt(format!("read prompt embeds {}: {e}", path.display())))?;
    let form = archive.metadata_str("prompt_form");
    if form.is_some_and(|f| f != prompt_form(raw_prompt)) {
        return Err(Magi2Error::Prompt(format!(
            "{} holds text features for the other MAGI-2 model ({})",
            path.display(),
            form.unwrap_or_default()
        )));
    }
    let pos_view = archive
        .get(PROMPT_EMBEDS_KEY)
        .or_else(|| archive.get("text_embeds"))
        .or_else(|| archive.get("txt_feat"))
        .or_else(|| archive.iter().next())
        .ok_or_else(|| {
            Magi2Error::Prompt(format!(
                "prompt embeds file {} contains no tensors",
                path.display()
            ))
        })?;
    let (seq_len, hidden_dim) = parse_2d_or_3d_embed_shape(pos_view.name, pos_view.shape)?;
    let prompt_embeds = pos_view
        .to_f32_vec()
        .map_err(|e| Magi2Error::Prompt(format!("decode {}: {e}", pos_view.name)))?;
    if !prompt_embeds.iter().all(|v| v.is_finite()) {
        return Err(Magi2Error::Prompt(format!(
            "prompt embeds {} contain non-finite values",
            path.display()
        )));
    }

    let (null_prompt_embeds, null_seq_len) = if let Some(neg_view) = archive
        .get(NULL_PROMPT_EMBEDS_KEY)
        .or_else(|| archive.get("uncond_prompt_embeds"))
        .or_else(|| archive.get("negative_prompt_embeds"))
    {
        let (n_seq, n_dim) = parse_2d_or_3d_embed_shape(neg_view.name, neg_view.shape)?;
        if n_dim != hidden_dim {
            return Err(Magi2Error::Shape(format!(
                "null prompt embeds dim {n_dim} != positive dim {hidden_dim}"
            )));
        }
        let vals = neg_view
            .to_f32_vec()
            .map_err(|e| Magi2Error::Prompt(format!("decode {}: {e}", neg_view.name)))?;
        if !vals.iter().all(|v| v.is_finite()) {
            return Err(Magi2Error::Prompt(format!(
                "null prompt embeds {} contain non-finite values",
                path.display()
            )));
        }
        (Some(vals), n_seq)
    } else {
        (None, 0)
    };

    Ok(Magi2PromptEmbeds {
        prompt_embeds,
        seq_len,
        hidden_dim,
        null_prompt_embeds,
        null_seq_len,
        source: format!("safetensors:{}", path.display()),
    })
}

const fn prompt_form(raw_prompt: bool) -> &'static str {
    if raw_prompt { "magi-2-preview" } else { "magi-2-flagship" }
}

fn parse_2d_or_3d_embed_shape(name: &str, shape: &[usize]) -> Result<(usize, usize)> {
    let (seq, dim) = match shape {
        [s, d] => (*s, *d),
        [1, s, d] => (*s, *d),
        _ => {
            return Err(Magi2Error::Shape(format!(
                "prompt embeds tensor {name:?} has shape {shape:?}, expected [S, {FEATURE_DIM}] or [1, S, {FEATURE_DIM}]"
            )));
        }
    };
    if dim != FEATURE_DIM || seq == 0 {
        return Err(Magi2Error::Shape(format!(
            "prompt embeds tensor {name:?} expected non-empty [S, {FEATURE_DIM}], got [{seq}, {dim}]"
        )));
    }
    Ok((seq, dim))
}

/// Persist MAGI-2 Qwen3.5-27B prompt embeddings (plus optional CFG unconditional embeddings) to
/// a `.safetensors` file for deterministic 50 ms reuse across benchmark runs.
pub fn save_prompt_embeds_safetensors(
    path: &Path,
    embeds: &Magi2PromptEmbeds,
    prompt_text: &str,
    raw_prompt: bool,
) -> Result<()> {
    if embeds.hidden_dim != FEATURE_DIM || embeds.prompt_embeds.len() != embeds.seq_len * FEATURE_DIM {
        return Err(Magi2Error::Shape(format!(
            "cannot save prompt embeds: len {} != {} * {}",
            embeds.prompt_embeds.len(),
            embeds.seq_len,
            embeds.hidden_dim
        )));
    }
    let mut hasher = Sha256::new();
    hasher.update(prompt_text.as_bytes());
    let digest = hasher.finalize();
    let mut hex_digest = String::with_capacity(64);
    for b in digest {
        hex_digest.push_str(&format!("{b:02x}"));
    }

    let mut meta = BTreeMap::new();
    meta.insert("model".to_owned(), "qwen3.5-27b".to_owned());
    meta.insert("prompt_form".to_owned(), prompt_form(raw_prompt).to_owned());
    meta.insert("feature_layer".to_owned(), FEATURE_LAYER.to_string());
    meta.insert("feature_dim".to_owned(), FEATURE_DIM.to_string());
    meta.insert("prompt_sha256".to_owned(), hex_digest);

    let pos_shape = [embeds.seq_len, embeds.hidden_dim];
    let neg_shape = [embeds.null_seq_len, embeds.hidden_dim];
    let mut tensors: Vec<(&str, &[usize], &[f32])> =
        vec![(PROMPT_EMBEDS_KEY, &pos_shape[..], embeds.prompt_embeds.as_slice())];
    if let Some(ref null_emb) = embeds.null_prompt_embeds
        && embeds.null_seq_len > 0
    {
        tensors.push((NULL_PROMPT_EMBEDS_KEY, &neg_shape[..], null_emb.as_slice()));
    }

    let max_bytes = 512 * 1024 * 1024;
    let bytes = encode_f32_safetensors(&meta, &tensors, max_bytes)
        .map_err(|e| Magi2Error::Prompt(format!("encode prompt embeds safetensors: {e}")))?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, bytes)?;
    Ok(())
}

/// Encode a MAGI-2 prompt via live `Qwen3.5-27B` (`qwen-lm`, `FEATURE_LAYER = 61`, verbatim
/// Chinese `MAGI2_PROMPT_RULES`, split `"\n"` BPE suffix slicing) OR load exact precomputed
/// embeddings from `--prompt-embeds <path.safetensors>`, optionally saving to
/// `--save-prompt-embeds <path.safetensors>`.
pub fn encode_prompt_or_load_file(
    prompt: &str,
    negative_prompt: Option<&str>,
    references: &[ReferenceSlotKind],
    opts: &PromptEncodeOptions<'_>,
) -> Result<Magi2PromptEmbeds> {
    let mut result = if let Some(path) = opts.prompt_embeds_path {
        load_prompt_embeds_safetensors(path, opts.raw_prompt)?
    } else {
        let te = opts.text_encoder.ok_or_else(|| {
            Magi2Error::Prompt(
                "either --prompt-embeds <file.safetensors> or a live Qwen3.5-27B --text-encoder must be provided"
                    .into(),
            )
        })?;
        let (pos_embeds, pos_seq) = encode_single_magi2_prompt(
            prompt,
            references,
            te,
            opts.tokenizer,
            opts.raw_prompt,
        )?;
        let (null_prompt_embeds, null_seq_len) = if opts.include_uncond {
            let neg = negative_prompt.unwrap_or(DEFAULT_PREVIEW_NEGATIVE_PROMPT);
            let (neg_emb, neg_seq) =
                encode_single_magi2_prompt(neg, &[], te, opts.tokenizer, opts.raw_prompt)?;
            (Some(neg_emb), neg_seq)
        } else {
            (None, 0)
        };
        Magi2PromptEmbeds {
            prompt_embeds: pos_embeds,
            seq_len: pos_seq,
            hidden_dim: FEATURE_DIM,
            null_prompt_embeds,
            null_seq_len,
            source: "qwen3.5-27b:live".to_owned(),
        }
    };

    if opts.include_uncond && result.null_prompt_embeds.is_none() {
        // Precomputed file had only positive embeddings: fall back to a zero unconditional row
        // matching upstream `get_null_feature()` when `use_negative_prompt = false`.
        result.null_prompt_embeds = Some(vec![0.0_f32; FEATURE_DIM]);
        result.null_seq_len = 1;
    }

    if let Some(save_path) = opts.save_prompt_embeds_path {
        save_prompt_embeds_safetensors(save_path, &result, prompt, opts.raw_prompt)?;
    }

    Ok(result)
}

fn encode_single_magi2_prompt(
    prompt: &str,
    references: &[ReferenceSlotKind],
    te: &dyn TextEncoderService,
    tokenizer: Option<&dyn SplitBpeTokenizer>,
    raw_prompt: bool,
) -> Result<(Vec<f32>, usize)> {
    let mut req = if raw_prompt {
        // The Preview reads the bare text (`qwen35.py`), cut at its token limit.
        TextEncodeRequest::new(crate::caption::preview_text(prompt), PREVIEW_MAX_PROMPT_TOKENS)
            .with_isolated_chars(&crate::caption::PREVIEW_ISOLATED_CHARS)
            .with_layer_indices(vec![FEATURE_LAYER as i32])
            .with_max_layer(FEATURE_LAYER + 1)
            .with_hf_hidden_state_index(false)
            .with_include_final_norm(false)
            .with_chat_template_tokens(false, false)
            .with_expected_hidden_dim(FEATURE_DIM)
    } else {
        let msg = format_magi2_chat_message(prompt, references);
        if let Some(tok) = tokenizer {
            let split = build_split_bpe_token_ids(prompt, references, tok)?;
            qwen35_text_encode_request(&msg.full_chat_text, split.prompt_start)
        } else {
            let prefix_with_delim = format!(
                "{QWEN_IM_START}user\n{}{USER_PROMPT_DELIMITER}",
                msg.user_prefix_until_label
            );
            qwen35_text_encode_request(&msg.full_chat_text, 0).with_drop_prefix(prefix_with_delim)
        }
    };
    req.expected_hidden_dim = Some(FEATURE_DIM);

    let out = te.encode(&req)?;
    let vals = out.to_f32_vec();
    let seq_len = out.token_count;
    if seq_len == 0 || vals.len() != seq_len * FEATURE_DIM {
        return Err(Magi2Error::Shape(format!(
            "Qwen3.5-27B text encoder returned {} floats for token_count={seq_len} (expected {seq_len}*{FEATURE_DIM})",
            vals.len()
        )));
    }
    if !vals.iter().all(|v| v.is_finite()) {
        return Err(Magi2Error::Prompt(
            "Qwen3.5-27B text encoder returned non-finite values".into(),
        ));
    }
    Ok((vals, seq_len))
}

/// Ordered reference-slot kind seen by Qwen3.5 in the joint conditioning message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceSlotKind {
    Image,
    Video,
    Audio,
}

impl ReferenceSlotKind {
    #[inline]
    pub const fn slot_label(self) -> &'static str {
        match self {
            Self::Image => "figure",
            Self::Video => "video",
            Self::Audio => "audio",
        }
    }
}

/// Ordered user message pieces before the split `"\n"` + `prompt` suffix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Magi2ChatMessage {
    /// Complete user content prefix ending strictly with `"User Prompt:"` (before `"\n"`).
    pub user_prefix_until_label: String,
    /// Full ChatML-formatted user turn:
    /// `<|im_start|>user\n{user_prefix_until_label}\n{prompt}<|im_end|>\n`
    pub full_chat_text: String,
    /// Exact prompt body preserved verbatim (including leading/trailing whitespace).
    pub prompt: String,
}

/// Build the verbatim MAGI-2 Qwen3.5 joint user message for T2V, I2V, or R2V references.
///
/// Format verbatim from `text_encoder.py`:
/// ```text
/// <RULES>ref_1 / figure_1: <__media__>\nref_2 / audio_1: [音频素材]\nUser Prompt:
/// ```
pub fn format_magi2_chat_message(prompt: &str, references: &[ReferenceSlotKind]) -> Magi2ChatMessage {
    let mut prefix = String::from(MAGI2_PROMPT_RULES);
    let mut img_count = 0usize;
    let mut vid_count = 0usize;
    let mut aud_count = 0usize;

    for (idx, &kind) in references.iter().enumerate() {
        let ordinal = idx + 1;
        let kind_ordinal = match kind {
            ReferenceSlotKind::Image => {
                img_count += 1;
                img_count
            }
            ReferenceSlotKind::Video => {
                vid_count += 1;
                vid_count
            }
            ReferenceSlotKind::Audio => {
                aud_count += 1;
                aud_count
            }
        };
        prefix.push_str(&format!(
            "ref_{ordinal} / {}_{kind_ordinal}: ",
            kind.slot_label()
        ));
        match kind {
            ReferenceSlotKind::Image | ReferenceSlotKind::Video => {
                prefix.push_str(STRASSEN_MEDIA_PLACEHOLDER);
            }
            ReferenceSlotKind::Audio => {
                prefix.push_str(AUDIO_PLACEHOLDER);
            }
        }
        prefix.push('\n');
    }
    prefix.push_str(USER_PROMPT_LABEL);

    let full_chat_text = format!(
        "{QWEN_IM_START}user\n{prefix}{USER_PROMPT_DELIMITER}{prompt}{QWEN_IM_END}\n"
    );
    Magi2ChatMessage {
        user_prefix_until_label: prefix,
        full_chat_text,
        prompt: prompt.to_owned(),
    }
}

/// Minimal tokenizer abstraction so split-BPE suffix reconstruction can be driven by Strassen's
/// native [`Tokenizer`] AND tested deterministically with adversarial merging BPE mocks.
pub trait SplitBpeTokenizer {
    /// Encode `text` without automatic BOS/EOS special tokens.
    fn encode_no_special(&self, text: &str, parse_special: bool) -> Result<Vec<u32>>;

    /// Look up the token ID of a special token such as `"<|im_end|>"`.
    fn special_token_id(&self, token: &str) -> Option<u32>;
}

impl SplitBpeTokenizer for Tokenizer {
    fn encode_no_special(&self, text: &str, parse_special: bool) -> Result<Vec<u32>> {
        Ok(self.encode_with_special_parsing(text, parse_special))
    }

    fn special_token_id(&self, token: &str) -> Option<u32> {
        self.token_to_id(token)
    }
}

/// Result of split-BPE tokenization enforcing MAGI-2's `"\n"` / `prompt` separation contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitBpeTokenization {
    /// Full token sequence fed into Qwen3.5-27B (`prefix + delimiter + prompt + closing`).
    pub input_ids: Vec<u32>,
    /// Index of the first prompt token (`prefix_until_label.len() + delimiter.len()`).
    /// Slicing layer-61 hidden states at `prompt_start..` produces the exact MAGI-2 text rows.
    pub prompt_start: usize,
    /// Number of tokens in `prompt` alone (excluding the chat template's closing tokens).
    pub prompt_token_count: usize,
    /// Total tokens in the extracted MAGI-2 suffix (`input_ids.len() - prompt_start`),
    /// preserving the chat template closing tokens verbatim (`<|im_end|>\n`).
    pub suffix_len: usize,
}

fn find_subslice(haystack: &[u32], needle: &[u32], after: usize) -> Result<usize> {
    if needle.is_empty() || after + needle.len() > haystack.len() {
        return Err(Magi2Error::Prompt(format!(
            "missing Qwen marker {needle:?} in token sequence (len={}, after={after})",
            haystack.len()
        )));
    }
    for i in after..=(haystack.len() - needle.len()) {
        if &haystack[i..i + needle.len()] == needle {
            return Ok(i);
        }
    }
    Err(Magi2Error::Prompt(format!(
        "missing Qwen marker {needle:?} in token sequence"
    )))
}

/// Rebuild a chat-templated token sequence verbatim from `text_encoder.py::_inputs` and
/// `comfy/text.py::_rebuild_prompt_suffix` so `"\n"` and `prompt` are ALWAYS tokenized separately
/// and BPE can NEVER merge `"\n"` with the first token of `prompt`.
pub fn rebuild_prompt_suffix_ids(
    chat_input_ids: &[u32],
    prompt: &str,
    tokenizer: &dyn SplitBpeTokenizer,
) -> Result<SplitBpeTokenization> {
    let prompt_ids = tokenizer.encode_no_special(prompt, false)?;
    if prompt_ids.len() > MAX_PROMPT_TOKENS {
        return Err(Magi2Error::Prompt(format!(
            "MAGI-2 supports at most {MAX_PROMPT_TOKENS} prompt tokens, got {}",
            prompt_ids.len()
        )));
    }

    let label_ids = tokenizer.encode_no_special(USER_PROMPT_LABEL, false)?;
    let separator = find_subslice(chat_input_ids, &label_ids, 0)? + label_ids.len();

    let end_marker = tokenizer.special_token_id(QWEN_IM_END);
    let prompt_end = match end_marker {
        Some(im_end) => chat_input_ids[separator..]
            .iter()
            .rposition(|&id| id == im_end)
            .map_or(chat_input_ids.len(), |rel| separator + rel),
        None => chat_input_ids.len(),
    };

    let delimiter_ids = tokenizer.encode_no_special(USER_PROMPT_DELIMITER, false)?;
    let mut rebuilt = Vec::with_capacity(
        separator + delimiter_ids.len() + prompt_ids.len() + (chat_input_ids.len() - prompt_end),
    );
    rebuilt.extend_from_slice(&chat_input_ids[..separator]);
    rebuilt.extend_from_slice(&delimiter_ids);
    let prompt_start = rebuilt.len();
    rebuilt.extend_from_slice(&prompt_ids);
    rebuilt.extend_from_slice(&chat_input_ids[prompt_end..]);
    let suffix_len = rebuilt.len() - prompt_start;

    Ok(SplitBpeTokenization {
        input_ids: rebuilt,
        prompt_start,
        prompt_token_count: prompt_ids.len(),
        suffix_len,
    })
}

/// Tokenize a MAGI-2 prompt directly using the split-BPE invariant:
/// 1. Tokenize `<|im_start|>user\n{RULES}{refs}User Prompt:` (with special tokens parsed).
/// 2. Tokenize `"\n"` alone (never concatenated with `prompt`!).
/// 3. Tokenize `prompt` alone (preserving exact leading/trailing whitespace).
/// 4. Tokenize `<|im_end|>\n` (with special tokens parsed).
pub fn build_split_bpe_token_ids(
    prompt: &str,
    references: &[ReferenceSlotKind],
    tokenizer: &dyn SplitBpeTokenizer,
) -> Result<SplitBpeTokenization> {
    let msg = format_magi2_chat_message(prompt, references);
    let prompt_ids = tokenizer.encode_no_special(prompt, false)?;
    if prompt_ids.len() > MAX_PROMPT_TOKENS {
        return Err(Magi2Error::Prompt(format!(
            "MAGI-2 supports at most {MAX_PROMPT_TOKENS} prompt tokens, got {}",
            prompt_ids.len()
        )));
    }
    let header_text = format!("{QWEN_IM_START}user\n{}", msg.user_prefix_until_label);
    let prefix_ids = tokenizer.encode_no_special(&header_text, true)?;
    let delimiter_ids = tokenizer.encode_no_special(USER_PROMPT_DELIMITER, false)?;
    let closing_ids = tokenizer.encode_no_special(&format!("{QWEN_IM_END}\n"), true)?;

    let mut input_ids =
        Vec::with_capacity(prefix_ids.len() + delimiter_ids.len() + prompt_ids.len() + closing_ids.len());
    input_ids.extend_from_slice(&prefix_ids);
    input_ids.extend_from_slice(&delimiter_ids);
    let prompt_start = input_ids.len();
    input_ids.extend_from_slice(&prompt_ids);
    input_ids.extend_from_slice(&closing_ids);
    let suffix_len = input_ids.len() - prompt_start;

    Ok(SplitBpeTokenization {
        input_ids,
        prompt_start,
        prompt_token_count: prompt_ids.len(),
        suffix_len,
    })
}

/// Slice `[total_tokens, hidden_dim]` layer-61 hidden states strictly to `prompt_start..total_tokens`,
/// validating `hidden_dim == FEATURE_DIM` and verifying every output element is finite
/// (`text_encoder.py:244-250`).
pub fn slice_prompt_suffix_hidden(
    hidden: &[f32],
    total_tokens: usize,
    hidden_dim: usize,
    prompt_start: usize,
) -> Result<Vec<f32>> {
    if hidden_dim != FEATURE_DIM {
        return Err(Magi2Error::Shape(format!(
            "MAGI-2 text features expect hidden_dim={FEATURE_DIM}, got {hidden_dim}"
        )));
    }
    if hidden.len() != total_tokens * hidden_dim {
        return Err(Magi2Error::Shape(format!(
            "hidden len {} != total_tokens({total_tokens}) * hidden_dim({hidden_dim})",
            hidden.len()
        )));
    }
    if prompt_start >= total_tokens {
        return Err(Magi2Error::Prompt(format!(
            "prompt_start ({prompt_start}) must be < total_tokens ({total_tokens})"
        )));
    }
    let slice = &hidden[prompt_start * hidden_dim..];
    if !slice.iter().all(|v| v.is_finite()) {
        return Err(Magi2Error::Prompt(
            "Qwen3.5-27B text encoder returned non-finite hidden features".into(),
        ));
    }
    Ok(slice.to_vec())
}

/// Validate that a loaded `qwen-lm` [`Qwen35Config`] matches Qwen3.5-27B (64 layers, width 5120).
pub fn validate_qwen35_27b_config(cfg: &Qwen35Config) -> Result<()> {
    if cfg.trunk_layers != QWEN35_27B_NUM_LAYERS || cfg.hidden_size != FEATURE_DIM {
        return Err(Magi2Error::Config(format!(
            "MAGI-2 requires Qwen3.5-27B ({QWEN35_27B_NUM_LAYERS} layers, width {FEATURE_DIM}), got ({} layers, width {})",
            cfg.trunk_layers, cfg.hidden_size
        )));
    }
    Ok(())
}

/// Build a native Strassen [`TextEncode`] specification backed by `crates/models/qwen-lm`
/// (`qwen3_5::MODEL`), tapping exclusively `FEATURE_LAYER = 61` (`hidden_states[-3]`) and
/// dropping the prefix before `prompt_start`.
pub fn qwen35_text_encode_spec<'a>(
    chat_text: &'a str,
    media: &'a [Media],
    prompt_start: usize,
) -> TextEncode<'a> {
    TextEncode::raw(&qwen3_5::MODEL, chat_text)
        .with_media(media)
        .with_taps(Taps::new(
            vec![Tap::BlockOut(FEATURE_LAYER as u32)],
            LayerPack::Concat,
        ))
        .with_special(false, true)
        .with_drop_prefix(prompt_start as u32)
        .with_overflow(Overflow::Fail)
}

/// Build a `strassen-model` [`TextEncodeRequest`] for host text-encoder services, stopping early
/// right after layer `61` (`max_layer = 62`), omitting final norm, and slicing at `drop_idx`.
pub fn qwen35_text_encode_request(chat_text: &str, prompt_start: usize) -> TextEncodeRequest {
    TextEncodeRequest::new(chat_text, MAX_PROMPT_TOKENS + prompt_start + 32)
        .with_layer_indices(vec![FEATURE_LAYER as i32])
        .with_max_layer(FEATURE_LAYER + 1)
        .with_hf_hidden_state_index(false)
        .with_include_final_norm(false)
        .with_chat_template_tokens(false, true)
        .with_drop_idx(prompt_start)
        .with_expected_hidden_dim(FEATURE_DIM)
        .with_fail_on_overflow(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Adversarial mock BPE tokenizer that merges `"\nThe"` into a single merged token `999`
    /// whenever `"\n"` and `"The"` are tokenized together, proving the split-BPE invariant!
    struct MergingNewlineMockTokenizer;

    const TOK_IM_START: u32 = 151_644;
    const TOK_IM_END: u32 = 151_645;
    const TOK_NL: u32 = 198;
    const TOK_USER_PROMPT_A: u32 = 100;
    const TOK_USER_PROMPT_B: u32 = 101;
    const TOK_MERGED_NL_THE: u32 = 999;
    const TOK_THE: u32 = 200;
    const TOK_CAT: u32 = 201;
    const TOK_OTHER: u32 = 300;

    impl SplitBpeTokenizer for MergingNewlineMockTokenizer {
        fn encode_no_special(&self, text: &str, parse_special: bool) -> Result<Vec<u32>> {
            let mut out = Vec::new();
            let mut rest = text;
            while !rest.is_empty() {
                if parse_special && let Some(tail) = rest.strip_prefix(QWEN_IM_START) {
                    out.push(TOK_IM_START);
                    rest = tail;
                } else if parse_special && let Some(tail) = rest.strip_prefix(QWEN_IM_END) {
                    out.push(TOK_IM_END);
                    rest = tail;
                } else if let Some(tail) = rest.strip_prefix(USER_PROMPT_LABEL) {
                    out.push(TOK_USER_PROMPT_A);
                    out.push(TOK_USER_PROMPT_B);
                    rest = tail;
                } else if let Some(tail) = rest.strip_prefix("\nThe") {
                    // Simulate real BPE merging `\n` with the first prompt word!
                    out.push(TOK_MERGED_NL_THE);
                    rest = tail;
                } else if let Some(tail) = rest.strip_prefix("The") {
                    out.push(TOK_THE);
                    rest = tail;
                } else if let Some(tail) = rest.strip_prefix(" cat") {
                    out.push(TOK_CAT);
                    rest = tail;
                } else if let Some(tail) = rest.strip_prefix('\n') {
                    out.push(TOK_NL);
                    rest = tail;
                } else {
                    let ch = rest.chars().next().unwrap();
                    out.push(TOK_OTHER);
                    rest = &rest[ch.len_utf8()..];
                }
            }
            Ok(out)
        }

        fn special_token_id(&self, token: &str) -> Option<u32> {
            match token {
                QWEN_IM_START => Some(TOK_IM_START),
                QWEN_IM_END => Some(TOK_IM_END),
                _ => None,
            }
        }
    }

    #[test]
    fn split_bpe_prevents_newline_merge_with_first_prompt_token() {
        let tok = MergingNewlineMockTokenizer;
        let msg = format_magi2_chat_message(
            "The cat",
            &[ReferenceSlotKind::Image, ReferenceSlotKind::Audio],
        );
        assert!(msg.user_prefix_until_label.starts_with(MAGI2_PROMPT_RULES));
        assert!(msg.user_prefix_until_label.contains("ref_1 / figure_1: <__media__>\n"));
        assert!(msg.user_prefix_until_label.contains("ref_2 / audio_1: [音频素材]\n"));
        assert!(msg.user_prefix_until_label.ends_with(USER_PROMPT_LABEL));

        // Naive full-message tokenization merges `\nThe` into `TOK_MERGED_NL_THE` (999)!
        let naive = tok.encode_no_special(&msg.full_chat_text, true).unwrap();
        assert!(
            naive.contains(&TOK_MERGED_NL_THE),
            "mock must exhibit newline-prompt BPE merge on naive input"
        );

        // Rebuild path eliminates the merged token and splits `[..., NL, THE, CAT, IM_END, NL]`.
        let rebuilt = rebuild_prompt_suffix_ids(&naive, "The cat", &tok).unwrap();
        assert!(!rebuilt.input_ids.contains(&TOK_MERGED_NL_THE));
        assert_eq!(rebuilt.input_ids[rebuilt.prompt_start - 1], TOK_NL);
        assert_eq!(
            &rebuilt.input_ids[rebuilt.prompt_start..],
            &[TOK_THE, TOK_CAT, TOK_IM_END, TOK_NL]
        );
        assert_eq!(rebuilt.prompt_token_count, 2);
        assert_eq!(rebuilt.suffix_len, 4);

        // Direct split builder produces the exact same token IDs and prompt_start!
        let direct = build_split_bpe_token_ids(
            "The cat",
            &[ReferenceSlotKind::Image, ReferenceSlotKind::Audio],
            &tok,
        )
        .unwrap();
        assert_eq!(direct, rebuilt);
    }

    #[test]
    fn prompt_suffix_slicing_and_qwen35_encode_wiring() {
        let total_tokens = 6;
        let prompt_start = 4;
        let mut hidden = vec![0.0_f32; total_tokens * FEATURE_DIM];
        for tok in 0..total_tokens {
            for c in 0..FEATURE_DIM {
                hidden[tok * FEATURE_DIM + c] = (tok as f32) * 10.0 + (c as f32) * 0.001;
            }
        }
        let suffix = slice_prompt_suffix_hidden(&hidden, total_tokens, FEATURE_DIM, prompt_start).unwrap();
        assert_eq!(suffix.len(), 2 * FEATURE_DIM);
        assert_eq!(suffix[0], 40.0);
        assert_eq!(suffix[FEATURE_DIM], 50.0);

        // Reject NaN/Inf in suffix loudly.
        hidden[5 * FEATURE_DIM] = f32::NAN;
        assert!(slice_prompt_suffix_hidden(&hidden, total_tokens, FEATURE_DIM, prompt_start).is_err());

        // Verify TextEncode spec points at qwen3_5::MODEL layer 61 and exact drop_prefix.
        let spec = qwen35_text_encode_spec("hello", &[], prompt_start);
        assert_eq!(spec.taps.ordered, vec![Tap::BlockOut(61)]);
        assert_eq!(spec.drop_prefix, 4);
        assert_eq!(spec.overflow, Overflow::Fail);

        let req = qwen35_text_encode_request("hello", prompt_start);
        assert_eq!(req.layer_indices, vec![61]);
        assert_eq!(req.max_layer, Some(62));
        assert_eq!(req.expected_hidden_dim, Some(5120));
        assert_eq!(req.drop_idx, 4);
        assert!(!req.include_final_norm);
    }

    #[test]
    fn prompt_embeds_safetensors_roundtrip_and_service_dispatch() {
        struct MockQwen35Service;
        impl TextEncoderService for MockQwen35Service {
            fn encode(
                &self,
                req: &TextEncodeRequest,
            ) -> strassen_model::Result<strassen_model::TextEncodeOutput> {
                assert_eq!(req.layer_indices, vec![FEATURE_LAYER as i32]);
                assert_eq!(req.max_layer, Some(FEATURE_LAYER + 1));
                assert!(!req.include_final_norm);
                assert_eq!(req.expected_hidden_dim, Some(FEATURE_DIM));
                let seq = if req.prompt.contains("uncond_marker") { 2 } else { 3 };
                let vals: Vec<f32> = (0..seq * FEATURE_DIM)
                    .map(|i| ((i % 97) as f32) * 0.01)
                    .collect();
                Ok(strassen_model::TextEncodeOutput::from_f32(vals, seq, FEATURE_DIM))
            }
        }

        let tmp = std::env::temp_dir().join(format!(
            "magi2_prompt_embeds_test_{}.safetensors",
            std::process::id()
        ));
        let svc = MockQwen35Service;
        let tok = MergingNewlineMockTokenizer;
        let encoded = encode_prompt_or_load_file(
            "The cat",
            Some("uncond_marker"),
            &[],
            &PromptEncodeOptions {
                prompt_embeds_path: None,
                save_prompt_embeds_path: Some(&tmp),
                text_encoder: Some(&svc),
                tokenizer: Some(&tok),
                include_uncond: true,
                raw_prompt: false,
            },
        )
        .unwrap();
        assert_eq!(encoded.seq_len, 3);
        assert_eq!(encoded.null_seq_len, 2);
        assert_eq!(encoded.source, "qwen3.5-27b:live");

        // Reload from saved .safetensors without touching text_encoder!
        let reloaded = encode_prompt_or_load_file(
            "The cat",
            None,
            &[],
            &PromptEncodeOptions {
                prompt_embeds_path: Some(&tmp),
                save_prompt_embeds_path: None,
                text_encoder: None,
                tokenizer: None,
                include_uncond: true,
                raw_prompt: false,
            },
        )
        .unwrap();
        assert_eq!(reloaded.seq_len, 3);
        assert_eq!(reloaded.null_seq_len, 2);
        assert_eq!(reloaded.prompt_embeds, encoded.prompt_embeds);
        assert_eq!(reloaded.null_prompt_embeds, encoded.null_prompt_embeds);
        let _ = std::fs::remove_file(&tmp);
    }
}
